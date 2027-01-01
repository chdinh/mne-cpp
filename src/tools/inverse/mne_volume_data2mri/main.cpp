//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2004
 * @brief    Implements mne_volume_data2mri: convert source estimates to MRI overlay volumes.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/fwd/fwd.h>
#include <mne/inv/inv.h>
#include <mne/io/io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINES
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================

static bool readWFile(const std::string& filename, VectorXd& data, VectorXi& vertices)
{
    const std::unique_ptr<FileByteStream> file = FileByteStream::open(path_from_utf8(filename), FileByteStream::Mode::Read);
    if (!file) {
        return false;
    }

    // The W format stores 24-bit vertex IDs and 32-bit floating-point values, big endian.
    bool pastEnd = false;
    auto read = [&file, &pastEnd]<class T>(T& value) {
        if (pastEnd || !file->read_big_endian(value)) {
            pastEnd = true;
            value = T{};
        }
    };

    // Skip 2-byte header
    std::uint16_t header = 0;
    read(header);

    // Number of vertices (3 bytes)
    std::uint8_t b1 = 0;
    std::uint8_t b2 = 0;
    std::uint8_t b3 = 0;
    read(b1);
    read(b2);
    read(b3);
    std::int32_t nvert = (b1 << 16) | (b2 << 8) | b3;

    if (pastEnd || nvert <= 0 || file->size() != 5 + 7 * static_cast<std::uint64_t>(nvert))
        return false;
    vertices.resize(nvert);
    data.resize(nvert);

    for (int i = 0; i < nvert; i++) {
        // Vertex number (3 bytes)
        read(b1);
        read(b2);
        read(b3);
        vertices(i) = (b1 << 16) | (b2 << 8) | b3;

        // Value: a 4-byte float
        float val = 0.0f;
        read(val);
        data(i) = val;
    }
    return !pastEnd;
}

//=============================================================================================================

static bool readStcFile(const std::string& filename, MatrixXd& data, VectorXi& vertices,
                        float& tmin, float& tstep)
{
    auto read = SourceEstimate::read(path_from_utf8(filename));
    if (!read) {
        return false;
    }
    const SourceEstimate& stc = *read;

    data = stc.data;
    vertices = index_values<VectorXi>(stc.vertices);
    tmin = stc.tmin;
    tstep = stc.tstep;
    return true;
}

//=============================================================================================================

/**
 * MGH stores scanner RAS geometry in millimetres. FIFF gives voxel to surface RAS and surface RAS to
 * scanner RAS separately in metres. The MGH centre is at dimensions / 2, not the centre of the middle voxel.
 */
static bool encode_mgh(const SourceSpace& space, std::span<const float> voxels, MemoryByteStream& bytes)
{
    if (!space.voxel_surf_RAS_t || !space.MRI_surf_RAS_RAS_t)
        return false;
    const auto& grid = *space.voxel_surf_RAS_t;
    const auto& scanner = *space.MRI_surf_RAS_RAS_t;
    if (grid.from != FIFFV_MNE_COORD_MRI_VOXEL || grid.to != FIFFV_COORD_MRI ||
        scanner.from != FIFFV_COORD_MRI || scanner.to != FIFFV_MNE_COORD_RAS ||
        !mne::is_finite(grid.trans) || !mne::is_finite(scanner.trans))
        return false;
    const auto affine = (Eigen::Map<const Eigen::Matrix4f>(scanner.trans.data()).cast<double>() * Eigen::Map<const Eigen::Matrix4f>(grid.trans.data()).cast<double>()).eval();
    const auto& shape = space.vol_dims;
    const std::int32_t header[] = {1, shape[0], shape[1], shape[2], 1, 3, 0};
    bytes.write_big_endian(header, std::size(header));
    bytes.write_big_endian(std::int16_t{1});
    std::array<double, 3> spacing{};
    for (int j = 0; j < 3; ++j) {
        spacing[j] = affine.col(j).head<3>().norm();
        if (!(spacing[j] > 0.0) || !std::isfinite(spacing[j]))
            return false;
        bytes.write_big_endian(static_cast<float>(1000.0 * spacing[j]));
    }
    for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < j; ++k)
            if (std::abs(affine.col(j).head<3>().dot(affine.col(k).head<3>())) > 1e-5 * spacing[j] * spacing[k])
                return false;
        for (int i = 0; i < 3; ++i)
            bytes.write_big_endian(static_cast<float>(affine(i, j) / spacing[j]));
    }
    for (int i = 0; i < 3; ++i) {
        double center = affine(i, 3);
        for (int j = 0; j < 3; ++j)
            center += 0.5 * shape[j] * affine(i, j);
        bytes.write_big_endian(static_cast<float>(1000.0 * center));
    }
    const std::array<std::byte, 194> padding{};
    bytes.write(padding.data(), padding.size());
    // FIFF grid vertex numbers and MGH voxel buffers both have x varying fastest.
    const std::array<float, 5> footer{};
    return bytes.size() == 284 && bytes.write_big_endian(voxels.data(), voxels.size()) &&
        bytes.write_big_endian(footer.data(), footer.size());
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Map source estimates to a volume source grid.\n\nReads volume source space and STC/W estimates.");
    parser.add_help_option();
    parser.add_version_option();

    parser.add_option({{"src"}, "Source space FIFF file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"stc"}, "STC source estimate file.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"w"}, "W source estimate file.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"out"}, "Output on the source grid (.mgh or .mgz), or vertex and surface RAS coordinates in metres (.txt).", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_option({{"tpoint"}, "Time point index for STC files.", "index", "0", CommandLineValueInfo::integer(0)});

    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"format", JSONObject{{"type", "string"}}},
                                                  {"grid_shape", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "integer"}}}}},
                                                  {"input_vertices", JSONObject{{"type", "integer"}}},
                                                  {"nonzero_vertices", JSONObject{{"type", "integer"}}},
                                                  {"fiff_coord_frame", JSONObject{{"type", "integer"}}},
                                                  {"peak_vertex", JSONObject{{"type", "integer"}}},
                                                  {"peak_position_m", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 3}, {"maxItems", 3}, {"x-unit", "m"}}},
                                                  {"peak_value", JSONObject{{"type", "number"}}},
                                                  {"time_index", JSONObject{{"type", "integer"}}},
                                                  {"time_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}}}},
                                      {"required", JSONArray{"file", "format", "grid_shape", "input_vertices", "nonzero_vertices", "fiff_coord_frame", "peak_vertex", "peak_position_m", "peak_value", "time_index"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_volume_data2mri", PROGRAM_VERSION);

    const std::string srcFile = parser.value("src");
    const std::string stcFile = parser.value("stc");
    const std::string wFile = parser.value("w");
    const std::string outFile = parser.value("out");
    const int tpoint = to_int(parser.value("tpoint")).value_or(-1);
    if (srcFile.empty() || outFile.empty() || stcFile.empty() == wFile.empty())
        return parser.fail("usage", "Supply --src, --out and exactly one of --stc or --w.");
    if (!wFile.empty() && parser.is_set("tpoint"))
        return parser.fail("usage", "Use --tpoint only with --stc.");
    const auto outPath = path_from_utf8(outFile);
    const auto extension = to_lower(utf8_from_path(outPath.extension()));
    if (extension != ".mgh" && extension != ".mgz" && extension != ".txt" && !extension.empty())
        return parser.fail("usage", "Use .mgh or .mgz for a volume, or .txt for a list of positions.");
    const std::string formatName = extension == ".mgh" ? "mgh" : extension == ".mgz" ? "mgz"
                                                                                     : "text";
    std::error_code ec;
    for (const auto& input : {srcFile, stcFile, wFile})
        if (!input.empty() && std::filesystem::equivalent(path_from_utf8(input), outPath, ec))
            return parser.fail("usage", "Choose a separate output file to preserve the inputs.");

    std::vector<std::unique_ptr<SourceSpace>> spaces;
    if (SourceSpace::read_source_spaces(path_from_utf8(srcFile), spaces) != FIFF_OK || spaces.empty())
        return parser.fail("format", std::format("Failed to read source space from: {}", srcFile));
    if (spaces.size() != 1 || !spaces.front() || spaces.front()->type != FIFFV_MNE_SPACE_VOLUME ||
        spaces.front()->coord_frame != FIFFV_COORD_MRI)
        return parser.fail("format", "Expected one MRI-frame volume source space. Split multi-region estimates before export.");
    const auto& space = *spaces.front();
    const auto& dims = space.vol_dims;
    if (space.np <= 0 || space.np != space.rr.rows() || space.rr.cols() != 3 || space.inuse.size() != space.np ||
        dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0 || space.np % dims[0] != 0 || (space.np / dims[0]) % dims[1] != 0 ||
        space.np / dims[0] / dims[1] != dims[2])
        return parser.fail("format", "The volume dimensions do not match the number of grid points.");

    VectorXd values;
    VectorXi vertices;
    double sampleTime = 0.0;
    if (!stcFile.empty()) {
        MatrixXd stcData;
        float tmin, tstep;
        if (!readStcFile(stcFile, stcData, vertices, tmin, tstep) || !std::isfinite(tmin) || !std::isfinite(tstep) || tstep <= 0.f)
            return parser.fail("format", std::format("Cannot read STC with valid timing from {}.", stcFile));
        if (tpoint < 0 || tpoint >= stcData.cols())
            return parser.fail("usage", std::format("Time point {} out of range (0-{}).", tpoint, stcData.cols() - 1));
        sampleTime = tmin + static_cast<double>(tpoint) * tstep;
        values = stcData.col(tpoint);
    } else if (!readWFile(wFile, values, vertices)) {
        return parser.fail("format", std::format("Cannot read a complete W file from {}.", wFile));
    }
    if (values.size() != vertices.size() || !values.allFinite())
        return parser.fail("format", "Expected a finite value at each grid vertex.");

    std::vector<float> voxels(static_cast<std::size_t>(space.np), 0.f);
    std::vector<bool> used(voxels.size());
    int nonzero = 0;
    int peak = -1;
    for (int i = 0; i < vertices.size(); ++i) {
        const int v = vertices(i);
        if (v < 0 || v >= space.np || used[v] || !space.inuse(v))
            return parser.fail("format", std::format("Expected a unique active grid vertex, got {}. Check --src.", v));
        if (!space.rr.row(v).allFinite())
            return parser.fail("format", std::format("Missing MRI coordinates for vertex {}.", v));
        if (formatName != "text") {
            if (!space.voxel_surf_RAS_t)
                return parser.fail("format", "Missing volume grid transform.");
            const auto& grid = space.voxel_surf_RAS_t->trans;
            const int x = v % dims[0], y = (v / dims[0]) % dims[1], z = v / dims[0] / dims[1];
            const Vec3<double> expected = transform_point(matrix_cast<double>(grid), {static_cast<double>(x), static_cast<double>(y), static_cast<double>(z)});
            for (int axis = 0; axis < 3; ++axis) {
                const double position = expected[static_cast<std::size_t>(axis)];
                if (std::abs(position - space.rr(v, axis)) > 1e-6)
                    return parser.fail("format", std::format("Grid and MRI coordinates differ for vertex {}.", v));
            }
        }
        used[v] = true;
        voxels[v] = static_cast<float>(values(i));
        if (voxels[v] != 0.f) {
            ++nonzero;
            if (peak < 0 || std::abs(voxels[v]) > std::abs(voxels[peak]))
                peak = v;
        }
    }
    if (peak < 0)
        return parser.fail("format", "No matching non-zero source data at the requested time point.");

    if (formatName == "text") {
        std::ofstream out(outPath);
        if (!out)
            return parser.fail("io", std::format("Cannot write output file: {}", outFile));
        out << "# MNE volume data overlay: vertex x_m y_m z_m value (surface RAS)\n";
        out << "# Source space: " << srcFile << "\n# Vertices: " << space.np << "\n# Non-zero: " << nonzero << "\n";
        for (int v = 0; v < space.np; ++v)
            if (voxels[v] != 0.f)
                out << std::format("{} {} {} {} {}\n", v, space.rr(v, 0), space.rr(v, 1), space.rr(v, 2), voxels[v]);
        out.close();
        if (!out)
            return parser.fail("io", std::format("Cannot finish writing {}.", outFile));
    } else {
        MemoryByteStream bytes;
        if (!encode_mgh(space, voxels, bytes))
            return parser.fail("format", "MGH export requires a regular grid and valid voxel-to-MRI and MRI-to-scanner transforms.");
        const auto written = write_file_bytes(outPath, bytes.data(), formatName == "mgz" ? Compression::Gzip : Compression::None);
        if (!written)
            return parser.fail(written.error());
    }
    Log::info("Wrote {} non-zero vertex values to {}", nonzero, outFile);
    JSONObject result{{"file", outFile},
                      {"format", formatName},
                      {"grid_shape", JSONArray{space.vol_dims[0], space.vol_dims[1], space.vol_dims[2]}},
                      {"input_vertices", static_cast<int>(vertices.size())},
                      {"nonzero_vertices", nonzero},
                      {"fiff_coord_frame", space.coord_frame},
                      {"peak_vertex", peak},
                      {"peak_position_m", JSONArray{space.rr(peak, 0), space.rr(peak, 1), space.rr(peak, 2)}},
                      {"peak_value", voxels[peak]},
                      {"time_index", tpoint}};
    if (!stcFile.empty())
        result["time_s"] = sampleTime;
    parser.print_result(result);
    return 0;
}
