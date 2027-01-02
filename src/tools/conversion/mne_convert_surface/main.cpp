//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2001
 * @brief    Implements mne_convert_surface: convert between surface file formats.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/fs/fs.h>
#include <mne/fwd/fwd.h>
#include <mne/io/io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <ostream>
#include <print>
#include <string>
#include <string_view>
#include <vector>
#include <utility>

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
// FORWARD DECLARATIONS
//=============================================================================================================

enum SurfaceFormat
{
    FORMAT_UNKNOWN = 0,
    FORMAT_FIF,
    FORMAT_TRI,
    FORMAT_FREESURFER,
    FORMAT_SMF
};

static SurfaceFormat detectFormat(const std::string& filename);
static bool readTriFile(const std::string& filename, MatrixX3f& rr, MatrixX3i& tris);
static bool writeTriFile(const std::string& filename, const MatrixX3f& rr, const MatrixX3i& tris);
static bool readSmfFile(const std::string& filename, MatrixX3f& rr, MatrixX3i& tris);
static bool writeSmfFile(const std::string& filename, const MatrixX3f& rr, const MatrixX3i& tris);
static bool readFifSurface(const std::string& filename, MatrixX3f& rr, MatrixX3i& tris, int* frame = nullptr, int* id = nullptr);
static bool writeFifSurface(const std::string& filename, const MatrixX3f& rr, const MatrixX3i& tris, int surfId, int frame = FIFFV_COORD_MRI);

//=============================================================================================================

static SurfaceFormat detectFormat(const std::string& filename)
{
    if (filename.ends_with(".fif"))
        return FORMAT_FIF;
    if (filename.ends_with(".tri"))
        return FORMAT_TRI;
    if (filename.ends_with(".smf"))
        return FORMAT_SMF;
    // FreeSurfer surfaces typically have no extension or are named like lh.white, rh.pial
    const std::string base = mne::utf8_from_path(mne::path_from_utf8(filename).filename());
    if (base.ends_with(".surf") || base.starts_with("lh.") || base.starts_with("rh."))
        return FORMAT_FREESURFER;
    return FORMAT_UNKNOWN;
}

//=============================================================================================================

/**
 * Reads whitespace-separated numbers from a text file; non-numeric coordinates never silently become zeros.
 */
class SurfNumberReader
{
public:
    explicit SurfNumberReader(std::istream& in)
    : m_text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>())
    {
    }

    SurfNumberReader& operator>>(int& value)
    {
        value = mne::to_int(nextToken()).value_or(0);
        return *this;
    }

    SurfNumberReader& operator>>(float& value)
    {
        value = static_cast<float>(mne::to_double(nextToken()).value_or(std::numeric_limits<float>::quiet_NaN()));
        return *this;
    }

    bool can_read_rows(int count) const
    {
        return count > 0 && static_cast<std::size_t>(count) <= (m_text.size() - m_pos) / 8;
    }

private:
    static bool isSpace(char c)
    {
        return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
    }

    std::string_view nextToken()
    {
        while (m_pos < m_text.size() && isSpace(m_text[m_pos]))
            ++m_pos;
        const std::size_t start = m_pos;
        while (m_pos < m_text.size() && !isSpace(m_text[m_pos]))
            ++m_pos;
        return std::string_view(m_text).substr(start, m_pos - start);
    }

    std::string m_text;
    std::size_t m_pos = 0;
};

//=============================================================================================================

/** Enough precision to round-trip all stored single-precision coordinates. */
static std::string surfFormatReal(float value)
{
    return mne::format_number(static_cast<double>(value), 'g', std::numeric_limits<float>::max_digits10);
}

//=============================================================================================================

static bool readTriFile(const std::string& filename, MatrixX3f& rr, MatrixX3i& tris)
{
    std::ifstream file(mne::path_from_utf8(filename));
    if (!file) {
        Log::critical("Cannot open tri file: {}", filename);
        return false;
    }
    SurfNumberReader in(file);
    int nvert = 0;
    in >> nvert;
    if (!in.can_read_rows(nvert)) {
        Log::critical("Invalid vertex count in tri file");
        return false;
    }
    rr.resize(nvert, 3);
    for (int i = 0; i < nvert; i++) {
        int idx;
        float x, y, z;
        in >> idx >> x >> y >> z;
        if (idx != i + 1 || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            return false;
        rr(i, 0) = x;
        rr(i, 1) = y;
        rr(i, 2) = z;
    }
    int ntri = 0;
    in >> ntri;
    if (!in.can_read_rows(ntri)) {
        Log::critical("Invalid triangle count in tri file");
        return false;
    }
    tris.resize(ntri, 3);
    for (int i = 0; i < ntri; i++) {
        int idx, v0, v1, v2;
        in >> idx >> v0 >> v1 >> v2;
        if (idx != i + 1 || std::min({v0, v1, v2}) < 1 || std::max({v0, v1, v2}) > nvert)
            return false;
        tris(i, 0) = v0 - 1; // tri format is 1-based
        tris(i, 1) = v1 - 1;
        tris(i, 2) = v2 - 1;
    }
    return true;
}

//=============================================================================================================

static bool writeTriFile(const std::string& filename, const MatrixX3f& rr, const MatrixX3i& tris)
{
    std::ofstream out(mne::path_from_utf8(filename));
    if (!out) {
        Log::critical("Cannot write tri file: {}", filename);
        return false;
    }
    int nvert = static_cast<int>(rr.rows());
    int ntri = static_cast<int>(tris.rows());
    std::print(out, "{}\n", nvert);
    for (int i = 0; i < nvert; i++) {
        std::print(out, "{} {} {} {}\n", i + 1, surfFormatReal(rr(i, 0)), surfFormatReal(rr(i, 1)), surfFormatReal(rr(i, 2)));
    }
    std::print(out, "{}\n", ntri);
    for (int i = 0; i < ntri; i++) {
        std::print(out, "{} {} {} {}\n", i + 1, tris(i, 0) + 1, tris(i, 1) + 1, tris(i, 2) + 1);
    }
    out.close();
    return out.good();
}

//=============================================================================================================

static bool readSmfFile(const std::string& filename, MatrixX3f& rr, MatrixX3i& tris)
{
    std::ifstream in(mne::path_from_utf8(filename));
    if (!in) {
        Log::critical("Cannot open smf file: {}", filename);
        return false;
    }
    std::vector<Vector3f> verts;
    std::vector<Vector3i> faces;
    const auto toFloat = [](std::string_view text) {
        return static_cast<float>(mne::to_double(text).value_or(std::numeric_limits<float>::quiet_NaN()));
    };
    const auto toInt = [](std::string_view text) {
        return mne::to_int(text).value_or(0);
    };
    std::string rawLine;
    while (std::getline(in, rawLine)) {
        const std::string_view line = mne::trimmed(rawLine);
        if (line.empty() || line.starts_with('#'))
            continue;
        const std::vector<std::string_view> parts = mne::split_whitespace(line);
        if (parts[0] != "v" && parts[0] != "f")
            continue;
        if (parts.size() < 4 || (parts.size() > 4 && !parts[4].starts_with('#')))
            return false;
        if (parts[0] == "v") {
            verts.emplace_back(toFloat(parts[1]), toFloat(parts[2]), toFloat(parts[3]));
        } else if (parts[0] == "f") {
            const int a = toInt(parts[1]), b = toInt(parts[2]), c = toInt(parts[3]);
            if (std::min({a, b, c}) < 1)
                return false;
            faces.emplace_back(a - 1, b - 1, c - 1);
        }
    }
    if (verts.empty() || faces.empty() || in.bad())
        return false;
    rr.resize(std::ssize(verts), 3);
    for (int i = 0; i < std::ssize(verts); i++)
        rr.row(i) = verts[i].transpose();
    tris.resize(std::ssize(faces), 3);
    for (int i = 0; i < std::ssize(faces); i++)
        tris.row(i) = faces[i].transpose();
    return true;
}

//=============================================================================================================

static bool writeSmfFile(const std::string& filename, const MatrixX3f& rr, const MatrixX3i& tris)
{
    std::ofstream out(mne::path_from_utf8(filename));
    if (!out) {
        Log::critical("Cannot write smf file: {}", filename);
        return false;
    }
    std::print(out, "# SMF surface file\n");
    for (int i = 0; i < rr.rows(); i++) {
        std::print(out, "v {} {} {}\n", surfFormatReal(rr(i, 0)), surfFormatReal(rr(i, 1)), surfFormatReal(rr(i, 2)));
    }
    for (int i = 0; i < tris.rows(); i++) {
        std::print(out, "f {} {} {}\n", tris(i, 0) + 1, tris(i, 1) + 1, tris(i, 2) + 1);
    }
    out.close();
    return out.good();
}

//=============================================================================================================

static bool readFifSurface(const std::string& filename, MatrixX3f& rr, MatrixX3i& tris, int* frame, int* id)
{
    auto read = BEMSurfaceSet::read(mne::path_from_utf8(filename));
    if (!read) {
        Log::critical("{}", read.error().what());
        return false;
    }
    const BEMSurfaceSet& bem = *read;
    if (bem.empty())
        return false;
    if (frame)
        *frame = bem[0].coord_frame;
    if (id)
        *id = bem[0].id;
    // Take the first surface
    rr = bem[0].rr;
    tris = bem[0].itris;
    return true;
}

//=============================================================================================================

static bool writeFifSurface(const std::string& filename, const MatrixX3f& rr, const MatrixX3i& tris, int surfId, int frame)
{
    auto stream = FIFFStream::start_file(mne::path_from_utf8(filename));
    if (!stream) {
        Log::critical("Cannot create FIF file: {}", filename);
        return false;
    }
    stream->start_block(FIFFB_BEM);
    stream->start_block(FIFFB_BEM_SURF);

    fiff_int_t val;

    // Surface ID
    val = surfId;
    stream->write_int(FIFF_BEM_SURF_ID, &val);

    // The geometry is never transformed between coordinate frames.
    val = frame;
    stream->write_int(FIFF_BEM_COORD_FRAME, &val);

    // Number of vertices
    val = static_cast<fiff_int_t>(rr.rows());
    stream->write_int(FIFF_BEM_SURF_NNODE, &val);

    // Number of triangles
    val = static_cast<fiff_int_t>(tris.rows());
    stream->write_int(FIFF_BEM_SURF_NTRI, &val);

    // Vertices
    {
        const Eigen::MatrixXf value = rr;
        stream->write_float_matrix(FIFF_BEM_SURF_NODES, mne::MatrixView<const float>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }

    // Triangles (1-based in FIFF)
    MatrixXi tris1 = tris.array() + 1;
    {
        const Eigen::MatrixXi value = tris1;
        stream->write_int_matrix(FIFF_BEM_SURF_TRIANGLES, mne::MatrixView<const int>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }

    // Normals
    MatrixX3f nn = FreeSurferSurface::compute_normals(rr, tris);
    {
        const Eigen::MatrixXf value = nn;
        stream->write_float_matrix(FIFF_BEM_SURF_NORMALS, mne::MatrixView<const float>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }

    stream->end_block(FIFFB_BEM_SURF);
    stream->end_block(FIFFB_BEM);
    stream->end_file();
    return true;
}

//=============================================================================================================

/** FreeSurfer triangle format uses big-endian XYZ in mm and zero-based faces. */
static bool write_freesurfer_geometry(const std::string& file, const MatrixX3f& rr, const MatrixX3i& tris)
{
    auto stream = FileByteStream::open(path_from_utf8(file), FileByteStream::Mode::Write);
    constexpr std::string_view header = "\xff\xff\xfe"
                                        "created by MNE-CPP\n\n";
    if (!stream || stream->write(header.data(), header.size()) != header.size() || !stream->write_big_endian(static_cast<std::int32_t>(rr.rows())) || !stream->write_big_endian(static_cast<std::int32_t>(tris.rows())))
        return false;
    std::vector<float> xyz(static_cast<std::size_t>(rr.size()));
    for (int i = 0; i < rr.rows(); ++i)
        for (int j = 0; j < 3; ++j)
            xyz[3 * static_cast<std::size_t>(i) + j] = rr(i, j) * 1000.0f;
    if (!stream->write_big_endian(xyz.data(), xyz.size()))
        return false;
    std::vector<std::int32_t> faces(static_cast<std::size_t>(tris.size()));
    for (int i = 0; i < tris.rows(); ++i)
        for (int j = 0; j < 3; ++j)
            faces[3 * static_cast<std::size_t>(i) + j] = tris(i, j);
    return stream->write_big_endian(faces.data(), faces.size()) && stream->flush();
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Convert between surface file formats (FreeSurfer, FIFF, tri, SMF).");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"surf"}, "Input FreeSurfer surface file.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"fif"}, "Input FIF surface file.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"tri"}, "Input ASCII tri format file.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"smf"}, "Input SMF format file.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"out"}, "Output file (format detected from extension).", "file", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"outtri"}, "Output as ASCII tri format.", "file", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"outfif"}, "Output as FIF format.", "file", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"outsurf"}, "Output as FreeSurfer surface format.", "file", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"outsmf"}, "Output as SMF format.", "file", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"surfid"}, "Surface ID for FIF output (4=head).", "id", "4", CommandLineValueInfo::integer()});
    parser.add_option({{"meters"}, "Input coordinates are in meters.", {}, {}});
    parser.add_option({{"millimeters"}, "Input coordinates are in millimeters.", {}, {}});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"format", JSONObject{{"type", "string"}}},
                                                  {"vertices", JSONObject{{"type", "integer"}}},
                                                  {"triangles", JSONObject{{"type", "integer"}}},
                                                  {"fiff_coord_frame", JSONObject{{"type", "integer"}}},
                                                  {"min_m", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 3}, {"maxItems", 3}, {"x-unit", "m"}}},
                                                  {"max_m", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 3}, {"maxItems", 3}, {"x-unit", "m"}}}}},
                                      {"required", JSONArray{"file", "format", "vertices", "triangles", "fiff_coord_frame", "min_m", "max_m"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_convert_surface", PROGRAM_VERSION);

    std::string inputFile;
    SurfaceFormat inputFormat = FORMAT_UNKNOWN;
    std::string outputFile;
    SurfaceFormat outputFormat = FORMAT_UNKNOWN;
    int frame = FIFFV_COORD_MRI;
    const auto id = mne::to_int(parser.value("surfid"));
    if (!id)
        return parser.fail("usage", "--surfid requires an integer.");
    int surfId = *id;
    if (parser.is_set("surf") + parser.is_set("tri") + parser.is_set("smf") + parser.is_set("fif") != 1)
        return parser.fail("usage", "Specify one input with --surf, --tri, --smf or --fif.");
    if (parser.is_set("out") + parser.is_set("outtri") + parser.is_set("outsmf") + parser.is_set("outfif") + parser.is_set("outsurf") != 1)
        return parser.fail("usage", "Specify one output with --out, --outtri, --outsmf, --outfif or --outsurf.");
    if (parser.is_set("meters") && parser.is_set("millimeters"))
        return parser.fail("usage", "Specify only one input unit.");

    float scaleFactor = 1.0f;
    bool scaleSet = false;

    if (parser.is_set("surf")) {
        inputFile = parser.value("surf");
        inputFormat = FORMAT_FREESURFER;
    } else if (parser.is_set("fif")) {
        inputFile = parser.value("fif");
        inputFormat = FORMAT_FIF;
    } else if (parser.is_set("tri")) {
        inputFile = parser.value("tri");
        inputFormat = FORMAT_TRI;
    } else if (parser.is_set("smf")) {
        inputFile = parser.value("smf");
        inputFormat = FORMAT_SMF;
    }

    if (parser.is_set("out")) {
        outputFile = parser.value("out");
        outputFormat = detectFormat(outputFile);
    } else if (parser.is_set("outtri")) {
        outputFile = parser.value("outtri");
        outputFormat = FORMAT_TRI;
    } else if (parser.is_set("outfif")) {
        outputFile = parser.value("outfif");
        outputFormat = FORMAT_FIF;
    } else if (parser.is_set("outsurf")) {
        outputFile = parser.value("outsurf");
        outputFormat = FORMAT_FREESURFER;
    } else if (parser.is_set("outsmf")) {
        outputFile = parser.value("outsmf");
        outputFormat = FORMAT_SMF;
    }

    if (parser.is_set("meters")) {
        scaleFactor = 1.0f;
        scaleSet = true;
    }
    if (parser.is_set("millimeters")) {
        if (inputFormat == FORMAT_FIF || inputFormat == FORMAT_FREESURFER)
            return parser.fail("usage", "Only text surfaces require a unit override. FIFF and FreeSurfer coordinates are decoded automatically.");
        scaleFactor = 0.001f;
        scaleSet = true;
    }

    if (inputFile.empty()) {
        return parser.fail("usage", "No input file specified.");
    }
    if (outputFile.empty()) {
        return parser.fail("usage", "No output file specified.");
    }
    if (outputFormat == FORMAT_UNKNOWN) {
        return parser.fail("usage", "Cannot determine output format. Use --outtri, --outfif, --outsurf, or --outsmf.");
    }

    std::error_code fileError;
    if (std::filesystem::equivalent(path_from_utf8(inputFile), path_from_utf8(outputFile), fileError))
        return parser.fail("usage", "Choose a different output path to preserve the input surface.");

    //
    // Read input surface
    //
    MatrixX3f rr;
    MatrixX3i tris;
    bool ok = false;

    switch (inputFormat) {
        case FORMAT_FIF:
            ok = readFifSurface(inputFile, rr, tris, &frame, parser.is_set("surfid") ? nullptr : &surfId);
            break;
        case FORMAT_TRI:
            ok = readTriFile(inputFile, rr, tris);
            if (ok && !scaleSet)
                scaleFactor = 0.001f; // tri files are typically in mm
            break;
        case FORMAT_FREESURFER: {
            auto surface = FreeSurferSurface::read_geometry(path_from_utf8(inputFile));
            if (!surface)
                return parser.fail(surface.error());
            rr = std::move(surface->rr);
            tris = std::move(surface->tris);
            ok = true;
            break;
        }
        case FORMAT_SMF:
            ok = readSmfFile(inputFile, rr, tris);
            if (ok && !scaleSet)
                scaleFactor = 0.001f; // smf files are typically in mm
            break;
        default:
            return parser.fail("usage", "Cannot determine input format. Use --surf, --fif, --tri, or --smf.");
    }

    if (!ok) {
        return parser.fail("format", std::format("Failed to read input surface {}.", inputFile));
    }

    Log::info("Read surface: {} vertices, {} triangles", static_cast<long>(rr.rows()), static_cast<long>(tris.rows()));

    // Apply scale factor to convert to meters (internal representation)
    if (scaleFactor != 1.0f) {
        rr *= scaleFactor;
    }

    //
    // Validate indices before computing normals or converting to one-based faces.
    if (rr.rows() < 3 || tris.rows() < 1 || !rr.allFinite() || rr.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max() / 1000.0f || tris.minCoeff() < 0 || tris.maxCoeff() >= rr.rows())
        return parser.fail("format", std::format("Invalid vertices or triangle indices in {}.", inputFile));
    for (int i = 0; i < tris.rows(); ++i) {
        const auto a = tris(i, 0), b = tris(i, 1), c = tris(i, 2);
        if (a == b || b == c || c == a)
            return parser.fail("format", std::format("Repeated vertex in triangle {} of {}.", i + 1, inputFile));
    }
    if (outputFormat == FORMAT_FREESURFER && frame != FIFFV_COORD_MRI)
        return parser.fail("format", "FreeSurfer output requires MRI surface RAS coordinates. Transform the surface first.");
    // Write output surface
    //
    switch (outputFormat) {
        case FORMAT_FIF:
            ok = writeFifSurface(outputFile, rr, tris, surfId, frame);
            break;
        case FORMAT_TRI:
            // tri format uses mm
            ok = writeTriFile(outputFile, rr * 1000.0f, tris);
            break;
        case FORMAT_FREESURFER:
            ok = write_freesurfer_geometry(outputFile, rr, tris);
            break;
        case FORMAT_SMF:
            // smf format uses mm
            ok = writeSmfFile(outputFile, rr * 1000.0f, tris);
            break;
        default:
            return parser.fail("usage", "Unknown output format.");
    }

    if (!ok) {
        return parser.fail("io", std::format("Failed to write output surface {}.", outputFile));
    }

    Log::info("Wrote surface to {}", outputFile);
    constexpr const char* formats[] = {"unknown", "fif", "tri", "freesurfer", "smf"};
    const auto minima = rr.colwise().minCoeff().eval();
    const auto maxima = rr.colwise().maxCoeff().eval();
    parser.print_result(JSONObject{{"file", outputFile},
                                   {"format", formats[outputFormat]},
                                   {"vertices", static_cast<int>(rr.rows())},
                                   {"triangles", static_cast<int>(tris.rows())},
                                   {"fiff_coord_frame", frame},
                                   {"min_m", JSONArray{minima[0], minima[1], minima[2]}},
                                   {"max_m", JSONArray{maxima[0], maxima[1], maxima[2]}}});
    return 0;
}
