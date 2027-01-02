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
 * @brief    Compute sensitivity maps from a forward solution using SVD of the gain matrix.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/fwd/fwd.h>
#include <mne/math/math.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>
#include <vector>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Compute sensitivity maps from forward solution gain matrix.");
    parser.add_help_option();
    parser.add_version_option();

    parser.add_option({{"fwd"}, "Forward solution FIFF file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"out"}, "Output sensitivity map (text format).", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_option({{"method"}, "Method: 'norm' (column norms) or 'svd' (leading singular value).", "name", "norm", CommandLineValueInfo{.type = CommandLineType::String, .choices = {"norm", "svd"}}});

    parser.add_option({{"ch-type"}, "Channel type (default: first available of grad, mag, eeg).", "type", {}, CommandLineValueInfo{.type = CommandLineType::String, .choices = {"grad", "mag", "eeg"}}});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"method", JSONObject{{"type", "string"}}},
                                                  {"channel_type", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"sources", JSONObject{{"type", "integer"}}},
                                                  {"peak_source", JSONObject{{"type", "integer"}}},
                                                  {"peak_vertex", JSONObject{{"type", "integer"}}},
                                                  {"fiff_coord_frame", JSONObject{{"type", "integer"}}},
                                                  {"peak_position_m", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 3}, {"maxItems", 3}, {"x-unit", "m"}}}}},
                                      {"required", JSONArray{"file", "method", "channel_type", "channels", "sources", "peak_source", "peak_vertex", "fiff_coord_frame", "peak_position_m"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_sensitivity_map", PROGRAM_VERSION);

    const std::string fwdFile = parser.value("fwd");
    const std::string outFile = parser.value("out");
    const std::string method = to_lower(parser.value("method"));

    if (fwdFile.empty()) {
        return parser.fail("usage", "--fwd is required.");
    }
    if (outFile.empty()) {
        return parser.fail("usage", "--out is required.");
    }

    // Load forward solution
    auto fwdRead = Forward::read(path_from_utf8(fwdFile));
    if (!fwdRead) {
        return parser.fail(fwdRead.error());
    }
    Forward& fwd = *fwdRead;

    const auto& gain = fwd.sol.data;
    const int nSourcePoints = fwd.nsource;
    const std::size_t directions = fwd.isFixedOrient() ? 1 : 3;
    const auto allVertices = fwd.src.all_vertices();
    if (nSourcePoints <= 0 || std::ssize(allVertices) != nSourcePoints || fwd.source_rr.rows() != nSourcePoints ||
        !fwd.source_rr.allFinite() || static_cast<std::size_t>(static_cast<Eigen::Index>(gain.extent(1))) != directions * static_cast<std::size_t>(nSourcePoints) ||
        std::ssize(fwd.sol.row_names) != static_cast<Eigen::Index>(gain.extent(0)) || !Eigen::Map<const Eigen::MatrixXd>(gain.data_handle(), static_cast<Eigen::Index>(gain.extent(0)), static_cast<Eigen::Index>(gain.extent(1))).allFinite())
        return parser.fail("format", "Forward gain, channel names and source geometry must agree.");
    if (method != "norm" && method != "svd")
        return parser.fail("usage", std::format("Unknown method: {} (use 'norm' or 'svd')", method));

    // Do not mix T, T/m and V in one norm. Select by channel name, not row number in Info.
    std::string kind = parser.value("ch-type");
    std::vector<int> rows;
    for (const std::string candidate : {"grad", "mag", "eeg"}) {
        if (!kind.empty() && candidate != kind)
            continue;
        for (int i = 0; i < static_cast<Eigen::Index>(gain.extent(0)); ++i) {
            const auto& name = fwd.sol.row_names[i];
            const int channel = fwd.info.channelIndex(name);
            if (channel < 0)
                return parser.fail("format", std::format("Cannot identify forward channel {}.", name));
            if (fwd.info.channel_type(channel) == candidate)
                rows.push_back(i);
        }
        if (!rows.empty()) {
            kind = candidate;
            break;
        }
    }
    if (rows.empty())
        return parser.fail("format", "No channels of the requested type in this forward model. Select --ch-type grad, mag or eeg.");
    Log::info("Using {} {} channels for {} sources", rows.size(), kind, nSourcePoints);
    std::vector<double> sensitivity(nSourcePoints);
    const auto rank = std::min(directions, rows.size());
    Matrix<double> block(rows.size(), directions), left(rows.size(), rank), right(rank, directions);
    Vector<double> singular(rank);
    for (int s = 0; s < nSourcePoints; ++s) {
        double energy = 0;
        for (std::size_t k = 0; k < directions; ++k)
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const double value = gain[rows[i], directions * s + k];
                block[i, k] = value;
                energy += value * value;
            }
        if (method == "svd" && directions > 1) {
            if (!linalg::svd(block.view(), left.view(), singular.view(), right.view()))
                return parser.fail("computation", std::format("SVD failed at source {}.", s));
            sensitivity[s] = singular[0];
        } else {
            sensitivity[s] = std::sqrt(energy);
        }
    }
    const int peak = static_cast<int>(std::ranges::max_element(sensitivity) - sensitivity.begin());
    const double scale = sensitivity[peak];
    if (!std::isfinite(scale) || scale <= 0)
        return parser.fail("computation", "Cannot normalize a zero or non-finite sensitivity map.");
    for (double& value : sensitivity)
        value /= scale;
    std::error_code fileError;
    if (std::filesystem::equivalent(path_from_utf8(fwdFile), path_from_utf8(outFile), fileError))
        return parser.fail("usage", "Choose a separate output path to preserve the forward model.");

    // Write output
    std::ofstream out(path_from_utf8(outFile));
    if (!out) {
        return parser.fail("io", std::format("Cannot write: {}", outFile));
    }
    out << "# Sensitivity map (" << method << " method)\n";
    out << "# " << nSourcePoints << " sources\n";
    for (int s = 0; s < nSourcePoints; ++s)
        out << std::format("{} {:.10g}\n", s, sensitivity[s]);
    out.close();
    if (!out)
        return parser.fail("io", std::format("Cannot finish writing {}.", outFile));

    Log::info("Written sensitivity map to: {}", outFile);
    parser.print_result(JSONObject{{"file", outFile},
                                   {"method", method},
                                   {"channel_type", kind},
                                   {"channels", static_cast<int>(rows.size())},
                                   {"sources", nSourcePoints},
                                   {"peak_source", peak},
                                   {"peak_vertex", allVertices[peak].value()},
                                   {"fiff_coord_frame", fwd.coord_frame},
                                   {"peak_position_m", JSONArray{fwd.source_rr(peak, 0), fwd.source_rr(peak, 1), fwd.source_rr(peak, 2)}}});
    return 0;
}
