//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     2002
 * @brief    Compute a weighted average of STC source estimate files.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/inv/inv.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <limits>
#include <cmath>
#include <fstream>
#include <format>
#include <string>
#include <utility>
#include <vector>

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
    CommandLineParser parser("Compute a weighted average of STC source estimate files.");
    parser.add_help_option();
    parser.add_version_option();

    parser.add_option({{"desc"}, "Description file listing <weight> <stc-path> pairs (one per line).", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"out"}, "Output STC file path.", "file", {}, CommandLineValueInfo::output_file(true)});

    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"inputs", JSONObject{{"type", "integer"}}},
                                                  {"weight_sum", JSONObject{{"type", "number"}}},
                                                  {"vertices", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"tmin_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}},
                                                  {"tstep_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}}}},
                                      {"required", JSONArray{"file", "inputs", "weight_sum", "vertices", "samples", "tmin_s", "tstep_s"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_average_estimates", PROGRAM_VERSION);

    if (!parser.is_set("desc") || !parser.is_set("out")) {
        return parser.fail("usage", "Both --desc and --out are required.");
    }

    //--- Parse description file ---
    std::ifstream descFile(path_from_utf8(parser.value("desc")));
    if (!descFile) {
        return parser.fail("io", std::format("Cannot open description file: {}", parser.value("desc")));
    }

    std::vector<std::pair<double, std::string>> entries;
    std::string rawLine;
    int lineNum = 0;
    while (std::getline(descFile, rawLine)) {
        ++lineNum;
        const std::string_view line = trimmed(rawLine);
        if (line.empty() || line.starts_with('#'))
            continue;

        const std::vector<std::string_view> parts = split_whitespace(line);
        if (parts.size() < 2) {
            return parser.fail("usage", std::format("Invalid line {} in description file (expected: <weight> <path>).", lineNum));
        }

        const std::optional<double> weight = to_double(parts[0]);
        if (!weight || !std::isfinite(*weight)) {
            return parser.fail("usage", std::format("Invalid weight on line {} : {}", lineNum, parts[0]));
        }
        // Preserve spaces in paths, including absolute paths on Windows.
        entries.emplace_back(*weight, std::string(trimmed(line.substr(parts[0].size()))));
    }
    if (descFile.bad())
        return parser.fail("io", std::format("Cannot finish reading {}.", parser.value("desc")));
    descFile.close();

    if (entries.empty()) {
        return parser.fail("usage", "Description file contains no entries.");
    }

    //--- Read STCs and compute weighted average ---
    SourceEstimate result;
    double weightSum = 0.0;
    double totalMagnitude = 0.0;
    const auto output = path_from_utf8(parser.value("out"));
    std::error_code fileError;
    if (std::filesystem::equivalent(output, path_from_utf8(parser.value("desc")), fileError))
        return parser.fail("usage", "Choose a separate output file to preserve the description.");
    std::string hemisphere;

    for (std::size_t i = 0; i < entries.size(); ++i) {
        const double w = entries[i].first;
        const std::string& path = entries[i].second;

        const auto input = path_from_utf8(path);
        if (std::filesystem::equivalent(input, output, fileError))
            return parser.fail("usage", "Choose a separate output file to preserve the input estimates.");
        const std::string side = path.ends_with("-lh.stc") ? "lh" : path.ends_with("-rh.stc") ? "rh"
                                                                                              : "";
        if (!side.empty()) {
            if (!hemisphere.empty() && side != hemisphere)
                return parser.fail("format", "Cannot average estimates from different hemispheres.");
            hemisphere = side;
        }
        auto read = SourceEstimate::read(input);
        if (!read) {
            return parser.fail(read.error());
        }
        const SourceEstimate& stc = *read;
        if (stc.data.size() == 0 || !stc.data.allFinite() || !std::isfinite(stc.tmin) || !std::isfinite(stc.tstep) || stc.tstep <= 0)
            return parser.fail("format", std::format("Expected finite STC samples and a positive time step in {}.", path));


        if (i == 0) {
            result = stc;
            result.data = w * stc.data;
        } else {
            if (stc.data.rows() != result.data.rows() || stc.data.cols() != result.data.cols()) {
                return parser.fail("format", std::format("STC dimension mismatch in file: {}", path));
            }
            if (stc.vertices != result.vertices)
                return parser.fail("format", std::format("STC vertex order mismatch in {}. Align estimates to the same source space.", path));
            if (stc.tmin != result.tmin || stc.tstep != result.tstep)
                return parser.fail("format", std::format("STC time axis mismatch in {}. Align the first sample and sampling interval.", path));
            result.data += w * stc.data;
        }
        weightSum += w;
        totalMagnitude += std::abs(w);
    }

    if (!std::isfinite(weightSum))
        return parser.fail("computation", "The weight sum exceeds the numeric range.");
    if (std::abs(weightSum) <= 1e-12 * totalMagnitude) {
        return parser.fail("usage", "Total weight is zero — cannot normalize.");
    }

    result.data /= weightSum;

    //--- Write output ---
    if (!result.data.allFinite() || result.data.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max())
        return parser.fail("computation", "Weighted values exceed the STC floating-point range.");
    if (auto written = result.write(output); !written)
        return parser.fail(written.error());

    Log::info("Averaged {} STC files -> {}", entries.size(), parser.value("out"));
    parser.print_result(JSONObject{{"file", parser.value("out")},
                                   {"inputs", static_cast<int>(entries.size())},
                                   {"weight_sum", weightSum},
                                   {"vertices", static_cast<int>(result.vertices.size())},
                                   {"samples", static_cast<int>(result.data.cols())},
                                   {"tmin_s", result.tmin},
                                   {"tstep_s", result.tstep}});
    return 0;
}
