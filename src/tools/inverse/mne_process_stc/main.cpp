//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     2001
 * @brief    Process STC files: scale, export to ASCII, copy.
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
#include <cstddef>
#include <format>
#include <fstream>
#include <optional>
#include <utility>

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
    CommandLineParser parser("Process STC files: scale, export to ASCII, copy.");
    parser.add_help_option();
    parser.add_version_option();

    parser.add_option({{"in"}, "Input STC file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"out"}, "Output binary STC file.", "file", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"outasc"}, "Output ASCII file.", "file", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"scaleby"}, "Multiply values by this factor.", "factor", {}, CommandLineValueInfo::number()});
    parser.add_option({{"scaleto"}, "Scale the absolute peak to this nonnegative value.", "value", {}, CommandLineValueInfo::number(0)});

    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"files", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}, {"minItems", 1}}},
                                                  {"peak_abs", JSONObject{{"type", "number"}}},
                                                  {"normalized", JSONObject{{"type", "boolean"}}},
                                                  {"vertices", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"tmin_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}},
                                                  {"tstep_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}}}},
                                      {"required", JSONArray{"files", "peak_abs", "normalized", "vertices", "samples", "tmin_s", "tstep_s"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_process_stc", PROGRAM_VERSION);

    if (!parser.is_set("in")) {
        return parser.fail("usage", "--in is required.");
    }

    if (!parser.is_set("out") && !parser.is_set("outasc")) {
        return parser.fail("usage", "At least one of --out or --outasc is required.");
    }

    //--- Read input STC ---
    auto read = SourceEstimate::read(path_from_utf8(parser.value("in")));
    if (!read) {
        return parser.fail(read.error());
    }
    SourceEstimate& stc = *read;
    if (stc.data.size() == 0 || !stc.data.allFinite() || !std::isfinite(stc.tmin) || !std::isfinite(stc.tstep) || stc.tstep <= 0)
        return parser.fail("format", std::format("Expected finite STC samples and a positive time step in {}.", parser.value("in")));

    JSONArray files;
    const auto input = path_from_utf8(parser.value("in"));
    const auto binary = path_from_utf8(parser.value("out"));
    const auto ascii = path_from_utf8(parser.value("outasc"));
    std::error_code fileError;
    if ((parser.is_set("out") && std::filesystem::equivalent(input, binary, fileError)) ||
        (parser.is_set("outasc") && std::filesystem::equivalent(input, ascii, fileError)) ||
        (parser.is_set("out") && parser.is_set("outasc") &&
         (std::filesystem::equivalent(binary, ascii, fileError) || std::filesystem::absolute(binary).lexically_normal() == std::filesystem::absolute(ascii).lexically_normal())))
        return parser.fail("usage", "Choose separate input, binary and ASCII files.");
    bool normalized = false;

    //--- Apply scaling ---
    if (parser.is_set("scaleby")) {
        const std::optional<double> factor = to_double(parser.value("scaleby"));
        if (!factor || !std::isfinite(*factor)) {
            return parser.fail("usage", std::format("Invalid --scaleby value: {}", parser.value("scaleby")));
        }
        stc.data *= *factor;
        Log::info("Scaled data by factor {}", *factor);
    }

    if (parser.is_set("scaleto")) {
        const std::optional<double> target = to_double(parser.value("scaleto"));
        if (!target || !std::isfinite(*target) || *target < 0) {
            return parser.fail("usage", std::format("Invalid --scaleto value: {}", parser.value("scaleto")));
        }
        double maxVal = stc.data.array().abs().maxCoeff();
        if (maxVal == 0.0) {
            Log::warning("Data maximum is zero — cannot scale to target.");
        } else {
            stc.data /= maxVal;
            stc.data *= *target;
            normalized = true;
            Log::info("Scaled data so max = {}", *target);
        }
    }

    if (!stc.data.allFinite() || (parser.is_set("out") && stc.data.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max()))
        return parser.fail("computation", "Scaled values exceed the output floating-point range.");
    //--- Write binary STC ---
    if (parser.is_set("out")) {
        if (auto written = stc.write(binary); !written)
            return parser.fail(written.error());
        files.push_back(parser.value("out"));
        Log::info("Wrote binary STC: {}", parser.value("out"));
    }

    //--- Write ASCII ---
    if (parser.is_set("outasc")) {
        std::ofstream ascFile(path_from_utf8(parser.value("outasc")));
        if (!ascFile) {
            return parser.fail("io", std::format("Cannot open ASCII output file: {}", parser.value("outasc")));
        }
        for (std::ptrdiff_t v = 0; v < stc.data.rows(); ++v) {
            for (std::ptrdiff_t t = 0; t < stc.data.cols(); ++t) {
                ascFile << std::format("{} {} {:.17g}\n", stc.vertices[static_cast<std::size_t>(v)], t, stc.data(v, t));
            }
        }
        ascFile.close();
        if (!ascFile)
            return parser.fail("io", std::format("Failed to finish writing {}.", parser.value("outasc")));
        files.push_back(parser.value("outasc"));
        Log::info("Wrote ASCII file: {}", parser.value("outasc"));
    }

    parser.print_result(JSONObject{{"files", std::move(files)},
                                   {"peak_abs", stc.data.cwiseAbs().maxCoeff()},
                                   {"normalized", normalized},
                                   {"vertices", static_cast<int>(stc.vertices.size())},
                                   {"samples", static_cast<int>(stc.data.cols())},
                                   {"tmin_s", stc.tmin},
                                   {"tstep_s", stc.tstep}});
    return 0;
}
