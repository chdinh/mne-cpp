//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     2003
 * @brief    Create a uniform STC where every vertex has the same value.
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

#include <filesystem>
#include <limits>
#include <format>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Create a uniform STC where every vertex has the same value.");
    parser.add_help_option();
    parser.add_version_option();

    parser.add_option({{"src"}, "Source space FIFF file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"val"}, "Uniform value for all vertices (default: 1.0).", "value", "1.0", CommandLineValueInfo::number()});
    parser.add_option({{"out"}, "Output STC file path.", "file", {}, CommandLineValueInfo::output_file(true)});

    parser.add_option({{"hemi"}, "Write only one hemisphere (default: all source spaces in input order).", "hemi", {}, CommandLineValueInfo{.type = CommandLineType::String, .choices = {"lh", "rh"}}});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"value", JSONObject{{"type", "number"}}},
                                                  {"hemisphere", JSONObject{{"type", "string"}}},
                                                  {"vertices", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"tmin_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}},
                                                  {"tstep_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}}}},
                                      {"required", JSONArray{"file", "value", "hemisphere", "vertices", "samples", "tmin_s", "tstep_s"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_make_uniform_stc", PROGRAM_VERSION);

    if (!parser.is_set("src") || !parser.is_set("out")) {
        return parser.fail("usage", "Both --src and --out are required.");
    }

    const std::optional<double> val = to_double(parser.value("val"));
    if (!val || !std::isfinite(*val) || std::abs(*val) > std::numeric_limits<float>::max()) {
        return parser.fail("usage", std::format("Invalid --val value: {}", parser.value("val")));
    }
    const double uniformVal = *val;

    //--- Read source space ---
    auto read = SourceSpaces::read(path_from_utf8(parser.value("src")));
    if (!read) {
        return parser.fail(read.error());
    }
    const SourceSpaces& srcSpaces = *read;

    //--- Collect in-use vertices from all hemispheres ---
    const std::string hemi = parser.value("hemi");
    if (!hemi.empty() && hemi != "lh" && hemi != "rh")
        return parser.fail("usage", "Use --hemi lh or --hemi rh.");
    std::vector<VertexIndex> allVertices;
    for (int i = 0; i < srcSpaces.size(); ++i) {
        const auto& space = srcSpaces[i];
        if (!hemi.empty() && space.id != (hemi == "lh" ? FIFFV_MNE_SURF_LEFT_HEMI : FIFFV_MNE_SURF_RIGHT_HEMI))
            continue;
        if (space.inuse.size() != space.np || std::ssize(space.vertno) != space.nuse || (space.inuse.array() == 1).count() != space.nuse)
            return parser.fail("format", "Source selection does not match the number of active vertices.");
        allVertices.insert(allVertices.end(), space.vertno.begin(), space.vertno.end());
    }
    const auto totalVerts = static_cast<int>(allVertices.size());

    if (totalVerts == 0) {
        return parser.fail("format", "No in-use vertices found in source space.");
    }

    //--- Build uniform source estimate (single time point) ---
    MatrixXd data = MatrixXd::Constant(totalVerts, 1, uniformVal);
    float tmin = 0.0f;
    float tstep = 1.0f;

    SourceEstimate stc(data, std::move(allVertices), tmin, tstep);

    //--- Write output ---
    std::error_code fileError;
    const auto output = path_from_utf8(parser.value("out"));
    if (std::filesystem::equivalent(output, path_from_utf8(parser.value("src")), fileError))
        return parser.fail("usage", "Choose a separate output file to preserve the source space.");
    if (auto written = stc.write(output); !written)
        return parser.fail(written.error());

    Log::info("Created uniform STC with {} vertices, value = {} -> {}", totalVerts, uniformVal, parser.value("out"));
    parser.print_result(JSONObject{{"file", parser.value("out")},
                                   {"value", static_cast<float>(uniformVal)},
                                   {"hemisphere", hemi.empty() ? "all" : hemi},
                                   {"vertices", static_cast<int>(stc.vertices.size())},
                                   {"samples", static_cast<int>(stc.data.cols())},
                                   {"tmin_s", stc.tmin},
                                   {"tstep_s", stc.tstep}});
    return 0;
}
