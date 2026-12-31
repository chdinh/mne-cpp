//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     2009
 * @brief    Generate decimated scalp surfaces from BEM outer skin.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/fwd/fwd.h>
#include <mne/io/io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <utility>
#include <string>
#include <system_error>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

int main(int argc, char* argv[])
{
    CommandLineParser parser("Generate decimated scalp surfaces from BEM outer skin.\n\n"
                             "Reads a BEM file, finds the outer skin surface, and creates\n"
                             "decimated versions at the specified vertex counts.");
    parser.add_help_option();
    parser.add_version_option();

    parser.add_option({{"bem"}, "BEM file with outer skin surface.", "file", "", CommandLineValueInfo::input_file(true)});
    parser.add_option({{"out"}, "Output directory for decimated surfaces.", "dir", "", CommandLineValueInfo::output_file(true)});
    parser.add_option({{"grades"}, "Comma-separated target vertex counts (default: 2562,10242,40962).", "counts", "2562,10242,40962"});

    const JSONObject meshSchema{{"type", "object"}, {"properties", JSONObject{{"file", JSONObject{{"type", "string"}}}, {"requested", JSONObject{{"type", "integer"}}}, {"vertices", JSONObject{{"type", "integer"}}}, {"triangles", JSONObject{{"type", "integer"}}}}}, {"required", JSONArray{"file", "requested", "vertices", "triangles"}}};
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"files", JSONObject{{"type", "array"}, {"items", meshSchema}, {"minItems", 1}}},
                                                  {"input_vertices", JSONObject{{"type", "integer"}}},
                                                  {"fiff_coord_frame", JSONObject{{"type", "integer"}}},
                                                  {"surface_id", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"files", "input_vertices", "fiff_coord_frame", "surface_id"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_make_scalp_surfaces", PROGRAM_VERSION);

    const std::string bemFile = parser.value("bem");
    const std::string outDir = parser.value("out");
    const std::string gradesStr = parser.value("grades");

    if (bemFile.empty()) {
        return parser.fail("usage", "--bem is required.");
    }
    if (outDir.empty()) {
        return parser.fail("usage", "--out is required.");
    }

    // Parse grades
    std::vector<int> grades;
    for (const std::string& g : split(gradesStr, ',', true)) {
        const int val = to_int(g).value_or(0);
        if (val < 4 || std::ranges::find(grades, val) != grades.end())
            return parser.fail("usage", "--grades requires distinct vertex counts of at least four.");
        grades.push_back(val);
    }
    if (grades.empty()) {
        return parser.fail("usage", "No valid vertex counts specified.");
    }

    const std::filesystem::path bemPath = path_from_utf8(bemFile);
    std::error_code ec;
    auto input = BEMSurfaceSet::read(bemPath);
    if (!input)
        return parser.fail(input.error());
    const auto& bem = *input;
    const auto head = std::ranges::find(bem, FIFFV_BEM_SURF_ID_HEAD, &BEMSurface::id);
    if (head == bem.end())
        return parser.fail("format", "The BEM has no outer skin (surface ID 4). Supply a head surface.");
    const BEMSurface& skin = *head;
    Log::info("Using surface {}: {} vertices, {} triangles", head - bem.begin(), skin.np, skin.ntri);

    // Create output directory
    const std::filesystem::path outDirPath = path_from_utf8(outDir);
    std::filesystem::create_directories(outDirPath, ec);
    if (!std::filesystem::is_directory(outDirPath, ec)) {
        return parser.fail("io", std::format("Cannot create output directory: {}", outDir));
    }

    JSONArray files;
    // Generate decimated surfaces
    for (int targetVerts : grades) {
        Log::info("Decimating to {} vertices...", targetVerts);
        const std::vector<BEMSurface> surfaces =
            BEMSurface::makeScalpSurfaces(skin, {targetVerts});
        if (surfaces.empty()) {
            return parser.fail("computation", std::format("Could not decimate scalp surface to {} vertices.", targetVerts));
        }
        const BEMSurface& decimated = surfaces.front();

        // Write as FIFF BEM surface
        const std::filesystem::path outPath = outDirPath / std::format("scalp-{}.fif", targetVerts);

        if (std::filesystem::equivalent(outPath, bemPath, ec))
            return parser.fail("usage", "Select another directory to preserve the input BEM.");
        if (decimated.np != std::min(targetVerts, skin.np) || decimated.ntri <= 0 || !decimated.rr.allFinite() ||
            decimated.itris.minCoeff() < 0 || decimated.itris.maxCoeff() >= decimated.np)
            return parser.fail("computation", "The decimated scalp surface contains invalid geometry.");
        BEMSurfaceSet outBem;
        outBem.push_back(decimated);

        if (auto written = outBem.write(outPath); !written) {
            return parser.fail(written.error());
        }

        files.append(JSONObject{{"file", utf8_from_path(outPath)}, {"requested", targetVerts}, {"vertices", decimated.np}, {"triangles", decimated.ntri}});
        Log::info("  Written {} vertices, {} triangles to {}", decimated.np, decimated.ntri, utf8_from_path(outPath));
    }

    Log::info("Done.");
    parser.print_result(JSONObject{{"files", std::move(files)},
                                   {"input_vertices", skin.np},
                                   {"fiff_coord_frame", skin.coord_frame},
                                   {"surface_id", skin.id}});
    return 0;
}
