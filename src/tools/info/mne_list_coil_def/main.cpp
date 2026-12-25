//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     2005
 * @brief    List all available coil definitions from a coil definition file.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/fwd/fwd.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <memory>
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

static const char* coilClassName(int coilClass)
{
    switch (coilClass) {
        case FWD_COILC_MAG:
            return "MAG";
        case FWD_COILC_AXIAL_GRAD:
            return "AXIAL_GRAD";
        case FWD_COILC_PLANAR_GRAD:
            return "PLANAR_GRAD";
        case FWD_COILC_AXIAL_GRAD2:
            return "AXIAL_GRAD2";
        case FWD_COILC_EEG:
            return "EEG";
        default:
            return "UNKNOWN";
    }
}

//=============================================================================================================

static const char* accuracyName(int acc)
{
    switch (acc) {
        case FWD_COIL_ACCURACY_POINT:
            return "point";
        case FWD_COIL_ACCURACY_NORMAL:
            return "normal";
        case FWD_COIL_ACCURACY_ACCURATE:
            return "accurate";
        default:
            return "unknown";
    }
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("List all available coil definitions.\n\nReads a coil definition file and prints a table of coil types.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"coildef"}, "Custom coil definition file (optional).", "name", {}, CommandLineValueInfo::input_file()});
    const JSONObject coilSchema{{"type", "object"},
                                {"properties",
                                 JSONObject{{"type", JSONObject{{"type", "integer"}, {"description", "Coil type id."}}},
                                            {"class", JSONObject{{"type", "string"}, {"enum", JSONArray{"MAG", "AXIAL_GRAD", "PLANAR_GRAD", "AXIAL_GRAD2", "EEG", "UNKNOWN"}}}},
                                            {"accuracy", JSONObject{{"type", "string"}, {"enum", JSONArray{"point", "normal", "accurate", "unknown"}}}},
                                            {"points", JSONObject{{"type", "integer"}, {"description", "Integration points."}}},
                                            {"size", JSONObject{{"type", "number"}, {"x-unit", "m"}}},
                                            {"base", JSONObject{{"type", "number"}, {"x-unit", "m"}, {"description", "Baseline of a gradiometer."}}},
                                            {"description", JSONObject{{"type", "string"}}}}}};
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties", JSONObject{{"file", JSONObject{{"type", "string"}}}, {"coils", JSONObject{{"type", "array"}, {"items", coilSchema}}}}},
                                      {"required", JSONArray{"file", "coils"}}});
    parser.set_effects({"observe"});
    parser.process(argc, argv, "mne_list_coil_def", PROGRAM_VERSION);

    std::string coildefName = parser.value("coildef");

    // If no custom file, use the default coil_def.dat location
    if (coildefName.empty()) {
        // Try standard locations
        const std::string appDir = utf8_from_path(executable_dir());
        const StringList searchPaths = {utf8_from_path(resource_path("general/coilDefinitions/coil_def.dat")),
                                        appDir + "/../resources/coil_def.dat",
                                        appDir + "/resources/coil_def.dat",
                                        appDir + "/coil_def.dat"};

        for (const std::string& path : searchPaths) {
            std::error_code ec;
            if (std::filesystem::exists(path_from_utf8(path), ec)) {
                coildefName = path;
                break;
            }
        }

        if (coildefName.empty()) {
            return parser.fail("not_found", "No coil definition file found.", "Use --coildef to specify one.");
        }
    }

    Log::info("Reading coil definitions from: {}", coildefName);

    std::unique_ptr<SensorCoilSet> coilSet = SensorCoilSet::read_coil_defs(path_from_utf8(coildefName));
    if (!coilSet) {
        return parser.fail("format", std::format("Cannot read coil definitions from: {}", coildefName));
    }

    int ncoils = coilSet->ncoil();
    Log::info("Read {} coil definitions.\n", ncoils);

    // Print header
    Log::info("{:<8} {:<14} {:<10} {:<6} {:<10} {}", "Type", "Class", "Accuracy", "NP", "Size(m)", "Description");
    Log::info("{:<8} {:<14} {:<10} {:<6} {:<10} {}", "--------", "--------------", "----------", "------", "----------", "--------------------");

    JSONArray coils;
    for (int k = 0; k < ncoils; ++k) {
        const SensorCoil& coil = *(coilSet->coils[k]);
        Log::info("{:<8} {:<14} {:<10} {:<6} {:<10.4f} {}", coil.type, coilClassName(coil.coil_class), accuracyName(coil.accuracy), coil.np, coil.size, coil.desc);
        coils.append(JSONObject{{"type", coil.type},
                                {"class", coilClassName(coil.coil_class)},
                                {"accuracy", accuracyName(coil.accuracy)},
                                {"points", coil.np},
                                {"size", static_cast<double>(coil.size)},
                                {"base", static_cast<double>(coil.base)},
                                {"description", coil.desc}});
    }
    parser.print_result(JSONObject{{"file", coildefName}, {"coils", coils}});

    return 0;
}
