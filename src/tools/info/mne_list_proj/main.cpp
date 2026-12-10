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
 * @brief    List SSP projectors from a FIFF measurement file.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/io/io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>
#include <print>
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

static std::string projKindName(int kind)
{
    switch (kind) {
        case 1:
            return "Field";
        case 2:
            return "Fixed dipole";
        case 3:
            return "Rotating dipole";
        case 4:
            return "Homog. grad.";
        case 5:
            return "Homog. field";
        case FIFFV_MNE_PROJ_ITEM_EEG_AVREF:
            return "EEG avg ref";
        default:
            return std::format("Unknown ({})", kind);
    }
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("List SSP projectors from a FIFF file.\n\nReads measurement info and prints projector details.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"meas"}, "Measurement FIFF file.", "name", {}, CommandLineValueInfo::input_file(true)});
    const JSONObject projector{{"type", "object"},
                               {"properties",
                                JSONObject{{"index", JSONObject{{"type", "integer"}, {"description", "1-based position in the file."}}},
                                           {"kind", JSONObject{{"type", "integer"}}},
                                           {"kind_name", JSONObject{{"type", "string"}}},
                                           {"vectors", JSONObject{{"type", "integer"}, {"description", "Number of projection vectors."}}},
                                           {"channels", JSONObject{{"type", "integer"}, {"description", "Number of channels a vector spans."}}},
                                           {"active", JSONObject{{"type", "boolean"}}},
                                           {"description", JSONObject{{"type", "string"}}}}}};
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"projectors", JSONObject{{"type", "array"}, {"items", projector}}}}},
                                      {"required", JSONArray{"file", "channels", "projectors"}}});
    parser.set_effects({"observe"});
    parser.process(argc, argv, "mne_list_proj", PROGRAM_VERSION);

    const std::string measName = parser.value("meas");

    if (measName.empty()) {
        if (parser.json_output()) {
            return parser.fail("usage", "The --meas option is required.", "mne_list_proj --help lists the options.");
        }
        Log::critical("The --meas option is required.");
        std::print("{}", parser.help_text("mne_list_proj"));
        return 1;
    }

    // Read measurement info
    auto rawRead = read_raw_fif(path_from_utf8(measName));
    if (!rawRead) {
        return parser.fail(rawRead.error());
    }
    Raw& raw = *rawRead;

    if (raw.info.chs.empty()) {
        return parser.fail("not_found", std::format("No channel information found in {}", measName));
    }

    Log::info("Opened {} : {} channels", measName, raw.info.nchan);

    const std::vector<Projection>& projs = raw.info.projs;
    JSONArray listed;
    for (int k = 0; k < std::ssize(projs); ++k) {
        const Projection& proj = projs[k];
        listed.append(JSONObject{{"index", k + 1},
                                 {"kind", proj.kind},
                                 {"kind_name", projKindName(proj.kind)},
                                 {"vectors", proj.data.empty() ? 0 : proj.data.nrow},
                                 {"channels", proj.data.empty() ? 0 : proj.data.ncol},
                                 {"active", proj.active},
                                 {"description", proj.desc}});
    }
    parser.print_result(JSONObject{{"file", measName}, {"channels", raw.info.nchan}, {"projectors", listed}});

    if (projs.empty()) {
        Log::info("No SSP projectors found.");
        return 0;
    }

    Log::info("Found {} SSP projector(s):\n", static_cast<int>(projs.size()));

    // Print header
    Log::info("{:<6} {:<20} {:<8} {:<8} {}", "Index", "Kind", "NVec", "Active", "Description");
    Log::info("{:<6} {:<20} {:<8} {:<8} {}", "------", "--------------------", "--------", "--------", "--------------------");

    for (int k = 0; k < std::ssize(projs); ++k) {
        const Projection& proj = projs[k];

        const int nVec = proj.data.empty() ? 0 : proj.data.nrow;

        Log::info("{:<6} {:<20} {:<8} {:<8} {}", k + 1, projKindName(proj.kind), nVec, proj.active ? "Yes" : "No", proj.desc);
    }

    return 0;
}
