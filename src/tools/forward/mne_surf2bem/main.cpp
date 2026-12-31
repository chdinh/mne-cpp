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
 * @brief    Implements the mne_surf2bem command-line application.
 *
 *           This tool converts FreeSurfer surfaces and/or ASCII triangle files
 *           into BEM (Boundary Element Model) FIFF files. Supports multiple
 *           surface inputs with separate IDs and conductivities, optional
 *           vertex shifting along normals, surface reordering for proper BEM
 *           nesting, and topology checks.
 *
 *           Ported from the original MNE C tool by Matti Hamalainen:
 *             - mne_surf2bem (SVN $Id: mne_surf2bem.c 3351)
 *
 *           Cross-referenced with MNE-Python's mne.write_bem_surfaces().
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "mne_surf2bem_settings.h"
#include "surf2bem.h"

#include <mne/base/base.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <optional>
#include <print>
#include <string>
#include <span>
#include <string_view>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace MNESURF2BEM;
using namespace mne;

//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================
/**
 * The command line as --describe-json describes it: one surface, since --id, --swap, --meters, --shift, --ico and
 * --sigma apply to the most recently given --surf or --tri.
 *
 * @return The parser that describes it.
 */
static CommandLineParser described_command_line()
{
    CommandLineParser parser("Convert a FreeSurfer surface (or an ASCII triangle file) into a BEM FIFF file, with its id, conductivity "
                             "and optional checks. Several surfaces are given one after the other on the command line; described here is one.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"surf"}, "Input FreeSurfer binary surface file.", "name", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"tri"}, "Input ASCII triangle file.", "name", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"fif"}, "Output FIFF BEM surface file.", "name", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"id"}, "BEM surface id: 4 head (outer skin), 3 outer skull, 1 inner skull (brain).", "id", {}, CommandLineValueInfo{.type = CommandLineType::Integer, .choices = {}, .minimum = 1, .maximum = 4}});
    parser.add_option({{"swap"}, "Swap vertex winding order (ASCII tri files).", {}, {}});
    parser.add_option({{"meters"}, "Coordinates in meters (ASCII files only, default: mm).", {}, {}});
    parser.add_option({{"coordf"}, "Coordinate frame for ASCII file vertices.", "no", {}, CommandLineValueInfo::integer()});
    parser.add_option({{"shift"}, "Shift vertices by val [mm] along normals.", "val", {}, CommandLineValueInfo::number()});
    parser.add_option({{"ico"}, "Reduce a canonical ico mesh to subdivision 0-6.", "number", {}, CommandLineValueInfo::integer(0, 6)});
    parser.add_option({{"sigma"}, "Compartment conductivity [S/m].", "val", {}, CommandLineValueInfo::number(0)});
    parser.add_option({{"force"}, "Load surface despite topological defects.", {}, {}});
    parser.add_option({{"check"}, "Perform topology and solid angle checks.", {}, {}});
    parser.add_option({{"checkmore"}, "Also check skull/skin thicknesses.", {}, {}});
    const JSONObject integer{{"type", "integer"}};
    const JSONObject vector{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 3}, {"maxItems", 3}, {"x-unit", "m"}};
    const JSONObject layer{{"type", "object"}, {"properties", JSONObject{{"id", integer}, {"fiff_coord_frame", integer}, {"vertices", integer}, {"triangles", integer}, {"conductivity_S_per_m", JSONObject{{"type", "number"}, {"x-unit", "S/m"}}}, {"min_m", vector}, {"max_m", vector}}}, {"required", JSONArray{"id", "fiff_coord_frame", "vertices", "triangles", "min_m", "max_m"}}};
    parser.add_json_option(JSONObject{{"type", "object"}, {"properties", JSONObject{{"files", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}}}, {"layers", JSONObject{{"type", "array"}, {"minItems", 1}, {"items", layer}}}, {"topology_checked", JSONObject{{"type", "boolean"}}}, {"thickness_checked", JSONObject{{"type", "boolean"}}}}}, {"required", JSONArray{"files", "layers", "topology_checked", "thickness_checked"}}});
    parser.set_effects({"write_file"});
    return parser;
}

//=============================================================================================================
// MAIN
//=============================================================================================================

//=============================================================================================================
/**
 * The function main marks the entry point of the mne_surf2bem application.
 * By default, main has the storage class extern.
 *
 * @param[in] argc  (argument count) is an integer that indicates how many arguments were entered on the command line when the program was started.
 * @param[in] argv  (argument vector) is an array of pointers to arrays of character objects. The array objects are null-terminated strings, representing the arguments that were entered on the command line when the program was started.
 * @return the value that was set to exit() (which is 0 if exit() is called via quit()).
 */
int main(int argc, char* argv[])
{
    CommandLineParser parser = described_command_line();
    std::optional<LogCapture> messages;
    for (const char* arg : std::span<char*>(argv, static_cast<std::size_t>(argc)).subspan(1)) {
        if (std::string_view(arg) == "--describe-json") {
            std::println("{}", JSONDocument(parser.describe_json("mne_surf2bem", PROGRAM_VERSION)).to_json());
            return 0;
        }
        if (std::string_view(arg) == "--json" || std::string_view(arg) == "--progress") {
            // Keep the order-dependent grouping of repeated --surf / --tri options.
            parser.process(argc, argv, "mne_surf2bem", PROGRAM_VERSION);
            if (parser.json_output()) {
                messages.emplace();
                Log::set_level(Log::Level::Warning);
            }
            break;
        }
    }
    MNESurf2BemSettings settings(&argc, argv);
    Surf2Bem surf2bem(settings);
    const int status = settings.shouldExit() ? settings.exitCode() : surf2bem.run(parser);
    if (messages && status != 0) {
        std::string diagnostic;
        for (const auto& entry : messages->entries()) {
            if (!diagnostic.empty())
                diagnostic += " ";
            diagnostic += entry.message;
        }
        return parser.fail(settings.shouldExit() ? "usage" : "conversion", diagnostic.empty() ? "BEM conversion failed." : diagnostic);
    }
    return status;
}
