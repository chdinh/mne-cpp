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

#include <print>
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
    parser.add_option({{"fif"}, "Output FIFF BEM surface file.", "name", {}, CommandLineValueInfo::output_file(true)});
    parser.add_option({{"id"}, "BEM surface id: 4 head (outer skin), 3 outer skull, 1 inner skull (brain).", "id", {}, CommandLineValueInfo{.type = CommandLineType::Integer, .choices = {}, .minimum = 1, .maximum = 4}});
    parser.add_option({{"swap"}, "Swap vertex winding order (ASCII tri files).", {}, {}});
    parser.add_option({{"meters"}, "Coordinates in meters (ASCII files only, default: mm).", {}, {}});
    parser.add_option({{"coordf"}, "Coordinate frame for ASCII file vertices.", "no", {}, CommandLineValueInfo::integer()});
    parser.add_option({{"shift"}, "Shift vertices by val [mm] along normals.", "val", {}, CommandLineValueInfo::number()});
    parser.add_option({{"ico"}, "Downsample to icosahedron subdivision (0-6); not supported yet.", "number", {}, CommandLineValueInfo::integer(0, 6)});
    parser.add_option({{"sigma"}, "Compartment conductivity [S/m].", "val", {}, CommandLineValueInfo::number(0)});
    parser.add_option({{"force"}, "Load surface despite topological defects.", {}, {}});
    parser.add_option({{"check"}, "Perform topology and solid angle checks.", {}, {}});
    parser.add_option({{"checkmore"}, "Also check skull/skin thicknesses.", {}, {}});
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
    for (const char* arg : std::span<char*>(argv, static_cast<std::size_t>(argc)).subspan(1)) {
        if (std::string_view(arg) == "--describe-json") {
            std::println("{}", JSONDocument(described_command_line().describe_json("mne_surf2bem", PROGRAM_VERSION)).to_json());
            return 0;
        }
    }
    MNESurf2BemSettings settings(&argc, argv);
    if (settings.shouldExit())
        return settings.exitCode();

    Surf2Bem surf2bem(settings);

    return surf2bem.run();
}
