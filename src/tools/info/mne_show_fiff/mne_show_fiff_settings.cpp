//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2017-2026 MNE-CPP Authors
 *
 * @file     mne_show_fiff_settings.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>
 * @date     2006
 * @version  dev
 * @brief    Definition of the MNEShowFiffSettings class.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include "mne_show_fiff_settings.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdlib>
#include <cstring>
#include <format>
#include <optional>


//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace SHOWFIFF;


//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#ifndef PROGRAM_VERSION
#define PROGRAM_VERSION MNE_CPP_VERSION
#endif

constexpr auto DEFAULT_INDENT = 3;


//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

MNEShowFiffSettings::MNEShowFiffSettings()
: indent(-1)
, verbose(false)
, long_strings(false)
, blocks_only(false)
{
}


//=============================================================================================================

MNEShowFiffSettings::MNEShowFiffSettings(int* argc, char** argv)
: indent(-1)
, verbose(false)
, long_strings(false)
, blocks_only(false)
{
    if (!check_args(*argc, argv)) {
        valid = false;
        return;
    }

    mne::Log::info("{} version {} compiled at {}", argv[0], PROGRAM_VERSION, mne::build_date_time());

    checkIntegrity();
}


//=============================================================================================================

MNEShowFiffSettings::~MNEShowFiffSettings()
{
    //ToDo Garbage collection
}


//=============================================================================================================

void MNEShowFiffSettings::checkIntegrity()
{
    if (this->indent < 0)
        this->indent = this->verbose ? 0 : DEFAULT_INDENT;
}


//=============================================================================================================

bool MNEShowFiffSettings::check_args(int argc, char** argv)
{
    parser = mne::CommandLineParser("List the contents of a FIFF file: its blocks and tags, named after the FIFF dictionary.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"in", "fif"}, "The input file.", "name", {}, mne::CommandLineValueInfo::input_file(true)});
    parser.add_option({{"blocks"}, "Only list the blocks (the tree structure).", {}, {}});
    parser.add_option({{"verbose"}, "Verbose output: every tag with its value.", {}, {}});
    parser.add_option({{"indent"}, "Number of spaces to use in indentation (default 3 in terse and 0 in verbose output).", "no", {}, mne::CommandLineValueInfo::integer(0)});
    parser.add_option({{"tag"}, "Provide information about these tags (can have multiple of these).", "no", {}, mne::CommandLineValueInfo{.type = mne::CommandLineType::Integer, .repeatable = true}});
    parser.add_option({{"long"}, "Print long strings in full.", {}, {}});
    const mne::JSONObject tagRun{{"type", "object"},
                                 {"properties",
                                  mne::JSONObject{{"kind", mne::JSONObject{{"type", "integer"}}},
                                                  {"name", mne::JSONObject{{"type", "string"}}},
                                                  {"type", mne::JSONObject{{"type", "integer"}, {"description", "FIFF data type of the first tag."}}},
                                                  {"count", mne::JSONObject{{"type", "integer"}, {"description", "Consecutive tags of this kind."}}},
                                                  {"bytes", mne::JSONObject{{"type", "integer"}}},
                                                  {"value", mne::JSONObject{{"anyOf", mne::JSONArray{mne::JSONObject{{"type", "number"}}, mne::JSONObject{{"type", "string"}}}}, {"description", "The value of a single number or text (with --verbose)."}}}}}};
    parser.add_json_option(mne::JSONObject{{"type", "object"},
                                           {"description", "The block tree: each block with its tags (runs of one kind merged) and its blocks."},
                                           {"properties",
                                            mne::JSONObject{{"file", mne::JSONObject{{"type", "string"}}},
                                                            {"entries", mne::JSONObject{{"type", "integer"}, {"description", "Entries of the tag directory."}}},
                                                            {"damaged_at", mne::JSONObject{{"type", "integer"}, {"minimum", 0}, {"description", "Byte position where the file is damaged or cut short, if it is. The listing ends before it."}}},
                                                            {"tags", mne::JSONObject{{"type", "array"}, {"items", tagRun}}},
                                                            {"blocks", mne::JSONObject{{"type", "array"}, {"items", mne::JSONObject{{"type", "object"}, {"description", "{\"block\", \"name\", \"tags\", \"blocks\"}"}}}}}}},
                                           {"required", mne::JSONArray{"file", "entries", "tags", "blocks"}}});
    parser.set_effects({"observe"});
    parser.process(argc, argv, "mne_show_fiff", PROGRAM_VERSION);

    if (!parser.positional_arguments().empty()) {
        parser.fail("usage", std::format("Unrecognized arguments : {}", mne::join(parser.positional_arguments(), " ")), "Check the command line.");
        return false;
    }
    inname = parser.value("in");
    verbose = parser.is_set("verbose");
    long_strings = parser.is_set("long");
    if (parser.is_set("blocks")) {
        blocks_only = true;
        verbose = false;
    }
    if (parser.is_set("indent")) {
        const std::optional<int> parsed = mne::to_int(parser.value("indent"));
        if (!parsed) {
            parser.fail("usage", std::format("Incomprehensible number : {}", parser.value("indent")));
            return false;
        }
        if (*parsed >= 0)
            indent = *parsed;
    }
    for (const std::string& value : parser.values("tag")) {
        const std::optional<int> parsed = mne::to_int(value);
        if (!parsed) {
            parser.fail("usage", std::format("Incomprehensible tag number : {}", value));
            return false;
        }
        tags.push_back(*parsed);
    }
    return true;
}
