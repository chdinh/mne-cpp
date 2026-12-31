//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     mne_setup_mri_settings.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2006
 * @brief    MNESetupMriSettings class definition.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "mne_setup_mri_settings.h"
#include <mne/base/base.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdlib>
#include <utility>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace MNESETUPMRI;
using namespace mne;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

MNESetupMriSettings::MNESetupMriSettings(int* argc, char** argv)
: m_bOverwrite(false)
, m_bVerbose(false)
{
    CommandLineParser parser(
        "Set up FreeSurfer MRI data for use with MNE software.\n\n"
        "This tool creates the Neuromag-compatible directory structure and\n"
        "converts FreeSurfer MRI volumes (COR files or .mgz) into COR.fif\n"
        "FIFF files, following the original MNE C tool by Matti Hamalainen.\n\n"
        "Ported from SVN MNE mne_setup_mri / mne_make_cor_set.");
    parser.add_help_option();
    parser.add_version_option();

    // --subject
    parser.add_option({{"subject"}, "Subject name (defaults to $SUBJECT environment variable).", "subject", ""});

    // --subjects-dir
    parser.add_option({{"subjects-dir"}, "Subjects directory updated by this tool (defaults to $SUBJECTS_DIR environment variable).", "dir", "", CommandLineValueInfo::output_file()});

    // --mri
    auto volumes = CommandLineValueInfo::output_file();
    volumes.repeatable = true;
    parser.add_option({{"mri"}, "MRI set name or path. Writes a -neuromag directory next to each set (repeatable, default: T1 brain).", "name", "", volumes});

    // --overwrite
    parser.add_option({{"overwrite"}, "Overwrite existing data.", "", ""});

    // --verbose
    parser.add_option({{"verbose"}, "Enable verbose output.", "", ""});

    const JSONObject text{{"type", "string"}};
    const JSONObject integer{{"type", "integer"}};
    const JSONObject point{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 3}, {"maxItems", 3}, {"x-unit", "m"}};
    const JSONObject volume{{"type", "object"}, {"properties", JSONObject{{"file", text}, {"source", text}, {"format", text}, {"width", integer}, {"height", integer}, {"depth", integer}, {"fiff_coord_frame", integer}, {"first_origin_m", point}, {"last_origin_m", point}, {"pixel_size_m", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 2}, {"maxItems", 2}, {"x-unit", "m"}}}}}, {"required", JSONArray{"file", "source", "format", "width", "height", "depth", "fiff_coord_frame", "first_origin_m", "last_origin_m", "pixel_size_m"}}};
    parser.add_json_option(JSONObject{{"type", "object"}, {"properties", JSONObject{{"files", JSONObject{{"type", "array"}, {"minItems", 1}, {"items", volume}}}, {"subject", text}}}, {"required", JSONArray{"files", "subject"}}});
    parser.set_effects({"write_file"});
    parser.process(*argc, argv, "mne_setup_mri", MNE_CPP_VERSION);

    const auto envValue = [](const char* name) {
        const char* value = std::getenv(name);
        return std::string(value ? value : "");
    };

    // Subject
    if (parser.is_set("subject")) {
        m_sSubject = parser.value("subject");
    } else {
        m_sSubject = envValue("SUBJECT");
    }

    // Subjects dir
    if (parser.is_set("subjects-dir")) {
        m_sSubjectsDir = parser.value("subjects-dir");
    } else {
        m_sSubjectsDir = envValue("SUBJECTS_DIR");
    }

    // MRI sets
    if (parser.is_set("mri")) {
        m_slMriSets = parser.values("mri");
    } else {
        m_slMriSets = {"T1", "brain"};
    }

    // Overwrite
    m_bOverwrite = parser.is_set("overwrite");

    // Verbose
    m_bVerbose = parser.is_set("verbose");
    m_parser = std::move(parser);
}

//=============================================================================================================

std::string MNESetupMriSettings::subject() const
{
    return m_sSubject;
}

//=============================================================================================================

std::string MNESetupMriSettings::subjectsDir() const
{
    return m_sSubjectsDir;
}

//=============================================================================================================

StringList MNESetupMriSettings::mriSets() const
{
    return m_slMriSets;
}

//=============================================================================================================

bool MNESetupMriSettings::overwrite() const
{
    return m_bOverwrite;
}

//=============================================================================================================

bool MNESetupMriSettings::verbose() const
{
    return m_bVerbose;
}
