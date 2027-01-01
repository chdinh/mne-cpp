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
 * @brief    Validate EEG electrode positions in a FIFF measurement file.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/io/io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <print>
#include <string>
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
    CommandLineParser parser("Validate EEG electrode positions in a FIFF file.\n\nChecks for undefined, duplicate, and out-of-range electrode locations.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"meas"}, "Measurement FIFF file.", "name", {}, CommandLineValueInfo::input_file(true)});
    const JSONObject problem{{"type", "object"},
                             {"properties",
                              JSONObject{{"problem", JSONObject{{"type", "string"}, {"enum", JSONArray{"undefined", "duplicate", "distance"}}}},
                                         {"channel", JSONObject{{"type", "string"}}},
                                         {"other", JSONObject{{"type", "string"}, {"description", "The other channel of a duplicate."}}},
                                         {"distance_mm", JSONObject{{"type", "number"}, {"x-unit", "mm"}, {"description", "Between the duplicates, or from the origin of the head frame."}}}}}};
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"description", "The checks; the tool exits with 1 when it found a problem."},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"eeg_channels", JSONObject{{"type", "integer"}}},
                                                  {"valid", JSONObject{{"type", "boolean"}}},
                                                  {"problems", JSONObject{{"type", "array"}, {"items", problem}}}}},
                                      {"required", JSONArray{"file", "eeg_channels", "valid", "problems"}}});
    parser.set_effects({"observe"});
    parser.process(argc, argv, "mne_check_eeg_locations", PROGRAM_VERSION);

    const std::string measName = parser.value("meas");

    if (measName.empty()) {
        if (parser.json_output()) {
            return parser.fail("usage", "The --meas option is required.", "mne_check_eeg_locations --help lists the options.");
        }
        Log::critical("The --meas option is required.");
        std::print("{}", parser.help_text("mne_check_eeg_locations"));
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
    JSONArray problems;

    Log::info("Opened {} : {} channels", measName, raw.info.nchan);

    // Collect EEG channels
    struct EegEntry
    {
        int index;
        std::string name;
        Vector3f pos;
    };

    std::vector<EegEntry> eegChannels;
    for (int k = 0; k < raw.info.nchan; ++k) {
        const ChannelInfo& ch = raw.info.chs[k];
        if (ch.kind == FIFFV_EEG_CH) {
            EegEntry e;
            e.index = k;
            e.name = ch.ch_name;
            e.pos = Eigen::Map<const Eigen::Vector3f>(ch.chpos.r0.data());
            eegChannels.push_back(e);
        }
    }

    if (eegChannels.empty()) {
        Log::info("No EEG channels found.");
        parser.print_result(JSONObject{{"file", measName}, {"eeg_channels", 0}, {"valid", true}, {"problems", problems}});
        return 0;
    }

    Log::info("Found {} EEG channels.", static_cast<int>(eegChannels.size()));

    int nProblems = 0;

    // Check 1: Undefined locations (all zeros)
    for (const auto& e : eegChannels) {
        if (e.pos.norm() < 1e-10f) {
            Log::warning("WARNING: {} (ch {}): location is undefined (all zeros).", e.name, e.index + 1);
            problems.append(JSONObject{{"problem", "undefined"}, {"channel", e.name}});
            ++nProblems;
        }
    }

    // Check 2: Duplicate positions (within 1mm tolerance)
    constexpr float dupTol = 0.001f; // 1 mm
    for (int i = 0; i < std::ssize(eegChannels); ++i) {
        if (eegChannels[i].pos.norm() < 1e-10f)
            continue; // skip undefined
        for (int j = i + 1; j < std::ssize(eegChannels); ++j) {
            if (eegChannels[j].pos.norm() < 1e-10f)
                continue;
            float dist = (eegChannels[i].pos - eegChannels[j].pos).norm();
            if (dist < dupTol) {
                Log::warning("WARNING: {} and {} have duplicate positions (distance = {:.4f} mm).", eegChannels[i].name, eegChannels[j].name, dist * 1000.0f);
                problems.append(JSONObject{{"problem", "duplicate"}, {"channel", eegChannels[i].name}, {"other", eegChannels[j].name}, {"distance_mm", dist * 1000.0}});
                ++nProblems;
            }
        }
    }

    // Check 3: Distance from origin (typical head radius 0.05 - 0.15 m)
    constexpr float minRadius = 0.05f; // 5 cm
    constexpr float maxRadius = 0.15f; // 15 cm
    for (const auto& e : eegChannels) {
        if (e.pos.norm() < 1e-10f)
            continue; // skip undefined
        float r = e.pos.norm();
        if (r < minRadius || r > maxRadius) {
            Log::warning("WARNING: {} (ch {}): distance from origin = {:.1f} mm (expected {:.0f}-{:.0f} mm).", e.name, e.index + 1, r * 1000.0f, minRadius * 1000.0f, maxRadius * 1000.0f);
            problems.append(JSONObject{{"problem", "distance"}, {"channel", e.name}, {"distance_mm", r * 1000.0}});
            ++nProblems;
        }
    }

    parser.print_result(JSONObject{{"file", measName}, {"eeg_channels", static_cast<std::int64_t>(eegChannels.size())}, {"valid", nProblems == 0}, {"problems", problems}});

    // Summary
    if (nProblems == 0) {
        Log::info("All {} EEG channels have valid locations.", static_cast<int>(eegChannels.size()));
        return 0;
    } else {
        Log::info("\n{} problem(s) found in {} EEG channels.", nProblems, static_cast<int>(eegChannels.size()));
        return 1;
    }
}
