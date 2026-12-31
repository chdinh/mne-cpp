//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_scan_p300.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Trigger-locked EEG, closed-form P300 log odds and delayed supervision.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "scan_p300_replay.h"
#include <mne/engine/command_registry.h>
#include <mne/engine/command_schema.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

class TestScanP300
{
public:
    void epochs()
    {
        CommandRegistry registry;
        const auto command = scan_p300_replay_command();
        MNE_VERIFY(command.effects == EffectObserve && registry.add(command));
        auto params = command.examples.front();
        auto eeg = params["eeg_v"].to_array();
        eeg[280] = 90e-6; // Trigger and sample just before the response do not contribute.
        eeg[304] = -90e-6;
        params["eeg_v"] = eeg;
        const auto result = registry.invoke(command.id, params);
        MNE_VERIFY(result && check_json_schema(*result, command.result).empty());
        const auto& report = *result;
        MNE_VERIFY(report["offline"].to_bool());
        MNE_COMPARE(report["calibration_end"].to_integer(), 1259);
        // Repeat from the serialized recording and its independent confirmations.
        const auto replay = registry.invoke(command.id, JSONDocument::from_json(JSONDocument(params).to_json()).object());
        MNE_VERIFY(replay && (*replay)["frozen"] == report["frozen"] && (*replay)["adaptive"] == report["adaptive"]);
        const auto& choices = report["decisions"];
        const std::array symbols{2, 3, 1};
        for (int i = 0; i < 3; ++i) {
            const auto& row = choices[i];
            auto played = (*replay)["decisions"][i].to_object();
            auto expected = row.to_object();
            played.remove("update_ns");
            expected.remove("update_ns");
            MNE_VERIFY(played == expected);
            MNE_COMPARE(row["target"].to_int(), symbols[i]);
            MNE_COMPARE(row["frozen_symbol"].to_int(), symbols[i]);
            MNE_COMPARE(row["adaptive_symbol"].to_int(), symbols[i]);
            MNE_COMPARE(row["model_version"].to_int(), i + 1);
            MNE_COMPARE(row["update_sample"].to_integer(), 1519 + 260 * i);
            MNE_VERIFY(row["update_ns"].is_integer() && row["update_ns"].to_integer() >= 0);
        }
        // Calibration standards -1, 0, 1 and target 4 microvolts. Pooled ML variance
        // (1 + 0 + 1 + 0) / 4 = 0.5. Equal-prior log odds = 4 * (x - 2) / 0.5.
        const std::array microvolts{-1, 4, 0, 1};
        for (int j = 0; j < 4; ++j) {
            const auto& flash = choices[0]["flashes"][j];
            MNE_COMPARE(flash["baseline_begin"].to_integer(), 1260 + 65 * j);
            MNE_COMPARE(flash["sample"].to_integer(), 1280 + 65 * j);
            MNE_COMPARE(flash["response_begin"].to_integer(), 1305 + 65 * j);
            MNE_COMPARE(flash["decision_sample"].to_integer(), 1324 + 65 * j);
            MNE_VERIFY(std::abs(flash["baseline_v"].to_double() - 0.5e-6) < 1e-19);
            MNE_VERIFY(std::abs(flash["feature_v"].to_double() - microvolts[j] * 1e-6) < 1e-19);
            const double odds = 8.0 * (microvolts[j] - 2);
            MNE_VERIFY(std::abs(flash["frozen_log_odds"].to_double() - odds) < 1e-12);
            MNE_VERIFY(std::abs(flash["adaptive_log_odds"].to_double() - odds) < 1e-12);
            // No label from the first shifted selection can be used to score any of its flashes.
            MNE_COMPARE(choices[1]["flashes"][j]["adaptive_code"].to_int(), 2);
            MNE_COMPARE(choices[2]["flashes"][j]["adaptive_code"].to_int(), j == 0 ? 2 : 1);
        }
        MNE_COMPARE(report["frozen"]["held_out"]["confusion"][0][1].to_int(), 6);
        MNE_COMPARE(report["adaptive"]["held_out"]["confusion"][0][1].to_int(), 3);
        MNE_VERIFY(std::abs(report["frozen"]["held_out"]["balanced_accuracy"].to_double() - 2.0 / 3) < 1e-14);
        MNE_VERIFY(std::abs(report["adaptive"]["held_out"]["balanced_accuracy"].to_double() - 5.0 / 6) < 1e-14);
        MNE_COMPARE(report["adaptive"]["before_drift"]["balanced_accuracy"].to_double(), 1.0);
        MNE_COMPARE(report["adaptive"]["after_drift"]["balanced_accuracy"].to_double(), 0.75);
        MNE_COMPARE(report["frozen"]["held_out"]["selection_accuracy"].to_double(), 1.0);
    }

    void supervision()
    {
        CommandRegistry registry;
        auto command = scan_p300_replay_command();
        MNE_VERIFY(registry.add(command));
        auto params = command.examples.front();
        auto groups = params["selections"].to_array();
        auto drift = groups[2].to_object();
        drift.remove("confirmed_sample");
        groups[2] = drift;
        params["selections"] = groups;
        const auto result = registry.invoke(command.id, params);
        MNE_VERIFY(result && check_json_schema(*result, command.result).empty());
        const auto& choices = (*result)["decisions"];
        MNE_COMPARE(choices[1]["update_reason"].to_string(), "unconfirmed");
        MNE_VERIFY(!choices[1].to_object().contains("update_sample"));
        MNE_COMPARE(choices[2]["model_version"].to_int(), 2);
        MNE_COMPARE((*result)["adaptive"]["after_drift"]["balanced_accuracy"].to_double(), 0.5);
        params.remove("forgetting");
        params.remove("drift_selection");
        auto eeg = params["eeg_v"].to_array();
        for (int t = 260; t < 520; ++t) {
            eeg[t] = 0.0;
        }
        params["eeg_v"] = eeg;
        const auto fixed = registry.invoke(command.id, params);
        MNE_VERIFY(fixed && check_json_schema(*fixed, command.result).empty());
        MNE_VERIFY(!fixed->to_object().contains("adaptive"));
        MNE_VERIFY(!(*fixed)["frozen"].to_object().contains("after_drift"));
        MNE_VERIFY((*fixed)["decisions"][0]["frozen_symbol"].is_null());
        MNE_VERIFY(std::abs((*fixed)["frozen"]["held_out"]["selection_accuracy"].to_double() - 2.0 / 3) < 1e-14);
    }

    void rejected()
    {
        CommandRegistry registry;
        auto command = scan_p300_replay_command();
        MNE_VERIFY(registry.add(command));
        const auto original = command.examples.front();
        for (const auto& change : {JSONObject{{"symbol", 2}}, JSONObject{{"sample", 1279}}, JSONObject{{"sample", 1999}}, JSONObject{{"code", 2}}}) {
            auto groups = original["selections"].to_array();
            auto group = groups[1].to_object();
            auto flashes = group["flashes"].to_array();
            auto flash = flashes[0].to_object();
            for (const auto& key : change.keys()) {
                flash[key] = change[key];
            }
            flashes[0] = flash;
            group["flashes"] = flashes;
            groups[1] = group;
            auto params = original;
            params["selections"] = groups;
            MNE_VERIFY(!registry.invoke(command.id, params));
        }
        auto groups = original["selections"].to_array();
        auto selection = groups[1].to_object();
        selection["confirmed_sample"] = 1518;
        groups[1] = selection;
        auto params = original;
        params["selections"] = groups;
        MNE_VERIFY(!registry.invoke(command.id, params));
        auto eeg = original["eeg_v"].to_array();
        eeg[324] = 0.000101;
        params = original;
        params["eeg_v"] = eeg;
        MNE_VERIFY(!registry.invoke(command.id, params));
        params = original;
        params["first_sample"] = std::numeric_limits<std::int64_t>::max();
        MNE_VERIFY(!registry.invoke(command.id, params));
        params = original;
        params["drift_selection"] = 1;
        MNE_VERIFY(!registry.invoke(command.id, params));
    }
};

MNE_TEST_MAIN(TestScanP300, MNE_TEST(epochs), MNE_TEST(supervision), MNE_TEST(rejected))
