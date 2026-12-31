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
#include "scan_session.h"
#include <mne/acq/device_registry.h>
#include <mne/acq/fiff/fiff_recorder.h>
#include <mne/acq/sample_stream.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/engine/command_registry.h>
#include <mne/engine/command_schema.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{
// Two scaled channels. Each pulse stays high for 42 samples, including across
// file buffers and replay commits. Each rising edge is one flash.
bool write_recording(const std::string& path, const JSONObject& example, bool markBad, bool malformed)
{
    StreamInfo info;
    info.name = "p300";
    info.sfreq = 100;
    info.format = SampleFormat::Float64;
    info.replayFirstSample = 1000;
    info.channels = {{.name = "STI 014", .kind = StreamChannelKind::Stim, .unit = StreamUnit::None},
                     {.name = "Pz", .kind = StreamChannelKind::Eeg, .unit = StreamUnit::Volt, .scale = 0.125}};
    auto writer = StreamWriter::create(info);
    if (!writer) {
        return false;
    }
    auto recorder = FIFFRecorder::start(writer->stream(), path, {.bufferSamples = 83, .directIo = false});
    if (!recorder || (markBad && !recorder->annotate(300, 10, "BAD_ACQ_SKIP").ok())) {
        return false;
    }
    const auto& eeg = example["eeg_v"].to_array();
    auto view = writer->beginWrite(eeg.size());
    if (!view) {
        return false;
    }
    std::size_t i = 0;
    for (std::size_t p = 0; p < view->partCount(); ++p) {
        const auto& part = view->part(p);
        for (std::size_t j = 0; j < part.samples; ++j, ++i) {
            const auto code = example["selections"][i / 260]["flashes"][(i / 65) % 4]["code"].to_int();
            const auto t = i % 65;
            const double pulse = malformed && i == 280 ? 1.5 : (t >= 20 && t < 62 ? code : 0);
            const double sample = eeg[i].to_double() * 8;
            std::memcpy(part.at(0, j), &pulse, sizeof(double));
            std::memcpy(part.at(1, j), &sample, sizeof(double));
        }
    }
    writer->commit(eeg.size());
    writer->finish();
    return recorder->stop().ok() && recorder->stats().samples == eeg.size() && recorder->stats().lost == 0;
}
} // namespace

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

    void nativeClock()
    {
        // At 250 Hz the response edges fall exactly halfway between samples.
        // Preserve the absolute clock even at the last representable sample.
        constexpr std::int64_t last = std::numeric_limits<std::int64_t>::max();
        constexpr int epoch = 50 + 113;
        constexpr auto first = last - (epoch * 16 - 1);
        std::vector<double> volts(epoch * 16, 0.0);
        JSONArray groups;
        for (int i = 0; i < 4; ++i) {
            JSONArray flashes;
            for (int j = 0; j < 4; ++j) {
                const auto offset = epoch * (4 * i + j);
                const auto sample = first + offset + 50;
                flashes.append(JSONObject{{"sample", sample}, {"symbol", j}, {"code", j == 3 ? 2 : 1}});
                volts[offset + 112] = 90e-6; // Last excluded sample, +62.
                std::fill_n(volts.begin() + offset + 113, 50, (j == 3 ? 4 : j - 1) * 1e-6);
            }
            groups.append(JSONObject{{"flashes", flashes}});
        }
        JSONObject params{{"channel", "Pz"}, {"first_sample", first}, {"sfreq", 250}, {"calibration_selections", 1}, {"selections", groups}};
        const auto result = scan_evaluate_p300(params, volts);
        MNE_VERIFY(result);
        const auto& flash = (*result)["decisions"][2]["flashes"][3];
        MNE_COMPARE(flash["decision_sample"].to_integer(), last);
        MNE_COMPARE(flash["response_begin"].to_integer(), last - 49);
        MNE_VERIFY(std::abs(flash["feature_v"].to_double() - 4e-6) < 1e-19);
        MNE_VERIFY(std::abs(flash["frozen_log_odds"].to_double() - 16.0) < 1e-12);
        MNE_VERIFY(!scan_evaluate_p300(params, {}));
        volts.back() = std::numeric_limits<double>::quiet_NaN();
        MNE_VERIFY(!scan_evaluate_p300(params, volts));
        volts.back() = 4e-6;
        params["first_sample"] = first + 1;
        MNE_VERIFY(!scan_evaluate_p300(params, volts));
    }

    void recorded()
    {
        TemporaryDirectory directory;
        MNE_VERIFY(directory.is_valid());
        const auto raw = scan_p300_replay_command();
        std::string path = utf8_from_path(directory.file_path("task 100%_raw.fif"));
        MNE_VERIFY(write_recording(path, raw.examples.front(), false, false));
        ScanSession session(ScanSession::Options{});
        auto& registry = session.registry();
        const auto command = registry.find("scan.p300.replay_fif");
        MNE_VERIFY(command && command->effects == EffectObserve && !command->examples.empty());
        const auto open = [&](const std::string& name) {
            const DeviceURI uri{"fiff", path, {{"events", "0"}, {"loop", "1"}}};
            return registry.invoke("device.open", {{"name", name}, {"uri", uri.toString()}});
        };
        MNE_VERIFY(open("oddball"));
        auto params = command->examples.front();
        const auto initial = session.devices();
        auto groups = params["selections"].to_array();
        for (int i = 0; i < 4; ++i) {
            auto group = groups[i].to_object();
            group["confirmed_sample"] = 1259 + 260 * i;
            groups[i] = group;
        }
        params["selections"] = groups;
        params["drift_selection"] = 2;
        params["forgetting"] = 0.01;
        const auto result = registry.invoke(command->id, params);
        MNE_VERIFY2(result, result.error().message);
        MNE_VERIFY(session.devices() == initial);
        MNE_VERIFY(check_json_schema(*result, command->result).empty());
        MNE_COMPARE((*result)["device"].to_string(), "oddball");
        MNE_COMPARE((*result)["stim"].to_string(), "STI 014");
        MNE_COMPARE((*result)["first_sample"].to_integer(), 1000);
        const auto expected = raw.handler(raw.examples.front());
        MNE_VERIFY(expected && (*result)["frozen"] == (*expected)["frozen"] && (*result)["adaptive"] == (*expected)["adaptive"]);
        for (int i = 0; i < 3; ++i) {
            auto row = (*result)["decisions"][i].to_object();
            auto reference = (*expected)["decisions"][i].to_object();
            row.remove("update_ns");
            reference.remove("update_ns");
            MNE_VERIFY(row == reference);
        }
        auto bad = params;
        bad["device"] = path; // No caller-supplied path, URI or physical device.
        MNE_VERIFY(!registry.invoke(command->id, bad));
        bad = params;
        bad["stim"] = "Pz";
        MNE_VERIFY(!registry.invoke(command->id, bad));
        bad = params;
        bad["selections"] = JSONArray{groups[0], groups[1], groups[2]};
        MNE_VERIFY(!registry.invoke(command->id, bad));
        path = utf8_from_path(directory.file_path("skip_raw.fif"));
        MNE_VERIFY(write_recording(path, raw.examples.front(), true, false));
        MNE_VERIFY(open("skip"));
        params["device"] = "skip";
        MNE_VERIFY(!registry.invoke(command->id, params));
        path = utf8_from_path(directory.file_path("malformed_raw.fif"));
        MNE_VERIFY(write_recording(path, raw.examples.front(), false, true));
        MNE_VERIFY(open("malformed"));
        params["device"] = "malformed";
        MNE_VERIFY(!registry.invoke(command->id, params));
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

MNE_TEST_MAIN(TestScanP300, MNE_TEST(epochs), MNE_TEST(supervision), MNE_TEST(nativeClock), MNE_TEST(recorded), MNE_TEST(rejected))
