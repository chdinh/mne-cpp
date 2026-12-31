//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_bci_fif.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Replay recorded EEG and stimulus pulses through Scan feedback workflows.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_alpha.h"
#include "scan_alpha_replay.h"
#include "scan_imagery_replay.h"
#include "scan_p300_replay.h"
#include <mne/acq/acq.h>
#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/io/io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{
std::unexpected<CommandError> invalid(std::string message)
{
    return std::unexpected(CommandError{"invalid_params", std::move(message), "Use device.open with a contiguous fiff:// recording, EEG channels in volts and, for triggered trials, a stimulus channel returning to zero between pulses."});
}

std::optional<std::size_t> channel_index(const StreamInfo& info, const std::string& name, StreamChannelKind kind)
{
    std::optional<std::size_t> index;
    for (std::size_t i = 0; i < info.channelCount(); ++i) {
        const auto& channel = info.channels[i];
        if (channel.name == name) {
            if (index || name.empty() || channel.kind != kind || !std::isfinite(channel.scale) || channel.scale == 0 ||
                (kind == StreamChannelKind::Eeg && (channel.unit != StreamUnit::Volt || channel.unitExponent != 0))) {
                return {};
            }
            index = i;
        }
    }
    return index;
}

struct Recording
{
    std::vector<double> eeg, stim, second;
    std::int64_t first;
    double rate;
};

// Use the same scaled samples as Scan, with backpressure only on a private file replay.
// No URI, acquisition control or device handle from the caller reaches this reader.
std::expected<Recording, CommandError> read_recording(const std::string& file, const std::string& channel, const std::optional<std::string>& stim, const std::string& second = {})
{
    if (file.empty()) {
        return invalid("Stop acquisition and name an open FIFF device from device.list.");
    }
    const auto raw = read_raw_fif(path_from_utf8(file));
    if (!raw) {
        return invalid("Cannot read the device's recording. Check that the original file is still available.");
    }
    const auto count = static_cast<std::int64_t>(raw->last_samp) - raw->first_samp + 1;
    const auto* source = dynamic_cast<const FIFFRawSource*>(raw->source.get());
    if (!source || count <= 0 || count > 262144 || raw->first_samp < 0 || !(raw->info.sfreq >= 50 && raw->info.sfreq <= 4000)) {
        return invalid("Select a single FIFF run with at most 262144 samples at 50 to 4000 Hz and a nonnegative first sample.");
    }
    if (std::ranges::any_of(source->rawdir, [](const FIFFRawDir& buffer) { return buffer.ent.kind == -1; }) ||
        std::ranges::any_of(raw->annotations, [](const Annotation& a) {
            const auto description = to_lower(a.description);
            return description.starts_with("bad") || description.starts_with("edge");
        })) {
        return invalid("The run has data skips or BAD/EDGE annotations. Supply a contiguous clean run.");
    }
    for (const auto& bad : raw->info.bads) {
        if (bad == channel || (stim && bad == *stim) || (!second.empty() && bad == second)) {
            return invalid("A requested channel is marked bad in the recording.");
        }
    }

    DeviceURI uri{"fiff", file, {{"realtime", "0"}, {"events", "0"}, {"block", "256"}}};
    auto device = AcquisitionDevice::open(uri.toString());
    if (!device) {
        return invalid("Cannot open a private replay of the FIFF recording.");
    }
    const auto stream = device->stream();
    const auto info = stream.info();
    if (!info || info->replayFirstSample != raw->first_samp || info->sfreq != raw->info.sfreq) {
        return invalid("FIFF metadata changed before replay. Reopen the recording.");
    }
    const auto eegIndex = channel_index(*info, channel, StreamChannelKind::Eeg);
    const auto stimIndex = stim ? channel_index(*info, *stim, StreamChannelKind::Stim) : std::nullopt;
    const auto secondIndex = second.empty() ? std::nullopt : channel_index(*info, second, StreamChannelKind::Eeg);
    if (!eegIndex || (stim && !stimIndex) || (!second.empty() && (!secondIndex || secondIndex == eegIndex))) {
        return invalid("Check the EEG and stimulus channel names, types and units in the recording.");
    }
    auto reader = stream.reader(StreamReader::ReadMode::Lossless, {.gating = true});
    if (!reader || !device->start().ok()) {
        return invalid("Could not start the private FIFF replay.");
    }
    const auto length = static_cast<std::size_t>(count);
    Recording signal{std::vector<double>(length), std::vector<double>(stimIndex ? length : 0), std::vector<double>(secondIndex ? length : 0), raw->first_samp, info->sfreq};
    std::size_t offset = 0;
    for (;;) {
        auto view = reader->lease(1, std::chrono::seconds(5), 1024);
        if (!view) {
            if (view.error() == StreamErrorCode::EndOfStream && offset == length) {
                break;
            }
            return invalid("The FIFF replay ended early or timed out.");
        }
        const auto n = (*view)->sampleCount();
        const auto read = [&](std::size_t index, std::vector<double>& buffer) {
            return decode(**view, StridedMatrixRef<double>::rowMajor(buffer.data() + offset, 1, n), {.channels = {index, 1}}).ok();
        };
        if ((*view)->firstSample() != offset || n > length - offset || !read(*eegIndex, signal.eeg) || (stimIndex && !read(*stimIndex, signal.stim)) ||
            (secondIndex && !read(*secondIndex, signal.second)) || !view->release().ok()) {
            return invalid("The FIFF stream lost samples or could not be decoded.");
        }
        offset += n;
    }
    if (!device->stop().ok()) {
        return invalid("The FIFF replay did not finish cleanly.");
    }
    return signal;
}

CommandOutcome replay_p300(const JSONObject& params, const std::string& file)
{
    const auto signal = read_recording(file, params["channel"].to_std_string(), params["stim"].to_std_string());
    if (!signal) {
        return std::unexpected(signal.error());
    }
    const auto& plan = params["selections"].to_array();
    JSONArray selections, flashes;
    int previous = 0;
    for (std::size_t i = 0; i < signal->eeg.size(); ++i) {
        const auto sample = signal->first + static_cast<std::int64_t>(i);
        const double pulse = signal->stim[i];
        if (pulse != 0 && pulse != 1 && pulse != 2) {
            return invalid(std::format("Unexpected trigger at sample {}. Only 0, 1 and 2 are valid.", sample));
        }
        const auto code = static_cast<int>(pulse);
        if (code != previous && code != 0) {
            if (previous != 0 || i == 0 || selections.size() >= plan.size()) {
                return invalid(std::format("Unexpected flash at sample {}. Begin at zero and return to zero between flashes.", sample));
            }
            const auto& entry = plan[selections.size()];
            flashes.append(JSONObject{{"sample", sample}, {"code", code}, {"symbol", entry["symbols"][flashes.size()]}});
            if (flashes.size() == 4) {
                JSONObject group{{"flashes", std::move(flashes)}};
                if (entry.to_object().contains("confirmed_sample")) {
                    group.insert("confirmed_sample", entry["confirmed_sample"]);
                }
                selections.append(std::move(group));
                flashes = JSONArray{};
            }
        }
        previous = code;
    }
    if (!flashes.empty() || selections.size() != plan.size()) {
        return invalid("The number of recorded flashes does not match the selection plan.");
    }
    auto input = params;
    input.remove("device");
    input.remove("stim");
    input["first_sample"] = signal->first;
    input["sfreq"] = signal->rate;
    input["selections"] = std::move(selections);
    auto result = scan_evaluate_p300(input, signal->eeg);
    if (!result) {
        return result;
    }
    auto report = result->to_object();
    report.insert("device", params["device"]);
    report.insert("stim", params["stim"]);
    return report;
}

CommandOutcome replay_imagery(const JSONObject& params, const std::string& file)
{
    const auto left = params["left_code"].to_integer();
    const auto right = params["right_code"].to_integer();
    if (params["c3"].to_string().empty() || params["c4"].to_string().empty() || params["c3"] == params["c4"] ||
        !params["trial_samples"].is_integer() || !params["left_code"].is_integer() || !params["right_code"].is_integer() || left == right) {
        return invalid("Specify distinct C3 and C4 channels, two distinct positive integer cue codes and an integer trial length.");
    }
    const auto signal = read_recording(file, params["c3"].to_std_string(), params["stim"].to_std_string(), params["c4"].to_std_string());
    if (!signal) {
        return std::unexpected(signal.error());
    }
    const auto& confirmations = params["confirmed_samples"].to_array();
    JSONArray trials;
    std::int64_t previous = 0;
    for (std::size_t i = 0; i < signal->stim.size(); ++i) {
        const auto sample = signal->first + static_cast<std::int64_t>(i);
        const double pulse = signal->stim[i];
        if (pulse != 0 && pulse != static_cast<double>(left) && pulse != static_cast<double>(right)) {
            return invalid(std::format("Unexpected cue at sample {}. Check left_code and right_code.", sample));
        }
        const auto code = static_cast<std::int64_t>(pulse);
        if (code != previous && code != 0) {
            if (previous != 0 || i == 0 || trials.size() >= 128) {
                return invalid(std::format("Unexpected cue at sample {}. Start at zero and separate up to 128 cues by zero.", sample));
            }
            JSONObject trial{{"first_sample", sample}, {"target", code == left ? "left" : "right"}};
            if (trials.size() < confirmations.size() && !confirmations[trials.size()].is_null()) {
                trial.insert("confirmed_sample", confirmations[trials.size()]);
            }
            trials.append(std::move(trial));
        }
        previous = code;
    }
    if (trials.size() < 4 || (params.contains("confirmed_samples") && confirmations.size() != trials.size())) {
        return invalid("Supply at least four trials. If confirmed_samples is given, include a sample or null per cue, including calibration.");
    }
    auto input = params;
    input["sfreq"] = signal->rate;
    input["trials"] = std::move(trials);
    auto result = scan_evaluate_imagery(input, {signal->eeg, signal->second, signal->first, static_cast<std::size_t>(params["trial_samples"].to_integer())});
    if (!result) {
        return result;
    }
    auto report = result->to_object();
    for (const auto* key : {"device", "c3", "c4", "stim", "left_code", "right_code", "trial_samples"}) {
        report.insert(key, params[key]);
    }
    report.insert("first_sample", signal->first);
    return report;
}
} // namespace

CommandEntry mne::scan_p300_fif_command(std::function<std::string(std::string_view)> replay_file)
{
    auto entry = scan_p300_replay_command();
    entry.id = "scan.p300.replay_fif";
    entry.label = "Replay P300 from FIFF";
    entry.description = "Read all samples once from an open FIFF device's file. List four symbols per selection in flash order. The stimulus channel supplies the trigger samples and codes. Leaves the source position unchanged.";
    const JSONObject text{{"type", "string"}};
    const JSONObject symbol{{"type", "integer"}, {"minimum", 0}, {"maximum", 3}};
    const JSONObject symbols{{"type", "array"}, {"items", symbol}, {"minItems", 4}, {"maxItems", 4}};
    const JSONObject fields{{"symbols", symbols}, {"confirmed_sample", JSONObject{{"type", "integer"}, {"minimum", 0}}}};
    const JSONObject group{{"type", "object"}, {"properties", fields}, {"required", JSONArray{"symbols"}}, {"additionalProperties", false}};
    auto properties = entry.params["properties"].to_object();
    for (const auto* key : {"first_sample", "sfreq", "eeg_v"}) {
        properties.remove(key);
    }
    properties["selections"] = JSONObject{{"type", "array"}, {"items", group}, {"minItems", 2}, {"maxItems", 512}};
    properties["device"] = text;
    properties["stim"] = text;
    entry.params["properties"] = properties;
    entry.params["required"] = JSONArray{"device", "channel", "stim", "selections", "calibration_selections"};
    auto output = entry.result["properties"].to_object();
    auto required = entry.result["required"].to_array();
    for (const auto* key : {"device", "stim"}) {
        output[key] = text;
        required.append(key);
    }
    entry.result["properties"] = output;
    entry.result["required"] = required;
    const JSONObject order{{"symbols", JSONArray{1, 2, 3, 0}}};
    entry.examples = {JSONObject{{"device", "oddball"}, {"channel", "Pz"}, {"stim", "STI 014"}, {"calibration_selections", 1}, {"selections", JSONArray{order, order, order, order}}}};
    entry.handler = [find = std::move(replay_file)](const JSONObject& params) {
        return replay_p300(params, find(params["device"].to_string()));
    };
    return entry;
}

//=============================================================================================================

CommandEntry mne::scan_imagery_fif_command(std::function<std::string(std::string_view)> replay_file)
{
    auto entry = scan_imagery_replay_command();
    entry.id = "scan.imagery.replay_fif";
    entry.label = "Replay motor imagery from FIFF";
    entry.description = "Decode fixed-length C3/C4 trials starting at recorded left and right cue edges. Use absolute recording indices for independent confirmations. Leaves the source position unchanged.";
    const JSONObject text{{"type", "string"}};
    const JSONObject code{{"type", "integer"}, {"minimum", 1}, {"maximum", 65535}};
    const JSONObject length{{"type", "integer"}, {"minimum", 120}, {"maximum", 4096}};
    const JSONObject confirmation{{"type", JSONArray{"integer", "null"}}, {"minimum", 0}};
    auto fields = entry.params["properties"].to_object();
    fields.remove("sfreq");
    fields.remove("trials");
    fields.insert("confirmed_samples", JSONObject{{"type", "array"}, {"items", confirmation}, {"minItems", 4}, {"maxItems", 128}});
    auto output = entry.result["properties"].to_object();
    auto required = entry.result["required"].to_array();
    JSONArray inputs{"calibration_trials"};
    const JSONObject common{{"device", text}, {"c3", text}, {"c4", text}, {"stim", text}, {"left_code", code}, {"right_code", code}, {"trial_samples", length}};
    for (const auto& key : common.keys()) {
        fields.insert(key, common[key]);
        output.insert(key, common[key]);
        inputs.append(key);
        required.append(key);
    }
    output.insert("first_sample", JSONObject{{"type", "integer"}, {"minimum", 0}});
    required.append("first_sample");
    entry.params["properties"] = fields;
    entry.params["required"] = inputs;
    entry.result["properties"] = output;
    entry.result["required"] = required;
    entry.examples = {JSONObject{{"device", "imagery"}, {"c3", "C3"}, {"c4", "C4"}, {"stim", "STI 014"}, {"left_code", 1}, {"right_code", 2}, {"trial_samples", 150}, {"calibration_trials", 2}}};
    entry.handler = [find = std::move(replay_file)](const JSONObject& params) {
        return replay_imagery(params, find(params["device"].to_string()));
    };
    return entry;
}

//=============================================================================================================

CommandEntry mne::scan_alpha_fif_command(std::function<std::string(std::string_view)> replay_file)
{
    CommandEntry entry;
    entry.id = "scan.alpha.replay_fif";
    entry.label = "Replay alpha power from FIFF";
    entry.group = "Decoding";
    entry.description = "Recover each alpha power, frozen or sliding score and gauge level from one recorded EEG channel. Includes rejected windows and immediate blanks. No participant display.";
    const JSONObject text{{"type", "string"}};
    const JSONObject natural{{"type", "integer"}, {"minimum", 0}};
    const JSONObject positive{{"type", "integer"}, {"minimum", 1}};
    const JSONObject nonnegative{{"type", "number"}, {"minimum", 0}};
    const JSONObject nullable{{"type", JSONArray{"number", "null"}}};
    const auto complete = [](const JSONObject& fields) {
        return JSONObject{{"type", "object"}, {"properties", fields}, {"required", JSONArray::from_string_list(fields.keys())}, {"additionalProperties", false}};
    };
    const JSONObject baseline{{"type", "string"}, {"enum", JSONArray{"frozen", "sliding"}}};
    entry.params = complete({{"device", text}, {"channel", text}, {"baseline", baseline}});
    entry.params["required"] = JSONArray{"device", "channel"};
    const JSONObject fields({{"version", positive}, {"sample", natural}, {"stream_sample", natural}, {"time_s", nonnegative}, {"status", JSONObject{{"type", "string"}, {"enum", JSONArray{"gap", "rejected", "zero_variance", "calibrating", "feedback"}}}}, {"power_v2", JSONObject{{"type", JSONArray{"number", "null"}}, {"minimum", 0}}}, {"z_score", nullable}, {"level", JSONObject{{"type", JSONArray{"number", "null"}}, {"minimum", 0}, {"maximum", 1}}}});
    const auto model = complete({{"version", positive}, {"sample", natural}, {"reason", JSONObject{{"type", "string"}, {"enum", JSONArray{"calibration", "sliding"}}}}, {"window_ends", JSONObject{{"type", "array"}, {"items", natural}, {"minItems", 4}, {"maxItems", 4}}}, {"mean_v2", nonnegative}, {"sd_v2", nonnegative}});
    auto properties = fields;
    properties.insert("baseline_model", model);
    auto update = complete(properties);
    update["required"] = JSONArray::from_string_list(fields.keys());
    entry.result = complete({{"offline", JSONObject{{"type", "boolean"}}}, {"device", text}, {"channel", text}, {"baseline", baseline}, {"first_sample", natural}, {"sfreq", nonnegative}, {"window", positive}, {"hop", positive}, {"window_span_ns", natural}, {"updates", JSONObject{{"type", "array"}, {"minItems", 1}, {"maxItems", 4096}, {"items", update}}}});
    entry.examples = {JSONObject{{"device", "imagery"}, {"channel", "C3"}}};
    entry.handler = [find = std::move(replay_file)](const JSONObject& params) -> CommandOutcome {
        const auto signal = read_recording(find(params["device"].to_string()), params["channel"].to_std_string(), std::nullopt);
        if (!signal) {
            return std::unexpected(signal.error());
        }
        auto report = scan_alpha_series(signal->eeg, signal->first, signal->rate, params["baseline"].to_string("frozen"));
        if (!report) {
            return invalid(report.error());
        }
        report->insert("device", params["device"]);
        report->insert("channel", params["channel"]);
        return JSONValue(std::move(*report));
    };
    return entry;
}
