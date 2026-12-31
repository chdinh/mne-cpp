//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_p300_fif.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Replay recorded EEG and stimulus pulses through Scan's P300 classifier.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_p300_replay.h"
#include <mne/acq/acq.h>
#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/io/io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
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
    return std::unexpected(CommandError{"invalid_params", std::move(message), "Use device.open with a contiguous fiff:// recording, an EEG channel in volts and a stimulus channel with pulses 1 (standard) and 2 (target)."});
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
    std::vector<double> eeg, stim;
    std::int64_t first;
    double rate;
};

// Use the same scaled samples as Scan, with backpressure only on a private file replay.
// No URI, acquisition control or device handle from the caller reaches this reader.
std::expected<Recording, CommandError> read_recording(const std::string& file, const std::string& channel, const std::string& stim)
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
        if (bad == channel || bad == stim) {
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
    const auto stimIndex = channel_index(*info, stim, StreamChannelKind::Stim);
    if (!eegIndex || !stimIndex) {
        return invalid("Check the EEG and stimulus channel names, types and units in the recording.");
    }
    auto reader = stream.reader(StreamReader::ReadMode::Lossless, {.gating = true});
    if (!reader || !device->start().ok()) {
        return invalid("Could not start the private FIFF replay.");
    }
    const auto length = static_cast<std::size_t>(count);
    Recording signal{std::vector<double>(length), std::vector<double>(length), raw->first_samp, info->sfreq};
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
        if ((*view)->firstSample() != offset || n > length - offset || !read(*eegIndex, signal.eeg) || !read(*stimIndex, signal.stim) || !view->release().ok()) {
            return invalid("The FIFF stream lost samples or could not be decoded.");
        }
        offset += n;
    }
    if (!device->stop().ok()) {
        return invalid("The FIFF replay did not finish cleanly.");
    }
    return signal;
}

CommandOutcome replay(const JSONObject& params, const std::string& file, const CommandEntry::Handler& evaluate)
{
    const auto signal = read_recording(file, params["channel"].to_std_string(), params["stim"].to_std_string());
    if (!signal) {
        return std::unexpected(signal.error());
    }
    const auto& plan = params["selections"].to_array();
    JSONArray selections, flashes, eeg;
    int previous = 0;
    for (std::size_t i = 0; i < signal->eeg.size(); ++i) {
        eeg.append(signal->eeg[i]);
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
    input["eeg_v"] = std::move(eeg);
    input["selections"] = std::move(selections);
    auto result = evaluate(input);
    if (!result) {
        return result;
    }
    auto report = result->to_object();
    report.insert("device", params["device"]);
    report.insert("stim", params["stim"]);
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
    entry.handler = [find = std::move(replay_file), evaluate = std::move(entry.handler)](const JSONObject& params) {
        return replay(params, find(params["device"].to_string()), evaluate);
    };
    return entry;
}
