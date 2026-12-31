//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     analyze_visual_field.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Analyze visual-field decoding and controls on original-clock FIFF measurements.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "analyze_commands.h"
#include "analyze_schema.h"

#include <mne/acq/acq.h>
#include <mne/acq/fiff/acq_fiff.h>
#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/engine/engine.h>
#include <mne/io/io.h>
#include <mne/math/math.h>
#include <mne/ml/decoding/visual_field_p.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace mne;

namespace
{
// MNE-Python read_vectorview_selection(["Left-occipital", "Right-occipital"]), gradiometers only.
constexpr std::array sites{164, 171, 172, 173, 174, 191, 192, 193, 194, 203, 204, 211, 212, 213, 214, 231, 232, 233, 234, 243, 251, 252, 253, 254};

std::unexpected<CommandError> invalid_visual(std::string message)
{
    return std::unexpected(CommandError{"invalid_params", std::move(message), "Use the unfiltered MNE sample raw FIFF with STI 014 codes 3 and 4 and 48 good occipital gradiometers."});
}

CommandOutcome visual_field(const std::filesystem::path& path, const viz::JobContext& job)
{
    const auto raw = read_raw(path);
    if (!raw) {
        return invalid_visual(raw.error().what());
    }
    const auto first = static_cast<std::int64_t>(raw->first_samp);
    const auto length = static_cast<std::int64_t>(raw->last_samp) - first + 1;
    if (first < 0 || length < 1 || length > 1000000 || !std::ranges::contains(raw->info.ch_names, "STI 014") || std::ranges::contains(raw->info.bads, "STI 014")) {
        return invalid_visual("Expected a usable STI 014 channel and up to one million contiguous samples.");
    }
    if (!register_fiff_scheme().ok()) {
        return invalid_visual("FIFF replay is unavailable.");
    }
    auto device = AcquisitionDevice::open(DeviceURI{"fiff", utf8_from_path(path), {{"realtime", "0"}, {"stim", "STI 014"}}}.toString());
    if (!device) {
        return invalid_visual("Could not open this file as a FIFF replay.");
    }
    const auto stream = device->stream();
    const auto info = stream.info();
    if (!info || info->replayFirstSample != raw->first_samp || info->sfreq != raw->info.sfreq || info->channels.size() != raw->info.ch_names.size()) {
        return invalid_visual("The replay clock or sensor count differs from the FIFF header.");
    }
    const auto trigger = std::ranges::find(info->channels, "STI 014", &StreamChannelInfo::name);
    if (trigger == info->channels.end() || trigger->kind != StreamChannelKind::Stim) {
        return invalid_visual("STI 014 must be a stimulus channel.");
    }
    const auto stim = static_cast<std::size_t>(trigger - info->channels.begin());
    std::vector<std::size_t> picks;
    JSONArray channels;
    for (int site : sites) {
        for (int coil : {2, 3}) {
            const auto name = std::format("MEG {}{}", site, coil);
            const auto channel = std::ranges::find(info->channels, name, &StreamChannelInfo::name);
            if (channel == info->channels.end() || channel->kind != StreamChannelKind::Meg || channel->unit != StreamUnit::TeslaPerMeter ||
                channel->unitExponent != 0 || std::ranges::contains(raw->info.bads, name)) {
                return invalid_visual("Missing, bad or incorrectly calibrated gradiometer " + name + " (expected T/m).");
            }
            picks.push_back(static_cast<std::size_t>(channel - info->channels.begin()));
            channels.append(name);
        }
    }
    const auto samples = static_cast<std::size_t>(length);
    std::vector<detail::VisualExclusion> exclusions;
    for (const auto& annotation : raw->annotations) {
        const auto label = to_lower(annotation.description);
        if (!label.starts_with("bad") && !label.starts_with("edge")) {
            continue;
        }
        if (!annotation.ch_names.empty() && !std::ranges::contains(annotation.ch_names, "STI 014") &&
            std::ranges::none_of(picks, [&](std::size_t c) { return std::ranges::contains(annotation.ch_names, info->channels[c].name); })) {
            continue;
        }
        // Raw stores onsets in acquisition time. Round the two boundaries separately on that clock.
        const auto offset = [&](double seconds) {
            return std::nearbyint(seconds * info->sfreq) - static_cast<double>(first);
        };
        const double begin = offset(annotation.onset);
        const double end = offset(annotation.onset + annotation.duration);
        if (!std::isfinite(begin) || !std::isfinite(end) || annotation.duration < 0.0) {
            return invalid_visual("Invalid BAD or EDGE annotation timing.");
        }
        const double stop = std::max(begin + 1.0, end);
        if (begin < static_cast<double>(samples) && stop > 0) {
            exclusions.push_back({static_cast<std::size_t>(std::max(0.0, begin)), static_cast<std::size_t>(std::min(static_cast<double>(samples), stop))});
        }
    }
    StreamReaderOptions options;
    options.gating = true;
    auto reader = stream.reader(StreamReader::ReadMode::Lossless, options);
    if (!reader || !device->start().ok()) {
        return invalid_visual("Could not start lossless FIFF replay.");
    }
    std::vector<detail::VisualTrial> trials, replay;
    double previous = 0.0;
    std::size_t checked = 0;
    Matrix<double> meg(picks.size(), samples), block(info->channels.size(), 1024);
    std::size_t written = 0;
    while (written < samples) {
        if (job.cancelled()) {
            return std::unexpected(CommandError{"cancelled", "Cancelled", {}});
        }
        auto view = reader->acquire(1, std::chrono::seconds(10), 1024);
        if (!view) {
            return invalid_visual("FIFF replay ended before the last declared sample.");
        }
        const auto count = view->sampleCount();
        const auto target = StridedMatrixRef<double>::columnMajor(block.data_handle(), info->channels.size(), count);
        const bool valid = count && count <= samples - written && !view->lost() && view->firstSample() == written && decode(*view, target).ok();
        for (std::size_t i = 0; i < view->events().size(); ++i) {
            const auto& event = view->events()[i];
            if (event.code == 3 || event.code == 4) {
                replay.push_back({static_cast<std::size_t>(event.sample), static_cast<int>(event.code)});
            }
        }
        if (!reader->release(*view).ok() || !valid) {
            return invalid_visual("Lost samples or invalid calibration during FIFF replay.");
        }
        for (std::size_t j = 0; j < count; ++j) {
            const double code = block[stim, j];
            if (!std::isfinite(code) || code < 0.0 || code > 2147483647.0 || std::trunc(code) != code) {
                return invalid_visual("STI 014 must contain finite nonnegative integer trigger codes.");
            }
            if (written + j > 0 && code != previous && (code == 3.0 || code == 4.0)) {
                if (checked >= replay.size() || replay[checked].onset != written + j || replay[checked].code != static_cast<int>(code)) {
                    return invalid_visual("Visual markers differ from the recorded STI 014 samples.");
                }
                // FIFF replay emits every nonzero change. MNE find_events uses increasing transitions by default.
                if (code > previous) {
                    trials.push_back(replay[checked]);
                }
                ++checked;
            }
            previous = code;
            for (std::size_t c = 0; c < picks.size(); ++c) {
                meg[c, written + j] = block[picks[c], j];
            }
        }
        written += count;
        job.progress(0.9 * static_cast<double>(written) / static_cast<double>(samples), "Reading visual events and gradiometers");
    }
    device->close();
    if (checked != replay.size()) {
        return invalid_visual("Unexpected visual markers in the FIFF replay.");
    }
    job.progress(0.95, "Comparing held-out responses and controls");
    const auto scores = detail::decode_visual_trials(meg.view(), info->sfreq, trials, exclusions);
    if (!scores) {
        return invalid_visual(scores.error().what());
    }
    const auto array = [](const auto& values) {
        JSONArray result;
        for (const auto value : values) {
            result.append(value);
        }
        return result;
    };
    const auto classification = [&](const detail::VisualClassification& group) {
        return JSONObject{{"confusion", array(group.confusion)},
                          {"balanced_accuracy", group.balancedAccuracy},
                          {"predictions", array(group.predictions)},
                          {"correct_by_transition", array(group.correctByTransition)},
                          {"transition_balanced_accuracy", group.transitionBalancedAccuracy ? JSONValue(*group.transitionBalancedAccuracy) : JSONValue(nullptr)}};
    };
    const auto reweighted = [&](const std::optional<detail::VisualClassification>& group) {
        return group ? JSONValue(classification(*group)) : JSONValue(nullptr);
    };
    const auto estimate = [&](const detail::VisualEstimate& value) {
        return JSONObject{{"estimate", value.estimate}, {"standard_error", value.standardError}, {"leave_block_out", array(value.leaveBlockOut)}};
    };
    JSONArray uncertainty;
    for (const auto& stats : scores->uncertainty) {
        uncertainty.append(JSONObject{
            {"block_trials", stats.blockTrials},
            {"blocks", stats.response.leaveBlockOut.size()},
            {"response", estimate(stats.response)},
            {"pre_stimulus", estimate(stats.before)},
            {"opposite_previous", estimate(stats.oppositePrevious)},
            {"response_minus_pre_stimulus", estimate(stats.responseMinusBefore)},
            {"response_minus_opposite_previous", estimate(stats.responseMinusOrder)},
            {"reweighted_response", stats.reweightedResponse ? JSONValue(estimate(*stats.reweightedResponse)) : JSONValue(nullptr)},
            {"reweighted_pre_stimulus", stats.reweightedBefore ? JSONValue(estimate(*stats.reweightedBefore)) : JSONValue(nullptr)}});
    }
    JSONArray onsets, codes;
    for (const auto& trial : trials) {
        onsets.append(first + static_cast<std::int64_t>(trial.onset));
        codes.append(trial.code);
    }
    auto summary = std::format("MEG {:.1f}% · order {:.1f}%", 100 * scores->response.balancedAccuracy, 100 * scores->oppositePrevious.balancedAccuracy);
    if (!scores->uncertainty.empty()) {
        // Prefer the wider blocks to retain more of the temporal dependence in this run.
        const auto& stats = scores->uncertainty.back();
        summary += std::format(" · difference {:+.2f} percentage points, paired SE {:.2f} ({}-trial blocks, one run)",
                               100 * stats.responseMinusOrder.estimate, 100 * stats.responseMinusOrder.standardError, stats.blockTrials);
    } else {
        summary += " · insufficient complete blocks retaining both classes for an uncertainty estimate";
    }
    return JSONObject{{"summary", summary},
                      {"first_sample", first},
                      {"samples", samples},
                      {"sfreq", info->sfreq},
                      {"unit", "T/m"},
                      {"channels", channels},
                      {"event_samples", onsets},
                      {"event_codes", codes},
                      {"training_trials", scores->training},
                      {"test_trials", trials.size() - scores->training},
                      {"baseline_samples", scores->baseline},
                      {"first_lag", scores->firstLag},
                      {"last_lag", scores->lastLag},
                      {"control_shift", scores->controlShift},
                      {"first_test_pattern", array(scores->firstPattern)},
                      {"response", classification(scores->response)},
                      {"pre_stimulus", classification(scores->before)},
                      {"opposite_previous", classification(scores->oppositePrevious)},
                      {"training_transitions", array(scores->trainingTransitions)},
                      {"test_transitions", array(scores->testTransitions)},
                      {"reweighted_response", reweighted(scores->reweightedResponse)},
                      {"reweighted_pre_stimulus", reweighted(scores->reweightedBefore)},
                      {"uncertainty", JSONObject{{"method", "paired_contiguous_block_jackknife"}, {"scope", "Fixed predictions in one run. Omit 4 or 8 consecutive held-out trials per replicate. Each width needs at least four complete blocks and both classes after every omission."}, {"estimates", uncertainty}}},
                      {"limitation", "One run. Check stimulus order and counts of repeated labels before interpreting neural accuracy."}};
}
} // namespace

void AnalyzeCommands::register_visual_field_command()
{
    CommandEntry entry;
    entry.group = "Decoding";
    entry.id = "analyze.decode.visual_field";
    entry.label = "Decode visual field";
    entry.description = "Classify left and right visual responses in MNE sample FIFF from 48 gradiometers. Compare pre-stimulus and previous-label controls.";
    entry.params = analyze_object_schema(JSONObject{{"file", analyze_file_property("Raw FIFF", "MNE sample raw FIFF with stimulus codes 3 and 4.").without({"default"})}}, {"file"});
    entry.examples = {JSONObject{{"file", "MEG/sample/sample_audvis_raw.fif"}}};
    entry.result = analyze_result_schema("{job, label}. Result includes original event samples and codes, sensor names, timing, split and response, pre_stimulus and opposite_previous confusion counts LL, LR, RL, RR with balanced accuracy. Transition counts use previous/current label order LL, LR, RL, RR. Reweighted fits require all four training transitions and unique decisions. Paired block jackknife estimates describe within-run sensitivity only.");
    entry.effects = EffectConfigure;
    const auto label = entry.label;
    add_job(std::move(entry), [label](const JSONObject& params) -> std::expected<viz::JobPlan, CommandError> {
        std::error_code error;
        const auto path = std::filesystem::absolute(path_from_utf8(params["file"].to_string()), error);
        if (error || !std::filesystem::is_regular_file(path, error)) {
            return std::unexpected(CommandError{"not_found", "Raw FIFF recording not found.", "Choose sample_audvis_raw.fif from MNE-sample-data/MEG/sample."});
        }
        viz::JobPlan plan;
        plan.label = label;
        plan.work = [path](const viz::JobContext& job) {
            return visual_field(path, job);
        };
        return plan;
    });
}
