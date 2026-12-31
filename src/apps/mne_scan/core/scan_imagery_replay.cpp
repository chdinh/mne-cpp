//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_imagery_replay.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Causal C3/C4 filtering and chronological motor imagery evaluation.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_imagery_replay.h"
#include <mne/dsp/dsp.h>
#include <mne/ml/decoding/riemannian_mdm.h>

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
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{
constexpr int left = 0;
constexpr int right = 1;
constexpr int abstain = 2;

std::unexpected<CommandError> invalid(std::string message)
{
    return std::unexpected(CommandError{"invalid_params", std::move(message), "Use non-overlapping C3 and C4 trials in volts. Include left and right targets in calibration and each evaluation interval."});
}

struct Trial
{
    std::int64_t first;
    std::int64_t last;
    int target;
    std::optional<std::int64_t> confirmation;
    Matrix<double> covariance{2, 2};
};

std::expected<Trial, CommandError> extract(const JSONValue& input, std::size_t index, std::int64_t previous, double rate, std::size_t settle, IIRStreamFilter& filter, const ScanImageryRecording* recording)
{
    const auto& c3 = input["c3_v"].to_array();
    const auto& c4 = input["c4_v"].to_array();
    const auto first = input["first_sample"].to_integer();
    const auto target = input["target"].to_string();
    if (!input["first_sample"].is_integer() || first <= previous || (target != "left" && target != "right")) {
        return invalid(std::format("Check the first sample and target of trial {}. Start after all earlier trials and confirmations.", index));
    }
    const auto n = recording ? recording->trialSamples : c3.size();
    if ((!recording && n != c4.size()) || n < settle + static_cast<std::size_t>(std::ceil(rate)) ||
        first > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(n - 1)) {
        return invalid(std::format("Trial {} needs equal sample counts and at least one full second after {} filter warm-up samples.", index, settle));
    }
    Trial trial{first, first + static_cast<std::int64_t>(n - 1), target == "left" ? left : right, {}};
    if (input.to_object().contains("confirmed_sample")) {
        const auto& confirmation = input["confirmed_sample"];
        if (!confirmation.is_integer() || confirmation.to_integer() < trial.last) {
            return invalid(std::format("Confirm trial {} only once its last sample is available.", index));
        }
        trial.confirmation = confirmation.to_integer();
    }
    std::size_t offset = 0;
    if (recording) {
        const auto last = recording->firstSample + static_cast<std::int64_t>(recording->c3.size() - 1);
        if (first < recording->firstSample || trial.confirmation.value_or(trial.last) > last) {
            return invalid(std::format("Trial {} or its confirmation falls outside the recording.", index));
        }
        offset = static_cast<std::size_t>(first - recording->firstSample);
    }
    Matrix<double> data(2, n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t row = 0; row < 2; ++row) {
            const double value = recording ? (row == 0 ? recording->c3 : recording->c4)[offset + i]
                                           : (row == 0 ? c3 : c4)[i].to_double(std::numeric_limits<double>::quiet_NaN());
            if (!std::isfinite(value) || std::abs(value) > 100e-6) {
                return invalid(std::format("Trial {} C{} at sample {} is missing or exceeds 100 microvolts.", index, row + 3, first + static_cast<std::int64_t>(i)));
            }
            data[row, i] = value;
        }
    }
    // Trial-local filter state keeps even the warm-up separate across the split.
    filter.reset();
    if (!filter.process(data.view())) {
        return invalid("Could not filter the EEG trial.");
    }
    const auto count = static_cast<double>(n - settle);
    for (std::size_t row = 0; row < 2; ++row) {
        double mean = 0.0;
        for (auto i = settle; i < n; ++i) {
            mean += data[row, i];
        }
        mean /= count;
        for (auto i = settle; i < n; ++i) {
            data[row, i] -= mean;
        }
    }
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            double sum = 0.0;
            for (auto i = settle; i < n; ++i) {
                sum += data[row, i] * data[col, i];
            }
            trial.covariance[row, col] = trial.covariance[col, row] = sum / (count - 1);
        }
    }
    return trial;
}

JSONArray covariance_values(MatrixView<const double> c)
{
    return JSONArray{JSONArray{c[0, 0], c[0, 1]}, JSONArray{c[1, 0], c[1, 1]}};
}

JSONObject scoring_model(const RiemannianMDM& model, int version, std::int64_t sample)
{
    return JSONObject{{"version", version}, {"sample", sample}, {"reason", version == 1 ? "calibration" : "confirmed"}, {"left_mean_v2", covariance_values(model.classMean(left))}, {"right_mean_v2", covariance_values(model.classMean(right))}};
}

struct Counts
{
    int confusion[2][3]{};

    JSONObject json() const
    {
        const auto& a = confusion[left];
        const auto& b = confusion[right];
        const double sensitivity = static_cast<double>(a[left]) / (a[0] + a[1] + a[2]);
        const double specificity = static_cast<double>(b[right]) / (b[0] + b[1] + b[2]);
        return {{"confusion", JSONArray{JSONArray{a[0], a[1], a[2]}, JSONArray{b[0], b[1], b[2]}}},
                {"balanced_accuracy", (sensitivity + specificity) / 2}};
    }
};

struct CursorDecision
{
    int prediction;
    double position;
};

// Negative means the participant's left. The instructed target never enters the decoder.
CursorDecision imagery_decision(double a, double b)
{
    if (std::abs(a - b) <= 64 * std::numeric_limits<double>::epsilon() * std::max({1.0, a, b})) {
        return {abstain, 0.0};
    }
    return {a < b ? left : right, (a - b) / (a + b)};
}

struct Evaluation
{
    Counts total, before, after;

    JSONObject decide(const RiemannianMDM& decoder, const Trial& trial, bool shifted)
    {
        const auto distances = decoder.distances(trial.covariance.view());
        const double a = distances.at(left);
        const double b = distances.at(right);
        const auto [chosen, position] = imagery_decision(a, b);
        ++total.confusion[trial.target][chosen];
        ++(shifted ? after : before).confusion[trial.target][chosen];
        return {{"left_distance", a}, {"right_distance", b}, {"cursor", position}, {"prediction", chosen == abstain ? JSONValue(nullptr) : JSONValue(chosen == left ? "left" : "right")}};
    }

    JSONObject report(bool drift) const
    {
        JSONObject out{{"held_out", total.json()}};
        if (drift) {
            out.insert("before_drift", before.json());
            out.insert("after_drift", after.json());
        }
        return out;
    }
};

CommandOutcome replay(const JSONObject& params, const ScanImageryRecording* recording)
{
    const auto& trials = params["trials"].to_array();
    const auto train = static_cast<std::size_t>(params["calibration_trials"].to_integer());
    const bool adaptive = params.contains("adaptation_step");
    const auto step = params["adaptation_step"].to_double();
    const bool split = params.contains("drift_trial");
    const auto drift = split ? static_cast<std::size_t>(params["drift_trial"].to_integer()) : trials.size();
    const double rate = params["sfreq"].to_double();
    if (!(rate >= 80 && rate <= 1024) || !params["calibration_trials"].is_integer() || train < 2 || train >= trials.size() ||
        (split && (!params["drift_trial"].is_integer() || drift <= train || drift >= trials.size())) ||
        (adaptive && !(step > 0 && step <= 1))) {
        return invalid("Check the sampling rate, calibration and drift split. Omit adaptation_step to freeze or choose a step above zero and at most one.");
    }
    const auto settle = static_cast<std::size_t>(std::llround(0.5 * rate));
    IIRStreamFilter filter(IIRFilter::designButterworth(4, IIRFilter::BandPass, 8, 30, rate), 2);
    std::vector<Trial> data;
    data.reserve(trials.size());
    std::int64_t previous = -1;
    std::array<int, 3> observed{};
    for (std::size_t i = 0; i < trials.size(); ++i) {
        auto trial = extract(trials[i], i, previous, rate, settle, filter, recording);
        if (!trial) {
            return std::unexpected(trial.error());
        }
        previous = trial->confirmation.value_or(trial->last);
        observed[i < train ? 0 : i < drift ? 1
                                           : 2] |= 1 << trial->target;
        data.push_back(std::move(*trial));
    }
    if (observed[0] != 3 || observed[1] != 3 || (split && observed[2] != 3)) {
        return invalid("Balanced accuracy needs both targets in each evaluation interval and calibration.");
    }
    std::vector<MatrixView<const double>> covariances;
    std::vector<int> labels;
    for (std::size_t i = 0; i < train; ++i) {
        covariances.push_back(data[i].covariance.view());
        labels.push_back(data[i].target);
    }
    RiemannianMDM model;
    model.fit(covariances, labels);
    const auto frozen = model;
    int version = 1;
    const auto& lastCalibration = data[train - 1];
    JSONArray models{scoring_model(frozen, version, lastCalibration.confirmation.value_or(lastCalibration.last))};
    Evaluation fixed, updated;
    JSONArray decisions;
    for (std::size_t i = train; i < trials.size(); ++i) {
        const auto& trial = data[i];
        const auto& c = trial.covariance;
        JSONObject row{{"trial", i}, {"first_sample", trial.first}, {"window_begin", trial.first + static_cast<std::int64_t>(settle)}, {"decision_sample", trial.last}, {"target", trials[i]["target"]}, {"covariance_v2", covariance_values(c.view())}, {"frozen", fixed.decide(frozen, trial, i >= drift)}};
        if (adaptive) {
            row.insert("model_version", version);
            row.insert("adaptive", updated.decide(model, trial, i >= drift));
            row.insert("update_reason", trial.confirmation ? "confirmed" : "unconfirmed");
            if (trial.confirmation) {
                const auto start = std::chrono::steady_clock::now();
                model.updateSupervised(c.view(), trial.target, step);
                const auto elapsed = std::chrono::steady_clock::now() - start;
                row.insert("update_ns", std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
                row.insert("update_sample", *trial.confirmation);
                models.append(scoring_model(model, ++version, *trial.confirmation));
            }
        }
        decisions.append(std::move(row));
    }
    JSONObject result{{"offline", true}, {"sfreq", rate}, {"band_hz", JSONArray{8, 30}}, {"butterworth_order", 4}, {"settle_samples", settle}, {"calibration_trials", train}, {"calibration_end", lastCalibration.last}, {"scoring_models", std::move(models)}, {"frozen", fixed.report(split)}, {"decisions", std::move(decisions)}};
    if (split) {
        result.insert("drift_trial", drift);
    }
    if (adaptive) {
        result.insert("adaptation_step", step);
        result.insert("adaptive", updated.report(split));
    }
    return result;
}

CommandOutcome evaluate(const JSONObject& params, const ScanImageryRecording* recording)
{
    try {
        return replay(params, recording);
    } catch (const std::invalid_argument& error) {
        return invalid(std::format("Check the two EEG channels for flat or dependent signals. {}", error.what()));
    } catch (const std::runtime_error& error) {
        return invalid(std::format("Cannot resolve trial covariances. {}", error.what()));
    }
}

JSONObject example()
{
    JSONArray trials;
    for (int i = 0; i < 8; ++i) {
        JSONArray c3, c4;
        const bool rightHand = i % 2 != 0;
        const double gain = i < 4 ? 1 : 3;
        for (int j = 0; j < 150; ++j) {
            const double t = j / 100.0;
            c3.append((rightHand ? 3 : 6) * gain * 1e-6 * std::sin(2 * std::numbers::pi * 10 * t + 0.13 * i));
            c4.append((rightHand ? 6 : 3) * 1e-6 * std::sin(2 * std::numbers::pi * 12 * t - 0.31 * i));
        }
        trials.append(JSONObject{{"first_sample", 1000 + 160 * i}, {"confirmed_sample", 1152 + 160 * i}, {"target", rightHand ? "right" : "left"}, {"c3_v", std::move(c3)}, {"c4_v", std::move(c4)}});
    }
    return {{"sfreq", 100}, {"calibration_trials", 2}, {"drift_trial", 4}, {"adaptation_step", 0.75}, {"trials", trials}};
}
} // namespace

CommandOutcome mne::scan_evaluate_imagery(const JSONObject& params, const ScanImageryRecording& recording)
{
    const auto n = recording.c3.size();
    if (n == 0 || recording.c4.size() != n || recording.firstSample < 0 ||
        recording.trialSamples < 120 || recording.trialSamples > 4096 ||
        recording.firstSample > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(n - 1)) {
        return invalid("Check the C3/C4 sample counts, recording origin and trial length.");
    }
    return evaluate(params, &recording);
}

//=============================================================================================================

ScanFrameSchedule::Request mne::scan_imagery_cursor(std::uint64_t event, const JSONObject& decision, bool adaptive,
                                                    ScanFrameSchedule::Time decided)
{
    ScanFrameSchedule::Request request{event, -1, {}};
    const auto& first = decision["first_sample"];
    const auto& window = decision["window_begin"];
    const auto& sample = decision["decision_sample"];
    const auto target = decision["target"].to_string();
    if (!first.is_integer() || first.to_integer() < 0 || !window.is_integer() || window.to_integer() <= first.to_integer() ||
        !sample.is_integer() || sample.to_integer() <= window.to_integer() || (target != "left" && target != "right")) {
        return request;
    }
    request.sample = sample.to_integer();
    const auto& scores = decision[adaptive ? "adaptive" : "frozen"];
    const double a = scores["left_distance"].to_double(-1);
    const double b = scores["right_distance"].to_double(-1);
    if (a < 0 || b < 0 || !std::isfinite(a + b)) {
        return request;
    }
    const auto [chosen, position] = imagery_decision(a, b);
    const auto& reported = scores["prediction"];
    if (!scores["cursor"].is_number() || scores["cursor"].to_double() != position ||
        (chosen == abstain ? !reported.is_null() : reported.to_string() != (chosen == left ? "left" : "right"))) {
        return request;
    }
    using Target = ScanFrameSchedule::Target;
    request.visual = ScanFrameSchedule::Cursor{position, decided, target == "left" ? Target::Left : Target::Right};
    return request;
}

//=============================================================================================================

CommandEntry mne::scan_imagery_replay_command()
{
    CommandEntry entry;
    entry.id = "scan.imagery.replay";
    entry.label = "Replay motor imagery";
    entry.group = "Decoding";
    entry.description = "Compare frozen and supervised Riemannian decoding on separate C3 and C4 trials in volts. Negative cursor means participant left. No device or participant display.";
    const JSONObject real{{"type", "number"}};
    const JSONObject natural{{"type", "integer"}, {"minimum", 0}};
    const JSONObject positive{{"type", "integer"}, {"minimum", 1}};
    const JSONObject fraction{{"type", "number"}, {"minimum", 0}, {"maximum", 1}};
    const JSONObject rate{{"type", "number"}, {"minimum", 80}, {"maximum", 1024}};
    const JSONObject side{{"type", "string"}, {"enum", JSONArray{"left", "right"}}};
    const auto array = [](const JSONObject& element, int low, int high) {
        return JSONObject{{"type", "array"}, {"items", element}, {"minItems", low}, {"maxItems", high}};
    };
    const auto object = [](const JSONObject& properties, const JSONArray& required) {
        return JSONObject{{"type", "object"}, {"properties", properties}, {"required", required}, {"additionalProperties", false}};
    };
    const auto samples = array(real, 120, 4096);
    const auto trial = object({{"first_sample", natural}, {"target", side}, {"c3_v", samples}, {"c4_v", samples}, {"confirmed_sample", natural}},
                              {"first_sample", "target", "c3_v", "c4_v"});
    entry.params = object({{"sfreq", rate}, {"trials", array(trial, 4, 128)}, {"calibration_trials", positive}, {"drift_trial", positive}, {"adaptation_step", fraction}},
                          {"sfreq", "trials", "calibration_trials"});
    const JSONObject prediction{{"type", JSONArray{"string", "null"}}, {"enum", JSONArray{"left", "right", nullptr}}};
    const JSONObject cursor{{"type", "number"}, {"minimum", -1}, {"maximum", 1}};
    const auto decision = object({{"left_distance", real}, {"right_distance", real}, {"cursor", cursor}, {"prediction", prediction}},
                                 {"left_distance", "right_distance", "cursor", "prediction"});
    const auto covariance = array(array(real, 2, 2), 2, 2);
    const JSONObject reason{{"type", "string"}, {"enum", JSONArray{"calibration", "confirmed"}}};
    const auto model = object({{"version", positive}, {"sample", natural}, {"reason", reason}, {"left_mean_v2", covariance}, {"right_mean_v2", covariance}},
                              {"version", "sample", "reason", "left_mean_v2", "right_mean_v2"});
    const auto row = object({{"trial", positive}, {"first_sample", natural}, {"window_begin", natural}, {"decision_sample", natural}, {"target", side}, {"covariance_v2", covariance}, {"frozen", decision}, {"adaptive", decision}, {"model_version", positive}, {"update_reason", JSONObject{{"type", "string"}}}, {"update_sample", natural}, {"update_ns", natural}},
                            {"trial", "first_sample", "window_begin", "decision_sample", "target", "covariance_v2", "frozen"});
    const auto stats = object({{"confusion", array(array(natural, 3, 3), 2, 2)}, {"balanced_accuracy", fraction}}, {"confusion", "balanced_accuracy"});
    const auto scores = object({{"held_out", stats}, {"before_drift", stats}, {"after_drift", stats}}, {"held_out"});
    JSONObject report{{"offline", JSONObject{{"type", "boolean"}}}, {"sfreq", rate}, {"band_hz", array(real, 2, 2)}, {"butterworth_order", positive}, {"settle_samples", positive}, {"calibration_trials", positive}, {"calibration_end", natural}, {"scoring_models", array(model, 1, 127)}, {"frozen", scores}, {"decisions", array(row, 2, 126)}};
    const auto required = JSONArray::from_string_list(report.keys());
    report.insert("drift_trial", positive);
    report.insert("adaptation_step", fraction);
    report.insert("adaptive", scores);
    entry.result = object(report, required);
    entry.examples = {example()};
    entry.handler = [](const JSONObject& params) {
        return evaluate(params, nullptr);
    };
    return entry;
}
