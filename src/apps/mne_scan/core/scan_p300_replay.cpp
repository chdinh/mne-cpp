//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_p300_replay.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Trigger-locked P300 classification and chronological evaluation in MNE Scan.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_p300_replay.h"
#include <mne/ml/decoding/adaptive_lda_p.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace mne;

namespace
{
using Learner = mne::detail::AdaptiveLDA;
using Clock = std::chrono::steady_clock;

struct Flash
{
    std::int64_t sample = 0;
    std::int64_t end = 0;
    int symbol = 0;
    int label = 0;
    double baseline = 0.0;
    std::array<double, 1> feature{};

    Learner::Trial trial() const
    {
        return {end, feature};
    }
};

struct Selection
{
    std::array<Flash, 4> flashes{};
    int target = -1;
    std::optional<std::int64_t> confirmation;
};

// One count per flash. A tie for best symbol leaves the selection unanswered.
struct Scores
{
    int confusion[2][2]{};
    int selections = 0;
    int correct = 0;

    JSONObject json() const
    {
        const auto& c = confusion;
        const double tnr = static_cast<double>(c[0][0]) / (c[0][0] + c[0][1]);
        const double tpr = static_cast<double>(c[1][1]) / (c[1][0] + c[1][1]);
        return {{"confusion", JSONArray{JSONArray{c[0][0], c[0][1]}, JSONArray{c[1][0], c[1][1]}}},
                {"balanced_accuracy", (tnr + tpr) / 2},
                {"selections", selections},
                {"selection_accuracy", static_cast<double>(correct) / selections}};
    }
};

struct Comparison
{
    Scores total, before, after;

    JSONObject json() const
    {
        JSONObject out{{"held_out", total.json()}};
        if (before.selections && after.selections) {
            out.insert("before_drift", before.json());
            out.insert("after_drift", after.json());
        }
        return out;
    }
};

struct Prediction
{
    double best = -std::numeric_limits<double>::infinity();
    int symbol = -1;
    std::array<int, 4> labels{};

    void add(std::size_t i, int candidate, int label, double odds)
    {
        labels[i] = label;
        if (odds > best) {
            best = odds;
            symbol = candidate;
        } else if (odds == best) {
            symbol = -1;
        }
    }

    JSONValue evaluate(const Selection& group, Comparison& report, bool afterDrift) const
    {
        for (auto* scores : {&report.total, afterDrift ? &report.after : &report.before}) {
            ++scores->selections;
            scores->correct += symbol == group.target;
            for (std::size_t i = 0; i < labels.size(); ++i) {
                ++scores->confusion[group.flashes[i].label][labels[i]];
            }
        }
        return symbol < 0 ? JSONValue(nullptr) : JSONValue(symbol);
    }
};

std::unexpected<CommandError> invalid(std::string message)
{
    return std::unexpected(CommandError{"invalid_params", std::move(message), "Use contiguous EEG in volts, disjoint epochs and chronological four-symbol selections. Code 1 is standard and 2 is target."});
}

// Only borrow samples. FIFF runs stay in native volts and inline inputs do not
// need a second recording-sized buffer, even for sparse flash schedules.
struct Samples
{
    std::span<const double> volts;
    const JSONArray* json = nullptr;

    std::size_t size() const
    {
        return json ? json->size() : volts.size();
    }
    double operator[](std::size_t index) const
    {
        return json ? (*json)[index].to_double(std::numeric_limits<double>::quiet_NaN()) : volts[index];
    }
};

struct Epochs
{
    Samples eeg;
    std::int64_t first;
    std::int64_t pre;
    std::int64_t start;
    std::int64_t stop;

    std::expected<std::vector<Selection>, CommandError> extract(const JSONArray& input) const
    {
        if (eeg.size() == 0 || first < 0 || first > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(eeg.size() - 1)) {
            return invalid("EEG sample indices exceed the recording clock.");
        }
        const auto last = first + static_cast<std::int64_t>(eeg.size() - 1);
        auto previous = first - 1;
        std::vector<Selection> groups(input.size());
        for (std::size_t k = 0; k < input.size(); ++k) {
            const auto& entry = input[k];
            auto& group = groups[k];
            std::array<bool, 4> seen{};
            for (std::size_t j = 0; j < group.flashes.size(); ++j) {
                const auto& stimulus = entry["flashes"][j];
                auto& flash = group.flashes[j];
                if (!stimulus["sample"].is_integer() || !stimulus["symbol"].is_integer() || !stimulus["code"].is_integer()) {
                    return invalid(std::format("Selection {} flash {} needs integer sample, symbol and code.", k, j));
                }
                if (stimulus["sample"].to_integer() < 0 || stimulus["symbol"].to_integer() < 0 || stimulus["symbol"].to_integer() > 3 ||
                    stimulus["code"].to_integer() < 1 || stimulus["code"].to_integer() > 2) {
                    return invalid(std::format("Selection {} flash {} has an invalid sample, symbol or code.", k, j));
                }
                flash.symbol = stimulus["symbol"].to_int();
                flash.label = stimulus["code"].to_int() - 1;
                flash.sample = stimulus["sample"].to_integer();
                if (seen[flash.symbol] || (flash.label == 1 && group.target >= 0)) {
                    return invalid(std::format("Selection {} needs four distinct symbols and exactly one target.", k));
                }
                seen[flash.symbol] = true;
                if (flash.label == 1) {
                    group.target = flash.symbol;
                }
                if (flash.sample - pre <= previous || flash.sample > last - (stop - 1)) {
                    return invalid(std::format("Selection {} flash {} overlaps an earlier interval, precedes confirmation or extends beyond the EEG.", k, j));
                }
                flash.end = flash.sample + (stop - 1);
                previous = flash.end;
                const auto offset = flash.sample - first;
                double response = 0;
                for (auto i = -pre; i < stop; ++i) {
                    const double v = eeg[static_cast<std::size_t>(offset + i)];
                    if (!std::isfinite(v) || std::abs(v) > 100e-6) {
                        return invalid(std::format("Reject selection {} flash {} at sample {}. EEG is missing or exceeds 100 microvolts.", k, j, flash.sample + i));
                    }
                    if (i < 0) {
                        flash.baseline += v;
                    } else if (i >= start) {
                        response += v;
                    }
                }
                flash.baseline /= static_cast<double>(pre);
                flash.feature[0] = response / static_cast<double>(stop - start) - flash.baseline;
            }
            if (group.target < 0) {
                return invalid(std::format("Selection {} has no independently labelled target.", k));
            }
            if (entry.to_object().contains("confirmed_sample")) {
                const auto& sample = entry["confirmed_sample"];
                if (!sample.is_integer() || sample.to_integer() < previous || sample.to_integer() > last) {
                    return invalid(std::format("Confirm selection {} only after all responses, within the recording.", k));
                }
                previous = sample.to_integer();
                group.confirmation = previous;
            }
        }
        return groups;
    }
};

JSONObject scoring_model(const Learner::Discriminant& model, int version, std::int64_t sample)
{
    // Keep the offset from the reference mean. Combining it with the bias
    // would lose the precision of small differences on a large common offset.
    return JSONObject{{"version", version}, {"sample", sample}, {"reason", version == 1 ? "calibration" : "confirmed"}, {"origin_v", model.origin[0]}, {"weight_per_v", model.weights[0, 0]}, {"bias", model.bias[1]}};
}

CommandOutcome replay(const JSONObject& params, Samples samples)
{
    const auto& selections = params["selections"].to_array();
    const auto train = static_cast<std::size_t>(params["calibration_selections"].to_integer());
    const bool adaptive = params.contains("forgetting");
    const double forgetting = params["forgetting"].to_double(1.0);
    const auto drift = static_cast<std::size_t>(params["drift_selection"].to_integer(static_cast<std::int64_t>(selections.size())));
    const double rate = params["sfreq"].to_double();
    if (params["channel"].to_string().empty() || !params["first_sample"].is_integer() || !params["calibration_selections"].is_integer() ||
        train == 0 || train >= selections.size() || !std::isfinite(rate) || rate < 50 || rate > 4000 || !(forgetting > 0 && forgetting <= 1)) {
        return invalid("Supply a named EEG channel, an integer first sample, calibration and at least one later test selection.");
    }
    if (params.contains("drift_selection") && (!params["drift_selection"].is_integer() || drift <= train || drift >= selections.size())) {
        return invalid("Set drift_selection to the first zero-based drifted selection with held-out data on both sides.");
    }
    const Epochs timing{samples, params["first_sample"].to_integer(), std::llround(rate * 0.2), std::llround(rate * 0.25), std::llround(rate * 0.45)};
    const auto groups = timing.extract(selections);
    if (!groups) {
        return std::unexpected(groups.error());
    }
    std::vector<Learner::Trial> calibration;
    std::vector<int> labels;
    calibration.reserve(train * 4);
    labels.reserve(train * 4);
    for (std::size_t i = 0; i < train; ++i) {
        for (const auto& flash : (*groups)[i].flashes) {
            calibration.push_back(flash.trial());
            labels.push_back(flash.label);
        }
    }
    Learner model;
    if (!model.fit(calibration, labels, 2, 0.1, forgetting)) {
        return invalid("Calibration needs finite within-class variation in the baseline-corrected response.");
    }
    const auto frozen = model.discriminant();
    Comparison fixed, updated;
    int version = 1;
    const auto& lastCalibration = (*groups)[train - 1];
    JSONArray models{scoring_model(frozen, version, lastCalibration.confirmation.value_or(lastCalibration.flashes.back().end))};
    JSONArray results;
    for (std::size_t i = train; i < groups->size(); ++i) {
        const auto& group = (*groups)[i];
        const bool update = adaptive && group.confirmation.has_value();
        Prediction calibrated, current;
        JSONArray flashes;
        for (std::size_t j = 0; j < group.flashes.size(); ++j) {
            const auto& flash = group.flashes[j];
            std::array<double, 2> scores{};
            const int prediction = frozen.predict(flash.trial(), scores);
            if (prediction < 0) {
                return invalid("Invalid frozen discriminant.");
            }
            calibrated.add(j, flash.symbol, prediction, scores[1]);
            JSONObject item{{"sample", flash.sample}, {"symbol", flash.symbol}, {"code", flash.label + 1}, {"baseline_begin", flash.sample - timing.pre}, {"response_begin", flash.sample + timing.start}, {"decision_sample", flash.end}, {"baseline_v", flash.baseline}, {"feature_v", flash.feature[0]}, {"frozen_code", prediction + 1}, {"frozen_log_odds", scores[1]}};
            if (adaptive) {
                const int label = update ? model.predictForUpdate(flash.trial(), scores) : model.predict(flash.trial(), scores);
                if (label < 0) {
                    return invalid("Invalid adaptive discriminant.");
                }
                current.add(j, flash.symbol, label, scores[1]);
                item.insert("adaptive_code", label + 1);
                item.insert("adaptive_log_odds", scores[1]);
            }
            flashes.append(std::move(item));
        }
        JSONObject row{{"selection", i}, {"target", group.target}, {"flashes", std::move(flashes)}, {"frozen_symbol", calibrated.evaluate(group, fixed, i >= drift)}};
        if (adaptive) {
            row.insert("adaptive_symbol", current.evaluate(group, updated, i >= drift));
            row.insert("model_version", version);
            row.insert("update_reason", update ? "confirmed" : "unconfirmed");
            if (update) {
                // Commit the new snapshot only after all four decisions and confirmations.
                const auto start = Clock::now();
                auto next = model;
                for (const auto& flash : group.flashes) {
                    if (!next.learn(flash.end, flash.label)) {
                        return invalid(std::format("Selection {} produced a singular update.", i));
                    }
                }
                model = std::move(next);
                const auto elapsed = Clock::now() - start;
                row.insert("update_ns", std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
                row.insert("update_sample", *group.confirmation);
                models.append(scoring_model(model.discriminant(), ++version, *group.confirmation));
            }
        }
        results.append(std::move(row));
    }
    JSONObject report{{"offline", true}, {"channel", params["channel"]}, {"sfreq", rate}, {"first_sample", timing.first}, {"calibration_selections", train}, {"calibration_end", lastCalibration.flashes.back().end}, {"scoring_models", std::move(models)}, {"frozen", fixed.json()}, {"decisions", std::move(results)}};
    if (params.contains("drift_selection")) {
        report.insert("drift_selection", drift);
    }
    if (adaptive) {
        report.insert("forgetting", forgetting);
        report.insert("adaptive", updated.json());
    }
    return report;
}

JSONObject example()
{
    const std::array targets{3, 1, 2, 0};
    JSONArray selections, eeg;
    int sample = 1000;
    for (int i = 0; i < 4; ++i) {
        JSONArray flashes;
        int standard = -1;
        for (int j = 0; j < 4; ++j) {
            const bool target = targets[i] == j;
            const int amplitude = (target ? 4 : standard++) + (i >= 2 ? 5 : 0);
            flashes.append(JSONObject{{"sample", sample + 20}, {"symbol", (j + 1) % 4}, {"code", target ? 2 : 1}});
            for (int t = 0; t < 65; ++t) {
                eeg.append(1e-6 * (0.5 + (t >= 45 ? amplitude : 0)));
            }
            sample += 65;
        }
        selections.append(JSONObject{{"flashes", flashes}, {"confirmed_sample", sample - 1}});
    }
    return {{"channel", "Pz"}, {"sfreq", 100}, {"first_sample", 1000}, {"eeg_v", eeg}, {"calibration_selections", 1}, {"drift_selection", 2}, {"forgetting", 0.01}, {"selections", selections}};
}
} // namespace

CommandOutcome mne::scan_evaluate_p300(const JSONObject& params, std::span<const double> eeg)
{
    return replay(params, {eeg});
}

//=============================================================================================================

ScanFrameSchedule::Request mne::scan_p300_selection(std::uint64_t event, const JSONObject& decision, bool adaptive,
                                                    ScanFrameSchedule::Time decided)
{
    ScanFrameSchedule::Request request{event, -1, {}};
    const auto& flashes = decision["flashes"].to_array();
    if (flashes.size() != 4) {
        return request;
    }
    std::array<bool, 4> seen{};
    Prediction prediction;
    for (std::size_t i = 0; i < flashes.size(); ++i) {
        const auto& flash = flashes[i];
        const auto& id = flash["symbol"];
        const auto& baseline = flash["baseline_begin"];
        const auto& sample = flash["sample"];
        const auto& response = flash["response_begin"];
        const auto& end = flash["decision_sample"];
        const auto& odds = flash[adaptive ? "adaptive_log_odds" : "frozen_log_odds"];
        if (!id.is_integer() || id.to_integer() < 0 || id.to_integer() > 3 || seen[id.to_int()] ||
            !baseline.is_integer() || baseline.to_integer() <= request.sample || !sample.is_integer() || sample.to_integer() <= baseline.to_integer() ||
            !response.is_integer() || response.to_integer() <= sample.to_integer() || !end.is_integer() || end.to_integer() < response.to_integer() ||
            !odds.is_number() || !std::isfinite(odds.to_double())) {
            return request;
        }
        seen[id.to_int()] = true;
        request.sample = end.to_integer();
        prediction.add(i, id.to_int(), 0, odds.to_double());
    }
    const auto& reported = decision[adaptive ? "adaptive_symbol" : "frozen_symbol"];
    if (prediction.symbol < 0 && reported.is_null()) {
        request.visual = ScanFrameSchedule::P300Selection{std::nullopt, decided};
    } else if (prediction.symbol >= 0 && reported.is_integer() && reported.to_integer() == prediction.symbol) {
        request.visual = ScanFrameSchedule::P300Selection{static_cast<std::uint8_t>(prediction.symbol), decided};
    }
    return request;
}

//=============================================================================================================

CommandEntry mne::scan_p300_replay_command()
{
    CommandEntry entry;
    entry.id = "scan.p300.replay";
    entry.label = "Replay P300 selections";
    entry.group = "Decoding";
    entry.description = "Compare frozen and optionally supervised P300 decisions on one EEG channel in volts. Supply ordered, non-overlapping flashes (symbols 0–3, code 1 standard, 2 target) in absolute samples. No live output.";
    const JSONObject text{{"type", "string"}};
    const JSONObject real{{"type", "number"}};
    const JSONObject natural{{"type", "integer"}, {"minimum", 0}};
    const JSONObject positive{{"type", "integer"}, {"minimum", 1}};
    const JSONObject code{{"type", "integer"}, {"minimum", 1}, {"maximum", 2}};
    const JSONObject symbol{{"type", "integer"}, {"minimum", 0}, {"maximum", 3}};
    const JSONObject choice{{"type", JSONArray{"integer", "null"}}, {"minimum", 0}, {"maximum", 3}};
    const JSONObject fraction{{"type", "number"}, {"minimum", 0}, {"maximum", 1}};
    const JSONObject rate{{"type", "number"}, {"minimum", 50}, {"maximum", 4000}};
    const auto object = [](const JSONObject& fields, const JSONArray& required) {
        return JSONObject{{"type", "object"}, {"properties", fields}, {"required", required}, {"additionalProperties", false}};
    };
    const auto array = [](const JSONObject& fields, int low, int high) {
        return JSONObject{{"type", "array"}, {"items", fields}, {"minItems", low}, {"maxItems", high}};
    };
    JSONObject flash{{"sample", natural}, {"symbol", symbol}, {"code", code}};
    const auto stimulus = object(flash, {"sample", "symbol", "code"});
    const auto group = object({{"flashes", array(stimulus, 4, 4)}, {"confirmed_sample", natural}}, {"flashes"});
    entry.params = object({{"channel", text}, {"sfreq", rate}, {"first_sample", natural}, {"eeg_v", array(real, 1, 262144)}, {"selections", array(group, 2, 512)}, {"calibration_selections", positive}, {"drift_selection", positive}, {"forgetting", fraction}},
                          {"channel", "sfreq", "first_sample", "eeg_v", "selections", "calibration_selections"});
    flash.insert("baseline_begin", natural);
    flash.insert("response_begin", natural);
    flash.insert("decision_sample", natural);
    flash.insert("baseline_v", real);
    flash.insert("feature_v", real);
    flash.insert("frozen_code", code);
    flash.insert("frozen_log_odds", real);
    const auto fixed = JSONArray::from_string_list(flash.keys());
    flash.insert("adaptive_code", code);
    flash.insert("adaptive_log_odds", real);
    const auto row = object({{"selection", positive}, {"target", symbol}, {"flashes", array(object(flash, fixed), 4, 4)}, {"frozen_symbol", choice}, {"adaptive_symbol", choice}, {"model_version", positive}, {"update_reason", text}, {"update_sample", natural}, {"update_ns", natural}},
                            {"selection", "target", "flashes", "frozen_symbol"});
    const auto stats = object({{"confusion", array(array(natural, 2, 2), 2, 2)}, {"balanced_accuracy", fraction}, {"selections", positive}, {"selection_accuracy", fraction}},
                              {"confusion", "balanced_accuracy", "selections", "selection_accuracy"});
    const JSONObject reason{{"type", "string"}, {"enum", JSONArray{"calibration", "confirmed"}}};
    const auto model = object({{"version", positive}, {"sample", natural}, {"reason", reason}, {"origin_v", real}, {"weight_per_v", real}, {"bias", real}},
                              {"version", "sample", "reason", "origin_v", "weight_per_v", "bias"});
    const auto comparison = object({{"held_out", stats}, {"before_drift", stats}, {"after_drift", stats}}, {"held_out"});
    JSONObject report{{"offline", JSONObject{{"type", "boolean"}}}, {"channel", text}, {"sfreq", rate}, {"first_sample", natural}, {"calibration_selections", positive}, {"calibration_end", natural}, {"scoring_models", array(model, 1, 512)}, {"decisions", array(row, 1, 511)}, {"frozen", comparison}};
    const auto required = JSONArray::from_string_list(report.keys());
    report.insert("drift_selection", positive);
    report.insert("forgetting", fraction);
    report.insert("adaptive", comparison);
    entry.result = object(report, required);
    entry.examples = {example()};
    entry.handler = [](const JSONObject& params) {
        return replay(params, {{}, &params["eeg_v"].to_array()});
    };
    return entry;
}
