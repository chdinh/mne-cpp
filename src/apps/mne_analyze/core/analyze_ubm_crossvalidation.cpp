//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2027 MNE-CPP Authors
 *
 * @file     analyze_ubm_crossvalidation.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    Definition of the command analyze.ubm.crossvalidate.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "analyze_ubm_crossvalidation.h"
#include "analyze_schema.h"
#include "../../common/ubm_event_p.h"

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/dsp/dsp.h>
#include <mne/io/io.h>
#include <mne/math/math.h>
#include <mne/ml/ml.h>
#include <mne/ml/decoding/ridge_classifier.h>
#include <mne/ml/universal_brain_encoder.h>
#include <mne/viz/viz.h>

#ifdef MNE_ANALYZE_HAS_ONNX
#include <mne/ml/backends/onnx/ml_onnx.h>
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <system_error>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATIC METHODS
//=============================================================================================================

namespace
{

/** The penalties of the tutorial, numpy.logspace(0, 6, 7). */
constexpr std::array<double, 7> kAlphas{1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6};

CommandError invalid(std::string message, std::string hint)
{
    return {"invalid_params", std::move(message), std::move(hint)};
}

//=============================================================================================================

/** The values of the trials of a tensor (trials, rows, columns) as trials x features. */
void copy_trials(const InferenceTensor& tensor, std::size_t first, Matrix<float>& features)
{
    const auto trials = static_cast<std::size_t>(tensor.shape(0));
    const std::size_t count = features.extent(1);
    const float* values = tensor.data();
    for (std::size_t f = 0; f < count; ++f) {
        for (std::size_t t = 0; t < trials; ++t) {
            features[first + t, f] = values[t * count + f];
        }
    }
}

//=============================================================================================================

/** What one kind of features reaches: accuracy per fold and in all, its 95 % interval (Wilson) and the confusions. */
std::expected<JSONObject, CommandError> evaluate(const Matrix<float>& features, const std::vector<int>& labels, const std::vector<int>& folds, const std::vector<int>& ids)
{
    const auto result = cross_validate_ridge_classifier(features, labels, folds, kAlphas);
    if (!result) {
        return std::unexpected(analyze_error_of(result.error()));
    }
    std::vector<std::vector<int>> counts(ids.size(), std::vector<int>(ids.size()));
    int correct = 0;
    for (std::size_t t = 0; t < labels.size(); ++t) {
        const auto actual = static_cast<std::size_t>(std::ranges::find(ids, labels[t]) - ids.begin());
        const auto predicted = static_cast<std::size_t>(std::ranges::find(ids, result->predicted[t]) - ids.begin());
        ++counts[actual][predicted];
        correct += actual == predicted ? 1 : 0;
    }
    const auto n = static_cast<double>(labels.size());
    const double p = correct / n;
    constexpr double z = 1.959963984540054;
    const double center = (p + z * z / (2.0 * n)) / (1.0 + z * z / n);
    const double half = z * std::sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / (1.0 + z * z / n);
    JSONArray perFold;
    JSONArray penalties;
    JSONArray confusion;
    for (const double a : result->accuracy) {
        perFold.append(a);
    }
    for (const double a : result->alphas) {
        penalties.append(a);
    }
    for (const auto& row : counts) {
        JSONArray cells;
        for (const int cell : row) {
            cells.append(cell);
        }
        confusion.append(std::move(cells));
    }
    return JSONObject{{"mean", result->mean()},
                      {"standard_deviation", result->standard_deviation()},
                      {"folds", std::move(perFold)},
                      {"correct", correct},
                      {"interval", JSONArray{center - half, center + half}},
                      {"penalties", std::move(penalties)},
                      {"confusion", std::move(confusion)}};
}

//=============================================================================================================

CommandOutcome cross_validate(const JSONObject& params)
{
    const auto model = params["model"].to_std_string();
    const auto path = params["raw"].to_std_string();
    if (path.empty() || path.contains('\0') || model.contains('\0') || path_from_utf8(model).extension() != ".onnx") {
        return std::unexpected(invalid("Give a raw recording and a local .onnx encoder.", "Set raw to a recording and model to an encoder exported by scripts/ml/export_ubm_onnx.py --seconds 1."));
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path_from_utf8(model), ec)) {
        return std::unexpected(CommandError{"not_found", "Local UBM encoder not found.", "Set model to an exported .onnx file. No weights are downloaded by this command."});
    }
    std::vector<int> ids;
    for (const auto& id : params["condition_ids"].to_array()) {
        ids.push_back(id.to_int());
    }
    std::ranges::sort(ids);
    if (ids.size() < 2 || std::ranges::adjacent_find(ids) != ids.end()) {
        return std::unexpected(invalid("Give at least two different condition_ids.", "They are the trigger codes of the events to tell apart, e.g. [1, 2, 3, 4]."));
    }
#ifdef MNE_ANALYZE_HAS_ONNX
    register_onnx_backend();
#endif
    auto encoder = mne::detail::load_ubm_event_encoder(model, true);
    if (!encoder) {
        return std::unexpected(analyze_error_of(encoder.error(), "Use an Analyze build with ONNX Runtime and an encoder exported by scripts/ml/export_ubm_onnx.py."));
    }
    const auto raw = read_raw(path_from_utf8(path));
    if (!raw) {
        return std::unexpected(analyze_error_of(raw.error()));
    }
    const std::string stim = params["stim_channel"].to_string().empty() ? default_stim_channel(raw->info) : params["stim_channel"].to_std_string();
    const auto events = Events::find_events(*raw, stim);
    if (!events) {
        return std::unexpected(analyze_error_of(events.error(), "Set stim_channel to the trigger channel of this recording."));
    }

    // The trials: each event of the conditions whose whole window was recorded
    constexpr double rate = 200.0;
    const auto samples = encoder->samples();
    const double seconds = static_cast<double>(samples) / rate;
    const double length = static_cast<double>(raw->last_samp - raw->first_samp + 1) / raw->info.sfreq;
    std::vector<int> labels;
    std::vector<double> onsets;
    int incomplete = 0;
    int overlapping = 0;
    for (int e = 0; e < events->num_events(); ++e) {
        const int id = events->events(e, 2);
        if (!std::ranges::binary_search(ids, id)) {
            continue;
        }
        const double onset = static_cast<double>(events->events(e, 0) - raw->first_samp) / raw->info.sfreq;
        if (onset + seconds > length) {
            ++incomplete;
            continue;
        }
        overlapping += !onsets.empty() && onset - onsets.back() < seconds ? 1 : 0;
        labels.push_back(id);
        onsets.push_back(onset);
    }
    const auto folds = stratified_folds(labels, params["folds"].to_int(5), static_cast<std::uint32_t>(params["seed"].to_integer(0)));
    if (!folds) {
        return std::unexpected(invalid(folds.error().what(), "Choose conditions with more events in this recording, or fewer folds."));
    }
    JSONArray conditions;
    std::ptrdiff_t most = 0;
    for (const int id : ids) {
        const auto count = std::ranges::count(labels, id);
        if (count == 0) {
            return std::unexpected(invalid(std::format("{} has no complete event with code {}.", stim, id), "Look at the events of the recording in MNE Browse and correct condition_ids."));
        }
        most = std::max(most, count);
        conditions.append(JSONObject{{"condition_id", id}, {"trials", static_cast<std::int64_t>(count)}});
    }

    const auto modality = encoder->metadata("mne_cpp.device");
    const UniversalBrainPreprocessor processor(modality == "eeg" ? UniversalBrainDevice::Eeg : UniversalBrainDevice::Meg);
    const auto channels = std::ssize(processor.picks(raw->info));
    const auto trials = std::ssize(labels);
    constexpr std::int64_t most_values = 400'000'000; // 1.6 GB of single precision features
    if (!channels || channels > encoder->channels()) {
        return std::unexpected(invalid(std::format("The recording has {} {} channels; the encoder takes 1 to {}.", channels, modality, encoder->channels()), "Use the encoder of the other modality."));
    }
    if (trials * channels * std::max(samples, encoder->tokensPerChannel() * encoder->width()) > most_values) {
        return std::unexpected(invalid(std::format("{} trials of {} channels do not fit into memory.", trials, channels), "Use a smaller encoder, shorter windows or fewer conditions."));
    }
    const auto recording = processor.prepareSegment(*raw, raw->first_samp, static_cast<std::int64_t>(raw->last_samp) + 1);
    if (!recording) {
        return std::unexpected(analyze_error_of(recording.error()));
    }
    const auto calibration = mne::detail::ubm_sensor_calibration(*recording, raw->info);
    if (!calibration) {
        return std::unexpected(analyze_error_of(calibration.error()));
    }

    const auto count = static_cast<std::size_t>(trials);
    Matrix<float> signal(count, static_cast<std::size_t>(channels * samples));
    Matrix<float> tokens(count, static_cast<std::size_t>(channels * encoder->tokensPerChannel() * encoder->width()));
    const auto positions = recording->channelPositions(1);
    for (std::size_t t = 0; t < count; ++t) {
        const auto window = recording->windows({onsets[t]}, seconds);
        if (!window) {
            return std::unexpected(analyze_error_of(window.error()));
        }
        const auto encoded = encoder->encode(*window, positions);
        if (!encoded) {
            return std::unexpected(analyze_error_of(encoded.error()));
        }
        copy_trials(*window, t, signal);
        copy_trials(*encoded, t, tokens);
    }
    auto fromSignal = evaluate(signal, labels, *folds, ids);
    if (!fromSignal) {
        return std::unexpected(fromSignal.error());
    }
    auto fromModel = evaluate(tokens, labels, *folds, ids);
    if (!fromModel) {
        return std::unexpected(fromModel.error());
    }
    auto features = mne::detail::ubm_event_features(*encoder, *calibration);
    features.remove("feature_id"); // every token is a feature here, none is pooled
    return JSONObject{{"recording_id", path},
                      {"features", std::move(features)},
                      {"stim_channel", stim},
                      {"window_s", seconds},
                      {"conditions", std::move(conditions)},
                      {"trials", static_cast<std::int64_t>(trials)},
                      {"incomplete_trials", incomplete},
                      {"overlapping_trials", overlapping},
                      {"chance", static_cast<double>(most) / static_cast<double>(trials)},
                      {"signal", std::move(*fromSignal)},
                      {"model", std::move(*fromModel)}};
}

} // namespace

//=============================================================================================================

CommandEntry mne::analyze_ubm_crossvalidate_command()
{
    const JSONObject text{{"type", "string"}};
    const JSONObject number{{"type", "number"}};
    const JSONObject count{{"type", "integer"}, {"minimum", 0}};
    const JSONObject share{{"type", "number"}, {"minimum", 0}, {"maximum", 1}};
    const auto list = [](const JSONObject& items, int minimum, int maximum) {
        return JSONObject{{"type", "array"}, {"items", items}, {"minItems", minimum}, {"maxItems", maximum}};
    };
    const auto complete = [](const JSONObject& properties) {
        return analyze_object_schema(properties, properties.keys());
    };
    const JSONObject condition{{"type", "integer"}, {"minimum", 0}, {"maximum", std::numeric_limits<int>::max()}};
    CommandEntry entry;
    entry.id = "analyze.ubm.crossvalidate";
    entry.label = "Test decoding of events";
    entry.group = "Decoding";
    entry.description = "Tells how well the events of a recording can be told apart from the signal after them, with a local Universal Brain Model encoder and, to compare, "
                        "without it. Every trial is predicted by a ridge classifier fitted on the other folds, as the eeg_meg_decoding tutorial of the model does. The window "
                        "starts at the event and has the length of the encoder. The filters and the scaling of a channel use the whole recording, so a small part of each test "
                        "trial enters them. Writes no file.";
    entry.params = analyze_object_schema(JSONObject{{"raw", JSONObject{{"type", "string"}, {"description", "The recording."}}},
                                                    {"model", JSONObject{{"type", "string"}, {"description", "A local encoder (.onnx) of EEG or MEG, exported by scripts/ml/export_ubm_onnx.py --seconds 1."}}},
                                                    {"condition_ids", list(condition, 2, 16)},
                                                    {"stim_channel", JSONObject{{"type", "string"}, {"default", ""}, {"description", "The trigger channel; empty for the recording's own."}}},
                                                    {"folds", JSONObject{{"type", "integer"}, {"minimum", 2}, {"maximum", 20}, {"default", 5}, {"description", "Parts the trials are divided into; each is predicted from the others."}}},
                                                    {"seed", JSONObject{{"type", "integer"}, {"minimum", 0}, {"maximum", std::int64_t{4294967295}}, {"default", 0}, {"description", "Seed of the division into folds (scikit-learn's random_state)."}}}},
                                         {"raw", "model", "condition_ids"});
    const auto accuracy = complete(JSONObject{{"mean", share}, {"standard_deviation", number}, {"folds", list(share, 2, 20)}, {"correct", count}, {"interval", list(share, 2, 2)}, {"penalties", list(number, 2, 20)}, {"confusion", list(list(count, 2, 16), 2, 16)}});
    entry.result = complete(JSONObject{{"recording_id", text},
                                       {"features", JSONObject{{"type", "object"}, {"description", "Model, licence, attribution and width."}}},
                                       {"stim_channel", text},
                                       {"window_s", number},
                                       {"conditions", list(complete(JSONObject{{"condition_id", condition}, {"trials", count}}), 2, 16)},
                                       {"trials", count},
                                       {"incomplete_trials", JSONObject{{"type", "integer"}, {"minimum", 0}, {"description", "Events left out because the recording ends within their window."}}},
                                       {"overlapping_trials", JSONObject{{"type", "integer"}, {"minimum", 0}, {"description", "Trials that share samples with the one before."}}},
                                       {"chance", JSONObject{{"type", "number"}, {"description", "Accuracy of always naming the most frequent condition."}}},
                                       {"signal", accuracy},
                                       {"model", accuracy}});
    entry.examples = {JSONObject{{"raw", "MEG/sample/sample_audvis_raw.fif"}, {"model", "universal-brain-tiny-meg-1s-fp32.onnx"}, {"condition_ids", JSONArray{1, 2, 3, 4}}}};
    entry.handler = [](const JSONObject& params) -> CommandOutcome {
        return cross_validate(params);
    };
    return entry;
}

//=============================================================================================================

viz::ComputePlan mne::analyze_ubm_crossvalidate_plan(const JSONObject& params)
{
    auto report = std::make_shared<JSONValue>();
    viz::ComputePlan plan;
    plan.compute = [params, report]() -> std::expected<void, CommandError> {
        auto result = cross_validate(params);
        if (!result) {
            return std::unexpected(result.error());
        }
        *report = std::move(*result);
        return {};
    };
    plan.commit = [report]() -> CommandOutcome {
        return std::move(*report);
    };
    return plan;
}
