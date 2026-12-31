//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     analyze_decoding.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Offline SSVEP, speech envelope and image retrieval jobs on aligned JSON inputs.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "analyze_commands.h"
#include "analyze_schema.h"
#include <mne/base/base.h>
#include <mne/dsp/dsp.h>
#include <mne/dsp/filter/filter_design.h>
#include <mne/engine/engine.h>
#include <mne/math/math.h>
#include <mne/ml/decoding/eeg_image_reconstruction_p.h>
#include <mne/ml/decoding/eeg_image_retrieval_p.h>
#include <mne/ml/decoding/image_retrieval_p.h>
#include <mne/ml/decoding/speech_audio_p.h>
#include <mne/ml/decoding/speech_envelope_p.h>
#include <mne/ml/decoding/speech_retrieval_p.h>
#include <mne/ml/decoding/speech_synthesis_p.h>
#include <mne/ml/decoding/ssvep_p.h>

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
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace mne;

namespace
{
std::unexpected<CommandError> invalid_data(std::string message)
{
    return std::unexpected(CommandError{"invalid_params", std::move(message), "Check the aligned JSON input, original sample clock and ordered channel rows in the Analyze decoding guide."});
}

struct Block
{
    std::int64_t begin;
    Matrix<double> data;

    std::int64_t end() const
    {
        return begin + static_cast<std::int64_t>(data.extent(1));
    }
};

bool valid_samples(const JSONArray& samples, std::size_t count)
{
    return samples.size() == count && std::ranges::all_of(samples, [](const JSONValue& v) { return v.is_number() && std::isfinite(v.to_double()); });
}

std::expected<Block, CommandError> read_block(const JSONValue& block, const JSONArray& channels)
{
    const auto& rows = block["data"].to_array();
    const auto first = block["begin"].to_integer(-1);
    if (!block["begin"].is_integer() || first < 0 || rows.size() != channels.size() || block["channels"].to_array() != channels) {
        return invalid_data("Provide a nonnegative first sample and one row per channel in identical order across blocks.");
    }
    const auto count = rows[0].to_array().size();
    if (count < 2 || count > 16384 || first > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(count)) {
        return invalid_data("Use 2–16384 contiguous samples within the original clock range.");
    }
    Matrix<double> data(rows.size(), count);
    for (std::size_t c = 0; c < rows.size(); ++c) {
        const auto& samples = rows[c].to_array();
        if (!valid_samples(samples, count)) {
            return invalid_data("All channels must contain the same number of finite samples.");
        }
        for (std::size_t t = 0; t < count; ++t) {
            data[c, t] = samples[t].to_double();
        }
    }
    return Block{first, std::move(data)};
}

std::vector<double> numbers(const JSONArray& samples)
{
    std::vector<double> values;
    values.reserve(samples.size());
    for (const auto& sample : samples) {
        values.push_back(sample.to_double());
    }
    return values;
}

constexpr int maxImageIds = 100000;

CommandOutcome decode_eeg_images(const JSONObject& input, const JSONObject& params, const viz::JobContext& job, bool reconstruct)
{
    const auto id = [](const JSONValue& value) {
        return value.is_integer() && std::in_range<std::uint32_t>(value.to_integer());
    };
    const auto& channels = input["channels"].to_array();
    const auto& images = input["images"].to_array();
    const auto& trials = input["trials"].to_array();
    const auto split = input["split"].to_string();
    const auto rate = input["sfreq"].to_double();
    const auto lag = input["first_lag"].to_integer();
    if (input.size() != (reconstruct ? 13u : 10u) || !id(input["participant"]) || input["unit"].to_string() != "V" || !std::isfinite(rate) || rate <= 0 ||
        !input["first_lag"].is_integer() || !std::in_range<int>(lag) || (split != "image" && split != "concept") || channels.empty() || channels.size() > 128) {
        return invalid_data("Provide one participant ID, EEG in volts, sfreq in Hz, first_lag in samples, 1–128 channels and split image or concept.");
    }
    std::set<std::string> names;
    for (const auto& channel : channels) {
        if (channel.to_string().empty() || !names.insert(channel.to_std_string()).second) {
            return invalid_data("Use distinct nonempty EEG channel names in acquisition order.");
        }
    }
    const auto dimensions = images[0]["features"].to_array().size();
    const auto samples = trials[0]["data"].to_array()[0].to_array().size();
    if ((!reconstruct && (dimensions < 2 || dimensions > 1024)) || images.size() > 8192 || !samples || samples > 1024 / channels.size() || trials.size() > 8192 ||
        images.size() * trials.size() > 16777216) {
        return invalid_data(reconstruct ? "Use up to 1024 channel-time values per trial and at most 8192 images and trials with product at most 16777216." : "Use 2–1024 features per image, up to 1024 channel-time values per trial and at most 8192 images and trials with product at most 16777216.");
    }
    std::vector<detail::ImageIdentity> identities;
    std::vector<std::vector<double>> pixels;
    for (const auto& image : images) {
        if (reconstruct) {
            const bool known = image.to_object().contains("pixels");
            const auto& row = image["pixels"].to_array();
            if (image.to_object().size() != (known ? 3u : 2u) || !id(image["id"]) || !id(image["concept"]) ||
                (known && (!valid_samples(row, row.size()) || row.empty() || row.size() > 4096))) {
                return invalid_data("List image id and concept for every stimulus. Add finite luminance pixels to training images only.");
            }
            pixels.push_back(numbers(row));
        } else if (image.to_object().size() != 3 || !id(image["id"]) || !id(image["concept"]) || !valid_samples(image["features"].to_array(), dimensions)) {
            return invalid_data("Give every image unsigned 32-bit id and concept values and a finite fixed-length feature vector.");
        }
        identities.push_back({static_cast<std::uint32_t>(image["id"].to_integer()), static_cast<std::uint32_t>(image["concept"].to_integer())});
    }
    std::vector<detail::ImageTrial> epochs;
    for (const auto& trial : trials) {
        const auto& rows = trial["data"].to_array();
        const auto begin = trial["begin"].to_integer();
        if (trial.to_object().size() != 4 || !trial["begin"].is_integer() || begin < lag || (lag < 0 && begin > std::numeric_limits<std::int64_t>::max() + lag) ||
            !id(trial["image"]) || !trial["held_out"].is_bool() || rows.size() != channels.size() ||
            !std::ranges::all_of(rows, [&](const JSONValue& row) { return valid_samples(row.to_array(), samples); })) {
            return invalid_data("Each trial needs an original begin sample, image ID, held_out flag and equal finite EEG rows in channels order.");
        }
        epochs.push_back({begin, static_cast<std::uint32_t>(trial["image"].to_integer()), trial["held_out"].to_bool()});
    }
    Matrix<double> eeg(channels.size() * samples, trials.size());
    for (std::size_t i = 0; i < trials.size(); ++i) {
        const auto& rows = trials[i]["data"].to_array();
        for (std::size_t c = 0; c < channels.size(); ++c) {
            const auto& values = rows[c].to_array();
            for (std::size_t j = 0; j < samples; ++j) {
                eeg[c * samples + j, i] = values[j].to_double();
            }
        }
    }
    job.progress(0.35, "Fitting the EEG decoder on training presentations");
    if (reconstruct) {
        const auto size = [&](const char* key) -> std::size_t {
            return id(input[key]) ? static_cast<std::size_t>(input[key].to_integer()) : 0;
        };
        const detail::ImageDCT plan{size("width"), size("height"), size("bins")};
        const auto result = detail::reconstruct_eeg_images(identities, pixels, epochs, eeg.view(), samples, split == "concept", input["ridge"].to_double(), plan);
        if (!result) {
            return invalid_data(result.error().what());
        }
        if (job.cancelled()) {
            return std::unexpected(CommandError{"cancelled", "Cancelled", {}});
        }
        const auto values = [](const auto& data) {
            JSONArray row;
            for (double value : data) {
                row.append(value);
            }
            return row;
        };
        JSONArray reconstructed;
        for (std::size_t i = 0; i < result->trials.size(); ++i) {
            const auto& trial = epochs[result->trials[i]];
            const auto donor = result->shuffled[i];
            reconstructed.append(JSONObject{{"begin", trial.begin}, {"stimulus_sample", trial.begin - lag}, {"image", trial.image}, {"neural", values(result->neural[i])}, {"shuffled_trial", donor}});
        }
        return JSONObject{{"summary", std::format("{} EEG reconstructions · {} × {} · visual review pending", reconstructed.size(), plan.width, plan.height)},
                          {"participant", input["participant"]},
                          {"split", input["split"]},
                          {"sfreq", rate},
                          {"unit", "V"},
                          {"channels", channels},
                          {"first_lag", lag},
                          {"samples", samples},
                          {"ridge", input["ridge"]},
                          {"width", plan.width},
                          {"height", plan.height},
                          {"bins", plan.bins},
                          {"shuffle_seed", detail::image_shuffle_seed},
                          {"prior", values(result->prior)},
                          {"trials", std::move(reconstructed)},
                          {"reviewed", false}};
    }
    Matrix<double> features(dimensions, images.size());
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto& values = images[i]["features"].to_array();
        for (std::size_t j = 0; j < dimensions; ++j) {
            features[j, i] = values[j].to_double();
        }
    }
    const auto scores = detail::retrieve_eeg_images(identities, features.view(), epochs, eeg.view(), samples, split == "concept", input["ridge"].to_double(), static_cast<std::size_t>(params["k"].to_int()));
    if (!scores) {
        return invalid_data(scores.error().what());
    }
    if (job.cancelled()) {
        return std::unexpected(CommandError{"cancelled", "Cancelled", {}});
    }
    const auto array = [](const auto& values) {
        JSONArray result;
        for (const auto value : values) {
            result.append(value);
        }
        return result;
    };
    const auto& single = scores->single;
    const auto& averaged = scores->averaged;
    const auto fixed = scores->prior ? std::format("{:.1f}%", 100 * scores->prior->single.topK) : std::string("n/a");
    JSONValue prior(nullptr);
    if (scores->prior) {
        const auto control = [&](const detail::ImageRetrievalResult& baseline, const detail::ImageRetrievalResult& neural) {
            return JSONObject{{"ranks", array(baseline.ranks)}, {"median_rank", baseline.medianRank}, {"top1", baseline.top1}, {"topK", baseline.topK}, {"neural_minus_prior_top1", neural.top1 - baseline.top1}, {"neural_minus_prior_topK", neural.topK - baseline.topK}};
        };
        prior = JSONObject{{"gallery_cosines", array(scores->prior->galleryCosines)}, {"single", control(scores->prior->single, single)}, {"averaged", control(scores->prior->averaged, averaged)}};
    }
    JSONObject means{{"test_ids", array(scores->averagedImages)}, {"repetitions", array(scores->repetitions)}, {"ranks", array(averaged.ranks)}, {"median_rank", averaged.medianRank}, {"top1", averaged.top1}, {"topK", averaged.topK}};
    return JSONObject{{"summary", std::format("Top-{} {:.1f}% · training only {} · averaged EEG {:.1f}%", single.k, 100 * single.topK, fixed, 100 * averaged.topK)},
                      {"participant", input["participant"]},
                      {"split", input["split"]},
                      {"shared_concepts", scores->sharedConcepts},
                      {"sfreq", rate},
                      {"unit", "V"},
                      {"channels", channels},
                      {"first_lag", lag},
                      {"samples", samples},
                      {"ridge", input["ridge"]},
                      {"training_ids", array(scores->training)},
                      {"test_ids", array(scores->test)},
                      {"candidate_ids", array(scores->candidates)},
                      {"candidate_count", single.candidateCount},
                      {"k", single.k},
                      {"ranks", array(single.ranks)},
                      {"target_cosines", array(scores->targetCosines)},
                      {"median_rank", single.medianRank},
                      {"top1", single.top1},
                      {"topK", single.topK},
                      {"chance_top1", single.chanceTop1},
                      {"chance_topK", single.chanceTopK},
                      {"training_prior", prior},
                      {"averaged", means}};
}

CommandOutcome evaluate_retrieval(const JSONObject& input, const JSONObject& params, const viz::JobContext& job)
{
    const auto invalid = [](std::string message) {
        return std::unexpected(CommandError{"invalid_params", std::move(message), "Check the original image IDs, held-out split and trial-by-candidate scores in the Analyze decoding guide."});
    };
    if (input["schema"].to_string() == "mne-analyze/eeg-image-retrieval-1") {
        return decode_eeg_images(input, params, job, false);
    }
    if (input.size() != 5 || input["schema"].to_string() != "mne-analyze/image-retrieval-1") {
        return invalid("Expected mne-analyze/image-retrieval-1 with training_ids, test_ids, candidate_ids and scores.");
    }
    const auto readIds = [](const JSONArray& values, std::vector<std::uint32_t>& ids) {
        if (values.empty() || values.size() > maxImageIds) {
            return false;
        }
        ids.reserve(values.size());
        for (const auto& value : values) {
            if (!value.is_integer() || !std::in_range<std::uint32_t>(value.to_integer())) {
                return false;
            }
            ids.push_back(static_cast<std::uint32_t>(value.to_integer()));
        }
        return true;
    };
    std::vector<std::uint32_t> training, test, candidates;
    if (!readIds(input["training_ids"].to_array(), training) || !readIds(input["test_ids"].to_array(), test) || !readIds(input["candidate_ids"].to_array(), candidates)) {
        return invalid(std::format("Each ID list must contain 1–{} integers from 0 through 4294967295.", maxImageIds));
    }
    const auto& rows = input["scores"].to_array();
    if (rows.size() != test.size() || !std::ranges::all_of(rows, [&](const JSONValue& row) { return valid_samples(row.to_array(), candidates.size()); })) {
        return invalid("Provide one score row per test trial with one finite number per candidate in candidate_ids order.");
    }
    // Validate the entire shape before allocating: two long ID lists alone must not determine the allocation.
    Matrix<double> scores(candidates.size(), test.size());
    for (std::size_t t = 0; t < test.size(); ++t) {
        const auto& row = rows[t].to_array();
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            scores[i, t] = row[i].to_double();
        }
    }
    if (job.cancelled()) {
        return std::unexpected(CommandError{"cancelled", "Cancelled", {}});
    }
    job.progress(0.7, "Ranking supplied image scores");
    const auto result = detail::evaluate_image_retrieval(training, test, candidates, scores.view(), static_cast<std::size_t>(params["k"].to_int()));
    if (!result) {
        return invalid(result.error().what());
    }
    JSONArray ranks;
    ranks.reserve(result->ranks.size());
    for (const auto rank : result->ranks) {
        ranks.append(static_cast<std::int64_t>(rank));
    }
    auto summary = std::format("Top-1 {:.1f}%", 100 * result->top1);
    if (result->k > 1) {
        summary += std::format(" · Top-{} {:.1f}%", result->k, 100 * result->topK);
    }
    return JSONObject{{"summary", summary},
                      {"training_ids", input["training_ids"]},
                      {"test_ids", input["test_ids"]},
                      {"candidate_ids", input["candidate_ids"]},
                      {"candidate_count", static_cast<std::int64_t>(result->candidateCount)},
                      {"k", static_cast<std::int64_t>(result->k)},
                      {"ranks", std::move(ranks)},
                      {"median_rank", result->medianRank},
                      {"top1", result->top1},
                      {"topK", result->topK},
                      {"chance_top1", result->chanceTop1},
                      {"chance_topK", result->chanceTopK}};
}

struct SsvepChoices
{
    std::optional<std::size_t> raw, bank;
};

CommandOutcome score_ssvep_window(Block window, double rate, const JSONArray& channels, const JSONObject& params, const viz::JobContext& job, SsvepChoices* choices)
{
    const auto frequencies = numbers(params["frequencies"].to_array());
    const auto harmonics = params["harmonics"].to_integer(1);
    const double threshold = params["threshold"].to_double();
    const auto scored = detail::score_ssvep(window.data.view(), window.begin, rate, frequencies, static_cast<std::size_t>(harmonics), threshold);
    if (!scored) {
        return invalid_data(scored.error().what());
    }
    JSONArray scores;
    for (double score : scored->scores) {
        scores.append(score);
    }
    const auto frequency = [&](std::optional<std::size_t> index) {
        return index ? JSONValue(frequencies[*index]) : JSONValue(nullptr);
    };
    JSONObject result{{"begin", scored->begin}, {"end", scored->end}, {"sfreq", scored->sfreq}, {"channels", channels}, {"rank", static_cast<std::int64_t>(scored->rank)}, {"frequencies", params["frequencies"]}, {"harmonics", harmonics}, {"threshold", threshold}, {"correlations", scores}, {"frequency_hz", frequency(scored->predicted)}};
    const auto edges = numbers(params["filter_bank"].to_array());
    if (edges.empty()) {
        result.insert("summary", scored->predicted ? std::format("{:.3g} Hz · correlation {:.3f}", frequencies[*scored->predicted], scored->scores[*scored->predicted]) : "No decision · below threshold or tied");
        return result;
    }
    if (edges.size() < 3 || !(edges.front() > 0 && edges.back() < scored->sfreq / 2) || !std::ranges::is_sorted(edges) || std::ranges::adjacent_find(edges) != edges.end()) {
        return invalid_data("Filter bank: provide 2–8 increasing low edges followed by one higher common cutoff below Nyquist, in Hz.");
    }
    // Remove the initial offset so a flat channel stays exactly zero through the filter. Each band
    // starts from the same samples, never from the preceding band's output.
    auto centered = std::move(window.data);
    const auto samples = centered.extent(1);
    for (std::size_t row = 0; row < centered.extent(0); ++row) {
        const double offset = centered[row, 0];
        for (std::size_t i = 0; i < samples; ++i) {
            centered[row, i] -= offset;
        }
    }
    std::vector<double> combined(frequencies.size(), 0.0);
    double total = 0;
    JSONArray bands;
    FilterDesign design;
    design.family = FilterFamily::Butterworth;
    design.order = 4;
    for (std::size_t band = 0; band + 1 < edges.size(); ++band) {
        if (job.cancelled()) {
            return std::unexpected(CommandError{"cancelled", "Cancelled", {}});
        }
        if (!choices) {
            job.progress(static_cast<double>(band + 1) / static_cast<double>(edges.size()), "Scoring SSVEP subbands");
        }
        const auto filter = create_filter(scored->sfreq, edges[band], edges.back(), design);
        if (!filter || filter->sos.empty()) {
            return invalid_data("Cannot design the requested SSVEP band-pass filter.");
        }
        auto filtered = centered;
        iir_filter_data(filtered.view(), filter->sos, filter->padlen);
        const auto subband = detail::score_ssvep(filtered.view(), window.begin, scored->sfreq, frequencies, static_cast<std::size_t>(harmonics), threshold);
        if (!subband) {
            return invalid_data(subband.error().what());
        }
        const double weight = std::pow(static_cast<double>(band + 1), -1.25) + 0.25;
        total += weight;
        JSONArray correlations;
        for (std::size_t i = 0; i < frequencies.size(); ++i) {
            const double rho = subband->scores[i];
            correlations.append(rho);
            combined[i] += weight * rho * rho;
        }
        bands.append(JSONObject{{"low_hz", edges[band]}, {"high_hz", edges.back()}, {"weight", weight}, {"pad_samples", std::min(static_cast<int>(samples) - 1, filter->padlen)}, {"correlations", correlations}});
    }
    // A weighted RMS preserves the usual sum-of-squares ranking and a 0–1 scale for abstention.
    JSONArray rms;
    for (double& score : combined) {
        score = std::sqrt(score / total);
        rms.append(score);
    }
    const auto predicted = detail::ssvep_choice(combined, threshold, samples);
    if (choices) {
        *choices = {scored->predicted, predicted};
    }
    result.insert("filter_bank", JSONObject{{"bands", bands}, {"scores", rms}, {"frequency_hz", frequency(predicted)}, {"causal", false}});
    result.insert("summary", predicted ? std::format("{:.3g} Hz · FBCCA {:.3f}", frequencies[*predicted], combined[*predicted]) : "FBCCA · no decision");
    return result;
}

// A trial is evaluated in isolation. Labels and split membership never enter the scoring function.
CommandOutcome evaluate_ssvep_trials(const JSONObject& input, const JSONObject& params, const JSONArray& channels, const viz::JobContext& job)
{
    const auto& trials = input["trials"].to_array();
    const auto& lengths = input["durations"].to_array();
    const auto latency = input["latency_samples"].to_integer(-1);
    const auto frequencies = numbers(params["frequencies"].to_array());
    const double rate = input["sfreq"].to_double();
    if (input.size() != 6 || input["unit"].to_string() != "V" || !input["latency_samples"].is_integer() || latency < 0 || latency > 16384 ||
        params["filter_bank"].to_array().size() < 3 || trials.empty() || lengths.empty() || lengths.size() > 32 ||
        trials.size() > 16384 / (lengths.size() * (frequencies.size() + 1))) {
        return invalid_data("Provide trials in V, nonnegative latency_samples, durations and a filter bank. Limit trials × durations × (targets + 1) to 16384.");
    }
    std::vector<std::size_t> durations;
    for (const auto& length : lengths) {
        if (!length.is_integer() || length.to_integer() < 2 || length.to_integer() > 16384) {
            return invalid_data("Each duration must be an integer number of samples from 2 to 16384.");
        }
        durations.push_back(static_cast<std::size_t>(length.to_integer()));
    }
    std::vector<detail::SSVEPTrial> labels;
    std::vector<Block> blocks;
    for (const auto& trial : trials) {
        if (trial.to_object().size() != 6 || !trial["id"].is_integer() || !std::in_range<std::uint32_t>(trial["id"].to_integer()) || !trial["held_out"].is_bool() ||
            (!trial["frequency_hz"].is_number() && !trial["frequency_hz"].is_null())) {
            return invalid_data("Each trial needs an unsigned 32-bit id, held_out flag, target frequency_hz or null for no control, begin, channels and data.");
        }
        auto block = read_block(trial, channels);
        if (!block) {
            return std::unexpected(block.error());
        }
        std::optional<std::size_t> target;
        if (!trial["frequency_hz"].is_null()) {
            const auto frequency = std::ranges::find(frequencies, trial["frequency_hz"].to_double());
            if (frequency == frequencies.end()) {
                return invalid_data("A trial frequency_hz is absent from the candidate list.");
            }
            target = static_cast<std::size_t>(frequency - frequencies.begin());
        }
        labels.push_back({static_cast<std::uint32_t>(trial["id"].to_integer()), block->begin, block->end(), target, trial["held_out"].to_bool()});
        blocks.push_back(std::move(*block));
    }
    if (const auto valid = detail::validate_ssvep_trials(labels, frequencies.size(), static_cast<std::size_t>(latency), durations); !valid) {
        return invalid_data(valid.error().what());
    }
    JSONArray results;
    std::string summary;
    for (const auto duration : durations) {
        std::vector<std::optional<std::size_t>> raw, bank;
        JSONArray decisions;
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            if (job.cancelled()) {
                return std::unexpected(CommandError{"cancelled", "Cancelled", {}});
            }
            const auto& block = blocks[i];
            Block window{block.begin + latency, Matrix<double>(channels.size(), duration)};
            std::copy_n(block.data.data_handle() + static_cast<std::size_t>(latency) * channels.size(), window.data.size(), window.data.data_handle());
            SsvepChoices choices;
            const auto scored = score_ssvep_window(std::move(window), rate, channels, params, job, &choices);
            if (!scored) {
                return std::unexpected(scored.error());
            }
            raw.push_back(choices.raw);
            bank.push_back(choices.bank);
            const auto& filtered = (*scored)["filter_bank"];
            // Inspect the unfiltered first sensor only after both label-blind decisions are final.
            JSONValue phase(nullptr);
            if (labels[i].target) {
                const auto fit = detail::ssvep_target_phase(block.data.view(), static_cast<std::size_t>(latency), duration,
                                                            rate, frequencies[*labels[i].target], static_cast<std::size_t>(params["harmonics"].to_integer(1)));
                if (!fit) {
                    return invalid_data(fit.error().what());
                }
                if (fit->amplitudes.empty()) {
                    phase = JSONObject{{"status", "rank_deficient"}};
                } else {
                    JSONArray amplitudes, angles;
                    for (std::size_t h = 0; h < fit->amplitudes.size(); ++h) {
                        amplitudes.append(fit->amplitudes[h]);
                        angles.append(fit->phases[h] ? JSONValue(*fit->phases[h]) : JSONValue(nullptr));
                    }
                    phase = JSONObject{{"status", "fitted"}, {"offset_v", fit->offset}, {"residual_rms_v", fit->residualRms}, {"amplitudes_v", std::move(amplitudes)}, {"phases_rad", std::move(angles)}};
                }
            }
            decisions.append(JSONObject{{"id", labels[i].id},
                                        {"held_out", labels[i].heldOut},
                                        {"target_hz", trials[i]["frequency_hz"]},
                                        {"target_phase", std::move(phase)},
                                        {"begin", (*scored)["begin"]},
                                        {"end", (*scored)["end"]},
                                        {"rank", (*scored)["rank"]},
                                        {"correlations", (*scored)["correlations"]},
                                        {"frequency_hz", (*scored)["frequency_hz"]},
                                        {"fbcca_scores", filtered["scores"]},
                                        {"fbcca_frequency_hz", filtered["frequency_hz"]}});
            job.progress(static_cast<double>(results.size() * blocks.size() + i + 1) / static_cast<double>(durations.size() * blocks.size()), "Scoring SSVEP trials by duration");
        }
        JSONObject group{{"samples", duration}, {"seconds", static_cast<double>(duration) / rate}, {"decisions", std::move(decisions)}};
        for (bool heldOut : {false, true}) {
            const auto cca = detail::summarize_ssvep(labels, raw, frequencies.size(), heldOut);
            const auto fbcca = detail::summarize_ssvep(labels, bank, frequencies.size(), heldOut);
            if (!cca || !fbcca) {
                return invalid_data("Cannot summarize an incomplete SSVEP partition.");
            }
            const auto metrics = [](const detail::SSVEPMetrics& evaluation) {
                JSONArray counts;
                for (auto count : evaluation.confusion) {
                    counts.append(count);
                }
                return JSONObject{{"confusion", std::move(counts)},
                                  {"target_trials", evaluation.targets},
                                  {"no_control_trials", evaluation.controls},
                                  {"accuracy", evaluation.accuracy},
                                  {"balanced_accuracy", evaluation.balancedAccuracy},
                                  {"target_abstention", evaluation.targetAbstention},
                                  {"no_control_abstention", evaluation.controlAbstention}};
            };
            group.insert(heldOut ? "test" : "calibration", JSONObject{{"cca", metrics(*cca)}, {"fbcca", metrics(*fbcca)}});
            if (heldOut && duration == durations.back()) {
                summary = std::format("{:.3g} s · held-out CCA {:.1f}% · FBCCA {:.1f}%", static_cast<double>(duration) / rate, 100 * cca->accuracy, 100 * fbcca->accuracy);
            }
        }
        results.append(std::move(group));
    }
    JSONArray order = params["frequencies"].to_array();
    order.append(JSONValue(nullptr));
    return JSONObject{{"summary", summary},
                      {"channels", channels},
                      {"sfreq", rate},
                      {"latency_samples", latency},
                      {"phase_reference", JSONObject{{"channel", channels[0]}, {"origin", "trial_begin"}, {"waveform", "sine"}}},
                      {"threshold", params["threshold"]},
                      {"harmonics", params["harmonics"].to_integer(1)},
                      {"filter_bank", params["filter_bank"]},
                      {"causal", false},
                      {"confusion_order_hz", order},
                      {"durations", std::move(results)}};
}

CommandOutcome decode_ssvep(const JSONObject& input, const JSONObject& params, const viz::JobContext& job)
{
    if (input["schema"].to_string() == "mne-analyze/ssvep-trials-1") {
        return evaluate_ssvep_trials(input, params, input["trials"][0]["channels"].to_array(), job);
    }
    if (input.size() != 4 || input["schema"].to_string() != "mne-analyze/ssvep-1" || input["unit"].to_string() != "V" || input["window"].to_object().size() != 3) {
        return invalid_data("Expected mne-analyze/ssvep-1 or mne-analyze/ssvep-trials-1 EEG in volts.");
    }
    const auto& channels = input["window"]["channels"].to_array();
    auto window = read_block(input["window"], channels);
    if (!window) {
        return std::unexpected(window.error());
    }
    return score_ssvep_window(std::move(*window), input["sfreq"].to_double(), channels, params, job, nullptr);
}

CommandOutcome verify_audio_clock(const JSONValue& input, const Block& block, double rate, const char* name)
{
    const auto& pairs = input.to_array();
    if (pairs.size() < 2 || pairs.size() > block.data.extent(1)) {
        return invalid_data(std::format("Provide audio_clock.{} anchors at the first and last sensor samples and optionally between them.", name));
    }
    std::vector<detail::SpeechEnvelopeDecoder::ClockAnchor> anchors;
    anchors.reserve(pairs.size());
    for (const auto& pair : pairs) {
        const auto& values = pair.to_array();
        if (values.size() != 2 || !values[0].is_integer() || !values[1].is_number() || values[0].to_integer() < block.begin || values[0].to_integer() >= block.end()) {
            return invalid_data(std::format("Each audio_clock.{} anchor needs [original sensor sample, audio seconds from nominal block start].", name));
        }
        anchors.push_back({static_cast<std::size_t>(values[0].to_integer() - block.begin), values[1].to_double()});
    }
    const auto clock = detail::SpeechEnvelopeDecoder::checkClock(anchors, block.data.extent(1), rate);
    if (!clock) {
        return invalid_data(std::format("Use strictly increasing sensor samples and audio timestamps spanning the first through last {} samples.", name));
    }
    if (!clock->aligned()) {
        return invalid_data(std::format("The {} audio clock differs by up to {:.6g} samples ({:+.6g} ppm drift). Realign the envelopes before fitting. Every anchor must be within half a sample.", name, clock->maxErrorSamples, clock->driftPpm));
    }
    return JSONObject{{"anchors", static_cast<int>(anchors.size())}, {"offset_samples", clock->offsetSamples}, {"max_error_samples", clock->maxErrorSamples}, {"drift_ppm", clock->driftPpm}};
}

CommandOutcome score_attention(const JSONValue& evaluation, const detail::SpeechEnvelopeDecoder::Prediction& decoded,
                               std::span<const double> a, std::span<const double> b, const Block& test, double rate, JSONObject result)
{
    const auto& lengths = evaluation["window_samples"].to_array();
    if (evaluation.to_object().size() != 2 || lengths.empty() || lengths.size() > 32) {
        return invalid_data("Provide attention.intervals and 1 to 32 increasing window_samples lengths.");
    }
    std::vector<detail::SpeechEnvelopeDecoder::AttentionInterval> intervals;
    auto previousEnd = test.begin;
    for (const auto& interval : evaluation["intervals"].to_array()) {
        const auto begin = interval["begin"].to_integer();
        const auto end = interval["end"].to_integer();
        const auto label = interval["attended"].to_string();
        if (interval.to_object().size() != 3 || !interval["begin"].is_integer() || !interval["end"].is_integer() ||
            begin < previousEnd || end <= begin || end > test.end() || (label != "A" && label != "B")) {
            return invalid_data("Use ordered, disjoint [begin, end) intervals on the held-out sample clock with attended A or B.");
        }
        intervals.push_back({static_cast<std::size_t>(begin - test.begin), static_cast<std::size_t>(end - test.begin), label == "A" ? 0u : 1u});
        previousEnd = end;
    }
    JSONArray scores;
    int previous = 0;
    for (const auto& length : lengths) {
        if (!length.is_integer() || length.to_integer() <= previous || length.to_integer() > static_cast<std::int64_t>(decoded.blockSamples)) {
            return invalid_data("Use increasing positive integer window_samples lengths within the held-out block.");
        }
        previous = length.to_int();
        const auto score = decoded.attention(a, b, intervals, static_cast<std::size_t>(previous));
        if (!score) {
            return invalid_data("Each duration needs a complete window per speaker and at least three samples after warmup and lag trimming in every window.");
        }
        const auto counts = [](const auto& pair) {
            return JSONArray{static_cast<int>(pair[0]), static_cast<int>(pair[1])};
        };
        const auto mean = [&](double value) {
            return score->paired ? JSONValue(value) : JSONValue(nullptr);
        };
        const auto seconds = previous / rate;
        if (!std::isfinite(seconds)) {
            return invalid_data("The window duration in seconds exceeds the numeric range. Check sfreq in Hz.");
        }
        scores.append(JSONObject{{"window_samples", previous}, {"duration_s", seconds}, {"scored_samples", previous - static_cast<int>(decoded.blockSamples - decoded.envelope.size())}, {"windows", counts(score->windows)}, {"correct", counts(score->correct)}, {"abstained", counts(score->abstained)}, {"balanced_accuracy", score->balancedAccuracy}, {"paired_windows", static_cast<int>(score->paired)}, {"attended_r", mean(score->attended)}, {"ignored_r", mean(score->ignored)}, {"shuffled_r", mean(score->shuffled)}});
    }
    result.insert("attention", scores);
    result.insert("summary", std::format("Balanced accuracy {:.1f}% at {:.3g} s", 100.0 * scores[0]["balanced_accuracy"].to_double(), scores[0]["duration_s"].to_double()));
    return result;
}

CommandOutcome evaluate_transcripts(const JSONValue& input, const detail::SpeechRetrieval& scores, std::size_t candidateCount)
{
    const auto read = [](const JSONArray& rows, std::size_t count, bool reference) -> std::optional<std::vector<detail::SpeechTranscript>> {
        if (rows.size() != count) {
            return std::nullopt;
        }
        const auto tokens = [reference](const JSONValue& value, std::vector<std::uint32_t>& ids) {
            const auto& sequence = value.to_array();
            if (!value.is_array() || (reference && sequence.empty()) || sequence.size() > 2048) {
                return false;
            }
            for (const auto& token : sequence) {
                if (!token.is_integer() || !std::in_range<std::uint32_t>(token.to_integer())) {
                    return false;
                }
                ids.push_back(static_cast<std::uint32_t>(token.to_integer()));
            }
            return true;
        };
        std::vector<detail::SpeechTranscript> result(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].to_object().size() != 2 || !tokens(rows[i]["phonemes"], result[i].phonemes) || !tokens(rows[i]["words"], result[i].words)) {
                return std::nullopt;
            }
        }
        return result;
    };
    const auto gallery = read(input["gallery"].to_array(), candidateCount, true);
    if (!gallery || (input.to_object().size() != 1 && input.to_object().size() != 4)) {
        return invalid_data("Provide one transcript per gallery item with 1–2048 unsigned 32-bit phonemes and words. Include all three external comparisons or none.");
    }
    const auto group = [](const detail::SpeechErrors& values) -> JSONValue {
        if (!values.words) {
            return nullptr;
        }
        return JSONObject{{"phoneme_edits", values.phonemeEdits}, {"phonemes", values.phonemes}, {"word_edits", values.wordEdits}, {"words", values.words}, {"per", static_cast<double>(values.phonemeEdits) / static_cast<double>(values.phonemes)}, {"wer", static_cast<double>(values.wordEdits) / static_cast<double>(values.words)}};
    };
    JSONObject result;
    for (const std::string name : {"retrieved", "neural_only", "language_only", "combined"}) {
        std::vector<detail::SpeechTranscript> hypotheses;
        if (name != "retrieved") {
            if (input.to_object().size() == 1) {
                break;
            }
            auto supplied = read(input[name].to_array(), scores.trials.size(), false);
            if (!supplied) {
                return invalid_data(std::format("Supply one {} transcript per query with up to 2048 unsigned 32-bit phonemes and words. Empty arrays represent silence.", name));
            }
            hypotheses = std::move(*supplied);
        }
        const auto counts = detail::score_speech_tokens(scores, *gallery, hypotheses, 16777216);
        if (!counts) {
            return invalid_data(counts.error().what());
        }
        result.insert(name, JSONObject{{"within_speaker", group((*counts)[0])}, {"cross_speaker", group((*counts)[1])}});
    }
    return result;
}

CommandOutcome rank_speech_embeddings(const JSONValue& input, const JSONValue& split, const JSONObject& timing, std::size_t length,
                                      const detail::SpeechRetrieval& baseline, const JSONValue& transcripts)
{
    const auto& model = input["model"];
    const auto sha = model["weights_sha256"].to_string();
    const auto text = [](const JSONValue& value) {
        const auto label = value.to_string();
        return label.size() <= 1024 && label.find_first_not_of(" \t\n\r") != std::string_view::npos;
    };
    if (model.to_object().size() != 4 || !text(model["name"]) || !text(model["revision"]) || !text(model["preprocessing"]) || sha.size() != 64 || sha.find_first_not_of("0123456789abcdef") != std::string_view::npos) {
        return invalid_data("Identify the frozen speech model by name, revision, preprocessing and lowercase weights_sha256.");
    }
    const auto& training = input["training"];
    if (input.to_object().size() != 9 || training.to_object().size() != 3 || input["channels"] != timing["channels"] || input["unit"] != timing["unit"] || !input["sfreq"].is_number() || input["sfreq"].to_double() != timing["sfreq"].to_double() || !input["training_listener"].is_integer() || input["training_listener"] != split["training_listener"] || !input["test_listener"].is_integer() || input["test_listener"] != split["test_listener"]) {
        return invalid_data("Use the same listeners, ordered sensor channels, units and sample rate for embeddings and envelope retrieval.");
    }
    for (const auto* key : {"utterance", "source_audio", "speaker"}) {
        if (!training[key].is_integer() || training[key] != split["training"][key]) {
            return invalid_data("Match the embedding calibration utterance, source recording and speaker to the envelope model.");
        }
    }
    const auto& gallery = input["gallery"].to_array();
    const auto& queries = input["queries"].to_array();
    const auto dimensions = gallery[0]["vector"].to_array().size();
    if (gallery.size() != split["gallery"].to_array().size() || queries.size() != baseline.trials.size() ||
        dimensions < 2 || dimensions > 4096 || dimensions > 16777216 / gallery.size() / queries.size()) {
        return invalid_data("Match every gallery item and query with 2–4096 features. Limit candidates × trials × dimensions to 16777216.");
    }
    const auto left = timing["warmup"].to_integer() + std::max(0, timing["first_lag"].to_int());
    const auto right = static_cast<std::int64_t>(length) + std::min(0, timing["last_lag"].to_int());
    for (std::size_t i = 0; i < gallery.size(); ++i) {
        const auto& row = gallery[i];
        if (row.to_object().size() != 3 || !row["utterance"].is_integer() || row["utterance"] != split["gallery"][i]["utterance"] || !row["source_audio"].is_integer() || row["source_audio"] != split["gallery"][i]["source_audio"] || !valid_samples(row["vector"].to_array(), dimensions)) {
            return invalid_data("Match every speech vector to the ordered gallery by utterance and source_audio. Use finite components.");
        }
    }
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const auto& row = queries[i];
        const auto begin = split["queries"][i]["begin"].to_integer();
        if (row.to_object().size() != 3 || !row["begin"].is_integer() || row["begin"].to_integer() != begin + left || !row["end"].is_integer() || row["end"].to_integer() != begin + right || !valid_samples(row["vector"].to_array(), dimensions)) {
            return invalid_data(std::format("Neural embedding {} needs sensor interval [{}, {}) and a finite vector without target labels.", i + 1, begin + left, begin + right));
        }
    }
    const auto matrix = [dimensions](const JSONArray& rows) {
        Matrix<double> values(dimensions, rows.size());
        for (std::size_t col = 0; col < rows.size(); ++col) {
            const auto& vector = rows[col]["vector"].to_array();
            for (std::size_t d = 0; d < dimensions; ++d) {
                values[d, col] = vector[d].to_double();
            }
        }
        return values;
    };
    auto speech = matrix(gallery);
    auto neural = matrix(queries);
    const auto scores = detail::retrieve_speech_embeddings(baseline, speech.view(), neural.view(), static_cast<std::size_t>(split["k"].to_integer()));
    if (!scores) {
        return invalid_data(scores.error().what());
    }
    JSONArray ranks;
    JSONArray cosines;
    JSONArray winners;
    for (const auto& trial : scores->trials) {
        ranks.append(trial.rank);
        cosines.append(trial.targetSimilarity);
        winners.append(trial.winner ? gallery[*trial.winner]["utterance"] : JSONValue(nullptr));
    }
    JSONObject result{{"model", model}, {"dimensions", dimensions}, {"retrieved_utterances", winners}, {"ranks", ranks}, {"target_cosines", cosines}};
    for (std::size_t i = 0; i < 2; ++i) {
        const auto& group = scores->speakers[i];
        const auto& reference = baseline.speakers[i];
        const auto key = i == 0 ? "within_speaker" : "cross_speaker";
        if (!group.trials) {
            result.insert(key, nullptr);
            continue;
        }
        const auto n = static_cast<double>(group.trials);
        const auto one = static_cast<double>(group.top1) / n;
        const auto top = static_cast<double>(group.topK) / n;
        result.insert(key, JSONObject{{"trials", group.trials}, {"top1", one}, {"topK", top}, {"top1_minus_envelope", one - static_cast<double>(reference.top1) / n}, {"topK_minus_envelope", top - static_cast<double>(reference.topK) / n}});
    }
    if (!transcripts.is_undefined()) {
        const auto errors = evaluate_transcripts(JSONObject{{"gallery", transcripts["gallery"]}}, *scores, gallery.size());
        if (!errors) {
            return std::unexpected(errors.error());
        }
        result.insert("transcript_errors", (*errors)["retrieved"]);
    }
    return result;
}

CommandOutcome rank_speech(const JSONValue& input, const JSONArray& candidates, const detail::SpeechEnvelopeDecoder::Prediction& decoded,
                           const Block& test, JSONObject result, const JSONValue& transcripts, const JSONValue& embeddings)
{
    const auto& gallery = input["gallery"].to_array();
    const auto& trials = input["queries"].to_array();
    const auto k = input["k"].to_integer();
    if (input.to_object().size() != 6 || !input["k"].is_integer() || k < 1 || !std::in_range<std::size_t>(k) ||
        gallery.size() < 2 || gallery.size() != candidates.size() || trials.empty()) {
        return invalid_data("Provide retrieval training, training_listener, test_listener, gallery, queries and positive integer k. Match each candidate to one gallery item.");
    }
    const auto id = [](const JSONValue& value) {
        return value.is_integer() && std::in_range<std::uint32_t>(value.to_integer());
    };
    const auto item = [&](const JSONValue& value) -> std::optional<detail::SpeechItem> {
        if (value.to_object().size() != 3 || !id(value["utterance"]) || !id(value["source_audio"]) || !id(value["speaker"])) {
            return std::nullopt;
        }
        return detail::SpeechItem{static_cast<std::uint32_t>(value["utterance"].to_integer()), static_cast<std::uint32_t>(value["source_audio"].to_integer()), static_cast<std::uint32_t>(value["speaker"].to_integer())};
    };
    const auto training = item(input["training"]);
    if (!training || !id(input["training_listener"]) || !id(input["test_listener"])) {
        return invalid_data("Use unsigned 32-bit listener, utterance, source_audio and speaker IDs for speech retrieval.");
    }
    const auto length = candidates[0].to_array().size();
    if (length < 3 || length > decoded.blockSamples || trials.size() > decoded.blockSamples / length || gallery.size() > 16777216 / decoded.blockSamples) {
        return invalid_data("Use non-overlapping queries with at least three samples each and at most 16777216 candidate-by-held-out samples.");
    }
    std::vector<detail::SpeechItem> items;
    std::vector<std::vector<double>> storage;
    std::vector<std::span<const double>> envelopes;
    storage.reserve(gallery.size());
    for (std::size_t i = 0; i < gallery.size(); ++i) {
        const auto candidate = item(gallery[i]);
        if (!candidate || !valid_samples(candidates[i].to_array(), length)) {
            return invalid_data("Provide equal-length finite candidate rows and one utterance, source_audio and speaker ID per gallery item.");
        }
        items.push_back(*candidate);
        storage.push_back(numbers(candidates[i].to_array()));
        envelopes.emplace_back(storage.back());
    }
    std::vector<detail::SpeechQuery> queries;
    for (const auto& trial : trials) {
        const auto first = trial["begin"].to_integer();
        if (trial.to_object().size() != 2 || !trial["begin"].is_integer() || first < test.begin || first >= test.end() || !id(trial["utterance"])) {
            return invalid_data("Provide a held-out sample begin and target utterance ID for every retrieval query.");
        }
        queries.push_back({static_cast<std::size_t>(first - test.begin), static_cast<std::uint32_t>(trial["utterance"].to_integer())});
    }
    const auto scores = detail::retrieve_speech(decoded, *training, items, envelopes, queries, static_cast<std::size_t>(k));
    if (!scores) {
        return invalid_data(scores.error().what());
    }
    JSONArray ranks;
    JSONArray correlations;
    JSONArray winners;
    for (const auto& trial : scores->trials) {
        ranks.append(trial.rank);
        correlations.append(trial.targetSimilarity);
        winners.append(trial.winner ? JSONValue(items[*trial.winner].utterance) : JSONValue(nullptr));
    }
    if (!transcripts.is_undefined()) {
        const auto comparisons = evaluate_transcripts(transcripts, *scores, gallery.size());
        if (!comparisons) {
            return std::unexpected(comparisons.error());
        }
        result.insert("transcript_errors", *comparisons);
    }
    if (!embeddings.is_undefined()) {
        const auto& models = embeddings.to_object();
        if (models.empty() || models.size() != static_cast<std::size_t>(models.contains("contrastive") + models.contains("hierarchical"))) {
            return invalid_data("Provide supplied embeddings for contrastive or hierarchical retrieval, or both.");
        }
        JSONObject comparisons;
        for (const auto* name : {"contrastive", "hierarchical"}) {
            if (models.contains(name)) {
                const auto ranked = rank_speech_embeddings(models[name], input, result, length, *scores, transcripts);
                if (!ranked) {
                    return std::unexpected(ranked.error());
                }
                comparisons.insert(name, *ranked);
            }
        }
        result.insert("external_embeddings", comparisons);
    }
    const auto group = [](const detail::SpeechRetrieval::Group& values) -> JSONValue {
        if (!values.trials) {
            return nullptr;
        }
        const auto n = static_cast<double>(values.trials);
        return JSONObject{{"trials", values.trials}, {"top1", static_cast<double>(values.top1) / n}, {"topK", static_cast<double>(values.topK) / n}};
    };
    const auto pool = static_cast<double>(gallery.size());
    const bool sameListener = input["training_listener"].to_integer() == input["test_listener"].to_integer();
    result.insert("retrieval", JSONObject{{"manifest", input}, {"candidate_count", gallery.size()}, {"window_samples", length}, {"same_listener", sameListener}, {"retrieved_utterances", winners}, {"ranks", ranks}, {"target_correlations", correlations}, {"chance_top1", 1.0 / pool}, {"chance_topK", static_cast<double>(k) / pool}, {"within_speaker", group(scores->speakers[0])}, {"cross_speaker", group(scores->speakers[1])}});
    result.insert("summary", std::format("Top-{} hits {}/{} across {} candidates", k, scores->speakers[0].topK + scores->speakers[1].topK, queries.size(), gallery.size()));
    return result;
}

CommandOutcome decode_synthesis(const JSONObject& input, const JSONObject& params, const viz::JobContext& job)
{
    const auto& training = input["training"];
    const auto& heldOut = input["held_out"];
    const auto condition = input["condition"].to_string();
    const auto modality = input["modality"].to_string();
    const auto unit = input["unit"].to_string();
    const auto validId = [](const JSONValue& id) {
        return id.is_integer() && std::in_range<std::uint32_t>(id.to_integer());
    };
    if (input.size() != 9 || training.to_object().size() != 5 || heldOut.to_object().size() != 4 ||
        !validId(training["utterance"]) || !validId(heldOut["utterance"]) || training["utterance"] == heldOut["utterance"]) {
        return invalid_data("Use distinct nonnegative utterance IDs. Only begin, channels, data and utterance are allowed in held_out. Supply band_rms in training only.");
    }
    if ((condition != "perceived" && condition != "overt" && condition != "attempted") ||
        !((modality == "meg" && (unit == "T" || unit == "T/m")) || ((modality == "eeg" || modality == "ecog" || modality == "seeg") && unit == "V"))) {
        return invalid_data("Identify perceived, overt or attempted speech and one modality per job. Use V for eeg, ecog or seeg and T or T/m for meg.");
    }
    const auto& channels = training["channels"].to_array();
    const auto train = read_block(training, channels);
    if (!train) {
        return std::unexpected(train.error());
    }
    const auto test = read_block(heldOut, channels);
    if (!test) {
        return std::unexpected(test.error());
    }
    const int first = params["first_lag"].to_int();
    const int last = params["last_lag"].to_int();
    const auto warmup = params["warmup"].to_integer();
    const double ridge = params["ridge"].to_double();
    const auto rate = input["sfreq"].to_integer();
    const auto audio = input["audio_sfreq"].to_integer();
    if (!input["sfreq"].is_integer() || !input["audio_sfreq"].is_integer() || rate <= 0 ||
        (audio != 8000 && audio != 16000) || audio % rate != 0) {
        return invalid_data("Choose audio_sfreq of 8000 or 16000 Hz and a positive integer sfreq that divides it exactly.");
    }
    const auto stride = audio / rate;
    const auto start = warmup + std::max(0, -first);
    const auto trim = start + std::max(0, last);
    const auto frames = test->end() - test->begin - trim;
    if (test->begin < train->end() || last < first || (last - first + 1) * std::ssize(channels) > 256 ||
        train->end() - train->begin - trim < 2 || frames < 2 || frames > 65536 / stride || test->end() > std::numeric_limits<std::int64_t>::max() / stride) {
        return invalid_data("Separate blocks chronologically. Use at most 256 channel-lag pairs, two or more valid frames per block and at most 65536 output samples within the audio clock.");
    }
    const auto& bands = training["band_rms"].to_array();
    const auto& edges = input["band_edges_hz"].to_array();
    if (bands.size() < 2 || bands.size() > 16 || !valid_samples(edges, bands.size() + 1)) {
        return invalid_data("Provide 2–16 training band_rms rows and one more band edge in Hz than bands.");
    }
    const auto frequencies = numbers(edges);
    if (frequencies.front() <= 0 || frequencies.back() >= audio / 2.0 ||
        std::adjacent_find(frequencies.begin(), frequencies.end(), std::greater_equal<>()) != frequencies.end()) {
        return invalid_data("Use strictly increasing band edges above zero and below the audio Nyquist frequency.");
    }
    std::vector<std::vector<double>> targets;
    std::vector<std::span<const double>> rows;
    std::vector<double> prior;
    targets.reserve(bands.size());
    for (const auto& band : bands) {
        if (!valid_samples(band.to_array(), train->data.extent(1))) {
            return invalid_data("Align every band_rms row to the training block, one value per sensor sample.");
        }
        auto& amplitudes = targets.emplace_back(numbers(band.to_array()));
        if (std::ranges::any_of(amplitudes, [](double value) { return value < 0 || value > 1; })) {
            return invalid_data("Express band RMS values as nonnegative fractions of full scale, up to 1.");
        }
        const auto count = train->end() - train->begin - trim;
        const double mean = std::accumulate(amplitudes.begin() + start, amplitudes.begin() + start + count, 0.0) / count;
        prior.push_back(mean);
        for (auto& sample : amplitudes) {
            sample -= mean;
        }
        rows.emplace_back(amplitudes);
    }
    job.progress(0.2, "Fitting band envelopes on training sensors only");
    const auto models = detail::SpeechEnvelopeDecoder::fitBank(train->data.view(), rows, {static_cast<double>(rate), first, last, static_cast<std::size_t>(warmup), ridge});
    if (models.empty()) {
        return invalid_data("Cannot fit the training band envelopes. Check the sensor scale and ridge penalty.");
    }
    std::vector<std::vector<double>> predicted;
    for (std::size_t i = 0; i < models.size(); ++i) {
        if (job.cancelled()) {
            return std::unexpected(CommandError{"cancelled", "Cancelled", {}});
        }
        const auto decoded = models[i].predict(test->data.view(), static_cast<double>(rate));
        if (!decoded || std::ssize(decoded->envelope.view()) != frames || decoded->firstSample != static_cast<std::size_t>(start)) {
            return invalid_data("Check the lag window and held-out sensor scale.");
        }
        auto& amplitudes = predicted.emplace_back();
        amplitudes.reserve(decoded->envelope.size());
        for (double value : decoded->envelope.view()) {
            amplitudes.push_back(std::max(0.0, value + prior[i]));
        }
    }
    job.progress(0.8, "Synthesizing neural and training-only audio");
    const auto waveforms = detail::synthesize_speech(predicted, prior, frequencies, static_cast<int>(rate), static_cast<int>(audio));
    if (!waveforms) {
        return invalid_data("Cannot synthesize finite samples. Check the band spacing and amplitude scale.");
    }
    const auto array = [](std::span<const double> samples) {
        JSONArray values;
        for (double sample : samples) {
            values.append(sample);
        }
        return values;
    };
    const auto begin = test->begin + start;
    return JSONObject{{"summary", std::format("Noise vocoder · {} samples at {} Hz · intelligibility unverified", frames * stride, audio)},
                      {"condition", input["condition"]},
                      {"modality", input["modality"]},
                      {"unit", input["unit"]},
                      {"channels", channels},
                      {"training_utterance", training["utterance"]},
                      {"held_out_utterance", heldOut["utterance"]},
                      {"training_end", train->end()},
                      {"begin", begin},
                      {"end", begin + frames},
                      {"sfreq", rate},
                      {"audio_begin", begin * stride},
                      {"audio_end", (begin + frames) * stride},
                      {"audio_sfreq", audio},
                      {"first_lag", first},
                      {"last_lag", last},
                      {"warmup", warmup},
                      {"ridge", ridge},
                      {"band_edges_hz", edges},
                      {"prior_rms", array(prior)},
                      {"neural_audio", array(waveforms->neural)},
                      {"prior_audio", array(waveforms->prior)},
                      {"intelligibility_verified", false}};
}

// All three fits start from unmodified sensors. A sign reversal changes the contributing sensor
// samples even on identical target support, so each fit estimates its own calibration offsets.
CommandOutcome fit_pcm_attention(const Block& train, const Block& test, const std::array<detail::AlignedAudio, 3>& aligned,
                                 const JSONValue& evaluation, detail::SpeechEnvelopeDecoder::Settings settings, const viz::JobContext& job, JSONObject result)
{
    const auto [rate, first, last, warmup, ridge, matched] = settings;
    const auto margin = std::max(-first, last);
    const auto start = static_cast<std::int64_t>(warmup) + (matched ? margin : std::max(0, -first));
    const auto trimEnd = matched ? margin : std::max(0, last);
    const auto stop = train.end() - train.begin - trimEnd;
    const auto count = stop - start;
    const auto& rms = aligned[0].rms;
    const auto base = rms.begin() + start;
    if (count < 3 || std::all_of(base, base + count, [&](double value) { return value == *base; })) {
        return invalid_data("The training speech RMS is constant over complete lag windows. Check the audio track and timing.");
    }
    const auto mean = std::accumulate(base, base + count, 0.0) / count;
    auto target = rms;
    for (double& value : target) {
        value -= mean;
    }
    const auto channels = train.data.extent(0);
    std::vector<double> offsets(channels);
    JSONArray means;
    for (std::size_t c = 0; c < channels; ++c) {
        for (auto i = start + first; i < stop + last; ++i) {
            offsets[c] += train.data[c, static_cast<std::size_t>(i)];
        }
        offsets[c] /= static_cast<double>(count + last - first);
        means.append(offsets[c]);
    }
    const auto centered = [&](const Block& block) {
        Matrix<double> data(channels, block.data.extent(1));
        for (std::size_t i = 0; i < data.extent(1); ++i) {
            for (std::size_t c = 0; c < channels; ++c) {
                data[c, i] = block.data[c, i] - offsets[c];
            }
        }
        return data;
    };
    if (job.cancelled()) {
        return std::unexpected(CommandError{"cancelled", "Cancelled", {}});
    }
    detail::SpeechEnvelopeDecoder decoder;
    {
        const auto sensors = centered(train);
        if (!decoder.fit(sensors.view(), target, settings)) {
            return invalid_data("Check the training EEG or MEG scale and ridge penalty.");
        }
    }
    if (job.cancelled()) {
        return std::unexpected(CommandError{"cancelled", "Cancelled", {}});
    }
    const auto sensors = centered(test);
    const auto decoded = decoder.predict(sensors.view(), rate);
    if (!decoded) {
        return invalid_data("Cannot decode the held-out sensor samples. Check the sensor scale and lag window.");
    }
    if (!matched) {
        JSONArray envelope;
        for (double sample : decoded->envelope.view()) {
            envelope.append(sample);
        }
        result.insert("envelope", std::move(envelope));
    }
    const auto begin = test.begin + static_cast<std::int64_t>(decoded->firstSample);
    result.insert("begin", begin);
    result.insert("end", begin + static_cast<std::int64_t>(decoded->envelope.size()));
    result.insert("training_target_begin", train.begin + start);
    result.insert("training_target_end", train.begin + stop);
    result.insert("first_lag", first);
    result.insert("last_lag", last);
    result.insert("ridge", ridge);
    result.insert("lookahead_s", std::max(0, last) / rate);
    result.insert("training_rms_mean", mean);
    result.insert("training_sensor_means", std::move(means));
    return score_attention(evaluation, *decoded, aligned[1].rms, aligned[2].rms, test, rate, std::move(result));
}

CommandOutcome decode_mixture(const JSONObject& input, const JSONObject& params, const viz::JobContext& job)
{
    const auto& training = input["training"];
    const auto& held = input["held_out"];
    const auto& candidates = held["candidates"].to_array();
    const auto unit = input["unit"].to_string();
    const auto rate = input["sfreq"].to_double();
    const auto drift = input["max_drift_ppm"].to_double();
    if (input.size() != 8 || !input["listener"].is_integer() || !std::in_range<std::uint32_t>(input["listener"].to_integer()) ||
        !input["max_drift_ppm"].is_number() || !input["attention"].is_object() || (unit != "V" && unit != "T" && unit != "T/m") ||
        training.to_object().size() != 4 || held.to_object().size() != 4 || candidates.size() != 2) {
        return invalid_data("Provide one listener, common V, T or T/m units, max_drift_ppm, one training audio source, two held-out candidates and attention intervals.");
    }
    const auto& channels = training["channels"].to_array();
    const auto train = read_block(training, channels);
    if (!train) {
        return std::unexpected(train.error());
    }
    const auto test = read_block(held, channels);
    if (!test) {
        return std::unexpected(test.error());
    }
    const int first = params["first_lag"].to_int();
    const int last = params["last_lag"].to_int();
    const auto warmup = params["warmup"].to_integer();
    const double ridge = params["ridge"].to_double();
    const auto targetStart = warmup + std::max(0, -first);
    const auto trainSize = train->end() - train->begin;
    const auto count = trainSize - targetStart - std::max(0, last);
    if (test->begin < train->end() || first > last || (last - first + 1) * std::ssize(channels) > 256 || count < 3 ||
        test->end() - test->begin - targetStart - std::max(0, last) < 3) {
        return invalid_data("Use chronologically separate training and test blocks with at least three complete lag windows and up to 256 channel-lag pairs.");
    }
    job.progress(0.1, "Checking source identities and measured audio clocks");
    const std::array sources{&training["audio"], &candidates[0], &candidates[1]};
    std::array<detail::AlignedAudio, 3> aligned;
    std::set<std::int64_t> ids;
    std::set<std::string_view> streams;
    std::array<std::vector<std::byte>, 2> selections;
    JSONArray clocks;
    for (std::size_t i = 0; i < sources.size(); ++i) {
        if (job.cancelled()) {
            return std::unexpected(CommandError{"cancelled", "Cancelled", {}});
        }
        const auto& source = *sources[i];
        const auto& block = i ? *test : *train;
        const auto text = source["pcm16_le"].to_string();
        const auto id = source["source_audio"].to_integer();
        if (source.to_object().size() != 4 || !source["source_audio"].is_integer() || !std::in_range<std::uint32_t>(id) ||
            !source["sfreq"].is_integer() || !std::in_range<int>(source["sfreq"].to_integer()) ||
            !ids.insert(id).second || !streams.insert(text).second) {
            return invalid_data("Give training and each candidate distinct source_audio IDs and different mono PCM streams with integer audio rates.");
        }
        const auto pcm = from_base64(text);
        if (!pcm || to_base64(*pcm) != text) {
            return invalid_data("Supply canonical base64 of signed mono 16-bit little-endian PCM without a WAV header.");
        }
        std::vector<detail::AudioBoundary> anchors;
        for (const auto& pair : source["anchors"].to_array()) {
            const auto& row = pair.to_array();
            if (row.size() != 2 || !row[0].is_integer() || !row[1].is_integer() || !std::in_range<std::size_t>(row[1].to_integer())) {
                return invalid_data("Each audio boundary needs [original sensor sample, nonnegative PCM frame]. Include the exclusive end.");
            }
            anchors.push_back({row[0].to_integer(), static_cast<std::size_t>(row[1].to_integer())});
        }
        const int audioRate = source["sfreq"].to_int();
        auto values = detail::align_speech_audio(*pcm, anchors, block.begin, block.data.extent(1), rate, audioRate, drift);
        if (!values) {
            return invalid_data(std::format("Source {}: {}", id, values.error().what()));
        }
        // Different leading or trailing padding must not disguise a repeated stimulus.
        // Alignment above checked that all frame boundaries are strictly increasing and in range.
        const auto selected = std::span(*pcm).subspan(2 * anchors.front().frame, 2 * (anchors.back().frame - anchors.front().frame));
        for (std::size_t old = 0; old < i; ++old) {
            if (std::ranges::equal(selections[old], selected)) {
                return invalid_data("Selected PCM samples are identical across sources. Use distinct calibration and held-out recordings.");
            }
        }
        if (i < selections.size()) {
            selections[i].assign(selected.begin(), selected.end());
        }
        clocks.append(JSONObject{{"source_audio", id}, {"sfreq", audioRate}, {"anchors", source["anchors"]}, {"drift_ppm", values->driftPpm}, {"max_abs_drift_ppm", values->peakAbsoluteDriftPpm}});
        aligned[i] = std::move(*values);
    }
    job.progress(0.35, "Fitting the speech decoder on the calibration recording");
    const auto& attention = input["attention"];
    detail::SpeechEnvelopeDecoder::Settings settings{rate, first, last, static_cast<std::size_t>(warmup), ridge};
    JSONObject metadata{{"listener", input["listener"]}, {"sfreq", rate}, {"unit", input["unit"]}, {"channels", channels}, {"training_end", train->end()}, {"warmup", warmup}, {"audio_sources", std::move(clocks)}, {"max_drift_ppm", drift}};
    auto result = fit_pcm_attention(*train, *test, aligned, attention, settings, job, std::move(metadata));
    if (!result) {
        return result;
    }

    // Refit both directions on the very same target samples, including inside every attention window.
    const auto margin = std::max(-first, last);
    const auto trim = warmup + 2 * margin;
    JSONArray included, excluded;
    for (const auto& length : attention["window_samples"].to_array()) {
        (length.to_integer() - trim >= 3 ? included : excluded).append(length);
    }
    JSONObject control{{"excluded_window_samples", std::move(excluded)}};
    if (first == -last) {
        control.insert("status", "symmetric_lags");
    } else if (included.empty() || trainSize - trim < 3) {
        control.insert("status", "insufficient_support");
    } else {
        const auto& rms = aligned[0].rms;
        const auto base = rms.begin() + warmup + margin;
        if (std::all_of(base, rms.end() - margin, [&](double value) { return value == *base; })) {
            control.insert("status", "constant_training_rms");
        } else {
            const JSONObject matched{{"intervals", attention["intervals"]}, {"window_samples", std::move(included)}};
            settings.matchReversedLags = true;
            for (const bool reverse : {false, true}) {
                if (reverse) {
                    settings.firstLagSamples = -last;
                    settings.lastLagSamples = -first;
                }
                job.progress(reverse ? 0.8 : 0.6, "Checking lag direction on matched speech samples");
                const auto scores = fit_pcm_attention(*train, *test, aligned, matched, settings, job, {});
                if (!scores) {
                    return std::unexpected(scores.error());
                }
                control.insert(reverse ? "reversed" : "requested", *scores);
            }
            control.insert("status", "evaluated");
        }
    }
    auto output = result->to_object();
    output.insert("lag_sign_control", std::move(control));
    return output;
}

CommandOutcome decode_speech(const JSONObject& input, const JSONObject& params, const viz::JobContext& job)
{
    if (input["schema"].to_string() == "mne-analyze/speech-pcm-1") {
        return decode_mixture(input, params, job);
    }
    if (input["schema"].to_string() == "mne-analyze/speech-synthesis-1") {
        return decode_synthesis(input, params, job);
    }
    const auto& training = input["training"];
    const auto& heldOut = input["held_out"];
    const auto unit = input["unit"].to_string();
    const bool retrieval = input.contains("retrieval");
    const auto fields = 5u + input.contains("attention") + input.contains("audio_clock") + retrieval + (retrieval && input.contains("transcripts")) + (retrieval && input.contains("embeddings"));
    if (retrieval && input.contains("attention")) {
        return invalid_data("Select either a retrieval gallery or attention intervals in one envelope job.");
    }
    if (input.size() != fields || input["schema"].to_string() != "mne-analyze/speech-envelope-1" || (unit != "V" && unit != "T" && unit != "T/m") ||
        training.to_object().size() != 4 || heldOut.to_object().size() != 4) {
        return invalid_data("Expected mne-analyze/speech-envelope-1 with one common sensor unit (V, T or T/m).");
    }
    const auto& channels = training["channels"].to_array();
    const auto train = read_block(training, channels);
    if (!train) {
        return std::unexpected(train.error());
    }
    const auto test = read_block(heldOut, channels);
    if (!test) {
        return std::unexpected(test.error());
    }
    const auto& target = training["envelope"].to_array();
    const auto& candidates = heldOut["candidates"].to_array();
    if (test->begin < train->end() || !valid_samples(target, train->data.extent(1))) {
        return invalid_data("Use strictly separate chronological blocks and one aligned training envelope.");
    }
    if (!retrieval && (candidates.size() != 2 || !valid_samples(candidates[0].to_array(), test->data.extent(1)) || !valid_samples(candidates[1].to_array(), test->data.extent(1)))) {
        return invalid_data("Supply two aligned test candidate envelopes.");
    }
    const double rate = input["sfreq"].to_double();
    JSONObject clocks;
    if (input.contains("audio_clock")) {
        const auto& clock = input["audio_clock"];
        if (clock.to_object().size() != 2) {
            return invalid_data("Include both training and held_out anchors in audio_clock.");
        }
        for (const auto& [name, block] : {std::pair{"training", &*train}, std::pair{"held_out", &*test}}) {
            const auto checked = verify_audio_clock(clock[name], *block, rate, name);
            if (!checked) {
                return std::unexpected(checked.error());
            }
            clocks.insert(name, *checked);
        }
    }
    const int first = params["first_lag"].to_int();
    const int last = params["last_lag"].to_int();
    const auto warmup = params["warmup"].to_integer();
    const double ridge = params["ridge"].to_double();
    if (last < first || (last - first + 1) * std::ssize(channels) > 256) {
        return invalid_data("Use increasing inclusive lags with at most 256 channel-lag pairs.");
    }
    detail::SpeechEnvelopeDecoder decoder;
    job.progress(0.2, "Fitting on the training block only");
    if (!decoder.fit(train->data.view(), numbers(target), {rate, first, last, static_cast<std::size_t>(warmup), ridge})) {
        return invalid_data("Cannot fit the ridge model. Check the penalty, lag range and training length.");
    }
    if (job.cancelled()) {
        return std::unexpected(CommandError{"cancelled", "Cancelled", {}});
    }
    job.progress(0.7, "Reconstructing the held-out envelope");
    const auto decoded = decoder.predict(test->data.view(), rate);
    if (!decoded) {
        return invalid_data("The test block does not contain a complete lag window.");
    }
    const auto begin = test->begin + static_cast<std::int64_t>(decoded->firstSample);
    const auto end = begin + static_cast<std::int64_t>(decoded->envelope.size());
    JSONArray envelope;
    for (double sample : decoded->envelope.view()) {
        envelope.append(sample);
    }
    JSONObject result{{"training_end", train->end()},
                      {"begin", begin},
                      {"end", end},
                      {"sfreq", rate},
                      {"channels", channels},
                      {"unit", input["unit"]},
                      {"first_lag", first},
                      {"last_lag", last},
                      {"warmup", warmup},
                      {"ridge", ridge},
                      {"lookahead_s", std::max(0, last) / rate},
                      {"envelope", envelope}};
    if (input.contains("audio_clock")) {
        result.insert("audio_clock", clocks);
    }
    if (retrieval) {
        return rank_speech(input["retrieval"], candidates, *decoded, *test, std::move(result), input["transcripts"], input["embeddings"]);
    }
    const auto firstCandidate = numbers(candidates[0].to_array());
    const auto secondCandidate = numbers(candidates[1].to_array());
    if (input.contains("attention")) {
        return score_attention(input["attention"], *decoded, firstCandidate, secondCandidate, *test, rate, std::move(result));
    }
    const auto a = decoded->correlation(firstCandidate);
    const auto b = decoded->correlation(secondCandidate);
    if (!a || !b) {
        return invalid_data("Correlation needs at least two valid samples and nonconstant envelopes.");
    }
    const bool tied = std::abs(*a - *b) < 1e-12;
    result.insert("summary", std::format("{} · r(A) {:.3f}, r(B) {:.3f}", tied ? "Tie" : (*a > *b ? "A" : "B"), *a, *b));
    result.insert("correlations", JSONArray{*a, *b});
    result.insert("candidate", tied ? JSONValue(nullptr) : JSONValue(*a > *b ? "A" : "B"));
    return result;
}
} // namespace

void AnalyzeCommands::register_decoding_commands()
{
    register_visual_field_command();
    enum class Task
    {
        Ssvep,
        Speech,
        Reconstruction,
        Retrieval
    };
    const auto integer = [](const char* title, int minimum, int maximum) {
        return JSONObject{{"type", "integer"}, {"title", title}, {"minimum", minimum}, {"maximum", maximum}};
    };
    for (const auto task : {Task::Ssvep, Task::Speech, Task::Reconstruction, Task::Retrieval}) {
        CommandEntry entry;
        entry.group = "Decoding";
        const auto file = analyze_file_property(task == Task::Retrieval ? "Retrieval JSON" : "Aligned JSON", task == Task::Retrieval ? "Local EEG trials with fixed image features or supplied scores, at most 16 MiB." : "Local aligned sensor data, at most 16 MiB.").without({"default"});
        if (task == Task::Reconstruction) {
            entry.id = "analyze.decode.image_reconstruction";
            entry.label = "Reconstruct viewed images";
            entry.description = "Predict low-frequency image coefficients from held-out EEG. Supply training pixels only. Returns every grayscale reconstruction, the training prior and shuffled pairs for evaluation.";
            entry.params = analyze_object_schema(JSONObject{{"file", file}}, {"file"});
            entry.examples = {JSONObject{{"file", "eeg-image-reconstruction.json"}}};
            entry.result = analyze_result_schema("{job, label}; result: width, height, bins, row-major prior luminance and trials with begin, stimulus_sample, image, neural luminance and zero-based shuffled_trial.");
        } else if (task == Task::Retrieval) {
            entry.id = "analyze.decode.image_retrieval";
            entry.label = "Evaluate image retrieval";
            entry.description = "Fit an EEG ridge decoder or rank supplied scores for held-out images. Higher scores win. Exact ties favour the smaller image ID.";
            entry.params = analyze_object_schema(JSONObject{{"file", file}, {"k", integer("Top k", 1, maxImageIds)}}, {"file", "k"});
            entry.examples = {JSONObject{{"file", "image-retrieval.json"}, {"k", 5}}};
            entry.result = analyze_result_schema("{job, label}; result: training_ids, test_ids, candidate_ids, candidate_count, k, one-based ranks, median_rank, top1, topK, chance_top1 and chance_topK as fractions. EEG jobs add participant, split, shared_concepts, target_cosines and averaged metrics.");
        } else if (task == Task::Speech) {
            entry.id = "analyze.decode.speech_envelope";
            entry.label = "Reconstruct speech envelope";
            entry.description = "Offline backward ridge model on separate training and held-out sensor blocks. Compare aligned envelopes, correct measured clock drift with speech-pcm-1 or synthesize paired audio with speech-synthesis-1. Positive lags use future samples.";
            entry.result = analyze_result_schema("{job, label}; result: reconstructed envelope, original [begin, end), lookahead_s, correlations and candidate A, B or null. Optional audio_clock checks alignment and drift. The PCM schema returns corrected attention scores, audio_sources with drift and training means. Optional attention intervals replace the global choice with balanced accuracy, counts and control correlations by duration. Alternatively retrieval ranks candidate utterances by envelope correlation, separating seen and unseen speakers. Optional embeddings compare supplied contrastive or hierarchical vectors against this baseline on the same trials. The synthesis schema returns unclipped neural_audio and prior_audio, audio_sfreq in Hz and [audio_begin, audio_end).");
            entry.params = analyze_object_schema(JSONObject{{"file", file}, {"first_lag", integer("First lag", -16383, 16383)}, {"last_lag", integer("Last lag", -16383, 16383)}, {"warmup", integer("Warmup", 0, 16383)}, {"ridge", JSONObject{{"type", "number"}, {"title", "Ridge penalty"}, {"description", "Positive penalty in squared sensor units."}, {"exclusiveMinimum", 0}}}},
                                                 {"file", "first_lag", "last_lag", "ridge"});
            entry.examples = {JSONObject{{"file", "speech-envelope.json"}, {"first_lag", -1}, {"last_lag", 1}, {"warmup", 2}, {"ridge", 2e-12}}};
        } else {
            entry.id = "analyze.decode.ssvep";
            entry.label = "Score SSVEP frequencies";
            entry.description = "Offline harmonic CCA on one EEG window or labelled trials at multiple durations. A filter_bank adds zero-phase scores and is required for trial comparisons. No presentation.";
            entry.result = analyze_result_schema("{job, label}; result: original [begin, end), rank, raw correlations and frequency_hz or null. Optional filter_bank: bands, scores, frequency_hz or null and causal=false. Trial inputs return calibration and test confusion matrices, accuracy and abstention per duration.");
            auto harmonics = integer("Harmonics", 1, 8);
            harmonics.insert("default", 1);
            const JSONObject bank{{"type", "array"}, {"title", "Bank (Hz)"}, {"description", "Optional increasing low edges and one shared upper cutoff, e.g. 6, 14, 25. Adds offline filter-bank CCA alongside raw CCA."}, {"items", JSONObject{{"type", "number"}, {"exclusiveMinimum", 0}}}, {"maxItems", 9}};
            entry.params = analyze_object_schema(JSONObject{{"file", file}, {"frequencies", JSONObject{{"type", "array"}, {"title", "Frequencies (Hz)"}, {"items", JSONObject{{"type", "number"}, {"exclusiveMinimum", 0}}}, {"minItems", 1}, {"maxItems", 64}}}, {"filter_bank", bank}, {"harmonics", harmonics}, {"threshold", JSONObject{{"type", "number"}, {"title", "Threshold"}, {"description", "Minimum correlation, chosen independently of the test window."}, {"exclusiveMinimum", 0}, {"maximum", 1}}}},
                                                 {"file", "frequencies", "threshold"});
            entry.examples = {JSONObject{{"file", "ssvep.json"}, {"frequencies", JSONArray{12, 16, 8}}, {"harmonics", 1}, {"threshold", 0.8}}};
        }
        entry.effects = EffectConfigure;
        const auto label = entry.label;
        add_job(std::move(entry), [task, label](const JSONObject& params) -> std::expected<viz::JobPlan, CommandError> {
            const auto path = path_from_utf8(params["file"].to_string());
            std::error_code error;
            if (!std::filesystem::is_regular_file(path, error)) {
                if (task == Task::Retrieval) {
                    return std::unexpected(CommandError{"not_found", "Image retrieval file not found.", "Choose local JSON with EEG and image features or image IDs with aligned scores."});
                }
                return std::unexpected(CommandError{"not_found", "Aligned recording not found.", "Choose a local JSON file containing the named sensor rows and sample indices."});
            }
            viz::JobPlan plan;
            plan.label = label;
            plan.work = [task, path, params](const viz::JobContext& job) -> CommandOutcome {
                const auto document = read_analyze_json(path, 16 * 1024 * 1024);
                if (!document) {
                    return std::unexpected(document.error());
                }
                if (job.cancelled()) {
                    return std::unexpected(CommandError{"cancelled", "Cancelled", {}});
                }
                const auto& input = document->object();
                if (task == Task::Retrieval) {
                    return evaluate_retrieval(input, params, job);
                }
                if (task == Task::Reconstruction) {
                    if (input["schema"].to_string() != "mne-analyze/eeg-image-reconstruction-1") {
                        return invalid_data("Choose an mne-analyze/eeg-image-reconstruction-1 manifest with pixels for training IDs only.");
                    }
                    return decode_eeg_images(input, params, job, true);
                }
                const bool speech = task == Task::Speech;
                const bool trials = !speech && input["schema"].to_string() == "mne-analyze/ssvep-trials-1";
                const auto& channels = trials ? input["trials"][0]["channels"].to_array() : input[speech ? "training" : "window"]["channels"].to_array();
                const auto rate = input["sfreq"].to_double();
                if (!(rate > 0 && std::isfinite(rate)) || channels.empty() || channels.size() > 128) {
                    return invalid_data("Expected a positive sampling frequency in Hz and 1–128 channel names.");
                }
                std::set<std::string> names;
                for (const auto& name : channels) {
                    if (name.to_string().empty() || !names.insert(name.to_std_string()).second) {
                        return invalid_data("Every sensor row must have a unique, nonempty channel name.");
                    }
                }
                return speech ? decode_speech(input, params, job) : decode_ssvep(input, params, job);
            };
            return plan;
        });
    }
}
