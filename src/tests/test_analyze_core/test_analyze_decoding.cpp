//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_analyze_decoding.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Offline Analyze decoding jobs with synthetic EEG and independent held-out controls.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <analyze_commands.h>
#include <analyze_session.h>
#include <mne/base/json.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/core/annotations.h>
#include <mne/core/channel_info.h>
#include <mne/core/constants.h>
#include <mne/core/info.h>
#include <mne/engine/command_registry.h>
#include <mne/io/fiff/fiff_raw_writer.h>
#include <mne/io/raw_writer.h>
#include <mne/math/matrix.h>
#include <mne/viz/app/application.h>
#include <mne/viz/app/application_job.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <numbers>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace
{
using namespace mne;

JSONObject read_fixture(const char* name)
{
    std::ifstream input(std::filesystem::path(DECODING_DIR) / name);
    return JSONDocument::from_json(std::string(std::istreambuf_iterator<char>(input), {})).object();
}

class Decoder
{
public:
    viz::JobStatus speech(const JSONObject& input)
    {
        return run(input, "analyze.decode.speech_envelope", JSONObject{{"first_lag", 1}, {"last_lag", 1}, {"warmup", 1}, {"ridge", 2e-12}});
    }

    viz::JobStatus frequencies(const JSONObject& input)
    {
        return run(input, "analyze.decode.ssvep", JSONObject{{"frequencies", JSONArray{8, 12}}, {"filter_bank", JSONArray{6, 14, 25}}, {"harmonics", 2}, {"threshold", 0.8}});
    }

    viz::JobStatus images(const JSONObject& input)
    {
        return run(input, "analyze.decode.image_retrieval", JSONObject{{"k", 2}});
    }

    viz::JobStatus visual_field(const std::filesystem::path& recording)
    {
        return run(recording, "analyze.decode.visual_field", {});
    }

    std::filesystem::path path(const char* name) const
    {
        return m_dir.path() / name;
    }

private:
    viz::JobStatus run(const JSONObject& input, const std::string& command, JSONObject params)
    {
        const auto file = m_dir.path() / "input.json";
        std::ofstream(file) << JSONDocument(input).to_json();
        return run(file, command, std::move(params));
    }

    viz::JobStatus run(const std::filesystem::path& file, const std::string& command, JSONObject params)
    {
        params.insert("file", utf8_from_path(file));
        const auto started = m_application.run(command, params);
        if (!started) {
            viz::JobStatus rejected;
            rejected.error_message = started.error().message;
            return rejected;
        }
        const auto id = (*started)["job"].to_std_string();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        do {
            m_application.process_posted();
            if (const auto status = m_application.job(id); status && status->state != viz::JobState::Running) {
                return *status;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (std::chrono::steady_clock::now() < deadline);
        viz::JobStatus timeout;
        timeout.error_message = "Timed out waiting for " + command;
        return timeout;
    }

    TemporaryDirectory m_dir{"test_analyze_decoding"};
    AnalyzeSession m_session;
    viz::Application m_application{analyze_application_description(), m_dir.path() / "settings"};
    AnalyzeCommands m_commands{m_application, m_session};
};

/**
 * 48 visual trials at 100 Hz on 48 occipital gradiometers, with a closed-form answer. The codes repeat left, left,
 * right, right. 80 to 180 ms after onset the response is +5 pT/m on the first 24 sensors and -5 pT/m on the others for
 * the left field, reversed for the right, on a constant offset of 20 pT/m that the baseline must remove.
 * Samples 12 and 11 before onset lie in the pre-stimulus window only. Their sign is +, +, -, + over four trials.
 */
struct VisualRecording
{
    static constexpr int trials = 48;
    static constexpr int first_sample = 1000;
    static constexpr int spacing = 60;

    std::vector<ChannelInfo> channels; /**< MEG 1642 to MEG 2543, then STI 014. */
    std::vector<std::string> bads;
    std::vector<Annotation> annotations; /**< Onsets in s of acquisition time. */
    Matrix<double> data{49, spacing*(trials + 1)};

    static int onset(int trial)
    {
        return spacing * (trial + 1);
    }

    static int code(int trial)
    {
        return trial % 4 < 2 ? 3 : 4;
    }

    VisualRecording()
    {
        // MNE-Python read_vectorview_selection(["Left-occipital", "Right-occipital"]), gradiometers
        for (const int site : {164, 171, 172, 173, 174, 191, 192, 193, 194, 203, 204, 211, 212, 213, 214, 231, 232, 233, 234, 243, 251, 252, 253, 254}) {
            for (const int coil : {2, 3}) {
                add(std::format("MEG {}{}", site, coil), FIFFV_MEG_CH, FIFFV_COIL_VV_PLANAR_T1, FIFF_UNIT_T_M);
            }
        }
        add("STI 014", FIFFV_STIM_CH, FIFFV_COIL_NONE, FIFF_UNIT_V);
        for (std::size_t t = 0; t < data.extent(1); ++t) {
            for (std::size_t c = 0; c < 48; ++c) {
                data[c, t] = 20e-12;
            }
        }
        for (int trial = 0; trial < trials; ++trial) {
            const auto at = [&](int lag) {
                return static_cast<std::size_t>(onset(trial) + lag);
            };
            for (int lag = 8; lag <= 18; ++lag) {
                for (std::size_t c = 0; c < 48; ++c) {
                    data[c, at(lag)] += (c < 24) == (code(trial) == 3) ? 5e-12 : -5e-12;
                }
            }
            for (const int lag : {-12, -11}) {
                data[0, at(lag)] += trial % 4 == 2 ? -11e-12 : 11e-12;
            }
            for (int lag = 0; lag < 5; ++lag) {
                data[48, at(lag)] = code(trial);
            }
            if (code(trial) == 4) {
                data[48, at(5)] = 3; // a falling code is no event, as in mne.find_events
            }
        }
    }

    void add(const std::string& name, int kind, int coil, int unit)
    {
        ChannelInfo channel;
        channel.scanNo = static_cast<int>(channels.size()) + 1;
        channel.logNo = channel.scanNo;
        channel.ch_name = name;
        channel.kind = kind;
        channel.chpos.coil_type = coil;
        channel.unit = unit;
        channel.unit_mul = FIFF_UNITM_NONE;
        channel.cal = 1.0f;
        channel.range = 1.0f;
        channels.push_back(channel);
    }

    /** Excludes [begin, end) in samples from the start of the recording. */
    void annotate(const char* description, double begin, double end, std::vector<std::string> names = {})
    {
        annotations.push_back(Annotation{.onset = (first_sample + begin) / 100.0, .duration = (end - begin) / 100.0, .description = description, .ch_names = std::move(names), .comment = {}, .extras = {}});
    }

    Expected<void> write(const std::filesystem::path& path) const
    {
        Info info;
        info.sfreq = 100.0f;
        info.lowpass = 50.0f;
        info.nchan = static_cast<int>(channels.size());
        info.chs = channels;
        for (const auto& channel : channels) {
            info.ch_names.push_back(channel.ch_name);
        }
        info.bads = bads;
        info.meas_date[0] = 1;
        FIFFRawWriter writer;
        RawWriterOptions options;
        options.firstSample = first_sample;
        options.sampleType = RawSampleType::Float64;
        if (auto begun = writer.begin(path, info, options); !begun) {
            return begun;
        }
        const auto rows = static_cast<std::ptrdiff_t>(data.extent(0));
        if (auto added = writer.append(0, RawBlockView(data.data_handle(), info.nchan, static_cast<std::ptrdiff_t>(data.extent(1)), 1, rows)); !added) {
            return added;
        }
        if (auto noted = writer.annotate(annotations); !noted) {
            return noted;
        }
        return writer.finish();
    }
};

class TestAnalyzeDecoding
{
public:
    void eegImages()
    {
        Decoder decoder;
        // Training EEG in microvolts is already standardized. Unit descriptors are e1 and e2.
        // With X'X = 2 and penalty 2 the intercept is (1/2,1/2) and slopes (-1/4,1/4).
        // The large final response must not be used to center or scale the calibration epochs.
        auto input = JSONDocument::from_json(R"({
            "schema":"mne-analyze/eeg-image-retrieval-1","participant":9,"unit":"V",
            "sfreq":100,"channels":["Oz"],"first_lag":8,"split":"concept","ridge":2,
            "images":[{"id":1,"concept":1,"features":[3,0]},{"id":2,"concept":2,"features":[0,2]},
                      {"id":12,"concept":12,"features":[-1,-1]},{"id":10,"concept":10,"features":[1,0]},
                      {"id":11,"concept":11,"features":[0,1]}],
            "trials":[{"begin":80,"image":1,"held_out":false,"data":[[-1e-6]]},
                      {"begin":90,"image":2,"held_out":false,"data":[[1e-6]]},
                      {"begin":100,"image":10,"held_out":true,"data":[[-2e-6]]},
                      {"begin":110,"image":11,"held_out":true,"data":[[2e-6]]},
                      {"begin":120,"image":10,"held_out":true,"data":[[1e-6]]},
                      {"begin":130,"image":10,"held_out":true,"data":[[5e-6]]}]
        })")
                         .object();
        const auto job = decoder.images(input);
        MNE_VERIFY2(job.state == viz::JobState::Done, job.error_message);
        const auto& result = job.result;
        MNE_VERIFY(result["candidate_ids"].to_array() == (JSONArray{12, 10, 11}));
        MNE_VERIFY(result["test_ids"].to_array() == (JSONArray{10, 11, 10, 10}));
        MNE_VERIFY(result["ranks"].to_array() == (JSONArray{1, 1, 2, 3}));
        const auto& cosine = result["target_cosines"];
        MNE_VERIFY(std::abs(cosine[0].to_double() - 1.0) < 1e-12);
        MNE_VERIFY(std::abs(cosine[1].to_double() - 1.0) < 1e-12);
        MNE_VERIFY(std::abs(cosine[2].to_double() - 1.0 / std::sqrt(10.0)) < 1e-12);
        MNE_VERIFY(std::abs(cosine[3].to_double() + 3.0 / std::sqrt(58.0)) < 1e-12);
        MNE_VERIFY(result["median_rank"].to_double() == 1.5 && result["top1"].to_double() == 0.5 && result["topK"].to_double() == 0.75);
        MNE_VERIFY(std::abs(result["chance_topK"].to_double() - 2.0 / 3.0) < 1e-12);
        // Image 10 averages to (1/6,5/6) before cosine normalization.
        MNE_VERIFY(result["averaged"]["repetitions"].to_array() == (JSONArray{3, 1}));
        MNE_VERIFY(result["averaged"]["ranks"].to_array() == (JSONArray{2, 1}));
        MNE_VERIFY(result["averaged"]["topK"].to_double() == 1.0);

        // A training mean of (1/2,1/2) ranks IDs 10 and 11 equally, so the smaller ID wins.
        // Unequal presentation counts alone give this fixed ranking a higher trial top-1 than EEG.
        MNE_VERIFY(result["summary"].to_string().contains("training only 100.0%"));
        const auto& prior = result["training_prior"];
        MNE_VERIFY(std::abs(prior["gallery_cosines"][0].to_double() + 1.0) < 1e-12);
        MNE_VERIFY(std::abs(prior["gallery_cosines"][1].to_double() - 1.0 / std::sqrt(2.0)) < 1e-12);
        MNE_VERIFY(prior["single"]["ranks"].to_array() == (JSONArray{1, 2, 1, 1}));
        MNE_VERIFY(prior["single"]["top1"].to_double() == 0.75);
        MNE_VERIFY(prior["single"]["neural_minus_prior_top1"].to_double() == -0.25);
        MNE_VERIFY(prior["averaged"]["ranks"].to_array() == (JSONArray{1, 2}));
        MNE_VERIFY(prior["averaged"]["top1"].to_double() == 0.5);

        auto altered = input;
        auto changedTrials = input["trials"].to_array();
        auto response = changedTrials[2].to_object();
        response.insert("data", JSONArray{JSONValue(JSONArray{2e-6})});
        changedTrials.replace(2, response);
        altered.insert("trials", changedTrials);
        const auto changed = decoder.images(altered);
        MNE_VERIFY2(changed.state == viz::JobState::Done, changed.error_message);
        MNE_VERIFY(changed.result["ranks"] != result["ranks"]);
        MNE_VERIFY(changed.result["training_prior"]["single"]["ranks"] == prior["single"]["ranks"]);
        MNE_VERIFY(changed.result["training_prior"]["gallery_cosines"] == prior["gallery_cosines"]);

        // Opposite unit training descriptors cancel. Neural queries still have a direction.
        auto opposite = input["images"].to_array();
        auto second = opposite[1].to_object();
        second.insert("features", JSONArray{-1, 0});
        opposite.replace(1, second);
        altered = input;
        altered.insert("images", opposite);
        const auto cancelled = decoder.images(altered);
        MNE_VERIFY2(cancelled.state == viz::JobState::Done, cancelled.error_message);
        MNE_VERIFY(cancelled.result["training_prior"].is_null());
        MNE_VERIFY(cancelled.result["summary"].to_string().contains("training only n/a"));
        MNE_VERIFY(cancelled.result["ranks"].to_array().size() == 4);

        // A shared concept on an unqueried distractor still contaminates a concept-disjoint gallery.
        auto images = input["images"].to_array();
        auto distractor = images[2].to_object();
        distractor.insert("concept", 1);
        images.replace(2, distractor);
        input.insert("images", images);
        const auto leakage = decoder.images(input);
        MNE_VERIFY(leakage.state == viz::JobState::Failed && leakage.error == "invalid_params" && leakage.error_message.contains("shares"));
        input.insert("split", "image");
        const auto allowed = decoder.images(input);
        MNE_VERIFY(allowed.state == viz::JobState::Done && allowed.result["shared_concepts"].to_int() == 1);
        MNE_VERIFY(allowed.result["ranks"] == result["ranks"]);

        for (const auto& change : JSONArray{JSONObject{{"image", 1}}, JSONObject{{"begin", 120}}, JSONObject{{"image", 99}}}) {
            auto trials = input["trials"].to_array();
            auto last = trials[5].to_object();
            for (const auto& item : change.to_object()) {
                last.insert(item.key(), item.value());
            }
            trials.replace(5, last);
            auto invalid = input;
            invalid.insert("trials", trials);
            const auto failed = decoder.images(invalid);
            MNE_VERIFY(failed.state == viz::JobState::Failed && failed.error == "invalid_params");
        }
    }

    void imageScores()
    {
        Decoder decoder;
        auto input = read_fixture("image-retrieval.json");
        const auto job = decoder.images(input);
        MNE_VERIFY2(job.state == viz::JobState::Done, job.error_message);
        // Rows 2–4 tie across all six candidates. Smaller IDs win regardless of gallery order.
        MNE_VERIFY(job.result["ranks"].to_array() == (JSONArray{1, 2, 6, 1, 5, 3, 4, 2}));
        MNE_VERIFY(job.result["median_rank"].to_double() == 2.5 && job.result["topK"].to_double() == 0.5);

        auto candidates = input["candidate_ids"].to_array();
        auto rows = input["scores"].to_array();
        const auto swapEnds = [](JSONArray& values) {
            const auto first = values[0];
            values.replace(0, values[5]);
            values.replace(5, first);
        };
        swapEnds(candidates);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            auto row = rows[i].to_array();
            swapEnds(row);
            rows.replace(i, row);
        }
        input.insert("candidate_ids", candidates);
        input.insert("scores", rows);
        const auto permuted = decoder.images(input);
        MNE_VERIFY(permuted.state == viz::JobState::Done && permuted.result["ranks"] == job.result["ranks"]);
        // Duplicate image 1, training image 7 and a missing target 2 are three distinct errors.
        for (int id : {1, 7, 9}) {
            candidates.replace(0, id);
            input.insert("candidate_ids", candidates);
            const auto failed = decoder.images(input);
            MNE_VERIFY(failed.state == viz::JobState::Failed && failed.error == "invalid_params");
        }
    }

    void utterances()
    {
        Decoder decoder;
        auto input = read_fixture("speech-retrieval.json");
        const auto job = decoder.speech(input);
        MNE_VERIFY2(job.state == viz::JobState::Done, job.error_message);
        // Training has one future lag. X in microvolts is [1,-1,2,-2], so the ridge slope is 10/(10+2).
        // One sample is lost at each edge of the held-out block and each six-sample query.
        const auto& result = job.result;
        MNE_VERIFY(result["begin"].to_integer() == 26001 && result["end"].to_integer() == 26023);
        MNE_VERIFY(std::abs(result["lookahead_s"].to_double() - 0.1) < 1e-12);
        MNE_VERIFY(std::abs(result["envelope"][0].to_double() - 5.0 / 6.0) < 1e-12);
        MNE_VERIFY(std::abs(result["envelope"][2].to_double() + 5.0 / 6.0) < 1e-12);
        // Crop the edges: the candidate vectors are A, B and -A, with A perpendicular to B.
        const auto& scores = result["retrieval"];
        MNE_VERIFY(scores["ranks"].to_array() == (JSONArray{1, 3, 2, 1}));
        MNE_VERIFY(scores["retrieved_utterances"].to_array() == (JSONArray{20, 22, 20, 22}));
        MNE_VERIFY(std::abs(scores["target_correlations"][1].to_double() + 1.0) < 1e-12);
        MNE_VERIFY(std::abs(scores["target_correlations"][2].to_double(2.0)) < 1e-12);
        MNE_VERIFY(scores["within_speaker"]["topK"].to_double() == 0.5 && scores["cross_speaker"]["topK"].to_double() == 1.0);
        // One insertion in four within-speaker phonemes. The unseen speaker's [8,9] becomes [7].
        const auto& errors = result["transcript_errors"];
        MNE_VERIFY(errors["retrieved"]["within_speaker"]["per"].to_double() == 0.25);
        MNE_VERIFY(errors["retrieved"]["cross_speaker"]["word_edits"].to_int() == 2);
        MNE_VERIFY(errors["neural_only"]["cross_speaker"]["wer"].to_double() == 0.25);
        MNE_VERIFY(errors["language_only"]["cross_speaker"]["per"].to_double() == 0.5);

        const auto reject = [&](const JSONObject& invalid) {
            const auto failed = decoder.speech(invalid);
            MNE_VERIFY(failed.state == viz::JobState::Failed && failed.error == "invalid_params");
        };
        for (const auto& change : JSONObject{{"utterance", 10}, {"source_audio", 4}}) {
            auto invalid = input;
            auto split = input["retrieval"].to_object();
            auto gallery = split["gallery"].to_array();
            auto first = gallery[0].to_object();
            first.insert(change.key(), change.value());
            gallery.replace(0, first);
            split.insert("gallery", gallery);
            invalid.insert("retrieval", split);
            reject(invalid);
        }
        for (const auto& change : JSONObject{{"begin", 26005}, {"utterance", 1000}}) {
            auto invalid = input;
            auto split = input["retrieval"].to_object();
            auto queries = split["queries"].to_array();
            auto second = queries[1].to_object();
            second.insert(change.key(), change.value());
            queries.replace(1, second);
            split.insert("queries", queries);
            invalid.insert("retrieval", split);
            reject(invalid);
        }

        // Identical candidates abstain, scoring both references as deletions. A flat candidate
        // invalidates the whole trial set instead of making retrieval easier by shrinking the gallery.
        auto block = input["held_out"].to_object();
        auto candidates = block["candidates"].to_array();
        candidates.replace(1, candidates[0]);
        block.insert("candidates", candidates);
        input.insert("held_out", block);
        const auto tied = decoder.speech(input);
        MNE_VERIFY2(tied.state == viz::JobState::Done, tied.error_message);
        MNE_VERIFY(tied.result["retrieval"]["retrieved_utterances"][0].is_null());
        MNE_VERIFY(tied.result["retrieval"]["ranks"].to_array() == (JSONArray{2, 3, 2, 1}));
        MNE_VERIFY(tied.result["transcript_errors"]["retrieved"]["cross_speaker"]["phoneme_edits"].to_int() == 3);
        candidates.replace(1, JSONArray{0, 0, 0, 0, 0, 0});
        block.insert("candidates", candidates);
        input.insert("held_out", block);
        reject(input);
    }

    void speechEmbeddings()
    {
        Decoder decoder;
        auto input = read_fixture("speech-retrieval.json");
        auto models = read_fixture("speech-embedding-vectors.json");
        const auto vectors = models["contrastive"].to_object();
        auto scaled = vectors;
        auto queries = vectors["queries"].to_array();
        auto first = queries[0].to_object();
        first.insert("vector", JSONArray{3e250, 4e250});
        queries.replace(0, first);
        scaled.insert("queries", queries);
        models.insert("hierarchical", scaled);
        input.insert("embeddings", models);
        const auto job = decoder.speech(input);
        MNE_VERIFY2(job.state == viz::JobState::Done, job.error_message);
        MNE_VERIFY(job.result["retrieval"]["ranks"].to_array() == (JSONArray{1, 3, 2, 1}));
        for (const auto* name : {"contrastive", "hierarchical"}) {
            const auto& scores = job.result["external_embeddings"][name];
            // Candidate axes are x, y and -x. For query (3,4), y wins with cosine .8 and x ranks second.
            // Query (1,1) ties at the maximum. Neither a gallery-order winner nor a top-1 hit is valid.
            MNE_VERIFY(scores["ranks"].to_array() == (JSONArray{2, 2, 1, 3}));
            MNE_VERIFY(scores["retrieved_utterances"].to_array() == (JSONArray{21, nullptr, 21, 20}));
            MNE_VERIFY(std::abs(scores["target_cosines"][0].to_double() - 0.6) < 1e-14);
            MNE_VERIFY(std::abs(scores["target_cosines"][1].to_double() - std::sqrt(0.5)) < 1e-14);
            MNE_VERIFY(scores["within_speaker"]["top1_minus_envelope"].to_double() == -0.5);
            MNE_VERIFY(scores["within_speaker"]["topK_minus_envelope"].to_double() == 0.5);
            MNE_VERIFY(scores["cross_speaker"]["topK"].to_double() == 0.5);
            MNE_VERIFY(scores["transcript_errors"]["within_speaker"]["wer"].to_double() == 1.5);
        }
        const auto reject = [&](const JSONObject& invalid) {
            input.insert("embeddings", JSONObject{{"contrastive", invalid}});
            const auto failed = decoder.speech(input);
            MNE_VERIFY(failed.state == viz::JobState::Failed && failed.error == "invalid_params");
        };
        for (const auto& change : JSONObject{{"begin", 26001}, {"end", 26007}, {"utterance", 20}, {"vector", JSONArray{0, 0}}}) {
            auto invalid = vectors;
            auto rows = vectors["queries"].to_array();
            auto row = rows[0].to_object();
            row.insert(change.key(), change.value());
            rows.replace(0, row);
            invalid.insert("queries", rows);
            reject(invalid);
        }
        for (const auto& change : JSONObject{{"training_listener", 2}, {"test_listener", 1}, {"channels", JSONArray{"Pz"}}, {"sfreq", 20}, {"unit", "T"}}) {
            auto invalid = vectors;
            invalid.insert(change.key(), change.value());
            reject(invalid);
        }
        auto invalid = vectors;
        auto gallery = vectors["gallery"].to_array();
        const auto wrong = gallery[1];
        gallery.replace(0, wrong);
        invalid.insert("gallery", gallery);
        reject(invalid);
    }

    void ssvepPhase()
    {
        // Use fractional cycles, a nonzero latency and original sample IDs beyond double integer precision.
        auto input = read_fixture("ssvep-trials.json");
        input.insert("latency_samples", 7);
        input.insert("durations", JSONArray{31, 61});
        auto trials = input["trials"].to_array();
        for (std::size_t i = 0; i < trials.size(); ++i) {
            auto trial = trials[i].to_object();
            trial.insert("begin", trial["begin"].to_integer() + (std::int64_t{1} << 53));
            if (i == 0 || i == 1 || i == 3) {
                JSONArray signal;
                for (int t = 0; t < 72; ++t) {
                    const double angle = 2 * std::numbers::pi * t / 64;
                    double value = 4e-6;
                    if (i == 0) {
                        value = -2.3e-6 + 1.8e-6 * std::sin(8 * angle + 0.63) + 1.1e-6 * std::sin(16 * angle - 2.8);
                    } else if (i == 1) {
                        value = 1e-6 * std::cos(12 * angle);
                    }
                    signal.append(t < 7 ? 1000.0 : value);
                }
                trial.insert("data", JSONArray{JSONValue(signal)});
            }
            trials.replace(i, trial);
        }
        input.insert("trials", trials);
        Decoder decoder;
        const auto job = decoder.frequencies(input);
        MNE_VERIFY2(job.state == viz::JobState::Done, job.error_message);
        MNE_VERIFY(job.result["phase_reference"]["channel"].to_string() == "Oz");
        MNE_VERIFY(job.result["durations"].to_array().size() == 2);
        for (const auto& duration : job.result["durations"].to_array()) {
            const auto& decisions = duration["decisions"];
            MNE_VERIFY(decisions[0]["begin"].to_integer() == (std::int64_t{1} << 53) + 25807);
            const auto& fit = decisions[0]["target_phase"];
            MNE_VERIFY(std::abs(fit["offset_v"].to_double() + 2.3e-6) < 1e-18);
            MNE_VERIFY(std::abs(fit["amplitudes_v"][0].to_double() - 1.8e-6) < 1e-18);
            MNE_VERIFY(std::abs(fit["amplitudes_v"][1].to_double() - 1.1e-6) < 1e-18);
            MNE_VERIFY(std::abs(fit["phases_rad"][0].to_double() - 0.63) < 1e-12);
            MNE_VERIFY(std::abs(fit["phases_rad"][1].to_double() + 2.8) < 1e-12);
            MNE_VERIFY(fit["residual_rms_v"].to_double() < 1e-18);

            // A pure cosine leads the sine reference by pi/2. Absent harmonics and idle trials have no phase.
            const auto& pure = decisions[1]["target_phase"]["phases_rad"];
            MNE_VERIFY(std::abs(pure[0].to_double() - std::numbers::pi / 2) < 1e-12 && pure[1].is_null());
            MNE_VERIFY(decisions[2]["target_phase"].is_null());
            MNE_VERIFY(decisions[3]["target_phase"]["phases_rad"][0].is_null());
            MNE_VERIFY(decisions[3]["frequency_hz"].is_null() && decisions[3]["fbcca_frequency_hz"].is_null());
        }
    }

    void attentionLagSign()
    {
        // One positive PCM frame per sensor sample, with a known one-sample delay in Cz.
        const auto level = [](int source, int t) {
            return (1 + (31 * source + (2 * source + 1) * t * t + 11 * t) % 251) / 2;
        };
        const auto audio = [&](int source, int start) {
            std::array<std::byte, 64> pcm{};
            for (int t = 0; t < 32; ++t) {
                pcm[static_cast<std::size_t>(2 * t + 1)] = static_cast<std::byte>(level(source, t));
            }
            return JSONObject{{"source_audio", source}, {"sfreq", 1000}, {"pcm16_le", to_base64(pcm)}, {"anchors", JSONArray{JSONArray{start, 0}, JSONArray{start + 32, 32}}}};
        };
        JSONArray training{0.0}, heldOut{0.0};
        for (int t = 0; t < 31; ++t) {
            training.append(1e-6 * level(1, t));
            heldOut.append(1e-6 * level(t < 16 ? 2 : 3, t));
        }
        const JSONArray intervals{JSONObject{{"begin", 200}, {"end", 216}, {"attended", "A"}}, JSONObject{{"begin", 216}, {"end", 232}, {"attended", "B"}}};
        const JSONObject train{{"begin", 100}, {"channels", JSONArray{"Cz"}}, {"data", JSONArray{JSONValue(training)}}, {"audio", audio(1, 100)}};
        const JSONObject held{{"begin", 200}, {"channels", JSONArray{"Cz"}}, {"data", JSONArray{JSONValue(heldOut)}}, {"candidates", JSONArray{audio(2, 200), audio(3, 200)}}};
        JSONObject input{{"schema", "mne-analyze/speech-pcm-1"}, {"listener", 17}, {"sfreq", 1000}, {"unit", "V"}, {"max_drift_ppm", 0}, {"training", train}, {"held_out", held}, {"attention", JSONObject{{"intervals", intervals}, {"window_samples", JSONArray{5, 8, 16}}}}};
        Decoder decoder;
        const auto job = decoder.speech(input);
        MNE_VERIFY2(job.state == viz::JobState::Done, job.error_message);
        // Keep the original result, including a duration too short for a matched reversal.
        MNE_VERIFY(job.result["begin"].to_int() == 201 && job.result["end"].to_int() == 231);
        MNE_VERIFY(job.result["attention"][0]["scored_samples"].to_int() == 3);
        const auto& control = job.result["lag_sign_control"];
        MNE_VERIFY(control["status"].to_string() == "evaluated");
        MNE_VERIFY(control["excluded_window_samples"].to_array() == JSONArray{5});
        for (const auto* name : {"requested", "reversed"}) {
            const auto& fit = control[name];
            MNE_VERIFY(fit["training_target_begin"].to_int() == 102 && fit["training_target_end"].to_int() == 131);
            MNE_VERIFY(fit["begin"].to_int() == 202 && fit["end"].to_int() == 231);
            MNE_VERIFY(fit["attention"][0]["scored_samples"].to_int() == 5 && fit["attention"][1]["scored_samples"].to_int() == 13);
        }
        // NumPy lstsq and corrcoef on the same target indices. The sensor means use [103,132) and [101,130).
        const auto& forward = control["requested"];
        const auto& reverse = control["reversed"];
        MNE_VERIFY(std::abs(forward["training_sensor_means"][0].to_double() - 5.617241379310345e-5) < 1e-18);
        MNE_VERIFY(std::abs(reverse["training_sensor_means"][0].to_double() - 5.472413793103448e-5) < 1e-18);
        MNE_VERIFY(std::abs(forward["attention"][0]["attended_r"].to_double() - 1.0) < 1e-12);
        MNE_VERIFY(std::abs(reverse["attention"][0]["attended_r"].to_double() + 0.41295030592529813) < 1e-12);
        MNE_VERIFY(forward["attention"][0]["balanced_accuracy"].to_double() == 1.0);
        MNE_VERIFY(reverse["attention"][0]["balanced_accuracy"].to_double() == 0.25);

        input.insert("attention", JSONObject{{"intervals", intervals}, {"window_samples", JSONArray{5}}});
        const auto shortJob = decoder.speech(input);
        MNE_VERIFY2(shortJob.state == viz::JobState::Done, shortJob.error_message);
        MNE_VERIFY(shortJob.result["lag_sign_control"]["status"].to_string() == "insufficient_support");
    }

    void visualField()
    {
        VisualRecording recording;
        // Neither touches a trial: one lies between two of them, the other is on a sensor that is not used
        recording.annotate("BAD_between", VisualRecording::onset(3) + 19, VisualRecording::onset(4) - 30);
        recording.add("MEG 0111", FIFFV_MEG_CH, FIFFV_COIL_VV_MAG_T1, FIFF_UNIT_T);
        Matrix<double> wider(50, recording.data.extent(1));
        for (std::size_t t = 0; t < wider.extent(1); ++t) {
            for (std::size_t c = 0; c < 49; ++c) {
                wider[c, t] = recording.data[c, t];
            }
        }
        recording.data = std::move(wider);
        recording.annotate("BAD_sensor", VisualRecording::onset(7), VisualRecording::onset(7) + 10, {"MEG 0111"});

        Decoder decoder;
        const auto file = decoder.path("visual_raw.fif");
        MNE_VERIFY(recording.write(file).has_value());
        const auto job = decoder.visual_field(file);
        MNE_VERIFY2(job.state == viz::JobState::Done, job.error_message);
        const auto& result = job.result;

        // Original sample clock and codes
        MNE_COMPARE(result["sfreq"].to_double(), 100.0);
        MNE_COMPARE(result["first_sample"].to_int(), VisualRecording::first_sample);
        MNE_COMPARE(result["samples"].to_int(), 60 * 49);
        MNE_COMPARE(result["event_samples"].to_array().size(), std::size_t{VisualRecording::trials});
        for (int trial = 0; trial < VisualRecording::trials; ++trial) {
            const auto i = static_cast<std::size_t>(trial);
            MNE_COMPARE(result["event_samples"][i].to_int(), VisualRecording::first_sample + VisualRecording::onset(trial));
            MNE_COMPARE(result["event_codes"][i].to_int(), VisualRecording::code(trial));
        }
        // 100 ms baseline, 80 to 180 ms response, 200 ms earlier for the control, at 10 ms per sample
        MNE_COMPARE(result["baseline_samples"].to_int(), 10);
        MNE_COMPARE(result["first_lag"].to_int(), 8);
        MNE_COMPARE(result["last_lag"].to_int(), 18);
        MNE_COMPARE(result["control_shift"].to_int(), 20);
        MNE_COMPARE(result["channels"].to_array().size(), std::size_t{48});
        MNE_COMPARE(result["channels"][0].to_string(), std::string("MEG 1642"));
        MNE_COMPARE(result["channels"][47].to_string(), std::string("MEG 2543"));

        // The offset is removed and the response of the first held-out trial, a left one, stays: +-5 pT/m
        MNE_COMPARE(result["training_trials"].to_int(), 32);
        MNE_COMPARE(result["test_trials"].to_int(), 16);
        for (std::size_t c = 0; c < 48; ++c) {
            MNE_VERIFY(std::abs(result["first_test_pattern"][c].to_double() - (c < 24 ? 5e-12 : -5e-12)) < 1e-24);
        }
        // Counts LL, LR, RL, RR of actual and predicted field
        MNE_VERIFY(result["response"]["confusion"].to_array() == (JSONArray{8, 0, 0, 8}));
        MNE_COMPARE(result["response"]["balanced_accuracy"].to_double(), 1.0);
        // The pre-stimulus centroids lie at +2 and 0 pT/m. Only the third of four trials, at -2, is then called right.
        MNE_VERIFY(result["pre_stimulus"]["confusion"].to_array() == (JSONArray{8, 0, 4, 4}));
        MNE_COMPARE(result["pre_stimulus"]["balanced_accuracy"].to_double(), 0.75);
        // "The opposite of the last one" is right after each repetition and wrong before it
        MNE_VERIFY(result["opposite_previous"]["confusion"].to_array() == (JSONArray{4, 4, 4, 4}));
        MNE_COMPARE(result["opposite_previous"]["balanced_accuracy"].to_double(), 0.5);
        MNE_VERIFY(result["training_transitions"].to_array() == (JSONArray{8, 8, 7, 8}));
        MNE_VERIFY(result["test_transitions"].to_array() == (JSONArray{4, 4, 4, 4}));
        MNE_COMPARE(result["reweighted_response"]["transition_balanced_accuracy"].to_double(), 1.0);
        MNE_COMPARE(result["reweighted_pre_stimulus"]["balanced_accuracy"].to_double(), 0.75);

        // Every block of four trials holds the same mixture, so leaving one out changes no score. 16 trials are two
        // blocks of eight, too few for an estimate.
        const auto estimates = result["uncertainty"]["estimates"].to_array();
        MNE_COMPARE(estimates.size(), std::size_t{1});
        MNE_COMPARE(estimates[0]["block_trials"].to_int(), 4);
        MNE_COMPARE(estimates[0]["blocks"].to_int(), 4);
        MNE_COMPARE(estimates[0]["response_minus_opposite_previous"]["estimate"].to_double(), 0.5);
        MNE_COMPARE(estimates[0]["response_minus_pre_stimulus"]["estimate"].to_double(), 0.25);
        MNE_COMPARE(estimates[0]["response_minus_opposite_previous"]["standard_error"].to_double(), 0.0);
        MNE_VERIFY(result["summary"].to_string().contains("MEG 100.0%"));
    }

    void visualFieldRefusals()
    {
        Decoder decoder;
        const auto file = decoder.path("refused_raw.fif");
        const auto refuses = [&](const VisualRecording& recording, std::string_view reason) {
            std::filesystem::remove(file);
            MNE_VERIFY(recording.write(file).has_value());
            const auto job = decoder.visual_field(file);
            MNE_VERIFY2(job.state == viz::JobState::Failed && job.error == "invalid_params" && job.error_message.contains(reason),
                        std::format("expected '{}', got '{}'", reason, job.error_message));
        };
        const VisualRecording valid;

        auto bad = valid;
        bad.bads = {"MEG 1713"};
        refuses(bad, "gradiometer MEG 1713");
        auto renamed = valid;
        renamed.channels[47].ch_name = "MEG 2542x";
        refuses(renamed, "gradiometer MEG 2543");
        auto magnetometer = valid;
        magnetometer.channels[0].unit = FIFF_UNIT_T;
        refuses(magnetometer, "expected T/m");

        auto noTrigger = valid;
        noTrigger.channels[48].ch_name = "STI 101";
        refuses(noTrigger, "usable STI 014");
        auto badTrigger = valid;
        badTrigger.bads = {"STI 014"};
        refuses(badTrigger, "usable STI 014");
        auto eegTrigger = valid;
        eegTrigger.channels[48].kind = FIFFV_EEG_CH;
        refuses(eegTrigger, "must be a stimulus channel");
        auto fraction = valid;
        fraction.data[48, 20] = 3.5;
        refuses(fraction, "integer trigger codes");

        // One sample inside the window from 300 ms before to 180 ms after onset is enough
        auto edge = valid;
        edge.annotate("edge boundary", VisualRecording::onset(5) + 18, VisualRecording::onset(5) + 18);
        refuses(edge, "recording offset 360 samples");
        auto sensor = valid;
        sensor.annotate("BAD_sensor", VisualRecording::onset(0) - 31, VisualRecording::onset(0) - 29, {"MEG 2543"});
        refuses(sensor, "recording offset 60 samples");

        auto oneSided = valid;
        for (std::size_t t = 0; t < oneSided.data.extent(1); ++t) {
            oneSided.data[48, t] = std::min(oneSided.data[48, t], 3.0);
        }
        refuses(oneSided, "Both visual classes");
        auto flat = valid;
        for (std::size_t t = 0; t < flat.data.extent(1); ++t) {
            for (std::size_t c = 0; c < 48; ++c) {
                flat.data[c, t] = 0.0;
            }
        }
        refuses(flat, "tied visual decision");

        const auto missing = decoder.visual_field(decoder.path("missing_raw.fif"));
        MNE_VERIFY(missing.state != viz::JobState::Done && !missing.error_message.empty());
    }

    void attentionClock()
    {
        Decoder decoder;
        auto input = read_fixture("speech-attention.json");
        const auto job = decoder.speech(input);
        MNE_VERIFY2(job.state == viz::JobState::Done, job.error_message);
        // The clock gains 290 microseconds over 2.9 seconds. Its largest discrepancy is 3 ms
        // at the middle anchor, not at either endpoint. At 10 Hz that is 0.03 samples.
        const auto& clock = job.result["audio_clock"]["held_out"];
        MNE_VERIFY(std::abs(clock["drift_ppm"].to_double() - 100.0) < 1e-8);
        MNE_VERIFY(std::abs(clock["max_error_samples"].to_double() - 0.03) < 1e-12);
        const auto& shortWindows = job.result["attention"][0];
        MNE_VERIFY(shortWindows["scored_samples"].to_int() == 3);
        MNE_VERIFY(shortWindows["windows"].to_array() == (JSONArray{4, 2}));
        MNE_VERIFY(shortWindows["abstained"].to_array() == (JSONArray{1, 0}));
        MNE_VERIFY(shortWindows["paired_windows"].to_int() == 5);
        // NumPy corrcoef per window, averaged over the same five finite triples.
        // Shift the target by one complete window with wraparound for the shuffled control.
        MNE_VERIFY(std::abs(shortWindows["attended_r"].to_double() - 0.9907641932953064) < 1e-12);
        MNE_VERIFY(std::abs(shortWindows["ignored_r"].to_double() - 0.6058299278033783) < 1e-12);
        MNE_VERIFY(std::abs(shortWindows["shuffled_r"].to_double() - 0.5712015976946492) < 1e-12);
        // Average the two per-speaker recalls, keeping the flat interval in the denominator.
        MNE_VERIFY(shortWindows["balanced_accuracy"].to_double() == 0.75);
        MNE_VERIFY(job.result["attention"][1]["scored_samples"].to_int() == 8);
        for (double seconds : {1.56, -0.002}) {
            auto anchors = input["audio_clock"].to_object();
            auto held = anchors["held_out"].to_array();
            held.replace(1, JSONArray{26015, seconds});
            anchors.insert("held_out", held);
            auto invalid = input;
            invalid.insert("audio_clock", anchors);
            const auto refused = decoder.speech(invalid);
            MNE_VERIFY(refused.state == viz::JobState::Failed && refused.error == "invalid_params");
        }
    }
};
} // namespace

MNE_TEST_MAIN(TestAnalyzeDecoding, MNE_TEST(eegImages), MNE_TEST(imageScores), MNE_TEST(utterances), MNE_TEST(speechEmbeddings), MNE_TEST(ssvepPhase), MNE_TEST(attentionLagSign), MNE_TEST(attentionClock), MNE_TEST(visualField), MNE_TEST(visualFieldRefusals))
