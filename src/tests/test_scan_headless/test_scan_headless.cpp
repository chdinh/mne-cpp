//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_scan_headless.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Acceptance of T4.5: `mne_scan --headless` runs the auditory setup (replay -> filter -> averaging) on the
 *           sample recording and its averages match the evoked responses of the same recording in
 *           sample_audvis-ave.fif; and the command line's usage errors and exit codes.
 *
 * Tolerance and why. sample_audvis-ave.fif was averaged by mne_process_raw with a zero-phase 40 Hz low-pass, SSP
 * projections applied and without baseline correction; the setup filters causally (a 4th-order Butterworth low-pass at
 * 40 Hz, as the real-time engine must), without projections, and corrects the baseline. So the file's averages are
 * baseline-corrected (-0.2 to 0 s) before the comparison, and the averages are compared per condition on the good
 * gradiometers (the file's SSP projectors act on the magnetometers only) after shifting them by the delay that
 * maximises their correlation, which must be the filter's group delay (4 to 10 samples at 600 Hz, measured 6 to 7).
 * Measured on macOS arm64: correlation 0.988 to 0.996 at that delay, 0.84 to 0.88 without it; the epochs averaged
 * differ by at most 2 per condition (rejection on causally filtered data). Limits: correlation >= 0.98, delay 4 to
 * 10 samples, averaged epochs within 3 of the file's, peak amplitude within 15 %.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "../common/scan_bci_recording.h"
#include "scan_client.h"
#include "scan_session.h"
#include "scan_ubm_replay.h"
#include "scan_ubm_stream.h"
#include "scan_ubm_windows.h"
#include <mne/engine/command_schema.h>
#include <mne/base/byte_stream.h>
#include <mne/base/json.h>
#include <mne/base/process.h>
#include <mne/base/string_utils.h>
#include <mne/core/channel_info.h>
#include <mne/core/covariance.h>
#include <mne/core/evoked_set.h>
#include <mne/core/constants.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/log.h>
#include <mne/engine/control_channel.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <filesystem>
#include <format>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdint>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

constexpr double kMinCorrelation = 0.98;
constexpr int kMinDelay = 4;
constexpr int kMaxDelay = 10;
constexpr int kMaxEpochDifference = 3;
constexpr double kMaxPeakDifference = 0.15;

/** @return The correlation of two matrices of the same shape, as vectors. */
double correlation(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b)
{
    const Eigen::ArrayXd x = Eigen::Map<const Eigen::ArrayXd>(a.data(), a.size()) - a.mean();
    const Eigen::ArrayXd y = Eigen::Map<const Eigen::ArrayXd>(b.data(), b.size()) - b.mean();
    return (x * y).sum() / std::sqrt((x * x).sum() * (y * y).sum());
}

/** @return The MNE-sample-data folder, or an empty path. */
std::filesystem::path sample_data()
{
    std::vector<std::filesystem::path> candidates;
    if (const char* env = std::getenv("MNE_DATA"); env != nullptr && *env != '\0') { // NOLINT(concurrency-mt-unsafe): read-only
        candidates.emplace_back(std::filesystem::path(env) / "MNE-sample-data");
    }
    candidates.emplace_back(path_from_utf8(mne::test::home_path()) / "mne_data" / "MNE-sample-data");
    candidates.emplace_back(mne::executable_dir() / ".." / "resources" / "data" / "MNE-sample-data");
    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate / "MEG" / "sample" / "sample_audvis_raw.fif") &&
            std::filesystem::exists(candidate / "MEG" / "sample" / "sample_audvis-ave.fif")) {
            return candidate;
        }
    }
    return {};
}

/** @return The mne_scan executable next to this test, or in ../bin. */
std::filesystem::path mne_scan()
{
    const std::filesystem::path here = mne::executable_dir();
#if defined(_WIN32)
    return here / "mne_scan.exe";
#else
    return here / ".." / "bin" / "mne_scan";
#endif
}

/** @return The JSON lines of a run, by type. */
std::multimap<std::string, JSONObject> json_lines(const std::string& text)
{
    std::multimap<std::string, JSONObject> lines;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        const JSONDocument document = JSONDocument::from_json(line);
        if (!document.is_object()) {
            return {};
        }
        lines.emplace(document.object()["type"].to_std_string(), document.object());
    }
    return lines;
}

} // namespace

//=============================================================================================================
/**
 * @brief Acceptance of `mne_scan --headless` (T4.5).
 */
class TestScanHeadless
{
public:
    void initTestCase();
    void reportsUsageErrors();
    void replaysAlpha();
    void replaysImagery();
    void replaysP300();
    void replaysFrozenProbe();
    void observesALiveStream();
    void slidingWindowClock();
    void rejectsInvalidReplay();
    void servesItsWindowToGrantedAgents();
    void averagesTheSampleRecordingLikeTheFile();

private:
    mne::TemporaryDirectory m_dir;
};

//=============================================================================================================

void TestScanHeadless::initTestCase()
{
    MNE_VERIFY(m_dir.is_valid());
    static_cast<void>(mne::test::set_environment("MNE_CPP_SETTINGS_DIR", mne::utf8_from_path(m_dir.file_path("settings"))));
    if (!std::filesystem::exists(mne_scan())) {
        MNE_SKIP("mne_scan is not built");
    }
}

//=============================================================================================================

void TestScanHeadless::reportsUsageErrors()
{
    const auto run = [](std::vector<std::string> args) {
        ProcessOptions options;
        options.timeout = 60s;
        return run_process(mne_scan(), args, options);
    };
    MNE_COMPARE(run({"--size", "1x1"}).exit_code, 2);                             // a wrong option of the window
    MNE_COMPARE(run({"--headless"}).exit_code, 2);                                // neither a project nor --control
    MNE_COMPARE(run({"--headless", "--duration", "soon", "x.mna"}).exit_code, 2); // not a number
    MNE_COMPARE(run({"--headless", "--unknown"}).exit_code, 2);
    MNE_COMPARE(run({"--headless", "first.mna", "second.mna"}).exit_code, 2);
    for (const auto* invalid : {"--duration=nan", "--duration=inf", "--duration=0.5s", "--port=65536", "--port=80x"}) {
        const auto rejected = run({"--headless", "--json", invalid, "x.mna"});
        MNE_COMPARE(rejected.exit_code, 2);
        MNE_COMPARE(JSONDocument::from_json(rejected.std_out)["code"].to_std_string(), std::string("usage"));
    }
    // A bad calibration must be diagnosed before attempting to open a project or a device.
    const auto malformed = m_dir.file_path("probe.json");
    MNE_VERIFY(write_text_file(malformed, "{}"));
    const std::vector<std::string> native{"--headless", "--json", "--ubm-stream", "source", "--ubm-calibration", utf8_from_path(malformed),
                                          "--ubm-model", "encoder.onnx", "missing.mna"};
    const auto invalidProbe = run(native);
    MNE_COMPARE(invalidProbe.exit_code, 1);
    MNE_COMPARE(JSONDocument::from_json(invalidProbe.std_out)["code"].to_std_string(), std::string("calibration"));
    for (const auto* invalid : {"--control", "--ubm-stride-samples=1600", "--ubm-stream=second", "--ubm-replay=offline.json", "--record=run.fif"}) {
        auto args = native;
        args.insert(args.begin() + 2, invalid);
        MNE_COMPARE(run(args).exit_code, 2);
    }
    const auto unwritable = run({"--headless", "--json", "--registry-json", utf8_from_path(m_dir.path())});
    MNE_COMPARE(unwritable.exit_code, 1);
    MNE_COMPARE(JSONDocument::from_json(unwritable.std_out)["code"].to_std_string(), std::string("io"));
    MNE_COMPARE(run({"--version"}).exit_code, 0);
    MNE_VERIFY(run({"--help"}).std_out.find("--control") != std::string::npos);
    const ProcessResult missing = run({"--headless", "--json", mne::utf8_from_path(m_dir.file_path("none.mna"))});
    MNE_COMPARE(missing.exit_code, 1);
    const auto lines = json_lines(missing.std_out);
    MNE_VERIFY(lines.contains("error"));
    MNE_COMPARE(lines.find("error")->second["code"].to_std_string(), std::string("setup"));
}

//=============================================================================================================

void TestScanHeadless::replaysAlpha()
{
    ProcessOptions options;
    options.timeout = 30s;
    const auto run = [&](std::vector<std::string> args) {
        args.insert(args.begin(), "--headless");
        return run_process(mne_scan(), args, options);
    };
    const auto example = run({"--alpha-example"});
    MNE_VERIFY2(example.exit_code == 0, example.std_err);
    const auto plan = m_dir.file_path("alpha slots.json");
    const auto file = utf8_from_path(plan);
    MNE_VERIFY(write_text_file(plan, example.std_out));
    const auto played = run({"--alpha-replay", file});
    MNE_VERIFY2(played.exit_code == 0, played.std_err);
    const auto report = JSONDocument::from_json(played.std_out);
    MNE_VERIFY(report["offline"].to_bool());
    MNE_COMPARE(report["frames"][0]["level"].to_double(), 0.25);
    MNE_COMPARE(report["frames"][0]["sample"].to_integer(), 274);
    MNE_COMPARE(report["processing_ns"]["p50"].to_integer(), 1'000'000);
    MNE_COMPARE(report["presentation_to_measurement_ns"]["count"].to_integer(-1), 0);
    MNE_COMPARE(run({"--alpha-example", "--alpha-replay", file}).exit_code, 2);
    MNE_COMPARE(run({"--alpha-example", "--imagery-example"}).exit_code, 2);
    MNE_COMPARE(run({"--alpha-replay", file, "--p300-raw", file}).exit_code, 2);
    MNE_COMPARE(run({"--alpha-replay", file, "--control"}).exit_code, 2);
    MNE_COMPARE(run({"--alpha-replay", file, "--record", file}).exit_code, 2);
    MNE_VERIFY(write_text_file(plan, "{}"));
    const auto malformed = run({"--json", "--alpha-replay", file});
    MNE_COMPARE(malformed.exit_code, 1);
    const auto error = JSONDocument::from_json(malformed.std_out);
    MNE_COMPARE(error["type"].to_string(), "error");
}

//=============================================================================================================

void TestScanHeadless::replaysImagery()
{
    ProcessOptions options;
    options.timeout = 30s;
    const auto run = [&](std::vector<std::string> args) {
        args.insert(args.begin(), "--headless");
        return run_process(mne_scan(), args, options);
    };
    const auto example = run({"--imagery-example"});
    MNE_VERIFY2(example.exit_code == 0, example.std_err);
    const auto saved = m_dir.file_path("motor imagery.json");
    MNE_VERIFY(write_text_file(saved, example.std_out));
    const auto file = utf8_from_path(saved);
    const auto played = run({"--imagery-replay", file});
    MNE_VERIFY2(played.exit_code == 0, played.std_err);
    const auto report = JSONDocument::from_json(played.std_out);
    MNE_VERIFY(report["offline"].to_bool());
    MNE_COMPARE(report["decisions"].to_array().size(), std::size_t{6});
    MNE_COMPARE(report["decisions"][5]["target"].to_string(), "right");
    MNE_VERIFY(report["decisions"][5]["frozen"]["cursor"].to_double() < 0);
    MNE_VERIFY(report["decisions"][5]["adaptive"]["cursor"].to_double() > 0);
    MNE_COMPARE(report["adaptive"]["after_drift"]["balanced_accuracy"].to_double(), 0.75);
    const auto raw = utf8_from_path(m_dir.file_path("C3 C4_raw.fif"));
    const auto inlinePlan = JSONDocument::from_json(example.std_out);
    MNE_VERIFY(mne::test::write_imagery_recording(raw, inlinePlan["trials"].to_array()));
    MNE_VERIFY(write_text_file(saved, R"({"channel":"C3"})"));
    const auto alpha = run({"--alpha-replay", file, "--alpha-raw", raw});
    MNE_VERIFY2(alpha.exit_code == 0, alpha.std_err);
    const auto series = JSONDocument::from_json(alpha.std_out);
    MNE_COMPARE(series["first_sample"].to_integer(), 990);
    MNE_COMPARE(series["updates"][0]["sample"].to_integer(), 990);
    MNE_COMPARE(series["updates"][0]["status"].to_string(), "rejected");
    MNE_VERIFY(series["updates"][0]["level"].is_null());
    MNE_COMPARE(run({"--alpha-raw", raw}).exit_code, 2);
    JSONArray confirmations;
    for (const auto& trial : inlinePlan["trials"].to_array()) {
        confirmations.append(trial["confirmed_sample"]);
    }
    const JSONObject schedule{{"c3", "C3"}, {"c4", "C4"}, {"stim", "STI 014"}, {"left_code", 769}, {"right_code", 770}, {"trial_samples", 150}, {"calibration_trials", 2}, {"drift_trial", 4}, {"adaptation_step", 0.75}, {"confirmed_samples", confirmations}};
    MNE_VERIFY(write_text_file(saved, JSONDocument(schedule).to_json()));
    const auto recorded = run({"--imagery-replay", file, "--imagery-raw", raw});
    MNE_VERIFY2(recorded.exit_code == 0, recorded.std_err);
    const auto fromFile = JSONDocument::from_json(recorded.std_out);
    MNE_COMPARE(fromFile["device"].to_string(), "local");
    MNE_COMPARE(fromFile["first_sample"].to_integer(), 990);
    MNE_VERIFY(fromFile["frozen"] == report["frozen"] && fromFile["adaptive"] == report["adaptive"]);
    MNE_COMPARE(fromFile["decisions"][5]["decision_sample"].to_integer(), 2269);
    MNE_COMPARE(fromFile["decisions"][5]["adaptive"]["cursor"].to_double(), report["decisions"][5]["adaptive"]["cursor"].to_double());
    MNE_COMPARE(run({"--imagery-raw", raw}).exit_code, 2);
    MNE_COMPARE(run({"--imagery-replay", file, "--imagery-raw", raw, "--imagery-raw", raw}).exit_code, 2);
    MNE_COMPARE(run({"--imagery-replay", file, "--p300-raw", file}).exit_code, 2);
    MNE_COMPARE(run({"--imagery-example", "--imagery-replay", file}).exit_code, 2);
    MNE_COMPARE(run({"--imagery-example", "--control"}).exit_code, 2);
    MNE_COMPARE(run({"--imagery-replay", file, "--uri", "synthetic://"}).exit_code, 2);
}

//=============================================================================================================

void TestScanHeadless::replaysP300()
{
    ProcessOptions options;
    options.timeout = 30s;
    const auto run = [&](std::vector<std::string> args) {
        args.insert(args.begin(), "--headless");
        return run_process(mne_scan(), args, options);
    };
    const auto example = run({"--p300-example"});
    MNE_VERIFY2(example.exit_code == 0, example.std_err);
    const auto plan = JSONDocument::from_json(example.std_out);
    MNE_COMPARE(plan["eeg_v"].to_array().size(), std::size_t{1040});
    const auto saved = m_dir.file_path("P300 plan.json");
    const auto file = utf8_from_path(saved);
    MNE_VERIFY(write_text_file(saved, example.std_out));
    const auto played = run({"--p300-replay", file});
    MNE_VERIFY2(played.exit_code == 0, played.std_err);
    const auto scores = JSONDocument::from_json(played.std_out);
    MNE_VERIFY(scores["offline"].to_bool());
    MNE_COMPARE(scores["frozen"]["after_drift"]["balanced_accuracy"].to_double(), 0.5);
    MNE_COMPARE(scores["adaptive"]["after_drift"]["balanced_accuracy"].to_double(), 0.75);

    const auto raw = utf8_from_path(m_dir.file_path("P300 task_raw.fif"));
    MNE_VERIFY(mne::test::write_p300_recording(raw, plan.object(), false, false));
    JSONArray groups;
    for (const auto& selection : plan["selections"].to_array()) {
        JSONArray symbols;
        for (const auto& flash : selection["flashes"].to_array()) {
            symbols.append(flash["symbol"]);
        }
        groups.append(JSONObject{{"symbols", symbols}, {"confirmed_sample", selection["confirmed_sample"]}});
    }
    const JSONObject schedule{{"channel", "Pz"}, {"stim", "STI 014"}, {"calibration_selections", 1}, {"forgetting", 0.01}, {"drift_selection", 2}, {"selections", groups}};
    MNE_VERIFY(write_text_file(saved, JSONDocument(schedule).to_json()));
    const auto recorded = run({"--p300-replay", file, "--p300-raw", raw});
    MNE_VERIFY2(recorded.exit_code == 0, recorded.std_err);
    const auto report = JSONDocument::from_json(recorded.std_out);
    MNE_COMPARE(report["device"].to_string(), "local");
    MNE_COMPARE(report["first_sample"].to_integer(), 1000);
    MNE_VERIFY(report["frozen"] == scores["frozen"] && report["adaptive"] == scores["adaptive"]);
    for (int i = 0; i < 3; ++i) {
        MNE_VERIFY(report["decisions"][i]["flashes"] == scores["decisions"][i]["flashes"]);
    }

    MNE_COMPARE(run({"--p300-raw", raw}).exit_code, 2);
    MNE_COMPARE(run({"--p300-example", "--control"}).exit_code, 2);
    MNE_COMPARE(run({"--p300-replay", file, "--probe", file}).exit_code, 2);
    MNE_COMPARE(run({"--p300-replay", file, "--p300-replay", file}).exit_code, 2);
    const auto destination = m_dir.file_path("must_not_record_raw.fif");
    MNE_COMPARE(run({"--p300-replay", file, "--record", utf8_from_path(destination)}).exit_code, 2);
    MNE_VERIFY(!std::filesystem::exists(destination));
    MNE_VERIFY(write_text_file(saved, "[]"));
    const auto invalid = run({"--json", "--p300-replay", file});
    MNE_COMPARE(invalid.exit_code, 1);
    MNE_COMPARE(JSONDocument::from_json(invalid.std_out)["code"].to_string(), "format");
}

//=============================================================================================================

void TestScanHeadless::replaysFrozenProbe()
{
    ScanSession session(ScanSession::Options{});
    auto& registry = session.registry();
    const auto entry = registry.find("scan.ubm.replay");
    MNE_VERIFY(entry && entry->effects == EffectObserve && !entry->examples.empty());
    auto params = entry->examples.front();
    auto report = params["report"].to_object();
    // Never use the saved predictions as inputs to scoring.
    report["accuracy"] = 1.0;
    report["decisions"] = JSONArray{};
    params["report"] = report;
    const auto result = registry.invoke(entry->id, params);
    MNE_VERIFY2(result, result.error().message);
    MNE_VERIFY(check_json_schema(*result, entry->result).empty());
    MNE_VERIFY((*result)["features"] == report["features"]);
    MNE_VERIFY((*result)["condition_ids"] == report["condition_ids"]);
    MNE_COMPARE((*result)["accuracy"].to_double(), 0.75);
    // Equal-prior classes with means 0, 4, -4, 8 and unit variance: log odds m*x - m*m/2.
    const std::array inputs{2, 3, -3, 5};
    const std::array means{0, 4, -4, 8};
    const std::array actual{41, 7, 13, 5};
    const std::array predicted{41, 7, 13, 7}; // First class wins the tie at x=2.
    MNE_COMPARE((*result)["decisions"].to_array().size(), inputs.size());
    MNE_COMPARE((*result)["predict_ns"].to_array().size(), inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& decision = (*result)["decisions"][i];
        const int sample = 1101 + 83 * static_cast<int>(i);
        MNE_COMPARE(decision["sample"].to_integer(), sample);
        MNE_COMPARE(decision["begin"].to_integer(), sample - 21);
        MNE_COMPARE(decision["end"].to_integer(), sample + 62);
        MNE_COMPARE(decision["onset_s"].to_double(), (sample - 100) / 10.25);
        MNE_COMPARE(decision["actual"].to_int(), actual[i]);
        MNE_COMPARE(decision["predicted"].to_int(), predicted[i]);
        MNE_COMPARE(decision["scores"].to_array().size(), means.size());
        for (std::size_t k = 0; k < means.size(); ++k) {
            MNE_COMPARE(decision["scores"][k].to_double(), means[k] * inputs[i] - means[k] * means[k] / 2);
        }
    }

    // A 64-bit sample number must never round-trip through seconds or a JSON double.
    constexpr std::int64_t anchor = 9007199254740993LL;
    auto later = report;
    later["held_out"] = JSONObject{{"begin", anchor - 21}, {"end", anchor + 62}, {"events", JSONArray{JSONObject{{"sample", anchor}, {"condition_id", 5}}}}};
    later["last_sample"] = anchor + 61;
    later["held_out_embeddings"] = JSONArray{JSONObject{{"begin", anchor - 21}, {"sample", anchor}, {"end", anchor + 62}, {"condition_id", 5}, {"embedding", JSONArray{8}}, {"valid", true}}};
    const auto shifted = registry.invoke(entry->id, JSONObject{{"report", later}, {"probe", params["probe"]}});
    MNE_VERIFY(shifted);
    MNE_COMPARE((*shifted)["decisions"][0]["sample"].to_integer(), anchor);
    MNE_COMPARE((*shifted)["decisions"][0]["predicted"].to_int(), 5);
    MNE_COMPARE((*shifted)["accuracy"].to_double(), 1.0);

    const auto file = m_dir.file_path("probe.json");
    const auto saved = m_dir.file_path("report.json");
    MNE_VERIFY(write_text_file(file, JSONDocument(params["probe"].to_object()).to_json()));
    MNE_VERIFY(write_text_file(saved, JSONDocument(report).to_json()));
    ProcessOptions options;
    options.timeout = 60s;
    const std::vector<std::string> args{"--headless", "--ubm-replay", utf8_from_path(saved), "--probe", utf8_from_path(file)};
    const auto run = run_process(mne_scan(), args, options);
    MNE_VERIFY2(run.exit_code == 0, run.std_err);
    const auto replay = JSONDocument::from_json(run.std_out);
    MNE_VERIFY(replay["decisions"] == (*result)["decisions"]);
    MNE_COMPARE(replay["accuracy"].to_double(), 0.75);
    auto raw = args;
    raw.insert(raw.end(), {"--ubm-raw", "recording.fif"});
    MNE_COMPARE(run_process(mne_scan(), raw, options).exit_code, 2);
    auto model = args;
    model.insert(model.end(), {"--ubm-model", "encoder.onnx"});
    MNE_COMPARE(run_process(mne_scan(), model, options).exit_code, 2);
    raw.insert(raw.end(), {"--ubm-model", "encoder.onnx", "--json"});
    // The supplied embeddings are valid. Never fall back to them when raw replay cannot run.
    const auto refused = run_process(mne_scan(), raw, options);
    MNE_COMPARE(refused.exit_code, 1);
    MNE_COMPARE(JSONDocument::from_json(refused.std_out)["code"].to_std_string(), std::string("invalid_params"));
    auto noRaw = args;
    noRaw.insert(noRaw.end(), {"--ubm-stride-samples", "200"});
    MNE_COMPARE(run_process(mne_scan(), noRaw, options).exit_code, 2);
    for (const auto* stride : {"0", "1600", "20.5", "999999999999"}) {
        auto invalid = raw;
        invalid.insert(invalid.end(), {"--ubm-stride-samples", stride});
        MNE_COMPARE(run_process(mne_scan(), invalid, options).exit_code, 2);
    }
    raw.insert(raw.end(), {"--ubm-stride-samples", "200"});
    MNE_COMPARE(run_process(mne_scan(), raw, options).exit_code, 1);
    raw.push_back("--control");
    MNE_COMPARE(run_process(mne_scan(), raw, options).exit_code, 2);
    auto live = args;
    live.push_back("--control");
    MNE_COMPARE(run_process(mne_scan(), live, options).exit_code, 2);
    MNE_VERIFY(write_text_file(file, "not a probe"));
    MNE_COMPARE(run_process(mne_scan(), args, options).exit_code, 1);
    MNE_VERIFY(write_text_file(file, "{}"));
    MNE_COMPARE(run_process(mne_scan(), args, options).exit_code, 1);
    MNE_VERIFY(std::filesystem::remove(file));
    MNE_COMPARE(run_process(mne_scan(), args, options).exit_code, 1);
    MNE_COMPARE(run_process(mne_scan(), std::vector<std::string>{"--headless", "--ubm-replay", utf8_from_path(saved)}, options).exit_code, 2);
}

//=============================================================================================================

void TestScanHeadless::observesALiveStream()
{
#ifndef MNE_UBM_TEST_DATA
    MNE_SKIP("mne_scan is built without the ONNX backend");
#else
    using Stream = ScanUBMStream;
    constexpr double unit = 0x1p-20;
    constexpr std::int64_t trainingEnd = 137;
    const std::string model = MNE_UBM_TEST_DATA "test_only_eeg_moments.onnx";

    // Silence becomes (0 - 1) / 2 = -0.5 and (0 + 1) / 1 = 1. The encoder returns the mean and the mean square of each
    // channel, which average to 0.25 and 0.625. The score of condition 2 is 4 * 0.25 + 16 * 0.625 - 10 = 1 against 0.
    const std::vector<Stream::Channel> channels{{"EEG 001", unit, 2 * unit, {-0.04f, 0, 0.07f}, trainingEnd},
                                                {"EEG 002", -unit, unit, {0.04f, 0, 0.07f}, trainingEnd}};
    const JSONObject features{{"model_id", "universal-brain-xtiny-eeg"}, {"mne_cpp.device", "eeg"}, {"mne_cpp.weights", "random initialisation, seed 0"}, {"mne_cpp.weights_licence", "none (random initialisation)"}, {"mne_cpp.weights_sha256", ""}, {"mne_cpp.attribution", ""}, {"feature_id", Stream::recipe(channels)}, {"dimensions", 2}};
    const JSONObject probe{{"schema", "mne-cpp.ubm-linear-probe/1"}, {"features", features}, {"condition_ids", JSONArray{7, 2}}, {"training_end", trainingEnd}, {"shrinkage", 0.1}, {"origin", JSONArray{0, 0}}, {"weights", JSONArray{4, 16}}, {"bias", JSONArray{0, -10}}};
    const Stream::Calibration calibration{channels, JSONDocument(probe).to_json()};
    const auto calibrationFile = m_dir.file_path("live-calibration.json");
    MNE_VERIFY(write_text_file(calibrationFile, JSONDocument(calibration.toJson()).to_json()));

    const auto project = [&](const char* name, int blocks) {
        const JSONObject source{{"id", "eeg"}, {"type", "stream_source"}, {"reference", true}, {"attributes", JSONObject{{"uri", "synthetic://?eeg=2&stim=0&sfreq=200&block=61&speed=8&noise=0&alpha=0&interval=0"}}}};
        const JSONObject setup{{"name", "ubm"}, {"sources", JSONArray{source}}, {"graph", JSONObject{{"nodes", JSONArray{}}}}, {"execution", JSONObject{{"block_size", 61}, {"max_blocks", blocks}}}};
        const auto file = m_dir.file_path(name);
        return write_text_file(file, JSONDocument(JSONObject{{"mna_version", "1.0"}, {"name", "ubm"}, {"setups", JSONArray{setup}}}).to_json()) ? utf8_from_path(file) : std::string();
    };
    // One window of eight seconds fits into 40 blocks, none into two
    const std::string whole = project("live.mna", 40);
    const std::string tooShort = project("live-short.mna", 2);
    MNE_VERIFY(!whole.empty() && !tooShort.empty());
    const auto run = [&](const std::string& file, const std::string& encoder, const std::string& frozen, bool json) {
        std::vector<std::string> args{"--headless", file, "--ubm-stream", "eeg", "--ubm-calibration", frozen, "--ubm-model", encoder, "--ubm-stride-samples", "813"};
        if (json) {
            args.emplace_back("--json");
        }
        ProcessOptions options;
        options.timeout = 60s;
        return run_process(mne_scan(), args, options);
    };
    const std::string frozen = utf8_from_path(calibrationFile);

    const auto observed = run(whole, model, frozen, true);
    MNE_VERIFY2(observed.ok(), (observed.std_out + observed.std_err).c_str());
    const auto lines = json_lines(observed.std_out);
    MNE_VERIFY(!lines.contains("error") && lines.contains("result"));
    const auto result = lines.find("result")->second;
    MNE_COMPARE(result["status"]["run"]["samples"].to_integer(), 40 * 61);
    const auto latest = result["ubm_final"]["latest"].to_object();
    MNE_COMPARE(latest["predicted"].to_integer(-1), 2);
    MNE_VERIFY((latest["scores"].to_array() == JSONArray{0.0, 1.0}));
    MNE_COMPARE(latest["begin_sample"].to_integer(-1), trainingEnd);
    MNE_COMPARE(latest["anchor_sample"].to_integer(-1), trainingEnd + 400);
    MNE_COMPARE(latest["end_sample"].to_integer(-1), trainingEnd + 1600);

    // The same for a reader
    const auto text = run(whole, model, frozen, false);
    MNE_VERIFY2(text.ok(), (text.std_out + text.std_err).c_str());
    MNE_VERIFY2((text.std_out + text.std_err).contains("final UBM condition 2 at sample 537 (200 Hz)"), (text.std_out + text.std_err).c_str());

    // A run without a complete window has no result to report, and must not look like a success
    const auto code = [&](const ProcessResult& failed) {
        const auto said = json_lines(failed.std_out);
        const auto error = said.find("error");
        return std::format("{} {}", failed.exit_code, error == said.end() ? "none" : error->second["code"].to_std_string());
    };
    const auto incomplete = run(tooShort, model, frozen, true);
    MNE_COMPARE(code(incomplete), std::string("1 ubm"));
    MNE_VERIFY(json_lines(incomplete.std_out).find("result")->second["ubm_final"]["latest"].is_null());

    // Neither a model that is no encoder nor a file that is missing gets as far as the source
    MNE_COMPARE(code(run(whole, MNE_UBM_TEST_DATA "ubm_wrong_names.onnx", frozen, true)), std::string("1 model"));
    MNE_COMPARE(code(run(whole, utf8_from_path(m_dir.file_path("none.onnx")), frozen, true)), std::string("1 model"));
    MNE_COMPARE(code(run(whole, model, utf8_from_path(m_dir.file_path("none.json")), true)), std::string("1 io_error"));
#endif
}

//=============================================================================================================

void TestScanHeadless::slidingWindowClock()
{
    // At 250.25 Hz, two seconds span 500.5 samples. Round offsets before adding the 64-bit origin.
    constexpr std::int64_t origin = 9007199254740993LL;
    std::vector<ScanUBMWindow> windows;
    MNE_VERIFY(add_ubm_grid(windows, origin, origin + 3003, 250.25, 2400, 400));
    MNE_COMPARE(windows.size(), 3U);
    MNE_COMPARE(windows[0].sample, origin + 500);
    MNE_COMPARE(windows[1].begin, origin + 500);
    MNE_COMPARE(windows[1].sample, origin + 1001);
    MNE_COMPARE(windows[1].end, origin + 2503);
    MNE_COMPARE(windows[2].sample, origin + 1502);
    MNE_COMPARE(windows[2].end, origin + 3003);

    // At 600.614990234375 Hz, a rounded-up final model sample must not extend original support.
    windows.clear();
    MNE_VERIFY(add_ubm_grid(windows, 108000, 114006, 600.614990234375, 2000, 400));
    MNE_COMPARE(windows.back().end, 114006);

    // One off-grid event and one grid collision. The latter must retain the exact raw trigger.
    windows = {{109372, 110574, 114178, 0, 0}, {115325, 116527, 120131, 1, 0}};
    MNE_VERIFY(add_ubm_grid(windows, 108000, 150000, 600.614990234375, 13986, 813));
    MNE_COMPARE(windows.size(), 17U);
    MNE_COMPARE(windows[1].modelBegin, 457);
    MNE_COMPARE(windows[4].modelBegin, 2439);
    MNE_COMPARE(windows[4].sample, 116527);
    MNE_VERIFY(windows[4].event == 1 && !windows[3].event);

    windows.clear();
    MNE_VERIFY(add_ubm_grid(windows, 0, 2622, 200, 2622, 2));
    MNE_COMPARE(windows.size(), 512U);
    windows = {{1, 401, 1601, 0, 0}};
    MNE_VERIFY(!add_ubm_grid(windows, 0, 2622, 200, 2622, 2));
}

//=============================================================================================================

void TestScanHeadless::rejectsInvalidReplay()
{
    ScanSession session(ScanSession::Options{});
    auto& registry = session.registry();
    const auto entry = registry.find("scan.ubm.replay");
    MNE_VERIFY(entry && !entry->examples.empty());
    const auto& params = entry->examples.front();
    const auto& report = params["report"].to_object();
    const auto rejected = [&](const JSONObject& changed) {
        auto input = params;
        input["report"] = changed;
        const auto result = registry.invoke(entry->id, input);
        return !result && result.error().code == "invalid_params" && !result.error().hint.empty();
    };
    for (const auto& [key, value] : JSONObject{{"recording_id", " "}, {"training_end", 1081}, {"last_sample", 1410}, {"sfreq", 10.0}, {"condition_ids", JSONArray{7, 41, 13, 5}}, {"shrinkage", 0.2}, {"held_out_embeddings", JSONArray{}}}) {
        auto changed = report;
        changed[key] = value;
        MNE_VERIFY2(rejected(changed), key);
    }
    auto identity = report["features"].to_object();
    identity["mne_cpp.weights_licence"] = "CC-BY-NC-4.0";
    auto changed = report;
    changed["features"] = identity;
    MNE_VERIFY(rejected(changed));
    changed = report;
    changed["channels"] = JSONArray{JSONObject{{"name", "MEG 002"}, {"median", 0}, {"iqr_scale", 1}}};
    MNE_VERIFY(rejected(changed));
    auto held = report["held_out"].to_object();
    held["begin"] = 1079;
    changed = report;
    changed["held_out"] = held;
    MNE_VERIFY(rejected(changed));
    for (const auto& [key, value] : JSONObject{{"begin", 1162}, {"end", 1245}, {"sample", 1184.0}, {"condition_id", 41}, {"valid", false}, {"embedding", JSONArray{0, 1}}}) {
        auto rows = report["held_out_embeddings"].to_array();
        auto row = rows[1].to_object();
        row[key] = value;
        rows[1] = row;
        changed = report;
        changed["held_out_embeddings"] = rows;
        MNE_VERIFY2(rejected(changed), key);
    }
    auto rows = report["held_out_embeddings"].to_array();
    auto row = rows[3].to_object();
    row["embedding"] = JSONArray{std::numeric_limits<double>::infinity()};
    rows[3] = row;
    changed = report;
    changed["held_out_embeddings"] = rows;
    MNE_VERIFY(rejected(changed));
    auto probe = params["probe"].to_object();
    probe["weights"] = JSONArray{4};
    MNE_VERIFY(!registry.invoke(entry->id, JSONObject{{"probe", probe}, {"report", report}}));

    // Even mutually consistent claims of released weights need a digest and attribution.
    identity["model_id"] = "universal-brain-xtiny-meg";
    identity["mne_cpp.weights"] = "release facebook/universal-brain-xtiny";
    probe = params["probe"].to_object();
    probe["features"] = identity;
    changed = report;
    changed["features"] = identity;
    MNE_VERIFY(!registry.invoke(entry->id, JSONObject{{"probe", probe}, {"report", changed}}));
    identity["mne_cpp.weights"] = "random initialisation, seed 33";
    identity["mne_cpp.weights_licence"] = "none (random initialisation)";
    probe["features"] = identity;
    changed["features"] = identity;
    changed["recording_id"] = utf8_from_path(m_dir.file_path("missing.fif"));
    changed.remove("held_out_embeddings");
    const auto reencode = [&](const JSONObject& input) {
        return scan_replay_raw_ubm(JSONObject{{"probe", probe}, {"report", input}}, changed["recording_id"].to_std_string(), "missing.onnx");
    };
    // With or without supplied embeddings, a valid raw request reaches file checks, not scoring.
    auto noGeometry = changed;
    noGeometry["channels"] = JSONArray{JSONObject{{"name", "MEG 001"}, {"median", 0}, {"iqr_scale", 1}}};
    const auto unbound = reencode(noGeometry);
    MNE_VERIFY(!unbound && unbound.error().code == "invalid_params");
    const auto missing = reencode(changed);
    MNE_VERIFY(!missing && missing.error().code == "io_error");
    changed["held_out_embeddings"] = "ignored";
    const auto ignored = reencode(changed);
    MNE_VERIFY(!ignored && ignored.error().code == "io_error");
    const auto tooDense = scan_replay_raw_ubm(JSONObject{{"probe", probe}, {"report", changed}}, changed["recording_id"].to_std_string(), "missing.onnx", 1);
    MNE_VERIFY(!tooDense && tooDense.error().code == "invalid_params" && tooDense.error().message.contains("512"));
    auto wrong = changed;
    wrong["recording_id"] = "another.fif";
    const auto mismatch = reencode(wrong);
    MNE_VERIFY(!mismatch && mismatch.error().code == "invalid_params");
    wrong = changed;
    held = report["held_out"].to_object();
    held["end"] = 40001081;
    wrong["held_out"] = held;
    wrong["last_sample"] = 40001080;
    const auto oversized = reencode(wrong);
    MNE_VERIFY(!oversized && oversized.error().code == "invalid_params");
    changed = report;
    identity["mne_cpp.weights"] = "random initialisation, seed 34";
    changed["features"] = identity;
    MNE_VERIFY(!registry.invoke(entry->id, JSONObject{{"probe", probe}, {"report", changed}}));
}

//=============================================================================================================

void TestScanHeadless::servesItsWindowToGrantedAgents()
{
    const auto run = [](std::vector<std::string> args) {
        ProcessOptions options;
        options.timeout = 60s;
        return run_process(mne_scan(), args, options);
    };
    // The grant and the window belong to the control channel; --window with --registry-json lists the window's commands
    MNE_COMPARE(run({"--headless", "--grant-agents", "x.mna"}).exit_code, 2);
    MNE_COMPARE(run({"--headless", "--window", "x.mna"}).exit_code, 2);
    const std::filesystem::path registry = m_dir.file_path("registry.json");
    MNE_COMPARE(run({"--headless", "--window", "--registry-json", registry.string()}).exit_code, 0);
    const JSONDocument listed = JSONDocument::from_json(mne::read_text_file(registry).value_or(std::string()));
    MNE_VERIFY(listed.is_object());
    const auto has = [&](std::string_view id) {
        return std::ranges::any_of(listed.object()["commands"].to_array(), [&](const JSONValue& entry) { return entry["id"].to_string() == id; });
    };
    MNE_VERIFY(has("ui.inspect") && has("ui.screenshot") && has("scan.start"));

    // The service a replay starts: agents act with the operator's grant, its window is drawn without being shown
    const std::filesystem::path output = m_dir.file_path("window");
    auto agent = ScanClient::connect_or_start(ScanClient::Options{.name = "replay", .kind = ControlClientKind::Agent, .timeout = 5s}, mne_scan(),
                                              {"--grant-agents", "--window", "--output", output.string()}, 60s);
    MNE_VERIFY2(agent, agent ? "" : agent.error().message.c_str());
    const std::int64_t pid = (*agent)->instance().pid;
    const std::filesystem::path setup = mne::executable_dir() / ".." / "resources" / "mne_scan" / "setups" / "scan_default.mna";
    const CommandOutcome loaded = (*agent)->call("setup.load", JSONObject{{"file", setup.string()}});
    MNE_VERIFY2(loaded, loaded ? "" : loaded.error().message.c_str());
    // The operator's grant covers real devices (D67): without an amplifier the device answers, not the grant
    const CommandOutcome hardware = (*agent)->call("device.open", JSONObject{{"name", "amp"}, {"uri", "brainflow://cyton?serial_port=/no/such/port"}});
    MNE_VERIFY(!hardware);
    MNE_VERIFY2(hardware.error().code != "forbidden" && hardware.error().code != "simulation_only", hardware.error().code.c_str());
    const auto inspected = [&]() {
        const CommandOutcome window = (*agent)->call("ui.inspect");
        return window ? window->to_object() : JSONObject();
    };
    MNE_TRY_VERIFY_WITH_TIMEOUT(inspected()["setup"].to_string() == "default", 30000);
    MNE_COMPARE(inspected()["host"].to_std_string(), std::string("headless"));
    MNE_COMPARE(inspected()["connection"].to_std_string(), std::string("connected"));
    const std::filesystem::path png = m_dir.file_path("window.png");
    const CommandOutcome shot = (*agent)->call("ui.screenshot", JSONObject{{"file", png.string()}, {"width", 640}, {"height", 400}});
    MNE_VERIFY2(shot, shot ? "" : shot.error().message.c_str());
    MNE_COMPARE(shot->to_object()["width"].to_integer(), std::int64_t{640});
    MNE_VERIFY(std::filesystem::file_size(png) > 1000);
    MNE_VERIFY((*agent)->call("scan.quit"));
    MNE_TRY_VERIFY_WITH_TIMEOUT(!process_running(pid), 30000);
}

//=============================================================================================================

void TestScanHeadless::averagesTheSampleRecordingLikeTheFile()
{
    const std::filesystem::path data = sample_data();
    if (data.empty()) {
        MNE_SKIP("MNE-sample-data not found (MNE_DATA, ~/mne_data or resources/data)");
    }
    const std::filesystem::path raw = data / "MEG" / "sample" / "sample_audvis_raw.fif";
    const std::filesystem::path output = m_dir.file_path("output");
    const std::filesystem::path setup =
        mne::executable_dir() / ".." / "resources" / "mne_scan" / "setups" / "mna_scan_auditory.mna";
    const std::string uri = "fiff://" + std::filesystem::absolute(raw).lexically_normal().generic_string() + "?realtime=0";

    // The whole recording replayed as fast as the setup computes, headless
    ProcessOptions options;
    options.timeout = 600s;
    const ProcessResult run =
        run_process(mne_scan(), std::vector<std::string>{"--headless", setup.string(), "--uri", uri, "--output", output.string(), "--json"}, options);
    MNE_VERIFY2(run.ok(), (run.std_out + run.std_err).c_str());
    const auto lines = json_lines(run.std_out);
    MNE_VERIFY(lines.contains("loaded"));
    MNE_VERIFY(!lines.contains("error"));
    const auto result = lines.find("result");
    MNE_VERIFY(result != lines.end());
    const auto files = result->second["files"].to_array().to_string_list();
    MNE_COMPARE(files.size(), std::size_t{2});
    const auto averageFile = std::ranges::find_if(files, [](const std::string& name) { return name.ends_with("_average-ave.fif"); });
    const auto covarianceFile = std::ranges::find_if(files, [](const std::string& name) { return name.ends_with("_covariance-cov.fif"); });
    MNE_VERIFY(averageFile != files.end());
    MNE_VERIFY(covarianceFile != files.end());
    MNE_COMPARE(std::distance(std::filesystem::directory_iterator(output), std::filesystem::directory_iterator()), std::ptrdiff_t{2});
    MNE_VERIFY(result->second["status"]["run"]["samples"].to_integer() > 166000);
    MNE_COMPARE(result->second["status"]["run"]["lost"].to_integer(), std::int64_t{0});

    const auto ours = read_evokeds(path_from_utf8(*averageFile));
    MNE_VERIFY2(ours, ours ? "" : ours.error().what());
    const auto file = read_evokeds(data / "MEG" / "sample" / "sample_audvis-ave.fif");
    MNE_VERIFY(file);
    MNE_COMPARE(ours->evoked.size(), std::size_t{4});
    MNE_COMPARE(ours->info.lowpass, 40.0f);
    const std::map<std::string, std::string> codes{{"Left Auditory", "Auditory left"}, {"Right Auditory", "Auditory right"}, {"Left visual", "Visual left"}, {"Right visual", "Visual right"}};
    for (const Evoked& expected : file->evoked) {
        const auto found = std::ranges::find(ours->evoked, codes.at(expected.comment), &Evoked::comment);
        MNE_VERIFY2(found != ours->evoked.end(), expected.comment.c_str());
        const Evoked& average = *found;
        MNE_VERIFY2(std::abs(average.nave - expected.nave) <= kMaxEpochDifference, std::format("{}: {} epochs, the file {}", expected.comment, average.nave, expected.nave).c_str());
        MNE_COMPARE(static_cast<Eigen::Index>(average.data.extent(1)), static_cast<Eigen::Index>(expected.data.extent(1)));
        MNE_COMPARE(average.first, expected.first);

        // The good gradiometers of both, the file's baseline-corrected; the magnetometers of the file carry its SSP
        // projections (PCA-v1 to v3 act on them only), which the setup does not apply
        std::vector<Eigen::Index> rows;
        std::vector<Eigen::Index> fileRows;
        for (Eigen::Index c = 0; c < static_cast<Eigen::Index>(expected.info.chs.size()); ++c) {
            const ChannelInfo& channel = expected.info.chs[static_cast<std::size_t>(c)];
            if (channel.kind != FIFFV_MEG_CH || channel.unit != FIFF_UNIT_T_M || std::ranges::find(expected.info.bads, channel.ch_name) != expected.info.bads.end()) {
                continue;
            }
            const auto at = std::ranges::find(average.info.ch_names, expected.info.ch_names[static_cast<std::size_t>(c)]);
            MNE_VERIFY(at != average.info.ch_names.end());
            rows.push_back(std::distance(average.info.ch_names.begin(), at));
            fileRows.push_back(c);
        }
        MNE_COMPARE(rows.size(), std::size_t{203}); // MEG 2443 is bad
        const Eigen::Index cols = static_cast<Eigen::Index>(expected.data.extent(1));
        Eigen::MatrixXd a(static_cast<Eigen::Index>(rows.size()), cols);
        Eigen::MatrixXd b(static_cast<Eigen::Index>(rows.size()), cols);
        const Eigen::Index baseline = -expected.first; // samples before the onset
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto r = static_cast<Eigen::Index>(i);
            a.row(r) = Eigen::Map<const Eigen::MatrixXd>(average.data.data_handle(), static_cast<Eigen::Index>(average.data.extent(0)), static_cast<Eigen::Index>(average.data.extent(1))).row(rows[i]);
            b.row(r) = Eigen::Map<const Eigen::MatrixXd>(expected.data.data_handle(), static_cast<Eigen::Index>(expected.data.extent(0)), static_cast<Eigen::Index>(expected.data.extent(1))).row(fileRows[i]).array() - Eigen::Map<const Eigen::MatrixXd>(expected.data.data_handle(), static_cast<Eigen::Index>(expected.data.extent(0)), static_cast<Eigen::Index>(expected.data.extent(1))).row(fileRows[i]).head(baseline).mean();
        }
        double best = -1.0;
        int delay = 0;
        for (int lag = 0; lag <= 2 * kMaxDelay; ++lag) {
            const double r = correlation(a.rightCols(cols - lag), b.leftCols(cols - lag));
            if (r > best) {
                best = r;
                delay = lag;
            }
        }
        const double peak = a.cwiseAbs().maxCoeff();
        const double filePeak = b.cwiseAbs().maxCoeff();
        mne::Log::info("{}: {} epochs (file {}), correlation {:.4f} at a delay of {} samples ({:.4f} without), peak {:.3g} T/m (file {:.3g} T/m)", expected.comment, average.nave, expected.nave, best, delay, correlation(a, b), peak, filePeak);
        MNE_VERIFY2(best >= kMinCorrelation, std::format("{}: correlation {:.4f}", expected.comment, best).c_str());
        MNE_VERIFY2(delay >= kMinDelay && delay <= kMaxDelay, std::format("{}: delay {} samples", expected.comment, delay).c_str());
        MNE_VERIFY2(std::abs(peak - filePeak) <= kMaxPeakDifference * filePeak, std::format("{}: peak {:.3g}, file {:.3g}", expected.comment, peak, filePeak).c_str());
    }

    // The running covariance of the whole recording
    const auto covariance = read_cov(path_from_utf8(*covarianceFile));
    MNE_VERIFY2(covariance, covariance ? "" : covariance.error().what());
    MNE_COMPARE(covariance->dim, 366); // the MEG and EEG channels CovarianceStream selects
    MNE_VERIFY(covariance->nfree > 166000);
}

MNE_TEST_MAIN(TestScanHeadless, MNE_TEST(reportsUsageErrors), MNE_TEST(replaysAlpha), MNE_TEST(replaysImagery), MNE_TEST(replaysP300), MNE_TEST(replaysFrozenProbe), MNE_TEST(observesALiveStream), MNE_TEST(slidingWindowClock), MNE_TEST(rejectsInvalidReplay), MNE_TEST(servesItsWindowToGrantedAgents), MNE_TEST(averagesTheSampleRecordingLikeTheFile))
