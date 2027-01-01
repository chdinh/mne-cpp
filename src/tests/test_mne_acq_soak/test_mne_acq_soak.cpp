//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mne_acq_soak.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Short soak runs of mne_acq_bench (--soak): synthetic://, fiff:// and lsl:// at their nominal rate.
 *
 * The G10 integrity checks of the 10-minute CI soak, for a few seconds per source: every committed sample is
 * delivered once and in order, nothing is lost, and the data equal the reference. A gap run drops a known number
 * of samples on purpose; it must be reported exactly, as one discontinuity. The fiff:// rows need the MNE-CPP
 * test data.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/byte_stream.h>
#include <mne/base/process.h>
#include <mne/base/json.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cmath>
#include <utility>
#include <string>
#include <filesystem>
#include <cstdint>
#include <format>
#include <chrono>

namespace
{

constexpr double kSeconds = 3.0; // per plain run
constexpr int kGap = 1000;       // samples dropped on purpose; in whole blocks of 64 (synthetic, fiff): 1,024

struct BenchRun
{
    int exitCode = -1;
    std::string out;
    std::string err;
};

/** @return The exit code and output of mne_acq_bench with @p arguments. */
BenchRun runBench(const mne::StringList& arguments, const std::string& boardLibrary = {})
{
    mne::ProcessOptions options;
    if (!boardLibrary.empty())
        options.environment.emplace_back("MNE_CPP_BRAINFLOW_LIB", boardLibrary);
#if defined(BRAINFLOW_STUB)
    else if (arguments.size() >= 2 && arguments[0] == "--soak" && arguments[1] == "brainflow")
        options.environment.emplace_back("MNE_CPP_BRAINFLOW_LIB", BRAINFLOW_STUB);
#endif
    options.timeout = std::chrono::milliseconds(180000);
    const mne::ProcessResult process = mne::run_process(mne::path_from_utf8(mne::utf8_from_path(mne::executable_dir()) + std::string("/../bin/mne_acq_bench")), arguments, options);
    BenchRun run;
    if (process.timed_out) {
        run.err = std::string("timed out");
        return run;
    }
    run.exitCode = process.started && !process.crashed ? process.exit_code : -1;
    run.out = process.std_out;
    run.err = process.std_err;
    return run;
}

/** @return The sample data's raw file, which fiff:// replays. */
std::string fixture()
{
    return mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif";
}

/** @return The single run of the soak report at @p path. */
mne::JSONObject runOf(const std::string& path)
{
    const auto text = mne::read_text_file(mne::path_from_utf8(path));
    if (!text.has_value()) {
        return {};
    }
    const mne::JSONObject report = mne::JSONDocument::from_json(*text).object();
    const mne::JSONArray runs = report.value(std::string("runs")).to_array();
    return runs.size() == 1 && report.value(std::string("mode")).to_std_string() == std::string("soak") ? runs.first().to_object()
                                                                                                        : mne::JSONObject();
}

std::int64_t count(const mne::JSONObject& run, const char* key)
{
    return run.value(key).to_integer(-1);
}

/** @return @p arguments followed by @p more. */
mne::StringList with(mne::StringList arguments, const mne::StringList& more)
{
    arguments.insert(arguments.end(), more.begin(), more.end());
    return arguments;
}

/** @return The arguments of a soak of @p source, writing the report to @p json. */
mne::StringList soakArguments(const std::string& source, const std::string& json)
{
    mne::StringList arguments{"--soak", source, "--json", json};
    if (source == std::string("fiff")) {
        arguments.insert(arguments.end(), {"--fiff", fixture()});
    }
    return arguments;
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestMneAcqSoak
 */
class TestMneAcqSoak
{
public:
    void deliversEverySample_data();
    void deliversEverySample();
    void reportsAnInjectedGap_data();
    void reportsAnInjectedGap();
    void profilesBackend_data();
    void profilesBackend();
    void rejectsInvalidReplay();
    void rejectsStaleBoardClock();
    void refusesBadArguments();

private:
    mne::TemporaryDirectory m_dir;
};

//=============================================================================================================

void TestMneAcqSoak::deliversEverySample_data()
{
    mne::test::add_column<std::string>("source");
    for (const char* source : {"synthetic", "fiff", "lsl"}) {
        mne::test::new_row(source) << std::string(source);
    }
#if defined(BRAINFLOW_STUB)
    mne::test::new_row("brainflow") << std::string("brainflow");
#endif
}

void TestMneAcqSoak::deliversEverySample()
{
    MNE_FETCH(std::string, source);
    if (source == std::string("fiff") && !std::filesystem::exists(mne::path_from_utf8(fixture()))) {
        MNE_SKIP("MNE-CPP test data not found");
    }
    const std::string json = mne::utf8_from_path(m_dir.file_path(source + "_soak.json"));
    // A few seconds on a shared runner cannot promise the rate; the 10-minute AcqSoak job checks it
    const BenchRun bench =
        runBench(with(soakArguments(source, json), {"--paced-seconds", std::format("{}", kSeconds), "--soak-min-rate", "0"}));
    MNE_VERIFY2(bench.exitCode == 0, (bench.out + bench.err));
    const mne::JSONObject run = runOf(json);
    MNE_COMPARE(run.value(std::string("source")).to_std_string(), source);
    MNE_VERIFY2(run.value(std::string("passed")).to_bool(), bench.out);
    MNE_VERIFY(run.value(std::string("violations")).to_array().empty());
    MNE_COMPARE(run.value(std::string("gap_run")).to_bool(), false);
    for (const char* zero : {"lost", "reported", "unreported", "upstream", "gaps", "index_skipped", "mismatched", "overruns"}) {
        MNE_VERIFY2(count(run, zero) == 0, zero);
    }
    // Everything committed was delivered; no wall-clock rate is asserted
    const std::int64_t samples = count(run, "samples");
    MNE_VERIFY(samples > 0);
    MNE_COMPARE(samples, count(run, "committed"));
    MNE_VERIFY(run.value(std::string("nominal_rate")).to_double() > 0.0);
    MNE_VERIFY(run.value(std::string("seconds")).to_double() > 0.0);
    MNE_VERIFY(count(run, "blocks") > 0 && count(run, "blocks") <= samples);
    MNE_VERIFY(count(run, "channels") > 0);
    if (source == "brainflow") {
        MNE_COMPARE(run.value("nominal_rate").to_double(), 250.0);
        MNE_VERIFY(samples > 256);
        MNE_COMPARE(count(run, "channels"), std::int64_t{12});
        MNE_VERIFY(!run.value("backend_version").to_std_string().empty());
    }
}

//=============================================================================================================

void TestMneAcqSoak::reportsAnInjectedGap_data()
{
    // The gate holds synthetic:// and fiff:// at whole blocks of 64; the outlet holds lsl:// at the exact sample
    mne::test::add_column<std::string>("source");
    mne::test::add_column<int>("dropped");
    mne::test::new_row("synthetic") << std::string("synthetic") << 1024;
    mne::test::new_row("fiff") << std::string("fiff") << 1024;
    mne::test::new_row("lsl") << std::string("lsl") << kGap;
#if defined(BRAINFLOW_STUB)
    mne::test::new_row("brainflow") << std::string("brainflow") << kGap;
#endif
}

void TestMneAcqSoak::reportsAnInjectedGap()
{
    MNE_FETCH(std::string, source);
    MNE_FETCH(int, dropped);
    if (source == std::string("fiff") && !std::filesystem::exists(mne::path_from_utf8(fixture()))) {
        MNE_SKIP("MNE-CPP test data not found");
    }
    const std::string json = mne::utf8_from_path(m_dir.file_path(source + "_gap.json"));
    const BenchRun bench =
        runBench(with(soakArguments(source, json), {"--paced-seconds", "1", "--soak-gap", std::to_string(kGap)}));
    MNE_VERIFY2(bench.exitCode == 0, (bench.out + bench.err));
    const mne::JSONObject run = runOf(json);
    MNE_VERIFY2(run.value(std::string("passed")).to_bool(), bench.out);
    MNE_COMPARE(run.value(std::string("gap_run")).to_bool(), true);
    MNE_COMPARE(count(run, "requested_gap"), std::int64_t(kGap));
    const std::int64_t injected = count(run, "injected");
    MNE_COMPARE(injected, std::int64_t(dropped));
    // Exactly the dropped samples are missing, reported and skipped by the sample index, at one discontinuity
    MNE_COMPARE(count(run, "lost"), injected);
    MNE_COMPARE(count(run, "reported"), injected);
    MNE_COMPARE(count(run, "index_skipped"), injected);
    MNE_COMPARE(count(run, "unreported"), std::int64_t(0));
    MNE_COMPARE(count(run, "upstream"), std::int64_t(0));
    MNE_COMPARE(count(run, "gaps"), std::int64_t(1));
    MNE_COMPARE(count(run, "mismatched"), std::int64_t(0));
    MNE_COMPARE(count(run, "samples") + injected, count(run, "committed"));
}

//=============================================================================================================

void TestMneAcqSoak::profilesBackend_data()
{
    mne::test::add_column<std::string>("source");
    mne::test::add_column<std::int64_t>("channels");
    mne::test::add_column<std::int64_t>("block");
    mne::test::add_column<std::int64_t>("width");
    mne::test::add_column<double>("rate");
    const auto session = [](const char* name, std::int64_t channels, std::int64_t block, std::int64_t width, double rate) {
        mne::test::new_row(name) << std::string(name) << channels << block << width << rate;
    };
    // read_raw_fif reports 376 float32 channels at this fractional rate. Synthetic adds one stimulus row.
    session("synthetic", 65, 10, 4, 1000.0);
    session("fiff", 376, 3, 4, 300.3074951171875);
    session("lsl", 8, 1, 8, 1000.0);
    session("brainamp", 9, 50, 2, 5000.0);
    session("gusbamp", 9, 16, 4, 256.0);
    session("tmsi", 18, 8, 4, 1024.0);
    session("eego", 12, 5, 8, 500.0);
    session("unicorn", 17, 5, 4, 250.0);
    session("natus", 6, 32, 4, 512.0);
    session("neuromag", 7, 10, 4, 500.0);
    session("ftbuffer", 7, 10, 4, 500.0);
    session("babymeg", 13, 50, 4, 500.0);
}

void TestMneAcqSoak::profilesBackend()
{
    MNE_FETCH(std::string, source);
    MNE_FETCH(std::int64_t, channels);
    MNE_FETCH(std::int64_t, block);
    MNE_FETCH(std::int64_t, width);
    MNE_FETCH(double, rate);
    const bool replay = source == "fiff";
    if (replay && !std::filesystem::exists(mne::path_from_utf8(fixture())))
        MNE_SKIP("MNE-CPP test data not found");
    // Keep the 98% floor enabled. LSL delivers socket bursts and needs a longer interval
    // to measure throughput across a full cycle of queueing and catch-up under load.
    const bool loopback = source == "lsl";
    const double duration = loopback ? 12.0 : kSeconds;
    mne::StringList arguments{"--json", "--backend", source, "--machine-id", "test-bench", "--paced-seconds", std::format("{}", duration)};
    if (replay)
        arguments.insert(arguments.end(), {"--fiff", fixture()});
    const BenchRun bench = runBench(arguments);
    MNE_VERIFY2(bench.exitCode == 0, bench.out + bench.err);
    MNE_VERIFY(!bench.out.contains("sample_audvis"));
    const auto report = mne::JSONDocument::from_json(bench.out).object();
    MNE_COMPARE(report.value("mode").to_std_string(), std::string("backend"));
    MNE_COMPARE(report.value("machine_id").to_std_string(), std::string("test-bench"));
    MNE_VERIFY(!report.value("run_id").to_std_string().empty());
    MNE_VERIFY(report.value("passed").to_bool());
    MNE_COMPARE(report.value("min_rate").to_double(), 0.98);
    const auto run = report.value("runs").to_array().first().to_object();
    MNE_COMPARE(run.value("source").to_std_string(), source);
    MNE_COMPARE(count(run, "mismatched"), std::int64_t{0});
    MNE_COMPARE(count(run, "committed"), count(run, "samples"));
    MNE_VERIFY(run.value("seconds").to_double() >= duration);
    MNE_COMPARE(count(run, "channels"), channels);
    MNE_COMPARE(run.value("nominal_rate").to_double(), rate);
    MNE_COMPARE(count(run, "lost"), std::int64_t{0});
    MNE_COMPARE(count(run, "overruns"), std::int64_t{0});
    const auto measured = run.value("backend").to_object();
    if (!loopback && !replay && source != "synthetic") {
        MNE_VERIFY(run.value("uri").to_std_string().contains("simulate=1"));
        MNE_VERIFY(measured.value("process_scope").to_std_string().contains("simulator"));
    }
    const auto blocks = count(measured, "blocks");
    const auto samples = blocks * block;
    const auto bytes = samples * channels * width;
    MNE_VERIFY(blocks > 0);
    MNE_COMPARE(count(measured, "block_samples"), block);
    MNE_COMPARE(count(measured, "warmup_samples"), block);
    MNE_COMPARE(count(measured, "samples"), samples);
    MNE_COMPARE(count(measured, "committed"), block + samples + count(measured, "drained_samples"));
    if (loopback) {
        MNE_COMPARE(count(measured, "pushed"), count(measured, "committed"));
        MNE_VERIFY(count(measured, "producer_commits") > 0);
        MNE_VERIFY(count(measured, "producer_commits") <= count(measured, "committed"));
        MNE_VERIFY(measured.value("process_scope").to_std_string().contains("outlet"));
        MNE_VERIFY(!measured.contains("schedule_to_wake"));
    } else if (source == "eego") {
        const auto commits = count(measured, "producer_commits");
        const auto committed = count(measured, "committed");
        MNE_COMPARE(committed % block, std::int64_t{0});
        MNE_VERIFY(commits * block <= committed && committed <= 4 * commits * block);
        MNE_VERIFY(!measured.contains("push_to_wake"));
    } else {
        MNE_COMPARE(count(measured, "producer_commits") * block, count(measured, "committed"));
        MNE_VERIFY(!measured.contains("push_to_wake"));
    }
    MNE_VERIFY(!measured.contains("timestamp_to_wake"));
    MNE_COMPARE(count(measured, "frame_bytes"), channels * width);
    MNE_COMPARE(count(measured, "processed_bytes"), bytes);
    MNE_COMPARE(count(measured, "lost"), std::int64_t{0});
    MNE_COMPARE(count(measured, "overruns"), std::int64_t{0});
    const auto seconds = measured.value("seconds").to_double();
    MNE_VERIFY(seconds >= duration);
    MNE_VERIFY(std::abs(measured.value("rate").to_double() * seconds - samples) < 1e-8);
    MNE_VERIFY(std::abs(measured.value("bytes_per_second").to_double() * seconds - bytes) < 1e-6);
    const auto cpu = measured.value("cpu_seconds").to_double(-1);
    MNE_VERIFY(cpu >= 0);
    MNE_VERIFY(std::abs(measured.value("cpu_seconds_per_gb").to_double(-1) * bytes / 1e9 - cpu) < 1e-12);
    MNE_VERIFY(!measured.value("allocation_scope").to_std_string().empty());
    MNE_VERIFY(count(measured, "allocations") >= 0);
    MNE_VERIFY(std::abs(measured.value("allocations_per_block").to_double(-1) * blocks - count(measured, "allocations")) < 1e-9);
    const auto start = measured.value("start_to_first_block_us").to_double(-1);
    const auto open = measured.value("open_to_first_block_us").to_double(-1);
    MNE_VERIFY(std::isfinite(open) && open >= start && start > 0);
    const auto wake = measured.value(loopback ? "push_to_wake" : "schedule_to_wake").to_object();
    const auto jitter = wake.value("mean_jitter_us").to_double(-1);
    MNE_VERIFY(std::isfinite(jitter) && jitter >= 0);
    MNE_VERIFY(jitter <= wake.value("max_us").to_double() - wake.value("min_us").to_double());
    MNE_COMPARE(count(wake, "count"), blocks);
    double previous = 0;
    for (const char* key : {"min_us", "p50_us", "p95_us", "p99_us", "p999_us", "max_us"}) {
        const auto us = wake.value(key).to_double(-1);
        MNE_VERIFY2(std::isfinite(us) && us >= previous, key);
        previous = us;
    }
    MNE_VERIFY(previous > 0);
}

//=============================================================================================================

void TestMneAcqSoak::rejectsInvalidReplay()
{
    const auto invalid = m_dir.file_path("private input_raw.fif");
    MNE_VERIFY(mne::write_text_file(invalid, "This recording is invalid").has_value());
    const auto run = runBench({"--json", "--backend", "fiff", "--fiff", mne::utf8_from_path(invalid)});
    MNE_COMPARE(run.exitCode, 1);
    MNE_VERIFY(!run.out.contains("private input") && !run.err.contains("private input"));
    MNE_COMPARE(mne::JSONDocument::from_json(run.err).object().value("code").to_std_string(), std::string("computation"));
    const auto report = mne::JSONDocument::from_json(run.out).object();
    MNE_VERIFY(!report.value("passed").to_bool(true));
    const auto replay = report.value("runs").to_array().first().to_object();
    MNE_VERIFY(!replay.value("violations").to_array().empty());
    MNE_VERIFY(!replay.contains("backend"));
}

//=============================================================================================================

void TestMneAcqSoak::rejectsStaleBoardClock()
{
#if defined(BRAINFLOW_STUB)
    // The test double counts to 255 and wraps at 250 Hz, but its UTC timestamp starts at
    // 1700000000 s. Verify every package, then refuse to publish ages of historical samples.
    const auto run = runBench({"--json", "--backend", "brainflow", "--paced-seconds", "1.25"}, BRAINFLOW_STUB);
    MNE_VERIFY2(run.exitCode == 1, run.out + run.err);
    const auto report = mne::JSONDocument::from_json(run.out).object();
    const auto board = report.value("runs").to_array().first().to_object();
    MNE_COMPARE(board.value("uri").to_std_string(), std::string("brainflow://-1"));
    MNE_VERIFY(count(board, "samples") > 256);
    MNE_COMPARE(count(board, "channels"), std::int64_t{12});
    MNE_COMPARE(count(board, "mismatched"), std::int64_t{0});
    MNE_COMPARE(count(board, "lost"), std::int64_t{0});
    MNE_VERIFY(!report.value("passed").to_bool(true));
    MNE_VERIFY(!board.contains("backend"));
    MNE_VERIFY2(board.value("violations").to_array().first().to_std_string().contains("BrainFlow UTC timestamp"), run.out);
#else
    MNE_SKIP("BrainFlow board test double not built");
#endif
}

//=============================================================================================================

void TestMneAcqSoak::refusesBadArguments()
{
    const std::array<std::pair<mne::StringList, std::string>, 20> cases{{
        {{"--backend", "unicorn://serial"}, "--backend needs synthetic, fiff, brainflow or lsl"},
        {{"--backend", "eego://?simulate=0"}, "--backend needs synthetic, fiff, brainflow or lsl"},
        {{"--soak", "tmsi"}, "unknown source 'tmsi'"},
        {{"--backend", "brainflow://cyton"}, "--backend needs synthetic, fiff, brainflow or lsl"},
        {{"--backend", "nothing"}, "--backend needs synthetic, fiff, brainflow or lsl"},
        {{"--backend", "synthetic", "--soak", "synthetic"}, "--backend excludes"},
        {{"--backend", "fiff"}, "--backend fiff needs --fiff"},
        {{"--backend", "synthetic", "--paced-seconds", "86401"}, "--backend needs --paced-seconds"},
        {{"--backend", "synthetic", "--paced-seconds", "0.001"}, "--backend needs --paced-seconds"},
        {{"--machine-id", "test-bench"}, "--machine-id needs --backend"},
        {{"--soak", "nothing"}, "unknown source 'nothing'"},
        {{"--soak", ","}, "--soak needs at least one source"},
        {{"--soak", "fiff"}, "--soak fiff needs --fiff"},
        {{"--soak", "fiff", "--fiff", mne::utf8_from_path(m_dir.file_path("missing_raw.fif"))}, "--soak fiff needs --fiff"},
        {{"--soak", "synthetic", "--soak-gap", "0"}, "--soak-gap needs a positive integer"},
        {{"--soak", "synthetic", "--rows", "decode_"}, "--soak and --rows exclude each other"},
        {{"--soak", "synthetic", "--soak-min-rate", "1.5"}, "--soak-min-rate needs a fraction from 0 to 1"},
        {{"--soak", "synthetic", "--soak-min-rate", "x"}, "--soak-min-rate needs a fraction from 0 to 1"},
        {{"--soak-gap", "10"}, "--soak-gap, --soak-min-rate and --fiff need --soak"},
        {{"--soak-min-rate", "0"}, "--soak-gap, --soak-min-rate and --fiff need --soak"},
    }};
    for (const auto& [arguments, message] : cases) {
        const BenchRun run = runBench(arguments);
        MNE_VERIFY2(run.exitCode == 1, mne::join(arguments, " "));
        MNE_VERIFY2(run.err.contains(message), (mne::join(arguments, " ") + ": " + run.err));
    }
}

MNE_TEST_MAIN(TestMneAcqSoak, MNE_TEST_DATA(deliversEverySample), MNE_TEST_DATA(reportsAnInjectedGap), MNE_TEST_DATA(profilesBackend), MNE_TEST(rejectsInvalidReplay), MNE_TEST(rejectsStaleBoardClock), MNE_TEST(refusesBadArguments))
