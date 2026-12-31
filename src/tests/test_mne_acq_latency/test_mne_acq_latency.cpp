//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mne_acq_latency.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    A short engine latency run of mne_acq_bench (--latency): replay -> filter -> trigger, output recorded back.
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
#include <utility>
#include <string>
#include <cstdint>
#include <chrono>

namespace
{

struct BenchRun
{
    int exitCode = -1;
    std::string out;
    std::string err;
};

/** @return The exit code and output of mne_acq_bench with @p arguments. */
BenchRun runBench(const mne::StringList& arguments)
{
    mne::ProcessOptions options;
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

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestMneAcqLatency
 *
 * @brief Runs mne_acq_bench --latency and checks its report.
 */
class TestMneAcqLatency
{
public:
    void reportsTheAmplifierToOutputLatency();
    void refusesBadArguments();

private:
    mne::TemporaryDirectory m_dir;
};

//=============================================================================================================

void TestMneAcqLatency::reportsTheAmplifierToOutputLatency()
{
    const std::string json = mne::utf8_from_path(m_dir.file_path("latency.json"));
    const BenchRun run = runBench({"--latency", "synthetic", "--paced-seconds", "2", "--json", json});
    MNE_VERIFY2(run.exitCode == 0, (run.out + run.err));
    const auto text = mne::read_text_file(mne::path_from_utf8(json));
    MNE_VERIFY(text.has_value());
    const mne::JSONObject report = mne::JSONDocument::from_json(*text).object();
    MNE_COMPARE(report.value("mode").to_std_string(), std::string("latency"));
    MNE_VERIFY(report.value("passed").to_bool());
    MNE_VERIFY(report.value("violations").to_array().empty());
    const std::int64_t triggers = report.value("triggers").to_integer();
    MNE_VERIFY(triggers >= 20); // a trial every 50 ms
    // How often a deadline is missed depends on the machine and its load: the test only accounts for every trigger,
    // scripts/quality/check_latency_budget.py gates the misses in AcqSoak
    const std::int64_t matched = report.value("matched").to_integer();
    const std::int64_t missed = report.value("missed").to_integer();
    MNE_VERIFY(matched > 0);
    MNE_COMPARE(matched + missed, triggers);
    MNE_VERIFY2(report.value("spurious").to_integer() <= missed, run.out);
    MNE_COMPARE(report.value("missed_percent").to_double(), 100.0 * static_cast<double>(missed) / static_cast<double>(triggers));

    // The block has to fill and the device's output FIFO holds one block: at least a block plus a sample
    const double blockUs = report.value("block_us").to_double();
    const double sampleUs = 1e6 / report.value("sfreq").to_double();
    const mne::JSONObject endToEnd = report.value("end_to_end").to_object();
    MNE_COMPARE(endToEnd.value("count").to_integer(), matched);
    MNE_VERIFY(endToEnd.value("min_us").to_double() >= blockUs + sampleUs - 1e-6);
    MNE_VERIFY(endToEnd.value("p50_us").to_double() <= endToEnd.value("p99_us").to_double());
    MNE_VERIFY(endToEnd.value("p99_us").to_double() <= endToEnd.value("p999_us").to_double());

    const std::int64_t blocks = report.value("blocks").to_integer();
    MNE_VERIFY(blocks > 0);
    MNE_COMPARE(report.value("graph").to_object().value("count").to_integer(), blocks);
    const mne::JSONObject nodes = report.value("nodes").to_object();
    for (const char* id : {"source", "filter", "trigger"}) {
        const mne::JSONObject node = nodes.value(id).to_object();
        MNE_COMPARE(node.value("count").to_integer(), blocks);
        MNE_COMPARE(node.value("calls").to_integer(), blocks);
        MNE_VERIFY(node.value("budget_us").to_double() > 0.0);
    }
    MNE_VERIFY(run.out.contains("end to end"));
}

//=============================================================================================================

void TestMneAcqLatency::refusesBadArguments()
{
    // Rounding down to zero blocks would request an unbounded run.
    const BenchRun tiny = runBench({"--json", "--latency", "synthetic", "--paced-seconds", "0.00001"});
    MNE_VERIFY(tiny.exitCode == 1 && tiny.out.empty());
    const auto error = mne::JSONDocument::from_json(tiny.err).object();
    MNE_COMPARE(error.value("code").to_std_string(), std::string("usage"));
    MNE_VERIFY(error.value("message").to_std_string().contains("device block"));

    const std::array<std::pair<mne::StringList, std::string>, 3> cases{{
        {{"--latency", "lsl"}, "does not record its output back"},
        {{"--latency", "synthetic", "--rows", "decode_"}, "--latency excludes --rows and --soak"},
        {{"--latency", "synthetic", "--soak", "synthetic"}, "--latency excludes --rows and --soak"},
    }};
    for (const auto& [arguments, message] : cases) {
        const BenchRun run = runBench(arguments);
        MNE_VERIFY2(run.exitCode == 1, mne::join(arguments, " "));
        MNE_VERIFY2(run.err.contains(message), (mne::join(arguments, " ") + ": " + run.err));
    }
}

MNE_TEST_MAIN(TestMneAcqLatency, MNE_TEST(reportsTheAmplifierToOutputLatency), MNE_TEST(refusesBadArguments))
