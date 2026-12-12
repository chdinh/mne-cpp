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

void TestMneAcqSoak::refusesBadArguments()
{
    const std::array<std::pair<mne::StringList, std::string>, 10> cases{{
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

MNE_TEST_MAIN(TestMneAcqSoak, MNE_TEST_DATA(deliversEverySample), MNE_TEST_DATA(reportsAnInjectedGap), MNE_TEST(refusesBadArguments))
