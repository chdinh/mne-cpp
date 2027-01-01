//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mne_acq_bench.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Short runs of mne_acq_bench whose reported counts are checked against the configured rates.
 *
 * A paced run of T seconds at R samples per second writes T * R samples in blocks of R / 1000 samples, rounded
 * down to a power of two, and may not lose one; it cannot finish before its last block is due, which bounds the
 * reported rate from above. Unpaced runs gate the producer on the consumer and fail on any lost or corrupted
 * sample, so each of them reports a positive rate; latency percentiles are ordered.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "../../tools/acquisition/mne_acq_bench/acq_backend_timing.h"
#include "../../tools/acquisition/mne_acq_bench/acq_allocations.h"
#include "../../tools/acquisition/mne_acq_bench/acq_pattern.h"
#include "../../tools/acquisition/mne_acq_bench/acq_cpu.h"
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/byte_stream.h>
#include <mne/base/process.h>
#include <mne/base/json.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <limits>
#include <thread>
#include <chrono>
#include <map>
#include <utility>
#include <format>
#include <string>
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
    options.timeout = std::chrono::milliseconds(50000);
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

/** @return The JSON report at @p path. */
mne::JSONObject readReport(const std::string& path)
{
    const auto text = mne::read_text_file(mne::path_from_utf8(path));
    return text.has_value() ? mne::JSONDocument::from_json(*text).object() : mne::JSONObject();
}

/** @return The rows of @p report by name. */
std::map<std::string, mne::JSONObject> rowsOf(const mne::JSONObject& report)
{
    std::map<std::string, mne::JSONObject> rows;
    const mne::JSONArray metrics = report.value(std::string("metrics")).to_array();
    for (const auto& row : metrics) {
        rows[row.to_object().value(std::string("name")).to_std_string()] = row.to_object();
    }
    return rows;
}

/** A paced row: its rate, and the samples and the block size of 0.5 s at that rate. */
struct PacedRow
{
    const char* name;
    double rate;
    int samples;
    int block;
};

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestMneAcqBench
 */
class TestMneAcqBench
{
public:
    void reportsTheConfiguredRates();
    void measuresTheSelectedRows();
    void sizesPacedRingsByTime();
    void verifiesEveryPayloadByte();
    void measuresProcessCpuTime();
    void reportsStructuredMeasurements();
    void verifiesBackendTiming();
    void countsBackendAllocations();
    void refusesBadArguments();

private:
    mne::TemporaryDirectory m_dir;
};

//=============================================================================================================

void TestMneAcqBench::reportsTheConfiguredRates()
{
    const std::string json = mne::utf8_from_path(m_dir.file_path("paced.json"));
    const BenchRun run = runBench({"--quick", "--repeats", "1", "--paced-seconds", "0.5", "--rows", "paced_float32,record_float32_256", "--json", json});
    MNE_VERIFY2(run.exitCode == 0, (run.out + run.err));
    const mne::JSONObject report = readReport(json);
    MNE_COMPARE(report.value(std::string("tool")).to_std_string(), std::string("mne_acq_bench"));
    MNE_COMPARE(report.value(std::string("version")).to_std_string(), std::string(MNE_CPP_VERSION));
    MNE_COMPARE(report.value(std::string("quick")).to_bool(), true);
    MNE_COMPARE(report.value(std::string("repeats")).to_int(), 1);
    MNE_COMPARE(report.value(std::string("paced_seconds")).to_double(), 0.5);

    // 0.5 s at 1 kHz: 500 samples in blocks of 1; at 20 kHz: 10,000 samples in blocks of 16 (20 rounded down)
    constexpr std::array<PacedRow, 3> kPaced{{{"paced_float32_64_ch_1_khz", 1000.0, 500, 1},
                                              {"paced_float32_1000_ch_20_khz", 20000.0, 10000, 16},
                                              {"record_float32_256_ch_20_khz", 20000.0, 10000, 16}}};
    std::map<std::string, mne::JSONObject> rows = rowsOf(report);
    MNE_COMPARE(rows.size(), kPaced.size()); // the 62.5 MHz row is not selected
    for (const PacedRow& paced : kPaced) {
        const mne::JSONObject row = rows[paced.name];
        MNE_VERIFY2(!row.empty(), paced.name);
        MNE_VERIFY2(run.out.contains(paced.name), run.out);
        MNE_COMPARE(row.value(std::string("unit")).to_std_string(), std::string("kS/s per ch"));
        MNE_COMPARE(row.value(std::string("samples")).to_int(), paced.samples);
        MNE_COMPARE(row.value(std::string("blocks")).to_int(), paced.samples / paced.block);
        MNE_COMPARE(row.value(std::string("lost")).to_int(), 0);
        MNE_COMPARE(row.value(std::string("target")).to_double(), 0.99 * paced.rate / 1e3);
        // The last block is due (samples - block) / rate after the start, so no run is faster than samples per
        // that time; a run far below the rate would have fallen behind its schedule.
        const double rate = row.value(std::string("value")).to_double() * 1e3;
        const double fastest = paced.rate * paced.samples / (paced.samples - paced.block);
        MNE_VERIFY2(rate <= fastest * (1.0 + 1e-9) && rate > 0.5 * paced.rate,
                    std::format("{}: {} S/s, configured {} S/s", paced.name, rate, paced.rate));
    }
}

//=============================================================================================================

void TestMneAcqBench::measuresTheSelectedRows()
{
    // Every suite once, on short data, but the 62.5 MHz paced row, which a debug build cannot keep up with
    const std::string json = mne::utf8_from_path(m_dir.file_path("suite.json"));
    const mne::StringList selection{"op_cost_1", "wake_", "ring_int16_1_ch", "ring_int16_1024_ch_", "dma_", "output_", "sustained_",
                                    "cpu_", "record_producer", "record_disk", "decode_", "encode_"};
    const BenchRun run = runBench({"--quick", "--repeats", "1", "--paced-seconds", "0.2", "--rows", mne::join(selection, ","), "--json", json});
    MNE_VERIFY2(run.exitCode == 0, (run.out + run.err));
    std::map<std::string, mne::JSONObject> rows = rowsOf(readReport(json));

    const mne::StringList positive{"op_cost_1_readers",
                                   "ring_int16_1_ch",
                                   "ring_int16_1024_ch_locked",
                                   "ring_int16_1024_ch_unmirrored",
                                   "ring_int16_1024_ch_hugepages",
                                   "dma_int16_4_ch",
                                   "output_float32_64_ch",
                                   "sustained_float32_1000_ch_2_readers",
                                   "cpu_sustained_float32_1000_ch",
                                   "record_producer_int16_64_ch",
                                   "record_disk_int16_64_ch",
                                   "decode_int16_to_float",
                                   "decode_int24_to_float",
                                   "decode_int32_to_float",
                                   "decode_float32_to_float",
                                   "decode_ComplexInt16_to_cfloat",
                                   "encode_float_to_int16",
                                   "encode_float_to_float32"};
    // Rows only where threads can be pinned (not on macOS)
    const mne::StringList pinned{"wake_spin_pinned_p50", "wake_spin_pinned_p99", "wake_spin_pinned_p999", "sustained_float32_1000_ch_pinned"};
    const mne::StringList wakes{"wake_spin_", "wake_block_", "wake_output_"};
    for (const auto& [name, row] : rows) {
        const bool selected = std::ranges::contains(positive, name) || std::ranges::contains(pinned, name) ||
            std::ranges::any_of(wakes, [&name](const std::string& wake) { return name.starts_with(wake); });
        MNE_VERIFY2(selected, ("not selected: " + name));
        MNE_VERIFY2(run.out.contains(name), run.out);
    }
    for (const std::string& name : positive) {
        // A lost, corrupted or undelivered sample of an unpaced run reports -1
        MNE_VERIFY2(rows.contains(name) && rows[name].value(std::string("value")).to_double() > 0.0, name);
    }
    for (const std::string& wake : wakes) {
        const double p50 = rows[wake + "p50"].value(std::string("value")).to_double(-1.0);
        const double p99 = rows[wake + "p99"].value(std::string("value")).to_double(-1.0);
        const double p999 = rows[wake + "p999"].value(std::string("value")).to_double(-1.0);
        MNE_VERIFY2(0.0 <= p50 && p50 <= p99 && p99 <= p999, wake);
    }
    MNE_COMPARE(rows["wake_spin_p99"].value(std::string("target")).to_double(), 50000.0);

    // 32 MiB of 1,000 float32 channels in blocks of 16 samples (64 KiB / 4,000 bytes, rounded down): 524 blocks
    const mne::JSONObject sustained = rows["sustained_float32_1000_ch_2_readers"];
    MNE_COMPARE(sustained.value(std::string("samples")).to_int(), 524 * 16);
    MNE_COMPARE(sustained.value(std::string("blocks")).to_int(), 524);
    MNE_COMPARE(sustained.value(std::string("lost")).to_int(), 0);
    const auto& cpu = rows.at("cpu_sustained_float32_1000_ch");
    // Eight trials, and more until the CPU clock has advanced far enough to measure their cost
    const int trials = cpu.value("trials").to_int();
    const double bytes = trials * 524.0 * 16 * 1000 * 4;
    MNE_COMPARE(cpu.value("unit").to_std_string(), std::string("s/GB"));
    MNE_VERIFY(trials >= 8);
    MNE_COMPARE(cpu.value("processed_bytes").to_double(), bytes);
    MNE_VERIFY(cpu.value("cpu_seconds").to_double() > 0.0);
    MNE_VERIFY(std::abs(cpu.value("value").to_double() - cpu.value("cpu_seconds").to_double() * 1e9 / bytes) < 1e-12);
    // 32 MiB of 64 int16 channels in blocks of 512 samples: 512 blocks, all in the file; flat out the recorder may
    // lose samples, which it writes as zeros
    const mne::JSONObject recorded = rows["record_producer_int16_64_ch"];
    MNE_COMPARE(recorded.value(std::string("samples")).to_int(), 512 * 512);
    MNE_COMPARE(recorded.value(std::string("blocks")).to_int(), 512);
    MNE_VERIFY(recorded.value(std::string("lost")).to_int() <= 512 * 512);
    MNE_VERIFY(!rows["ring_int16_1_ch"].contains(std::string("samples"))); // the best of several runs has no counts
}

//=============================================================================================================

void TestMneAcqBench::measuresProcessCpuTime()
{
    // A wall clock would charge the test process for its entire sleep.
    const auto wallStart = std::chrono::steady_clock::now();
    const auto before = acqbench::process_cpu_seconds();
    std::this_thread::sleep_for(std::chrono::milliseconds(125));
    const auto after = acqbench::process_cpu_seconds();
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count();
    MNE_VERIFY(before && after && *after >= *before);
    MNE_VERIFY(*after - *before < elapsed / 2);
}

//=============================================================================================================

void TestMneAcqBench::sizesPacedRingsByTime()
{
    MNE_COMPARE(acqbench::ring_samples(32768, 0.0), std::size_t{524288});
    MNE_COMPARE(acqbench::ring_samples(16, 20000.0), std::size_t{65536});
    MNE_COMPARE(acqbench::ring_samples(512, 655360.0), std::size_t{65536});
    MNE_COMPARE(acqbench::ring_samples(512, 655361.0), std::size_t{131072});
    MNE_COMPARE(acqbench::ring_samples(32768, 62.5e6), std::size_t{8388608});
}

//=============================================================================================================

void TestMneAcqBench::verifiesEveryPayloadByte()
{
    // At sample 1003 the final sample of block 250 has byte 251. Each
    // group of four subsequent frames increments the wrapped byte by one.
    std::array<std::byte, 6 * 8> bytes;
    bytes.fill(std::byte{1});
    std::fill_n(bytes.begin(), 8, std::byte{251});
    std::fill_n(bytes.end() - 8, 8, std::byte{2});
    const auto valid = [&] {
        return acqbench::matches_pattern(bytes, 1003, 8, 4);
    };
    MNE_VERIFY(valid());
    MNE_VERIFY(!acqbench::matches_pattern(bytes, 1004, 8, 4));
    for (auto& byte : bytes) {
        byte ^= std::byte{1};
        MNE_VERIFY(!valid());
        byte ^= std::byte{1};
    }
    // Same sum and unchanged frame endpoints, with two bad interior bytes.
    bytes[10] = std::byte{0};
    bytes[11] = std::byte{2};
    MNE_VERIFY(!valid());
}

//=============================================================================================================

void TestMneAcqBench::reportsStructuredMeasurements()
{
    const std::string path = mne::utf8_from_path(m_dir.file_path("paced measurements.json"));
    const std::string rowName = "paced_float32_64_ch_1_khz";
    const auto run = runBench({"--json", "--quick", "--repeats", "1", "--rows", rowName, "--paced-seconds", "0.125", "--report", path});
    MNE_VERIFY2(run.exitCode == 0, run.err);
    const auto report = mne::JSONDocument::from_json(run.out).object();
    MNE_COMPARE(report.value("mode").to_std_string(), std::string("benchmark"));
    MNE_COMPARE(report.value("report").to_std_string(), path);
    MNE_VERIFY(report.value("integrity_passed").to_bool());
    const auto rows = rowsOf(report);
    MNE_COMPARE(rows.size(), std::size_t{1});
    MNE_VERIFY(rows.contains(rowName));
    const auto& row = rows.at(rowName);
    MNE_COMPARE(row.value("samples").to_int(), 125);
    MNE_COMPARE(row.value("committed").to_int(), 125);
    MNE_COMPARE(row.value("overruns").to_int(-1), 0);
    MNE_COMPARE(row.value("capacity_samples").to_int(), 65536);
    MNE_COMPARE(row.value("block_samples").to_int(), 1);
    const auto late = row.value("late_blocks").to_int(-1);
    const auto worst = row.value("max_commit_delay_us").to_double(-1);
    MNE_VERIFY(late >= 0 && late <= 125 && worst >= 0.0);
    MNE_COMPARE(late > 0, worst >= 1000.0);
    MNE_COMPARE(row.value("blocks").to_int(), 125);
    MNE_COMPARE(row.value("lost").to_int(-1), 0);
    const double measured = row.value("value").to_double();
    MNE_VERIFY(measured > 0 && measured <= 125.0 / 124.0 * (1.0 + 1e-9));
    MNE_COMPARE(row.value("met_target").to_bool(), measured >= 0.99);
    MNE_COMPARE(report.value("targets_met").to_bool(), measured >= 0.99);
    MNE_COMPARE(mne::JSONDocument(readReport(path)).to_json(), mne::JSONDocument(report).to_json());

    // Reject the alias before opening the input or truncating the report.
    const auto alias = runBench({"--json", "--soak", "fiff", "--fiff", path, "--report", path});
    MNE_VERIFY(alias.exitCode == 1 && alias.out.empty());
    const auto error = mne::JSONDocument::from_json(alias.err).object();
    MNE_COMPARE(error.value("code").to_std_string(), std::string("usage"));
    MNE_VERIFY(error.value("message").to_std_string().contains("distinct"));
    MNE_COMPARE(mne::JSONDocument(readReport(path)).to_json(), mne::JSONDocument(report).to_json());
}

//=============================================================================================================

void TestMneAcqBench::verifiesBackendTiming()
{
    struct Clock
    {
        std::int64_t physicalNs(std::uint64_t sample) const
        {
            return 5000000000 + static_cast<std::int64_t>(sample - 9007199254740993ULL) * 4000000;
        }
    };
    // Sample 0 at 5 s plus one 3-sample block at 250 Hz gives a 5.012 s deadline.
    MNE_COMPARE(acqbench::schedule_delay_ns(Clock{}, 9007199254740993ULL, 3, 5012123456), std::int64_t{123456});
    MNE_COMPARE(acqbench::schedule_delay_ns(Clock{}, 9007199254740993ULL, 3, 5011999999), std::int64_t{-1});
    // A sub-microsecond delay at modern UTC epochs cannot be resolved by converting the epoch
    // to nanoseconds in double precision before subtracting.
    constexpr auto utc = 1700000000000000000LL;
    const auto age = acqbench::board_delay_ns(1700000000.125, utc, utc + 125000179);
    MNE_VERIFY(age.has_value());
    MNE_COMPARE(*age, std::int64_t{179});
    MNE_VERIFY(!acqbench::board_delay_ns(1699999999.9, utc, utc + 200000000));
    MNE_VERIFY(!acqbench::board_delay_ns(1700000000.25, utc, utc + 200000000));
    MNE_VERIFY(!acqbench::board_delay_ns(std::numeric_limits<double>::quiet_NaN(), utc, utc + 200000000));
    MNE_VERIFY(!acqbench::board_delay_ns(1e20, utc, utc + 200000000));
    std::array<std::int64_t, 1000> ns;
    for (std::size_t i = 0; i < ns.size(); ++i)
        ns[i] = static_cast<std::int64_t>(i + 1) * 1000 + 500;
    // Consecutive changes of 6, 3 and 0 microseconds, before any sorting.
    const std::array<std::int64_t, 4> arrivals{500, 6500, 3500, 3500};
    MNE_COMPARE(acqbench::mean_jitter_us(arrivals).value_or(-1), 3.0);
    MNE_VERIFY(!acqbench::mean_jitter_us(std::span(ns).first(1)));
    MNE_VERIFY(!acqbench::mean_jitter_us({}));
    MNE_COMPARE(acqbench::percentile_us(ns, 500), 500.5);
    MNE_COMPARE(acqbench::percentile_us(ns, 950), 950.5);
    MNE_COMPARE(acqbench::percentile_us(ns, 990), 990.5);
    MNE_COMPARE(acqbench::percentile_us(ns, 999), 999.5);
    MNE_COMPARE(acqbench::percentile_us(std::span(ns).first(7), 500), 4.5);
    MNE_COMPARE(acqbench::percentile_us(std::span(ns).first(7), 999), 7.5);
}

//=============================================================================================================

void TestMneAcqBench::countsBackendAllocations()
{
    acqbench::AllocationScope scope;
    ::operator delete(::operator new(1));
    ::operator delete[](::operator new[](17));
    ::operator delete(::operator new(0, std::align_val_t{64}), std::align_val_t{64});
    ::operator delete[](::operator new[](79, std::align_val_t{64}), std::align_val_t{64});
    const auto observed = scope.stop();
    MNE_COMPARE(observed, std::uint64_t{4});
    acqbench::AllocationScope idle;
    const auto none = idle.stop();
    MNE_COMPARE(none, std::uint64_t{0});
}

//=============================================================================================================

void TestMneAcqBench::refusesBadArguments()
{
    const std::string unwritable = mne::utf8_from_path(m_dir.file_path("no_such_dir/report.json"));
    const std::array<std::pair<mne::StringList, std::string>, 10> cases{{
        {{"--paced-seconds", "nan"}, "--paced-seconds needs a positive number"},
        {{"--paced-seconds", "1e30"}, "clock range"},
        {{"--repeats", "2147483647"}, "too large"},
        {{"--soak", "synthetic", "--soak-min-rate", "nan"}, "--soak-min-rate needs a fraction"},
        {{"--repeats", "0"}, "--repeats needs a positive integer"},
        {{"--repeats", "x"}, "--repeats needs a positive integer"},
        {{"--paced-seconds", "0"}, "--paced-seconds needs a positive number"},
        {{"--rows", ","}, "--rows needs at least one row name prefix"},
        {{"--rows", "no_such_row"}, "--rows 'no_such_row' selects no row"},
        {{"--quick", "--repeats", "1", "--rows", "decode_int16", "--json", unwritable}, "Cannot write " + unwritable},
    }};
    for (const auto& [arguments, message] : cases) {
        const BenchRun run = runBench(arguments);
        MNE_VERIFY2(run.exitCode == 1, mne::join(arguments, " "));
        MNE_VERIFY2(run.err.contains(message), (mne::join(arguments, " ") + ": " + run.err));
    }
}

MNE_TEST_MAIN(TestMneAcqBench, MNE_TEST(reportsTheConfiguredRates), MNE_TEST(measuresTheSelectedRows), MNE_TEST(sizesPacedRingsByTime), MNE_TEST(verifiesEveryPayloadByte), MNE_TEST(measuresProcessCpuTime), MNE_TEST(reportsStructuredMeasurements), MNE_TEST(verifiesBackendTiming), MNE_TEST(countsBackendAllocations), MNE_TEST(refusesBadArguments))
