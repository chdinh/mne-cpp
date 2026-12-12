//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_base_timing.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests CycleClock and DurationHistogram.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/cycle_clock.h>
#include <mne/base/duration_histogram.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <random>
#include <thread>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

namespace
{

/** The smallest recorded value that at least @p fraction of @p sorted do not exceed. */
std::int64_t exact_percentile(const std::vector<std::int64_t>& sorted, double fraction)
{
    const auto rank = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(fraction * static_cast<double>(sorted.size()))));
    return sorted[rank - 1];
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestBaseTiming
 *
 * @brief Tests the cycle counter clock and the duration histogram.
 */
class TestBaseTiming
{
public:
    void cycleClockAdvancesWithTheSteadyClock();
    void emptyHistogramReportsZero();
    void exactBelow128Nanoseconds();
    void percentilesWithinTheRelativeError();
    void mergeEqualsRecordingEverything();
    void negativeDurationsCountAsZero();
    void hugeDurationsStayInRange();
    void clearForgetsEverything();
};

//=============================================================================================================

void TestBaseTiming::cycleClockAdvancesWithTheSteadyClock()
{
    MNE_VERIFY(CycleClock::ns_per_tick() > 0.0);
#if defined(__x86_64__) || defined(__aarch64__)
    MNE_VERIFY(CycleClock::hardware());
#endif
    // The best of five 20 ms intervals, so a preempted reading does not decide
    double best = 1e9;
    for (int trial = 0; trial < 5; ++trial) {
        const auto steady0 = std::chrono::steady_clock::now();
        const std::uint64_t ticks0 = CycleClock::now();
        std::this_thread::sleep_for(20ms);
        const std::uint64_t ticks1 = CycleClock::now();
        const auto steady1 = std::chrono::steady_clock::now();
        MNE_VERIFY(ticks1 > ticks0);
        const auto measured = static_cast<double>(CycleClock::to_nanoseconds(ticks1 - ticks0).count());
        const auto reference = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(steady1 - steady0).count());
        best = std::min(best, std::abs(measured - reference) / reference);
    }
    MNE_VERIFY2(best < 0.02, std::format("cycle clock off by {} %", 100.0 * best));
}

//=============================================================================================================

void TestBaseTiming::emptyHistogramReportsZero()
{
    const DurationHistogram histogram;
    const DurationSummary summary = histogram.summary();
    MNE_COMPARE(summary.count, std::uint64_t{0});
    MNE_COMPARE(summary.p50.count(), std::int64_t{0});
    MNE_COMPARE(summary.p999.count(), std::int64_t{0});
    MNE_COMPARE(summary.max.count(), std::int64_t{0});
    MNE_COMPARE(histogram.percentile(0.5).count(), std::int64_t{0});
    MNE_COMPARE(histogram.mean().count(), std::int64_t{0});
}

//=============================================================================================================

void TestBaseTiming::exactBelow128Nanoseconds()
{
    DurationHistogram histogram;
    for (int ns = 0; ns < 128; ++ns) {
        histogram.record(std::chrono::nanoseconds(ns));
    }
    const DurationSummary summary = histogram.summary();
    MNE_COMPARE(summary.count, std::uint64_t{128});
    MNE_COMPARE(summary.min.count(), std::int64_t{0});
    MNE_COMPARE(summary.max.count(), std::int64_t{127});
    MNE_COMPARE(summary.p50.count(), std::int64_t{63});  // rank 64
    MNE_COMPARE(summary.p99.count(), std::int64_t{126}); // rank 127
    MNE_COMPARE(summary.p999.count(), std::int64_t{127});
    MNE_COMPARE(summary.mean.count(), std::int64_t{64}); // 63.5 rounded
}

//=============================================================================================================

void TestBaseTiming::percentilesWithinTheRelativeError()
{
    // Log-uniform from 100 ns to 100 ms, as latencies spread
    std::mt19937_64 random(7); // NOLINT(bugprone-random-generator-seed): a fixed seed keeps the test reproducible
    std::uniform_real_distribution<double> exponent(2.0, 8.0);
    std::vector<std::int64_t> values;
    DurationHistogram histogram;
    for (int i = 0; i < 20000; ++i) {
        const auto ns = static_cast<std::int64_t>(std::pow(10.0, exponent(random)));
        values.push_back(ns);
        histogram.record(std::chrono::nanoseconds(ns));
    }
    std::ranges::sort(values);
    for (const double fraction : {0.0, 0.1, 0.5, 0.9, 0.99, 0.999, 1.0}) {
        const auto exact = static_cast<double>(exact_percentile(values, fraction));
        const auto reported = static_cast<double>(histogram.percentile(fraction).count());
        MNE_VERIFY2(std::abs(reported - exact) <= DurationHistogram::kRelativeError * exact,
                    std::format("p{}: {} for {}", 100.0 * fraction, reported, exact));
    }
    MNE_COMPARE(histogram.min().count(), values.front());
    MNE_COMPARE(histogram.max().count(), values.back());
}

//=============================================================================================================

void TestBaseTiming::mergeEqualsRecordingEverything()
{
    DurationHistogram all;
    DurationHistogram first;
    DurationHistogram second;
    for (int i = 0; i < 1000; ++i) {
        const auto ns = std::chrono::nanoseconds(1000 + 37 * i);
        all.record(ns);
        (i % 3 == 0 ? first : second).record(ns);
    }
    first.merge(second);
    const DurationSummary merged = first.summary();
    const DurationSummary reference = all.summary();
    MNE_COMPARE(merged.count, reference.count);
    MNE_COMPARE(merged.min, reference.min);
    MNE_COMPARE(merged.p50, reference.p50);
    MNE_COMPARE(merged.p99, reference.p99);
    MNE_COMPARE(merged.p999, reference.p999);
    MNE_COMPARE(merged.max, reference.max);
    MNE_COMPARE(merged.mean, reference.mean);
    DurationHistogram empty;
    empty.merge(all);
    MNE_COMPARE(empty.summary().p99, reference.p99);
    MNE_COMPARE(empty.min(), reference.min);
}

//=============================================================================================================

void TestBaseTiming::negativeDurationsCountAsZero()
{
    DurationHistogram histogram;
    histogram.record(std::chrono::nanoseconds(-5));
    histogram.record(std::chrono::nanoseconds(10));
    MNE_COMPARE(histogram.count(), std::uint64_t{2});
    MNE_COMPARE(histogram.min().count(), std::int64_t{0});
    MNE_COMPARE(histogram.percentile(0.5).count(), std::int64_t{0});
}

//=============================================================================================================

void TestBaseTiming::hugeDurationsStayInRange()
{
    DurationHistogram histogram;
    const auto huge = std::chrono::nanoseconds(std::int64_t{1} << 62);
    histogram.record(huge);
    histogram.record(std::chrono::nanoseconds::max());
    MNE_COMPARE(histogram.max(), std::chrono::nanoseconds::max());
    const auto p50 = static_cast<double>(histogram.percentile(0.5).count());
    MNE_VERIFY(std::abs(p50 - static_cast<double>(huge.count())) <= DurationHistogram::kRelativeError * static_cast<double>(huge.count()));
}

//=============================================================================================================

void TestBaseTiming::clearForgetsEverything()
{
    DurationHistogram histogram;
    histogram.record(5ms);
    histogram.clear();
    MNE_COMPARE(histogram.count(), std::uint64_t{0});
    histogram.record(2us);
    MNE_COMPARE(histogram.min(), std::chrono::nanoseconds(2us));
    MNE_COMPARE(histogram.percentile(1.0), std::chrono::nanoseconds(2us));
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestBaseTiming, MNE_TEST(cycleClockAdvancesWithTheSteadyClock), MNE_TEST(emptyHistogramReportsZero), MNE_TEST(exactBelow128Nanoseconds), MNE_TEST(percentilesWithinTheRelativeError), MNE_TEST(mergeEqualsRecordingEverything), MNE_TEST(negativeDurationsCountAsZero), MNE_TEST(hugeDurationsStayInRange), MNE_TEST(clearForgetsEverything))
