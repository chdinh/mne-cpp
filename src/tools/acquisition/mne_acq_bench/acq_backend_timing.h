//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     acq_backend_timing.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Block deadline to reader wake delay and nearest-rank percentiles.
 */

#ifndef MNE_ACQ_BENCH_ACQ_BACKEND_TIMING_H
#define MNE_ACQ_BENCH_ACQ_BACKEND_TIMING_H

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <cstdint>
#include <span>

namespace acqbench
{

/**
 * Both synthetic and FIFF producers pace to the exclusive end of the block. The nominal stream clock
 * precedes producer thread launch, so this includes startup and scheduling, not just the ring wake.
 * @since 3.0.0
 */
template<class ClockModel>
std::int64_t schedule_delay_ns(const ClockModel& clock, std::uint64_t first, std::size_t samples, std::int64_t wakeNs)
{
    return wakeNs - clock.physicalNs(first + samples);
}

/**
 * The BrainFlow synthetic board stamps every sample with host UTC, including within a batch. Reject
 * timestamps outside the current acquisition. Round the fractional part separately to preserve the
 * precision of double seconds since 1970 without rounding the whole epoch in nanoseconds.
 * @since 3.0.0
 */
inline std::optional<std::int64_t> board_delay_ns(double timestamp, std::int64_t startNs, std::int64_t wakeNs)
{
    constexpr auto ns = 1000000000LL;
    if (!std::isfinite(timestamp) || timestamp <= 0.0 || timestamp >= std::numeric_limits<std::int64_t>::max() / ns)
        return std::nullopt;
    const auto seconds = static_cast<std::int64_t>(timestamp);
    const auto sent = seconds * ns + std::llround((timestamp - static_cast<double>(seconds)) * ns);
    if (sent < startNs || sent > wakeNs)
        return std::nullopt;
    return wakeNs - sent;
}

/** Mean absolute change of consecutive nonnegative delays in arrival order, in microseconds.
 * A single observation has no jitter estimate.
 * @since 3.0.0
 */
inline std::optional<double> mean_jitter_us(std::span<const std::int64_t> delays)
{
    if (delays.size() < 2)
        return std::nullopt;
    double total = 0.0;
    for (std::size_t i = 1; i < delays.size(); ++i)
        total += std::abs(static_cast<double>(delays[i] - delays[i - 1]));
    return total / (1000.0 * static_cast<double>(delays.size() - 1));
}

/** Nearest rank of a nonempty sorted duration sample, for a requested 1..1000 per mille. @since 3.0.0 */
inline double percentile_us(std::span<const std::int64_t> sorted, unsigned perMille)
{
    const std::size_t rank = static_cast<std::size_t>((static_cast<std::uint64_t>(sorted.size()) * perMille + 999) / 1000);
    return static_cast<double>(sorted[rank - 1]) / 1000.0;
}

} // namespace acqbench

#endif // MNE_ACQ_BENCH_ACQ_BACKEND_TIMING_H
