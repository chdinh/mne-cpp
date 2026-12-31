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

#include <cstddef>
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

/** Nearest rank of a nonempty sorted duration sample, for a requested 1..1000 per mille. @since 3.0.0 */
inline double percentile_us(std::span<const std::int64_t> sorted, unsigned perMille)
{
    const std::size_t rank = static_cast<std::size_t>((static_cast<std::uint64_t>(sorted.size()) * perMille + 999) / 1000);
    return static_cast<double>(sorted[rank - 1]) / 1000.0;
}

} // namespace acqbench

#endif // MNE_ACQ_BENCH_ACQ_BACKEND_TIMING_H
