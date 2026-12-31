//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     acq_cpu.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Process CPU time for the acquisition benchmark.
 */

#ifndef MNE_ACQ_BENCH_ACQ_CPU_H
#define MNE_ACQ_BENCH_ACQ_CPU_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <ctime>
#include <optional>

namespace acqbench
{

/**
 * @return Kernel and user CPU seconds across all threads, or no value if
 *         the OS did not provide a process CPU clock.
 *
 * @since 3.0.0
 */
inline std::optional<double> process_cpu_seconds()
{
#ifdef _WIN32
    // The Microsoft C runtime's clock() measures wall time. GetProcessTimes
    // reports accumulated kernel and user times in units of 100 ns.
    FILETIME creation{}, exitTime{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &creation, &exitTime, &kernel, &user))
        return std::nullopt;
    const auto ticks = [](FILETIME value) {
        return (static_cast<std::uint64_t>(value.dwHighDateTime) << 32) | value.dwLowDateTime;
    };
    return static_cast<double>(ticks(kernel) + ticks(user)) * 1e-7;
#else
    const auto time = std::clock();
    if (time == static_cast<std::clock_t>(-1))
        return std::nullopt;
    return static_cast<double>(time) / CLOCKS_PER_SEC;
#endif
}

} // namespace acqbench

#endif // MNE_ACQ_BENCH_ACQ_CPU_H
