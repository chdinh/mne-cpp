//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     acq_pattern.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Verify every byte of a fragment read from the acquisition benchmark ring.
 */

#ifndef MNE_ACQ_BENCH_ACQ_PATTERN_H
#define MNE_ACQ_BENCH_ACQ_PATTERN_H

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace acqbench
{

/**
 * Provision a paced stream for at least 100 ms of scheduler jitter. A
 * block-count floor alone covers only 8.39 ms at 62.5 MHz. The live
 * producer never waits for the reader, even if it overruns this ring.
 *
 * @since 3.0.0
 */
constexpr std::size_t ring_samples(std::size_t blockSamples, double samplesPerSecond)
{
    const auto tenth = static_cast<std::size_t>(samplesPerSecond / 10.0);
    const auto minimum = tenth + (static_cast<double>(tenth) * 10.0 < samplesPerSecond);
    return std::bit_ceil(std::max<std::size_t>({65536, 16 * blockSamples, minimum}));
}


/**
 * A view can span producer blocks or start inside one. For each fragment,
 * compare its first byte with the expected pattern and every adjacent pair
 * for equality. This catches cancelling errors and avoids a division for
 * every sample in the 250 MS/s row.
 *
 * @since 3.0.0
 */
inline bool matches_pattern(std::span<const std::byte> bytes, std::uint64_t firstSample,
                            std::size_t frameBytes, std::size_t blockSamples)
{
    if (!blockSamples || !frameBytes || bytes.size() % frameBytes != 0)
        return false;
    while (!bytes.empty()) {
        const auto remaining = blockSamples - static_cast<std::size_t>(firstSample % blockSamples);
        const auto samples = std::min(bytes.size() / frameBytes, remaining);
        const auto count = samples * frameBytes;
        const auto expected = static_cast<std::byte>((firstSample / blockSamples) % 251 + 1);
        if (bytes.front() != expected || std::memcmp(bytes.data(), bytes.data() + 1, count - 1) != 0)
            return false;
        firstSample += samples;
        bytes = bytes.subspan(count);
    }
    return true;
}

} // namespace acqbench

#endif // MNE_ACQ_BENCH_ACQ_PATTERN_H
