//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     stream_timebase.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Sample-exact clock mapping and synchronization marker verification.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "stream_timebase.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <limits>
#include <numeric>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{
// Each side of the tick difference is at most one 64 x 64 product plus
// three signed origin or delay magnitudes, which together fit in two words.
struct Ticks
{
    std::uint64_t high = 0;
    std::uint64_t low = 0;

    bool operator==(const Ticks&) const = default;

    bool operator<(Ticks other) const noexcept
    {
        return high < other.high || (high == other.high && low < other.low);
    }

    void add(std::uint64_t amount) noexcept
    {
        low += amount;
        high += low < amount;
    }

    Ticks operator-(Ticks other) const noexcept
    {
        return {high - other.high - (low < other.low), low - other.low};
    }
};

Ticks product(std::uint64_t samples, std::uint64_t period) noexcept
{
    constexpr auto mask = std::uint64_t{0xffffffff};
    const auto low = samples * period;
    if ((samples | period) <= mask) {
        return {0, low};
    }
    const auto a = samples >> 32;
    const auto b = period >> 32;
    const auto x = samples & mask;
    const auto y = period & mask;
    const auto cross = ((x * y) >> 32) + (a * y & mask) + (b * x & mask);
    return {a * b + ((a * y) >> 32) + ((b * x) >> 32) + (cross >> 32), low};
}

void shift(Ticks& positive, Ticks& negative, std::int64_t ticks) noexcept
{
    if (ticks >= 0) {
        positive.add(static_cast<std::uint64_t>(ticks));
    } else {
        negative.add(0ULL - static_cast<std::uint64_t>(ticks));
    }
}

// For the rare case of a product beyond 64 bits, find the last grid point
// before or at the instant in at most 64 comparisons, without wider division.
StreamErrorCode wide_position(Ticks ticks, std::uint64_t period, std::uint32_t alignment, SampleRounding rounding, std::uint64_t& sample) noexcept
{
    std::uint64_t first = 0;
    std::uint64_t last = std::numeric_limits<std::uint64_t>::max() / alignment;
    while (first < last) {
        const auto middle = std::midpoint(last, first);
        if (ticks < product(middle * alignment, period)) {
            last = middle - 1;
        } else {
            first = middle;
        }
    }
    sample = first * alignment;
    const auto rest = ticks - product(sample, period);
    if (!(rest < product(alignment, period))) {
        return StreamErrorCode::InvalidParameter;
    }
    return detail::round_sample(rest == Ticks{}, alignment, rounding, sample);
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

StreamErrorCode mne::detail::wide_sample_position(const StreamTimebase& from, const StreamTimebase& to, std::uint64_t sample,
                                                  std::int64_t offset, std::uint32_t alignment, SampleRounding rounding, std::uint64_t& out) noexcept
{
    Ticks instant = product(sample, from.ticksPerSample);
    Ticks origin;
    shift(instant, origin, from.originTick);
    shift(instant, origin, offset);
    shift(origin, instant, to.originTick);
    if (instant < origin) {
        out = 0;
        return StreamErrorCode::BeforeStart;
    }
    const auto delta = instant - origin;
    const auto step = product(to.ticksPerSample, alignment);
    if (delta.high || step.high) {
        return wide_position(delta, to.ticksPerSample, alignment, rounding, out);
    }
    out = delta.low / step.low * alignment;
    return round_sample(delta.low % step.low == 0, alignment, rounding, out);
}

//=============================================================================================================

mne::StreamExpected<SampleRange> mne::map_range_exact(const StreamTimebase& from, const StreamTimebase& to,
                                                      std::uint64_t first, std::uint64_t end) noexcept
{
    if (!detail::same_tick_domain(from, to) || from.lock != ClockLockState::PhaseLocked || to.lock != ClockLockState::PhaseLocked) {
        return StreamErrorCode::NotSynchronized;
    }
    if (end < first) {
        return StreamErrorCode::InvalidParameter;
    }
    // BeforeStart clips to zero for a window, unlike a scheduled output.
    SampleRange range;
    if (detail::sample_position(from, to, first, 0, 1, SampleRounding::Ceil, range.first) == StreamErrorCode::InvalidParameter ||
        detail::sample_position(from, to, end, 0, 1, SampleRounding::Ceil, range.end) == StreamErrorCode::InvalidParameter) {
        return StreamErrorCode::InvalidParameter;
    }
    return range;
}

//=============================================================================================================

mne::StreamExpected<mne::StreamTimebase> mne::verify(const StreamTimebase& target, std::span<const SyncMarker> markers,
                                                     const StreamTimebase& reference, std::uint64_t toleranceTicks,
                                                     std::uint64_t minSpanSamples) noexcept
{
    if (!detail::same_tick_domain(target, reference) || reference.lock != ClockLockState::PhaseLocked ||
        target.lock == ClockLockState::Free) {
        return StreamErrorCode::NotSynchronized;
    }
    const std::size_t needed = target.lock == ClockLockState::Declared ? 2 : 1;
    if (markers.size() < needed) {
        return StreamErrorCode::NotSynchronized;
    }

    std::int64_t lowest = std::numeric_limits<std::int64_t>::max();
    std::int64_t highest = std::numeric_limits<std::int64_t>::min();
    std::uint64_t firstSample = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t lastSample = 0;
    for (const SyncMarker& m : markers) {
        Ticks edge = product(m.referenceSample, reference.ticksPerSample);
        Ticks elapsed = product(m.targetSample, target.ticksPerSample);
        shift(edge, elapsed, reference.originTick);
        shift(edge, elapsed, m.subTicks);
        const bool negative = edge < elapsed;
        const auto magnitude = negative ? elapsed - edge : edge - elapsed;
        const auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + negative;
        if (magnitude.high || magnitude.low > limit) {
            return StreamErrorCode::NotSynchronized;
        }
        const auto origin = static_cast<std::int64_t>(negative ? 0ULL - magnitude.low : magnitude.low);
        lowest = std::min(lowest, origin);
        highest = std::max(highest, origin);
        firstSample = std::min(firstSample, m.targetSample);
        lastSample = std::max(lastSample, m.targetSample);
    }
    if (target.lock == ClockLockState::Declared && lastSample - firstSample < minSpanSamples) {
        return StreamErrorCode::NotSynchronized;
    }
    const auto spread = static_cast<std::uint64_t>(highest) - static_cast<std::uint64_t>(lowest);
    if (spread > toleranceTicks) {
        return StreamErrorCode::NotSynchronized;
    }

    StreamTimebase result = target;
    result.originTick = std::midpoint(lowest, highest);
    result.originUncertaintyTicks = spread;
    result.lock = ClockLockState::PhaseLocked;
    return result;
}
