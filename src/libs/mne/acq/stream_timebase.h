//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     stream_timebase.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    StreamTimebase: sample-exact relation between streams that share a hardware clock (clock domain).
 *
 * ClockModel relates a stream to host time with microsecond-class uncertainty; enough for markers
 * across devices, not for MR (RF transmit, T/R switch, gradients, receive) or closed-loop stimulation,
 * which must line up to the sample. Streams whose sample clocks derive from one oscillator form a clock
 * domain: every stream has an integer number of domain ticks per sample and an origin tick, so mapping
 * between them is integer arithmetic without host time and without drift.
 *
 * Domains follow the hardware, as on Spectrum cards, where every timing quantity is an integer number
 * of clock cycles in a fixed step (sample rates from a PLL or clock divider of one reference; trigger
 * delay, gate length, pre/post trigger and pulse generator periods in steps of N samples):
 * - The domain tick is the common clock all sample clocks are integer divisions of (e.g. the 10 MHz
 *   reference multiplied by the PLL; for an 80 MS/s ADC and a 1.25 GS/s DAC, 10 GHz: 125 and 8 ticks).
 * - The origin tick is the domain tick at which sample 0 crosses the connector, so known converter and
 *   trigger latencies are part of it.
 * - sampleAlignment is the step in which a stream can place things (Spectrum SPC_GATE_LEN_ALIGNMENT,
 *   SPC_TRIG_AVAILDELAY_STEP, ...). Exact mapping only succeeds on that grid; an off-grid instant is a
 *   configuration error reported as NotOnGrid, not hidden by interpolation.
 *
 * Domain membership (who shares a clock):
 * - One device: all its streams are one domain, named by the backend "scheme:serial"; FrequencyLocked
 *   from opening, PhaseLocked once the backend knows the per-stream latencies.
 * - Devices synchronised by hardware the backend can query (Spectrum star-hub): the hub's domain,
 *   PhaseLocked by the common start.
 * - Devices wired by hand (clock output of one card into the external clock input of another, a shared
 *   10 MHz reference, an amplifier clocked from the stimulator): the user declares it with the URI
 *   parameter clock_from=ID (the device id of the clock master), or clock_domain=NAME for an external reference
 *   that is not itself a device. The declaration only yields Declared; verify() promotes it to PhaseLocked
 *   after loop-back sync markers have shown zero drift, so a wiring mistake can never produce a wrong
 *   sample.
 * - Everything else: domain 0 (Free); only ClockModel relations apply. No configuration for EEG users.
 *
 * Sample-exact playout of an RF pulse 2 ms after an event detected in a receive stream:
 * @code
 * const mne::StreamTimebase& rxTb = view.timebase();                // from the input view
 * const mne::StreamTimebase txTb = tx.timebase();                    // output stream of the same domain
 * const auto twoMs = static_cast<std::int64_t>(rxTb.ticksPerSecond / 500);
 * auto at = mne::map_sample_exact(rxTb, txTb, eventSample, twoMs, mne::SampleRounding::Exact);
 * if (at && *at >= writer.earliestWritableSample()) {
 *     auto out = writer.beginWriteAt(*at, pulseSamples, std::chrono::microseconds(200));
 *     // encode the pulse and the T/R switch bit into *out, then writer.commit(pulseSamples)
 * }
 * @endcode
 */

#ifndef ACQ_STREAM_TIMEBASE_H
#define ACQ_STREAM_TIMEBASE_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "acq_global.h"
#include "stream_error.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <limits>
#include <span>
#include <string_view>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * How far a stream's timebase is known relative to its domain.
 */
enum class ClockLockState : std::uint8_t
{
    Free = 0,            /**< No common clock, or the reference was lost; no exact mapping. */
    Declared = 1,        /**< Common clock asserted by the user (manual wiring), not yet verified. */
    FrequencyLocked = 2, /**< Common clock known to the backend; origin offset not yet known. */
    PhaseLocked = 3      /**< Common clock and known origin; mapping is sample-exact. */
};

//=============================================================================================================
/**
 * Position of a stream's samples on its domain's tick axis. Trivially copyable; published by the
 * backend or by verify() through SampleStream::setTimebase() and copied into every view.
 *
 * @snippet ex_acq_performance/main.cpp acq_timebase_setup
 * @snippet ex_acq_performance/main.cpp acq_writer_schedule
 */
struct StreamTimebase
{
    std::uint64_t domain = 0;                   /**< clock_domain_id(name); 0 = free-running. */
    std::uint64_t ticksPerSecond = 0;           /**< Domain tick rate in Hz (integer, as hardware clocks are). */
    std::uint64_t ticksPerSample = 1;           /**< Integer by construction of the domain tick. */
    std::uint32_t sampleAlignment = 1;          /**< Step in samples on which this stream can schedule. */
    std::int64_t originTick = 0;                /**< Domain tick at which sample 0 crosses the connector. */
    std::uint64_t originUncertaintyTicks = 0;   /**< 0 for a hardware start; marker residual otherwise. */
    ClockLockState lock = ClockLockState::Free; /**< See ClockLockState. */

    /**
     * @param[in] sample   Sample index of this stream.
     *
     * @return Domain tick of that sample, clamped to the last signed tick.
     *         The exact mapping functions retain the full product even beyond this limit.
     */
    [[nodiscard]] constexpr std::int64_t tickOf(std::uint64_t sample) const noexcept
    {
        constexpr auto last = std::numeric_limits<std::int64_t>::max();
        const auto room = static_cast<std::uint64_t>(last) - static_cast<std::uint64_t>(originTick);
        if (ticksPerSample && sample > room / ticksPerSample) {
            return last;
        }
        return static_cast<std::int64_t>(static_cast<std::uint64_t>(originTick) + sample * ticksPerSample);
    }
};

//=============================================================================================================
/**
 * @param[in] name   Domain name, e.g. "spectrum:12345" or "scanner-10MHz".
 *
 * @return The stable domain id (FNV-1a 64, never 0).
 */
[[nodiscard]] constexpr std::uint64_t clock_domain_id(std::string_view name) noexcept
{
    std::uint64_t h = 14695981039346656037ULL;
    for (const char c : name) {
        h = (h ^ static_cast<std::uint8_t>(c)) * 1099511628211ULL;
    }
    return h == 0 ? 1 : h;
}

//=============================================================================================================
/**
 * What map_sample_exact() does with an instant that is not on the target's schedulable grid.
 */
enum class SampleRounding : std::uint8_t
{
    Exact = 0, /**< Return NotOnGrid. Default for scheduling. */
    Floor = 1, /**< Last grid point at or before the instant. */
    Ceil = 2   /**< First grid point at or after the instant. */
};

namespace detail
{
inline bool same_tick_domain(const StreamTimebase& a, const StreamTimebase& b) noexcept
{
    return a.domain && a.domain == b.domain && a.ticksPerSecond && a.ticksPerSecond == b.ticksPerSecond &&
        a.ticksPerSample && b.ticksPerSample;
}

/**
 * Map a sample when the timebase product or relative ticks require wider arithmetic.
 * Called after domain and scheduling grid validation by map_sample_exact() and map_range_exact().
 *
 * @param[in] from       Source timebase.
 * @param[in] to         Target timebase in the same clock domain.
 * @param[in] sample     Source sample index.
 * @param[in] offset     Signed shift in domain ticks.
 * @param[in] alignment  Validated target grid spacing in samples.
 * @param[in] rounding   Policy for instants between grid points.
 * @param[out] out       Mapped target sample on success.
 * @return None on success or the mapping error if the requested sample cannot be represented.
 *
 * @since 3.0.0
 */
[[nodiscard]] ACQSHARED_EXPORT StreamErrorCode wide_sample_position(const StreamTimebase& from, const StreamTimebase& to, std::uint64_t sample,
                                                                    std::int64_t offset, std::uint32_t alignment, SampleRounding rounding, std::uint64_t& out) noexcept;

inline StreamErrorCode round_sample(bool onGrid, std::uint32_t alignment, SampleRounding rounding, std::uint64_t& out) noexcept
{
    if (onGrid || rounding == SampleRounding::Floor) {
        return StreamErrorCode::None;
    }
    if (rounding == SampleRounding::Exact) {
        return StreamErrorCode::NotOnGrid;
    }
    if (out > std::numeric_limits<std::uint64_t>::max() - alignment) {
        return StreamErrorCode::InvalidParameter;
    }
    out += alignment;
    return StreamErrorCode::None;
}

inline StreamErrorCode sample_position(const StreamTimebase& from, const StreamTimebase& to, std::uint64_t sample,
                                       std::int64_t offset, std::uint32_t alignment, SampleRounding rounding, std::uint64_t& out) noexcept
{
    // The usual device periods and session counters fit a single multiply.
    // A product of two uint32 operands leaves 2^33 - 2 ticks of headroom,
    // enough to add or subtract all three signed 32-bit offsets.
    constexpr auto maxNarrowTick = std::numeric_limits<std::uint32_t>::max();
    const auto signed32 = [](std::int64_t value) {
        return static_cast<std::int32_t>(value) == value;
    };
    if ((sample | from.ticksPerSample | to.ticksPerSample) > maxNarrowTick || !signed32(from.originTick) || !signed32(to.originTick) || !signed32(offset)) {
        return wide_sample_position(from, to, sample, offset, alignment, rounding, out);
    }
    const auto elapsed = sample * from.ticksPerSample;
    const auto correction = from.originTick + offset - to.originTick;
    if (correction < 0 && elapsed < static_cast<std::uint64_t>(-correction)) {
        out = 0;
        return StreamErrorCode::BeforeStart;
    }
    const auto ticks = elapsed + static_cast<std::uint64_t>(correction);
    const auto grid = to.ticksPerSample * alignment;
    out = ticks / grid * alignment;
    return round_sample(ticks % grid == 0, alignment, rounding, out);
}
} // namespace detail

//=============================================================================================================
/**
 * Maps @p sample of stream @p from, shifted by @p offsetTicks, to the stream @p to of the same domain.
 * Integer arithmetic only, allocation-free; usable on the data path.
 *
 * @param[in] from          Timebase of the source stream.
 * @param[in] to            Timebase of the target stream.
 * @param[in] sample        Sample index in @p from.
 * @param[in] offsetTicks   Delay added to the instant of @p sample, in domain ticks (may be negative).
 * @param[in] rounding      Handling of instants off the grid of to.ticksPerSample * to.sampleAlignment.
 *
 * @return The sample index in @p to; NotSynchronized unless both are PhaseLocked in the same domain;
 *         BeforeStart before sample 0 of @p to, NotOnGrid for an off-grid instant with Exact,
 *         InvalidParameter if the mapped sample index cannot be represented.
 */
[[nodiscard]] inline StreamExpected<std::uint64_t> map_sample_exact(const StreamTimebase& from, const StreamTimebase& to,
                                                                    std::uint64_t sample, std::int64_t offsetTicks = 0,
                                                                    SampleRounding rounding = SampleRounding::Exact) noexcept
{
    if (!detail::same_tick_domain(from, to) || from.lock != ClockLockState::PhaseLocked || to.lock != ClockLockState::PhaseLocked || !to.sampleAlignment) {
        return StreamErrorCode::NotSynchronized;
    }
    std::uint64_t result;
    if (const auto status = detail::sample_position(from, to, sample, offsetTicks, to.sampleAlignment, rounding, result); status != StreamErrorCode::None) {
        return status;
    }
    return result;
}

//=============================================================================================================
/**
 * Half-open range of sample indices [first, end), e.g. the samples map_range_exact() finds in another stream.
 *
 * @snippet ex_acq_oddball/main.cpp acq_map_range
 */
struct SampleRange
{
    std::uint64_t first = 0; /**< First sample. */
    std::uint64_t end = 0;   /**< One past the last sample; equals first for an empty range. */
};

//=============================================================================================================
/**
 * The samples of @p to whose instants lie in the time span of samples [@p first, @p end) of @p from, e.g.
 * the ECoG or fNIRS samples of an EEG epoch. Integer arithmetic only; adjacent windows map to adjacent
 * ranges, so a recording cut into windows loses and repeats no sample. Every sample of @p to counts,
 * whatever its sampleAlignment; samples before sample 0 of @p to do not exist and are left out.
 *
 * @param[in] from    Timebase of the stream the window is given in.
 * @param[in] to      Timebase of the stream to read.
 * @param[in] first   First sample of the window in @p from.
 * @param[in] end     One past the last sample of the window in @p from.
 *
 * @return The range in @p to, NotSynchronized unless both are PhaseLocked in the same domain,
 *         InvalidParameter if @p end < @p first or an endpoint cannot be represented.
 *
 * @snippet ex_acq_oddball/main.cpp acq_map_range
 */
[[nodiscard]] inline StreamExpected<SampleRange> map_range_exact(const StreamTimebase& from, const StreamTimebase& to,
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
/**
 * One loop-back observation: the target stream emitted (output) or recorded (input) a sync edge at
 * @c targetSample, and the reference stream recorded the same edge at @c referenceSample.
 */
struct SyncMarker
{
    std::uint64_t targetSample = 0;    /**< Sample of the edge in the target stream. */
    std::uint64_t referenceSample = 0; /**< Sample of the edge in the reference stream. */
    std::int64_t subTicks = 0;         /**< Edge position inside the reference sample, in domain ticks. */
};

//=============================================================================================================
/**
 * Determines the origin of @p target from loop-back markers against @p reference and verifies the
 * declared clock relation: every marker must imply the same origin within @p toleranceTicks, so drift
 * (a missing or wrong clock connection) is detected instead of producing wrong samples.
 *
 * @param[in] target           Timebase to verify; same domain as @p reference, Declared or FrequencyLocked.
 * @param[in] markers          Observations; at least 1 for FrequencyLocked, at least 2 spanning
 *                             minSpanSamples for Declared.
 * @param[in] reference        PhaseLocked timebase of the domain.
 * @param[in] toleranceTicks   Allowed spread of the implied origins (edge detection jitter).
 * @param[in] minSpanSamples   Minimum distance in target samples between first and last marker for Declared.
 *
 * @return The PhaseLocked target timebase (originUncertaintyTicks = observed spread), or NotSynchronized
 *         when the domains differ, the reference is not PhaseLocked, too few markers were given, or the
 *         implied origins drift by more than @p toleranceTicks or exceed the signed tick range.
 */
[[nodiscard]] ACQSHARED_EXPORT StreamExpected<StreamTimebase> verify(const StreamTimebase& target,
                                                                     std::span<const SyncMarker> markers,
                                                                     const StreamTimebase& reference,
                                                                     std::uint64_t toleranceTicks,
                                                                     std::uint64_t minSpanSamples = 1'000'000) noexcept;

} // namespace mne

#endif // ACQ_STREAM_TIMEBASE_H
