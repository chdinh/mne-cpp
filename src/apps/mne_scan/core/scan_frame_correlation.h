//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_frame_correlation.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Headless correlation of Scan log events, scheduled frames and external observations.
 */

#ifndef MNE_SCAN_FRAME_CORRELATION_H
#define MNE_SCAN_FRAME_CORRELATION_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_event_log.h"
#include "scan_frame_schedule.h"
#include <mne/acq/acq.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>

namespace mne
{

/** Position on the reference input. An unavailable mapping never creates a recording annotation. @since 3.0.0 */
struct ScanTriggerTiming
{
    std::int64_t sample = -1;
    std::int64_t duration = 0;
    const char* mapping = "unmapped";
    bool discontinuity = false; /**< A newer source event mapped before an earlier event. */
};

/**
 * Map the onset and exclusive end of an input event, using the acquired view's clocks.
 * Identical streams keep their integer positions. Phase-locked domains use their hardware
 * tick origins. Otherwise use host clock models only when both inputs have valid non-nominal anchors.
 * @since 3.0.0
 */
[[nodiscard]] ScanTriggerTiming scan_trigger_timing(const StreamEvent& event, bool same_stream,
                                                    const StreamTimebase& from, const StreamTimebase& to,
                                                    const ClockModel& source, const ClockModel& reference) noexcept;

/**
 * Counts for one lossless, non-gating trigger reader. A received event without a
 * reference sample remains in the log and counts as unmapped, never lost.
 * @since 3.0.0
 */
struct ScanTriggerStats
{
    StreamReaderStats reader{};
    std::uint64_t received = 0;
    std::uint64_t unmapped = 0;

    /** Count a validated event after release and withhold a regressing reference sample. @since 3.0.0 */
    ScanTriggerTiming receive(ScanTriggerTiming timing) noexcept;

    /** Snapshot the reader after a polling pass. Return true only on fresh losses. @since 3.0.0 */
    [[nodiscard]] bool update(const StreamReaderStats& current) noexcept;

    /** Cumulative per-source reader statistics, independent of graph or recording losses. @since 3.0.0 */
    [[nodiscard]] JSONObject report(const std::string& source, const std::string& stream) const;

private:
    std::int64_t m_lastMappedSample = -1; /**< Last trustworthy position within this acquisition. */
};

//=============================================================================================================
/**
 * @brief Single-owner replay window for one ScanEventLog, one scheduled slot per event sequence.
 *
 * Supply frames in log order. Evidence may arrive out of order until takeNext() closes its event. Never
 * match by proximity, code, sample or slot alone: all can repeat after a discontinuity. A full window
 * refuses new frames without evicting pending evidence. Unknown uncertainties are absent, not zero.
 * @since 3.0.0
 */
class ScanFrameCorrelation
{
public:
    enum class Kind : std::uint8_t
    {
        Trigger,
        Marker,
        Presented,
        Measured
    };

    /** An external reading in its original clock domain. A stream event may have only a sample. @since 3.0.0 */
    struct Observation
    {
        std::string domain;
        std::optional<std::chrono::nanoseconds> time{};
        std::optional<double> uncertaintyNs{};
        std::optional<StreamEvent> streamEvent{};
        std::string label{};
    };

    /** Timing supplied with this slot only. The input clock snapshot describes frame.sample, not the display. @since 3.0.0 */
    struct Timing
    {
        std::string referenceDomain;
        std::optional<ClockModel> sampleClock{};
        std::optional<double> requestedUncertaintyNs{};
        std::optional<double> submittedUncertaintyNs{};
        std::optional<double> decidedUncertaintyNs{};
    };

    /** Requested, submitted and captured are host steady-clock times, as typed by ScanFrameSchedule. @since 3.0.0 */
    struct Record
    {
        ScanFrameSchedule::Frame frame;
        Timing timing;
        std::optional<ScanFrameSchedule::Response> response{};
        std::optional<double> responseUncertaintyNs{};
        std::optional<Observation> trigger{};
        std::optional<Observation> marker{};
        std::optional<Observation> presented{};
        std::optional<Observation> measured{};

        /** Model estimate in host time, with sampleClock->uncertaintyNs; never an observation. @since 3.0.0 */
        [[nodiscard]] std::optional<ScanFrameSchedule::Time> estimatedSampleTime() const noexcept;
    };

    /** Maximum number of pending log events. @since 3.0.0 */
    explicit ScanFrameCorrelation(std::size_t capacity);
    ScanFrameCorrelation(const ScanFrameCorrelation&) = delete;
    ScanFrameCorrelation& operator=(const ScanFrameCorrelation&) = delete;

    /** Accept a scheduled result, including a blank, if its log identity and reference sample agree. @since 3.0.0 */
    [[nodiscard]] bool add(const ScanEvent& event, const ScanFrameSchedule::Frame& frame, Timing timing);

    /** Attach the first matching captureResponse() result. @since 3.0.0 */
    [[nodiscard]] bool respond(const ScanFrameSchedule::Response& response, std::optional<double> uncertaintyNs = {});

    /**
     * Attach the first valid reading of this kind. On the same clock, measured
     * onset cannot precede presentation. Timestamp uncertainty requires a timestamp.
     * Invalid evidence leaves the slot open for a corrected reading.
     * @since 3.0.0
     */
    [[nodiscard]] bool observe(std::uint64_t event, Kind kind, Observation observation);

    /** A decoded two-channel LSL marker in the original outlet clock. @since 3.0.0 */
    struct LslMarker
    {
        std::uint64_t event;
        Observation observation;
    };

    /** Decode an LSL sample as in observeLslMarker() before its frame is available. @since 3.0.0 */
    [[nodiscard]] static std::optional<LslMarker> parseLslMarker(std::span<const std::string> fields, double seconds, std::string domain,
                                                                 std::optional<double> uncertaintyNs = {});

    /**
     * Match one LSLStreamInlet::pull_chunk_string() sample to a pending event.
     * @param[in] fields   Exactly two channels, decimal Scan event ID and a nonempty label.
     * @param[in] seconds  Original timestamp in the outlet's local clock.
     * @param[in] domain   Clock identity for this outlet and run, changed after any reset.
     * @param[in] uncertaintyNs Optional uncertainty of that timestamp in ns.
     * @return True only for the first valid marker for an open event.
     * @since 3.0.0
     */
    [[nodiscard]] bool observeLslMarker(std::span<const std::string> fields, double seconds, std::string domain,
                                        std::optional<double> uncertaintyNs = {});

    /** Deliver the oldest record exactly once, even when some evidence is still missing. @since 3.0.0 */
    [[nodiscard]] std::optional<Record> takeNext();

private:
    std::size_t m_capacity;
    std::uint64_t m_lastEvent = 0;
    std::map<std::uint64_t, Record> m_pending;
};

} // namespace mne

#endif // MNE_SCAN_FRAME_CORRELATION_H
