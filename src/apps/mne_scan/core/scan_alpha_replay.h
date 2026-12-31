//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_alpha_replay.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Operator-side simulation of one Scan alpha stream, without a renderer or a device.
 */

#ifndef MNE_SCAN_ALPHA_REPLAY_H
#define MNE_SCAN_ALPHA_REPLAY_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_frame_correlation.h"
#include "scan_frame_schedule.h"
#include <mne/engine/engine.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace mne
{

/** @brief Replay one logged alpha result per scheduled slot, in order. Starts disarmed. @since 3.0.0 */
class ScanAlphaReplay
{
public:
    using Time = ScanFrameSchedule::Time;

    struct Capture
    {
        std::uint64_t event;
        Time captured;
        std::uint32_t code;
        std::int64_t sample;
        std::optional<double> uncertaintyNs{};
    };

    /** Bind one reference stream and its selected EEG channel. @since 3.0.0 */
    ScanAlphaReplay(std::string referenceDomain, std::string channel);

    /** Start a new grid only on explicit operator action. @since 3.0.0 */
    [[nodiscard]] bool armByOperator(Time first, std::chrono::nanoseconds period, std::chrono::nanoseconds maxAge);

    /**
     * event.data is the unmodified alpha result_summary, empty on source loss. Times are recorded host times.
     * Timing must use the bound reference domain. An omitted domain inherits it.
     * Consume blanks too. No record means disarmed or uncorrelatable: clear the gauge, never retain a value.
     * @since 3.0.0
     */
    [[nodiscard]] std::optional<ScanFrameCorrelation::Record> submit(const ScanEvent& event, Time decided, Time submitted, std::optional<Capture> response = {}, ScanFrameCorrelation::Timing timing = {});

    /** Check the original decision and service query age again before painting. @since 3.0.0 */
    [[nodiscard]] ScanFrameSchedule::Visual refresh(Time now, ScanFrameSchedule::Source source) noexcept;

private:
    std::string m_referenceDomain;
    std::string m_channel;
    ScanFrameSchedule m_schedule;
    ScanFrameCorrelation m_correlation{1};
    std::chrono::nanoseconds m_maxAge{};
    Time m_lastValidPaint = Time::max();
    std::optional<bool> m_sliding;
    JSONObject m_lastModel;
    double m_rate = 0;
    std::int64_t m_lastSample = -1;
    std::int64_t m_lastVersion = 0;
};

/**
 * @return Input clock and sample count from a running device, or no snapshot before
 *         the first committed sample or when the stream has no usable clock.
 * @since 3.0.0
 */
[[nodiscard]] std::optional<JSONObject> scan_input_clock(const SampleStream& stream, const std::string& host_domain, const std::string& device);

/**
 * Preserve the source pulse in its own run and sample domain, ready for replay.
 * Save the two clock models for estimated mappings without inventing timestamps.
 * @since 3.0.0
 */
[[nodiscard]] JSONObject scan_trigger_data(const StreamEvent& event, const ScanTriggerTiming& timing,
                                           const std::string& host_domain, const std::string& source,
                                           const ClockModel& input, const ClockModel& reference);

/** Map a finite alpha z-score to [0,1], with the frozen baseline mean at the midpoint. @since 3.0.0 */
[[nodiscard]] double scan_alpha_level(double score) noexcept;

/** Offline alpha feedback simulation and timing report, with no access to devices or displays. @since 3.0.0 */
[[nodiscard]] CommandEntry scan_alpha_replay_command();


/**
 * @param[in] replay_file Resolve a stopped FIFF replay device by name, or return an empty path.
 * @return Alpha power and feedback updates directly from recorded EEG, without a display.
 * @since 3.0.0
 */
[[nodiscard]] CommandEntry scan_alpha_fif_command(std::function<std::string(std::string_view)> replay_file);
} // namespace mne

#endif // MNE_SCAN_ALPHA_REPLAY_H
