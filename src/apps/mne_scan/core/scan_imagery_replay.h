//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_imagery_replay.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Motor imagery decisions from non-overlapping sensorimotor EEG trials.
 */

#ifndef MNE_SCAN_IMAGERY_REPLAY_H
#define MNE_SCAN_IMAGERY_REPLAY_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_frame_schedule.h"
#include <mne/engine/engine.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace mne
{
/** Two calibrated EEG channels in volts on one recording clock. @since 3.0.0 */
struct ScanImageryRecording
{
    std::span<const double> c3;
    std::span<const double> c4;
    std::int64_t firstSample;
    std::size_t trialSamples;
};

/** Evaluate a validated absolute trial schedule without serializing the recording. @since 3.0.0 */
[[nodiscard]] CommandOutcome scan_evaluate_imagery(const JSONObject& params, const ScanImageryRecording& recording);

/**
 * Build a scheduled motor imagery cursor from a verified decision.
 * @param[in] event Frame event ID from the replay log.
 * @param[in] decision One held-out trial from the replay report's decisions array.
 * @param[in] adaptive Use the adaptive model, otherwise the frozen classifier.
 * @param[in] decided Host decision time supplied by the replay, distinct from the EEG time.
 * @return Request to submit even on invalid data, which blanks and disarms the schedule.
 * @since 3.0.0
 */
[[nodiscard]] ScanFrameSchedule::Request scan_imagery_cursor(std::uint64_t event, const JSONObject& decision,
                                                             bool adaptive, ScanFrameSchedule::Time decided);

/** @return Offline motor imagery calibration, cursor decisions and supervised drift evaluation. @since 3.0.0 */
[[nodiscard]] CommandEntry scan_imagery_replay_command();

/**
 * @param[in] replay_file Resolve an open FIFF replay device by name, or return an empty path.
 * @return Trigger-locked imagery replay without changing the open device's stream position.
 * @since 3.0.0
 */
[[nodiscard]] CommandEntry scan_imagery_fif_command(std::function<std::string(std::string_view)> replay_file);
} // namespace mne

#endif // MNE_SCAN_IMAGERY_REPLAY_H
