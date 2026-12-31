//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_p300_replay.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Trigger-locked P300 evaluation on a supplied EEG recording.
 */

#ifndef MNE_SCAN_P300_REPLAY_H
#define MNE_SCAN_P300_REPLAY_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_frame_schedule.h"
#include <mne/engine/engine.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace mne
{
/**
 * @param[in] params Validated replay metadata and absolute flash schedule.
 * @param[in] eeg Contiguous calibrated EEG samples in volts, beginning at first_sample.
 * @return P300 score report without serializing the recording.
 * @since 3.0.0
 */
[[nodiscard]] CommandOutcome scan_evaluate_p300(const JSONObject& params, std::span<const double> eeg);

/**
 * Build a scheduled selection from a held-out P300 decision. Verify the winner against all
 * four scores, independently of target labels. The sample is the end of the last response.
 * @param[in] event Frame event ID from the replay log.
 * @param[in] decision One row of the replay report's decisions array.
 * @param[in] adaptive Use the adaptive log odds and winner, otherwise the frozen model.
 * @param[in] decided Host decision time supplied by the replay, distinct from the EEG time.
 * @return Request to submit even on invalid data, which blanks and disarms the schedule.
 * @since 3.0.0
 */
[[nodiscard]] ScanFrameSchedule::Request scan_p300_selection(std::uint64_t event, const JSONObject& decision,
                                                             bool adaptive, ScanFrameSchedule::Time decided);

/** @return Offline P300 calibration, selection and supervised replay. No participant output. @since 3.0.0 */
[[nodiscard]] CommandEntry scan_p300_replay_command();

/**
 * @param[in] replay_file Resolve an open FIFF replay device by name, or return an empty path.
 * @return P300 replay on the device's recording, without touching its stream position.
 * @since 3.0.0
 */
[[nodiscard]] CommandEntry scan_p300_fif_command(std::function<std::string(std::string_view)> replay_file);
} // namespace mne

#endif // MNE_SCAN_P300_REPLAY_H
