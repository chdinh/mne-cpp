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
