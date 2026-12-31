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

namespace mne
{
/** @return Offline motor imagery calibration, cursor decisions and supervised drift evaluation. @since 3.0.0 */
[[nodiscard]] CommandEntry scan_imagery_replay_command();
} // namespace mne

#endif // MNE_SCAN_IMAGERY_REPLAY_H
