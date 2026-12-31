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

#include <mne/engine/engine.h>

namespace mne
{
/** @return Offline P300 calibration, selection and supervised replay. No participant output. @since 3.0.0 */
[[nodiscard]] CommandEntry scan_p300_replay_command();
} // namespace mne

#endif // MNE_SCAN_P300_REPLAY_H
