//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_frame_preview.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Offscreen preview of a scheduled Scan feedback frame.
 */

#ifndef MNE_SCAN_FRAME_PREVIEW_H
#define MNE_SCAN_FRAME_PREVIEW_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <scan_frame_schedule.h>
#include <mne/viz/viz.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <memory>
#include <span>

namespace mne
{
class ScanAlphaReplay;

/**
 * Paint one offscreen preview from the live slot. Pass the current source state on every
 * refresh. The preview has no host, device or output channel. It makes no presentation claim.
 * Missing image IDs, malformed image buffers and unusable dimensions disarm the schedule.
 * Images are indexed by the zero-based RSVP stimulus ID and must remain immutable.
 *
 * @return A fresh display list with an opaque black background, empty on a blank.
 * @since 3.0.0
 */
[[nodiscard]] viz::DisplayList scan_frame_preview(ScanFrameSchedule& schedule, ScanFrameSchedule::Time now, ScanFrameSchedule::Source source,
                                                  int width, int height, std::span<const std::shared_ptr<const viz::Image>> images = {});

/** Paint the active alpha replay slot with its publication age and source interlocks. @since 3.0.0 */
[[nodiscard]] viz::DisplayList scan_frame_preview(ScanAlphaReplay& replay, ScanFrameSchedule::Time now, ScanFrameSchedule::Source source,
                                                  int width, int height);

} // namespace mne

#endif // MNE_SCAN_FRAME_PREVIEW_H
