//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     shot_mne_browse_window.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 *
 * @brief    Renderer for the `mne_browse_window` shot kind.
 */

#ifndef DOCSHOTS_SHOT_MNE_BROWSE_WINDOW_H
#define DOCSHOTS_SHOT_MNE_BROWSE_WINDOW_H

#include <QString>

namespace DOCSHOTS
{

struct ShotSpec;

//=============================================================================================================
/**
 * Open the MNE Browse window on the shared application frame without a host, with private settings, run the
 * browse.* commands of the setup as a user or an agent would, and draw the window (or one of its tiles) offscreen
 * through mne_viz's software renderer.
 *
 * Setup keys: `dark` (bool; Browse Dark instead of Browse Light), `tile` (a tile id to draw alone, e.g. "averages")
 * and `actions`, run in order, each one of
 *     {"run": "<command>", "params": {...}}  a registry command, e.g. "browse.sample.open" or "browse.average";
 *     {"chrome": "<command>"}                a window control, e.g. "step.average" or "rail.events";
 *     {"wait_s": <seconds>}                  let the window run (side panels slide in).
 * A command that fails fails the shot.
 *
 * @param[in] spec       Shot specification.
 * @param[in] outPath    Destination PNG.
 * @param[out] skipped   Always false.
 * @param[out] err       Diagnostics on failure.
 * @return               True if the PNG was written.
 */
bool renderMneBrowseWindow(const ShotSpec& spec, const QString& outPath, bool& skipped, QString& err);

} // namespace DOCSHOTS

#endif // DOCSHOTS_SHOT_MNE_BROWSE_WINDOW_H
