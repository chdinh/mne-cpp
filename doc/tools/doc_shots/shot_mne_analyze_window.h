//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     shot_mne_analyze_window.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 *
 * @brief    Renderer for the `mne_analyze_window` shot kind: the MNE Analyze window driven by its own commands and
 *           drawn offscreen.
 */

#ifndef DOCSHOTS_SHOT_MNE_ANALYZE_WINDOW_H
#define DOCSHOTS_SHOT_MNE_ANALYZE_WINDOW_H

#include <QString>

namespace DOCSHOTS
{

struct ShotSpec;

//=============================================================================================================
/**
 * Make the MNE Analyze window without a host, with private settings and the MNE sample data, run the commands of
 * the setup as a user or an agent would, and draw the window or one of its tiles offscreen through mne_viz's
 * software renderer.
 *
 * Setup keys: `dark` (bool; Dark instead of Light), `tile` (a tile id; the whole window without it)
 * and `actions`, run in order, each one of
 *     {"run": "<command>", "params": {...}}  a registry command, e.g. "analyze.sample.open" or "analyze.view.surface"
 *                                            (a "file" in "{tmp}/" goes to a temporary folder of the shot,
 *                                            another relative one is resolved against the repository);
 *     {"chrome": "<command>"}                a command of the window's chrome, e.g. "rail.cookbook" or "step.anatomy";
 *     {"trigger": "<command>"}               a control of the frame as a click on it, e.g. "arrange.open" (the layout
 *                                            popover) or "arrange.tile.raw";
 *     {"wait_s": <seconds>}                  let the window run;
 *     {"wait_for": "estimate"}               wait until the source estimate is on the cortex (60 s at most).
 * A failing command fails the shot.
 *
 * @param[in] spec       Shot specification.
 * @param[in] outPath    Destination PNG.
 * @param[out] skipped   Always false.
 * @param[out] err       Diagnostics on failure.
 * @return               True if the PNG was written.
 */
bool renderMneAnalyzeWindow(const ShotSpec& spec, const QString& outPath, bool& skipped, QString& err);

} // namespace DOCSHOTS

#endif // DOCSHOTS_SHOT_MNE_ANALYZE_WINDOW_H
