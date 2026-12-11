//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     shot_mne_anonymize_window.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 *
 * @brief    Renderer for the `mne_anonymize_window` shot kind.
 */

#ifndef DOCSHOTS_SHOT_MNE_ANONYMIZE_WINDOW_H
#define DOCSHOTS_SHOT_MNE_ANONYMIZE_WINDOW_H

//=============================================================================================================
// QT INCLUDES
//=============================================================================================================

#include <QString>

namespace DOCSHOTS
{

struct ShotSpec;

//=============================================================================================================
/**
 * Make the MNE Anonymize window without a host, with private settings, run the commands of the setup as a user or
 * an agent would, and draw the window or one of its tiles offscreen through mne_viz's software renderer.
 *
 * Setup keys: `dark` (bool; Dark instead of Light), `tile` (a tile id; the whole window without
 * it) and `actions`, run in order, each one of
 *     {"run": "<command>", "params": {...}}  a registry command, e.g. "anonymize.open" or "anonymize.options"; a
 *                                            "file", "files", "output" or "folder" in "{tmp}/" goes to a temporary
 *                                            folder of the shot, another relative one is resolved against the
 *                                            repository;
 *     {"chrome": "<command>"}                a command of the window's chrome, e.g. "rail.fields" or "step.write";
 *     {"trigger": "<command>"}               a control of the frame as a click on it, e.g. "arrange.open" (the layout
 *                                            popover) or "arrange.tile.raw";
 *     {"wait_s": <seconds>}                  let the window run.
 * A failing command fails the shot.
 *
 * @param[in] spec       Shot specification.
 * @param[in] outPath    Destination PNG.
 * @param[out] skipped   Always false.
 * @param[out] err       Diagnostics on failure.
 * @return               True if the PNG was written.
 */
bool renderMneAnonymizeWindow(const ShotSpec& spec, const QString& outPath, bool& skipped, QString& err);

} // namespace DOCSHOTS

#endif // DOCSHOTS_SHOT_MNE_ANONYMIZE_WINDOW_H
