//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *

 * @file     shot_kinds.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 *
 * @brief    Renderer functions for each supported shot kind.
 */

#ifndef DOCSHOTS_SHOT_KINDS_H
#define DOCSHOTS_SHOT_KINDS_H

#include "shot_runner.h"

namespace DOCSHOTS
{

/** Render a widget-mockup shot: a stylised QMainWindow with named toolbar
 *  and docks driven entirely from the manifest's "setup" block. */
bool renderWidgetMockup(const ShotSpec& spec, const QString& outPath, QString& err);

}  // namespace DOCSHOTS

#endif  // DOCSHOTS_SHOT_KINDS_H
