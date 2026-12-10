//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     anonymize_commands.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The anonymize.* commands on an AnonymizeSession: one set of commands for the window of MNE Anonymize,
 *           the command-line tool mne_anonymize and agents (D50).
 */

#ifndef MNE_ANONYMIZE_COMMANDS_H
#define MNE_ANONYMIZE_COMMANDS_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "anonymize_session.h"

#include <mne/base/base.h>
#include <mne/engine/engine.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * The commands of MNE Anonymize on a session; the window registers them in its application, mne_anonymize in a
 * CommandRegistry of its own, so both run the same code:
 *
 * | Id | Does |
 * |---|---|
 * | anonymize.open | Opens FIFF files (file, files) and previews them |
 * | anonymize.close, anonymize.select | Closes a file or all; shows a file |
 * | anonymize.files, anonymize.fields | The opened files; the fields of one before and after |
 * | anonymize.options | Sets options (brute, dates, offsets, his_id, mne_environment, verbose); returns them |
 * | anonymize.output | Where files are written: next to the input with a suffix, into a folder, or over the input |
 * | anonymize.run | Anonymizes a file (file, output, overwrite, options) or every opened file |
 * | anonymize.log, anonymize.status | The log; the session in short |
 *
 * @param[in] session   The session; it outlives the commands.
 *
 * @return The entries with their handlers.
 *
 * @since 3.0.0
 */
std::vector<CommandEntry> anonymize_commands(AnonymizeSession& session);

//=============================================================================================================
/**
 * Adds the anonymize.* commands to a registry.
 *
 * @param[in] registry  The registry.
 * @param[in] session   The session; it outlives the registry's entries.
 *
 * @return Nothing, or the registry's error.
 *
 * @since 3.0.0
 */
EngineExpected<void> add_anonymize_commands(CommandRegistry& registry, AnonymizeSession& session);

} // namespace mne

#endif // MNE_ANONYMIZE_COMMANDS_H
