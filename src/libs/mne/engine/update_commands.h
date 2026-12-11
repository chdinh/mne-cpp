//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     update_commands.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    add_update_check(): the update check's commands in a CommandRegistry, for every application and agents.
 *
 * T17.3. "app.update.status" reports the last check, the installation and the policy, and whether the application
 * may show its update notice now; "app.update.check" checks again in the background (refused with the code
 * "locked_out" while a device is open or a recording runs, and "disabled" when the administrator switched checks off);
 * "app.update.settings" reads and changes the check at startup and the channel in the person's settings ("managed"
 * when the administrator's policy decides them). There is no command that installs an update: a person starts the
 * maintenance tool (status.how_to_update says how).
 */

#ifndef ENGINE_UPDATE_COMMANDS_H
#define ENGINE_UPDATE_COMMANDS_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "command_registry.h"
#include "engine_error.h"
#include "engine_global.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>
#include <memory>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

class UpdateChecker;

//=============================================================================================================
/**
 * Adds "app.update.status" (observe), "app.update.check" (network) and "app.update.settings" (configure) to a
 * registry. The handlers run on the invoking thread; app.update.check returns at once unless wait_s is given.
 *
 * @param[in] registry  The registry.
 * @param[in] checker   The checker; kept alive by the entries.
 *
 * @return Entries added, or the registry's error.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT EngineExpected<std::size_t> add_update_check(CommandRegistry& registry, std::shared_ptr<UpdateChecker> checker);

} // namespace mne

#endif // ENGINE_UPDATE_COMMANDS_H
