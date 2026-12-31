//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     command_dispatch_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Private dispatch of a registry command selected by the engine or the control server.
 */

#ifndef ENGINE_COMMAND_DISPATCH_P_H
#define ENGINE_COMMAND_DISPATCH_P_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "command_registry.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <functional>
#include <string_view>

namespace mne::detail
{

/**
 * Check availability and the parameter schema, then run the selected handler. The caller captures the handler,
 * predicate and schema in the same registry lookup that determines the command's effects.
 *
 * @since 3.0.0
 */
[[nodiscard]] CommandOutcome dispatch_command(std::string_view id, const JSONObject& params, const JSONObject& schema, std::string_view when,
                                              const std::function<bool()>& enabled, const CommandEntry::Handler& handler);

} // namespace mne::detail

#endif // ENGINE_COMMAND_DISPATCH_P_H
