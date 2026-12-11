//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     model_store_commands.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    add_model_store(): the model store's commands in a CommandRegistry, for applications and agents.
 *
 * T20.4, D53. The entries "models.list", "models.install", "models.verify" and "models.remove" list the models of
 * the catalogue (the manifests an application knows) with what is installed, install a file, check the installed
 * files and remove a model. There is no entry that accepts a licence: a person accepts it in the Models panel or on
 * the command line (ModelStore::acceptLicence()), and the handlers run inside an UnattendedScope, so even code that
 * tried to accept a licence from them would be refused. Installing a file whose licence was not accepted fails with
 * the code "licence_not_accepted".
 */

#ifndef ENGINE_MODEL_STORE_COMMANDS_H
#define ENGINE_MODEL_STORE_COMMANDS_H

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
#include <vector>

//=============================================================================================================
// FORWARD DECLARATIONS
//=============================================================================================================

namespace mne
{
class ModelManifest;
class ModelStore;
} // namespace mne

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * Adds the commands of a model store to a registry: "models.list" (observe), "models.install" (network, write
 * file), "models.verify" (observe) and "models.remove" (write file). The handlers share @p store under a lock and run
 * inside an UnattendedScope.
 *
 * @param[in] registry    The registry.
 * @param[in] store       The store; kept alive by the entries.
 * @param[in] catalogue   The manifests of the models that can be installed.
 *
 * @return Entries added, or the registry's error.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT EngineExpected<std::size_t> add_model_store(CommandRegistry& registry, std::shared_ptr<ModelStore> store,
                                                                std::vector<ModelManifest> catalogue);

} // namespace mne

#endif // ENGINE_MODEL_STORE_COMMANDS_H
