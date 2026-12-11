//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     model_store_commands.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    add_model_store() definition.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "model_store_commands.h"
#include <mne/base/string_utils.h>
#include <mne/ml/backend_description.h>
#include <mne/ml/model_manifest.h>
#include <mne/ml/model_store.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <mutex>
#include <string>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE LOCAL METHODS
//=============================================================================================================

namespace
{

/** The store and the catalogue the handlers share. */
struct Shared
{
    std::shared_ptr<ModelStore> store;
    std::vector<ModelManifest> catalogue;
    std::mutex mutex;

    /** @return The manifest that has @p modelId, or nullptr. */
    const ModelManifest* manifestOf(std::string_view modelId) const
    {
        const auto manifest = std::ranges::find_if(catalogue, [modelId](const ModelManifest& m) { return m.findModel(modelId) != nullptr; });
        return manifest == catalogue.end() ? nullptr : &*manifest;
    }
};

JSONObject object_schema(JSONObject properties, const std::vector<std::string>& required = {})
{
    JSONObject schema{{"type", "object"}, {"properties", std::move(properties)}, {"additionalProperties", false}};
    if (!required.empty()) {
        schema.insert("required", JSONArray::from_string_list(required));
    }
    return schema;
}

JSONObject string_schema(std::string_view description)
{
    return JSONObject{{"type", "string"}, {"description", std::string(description)}};
}

CommandError store_error(const Error& error)
{
    switch (error.code) {
        case ErrorCode::NotFound:
            return {.code = "not_found", .message = error.what(), .hint = "models.list names the models and files"};
        case ErrorCode::Format:
            return {.code = "corrupted", .message = error.what(), .hint = "install the file again"};
        case ErrorCode::Cancelled:
            return {.code = "cancelled", .message = error.what(), .hint = "installing again resumes the download"};
        case ErrorCode::InvalidArgument:
            return {.code = "invalid_params", .message = error.what(), .hint = ""};
        default:
            return {.code = "failed", .message = error.what(), .hint = ""};
    }
}

JSONObject licence_json(const ModelLicence& licence)
{
    return JSONObject{{"id", licence.id},
                      {"url", licence.url},
                      {"notice", licence.notice},
                      {"non_commercial", licence.non_commercial},
                      {"requires_acceptance", licence.requires_acceptance}};
}

JSONArray devices_json(const std::vector<InferenceDevice>& devices)
{
    JSONArray array;
    for (const InferenceDevice device : devices) {
        // A named value: moving a JSONValue temporary into the array trips GCC 14's -Wmaybe-uninitialized at -O1
        const JSONValue item(std::string(inference_device_name(device)));
        array.append(item);
    }
    return array;
}

CommandOutcome list_models(Shared& shared)
{
    const std::scoped_lock lock(shared.mutex);
    const UnattendedScope unattended;
    const std::vector<InstalledModel> installed = shared.store->list();
    JSONArray models;
    for (const ModelManifest& manifest : shared.catalogue) {
        for (const ManifestModel& model : manifest.models) {
            const auto here = std::ranges::find(installed, model.id, &InstalledModel::id);
            JSONArray files;
            for (const ManifestVariant& variant : model.variants) {
                const bool done = here != installed.end() && std::ranges::any_of(here->files, [&](const InstalledFile& f) {
                                      return f.file == variant.file && f.sha256 == variant.sha256;
                                  });
                JSONObject file{{"file", variant.file}, {"format", variant.format}, {"devices", devices_json(variant.devices)}};
                // No conditional JSONValue temporaries: they trip GCC 14's -Wmaybe-uninitialized at -O1
                if (variant.bytes) {
                    file.insert("bytes", static_cast<std::int64_t>(*variant.bytes));
                } else {
                    file.insert("bytes", nullptr);
                }
                file.insert("published", variant.published);
                file.insert("installed", done);
                const JSONValue item(file);
                files.append(item);
            }
            // A named value: moving a JSONValue temporary into the array trips GCC 14's -Wmaybe-uninitialized at -O1
            const JSONValue item(JSONObject{{"id", model.id},
                                            {"title", model.title},
                                            {"bundle", manifest.id},
                                            {"version", manifest.version},
                                            {"licence", licence_json(manifest.licence)},
                                            {"licence_accepted", shared.store->licenceAccepted(manifest, model.id)},
                                            {"installed_bytes", here != installed.end() ? static_cast<std::int64_t>(here->bytes) : std::int64_t{0}},
                                            {"partial_bytes", here != installed.end() ? static_cast<std::int64_t>(here->partial_bytes) : std::int64_t{0}},
                                            {"files", files}});
            models.append(item);
        }
    }
    return JSONValue(JSONObject{{"root", utf8_from_path(shared.store->root())},
                                {"disk_usage_bytes", static_cast<std::int64_t>(shared.store->diskUsage())},
                                {"models", models}});
}

CommandOutcome install_model(Shared& shared, const JSONObject& params)
{
    const std::scoped_lock lock(shared.mutex);
    const UnattendedScope unattended;
    const std::string model(params["model"].to_string());
    const std::string file(params["file"].to_string());
    const ModelManifest* manifest = shared.manifestOf(model);
    if (manifest == nullptr) {
        return std::unexpected(CommandError{.code = "not_found", .message = "no manifest of the catalogue has the model " + model, .hint = "models.list names the models"});
    }
    if (!shared.store->licenceAccepted(*manifest, model, file)) {
        return std::unexpected(CommandError{.code = "licence_not_accepted",
                                            .message = "the licence " + manifest->licence.id + " of " + model + " has not been accepted",
                                            .hint = "a person accepts it in the Models panel or with --accept-license " + model + " on the command line; an agent cannot accept a licence for a person"});
    }
    InstallOptions options;
    options.source = std::string(params["source"].to_string());
    auto installed = shared.store->install(*manifest, model, file, options);
    if (!installed) {
        return std::unexpected(store_error(installed.error()));
    }
    return JSONValue(JSONObject{{"model", model},
                                {"file", installed->file},
                                {"bytes", static_cast<std::int64_t>(installed->bytes)},
                                {"sha256", installed->sha256},
                                {"source", installed->source}});
}

CommandOutcome verify_model(Shared& shared, const JSONObject& params)
{
    const std::scoped_lock lock(shared.mutex);
    const UnattendedScope unattended;
    const std::string model(params["model"].to_string());
    auto variants = shared.store->resolve(model, true);
    if (!variants) {
        return std::unexpected(store_error(variants.error()));
    }
    JSONArray files;
    for (const ModelVariant& variant : *variants) {
        // A named value: moving a JSONValue temporary into the array trips GCC 14's -Wmaybe-uninitialized at -O1
        const JSONValue item(JSONObject{{"file", variant.file}, {"device", std::string(inference_device_name(variant.device))}});
        files.append(item);
    }
    return JSONValue(JSONObject{{"model", model}, {"ok", true}, {"variants", files}});
}

CommandOutcome remove_model(Shared& shared, const JSONObject& params)
{
    const std::scoped_lock lock(shared.mutex);
    const UnattendedScope unattended;
    const std::string model(params["model"].to_string());
    auto freed = shared.store->remove(model);
    if (!freed) {
        return std::unexpected(store_error(freed.error()));
    }
    return JSONValue(JSONObject{{"model", model}, {"freed_bytes", static_cast<std::int64_t>(*freed)}});
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

EngineExpected<std::size_t> mne::add_model_store(CommandRegistry& registry, std::shared_ptr<ModelStore> store, std::vector<ModelManifest> catalogue)
{
    if (!store) {
        return engine_error(EngineErrorCode::InvalidParameter, "add_model_store needs a store");
    }
    auto shared = std::make_shared<Shared>();
    shared->store = std::move(store);
    shared->catalogue = std::move(catalogue);
    const JSONObject modelParam = object_schema(JSONObject{{"model", string_schema("Model id, as models.list names it")}}, {"model"});

    std::vector<CommandEntry> entries(4);
    CommandEntry& list = entries[0];
    list.id = "models.list";
    list.label = "List models";
    list.group = "Models";
    list.description = "The models that can be installed, with their licence, whether a person accepted it, their files and what is installed; "
                       "the store's folder and disk use.";
    list.kind = CommandKind::Command;
    list.effects = EffectObserve;
    list.params = object_schema({});
    list.result = JSONObject{{"type", "object"}};
    list.source = "application";
    list.handler = [shared](const JSONObject&) {
        return list_models(*shared);
    };

    CommandEntry& install = entries[1];
    install.id = "models.install";
    install.label = "Install model";
    install.group = "Models";
    install.description = "Downloads or copies a file of a model into the store, resuming a partial download, and keeps it only if its SHA-256 "
                          "equals the manifest's. Fails with licence_not_accepted until a person accepted the licence; agents cannot accept it.";
    install.kind = CommandKind::Command;
    install.effects = EffectNetwork | EffectWriteFile;
    install.params = object_schema(JSONObject{{"model", string_schema("Model id")},
                                              {"file", string_schema("File of the model; empty or absent: the first published one")},
                                              {"source", string_schema("URL, local file or folder; absent: the manifest's URLs")}},
                                   {"model"});
    install.result = JSONObject{{"type", "object"}};
    install.source = "application";
    install.handler = [shared](const JSONObject& params) {
        return install_model(*shared, params);
    };

    CommandEntry& verify = entries[2];
    verify.id = "models.verify";
    verify.label = "Verify model";
    verify.group = "Models";
    verify.description = "Hashes the installed files of a model again; a corrupted file is reported and refused.";
    verify.kind = CommandKind::Command;
    verify.effects = EffectObserve;
    verify.params = modelParam;
    verify.result = JSONObject{{"type", "object"}};
    verify.source = "application";
    verify.handler = [shared](const JSONObject& params) {
        return verify_model(*shared, params);
    };

    CommandEntry& remove = entries[3];
    remove.id = "models.remove";
    remove.label = "Remove model";
    remove.group = "Models";
    remove.description = "Removes the files of a model from the store; the licence acceptances stay.";
    remove.kind = CommandKind::Command;
    remove.effects = EffectWriteFile;
    remove.params = modelParam;
    remove.result = JSONObject{{"type", "object"}};
    remove.source = "application";
    remove.handler = [shared](const JSONObject& params) {
        return remove_model(*shared, params);
    };

    const std::size_t count = entries.size();
    if (auto added = registry.add_all(std::move(entries)); !added) {
        return std::unexpected(added.error());
    }
    return count;
}
