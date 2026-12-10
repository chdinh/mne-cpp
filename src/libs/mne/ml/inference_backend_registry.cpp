//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     inference_backend_registry.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Definition of the InferenceBackendRegistry class.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "inference_backend_registry.h"
#include <mne/base/log.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <filesystem>
#include <set>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

InferenceBackendRegistry& InferenceBackendRegistry::instance()
{
    static InferenceBackendRegistry registry;
    return registry;
}

//=============================================================================================================

bool InferenceBackendRegistry::add(BackendDescription description, Factory factory)
{
    if (description.name.empty() || !factory || !description.is_available(InferenceDevice::Cpu)) {
        return false;
    }
    for (std::string& format : description.formats) {
        format = to_lower(format);
    }
    for (std::string& extension : description.extensions) {
        extension = to_lower(extension);
    }
    const std::scoped_lock lock(m_mutex);
    const std::string& name = description.name;
    if (std::ranges::any_of(m_backends, [&name](const Backend& b) { return b.description.name == name; })) {
        return false;
    }
    m_backends.push_back({std::move(description), std::move(factory)});
    return true;
}

//=============================================================================================================

bool InferenceBackendRegistry::contains(const std::string& name) const
{
    const std::scoped_lock lock(m_mutex);
    return std::ranges::any_of(m_backends, [&name](const Backend& b) { return b.description.name == name; });
}

//=============================================================================================================

std::vector<std::string> InferenceBackendRegistry::names() const
{
    const std::scoped_lock lock(m_mutex);
    std::vector<std::string> result;
    result.reserve(m_backends.size());
    for (const Backend& backend : m_backends) {
        result.push_back(backend.description.name);
    }
    return result;
}

//=============================================================================================================

InferenceBackendRegistry::Factory InferenceBackendRegistry::factory(const std::string& name) const
{
    const std::scoped_lock lock(m_mutex);
    const auto it = std::ranges::find_if(m_backends, [&name](const Backend& b) { return b.description.name == name; });
    return it != m_backends.end() ? it->factory : Factory{};
}

//=============================================================================================================

std::unique_ptr<InferenceModel> InferenceBackendRegistry::create(const std::string& name) const
{
    const Factory make = factory(name);
    return make ? make() : nullptr;
}

//=============================================================================================================

std::vector<BackendDescription> InferenceBackendRegistry::descriptions() const
{
    const std::scoped_lock lock(m_mutex);
    std::vector<BackendDescription> result;
    result.reserve(m_backends.size());
    for (const Backend& backend : m_backends) {
        result.push_back(backend.description);
    }
    return result;
}

//=============================================================================================================

std::optional<BackendDescription> InferenceBackendRegistry::description(const std::string& name) const
{
    const std::scoped_lock lock(m_mutex);
    const auto it = std::ranges::find_if(m_backends, [&name](const Backend& b) { return b.description.name == name; });
    return it != m_backends.end() ? std::optional<BackendDescription>(it->description) : std::nullopt;
}

//=============================================================================================================

Expected<std::vector<VariantChoice>> InferenceBackendRegistry::rank(std::span<const ModelVariant> variants, const VariantPreferences& preferences) const
{
    const std::vector<BackendDescription> backends = descriptions();
    auto ranking = rank_variants(variants, backends, preferences);
    if (!ranking && ranking.error().code == ErrorCode::Unsupported) {
        return fail(ErrorCode::Unsupported, "{} (a backend runs models once registered, e.g. ONNX models after register_onnx_backend() of mne_ml_onnx)",
                    ranking.error().what());
    }
    return ranking;
}

//=============================================================================================================

Expected<LoadedModel> InferenceBackendRegistry::load(std::span<const ModelVariant> variants, const VariantPreferences& preferences) const
{
    auto ranking = rank(variants, preferences);
    if (!ranking) {
        return std::unexpected(ranking.error());
    }
    StringList failures;
    std::set<std::size_t> missing;
    bool onlyMissing = true;
    for (VariantChoice& choice : *ranking) {
        const ModelVariant& variant = variants[choice.variant];
        if (missing.contains(choice.variant)) {
            continue;
        }
        std::error_code ec;
        if (!std::filesystem::exists(path_from_utf8(variant.file), ec)) {
            missing.insert(choice.variant);
            failures.push_back(std::format("{}: the model file does not exist", variant.file));
            continue;
        }
        onlyMissing = false;
        const Factory make = factory(choice.backend);
        std::unique_ptr<InferenceModel> model = make ? make() : nullptr;
        if (!model) {
            failures.push_back(std::format("{}: the {} backend creates no model", variant.file, choice.backend));
            continue;
        }
        const Expected<void> loaded = model->load_variant(variant, choice.device);
        if (!loaded) {
            failures.push_back(std::format("{} on {} with {}: {}", variant.file, inference_device_name(choice.device), choice.backend, loaded.error().what()));
            continue;
        }
        if (failures.empty()) {
            Log::debug("InferenceBackendRegistry: {}", choice.reason);
        } else {
            choice.reason += "; after failing: " + join(failures, "; ");
            Log::warning("InferenceBackendRegistry: {}", choice.reason);
        }
        return LoadedModel{std::move(model), std::move(choice)};
    }
    return fail(onlyMissing ? ErrorCode::Io : ErrorCode::Format, "{}", join(failures, "; "));
}

//=============================================================================================================

Expected<LoadedModel> InferenceBackendRegistry::load(const ModelVariant& variant, const VariantPreferences& preferences) const
{
    return load(std::span<const ModelVariant>(&variant, 1), preferences);
}

//=============================================================================================================

Expected<std::unique_ptr<InferenceModel>> InferenceBackendRegistry::load(const std::string& path) const
{
    VariantPreferences cpu;
    cpu.devices = {InferenceDevice::Cpu};
    auto loaded = load(ModelVariant{.file = path}, cpu);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    return std::move(loaded->model);
}
