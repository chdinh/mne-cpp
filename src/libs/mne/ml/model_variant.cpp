//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     model_variant.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Definition of the variant chooser rank_variants().
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "model_variant.h"
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <filesystem>
#include <format>
#include <optional>
#include <tuple>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATIC FUNCTIONS
//=============================================================================================================

namespace
{

/** A way to run a variant, with the keys it is ranked by. */
struct Candidate
{
    std::size_t variant = 0;
    std::size_t backend = 0;
    InferenceDevice device = InferenceDevice::Cpu;
    bool fallback = false;
    std::size_t deviceRank = 0;
    std::size_t backendRank = 0;
    ModelPrecision precision = ModelPrecision::Float32;

    [[nodiscard]] auto key() const
    {
        return std::tuple(deviceRank, fallback, precision, backendRank, variant);
    }
};

std::string label(const ModelVariant& variant)
{
    return std::format("{} ({}, {})", utf8_from_path(path_from_utf8(variant.file).filename()), inference_device_name(variant.device),
                       model_precision_name(variant.precision));
}

std::string extension(const ModelVariant& variant)
{
    return to_lower(utf8_from_path(path_from_utf8(variant.file).extension()));
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

std::vector<InferenceDevice> VariantPreferences::default_device_order()
{
    return {InferenceDevice::TensorRt, InferenceDevice::Cuda, InferenceDevice::CoreMl, InferenceDevice::Metal,
            InferenceDevice::DirectMl, InferenceDevice::Vulkan, InferenceDevice::WebGpu, InferenceDevice::Cpu};
}

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

Expected<std::vector<VariantChoice>> mne::rank_variants(std::span<const ModelVariant> variants, std::span<const BackendDescription> backends,
                                                        const VariantPreferences& preferences)
{
    if (variants.empty()) {
        return fail(ErrorCode::InvalidArgument, "a model needs at least one variant");
    }

    std::vector<InferenceDevice> devices;
    for (const InferenceDevice device : preferences.devices) {
        if (std::ranges::find(devices, device) == devices.end()) {
            devices.push_back(device);
        }
    }
    if (std::ranges::find(devices, InferenceDevice::Cpu) == devices.end()) {
        devices.push_back(InferenceDevice::Cpu);
    }
    auto deviceRank = [&devices](InferenceDevice device) -> std::optional<std::size_t> {
        const auto it = std::ranges::find(devices, device);
        return it != devices.end() ? std::optional<std::size_t>(static_cast<std::size_t>(it - devices.begin())) : std::nullopt;
    };
    auto backendRank = [&preferences, &backends](std::size_t index) {
        const auto it = std::ranges::find(preferences.backends, backends[index].name);
        return it != preferences.backends.end() ? static_cast<std::size_t>(it - preferences.backends.begin()) : preferences.backends.size() + index;
    };

    std::vector<Candidate> candidates;
    StringList passedOver;
    for (std::size_t v = 0; v < variants.size(); ++v) {
        const ModelVariant& variant = variants[v];
        const std::string name = label(variant);
        const std::string ext = extension(variant);
        bool read = false;
        for (std::size_t b = 0; b < backends.size(); ++b) {
            const BackendDescription& backend = backends[b];
            if (!variant.backend.empty() && backend.name != variant.backend) {
                continue;
            }
            if (variant.format.empty() ? !backend.claims_extension(ext) : !backend.reads_format(variant.format)) {
                continue;
            }
            read = true;
            if (!backend.runs_precision(variant.precision)) {
                passedOver.push_back(std::format("{}: {} does not run {}", name, backend.name, model_precision_name(variant.precision)));
                continue;
            }
            const std::optional<std::size_t> own = deviceRank(variant.device);
            if (own && backend.is_available(variant.device)) {
                candidates.push_back({v, b, variant.device, false, *own, backendRank(b), variant.precision});
            } else if (!own) {
                passedOver.push_back(std::format("{}: {} is not among the preferred devices", name, inference_device_name(variant.device)));
            } else {
                passedOver.push_back(std::format("{}: {} is not available in {}{}", name, inference_device_name(variant.device), backend.name,
                                                 backend.portable_files ? "" : ", which runs the file only there"));
            }
            if (variant.device != InferenceDevice::Cpu && backend.portable_files && backend.is_available(InferenceDevice::Cpu)) {
                candidates.push_back({v, b, InferenceDevice::Cpu, true, *deviceRank(InferenceDevice::Cpu), backendRank(b), variant.precision});
            }
        }
        if (read) {
            continue;
        }
        if (!variant.backend.empty() && std::ranges::none_of(backends, [&variant](const BackendDescription& b) { return b.name == variant.backend; })) {
            passedOver.push_back(std::format("{}: the backend '{}' is not registered", name, variant.backend));
        } else if (!variant.backend.empty()) {
            passedOver.push_back(std::format("{}: the backend '{}' does not read '{}'", name, variant.backend, variant.format.empty() ? ext : variant.format));
        } else if (!variant.format.empty()) {
            passedOver.push_back(std::format("{}: no registered backend reads the format '{}'", name, variant.format));
        } else {
            passedOver.push_back(std::format("{}: no registered backend reads '{}' files", name, ext));
        }
    }

    if (candidates.empty()) {
        return fail(ErrorCode::Unsupported, "no variant of the model can run: {}", join(passedOver, "; "));
    }
    std::ranges::stable_sort(candidates, {}, &Candidate::key);

    StringList order;
    for (const InferenceDevice device : devices) {
        order.emplace_back(inference_device_name(device));
    }
    const std::string notes = passedOver.empty() ? std::string() : "; passed over: " + join(passedOver, "; ");
    std::vector<VariantChoice> choices;
    choices.reserve(candidates.size());
    for (std::size_t k = 0; k < candidates.size(); ++k) {
        const Candidate& c = candidates[k];
        const BackendDescription& backend = backends[c.backend];
        VariantChoice choice;
        choice.variant = c.variant;
        choice.backend = backend.name;
        choice.device = c.device;
        choice.reason = std::format("{} on {} with {}{}{}: choice {} of {} (devices {}){}{}", label(variants[c.variant]), inference_device_name(c.device), backend.name,
                                    backend.version.empty() ? "" : " ", backend.version, k + 1, candidates.size(), join(order, " > "),
                                    c.fallback ? ", a variant for another device run on the CPU" : "", notes);
        choices.push_back(std::move(choice));
    }
    return choices;
}
