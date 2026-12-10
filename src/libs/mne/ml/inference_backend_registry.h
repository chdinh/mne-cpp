//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     inference_backend_registry.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    InferenceBackendRegistry: the inference backends a program has registered, with their descriptions.
 *
 * mne_ml defines the @ref mne::InferenceModel interface but runs no model itself; a backend library implements it
 * and registers its @ref mne::BackendDescription and a factory here. Registration is explicit: a program that runs
 * ONNX models links mne_ml_onnx and calls @c mne::register_onnx_backend() once, so static builds keep the backend
 * (no static initialisers). Libraries that only use the interface, such as the contextual minimum norm of mne_inv,
 * load models through @ref mne::InferenceBackendRegistry::load and report a missing backend as an error value.
 *
 * One call loads a model on any registered backend: load() of a file, of a @ref mne::ModelVariant, or of all the
 * variants of a model, of which it loads the best one the hardware runs (@ref mne::rank_variants) and falls back
 * along the ranking when a device fails to load it, the CPU last. The choice and its reason come with the model
 * (@ref mne::LoadedModel), for logs and the Models panel. ONNX Runtime is the primary backend (D47, D52);
 * ExecuTorch and MNN register the same way.
 */

#ifndef ML_INFERENCE_BACKEND_REGISTRY_H
#define ML_INFERENCE_BACKEND_REGISTRY_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "backend_description.h"
#include "inference_model.h"
#include "ml_global.h"
#include "model_variant.h"
#include <mne/base/error.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief A model loaded by InferenceBackendRegistry::load(), with the choice of its variant, backend and device.
 *
 * @snippet ex_ml/main.cpp model_variant_usage
 *
 * @since 3.0.0
 */
struct LoadedModel
{
    std::unique_ptr<InferenceModel> model{}; /**< The loaded model. */
    VariantChoice choice{};                  /**< What runs it and why, including the devices that failed to load it. */
};

//=============================================================================================================
/**
 * @brief The inference backends of the program: each describes itself and creates InferenceModel objects.
 *
 * Thread-safe. Backends are added once and never removed. Where several backends read a file, the one that
 * registered first runs it, unless VariantPreferences::backends or ModelVariant::backend say otherwise.
 *
 * @snippet ex_ml/main.cpp inference_backend_usage
 *
 * @since 3.0.0
 */
class MLSHARED_EXPORT InferenceBackendRegistry
{
public:
    /** Creates an empty model of one backend. */
    using Factory = std::function<std::unique_ptr<InferenceModel>()>;

    InferenceBackendRegistry(const InferenceBackendRegistry&) = delete;
    InferenceBackendRegistry& operator=(const InferenceBackendRegistry&) = delete;

    //=========================================================================================================
    /**
     * @return The registry of the process.
     *
     * @since 3.0.0
     */
    static InferenceBackendRegistry& instance();

    //=========================================================================================================
    /**
     * Registers a backend.
     *
     * @param[in] description   Name, formats, extensions, devices and capabilities; the CPU must be an available
     *                          device, since it is every model's fallback. Formats and extensions compare
     *                          case-insensitively.
     * @param[in] factory       Creates an empty model of the backend.
     * @return False if the name is empty or already registered, the factory is empty or the CPU is not available.
     *
     * @since 3.0.0
     */
    bool add(BackendDescription description, Factory factory);

    //=========================================================================================================
    /**
     * @param[in] name   Name of a backend.
     * @return True if a backend of this name is registered.
     *
     * @since 3.0.0
     */
    bool contains(const std::string& name) const;

    //=========================================================================================================
    /**
     * @return The names of the registered backends, in the order they were registered.
     *
     * @since 3.0.0
     */
    std::vector<std::string> names() const;

    //=========================================================================================================
    /**
     * @param[in] name   Name of a backend.
     * @return An empty model of the backend, or nullptr if no backend of this name is registered.
     *
     * @since 3.0.0
     */
    std::unique_ptr<InferenceModel> create(const std::string& name) const;

    //=========================================================================================================
    /**
     * @return The descriptions of the registered backends, in the order they were registered.
     *
     * @since 3.0.0
     */
    std::vector<BackendDescription> descriptions() const;

    //=========================================================================================================
    /**
     * @param[in] name   Name of a backend.
     * @return Its description, or none if no backend of this name is registered.
     *
     * @since 3.0.0
     */
    std::optional<BackendDescription> description(const std::string& name) const;

    //=========================================================================================================
    /**
     * Ranks the ways to run @p variants on the registered backends (rank_variants()), without loading anything.
     *
     * @param[in] variants      The variants of one model.
     * @param[in] preferences   Order of devices and backends.
     * @return The ranked choices, the best first, or the error of rank_variants().
     *
     * @since 3.0.0
     */
    Expected<std::vector<VariantChoice>> rank(std::span<const ModelVariant> variants, const VariantPreferences& preferences = {}) const;

    //=========================================================================================================
    /**
     * Loads the best variant the registered backends and the hardware run: tries the choices of rank() in turn
     * until one loads (InferenceModel::load_variant()), so a device that fails falls back to the next, the CPU
     * last; the reason of the choice names the attempts that failed.
     *
     * @param[in] variants      The variants of one model.
     * @param[in] preferences   Order of devices and backends.
     * @return The loaded model and its choice, or the Error: ErrorCode::InvalidArgument without variants,
     *         ErrorCode::Unsupported if no registered backend runs any variant, ErrorCode::Io if no file of a
     *         runnable variant exists, ErrorCode::Format if the backends cannot load them.
     *
     * @since 3.0.0
     */
    Expected<LoadedModel> load(std::span<const ModelVariant> variants, const VariantPreferences& preferences = {}) const;

    //=========================================================================================================
    /**
     * Loads one variant on the backend that reads it, on its device or else on the CPU.
     *
     * @param[in] variant       File, format or backend, device and precision.
     * @param[in] preferences   Order of devices and backends.
     * @return As load() of a list of variants.
     *
     * @since 3.0.0
     */
    Expected<LoadedModel> load(const ModelVariant& variant, const VariantPreferences& preferences = {}) const;

    //=========================================================================================================
    /**
     * Loads a model file on the CPU with the first registered backend that claims its extension.
     *
     * @param[in] path   Model file (UTF-8).
     * @return The loaded model, or the Error: ErrorCode::Unsupported if no registered backend loads files with
     *         this extension, ErrorCode::Io if the file does not exist, ErrorCode::Format if the backend
     *         cannot load it.
     *
     * @since 3.0.0
     */
    Expected<std::unique_ptr<InferenceModel>> load(const std::string& path) const;

private:
    InferenceBackendRegistry() = default;

    /** A registered backend. */
    struct Backend
    {
        BackendDescription description; /**< Name, formats and extensions in lower case, devices, capabilities. */
        Factory factory;                /**< Creates an empty model. */
    };

    /** @return The factory of the backend @p name, or an empty one. */
    Factory factory(const std::string& name) const;

    mutable std::mutex m_mutex;      /**< Guards m_backends. */
    std::vector<Backend> m_backends; /**< Registered backends, in registration order. */
};

} // namespace mne

#endif // ML_INFERENCE_BACKEND_REGISTRY_H
