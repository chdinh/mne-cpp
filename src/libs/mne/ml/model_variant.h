//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     model_variant.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    ModelVariant and the variant chooser: the best available variant of a model for the hardware.
 *
 * A model comes in variants: files of one format (ONNX, ExecuTorch @c .pte, MNN) made for a device and a
 * precision, e.g. an ONNX file for every device, a float16 ONNX file for Core ML and a @c .pte file lowered to the
 * Core ML delegate. @ref mne::rank_variants ranks every way to run them on the registered backends; the registry
 * loads the first that works (@ref mne::InferenceBackendRegistry::load), so the CPU is always the fallback.
 *
 * Ranking, deterministic and in this order of keys:
 *  1. the device, in the order of VariantPreferences::devices (by default TensorRT, CUDA, Core ML, Metal,
 *     DirectML, Vulkan, WebGPU, CPU: dedicated accelerator runtimes before generic GPU APIs, the CPU last);
 *  2. a variant made for the device before a variant made for another device that falls back to it (only a
 *     backend with portable files runs a variant on the CPU when its own device is not available);
 *  3. the precision, the most precise first (correctness first: a less precise variant is chosen only for a
 *     faster device or when it is the only one);
 *  4. the backend, in the order of VariantPreferences::backends, then in the order the backends registered;
 *  5. the order of the variants in the list (the order of the model's manifest).
 * A variant is passed over when no registered backend reads its format, when the named backend is not registered
 * or does not read it, when the backend does not run its precision, or when its device is not available and the
 * backend cannot run the file on the CPU; the reason of the choice names each of them.
 */

#ifndef ML_MODEL_VARIANT_H
#define ML_MODEL_VARIANT_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "backend_description.h"
#include "ml_global.h"
#include <mne/base/error.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>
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
 * @brief One file of a model: its format or backend, the device it is made for and its precision.
 *
 * @snippet ex_ml/main.cpp model_variant_usage
 *
 * @since 3.0.0
 */
struct ModelVariant
{
    std::string file{};                                 /**< Model file (UTF-8). */
    std::string format{};                               /**< Format (e.g. "onnx"); empty: the backend claiming the file's extension. */
    std::string backend{};                              /**< Backend that must run it; empty: any backend that reads the format. */
    InferenceDevice device = InferenceDevice::Cpu;      /**< Device the variant is made for. */
    ModelPrecision precision = ModelPrecision::Float32; /**< Precision of its weights and operators. */
};

//=============================================================================================================
/**
 * @brief The order of devices and backends that ranks the variants of a model.
 *
 * @snippet ex_ml/main.cpp model_variant_usage
 *
 * @since 3.0.0
 */
struct MLSHARED_EXPORT VariantPreferences
{
    /** Devices from the most to the least preferred; a device not listed is never chosen, the CPU is ranked last
     *  when it is missing. */
    std::vector<InferenceDevice> devices = default_device_order();
    /** Backends from the most to the least preferred where several read a variant; the others follow in the order
     *  they registered. */
    std::vector<std::string> backends{};

    //=========================================================================================================
    /**
     * @return TensorRT, CUDA, CoreML, Metal, DirectML, Vulkan, WebGPU, CPU.
     */
    static std::vector<InferenceDevice> default_device_order();
};

//=============================================================================================================
/**
 * @brief A way to run a model: which variant, on which backend and device, and why.
 *
 * @snippet ex_ml/main.cpp model_variant_usage
 *
 * @since 3.0.0
 */
struct VariantChoice
{
    std::size_t variant = 0;                       /**< Index of the variant in the list. */
    std::string backend{};                         /**< Backend that runs it. */
    InferenceDevice device = InferenceDevice::Cpu; /**< Device it runs on. */
    std::string reason{};                          /**< Why, for logs and the Models panel: the rank, the variants passed
                                                        over and, after loading, the devices that failed. */
};

//=============================================================================================================
/**
 * Ranks every way to run @p variants on @p backends (see the file description for the ranking); the first is
 * the best, the CPU comes last. Pure: probes nothing and loads nothing.
 *
 * @param[in] variants      The variants of one model.
 * @param[in] backends      The backends to run them, in the order they registered.
 * @param[in] preferences   Order of devices and backends.
 *
 * @return The ranked choices, each with its reason; ErrorCode::InvalidArgument for no variants,
 *         ErrorCode::Unsupported if no variant can run, with the reason of each.
 *
 * @since 3.0.0
 */
MLSHARED_EXPORT Expected<std::vector<VariantChoice>> rank_variants(std::span<const ModelVariant> variants, std::span<const BackendDescription> backends,
                                                                   const VariantPreferences& preferences = {});

} // namespace mne

#endif // ML_MODEL_VARIANT_H
