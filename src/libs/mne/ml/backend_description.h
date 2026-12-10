//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     backend_description.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    BackendDescription: what an inference backend reads, where it runs and what it can do.
 *
 * Every backend registered with @ref mne::InferenceBackendRegistry describes itself: its name and runtime
 * version, the model formats and file extensions it reads, the devices it can run on (@ref mne::InferenceDevice)
 * with their availability probed in the loaded runtime when it registers, the precisions it runs and its
 * capabilities (dynamic shapes, streaming state, files that run on every device). The variant chooser
 * (@ref mne::rank_variants) ranks the variants of a model against these descriptions, and the Models panel shows
 * them. ONNX Runtime (mne_ml_onnx) describes its execution providers; ExecuTorch (delegates fixed in the
 * @c .pte file) and MNN (CPU and Metal) describe themselves the same way.
 */

#ifndef ML_BACKEND_DESCRIPTION_H
#define ML_BACKEND_DESCRIPTION_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "ml_global.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * Where a model runs: the processor, or an accelerator reached through a runtime's device API. The CPU is the
 * fallback of every backend.
 *
 * @since 3.0.0
 */
enum class InferenceDevice : std::uint8_t
{
    Cpu = 0,  /**< The processor; every backend runs on it. */
    Cuda,     /**< NVIDIA GPU through CUDA. */
    TensorRt, /**< NVIDIA GPU through TensorRT. */
    CoreMl,   /**< Apple Neural Engine, GPU or CPU through Core ML. */
    Metal,    /**< Apple GPU through Metal or Metal Performance Shaders. */
    Vulkan,   /**< GPU through Vulkan. */
    DirectMl, /**< GPU on Windows through DirectML. */
    WebGpu    /**< GPU in the browser through WebGPU. */
};

//=============================================================================================================
/**
 * Element type of a model's weights and operators. A quantised model runs Int8 operators on float inputs and
 * outputs; a Float16 model may keep float32 inputs and outputs. Ordered from the most to the least precise.
 *
 * @since 3.0.0
 */
enum class ModelPrecision : std::uint8_t
{
    Float64 = 0, /**< 64-bit IEEE float. */
    Float32,     /**< 32-bit IEEE float. */
    Float16,     /**< 16-bit IEEE float. */
    BFloat16,    /**< 16-bit brain float. */
    Int8         /**< 8-bit integers, quantised. */
};

//=============================================================================================================
/**
 * @param[in] device   A device.
 * @return Its name for logs, manifests and the Models panel: "CPU", "CUDA", "TensorRT", "CoreML", "Metal",
 *         "Vulkan", "DirectML" or "WebGPU".
 *
 * @since 3.0.0
 */
MLSHARED_EXPORT std::string_view inference_device_name(InferenceDevice device) noexcept;

//=============================================================================================================
/**
 * @param[in] name   A device name as inference_device_name() returns it, compared case-insensitively.
 * @return The device, or none for an unknown name.
 *
 * @since 3.0.0
 */
MLSHARED_EXPORT std::optional<InferenceDevice> inference_device_from_name(std::string_view name);

//=============================================================================================================
/**
 * @param[in] precision   A precision.
 * @return Its name: "float64", "float32", "float16", "bfloat16" or "int8".
 *
 * @since 3.0.0
 */
MLSHARED_EXPORT std::string_view model_precision_name(ModelPrecision precision) noexcept;

//=============================================================================================================
/**
 * @param[in] name   A precision name as model_precision_name() returns it, compared case-insensitively.
 * @return The precision, or none for an unknown name.
 *
 * @since 3.0.0
 */
MLSHARED_EXPORT std::optional<ModelPrecision> model_precision_from_name(std::string_view name);

//=============================================================================================================
/**
 * @brief A device a backend can run on, and whether the loaded runtime offers it.
 *
 * @snippet ex_ml/main.cpp model_variant_usage
 *
 * @since 3.0.0
 */
struct DeviceSupport
{
    InferenceDevice device = InferenceDevice::Cpu; /**< The device. */
    bool available = false;                        /**< Whether the loaded runtime offers it, probed when the backend registered. */
    std::string provider{};                        /**< The runtime's name for it, e.g. "CoreMLExecutionProvider". */
};

//=============================================================================================================
/**
 * The description an inference backend registers with InferenceBackendRegistry. Device availability is what the
 * loaded runtime offers (for ONNX Runtime, its execution providers); whether the hardware is present shows only
 * when a model loads, and the registry then falls back along the ranking, to the CPU last.
 *
 * @brief Name, version, formats, devices and capabilities of an inference backend.
 *
 * @snippet ex_ml/main.cpp model_variant_usage
 *
 * @since 3.0.0
 */
struct MLSHARED_EXPORT BackendDescription
{
    std::string name{};                       /**< Name, as InferenceModel::modelType() returns it (e.g. "onnx"). */
    std::string version{};                    /**< Version of the runtime (e.g. "1.31.0"). */
    std::vector<std::string> formats{};       /**< Model formats it reads, lower case (e.g. "onnx", "pte", "mnn"). */
    std::vector<std::string> extensions{};    /**< File extensions of these formats with the dot (e.g. ".onnx"). */
    std::vector<DeviceSupport> devices{};     /**< Devices it can run on; the CPU must be one of them and available. */
    std::vector<ModelPrecision> precisions{}; /**< Precisions it runs (Int8: quantised models). */
    bool dynamic_shapes = false;              /**< Dimensions the model leaves open are set per call. */
    bool streaming_state = false;             /**< Binds buffers once and carries state across runs (InferenceModel::bind()). */
    bool portable_files = false;              /**< One file runs on each of its devices (ONNX, MNN); false where the file
                                                   fixes its device when it is made (an ExecuTorch delegate). */

    //=========================================================================================================
    /**
     * @param[in] device   A device.
     * @return Whether the backend lists @p device as available.
     */
    [[nodiscard]] bool is_available(InferenceDevice device) const;

    //=========================================================================================================
    /**
     * @param[in] format   A format name, compared case-insensitively.
     * @return Whether the backend reads @p format.
     */
    [[nodiscard]] bool reads_format(std::string_view format) const;

    //=========================================================================================================
    /**
     * @param[in] extension   A file extension with the dot, compared case-insensitively.
     * @return Whether the backend claims files with @p extension.
     */
    [[nodiscard]] bool claims_extension(std::string_view extension) const;

    //=========================================================================================================
    /**
     * @param[in] precision   A precision.
     * @return Whether the backend runs models of @p precision.
     */
    [[nodiscard]] bool runs_precision(ModelPrecision precision) const;
};

} // namespace mne

#endif // ML_BACKEND_DESCRIPTION_H
