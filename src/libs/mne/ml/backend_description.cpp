//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     backend_description.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Definition of BackendDescription and the names of devices and precisions.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "backend_description.h"
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATIC FUNCTIONS
//=============================================================================================================

namespace
{

constexpr std::array<std::pair<InferenceDevice, std::string_view>, 8> kDevices{{
    {InferenceDevice::Cpu, "CPU"},
    {InferenceDevice::Cuda, "CUDA"},
    {InferenceDevice::TensorRt, "TensorRT"},
    {InferenceDevice::CoreMl, "CoreML"},
    {InferenceDevice::Metal, "Metal"},
    {InferenceDevice::Vulkan, "Vulkan"},
    {InferenceDevice::DirectMl, "DirectML"},
    {InferenceDevice::WebGpu, "WebGPU"},
}};

constexpr std::array<std::pair<ModelPrecision, std::string_view>, 5> kPrecisions{{
    {ModelPrecision::Float64, "float64"},
    {ModelPrecision::Float32, "float32"},
    {ModelPrecision::Float16, "float16"},
    {ModelPrecision::BFloat16, "bfloat16"},
    {ModelPrecision::Int8, "int8"},
}};

template<class Value, std::size_t N>
std::string_view name_of(const std::array<std::pair<Value, std::string_view>, N>& table, Value value) noexcept
{
    const auto it = std::ranges::find(table, value, &std::pair<Value, std::string_view>::first);
    return it != table.end() ? it->second : std::string_view{};
}

template<class Value, std::size_t N>
std::optional<Value> value_of(const std::array<std::pair<Value, std::string_view>, N>& table, std::string_view name)
{
    const auto it = std::ranges::find_if(table, [name](const auto& entry) { return iequals(entry.second, name); });
    if (it == table.end()) {
        return std::nullopt;
    }
    return it->first;
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

std::string_view mne::inference_device_name(InferenceDevice device) noexcept
{
    return name_of(kDevices, device);
}

//=============================================================================================================

std::optional<InferenceDevice> mne::inference_device_from_name(std::string_view name)
{
    return value_of(kDevices, name);
}

//=============================================================================================================

std::string_view mne::model_precision_name(ModelPrecision precision) noexcept
{
    return name_of(kPrecisions, precision);
}

//=============================================================================================================

std::optional<ModelPrecision> mne::model_precision_from_name(std::string_view name)
{
    return value_of(kPrecisions, name);
}

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

bool BackendDescription::is_available(InferenceDevice device) const
{
    return std::ranges::any_of(devices, [device](const DeviceSupport& support) { return support.device == device && support.available; });
}

//=============================================================================================================

bool BackendDescription::reads_format(std::string_view format) const
{
    return std::ranges::any_of(formats, [format](const std::string& f) { return iequals(f, format); });
}

//=============================================================================================================

bool BackendDescription::claims_extension(std::string_view extension) const
{
    return std::ranges::any_of(extensions, [extension](const std::string& e) { return iequals(e, extension); });
}

//=============================================================================================================

bool BackendDescription::runs_precision(ModelPrecision precision) const
{
    return std::ranges::find(precisions, precision) != precisions.end();
}
