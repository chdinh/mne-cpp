//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     universal_brain_encoder.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    UniversalBrainEncoder definitions.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "universal_brain_encoder.h"
#include "inference_backend_registry.h"
#include "inference_model.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cstddef>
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

/** The metadata keys of scripts/ml/export_ubm_onnx.py that the encoder keeps. */
constexpr std::array<const char*, 9> kMetadataKeys{"mne_cpp.model", "mne_cpp.size", "mne_cpp.device",
                                                   "mne_cpp.weights", "mne_cpp.weights_licence", "mne_cpp.weights_sha256",
                                                   "mne_cpp.attribution", "mne_cpp.code_licence", "mne_cpp.exporter"};

/** @return The port named @p name, or nullptr. */
const TensorPort* find_port(const std::vector<TensorPort>& ports, const std::string& name)
{
    const auto port = std::ranges::find(ports, name, &TensorPort::name);
    return port == ports.end() ? nullptr : &*port;
}

/** @return Whether @p port is float32 of rank 3, batch 1, every dimension fixed and positive. */
bool fixed_batch_one(const TensorPort* port)
{
    return port != nullptr && port->element == TensorElement::Float32 && port->shape.size() == 3 && port->shape[0] == 1 && std::ranges::all_of(port->shape, [](std::int64_t dimension) { return dimension > 0; });
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Expected<UniversalBrainEncoder> UniversalBrainEncoder::load(std::span<const ModelVariant> variants,
                                                            const VariantPreferences& preferences,
                                                            const InferencePlacement& placement)
{
    auto loaded = InferenceBackendRegistry::instance().load(variants, preferences);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    const InferenceModel& model = *loaded->model;
    const std::string& file = variants[loaded->choice.variant].file;
    const std::vector<TensorPort> inputs = model.input_ports();
    const std::vector<TensorPort> outputs = model.output_ports();
    const TensorPort* x = find_port(inputs, "x");
    const TensorPort* positions = find_port(inputs, "channel_positions");
    const TensorPort* tokens = find_port(outputs, "tokens");
    if (inputs.size() != 2 || !fixed_batch_one(x) || !fixed_batch_one(positions) || !fixed_batch_one(tokens)) {
        return fail(ErrorCode::Format,
                    "{} is no exported Universal Brain Model encoder: it needs the float32 inputs x and channel_positions "
                    "and the output tokens, of batch 1 and fixed shapes",
                    file);
    }
    UniversalBrainEncoder encoder;
    encoder.m_channels = x->shape[1];
    encoder.m_samples = x->shape[2];
    encoder.m_features = positions->shape[2];
    encoder.m_width = tokens->shape[2];
    if (positions->shape[1] != encoder.m_channels || encoder.m_samples % tokenSamples != 0 || tokens->shape[1] != encoder.m_channels * encoder.tokensPerChannel()) {
        return fail(ErrorCode::Format, "{}: the shapes of x, channel_positions and tokens do not fit together", file);
    }
    for (const char* key : kMetadataKeys) {
        if (std::string value = model.metadata(key); !value.empty()) {
            encoder.m_metadata.emplace(key, std::move(value));
        }
    }
    encoder.m_x.assign(static_cast<std::size_t>(encoder.m_channels * encoder.m_samples), 0.0f);
    encoder.m_positions.assign(static_cast<std::size_t>(encoder.m_channels * encoder.m_features), unknownFeature);
    encoder.m_tokens.assign(static_cast<std::size_t>(tokens->shape[1] * encoder.m_width), 0.0f);
    const std::array<TensorBinding, 2> inputBindings{
        TensorBinding{.name = "x", .shape = x->shape, .element = TensorElement::Float32, .data = encoder.m_x.data()},
        TensorBinding{.name = "channel_positions", .shape = positions->shape, .element = TensorElement::Float32, .data = encoder.m_positions.data()}};
    const std::array<TensorBinding, 1> outputBindings{
        TensorBinding{.name = "tokens", .shape = tokens->shape, .element = TensorElement::Float32, .data = encoder.m_tokens.data()}};
    auto bound = model.bind(inputBindings, outputBindings, placement);
    if (!bound) {
        return std::unexpected(bound.error());
    }
    encoder.m_bound = std::move(*bound);
    encoder.m_choice = std::move(loaded->choice);
    return encoder;
}

//=============================================================================================================

UniversalBrainEncoder::UniversalBrainEncoder(UniversalBrainEncoder&& other) noexcept = default;

//=============================================================================================================

UniversalBrainEncoder& UniversalBrainEncoder::operator=(UniversalBrainEncoder&& other) noexcept = default;

//=============================================================================================================

UniversalBrainEncoder::~UniversalBrainEncoder() = default;

//=============================================================================================================

Expected<InferenceTensor> UniversalBrainEncoder::encode(const InferenceTensor& x, const InferenceTensor& channelPositions)
{
    if (x.ndim() != 3 || channelPositions.ndim() != 3) {
        return fail(ErrorCode::InvalidArgument, "x and channel_positions must have 3 dimensions (windows, channels, ...)");
    }
    const std::int64_t windows = x.shape(0);
    const std::int64_t channels = x.shape(1);
    if (channels < 1 || channels > m_channels) {
        return fail(ErrorCode::InvalidArgument, "{} channels; the encoder takes 1 to {}", channels, m_channels);
    }
    if (x.shape(2) != m_samples) {
        return fail(ErrorCode::InvalidArgument, "windows of {} samples; the encoder takes {}", x.shape(2), m_samples);
    }
    if (channelPositions.shape(1) != channels || channelPositions.shape(2) != m_features || (channelPositions.shape(0) != windows && channelPositions.shape(0) != 1)) {
        return fail(ErrorCode::InvalidArgument, "channel_positions must be ({} or 1, {}, {})", windows, channels, m_features);
    }
    const std::int64_t validTokens = channels * tokensPerChannel();
    std::vector<float> result(static_cast<std::size_t>(windows * validTokens * m_width));
    const std::size_t xCount = static_cast<std::size_t>(channels * m_samples);
    const std::size_t positionCount = static_cast<std::size_t>(channels * m_features);
    const std::size_t tokenCount = static_cast<std::size_t>(validTokens * m_width);
    std::fill(m_x.begin() + static_cast<std::ptrdiff_t>(xCount), m_x.end(), 0.0f);
    std::fill(m_positions.begin() + static_cast<std::ptrdiff_t>(positionCount), m_positions.end(), unknownFeature);
    for (std::int64_t w = 0; w < windows; ++w) {
        const float* window = x.data() + static_cast<std::size_t>(w) * xCount;
        const float* features = channelPositions.data() + (channelPositions.shape(0) == 1 ? 0 : static_cast<std::size_t>(w) * positionCount);
        std::copy_n(window, xCount, m_x.begin());
        std::copy_n(features, positionCount, m_positions.begin());
        if (!m_bound->run()) {
            return fail(ErrorCode::Format, "the {} backend failed to encode window {}", m_choice.backend, w);
        }
        std::copy_n(m_tokens.begin(), tokenCount, result.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(w) * tokenCount));
    }
    return InferenceTensor(std::move(result), {windows, validTokens, m_width});
}

//=============================================================================================================

bool UniversalBrainEncoder::run()
{
    return m_bound->run();
}

//=============================================================================================================

std::int64_t UniversalBrainEncoder::channels() const noexcept
{
    return m_channels;
}

//=============================================================================================================

std::int64_t UniversalBrainEncoder::samples() const noexcept
{
    return m_samples;
}

//=============================================================================================================

std::int64_t UniversalBrainEncoder::features() const noexcept
{
    return m_features;
}

//=============================================================================================================

std::int64_t UniversalBrainEncoder::width() const noexcept
{
    return m_width;
}

//=============================================================================================================

std::int64_t UniversalBrainEncoder::tokensPerChannel() const noexcept
{
    return m_samples / tokenSamples;
}

//=============================================================================================================

const VariantChoice& UniversalBrainEncoder::choice() const noexcept
{
    return m_choice;
}

//=============================================================================================================

std::string UniversalBrainEncoder::metadata(const std::string& key) const
{
    const auto value = m_metadata.find(key);
    return value == m_metadata.end() ? std::string() : value->second;
}
