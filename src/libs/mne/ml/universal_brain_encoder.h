//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     universal_brain_encoder.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    UniversalBrainEncoder: the encoder of the Universal Brain Model on any inference backend of mne_ml.
 *
 * Meta FAIR's Universal Brain Model (UBM) encodes 8-s windows of EEG or MEG, prepared by UniversalBrainPreprocessor
 * of mne_dsp, into one token per channel and 0.5 s. The exported encoder (scripts/ml/export_ubm_onnx.py) has fixed
 * shapes: batch 1, a channel capacity (EEG 129, MEG 306, the channel counts of pretraining) and 1600 samples. A
 * recording with fewer channels is padded as in pretraining: samples 0 and every feature -0.1, which the model treats
 * as no channel (no token, no attention, tokens 0), so the tokens of the real channels equal those of the unpadded
 * input of the reference implementation.
 */

#ifndef ML_UNIVERSAL_BRAIN_ENCODER_H
#define ML_UNIVERSAL_BRAIN_ENCODER_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "bound_inference.h"
#include "inference_tensor.h"
#include "ml_global.h"
#include "model_variant.h"
#include <mne/base/error.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <map>
#include <memory>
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
 * Loads an exported encoder of the Universal Brain Model through InferenceBackendRegistry (the best variant for the
 * hardware, the CPU as fallback), binds its inputs and output once (InferenceModel::bind()) and encodes windows one
 * at a time. The model has the inputs @c x (1, channels, samples) and @c channel_positions (1, channels, features)
 * and the output @c tokens (1, channels * samples / 100, width), all float32 with fixed shapes.
 *
 * Tokens are channel-major: token c * tokensPerChannel() + t is channel c (in the order of the input) in the t-th
 * 0.5 s of the window.
 *
 * @brief The encoder of the Universal Brain Model, on any inference backend.
 *
 * @snippet ex_ubm_encoder/main.cpp universal_brain_encoder_usage
 *
 * @since 3.0.0
 */
class MLSHARED_EXPORT UniversalBrainEncoder
{
public:
    /** Samples of one token of a channel, 0.5 s at 200 Hz. @since 3.0.0 */
    static constexpr std::int64_t tokenSamples = 100;

    /** Feature value of a channel without a position, and of the padding (NeuralSet's INVALID_VALUE). @since 3.0.0 */
    static constexpr float unknownFeature = -0.1f;

    //=========================================================================================================
    /**
     * Loads the best variant of an exported encoder and binds its buffers.
     *
     * @param[in] variants      The variants of the encoder (files of the same model for different backends or devices).
     * @param[in] preferences   Order of devices and backends.
     * @param[in] placement     Threads of the operators.
     *
     * @return The encoder, or the Error of InferenceBackendRegistry::load() or InferenceModel::bind(), or
     *         ErrorCode::Format if the model's inputs and output are not those of an exported encoder.
     *
     * @since 3.0.0
     */
    [[nodiscard]] static Expected<UniversalBrainEncoder> load(std::span<const ModelVariant> variants,
                                                              const VariantPreferences& preferences = {},
                                                              const InferencePlacement& placement = {});

    UniversalBrainEncoder(UniversalBrainEncoder&& other) noexcept;
    UniversalBrainEncoder& operator=(UniversalBrainEncoder&& other) noexcept;
    UniversalBrainEncoder(const UniversalBrainEncoder&) = delete;
    UniversalBrainEncoder& operator=(const UniversalBrainEncoder&) = delete;
    ~UniversalBrainEncoder();

    //=========================================================================================================
    /**
     * Encodes windows one at a time.
     *
     * @param[in] x                  (windows, channels, samples()): UniversalBrainRecording::windows().
     * @param[in] channelPositions   (windows, channels, features()) or (1, channels, features()):
     *                               UniversalBrainRecording::channelPositions().
     *
     * @return The tokens (windows, channels * tokensPerChannel(), width()), or ErrorCode::InvalidArgument for shapes
     *         that do not fit the model (more channels than channels(), another window length or feature count),
     *         ErrorCode::Format if the backend fails to run.
     *
     * @since 3.0.0
     */
    [[nodiscard]] Expected<InferenceTensor> encode(const InferenceTensor& x, const InferenceTensor& channelPositions);

    //=========================================================================================================
    /**
     * Encodes the window in the bound buffers again, for timing: the run of encode() without copies.
     *
     * @return Whether the backend ran.
     *
     * @since 3.0.0
     */
    [[nodiscard]] bool run();

    /** @return The channel capacity of the model; fewer channels are padded. @since 3.0.0 */
    [[nodiscard]] std::int64_t channels() const noexcept;

    /** @return Samples of a window (1600: 8 s at 200 Hz). @since 3.0.0 */
    [[nodiscard]] std::int64_t samples() const noexcept;

    /** @return Features of a channel: 3 (EEG position) or 8 (MEG position, direction, type). @since 3.0.0 */
    [[nodiscard]] std::int64_t features() const noexcept;

    /** @return Width of a token (128 for xtiny to 768 for base). @since 3.0.0 */
    [[nodiscard]] std::int64_t width() const noexcept;

    /** @return Tokens of a channel per window: samples() / tokenSamples. @since 3.0.0 */
    [[nodiscard]] std::int64_t tokensPerChannel() const noexcept;

    /** @return The variant that runs, its backend and device, and why. @since 3.0.0 */
    [[nodiscard]] const VariantChoice& choice() const noexcept;

    //=========================================================================================================
    /**
     * @param[in] key   A metadata key the export writes (mne_cpp.size, mne_cpp.device, mne_cpp.weights,
     *                  mne_cpp.weights_licence, mne_cpp.attribution).
     *
     * @return Its value in the model file, or an empty string.
     *
     * @since 3.0.0
     */
    [[nodiscard]] std::string metadata(const std::string& key) const;

private:
    UniversalBrainEncoder() = default;

    std::unique_ptr<BoundInference> m_bound;       /**< The model with the buffers below bound. */
    VariantChoice m_choice;                        /**< What runs it. */
    std::map<std::string, std::string> m_metadata; /**< The export's metadata. */
    std::vector<float> m_x;                        /**< Bound input x, (1, channels, samples). */
    std::vector<float> m_positions;                /**< Bound input channel_positions, (1, channels, features). */
    std::vector<float> m_tokens;                   /**< Bound output tokens, (1, channels * tokens per channel, width). */
    std::int64_t m_channels = 0;                   /**< Channel capacity. */
    std::int64_t m_samples = 0;                    /**< Samples of a window. */
    std::int64_t m_features = 0;                   /**< Features of a channel. */
    std::int64_t m_width = 0;                      /**< Width of a token. */
};

} // namespace mne

#endif // ML_UNIVERSAL_BRAIN_ENCODER_H
