//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_ml_ubm_encoder.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    UniversalBrainEncoder on a closed-form stand-in of the exported encoder, in ONNX Runtime.
 *
 * data/ubm_test_encoder.onnx (data/make_ubm_test_encoder.py, 1.2 KB) has the I/O contract of an
 * encoder exported by scripts/ml/export_ubm_onnx.py, with a capacity of 4 channels, 3 features and tokens of width
 * 5, but computes, for channel c, 0.5-s step t and dimension k,
 *
 *     tokens[c * 16 + t, k] = m[c, t] a[k] + (p[c] B)[k] + sum over c' of (m[c', t] e[k] + ((p[c'] - u) D)[k])
 *
 * with m[c, t] the mean of samples 100 t to 100 t + 99 of channel c, p[c] its features and u = -0.1. The test
 * computes this in double precision and compares every token, index by index: a token of another channel, step
 * or window, a block of other samples, stale or wrong padding (the padding must be x = 0 and features u, which adds
 * nothing to the sum over channels) would fail. The tolerance 1e-5 covers float32 sums of 100 samples of magnitude
 * below 1 (measured below 1e-6). Then the refusals: files that are no encoder and inputs that do not fit.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/error.h>
#include <mne/ml/backends/onnx/onnx_backend.h>
#include <mne/ml/inference_tensor.h>
#include <mne/ml/model_variant.h>
#include <mne/ml/universal_brain_encoder.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

int g_failures = 0; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables): counted by CHECK

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (false)

// The model of data/make_ubm_test_encoder.py
constexpr std::int64_t kCapacity = 4;
constexpr std::int64_t kSamples = 1600;
constexpr std::int64_t kFeatures = 3;
constexpr std::int64_t kWidth = 5;
constexpr std::int64_t kSteps = 16;
constexpr std::array<double, 5> kA{1.0, -2.0, 0.5, 3.0, -0.25};
constexpr std::array<double, 5> kE{0.25, 0.0, -1.0, 0.5, 2.0};
constexpr std::array<double, 15> kB{0.5, -1.0, 2.0, 0.0, 1.5, -0.75, 0.25, 1.0, -2.0, 0.5, 1.25, 0.5, -0.5, 1.0, -1.0};
constexpr std::array<double, 15> kD{0.125, 0.0, -0.5, 1.0, 0.25, 0.0, 0.75, 0.25, -0.25, 0.5, -1.0, 0.5, 0.0, 0.375, -0.125};

constexpr double kTolerance = 1e-5;

std::string model_file(std::string_view name)
{
    return std::string(MNE_UBM_ENCODER_TEST_DATA "/") + std::string(name);
}

bool contains(const std::string& text, std::string_view part)
{
    return text.find(part) != std::string::npos;
}

/** @return Zeros of @p shape. */
InferenceTensor zeros(std::vector<std::int64_t> shape)
{
    std::int64_t count = 1;
    for (const std::int64_t dimension : shape) {
        count *= dimension;
    }
    return InferenceTensor(std::vector<float>(static_cast<std::size_t>(count), 0.0f), std::move(shape));
}

/** @return @p count values in [-1, 1) of a linear congruential generator started at @p seed. */
std::vector<float> pseudo_random(std::size_t count, std::uint32_t seed)
{
    std::vector<float> values(count);
    std::uint32_t state = seed;
    for (float& value : values) {
        state = state * 1664525U + 1013904223U;
        value = static_cast<float>(state >> 8U) / static_cast<float>(1U << 23U) - 1.0f;
    }
    return values;
}

/**
 * The tokens of the model for @p x (windows, channels, 1600) and @p positions (1 or windows, channels, 3), in double
 * precision, with the channels beyond @p x padded to the capacity as the encoder must: x 0, every feature u.
 */
std::vector<double> closed_form(const InferenceTensor& x, const InferenceTensor& positions)
{
    const std::int64_t windows = x.shape(0);
    const std::int64_t channels = x.shape(1);
    const double u = UniversalBrainEncoder::unknownFeature;
    std::vector<double> tokens(static_cast<std::size_t>(windows * channels * kSteps * kWidth));
    for (std::int64_t w = 0; w < windows; ++w) {
        const std::int64_t pw = positions.shape(0) == 1 ? 0 : w;
        // m[c, t] and p[c] of every channel of the capacity, padded
        std::vector<double> m(static_cast<std::size_t>(kCapacity * kSteps), 0.0);
        std::vector<double> p(static_cast<std::size_t>(kCapacity * kFeatures), u);
        for (std::int64_t c = 0; c < channels; ++c) {
            for (std::int64_t t = 0; t < kSteps; ++t) {
                double sum = 0.0;
                for (std::int64_t s = 0; s < 100; ++s) {
                    sum += x.data()[(w * channels + c) * kSamples + t * 100 + s];
                }
                m[static_cast<std::size_t>(c * kSteps + t)] = sum / 100.0;
            }
            for (std::int64_t f = 0; f < kFeatures; ++f) {
                p[static_cast<std::size_t>(c * kFeatures + f)] = positions.data()[(pw * channels + c) * kFeatures + f];
            }
        }
        for (std::int64_t c = 0; c < channels; ++c) {
            for (std::int64_t t = 0; t < kSteps; ++t) {
                for (std::int64_t k = 0; k < kWidth; ++k) {
                    double value = m[static_cast<std::size_t>(c * kSteps + t)] * kA[static_cast<std::size_t>(k)];
                    for (std::int64_t f = 0; f < kFeatures; ++f) {
                        value += p[static_cast<std::size_t>(c * kFeatures + f)] * kB[static_cast<std::size_t>(f * kWidth + k)];
                    }
                    for (std::int64_t o = 0; o < kCapacity; ++o) {
                        value += m[static_cast<std::size_t>(o * kSteps + t)] * kE[static_cast<std::size_t>(k)];
                        for (std::int64_t f = 0; f < kFeatures; ++f) {
                            value += (p[static_cast<std::size_t>(o * kFeatures + f)] - u) * kD[static_cast<std::size_t>(f * kWidth + k)];
                        }
                    }
                    tokens[static_cast<std::size_t>(((w * channels + c) * kSteps + t) * kWidth + k)] = value;
                }
            }
        }
    }
    return tokens;
}

/** @return The largest absolute difference of @p got (windows, channels * 16, 5) from the closed form; 1e300 for another shape. */
double error_to_closed_form(const InferenceTensor& got, const InferenceTensor& x, const InferenceTensor& positions)
{
    if (got.shape() != std::vector<std::int64_t>{x.shape(0), x.shape(1) * kSteps, kWidth}) {
        return 1e300;
    }
    const std::vector<double> expected = closed_form(x, positions);
    double error = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        error = std::max(error, std::abs(static_cast<double>(got.data()[i]) - expected[i]));
    }
    return error;
}

Expected<UniversalBrainEncoder> load(const std::string& file)
{
    const ModelVariant variant{.file = file, .format = "onnx", .backend = "", .device = InferenceDevice::Cpu, .precision = ModelPrecision::Float32};
    return UniversalBrainEncoder::load(std::span(&variant, 1));
}

//=============================================================================================================

void test_refusals()
{
    // A missing file is the registry's Io error; models whose ports are no encoder's are Format errors
    const auto missing = load(model_file("missing.onnx"));
    CHECK(!missing && missing.error().code == ErrorCode::Io && contains(missing.error().what(), "does not exist"));
    for (const char* name : {"ubm_wrong_names.onnx", "ubm_dynamic_channels.onnx"}) {
        const auto refused = load(model_file(name));
        CHECK(!refused && refused.error().code == ErrorCode::Format && contains(refused.error().what(), "is no exported Universal Brain Model encoder"));
    }
    const auto unfit = load(model_file("ubm_wrong_token_count.onnx"));
    CHECK(!unfit && unfit.error().code == ErrorCode::Format && contains(unfit.error().what(), "do not fit together"));
}

//=============================================================================================================

void test_encode(UniversalBrainEncoder& encoder)
{
    // The shapes are read from the model
    CHECK(encoder.channels() == kCapacity && encoder.samples() == kSamples && encoder.features() == kFeatures);
    CHECK(encoder.width() == kWidth && encoder.tokensPerChannel() == kSteps);
    CHECK(encoder.choice().backend == "onnx" && encoder.choice().device == InferenceDevice::Cpu && encoder.choice().variant == 0);
    // The export's metadata keys, and no other
    CHECK(encoder.metadata("mne_cpp.size") == "test" && encoder.metadata("mne_cpp.device") == "eeg");
    CHECK(encoder.metadata("mne_cpp.model") == "closed-form stand-in of the Universal Brain Model encoder");
    CHECK(encoder.metadata("test.not_kept").empty() && encoder.metadata("mne_cpp.weights").empty());

    // Full capacity, two windows with their own positions
    const InferenceTensor fullX(pseudo_random(static_cast<std::size_t>(2 * kCapacity * kSamples), 1U), {2, kCapacity, kSamples});
    const InferenceTensor fullPositions(pseudo_random(static_cast<std::size_t>(2 * kCapacity * kFeatures), 2U), {2, kCapacity, kFeatures});
    const auto full = encoder.encode(fullX, fullPositions);
    CHECK(full.has_value());
    const double fullError = full ? error_to_closed_form(*full, fullX, fullPositions) : 1e300;
    CHECK(fullError < kTolerance);

    // Two channels after four: the encoder pads channels 2 and 3 again (x 0, features u), so nothing of the previous
    // windows remains. Three windows share one set of positions; channel 1 has no position (every feature u).
    std::vector<float> features = pseudo_random(static_cast<std::size_t>(2 * kFeatures), 3U);
    std::fill(features.begin() + kFeatures, features.end(), UniversalBrainEncoder::unknownFeature);
    const InferenceTensor fewX(pseudo_random(static_cast<std::size_t>(3 * 2 * kSamples), 4U), {3, 2, kSamples});
    const InferenceTensor fewPositions(std::move(features), {1, 2, kFeatures});
    const auto few = encoder.encode(fewX, fewPositions);
    CHECK(few.has_value());
    const double fewError = few ? error_to_closed_form(*few, fewX, fewPositions) : 1e300;
    CHECK(fewError < kTolerance);

    // The same windows padded by the caller as in pretraining: the tokens of the two real channels are the same
    std::vector<float> paddedSamples(static_cast<std::size_t>(3 * kCapacity * kSamples), 0.0f);
    for (std::int64_t w = 0; w < 3; ++w) {
        std::copy_n(fewX.data() + w * 2 * kSamples, 2 * kSamples, paddedSamples.begin() + w * kCapacity * kSamples);
    }
    std::vector<float> paddedFeatures(static_cast<std::size_t>(kCapacity * kFeatures), UniversalBrainEncoder::unknownFeature);
    std::copy_n(fewPositions.data(), 2 * kFeatures, paddedFeatures.begin());
    const auto padded = encoder.encode(InferenceTensor(std::move(paddedSamples), {3, kCapacity, kSamples}), InferenceTensor(std::move(paddedFeatures), {1, kCapacity, kFeatures}));
    CHECK(padded && few && padded->shape() == (std::vector<std::int64_t>{3, kCapacity * kSteps, kWidth}));
    double paddingError = 1e300;
    if (padded && few) {
        paddingError = 0.0;
        for (std::int64_t w = 0; w < 3; ++w) {
            for (std::int64_t i = 0; i < 2 * kSteps * kWidth; ++i) {
                paddingError = std::max(paddingError, static_cast<double>(std::abs(padded->data()[w * kCapacity * kSteps * kWidth + i] - few->data()[w * 2 * kSteps * kWidth + i])));
            }
        }
    }
    CHECK(paddingError < kTolerance);
    std::printf("max |tokens - closed form|: %.2e (4 channels), %.2e (2 channels, padded); padded by the caller: %.2e\n", fullError, fewError, paddingError);

    // The window in the bound buffers runs again
    CHECK(encoder.run());

    // Inputs that do not fit the model
    auto refused = [&encoder](std::vector<std::int64_t> xShape, std::vector<std::int64_t> positionShape) {
        const auto result = encoder.encode(zeros(std::move(xShape)), zeros(std::move(positionShape)));
        return !result && result.error().code == ErrorCode::InvalidArgument;
    };
    CHECK(refused({kCapacity, kSamples}, {1, kCapacity, kFeatures}));            // no window dimension
    CHECK(refused({1, kCapacity + 1, kSamples}, {1, kCapacity + 1, kFeatures})); // more channels than the capacity
    CHECK(refused({1, 0, kSamples}, {1, 0, kFeatures}));                         // no channel
    CHECK(refused({1, 2, kSamples - 1}, {1, 2, kFeatures}));                     // another window length
    CHECK(refused({1, 2, kSamples}, {1, 2, kFeatures + 1}));                     // another feature count
    CHECK(refused({1, 2, kSamples}, {1, 3, kFeatures}));                         // positions of other channels
    CHECK(refused({3, 2, kSamples}, {2, 2, kFeatures}));                         // positions of other windows
    const auto oneChannel = encoder.encode(zeros({1, 1, kSamples}), zeros({1, 1, kFeatures}));
    CHECK(oneChannel.has_value() && oneChannel->shape() == (std::vector<std::int64_t>{1, kSteps, kWidth}));
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main()
{
    CHECK(register_onnx_backend());
    test_refusals();
    auto loaded = load(model_file("ubm_test_encoder.onnx"));
    CHECK(loaded.has_value());
    if (!loaded) {
        std::fprintf(stderr, "%s\n", loaded.error().what());
        return 1;
    }
    // A moved encoder keeps the bound buffers it encodes into
    UniversalBrainEncoder moved(std::move(*loaded));
    auto other = load(model_file("ubm_test_encoder.onnx"));
    CHECK(other.has_value());
    if (other) {
        *other = std::move(moved);
        test_encode(*other);
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("All checks passed\n");
    return 0;
}
