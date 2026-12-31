//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     speech_synthesis_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Offline noise vocoder and paired training-only control.
 */

#ifndef ML_DECODING_SPEECH_SYNTHESIS_P_H
#define ML_DECODING_SPEECH_SYNTHESIS_P_H

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <vector>

namespace mne::detail
{
/** Floating point, unclipped mono waveforms on the same clock, in full-scale units. @since 3.0.0 */
struct SpeechSynthesis
{
    std::vector<double> neural;
    std::vector<double> prior;
};

/**
 * Modulate independent unit-variance noise carriers with predicted RMS amplitudes (bands by frame)
 * and with the training means alone. Use identical carriers and gain in both conditions.
 * Interpolate from frame onsets and hold the final frame. The first output sample corresponds
 * to the first prediction. FIR pre-roll is synthetic noise, never audio from the recording.
 * @since 3.0.0
 */
inline std::optional<SpeechSynthesis> synthesize_speech(std::span<const std::vector<double>> amplitudes,
                                                        std::span<const double> prior, std::span<const double> edgesHz, int frameRateHz, int audioRateHz)
{
    if (amplitudes.size() < 2 || amplitudes.size() > 16 || prior.size() != amplitudes.size() ||
        edgesHz.size() != prior.size() + 1 || frameRateHz <= 0 ||
        (audioRateHz != 8000 && audioRateHz != 16000) || audioRateHz % frameRateHz != 0 ||
        !(edgesHz.front() > 0 && edgesHz.back() < audioRateHz / 2.0)) {
        return std::nullopt;
    }
    const auto stride = static_cast<std::size_t>(audioRateHz / frameRateHz);
    const auto frames = amplitudes.front().size();
    if (frames < 2 || frames > 65536 / stride) {
        return std::nullopt;
    }
    const auto samples = frames * stride;
    auto valid = [](double x) {
        return x >= 0.0 && std::isfinite(x);
    };
    SpeechSynthesis out{std::vector<double>(samples), std::vector<double>(samples)};
    constexpr int half = 63;
    constexpr int taps = 2 * half + 1;
    std::mt19937 generator(5489u);
    std::vector<double> noise(samples + taps - 1);
    for (std::size_t band = 0; band < prior.size(); ++band) {
        const auto& rms = amplitudes[band];
        if (rms.size() != frames || !std::ranges::all_of(rms, valid) || !valid(prior[band]) || !(edgesHz[band] < edgesHz[band + 1])) {
            return std::nullopt;
        }
        // Window the ideal bandpass impulse response, normalising by energy, not passband gain.
        constexpr double pi = std::numbers::pi;
        std::array<double, taps> filter{};
        const double low = edgesHz[band] * 2.0 / audioRateHz;
        const double high = edgesHz[band + 1] * 2.0 / audioRateHz;
        double energy = 0;
        for (int i = -half; i <= half; ++i) {
            const double x = i * pi;
            const double response = i == 0 ? high - low : (std::sin(high * x) - std::sin(low * x)) / x;
            const double value = response * (0.5 + 0.5 * std::cos(x / half));
            filter[i + half] = value;
            energy += value * value;
        }
        if (!(energy > 0)) {
            return std::nullopt;
        }
        const double norm = std::sqrt(energy);
        for (double& value : filter) {
            value /= norm;
        }
        for (double& value : noise) {
            value = (generator() & 1u) ? 1.0 : -1.0;
        }
        for (std::size_t t = 0; t < samples; ++t) {
            const auto frame = t / stride;
            const double alpha = static_cast<double>(t % stride) / stride;
            const double gain = std::lerp(rms[frame], rms[std::min(frame + 1, frames - 1)], alpha);
            double carrier = 0;
            for (std::size_t k = 0; k < filter.size(); ++k) {
                carrier += filter[k] * noise[t + k];
            }
            out.neural[t] += carrier * gain;
            out.prior[t] += carrier * prior[band];
            if (!std::isfinite(out.neural[t]) || !std::isfinite(out.prior[t])) {
                return std::nullopt;
            }
        }
    }
    return out;
}
} // namespace mne::detail

#endif // ML_DECODING_SPEECH_SYNTHESIS_P_H
