//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     speech_audio_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Clock-aligned speech energy from local mono PCM recordings.
 */

#ifndef ML_DECODING_SPEECH_AUDIO_P_H
#define ML_DECODING_SPEECH_AUDIO_P_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/error.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace mne::detail
{
/** A measured boundary in original sensor samples and zero-based mono PCM frames. @since 3.0.0 */
struct AudioBoundary
{
    std::int64_t sample;
    std::size_t frame;
};

/** RMS in fractions of full scale and clock drift, positive when the audio clock runs fast. @since 3.0.0 */
struct AlignedAudio
{
    std::vector<double> rms;
    double driftPpm = 0;
    double peakAbsoluteDriftPpm = 0;
};

/**
 * Piecewise affine alignment from independently measured boundaries. Treat each PCM16LE
 * value as constant until its next boundary. Integrate its square with exact fractional
 * weights before taking one RMS per sensor interval. No extrapolation or FFT padding.
 * @since 3.0.0
 */
inline Expected<AlignedAudio> align_speech_audio(std::span<const std::byte> pcm, std::span<const AudioBoundary> anchors,
                                                 std::int64_t begin, std::size_t count, double sensorRate, int audioRate, double maxDriftPpm)
{
    if (begin < 0 || count < 2 || count > 16384 || begin > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(count) ||
        !(sensorRate > 0 && sensorRate <= audioRate) || audioRate < 1000 || audioRate > 384000 ||
        !(maxDriftPpm >= 0 && maxDriftPpm <= 10000) || pcm.empty() || pcm.size() % 2 || pcm.size() > 16 * 1024 * 1024) {
        return fail(ErrorCode::InvalidArgument, "Check mono signed PCM16LE, sensor rate, 1000–384000 Hz audio rate, duration and drift bound (0–10000 ppm)");
    }
    const auto end = begin + static_cast<std::int64_t>(count);
    if (anchors.size() < 2 || anchors.size() > count + 1 || anchors.front().sample != begin || anchors.back().sample != end) {
        return fail(ErrorCode::InvalidArgument, "Anchor the first and exclusive end boundaries at sensor samples {} and {}", begin, end);
    }
    const auto drift = [&](AudioBoundary a, AudioBoundary b) {
        const double nominal = static_cast<double>(b.sample - a.sample) * audioRate;
        return (static_cast<double>(b.frame - a.frame) * sensorRate - nominal) / nominal * 1e6;
    };
    AlignedAudio out;
    out.rms.reserve(count);
    for (std::size_t i = 1; i < anchors.size(); ++i) {
        const auto a = anchors[i - 1], b = anchors[i];
        if (b.sample <= a.sample || b.sample > end || b.frame <= a.frame || b.frame > pcm.size() / 2) {
            return fail(ErrorCode::InvalidArgument, "Use strictly increasing sensor and audio boundaries inside their blocks (anchor {})", i);
        }
        const double ppm = drift(a, b);
        if (std::abs(ppm) > maxDriftPpm) {
            return fail(ErrorCode::InvalidArgument, "Audio drift {:+.6g} ppm exceeds the bound of {} ppm between sensor samples {} and {}. Check anchors, rates and gaps", ppm, maxDriftPpm, a.sample, b.sample);
        }
        out.peakAbsoluteDriftPpm = std::max(out.peakAbsoluteDriftPpm, std::abs(ppm));
        // Work in units of 1 / span PCM frames. With at most 2^23 frames, the
        // accumulated square (<= 2^30) times the integer weights fits uint64_t.
        const auto span = static_cast<std::uint64_t>(b.sample - a.sample);
        const auto step = static_cast<std::uint64_t>(b.frame - a.frame);
        std::uint64_t left = 0;
        for (std::uint64_t t = 0; t < span; ++t) {
            const auto right = left + step;
            std::uint64_t sum = 0;
            while (left < right) {
                const auto frame = left / span;
                const auto stop = std::min(right, (frame + 1) * span);
                const auto index = 2 * (a.frame + static_cast<std::size_t>(frame));
                const int code = std::to_integer<int>(pcm[index]) + 256 * std::to_integer<int>(pcm[index + 1]);
                const int sample = code >= 32768 ? code - 65536 : code;
                sum += static_cast<std::uint64_t>(sample * sample) * (stop - left);
                left = stop;
            }
            out.rms.push_back(std::sqrt(static_cast<double>(sum) / step) / 32768.0);
        }
    }
    out.driftPpm = drift(anchors.front(), anchors.back());
    return out;
}
} // namespace mne::detail

#endif // ML_DECODING_SPEECH_AUDIO_P_H
