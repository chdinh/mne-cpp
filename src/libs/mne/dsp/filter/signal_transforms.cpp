//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     signal_transforms.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Definition of detrend(), savgol_filter(), apply_hilbert(), hilbert_envelope() and next_fast_len().
 *
 * Adapted from mne/filter.py of MNE-Python and scipy.signal (detrend, savgol_coeffs, savgol_filter, hilbert)
 * (BSD-3-Clause).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "signal_transforms.h"
#include <mne/math/linalg.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <unsupported/Eigen/FFT>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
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

// Reuse the two FFT buffers across rows, including when only the envelope is requested.
template<typename T, typename Project>
Expected<Matrix<T>> hilbert_rows(MatrixView<const double> data, std::ptrdiff_t nFft, Project project)
{
    const auto n = data.extent(1);
    const auto length = nFft == 0 ? next_fast_len(static_cast<std::ptrdiff_t>(n)) : nFft;
    if (length < 0 || static_cast<std::size_t>(length) < n || length > std::numeric_limits<int>::max()) {
        return fail(ErrorCode::InvalidArgument, "apply_hilbert: invalid FFT length {} for {} samples", length, n);
    }
    Matrix<T> out(data.extent(0), n);
    if (n == 0 || data.extent(0) == 0) {
        return out;
    }
    if (length == 1) {
        for (std::size_t r = 0; r < data.extent(0); ++r) {
            out[r, 0] = project(std::complex<double>{data[r, 0], 0});
        }
        return out;
    }
    const auto size = static_cast<std::size_t>(length);
    Eigen::FFT<double> fft;
    std::vector<std::complex<double>> time(size), spectrum(size);
    for (std::size_t r = 0; r < data.extent(0); ++r) {
        for (std::size_t i = 0; i < n; ++i) {
            time[i] = data[r, i];
        }
        std::fill(time.begin() + static_cast<std::ptrdiff_t>(n), time.end(), 0.0);
        fft.fwd(spectrum.data(), time.data(), length);
        // Keep DC and (only at even lengths) Nyquist. Double positive frequencies.
        for (std::size_t k = 1; k < (size + 1) / 2; ++k) {
            spectrum[k] *= 2.0;
        }
        std::fill(spectrum.begin() + length / 2 + 1, spectrum.end(), 0.0);
        fft.inv(time.data(), spectrum.data(), length);
        for (std::size_t i = 0; i < n; ++i) {
            out[r, i] = project(time[i]);
        }
    }
    return out;
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

Expected<Matrix<double>> mne::detrend(MatrixView<const double> data, int order)
{
    if (order != 0 && order != 1) {
        return fail(ErrorCode::InvalidArgument, "detrend: order {} (0 or 1)", order);
    }
    const auto n = data.extent(1);
    Matrix<double> out(data.extent(0), n);
    if (n == 0) {
        return out;
    }
    // With a centred time axis the intercept is the mean and sum(t^2) = n (n^2 - 1) / 12.
    const double count = static_cast<double>(n);
    const double centre = (count - 1.0) / 2.0;
    const double scale = order == 1 && n > 1 ? 12.0 / (count * (count * count - 1.0)) : 0.0;
    for (std::size_t r = 0; r < data.extent(0); ++r) {
        double mean = 0;
        double moment = 0;
        const double offset = data[r, 0];
        for (std::size_t i = 0; i < n; ++i) {
            const double value = data[r, i] - offset;
            mean += value;
            if (order == 1) {
                moment += value * (static_cast<double>(i) - centre);
            }
        }
        mean /= count;
        const double slope = moment * scale;
        for (std::size_t i = 0; i < n; ++i) {
            out[r, i] = (data[r, i] - offset) - mean - slope * (static_cast<double>(i) - centre);
        }
    }
    return out;
}

//=============================================================================================================

Expected<Matrix<double>> mne::savgol_filter(MatrixView<const double> data, double sfreq, double h_freq)
{
    if (!std::isfinite(sfreq) || !(h_freq > 0.0 && h_freq < sfreq / 2.0)) {
        return fail(ErrorCode::InvalidArgument, "savgol_filter: h_freq {} Hz (0 < h_freq < {} Hz)", h_freq, sfreq / 2.0);
    }
    constexpr std::size_t terms = 6;
    const double rounded = std::nearbyint(sfreq / h_freq);
    if (rounded > std::numeric_limits<int>::max()) {
        return fail(ErrorCode::InvalidArgument, "savgol_filter: window too long, increase h_freq");
    }
    const auto half = static_cast<std::size_t>(rounded) / 2;
    const auto window = half * 2 + 1;
    const auto n = data.extent(1);
    if (window < terms || n < window) {
        return fail(ErrorCode::InvalidArgument, "savgol_filter: need a window of 7 to {} samples, got {}", n, window);
    }
    // Fit on [-1, 1] to condition the Vandermonde matrix. The same inverse gives the
    // middle weights (constant coefficient) and the two interpolated ends of every trace.
    const auto x = [half](std::size_t j) {
        return static_cast<double>(j) / static_cast<double>(half) - 1.0;
    };
    Matrix<double> basis(window, terms);
    for (std::size_t j = 0; j < window; ++j) {
        double power = 1;
        for (std::size_t k = 0; k < terms; ++k) {
            basis[j, k] = power;
            power *= x(j);
        }
    }
    const auto inverse = Linalg::pinv(basis);
    Matrix<double> out(data.extent(0), n);
    for (std::size_t r = 0; r < data.extent(0); ++r) {
        for (std::size_t i = half; i < n - half; ++i) {
            double value = 0;
            for (std::size_t j = 0; j < window; ++j) {
                value += data[r, i - half + j] * inverse[0, j];
            }
            out[r, i] = value;
        }
        for (bool right : {false, true}) {
            const auto start = right ? n - window : 0;
            std::array<double, terms> coeff{};
            for (std::size_t j = 0; j < window; ++j) {
                for (std::size_t k = 0; k < terms; ++k) {
                    coeff[k] += inverse[k, j] * data[r, start + j];
                }
            }
            for (std::size_t i = 0; i < half; ++i) {
                const auto j = right ? window - half + i : i;
                double value = 0;
                for (std::size_t k = terms; k-- > 0;) {
                    value = value * x(j) + coeff[k];
                }
                out[r, start + j] = value;
            }
        }
    }
    return out;
}

//=============================================================================================================

Expected<Matrix<std::complex<double>>> mne::apply_hilbert(MatrixView<const double> data, std::ptrdiff_t n_fft)
{
    return hilbert_rows<std::complex<double>>(data, n_fft, [](auto z) { return z; });
}

//=============================================================================================================

Expected<Matrix<double>> mne::hilbert_envelope(MatrixView<const double> data, std::ptrdiff_t n_fft)
{
    return hilbert_rows<double>(data, n_fft, [](auto z) { return std::abs(z); });
}

//=============================================================================================================

std::ptrdiff_t mne::next_fast_len(std::ptrdiff_t target)
{
    if (target <= 6) {
        return std::max<std::ptrdiff_t>(0, target);
    }
    constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max();
    std::ptrdiff_t best = 0;
    for (std::ptrdiff_t p5 = 1;; p5 *= 5) {
        for (auto p35 = p5;; p35 *= 3) {
            auto candidate = p35;
            while (candidate < target && candidate <= limit / 2) {
                candidate *= 2;
            }
            if (candidate >= target && (!best || candidate < best)) {
                best = candidate;
            }
            if (p35 >= target || p35 > limit / 3) {
                break;
            }
        }
        if (p5 >= target || p5 > limit / 5) {
            break;
        }
    }
    return best;
}
