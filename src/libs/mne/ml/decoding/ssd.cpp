//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     ssd.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Implementation of the Spatio-Spectral Decomposition narrowband enhancer.
 *
 * Internally band-passes the input continuous data twice — once for the
 * signal band and once for the surrounding reference band — with a zero-phase
 * windowed-sinc FIR (forward + reverse pass), computes the two
 * covariance matrices, shrinks the noise covariance towards a scaled
 * identity by @c regParam, and solves the generalised eigenproblem
 * @f$\Sigma_s w = \lambda \Sigma_n w@f$ via @c mne::linalg::generalized_eigh. The leading @c n_components
 * eigenvectors are stored as filters; their covariance-weighted sensor maps are
 * stored as patterns and the eigenvalues themselves are kept verbatim
 * as the per-component signal-band-to-noise-band power ratio that the
 * caller uses to decide on the effective rank.
 *
 * @ref SSD::transform returns the projection of the input
 * into the (lower-dimensional) signal subspace, while
 * @ref SSD::apply performs the low-rank back-projection
 * @f$X_{\text{clean}} = A_{:,1:k} W_{1:k,:} X@f$ to produce a sensor-
 * space denoised reconstruction with the broadband background
 * suppressed but the narrowband oscillation of interest preserved.
 * The bandpass kernel is generated on the fly per call: this trades a
 * negligible amount of compute for the freedom to reuse the same fitted
 * model with different sampling rates downstream.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "ssd.h"
#include <mne/math/linalg_kernels.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <numbers>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;


//=============================================================================================================

SSD::SSD(int nComponents, double regParam)
: m_nComponents(nComponents)
, m_regParam(regParam)
{
}

//=============================================================================================================

void SSD::fit(MatrixView<const double> data,
              double sfreq,
              double signalLow, double signalHigh,
              double noiseLow, double noiseHigh)
{
    const auto channels = data.extent(0);
    const auto samples = data.extent(1);
    if (!(0.0 < noiseLow && noiseLow <= signalLow && signalLow < signalHigh && signalHigh <= noiseHigh &&
          noiseHigh < sfreq / 2.0 && std::isfinite(sfreq))) {
        throw std::invalid_argument("SSD::fit: require 0 < noiseLow <= signalLow < signalHigh <= noiseHigh < Nyquist");
    }
    if (channels < 2 || samples < 2 || m_nComponents <= 0 || !std::isfinite(m_regParam) || m_regParam < 0.0) {
        throw std::invalid_argument("SSD::fit: require at least two channels and samples, positive component count and nonnegative regularization");
    }
    const auto count = std::min(static_cast<std::size_t>(m_nComponents), channels);
    Matrix<double> centered(channels, samples);
    for (std::size_t row = 0; row < channels; ++row) {
        double mean = 0.0;
        for (std::size_t t = 0; t < samples; ++t) {
            mean += data[row, t];
        }
        if (!std::isfinite(mean)) {
            throw std::invalid_argument("SSD::fit: expected finite sensor measurements");
        }
        mean /= static_cast<double>(samples);
        for (std::size_t t = 0; t < samples; ++t) {
            centered[row, t] = data[row, t] - mean;
        }
    }

    const auto covariance = [samples](const Matrix<double>& x) {
        return x * x.T() / static_cast<double>(samples - 1);
    };
    const auto signal = covariance(bandpassFilter(centered, sfreq, signalLow, signalHigh));
    auto noise = covariance(bandpassFilter(centered, sfreq, noiseLow, noiseHigh));
    double trace = 0.0;
    for (std::size_t i = 0; i < channels; ++i) {
        trace += noise[i, i];
    }
    const double ridge = m_regParam * trace / static_cast<double>(channels);
    for (std::size_t i = 0; i < channels; ++i) {
        noise[i, i] += ridge;
    }

    Matrix<double> eigenvectors(channels, channels);
    Vector<double> eigenvalues(channels);
    if (!linalg::generalized_eigh(signal.view(), noise.view(), eigenvalues.view(), eigenvectors.view())) {
        throw std::runtime_error("SSD::fit: generalized eigensystem failed. Check signal rank and noise regularization");
    }
    // The solver returns ascending eigenvalues and column eigenvectors. SSD stores leading filters as rows.
    Matrix<double> filters(count, channels);
    Vector<double> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto component = channels - 1 - i;
        values[i] = eigenvalues[component];
        for (std::size_t row = 0; row < channels; ++row) {
            filters[i, row] = eigenvectors[row, component];
        }
    }

    // Solve (W C W^T) A^T = W C for covariance-weighted sensor patterns, without forming an inverse.
    const auto rhs = filters * covariance(centered);
    const auto gram = rhs * filters.T();
    const auto symmetric = (gram + gram.T()) * 0.5;
    Matrix<double> lower(count, count), temp(count, channels), patterns(count, channels);
    if (!linalg::cholesky(symmetric.view(), lower.view()) ||
        !linalg::triangular_matrix_matrix_left_solve(lower.view(), linalg::lower_triangle, linalg::explicit_diagonal, rhs.view(), temp.view())) {
        throw std::runtime_error("SSD::fit: singular projected covariance. Use fewer components or independent channels");
    }
    const auto upper = lower.T();
    if (!linalg::triangular_matrix_matrix_left_solve(upper.view(), linalg::upper_triangle, linalg::explicit_diagonal, temp.view(), patterns.view())) {
        throw std::runtime_error("SSD::fit: cannot solve for sensor patterns");
    }

    auto fitted = fromDecomposition(std::move(filters), std::move(patterns), std::move(values), m_nComponents,
                                    {sfreq, signalLow, signalHigh, noiseLow, noiseHigh});
    fitted.m_regParam = m_regParam;
    *this = std::move(fitted);
}

//=============================================================================================================

Matrix<double> SSD::transform(MatrixView<const double> data) const
{
    if (!m_fitted) {
        throw std::runtime_error("SSD::transform: not fitted");
    }
    if (data.extent(0) != m_filters.extent(1)) {
        throw std::invalid_argument("SSD::transform: input channels must match the fitted filters");
    }
    Matrix<double> sources(m_filters.extent(0), data.extent(1));
    if (!linalg::matrix_product(m_filters.view(), data, sources.view())) {
        throw std::invalid_argument("SSD::transform: incompatible sensor matrix");
    }
    return sources;
}

//=============================================================================================================

Matrix<double> SSD::fitTransform(MatrixView<const double> data,
                                 double sfreq,
                                 double signalLow, double signalHigh,
                                 double noiseLow, double noiseHigh)
{
    fit(data, sfreq, signalLow, signalHigh, noiseLow, noiseHigh);
    return transform(data);
}

//=============================================================================================================

Matrix<double> SSD::apply(MatrixView<const double> data) const
{
    if (!m_fitted) {
        throw std::runtime_error("SSD::apply: not fitted");
    }

    // Denoise: project to SSD space, then reconstruct using patterns
    // patterns_ is (n_ch × n_comp), ssdSources is (n_comp × n_times)
    Matrix<double> ssdSources = transform(data);
    return m_patterns * ssdSources;
}

//=============================================================================================================

const Matrix<double>& SSD::filters() const
{
    if (!m_fitted) {
        throw std::runtime_error("SSD::filters: not fitted");
    }
    return m_filters;
}

//=============================================================================================================

const Matrix<double>& SSD::patterns() const
{
    if (!m_fitted) {
        throw std::runtime_error("SSD::patterns: not fitted");
    }
    return m_patterns;
}

//=============================================================================================================

const Vector<double>& SSD::eigenvalues() const
{
    if (!m_fitted) {
        throw std::runtime_error("SSD::eigenvalues: not fitted");
    }
    return m_eigenvalues;
}

//=============================================================================================================

bool SSD::isFitted() const
{
    return m_fitted;
}

//=============================================================================================================

SSD SSD::fromDecomposition(Matrix<double> filters, Matrix<double> patterns, Vector<double> eigenvalues, int nComponents, const std::array<double, 5>& bands)
{
    const auto components = filters.extent(0);
    const auto channels = filters.extent(1);
    if (!components || !channels || patterns.extent(0) != components || patterns.extent(1) != channels ||
        nComponents <= 0 || (eigenvalues.size() && eigenvalues.size() != components)) {
        throw std::invalid_argument("SSD::fromDecomposition: inconsistent component or channel counts");
    }
    SSD out(nComponents);
    const auto count = std::min(static_cast<std::size_t>(nComponents), components);
    out.m_filters = Matrix<double>(count, channels);
    out.m_patterns = Matrix<double>(channels, count);
    for (std::size_t i = 0; i < components; ++i) {
        if (eigenvalues.size() && !std::isfinite(eigenvalues[i])) {
            throw std::invalid_argument("SSD::fromDecomposition: nonfinite eigenvalue");
        }
        for (std::size_t row = 0; row < channels; ++row) {
            if (!std::isfinite(filters[i, row]) || !std::isfinite(patterns[i, row])) {
                throw std::invalid_argument("SSD::fromDecomposition: nonfinite filter or pattern");
            }
            if (i < count) {
                out.m_filters[i, row] = filters[i, row];
                out.m_patterns[row, i] = patterns[i, row];
            }
        }
    }
    out.m_eigenvalues = std::move(eigenvalues);
    out.m_allFilters = std::move(filters);
    out.m_allPatterns = std::move(patterns);
    out.m_bands = bands;
    out.m_fitted = true;
    return out;
}

//=============================================================================================================

const Matrix<double>& SSD::allFilters() const
{
    return m_allFilters;
}

//=============================================================================================================

const Matrix<double>& SSD::allPatterns() const
{
    return m_allPatterns;
}

//=============================================================================================================

const std::array<double, 5>& SSD::bands() const
{
    return m_bands;
}

//=============================================================================================================

Matrix<double> SSD::bandpassFilter(MatrixView<const double> data,
                                   double sfreq,
                                   double lowFreq,
                                   double highFreq)
{
    const auto channels = data.extent(0);
    const auto samples = data.extent(1);
    const double limit = static_cast<double>(std::min<std::size_t>(samples - 1, 128));
    int order = static_cast<int>(std::min(std::round(3.0 * sfreq / lowFreq), limit));
    order += order % 2;
    const auto taps = static_cast<std::size_t>(order + 1);
    const int half = order / 2;
    const double pi = std::numbers::pi;
    const double low = 2.0 * pi * lowFreq / sfreq;
    const double high = 2.0 * pi * highFreq / sfreq;
    const double center = 2.0 * pi * ((lowFreq + highFreq) / 2.0) / sfreq;
    Vector<double> kernel(taps);
    double gain = 0.0;
    for (std::size_t i = 0; i < taps; ++i) {
        const double n = static_cast<double>(i) - half;
        const double sinc = n == 0 ? (high - low) / pi : (std::sin(high * n) - std::sin(low * n)) / (pi * n);
        kernel[i] = sinc * (0.54 - 0.46 * std::cos(2.0 * pi * static_cast<double>(i) / order));
        gain += kernel[i] * std::cos(center * n);
    }
    if (!std::isfinite(gain) || std::abs(gain) <= 1e-12) {
        throw std::invalid_argument("SSD::fit: cannot normalize bandpass gain. Check the band edges");
    }
    for (auto& coefficient : kernel.view()) {
        coefficient /= std::abs(gain);
    }

    // Zero-extended forward and reverse FIR passes. Reuse one channel of workspace.
    Matrix<double> result(channels, samples);
    Vector<double> forward(samples);
    for (std::size_t ch = 0; ch < channels; ++ch) {
        for (std::size_t t = 0; t < samples; ++t) {
            double sum = 0.0;
            for (std::size_t k = 0; k < std::min(taps, t + 1); ++k) {
                sum += kernel[k] * data[ch, t - k];
            }
            forward[t] = sum;
        }
        for (std::size_t t = 0; t < samples; ++t) {
            double sum = 0.0;
            for (std::size_t k = 0; k < std::min(taps, samples - t); ++k) {
                sum += kernel[k] * forward[t + k];
            }
            result[ch, t] = sum;
        }
    }
    return result;
}
