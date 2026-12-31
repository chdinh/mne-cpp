//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     spoc.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Implementation of the Source Power Comodulation regression decoder.
 *
 * Builds the unweighted trial-mean covariance @f$\Sigma@f$ and the
 * target-weighted covariance @f$\Sigma_z@f$ from centred labels, solves
 * the generalised eigenproblem @f$\Sigma_z w = \lambda \Sigma w@f$ with
 * @c mne::linalg::generalized_eigh, and keeps the
 * @c n_components eigenvectors with the largest absolute eigenvalues as
 * spatial filters. Each activation pattern is the sensor covariance
 * times the filter divided by projected variance. We also store the
 * component mean and standard deviation of the band-power features so
 * that subsequent calls to @ref SPoC::transform can z-score on
 * demand without re-fitting.
 *
 * The feature path is identical in shape to @ref CSP: epochs
 * are filtered with the stored spatial filters, then either reduced to
 * one (optionally log- or z-scored) band-power value per component
 * (@c AveragePower) or returned in time-resolved form (@c CspSpace).
 * The continuous-regression nature of SPoC is entirely captured by the
 * use of the target-weighted covariance during fit; downstream the
 * output is just a deterministic feature matrix consumable by any
 * linear regressor.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "spoc.h"
#include "spatial_power_p.h"
#include <mne/math/linalg_kernels.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================

SPoC::SPoC(int nComponents,
           TransformMode transformInto,
           bool useLog)
: m_nComponents(nComponents)
, m_transformInto(transformInto)
, m_useLog(useLog)
{
}

//=============================================================================================================

void SPoC::fit(std::span<const Matrix<double>> epochs,
               VectorView<const double> y)
{
    if (epochs.size() < 2 || epochs.size() != y.size() || m_nComponents <= 0) {
        throw std::invalid_argument("SPoC::fit: provide two or more epochs, one target per epoch and a positive component count");
    }
    const auto channels = epochs.front().extent(0);
    const double n = static_cast<double>(epochs.size());
    const double meanTarget = std::accumulate(y.begin(), y.end(), 0.0) / n;
    double variance = 0.0;
    for (double value : y) {
        variance += (value - meanTarget) * (value - meanTarget);
    }
    const double deviationTarget = std::sqrt(variance / (n - 1.0));
    if (!(deviationTarget > 0.0 && std::isfinite(deviationTarget))) {
        throw std::invalid_argument("SPoC::fit: targets must be finite and vary between epochs");
    }

    Matrix<double> covariance(channels, channels), weighted(channels, channels);
    for (std::size_t i = 0; i < epochs.size(); ++i) {
        const auto epoch = detail::epoch_covariance(epochs[i], channels, false);
        covariance += epoch;
        weighted += ((y[i] - meanTarget) / deviationTarget) * epoch;
    }
    covariance /= n;
    weighted /= n;
    Matrix<double> vectors(channels, channels);
    Vector<double> spectrum(channels);
    if (!linalg::generalized_eigh(weighted.view(), covariance.view(), spectrum.view(), vectors.view())) {
        throw std::runtime_error("SPoC::fit: cannot solve the generalized eigenproblem. Check sensor rank");
    }

    std::vector<std::size_t> order(channels);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return std::abs(spectrum[a]) > std::abs(spectrum[b]);
    });
    const auto count = std::min(static_cast<std::size_t>(m_nComponents), channels);
    Matrix<double> filters(count, channels);
    for (std::size_t i = 0; i < count; ++i) {
        const auto index = order[i];
        double norm = 0.0;
        for (std::size_t c = 0; c < channels; ++c) {
            norm = std::hypot(norm, vectors[c, index]);
        }
        for (std::size_t c = 0; c < channels; ++c) {
            filters[i, c] = vectors[c, index] / norm;
        }
    }

    // A generalized eigenvector normalized to unit sensor length is still orthogonal in C.
    // The diagonal of W C W^T therefore scales each pattern independently.
    auto patterns = filters * covariance;
    for (std::size_t i = 0; i < count; ++i) {
        double power = 0.0;
        for (std::size_t c = 0; c < channels; ++c) {
            power += patterns[i, c] * filters[i, c];
        }
        if (!(power > 0 && std::isfinite(power))) {
            throw std::runtime_error("SPoC::fit: invalid projected power");
        }
        for (std::size_t c = 0; c < channels; ++c) {
            patterns[i, c] /= power;
        }
    }
    auto [mean, deviation] = detail::spatial_moments(filters, epochs);
    *this = fromDecomposition(std::move(filters), std::move(patterns), std::move(mean), std::move(deviation), m_nComponents, m_transformInto, m_useLog);
}

//=============================================================================================================

Matrix<double> SPoC::transform(std::span<const Matrix<double>> epochs) const
{
    if (!m_fitted) {
        throw std::runtime_error("SPoC::transform: not fitted");
    }
    return detail::transform_spatial(m_filters, epochs, m_transformInto == TransformMode::CspSpace, m_useLog, m_mean, m_std);
}

//=============================================================================================================

Matrix<double> SPoC::fitTransform(std::span<const Matrix<double>> epochs,
                                  VectorView<const double> y)
{
    fit(epochs, y);
    return transform(epochs);
}

//=============================================================================================================

const Matrix<double>& SPoC::filters() const
{
    if (!m_fitted) {
        throw std::runtime_error("SPoC::filters: not fitted");
    }
    return m_filters;
}

//=============================================================================================================

const Matrix<double>& SPoC::patterns() const
{
    if (!m_fitted) {
        throw std::runtime_error("SPoC::patterns: not fitted");
    }
    return m_patterns;
}

//=============================================================================================================

const Vector<double>& SPoC::mean() const
{
    if (!m_fitted) {
        throw std::runtime_error("SPoC::mean: not fitted");
    }
    return m_mean;
}

//=============================================================================================================

const Vector<double>& SPoC::stddev() const
{
    if (!m_fitted) {
        throw std::runtime_error("SPoC::stddev: not fitted");
    }
    return m_std;
}

//=============================================================================================================

bool SPoC::isFitted() const
{
    return m_fitted;
}

//=============================================================================================================

SPoC SPoC::fromDecomposition(Matrix<double> filters, Matrix<double> patterns, Vector<double> mean, Vector<double> stddev, int nComponents, TransformMode transformInto, bool useLog)
{
    auto [selected, maps] = detail::select_spatial(filters, patterns, nComponents, transformInto == TransformMode::AveragePower && !useLog, mean, stddev);
    SPoC out(nComponents, transformInto, useLog);
    out.m_filters = std::move(selected);
    out.m_patterns = std::move(maps);
    out.m_mean = std::move(mean);
    out.m_std = std::move(stddev);
    out.m_allFilters = std::move(filters);
    out.m_allPatterns = std::move(patterns);
    out.m_fitted = true;
    return out;
}

//=============================================================================================================

const Matrix<double>& SPoC::allFilters() const
{
    return m_allFilters;
}

//=============================================================================================================

const Matrix<double>& SPoC::allPatterns() const
{
    return m_allPatterns;
}

//=============================================================================================================

SPoC::TransformMode SPoC::transformMode() const
{
    return m_transformInto;
}

//=============================================================================================================

bool SPoC::usesLog() const
{
    return m_useLog;
}
