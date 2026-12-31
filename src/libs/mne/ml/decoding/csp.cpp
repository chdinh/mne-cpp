//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     csp.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Implementation of the Common Spatial Patterns decoder.
 *
 * Estimates the per-class covariance matrices from a list of labelled,
 * band-passed epochs, solves the generalised eigenproblem
 * @f$\Sigma_1 w = \lambda (\Sigma_1 + \Sigma_2) w@f$ with native symmetric eigensolvers, and keeps the @c n_components
 * eigenvectors with the largest and smallest eigenvalues as the bank of
 * spatial filters; the corresponding activation patterns are recovered
 * from the pseudoinverse computed via a thin SVD so that ill-conditioned
 * filter matrices degrade gracefully instead of throwing.
 *
 * @ref CSP::transform reduces an epoch tensor either to one
 * log-transformed (or z-scored) band-power value per component or to
 * the time-resolved CSP-space projection, depending on the
 * @c TransformMode selected at construction. @ref CSP::inverseTransform
 * maps a power-feature matrix back to sensor space by weighting the
 * patterns with the per-feature scores, which is what the application
 * layer uses to render CSP topographies side-by-side with the
 * classification output.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "csp.h"
#include "spatial_power_p.h"
#include <mne/math/linalg_kernels.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>
#include <limits>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================

CSP::CSP(int nComponents,
         TransformMode transformInto,
         bool useLog)
: m_nComponents(nComponents)
, m_transformInto(transformInto)
, m_useLog(useLog)
{
}

//=============================================================================================================

void CSP::fit(std::span<const Matrix<double>> epochs,
              VectorView<const int> y)
{
    if (epochs.empty() || epochs.size() != y.size() || m_nComponents <= 0) {
        throw std::invalid_argument("CSP::fit: provide one label per epoch and a positive component count");
    }
    const std::set<int> labels(y.begin(), y.end());
    if (labels.size() != 2) {
        throw std::invalid_argument("CSP::fit: y must contain exactly two unique class labels");
    }
    const auto channels = epochs.front().extent(0);
    Matrix<double> first(channels, channels), second(channels, channels);
    std::size_t nFirst = 0;
    for (std::size_t i = 0; i < epochs.size(); ++i) {
        const auto covariance = detail::epoch_covariance(epochs[i], channels, true);
        if (y[i] == *labels.begin()) {
            first += covariance;
            ++nFirst;
        } else {
            second += covariance;
        }
    }
    first /= static_cast<double>(nFirst);
    second /= static_cast<double>(epochs.size() - nFirst);

    // Keep the calibrated relative floor for small composite-covariance directions.
    const auto composite = first + second;
    Vector<double> spectrum(channels);
    Matrix<double> vectors(channels, channels);
    if (!linalg::eigh(composite.view(), spectrum.view(), vectors.view()) || !(spectrum[channels - 1] > 0.0)) {
        throw std::runtime_error("CSP::fit: cannot whiten the composite covariance. Check epoch variance");
    }
    const double floor = spectrum[channels - 1] * 1e-10;
    auto whitening = vectors.T();
    for (std::size_t i = 0; i < channels; ++i) {
        const double scale = 1.0 / std::sqrt(std::max(spectrum[i], floor));
        for (std::size_t c = 0; c < channels; ++c) {
            whitening[i, c] *= scale;
        }
    }
    auto whitened = whitening * first * whitening.T();
    // The lower triangle defines the symmetric problem, including under rank deficiency.
    for (std::size_t i = 0; i < channels; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            whitened[j, i] = whitened[i, j];
        }
    }
    if (!linalg::eigh(whitened.view(), spectrum.view(), vectors.view())) {
        throw std::runtime_error("CSP::fit: cannot diagonalize the whitened class covariance");
    }
    const auto all = vectors.T() * whitening;
    const auto count = std::min(static_cast<std::size_t>(m_nComponents), channels);
    Matrix<double> filters(count, channels);
    for (std::size_t i = 0; i < count; ++i) {
        const auto index = i < count / 2 ? i : channels - 1 - (i - count / 2);
        for (std::size_t c = 0; c < channels; ++c) {
            filters[i, c] = all[index, c];
        }
    }

    // Rows of the saved pattern matrix are the columns of the filter pseudoinverse.
    Matrix<double> u(count, count), vt(count, channels);
    Vector<double> singular(count);
    if (!linalg::svd(filters.view(), u.view(), singular.view(), vt.view())) {
        throw std::runtime_error("CSP::fit: filter pseudoinverse failed");
    }
    const double cutoff = std::numeric_limits<double>::epsilon() * static_cast<double>(count) * singular[0];
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t row = 0; row < count; ++row) {
            u[row, i] = singular[i] > cutoff ? u[row, i] / singular[i] : 0.0;
        }
    }
    auto patterns = u * vt;
    auto [mean, deviation] = detail::spatial_moments(filters, epochs);
    *this = fromDecomposition(std::move(filters), std::move(patterns), std::move(mean), std::move(deviation), m_nComponents, m_transformInto, m_useLog);
}

//=============================================================================================================

Matrix<double> CSP::transform(std::span<const Matrix<double>> epochs) const
{
    if (!m_fitted) {
        throw std::runtime_error("CSP::transform: not fitted");
    }
    return detail::transform_spatial(m_filters, epochs, m_transformInto == TransformMode::CspSpace, m_useLog, m_mean, m_std);
}

//=============================================================================================================

Matrix<double> CSP::fitTransform(std::span<const Matrix<double>> epochs,
                                 VectorView<const int> y)
{
    fit(epochs, y);
    return transform(epochs);
}

//=============================================================================================================

Matrix<double> CSP::inverseTransform(MatrixView<const double> X) const
{
    if (!m_fitted) {
        throw std::runtime_error("CSP::inverseTransform: not fitted");
    }
    if (m_transformInto != TransformMode::AveragePower) {
        throw std::runtime_error(
            "CSP::inverseTransform: only valid for AveragePower mode");
    }

    Matrix<double> result(X.extent(0), m_patterns.extent(0));
    const auto rows = m_patterns.T();
    if (!linalg::matrix_product(X, rows.view(), result.view())) {
        throw std::invalid_argument("CSP::inverseTransform: X must have one column per component");
    }
    return result;
}

//=============================================================================================================

const Matrix<double>& CSP::filters() const
{
    if (!m_fitted) {
        throw std::runtime_error("CSP::filters: not fitted");
    }
    return m_filters;
}

//=============================================================================================================

const Matrix<double>& CSP::patterns() const
{
    if (!m_fitted) {
        throw std::runtime_error("CSP::patterns: not fitted");
    }
    return m_patterns;
}

//=============================================================================================================

const Vector<double>& CSP::mean() const
{
    if (!m_fitted) {
        throw std::runtime_error("CSP::mean: not fitted");
    }
    return m_mean;
}

//=============================================================================================================

const Vector<double>& CSP::stddev() const
{
    if (!m_fitted) {
        throw std::runtime_error("CSP::stddev: not fitted");
    }
    return m_std;
}

//=============================================================================================================

bool CSP::isFitted() const
{
    return m_fitted;
}

//=============================================================================================================

CSP CSP::fromDecomposition(Matrix<double> filters, Matrix<double> patterns, Vector<double> mean, Vector<double> stddev, int nComponents, TransformMode transformInto, bool useLog)
{
    auto [selected, maps] = detail::select_spatial(filters, patterns, nComponents, transformInto == TransformMode::AveragePower && !useLog, mean, stddev);
    CSP out(nComponents, transformInto, useLog);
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

const Matrix<double>& CSP::allFilters() const
{
    return m_allFilters;
}

//=============================================================================================================

const Matrix<double>& CSP::allPatterns() const
{
    return m_allPatterns;
}

//=============================================================================================================

CSP::TransformMode CSP::transformMode() const
{
    return m_transformInto;
}

//=============================================================================================================

bool CSP::usesLog() const
{
    return m_useLog;
}
