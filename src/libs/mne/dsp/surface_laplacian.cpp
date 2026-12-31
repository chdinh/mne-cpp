//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     surface_laplacian.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Implementation of SurfaceLaplacian.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "surface_laplacian.h"

#include <mne/base/log.h>
#include <mne/math/linalg_kernels.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================

namespace
{

bool all_finite(MatrixView<const double> matrix)
{
    return std::ranges::all_of(std::span(matrix.data_handle(), matrix.size()), [](double value) { return std::isfinite(value); });
}

// Least-squares head sphere, as in mne.bem.fit_sphere_to_headshape using EEG points.
// Solve [2x 2y 2z 1] [cx cy cz r²-|c|²]^T = |p|² directly to preserve the input precision.
bool fit_head_sphere(MatrixView<const double> positions, Vec3<double>& centre, double& radius)
{
    const auto n = positions.extent(0);
    if (n < 4) {
        return false;
    }
    Matrix<double> design(n, 4), rhs(n, 1), u(n, 4), vt(4, 4);
    Vector<double> singular(4);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t j = 0; j < 3; ++j) {
            const auto x = positions[row, j];
            design[row, j] = 2 * x;
            rhs[row, 0] += x * x;
        }
        design[row, 3] = 1.;
    }
    // MNE-Python's sphere fit uses rcond=1e-6. A rank-deficient fit cannot identify the centre.
    if (!linalg::svd(design.view(), u.view(), singular.view(), vt.view()) || !(singular[3] > 1e-6 * singular[0])) {
        return false;
    }
    auto projected = u.T() * rhs;
    for (std::size_t i = 0; i < 4; ++i) {
        projected[i, 0] /= singular[i];
    }
    const auto solution = vt.T() * projected;
    double squared = solution[3, 0];
    for (std::size_t j = 0; j < 3; ++j) {
        centre[j] = solution[j, 0];
        squared += centre[j] * centre[j];
    }
    radius = std::sqrt(squared);
    return std::isfinite(radius) && radius > 0;
}

// Accumulate both Perrin kernels in a single Bonnet recurrence per pair. Only two
// Legendre terms are live, and each symmetric pair is evaluated once.
void spline_kernels(MatrixView<const double> directions, double stiffness, int terms, Matrix<double>& g, Matrix<double>& h)
{
    const auto n = directions.extent(0);
    struct Weight
    {
        double g;
        double h;
    };
    std::vector<Weight> weights(static_cast<std::size_t>(terms));
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const double degree = static_cast<double>(i + 1);
        const double factor = degree * (degree + 1.);
        const double value = (2 * degree + 1.) / (4. * std::numbers::pi * std::pow(factor, stiffness));
        weights[i] = {value, factor * value};
    }
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col <= row; ++col) {
            double cosine = 0.;
            for (std::size_t j = 0; j < 3; ++j) {
                cosine += directions[row, j] * directions[col, j];
            }
            cosine = std::clamp(cosine, -1., 1.);
            double previous = 1., current = cosine;
            double gv = 0., hv = 0.;
            for (std::size_t i = 0; i < weights.size(); ++i) {
                gv += weights[i].g * current;
                hv += weights[i].h * current;
                const double degree = static_cast<double>(i + 1);
                const double next = ((2 * degree + 1.) * cosine * current - degree * previous) / (degree + 1.);
                previous = current;
                current = next;
            }
            g[row, col] = g[col, row] = gv;
            h[row, col] = h[col, row] = hv;
        }
    }
}

} // namespace

//=============================================================================================================

Matrix<double> SurfaceLaplacian::computeTransform(MatrixView<const double> matPositions, double dLambda2, double stiffness, int iNLegendreTerms, double dSphereRadius, Vec3<double> sphereCenter)
{
    const auto n = matPositions.extent(0);
    if (n < 2 || matPositions.extent(1) != 3 || !all_finite(matPositions) || !std::isfinite(dSphereRadius) ||
        !std::ranges::all_of(sphereCenter, [](double x) { return std::isfinite(x); })) {
        Log::warning("SurfaceLaplacian: expected finite head-frame electrode positions in metres, one XYZ row per channel.");
        return {};
    }
    if (!(dLambda2 >= 0 && dLambda2 < 1) || !std::isfinite(stiffness) || stiffness < 0 || iNLegendreTerms < 1) {
        Log::warning("SurfaceLaplacian: use regularization in [0, 1), nonnegative stiffness and at least one Legendre term.");
        return {};
    }
    for (std::size_t i = 0; i < n; ++i) {
        // Match MNE-Python's missing-location check (np.isclose to zero, in metres).
        if (std::abs(matPositions[i, 0]) <= 1e-8 && std::abs(matPositions[i, 1]) <= 1e-8 && std::abs(matPositions[i, 2]) <= 1e-8) {
            Log::warning("SurfaceLaplacian: missing position at electrode row {}.", i);
            return {};
        }
    }
    if (dSphereRadius <= 0 && (sphereCenter != Vec3<double>{} || !fit_head_sphere(matPositions, sphereCenter, dSphereRadius))) {
        Log::warning("SurfaceLaplacian: provide four noncoplanar electrodes or specify a positive radius and centre in metres.");
        return {};
    }
    Matrix<double> directions(n, 3);
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t j = 0; j < 3; ++j) {
            directions[row, j] = matPositions[row, j] - sphereCenter[j];
        }
        const double length = std::hypot(directions[row, 0], directions[row, 1], directions[row, 2]);
        if (!std::isfinite(length) || length <= std::numeric_limits<double>::epsilon() * dSphereRadius) {
            Log::warning("SurfaceLaplacian: electrode row {} has no direction from the sphere centre.", row);
            return {};
        }
        for (std::size_t j = 0; j < 3; ++j) {
            directions[row, j] /= length;
        }
        for (std::size_t other = 0; other < row; ++other) {
            double delta = 0.;
            for (std::size_t j = 0; j < 3; ++j) {
                delta = std::max(delta, std::abs(directions[row, j] - directions[other, j]));
            }
            if (delta <= 8. * std::numeric_limits<double>::epsilon()) {
                Log::warning("SurfaceLaplacian: electrode rows {} and {} project to the same point.", other, row);
                return {};
            }
        }
    }

    Matrix<double> g(n, n), h(n, n);
    spline_kernels(directions, stiffness, iNLegendreTerms, g, h);
    // Solve simultaneously for G^-1 Z (average-referenced identity) and G^-1 1.
    Matrix<double> rhs(n, n + 1);
    const double mean = 1. / static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) {
        g[i, i] += dLambda2;
        for (std::size_t j = 0; j < n; ++j) {
            rhs[i, j] = (i == j ? 1. : 0.) - mean;
        }
        rhs[i, n] = 1.;
    }
    Matrix<double> lower(n, n), intermediate(n, n + 1), solution(n, n + 1);
    if (!linalg::cholesky(g.view(), lower.view())) {
        Log::warning("SurfaceLaplacian: singular spline kernel. Check electrode geometry or increase regularization.");
        return {};
    }
    const auto upper = lower.T();
    if (!linalg::triangular_matrix_matrix_left_solve(lower.view(), linalg::lower_triangle, linalg::explicit_diagonal, rhs.view(), intermediate.view()) ||
        !linalg::triangular_matrix_matrix_left_solve(upper.view(), linalg::upper_triangle, linalg::explicit_diagonal, intermediate.view(), solution.view())) {
        return {};
    }
    double total = 0.;
    for (std::size_t row = 0; row < n; ++row) {
        total += solution[row, n];
    }
    if (!(total > 0.) || !std::isfinite(total)) {
        return {};
    }
    Matrix<double> coefficients(n, n);
    for (std::size_t col = 0; col < n; ++col) {
        double sum = 0.;
        for (std::size_t row = 0; row < n; ++row) {
            sum += solution[row, col];
        }
        for (std::size_t row = 0; row < n; ++row) {
            coefficients[row, col] = solution[row, col] - solution[row, n] * (sum / total);
        }
    }
    auto transform = h * coefficients / (dSphereRadius * dSphereRadius);
    if (!all_finite(transform)) {
        return {};
    }
    return transform;
}

//=============================================================================================================

SurfaceLaplacian SurfaceLaplacian::compute(MatrixView<const double> matInput, MatrixView<const double> matPositions, double dLambda2, double stiffness, int iNLegendreTerms, double dSphereRadius, Vec3<double> sphereCenter)
{
    if (!matInput.size() || matInput.extent(0) != matPositions.extent(0) || !all_finite(matInput)) {
        Log::warning("SurfaceLaplacian: expected finite EEG samples and one data row per electrode.");
        return {};
    }
    SurfaceLaplacian result;
    result.matTransform = computeTransform(matPositions, dLambda2, stiffness, iNLegendreTerms, dSphereRadius, sphereCenter);
    if (!result.matTransform.size()) {
        return {};
    }
    result.matData = Matrix<double>(matInput.extent(0), matInput.extent(1));
    if (!linalg::matrix_product(result.matTransform.view(), matInput, result.matData.view()) || !all_finite(result.matData)) {
        return {};
    }
    return result;
}
