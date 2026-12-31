//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     dpss.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April 2026
 * @brief    Implementation of DPSS.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "dpss.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;


namespace
{
constexpr double DPSS_PI = 3.14159265358979323846;
// Only the largest few eigenvectors of the symmetric prolate tridiagonal are needed.
// Count eigenvalues by Sturm bisection. Then factor from both ends, meeting at the row
// with the smallest diagonal residual (a twisted factorization). Unlike forward
// recursion from an endpoint, this also resolves the exponentially small outer lobes.
// Both passes use linear work space, independent of the number of requested tapers.
class ProlateSystem
{
public:
    ProlateSystem(std::size_t n, double cosine)
    : m_diagonal(n)
    , m_edge(n)
    , m_left(n)
    , m_right(n)
    {
        const double center = 0.5 * static_cast<double>(n - 1);
        for (std::size_t i = 0; i < n; ++i) {
            const double offset = center - static_cast<double>(i);
            m_diagonal[i] = offset * offset * cosine;
            m_edge[i] = 0.5 * static_cast<double>(i) * static_cast<double>(n - i);
        }
    }

    bool taper(std::size_t rank, VectorView<double> out)
    {
        const std::size_t n = out.size();
        // Gershgorin bounds, including the extreme bandwidths.
        double high = static_cast<double>(n) * static_cast<double>(n);
        double low = -high;
        for (;;) {
            const double mid = std::midpoint(low, high);
            if (mid == low || mid == high) {
                break;
            }
            double d = 1.0;
            std::size_t above = 0;
            for (std::size_t i = 0; i < n; ++i) {
                d = pivot((m_diagonal[i] - mid) - m_edge[i] * m_edge[i] / d);
                above += d > 0;
            }
            if (above > rank) {
                low = mid;
            } else {
                high = mid;
            }
        }
        m_left[0] = m_right[n - 1] = 0.0;
        for (std::size_t i = 1; i < n; ++i) {
            const auto j = n - i;
            m_left[i] = m_edge[i] / pivot((m_diagonal[i - 1] - high) - m_edge[i - 1] * m_left[i - 1]);
            m_right[j - 1] = m_edge[j] / pivot((m_diagonal[j] - high) - (j + 1 == n ? 0.0 : m_edge[j + 1] * m_right[j]));
        }
        double best = std::numeric_limits<double>::infinity();
        std::size_t twist = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double residual = std::abs((m_diagonal[i] - high) - m_edge[i] * m_left[i] - (i + 1 == n ? 0.0 : m_edge[i + 1] * m_right[i]));
            if (residual < best) {
                best = residual;
                twist = i;
            }
        }
        out[twist] = 1.0;
        for (std::size_t i = twist; i > 0; --i) {
            out[i - 1] = -m_left[i] * out[i];
        }
        for (std::size_t i = twist + 1; i < n; ++i) {
            out[i] = -m_right[i - 1] * out[i - 1];
        }
        // Project out round-off of the opposite parity. The eigenvectors alternate
        // between symmetric and antisymmetric, in descending eigenvalue order.
        const double sign = rank % 2 == 0 ? 1.0 : -1.0;
        for (std::size_t i = 0; i < (n + 1) / 2; ++i) {
            out[i] += sign * out[n - 1 - i];
            out[n - 1 - i] = sign * out[i];
        }
        const double norm = std::sqrt(std::inner_product(out.begin(), out.end(), out.begin(), 0.0));
        if (!(norm > 0.0 && std::isfinite(norm))) {
            return false;
        }
        for (auto& sample : out) {
            sample /= norm;
        }
        return true;
    }

private:
    static double pivot(double value)
    {
        // Count an exact zero as non-positive. Bound the reciprocal far below overflow.
        return std::abs(value) < 1e-250 ? -1e-250 : value;
    }

    Vector<double> m_diagonal, m_edge, m_left, m_right;
};

}

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

DPSS DPSS::compute(int nSamples, double halfBandwidth, int nTapers, bool sym, bool lowBias)
{
    if (nSamples < 2 || (!sym && nSamples == std::numeric_limits<int>::max()) ||
        !(halfBandwidth > 0.0 && halfBandwidth < 0.5 * nSamples)) {
        return {};
    }
    if (nTapers == -1) {
        nTapers = static_cast<int>(std::floor(2.0 * halfBandwidth - 1.0));
    }
    if (nTapers < 1 || nTapers > nSamples) {
        return {};
    }

    const std::size_t n = sym ? nSamples : nSamples + 1;
    const double w = halfBandwidth / static_cast<double>(n);
    const double cosW = std::cos(2.0 * DPSS_PI * w);
    ProlateSystem system(n, cosW);
    Matrix<double> vectors(n, nTapers);

    // Concentration including the final sample of a periodic taper (Percival & Walden 1993, p. 390).
    Vector<double> kernel(n);
    kernel[0] = 2.0 * w;
    for (std::size_t m = 1; m < n; ++m) {
        const double phase = DPSS_PI * static_cast<double>(m);
        kernel[m] = std::sin(2.0 * w * phase) / phase;
    }
    Vector<double> ratios(nTapers);
    std::size_t keep = 0;
    for (; keep < ratios.size(); ++keep) {
        double* taper = vectors.data_handle() + keep * n;
        if (!system.taper(keep, {taper, n})) {
            return {};
        }
        double ratio = kernel[0] * std::inner_product(taper, taper + n, taper, 0.0);
        for (std::size_t m = 1; m < n; ++m) {
            ratio += 2.0 * kernel[m] * std::inner_product(taper, taper + n - m, taper + m, 0.0);
        }
        if (lowBias && keep > 0 && ratio <= 0.9) {
            break;
        }
        ratios[keep] = ratio;
    }
    DPSS result;
    result.matTapers = Matrix<double>(keep, nSamples);
    result.vecEigenvalues = Vector<double>(keep);
    for (std::size_t k = 0; k < keep; ++k) {
        const double* taper = vectors.data_handle() + k * n;
        // SciPy makes even tapers have positive mean and odd tapers start with a positive lobe.
        const double threshold = std::max(1e-7, 1.0 / static_cast<double>(n));
        const auto first = std::find_if(taper, taper + n, [threshold](double v) { return v * v > threshold; });
        const bool flip = (k % 2 == 0 ? std::accumulate(taper, taper + n, 0.0) : (first == taper + n ? taper[0] : *first)) < 0.0;
        for (int j = 0; j < nSamples; ++j) {
            result.matTapers[k, j] = flip ? -taper[j] : taper[j];
        }
        result.vecEigenvalues[k] = ratios[k];
    }
    return result;
}
