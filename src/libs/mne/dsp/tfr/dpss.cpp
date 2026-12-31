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

#include <mne/math/linalg_kernels.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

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
    Matrix<double> tri(n, n), vectors(n, n);
    Vector<double> values(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double offset = 0.5 * static_cast<double>(n - 1) - static_cast<double>(i);
        tri[i, i] = offset * offset * cosW;
        if (i > 0) {
            tri[i, i - 1] = tri[i - 1, i] = 0.5 * static_cast<double>(i) * static_cast<double>(n - i);
        }
    }
    if (!linalg::eigh(tri.view(), values.view(), vectors.view())) {
        return {};
    }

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
        const double* taper = vectors.data_handle() + (n - 1 - keep) * n;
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
        const double* taper = vectors.data_handle() + (n - 1 - k) * n;
        // SciPy makes even tapers have positive mean and odd tapers start with a positive lobe.
        const bool flip = (k % 2 == 0 ? std::accumulate(taper, taper + n, 0.0) : taper[0]) < 0.0;
        for (int j = 0; j < nSamples; ++j) {
            result.matTapers[k, j] = flip ? -taper[j] : taper[j];
        }
        result.vecEigenvalues[k] = ratios[k];
    }
    return result;
}
