//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     spectral_sums_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Accumulation of per-trial cross-spectra and phase statistics.
 */

#ifndef CONNECTIVITY_SPECTRAL_SUMS_P_H
#define CONNECTIVITY_SPECTRAL_SUMS_P_H

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <complex>
#include <cstddef>

namespace mne::detail
{

/** Reject incompatible trials before launching workers or accumulating partial sums. @since 3.0.0 */
template<typename Trials, typename Tapers>
bool valid_spectral_trials(const Trials& trials, const Tapers& tapers, int nfft)
{
    const double norm = tapers.second.norm();
    if (trials.empty() || nfft <= 0 || !(norm > 0.0 && std::isfinite(norm * norm)) ||
        tapers.first.extent(0) != tapers.second.size() || tapers.first.extent(1) == 0) {
        return false;
    }
    const auto rows = trials.front().matData.rows();
    for (const auto& trial : trials) {
        if (rows <= 0 || trial.matData.rows() != rows || static_cast<std::size_t>(trial.matData.cols()) != tapers.first.extent(1)) {
            return false;
        }
    }
    return true;
}

/**
 * Compute the upper triangle of a one-sided cross-spectrum for one seed. The spectra already
 * contain the amplitude weights. DC and an even-length Nyquist bin occur only once.
 * @since 3.0.0
 */
template<typename Spectra, typename Output>
void cross_spectral_row(const Spectra& spectra, int seedIndex, int firstBin, int count, int frequencies, bool even, double weightPower, Output& output)
{
    const auto& seed = spectra[seedIndex];
    for (int j = seedIndex; j < static_cast<int>(spectra.size()); ++j) {
        const auto& target = spectra[j];
        for (int bin = 0; bin < count; ++bin) {
            const int f = firstBin + bin;
            std::complex<double> sum{};
            for (std::size_t k = 0; k < seed.extent(0); ++k) {
                sum += seed[k, f] * std::conj(target[k, f]);
            }
            const double factor = (f == 0 || (even && f == frequencies - 1)) ? 1.0 : 2.0;
            output(j, bin) = sum * (factor / weightPower);
        }
    }
}

/**
 * Add one trial under the caller's lock. Each statistic starts independently: after a metric change,
 * an appended trial can finish before any cached trial has contributed to the new statistic.
 * @since 3.0.0
 */
template<typename Pairs>
void accumulate_spectral_pairs(Pairs& sums, const Pairs& trial)
{
    if (sums.empty()) {
        sums = trial;
        return;
    }
    for (std::size_t i = 0; i < sums.size(); ++i) {
        sums[i].second += trial.at(i).second;
    }
}

} // namespace mne::detail

#endif // CONNECTIVITY_SPECTRAL_SUMS_P_H
