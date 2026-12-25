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

#include <cstddef>

namespace mne::detail
{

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
