//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     bridged_electrodes.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Bridged electrode detection implementation.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "bridged_electrodes.h"

#include <mne/base/log.h>
#include <mne/core/info.h>
#include <mne/core/channel_info.h>
#include <mne/io/fiff/fiff_constants.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <limits>
#include <span>
#include <vector>
#include <utility>
#include <cmath>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;


//=============================================================================================================
// DEFINE FUNCTIONS
//=============================================================================================================

namespace
{

std::vector<int> eeg_indices(MatrixView<const double> data, const Info& info)
{
    std::vector<int> picks;
    if (data.extent(0) != info.chs.size() || info.chs.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        Log::warning("[compute_electrical_distance] Expected {} channel rows, received {}", info.chs.size(), data.extent(0));
        return picks;
    }
    for (std::size_t i = 0; i < info.chs.size(); ++i) {
        if (info.chs[i].kind == FIFFV_EEG_CH) {
            picks.push_back(static_cast<int>(i));
        }
    }
    return picks;
}

// Centre once per electrode, with consecutive samples in memory for the pairwise pass.
// Ratios of L2 norms equal ratios of population standard deviations for equal-length signals.
Matrix<double> distances(MatrixView<const double> data, std::span<const int> picks)
{
    const auto count = picks.size();
    const auto samples = data.extent(1);
    Matrix<double> result(count, count);
    if (count == 1) {
        result[0, 0] = 0.0;
    }
    if (count < 2) {
        return result;
    }
    Matrix<double> centred(samples, count);
    std::vector<double> scale(count);
    std::vector<double> norm(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (samples < 2) {
            continue;
        }
        const auto row = static_cast<std::size_t>(picks[i]);
        const double anchor = data[row, 0];
        double peak = 0.0;
        for (std::size_t t = 0; t < samples; ++t) {
            const double x = data[row, t] - anchor;
            if (!std::isfinite(x)) {
                peak = 0.0;
                break;
            }
            centred[t, i] = x;
            peak = std::max(peak, std::abs(x));
        }
        if (peak == 0.0) {
            continue;
        }
        scale[i] = peak;
        double mean = 0.0;
        for (std::size_t t = 0; t < samples; ++t) {
            centred[t, i] /= peak;
            mean += centred[t, i];
        }
        mean /= static_cast<double>(samples);
        double energy = 0.0;
        for (std::size_t t = 0; t < samples; ++t) {
            centred[t, i] -= mean;
            energy += centred[t, i] * centred[t, i];
        }
        norm[i] = std::sqrt(energy);
    }
    for (std::size_t i = 0; i < count; ++i) {
        result[i, i] = 0.0;
        for (std::size_t j = i + 1; j < count; ++j) {
            double distance = std::numeric_limits<double>::quiet_NaN();
            if (norm[i] > 0.0 && norm[j] > 0.0) {
                const double common = std::max(scale[i], scale[j]);
                const double left = scale[i] / common;
                const double right = scale[j] / common;
                double energy = 0.0;
                for (std::size_t t = 0; t < samples; ++t) {
                    const double delta = left * centred[t, i] - right * centred[t, j];
                    energy += delta * delta;
                }
                distance = std::sqrt(energy) / (std::sqrt(left * norm[i]) * std::sqrt(right * norm[j]));
            }
            result[i, j] = result[j, i] = distance;
        }
    }
    return result;
}
} // namespace

//=============================================================================================================

Matrix<double> mne::compute_electrical_distance(MatrixView<const double> data, const Info& info)
{
    return distances(data, eeg_indices(data, info));
}

//=============================================================================================================

std::vector<std::pair<int, int>> mne::compute_bridged_electrodes(MatrixView<const double> data,
                                                                 const Info& info,
                                                                 const BridgedElectrodeParams& params)
{
    const auto picks = eeg_indices(data, info);
    const auto distance = distances(data, picks);
    std::vector<std::pair<int, int>> bridged;
    for (std::size_t i = 0; i < picks.size(); ++i) {
        for (std::size_t j = i + 1; j < picks.size(); ++j) {
            if (distance[i, j] < params.dElectricalDistanceThreshold) {
                bridged.emplace_back(picks[i], picks[j]);
            }
        }
    }
    return bridged;
}
