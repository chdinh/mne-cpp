//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     spatial_power_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Shared covariance, power and projection operations for CSP and SPoC.
 */

#ifndef ML_SPATIAL_POWER_P_H
#define ML_SPATIAL_POWER_P_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/math/matrix.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace mne::detail
{
using SpatialEpochs = std::span<const Matrix<double>>;

/** Center one finite epoch by channel, with the normalization prescribed by each estimator. @since 3.0.0 */
inline Matrix<double> epoch_covariance(MatrixView<const double> epoch, std::size_t channels, bool unbiased)
{
    const auto samples = epoch.extent(1);
    if (!channels || epoch.extent(0) != channels || samples < 2) {
        throw std::invalid_argument("Expected the same channels and at least two samples per epoch");
    }
    Matrix<double> centered(channels, samples);
    for (std::size_t c = 0; c < channels; ++c) {
        double mean = 0;
        for (std::size_t t = 0; t < samples; ++t) {
            mean += epoch[c, t];
        }
        if (!std::isfinite(mean)) {
            throw std::invalid_argument("Expected finite sensor samples");
        }
        mean /= static_cast<double>(samples);
        for (std::size_t t = 0; t < samples; ++t) {
            centered[c, t] = epoch[c, t] - mean;
        }
    }
    return centered * centered.T() / static_cast<double>(samples - (unbiased ? 1 : 0));
}

/** Average component powers, or stacked component time courses in epoch order. @since 3.0.0 */
inline Matrix<double> spatial_features(const Matrix<double>& filters, SpatialEpochs epochs, bool stacked)
{
    const auto count = filters.extent(0);
    const auto times = epochs.empty() ? 0 : epochs.front().extent(1);
    if (stacked && count && epochs.size() > std::numeric_limits<std::size_t>::max() / count) {
        throw std::length_error("Too many epochs to stack");
    }
    Matrix<double> result(stacked ? epochs.size() * count : epochs.size(), stacked ? times : count);
    for (std::size_t i = 0; i < epochs.size(); ++i) {
        const auto& epoch = epochs[i];
        if (!epoch.extent(1) || epoch.extent(0) != filters.extent(1) || (stacked && epoch.extent(1) != times)) {
            throw std::invalid_argument("Check epoch channels and samples. Stacked projections require equal lengths");
        }
        const auto projected = filters * epoch;
        for (std::size_t row = 0; row < count; ++row) {
            double power = 0.0;
            for (std::size_t t = 0; t < projected.extent(1); ++t) {
                const double sample = projected[row, t];
                if (!std::isfinite(sample)) {
                    throw std::invalid_argument("Nonfinite spatial projection");
                }
                if (stacked) {
                    result[i * count + row, t] = sample;
                } else {
                    power += sample * sample;
                }
            }
            if (!stacked) {
                if (!std::isfinite(power)) {
                    throw std::invalid_argument("Component power exceeds the numeric range");
                }
                result[i, row] = power / static_cast<double>(projected.extent(1));
            }
        }
    }
    return result;
}

/** Component power means and population deviations on training epochs. @since 3.0.0 */
inline std::pair<Vector<double>, Vector<double>> spatial_moments(const Matrix<double>& filters, SpatialEpochs epochs)
{
    const auto powers = spatial_features(filters, epochs, false);
    Vector<double> means(powers.extent(1)), deviations(powers.extent(1));
    for (std::size_t col = 0; col < powers.extent(1); ++col) {
        for (std::size_t row = 0; row < powers.extent(0); ++row) {
            means[col] += powers[row, col];
        }
        means[col] /= static_cast<double>(epochs.size());
        for (std::size_t row = 0; row < powers.extent(0); ++row) {
            const double delta = powers[row, col] - means[col];
            deviations[col] += delta * delta;
        }
        deviations[col] = std::sqrt(deviations[col] / static_cast<double>(epochs.size()));
        if (!std::isfinite(deviations[col])) {
            throw std::runtime_error("Component power deviation exceeds the numeric range");
        }
    }
    return {std::move(means), std::move(deviations)};
}

/** Apply training calibration only to power features. @since 3.0.0 */
inline Matrix<double> transform_spatial(const Matrix<double>& filters, SpatialEpochs epochs, bool stacked, bool logPower,
                                        VectorView<const double> means, VectorView<const double> deviations)
{
    auto result = spatial_features(filters, epochs, stacked);
    if (!stacked) {
        for (std::size_t col = 0; col < result.extent(1); ++col) {
            for (std::size_t row = 0; row < result.extent(0); ++row) {
                auto& power = result[row, col];
                power = logPower ? std::log(std::max(1e-30, power)) : (power - means[col]) / (deviations[col] == 0 ? 1.0 : deviations[col]);
            }
        }
    }
    return result;
}

/** Select leading filter rows and transpose their matching patterns into sensor-space columns. @since 3.0.0 */
inline std::pair<Matrix<double>, Matrix<double>> select_spatial(MatrixView<const double> filters, MatrixView<const double> patterns,
                                                                int requested, bool calibrate, VectorView<const double> means, VectorView<const double> deviations)
{
    if (!filters.size() || requested <= 0 || patterns.extents() != filters.extents()) {
        throw std::invalid_argument("Filters and patterns require matching nonempty shapes and a positive component count");
    }
    const auto count = std::min(static_cast<std::size_t>(requested), filters.extent(0));
    Matrix<double> selected(count, filters.extent(1)), maps(filters.extent(1), count);
    for (std::size_t i = 0; i < filters.extent(0); ++i) {
        if (calibrate && i < count && (means.size() <= i || deviations.size() <= i || !std::isfinite(means[i]) || !std::isfinite(deviations[i]) || deviations[i] < 0)) {
            throw std::invalid_argument("Z-scoring requires a finite mean and nonnegative finite deviation per selected component");
        }
        for (std::size_t c = 0; c < filters.extent(1); ++c) {
            if (!std::isfinite(filters[i, c]) || !std::isfinite(patterns[i, c])) {
                throw std::invalid_argument("Filters and patterns must be finite");
            }
            if (i < count) {
                selected[i, c] = filters[i, c];
                maps[c, i] = patterns[i, c];
            }
        }
    }
    return {std::move(selected), std::move(maps)};
}
} // namespace mne::detail

#endif // ML_SPATIAL_POWER_P_H
