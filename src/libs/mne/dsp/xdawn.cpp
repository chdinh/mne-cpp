//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     xdawn.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.1.0
 * @date     March 2026
 * @brief    Implementation of the Xdawn class.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "xdawn.h"

#include <mne/base/log.h>
#include <mne/core/epochs.h>
#include <mne/math/linalg.h>
#include <mne/math/linalg_kernels.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// PRIVATE HELPERS
//=============================================================================================================

namespace
{

MatrixView<const double> epoch_samples(const EpochData& epoch)
{
    return MatrixView<const double>{epoch.data.data_handle(), static_cast<std::size_t>(static_cast<Eigen::Index>(epoch.data.extent(0))), static_cast<std::size_t>(static_cast<Eigen::Index>(epoch.data.extent(1)))};
}

bool finite_samples(MatrixView<const double> samples)
{
    return std::ranges::all_of(std::span(samples.data_handle(), samples.size()), [](double value) { return std::isfinite(value); });
}

Matrix<double> project(MatrixView<const double> filters, MatrixView<const double> epoch)
{
    if (!filters.size() || filters.extent(0) != epoch.extent(0) || !epoch.size() || !finite_samples(epoch) || !finite_samples(filters)) {
        return {};
    }
    Matrix<double> weights(filters.extent(1), filters.extent(0));
    for (std::size_t ch = 0; ch < filters.extent(0); ++ch) {
        for (std::size_t k = 0; k < filters.extent(1); ++k) {
            weights[k, ch] = filters[ch, k];
        }
    }
    Matrix<double> result(weights.extent(0), epoch.extent(1));
    if (!linalg::matrix_product(weights.view(), epoch, result.view()) || !finite_samples(result)) {
        return {};
    }
    return result;
}

} // namespace

//=============================================================================================================
// MEMBER DEFINITIONS
//=============================================================================================================

Xdawn Xdawn::fit(std::span<const EpochData> epochs, int targetEvent, int nComponents, double dReg)
{
    std::vector<MatrixView<const double>> accepted;
    std::vector<int> events;
    const EpochData* reference = nullptr;
    for (const auto& epoch : epochs) {
        if (epoch.isRejected()) {
            continue;
        }
        if (!reference) {
            reference = &epoch;
        }
        if (!std::isfinite(epoch.tmin) || !std::isfinite(epoch.tmax) || epoch.tmax < epoch.tmin ||
            epoch.tmin != reference->tmin || epoch.tmax != reference->tmax) {
            Log::warning("Xdawn::fit: accepted epochs must share a finite time grid.");
            Xdawn invalid;
            invalid.iTargetEvent = targetEvent;
            return invalid;
        }
        accepted.push_back(epoch_samples(epoch));
        events.push_back(epoch.event);
    }
    return fit(accepted, events, targetEvent, nComponents, dReg);
}

//=============================================================================================================

Xdawn Xdawn::fit(std::span<const MatrixView<const double>> epochs, VectorView<const int> events,
                 int targetEvent, int nComponents, double dReg)
{
    Xdawn result;
    result.iTargetEvent = targetEvent;
    if (epochs.empty() || !epochs.front().size() || events.size() != epochs.size() || nComponents <= 0 || !std::isfinite(dReg) || dReg < 0) {
        Log::warning("Xdawn::fit: provide accepted epochs, one event per epoch, positive component count and nonnegative regularization.");
        return result;
    }
    const auto channels = epochs.front().extent(0);
    const auto samples = epochs.front().extent(1);
    struct ClassAverage
    {
        Matrix<double> evoked;
        std::size_t count = 0;
    };
    std::map<int, ClassAverage> classes;
    for (std::size_t i = 0; i < epochs.size(); ++i) {
        const auto epoch = epochs[i];
        if (epoch.extents() != epochs.front().extents() || !finite_samples(epoch)) {
            Log::warning("Xdawn::fit: epochs must have matching shapes and finite samples.");
            return result;
        }
        auto& average = classes[events[i]];
        if (!average.count) {
            average.evoked = Matrix<double>(channels, samples);
        }
        ++average.count;
        for (std::size_t j = 0; j < epoch.size(); ++j) {
            average.evoked.data_handle()[j] += epoch.data_handle()[j];
        }
    }
    if (!classes.contains(targetEvent)) {
        Log::warning("Xdawn::fit: no accepted epochs for target event {}.", targetEvent);
        return result;
    }

    // Within-class residuals sum to zero. Total second moment = residual moment + class means' moment.
    Matrix<double> evokedMoment(channels, channels);
    for (auto& entry : classes) {
        auto& average = entry.second;
        const double count = static_cast<double>(average.count);
        average.evoked /= count;
        evokedMoment += count * (average.evoked * average.evoked.T());
    }
    Matrix<double> noise(channels, channels), residual(channels, samples);
    for (std::size_t i = 0; i < epochs.size(); ++i) {
        const auto& mean = classes.at(events[i]).evoked;
        for (std::size_t j = 0; j < residual.size(); ++j) {
            residual.data_handle()[j] = epochs[i].data_handle()[j] - mean.data_handle()[j];
        }
        noise += residual * residual.T();
    }
    const double n = static_cast<double>(epochs.size()) * static_cast<double>(samples);
    const auto dataCov = (noise + evokedMoment) / n;
    result.matNoiseCov = noise / n;
    result.matTargetEvoked = std::move(classes.at(targetEvent).evoked);
    result.matSignalCov = result.matTargetEvoked * result.matTargetEvoked.T() / static_cast<double>(samples);

    // All thresholds and loading must respect the physical signal units, including tesla.
    double trace = 0.0;
    for (std::size_t ch = 0; ch < channels; ++ch) {
        trace += result.matNoiseCov[ch, ch];
    }
    if (!(trace > 0.0) || !std::isfinite(trace)) {
        Log::warning("Xdawn::fit: no measurable residual noise. Provide repeated trials per class.");
        return result;
    }
    auto regularized = result.matNoiseCov;
    const double loading = dReg * (trace / static_cast<double>(channels));
    for (std::size_t ch = 0; ch < channels; ++ch) {
        regularized[ch, ch] += loading;
    }
    Matrix<double> eigenvectors(channels, channels);
    Vector<double> values(channels);
    if (!linalg::generalized_eigh(result.matSignalCov.view(), regularized.view(), values.view(), eigenvectors.view()) || !(values[channels - 1] > 0.0)) {
        Log::warning("Xdawn::fit: check the target evoked response and residual rank, or increase regularization.");
        return result;
    }
    const auto keep = std::min(channels, static_cast<std::size_t>(nComponents));
    Matrix<double> filters(channels, keep);
    Vector<double> spectrum(keep);
    for (std::size_t i = 0; i < keep; ++i) {
        const auto j = channels - 1 - i;
        spectrum[i] = values[j];
        for (std::size_t ch = 0; ch < channels; ++ch) {
            filters[ch, i] = eigenvectors[ch, j];
        }
    }
    const auto projected = dataCov * filters;
    const auto gram = filters.T() * projected;
    try {
        result.matPatterns = projected * Linalg::pinv(gram);
    } catch (const std::runtime_error& error) {
        Log::warning("Xdawn::fit: pattern estimation failed: {}", error.what());
        return result;
    }
    if (!finite_samples(result.matPatterns)) {
        Log::warning("Xdawn::fit: pattern estimation exceeded the numeric range.");
        return result;
    }
    result.matFilters = std::move(filters);
    result.vecEigenvalues = std::move(spectrum);
    result.bValid = true;
    return result;
}

//=============================================================================================================

Matrix<double> Xdawn::apply(MatrixView<const double> matEpoch) const
{
    return bValid ? project(matFilters, matEpoch) : Matrix<double>{};
}

//=============================================================================================================

Matrix<double> Xdawn::denoise(MatrixView<const double> matEpoch, int nComponents) const
{
    if (!bValid) {
        Matrix<double> unchanged(matEpoch.extent(0), matEpoch.extent(1));
        std::copy_n(matEpoch.data_handle(), matEpoch.size(), unchanged.data_handle());
        return unchanged;
    }
    if (!matFilters.size() || matFilters.view().extents() != matPatterns.view().extents() || matFilters.extent(0) != matEpoch.extent(0)) {
        return {};
    }
    const auto keep = nComponents > 0 ? std::min(static_cast<std::size_t>(nComponents), matFilters.extent(1)) : matFilters.extent(1);
    const auto components = project(MatrixView<const double>{matFilters.data_handle(), matFilters.extent(0), keep}, matEpoch);
    if (!components.size()) {
        return {};
    }
    Matrix<double> result(matEpoch.extent(0), matEpoch.extent(1));
    const MatrixView<const double> patterns(matPatterns.data_handle(), matPatterns.extent(0), keep);
    if (!linalg::matrix_product(patterns, components.view(), result.view()) || !finite_samples(result)) {
        return {};
    }
    return result;
}

//=============================================================================================================

std::vector<EpochData> Xdawn::denoiseEpochs(std::vector<EpochData> epochs, int nComponents) const
{
    if (!bValid) {
        return epochs;
    }
    for (auto& epoch : epochs) {
        const auto clean = denoise(epoch_samples(epoch), nComponents);
        if (!clean.size()) {
            Log::warning("Xdawn::denoiseEpochs: incompatible channel count or nonfinite samples.");
            return {};
        }
        std::copy_n(clean.data_handle(), clean.size(), epoch.data.data_handle());
    }
    return epochs;
}

//=============================================================================================================

Matrix<double> XdawnTransformer::transform(MatrixView<const double> matEpoch) const
{
    if (nComponents <= 0 || classXdawns.empty() || !matEpoch.size()) {
        return {};
    }
    const auto keep = static_cast<std::size_t>(nComponents);
    if (classXdawns.size() > std::numeric_limits<std::size_t>::max() / keep) {
        return {};
    }
    for (const auto& model : classXdawns) {
        if (!model.bValid || model.matFilters.extent(0) != matEpoch.extent(0) || model.matFilters.extent(1) < keep) {
            return {};
        }
    }
    Matrix<double> filters(matEpoch.extent(0), classXdawns.size() * keep);
    const auto block = matEpoch.extent(0) * keep;
    for (std::size_t c = 0; c < classXdawns.size(); ++c) {
        std::copy_n(classXdawns[c].matFilters.data_handle(), block, filters.data_handle() + c * block);
    }
    return project(filters, matEpoch);
}
