//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     simulate.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Simulation utilities implementation.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "simulate.h"
#include <mne/base/portable_random.h>
#include <mne/base/placement_issue.h>

#include <mne/base/log.h>
#include <mne/base/strong_index.h>
#include <mne/inv/source_estimate.h>
#include <mne/inv/inv_convenience.h>
#include <mne/core/channel_name.h>
#include <mne/core/evoked.h>
#include <mne/core/info.h>
#include <mne/core/covariance.h>
#include <mne/fwd/forward.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Dense>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <iterator>
#include <optional>
#include <random>
#include <string_view>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINE FUNCTIONS
//=============================================================================================================

namespace
{

/**
 * The rows of the active vertices in an estimate with one row per vertex of @p allVertices, source space after source
 * space; a vertex is looked up in its own source space only.
 *
 * @return The rows, or nothing (with a warning) if an active vertex is not in its source space.
 */
std::optional<std::vector<Index>> active_rows(const std::vector<std::vector<VertexIndex>>& activeVertices,
                                              const std::vector<std::vector<VertexIndex>>& allVertices,
                                              std::string_view caller)
{
    if (activeVertices.size() > allVertices.size()) {
        Log::warning("[{}] {} lists of active vertices for {} source spaces.", caller, activeVertices.size(), allVertices.size());
        return std::nullopt;
    }
    std::vector<Index> rows;
    Index offset = 0;
    for (std::size_t h = 0; h < allVertices.size(); ++h) {
        if (h < activeVertices.size()) {
            for (const VertexIndex vertex : activeVertices[h]) {
                const auto hit = std::ranges::find(allVertices[h], vertex);
                if (hit == allVertices[h].end()) {
                    Log::warning("{} [{}] Active vertex {} is not in source space {}.", mne::placement_issue_tag(mne::PlacementIssue::VertexNotInSourceSpace), caller, vertex, h);
                    return std::nullopt;
                }
                rows.push_back(offset + std::distance(allVertices[h].begin(), hit));
            }
        }
        offset += std::ssize(allVertices[h]);
    }
    return rows;
}

/**
 * @return An estimate with one row per vertex of @p allVertices, source space after source space, the split between
 *         the hemispheres set when there are two.
 */
SourceEstimate estimate_on(MatrixXd data, const std::vector<std::vector<VertexIndex>>& allVertices, float tmin, float tstep)
{
    std::vector<VertexIndex> vertices;
    for (const std::vector<VertexIndex>& space : allVertices) {
        vertices.insert(vertices.end(), space.begin(), space.end());
    }
    SourceEstimate stc(std::move(data), std::move(vertices), tmin, tstep);
    if (allVertices.size() == 2) {
        stc.nVerticesLh = static_cast<int>(allVertices[0].size());
    }
    return stc;
}

} // namespace

//=============================================================================================================

SourceEstimate mne::simulate_stc(
    const std::vector<std::vector<VertexIndex>>& activeVertices,
    const std::vector<std::vector<VertexIndex>>& allVertices,
    const SimulateSTCParams& params)
{
    Index nAll = 0;
    for (const std::vector<VertexIndex>& space : allVertices) {
        nAll += std::ssize(space);
    }
    const float tstep = 1.0f / params.sfreq;
    const int nTimes = static_cast<int>(params.duration * params.sfreq);

    if (nTimes <= 0 || nAll <= 0) {
        Log::warning("[simulate_stc] Invalid parameters.");
        return SourceEstimate();
    }

    const std::optional<std::vector<Index>> activeRows = active_rows(activeVertices, allVertices, "simulate_stc");
    if (!activeRows) {
        return SourceEstimate();
    }

    // Generate Gaussian-envelope waveforms for each active source
    MatrixXd data = MatrixXd::Zero(nAll, nTimes);

    std::mt19937 gen(params.seed);

    for (const Index row : *activeRows) {
        // Center the Gaussian at a random fraction of the duration
        double centerFrac = random_uniform(gen, 0.2, 0.8);
        double centerSample = centerFrac * nTimes;
        double sigma = nTimes * 0.1; // 10% of duration

        for (int t = 0; t < nTimes; ++t) {
            double exponent = -0.5 * std::pow((t - centerSample) / sigma, 2.0);
            data(row, t) = std::exp(exponent);
        }
    }

    return estimate_on(std::move(data), allVertices, params.tmin, tstep);
}

//=============================================================================================================

SourceEstimate mne::simulate_stc_from_waveforms(
    const MatrixXd& waveforms,
    const std::vector<std::vector<VertexIndex>>& activeVertices,
    const std::vector<std::vector<VertexIndex>>& allVertices,
    float tmin,
    float tstep)
{
    const std::optional<std::vector<Index>> activeRows = active_rows(activeVertices, allVertices, "simulate_stc_from_waveforms");
    if (!activeRows) {
        return SourceEstimate();
    }
    if (waveforms.rows() != std::ssize(*activeRows)) {
        Log::warning("[simulate_stc_from_waveforms] {} waveforms for {} active vertices.", waveforms.rows(), activeRows->size());
        return SourceEstimate();
    }

    Index nAll = 0;
    for (const std::vector<VertexIndex>& space : allVertices) {
        nAll += std::ssize(space);
    }
    MatrixXd data = MatrixXd::Zero(nAll, waveforms.cols());
    for (Index a = 0; a < waveforms.rows(); ++a) {
        data.row((*activeRows)[static_cast<std::size_t>(a)]) = waveforms.row(a);
    }

    return estimate_on(std::move(data), allVertices, tmin, tstep);
}

//=============================================================================================================

Evoked mne::simulate_evoked(
    const Forward& fwd,
    const SourceEstimate& stc,
    const Info& info,
    const Covariance& noiseCov,
    int nave,
    int seed)
{
    // First generate noiseless data
    Evoked evoked = simulate_evoked_noiseless(fwd, stc, info);

    if (evoked.data.size() == 0)
        return evoked;

    const int nChan = static_cast<int>(static_cast<Eigen::Index>(evoked.data.extent(0)));
    const int nTimes = static_cast<int>(static_cast<Eigen::Index>(evoked.data.extent(1)));

    // Add noise from covariance
    if (noiseCov.data.size() > 0) {
        // Coloured like mne.simulation.simulate_evoked: the colourer of the prepared covariance (SSP applied,
        // MEG and EEG decomposed separately), so the noise has no MEG-EEG covariance; divided by sqrt(nave).
        if (!std::ranges::all_of(evoked.info.ch_names, [&noiseCov](const std::string& name) { return has_channel(noiseCov.names, name); })) {
            Log::warning("[simulate_evoked] Noise covariance does not cover the forward channels.");
            return evoked;
        }
        const Covariance prepared = noiseCov.prepare_noise_cov(evoked.info, evoked.info.ch_names);
        const MatrixXd sqrtCov = Eigen::Map<const Eigen::MatrixXd>(prepared.eigvec.data_handle(), static_cast<Eigen::Index>(prepared.eigvec.extent(0)), static_cast<Eigen::Index>(prepared.eigvec.extent(1))).transpose() * Eigen::Map<const Eigen::VectorXd>(prepared.eig.data(), std::ssize(prepared.eig)).cwiseMax(0.0).cwiseSqrt().asDiagonal();

        std::mt19937 gen(seed);
        MatrixXd noise(nChan, nTimes);
        for (int i = 0; i < nChan; ++i) {
            for (int j = 0; j < nTimes; ++j) {
                noise(i, j) = random_normal(gen);
            }
        }

        double scaleFactor = 1.0 / std::sqrt(static_cast<double>(nave));
        Eigen::Map<Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))) += sqrtCov * noise * scaleFactor;
    }

    evoked.nave = nave;
    return evoked;
}

//=============================================================================================================

Evoked mne::simulate_evoked_noiseless(
    const Forward& fwd,
    const SourceEstimate& stc,
    const Info& info)
{
    return mne::apply_forward(fwd, stc, info);
}
