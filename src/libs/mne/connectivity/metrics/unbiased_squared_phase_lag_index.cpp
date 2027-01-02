//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2018-2026 MNE-CPP Authors
 *
 * @file     unbiased_squared_phase_lag_index.cpp
 * @author   Daniel Strohmeier <daniel.strohmeier@gmail.com>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    0.1.0
 * @date     April 2018
 * @brief    Implementation of @ref mne::UnbiasedSquaredPhaseLagIndex - the small-sample-bias-corrected estimator of squared PLI.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "unbiased_squared_phase_lag_index.h"

#include "spectral_sums_p.h"
#include "../network/network_node.h"
#include "../network/network_edge.h"
#include "../network/connectivity_network.h"
#include <mne/base/thread_pool.h>
#include <mne/base/log.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <vector>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

UnbiasedSquaredPhaseLagIndex::UnbiasedSquaredPhaseLagIndex()
{
}

//*******************************************************************************************************

ConnectivityNetwork UnbiasedSquaredPhaseLagIndex::calculate(ConnectivityData& connectivitySettings)
{
    ConnectivityNetwork finalNetwork("USPLI");

    if (connectivitySettings.empty()) {
        Log::debug("UnbiasedSquaredPhaseLagIndex::calculate - Input data is empty");
        return finalNetwork;
    }

    if (!connectivitySettings.keeps_trial_data()) {
        connectivitySettings.clearIntermediateData();
    }

    finalNetwork.set_sampling_frequency(static_cast<float>(connectivitySettings.getSamplingFrequency()));

    //Create nodes
    int rows = connectivitySettings.at(0).matData.rows();
    add_nodes(finalNetwork, rows, connectivitySettings.getNodePositions());

    // Check that iNfft >= signal length
    int iSignalLength = connectivitySettings.at(0).matData.cols();
    int iNfft = connectivitySettings.getFFTSize();

    // Generate tapers
    const auto tapers = connectivitySettings.tapers(iSignalLength);
    if (!detail::valid_spectral_trials(connectivitySettings.getTrialData(), tapers, iNfft)) {
        mne::Log::warning("Check the FFT length, taper weights and channel and sample counts across trials.");
        return finalNetwork;
    }

    // Initialize
    int iNRows = connectivitySettings.at(0).matData.rows();
    int iNFreqs = int(floor(iNfft / 2.0)) + 1;

    const int binStart = connectivitySettings.frequency_bins().first;
    const int binAmount = connectivitySettings.frequency_bins().second;

    // Pass information about the FFT length. Use iNFreqs because we only use the half spectrum
    finalNetwork.set_fft_size(iNFreqs);
    finalNetwork.set_used_freq_bins(binAmount);

    std::mutex mutex;

    std::function<void(ConnectivityData::IntermediateTrialData&)> computeLambda = [&](ConnectivityData::IntermediateTrialData& inputData) {
        compute(inputData,
                connectivitySettings.getIntermediateSumData().vecPairCsdSum,
                connectivitySettings.getIntermediateSumData().vecPairCsdImagSignSum,
                mutex,
                iNRows,
                iNFreqs,
                iNfft,
                tapers,
                binStart,
                binAmount,
                connectivitySettings.keeps_trial_data());
    };
    // Compute DSWPLV in parallel for all trials
    auto& items = connectivitySettings.getTrialData();
    ThreadPool::global().parallel_for(0, items.size(), [&](std::size_t k) { computeLambda(items[k]); });
    // Compute USPLI
    computeUSPLI(connectivitySettings,
                 finalNetwork);
    return finalNetwork;
}

//=============================================================================================================

void UnbiasedSquaredPhaseLagIndex::compute(ConnectivityData::IntermediateTrialData& inputData,
                                           std::vector<std::pair<int, MatrixXcd>>& vecPairCsdSum,
                                           std::vector<std::pair<int, MatrixXd>>& vecPairCsdImagSignSum,
                                           std::mutex& mutex,
                                           int iNRows,
                                           int iNFreqs,
                                           int iNfft,
                                           const std::pair<mne::Matrix<double>, mne::Vector<double>>& tapers,
                                           int binStart,
                                           int binAmount,
                                           bool keepTrialData)
{
    if (std::ssize(inputData.vecPairCsdImagSign) == iNRows) {
        return;
    }

    int i = 0;

    // Calculate tapered spectra if not available already
    const double weightNorm = tapers.second.norm();
    const double weightPower = weightNorm * weightNorm;
    if (!(weightPower > 0.0 && std::isfinite(weightPower))) {
        return;
    }
    if (std::ssize(inputData.vecTapSpectra) != iNRows && !inputData.computeSpectra(tapers.first.view(), tapers.second.view(), iNfft, true)) {
        return;
    }

    // Compute CSD
    if (inputData.vecPairCsd.empty()) {
        bool bNfftEven = false;
        if (iNfft % 2 == 0) {
            bNfftEven = true;
        }


        for (i = 0; i < iNRows; ++i) {
            MatrixXcd matCsd = MatrixXcd::Zero(iNRows, binAmount);
            detail::cross_spectral_row(inputData.vecTapSpectra, i, binStart, binAmount, iNFreqs, bNfftEven, weightPower, matCsd);
            inputData.vecPairCsd.emplace_back(i, std::move(matCsd));
            inputData.vecPairCsdImagSign.push_back(std::pair<int, MatrixXd>(i, inputData.vecPairCsd.back().second.imag().cwiseSign()));
        }

        const std::lock_guard lock(mutex);
        detail::accumulate_spectral_pairs(vecPairCsdSum, inputData.vecPairCsd);
        detail::accumulate_spectral_pairs(vecPairCsdImagSignSum, inputData.vecPairCsdImagSign);
    } else if (inputData.vecPairCsdImagSign.empty()) {
        for (i = 0; i < std::ssize(inputData.vecPairCsd); ++i) {
            inputData.vecPairCsdImagSign.push_back(std::pair<int, MatrixXd>(i, inputData.vecPairCsd.at(i).second.imag().cwiseSign()));
        }

        const std::lock_guard lock(mutex);
        detail::accumulate_spectral_pairs(vecPairCsdImagSignSum, inputData.vecPairCsdImagSign);
    }

    if (!keepTrialData) {
        inputData.vecPairCsd.clear();
        inputData.vecTapSpectra.clear();
        inputData.vecPairCsdImagSign.clear();
    }
}

//=============================================================================================================

void UnbiasedSquaredPhaseLagIndex::computeUSPLI(ConnectivityData& connectivitySettings,
                                                ConnectivityNetwork& finalNetwork)
{
    // Compute final DSWPLV and create the ConnectivityNetwork
    MatrixXd matNom;
    MatrixXd matWeight;
    int j = 0;
    double dNTrials = double(connectivitySettings.size() - 1.0);

    for (int i = 0; i < std::ssize(connectivitySettings.getIntermediateSumData().vecPairCsdImagSignSum); ++i) {
        matNom = connectivitySettings.getIntermediateSumData().vecPairCsdImagSignSum.at(i).second.cwiseAbs() / connectivitySettings.size();
        matNom = (connectivitySettings.size() * matNom.array().square() - 1.0) / dNTrials;

        for (j = i; j < matNom.rows(); ++j) {
            matWeight = matNom.row(j).transpose();

            finalNetwork.add_edge(NetworkEdge(i, j, std::move(matWeight)));
        }
    }
}
