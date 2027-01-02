//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2018-2026 MNE-CPP Authors
 *
 * @file     coherency.cpp
 * @author   Daniel Strohmeier <daniel.strohmeier@gmail.com>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    0.1.0
 * @date     April 2018
 * @brief    Implementation of @ref mne::Coherency - shared cross/auto-spectral core for coherence and the volume-conduction-robust imaginary coherence of Nolte et al. (2004).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "coherency.h"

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

Coherency::Coherency()
{
}

//=============================================================================================================

void Coherency::calculateAbs(ConnectivityNetwork& finalNetwork,
                             ConnectivityData& connectivitySettings)
{
    if (connectivitySettings.empty()) {
        Log::debug("Coherency::calculateReal - Input data is empty");
        return;
    }

    int iSignalLength = connectivitySettings.at(0).matData.cols();
    int iNfft = connectivitySettings.getFFTSize();

    // Generate tapers
    const auto tapers = connectivitySettings.tapers(iSignalLength);
    if (!detail::valid_spectral_trials(connectivitySettings.getTrialData(), tapers, iNfft)) {
        mne::Log::warning("Check the FFT length, taper weights and channel and sample counts across trials.");
        return;
    }

    // Initialize vecPsdAvg and vecCsdAvg
    int iNRows = connectivitySettings.at(0).matData.rows();
    int iNFreqs = int(floor(iNfft / 2.0)) + 1;
    const int binStart = connectivitySettings.frequency_bins().first;
    const int binAmount = connectivitySettings.frequency_bins().second;

    // Compute PSD/CSD for each trial
    std::mutex mutex;

    std::function<void(ConnectivityData::IntermediateTrialData&)> computeLambda = [&](ConnectivityData::IntermediateTrialData& inputData) {
        compute(inputData,
                connectivitySettings.getIntermediateSumData().matPsdSum,
                connectivitySettings.getIntermediateSumData().vecPairCsdSum,
                mutex,
                iNRows,
                iNFreqs,
                iNfft,
                tapers,
                binStart,
                binAmount,
                connectivitySettings.keeps_trial_data());
    };
    auto& items = connectivitySettings.getTrialData();
    ThreadPool::global().parallel_for(0, items.size(), [&](std::size_t k) { computeLambda(items[k]); });
    // Compute CSD/sqrt(PSD_X * PSD_Y)
    const MatrixXd& matPsdSum = connectivitySettings.getIntermediateSumData().matPsdSum;
    const auto rows = ThreadPool::global().parallel_map(connectivitySettings.getIntermediateSumData().vecPairCsdSum,
                                                        [&matPsdSum](const std::pair<int, MatrixXcd>& pairInput) { return rowEdges(pairInput, matPsdSum, false); });
    for (const std::vector<NetworkEdge>& row : rows) {
        for (const NetworkEdge& edge : row) {
            finalNetwork.add_edge(edge);
        }
    }
}

//=============================================================================================================

void Coherency::calculateImag(ConnectivityNetwork& finalNetwork,
                              ConnectivityData& connectivitySettings)
{
    if (connectivitySettings.empty()) {
        Log::debug("Coherency::calculateImag - Input data is empty");
        return;
    }

    int iSignalLength = connectivitySettings.at(0).matData.cols();
    int iNfft = connectivitySettings.getFFTSize();

    // Generate tapers
    const auto tapers = connectivitySettings.tapers(iSignalLength);
    if (!detail::valid_spectral_trials(connectivitySettings.getTrialData(), tapers, iNfft)) {
        mne::Log::warning("Check the FFT length, taper weights and channel and sample counts across trials.");
        return;
    }

    // Initialize vecPsdAvg and vecCsdAvg
    int iNRows = connectivitySettings.at(0).matData.rows();
    int iNFreqs = int(floor(iNfft / 2.0)) + 1;
    const int binStart = connectivitySettings.frequency_bins().first;
    const int binAmount = connectivitySettings.frequency_bins().second;

    // Compute PSD/CSD for each trial
    std::mutex mutex;

    std::function<void(ConnectivityData::IntermediateTrialData&)> computeLambda = [&](ConnectivityData::IntermediateTrialData& inputData) {
        compute(inputData,
                connectivitySettings.getIntermediateSumData().matPsdSum,
                connectivitySettings.getIntermediateSumData().vecPairCsdSum,
                mutex,
                iNRows,
                iNFreqs,
                iNfft,
                tapers,
                binStart,
                binAmount,
                connectivitySettings.keeps_trial_data());
    };
    auto& items = connectivitySettings.getTrialData();
    ThreadPool::global().parallel_for(0, items.size(), [&](std::size_t k) { computeLambda(items[k]); });
    // Compute CSD/sqrt(PSD_X * PSD_Y)
    const MatrixXd& matPsdSum = connectivitySettings.getIntermediateSumData().matPsdSum;
    const auto rows = ThreadPool::global().parallel_map(connectivitySettings.getIntermediateSumData().vecPairCsdSum,
                                                        [&matPsdSum](const std::pair<int, MatrixXcd>& pairInput) { return rowEdges(pairInput, matPsdSum, true); });
    for (const std::vector<NetworkEdge>& row : rows) {
        for (const NetworkEdge& edge : row) {
            finalNetwork.add_edge(edge);
        }
    }
}

//=============================================================================================================

void Coherency::compute(ConnectivityData::IntermediateTrialData& inputData,
                        MatrixXd& matPsdSum,
                        std::vector<std::pair<int, MatrixXcd>>& vecPairCsdSum,
                        std::mutex& mutex,
                        int iNRows,
                        int iNFreqs,
                        int iNfft,
                        const std::pair<mne::Matrix<double>, mne::Vector<double>>& tapers,
                        int binStart,
                        int binAmount,
                        bool keepTrialData)
{
    // A phase-lag metric may have computed the cross-spectra of the trial already, but not its spectra
    const bool hasPsd = inputData.matPsd.rows() == iNRows && inputData.matPsd.cols() == binAmount;
    const bool hasCsd = std::ssize(inputData.vecPairCsd) == iNRows;
    if (hasPsd && hasCsd) {
        return;
    }

    // Demean the channels before tapering.
    bool bNfftEven = false;
    if (iNfft % 2 == 0) {
        bNfftEven = true;
    }

    int i = 0, j = 0;

    const double weightNorm = tapers.second.norm();
    const double weightPower = weightNorm * weightNorm;
    if (!(weightPower > 0.0 && std::isfinite(weightPower))) {
        return;
    }
    if (std::ssize(inputData.vecTapSpectra) != iNRows && !inputData.computeSpectra(tapers.first.view(), tapers.second.view(), iNfft, true)) {
        return;
    }

    if (!hasPsd) {
        const double denomPSD = weightPower / 2.0;
        inputData.matPsd = MatrixXd(iNRows, binAmount);

        for (i = 0; i < iNRows; ++i) {
            // Compute PSD (average over tapers if necessary).
            const auto& spectrum = inputData.vecTapSpectra[i];
            for (int bin = 0; bin < binAmount; ++bin) {
                double sum = 0.0;
                for (std::size_t k = 0; k < spectrum.extent(0); ++k) {
                    sum += std::norm(spectrum[k, binStart + bin]);
                }
                inputData.matPsd(i, bin) = sum / denomPSD;
            }

            // Divide first and last element by 2 due to half spectrum
            if (binStart == 0) {
                inputData.matPsd.row(i)(0) /= 2.0;
            }

            if (bNfftEven && binStart + binAmount >= iNFreqs) {
                inputData.matPsd.row(i).tail(1) /= 2.0;
            }
        }

        {
            const std::lock_guard lock(mutex);

            if (matPsdSum.rows() == 0 || matPsdSum.cols() == 0) {
                matPsdSum = inputData.matPsd;
            } else {
                matPsdSum += inputData.matPsd;
            }
        }
    }
    // Compute CSD
    if (!hasCsd) {
        inputData.vecPairCsd.clear();


        for (i = 0; i < iNRows; ++i) {
            MatrixXcd matCsd = MatrixXcd::Zero(iNRows, binAmount);
            detail::cross_spectral_row(inputData.vecTapSpectra, i, binStart, binAmount, iNFreqs, bNfftEven, weightPower, matCsd);
            inputData.vecPairCsd.emplace_back(i, std::move(matCsd));
        }

        {
            const std::lock_guard lock(mutex);

            if (vecPairCsdSum.empty()) {
                vecPairCsdSum = inputData.vecPairCsd;
            } else {
                for (j = 0; j < std::ssize(vecPairCsdSum); ++j) {
                    vecPairCsdSum[j].second += inputData.vecPairCsd.at(j).second;
                }
            }
        }
    }
    //Do not store data to save memory
    if (!keepTrialData) {
        inputData.vecPairCsd.clear();
        inputData.vecTapSpectra.clear();
    }
}

//=============================================================================================================

std::vector<NetworkEdge> Coherency::rowEdges(const std::pair<int, MatrixXcd>& pairInput,
                                             const MatrixXd& matPsdSum,
                                             bool imaginary)
{
    MatrixXd matPSDtmp(matPsdSum.rows(), matPsdSum.cols());
    RowVectorXd rowPsdSum = matPsdSum.row(pairInput.first);

    for (int j = 0; j < matPSDtmp.rows(); ++j) {
        matPSDtmp.row(j) = rowPsdSum.cwiseProduct(matPsdSum.row(j));
    }

    // Average. Note that the number of trials cancel each other out.
    const MatrixXcd matCohy = pairInput.second.cwiseQuotient(matPSDtmp.cwiseSqrt());

    const int i = pairInput.first;
    std::vector<NetworkEdge> edges;
    edges.reserve(static_cast<std::size_t>(std::max<Eigen::Index>(matCohy.rows() - i, 0)));
    for (int j = i; j < matCohy.rows(); ++j) {
        MatrixXd matWeight = imaginary ? MatrixXd(matCohy.row(j).imag().transpose()) : MatrixXd(matCohy.row(j).cwiseAbs().transpose());
        edges.emplace_back(i, j, std::move(matWeight));
    }
    return edges;
}
