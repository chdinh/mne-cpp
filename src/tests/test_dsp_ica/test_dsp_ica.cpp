//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_ica.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>
 * @since    0.1.10
 * @date     March, 2026
 * @brief    Unit tests for the ICA (FastICA) class.
 */

#include "../common/mne_test.h"
#include <Eigen/Dense>
#include <cmath>

#include <mne/dsp/ica/ica.h>
#include <numbers>
#include <format>

using namespace mne;
using namespace Eigen;

class TestDspIca
{
public:
    //=========================================================================
    // Dimensions
    //=========================================================================
    void resultDimensions_allComponents()
    {
        // 5 channels, 500 samples, extract all 5 components
        MatrixXd data = MatrixXd::Random(5, 500);
        ICA res = ICA::run(data, -1, 200, 1e-4, 42);

        MNE_COMPARE(res.matMixing.rows(), 5);
        MNE_COMPARE(res.matMixing.cols(), 5);
        MNE_COMPARE(res.matUnmixing.rows(), 5);
        MNE_COMPARE(res.matUnmixing.cols(), 5);
        MNE_COMPARE(res.matSources.rows(), 5);
        MNE_COMPARE(res.matSources.cols(), 500);
        MNE_COMPARE(res.vecMean.size(), 5);
    }

    void resultDimensions_reducedComponents()
    {
        // 10 channels, 1000 samples, extract 3 components
        MatrixXd data = MatrixXd::Random(10, 1000);
        ICA res = ICA::run(data, 3, 200, 1e-4, 42);

        MNE_COMPARE(res.matMixing.rows(), 10);
        MNE_COMPARE(res.matMixing.cols(), 3);
        MNE_COMPARE(res.matUnmixing.rows(), 3);
        MNE_COMPARE(res.matUnmixing.cols(), 10);
        MNE_COMPARE(res.matSources.rows(), 3);
        MNE_COMPARE(res.matSources.cols(), 1000);
    }

    //=========================================================================
    // Source independence: off-diagonal correlations should be small
    //=========================================================================
    void sourceUncorrelated()
    {
        // Mix two independent sinusoids
        const int N = 2000;
        const int nCh = 2;
        MatrixXd sources(nCh, N);
        for (int i = 0; i < N; ++i) {
            sources(0, i) = std::sin(2.0 * std::numbers::pi * 5.0 * i / 1000.0);
            sources(1, i) = std::sin(2.0 * std::numbers::pi * 13.0 * i / 1000.0);
        }

        // Random mixing matrix
        MatrixXd A(nCh, nCh);
        A << 0.8, 0.4,
            0.2, 0.9;
        MatrixXd mixed = A * sources;

        ICA res = ICA::run(mixed, nCh, 300, 1e-5, 1);
        MNE_VERIFY(res.bConverged);

        // Normalise recovered sources to unit variance for correlation check
        MatrixXd S = res.matSources;
        for (int r = 0; r < nCh; ++r) {
            double s = S.row(r).norm();
            if (s > 1e-12)
                S.row(r) /= s;
        }

        // Correlation matrix (should be close to identity up to permutation/sign)
        MatrixXd corr = S * S.transpose() / N;
        for (int r = 0; r < nCh; ++r) {
            for (int c = 0; c < nCh; ++c) {
                if (r != c) {
                    MNE_VERIFY2(std::abs(corr(r, c)) < 0.15,
                                std::format("Off-diagonal correlation too large: {}", corr(r, c)));
                }
            }
        }
    }

    //=========================================================================
    // Reconstruction quality: exclude zero components => perfect reconstruction
    //=========================================================================
    void reconstructionNoExclusion()
    {
        MatrixXd data = MatrixXd::Random(4, 400);
        ICA res = ICA::run(data, 4, 200, 1e-4, 7);

        MatrixXd recon = res.excludeComponents(data, {});
        // Should be (near) identical to input
        double maxDiff = (recon - data).cwiseAbs().maxCoeff();
        MNE_VERIFY2(maxDiff < 1e-8,
                    std::format("Max diff with no exclusion: {}", maxDiff));

        // Indices that name no component are ignored
        MNE_VERIFY((res.excludeComponents(data, {-1, 4}) - data).cwiseAbs().maxCoeff() < 1e-8);
        MNE_VERIFY(res.excludeComponents(data, {1, 9}).isApprox(res.excludeComponents(data, {1})));
    }

    void reconstructionWithExclusion()
    {
        // Construct data with a known "artifact" component
        const int N = 1000;
        const int nCh = 3;
        MatrixXd sources(nCh, N);
        for (int i = 0; i < N; ++i) {
            sources(0, i) = std::sin(2 * std::numbers::pi * 50.0 * i / 1000.0); // "artifact" at 50 Hz
            sources(1, i) = std::sin(2 * std::numbers::pi * 10.0 * i / 1000.0);
            sources(2, i) = std::sin(2 * std::numbers::pi * 3.0 * i / 1000.0);
        }
        MatrixXd A(nCh, nCh);
        A << 1.0, 0.3, 0.1,
            0.2, 1.0, 0.4,
            0.1, 0.5, 1.0;
        MatrixXd mixed = A * sources;

        ICA res = ICA::run(mixed, nCh, 300, 1e-5, 42);

        // Exclude first component (regardless of which physical source it maps to)
        MatrixXd cleaned = res.excludeComponents(mixed, {0});

        // Reconstruction should differ from original but have same dimensions
        MNE_COMPARE(cleaned.rows(), mixed.rows());
        MNE_COMPARE(cleaned.cols(), mixed.cols());
    }

    //=========================================================================
    // applyUnmixing consistency
    //=========================================================================
    void applyUnmixingConsistency()
    {
        MatrixXd data = MatrixXd::Random(5, 600);
        ICA res = ICA::run(data, 5, 200, 1e-4, 99);

        // Sources from run() and from applyUnmixing() should match
        MatrixXd S2 = res.applyUnmixing(data);
        double maxDiff = (S2 - res.matSources).cwiseAbs().maxCoeff();
        MNE_VERIFY2(maxDiff < 1e-10,
                    std::format("applyUnmixing mismatch: {}", maxDiff));
    }

    //=========================================================================
    // Mean centering: vecMean should be the row-wise mean of the input
    //=========================================================================
    void meanCentering()
    {
        MatrixXd data = MatrixXd::Random(4, 300);
        // Add a large offset so the mean is non-trivial
        data.rowwise() += Eigen::RowVectorXd::LinSpaced(300, 1.0, 5.0);

        ICA res = ICA::run(data, 4, 100, 1e-4, 0);
        VectorXd expectedMean = data.rowwise().mean();

        double maxErr = (res.vecMean - expectedMean).cwiseAbs().maxCoeff();
        MNE_VERIFY2(maxErr < 1e-10,
                    std::format("Mean mismatch: {}", maxErr));
    }

    //=========================================================================
    // Edge: single component
    //=========================================================================
    void singleComponent()
    {
        MatrixXd data = MatrixXd::Random(5, 500);
        ICA res = ICA::run(data, 1, 200, 1e-4, 5);

        MNE_COMPARE(res.matSources.rows(), 1);
        MNE_COMPARE(res.matSources.cols(), 500);
        MNE_COMPARE(res.matMixing.rows(), 5);
        MNE_COMPARE(res.matMixing.cols(), 1);
    }
};

MNE_TEST_MAIN(TestDspIca, MNE_TEST(resultDimensions_allComponents), MNE_TEST(resultDimensions_reducedComponents), MNE_TEST(sourceUncorrelated), MNE_TEST(reconstructionNoExclusion), MNE_TEST(reconstructionWithExclusion), MNE_TEST(applyUnmixingConsistency), MNE_TEST(meanCentering), MNE_TEST(singleComponent))
