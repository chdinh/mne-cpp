//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_infomax.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Tests for Extended Infomax ICA.
 *           Uses synthetic source mixtures with known ground truth.
 *           Validates unmixing recovery via correlation (Amari-like metric).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/dsp/ica/extended_infomax.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/Dense>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <random>
#include <cmath>
#include <format>
#include <algorithm>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * DECLARE CLASS TestDspInfomax
 *
 * @brief Tests for Extended Infomax ICA.
 */
class TestDspInfomax
{
public:
    void initTestCase();

    void testOutputDimensions();
    void testUnmixingMixingInverse();
    void testConvergence();
    void testDeterminism();
    void testSuperGaussianRecovery();
    void testReducedComponents();
    void testSourcesComputed();

    void cleanupTestCase();

private:
    MatrixXd createSuperGaussianMix(int nSources, int nSamples,
                                    MatrixXd& mixingOut, MatrixXd& sourcesOut,
                                    unsigned int seed = 42) const;
};

//=============================================================================================================

void TestDspInfomax::initTestCase()
{
}

//=============================================================================================================

void TestDspInfomax::testOutputDimensions()
{
    int nCh = 5;
    int nSamples = 2000;
    MatrixXd mixing, sources;
    MatrixXd data = createSuperGaussianMix(nCh, nSamples, mixing, sources);

    ICA result = ExtendedInfomax::compute(data, -1, 200, 0.001, 1e-7, true, 42);

    MNE_COMPARE(result.matUnmixing.rows(), nCh);
    MNE_COMPARE(result.matUnmixing.cols(), nCh);
    MNE_COMPARE(result.matMixing.rows(), nCh);
    MNE_COMPARE(result.matMixing.cols(), nCh);
}

//=============================================================================================================

void TestDspInfomax::testUnmixingMixingInverse()
{
    // Unmixing * Mixing should be approximately identity
    int nCh = 4;
    int nSamples = 3000;
    MatrixXd mixing, sources;
    MatrixXd data = createSuperGaussianMix(nCh, nSamples, mixing, sources);

    ICA result = ExtendedInfomax::compute(data, -1, 200, 0.001, 1e-7, true, 42);

    MatrixXd product = result.matUnmixing * result.matMixing;
    MatrixXd identity = MatrixXd::Identity(nCh, nCh);

    // Should be close to identity (permutation/scaling ambiguity means we check
    // that each row has one dominant element)
    for (int i = 0; i < nCh; ++i) {
        double maxVal = product.row(i).cwiseAbs().maxCoeff();
        MNE_VERIFY2(maxVal > 0.7,
                    std::format("Row {} max={}, expected dominant entry", i, maxVal));
    }
}

//=============================================================================================================

void TestDspInfomax::testConvergence()
{
    int nCh = 3;
    int nSamples = 10000;
    MatrixXd mixing, sources;
    MatrixXd data = createSuperGaussianMix(nCh, nSamples, mixing, sources);

    ICA result = ExtendedInfomax::compute(data, -1, 500, 0.001, 1e-6, true, 42);

    MNE_VERIFY2(result.bConverged, "Extended Infomax should converge on super-Gaussian data");
    MNE_VERIFY2(result.nIterations > 0, "Should take at least 1 iteration");
    MNE_VERIFY2(result.nIterations <= 500, "Should converge within 500 iterations");
}

//=============================================================================================================

void TestDspInfomax::testDeterminism()
{
    // Two runs with the same seed should produce identical results
    int nCh = 3;
    int nSamples = 2000;
    MatrixXd mixing, sources;
    MatrixXd data = createSuperGaussianMix(nCh, nSamples, mixing, sources);

    ICA r1 = ExtendedInfomax::compute(data, -1, 200, 0.001, 1e-7, true, 99);
    ICA r2 = ExtendedInfomax::compute(data, -1, 200, 0.001, 1e-7, true, 99);

    double diff = (r1.matUnmixing - r2.matUnmixing).norm();
    MNE_VERIFY2(diff < 1e-10,
                std::format("Two runs with same seed differ by {}", diff));

    // Seed 0 starts from the identity, so plain (non-extended) Infomax is deterministic too; uniform
    // (sub-Gaussian) sources take the extended branch with negative kurtosis
    const ICA plain = ExtendedInfomax::compute(data, -1, 50, 0.001, 1e-7, false, 0);
    MNE_COMPARE(plain.matUnmixing, ExtendedInfomax::compute(data, -1, 50, 0.001, 1e-7, false, 0).matUnmixing);
    MNE_COMPARE(plain.matUnmixing.rows(), Index(nCh));
    const MatrixXd uniform = MatrixXd::Random(nCh, nSamples);
    MNE_VERIFY(ExtendedInfomax::compute(uniform, -1, 50, 0.001, 1e-7, true, 0).matSources.allFinite());
}

//=============================================================================================================

void TestDspInfomax::testSuperGaussianRecovery()
{
    // Create 2 super-Gaussian (Laplacian) sources, mix them, and verify recovery.
    // Two-source ICA is the canonical separation test; with 3+ sources the
    // batch -tanh(u) nonlinearity can under-separate marginal components.
    // We use a fixed well-conditioned mixing matrix to avoid platform-dependent
    // RNG differences in std::normal_distribution across libc++ / libstdc++.
    int nSources = 2;
    int nSamples = 10000;

    // Generate Laplacian sources (exponential dist is platform-consistent)
    MatrixXd trueSources(nSources, nSamples);
    std::mt19937 gen(123);
    std::exponential_distribution<double> expDist(1.0);
    for (int i = 0; i < nSources; ++i) {
        for (int j = 0; j < nSamples; ++j) {
            double val = expDist(gen);
            trueSources(i, j) = (gen() % 2 == 0) ? val : -val;
        }
    }
    trueSources.colwise() -= trueSources.rowwise().mean().eval();

    // Fixed well-conditioned mixing matrix
    MatrixXd trueMixing(2, 2);
    trueMixing << 0.8, -0.5,
        -0.4, 0.9;

    MatrixXd data = trueMixing * trueSources;
    data.colwise() -= data.rowwise().mean().eval();

    ICA result = ExtendedInfomax::compute(data, -1, 500, 0.001, 1e-6, true, 42);

    // Recovered sources
    MatrixXd recovered = result.matUnmixing * data;

    // For each true source, find the recovered component with highest correlation
    for (int i = 0; i < nSources; ++i) {
        double bestCorr = 0.0;
        for (int j = 0; j < nSources; ++j) {
            VectorXd a = trueSources.row(i).transpose();
            VectorXd b = recovered.row(j).transpose();
            a.array() -= a.mean();
            b.array() -= b.mean();
            double corr = std::abs(a.dot(b) / (a.norm() * b.norm()));
            bestCorr = std::max(bestCorr, corr);
        }
        MNE_VERIFY2(bestCorr > 0.75,
                    std::format("Source {}: best correlation={}, expected > 0.75", i, bestCorr));
    }
}

//=============================================================================================================

void TestDspInfomax::testReducedComponents()
{
    // Request fewer components than channels
    int nCh = 5;
    int nComp = 3;
    int nSamples = 3000;
    MatrixXd mixing, sources;
    MatrixXd data = createSuperGaussianMix(nCh, nSamples, mixing, sources);

    ICA result = ExtendedInfomax::compute(data, nComp, 200, 0.001, 1e-7, true, 42);

    MNE_COMPARE(result.matUnmixing.rows(), nComp);
    MNE_COMPARE(result.matUnmixing.cols(), nCh);
}

//=============================================================================================================

void TestDspInfomax::testSourcesComputed()
{
    int nCh = 3;
    int nSamples = 2000;
    MatrixXd mixing, sources;
    MatrixXd data = createSuperGaussianMix(nCh, nSamples, mixing, sources);

    ICA result = ExtendedInfomax::compute(data, -1, 200, 0.001, 1e-7, true, 42);

    // If matSources is populated, verify its dimensions
    if (result.matSources.rows() > 0) {
        MNE_COMPARE(result.matSources.rows(), nCh);
        MNE_COMPARE(result.matSources.cols(), nSamples);
    }
}

//=============================================================================================================

void TestDspInfomax::cleanupTestCase()
{
}

//=============================================================================================================

MatrixXd TestDspInfomax::createSuperGaussianMix(int nSources, int nSamples,
                                                MatrixXd& mixingOut, MatrixXd& sourcesOut,
                                                unsigned int seed) const
{
    std::mt19937 gen(seed);

    // Create Laplacian (super-Gaussian) sources
    sourcesOut.resize(nSources, nSamples);
    std::exponential_distribution<double> expDist(1.0);
    for (int i = 0; i < nSources; ++i) {
        for (int j = 0; j < nSamples; ++j) {
            // Laplacian = Exponential * random sign
            double val = expDist(gen);
            sourcesOut(i, j) = (gen() % 2 == 0) ? val : -val;
        }
    }
    // Zero-mean sources
    sourcesOut.colwise() -= sourcesOut.rowwise().mean().eval();

    // Random mixing matrix
    mixingOut.resize(nSources, nSources);
    std::normal_distribution<double> normDist(0.0, 1.0);
    for (int i = 0; i < nSources; ++i)
        for (int j = 0; j < nSources; ++j)
            mixingOut(i, j) = normDist(gen);

    MatrixXd data = mixingOut * sourcesOut;
    // Zero-mean mixed data
    data.colwise() -= data.rowwise().mean().eval();
    return data;
}

//=============================================================================================================

MNE_TEST_MAIN(TestDspInfomax, MNE_TEST(testOutputDimensions), MNE_TEST(testUnmixingMixingInverse), MNE_TEST(testConvergence), MNE_TEST(testDeterminism), MNE_TEST(testSuperGaussianRecovery), MNE_TEST(testReducedComponents), MNE_TEST(testSourcesComputed))
