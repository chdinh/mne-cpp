//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_picard_ica.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for PicardICA.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/dsp/ica/picard_ica.h>
#include <mne/dsp/ica/ica.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <random>
#include <numbers>
#include <format>
#include <vector>
#include <algorithm>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================

class TestPicardIca
{
public:
    void initTestCase();
    void testBasicRun();
    void testDimensions();
    void testConvergence();
    void testSourceSeparation();
    void testReducedComponents();
    void testMixingUnmixingInverse();
    void testMeanRestoration();
    void testExcludeViaICA();
    void testInsufficientData();
    void testSingleComponent();
    void cleanupTestCase();

private:
    MatrixXd m_mixedData;
    MatrixXd m_sources;
    int m_nCh;
    int m_nSamples;
};

//=============================================================================================================

void TestPicardIca::initTestCase()
{
    m_nCh = 5;
    m_nSamples = 1000;

    std::mt19937 gen(42);
    std::normal_distribution<double> noise(0.0, 0.01);

    // Create 3 independent source signals
    m_sources = MatrixXd(3, m_nSamples);
    for (int t = 0; t < m_nSamples; ++t) {
        double time = static_cast<double>(t) / 250.0;
        m_sources(0, t) = std::sin(2.0 * std::numbers::pi * 5.0 * time);   // 5 Hz sine
        m_sources(1, t) = (std::fmod(time * 3.0, 1.0) > 0.5) ? 1.0 : -1.0; // square wave
        m_sources(2, t) = std::fmod(time * 7.0, 1.0) - 0.5;                // sawtooth
    }

    // Random mixing matrix (5 x 3)
    MatrixXd mixing(m_nCh, 3);
    for (int i = 0; i < m_nCh; ++i)
        for (int j = 0; j < 3; ++j)
            mixing(i, j) = std::normal_distribution<double>(0.0, 1.0)(gen);

    m_mixedData = mixing * m_sources;

    // Add small noise
    for (int i = 0; i < m_nCh; ++i)
        for (int t = 0; t < m_nSamples; ++t)
            m_mixedData(i, t) += noise(gen);
}

//=============================================================================================================

void TestPicardIca::testBasicRun()
{
    ICA result = PicardICA::run(m_mixedData, 3);
    MNE_VERIFY(result.matSources.rows() == 3);
    MNE_VERIFY(result.matSources.cols() == m_nSamples);
}

//=============================================================================================================

void TestPicardIca::testDimensions()
{
    ICA result = PicardICA::run(m_mixedData, 3);
    MNE_COMPARE(static_cast<int>(result.matUnmixing.rows()), 3);
    MNE_COMPARE(static_cast<int>(result.matUnmixing.cols()), m_nCh);
    MNE_COMPARE(static_cast<int>(result.matMixing.rows()), m_nCh);
    MNE_COMPARE(static_cast<int>(result.matMixing.cols()), 3);
    MNE_COMPARE(static_cast<int>(result.vecMean.size()), m_nCh);
}

//=============================================================================================================

void TestPicardIca::testConvergence()
{
    ICA result = PicardICA::run(m_mixedData, 3, 1000, 1e-4);
    MNE_VERIFY(result.bConverged);
}

//=============================================================================================================

void TestPicardIca::testSourceSeparation()
{
    ICA result = PicardICA::run(m_mixedData, 3);

    // Each recovered source should correlate strongly with exactly one original source
    for (int k = 0; k < 3; ++k) {
        VectorXd recovered = result.matSources.row(k).transpose();
        double maxCorr = 0.0;
        for (int j = 0; j < 3; ++j) {
            VectorXd orig = m_sources.row(j).transpose();
            // Compute absolute correlation
            double r = std::abs(recovered.dot(orig)) /
                (recovered.norm() * orig.norm());
            maxCorr = std::max(maxCorr, r);
        }
        MNE_VERIFY2(maxCorr > 0.8,
                    std::format("Component {} max correlation {} < 0.8", k, maxCorr));
    }
}

//=============================================================================================================

void TestPicardIca::testReducedComponents()
{
    ICA result = PicardICA::run(m_mixedData, 2);
    MNE_COMPARE(static_cast<int>(result.matSources.rows()), 2);
    MNE_COMPARE(static_cast<int>(result.matUnmixing.rows()), 2);
    MNE_COMPARE(static_cast<int>(result.matMixing.cols()), 2);
}

//=============================================================================================================

void TestPicardIca::testMixingUnmixingInverse()
{
    ICA result = PicardICA::run(m_mixedData, 3);

    // W * A ≈ I (up to permutation and sign)
    MatrixXd WA = result.matUnmixing * result.matMixing;
    // Each row of WA should have exactly one dominant element
    for (int i = 0; i < 3; ++i) {
        double maxVal = WA.row(i).cwiseAbs().maxCoeff();
        MNE_VERIFY2(maxVal > 0.5, std::format("Row {} max {} < 0.5", i, maxVal));
    }
}

//=============================================================================================================

void TestPicardIca::testMeanRestoration()
{
    // Add a known mean
    MatrixXd dataWithMean = m_mixedData;
    VectorXd addedMean = VectorXd::Ones(m_nCh) * 5.0;
    dataWithMean.colwise() += addedMean;

    ICA result = PicardICA::run(dataWithMean, 3);

    // The mean should be close to addedMean + original mean
    for (int i = 0; i < m_nCh; ++i) {
        double expected = m_mixedData.row(i).mean() + 5.0;
        MNE_VERIFY2(std::abs(result.vecMean[i] - expected) < 0.1,
                    std::format("Mean ch {}: {} vs {}", i, result.vecMean[i], expected));
    }
}

//=============================================================================================================

void TestPicardIca::testExcludeViaICA()
{
    ICA result = PicardICA::run(m_mixedData, 3);

    // Exclude component 0 using ICA's excludeComponents
    std::vector<int> exclude = {0};
    MatrixXd cleaned = result.excludeComponents(m_mixedData, exclude);

    MNE_COMPARE(static_cast<int>(cleaned.rows()), m_nCh);
    MNE_COMPARE(static_cast<int>(cleaned.cols()), m_nSamples);

    // Cleaned data should differ from original
    double diff = (cleaned - m_mixedData).norm();
    MNE_VERIFY(diff > 0.1);
}

//=============================================================================================================

void TestPicardIca::testInsufficientData()
{
    MatrixXd small(1, 5);
    small.setRandom();
    ICA result = PicardICA::run(small);
    MNE_VERIFY(result.matSources.size() == 0);
}

//=============================================================================================================

void TestPicardIca::testSingleComponent()
{
    // Extract all channels as components (default nComponents = -1)
    ICA result = PicardICA::run(m_mixedData);
    MNE_COMPARE(static_cast<int>(result.matSources.rows()), m_nCh);
}

//=============================================================================================================

void TestPicardIca::cleanupTestCase()
{
}

MNE_TEST_MAIN(TestPicardIca, MNE_TEST(testBasicRun), MNE_TEST(testDimensions), MNE_TEST(testConvergence), MNE_TEST(testSourceSeparation), MNE_TEST(testReducedComponents), MNE_TEST(testMixingUnmixingInverse), MNE_TEST(testMeanRestoration), MNE_TEST(testExcludeViaICA), MNE_TEST(testInsufficientData), MNE_TEST(testSingleComponent))
