//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_ml_ssd.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for SSD (mne.decoding.SSD equivalent).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/ml/decoding/ssd.h>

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

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * @brief Helper: generate data with a 10 Hz oscillation on channel 0.
 */
static MatrixXd generateSsdData(int nChannels = 6, double sfreq = 256.0,
                                double durationSec = 4.0)
{
    const int nTimes = static_cast<int>(sfreq * durationSec);
    MatrixXd data(nChannels, nTimes);

    std::mt19937 rng(99);
    std::normal_distribution<double> noise(0.0, 1.0);

    for (int ch = 0; ch < nChannels; ++ch) {
        for (int t = 0; t < nTimes; ++t) {
            data(ch, t) = noise(rng);
        }
    }

    // Inject stronger 10 Hz signal on channel 0
    for (int t = 0; t < nTimes; ++t) {
        double time = static_cast<double>(t) / sfreq;
        data(0, t) += 10.0 * std::sin(2.0 * std::numbers::pi * 10.0 * time);
    }

    return data;
}

//=============================================================================================================

class TestMLSSD
{
public:
    void testConstruction();
    void testFitAndIsFitted();
    void testTransform();
    void testFitTransform();
    void testApply();
    void testSignalEnhancement();
    void testNotFittedThrows();
    void testInvalidBandsThrows();
};

//=============================================================================================================

void TestMLSSD::testConstruction()
{
    SSD ssd;
    MNE_VERIFY(!ssd.isFitted());

    SSD ssd2(4, 0.1);
    MNE_VERIFY(!ssd2.isFitted());
}

//=============================================================================================================

void TestMLSSD::testFitAndIsFitted()
{
    MatrixXd data = generateSsdData();

    SSD ssd(4);
    ssd.fit(data, 256.0, 8.0, 12.0, 6.0, 14.0);
    MNE_VERIFY(ssd.isFitted());

    MNE_COMPARE(ssd.filters().rows(), 4);
    MNE_COMPARE(ssd.filters().cols(), 6);
    MNE_COMPARE(ssd.patterns().rows(), 6); // n_channels
    MNE_COMPARE(ssd.patterns().cols(), 4); // n_components
    MNE_COMPARE(ssd.eigenvalues().size(), 4);
}

//=============================================================================================================

void TestMLSSD::testTransform()
{
    MatrixXd data = generateSsdData();

    SSD ssd(3);
    ssd.fit(data, 256.0, 8.0, 12.0, 6.0, 14.0);

    MatrixXd result = ssd.transform(data);
    MNE_COMPARE(result.rows(), 3);
    MNE_COMPARE(result.cols(), data.cols());
}

//=============================================================================================================

void TestMLSSD::testFitTransform()
{
    MatrixXd data = generateSsdData();

    SSD ssd(4);
    MatrixXd result = ssd.fitTransform(data, 256.0, 8.0, 12.0, 6.0, 14.0);
    MNE_VERIFY(ssd.isFitted());
    MNE_COMPARE(result.rows(), 4);
}

//=============================================================================================================

void TestMLSSD::testApply()
{
    MatrixXd data = generateSsdData();

    SSD ssd(3);
    ssd.fit(data, 256.0, 8.0, 12.0, 6.0, 14.0);

    MatrixXd denoised = ssd.apply(data);
    MNE_COMPARE(denoised.rows(), data.rows());
    MNE_COMPARE(denoised.cols(), data.cols());
}

//=============================================================================================================

void TestMLSSD::testSignalEnhancement()
{
    MatrixXd data = generateSsdData(6, 256.0, 4.0);

    SSD ssd(2);
    ssd.fit(data, 256.0, 8.0, 12.0, 6.0, 14.0);

    // Top eigenvalue should indicate signal enhancement
    double topEval = ssd.eigenvalues()(0);
    MNE_VERIFY2(topEval > 0.5,
                std::format("Top eigenvalue {} too low", topEval));
}

//=============================================================================================================

void TestMLSSD::testNotFittedThrows()
{
    SSD ssd;
    MatrixXd data = MatrixXd::Random(6, 500);

    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error,
                                static_cast<void>(ssd.transform(data)));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error,
                                static_cast<void>(ssd.apply(data)));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error,
                                static_cast<void>(ssd.filters()));
}

//=============================================================================================================

void TestMLSSD::testInvalidBandsThrows()
{
    MatrixXd data = generateSsdData();
    SSD ssd;

    // noise_low > signal_low → invalid
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument,
                                ssd.fit(data, 256.0, 8.0, 12.0, 9.0, 14.0));

    // signal_high > noise_high → invalid
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument,
                                ssd.fit(data, 256.0, 8.0, 15.0, 6.0, 14.0));
}

//=============================================================================================================

MNE_TEST_MAIN(TestMLSSD, MNE_TEST(testConstruction), MNE_TEST(testFitAndIsFitted), MNE_TEST(testTransform), MNE_TEST(testFitTransform), MNE_TEST(testApply), MNE_TEST(testSignalEnhancement), MNE_TEST(testNotFittedThrows), MNE_TEST(testInvalidBandsThrows))
