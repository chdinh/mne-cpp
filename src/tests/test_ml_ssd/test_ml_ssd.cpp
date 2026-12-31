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
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <limits>
#include <stdexcept>
#include <random>
#include <numbers>
#include <format>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;


//=============================================================================================================
/**
 * @brief Helper: generate data with a 10 Hz oscillation on channel 0.
 */
static Matrix<double> generate_ssd_data(int nChannels = 6, double sfreq = 256.0,
                                        double durationSec = 4.0)
{
    const int nTimes = static_cast<int>(sfreq * durationSec);
    Matrix<double> data(nChannels, nTimes);

    std::mt19937 rng(99);
    std::normal_distribution<double> noise(0.0, 1.0);

    for (int ch = 0; ch < nChannels; ++ch) {
        for (int t = 0; t < nTimes; ++t) {
            data[ch, t] = noise(rng);
        }
    }

    // Inject stronger 10 Hz signal on channel 0
    for (int t = 0; t < nTimes; ++t) {
        double time = static_cast<double>(t) / sfreq;
        data[0, t] += 10.0 * std::sin(2.0 * std::numbers::pi * 10.0 * time);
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
    void testProjectionAndFailedRefit();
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
    Matrix<double> data = generate_ssd_data();

    SSD ssd(4);
    ssd.fit(data, 256.0, 8.0, 12.0, 6.0, 14.0);
    MNE_VERIFY(ssd.isFitted());

    MNE_COMPARE(ssd.filters().extent(0), 4);
    MNE_COMPARE(ssd.filters().extent(1), 6);
    MNE_COMPARE(ssd.patterns().extent(0), 6); // n_channels
    MNE_COMPARE(ssd.patterns().extent(1), 4); // n_components
    MNE_COMPARE(ssd.eigenvalues().size(), 4);
}

//=============================================================================================================

void TestMLSSD::testTransform()
{
    Matrix<double> data = generate_ssd_data();

    SSD ssd(3);
    ssd.fit(data, 256.0, 8.0, 12.0, 6.0, 14.0);

    Matrix<double> result = ssd.transform(data);
    MNE_COMPARE(result.extent(0), 3);
    MNE_COMPARE(result.extent(1), data.extent(1));
}

//=============================================================================================================

void TestMLSSD::testFitTransform()
{
    Matrix<double> data = generate_ssd_data();

    SSD ssd(4);
    Matrix<double> result = ssd.fitTransform(data, 256.0, 8.0, 12.0, 6.0, 14.0);
    MNE_VERIFY(ssd.isFitted());
    MNE_COMPARE(result.extent(0), 4);
}

//=============================================================================================================

void TestMLSSD::testApply()
{
    Matrix<double> data = generate_ssd_data();

    SSD ssd(3);
    ssd.fit(data, 256.0, 8.0, 12.0, 6.0, 14.0);

    Matrix<double> denoised = ssd.apply(data);
    MNE_COMPARE(denoised.extent(0), data.extent(0));
    MNE_COMPARE(denoised.extent(1), data.extent(1));
}

//=============================================================================================================

void TestMLSSD::testSignalEnhancement()
{
    Matrix<double> data = generate_ssd_data(6, 256.0, 4.0);

    SSD ssd(2);
    ssd.fit(data, 256.0, 8.0, 12.0, 6.0, 14.0);

    // Top eigenvalue should indicate signal enhancement
    double topEval = ssd.eigenvalues()[0];
    MNE_VERIFY2(topEval > 0.5,
                std::format("Top eigenvalue {} too low", topEval));
}

//=============================================================================================================

void TestMLSSD::testNotFittedThrows()
{
    SSD ssd;
    Matrix<double> data = generate_ssd_data();

    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error,
                                static_cast<void>(ssd.transform(data)));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error,
                                static_cast<void>(ssd.apply(data)));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error,
                                static_cast<void>(ssd.filters()));
}

//=============================================================================================================

void TestMLSSD::testProjectionAndFailedRefit()
{
    Matrix<double> data = generate_ssd_data();
    SSD ssd(3);
    const auto sources = ssd.fitTransform(data.view(), 256.0, 8.0, 12.0, 6.0, 14.0);
    const auto reconstructed = ssd.apply(data);
    const auto projected = ssd.transform(reconstructed);
    MNE_VERIFY((projected - sources).norm() < 1e-12 * sources.norm());
    MNE_VERIFY(ssd.eigenvalues()[0] >= ssd.eigenvalues()[1] && ssd.eigenvalues()[1] >= ssd.eigenvalues()[2]);
    const auto identity = ssd.filters() * ssd.patterns();
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            MNE_VERIFY(std::abs(identity[row, col] - (row == col ? 1.0 : 0.0)) < 1e-12);
        }
    }
    const Matrix<double> silence(6, 256);
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error, ssd.fit(silence, 256.0, 8.0, 12.0, 6.0, 14.0));
    MNE_VERIFY((ssd.transform(data) - sources).norm() == 0.0);
    const Matrix<double> wrong(2, 256);
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, static_cast<void>(ssd.transform(wrong)));
    data[1, 0] = std::numeric_limits<double>::quiet_NaN();
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, ssd.fit(data, 256.0, 8.0, 12.0, 6.0, 14.0));
}

//=============================================================================================================

void TestMLSSD::testInvalidBandsThrows()
{
    Matrix<double> data = generate_ssd_data();
    SSD ssd;

    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, ssd.fit(data, 256.0, 8.0, 12.0, 0.0, 14.0));
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, ssd.fit(data, 256.0, 8.0, 12.0, 6.0, 128.0));
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, ssd.fit(data, 256.0, 8.0, 8.0, 6.0, 14.0));

    // noise_low > signal_low → invalid
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument,
                                ssd.fit(data, 256.0, 8.0, 12.0, 9.0, 14.0));

    // signal_high > noise_high → invalid
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument,
                                ssd.fit(data, 256.0, 8.0, 15.0, 6.0, 14.0));
}

//=============================================================================================================

MNE_TEST_MAIN(TestMLSSD, MNE_TEST(testConstruction), MNE_TEST(testFitAndIsFitted), MNE_TEST(testTransform), MNE_TEST(testFitTransform), MNE_TEST(testApply), MNE_TEST(testSignalEnhancement), MNE_TEST(testNotFittedThrows), MNE_TEST(testProjectionAndFailedRefit), MNE_TEST(testInvalidBandsThrows))
