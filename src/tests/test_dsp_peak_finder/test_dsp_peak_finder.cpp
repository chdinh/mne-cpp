//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_peak_finder.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for peak finder.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/dsp/peak_finder.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <numbers>
#include <format>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * @brief Tests for peak finder.
 */
class TestDspPeakFinder
{
public:
    void initTestCase()
    {
    }

    void testSineWavePeaks()
    {
        // Sine wave with 3 complete cycles: should have 3 peaks
        const int n = 300;
        VectorXd data(n);
        for (int i = 0; i < n; ++i) {
            data(i) = std::sin(2.0 * std::numbers::pi * 3.0 * static_cast<double>(i) / static_cast<double>(n));
        }

        auto peaks = peak_finder(data);
        MNE_COMPARE(peaks.size(), 3);

        // Peaks should be near +1.0
        for (const auto& peak : peaks) {
            MNE_VERIFY2(std::abs(peak.second - 1.0) < 0.05,
                        std::format("Peak value={}, expected ~1.0", peak.second));
        }
    }

    void testMinHeightFilter()
    {
        VectorXd data(11);
        data << 0, 1, 0, 0.3, 0, 2, 0, 0.5, 0, 3, 0;

        PeakFinderParams params;
        params.dMinHeight = 1.5;

        auto peaks = peak_finder(data, params);
        MNE_COMPARE(peaks.size(), 2); // Only peaks at 2.0 and 3.0
        MNE_COMPARE(peaks[0].first, 5);
        MNE_COMPARE(peaks[1].first, 9);
    }

    void testMinDistanceFilter()
    {
        // Many closely spaced peaks
        VectorXd data(20);
        for (int i = 0; i < 20; ++i) {
            data(i) = (i % 2 == 0) ? 0.0 : 1.0;
        }
        // Make some peaks taller
        data(5) = 3.0;
        data(15) = 2.0;

        PeakFinderParams params;
        params.iMinDistance = 5;

        auto peaks = peak_finder(data, params);

        // Check minimum distance between peaks
        for (int i = 1; i < std::ssize(peaks); ++i) {
            int dist = peaks[i].first - peaks[i - 1].first;
            MNE_VERIFY2(dist >= 5,
                        std::format("Distance={} < minDistance=5", dist));
        }
    }

    void testProminenceFilter()
    {
        // Signal with peaks of varying prominence
        VectorXd data(30);
        data.setZero();
        data(5) = 1.0;  // Low prominence (between zeros)
        data(15) = 5.0; // High prominence
        data(14) = 4.5; // Shoulder — makes prominence of peak at 15 = 5-0=5
        data(25) = 0.5; // Very low prominence

        PeakFinderParams params;
        params.dProminence = 2.0;

        auto peaks = peak_finder(data, params);

        // Only the high-prominence peak should remain
        bool foundBigPeak = false;
        for (const auto& peak : peaks) {
            if (peak.first == 15)
                foundBigPeak = true;
        }
        MNE_VERIFY2(foundBigPeak, "Should find the prominent peak at index 15");
    }

    void testEmptySignal()
    {
        VectorXd data(2);
        data << 1, 0;
        auto peaks = peak_finder(data);
        MNE_VERIFY(peaks.empty());
    }

    void testFlatSignal()
    {
        VectorXd data = VectorXd::Constant(100, 5.0);
        auto peaks = peak_finder(data);
        MNE_VERIFY(peaks.empty());
    }

    void testSinglePeak()
    {
        VectorXd data(5);
        data << 0, 1, 3, 1, 0;
        auto peaks = peak_finder(data);
        MNE_COMPARE(peaks.size(), 1);
        MNE_COMPARE(peaks[0].first, 2);
        MNE_COMPARE(peaks[0].second, 3.0);
    }

    void testProminenceComputation()
    {
        VectorXd data(9);
        data << 0, 3, 0, 1, 0, 5, 0, 2, 0;

        std::vector<int> peakIdx = {1, 3, 5, 7};
        VectorXd proms = peak_prominences(data, peakIdx);

        MNE_COMPARE(proms.size(), static_cast<Eigen::Index>(4));
        // Peak at 5 (value=5.0) has prominence 5.0 (goes down to 0)
        MNE_VERIFY(std::abs(proms(2) - 5.0) < 0.01);
        // Peak at 3 (value=1.0) has prominence 1.0 (between higher peaks)
        MNE_VERIFY(std::abs(proms(1) - 1.0) < 0.01);
    }

    void testPeaksSortedByIndex()
    {
        VectorXd data(100);
        for (int i = 0; i < 100; ++i) {
            data(i) = std::sin(2.0 * std::numbers::pi * 5.0 * static_cast<double>(i) / 100.0);
        }

        auto peaks = peak_finder(data);
        for (int i = 1; i < std::ssize(peaks); ++i) {
            MNE_VERIFY(peaks[i].first > peaks[i - 1].first);
        }
    }

    void cleanupTestCase()
    {
    }
};

//=============================================================================================================

MNE_TEST_MAIN(TestDspPeakFinder, MNE_TEST(testSineWavePeaks), MNE_TEST(testMinHeightFilter), MNE_TEST(testMinDistanceFilter), MNE_TEST(testProminenceFilter), MNE_TEST(testEmptySignal), MNE_TEST(testFlatSignal), MNE_TEST(testSinglePeak), MNE_TEST(testProminenceComputation), MNE_TEST(testPeaksSortedByIndex))
