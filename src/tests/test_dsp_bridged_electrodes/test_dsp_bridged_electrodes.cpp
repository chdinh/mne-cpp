//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_bridged_electrodes.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for bridged electrode detection.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/dsp/artifacts/bridged_electrodes.h>
#include <mne/core/info.h>
#include <mne/core/channel_info.h>
#include <mne/io/fiff/fiff_constants.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <random>
#include <format>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * @brief Tests for bridged electrode detection.
 */
class TestDspBridgedElectrodes
{
private:
    static Info makeTestInfo(int nEeg)
    {
        Info info;
        info.nchan = nEeg;
        info.sfreq = 1000.0;

        for (int i = 0; i < nEeg; ++i) {
            ChannelInfo ch;
            ch.scanNo = i + 1;
            ch.logNo = i + 1;
            ch.kind = FIFFV_EEG_CH;
            ch.ch_name = std::format("EEG{}", i + 1);
            ch.range = 1.0f;
            ch.cal = 1.0f;
            ch.unit = 107;
            ch.unit_mul = 0;
            ch.coord_frame = 0;
            info.chs.push_back(ch);
            info.ch_names.push_back(ch.ch_name);
        }

        return info;
    }

    static MatrixXd makeTestData(int nEeg, int nTimes, int bridgeCh1 = -1, int bridgeCh2 = -1)
    {
        std::mt19937 gen(42);
        std::normal_distribution<> dist(0.0, 1.0);

        MatrixXd data(nEeg, nTimes);
        for (int i = 0; i < nEeg; ++i) {
            for (int j = 0; j < nTimes; ++j) {
                data(i, j) = dist(gen);
            }
        }

        // Create a bridge: make ch2 nearly identical to ch1
        if (bridgeCh1 >= 0 && bridgeCh2 >= 0) {
            data.row(bridgeCh2) = data.row(bridgeCh1) + 0.001 * data.row(bridgeCh2);
        }

        return data;
    }

public:
    void initTestCase()
    {
    }

    void testDetectsBridgedPair()
    {
        Info info = makeTestInfo(8);
        MatrixXd data = makeTestData(8, 1000, 2, 5); // EEG3 and EEG6 bridged

        auto bridged = compute_bridged_electrodes(data, info);

        // Should detect at least one bridge
        MNE_VERIFY2(!bridged.empty(), "Should detect bridged electrodes");

        // Check that the bridged pair includes our known bridge
        bool found = false;
        for (const auto& pair : bridged) {
            if ((pair.first == 2 && pair.second == 5) ||
                (pair.first == 5 && pair.second == 2)) {
                found = true;
                break;
            }
        }
        MNE_VERIFY2(found, "Should detect the specific bridged pair (2, 5)");
    }

    void testNoBridgeCleanData()
    {
        Info info = makeTestInfo(8);
        MatrixXd data = makeTestData(8, 1000); // No bridge

        BridgedElectrodeParams params;
        params.dElectricalDistanceThreshold = 0.1; // Strict threshold

        auto bridged = compute_bridged_electrodes(data, info, params);
        MNE_VERIFY2(bridged.empty(), "Clean data should have no bridges");
    }

    void testElectricalDistanceMatrix()
    {
        Info info = makeTestInfo(4);
        MatrixXd data = makeTestData(4, 1000, 0, 1); // Bridge channels 0 and 1

        MatrixXd edist = compute_electrical_distance(data, info);

        MNE_COMPARE(edist.rows(), static_cast<Eigen::Index>(4));
        MNE_COMPARE(edist.cols(), static_cast<Eigen::Index>(4));

        // Diagonal should be zero
        for (int i = 0; i < 4; ++i) {
            MNE_COMPARE(edist(i, i), 0.0);
        }

        // Bridged pair should have very low distance
        MNE_VERIFY2(edist(0, 1) < 0.1,
                    std::format("Bridged distance={}, expected < 0.1", edist(0, 1)));

        // Non-bridged pairs should have higher distance
        MNE_VERIFY2(edist(0, 2) > 0.5,
                    std::format("Non-bridged distance={}, expected > 0.5", edist(0, 2)));
    }

    void testSymmetricDistance()
    {
        Info info = makeTestInfo(5);
        MatrixXd data = makeTestData(5, 500);

        MatrixXd edist = compute_electrical_distance(data, info);

        double asymmetry = (edist - edist.transpose()).norm();
        MNE_VERIFY2(asymmetry < 1e-12,
                    std::format("Distance matrix asymmetry={}", asymmetry));
    }

    void testThresholdAffectsResults()
    {
        Info info = makeTestInfo(6);
        MatrixXd data = makeTestData(6, 1000, 1, 3);

        BridgedElectrodeParams strict;
        strict.dElectricalDistanceThreshold = 0.05;

        BridgedElectrodeParams relaxed;
        relaxed.dElectricalDistanceThreshold = 0.5;

        auto bridgedStrict = compute_bridged_electrodes(data, info, strict);
        auto bridgedRelaxed = compute_bridged_electrodes(data, info, relaxed);

        MNE_VERIFY2(bridgedRelaxed.size() >= bridgedStrict.size(),
                    "Relaxed threshold should find >= bridges than strict");
    }

    void testNoEegChannels()
    {
        // Info with only MEG channels
        Info info;
        info.nchan = 3;
        info.sfreq = 1000.0;
        for (int i = 0; i < 3; ++i) {
            ChannelInfo ch;
            ch.scanNo = i + 1;
            ch.logNo = i + 1;
            ch.kind = FIFFV_MEG_CH;
            ch.ch_name = std::format("MEG{}", i + 1);
            ch.range = 1.0f;
            ch.cal = 1.0f;
            info.chs.push_back(ch);
            info.ch_names.push_back(ch.ch_name);
        }

        MatrixXd data = MatrixXd::Random(3, 100);
        auto bridged = compute_bridged_electrodes(data, info);
        MNE_VERIFY(bridged.empty());
    }

    void testSingleEegChannel()
    {
        Info info = makeTestInfo(1);
        MatrixXd data = MatrixXd::Random(1, 100);
        auto bridged = compute_bridged_electrodes(data, info);
        MNE_VERIFY(bridged.empty());
    }

    void cleanupTestCase()
    {
    }
};

//=============================================================================================================

MNE_TEST_MAIN(TestDspBridgedElectrodes, MNE_TEST(testDetectsBridgedPair), MNE_TEST(testNoBridgeCleanData), MNE_TEST(testElectricalDistanceMatrix), MNE_TEST(testSymmetricDistance), MNE_TEST(testThresholdAffectsResults), MNE_TEST(testNoEegChannels), MNE_TEST(testSingleEegChannel))
