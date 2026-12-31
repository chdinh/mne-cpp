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
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <format>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;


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

    static Matrix<double> makeTestData(int nEeg, int nTimes, int bridgeCh1 = -1, int bridgeCh2 = -1)
    {
        std::mt19937 gen(42);
        std::normal_distribution<> dist(0.0, 1.0);

        Matrix<double> data(nEeg, nTimes);
        for (int i = 0; i < nEeg; ++i) {
            for (int j = 0; j < nTimes; ++j) {
                data[i, j] = dist(gen);
            }
        }

        // Create a bridge: make ch2 nearly identical to ch1
        if (bridgeCh1 >= 0 && bridgeCh2 >= 0) {
            for (int j = 0; j < nTimes; ++j) {
                data[bridgeCh2, j] = data[bridgeCh1, j] + 0.001 * data[bridgeCh2, j];
            }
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
        Matrix<double> data = makeTestData(8, 1000, 2, 5); // EEG3 and EEG6 bridged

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
        Matrix<double> data = makeTestData(8, 1000); // No bridge

        BridgedElectrodeParams params;
        params.dElectricalDistanceThreshold = 0.1; // Strict threshold

        auto bridged = compute_bridged_electrodes(data, info, params);
        MNE_VERIFY2(bridged.empty(), "Clean data should have no bridges");
    }

    void testElectricalDistanceMatrix()
    {
        Info info = makeTestInfo(4);
        Matrix<double> data = makeTestData(4, 1000, 0, 1); // Bridge channels 0 and 1

        Matrix<double> edist = compute_electrical_distance(data, info);

        MNE_COMPARE(edist.extent(0), std::size_t{4});
        MNE_COMPARE(edist.extent(1), std::size_t{4});

        // Diagonal should be zero
        for (int i = 0; i < 4; ++i) {
            MNE_COMPARE((edist[i, i]), 0.0);
        }

        // Bridged pair should have very low distance
        MNE_VERIFY2((edist[0, 1]) < 0.1,
                    std::format("Bridged distance={}, expected < 0.1", (edist[0, 1])));

        // Non-bridged pairs should have higher distance
        MNE_VERIFY2((edist[0, 2]) > 0.5,
                    std::format("Non-bridged distance={}, expected > 0.5", (edist[0, 2])));
    }

    void testSymmetricDistance()
    {
        Info info = makeTestInfo(5);
        Matrix<double> data = makeTestData(5, 500);

        Matrix<double> edist = compute_electrical_distance(data, info);

        double asymmetry = (edist - edist.transpose()).norm();
        MNE_VERIFY2(asymmetry < 1e-12,
                    std::format("Distance matrix asymmetry={}", asymmetry));
    }

    void testThresholdAffectsResults()
    {
        Info info = makeTestInfo(6);
        Matrix<double> data = makeTestData(6, 1000, 1, 3);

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

        Matrix<double> data = makeTestData(3, 100);
        auto bridged = compute_bridged_electrodes(data, info);
        MNE_VERIFY(bridged.empty());
    }

    void testSingleEegChannel()
    {
        Info info = makeTestInfo(1);
        Matrix<double> data = makeTestData(1, 100);
        auto bridged = compute_bridged_electrodes(data, info);
        MNE_VERIFY(bridged.empty());
    }

    void testInvalidAndFlatChannels()
    {
        Info info = makeTestInfo(5);
        info.chs[1].kind = FIFFV_MEG_CH;
        Matrix<double> data(5, 6);
        for (std::size_t t = 0; t < 6; ++t) {
            data[0, t] = static_cast<double>(t);
            data[1, t] = data[0, t];
            data[2, t] = 3.0;
            data[3, t] = data[0, t] - 8.0;
            data[4, t] = data[0, t];
        }
        data[4, 5] = std::numeric_limits<double>::quiet_NaN();
        const auto distance = compute_electrical_distance(data, info);
        MNE_COMPARE(distance.extent(0), std::size_t{4});
        MNE_VERIFY(std::isnan(distance[0, 1]));
        MNE_VERIFY(std::isnan(distance[1, 2]));
        MNE_VERIFY(std::isnan(distance[0, 3]));
        MNE_COMPARE((distance[0, 2]), 0.0);
        const auto pairs = compute_bridged_electrodes(data, info);
        MNE_COMPARE(pairs.size(), std::size_t{1});
        MNE_COMPARE(pairs.front().first, 0);
        MNE_COMPARE(pairs.front().second, 3);
        Matrix<double> missing(4, 6);
        MNE_VERIFY(compute_electrical_distance(missing, info).size() == 0);
        for (std::size_t n = 0; n < 2; ++n) {
            Matrix<double> shortData(5, n);
            MNE_VERIFY(compute_bridged_electrodes(shortData, info).empty());
        }
    }

    void testMneDifferenceVariance()
    {
        const Info info = makeTestInfo(4);
        Matrix<double> data(4, 128);
        for (int ch = 0; ch < 4; ++ch) {
            for (int t = 0; t < 128; ++t) {
                data[ch, t] = ((t * t * (ch + 2) + (ch * 19 + 3) * t + 7 * ch) % 127 - 63) * 1e-6;
            }
        }
        // MNE-Python 1.13.2, one 128 Hz epoch, compute_bridged_electrodes(l_freq=None, h_freq=None).
        // sqrt(ed_matrix[0] / outer(std_uv, std_uv)), upper triangle in row order.
        constexpr std::array expected{1.3925556864097701, 1.4508090935480598, 1.3855639257420374,
                                      1.4932864895663052, 1.4727005241531115, 1.3756306681498633};
        const auto distance = compute_electrical_distance(data, info);
        std::size_t next = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            for (std::size_t j = i + 1; j < 4; ++j) {
                MNE_VERIFY(std::abs(distance[i, j] - expected[next]) < 1e-14);
                ++next;
            }
        }
        MNE_VERIFY(compute_bridged_electrodes(data, info).empty());
    }

    void testPhysicalScaling()
    {
        const Info info = makeTestInfo(3);
        for (const double scale : {1e-200, 1e-6, 1.0, 1e200}) {
            Matrix<double> data(3, 4);
            for (std::size_t t = 0; t < 4; ++t) {
                data[0, t] = t % 2 == 0 ? scale : -scale;
                data[1, t] = t < 2 ? 2 * scale : -2 * scale;
                data[2, t] = -data[0, t];
            }
            const auto distance = compute_electrical_distance(data, info);
            // Orthogonal, zero-mean channels have variance ratio 1:4. Opposite channels have distance 2.
            MNE_VERIFY(std::abs(distance[0, 1] - std::sqrt(2.5)) < 1e-14);
            MNE_VERIFY(std::abs(distance[0, 2] - 2.0) < 1e-14);
            MNE_VERIFY(compute_bridged_electrodes(data, info).empty());
        }
    }

    void cleanupTestCase()
    {
    }
};

//=============================================================================================================

MNE_TEST_MAIN(TestDspBridgedElectrodes, MNE_TEST(testDetectsBridgedPair), MNE_TEST(testNoBridgeCleanData), MNE_TEST(testElectricalDistanceMatrix), MNE_TEST(testSymmetricDistance), MNE_TEST(testThresholdAffectsResults), MNE_TEST(testNoEegChannels), MNE_TEST(testSingleEegChannel), MNE_TEST(testInvalidAndFlatChannels), MNE_TEST(testMneDifferenceVariance), MNE_TEST(testPhysicalScaling))
