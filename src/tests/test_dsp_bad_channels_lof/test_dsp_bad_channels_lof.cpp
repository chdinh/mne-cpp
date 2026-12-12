//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_bad_channels_lof.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for LOF-based bad channel detection.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/dsp/artifacts/bad_channels_lof.h>
#include <mne/base/string_utils.h>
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

#include <algorithm>
#include <random>
#include <format>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * @brief Tests for LOF bad channel detection.
 */
class TestDspBadChannelsLof
{
private:
    static Info makeTestInfo(int nCh, int kind = FIFFV_EEG_CH)
    {
        Info info;
        info.nchan = nCh;
        info.sfreq = 1000.0;

        const std::string prefix = (kind == FIFFV_MEG_CH) ? "MEG" : "EEG";
        for (int i = 0; i < nCh; ++i) {
            ChannelInfo ch;
            ch.scanNo = i + 1;
            ch.logNo = i + 1;
            ch.kind = kind;
            ch.ch_name = std::format("{}{}", prefix, i + 1);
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

public:
    void initTestCase()
    {
    }

    void testLofScoresNormalData()
    {
        // All points similar → LOF ≈ 1
        std::mt19937 gen(42);
        std::normal_distribution<> dist(0.0, 1.0);

        MatrixXd features(20, 3);
        for (int i = 0; i < 20; ++i) {
            for (int j = 0; j < 3; ++j) {
                features(i, j) = dist(gen);
            }
        }

        VectorXd lof = compute_lof_scores(features, 5);

        MNE_COMPARE(lof.size(), static_cast<Eigen::Index>(20));

        // All scores should be close to 1 for uniform data
        for (int i = 0; i < 20; ++i) {
            MNE_VERIFY2(lof(i) > 0.5 && lof(i) < 3.0,
                        std::format("LOF({})={}, expected near 1", i, lof(i)));
        }
    }

    void testLofScoresDetectsOutlier()
    {
        // Create cluster of normal points + one outlier
        MatrixXd features(21, 2);
        std::mt19937 gen(42);
        std::normal_distribution<> dist(0.0, 0.5);

        for (int i = 0; i < 20; ++i) {
            features(i, 0) = dist(gen);
            features(i, 1) = dist(gen);
        }
        // Outlier far from cluster
        features(20, 0) = 20.0;
        features(20, 1) = 20.0;

        VectorXd lof = compute_lof_scores(features, 5);

        // Outlier should have highest LOF score
        int maxIdx = 0;
        for (int i = 1; i < 21; ++i) {
            if (lof(i) > lof(maxIdx))
                maxIdx = i;
        }
        MNE_COMPARE(maxIdx, 20);
        MNE_VERIFY2(lof(20) > 2.0,
                    std::format("Outlier LOF={}, expected > 2", lof(20)));
    }

    void testFindBadChannelsWithOutlier()
    {
        int nCh = 20;
        Info info = makeTestInfo(nCh);

        std::mt19937 gen(42);
        std::normal_distribution<> dist(0.0, 1.0);

        MatrixXd data(nCh, 1000);
        for (int i = 0; i < nCh; ++i) {
            for (int j = 0; j < 1000; ++j) {
                data(i, j) = dist(gen);
            }
        }

        // Make channel 5 an outlier: huge amplitude
        data.row(5) *= 100.0;

        BadChannelsLOFParams params;
        params.iNNeighbors = 5;
        params.dThreshold = 2.0;

        StringList bads = find_bad_channels_lof(data, info, params);
        MNE_VERIFY2(std::ranges::contains(bads, "EEG6"),
                    std::format("Expected EEG6 in bads, got: {}", mne::join(bads, ", ")));
    }

    void testCleanDataNoBads()
    {
        int nCh = 15;
        Info info = makeTestInfo(nCh);

        std::mt19937 gen(42);
        std::normal_distribution<> dist(0.0, 1.0);

        MatrixXd data(nCh, 1000);
        for (int i = 0; i < nCh; ++i) {
            for (int j = 0; j < 1000; ++j) {
                data(i, j) = dist(gen);
            }
        }

        BadChannelsLOFParams params;
        params.iNNeighbors = 5;
        params.dThreshold = 3.0; // High threshold

        StringList bads = find_bad_channels_lof(data, info, params);
        // With uniform data and high threshold, should find few/no bads
        MNE_VERIFY2(bads.size() <= 2,
                    std::format("Too many false positives: {}", bads.size()));
    }

    void testMegOnlyFilter()
    {
        // Mix of MEG and EEG channels
        Info info;
        info.nchan = 6;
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
        for (int i = 0; i < 3; ++i) {
            ChannelInfo ch;
            ch.scanNo = i + 4;
            ch.logNo = i + 4;
            ch.kind = FIFFV_EEG_CH;
            ch.ch_name = std::format("EEG{}", i + 1);
            ch.range = 1.0f;
            ch.cal = 1.0f;
            info.chs.push_back(ch);
            info.ch_names.push_back(ch.ch_name);
        }

        MatrixXd data = MatrixXd::Random(6, 500);

        BadChannelsLOFParams params;
        params.bMegOnly = true;

        // Should only check MEG channels, but 3 channels is minimum
        StringList bads = find_bad_channels_lof(data, info, params);
        for (const std::string& name : bads) {
            MNE_VERIFY2(name.starts_with("MEG"),
                        std::format("MEG-only mode returned non-MEG channel: {}", name));
        }
    }

    void testTooFewChannels()
    {
        Info info = makeTestInfo(2);
        MatrixXd data = MatrixXd::Random(2, 100);
        StringList bads = find_bad_channels_lof(data, info);
        MNE_VERIFY(bads.empty());
    }

    void testFlatChannelDetected()
    {
        int nCh = 15;
        Info info = makeTestInfo(nCh);

        std::mt19937 gen(42);
        std::normal_distribution<> dist(0.0, 1.0);

        MatrixXd data(nCh, 1000);
        for (int i = 0; i < nCh; ++i) {
            for (int j = 0; j < 1000; ++j) {
                data(i, j) = dist(gen);
            }
        }

        // Make channel 3 flat
        data.row(3).setZero();

        BadChannelsLOFParams params;
        params.iNNeighbors = 5;
        params.dThreshold = 2.0;

        StringList bads = find_bad_channels_lof(data, info, params);
        MNE_VERIFY2(std::ranges::contains(bads, "EEG4"),
                    std::format("Expected flat EEG4 in bads, got: {}", mne::join(bads, ", ")));
    }

    void testLocalOutlierFactorInFloat()
    {
        // An embedded target scores float features in float, close to the double scores
        MatrixXd features = MatrixXd::Random(30, 3);
        features.row(7) *= 25.0;
        const VectorXd scores = compute_lof_scores(features, 5);
        const VectorXf scoresF = local_outlier_factor(features.cast<float>().eval(), 5);
        MNE_VERIFY((scoresF.cast<double>() - scores).cwiseAbs().maxCoeff() < 1e-4);
        Index worst = 0;
        scoresF.maxCoeff(&worst);
        MNE_COMPARE(worst, Index(7));
        MNE_VERIFY(local_outlier_factor(features, 30).isOnes()); // not fewer samples than neighbours
    }

    void cleanupTestCase()
    {
    }
};

//=============================================================================================================

MNE_TEST_MAIN(TestDspBadChannelsLof, MNE_TEST(testLofScoresNormalData), MNE_TEST(testLofScoresDetectsOutlier), MNE_TEST(testFindBadChannelsWithOutlier), MNE_TEST(testCleanDataNoBads), MNE_TEST(testMegOnlyFilter), MNE_TEST(testTooFewChannels), MNE_TEST(testFlatChannelDetected), MNE_TEST(testLocalOutlierFactorInFloat))
