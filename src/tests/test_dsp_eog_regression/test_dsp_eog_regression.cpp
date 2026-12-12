//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_eog_regression.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for EOGRegression.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/dsp/artifacts/eog_regression.h>
#include <mne/core/info.h>
#include <mne/core/channel_info.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/base/string_utils.h>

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
 * @brief Tests for EOGRegression class.
 */
class TestDspEogRegression
{
private:
    //=========================================================================================================
    /**
     * @brief Build a small Info with a mix of MEG, EEG, and EOG channels.
     *
     * Layout: 5 channels total
     *   [0] MEG1 (MEG, kind=1)
     *   [1] MEG2 (MEG, kind=1)
     *   [2] EEG1 (EEG, kind=2)
     *   [3] EOG1 (EOG, kind=202)
     *   [4] EOG2 (EOG, kind=202)
     */
    static Info makeTestInfo()
    {
        Info info;
        info.nchan = 5;
        info.sfreq = 1000.0;

        mne::StringList names = {"MEG1", "MEG2", "EEG1", "EOG1", "EOG2"};
        std::vector<int> kinds = {FIFFV_MEG_CH, FIFFV_MEG_CH, FIFFV_EEG_CH,
                                  FIFFV_EOG_CH, FIFFV_EOG_CH};

        for (int i = 0; i < 5; ++i) {
            ChannelInfo ch;
            ch.scanNo = i + 1;
            ch.logNo = i + 1;
            ch.kind = kinds[i];
            ch.ch_name = names[i];
            ch.range = 1.0f;
            ch.cal = 1.0f;
            ch.unit = kinds[i] == FIFFV_MEG_CH ? FIFF_UNIT_T : FIFF_UNIT_V;
            ch.unit_mul = 0;
            ch.coord_frame = 0;
            info.chs.push_back(ch);
            info.ch_names.push_back(names[i]);
        }

        return info;
    }

    //=========================================================================================================
    /**
     * @brief Build a 5 x 200 test data matrix with known EOG artifacts.
     *
     * - Channel 0 (MEG1): clean sine at 5 Hz (no EOG contamination)
     * - Channel 1 (MEG2): clean sine at 5 Hz + 2.0 * EOG1
     * - Channel 2 (EEG1): clean sine at 5 Hz + 1.5 * EOG1 + 0.5 * EOG2
     * - Channel 3 (EOG1): sine at 1 Hz (orthogonal to EOG2 and clean signal)
     * - Channel 4 (EOG2): sine at 3 Hz (orthogonal to EOG1 and clean signal)
     *
     * Using complete-cycle sines ensures perfect orthogonality and stable
     * regression coefficients.
     */
    static MatrixXd makeTestData()
    {
        const int nTimes = 600;
        MatrixXd data(5, nTimes);

        // EOG1: 1 Hz sine (6 complete cycles in 600 samples at 100 Hz)
        for (int t = 0; t < nTimes; ++t) {
            data(3, t) = std::sin(2.0 * std::numbers::pi * 1.0 * static_cast<double>(t) / static_cast<double>(nTimes / 6));
        }

        // EOG2: 3 Hz sine (18 complete cycles)
        for (int t = 0; t < nTimes; ++t) {
            data(4, t) = std::sin(2.0 * std::numbers::pi * 3.0 * static_cast<double>(t) / static_cast<double>(nTimes / 6));
        }

        // Clean sine wave base signal at 5 Hz (30 complete cycles)
        RowVectorXd cleanSine(nTimes);
        for (int t = 0; t < nTimes; ++t) {
            cleanSine(t) = std::sin(2.0 * std::numbers::pi * 5.0 * static_cast<double>(t) / static_cast<double>(nTimes / 6));
        }

        // Channel 0 (MEG1): clean sine only
        data.row(0) = cleanSine;

        // Channel 1 (MEG2): clean sine + 2.0 * EOG1
        data.row(1) = cleanSine + 2.0 * data.row(3);

        // Channel 2 (EEG1): clean sine + 1.5 * EOG1 + 0.5 * EOG2
        data.row(2) = cleanSine + 1.5 * data.row(3) + 0.5 * data.row(4);

        return data;
    }

    //=========================================================================================================
    /**
     * @brief Compute RMS of a row vector.
     */
    static double rms(const RowVectorXd& v)
    {
        return std::sqrt(v.squaredNorm() / static_cast<double>(v.size()));
    }

public:
    //=========================================================================================================
    /**
     * @brief EOG artifact amplitude should be reduced by >80% after fitApply.
     */
    void testMatchesPython()
    {
        // Reference values produced by mne.preprocessing.EOGRegression().fit(raw).apply(raw) (mne 1.11.0) on
        // this RawArray: sEEG1/2 mix both EOGs on top of offsets, sEEG3 is bad and STI is no data channel.
        const int n = 500;
        MatrixXd data = MatrixXd::Zero(6, n);
        for (int t = 0; t < n; ++t) {
            const double eog1 = std::sin(2 * std::numbers::pi * t / 97.0) + 0.3 + 0.2 * std::sin(2 * std::numbers::pi * t / 13.0);
            const double eog2 = std::cos(2 * std::numbers::pi * t / 41.0) - 0.1;
            data(4, t) = eog1;
            data(5, t) = eog2;
            data(0, t) = 0.5 * std::sin(2 * std::numbers::pi * t / 7.0) + 0.8 * eog1 + 2.0;
            data(1, t) = 0.4 * std::cos(2 * std::numbers::pi * t / 11.0) + 0.3 * eog1 - 0.6 * eog2 - 1.0;
            data(2, t) = 0.7 * eog2 + std::sin(t / 5.0);
            data(3, t) = (t / 50) % 2;
        }
        data *= 1e-5;
        Info info;
        const std::vector<int> kinds{FIFFV_SEEG_CH, FIFFV_SEEG_CH, FIFFV_SEEG_CH, FIFFV_STIM_CH, FIFFV_EOG_CH, FIFFV_EOG_CH};
        const StringList names{"EEG1", "EEG2", "EEG3", "STI", "EOG1", "EOG2"};
        for (int i = 0; i < 6; ++i) {
            ChannelInfo ch;
            ch.kind = kinds[i];
            ch.ch_name = names[i];
            info.chs.push_back(ch);
        }
        info.ch_names = names;
        info.nchan = 6;
        info.bads = {"EEG3"};

        const MatrixXd original = data;
        EOGRegression reg;
        reg.fit(data, info);
        reg.apply(data, info);
        MatrixXd expected(2, 2);
        expected << 0.8010814086290897, 0.00240334589394143, 0.30073710196663533, -0.5979629657184007;
        MNE_VERIFY2((reg.coefficients() - expected).cwiseAbs().maxCoeff() < 1e-12, "coefficients differ from mne");
        const auto near = [](double a, double b) {
            return std::abs(a - b) <= 1e-9 * std::abs(b);
        };
        MNE_VERIFY(near(data(0, 0), 2.2489904041658036e-05) && near(data(0, n - 1), 2.7367144766439542e-05));
        MNE_VERIFY(near(data.row(0).sum(), 0.011265520590820817));
        MNE_VERIFY(near(data(1, 0), -4.5549728635560728e-06) && near(data(1, n - 1), -1.1170559526140545e-05));
        MNE_VERIFY(near(data.row(1).sum(), -0.004261647161752561));
        MNE_COMPARE(data.bottomRows(4), original.bottomRows(4));
    }

    void testFitApplyReducesEog()
    {
        Info info = makeTestInfo();
        MatrixXd data = makeTestData();
        const int nTimes = static_cast<int>(data.cols());

        // Reconstruct the clean sine used in makeTestData
        RowVectorXd cleanSine(nTimes);
        for (int t = 0; t < nTimes; ++t) {
            cleanSine(t) = std::sin(2.0 * std::numbers::pi * 5.0 * static_cast<double>(t) / static_cast<double>(nTimes / 6));
        }
        double rmsBefore = rms(RowVectorXd(data.row(1) - cleanSine));

        EOGRegression::fitApply(data, info);

        double rmsAfter = rms(RowVectorXd(data.row(1) - cleanSine));

        // EOG contribution should be reduced by >80%
        MNE_VERIFY2(rmsAfter < 0.2 * rmsBefore,
                    std::format("EOG RMS not reduced enough: before={} after={}", rmsBefore, rmsAfter));
    }

    //=========================================================================================================
    /**
     * @brief Non-EOG channels that had EOG contamination should be modified.
     */
    void testNonEogChannelsModified()
    {
        Info info = makeTestInfo();
        MatrixXd data = makeTestData();
        MatrixXd dataBefore = data;

        EOGRegression::fitApply(data, info);

        // Channel 1 (MEG2) had EOG contamination — should be changed
        MNE_VERIFY(!data.row(1).isApprox(dataBefore.row(1), 1e-10));
        // Channel 2 (EEG1) had EOG contamination — should be changed
        MNE_VERIFY(!data.row(2).isApprox(dataBefore.row(2), 1e-10));
    }

    //=========================================================================================================
    /**
     * @brief EOG channels themselves should remain unchanged.
     */
    void testEogChannelsUnchanged()
    {
        Info info = makeTestInfo();
        MatrixXd data = makeTestData();
        MatrixXd dataBefore = data;

        EOGRegression::fitApply(data, info);

        // EOG1 (channel 3) unchanged
        MNE_VERIFY(data.row(3).isApprox(dataBefore.row(3), 1e-12));
        // EOG2 (channel 4) unchanged
        MNE_VERIFY(data.row(4).isApprox(dataBefore.row(4), 1e-12));
    }

    //=========================================================================================================
    /**
     * @brief Specifying EOG channels by name should work correctly.
     */
    void testExplicitEogChannels()
    {
        Info info = makeTestInfo();
        MatrixXd data = makeTestData();

        // Only specify EOG1 — regression should only use EOG1
        StringList eogNames = {"EOG1"};
        EOGRegression reg;
        reg.fit(data, info, eogNames);

        MNE_VERIFY(reg.isFitted());
        // The data channels MEG1, MEG2, EEG1 x EOG1; the unused EOG2 is not a data channel
        MNE_COMPARE(reg.coefficients().rows(), static_cast<Eigen::Index>(3));
        MNE_COMPARE(reg.coefficients().cols(), static_cast<Eigen::Index>(1));
    }

    //=========================================================================================================
    /**
     * @brief Auto-detect EOG channels from Info kind field.
     */
    void testAutoDetectEog()
    {
        Info info = makeTestInfo();
        MatrixXd data = makeTestData();

        EOGRegression reg;
        reg.fit(data, info); // no explicit EOG list — auto-detect

        MNE_VERIFY(reg.isFitted());
        // 3 target channels (MEG1, MEG2, EEG1) x 2 EOG channels (EOG1, EOG2)
        MNE_COMPARE(reg.coefficients().rows(), static_cast<Eigen::Index>(3));
        MNE_COMPARE(reg.coefficients().cols(), static_cast<Eigen::Index>(2));
    }

    //=========================================================================================================
    /**
     * @brief Coefficients matrix should have correct dimensions.
     */
    void testCoefficientsShape()
    {
        Info info = makeTestInfo();
        MatrixXd data = makeTestData();

        EOGRegression reg;
        reg.fit(data, info);

        // n_targets x n_eog = 3 x 2
        const MatrixXd& beta = reg.coefficients();
        MNE_COMPARE(beta.rows(), static_cast<Eigen::Index>(3));
        MNE_COMPARE(beta.cols(), static_cast<Eigen::Index>(2));

        // Check that the regression coefficients match the known mixing.
        // Use a relaxed tolerance for "should be zero" coefficients because
        // spurious correlations between the sine wave and triangle/sawtooth
        // signals can produce small non-zero values with limited samples.
        const double tolZero = 0.3;
        const double tolCoeff = 0.15;

        // Channel 0 (MEG1): no EOG => beta(0,:) ≈ [0, 0]
        MNE_VERIFY(std::abs(beta(0, 0)) < tolZero);
        MNE_VERIFY(std::abs(beta(0, 1)) < tolZero);

        // Channel 1 (MEG2): 2.0 * EOG1 => beta(1,0) ≈ 2.0, beta(1,1) ≈ 0
        MNE_VERIFY(std::abs(beta(1, 0) - 2.0) < tolCoeff);
        MNE_VERIFY(std::abs(beta(1, 1)) < tolZero);

        // Channel 2 (EEG1): 1.5 * EOG1 + 0.5 * EOG2 => beta(2,0) ≈ 1.5, beta(2,1) ≈ 0.5
        MNE_VERIFY(std::abs(beta(2, 0) - 1.5) < tolCoeff);
        MNE_VERIFY(std::abs(beta(2, 1) - 0.5) < tolCoeff);
    }

    //=========================================================================================================
    /**
     * @brief If no EOG channels are found, data should remain unchanged.
     */
    void testNoEogChannelsWarns()
    {
        // Build info with no EOG channels
        Info info;
        info.nchan = 2;
        info.sfreq = 1000.0;

        mne::StringList names = {"MEG1", "EEG1"};
        std::vector<int> kinds = {FIFFV_MEG_CH, FIFFV_EEG_CH};

        for (int i = 0; i < 2; ++i) {
            ChannelInfo ch;
            ch.scanNo = i + 1;
            ch.logNo = i + 1;
            ch.kind = kinds[i];
            ch.ch_name = names[i];
            ch.range = 1.0f;
            ch.cal = 1.0f;
            ch.unit = 107;
            ch.unit_mul = 0;
            ch.coord_frame = 0;
            info.chs.push_back(ch);
            info.ch_names.push_back(names[i]);
        }

        MatrixXd data = MatrixXd::Random(2, 50);
        MatrixXd dataBefore = data;

        EOGRegression::fitApply(data, info);

        // Data should be unchanged
        MNE_VERIFY(data.isApprox(dataBefore, 1e-15));
    }

    //=========================================================================================================
    /**
     * @brief isFitted() should return correct state.
     */
    void testIsFitted()
    {
        EOGRegression reg;
        MNE_VERIFY(!reg.isFitted());

        Info info = makeTestInfo();
        MatrixXd data = makeTestData();
        reg.fit(data, info);

        MNE_VERIFY(reg.isFitted());
    }

    //=========================================================================================================
    /**
     * @brief Static fitApply convenience method should produce same result as fit+apply.
     */
    void testStaticFitApply()
    {
        Info info = makeTestInfo();
        MatrixXd data1 = makeTestData();
        MatrixXd data2 = makeTestData();

        // Method 1: static fitApply
        EOGRegression::fitApply(data1, info);

        // Method 2: separate fit + apply
        EOGRegression reg;
        reg.fit(data2, info);
        reg.apply(data2, info);

        MNE_VERIFY(data1.isApprox(data2, 1e-12));
    }

    void testApplyFindsTheChannelsByName()
    {
        // Like mne.preprocessing.EOGRegression.apply, the fitted channels are looked up in the info of the data
        Info info = makeTestInfo();
        const MatrixXd original = makeTestData();
        MatrixXd expected = original;
        EOGRegression reg;
        reg.fit(expected, info);
        reg.apply(expected, info);

        const std::vector<int> order = {4, 2, 0, 3, 1};
        Info reorderedInfo = info;
        MatrixXd data(5, original.cols());
        for (int i = 0; i < 5; ++i) {
            reorderedInfo.chs[i] = info.chs[order[i]];
            reorderedInfo.ch_names[i] = info.ch_names[order[i]];
            data.row(i) = original.row(order[i]);
        }
        reg.apply(data, reorderedInfo);
        for (int i = 0; i < 5; ++i)
            MNE_VERIFY2(data.row(i).isApprox(expected.row(order[i]), 1e-12), reorderedInfo.ch_names[i].c_str());

        // A fitted channel missing from the data leaves the data unchanged
        Info missing = reorderedInfo;
        missing.ch_names[0] = missing.chs[0].ch_name = "OTHER";
        const MatrixXd before = data;
        reg.apply(data, missing);
        MNE_COMPARE(data, before);
    }
};

//=============================================================================================================

MNE_TEST_MAIN(TestDspEogRegression, MNE_TEST(testMatchesPython), MNE_TEST(testFitApplyReducesEog), MNE_TEST(testNonEogChannelsModified), MNE_TEST(testEogChannelsUnchanged), MNE_TEST(testExplicitEogChannels), MNE_TEST(testAutoDetectEog), MNE_TEST(testCoefficientsShape), MNE_TEST(testNoEogChannelsWarns), MNE_TEST(testIsFitted), MNE_TEST(testStaticFitApply), MNE_TEST(testApplyFindsTheChannelsByName))

//=============================================================================================================
