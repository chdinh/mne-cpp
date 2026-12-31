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
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <numbers>
#include <format>
#include <vector>
#include <array>
#include <algorithm>
#include <limits>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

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
        info.sfreq = 100.0;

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
     * @brief Build a 5 x 600 test data matrix with known EOG artifacts.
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
    static Matrix<double> makeTestData()
    {
        const int nTimes = 600;
        Matrix<double> data(5, nTimes);

        // EOG1: 1 Hz sine (6 complete cycles in 600 samples at 100 Hz)
        for (int t = 0; t < nTimes; ++t) {
            data[3, t] = std::sin(2.0 * std::numbers::pi * 1.0 * static_cast<double>(t) / static_cast<double>(nTimes / 6));
        }

        // EOG2: 3 Hz sine (18 complete cycles)
        for (int t = 0; t < nTimes; ++t) {
            data[4, t] = std::sin(2.0 * std::numbers::pi * 3.0 * static_cast<double>(t) / static_cast<double>(nTimes / 6));
        }

        // Clean sine wave base signal at 5 Hz (30 complete cycles)
        Vector<double> cleanSine(nTimes);
        for (int t = 0; t < nTimes; ++t) {
            cleanSine[t] = std::sin(2.0 * std::numbers::pi * 5.0 * static_cast<double>(t) / static_cast<double>(nTimes / 6));
        }

        for (int t = 0; t < nTimes; ++t) {
            data[0, t] = cleanSine[t];
            data[1, t] = cleanSine[t] + 2. * data[3, t];
            data[2, t] = cleanSine[t] + 1.5 * data[3, t] + .5 * data[4, t];
        }
        return data;
    }

    static Vector<double> row(const Matrix<double>& data, std::size_t index)
    {
        Vector<double> result(data.extent(1));
        for (std::size_t t = 0; t < result.size(); ++t) {
            result[t] = data[index, t];
        }
        return result;
    }

    static bool nearRows(const Vector<double>& a, const Vector<double>& b, double tolerance)
    {
        return (a - b).norm() <= tolerance * std::min(a.norm(), b.norm());
    }

    static double rms(const Vector<double>& v)
    {
        return v.norm() / std::sqrt(static_cast<double>(v.size()));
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
        Matrix<double> data = Matrix<double>(6, n);
        for (int t = 0; t < n; ++t) {
            const double eog1 = std::sin(2 * std::numbers::pi * t / 97.0) + 0.3 + 0.2 * std::sin(2 * std::numbers::pi * t / 13.0);
            const double eog2 = std::cos(2 * std::numbers::pi * t / 41.0) - 0.1;
            data[4, t] = eog1;
            data[5, t] = eog2;
            data[0, t] = 0.5 * std::sin(2 * std::numbers::pi * t / 7.0) + 0.8 * eog1 + 2.0;
            data[1, t] = 0.4 * std::cos(2 * std::numbers::pi * t / 11.0) + 0.3 * eog1 - 0.6 * eog2 - 1.0;
            data[2, t] = 0.7 * eog2 + std::sin(t / 5.0);
            data[3, t] = (t / 50) % 2;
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

        const Matrix<double> original = data;
        EOGRegression reg;
        reg.fit(data, info);
        reg.apply(data, info);
        constexpr double expected[2][2] = {{0.8010814086290897, 0.00240334589394143}, {0.30073710196663533, -0.5979629657184007}};
        MNE_COMPARE(reg.coefficients().size(), std::size_t{4});
        for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t c = 0; c < 2; ++c) {
                MNE_VERIFY2(std::abs(reg.coefficients()[r, c] - expected[r][c]) < 1e-12, "coefficients differ from mne");
            }
        }
        std::array<double, 2> sums{};
        for (int t = 0; t < n; ++t) {
            sums[0] += data[0, t];
            sums[1] += data[1, t];
        }
        const auto near = [](double a, double b) {
            return std::abs(a - b) <= 1e-9 * std::abs(b);
        };
        MNE_VERIFY(near(data[0, 0], 2.2489904041658036e-05) && near(data[0, n - 1], 2.7367144766439542e-05));
        MNE_VERIFY(near(sums[0], 0.011265520590820817));
        MNE_VERIFY(near(data[1, 0], -4.5549728635560728e-06) && near(data[1, n - 1], -1.1170559526140545e-05));
        MNE_VERIFY(near(sums[1], -0.004261647161752561));
        for (std::size_t i = 2; i < 6; ++i) {
            MNE_VERIFY((row(data, i) - row(original, i)).norm() == 0.);
        }
    }

    void testFitApplyReducesEog()
    {
        Info info = makeTestInfo();
        Matrix<double> data = makeTestData();
        const int nTimes = static_cast<int>(data.extent(1));

        // Reconstruct the clean sine used in makeTestData
        Vector<double> cleanSine(nTimes);
        for (int t = 0; t < nTimes; ++t) {
            cleanSine[t] = std::sin(2.0 * std::numbers::pi * 5.0 * static_cast<double>(t) / static_cast<double>(nTimes / 6));
        }
        double rmsBefore = rms(row(data, 1) - cleanSine);

        EOGRegression::fitApply(data, info);

        double rmsAfter = rms(row(data, 1) - cleanSine);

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
        Matrix<double> data = makeTestData();
        Matrix<double> dataBefore = data;

        EOGRegression::fitApply(data, info);

        // Channel 1 (MEG2) had EOG contamination — should be changed
        MNE_VERIFY(!nearRows(row(data, 1), row(dataBefore, 1), 1e-10));
        // Channel 2 (EEG1) had EOG contamination — should be changed
        MNE_VERIFY(!nearRows(row(data, 2), row(dataBefore, 2), 1e-10));
    }

    //=========================================================================================================
    /**
     * @brief EOG channels themselves should remain unchanged.
     */
    void testEogChannelsUnchanged()
    {
        Info info = makeTestInfo();
        Matrix<double> data = makeTestData();
        Matrix<double> dataBefore = data;

        EOGRegression::fitApply(data, info);

        // EOG1 (channel 3) unchanged
        MNE_VERIFY(nearRows(row(data, 3), row(dataBefore, 3), 1e-12));
        // EOG2 (channel 4) unchanged
        MNE_VERIFY(nearRows(row(data, 4), row(dataBefore, 4), 1e-12));
    }

    //=========================================================================================================
    /**
     * @brief Specifying EOG channels by name should work correctly.
     */
    void testExplicitEogChannels()
    {
        Info info = makeTestInfo();
        Matrix<double> data = makeTestData();

        // Only specify EOG1 — regression should only use EOG1
        StringList eogNames = {"EOG1"};
        EOGRegression reg;
        reg.fit(data, info, eogNames);

        MNE_VERIFY(reg.isFitted());
        // The data channels MEG1, MEG2, EEG1 x EOG1; the unused EOG2 is not a data channel
        MNE_COMPARE(reg.coefficients().extent(0), static_cast<std::size_t>(3));
        MNE_COMPARE(reg.coefficients().extent(1), static_cast<std::size_t>(1));
    }

    //=========================================================================================================
    /**
     * @brief Auto-detect EOG channels from Info kind field.
     */
    void testAutoDetectEog()
    {
        Info info = makeTestInfo();
        Matrix<double> data = makeTestData();

        EOGRegression reg;
        reg.fit(data, info); // no explicit EOG list — auto-detect

        MNE_VERIFY(reg.isFitted());
        // 3 target channels (MEG1, MEG2, EEG1) x 2 EOG channels (EOG1, EOG2)
        MNE_COMPARE(reg.coefficients().extent(0), static_cast<std::size_t>(3));
        MNE_COMPARE(reg.coefficients().extent(1), static_cast<std::size_t>(2));
    }

    //=========================================================================================================
    /**
     * @brief Coefficients matrix should have correct dimensions.
     */
    void testCoefficientsShape()
    {
        Info info = makeTestInfo();
        Matrix<double> data = makeTestData();

        EOGRegression reg;
        reg.fit(data, info);

        // n_targets x n_eog = 3 x 2
        const Matrix<double>& beta = reg.coefficients();
        MNE_COMPARE(beta.extent(0), static_cast<std::size_t>(3));
        MNE_COMPARE(beta.extent(1), static_cast<std::size_t>(2));

        // Check that the regression coefficients match the known mixing.
        // Use a relaxed tolerance for "should be zero" coefficients because
        // spurious correlations between the sine wave and triangle/sawtooth
        // signals can produce small non-zero values with limited samples.
        const double tolZero = 0.3;
        const double tolCoeff = 0.15;

        // Channel 0 (MEG1): no EOG => beta(0,:) ≈ [0, 0]
        MNE_VERIFY(std::abs(beta[0, 0]) < tolZero);
        MNE_VERIFY(std::abs(beta[0, 1]) < tolZero);

        // Channel 1 (MEG2): 2.0 * EOG1 => beta(1,0) ≈ 2.0, beta(1,1) ≈ 0
        MNE_VERIFY(std::abs(beta[1, 0] - 2.0) < tolCoeff);
        MNE_VERIFY(std::abs(beta[1, 1]) < tolZero);

        // Channel 2 (EEG1): 1.5 * EOG1 + 0.5 * EOG2 => beta(2,0) ≈ 1.5, beta(2,1) ≈ 0.5
        MNE_VERIFY(std::abs(beta[2, 0] - 1.5) < tolCoeff);
        MNE_VERIFY(std::abs(beta[2, 1] - 0.5) < tolCoeff);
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

        Matrix<double> data(2, 50);
        for (std::size_t t = 0; t < 50; ++t) {
            data[0, t] = static_cast<double>(t);
            data[1, t] = -data[0, t];
        }
        Matrix<double> dataBefore = data;

        EOGRegression::fitApply(data, info);

        // Data should be unchanged
        MNE_VERIFY((data - dataBefore).norm() <= 1e-15 * dataBefore.norm());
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
        Matrix<double> data = makeTestData();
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
        Matrix<double> data1 = makeTestData();
        Matrix<double> data2 = makeTestData();

        // Method 1: static fitApply
        EOGRegression::fitApply(data1, info);

        // Method 2: separate fit + apply
        EOGRegression reg;
        reg.fit(data2, info);
        reg.apply(data2, info);

        MNE_VERIFY((data1 - data2).norm() <= 1e-12 * std::min(data1.norm(), data2.norm()));
    }

    void testRejectsUnidentifiableFit()
    {
        auto info = makeTestInfo();
        auto data = makeTestData();
        EOGRegression reg;
        MNE_VERIFY(reg.fit(data, info));
        MNE_VERIFY(reg.fit(data, *reg.info(), reg.eogNames()));
        MNE_VERIFY(!reg.fit(data, info, {"EOG1", "missing"}));
        MNE_VERIFY(!reg.isFitted());
        MNE_VERIFY(reg.coefficients().size() == 0);
        MNE_VERIFY(!reg.fit(data, info, {"EOG1", "eog 1"}));
        for (std::size_t t = 0; t < data.extent(1); ++t) {
            data[4, t] = 2. * data[3, t] + 1.;
        }
        MNE_VERIFY(!reg.fit(data, info));
        for (std::size_t t = 0; t < data.extent(1); ++t) {
            data[4, t] = .1;
        }
        MNE_VERIFY(!reg.fit(data, info));
        data = makeTestData();
        data[4, 3] = std::numeric_limits<double>::quiet_NaN();
        MNE_VERIFY(!reg.fit(data, info));
        data = makeTestData();
        info.ch_names.pop_back();
        MNE_VERIFY(!reg.fit(data, info));
    }

    void testReferenceIsPreserved()
    {
        const auto info = makeTestInfo();
        auto data = makeTestData();
        const auto original = row(data, 2);
        EOGRegression reg;
        MNE_VERIFY(reg.fit(data, info, {"EEG1"}));
        MNE_COMPARE(reg.targetNames().size(), std::size_t{2});
        MNE_VERIFY(reg.apply(data, info));
        MNE_VERIFY((row(data, 2) - original).norm() == 0.);
        Matrix<double> beta(1, 1);
        MNE_VERIFY(!EOGRegression::fromCoefficients(beta, {"EEG1"}, {"EEG1"}).isFitted());
        beta[0, 0] = std::numeric_limits<double>::infinity();
        MNE_VERIFY(!EOGRegression::fromCoefficients(beta, {"EEG1"}, {"EOG1"}).isFitted());
    }

    void testCorrectionIsAtomic()
    {
        auto info = makeTestInfo();
        auto data = makeTestData();
        EOGRegression reg;
        MNE_VERIFY(reg.fit(data, info));
        const auto before = data;
        info.chs[2].unit = FIFF_UNIT_T;
        MNE_VERIFY(!reg.apply(data, info));
        MNE_VERIFY((data - before).norm() == 0.);
        info = makeTestInfo();
        info.ch_names[3] = info.chs[3].ch_name = "eog 1";
        info.ch_names[4] = info.chs[4].ch_name = "EOG 1";
        MNE_VERIFY(!reg.apply(data, info));
        MNE_VERIFY((data - before).norm() == 0.);
        info = makeTestInfo();
        data[2, data.extent(1) - 1] = std::numeric_limits<double>::quiet_NaN();
        MNE_VERIFY(!reg.apply(data, info));
        data[2, data.extent(1) - 1] = before[2, data.extent(1) - 1];
        MNE_VERIFY((data - before).norm() == 0.);
    }

    void testReferenceScaling()
    {
        auto info = makeTestInfo();
        auto data = makeTestData();
        const auto clean = row(data, 0);
        for (std::size_t t = 0; t < data.extent(1); ++t) {
            data[3, t] *= 1e-12;
            data[4, t] *= 1e-6;
        }
        EOGRegression reg;
        MNE_VERIFY(reg.fit(data, info));
        MNE_VERIFY(std::abs(reg.coefficients()[2, 0] * 1e-12 - 1.5) < 1e-12);
        MNE_VERIFY(std::abs(reg.coefficients()[2, 1] * 1e-6 - .5) < 1e-12);
        MNE_VERIFY(reg.apply(data, info));
        MNE_VERIFY(nearRows(row(data, 2), clean, 1e-12));
    }

    void testApplyFindsTheChannelsByName()
    {
        // Like mne.preprocessing.EOGRegression.apply, the fitted channels are looked up in the info of the data
        Info info = makeTestInfo();
        const Matrix<double> original = makeTestData();
        Matrix<double> expected = original;
        EOGRegression reg;
        reg.fit(expected, info);
        reg.apply(expected, info);

        const std::vector<int> order = {4, 2, 0, 3, 1};
        Info reorderedInfo = info;
        Matrix<double> data(5, original.extent(1));
        for (int i = 0; i < 5; ++i) {
            reorderedInfo.chs[i] = info.chs[order[i]];
            reorderedInfo.ch_names[i] = info.ch_names[order[i]];
            for (std::size_t t = 0; t < data.extent(1); ++t) {
                data[i, t] = original[order[i], t];
            }
        }
        reg.apply(data, reorderedInfo);
        for (int i = 0; i < 5; ++i)
            MNE_VERIFY2(nearRows(row(data, i), row(expected, order[i]), 1e-12), reorderedInfo.ch_names[i].c_str());

        // A fitted channel missing from the data leaves the data unchanged
        Info missing = reorderedInfo;
        missing.ch_names[0] = missing.chs[0].ch_name = "OTHER";
        const Matrix<double> before = data;
        reg.apply(data, missing);
        MNE_VERIFY((data - before).norm() == 0.);
    }
};

//=============================================================================================================

MNE_TEST_MAIN(TestDspEogRegression, MNE_TEST(testMatchesPython), MNE_TEST(testFitApplyReducesEog), MNE_TEST(testNonEogChannelsModified), MNE_TEST(testEogChannelsUnchanged), MNE_TEST(testExplicitEogChannels), MNE_TEST(testAutoDetectEog), MNE_TEST(testCoefficientsShape), MNE_TEST(testNoEogChannelsWarns), MNE_TEST(testIsFitted), MNE_TEST(testStaticFitApply), MNE_TEST(testRejectsUnidentifiableFit), MNE_TEST(testReferenceIsPreserved), MNE_TEST(testCorrectionIsAtomic), MNE_TEST(testReferenceScaling), MNE_TEST(testApplyFindsTheChannelsByName))

//=============================================================================================================
