//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_multitaper.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Tests for DPSS, Spectrum, and AverageTFR classes.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/dsp/tfr/dpss.h>
#include <mne/dsp/tfr/spectrum.h>
#include <mne/dsp/tfr/average_tfr.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <limits>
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
 * DECLARE CLASS TestDspMultitaper
 *
 * @brief The TestDspMultitaper class provides tests for DPSS and multitaper spectral analysis.
 */
class TestDspMultitaper
{
public:
    void initTestCase();

    // DPSS tests
    void testDpssInvalidAndLowBias();
    void testDpssBasic();
    void testDpssTaperCount();
    void testDpssOrthogonality();
    void testDpssEigenvaluesNearOne();
    void testDpssPeriodicMatchesScipy();

    // Spectrum tests
    void testPsdMatchesMnePython();
    void testPsdSinusoidal();
    void testPsdOutputDimensions();
    void testPsdFrequencyRange();
    void testPsdMultiChannel();

    // AverageTFR tests
    void testTfrSinusoidal();
    void testTfrOutputDimensions();
    void testTfrArrayMatchesMnePython();

    void cleanupTestCase();

private:
    MatrixXd generateSinusoidal(int nChannels, int nSamples, double sfreq,
                                const std::vector<double>& frequencies) const;
};

//=============================================================================================================

void TestDspMultitaper::initTestCase()
{
}

//=============================================================================================================

MatrixXd TestDspMultitaper::generateSinusoidal(int nChannels, int nSamples, double sfreq,
                                               const std::vector<double>& frequencies) const
{
    MatrixXd data = MatrixXd::Zero(nChannels, nSamples);
    for (int ch = 0; ch < nChannels; ++ch) {
        for (int s = 0; s < nSamples; ++s) {
            double t = s / sfreq;
            for (double freq : frequencies) {
                data(ch, s) += std::sin(2.0 * std::numbers::pi * freq * t);
            }
        }
    }
    return data;
}

//=============================================================================================================

void TestDspMultitaper::testDpssInvalidAndLowBias()
{
    for (double invalid : {0.0, -1.0, 8.5, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        MNE_VERIFY(DPSS::compute(17, invalid, 3).vecEigenvalues.size() == 0);
    }
    for (int invalid : {-2, 0, 18}) {
        MNE_VERIFY(DPSS::compute(17, 2.25, invalid, false).matTapers.extent(0) == 0);
    }
    MNE_VERIFY(DPSS::compute(0, 2.25).vecEigenvalues.size() == 0);
    // scipy.signal.windows.dpss(17, 2.25, 4, sym=False, return_ratios=True).
    // Signed endpoint samples distinguish mean/first-lobe orientation and periodic truncation.
    const DPSS periodic = DPSS::compute(17, 2.25, 4, false, true);
    MNE_COMPARE(static_cast<int>(periodic.matTapers.extent(0)), 3);
    const double ratios[] = {0.9999907149975417, 0.999487817600755, 0.988458625653974};
    const double end[] = {0.02832766212615211, -0.10547850731221929, 0.243457682781325};
    for (int k = 0; k < 3; ++k) {
        MNE_VERIFY(std::abs(periodic.vecEigenvalues[k] - ratios[k]) < 1e-12);
        MNE_VERIFY(std::abs(periodic.matTapers[k, 16] - end[k]) < 1e-12);
    }
    // A small first sample on the sixth taper precedes its first significant lobe.
    const auto narrow = DPSS::compute(7, 0.25, 7, true, false);
    MNE_COMPARE(narrow.vecEigenvalues.size(), std::size_t{7});
    MNE_VERIFY((std::abs(narrow.matTapers[5, 0] + 0.11116141427198012) < 1e-12));
    MNE_VERIFY((std::abs(narrow.matTapers[5, 1] - 0.43846048531956056) < 1e-12));
    // scipy.signal.windows.dpss(4096, 4, 7, return_ratios=True).
    const auto longWindow = DPSS::compute(4096, 4.0, 7, true, false);
    MNE_COMPARE(longWindow.vecEigenvalues.size(), std::size_t{7});
    MNE_VERIFY((std::abs(longWindow.matTapers[6, 1024] + 0.01496405088928553) < 1e-12));
    MNE_VERIFY(std::abs(longWindow.vecEigenvalues[6] - 0.9366524313644615) < 1e-12);
    const auto fallback = DPSS::compute(17, 0.25, 2, false, true);
    MNE_COMPARE(static_cast<int>(fallback.matTapers.extent(0)), 1);
    MNE_VERIFY(fallback.vecEigenvalues[0] < 0.9);
}

//=============================================================================================================

void TestDspMultitaper::testDpssBasic()
{
    int N = 256;
    double halfBandwidth = 4.0;
    DPSS result = DPSS::compute(N, halfBandwidth);

    // Default nTapers = 2*halfBandwidth - 1 = 7
    MNE_VERIFY(result.matTapers.extent(0) > 0);
    MNE_VERIFY(result.matTapers.extent(1) == static_cast<std::size_t>(N));
    MNE_VERIFY(result.vecEigenvalues.size() == result.matTapers.extent(0));
}

//=============================================================================================================

void TestDspMultitaper::testDpssTaperCount()
{
    int N = 512;
    double halfBandwidth = 4.0;
    int nTapers = 3;
    DPSS result = DPSS::compute(N, halfBandwidth, nTapers);

    MNE_COMPARE(static_cast<int>(result.matTapers.extent(0)), nTapers);
    MNE_COMPARE(static_cast<int>(result.matTapers.extent(1)), N);
    MNE_COMPARE(static_cast<int>(result.vecEigenvalues.size()), nTapers);
}

//=============================================================================================================

void TestDspMultitaper::testDpssOrthogonality()
{
    int N = 256;
    DPSS result = DPSS::compute(N, 4.0, 3);

    // DPSS tapers should be orthonormal
    for (std::size_t i = 0; i < result.matTapers.extent(0); ++i) {
        for (std::size_t j = 0; j < result.matTapers.extent(0); ++j) {
            double dotProduct = 0.0;
            for (int k = 0; k < N; ++k) {
                dotProduct += result.matTapers[i, k] * result.matTapers[j, k];
            }
            if (i == j) {
                MNE_VERIFY(std::abs(dotProduct - 1.0) < 1e-6);
            } else {
                MNE_VERIFY(std::abs(dotProduct) < 1e-6);
            }
        }
    }
}

//=============================================================================================================

void TestDspMultitaper::testDpssEigenvaluesNearOne()
{
    int N = 512;
    DPSS result = DPSS::compute(N, 4.0, 3);

    // Concentration ratios from scipy.signal.windows.dpss(512, 4.0, 3, return_ratios=True)
    const double expected[] = {0.9999999997060645, 0.9999999723665234, 0.999998791537088};
    MNE_COMPARE(result.vecEigenvalues.size(), 3);
    for (std::size_t i = 0; i < result.vecEigenvalues.size(); ++i) {
        MNE_VERIFY2(std::fabs(result.vecEigenvalues[i] - expected[i]) < 1e-10, std::format("{:.17g}", result.vecEigenvalues[i]));
    }
}

//=============================================================================================================

void TestDspMultitaper::testDpssPeriodicMatchesScipy()
{
    // Reference values produced by scipy.signal.windows.dpss(64, 2.5, 4, sym=False, return_ratios=True), as
    // mne.time_frequency.dpss_windows uses them: ratios, then |w[0, 0]|, |w[0, 31]|, |w[1, 10]|, |w[3, 63]|
    const double ratios[] = {0.999997274616, 0.999846440863, 0.996265292814, 0.952416752379};
    const double values[] = {0.00121212706954, 0.216767222399, 0.101811363563, 0.119848232192};

    const DPSS r = DPSS::compute(64, 2.5, 4, false);
    MNE_COMPARE(r.matTapers.extent(1), 64);
    for (int k = 0; k < 4; ++k)
        MNE_VERIFY2(std::abs(r.vecEigenvalues[k] - ratios[k]) < 1e-10, std::format("{:.15g}", r.vecEigenvalues[k]));
    const double got[] = {r.matTapers[0, 0], r.matTapers[0, 31], r.matTapers[1, 10], r.matTapers[3, 63]};
    for (int i = 0; i < 4; ++i)
        MNE_VERIFY2(std::abs(std::abs(got[i]) - values[i]) < 1e-10, std::format("{:.15g}", got[i]));
}

//=============================================================================================================

void TestDspMultitaper::testTfrArrayMatchesMnePython()
{
    // tfr_multitaper computes the same per-epoch power on an Epochs object.
    // Reference values produced by mne.time_frequency.tfr_array_multitaper (mne 1.11), samples 0, 60, 250, 499:
    //   t = np.arange(500) / 250.0
    //   x = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 23 * t + 0.3) + 0.2 * t
    //   X = np.vstack([x, 0.5 * x[::-1]])[None]
    //   p = tfr_array_multitaper(X, 250.0, [10.0, 23.0], n_cycles=7.0, output="power")[0]
    //   p2 = tfr_array_multitaper(X, 250.0, [12.0], n_cycles=4.0, time_bandwidth=2.0, output="power")[0]  (one taper)
    const double expected[][4] = {{25.99696018, 44.57379396, 55.89384535, 25.30231975},
                                  {2.526671131, 5.75941098, 5.659913868, 2.363407711},
                                  {6.299555182, 11.08129722, 13.96705792, 6.528146109},
                                  {0.5866075026, 1.42166134, 1.417204589, 0.6387035949}};
    const double oneTaper[] = {4.812554785, 11.73626228, 11.93555391, 5.32965808};
    const int samples[] = {0, 60, 250, 499};

    const double sfreq = 250.0;
    MatrixXd data(2, 500);
    for (int n = 0; n < 500; ++n) {
        const double t = n / sfreq;
        data(0, n) = std::sin(2.0 * std::numbers::pi * 10.0 * t) + 0.5 * std::sin(2.0 * std::numbers::pi * 23.0 * t + 0.3) + 0.2 * t;
    }
    data.row(1) = 0.5 * data.row(0).reverse();

    RowVectorXd freqs(2);
    freqs << 10.0, 23.0;
    const AverageTFR r = AverageTFR::multitaper(data, sfreq, freqs);
    RowVectorXd freq12(1);
    freq12 << 12.0;
    const AverageTFR r1 = AverageTFR::multitaper(data, sfreq, freq12, 4.0, 2.0);

    for (int s = 0; s < 4; ++s) {
        for (int row = 0; row < 4; ++row) {
            const double got = r.tfrData[row / 2](row % 2, samples[s]);
            MNE_VERIFY2(std::abs(got - expected[row][s]) <= 1e-6 * expected[row][s],
                        std::format("ch {} freq {} sample {}: {:.10g} vs mne {:.10g}", row / 2, row % 2, samples[s], got, expected[row][s]));
        }
        const double got = r1.tfrData[0](0, samples[s]);
        MNE_VERIFY2(std::abs(got - oneTaper[s]) <= 1e-6 * oneTaper[s],
                    std::format("one taper sample {}: {:.10g} vs mne {:.10g}", samples[s], got, oneTaper[s]));
    }
}

//=============================================================================================================

void TestDspMultitaper::testPsdMatchesMnePython()
{
    // Reference values produced by mne.time_frequency.psd_array_multitaper(X, 250.0, normalization="full") (mne 1.11):
    //   t = np.arange(256) / 250.0
    //   x0 = np.sin(2 * np.pi * 10 * t) + 0.3 * np.cos(2 * np.pi * 23 * t) + 0.5
    //   x1 = 0.5 * np.sin(2 * np.pi * 10 * t + 0.7) + 0.1 * t
    // Rows: frequency bin, then x0, x1
    const int bins[] = {0, 1, 10, 24, 128};
    const double expected[][2] = {{3.977295001e-05, 0.0001130743836},
                                  {8.109891216e-05, 0.0002244708389},
                                  {0.07014372543, 0.01770142371},
                                  {0.006175187056, 6.249414777e-06},
                                  {2.321390722e-07, 9.35205691e-08}};

    const double sfreq = 250.0;
    MatrixXd data(2, 256);
    for (int n = 0; n < data.cols(); ++n) {
        const double t = n / sfreq;
        data(0, n) = std::sin(2.0 * std::numbers::pi * 10.0 * t) + 0.3 * std::cos(2.0 * std::numbers::pi * 23.0 * t) + 0.5;
        data(1, n) = 0.5 * std::sin(2.0 * std::numbers::pi * 10.0 * t + 0.7) + 0.1 * t;
    }

    const Spectrum r = Spectrum::multitaper(data, sfreq);
    MNE_COMPARE(r.matPsd.cols(), 129);
    for (int i = 0; i < 5; ++i)
        for (int ch = 0; ch < 2; ++ch)
            MNE_VERIFY2(std::abs(r.matPsd(ch, bins[i]) - expected[i][ch]) <= 1e-6 * expected[i][ch],
                        std::format("bin {} ch {}: {:.10g} vs mne {:.10g}", bins[i], ch, r.matPsd(ch, bins[i]), expected[i][ch]));
}

//=============================================================================================================

void TestDspMultitaper::testPsdSinusoidal()
{
    double sfreq = 1000.0;
    // Keep N modest; DPSS solve is O(N^3) under coverage. 1024 samples
    // gives ~1 Hz frequency resolution which is fine for the 10 Hz peak.
    int nSamples = 1024;
    // Generate 10 Hz sinusoid
    MatrixXd data = generateSinusoidal(1, nSamples, sfreq, {10.0});

    Spectrum result = Spectrum::multitaper(data, sfreq, 4.0);

    MNE_VERIFY(result.matPsd.rows() == 1);
    MNE_VERIFY(result.matPsd.cols() > 0);
    MNE_VERIFY(result.vecFreqs.size() == result.matPsd.cols());

    // Find the peak frequency — should be near 10 Hz
    int peakIdx;
    result.matPsd.row(0).maxCoeff(&peakIdx);
    double peakFreq = result.vecFreqs(peakIdx);
    MNE_VERIFY(std::abs(peakFreq - 10.0) < 2.0); // Within 2 Hz
}

//=============================================================================================================

void TestDspMultitaper::testPsdOutputDimensions()
{
    double sfreq = 500.0;
    int nSamples = 256;
    int nChannels = 3;
    MatrixXd data = MatrixXd::Random(nChannels, nSamples);

    Spectrum result = Spectrum::multitaper(data, sfreq);

    MNE_COMPARE(static_cast<int>(result.matPsd.rows()), nChannels);
    MNE_VERIFY(result.matPsd.cols() > 0);
    MNE_COMPARE(result.vecFreqs.size(), result.matPsd.cols());

    // All PSD values should be non-negative
    MNE_VERIFY((result.matPsd.array() >= 0).all());
}

//=============================================================================================================

void TestDspMultitaper::testPsdFrequencyRange()
{
    double sfreq = 1000.0;
    int nSamples = 512;
    MatrixXd data = MatrixXd::Random(1, nSamples);

    Spectrum result = Spectrum::multitaper(data, sfreq);

    // Frequencies should go from 0 to Nyquist
    MNE_VERIFY(result.vecFreqs(0) >= 0.0);
    MNE_VERIFY(result.vecFreqs(result.vecFreqs.size() - 1) <= sfreq / 2.0 + 1.0);
}

//=============================================================================================================

void TestDspMultitaper::testPsdMultiChannel()
{
    double sfreq = 500.0;
    int nSamples = 256;
    // Channel 0: 20 Hz, Channel 1: 50 Hz
    MatrixXd data(2, nSamples);
    for (int s = 0; s < nSamples; ++s) {
        double t = s / sfreq;
        data(0, s) = std::sin(2.0 * std::numbers::pi * 20.0 * t);
        data(1, s) = std::sin(2.0 * std::numbers::pi * 50.0 * t);
    }

    Spectrum result = Spectrum::multitaper(data, sfreq);

    // Find peak for each channel
    int peak0, peak1;
    result.matPsd.row(0).maxCoeff(&peak0);
    result.matPsd.row(1).maxCoeff(&peak1);

    MNE_VERIFY(std::abs(result.vecFreqs(peak0) - 20.0) < 3.0);
    MNE_VERIFY(std::abs(result.vecFreqs(peak1) - 50.0) < 3.0);
}

//=============================================================================================================

void TestDspMultitaper::testTfrSinusoidal()
{
    double sfreq = 500.0;
    int nSamples = 1024;
    MatrixXd data = generateSinusoidal(1, nSamples, sfreq, {15.0});

    AverageTFR result = AverageTFR::multitaperSlidingWindow(data, sfreq, 128, -1, 4.0);

    MNE_VERIFY(result.tfrData.size() > 0);
    MNE_VERIFY(result.vecFreqs.size() > 0);
    MNE_VERIFY(result.vecTimes.size() > 0);
}

//=============================================================================================================

void TestDspMultitaper::testTfrOutputDimensions()
{
    double sfreq = 500.0;
    int nSamples = 1024;
    int nChannels = 2;
    MatrixXd data = MatrixXd::Random(nChannels, nSamples);

    AverageTFR result = AverageTFR::multitaperSlidingWindow(data, sfreq, 128);

    // Should have one TFR matrix per channel
    MNE_COMPARE(result.tfrData.size(), nChannels);

    // Each TFR matrix: rows = nFreqs, cols = nTimes
    for (int ch = 0; ch < nChannels; ++ch) {
        MNE_COMPARE(static_cast<int>(result.tfrData[ch].rows()), static_cast<int>(result.vecFreqs.size()));
        MNE_COMPARE(static_cast<int>(result.tfrData[ch].cols()), static_cast<int>(result.vecTimes.size()));
    }
}

//=============================================================================================================

void TestDspMultitaper::cleanupTestCase()
{
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestDspMultitaper, MNE_TEST(testDpssInvalidAndLowBias), MNE_TEST(testDpssBasic), MNE_TEST(testDpssTaperCount), MNE_TEST(testDpssOrthogonality), MNE_TEST(testDpssEigenvaluesNearOne), MNE_TEST(testDpssPeriodicMatchesScipy), MNE_TEST(testPsdMatchesMnePython), MNE_TEST(testPsdSinusoidal), MNE_TEST(testPsdOutputDimensions), MNE_TEST(testPsdFrequencyRange), MNE_TEST(testPsdMultiChannel), MNE_TEST(testTfrSinusoidal), MNE_TEST(testTfrOutputDimensions), MNE_TEST(testTfrArrayMatchesMnePython))
