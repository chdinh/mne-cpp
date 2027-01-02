//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_spectrum.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.1.0
 * @date     March, 2026
 * @brief    Unit tests for Spectrum.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/dsp/tfr/spectrum.h>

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
// TEST CLASS
//=============================================================================================================

class TestSpectrum
{
public:
    // Output shape
    void testOutputDimensions();
    void testFreqAxisLength();
    void testFreqAxisValues();

    // Spectral content
    void testDCSine();
    void testPureSineFrequency();
    void testNoiselessSinePeak();
    void testTwoSinePeaks();

    // Normalisation
    void testParsevalsRelation();

    // Window types compile and run
    void testWindowTypes();

    // Multi-channel
    void testMultiChannel();
    void testChannelPicks();

    // MNE-Python
    void testMatchesMnePython_data();
    void testMatchesMnePython();
};

//=============================================================================================================

static RowVectorXd makeSine(double dFreq, double dSFreq, int nSamples)
{
    RowVectorXd v(nSamples);
    for (int n = 0; n < nSamples; ++n)
        v[n] = std::sin(2.0 * std::numbers::pi * dFreq * n / dSFreq);
    return v;
}

//=============================================================================================================

void TestSpectrum::testOutputDimensions()
{
    const int nfft = 128;
    MatrixXd mat(2, 1000);
    mat.row(0) = RowVectorXd::Random(1000);
    mat.row(1) = RowVectorXd::Random(1000);
    auto r = Spectrum::welch(mat, 500.0, nfft);
    MNE_COMPARE(r.matPsd.rows(), 2);
    MNE_COMPARE(r.matPsd.cols(), nfft / 2 + 1);
}

//=============================================================================================================

void TestSpectrum::testFreqAxisLength()
{
    const int nfft = 256;
    RowVectorXd freqs = Spectrum::freqAxis(nfft, 1000.0);
    MNE_COMPARE(freqs.cols(), nfft / 2 + 1);
}

//=============================================================================================================

void TestSpectrum::testFreqAxisValues()
{
    const int nfft = 256;
    const double sfreq = 512.0;
    RowVectorXd freqs = Spectrum::freqAxis(nfft, sfreq);
    MNE_VERIFY(std::abs(freqs[0]) < 1e-10);                      // DC = 0 Hz
    MNE_VERIFY(std::abs(freqs[nfft / 2] - sfreq / 2.0) < 1e-10); // Nyquist
    MNE_VERIFY(std::abs(freqs[1] - sfreq / nfft) < 1e-10);       // bin width
}

//=============================================================================================================

void TestSpectrum::testDCSine()
{
    // A constant offset → all power in DC bin (k=0) when the DC is kept
    const int nSamples = 4096;
    RowVectorXd sig = RowVectorXd::Constant(nSamples, 1.0);
    RowVectorXd psd = Spectrum::welchVector(sig, 500.0, 256, 0.5, Spectrum::Hann, false);

    // DC bin must be the maximum
    int peakBin = 0;
    psd.maxCoeff(&peakBin);
    MNE_COMPARE(peakBin, 0);
}

//=============================================================================================================

void TestSpectrum::testPureSineFrequency()
{
    // A pure 50 Hz sine at 500 Hz sampling should peak near bin index 50·256/500 = ~25
    const double dSFreq = 500.0;
    const int nfft = 256;
    const double dFreq = 50.0;

    RowVectorXd sig = makeSine(dFreq, dSFreq, 8192);
    RowVectorXd psd = Spectrum::welchVector(sig, dSFreq, nfft, 0.5);

    int peakBin = 0;
    psd.maxCoeff(&peakBin);
    RowVectorXd freqs = Spectrum::freqAxis(nfft, dSFreq);

    // Allow ± 1 bin tolerance
    MNE_VERIFY(std::abs(freqs[peakBin] - dFreq) <= dSFreq / nfft + 1e-6);
}

//=============================================================================================================

void TestSpectrum::testNoiselessSinePeak()
{
    // Non-peak bins should be much smaller than the peak
    const double dSFreq = 1000.0;
    const int nfft = 512;
    RowVectorXd sig = makeSine(100.0, dSFreq, 16384);
    RowVectorXd psd = Spectrum::welchVector(sig, dSFreq, nfft, 0.5);

    double peak = psd.maxCoeff();
    double mean = (psd.sum() - peak) / static_cast<double>(psd.cols() - 1);
    MNE_VERIFY(peak / mean > 100.0); // peak at least 100× average sidelobe
}

//=============================================================================================================

void TestSpectrum::testTwoSinePeaks()
{
    const double dSFreq = 1000.0;
    const int nfft = 512;
    const int nSamp = 32768;

    RowVectorXd sig(nSamp);
    for (int n = 0; n < nSamp; ++n)
        sig[n] = std::sin(2.0 * std::numbers::pi * 50.0 * n / dSFreq) + std::sin(2.0 * std::numbers::pi * 200.0 * n / dSFreq);

    RowVectorXd psd = Spectrum::welchVector(sig, dSFreq, nfft, 0.5);
    RowVectorXd freqs = Spectrum::freqAxis(nfft, dSFreq);

    // Find two largest peaks
    int peak1, peak2;
    psd.maxCoeff(&peak1);
    RowVectorXd psd2 = psd;
    psd2[peak1] = 0.0;
    psd2.maxCoeff(&peak2);

    MNE_VERIFY(std::abs(freqs[peak1] - 50.0) <= dSFreq / nfft + 1.0 ||
               std::abs(freqs[peak2] - 50.0) <= dSFreq / nfft + 1.0);
    MNE_VERIFY(std::abs(freqs[peak1] - 200.0) <= dSFreq / nfft + 1.0 ||
               std::abs(freqs[peak2] - 200.0) <= dSFreq / nfft + 1.0);
}

//=============================================================================================================

void TestSpectrum::testParsevalsRelation()
{
    // For a Hann-windowed Welch PSD:
    // integral of one-sided PSD ≈ mean square of the signal (within ~10 %)
    const double dSFreq = 500.0;
    const int nfft = 256;
    RowVectorXd sig = makeSine(75.0, dSFreq, 16384);

    RowVectorXd psd = Spectrum::welchVector(sig, dSFreq, nfft, 0.5);
    RowVectorXd freqs = Spectrum::freqAxis(nfft, dSFreq);
    const double df = freqs[1];

    double integral = psd.sum() * df;
    double meanPow = sig.squaredNorm() / static_cast<double>(sig.cols());

    // Pure sine: meanPow = 0.5; integral should be within ±10 %
    MNE_VERIFY(std::abs(integral - meanPow) / meanPow < 0.10);
}

//=============================================================================================================

void TestSpectrum::testWindowTypes()
{
    RowVectorXd sig = makeSine(60.0, 500.0, 4096);
    // All window types should run without throwing and return finite values
    for (int w = 0; w <= 3; ++w) {
        RowVectorXd psd = Spectrum::welchVector(sig, 500.0, 256, 0.5,
                                                static_cast<Spectrum::WindowType>(w));
        MNE_VERIFY(psd.allFinite());
        MNE_VERIFY((psd.array() >= 0.0).all());
    }
}

//=============================================================================================================

void TestSpectrum::testMultiChannel()
{
    const int nCh = 5;
    const int nSamp = 4096;
    const int nfft = 256;
    MatrixXd mat = MatrixXd::Random(nCh, nSamp);
    auto r = Spectrum::welch(mat, 500.0, nfft);
    MNE_COMPARE(r.matPsd.rows(), nCh);
    MNE_COMPARE(r.matPsd.cols(), nfft / 2 + 1);
    MNE_COMPARE(r.vecFreqs.cols(), nfft / 2 + 1);
}

//=============================================================================================================

void TestSpectrum::testChannelPicks()
{
    const int nCh = 10;
    const int nSamp = 4096;
    const int nfft = 256;
    MatrixXd mat = MatrixXd::Random(nCh, nSamp);

    std::vector<int> picks(3);
    picks = {0, 4, 9};
    auto r = Spectrum::welch(mat, 500.0, nfft, 0.5, Spectrum::Hann, picks);
    MNE_COMPARE(r.matPsd.rows(), 3);
}

//=============================================================================================================

void TestSpectrum::testMatchesMnePython_data()
{
    // Reference values produced by mne.time_frequency.psd_array_welch(x, 250.0, n_fft, n_overlap, window,
    // remove_dc) (mne 1.11) at bins 0, 1, 10, 24 and the last one, channels x0 then x1:
    //   t = np.arange(1000) / 250.0
    //   x0 = np.sin(2 pi 10 t) + 0.3 np.cos(2 pi 23 t) + 0.5 + 0.2 t, x1 = 0.5 np.sin(2 pi 40 t + 0.7) - 0.1 t
    mne::test::add_column<int>("nfft");
    mne::test::add_column<double>("overlap");
    mne::test::add_column<int>("window");
    mne::test::add_column<bool>("removeDc");
    mne::test::add_column<std::vector<double>>("expected");
    mne::test::new_row("hann, 256, overlap 128") << 256 << 0.5 << int(Spectrum::Hann) << true
                                                 << std::vector<double>{0.00018283535121, 3.61734797521e-08, 0.000900780662577, 0.000204004574454,
                                                                        0.316790270176, 3.70288157762e-10, 0.0236334812474, 7.59634972257e-12,
                                                                        2.62350962604e-15, 4.99857893909e-17};
    mne::test::new_row("hamming, odd 255, no overlap") << 255 << 0.0 << int(Spectrum::Hamming) << true
                                                       << std::vector<double>{6.61039503348e-05, 1.54419093012e-06, 0.00103816438256, 0.000245680289208,
                                                                              0.350874383167, 1.72374808472e-07, 0.0209306129309, 2.61512677902e-07,
                                                                              1.05076548145e-07, 3.43270088045e-08};
    mne::test::new_row("hann, DC kept") << 256 << 0.5 << int(Spectrum::Hann) << false
                                        << std::vector<double>{0.523893900234, 0.0271418054475, 0.262773709564, 0.0137748918611,
                                                               0.316790270176, 3.70288157762e-10, 0.0236334812474, 7.59634972261e-12,
                                                               2.62350962604e-15, 4.99857893954e-17};
}

//=============================================================================================================

void TestSpectrum::testMatchesMnePython()
{
    MNE_FETCH(int, nfft);
    MNE_FETCH(double, overlap);
    MNE_FETCH(int, window);
    MNE_FETCH(bool, removeDc);
    MNE_FETCH(std::vector<double>, expected);

    MatrixXd x(2, 1000);
    for (int i = 0; i < 1000; ++i) {
        const double t = i / 250.0;
        x(0, i) = std::sin(2.0 * std::numbers::pi * 10.0 * t) + 0.3 * std::cos(2.0 * std::numbers::pi * 23.0 * t) + 0.5 + 0.2 * t;
        x(1, i) = 0.5 * std::sin(2.0 * std::numbers::pi * 40.0 * t + 0.7) - 0.1 * t;
    }
    const Spectrum r = Spectrum::welch(x, 250.0, nfft, overlap, static_cast<Spectrum::WindowType>(window),
                                       std::vector<int>(), removeDc);
    MNE_COMPARE(r.matPsd.cols(), Eigen::Index(nfft / 2 + 1));
    const int bins[] = {0, 1, 10, 24, nfft / 2};
    for (int k = 0; k < 5; ++k) {
        for (int ch = 0; ch < 2; ++ch) {
            const double got = r.matPsd(ch, bins[k]);
            const double want = expected[2 * k + ch];
            MNE_VERIFY2(std::abs(got - want) <= 1e-8 * r.matPsd.row(ch).maxCoeff() + 1e-9 * std::abs(want),
                        std::format("bin {} ch {}: {:.12g} vs mne {:.12g}", bins[k], ch, got, want));
        }
    }
}

//=============================================================================================================

MNE_TEST_MAIN(TestSpectrum, MNE_TEST(testOutputDimensions), MNE_TEST(testFreqAxisLength), MNE_TEST(testFreqAxisValues), MNE_TEST(testDCSine), MNE_TEST(testPureSineFrequency), MNE_TEST(testNoiselessSinePeak), MNE_TEST(testTwoSinePeaks), MNE_TEST(testParsevalsRelation), MNE_TEST(testWindowTypes), MNE_TEST(testMultiChannel), MNE_TEST(testChannelPicks), MNE_TEST_DATA(testMatchesMnePython))
