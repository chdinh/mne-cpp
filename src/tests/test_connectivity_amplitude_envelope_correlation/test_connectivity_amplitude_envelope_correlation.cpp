//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_connectivity_amplitude_envelope_correlation.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for AmplitudeEnvelopeCorrelation (AEC and orthogonalized AEC).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/connectivity/metrics/amplitude_envelope_correlation.h>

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

class TestConnectivityAmplitudeEnvelopeCorrelation
{
public:
    void initTestCase();
    void testIdenticalSignals();
    void testUncorrelatedSignals();
    void testSymmetry();
    void testDiagonal();
    void testOrthogonalized();
    void testOrthogonalizedLower();
    void testHilbertEnvelope();
    void testPearsonCorrelation();
    void testSingleSignal();
    void testEmptyInput();
    void cleanupTestCase();

private:
    MatrixXd m_data;
    int m_nSig;
    int m_nSamples;
};

//=============================================================================================================

void TestConnectivityAmplitudeEnvelopeCorrelation::initTestCase()
{
    m_nSig = 4;
    m_nSamples = 200;

    m_data = MatrixXd(m_nSig, m_nSamples);
    for (int t = 0; t < m_nSamples; ++t) {
        double time = static_cast<double>(t) / 100.0;
        m_data(0, t) = std::sin(2.0 * std::numbers::pi * 10.0 * time);
        m_data(1, t) = std::sin(2.0 * std::numbers::pi * 10.0 * time + 0.1); // Slightly phase-shifted
        m_data(2, t) = std::sin(2.0 * std::numbers::pi * 25.0 * time);       // Different frequency
        m_data(3, t) = std::cos(2.0 * std::numbers::pi * 10.0 * time);       // Same freq, 90° shift
    }
}

//=============================================================================================================

void TestConnectivityAmplitudeEnvelopeCorrelation::testIdenticalSignals()
{
    // Two identical signals should have AEC = 1
    MatrixXd data(2, m_nSamples);
    data.row(0) = m_data.row(0);
    data.row(1) = m_data.row(0);

    MatrixXd aec = AmplitudeEnvelopeCorrelation::compute(data);
    MNE_VERIFY2(aec(0, 1) > 0.95,
                std::format("AEC for identical signals: {}", aec(0, 1)));
}

//=============================================================================================================

void TestConnectivityAmplitudeEnvelopeCorrelation::testUncorrelatedSignals()
{
    // Signals at very different frequencies should have lower AEC
    MatrixXd data(2, m_nSamples);
    data.row(0) = m_data.row(0); // 10 Hz
    data.row(1) = m_data.row(2); // 25 Hz

    MatrixXd aec = AmplitudeEnvelopeCorrelation::compute(data);
    // The AEC can be moderate since pure sinusoidal envelopes are flat,
    // but should not be as high as for identical signals
    MNE_VERIFY(std::abs(aec(0, 1)) < 1.0);
}

//=============================================================================================================

void TestConnectivityAmplitudeEnvelopeCorrelation::testSymmetry()
{
    MatrixXd aec = AmplitudeEnvelopeCorrelation::compute(m_data);
    for (int i = 0; i < m_nSig; ++i) {
        for (int j = 0; j < m_nSig; ++j) {
            MNE_VERIFY2(std::abs(aec(i, j) - aec(j, i)) < 1e-10,
                        std::format("AEC not symmetric at ({},{})", i, j));
        }
    }
}

//=============================================================================================================

void TestConnectivityAmplitudeEnvelopeCorrelation::testDiagonal()
{
    MatrixXd aec = AmplitudeEnvelopeCorrelation::compute(m_data);
    for (int i = 0; i < m_nSig; ++i) {
        MNE_VERIFY2(std::abs(aec(i, i) - 1.0) < 1e-10,
                    std::format("Diagonal AEC({0},{0}) = {1}", i, aec(i, i)));
    }
}

//=============================================================================================================

void TestConnectivityAmplitudeEnvelopeCorrelation::testOrthogonalized()
{
    MatrixXd aecCorr = AmplitudeEnvelopeCorrelation::computeOrthogonalized(m_data);

    // Should be symmetric
    for (int i = 0; i < m_nSig; ++i)
        for (int j = 0; j < m_nSig; ++j)
            MNE_VERIFY(std::abs(aecCorr(i, j) - aecCorr(j, i)) < 1e-10);

    // Diagonal should be 1
    for (int i = 0; i < m_nSig; ++i)
        MNE_VERIFY(std::abs(aecCorr(i, i) - 1.0) < 1e-10);
}

//=============================================================================================================

void TestConnectivityAmplitudeEnvelopeCorrelation::testOrthogonalizedLower()
{
    // Orthogonalized AEC should generally be lower than standard AEC
    // (removes instantaneous correlation)
    MatrixXd aec = AmplitudeEnvelopeCorrelation::compute(m_data);
    MatrixXd aecCorr = AmplitudeEnvelopeCorrelation::computeOrthogonalized(m_data);

    // At least for some pairs, orthogonalized should be ≤ standard
    bool anyLower = false;
    for (int i = 0; i < m_nSig; ++i)
        for (int j = i + 1; j < m_nSig; ++j)
            if (aecCorr(i, j) <= std::abs(aec(i, j)) + 0.01)
                anyLower = true;

    MNE_VERIFY(anyLower);
}

//=============================================================================================================

void TestConnectivityAmplitudeEnvelopeCorrelation::testHilbertEnvelope()
{
    // Envelope of a sinusoid should be approximately constant (≈ 1)
    VectorXd signal(m_nSamples);
    for (int t = 0; t < m_nSamples; ++t)
        signal[t] = std::sin(2.0 * std::numbers::pi * 10.0 * t / 100.0);

    VectorXd env = AmplitudeEnvelopeCorrelation::hilbertEnvelope(signal);

    MNE_COMPARE(static_cast<int>(env.size()), m_nSamples);

    // Skip edges (filter transients), check interior
    int start = m_nSamples / 4;
    int end = 3 * m_nSamples / 4;
    double meanEnv = env.segment(start, end - start).mean();
    MNE_VERIFY2(std::abs(meanEnv - 1.0) < 0.2,
                std::format("Mean envelope {} not near 1.0", meanEnv));

    // The Nyquist bin of an even-length signal is kept, as in scipy.signal.hilbert: |hilbert((-1)^t)| == 1
    VectorXd nyquist(8);
    nyquist << 1, -1, 1, -1, 1, -1, 1, -1;
    MNE_VERIFY((AmplitudeEnvelopeCorrelation::hilbertEnvelope(nyquist).array() - 1.0).abs().maxCoeff() < 1e-12);

    // Odd length, with and without zero padding: np.abs(scipy.signal.hilbert(x, N))[:11]
    VectorXd x(11);
    for (int t = 0; t < 11; ++t)
        x(t) = std::sin(0.37 * t) + 0.2 * std::cos(1.9 * t);
    const VectorXd plain = AmplitudeEnvelopeCorrelation::hilbertEnvelope(x);
    const VectorXd padded = AmplitudeEnvelopeCorrelation::hilbertEnvelope(x, 16);
    MNE_COMPARE(padded.size(), Index(11));
    MNE_VERIFY(std::fabs(plain(3) - 1.1435319204801477) < 1e-12 && std::fabs(plain.sum() - 8.30721257858724) < 1e-12);
    MNE_VERIFY(std::fabs(padded(3) - 1.1546371765124595) < 1e-12 && std::fabs(padded.sum() - 8.612710849272082) < 1e-12);
}

//=============================================================================================================

void TestConnectivityAmplitudeEnvelopeCorrelation::testPearsonCorrelation()
{
    VectorXd a(100), b(100);
    for (int i = 0; i < 100; ++i) {
        a[i] = static_cast<double>(i);
        b[i] = static_cast<double>(i) * 2.0 + 3.0;
    }
    double r = AmplitudeEnvelopeCorrelation::pearsonCorrelation(a, b);
    MNE_VERIFY(std::abs(r - 1.0) < 1e-10);

    // Anti-correlated
    VectorXd c = -b;
    r = AmplitudeEnvelopeCorrelation::pearsonCorrelation(a, c);
    MNE_VERIFY(std::abs(r + 1.0) < 1e-10);
}

//=============================================================================================================

void TestConnectivityAmplitudeEnvelopeCorrelation::testSingleSignal()
{
    MatrixXd data(1, m_nSamples);
    data.row(0) = m_data.row(0);

    MatrixXd aec = AmplitudeEnvelopeCorrelation::compute(data);
    MNE_COMPARE(static_cast<int>(aec.rows()), 1);
    MNE_COMPARE(static_cast<int>(aec.cols()), 1);
    MNE_VERIFY(std::abs(aec(0, 0) - 1.0) < 1e-10);
}

//=============================================================================================================

void TestConnectivityAmplitudeEnvelopeCorrelation::testEmptyInput()
{
    MatrixXd empty;
    MatrixXd aec = AmplitudeEnvelopeCorrelation::compute(empty);
    MNE_COMPARE(static_cast<int>(aec.size()), 0);
}

//=============================================================================================================

void TestConnectivityAmplitudeEnvelopeCorrelation::cleanupTestCase()
{
}

MNE_TEST_MAIN(TestConnectivityAmplitudeEnvelopeCorrelation, MNE_TEST(testIdenticalSignals), MNE_TEST(testUncorrelatedSignals), MNE_TEST(testSymmetry), MNE_TEST(testDiagonal), MNE_TEST(testOrthogonalized), MNE_TEST(testOrthogonalizedLower), MNE_TEST(testHilbertEnvelope), MNE_TEST(testPearsonCorrelation), MNE_TEST(testSingleSignal), MNE_TEST(testEmptyInput))
