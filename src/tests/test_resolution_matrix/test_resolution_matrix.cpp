//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_resolution_matrix.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for ResolutionMatrix (PSF/CTF analysis).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/inv/resolution_matrix.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/SVD>
#include <Eigen/LU>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================

class TestResolutionMatrix
{
public:
    void initTestCase();
    void testComputeDimensions();
    void testIdentityInverse();
    void testPsfDimensions();
    void testCtfDimensions();
    void testPsfPeakAtSource();
    void testCtfPeakAtSource();
    void testPsfsBatch();
    void testCtfsBatch();
    void testSpatialSpread();
    void testPeakLocalisationError();
    void testMetricsMatchMnePython();
    void testDimensionMismatch();
    void testOutOfRange();
    void cleanupTestCase();

private:
    MatrixXd m_kernel;    // n_sources × n_channels
    MatrixXd m_leadField; // n_channels × n_sources
    MatrixXd m_resolution;
    int m_nSrc;
    int m_nCh;
};

//=============================================================================================================

void TestResolutionMatrix::initTestCase()
{
    m_nSrc = 20;
    m_nCh = 10;

    // Create a simple lead field and pseudo-inverse as kernel
    m_leadField = MatrixXd::Random(m_nCh, m_nSrc);

    // Kernel = pseudoinverse of lead field: (nSrc × nCh)
    m_kernel = m_leadField.bdcSvd<ComputeThinU | ComputeThinV>().solve(
        MatrixXd::Identity(m_nCh, m_nCh));

    m_resolution = ResolutionMatrix::compute(m_kernel, m_leadField);
}

//=============================================================================================================

void TestResolutionMatrix::testComputeDimensions()
{
    MNE_COMPARE(static_cast<int>(m_resolution.rows()), m_nSrc);
    MNE_COMPARE(static_cast<int>(m_resolution.cols()), m_nSrc);
}

//=============================================================================================================

void TestResolutionMatrix::testIdentityInverse()
{
    // When the kernel is the exact inverse and nCh == nSrc,
    // the resolution matrix should be identity
    int n = 5;
    MatrixXd L = MatrixXd::Random(n, n);
    MatrixXd K = L.inverse();
    MatrixXd R = ResolutionMatrix::compute(K, L);

    double diff = (R - MatrixXd::Identity(n, n)).norm();
    MNE_VERIFY2(diff < 1e-8, std::format("Exact inverse R != I, diff = {}", diff));
}

//=============================================================================================================

void TestResolutionMatrix::testPsfDimensions()
{
    VectorXd psf = ResolutionMatrix::getPsf(m_resolution, 0);
    MNE_COMPARE(static_cast<int>(psf.size()), m_nSrc);
}

//=============================================================================================================

void TestResolutionMatrix::testCtfDimensions()
{
    VectorXd ctf = ResolutionMatrix::getCtf(m_resolution, 0);
    MNE_COMPARE(static_cast<int>(ctf.size()), m_nSrc);
}

//=============================================================================================================

void TestResolutionMatrix::testPsfPeakAtSource()
{
    // For a reasonable inverse, the PSF should have its peak at or near the source
    // Use the identity case for a definitive test
    int n = 5;
    MatrixXd L = MatrixXd::Random(n, n);
    MatrixXd K = L.inverse();
    MatrixXd R = ResolutionMatrix::compute(K, L);

    for (int s = 0; s < n; ++s) {
        VectorXd psf = ResolutionMatrix::getPsf(R, s);
        Index peakIdx = 0;
        psf.cwiseAbs().maxCoeff(&peakIdx);
        MNE_COMPARE(static_cast<int>(peakIdx), s);
    }
}

//=============================================================================================================

void TestResolutionMatrix::testCtfPeakAtSource()
{
    int n = 5;
    MatrixXd L = MatrixXd::Random(n, n);
    MatrixXd K = L.inverse();
    MatrixXd R = ResolutionMatrix::compute(K, L);

    for (int s = 0; s < n; ++s) {
        VectorXd ctf = ResolutionMatrix::getCtf(R, s);
        Index peakIdx = 0;
        ctf.cwiseAbs().maxCoeff(&peakIdx);
        MNE_COMPARE(static_cast<int>(peakIdx), s);
    }
}

//=============================================================================================================

void TestResolutionMatrix::testPsfsBatch()
{
    VectorXi idx(3);
    idx << 0, 5, 10;

    MatrixXd psfs = ResolutionMatrix::getPsfs(m_resolution, idx);
    MNE_COMPARE(static_cast<int>(psfs.rows()), m_nSrc);
    MNE_COMPARE(static_cast<int>(psfs.cols()), 3);

    // Each column should match individual getPsf
    for (int i = 0; i < 3; ++i) {
        VectorXd expected = ResolutionMatrix::getPsf(m_resolution, idx[i]);
        double diff = (psfs.col(i) - expected).norm();
        MNE_VERIFY2(diff < 1e-12, "Batch PSF doesn't match individual.");
    }
}

//=============================================================================================================

void TestResolutionMatrix::testCtfsBatch()
{
    VectorXi idx(2);
    idx << 3, 7;

    MatrixXd ctfs = ResolutionMatrix::getCtfs(m_resolution, idx);
    MNE_COMPARE(static_cast<int>(ctfs.rows()), 2);
    MNE_COMPARE(static_cast<int>(ctfs.cols()), m_nSrc);
}

//=============================================================================================================

void TestResolutionMatrix::testSpatialSpread()
{
    // For identity resolution, spatial spread should be zero
    int n = 5;
    MatrixXd R = MatrixXd::Identity(n, n);
    MatrixX3d pos = MatrixX3d::Random(n, 3);

    VectorXd spread = ResolutionMatrix::spatialSpread(R, pos);
    MNE_COMPARE(static_cast<int>(spread.size()), n);

    for (int i = 0; i < n; ++i)
        MNE_VERIFY2(spread[i] < 1e-10, "Identity resolution should have zero spread.");
}

//=============================================================================================================

void TestResolutionMatrix::testPeakLocalisationError()
{
    // For identity resolution, peak localisation error should be zero
    int n = 5;
    MatrixXd R = MatrixXd::Identity(n, n);
    MatrixX3d pos = MatrixX3d::Random(n, 3);

    VectorXd ple = ResolutionMatrix::peakLocalisationError(R, pos);
    MNE_COMPARE(static_cast<int>(ple.size()), n);

    for (int i = 0; i < n; ++i)
        MNE_VERIFY2(ple[i] < 1e-10, "Identity resolution should have zero PLE.");
}

//=============================================================================================================

void TestResolutionMatrix::testMetricsMatchMnePython()
{
    // Reference values produced by mne.minimum_norm.resolution_metrics (mne 1.11), via its _localisation_error and
    // _spatial_extent with the source locations below in metres (mne reports cm):
    //   R[i, j] = sin(1.3 i + 0.7 j) + 2 (i == j); R[4, 1] = 3.5
    //   pos[k] = 0.05 * (cos(0.9 k), sin(0.9 k), 0.1 k)
    // CTF metrics are the PSF metrics of R^T.
    const int n = 6;
    MatrixXd R(n, n);
    MatrixX3d posCm(n, 3);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j)
            R(i, j) = std::sin(1.3 * i + 0.7 * j) + (i == j ? 2.0 : 0.0);
        posCm.row(i) << 5.0 * std::cos(0.9 * i), 5.0 * std::sin(0.9 * i), 0.5 * i;
    }
    R(4, 1) = 3.5;

    const VectorXd psfPeak = (VectorXd(n) << 0, 9.87185935378, 0, 0, 0, 0).finished();
    const VectorXd psfSd = (VectorXd(n) << 4.97453964319, 7.63115913768, 6.34498537097, 4.8744455778, 3.33926452767, 6.10541101403).finished();
    const VectorXd ctfPeak = (VectorXd(n) << 0, 0, 0, 0, 9.87185935378, 0).finished();
    const VectorXd ctfSd = (VectorXd(n) << 5.02001029439, 4.08609119997, 4.70357224416, 5.35444309551, 7.47929357294, 6.7224570419).finished();

    MNE_VERIFY((ResolutionMatrix::peakLocalisationError(R, posCm) - psfPeak).cwiseAbs().maxCoeff() < 1e-9);
    MNE_VERIFY((ResolutionMatrix::peakLocalisationError(R.transpose(), posCm) - ctfPeak).cwiseAbs().maxCoeff() < 1e-9);
    const VectorXd sd = ResolutionMatrix::spatialSpread(R, posCm);
    MNE_VERIFY2((sd - psfSd).cwiseAbs().maxCoeff() < 1e-9, std::format("{:.12g}", sd[0]));
    MNE_VERIFY((ResolutionMatrix::spatialSpread(R.transpose(), posCm) - ctfSd).cwiseAbs().maxCoeff() < 1e-9);
}

//=============================================================================================================

void TestResolutionMatrix::testDimensionMismatch()
{
    MatrixXd K(3, 5);
    MatrixXd L(4, 3); // Mismatch: K.cols()=5 != L.rows()=4

    MatrixXd R = ResolutionMatrix::compute(K, L);
    MNE_VERIFY(R.size() == 0);
}

//=============================================================================================================

void TestResolutionMatrix::testOutOfRange()
{
    VectorXd psf = ResolutionMatrix::getPsf(m_resolution, -1);
    MNE_VERIFY(psf.size() == 0);

    VectorXd ctf = ResolutionMatrix::getCtf(m_resolution, 9999);
    MNE_VERIFY(ctf.size() == 0);
}

//=============================================================================================================

void TestResolutionMatrix::cleanupTestCase()
{
}

MNE_TEST_MAIN(TestResolutionMatrix, MNE_TEST(testComputeDimensions), MNE_TEST(testIdentityInverse), MNE_TEST(testPsfDimensions), MNE_TEST(testCtfDimensions), MNE_TEST(testPsfPeakAtSource), MNE_TEST(testCtfPeakAtSource), MNE_TEST(testPsfsBatch), MNE_TEST(testCtfsBatch), MNE_TEST(testSpatialSpread), MNE_TEST(testPeakLocalisationError), MNE_TEST(testMetricsMatchMnePython), MNE_TEST(testDimensionMismatch), MNE_TEST(testOutOfRange))
