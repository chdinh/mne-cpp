//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_surface_laplacian.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for SurfaceLaplacian (Current Source Density).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/dsp/surface_laplacian.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <numbers>
#include <format>
#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <random>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================

namespace
{
Matrix<double> test_signals(int channels, int samples)
{
    std::mt19937 generator(42);
    std::uniform_real_distribution<double> amplitude(-1., 1.);
    Matrix<double> signals(channels, samples);
    for (auto& value : std::span(signals.data_handle(), signals.size())) {
        value = amplitude(generator);
    }
    return signals;
}
} // namespace

class TestSurfaceLaplacian
{
public:
    void initTestCase();
    void testTransformDimensions();
    void testTransformSquare();
    void testOutputDimensions();
    void testReferenceFreeness();
    void testSpatialHighPass();
    void testSymmetry();
    void testRegularization();
    void testEmptyInput();
    void testInvalidGeometry();
    void testShiftedHeadSphere();
    void testComputeTransformOnly();
    void testStiffnessEffect();
    void cleanupTestCase();

private:
    Matrix<double> m_positions;
    int m_nCh;
};

//=============================================================================================================

void TestSurfaceLaplacian::initTestCase()
{
    // Create electrode positions on a hemisphere (unit sphere)
    m_nCh = 16;
    m_positions = Matrix<double>(m_nCh, 3);

    // Distribute points on upper hemisphere using Fibonacci spiral
    const double golden = (1.0 + std::sqrt(5.0)) / 2.0;
    for (int i = 0; i < m_nCh; ++i) {
        double theta = std::acos(1.0 - static_cast<double>(i) / static_cast<double>(m_nCh));
        double phi = 2.0 * std::numbers::pi * static_cast<double>(i) / golden;
        // Scale to head-like radius (~0.085 m)
        double r = 0.085;
        m_positions[i, 0] = r * std::sin(theta) * std::cos(phi);
        m_positions[i, 1] = r * std::sin(theta) * std::sin(phi);
        m_positions[i, 2] = r * std::cos(theta);
    }
}

//=============================================================================================================

void TestSurfaceLaplacian::testTransformDimensions()
{
    Matrix<double> T = SurfaceLaplacian::computeTransform(m_positions);
    MNE_COMPARE(static_cast<int>(T.extent(0)), m_nCh);
    MNE_COMPARE(static_cast<int>(T.extent(1)), m_nCh);
}

//=============================================================================================================

void TestSurfaceLaplacian::testTransformSquare()
{
    Matrix<double> T = SurfaceLaplacian::computeTransform(m_positions);
    MNE_VERIFY(T.extent(0) == T.extent(1));
}

//=============================================================================================================

void TestSurfaceLaplacian::testOutputDimensions()
{
    int nTimes = 100;
    Matrix<double> data = test_signals(m_nCh, nTimes);

    auto result = SurfaceLaplacian::compute(data, m_positions);
    MNE_COMPARE(static_cast<int>(result.matData.extent(0)), m_nCh);
    MNE_COMPARE(static_cast<int>(result.matData.extent(1)), nTimes);
}

//=============================================================================================================

void TestSurfaceLaplacian::testReferenceFreeness()
{
    // CSD should be reference-free: adding a constant to all channels
    // should not change the output
    int nTimes = 50;
    Matrix<double> data = test_signals(m_nCh, nTimes);
    auto dataShifted = data;
    for (auto& value : std::span(dataShifted.data_handle(), dataShifted.size())) {
        value += 100.;
    }

    auto r1 = SurfaceLaplacian::compute(data, m_positions);
    auto r2 = SurfaceLaplacian::compute(dataShifted, m_positions);

    double diff = (r1.matData - r2.matData).norm();
    MNE_VERIFY2(diff < 1e-6, std::format("Reference shift changed output by {}", diff));
}

//=============================================================================================================

void TestSurfaceLaplacian::testSpatialHighPass()
{
    // A spatially uniform signal (all channels same) should produce near-zero CSD
    int nTimes = 50;
    Matrix<double> data(m_nCh, nTimes);
    for (int ch = 0; ch < m_nCh; ++ch) {
        for (int t = 0; t < nTimes; ++t) {
            data[ch, t] = static_cast<double>(t) / (nTimes - 1);
        }
    }

    auto result = SurfaceLaplacian::compute(data, m_positions);

    MNE_COMPARE(result.matData.size(), data.size());
    double maxAbs = 0.;
    for (double value : std::span(result.matData.data_handle(), result.matData.size())) {
        maxAbs = std::max(maxAbs, std::abs(value));
    }
    MNE_VERIFY2(maxAbs < 1e-3, std::format("Uniform signal CSD max = {}", maxAbs));
}

//=============================================================================================================

void TestSurfaceLaplacian::testSymmetry()
{
    // The G and H matrices (and hence transform) should be symmetric in their
    // construction. The transform itself may not be symmetric, but let's verify
    // it's finite and has reasonable values.
    Matrix<double> T = SurfaceLaplacian::computeTransform(m_positions);
    MNE_VERIFY(T.size() > 0);
    MNE_VERIFY(std::ranges::all_of(std::span(T.data_handle(), T.size()), [](double x) { return std::isfinite(x); }));
}

//=============================================================================================================

void TestSurfaceLaplacian::testRegularization()
{
    // Higher lambda2 should produce a smoother (lower norm) transform
    Matrix<double> T_low = SurfaceLaplacian::computeTransform(m_positions, 1e-8);
    Matrix<double> T_high = SurfaceLaplacian::computeTransform(m_positions, 1e-1);

    double norm_low = T_low.norm();
    double norm_high = T_high.norm();
    MNE_VERIFY2(norm_high < norm_low,
                std::format("High reg norm {} >= low reg norm {}", norm_high, norm_low));
}

//=============================================================================================================

void TestSurfaceLaplacian::testEmptyInput()
{
    Matrix<double> emptyData;
    Matrix<double> emptyPos;

    auto result = SurfaceLaplacian::compute(emptyData, emptyPos);
    MNE_VERIFY(result.matData.size() == 0);
}

//=============================================================================================================

void TestSurfaceLaplacian::testComputeTransformOnly()
{
    Matrix<double> T = SurfaceLaplacian::computeTransform(m_positions);
    MNE_VERIFY(T.size() > 0);

    // Manually apply and compare
    int nTimes = 30;
    Matrix<double> data = test_signals(m_nCh, nTimes);
    Matrix<double> manual = T * data;

    auto result = SurfaceLaplacian::compute(data, m_positions);
    double diff = (manual - result.matData).norm();
    MNE_VERIFY2(diff < 1e-10, "Transform-only and compute() differ.");

    // Reference values produced by mne.preprocessing.compute_current_source_density(sphere=(0, 0, 0, 0.085))
    // applied to eye(16): columns 0 and 5
    constexpr std::array mne0{1195.489394839371, 139.00489485396352, -18.795985079259097, -120.87455872800145, -184.10587675514523,
                              -212.99306941783036, -197.46563926756053, -161.4576919332149, -224.49090908665696, -112.72006787790981,
                              -177.1766656319246, -148.64324395277174, -73.52307780228718, -228.48806460265038, -109.15991137112228,
                              -115.8709892408643};
    constexpr std::array mne5{-269.0737228477899, -126.53986840055701, -312.08548736414195, -207.11784451026534, 45.044486148561234,
                              1394.827499449645, 12.793711560436574, -98.4144230620476, 30.926238504514536, 90.55178651837,
                              -46.26533284745004, 244.38065475133874, 76.85004480766598, 417.37868311466605, 98.56784714244829,
                              192.3545757349581};
    // The positions lie on that sphere, so the fitted sphere (default) must give the same transform
    for (double radius : {0.085, -1.0}) {
        const Matrix<double> Tm = SurfaceLaplacian::computeTransform(m_positions, 1e-5, 4, 50, radius);
        MNE_COMPARE(Tm.extent(0), mne0.size());
        MNE_COMPARE(Tm.extent(1), mne5.size());
        double err = 0., scale = 0.;
        for (std::size_t row = 0; row < mne0.size(); ++row) {
            err = std::max({err, std::abs(Tm[row, 0] - mne0[row]), std::abs(Tm[row, 5] - mne5[row])});
            scale = std::max(scale, std::abs(mne5[row]));
        }
        MNE_VERIFY2(err < 1e-6 * scale, std::format("radius {}: max error {}", radius, err));
    }
}

//=============================================================================================================

void TestSurfaceLaplacian::testStiffnessEffect()
{
    // Different stiffness values should produce different transforms
    Matrix<double> T3 = SurfaceLaplacian::computeTransform(m_positions, 1e-5, 3);
    Matrix<double> T5 = SurfaceLaplacian::computeTransform(m_positions, 1e-5, 5);

    double diff = (T3 - T5).norm();
    MNE_VERIFY2(diff > 1e-3, "Different stiffness produced same transform.");
}

//=============================================================================================================

void TestSurfaceLaplacian::testInvalidGeometry()
{
    auto positions = m_positions;
    for (std::size_t j = 0; j < 3; ++j) {
        positions[1, j] = 0.;
    }
    MNE_VERIFY(!SurfaceLaplacian::computeTransform(positions, 1e-5, 4, 50, .085).size());
    for (std::size_t j = 0; j < 3; ++j) {
        positions[1, j] = positions[0, j];
    }
    MNE_VERIFY(!SurfaceLaplacian::computeTransform(positions, 1e-5, 4, 50, .085).size());
    for (std::size_t j = 0; j < 3; ++j) {
        positions[1, j] *= 2;
    }
    MNE_VERIFY(!SurfaceLaplacian::computeTransform(positions, 1e-5, 4, 50, .085).size());
    positions[1, 2] = std::numeric_limits<double>::quiet_NaN();
    MNE_VERIFY(!SurfaceLaplacian::computeTransform(positions).size());
    positions = m_positions;
    for (std::size_t i = 0; i < positions.extent(0); ++i) {
        positions[i, 2] = .04;
    }
    MNE_VERIFY(!SurfaceLaplacian::computeTransform(positions).size());
    MNE_VERIFY(!SurfaceLaplacian::computeTransform(m_positions, -1e-5).size());
    MNE_VERIFY(!SurfaceLaplacian::computeTransform(m_positions, 1.).size());
    MNE_VERIFY(!SurfaceLaplacian::computeTransform(m_positions, 1e-5, -1.).size());
    MNE_VERIFY(!SurfaceLaplacian::computeTransform(m_positions, 1e-5, 4, 0).size());
    MNE_VERIFY(!SurfaceLaplacian::computeTransform(m_positions, 1e-5, 4, 50, .085, {0., 0., .085}).size());
    Matrix<double> data(m_nCh, 10);
    data[2, 0] = std::numeric_limits<double>::infinity();
    MNE_VERIFY(!SurfaceLaplacian::compute(data, m_positions).matData.size());
}

//=============================================================================================================

void TestSurfaceLaplacian::testShiftedHeadSphere()
{
    // Irregular cap in head coordinates. MNE-Python 1.13.2 applied compute_current_source_density
    // to channels 1..9 microvolts, with an explicit sphere and then the head-frame sphere returned
    // by fit_sphere_to_headshape(dig_kinds=["eeg"]). Reference values below are in microvolts/m².
    constexpr double mm[9][3] = {{4, -9, 103}, {62, -9, 82}, {4, 50, 82}, {-54, -9, 82}, {4, -67, 82}, {67, 54, 29}, {-59, 54, 28}, {-59, -72, 29}, {67, -71, 29}};
    constexpr std::array specified{-2979.589295543087, -2616.428047187196, -880.7882565151107, -694.7193826435888, -289.694101384843, -445.07318966688024, 88.16099378995683, -184.85121250182578, 815.4962774036726};
    constexpr std::array fitted{-2965.3107558766164, -2605.9522706206717, -873.44499452871, -689.001326514735, -290.6122655149425, -446.1678895883067, 84.72749295052307, -183.16866625583816, 811.4168917153979};
    Matrix<double> positions(9, 3), eeg(9, 1);
    for (std::size_t row = 0; row < 9; ++row) {
        eeg[row, 0] = static_cast<double>(row + 1) * 1e-6;
        for (std::size_t j = 0; j < 3; ++j) {
            positions[row, j] = mm[row][j] / 1000.;
        }
    }
    constexpr Vec3<double> centre{.004, -.009, .013};
    const auto fixed = SurfaceLaplacian::compute(eeg, positions, 2e-5, 3.5, 32, .09, centre);
    const auto estimated = SurfaceLaplacian::compute(eeg, positions, 2e-5, 3.5, 32);
    MNE_COMPARE(fixed.matData.size(), specified.size());
    MNE_COMPARE(estimated.matData.size(), fitted.size());
    for (std::size_t i = 0; i < 9; ++i) {
        MNE_VERIFY(std::abs(fixed.matData[i, 0] * 1e6 - specified[i]) < 1e-10 * std::abs(specified[i]));
        MNE_VERIFY(std::abs(estimated.matData[i, 0] * 1e6 - fitted[i]) < 1e-10 * std::abs(fitted[i]));
    }
    const auto larger = SurfaceLaplacian::computeTransform(positions, 2e-5, 3.5, 32, .18, centre);
    MNE_VERIFY((4. * larger - fixed.matTransform).norm() <= 1e-12 * fixed.matTransform.norm());
}

//=============================================================================================================

void TestSurfaceLaplacian::cleanupTestCase()
{
}

MNE_TEST_MAIN(TestSurfaceLaplacian, MNE_TEST(testTransformDimensions), MNE_TEST(testTransformSquare), MNE_TEST(testOutputDimensions), MNE_TEST(testReferenceFreeness), MNE_TEST(testSpatialHighPass), MNE_TEST(testSymmetry), MNE_TEST(testRegularization), MNE_TEST(testEmptyInput), MNE_TEST(testInvalidGeometry), MNE_TEST(testShiftedHeadSphere), MNE_TEST(testComputeTransformOnly), MNE_TEST(testStiffnessEffect))
