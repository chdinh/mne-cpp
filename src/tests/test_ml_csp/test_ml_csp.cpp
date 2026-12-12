//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_ml_csp.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for CSP (mne.decoding.CSP equivalent).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/ml/decoding/csp.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <random>
#include <vector>
#include <cmath>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * @brief Helper: generate synthetic 2-class BCI epochs.
 */
static void generateBciData(std::vector<MatrixXd>& epochs,
                            VectorXi& y,
                            int nEpochsPerClass = 30,
                            int nChannels = 8,
                            int nTimes = 200)
{
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 1.0);

    const int nTotal = 2 * nEpochsPerClass;
    epochs.resize(static_cast<size_t>(nTotal));
    y.resize(nTotal);

    // Class 0: strong signal in channel 0
    // Class 1: strong signal in channel 7
    for (int i = 0; i < nTotal; ++i) {
        epochs[static_cast<size_t>(i)] = MatrixXd(nChannels, nTimes);
        for (int ch = 0; ch < nChannels; ++ch) {
            for (int t = 0; t < nTimes; ++t) {
                epochs[static_cast<size_t>(i)](ch, t) = noise(rng);
            }
        }

        if (i < nEpochsPerClass) {
            y(i) = 0;
            epochs[static_cast<size_t>(i)].row(0) *= 5.0;
        } else {
            y(i) = 1;
            epochs[static_cast<size_t>(i)].row(nChannels - 1) *= 5.0;
        }
    }
}

//=============================================================================================================

class TestMLCSP
{
public:
    void testConstruction();
    void testFitAndIsFitted();
    void testTransformAveragePower();
    void testTransformCspSpace();
    void testFitTransform();
    void testInverseTransform();
    void testClassSeparability();
    void testNotFittedThrows();
    void testMismatchedLabelsThrows();
    void testNonBinaryClassThrows();
};

//=============================================================================================================

void TestMLCSP::testConstruction()
{
    CSP csp;
    MNE_VERIFY(!csp.isFitted());

    CSP csp2(6, CSP::TransformMode::CspSpace, false);
    MNE_VERIFY(!csp2.isFitted());
}

//=============================================================================================================

void TestMLCSP::testFitAndIsFitted()
{
    std::vector<MatrixXd> epochs;
    VectorXi y;
    generateBciData(epochs, y);

    CSP csp(4);
    csp.fit(epochs, y);
    MNE_VERIFY(csp.isFitted());

    MNE_COMPARE(csp.filters().rows(), 4);
    MNE_COMPARE(csp.filters().cols(), 8);
    MNE_COMPARE(csp.patterns().rows(), 8);
    MNE_COMPARE(csp.patterns().cols(), 4);
    MNE_COMPARE(csp.mean().size(), 4);
    MNE_COMPARE(csp.stddev().size(), 4);
}

//=============================================================================================================

void TestMLCSP::testTransformAveragePower()
{
    std::vector<MatrixXd> epochs;
    VectorXi y;
    generateBciData(epochs, y);

    CSP csp(4, CSP::TransformMode::AveragePower, true);
    csp.fit(epochs, y);

    MatrixXd features = csp.transform(epochs);
    MNE_COMPARE(features.rows(), static_cast<int>(epochs.size()));
    MNE_COMPARE(features.cols(), 4);

    // Log-transformed features should be finite
    MNE_VERIFY(features.allFinite());
}

//=============================================================================================================

void TestMLCSP::testTransformCspSpace()
{
    std::vector<MatrixXd> epochs;
    VectorXi y;
    generateBciData(epochs, y, 10, 8, 100);

    CSP csp(4, CSP::TransformMode::CspSpace);
    csp.fit(epochs, y);

    MatrixXd result = csp.transform(epochs);
    // CspSpace: (n_epochs * n_components, n_times)
    MNE_COMPARE(result.rows(), 20 * 4);
    MNE_COMPARE(result.cols(), 100);
}

//=============================================================================================================

void TestMLCSP::testFitTransform()
{
    std::vector<MatrixXd> epochs;
    VectorXi y;
    generateBciData(epochs, y);

    CSP csp(4);
    MatrixXd features = csp.fitTransform(epochs, y);
    MNE_VERIFY(csp.isFitted());
    MNE_COMPARE(features.rows(), static_cast<int>(epochs.size()));
    MNE_COMPARE(features.cols(), 4);
}

//=============================================================================================================

void TestMLCSP::testInverseTransform()
{
    std::vector<MatrixXd> epochs;
    VectorXi y;
    generateBciData(epochs, y);

    CSP csp(4, CSP::TransformMode::AveragePower, true);
    csp.fit(epochs, y);

    MatrixXd features = csp.transform(epochs);
    MatrixXd reconstructed = csp.inverseTransform(features);

    MNE_COMPARE(reconstructed.rows(), static_cast<int>(epochs.size()));
    MNE_COMPARE(reconstructed.cols(), 8); // n_channels
}

//=============================================================================================================

void TestMLCSP::testClassSeparability()
{
    std::vector<MatrixXd> epochs;
    VectorXi y;
    generateBciData(epochs, y, 30, 8, 200);

    CSP csp(4, CSP::TransformMode::AveragePower, true);
    csp.fit(epochs, y);
    MatrixXd features = csp.transform(epochs);

    // Class means should differ on first component
    double mean0 = 0.0, mean1 = 0.0;
    int n0 = 0, n1 = 0;
    for (int i = 0; i < y.size(); ++i) {
        if (y(i) == 0) {
            mean0 += features(i, 0);
            ++n0;
        } else {
            mean1 += features(i, 0);
            ++n1;
        }
    }
    mean0 /= n0;
    mean1 /= n1;

    MNE_VERIFY(std::abs(mean0 - mean1) > 0.1);
}

//=============================================================================================================

void TestMLCSP::testNotFittedThrows()
{
    CSP csp;
    std::vector<MatrixXd> epochs = {MatrixXd::Random(8, 100)};

    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error,
                                static_cast<void>(csp.transform(epochs)));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error,
                                static_cast<void>(csp.filters()));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error,
                                static_cast<void>(csp.patterns()));
}

//=============================================================================================================

void TestMLCSP::testMismatchedLabelsThrows()
{
    std::vector<MatrixXd> epochs = {MatrixXd::Random(8, 100),
                                    MatrixXd::Random(8, 100)};
    VectorXi y(3);
    y << 0, 1, 0;

    CSP csp;
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument,
                                csp.fit(epochs, y));
}

//=============================================================================================================

void TestMLCSP::testNonBinaryClassThrows()
{
    std::vector<MatrixXd> epochs = {MatrixXd::Random(8, 100),
                                    MatrixXd::Random(8, 100),
                                    MatrixXd::Random(8, 100)};
    VectorXi y(3);
    y << 0, 1, 2;

    CSP csp;
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument,
                                csp.fit(epochs, y));
}

//=============================================================================================================

MNE_TEST_MAIN(TestMLCSP, MNE_TEST(testConstruction), MNE_TEST(testFitAndIsFitted), MNE_TEST(testTransformAveragePower), MNE_TEST(testTransformCspSpace), MNE_TEST(testFitTransform), MNE_TEST(testInverseTransform), MNE_TEST(testClassSeparability), MNE_TEST(testNotFittedThrows), MNE_TEST(testMismatchedLabelsThrows), MNE_TEST(testNonBinaryClassThrows))
