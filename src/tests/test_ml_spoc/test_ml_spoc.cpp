//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_ml_spoc.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for SPoC (mne.decoding.SPoC equivalent).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/ml/decoding/spoc.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <random>
#include <vector>
#include <format>
#include <cmath>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * @brief Helper: generate epochs whose channel-0 power covaries with target.
 */
static void generateSpocData(std::vector<MatrixXd>& epochs,
                             VectorXd& target,
                             int nEpochs = 40,
                             int nChannels = 6,
                             int nTimes = 150)
{
    std::mt19937 rng(123);
    std::normal_distribution<double> noise(0.0, 1.0);

    epochs.resize(static_cast<size_t>(nEpochs));
    target.resize(nEpochs);

    for (int i = 0; i < nEpochs; ++i) {
        double t = static_cast<double>(i) / nEpochs;
        target(i) = t;

        epochs[static_cast<size_t>(i)] = MatrixXd(nChannels, nTimes);
        for (int ch = 0; ch < nChannels; ++ch) {
            for (int s = 0; s < nTimes; ++s) {
                epochs[static_cast<size_t>(i)](ch, s) = noise(rng);
            }
        }
        // Scale channel 0 by target → power covaries with target
        epochs[static_cast<size_t>(i)].row(0) *= (1.0 + 5.0 * t);
    }
}

//=============================================================================================================

class TestMLSPoC
{
public:
    void testConstruction();
    void testFitAndIsFitted();
    void testTransformAveragePower();
    void testFitTransform();
    void testCorrelationWithTarget();
    void testNotFittedThrows();
    void testMismatchedSizeThrows();
};

//=============================================================================================================

void TestMLSPoC::testConstruction()
{
    SPoC spoc;
    MNE_VERIFY(!spoc.isFitted());
}

//=============================================================================================================

void TestMLSPoC::testFitAndIsFitted()
{
    std::vector<MatrixXd> epochs;
    VectorXd target;
    generateSpocData(epochs, target);

    SPoC spoc(4);
    spoc.fit(epochs, target);
    MNE_VERIFY(spoc.isFitted());

    MNE_COMPARE(spoc.filters().rows(), 4);
    MNE_COMPARE(spoc.filters().cols(), 6);
}

//=============================================================================================================

void TestMLSPoC::testTransformAveragePower()
{
    std::vector<MatrixXd> epochs;
    VectorXd target;
    generateSpocData(epochs, target);

    SPoC spoc(3, SPoC::TransformMode::AveragePower, true);
    spoc.fit(epochs, target);

    MatrixXd features = spoc.transform(epochs);
    MNE_COMPARE(features.rows(), static_cast<int>(epochs.size()));
    MNE_COMPARE(features.cols(), 3);
    MNE_VERIFY(features.allFinite());
}

//=============================================================================================================

void TestMLSPoC::testFitTransform()
{
    std::vector<MatrixXd> epochs;
    VectorXd target;
    generateSpocData(epochs, target);

    SPoC spoc(4);
    MatrixXd features = spoc.fitTransform(epochs, target);
    MNE_VERIFY(spoc.isFitted());
    MNE_COMPARE(features.rows(), static_cast<int>(epochs.size()));

    // Into SPoC space each epoch becomes its filtered components, stacked; no epochs give no rows
    SPoC space(2, SPoC::TransformMode::CspSpace);
    const MatrixXd stacked = space.fitTransform(epochs, target);
    MNE_COMPARE(stacked.rows(), static_cast<Eigen::Index>(2 * epochs.size()));
    MNE_VERIFY(stacked.middleRows(2, 2).isApprox(space.filters() * epochs[1]));
    MNE_COMPARE(space.transform({}).size(), Eigen::Index(0));
    MNE_COMPARE(space.patterns().rows(), epochs[0].rows());
    MNE_COMPARE(space.mean().size(), Eigen::Index(2));
    MNE_COMPARE(space.stddev().size(), Eigen::Index(2));
}

//=============================================================================================================

void TestMLSPoC::testCorrelationWithTarget()
{
    std::vector<MatrixXd> epochs;
    VectorXd target;
    generateSpocData(epochs, target, 60, 6, 200);

    SPoC spoc(4, SPoC::TransformMode::AveragePower, false);
    spoc.fit(epochs, target);
    MatrixXd features = spoc.transform(epochs);

    // First component should correlate with target
    VectorXd comp = features.col(0);
    double mean_c = comp.mean();
    double mean_t = target.mean();
    double cov = 0, var_c = 0, var_t = 0;
    for (int i = 0; i < comp.size(); ++i) {
        double dc = comp(i) - mean_c;
        double dt = target(i) - mean_t;
        cov += dc * dt;
        var_c += dc * dc;
        var_t += dt * dt;
    }
    double corr = std::abs(cov / std::sqrt(var_c * var_t));

    MNE_VERIFY2(corr > 0.3,
                std::format("Correlation {} too low", corr));
}

//=============================================================================================================

void TestMLSPoC::testNotFittedThrows()
{
    SPoC spoc;
    std::vector<MatrixXd> epochs = {MatrixXd::Random(6, 100)};

    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error,
                                static_cast<void>(spoc.transform(epochs)));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error, static_cast<void>(spoc.filters()));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error, static_cast<void>(spoc.patterns()));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error, static_cast<void>(spoc.mean()));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error, static_cast<void>(spoc.stddev()));
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, spoc.fit({}, VectorXd()));
}

//=============================================================================================================

void TestMLSPoC::testMismatchedSizeThrows()
{
    std::vector<MatrixXd> epochs = {MatrixXd::Random(6, 100),
                                    MatrixXd::Random(6, 100)};
    VectorXd target(3);
    target << 0.1, 0.5, 0.9;

    SPoC spoc;
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument,
                                spoc.fit(epochs, target));
}

//=============================================================================================================

MNE_TEST_MAIN(TestMLSPoC, MNE_TEST(testConstruction), MNE_TEST(testFitAndIsFitted), MNE_TEST(testTransformAveragePower), MNE_TEST(testFitTransform), MNE_TEST(testCorrelationWithTarget), MNE_TEST(testNotFittedThrows), MNE_TEST(testMismatchedSizeThrows))
