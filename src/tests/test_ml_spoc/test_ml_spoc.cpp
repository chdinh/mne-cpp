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
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <random>
#include <vector>
#include <format>
#include <cmath>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
/**
 * @brief Helper: generate epochs whose channel-0 power covaries with target.
 */
static void generate_spoc_data(std::vector<Matrix<double>>& epochs,
                               Vector<double>& target,
                               int nEpochs = 40,
                               int nChannels = 6,
                               int nTimes = 150)
{
    std::mt19937 rng(123);
    std::normal_distribution<double> noise(0.0, 1.0);

    epochs.resize(static_cast<size_t>(nEpochs));
    target = Vector<double>(nEpochs);

    for (int i = 0; i < nEpochs; ++i) {
        double t = static_cast<double>(i) / nEpochs;
        target[i] = t;

        epochs[static_cast<size_t>(i)] = Matrix<double>(nChannels, nTimes);
        for (int ch = 0; ch < nChannels; ++ch) {
            for (int s = 0; s < nTimes; ++s) {
                epochs[static_cast<size_t>(i)][ch, s] = noise(rng);
            }
        }
        // Scale channel 0 by target → power covaries with target
        for (int sample = 0; sample < nTimes; ++sample) {
            epochs[static_cast<size_t>(i)][0, sample] *= (1.0 + 5.0 * t);
        }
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
    void testSensorPattern();
    void testInvalidRefit();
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
    std::vector<Matrix<double>> epochs;
    Vector<double> target;
    generate_spoc_data(epochs, target);

    SPoC spoc(4);
    spoc.fit(epochs, target);
    MNE_VERIFY(spoc.isFitted());

    MNE_COMPARE(spoc.filters().extent(0), 4);
    MNE_COMPARE(spoc.filters().extent(1), 6);
}

//=============================================================================================================

void TestMLSPoC::testTransformAveragePower()
{
    std::vector<Matrix<double>> epochs;
    Vector<double> target;
    generate_spoc_data(epochs, target);

    SPoC spoc(3, SPoC::TransformMode::AveragePower, true);
    spoc.fit(epochs, target);

    Matrix<double> features = spoc.transform(epochs);
    MNE_COMPARE(features.extent(0), epochs.size());
    MNE_COMPARE(features.extent(1), 3);
    MNE_VERIFY(std::ranges::all_of(std::span(features.data_handle(), features.size()), [](double v) { return std::isfinite(v); }));
}

//=============================================================================================================

void TestMLSPoC::testFitTransform()
{
    std::vector<Matrix<double>> epochs;
    Vector<double> target;
    generate_spoc_data(epochs, target);

    SPoC spoc(4);
    Matrix<double> features = spoc.fitTransform(epochs, target);
    MNE_VERIFY(spoc.isFitted());
    MNE_COMPARE(features.extent(0), epochs.size());

    // Into SPoC space each epoch becomes its filtered components, stacked; no epochs give no rows
    SPoC space(2, SPoC::TransformMode::CspSpace);
    const Matrix<double> stacked = space.fitTransform(epochs, target);
    MNE_COMPARE(stacked.extent(0), 2 * epochs.size());
    const auto projected = space.filters() * epochs[1];
    Matrix<double> extracted(2, stacked.extent(1));
    for (std::size_t t = 0; t < stacked.extent(1); ++t) {
        for (std::size_t row = 0; row < 2; ++row) {
            extracted[row, t] = stacked[row + 2, t];
        }
    }
    MNE_VERIFY((extracted - projected).norm() <= 1e-12 * projected.norm());
    MNE_COMPARE(space.transform({}).size(), std::size_t(0));
    MNE_COMPARE(space.patterns().extent(0), epochs[0].extent(0));
    MNE_COMPARE(space.mean().size(), std::size_t(2));
    MNE_COMPARE(space.stddev().size(), std::size_t(2));
}

//=============================================================================================================

void TestMLSPoC::testCorrelationWithTarget()
{
    std::vector<Matrix<double>> epochs;
    Vector<double> target;
    generate_spoc_data(epochs, target, 60, 6, 200);

    SPoC spoc(4, SPoC::TransformMode::AveragePower, false);
    spoc.fit(epochs, target);
    Matrix<double> features = spoc.transform(epochs);

    // First component should correlate with target
    double mean_c = 0.0, mean_t = 0.0;
    for (std::size_t i = 0; i < target.size(); ++i) {
        mean_c += features[i, 0];
        mean_t += target[i];
    }
    mean_c /= static_cast<double>(target.size());
    mean_t /= static_cast<double>(target.size());
    double cov = 0, var_c = 0, var_t = 0;
    for (std::size_t i = 0; i < target.size(); ++i) {
        double dc = features[i, 0] - mean_c;
        double dt = target[i] - mean_t;
        cov += dc * dt;
        var_c += dc * dc;
        var_t += dt * dt;
    }
    double corr = std::abs(cov / std::sqrt(var_c * var_t));

    MNE_VERIFY2(corr > 0.3,
                std::format("Correlation {} too low", corr));
}

//=============================================================================================================

void TestMLSPoC::testSensorPattern()
{
    // The target source has topography (1, 2). The uncorrelated nuisance source contributes
    // equally to both channels. A unit-length filter must cancel it by differencing channels.
    const std::array target{1., 4., 9., 16.};
    for (const double scale : {1., 1e-12}) {
        std::vector<Matrix<double>> epochs;
        for (const double power : target) {
            auto& epoch = epochs.emplace_back(2, 4);
            for (std::size_t sample = 0; sample < 4; ++sample) {
                const double signal = std::sqrt(power) * (sample % 2 ? 1 : -1);
                const double noise = sample < 2 ? 1 : -1;
                epoch[0, sample] = scale * (signal + noise);
                epoch[1, sample] = scale * (2 * signal + noise);
            }
        }
        SPoC decoder(1);
        const auto features = decoder.fitTransform(epochs, target);
        const double sign = std::copysign(1., decoder.filters()[0, 1]);
        const double root = std::sqrt(2.);
        MNE_VERIFY(std::abs(decoder.filters()[0, 0] + sign / root) < 1e-12);
        MNE_VERIFY(std::abs(decoder.filters()[0, 1] - sign / root) < 1e-12);
        MNE_VERIFY(std::abs(decoder.patterns()[0, 0] - sign * root) < 1e-12);
        MNE_VERIFY(std::abs(decoder.patterns()[1, 0] - 2 * sign * root) < 1e-12);
        for (std::size_t i = 0; i < target.size(); ++i) {
            MNE_VERIFY(std::abs(features[i, 0] - std::log(target[i] * scale * scale / 2)) < 1e-12);
        }
    }
}

//=============================================================================================================

void TestMLSPoC::testInvalidRefit()
{
    std::vector<Matrix<double>> epochs;
    Vector<double> target;
    generate_spoc_data(epochs, target);
    SPoC decoder(2);
    const auto expected = decoder.fitTransform(epochs, target);
    epochs.back()[1, 0] = std::numeric_limits<double>::infinity();
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, decoder.fit(epochs, target));
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, static_cast<void>(decoder.transform(epochs)));
    epochs.back() = Matrix<double>(3, 100);
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, decoder.fit(epochs, target));
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, static_cast<void>(decoder.transform(epochs)));
    generate_spoc_data(epochs, target);
    target[0] = std::numeric_limits<double>::quiet_NaN();
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, decoder.fit(epochs, target));
    std::ranges::fill(target.view(), 1.0);
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, decoder.fit(epochs, target));
    MNE_VERIFY((decoder.transform(epochs) - expected).norm() == 0.0);
}

//=============================================================================================================

void TestMLSPoC::testNotFittedThrows()
{
    SPoC spoc;
    std::vector<Matrix<double>> epochs = {Matrix<double>(6, 100)};

    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error,
                                static_cast<void>(spoc.transform(epochs)));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error, static_cast<void>(spoc.filters()));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error, static_cast<void>(spoc.patterns()));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error, static_cast<void>(spoc.mean()));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error, static_cast<void>(spoc.stddev()));
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, spoc.fit({}, {}));
}

//=============================================================================================================

void TestMLSPoC::testMismatchedSizeThrows()
{
    std::vector<Matrix<double>> epochs = {Matrix<double>(6, 100),
                                          Matrix<double>(6, 100)};
    const std::array target{0.1, 0.5, 0.9};

    SPoC spoc;
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument,
                                spoc.fit(epochs, target));
}

//=============================================================================================================

MNE_TEST_MAIN(TestMLSPoC, MNE_TEST(testConstruction), MNE_TEST(testFitAndIsFitted), MNE_TEST(testTransformAveragePower), MNE_TEST(testFitTransform), MNE_TEST(testCorrelationWithTarget), MNE_TEST(testSensorPattern), MNE_TEST(testInvalidRefit), MNE_TEST(testNotFittedThrows), MNE_TEST(testMismatchedSizeThrows))
