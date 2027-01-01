//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2027 MNE-CPP Authors
 *
 * @file     test_ml_ridge_classifier.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    The cross-validated ridge classifier against scikit-learn 1.10.0: folds, predictions, penalties and accuracy.
 *
 * Both sides draw the same features from numpy.random.RandomState. Expected values:
 * cross_val_predict(make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=logspace(0, 6, 7))), X, y,
 * cv=StratifiedKFold(5, shuffle=True, random_state=0)).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"

#include <mne/math/random_state.h>
#include <mne/ml/decoding/ridge_classifier.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <numeric>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{

const std::vector<double> kAlphas{1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6};

/** One data set and what scikit-learn finds in it. */
struct Case
{
    int classes;
    std::size_t trials;
    std::size_t features;
    double effect;
    std::uint32_t seed;
    std::vector<int> folds;
    std::vector<int> predicted;
    std::vector<double> alphas;
    double mean;
    double deviation;
};

std::vector<int> labels_of(const Case& c)
{
    std::vector<int> labels(c.trials);
    for (std::size_t t = 0; t < c.trials; ++t) {
        labels[t] = static_cast<int>(t) % c.classes + 1;
    }
    RandomState(3).shuffle(labels);
    return labels;
}

Matrix<float> features_of(const Case& c, const std::vector<int>& labels)
{
    const Matrix<double> noise = RandomState(c.seed).normal(c.trials, c.features);
    Matrix<float> x(c.trials, c.features);
    for (std::size_t t = 0; t < c.trials; ++t) {
        for (std::size_t f = 0; f < c.features; ++f) {
            const bool raised = f < 30 && f % static_cast<std::size_t>(c.classes) == static_cast<std::size_t>(labels[t] - 1);
            x[t, f] = static_cast<float>(noise[t, f] + (raised ? c.effect : 0.0));
        }
        x[t, 40] = 2.5f;                                         // a constant feature
        x[t, 41] = static_cast<float>(1e6 + 1e3 * noise[t, 41]); // another unit
    }
    return x;
}

std::vector<Case> cases()
{
    return {
        {4, 83, 400, 2.0, 11, {4, 0, 2, 3, 3, 0, 0, 4, 4, 2, 3, 4, 0, 4, 0, 2, 3, 1, 0, 4, 2, 1, 4, 2, 2, 2, 2, 0, 3, 2, 4, 4, 1, 0, 0, 0, 3, 0, 3, 1, 1, 1, 3, 0, 1, 0, 4, 1, 3, 2, 1, 4, 1, 2, 3, 2, 3, 2, 1, 4, 2, 4, 2, 0, 2, 0, 0, 1, 0, 4, 3, 3, 3, 4, 1, 4, 3, 1, 2, 1, 1, 3, 1}, {4, 4, 2, 3, 3, 1, 2, 1, 2, 3, 1, 3, 1, 1, 1, 1, 2, 1, 2, 4, 2, 3, 2, 4, 4, 4, 1, 1, 2, 2, 4, 1, 4, 2, 2, 2, 2, 3, 4, 3, 4, 1, 1, 4, 4, 3, 4, 2, 4, 4, 4, 4, 3, 3, 2, 2, 3, 1, 2, 3, 4, 2, 1, 3, 3, 3, 3, 1, 4, 1, 1, 3, 2, 3, 2, 3, 4, 2, 1, 1, 1, 4, 1}, {1.0, 1.0, 1.0, 1.0, 1.0}, 0.9154411764705882, 0.030138090488116467},
        {2, 57, 300, 0.8, 5, {0, 4, 3, 2, 2, 2, 1, 4, 0, 1, 4, 0, 1, 2, 1, 4, 3, 4, 2, 4, 0, 0, 1, 4, 4, 1, 3, 2, 1, 1, 1, 0, 0, 3, 1, 2, 3, 3, 0, 3, 3, 1, 0, 4, 2, 1, 4, 0, 0, 0, 3, 2, 4, 2, 2, 3, 3}, {2, 1, 2, 1, 2, 2, 1, 2, 1, 2, 2, 1, 1, 2, 1, 2, 2, 2, 2, 1, 2, 1, 2, 2, 2, 2, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 2, 2, 1, 1, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 2, 2, 1, 1, 2, 1, 1}, {1.0, 1.0, 1.0, 1.0, 1.0}, 0.8621212121212121, 0.08549536957373262},
        {3, 75, 200, 0.9, 3, {1, 2, 0, 2, 3, 1, 1, 0, 3, 3, 3, 2, 3, 4, 2, 2, 4, 3, 2, 4, 4, 4, 2, 1, 0, 1, 4, 2, 2, 4, 2, 2, 2, 4, 1, 0, 4, 0, 1, 3, 0, 0, 0, 3, 0, 1, 3, 1, 1, 1, 3, 3, 4, 1, 1, 0, 0, 0, 4, 4, 0, 3, 0, 3, 2, 0, 4, 3, 4, 2, 3, 4, 2, 1, 1}, {1, 2, 2, 1, 3, 1, 3, 1, 2, 1, 3, 1, 2, 2, 3, 2, 2, 2, 1, 2, 2, 3, 2, 3, 2, 1, 1, 2, 2, 3, 2, 1, 3, 3, 2, 1, 1, 2, 2, 2, 1, 2, 2, 1, 3, 2, 3, 2, 2, 3, 3, 3, 2, 1, 3, 2, 1, 3, 3, 1, 1, 1, 3, 3, 3, 3, 1, 2, 3, 2, 1, 1, 3, 1, 1}, {10.0, 100.0, 10.0, 1.0, 10.0}, 0.7866666666666665, 0.0653197264742181}};
}

} // namespace

class TestMlRidgeClassifier
{
public:
    void shufflesAsNumpy()
    {
        std::vector<int> values(20);
        std::iota(values.begin(), values.end(), 0);
        RandomState(7).shuffle(values);
        MNE_VERIFY((values == std::vector<int>{1, 17, 2, 5, 11, 0, 18, 6, 13, 19, 10, 14, 8, 16, 9, 12, 7, 3, 4, 15}));
        std::vector<int> one{5};
        RandomState(7).shuffle(one);
        MNE_COMPARE(one.front(), 5);
    }

    void predictsAsScikitLearn()
    {
        for (const Case& c : cases()) {
            const std::vector<int> labels = labels_of(c);
            const auto folds = stratified_folds(labels, 5, 0);
            MNE_VERIFY(folds.has_value());
            MNE_VERIFY(*folds == c.folds);
            const Matrix<float> x = features_of(c, labels);
            const auto result = cross_validate_ridge_classifier(x, labels, *folds, kAlphas);
            MNE_VERIFY2(result.has_value(), result ? "" : result.error().what());
            MNE_VERIFY(result->predicted == c.predicted);
            MNE_VERIFY(result->alphas == c.alphas);
            MNE_VERIFY2(std::abs(result->mean() - c.mean) < 1e-12 && std::abs(result->standard_deviation() - c.deviation) < 1e-12,
                        std::format("{} +- {}", result->mean(), result->standard_deviation()).c_str());
        }
    }

    void neverSeesTheTestTrials()
    {
        // A feature that names the label of the tested trials only: a fit that looked at them would use it
        const Case c = cases().front();
        const std::vector<int> labels = labels_of(c);
        const auto folds = stratified_folds(labels, 5, 0).value();
        Matrix<float> x = features_of(c, labels);
        const auto before = cross_validate_ridge_classifier(x, labels, folds, kAlphas).value();
        std::vector<int> other = labels;
        for (std::size_t t = 0; t < other.size(); ++t) {
            if (folds[t] == 2) {
                other[t] = labels[t] % c.classes + 1;
            }
        }
        const auto after = cross_validate_ridge_classifier(x, other, folds, kAlphas).value();
        for (std::size_t t = 0; t < other.size(); ++t) {
            MNE_VERIFY(folds[t] != 2 || after.predicted[t] == before.predicted[t]);
        }
    }

    void refusesWhatCannotBeDecoded()
    {
        Matrix<float> x(6, 3);
        for (std::size_t t = 0; t < 6; ++t) {
            x[t, t % 3] = 1.0f;
        }
        const std::vector<int> labels{1, 2, 1, 2, 1, 2};
        const std::vector<int> folds{0, 0, 1, 1, 2, 2};
        MNE_VERIFY(cross_validate_ridge_classifier(x, labels, folds, kAlphas).has_value());
        MNE_VERIFY(!cross_validate_ridge_classifier(x, std::vector<int>{1, 2}, folds, kAlphas));
        MNE_VERIFY(!cross_validate_ridge_classifier(x, labels, std::vector<int>{0, 0, 0, 0, 0, 0}, kAlphas));
        MNE_VERIFY(!cross_validate_ridge_classifier(x, labels, std::vector<int>{0, 0, 2, 2, 2, 2}, kAlphas)); // fold 1 tests nothing
        MNE_VERIFY(!cross_validate_ridge_classifier(x, std::vector<int>{1, 1, 1, 1, 2, 2}, std::vector<int>{0, 0, 0, 0, 1, 1}, kAlphas));
        MNE_VERIFY(!cross_validate_ridge_classifier(x, labels, folds, std::vector<double>{}));
        MNE_VERIFY(!cross_validate_ridge_classifier(x, labels, folds, std::vector<double>{0.0}));
        x[4, 1] = std::numeric_limits<float>::quiet_NaN();
        const auto refused = cross_validate_ridge_classifier(x, labels, folds, kAlphas);
        MNE_VERIFY(!refused && std::string(refused.error().what()).find("feature 1 of trial 4") != std::string::npos);

        MNE_VERIFY(!stratified_folds(labels, 1, 0));
        MNE_VERIFY(!stratified_folds(labels, 4, 0)); // three trials of each label
        MNE_VERIFY(!stratified_folds(std::vector<int>{1, 1, 1}, 3, 0));
    }
};

MNE_TEST_MAIN(TestMlRidgeClassifier, MNE_TEST(shufflesAsNumpy), MNE_TEST(predictsAsScikitLearn), MNE_TEST(neverSeesTheTestTrials), MNE_TEST(refusesWhatCannotBeDecoded))
