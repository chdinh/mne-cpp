//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2027 MNE-CPP Authors
 *
 * @file     ridge_classifier.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    Definition of the cross-validated ridge classifier.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "ridge_classifier.h"

#include <mne/math/linalg.h>
#include <mne/math/linalg_kernels.h>
#include <mne/math/random_state.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <map>
#include <numeric>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATIC METHODS
//=============================================================================================================

namespace
{

std::unexpected<Error> invalid(std::string message)
{
    return std::unexpected(Error(ErrorCode::InvalidArgument, std::move(message)));
}

//=============================================================================================================

/** The products of all trials after each feature was standardized with the mean and deviation of the training trials. */
Matrix<double> standardized_products(MatrixView<const float> features, std::span<const std::size_t> train)
{
    constexpr std::size_t block = 4096;
    const std::size_t trials = features.extent(0);
    const std::size_t count = features.extent(1);
    const auto n = static_cast<double>(train.size());
    Matrix<double> products(trials, trials);
    for (std::size_t first = 0; first < count; first += block) {
        const std::size_t columns = std::min(block, count - first);
        Matrix<double> scaled(trials, columns);
        for (std::size_t c = 0; c < columns; ++c) {
            double mean = 0.0;
            for (const std::size_t t : train) {
                mean += static_cast<double>(features[t, first + c]);
            }
            mean /= n;
            double variance = 0.0;
            for (const std::size_t t : train) {
                const double d = static_cast<double>(features[t, first + c]) - mean;
                variance += d * d;
            }
            variance /= n;
            // A feature that is constant up to rounding keeps its scale, as in scikit-learn
            constexpr double eps = std::numeric_limits<double>::epsilon();
            const bool constant = variance <= n * eps * variance + (n * mean * eps) * (n * mean * eps);
            const double scale = constant ? 1.0 : 1.0 / std::sqrt(variance);
            for (std::size_t t = 0; t < trials; ++t) {
                scaled[t, c] = (static_cast<double>(features[t, first + c]) - mean) * scale;
            }
        }
        products += Linalg::parallel_gram(scaled);
    }
    return products;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

double CrossValidation::mean() const
{
    return accuracy.empty() ? std::numeric_limits<double>::quiet_NaN() : std::accumulate(accuracy.begin(), accuracy.end(), 0.0) / static_cast<double>(accuracy.size());
}

//=============================================================================================================

double CrossValidation::standard_deviation() const
{
    const double center = mean();
    double sum = 0.0;
    for (const double a : accuracy) {
        sum += (a - center) * (a - center);
    }
    return std::sqrt(sum / static_cast<double>(accuracy.size()));
}

//=============================================================================================================

Expected<std::vector<int>> mne::stratified_folds(std::span<const int> labels, int folds, std::uint32_t seed)
{
    if (folds < 2) {
        return invalid(std::format("cross-validation needs at least 2 folds, not {}", folds));
    }
    // scikit-learn numbers the labels in the order of their first trial
    std::map<int, std::size_t> number;
    std::vector<std::size_t> counts;
    std::vector<std::size_t> encoded;
    encoded.reserve(labels.size());
    for (const int label : labels) {
        const auto [it, isNew] = number.try_emplace(label, counts.size());
        if (isNew) {
            counts.push_back(0);
        }
        ++counts[it->second];
        encoded.push_back(it->second);
    }
    for (const auto& [label, k] : number) {
        if (counts[k] < static_cast<std::size_t>(folds)) {
            return invalid(std::format("label {} has {} trials: too few for {} folds", label, counts[k], folds));
        }
    }
    if (counts.size() < 2) {
        return invalid("a classifier needs trials of at least two labels");
    }
    // Deal the trials sorted by label to the folds in turn: it gives how many of a label each fold tests
    std::vector<int> result(labels.size());
    RandomState random(seed);
    std::size_t dealt = 0;
    for (std::size_t k = 0; k < counts.size(); ++k) {
        std::vector<int> ofLabel(counts[k]);
        for (std::size_t i = 0; i < counts[k]; ++i) {
            ofLabel[i] = static_cast<int>((dealt + i) % static_cast<std::size_t>(folds));
        }
        dealt += counts[k];
        std::ranges::sort(ofLabel);
        random.shuffle(ofLabel);
        for (std::size_t t = 0, i = 0; t < labels.size(); ++t) {
            if (encoded[t] == k) {
                result[t] = ofLabel[i++];
            }
        }
    }
    return result;
}

//=============================================================================================================

Expected<CrossValidation> mne::cross_validate_ridge_classifier(MatrixView<const float> features,
                                                               std::span<const int> labels,
                                                               std::span<const int> folds,
                                                               std::span<const double> alphas)
{
    const std::size_t trials = features.extent(0);
    if (trials == 0 || features.extent(1) == 0 || labels.size() != trials || folds.size() != trials) {
        return invalid(std::format("{} x {} features do not fit {} labels and {} fold numbers", trials, features.extent(1), labels.size(), folds.size()));
    }
    if (alphas.empty() || !std::ranges::all_of(alphas, [](double a) { return std::isfinite(a) && a > 0.0; })) {
        return invalid("the penalties must be positive numbers");
    }
    for (std::size_t c = 0; c < features.extent(1); ++c) {
        for (std::size_t t = 0; t < trials; ++t) {
            if (!std::isfinite(features[t, c])) {
                return invalid(std::format("feature {} of trial {} is not a finite number", c, t));
            }
        }
    }
    const auto [lowest, highest] = std::ranges::minmax(folds);
    if (lowest < 0 || lowest == highest) {
        return invalid("the trials must belong to at least two folds, numbered from 0");
    }

    CrossValidation result;
    result.predicted.resize(trials);
    for (int fold = 0; fold <= highest; ++fold) {
        std::vector<std::size_t> train;
        std::vector<std::size_t> test;
        std::vector<int> classes;
        for (std::size_t t = 0; t < trials; ++t) {
            if (folds[t] == fold) {
                test.push_back(t);
            } else {
                train.push_back(t);
                classes.push_back(labels[t]);
            }
        }
        std::ranges::sort(classes);
        classes.erase(std::ranges::unique(classes).begin(), classes.end());
        if (test.empty() || classes.size() < 2) {
            return invalid(std::format("fold {} {}", fold, test.empty() ? "tests no trial" : "leaves fewer than two labels to fit"));
        }

        // One target per class, 1 for its trials and -1 for the others; two classes need only that of the second
        const std::size_t n = train.size();
        const std::size_t targets = classes.size() == 2 ? 1 : classes.size();
        Matrix<double> y(n, targets);
        std::vector<double> yMean(targets);
        for (std::size_t k = 0; k < targets; ++k) {
            const int positive = targets == 1 ? classes[1] : classes[k];
            for (std::size_t i = 0; i < n; ++i) {
                y[i, k] = labels[train[i]] == positive ? 1.0 : -1.0;
                yMean[k] += y[i, k] / static_cast<double>(n);
            }
            for (std::size_t i = 0; i < n; ++i) {
                y[i, k] -= yMean[k];
            }
        }

        // (K + alpha I) c = y, with the constant added to K so that its eigenvector, the intercept, can be left unpenalized
        const Matrix<double> products = standardized_products(features, train);
        Matrix<double> kernel(n, n);
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                kernel[i, j] = products[train[i], train[j]] + 1.0;
            }
        }
        Vector<double> values(n);
        Matrix<double> vectors(n, n);
        if (!linalg::eigh<double>(kernel, values, vectors)) {
            return std::unexpected(Error(ErrorCode::InvalidArgument, std::format("the products of the training trials of fold {} have no eigenvalues", fold)));
        }
        std::size_t intercept = 0;
        double largest = -1.0;
        for (std::size_t e = 0; e < n; ++e) {
            double sum = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                sum += vectors[i, e];
            }
            if (std::abs(sum) > largest) {
                largest = std::abs(sum);
                intercept = e;
            }
        }
        const Matrix<double> rotated = vectors.T() * y;

        double smallestError = std::numeric_limits<double>::infinity();
        double bestAlpha = alphas.front();
        Matrix<double> best;
        for (const double alpha : alphas) {
            Matrix<double> weighted = rotated;
            Vector<double> inverse(n);
            for (std::size_t e = 0; e < n; ++e) {
                inverse[e] = e == intercept ? 0.0 : 1.0 / (values[e] + alpha);
                for (std::size_t k = 0; k < targets; ++k) {
                    weighted[e, k] *= inverse[e];
                }
            }
            Matrix<double> dual = vectors * weighted;
            double error = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                double diagonal = 0.0;
                for (std::size_t e = 0; e < n; ++e) {
                    diagonal += inverse[e] * vectors[i, e] * vectors[i, e];
                }
                for (std::size_t k = 0; k < targets; ++k) {
                    const double leftOut = dual[i, k] / diagonal;
                    error += leftOut * leftOut;
                }
            }
            if (error < smallestError) {
                smallestError = error;
                bestAlpha = alpha;
                best = std::move(dual);
            }
        }
        if (!std::isfinite(smallestError)) {
            return std::unexpected(Error(ErrorCode::InvalidArgument, std::format("fold {} has no finite leave-one-out error", fold)));
        }

        std::size_t correct = 0;
        for (const std::size_t t : test) {
            std::size_t winner = 0;
            double highestScore = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < targets; ++k) {
                double score = yMean[k];
                for (std::size_t i = 0; i < n; ++i) {
                    score += products[t, train[i]] * best[i, k];
                }
                if (targets == 1) {
                    winner = score > 0.0 ? 1 : 0;
                } else if (score > highestScore) {
                    highestScore = score;
                    winner = k;
                }
            }
            result.predicted[t] = classes[winner];
            correct += classes[winner] == labels[t] ? 1 : 0;
        }
        result.accuracy.push_back(static_cast<double>(correct) / static_cast<double>(test.size()));
        result.alphas.push_back(bestAlpha);
    }
    return result;
}
