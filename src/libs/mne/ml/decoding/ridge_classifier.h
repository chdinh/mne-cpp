//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2027 MNE-CPP Authors
 *
 * @file     ridge_classifier.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    Cross-validated ridge classifier for many features of few trials.
 *
 * The decoder of the eeg_meg_decoding tutorial of the Universal Brain Model: every token of a trial is a feature, so a
 * trial has up to 10^5 of them and there are a few hundred trials. The fit therefore works on the trials x trials
 * products and never holds the standardized features as a whole.
 */

#ifndef ML_DECODING_RIDGE_CLASSIFIER_H
#define ML_DECODING_RIDGE_CLASSIFIER_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/error.h>
#include <mne/math/matrix.h>
#include <mne/ml/ml_global.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <span>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief How well a classifier predicts trials it was not fitted on.
 *
 * @snippet ex_decoding/main.cpp ridge_cross_validation
 *
 * @since 3.0.0
 */
struct MLSHARED_EXPORT CrossValidation
{
    std::vector<int> predicted;   /**< The label predicted for each trial, by the fit without its fold. */
    std::vector<double> accuracy; /**< The share of correct predictions of each fold, 0 to 1. */
    std::vector<double> alphas;   /**< The penalty chosen in each fold, from its training trials alone. */

    /** @return The mean accuracy of the folds. */
    [[nodiscard]] double mean() const;

    /** @return The standard deviation of the accuracy over the folds, as numpy.std(). */
    [[nodiscard]] double standard_deviation() const;
};

//=============================================================================================================
/**
 * Divides trials into folds with the same share of each label, as scikit-learn's
 * StratifiedKFold(folds, shuffle=True, random_state=seed).
 *
 * @param[in] labels   The label of each trial.
 * @param[in] folds    The number of folds, at least 2; each label needs as many trials.
 * @param[in] seed     The seed of the shuffle.
 *
 * @return The fold (0 to folds - 1) that tests each trial, or why there is no such division.
 *
 * @since 3.0.0
 */
[[nodiscard]] MLSHARED_EXPORT Expected<std::vector<int>> stratified_folds(std::span<const int> labels, int folds, std::uint32_t seed);

//=============================================================================================================
/**
 * Predicts every trial by a ridge classifier fitted on the other folds, as scikit-learn's
 * cross_val_predict(make_pipeline(StandardScaler(), RidgeClassifierCV(alphas)), features, labels). Mean and standard
 * deviation of the features and the penalty come from the training trials alone; the penalty is the one with the
 * smallest squared leave-one-out error.
 *
 * @param[in] features   Trials x features, finite.
 * @param[in] labels     The label of each trial.
 * @param[in] folds      The fold that tests each trial: stratified_folds(), or groups such as recording runs.
 * @param[in] alphas     The penalties to choose from, positive; the first wins a tie.
 *
 * @return The predictions, or why they cannot be made.
 *
 * @since 3.0.0
 */
[[nodiscard]] MLSHARED_EXPORT Expected<CrossValidation> cross_validate_ridge_classifier(MatrixView<const float> features,
                                                                                        std::span<const int> labels,
                                                                                        std::span<const int> folds,
                                                                                        std::span<const double> alphas);

} // namespace mne

#endif // ML_DECODING_RIDGE_CLASSIFIER_H
