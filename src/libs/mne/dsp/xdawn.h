//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     xdawn.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.1.0
 * @date     March 2026
 * @brief    Declaration of the Xdawn class for event-related response enhancement.
 *
 * xDAWN estimates spatial filters that maximise the signal-to-noise ratio of a target
 * event-related response. The implementation here operates on epoched data and follows the
 * standard generalised-eigenvalue formulation using a target evoked covariance and a
 * residual-noise covariance estimated from class-wise residual epochs.
 */

#ifndef XDAWN_DSP_H
#define XDAWN_DSP_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "dsp_global.h"
#include <mne/math/matrix.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <span>
#include <vector>

//=============================================================================================================
// FORWARD DECLARATIONS
//=============================================================================================================

namespace mne
{
struct EpochData;
}

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief Event-related response enhancement with xDAWN spatial filtering, using class-residual noise covariance. Fitted by fit(),
 * then holding the filters, patterns and covariances, and applied with apply(), denoise() and denoiseEpochs().
 *
 * @snippet ex_dsp_preprocessing/main.cpp xdawn_fit
 */
class DSPSHARED_EXPORT Xdawn
{
public:
    //=========================================================================================================
    /**
     * Fit xDAWN spatial filters for a target event code.
     *
     * Excludes both automatic and manual rejections. Accepted epochs must share a time grid. The target signal covariance is estimated from the
     * average of epochs whose EpochData::event equals @p targetEvent. The noise covariance
     * is estimated from residuals around the class-wise average for each event type.
     *
     * @param[in] epochs         Input epochs.
     * @param[in] targetEvent    Event code whose ERP/ERF should be enhanced.
     * @param[in] nComponents    Number of xDAWN components to retain.
     * @param[in] dReg           Relative diagonal regularisation added to the noise covariance.
     *
     * @return The fitted Xdawn with filters, patterns, and covariances. Check bValid before use.
     * @since 3.0.0
     */
    static Xdawn fit(std::span<const mne::EpochData> epochs,
                     int targetEvent = 1,
                     int nComponents = 2,
                     double dReg = 1e-6);

    //=========================================================================================================
    /**
     * Fit the same residual-noise estimator directly from accepted, aligned sensor trials.
     * The generalized eigenvectors have unit variance in the regularized noise covariance.
     *
     * @param[in] epochs       Finite channels by samples matrices in the same sensor order and time grid.
     * @param[in] events       One event code per trial.
     * @param[in] targetEvent  Event whose evoked response to enhance.
     * @param[in] nComponents  Positive number of components, capped at the channel count.
     * @param[in] dReg         Nonnegative diagonal loading relative to mean sensor noise power.
     * @return Decomposition with bValid false for invalid input or unidentifiable noise.
     * @since 3.0.0
     */
    static Xdawn fit(std::span<const MatrixView<const double>> epochs, VectorView<const int> events,
                     int targetEvent = 1, int nComponents = 2, double dReg = 1e-6);

    //=========================================================================================================
    /**
     * Project one epoch into xDAWN component space.
     *
     * @param[in] matEpoch   Epoch data (n_channels x n_samples).
     *
     * @return Component activations (n_components x n_samples).
     * @since 3.0.0
     */
    Matrix<double> apply(MatrixView<const double> matEpoch) const;

    //=========================================================================================================
    /**
     * Reconstruct one epoch from the first @p nComponents xDAWN components.
     *
     * If @p nComponents <= 0 or exceeds the fitted dimensionality, all fitted components are used.
     *
     * @param[in] matEpoch      Epoch data (n_channels x n_samples).
     * @param[in] nComponents   Number of leading xDAWN components to keep.
     *
     * @return Denoised epoch (n_channels x n_samples).
     * @since 3.0.0
     */
    Matrix<double> denoise(MatrixView<const double> matEpoch,
                           int nComponents = -1) const;

    //=========================================================================================================
    /**
     * Apply denoise() to all epochs in the vector, preserving metadata.
     *
     * @param[in] epochs         Input epochs.
     * @param[in] nComponents    Number of leading xDAWN components to keep.
     *
     * @return Copy of the input epochs with denoised epoch matrices.
     * @since 3.0.0
     */
    std::vector<mne::EpochData> denoiseEpochs(std::vector<mne::EpochData> epochs,
                                              int nComponents = -1) const;

    //=========================================================================================================
    // Results of fit()

    Matrix<double> matFilters;      /**< Spatial filters W (n_channels x n_components). */
    Matrix<double> matPatterns;     /**< Spatial patterns A (n_channels x n_components). */
    Matrix<double> matSignalCov;    /**< Target-evoked covariance (n_channels x n_channels). */
    Matrix<double> matNoiseCov;     /**< Residual-noise covariance (n_channels x n_channels). */
    Matrix<double> matTargetEvoked; /**< Average target evoked response (n_channels x n_samples). */
    Vector<double> vecEigenvalues;  /**< Selected generalized eigenvalues, largest first. @since 3.0.0 */
    int iTargetEvent = 1;           /**< Event code used as the target class. */
    bool bValid = false;            /**< True if fit() produced a usable decomposition. */
};

//=============================================================================================================
/**
 * The xDAWN filters of every class, as MNE-Python's mne.decoding.XdawnTransformer holds them (read and written by
 * read_xdawn_transformer() and write_xdawn_transformer()): per class an Xdawn with all its components (one per
 * column of matFilters and matPatterns, in MNE-Python's order) and iTargetEvent the class label.
 *
 * @brief xDAWN of several classes, as an MNE-Python XdawnTransformer.
 *
 * @snippet ex_dsp_preprocessing/main.cpp xdawn_transformer_files
 *
 * @since 3.0.0
 */
struct DSPSHARED_EXPORT XdawnTransformer
{
    /**
     * Projects one epoch onto the first nComponents components of each class, class after class (the transform of
     * MNE-Python's XdawnTransformer).
     *
     * @param[in] matEpoch   Epoch data (n_channels x n_samples).
     *
     * @return The components (n_classes * nComponents x n_samples).
     * @since 3.0.0
     */
    Matrix<double> transform(MatrixView<const double> matEpoch) const;

    std::vector<Xdawn> classXdawns; /**< The xDAWN of each class, with all components. */
    int nComponents = 2;            /**< The components of each class that transform() keeps. */
    Matrix<double> matEigenvalues;  /**< Generalized eigenvalues, one row per class (MNE-Python's evals_). */
    Vector<double> vecClasses;      /**< The class labels (MNE-Python's classes_). */
};

} // namespace mne

#endif // XDAWN_DSP_H
