//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     csp.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Common Spatial Patterns (CSP) for two-class discriminative spatial filtering of band-passed M/EEG.
 *
 * CSP finds spatial filters @f$w@f$ that maximise the variance of
 * narrow-band M/EEG for one class while simultaneously minimising it
 * for the other; equivalently, it diagonalises the per-class covariance
 * matrices @f$\Sigma_1@f$ and @f$\Sigma_2@f$ jointly via the
 * generalised eigenvalue problem
 * @f$\Sigma_1 w = \lambda (\Sigma_1 + \Sigma_2) w@f$. The components
 * with the largest and smallest eigenvalues carry the strongest
 * class-discriminative band-power and form the standard 2-class motor
 * imagery feature set used since Koles (1990) and popularised for BCI
 * by Blankertz, Tomioka, Lemm, Kawanabe & Müller, *Optimizing Spatial
 * Filters for Robust EEG Single-Trial Analysis*, IEEE Signal Processing
 * Magazine 25(1), 2008.
 *
 * @ref mne::CSP mirrors the public surface of @c mne.decoding.CSP
 * and solves the generalized eigenproblem using the native math library.
 * It provides the @c TransformMode switch
 * (@c AveragePower returns one log- or z-scored band-power feature per
 * component and epoch; @c CspSpace returns the time-resolved
 * projection), the closed-form @c inverseTransform back to sensor space
 * via the patterns matrix, and persistent @c mean / @c stddev vectors
 * for cross-session normalisation. Inputs are always epoched and
 * already band-passed in the discriminative frequency range — CSP itself
 * is purely spatial.
 */

#ifndef ML_DECODING_CSP_H
#define ML_DECODING_CSP_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/math/matrix.h>
#include <mne/ml/ml_global.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <span>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief Common Spatial Patterns decoder for two-class discriminative spatial filtering.
 *
 * Estimates the joint diagonaliser of two class-conditional covariance
 * matrices estimated from labelled, band-passed epochs and exposes the
 * top and bottom @c n_components eigenvectors as a bank of spatial
 * filters; the corresponding patterns (the columns of the pseudoinverse
 * of the filter matrix) describe the sensor-space activity that each
 * filter is sensitive to and are what should be plotted as topographies
 * for neurophysiological interpretation, as discussed by Haufe et al.
 * 2014. After @ref fit the class works as a deterministic feature
 * extractor: @ref transform reduces an epoch tensor either to one
 * log-power (or z-scored) value per component (@c AveragePower, the
 * standard input to an LDA / logistic-regression classifier) or to the
 * full time-resolved projection (@c CspSpace, useful for downstream
 * Riemannian or deep-learning stages).
 *
 * The implementation expects exactly two unique class labels in @c y
 * and epochs already restricted to the discriminative frequency band
 * (e.g.\ 8–30 Hz for sensorimotor rhythms); no regularisation is
 * applied to the covariance estimate, so callers should ensure enough
 * trials per class to avoid the ill-conditioned regime that motivates
 * the regularised variants of Lotte & Guan 2011. @ref inverseTransform
 * provides the closed-form back-projection of a power-feature vector
 * into sensor space, which is what the application layer uses to render
 * CSP topographies side-by-side with the discriminative scores.
 *
 * @see mne_ml, @c mne.decoding.CSP
 *
 * @snippet ex_decoding/main.cpp csp_fit_transform
 */
class MLSHARED_EXPORT CSP
{
public:
    //=========================================================================================================
    /**
     * Transform mode for the CSP output.
     */
    enum class TransformMode
    {
        AveragePower, /**< Return average band power per component (n_epochs × n_components). */
        CspSpace      /**< Return data projected into CSP space (n_epochs × n_components × n_times). */
    };

    //=========================================================================================================
    /**
     * Constructs a CSP decoder.
     *
     * @param[in] nComponents     Number of CSP components (split between classes). Default: 4.
     * @param[in] transformInto   Feature extraction mode. Default: AveragePower.
     * @param[in] useLog          If true (default) and transformInto == AveragePower, apply log transform;
     *                            otherwise z-score features using mean_ and std_.
     */
    explicit CSP(int nComponents = 4,
                 TransformMode transformInto = TransformMode::AveragePower,
                 bool useLog = true);

    //=========================================================================================================
    /**
     * Fit CSP from labelled epoch data (binary classification).
     *
     * @param[in] epochs  Vector of epoch matrices, each (n_channels × n_times).
     * @param[in] y       Class label for each epoch (must contain exactly 2 unique values).
     * @since 3.0.0
     */
    void fit(std::span<const Matrix<double>> epochs,
             VectorView<const int> y);

    //=========================================================================================================
    /**
     * Transform epoch data using the fitted CSP filters.
     *
     * When transformInto == AveragePower, returns (n_epochs × n_components)
     * with log-transformed or z-scored mean band power.
     *
     * When transformInto == CspSpace, returns a matrix where each
     * n_components rows correspond to one epoch's CSP-space projection.
     * The shape is (n_epochs * n_components, n_times).
     *
     * @param[in] epochs  Vector of epoch matrices, each (n_channels × n_times).
     * @return Feature matrix.
     * @since 3.0.0
     */
    Matrix<double> transform(std::span<const Matrix<double>> epochs) const;

    //=========================================================================================================
    /**
     * Fit and transform in one step.
     *
     * @param[in] epochs  Epoch data.
     * @param[in] y       Class labels.
     * @return Feature matrix (same as transform output).
     * @since 3.0.0
     */
    Matrix<double> fitTransform(std::span<const Matrix<double>> epochs,
                                VectorView<const int> y);

    //=========================================================================================================
    /**
     * Project CSP power features back to sensor space.
     *
     * Only valid when transformInto == AveragePower.
     *
     * @param[in] X  Feature matrix (n_epochs × n_components).
     * @return Sensor-space projection (n_epochs × n_channels × n_components).
     *         Stored as (n_epochs, n_channels * n_components) flattened.
     * @since 3.0.0
     */
    Matrix<double> inverseTransform(MatrixView<const double> X) const;

    //=========================================================================================================
    /**
     * @return Spatial filters (n_components × n_channels).
     * @since 3.0.0
     */
    const Matrix<double>& filters() const;

    //=========================================================================================================
    /**
     * @return Spatial patterns (n_channels × n_components).
     * @since 3.0.0
     */
    const Matrix<double>& patterns() const;

    //=========================================================================================================
    /**
     * @return Mean band power per component (computed during fit).
     * @since 3.0.0
     */
    const Vector<double>& mean() const;

    //=========================================================================================================
    /**
     * @return Standard deviation of band power per component (computed during fit).
     * @since 3.0.0
     */
    const Vector<double>& stddev() const;

    //=========================================================================================================
    /**
     * @return True if the model has been fitted.
     */
    bool isFitted() const;

    //=========================================================================================================
    /**
     * A CSP fitted elsewhere, e.g. by MNE-Python (mne.decoding.CSP, read by read_csp()): its transform is then MNE-Python's.
     *
     * @param[in] filters         All spatial filters, one per row, in MNE-Python's order (filters_); the first
     *                            @p nComponents transform.
     * @param[in] patterns        All spatial patterns, one per row (patterns_).
     * @param[in] mean            Mean band power per component (mean_; empty for CspSpace).
     * @param[in] stddev          Power standard deviation (std_) in squared signal units. Every positive
     *                            value is used; a zero deviation leaves the feature centered only.
     * @param[in] nComponents     The components that transform (n_components).
     * @param[in] transformInto   The output (transform_into).
     * @param[in] useLog          Log of the band power, else z-score (log; None in MNE-Python is true).
     *
     * @return The fitted CSP.
     *
     * @since 3.0.0
     */
    static CSP fromDecomposition(Matrix<double> filters, Matrix<double> patterns, Vector<double> mean, Vector<double> stddev, int nComponents, TransformMode transformInto, bool useLog);

    const Matrix<double>& allFilters() const;  /**< @return All filters, one per row (MNE-Python's filters_). @since 3.0.0 */
    const Matrix<double>& allPatterns() const; /**< @return All patterns, one per row (MNE-Python's patterns_). @since 3.0.0 */
    TransformMode transformMode() const;       /**< @return The output of transform(). @since 3.0.0 */
    bool usesLog() const;                      /**< @return Whether transform() takes the log of the band power. @since 3.0.0 */

private:
    int m_nComponents;
    TransformMode m_transformInto;
    bool m_useLog;

    Matrix<double> m_filters;     /**< Spatial filters (n_components × n_channels). */
    Matrix<double> m_patterns;    /**< Spatial patterns (n_channels × n_components). */
    Vector<double> m_mean;        /**< Mean band power per component. */
    Vector<double> m_std;         /**< Std dev band power per component. */
    Matrix<double> m_allFilters;  /**< All filters, one per row. */
    Matrix<double> m_allPatterns; /**< All patterns, one per row. */
    bool m_fitted = false;
};

} // namespace mne

#endif // ML_DECODING_CSP_H
