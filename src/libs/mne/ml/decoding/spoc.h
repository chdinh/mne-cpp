//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     spoc.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Source Power Comodulation (SPoC) for regressing continuous targets onto narrowband M/EEG power.
 *
 * SPoC is the regression analogue of CSP: instead of two class
 * covariances it solves the generalised eigenproblem
 * @f$\Sigma_z w = \lambda \Sigma w@f$ where @f$\Sigma@f$ is the
 * trial-averaged covariance of band-passed epochs and @f$\Sigma_z@f$ is
 * the same covariance weighted (and centred) by the per-trial target
 * variable @f$z@f$. The leading eigenvector therefore extracts a
 * spatial filter whose epoch-wise band-power envelope maximally
 * covaries with the external regressor, which can be a behavioural
 * score, a stimulus parameter, a haemodynamic signal recorded in
 * parallel, or any other continuous label. The method was introduced
 * by Dähne, Meinecke, Haufe, Höhne, Tangermann, Müller & Nikulin,
 * *SPoC: a novel framework for relating the amplitude of neuronal
 * oscillations to behaviorally relevant parameters*, NeuroImage 86,
 * 2014.
 *
 * @ref mne::SPoC mirrors @c mne.decoding.SPoC and reuses the same
 * @c fit / @c transform / @c fitTransform scikit-learn pattern as
 * @ref mne::CSP, including the @c AveragePower vs @c CspSpace
 * @c TransformMode switch and the optional log / z-score normalisation
 * of the band-power features. Inputs are expected to be already
 * band-passed (SPoC has no spectral component of its own) and the
 * target vector must be aligned one-to-one with the epoch list.
 */

#ifndef ML_DECODING_SPOC_H
#define ML_DECODING_SPOC_H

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
 * @brief Source Power Comodulation decoder for continuous-target regression on band-power.
 *
 * Finds spatial filters whose trial power covaries with a continuous
 * target. The generalized eigenproblem uses the mean trial covariance
 * @f$C@f$ and its counterpart weighted by standardized targets. Filters
 * are ordered by absolute eigenvalue. For each filter @f$w@f$ the
 * corresponding activation pattern is @f$Cw/(w^T Cw)@f$.
 * Plot these patterns to interpret sensor topographies (Haufe et al.
 * 2014). Locating cortical generators requires a source model.
 *
 * After @ref fit the decoder behaves as a deterministic feature
 * extractor. @c AveragePower returns one (optionally log- or
 * z-scored) band-power value per component and epoch, which plugs
 * directly into a linear regressor; @c CspSpace returns the time-
 * resolved filtered signal, useful when the downstream model consumes
 * envelopes or instantaneous phase. Inputs must be epoched and already
 * filtered in the relevant frequency band; the target vector @f$z@f$
 * is a real-valued vector of length @c n_epochs.
 *
 * @see mne_ml, @c mne.decoding.SPoC
 *
 * @snippet ex_decoding/main.cpp spoc_fit_transform
 */
class MLSHARED_EXPORT SPoC
{
public:
    //=========================================================================================================
    /**
     * Transform mode for the SPoC output.
     */
    enum class TransformMode
    {
        AveragePower, /**< Return average band power per component. */
        CspSpace      /**< Return data projected into SPoC space. */
    };

    //=========================================================================================================
    /**
     * Constructs a SPoC decoder.
     *
     * @param[in] nComponents     Number of components. Default: 4.
     * @param[in] transformInto   Feature extraction mode. Default: AveragePower.
     * @param[in] useLog          If true and transformInto == AveragePower, apply log transform.
     */
    explicit SPoC(int nComponents = 4,
                  TransformMode transformInto = TransformMode::AveragePower,
                  bool useLog = true);

    //=========================================================================================================
    /**
     * Fit SPoC from epoch data and a continuous target variable.
     *
     * @param[in] epochs  Vector of epoch matrices, each (n_channels × n_times).
     * @param[in] y       Continuous target variable (one value per epoch).
     * @since 3.0.0
     */
    void fit(std::span<const Matrix<double>> epochs,
             VectorView<const double> y);

    //=========================================================================================================
    /**
     * Transform epoch data using the fitted SPoC filters.
     *
     * @param[in] epochs  Vector of epoch matrices.
     * @return Feature matrix.
     * @since 3.0.0
     */
    Matrix<double> transform(std::span<const Matrix<double>> epochs) const;

    //=========================================================================================================
    /**
     * Fit and transform in one step.
     *
     * @param[in] epochs  Vector of epoch matrices, each (n_channels × n_times).
     * @param[in] y       Continuous target variable (one value per epoch).
     * @return Feature matrix: (n_epochs × n_components) band powers, or stacked (n_epochs·n_components × n_times) projections in CspSpace mode.
     * @since 3.0.0
     */
    Matrix<double> fitTransform(std::span<const Matrix<double>> epochs,
                                VectorView<const double> y);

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
     * @return Standard deviation of band power per component.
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
     * A SPoC fitted elsewhere, e.g. by MNE-Python (mne.decoding.SPoC, read by read_spoc()): its transform is then MNE-Python's.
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
     * @return The fitted SPoC.
     *
     * @since 3.0.0
     */
    static SPoC fromDecomposition(Matrix<double> filters, Matrix<double> patterns, Vector<double> mean, Vector<double> stddev, int nComponents, TransformMode transformInto, bool useLog);

    const Matrix<double>& allFilters() const;  /**< @return All filters, one per row (MNE-Python's filters_). @since 3.0.0 */
    const Matrix<double>& allPatterns() const; /**< @return All patterns, one per row (MNE-Python's patterns_). @since 3.0.0 */
    TransformMode transformMode() const;       /**< @return The output of transform(). @since 3.0.0 */
    bool usesLog() const;                      /**< @return Whether transform() takes the log of the band power. @since 3.0.0 */

private:
    int m_nComponents;
    TransformMode m_transformInto;
    bool m_useLog;

    Matrix<double> m_filters;
    Matrix<double> m_patterns;
    Vector<double> m_mean;
    Vector<double> m_std;
    Matrix<double> m_allFilters;  /**< All filters, one per row. */
    Matrix<double> m_allPatterns; /**< All patterns, one per row. */
    bool m_fitted = false;
};

} // namespace mne

#endif // ML_DECODING_SPOC_H
