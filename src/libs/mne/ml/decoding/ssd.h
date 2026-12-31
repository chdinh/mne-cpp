//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     ssd.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Spatio-Spectral Decomposition (SSD) for noise-aware narrowband enhancement of continuous M/EEG.
 *
 * SSD extracts spatial filters that maximise variance in a narrow
 * signal band of interest while simultaneously minimising variance in
 * the broader reference band. It does so by solving the generalised
 * eigenvalue problem
 * @f$\Sigma_s w = \lambda \Sigma_n w@f$, where @f$\Sigma_s@f$ is the
 * covariance of the data band-passed to the signal band and
 * @f$\Sigma_n@f$ is the covariance of the data band-passed to the
 * surrounding reference band including the signal frequencies. The result is a small set of components with
 * the highest achievable signal-to-noise ratio for the band of
 * interest, which is what makes SSD the standard preprocessor for
 * narrowband oscillation studies (alpha, mu, beta peaks). The method
 * was introduced by Nikulin, Nolte & Curio, *A novel method for
 * reliable and fast extraction of neuronal EEG/MEG oscillations on the
 * basis of spatio-spectral decomposition*, NeuroImage 55, 2011.
 *
 * @ref mne::SSD accepts decompositions from @c mne.decoding.SSD and provides an explicit
 * @ref mne::SSD::apply "SSD::apply" method that reconstructs the sensor-space
 * signal from a chosen subset of components, providing a low-rank
 * denoised version of the input that the connectivity and inverse
 * pipelines can consume without re-filtering. The covariance of the
 * noise band is shrunk towards a scaled identity by @c regParam to keep
 * the GED well-conditioned in the typical high-channel-count / short-
 * recording regime. Bandpassing is performed internally with a zero-
 * phase windowed-sinc FIR (forward + reverse pass) so the same call
 * site works regardless of the upstream filtering history.
 */

#ifndef ML_DECODING_SSD_H
#define ML_DECODING_SSD_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/math/matrix.h>
#include <mne/ml/ml_global.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief Spatio-spectral decomposition for narrowband signal enhancement on continuous M/EEG.
 *
 * Computes the spatial filters that jointly maximise variance in the
 * caller-specified signal band and minimise it in the surrounding
 * reference band, returning the @c n_components leading components ranked
 * by signal-to-noise eigenvalue. The fit takes raw continuous data
 * (channels × samples), bandpasses it twice internally with a zero-
 * phase windowed-sinc FIR, builds the two covariance matrices, shrinks
 * the noise covariance towards a scaled identity by @c regParam to keep
 * the generalised eigenproblem well-conditioned, and stores the
 * resulting filters, patterns and eigenvalues. The eigenvalues are
 * directly interpretable as the per-component signal-band power gain
 * over the noise band and are the standard diagnostic for choosing the
 * effective rank of the decomposition.
 *
 * @ref transform applies the learned spatial filters to the input
 * without applying any additional temporal filtering, while
 * @ref apply performs the low-rank back-projection
 * @f$X_{\text{clean}} = A_{:,1:k} W_{1:k,:} X@f$ that yields a
 * sensor-space, denoised reconstruction with the oscillation of
 * interest preserved and the broadband background suppressed; this is
 * the call most downstream pipelines (connectivity, inverse modelling)
 * want when SSD is used purely as a preprocessor.
 *
 * @see mne_ml, @c mne.decoding.SSD
 *
 * @snippet ex_decoding/main.cpp ssd_fit_transform
 */
class MLSHARED_EXPORT SSD
{
public:
    //=========================================================================================================
    /**
     * Constructs an SSD decoder.
     *
     * @param[in] nComponents   Number of SSD components. Default: 6.
     * @param[in] regParam      Regularisation parameter for noise covariance. Default: 0.05.
     */
    explicit SSD(int nComponents = 6,
                 double regParam = 0.05);

    //=========================================================================================================
    /**
     * Fit SSD from finite continuous channel-by-time samples. The native fit uses
     * the entire surrounding reference band, including the signal frequencies.
     * The input is borrowed only during this call.
     * @since 3.0.0
     *
     * @param[in] data         Continuous data (n_channels × n_times).
     * @param[in] sfreq        Sampling frequency in Hz.
     * @param[in] signalLow    Lower edge of signal band (Hz).
     * @param[in] signalHigh   Upper edge of signal band (Hz).
     * @param[in] noiseLow     Lower edge of noise band (Hz).
     * @param[in] noiseHigh    Upper edge of noise band (Hz).
     */
    void fit(MatrixView<const double> data,
             double sfreq,
             double signalLow, double signalHigh,
             double noiseLow, double noiseHigh);

    //=========================================================================================================
    /**
     * Apply spatial filters to data.
     *
     * @param[in] data  Continuous data (n_channels × n_times).
     * @return Spatially projected data (n_components × n_times).
     * @since 3.0.0
     */
    Matrix<double> transform(MatrixView<const double> data) const;

    //=========================================================================================================
    /**
     * Fit and transform in one step.
     *
     * @param[in] data         Continuous data (n_channels × n_times).
     * @param[in] sfreq        Sampling frequency in Hz.
     * @param[in] signalLow    Lower edge of signal band (Hz).
     * @param[in] signalHigh   Upper edge of signal band (Hz).
     * @param[in] noiseLow     Lower edge of noise band (Hz).
     * @param[in] noiseHigh    Upper edge of noise band (Hz).
     * @return Spatially projected data (n_components × n_times).
     * @since 3.0.0
     */
    Matrix<double> fitTransform(MatrixView<const double> data,
                                double sfreq,
                                double signalLow, double signalHigh,
                                double noiseLow, double noiseHigh);

    //=========================================================================================================
    /**
     * Denoise data by low-rank factorisation.
     *
     * Reconstructs M/EEG signals from which the dynamics described by the
     * excluded components is subtracted.
     *
     * @param[in] data  Continuous data (n_channels × n_times).
     * @return Denoised data (n_channels × n_times).
     * @since 3.0.0
     */
    Matrix<double> apply(MatrixView<const double> data) const;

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
     * @return Eigenvalues (signal/noise power ratio).
     * @since 3.0.0
     */
    const Vector<double>& eigenvalues() const;

    //=========================================================================================================
    /**
     * @return True if the model has been fitted.
     */
    bool isFitted() const;

    //=========================================================================================================
    /**
     * An SSD fitted elsewhere, e.g. by MNE-Python (mne.decoding.SSD, read by read_ssd()): its transform and apply
     * are then MNE-Python's (without return_filtered).
     *
     * @param[in] filters       All spatial filters, one per row, in MNE-Python's order (filters_); the first
     *                          @p nComponents transform.
     * @param[in] patterns      All spatial patterns, one per row (patterns_).
     * @param[in] eigenvalues   The generalized eigenvalues (evals_).
     * @param[in] nComponents   The components that transform (n_components).
     * @param[in] bands         The sampling frequency, the signal band and the noise band (Hz), as fit() took them.
     *
     * @return The fitted SSD.
     *
     * @since 3.0.0
     */
    static SSD fromDecomposition(Matrix<double> filters, Matrix<double> patterns, Vector<double> eigenvalues, int nComponents, const std::array<double, 5>& bands);

    const Matrix<double>& allFilters() const;   /**< @return All filters, one per row (MNE-Python's filters_). @since 3.0.0 */
    const Matrix<double>& allPatterns() const;  /**< @return All patterns, one per row (MNE-Python's patterns_). @since 3.0.0 */
    const std::array<double, 5>& bands() const; /**< @return Sampling frequency, signal band, noise band (Hz). @since 3.0.0 */

private:
    int m_nComponents;
    double m_regParam;

    Matrix<double> m_filters;
    Matrix<double> m_patterns;
    Vector<double> m_eigenvalues;
    Matrix<double> m_allFilters;     /**< All filters, one per row. */
    Matrix<double> m_allPatterns;    /**< All patterns, one per row. */
    std::array<double, 5> m_bands{}; /**< Sampling frequency, signal band, noise band. */
    bool m_fitted = false;

    /**
     * Windowed-sinc FIR bandpass filter (zero-phase, forward+reverse).
     */
    static Matrix<double> bandpassFilter(MatrixView<const double> data,
                                         double sfreq,
                                         double lowFreq,
                                         double highFreq);
};

} // namespace mne

#endif // ML_DECODING_SSD_H
