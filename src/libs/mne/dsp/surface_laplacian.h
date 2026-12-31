//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     surface_laplacian.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Spherical-spline surface Laplacian (Current Source Density) for EEG.
 *
 * The surface Laplacian ∇²V approximates the radial current density at
 * the scalp and acts as a reference-free spatial high-pass filter:
 * it sharpens focal cortical sources, removes the smearing introduced by
 * volume conduction, and is largely insensitive to the choice of recording
 * reference. The implementation follows the spherical-spline interpolation
 * scheme of Perrin et al. (Electroenceph. Clin. Neurophysiol. 72, 1989)
 * with the order-@c m Legendre series of Perrin & Bertrand (1990), so the
 * spatial transform can be computed once by solving the regularized
 * kernel system and reused on aligned EEG trials.
 *
 * Smoothness is governed by the spline order @c m (typically 3 or 4) and
 * the diagonal regularisation λ; flexibility is the same as MNE-Python's
 * @c mne.preprocessing.compute_current_source_density.
 */

#ifndef SURFACE_LAPLACIAN_H
#define SURFACE_LAPLACIAN_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "dsp_global.h"
#include <mne/math/matrix.h>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief Surface Laplacian / Current Source Density (CSD) transformation, as
 * mne.preprocessing.compute_current_source_density: computed by compute(), then holding the transformed data and the
 * transformation matrix.
 *
 * Computes a reference-free spatial Laplacian of EEG data using spherical
 * spline interpolation (Perrin et al. 1989). This improves spatial resolution
 * by acting as a high-pass spatial filter that enhances local sources and
 * attenuates volume-conducted far-field activity.
 *
 * @snippet ex_dsp_preprocessing/main.cpp surface_laplacian_compute
 */
class DSPSHARED_EXPORT SurfaceLaplacian
{
public:
    //=========================================================================================================
    /**
     * Compute the surface Laplacian (CSD) transformation.
     *
     * @param[in] matInput          Finite EEG voltages (n_channels × n_times), in volts.
     * @param[in] matPositions      Electrode positions in 3D (n_channels × 3), in head coordinates in metres.
     * @param[in] dLambda2          Regularization in [0, 1) (default 1e-5).
     * @param[in] stiffness         Spline stiffness parameter (default 4).
     * @param[in] iNLegendreTerms   Number of Legendre terms to evaluate (default 50).
     * @param[in] dSphereRadius     Radius in metres. A nonpositive value fits the centre and radius to the electrodes.
     * @param[in] sphereCenter      Centre in head coordinates in metres when a radius is specified.
     * @return Transformed data in V/m² and the transform. Both are empty on invalid input.
     * @since 3.0.0
     */
    static SurfaceLaplacian compute(MatrixView<const double> matInput,
                                    MatrixView<const double> matPositions,
                                    double dLambda2 = 1e-5,
                                    double stiffness = 4,
                                    int iNLegendreTerms = 50,
                                    double dSphereRadius = -1.0,
                                    Vec3<double> sphereCenter = {});

    //=========================================================================================================
    /**
     * Compute only the CSD transformation matrix (without applying to data).
     *
     * A fitted sphere requires at least four noncoplanar electrode locations. To compare with
     * MNE-Python, pass the same head-frame centre and radius explicitly. This overload has
     * no device transform or separate digitized scalp points.
     *
     * @param[in] matPositions      Electrode positions in head coordinates in metres (n_channels × 3).
     * @param[in] dLambda2          Regularization in [0, 1) (default 1e-5).
     * @param[in] stiffness         Spline stiffness parameter (default 4).
     * @param[in] iNLegendreTerms   Number of Legendre terms (default 50).
     * @param[in] dSphereRadius     Radius in metres. A nonpositive value fits the centre and radius to the electrodes.
     * @param[in] sphereCenter      Centre in head coordinates in metres when a radius is specified.
     * @return Transformation matrix in m⁻² (n_channels × n_channels), empty on invalid geometry or parameters.
     * @since 3.0.0
     */
    static Matrix<double> computeTransform(MatrixView<const double> matPositions,
                                           double dLambda2 = 1e-5,
                                           double stiffness = 4,
                                           int iNLegendreTerms = 50,
                                           double dSphereRadius = -1.0,
                                           Vec3<double> sphereCenter = {});

    //=========================================================================================================
    // Results of compute()

    Matrix<double> matData;      ///< Transformed data (n_eeg_channels × n_times)
    Matrix<double> matTransform; ///< CSD transformation matrix (n_eeg × n_eeg)
};

} // namespace mne

#endif // SURFACE_LAPLACIAN_H
