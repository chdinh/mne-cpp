//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2017-2026 MNE-CPP Authors
 *
 * @file     transform_set.h
 * @author   Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     April 2017
 * @brief    The MNE-C transform chain from MEG head coordinates to MNI and FreeSurfer Talairach coordinates.
 *
 * C++ peer of the MNE-C @c coordTransSet that @c mne_analyze uses to report a picked
 * location in head, MRI, MNI and Talairach coordinates and that @c mne_collect_transforms
 * gathers into one file; @ref mne::TransformSet::headToMni matches
 * @c mne.head_to_mni.
 */

#ifndef CORE_TRANSFORM_SET_H
#define CORE_TRANSFORM_SET_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "core_global.h"
#include "transform.h"
#include <mne/math/math_global.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief The chain of transforms from MEG head coordinates to MNI and FreeSurfer Talairach coordinates.
 *
 * Head -> surface RAS (the FreeSurfer MRI frame) comes from the coregistration, surface RAS -> scanner
 * RAS from the centre (c_ras) of the subject's MRI, scanner RAS -> MNI Talairach from
 * @c mri/transforms/talairach.xfm, and MNI -> FreeSurfer Talairach from the fixed Brett
 * approximations MNE-C uses (one matrix above and one below the AC-PC plane). Empty
 * transforms mark links that are not known. Include @c mne/math/math.h for the owning matrices
 * returned by headToMni() and mniToTalairach().
 *
 * @snippet ex_core_api/main.cpp fiff_coord_trans_set_usage
 */
class CORESHARED_EXPORT TransformSet
{
public:
    //=========================================================================================================
    /**
     * Sets the RAS -> MNI transform and the two MNI -> FreeSurfer Talairach transforms (MNE-C
     * mne_mri_add_talairach_transforms).
     *
     * @param[in] rasMni     The scanner RAS -> MNI Talairach transform, as read_mni_transform() reads it from a
     *                       @c talairach.xfm file.
     *
     * @return False, and the set unchanged, if @p rasMni is empty or does not map scanner RAS to MNI305.
     */
    bool addTalairach(const Transform& rasMni);

    //=========================================================================================================
    /**
     * Takes a transform that is a link of the chain, inverted if it goes the other way, in place of the one in
     * the set (MNE-C mne_collect_transforms).
     *
     * @param[in] t   The transform.
     *
     * @return The number of links it was taken for: 1, or 0 if it is no link of the chain.
     *
     * @since 3.0.0
     */
    int add(const Transform& t);

    //=========================================================================================================
    /**
     * @return Every non-empty transform of the chain, head -> MRI first.
     *
     * @since 3.0.0
     */
    std::vector<Transform> links() const;

    //=========================================================================================================
    /**
     * Maps MEG head coordinates to MNI Talairach coordinates, as @c mne.head_to_mni does.
     *
     * @param[in] rr     Head coordinates in metres, one point per row, columns x, y, z.
     *
     * @return MNI305 coordinates in metres in the same row order, or a 0 × 3 matrix for an invalid shape or chain.
     * @since 3.0.0
     */
    [[nodiscard]] Matrix<float> headToMni(MatrixView<const float> rr) const;

    //=========================================================================================================
    /**
     * @return The transform headToMni() applies, from MEG head (FIFFV_COORD_HEAD) to MNI Talairach
     *         (FIFFV_MNE_COORD_MNI_TAL, MNI305) coordinates, as one affine transform; empty if a link of the chain
     *         is missing or has the wrong frames.
     *
     * @since 3.0.0
     */
    Transform headToMniTransform() const;

    //=========================================================================================================
    /**
     * Maps MNI Talairach coordinates to FreeSurfer Talairach coordinates, using the transform
     * for points above or below the AC-PC plane (MNI z > 0 or not).
     *
     * @param[in] rr     MNI305 coordinates in metres, one point per row, columns x, y, z.
     *
     * @return FreeSurfer Talairach coordinates in metres in the same row order, or a 0 × 3 matrix for an invalid shape or chain.
     * @since 3.0.0
     */
    [[nodiscard]] Matrix<float> mniToTalairach(MatrixView<const float> rr) const;

    Transform head_surf_RAS_t;   /**< Transform from MEG head coordinates to surface RAS. */
    Transform surf_RAS_RAS_t;    /**< Transform from surface RAS to RAS (nonzero origin) coordinates. */
    Transform RAS_MNI_tal_t;     /**< Transform from RAS (nonzero origin) to MNI Talairach coordinates. */
    Transform MNI_tal_tal_gtz_t; /**< Transform MNI Talairach to FreeSurfer Talairach coordinates (z > 0). */
    Transform MNI_tal_tal_ltz_t; /**< Transform MNI Talairach to FreeSurfer Talairach coordinates (z ≤ 0). */
};

} // namespace mne

#endif // CORE_TRANSFORM_SET_H
