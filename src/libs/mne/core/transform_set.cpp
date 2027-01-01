//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2017-2026 MNE-CPP Authors
 *
 * @file     transform_set.cpp
 * @author   Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     April 2017
 * @brief    Implementation of @ref mne::TransformSet: reading the Talairach @c .xfm file,
 *           collecting the chain from FIFF files and mapping head coordinates to MNI and Talairach.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "transform_set.h"

#include "constants.h"
#include <mne/math/matrix.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{

Transform brett_transform(int to, float yz, float zz)
{
    auto t = Transform::identity(FIFFV_MNE_COORD_MNI_TAL, to);
    matrix_view(t.trans)[0, 0] = 0.99f;
    matrix_view(t.trans)[1, 1] = 0.9688f;
    matrix_view(t.trans)[1, 2] = yz;
    matrix_view(t.trans)[2, 1] = -0.0485f;
    matrix_view(t.trans)[2, 2] = zz;
    Transform::add_inverse(t);
    return t;
}

Matrix<float> map_points(MatrixView<const float> rr, const auto& transform_for_z)
{
    Matrix<float> result(rr.extent(0), 3);
    for (std::size_t i = 0; i < rr.extent(0); ++i) {
        const float x = rr[i, 0];
        const float y = rr[i, 1];
        const float z = rr[i, 2];
        const Vec3<float> mapped = transform_point(transform_for_z(z).trans, {x, y, z});
        for (std::size_t axis = 0; axis < 3; ++axis) {
            result[i, axis] = mapped[axis];
        }
    }
    return result;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

bool TransformSet::addTalairach(const mne::Transform& rasMni)
{
    if (rasMni.from != FIFFV_MNE_COORD_RAS || rasMni.to != FIFFV_MNE_COORD_MNI_TAL) {
        return false;
    }
    // M. Brett's MNI -> Talairach approximation, separately above and below the AC-PC plane.
    RAS_MNI_tal_t = rasMni;
    MNI_tal_tal_gtz_t = brett_transform(FIFFV_MNE_COORD_FS_TAL_GTZ, 0.046f, 0.9189f);
    MNI_tal_tal_ltz_t = brett_transform(FIFFV_MNE_COORD_FS_TAL_LTZ, 0.042f, 0.839f);
    return true;
}

//=============================================================================================================

int TransformSet::add(const mne::Transform& t)
{
    const struct
    {
        int from;
        int to;
        mne::Transform TransformSet::* member;
    } links[] = {
        {FIFFV_COORD_HEAD, FIFFV_COORD_MRI, &TransformSet::head_surf_RAS_t},
        {FIFFV_COORD_MRI, FIFFV_MNE_COORD_RAS, &TransformSet::surf_RAS_RAS_t},
        {FIFFV_MNE_COORD_RAS, FIFFV_MNE_COORD_MNI_TAL, &TransformSet::RAS_MNI_tal_t},
        {FIFFV_MNE_COORD_MNI_TAL, FIFFV_MNE_COORD_FS_TAL_GTZ, &TransformSet::MNI_tal_tal_gtz_t},
        {FIFFV_MNE_COORD_MNI_TAL, FIFFV_MNE_COORD_FS_TAL_LTZ, &TransformSet::MNI_tal_tal_ltz_t},
    };
    int count = 0;
    for (const auto& link : links) {
        if (t.from == link.from && t.to == link.to) {
            this->*link.member = t;
            ++count;
        } else if (t.from == link.to && t.to == link.from) {
            this->*link.member = t.inverted();
            ++count;
        }
    }
    return count;
}

//=============================================================================================================

std::vector<mne::Transform> TransformSet::links() const
{
    std::vector<mne::Transform> result;
    result.reserve(5);
    for (const mne::Transform* t : {&head_surf_RAS_t, &surf_RAS_RAS_t, &RAS_MNI_tal_t, &MNI_tal_tal_gtz_t, &MNI_tal_tal_ltz_t}) {
        if (!t->empty()) {
            result.push_back(*t);
        }
    }
    return result;
}

//=============================================================================================================

Matrix<float> TransformSet::headToMni(MatrixView<const float> rr) const
{
    const auto transform = headToMniTransform();
    if (rr.extent(1) != 3 || transform.empty()) {
        return Matrix<float>(0, 3);
    }
    return map_points(rr, [&](float) -> const Transform& { return transform; });
}

//=============================================================================================================

mne::Transform TransformSet::headToMniTransform() const
{
    if (head_surf_RAS_t.from != FIFFV_COORD_HEAD || head_surf_RAS_t.to != FIFFV_COORD_MRI ||
        surf_RAS_RAS_t.from != FIFFV_COORD_MRI || surf_RAS_RAS_t.to != FIFFV_MNE_COORD_RAS ||
        RAS_MNI_tal_t.from != FIFFV_MNE_COORD_RAS || RAS_MNI_tal_t.to != FIFFV_MNE_COORD_MNI_TAL) {
        return {};
    }
    const auto mriToMni = Transform::combine(FIFFV_COORD_MRI, FIFFV_MNE_COORD_MNI_TAL, surf_RAS_RAS_t, RAS_MNI_tal_t);
    return Transform::combine(FIFFV_COORD_HEAD, FIFFV_MNE_COORD_MNI_TAL, head_surf_RAS_t, mriToMni);
}

//=============================================================================================================

Matrix<float> TransformSet::mniToTalairach(MatrixView<const float> rr) const
{
    if (rr.extent(1) != 3 || MNI_tal_tal_gtz_t.from != FIFFV_MNE_COORD_MNI_TAL || MNI_tal_tal_gtz_t.to != FIFFV_MNE_COORD_FS_TAL_GTZ ||
        MNI_tal_tal_ltz_t.from != FIFFV_MNE_COORD_MNI_TAL || MNI_tal_tal_ltz_t.to != FIFFV_MNE_COORD_FS_TAL_LTZ) {
        return Matrix<float>(0, 3);
    }
    return map_points(rr, [&](float z) -> const Transform& { return z > 0.0f ? MNI_tal_tal_gtz_t : MNI_tal_tal_ltz_t; });
}
