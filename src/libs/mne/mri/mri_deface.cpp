//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     mri_deface.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Definition of deface_mri().
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "mri_deface.h"

#include "mri_volume.h"

#include <mne/base/error.h>
#include <mne/math/geometry.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <numbers>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

Expected<std::vector<float>> mne::deface_mri(const MRIVolume& image, const std::array<Vec3<double>, 3>& landmarks, int offset, double theta)
{
    if (!(theta >= 0.0 && theta < 90.0)) {
        return std::unexpected(Error(ErrorCode::InvalidArgument, std::format("deface_mri: theta should be between 0 and 90 degrees, not {}", theta)));
    }
    std::vector<float> voxels = image.voxelDataAsFloat();
    if (voxels.empty()) {
        return std::unexpected(Error(ErrorCode::InvalidArgument, "deface_mri: the image has no voxels"));
    }
    // The axes of the voxels in RAS (mm); where the image lies in space does not matter, only its axes
    const auto axis = [](const Vec3<float>& direction, float size) {
        return Vec3<double>{static_cast<double>(direction[0]) * static_cast<double>(size), static_cast<double>(direction[1]) * static_cast<double>(size), static_cast<double>(direction[2]) * static_cast<double>(size)};
    };
    const Vec3<double> x = axis(image.x_ras, image.xsize);
    const Vec3<double> y = axis(image.y_ras, image.ysize);
    const Vec3<double> z = axis(image.z_ras, image.zsize);
    const Vec3<double>& nasion = landmarks[1];
    // Centred on the nasion moved by the offset, rotated about x by theta - 90 degrees: in front of the plane is z < 0
    const double angle = -std::numbers::pi / 2.0 + theta * std::numbers::pi / 180.0;
    const Vec3<double> tilted{0.0, std::sin(angle), std::cos(angle)};
    const Vec3<double> normal{dot(tilted, x), dot(tilted, y), dot(tilted, z)};
    const double shift = dot(normal, nasion) + tilted[1] * offset;
    const int nx = image.dimX();
    const int ny = image.dimY();
    const int nz = image.dimZ();
    std::size_t index = 0;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i, ++index) {
                if (normal[0] * i + normal[1] * j + normal[2] * k - shift < 0.0) {
                    voxels[index] = 0.0f;
                }
            }
        }
    }
    return voxels;
}
