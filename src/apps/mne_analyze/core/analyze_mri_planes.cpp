//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     analyze_mri_planes.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    AnalyzeMriPlanes: anatomically oriented planes of an MRI volume.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "analyze_mri_planes.h"

#include <mne/math/math.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Geometry>
#include <Eigen/LU>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

AnalyzeMriPlanes::AnalyzeMriPlanes(std::shared_ptr<const MRIVolume> volume)
: m_volume(std::move(volume))
{
    if (!m_volume || !m_volume->isValid()) {
        return;
    }
    m_width = m_volume->width;
    m_height = m_volume->height;
    m_depth = m_volume->depth;
    const std::vector<float> voxels = m_volume->voxelDataAsFloat();
    const std::size_t count = static_cast<std::size_t>(m_width) * static_cast<std::size_t>(m_height) * static_cast<std::size_t>(m_depth);
    if (voxels.size() < count) {
        m_width = m_height = m_depth = 0;
        return;
    }
    // White at the 99.5th percentile of the voxels above zero, so a few bright voxels do not darken the brain
    std::vector<float> positive;
    positive.reserve(count / 4);
    for (std::size_t i = 0; i < count; i += 7) {
        if (voxels[i] > 0.0f) {
            positive.push_back(voxels[i]);
        }
    }
    float white = 1.0f;
    if (!positive.empty()) {
        const auto at = positive.begin() + static_cast<std::ptrdiff_t>(0.995 * static_cast<double>(positive.size() - 1));
        std::nth_element(positive.begin(), at, positive.end());
        white = std::max(*at, 1e-6f);
    }
    m_grey.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        m_grey[i] = static_cast<std::uint8_t>(std::clamp(voxels[i] / white * 255.0f, 0.0f, 255.0f));
    }
    // The readers refuse volumes without a voxel size, so the transform has an inverse
    const Transform3D<double> rasToVoxel = inverse(matrix_cast<double>(m_volume->computeVox2RasTkr())).value_or(identity_transform<double>());
    m_rasToVoxel = Eigen::Map<const Eigen::Matrix4d>(rasToVoxel.data());
    const double extent = std::max({m_width * m_volume->xsize, m_height * m_volume->ysize, m_depth * m_volume->zsize});
    m_halfSize = extent / 2000.0;
}

//=============================================================================================================

bool AnalyzeMriPlanes::valid() const
{
    return !m_grey.empty();
}

//=============================================================================================================

Eigen::Vector3d AnalyzeMriPlanes::point_at(Plane plane, const Eigen::Vector3d& point, double u, double v) const
{
    const double across = (2.0 * u - 1.0) * m_halfSize;
    const double up = (1.0 - 2.0 * v) * m_halfSize;
    switch (plane) {
        case Plane::Axial:
            return {across, up, point.z()};
        case Plane::Coronal:
            return {across, point.y(), up};
        case Plane::Sagittal:
            return {point.x(), -across, up};
    }
    return point;
}

//=============================================================================================================

Eigen::Vector2d AnalyzeMriPlanes::image_position(Plane plane, const Eigen::Vector3d& point) const
{
    double across = 0.0;
    double up = 0.0;
    switch (plane) {
        case Plane::Axial:
            across = point.x();
            up = point.y();
            break;
        case Plane::Coronal:
            across = point.x();
            up = point.z();
            break;
        case Plane::Sagittal:
            across = -point.y();
            up = point.z();
            break;
    }
    return {(across / m_halfSize + 1.0) / 2.0, (1.0 - up / m_halfSize) / 2.0};
}

//=============================================================================================================

std::optional<Eigen::Vector3i> AnalyzeMriPlanes::voxel_of(const Eigen::Vector3d& point) const
{
    if (!valid()) {
        return std::nullopt;
    }
    const Eigen::Vector4d voxel = m_rasToVoxel * point.homogeneous();
    const Eigen::Vector3i index(static_cast<int>(std::lround(voxel.x())), static_cast<int>(std::lround(voxel.y())), static_cast<int>(std::lround(voxel.z())));
    if (index.x() < 0 || index.y() < 0 || index.z() < 0 || index.x() >= m_width || index.y() >= m_height || index.z() >= m_depth) {
        return std::nullopt;
    }
    return index;
}

//=============================================================================================================

std::optional<std::uint8_t> AnalyzeMriPlanes::grey_at(const Eigen::Vector3d& point) const
{
    const std::optional<Eigen::Vector3i> voxel = voxel_of(point);
    if (!voxel) {
        return std::nullopt;
    }
    const std::size_t index = static_cast<std::size_t>(voxel->x()) + static_cast<std::size_t>(m_width) * (static_cast<std::size_t>(voxel->y()) + static_cast<std::size_t>(m_height) * static_cast<std::size_t>(voxel->z()));
    return m_grey[index];
}

//=============================================================================================================

AnalyzeMriPlanes::Slice AnalyzeMriPlanes::sample(Plane plane, const Eigen::Vector3d& point, int size) const
{
    Slice slice;
    if (!valid() || size <= 0) {
        return slice;
    }
    slice.size = size;
    slice.grey.assign(static_cast<std::size_t>(size) * static_cast<std::size_t>(size), 0);
    for (int row = 0; row < size; ++row) {
        for (int col = 0; col < size; ++col) {
            const Eigen::Vector3d ras = point_at(plane, point, (col + 0.5) / size, (row + 0.5) / size);
            if (const std::optional<std::uint8_t> grey = grey_at(ras)) {
                slice.grey[static_cast<std::size_t>(row) * static_cast<std::size_t>(size) + static_cast<std::size_t>(col)] = *grey;
            }
        }
    }
    return slice;
}

//=============================================================================================================

std::string_view AnalyzeMriPlanes::name(Plane plane)
{
    switch (plane) {
        case Plane::Axial:
            return "Axial";
        case Plane::Coronal:
            return "Coronal";
        case Plane::Sagittal:
            return "Sagittal";
    }
    return "";
}
