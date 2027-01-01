//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     mri_slicer.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April 2026
 * @brief    Implementation of @ref mne::MRISlicer: per-orientation extraction with on-the-fly type promotion and per-volume normalisation.
 *
 * Implements the three jobs the header advertises: (1) pick the
 * right axis stride from the volume's @c (dimX, dimY, dimZ)
 * triple for the requested @ref SliceOrientation; (2) iterate
 * the voxel buffer in the on-disk type (UCHAR / SHORT / INT /
 * FLOAT) and promote to the normalised @ref mne::Matrix the
 * viewer consumes --- keeping the dispatch in one place so the
 * four code paths stay byte-for-byte consistent; (3) compose the
 * emitted @c sliceToRas as @c volume.voxToSurfRAS() *
 * orientationAffine so any surface, source estimate or fiducial
 * overlay placed in RAS lands in the right slice without
 * recomputing the volume geometry.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "mri_slicer.h"

#include "mri_volume.h"
#include <mne/math/geometry.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{

struct PlaneSpec
{
    int columnAxis;
    int rowAxis;
    int fixedAxis;
};

Vec3<float> anatomicalNormal(SliceOrientation orientation)
{
    switch (orientation) {
        case SliceOrientation::Axial:
            return Vec3<float>{0, 0, 1};
        case SliceOrientation::Coronal:
            return Vec3<float>{0, 1, 0};
        case SliceOrientation::Sagittal:
            return Vec3<float>{1, 0, 0};
    }
    return Vec3<float>{0, 0, 1};
}

Vec3<float> anatomicalColumnDirection(SliceOrientation orientation)
{
    switch (orientation) {
        case SliceOrientation::Axial:
            return Vec3<float>{1, 0, 0};
        case SliceOrientation::Coronal:
            return Vec3<float>{1, 0, 0};
        case SliceOrientation::Sagittal:
            return Vec3<float>{0, 1, 0};
    }
    return Vec3<float>{1, 0, 0};
}

Vec3<float> anatomicalRowDirection(SliceOrientation orientation)
{
    switch (orientation) {
        case SliceOrientation::Axial:
            return Vec3<float>{0, 1, 0};
        case SliceOrientation::Coronal:
            return Vec3<float>{0, 0, 1};
        case SliceOrientation::Sagittal:
            return Vec3<float>{0, 0, 1};
    }
    return Vec3<float>{0, 1, 0};
}

int bestVoxelAxisForDirection(const Transform3D<float>& vox2ras,
                              const Vec3<float>& target,
                              const std::array<bool, 3>& used)
{
    int bestAxis = 0;
    float bestScore = -1.0f;

    for (int axis = 0; axis < 3; ++axis) {
        if (used[axis]) {
            continue;
        }
        const Vec3<float> direction = transform_column(vox2ras, static_cast<std::size_t>(axis));
        const float length = norm(direction);
        const float score = std::abs(dot(direction, target)) / (length > 0.0f ? length : 1.0f);
        if (score > bestScore) {
            bestScore = score;
            bestAxis = axis;
        }
    }

    return bestAxis;
}

PlaneSpec planeSpecForOrientation(const Transform3D<float>& vox2ras,
                                  SliceOrientation orientation)
{
    std::array<bool, 3> used = {false, false, false};
    const int fixedAxis = bestVoxelAxisForDirection(vox2ras,
                                                    anatomicalNormal(orientation),
                                                    used);
    used[fixedAxis] = true;

    const int columnAxis = bestVoxelAxisForDirection(vox2ras,
                                                     anatomicalColumnDirection(orientation),
                                                     used);
    used[columnAxis] = true;

    const int rowAxis = bestVoxelAxisForDirection(vox2ras,
                                                  anatomicalRowDirection(orientation),
                                                  used);

    return {columnAxis, rowAxis, fixedAxis};
}

int axisDimension(const std::array<int, 3>& dims, int axis)
{
    return dims[static_cast<std::size_t>(axis)];
}

int flatIndex(int x, int y, int z, int dimX, int dimY)
{
    return x + dimX * (y + dimY * z);
}

} // anonymous namespace

//=============================================================================================================
// STATIC METHODS
//=============================================================================================================

MRISliceImage MRISlicer::extractSlice(
    const std::vector<float>& volData,
    const std::array<int, 3>& dims,
    const Transform3D<float>& vox2ras,
    SliceOrientation orientation,
    int sliceIndex)
{
    const int dimX = dims[0];
    const int dimY = dims[1];
    const PlaneSpec spec = planeSpecForOrientation(vox2ras, orientation);
    const int width = axisDimension(dims, spec.columnAxis);
    const int height = axisDimension(dims, spec.rowAxis);
    const int fixedDim = axisDimension(dims, spec.fixedAxis);

    sliceIndex = std::clamp(sliceIndex, 0, fixedDim - 1);

    MRISliceImage result;
    result.orientation = orientation;
    result.width = width;
    result.height = height;
    result.sliceIndex = sliceIndex;
    result.pixels = Matrix<float>(static_cast<std::size_t>(width), static_cast<std::size_t>(height));

    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            std::array<int, 3> voxel = {0, 0, 0};
            voxel[spec.columnAxis] = col;
            voxel[spec.rowAxis] = row;
            voxel[spec.fixedAxis] = sliceIndex;
            result.pixels[static_cast<std::size_t>(col), static_cast<std::size_t>(row)] = volData[static_cast<std::size_t>(flatIndex(voxel[0], voxel[1], voxel[2], dimX, dimY))];
        }
    }

    const auto column = [&vox2ras](int axis) {
        return transform_column(vox2ras, static_cast<std::size_t>(axis));
    };
    Vec3<float> origin{};
    origin[static_cast<std::size_t>(spec.fixedAxis)] = static_cast<float>(sliceIndex);
    result.sliceToRas = make_transform(column(spec.columnAxis), column(spec.rowAxis), column(spec.fixedAxis), transform_point(vox2ras, origin));

    // Normalize pixels to [0, 1]
    const std::span<float> pixels(result.pixels.data_handle(), result.pixels.size());
    const auto [low, high] = std::ranges::minmax_element(pixels);
    const float darkest = *low;
    const float range = *high - darkest;
    for (float& pixel : pixels) {
        pixel = range > 0.0f ? (pixel - darkest) / range : 0.0f;
    }

    return result;
}

//=============================================================================================================

int MRISlicer::voxelAxisForOrientation(const Transform3D<float>& vox2ras,
                                       SliceOrientation orientation)
{
    return planeSpecForOrientation(vox2ras, orientation).fixedAxis;
}

//=============================================================================================================

int MRISlicer::dimensionForOrientation(const std::array<int, 3>& dims,
                                       const Transform3D<float>& vox2ras,
                                       SliceOrientation orientation)
{
    return axisDimension(dims, voxelAxisForOrientation(vox2ras, orientation));
}

//=============================================================================================================

int MRISlicer::sliceIndexForOrientation(const Transform3D<float>& vox2ras,
                                        SliceOrientation orientation,
                                        const Vec3<int>& voxel)
{
    return voxel[static_cast<std::size_t>(voxelAxisForOrientation(vox2ras, orientation))];
}

//=============================================================================================================

std::vector<MRISliceImage> MRISlicer::extractOrthogonal(
    const std::vector<float>& volData,
    const std::array<int, 3>& dims,
    const Transform3D<float>& vox2ras,
    const Vec3<float>& rasPoint)
{
    Vec3<int> voxel = rasToVoxel(vox2ras, rasPoint);

    std::vector<MRISliceImage> slices;
    slices.reserve(3);
    slices.push_back(extractSlice(volData, dims, vox2ras, SliceOrientation::Axial,
                                  sliceIndexForOrientation(vox2ras, SliceOrientation::Axial, voxel)));
    slices.push_back(extractSlice(volData, dims, vox2ras, SliceOrientation::Coronal,
                                  sliceIndexForOrientation(vox2ras, SliceOrientation::Coronal, voxel)));
    slices.push_back(extractSlice(volData, dims, vox2ras, SliceOrientation::Sagittal,
                                  sliceIndexForOrientation(vox2ras, SliceOrientation::Sagittal, voxel)));

    return slices;
}

//=============================================================================================================

Vec3<int> MRISlicer::rasToVoxel(const Transform3D<float>& vox2ras,
                                const Vec3<float>& rasPoint)
{
    const auto ras2vox = inverse(vox2ras);
    Vec3<int> voxel{-1, -1, -1};
    if (!ras2vox) {
        return voxel;
    }
    const Vec3<float> position = transform_point(*ras2vox, rasPoint);
    if (!std::ranges::all_of(position, [](float value) { return std::abs(value) < 1e9f; })) {
        return voxel;
    }
    std::ranges::transform(position, voxel.begin(), [](float value) { return static_cast<int>(std::round(value)); });
    return voxel;
}

//=============================================================================================================

Vec3<float> MRISlicer::voxelToRas(const Transform3D<float>& vox2ras,
                                  const Vec3<int>& voxel)
{
    return transform_point(vox2ras, {static_cast<float>(voxel[0]), static_cast<float>(voxel[1]), static_cast<float>(voxel[2])});
}

//=============================================================================================================
// MRIVolume convenience overloads
//=============================================================================================================

MRISliceImage MRISlicer::extractSlice(const MRIVolume& vol,
                                      SliceOrientation orientation,
                                      int sliceIndex)
{
    return extractSlice(vol.voxelDataAsFloat(), vol.dims(),
                        vol.computeVox2RasTkr(), orientation, sliceIndex);
}

//=============================================================================================================

int MRISlicer::voxelAxisForOrientation(const MRIVolume& vol,
                                       SliceOrientation orientation)
{
    return voxelAxisForOrientation(vol.computeVox2RasTkr(), orientation);
}

//=============================================================================================================

int MRISlicer::dimensionForOrientation(const MRIVolume& vol,
                                       SliceOrientation orientation)
{
    return dimensionForOrientation(vol.dims(), vol.computeVox2RasTkr(), orientation);
}

//=============================================================================================================

int MRISlicer::sliceIndexForOrientation(const MRIVolume& vol,
                                        SliceOrientation orientation,
                                        const Vec3<int>& voxel)
{
    return sliceIndexForOrientation(vol.computeVox2RasTkr(), orientation, voxel);
}

//=============================================================================================================

std::vector<MRISliceImage> MRISlicer::extractOrthogonal(const MRIVolume& vol,
                                                        const Vec3<float>& rasPoint)
{
    return extractOrthogonal(vol.voxelDataAsFloat(), vol.dims(),
                             vol.computeVox2RasTkr(), rasPoint);
}

//=============================================================================================================

Vec3<int> MRISlicer::rasToVoxel(const MRIVolume& vol,
                                const Vec3<float>& rasPoint)
{
    return rasToVoxel(vol.computeVox2RasTkr(), rasPoint);
}

//=============================================================================================================

Vec3<float> MRISlicer::voxelToRas(const MRIVolume& vol,
                                  const Vec3<int>& voxel)
{
    return voxelToRas(vol.computeVox2RasTkr(), voxel);
}
