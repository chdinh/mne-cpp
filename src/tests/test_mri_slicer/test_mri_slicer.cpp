//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mri_slicer.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Tests for MRISlicer — MRI volume slice extraction.
 *           Data-driven tests use T1 volume from mne-cpp-test-data (skipped if absent).
 *           Synthetic tests verify coordinate transformations.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/mri/mri_slicer.h>
#include <mne/mri/mri_volume.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/math/geometry.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <span>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
namespace
{

float largest_difference(const Vec3<float>& a, const Vec3<float>& b)
{
    return std::max({std::abs(a[0] - b[0]), std::abs(a[1] - b[1]), std::abs(a[2] - b[2])});
}

std::span<const float> pixels_of(const MRISliceImage& slice)
{
    return {slice.pixels.data_handle(), slice.pixels.size()};
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestMRISlicer
 *
 * @brief Tests for MRISlicer orthogonal slice extraction.
 */
class TestMRISlicer
{
public:
    void initTestCase();

    void testSliceOrientations();
    void testRasVoxelRoundTrip();
    void testOrthogonalExtraction();
    void testFreeSurferTkRasAnatomicalAxes();
    void testSliceNormalization();

    // MRIVolume convenience-API tests
    void testVolDataDimAccessors();
    void testVolDataVoxelDataAsFloat();
    void testVolDataSliceOverload();
    void testVolDataOrthogonalOverload();
    void testVolDataRasRoundTrip();
    void testPixelValues();

    void cleanupTestCase();

private:
    // Flat-array path
    std::vector<float> m_volData;
    std::array<int, 3> m_dims;
    Transform3D<float> m_vox2ras;

    // MRIVolume path — populated with same synthetic data
    MRIVolume m_vol;
};

//=============================================================================================================

void TestMRISlicer::initTestCase()
{
    // Create a small synthetic 16×16×16 volume with identity vox2ras
    m_dims = {16, 16, 16};
    int nVoxels = m_dims[0] * m_dims[1] * m_dims[2];
    m_volData.resize(static_cast<std::size_t>(nVoxels));

    // Fill with a gradient so slices are non-uniform
    for (int z = 0; z < m_dims[2]; ++z)
        for (int y = 0; y < m_dims[1]; ++y)
            for (int x = 0; x < m_dims[0]; ++x)
                m_volData[static_cast<std::size_t>(x) + static_cast<std::size_t>(y * m_dims[0]) + static_cast<std::size_t>(z * m_dims[0] * m_dims[1])] =
                    static_cast<float>(x + y + z);

    // Identity vox2ras (1mm voxels, origin at corner)
    m_vox2ras = identity_transform<float>();

    // Populate m_vol with equivalent data via MRIVolume fields
    m_vol.width = m_dims[0];
    m_vol.height = m_dims[1];
    m_vol.depth = m_dims[2];
    m_vol.nframes = 1;
    m_vol.rasGood = true;
    m_vol.xsize = 1.0f;
    m_vol.ysize = 1.0f;
    m_vol.zsize = 1.0f;
    // Identity direction cosines → identity vox2ras
    m_vol.x_ras = Vec3<float>{1.0f, 0.0f, 0.0f};
    m_vol.y_ras = Vec3<float>{0.0f, 1.0f, 0.0f};
    m_vol.z_ras = Vec3<float>{0.0f, 0.0f, 1.0f};
    // c_ras at centre of volume so that P0 = 0 (origin at corner)
    m_vol.c_ras = Vec3<float>{m_dims[0] / 2.0f, m_dims[1] / 2.0f, m_dims[2] / 2.0f};

    // Build per-slice data (z slices, each width x height, float pixel format)
    m_vol.slices.resize(static_cast<std::size_t>(m_dims[2]));
    for (int z = 0; z < m_dims[2]; ++z) {
        MRISlice& s = m_vol.slices[z];
        s.pixelFormat = FIFFV_MRI_PIXEL_FLOAT;
        s.width = m_dims[0];
        s.height = m_dims[1];
        int sliceSize = m_dims[0] * m_dims[1];
        s.pixelsFloat.resize(sliceSize);
        for (int y = 0; y < m_dims[1]; ++y)
            for (int x = 0; x < m_dims[0]; ++x)
                s.pixelsFloat[x + y * m_dims[0]] = static_cast<float>(x + y + z);
    }
}

//=============================================================================================================

void TestMRISlicer::testSliceOrientations()
{
    // Extract one slice of each orientation at the middle index
    int midAxial = m_dims[2] / 2;
    MRISliceImage axial = MRISlicer::extractSlice(m_volData, m_dims, m_vox2ras,
                                                  SliceOrientation::Axial, midAxial);
    MNE_COMPARE(axial.orientation, SliceOrientation::Axial);
    MNE_VERIFY(axial.width > 0);
    MNE_VERIFY(axial.height > 0);
    MNE_COMPARE(axial.sliceIndex, midAxial);

    int midCoronal = m_dims[1] / 2;
    MRISliceImage coronal = MRISlicer::extractSlice(m_volData, m_dims, m_vox2ras,
                                                    SliceOrientation::Coronal, midCoronal);
    MNE_COMPARE(coronal.orientation, SliceOrientation::Coronal);
    MNE_VERIFY(coronal.width > 0);
    MNE_VERIFY(coronal.height > 0);

    int midSagittal = m_dims[0] / 2;
    MRISliceImage sagittal = MRISlicer::extractSlice(m_volData, m_dims, m_vox2ras,
                                                     SliceOrientation::Sagittal, midSagittal);
    MNE_COMPARE(sagittal.orientation, SliceOrientation::Sagittal);
    MNE_VERIFY(sagittal.width > 0);
    MNE_VERIFY(sagittal.height > 0);
}

//=============================================================================================================

void TestMRISlicer::testRasVoxelRoundTrip()
{
    // For RAS points within the volume, round-trip should be consistent
    // voxelToRas(rasToVoxel(ras)) ≈ ras (within half voxel)
    const std::vector<Vec3<float>> testPoints{Vec3<float>{5.0f, 5.0f, 5.0f}, Vec3<float>{10.0f, 3.0f, 8.0f}, Vec3<float>{1.0f, 12.0f, 7.0f}};

    for (const auto& ras : testPoints) {
        Vec3<int> vox = MRISlicer::rasToVoxel(m_vox2ras, ras);
        Vec3<float> roundTrip = MRISlicer::voxelToRas(m_vox2ras, vox);

        // The round-trip error should be at most 1 voxel width in each dimension
        // (due to integer rounding of voxel indices)
        const float maxErr = largest_difference(roundTrip, ras);
        MNE_VERIFY2(maxErr < 2.0f, // Allow up to 2mm (typical voxel size is 1mm)
                    std::format("RAS round-trip error={}mm for point ({},{},{})", maxErr, ras[0], ras[1], ras[2]));
    }
}

//=============================================================================================================

void TestMRISlicer::testOrthogonalExtraction()
{
    // Extract three orthogonal slices at a point
    const Vec3<float> centerRas{8.0f, 8.0f, 8.0f};
    std::vector<MRISliceImage> slices = MRISlicer::extractOrthogonal(m_volData, m_dims,
                                                                     m_vox2ras, centerRas);

    MNE_COMPARE(slices.size(), 3);

    // Each orientation should appear exactly once
    bool hasAxial = false, hasCoronal = false, hasSagittal = false;
    for (const auto& s : slices) {
        if (s.orientation == SliceOrientation::Axial)
            hasAxial = true;
        if (s.orientation == SliceOrientation::Coronal)
            hasCoronal = true;
        if (s.orientation == SliceOrientation::Sagittal)
            hasSagittal = true;
    }
    MNE_VERIFY(hasAxial);
    MNE_VERIFY(hasCoronal);
    MNE_VERIFY(hasSagittal);
}

//=============================================================================================================

void TestMRISlicer::testFreeSurferTkRasAnatomicalAxes()
{
    const std::array<int, 3> dims = {3, 5, 7};
    std::vector<float> volData(static_cast<std::size_t>(dims[0] * dims[1] * dims[2]));
    for (int z = 0; z < dims[2]; ++z) {
        for (int y = 0; y < dims[1]; ++y) {
            for (int x = 0; x < dims[0]; ++x) {
                volData[static_cast<std::size_t>(x) + static_cast<std::size_t>(dims[0] * (y + dims[1] * z))] = static_cast<float>(x + 10 * y + 100 * z);
            }
        }
    }

    const auto fsTkr = make_transform<float>({-1, 0, 0}, {0, 0, -1}, {0, 1, 0}, {0, 0, 0});

    MNE_COMPARE(MRISlicer::voxelAxisForOrientation(fsTkr, SliceOrientation::Axial), 1);
    MNE_COMPARE(MRISlicer::voxelAxisForOrientation(fsTkr, SliceOrientation::Coronal), 2);
    MNE_COMPARE(MRISlicer::voxelAxisForOrientation(fsTkr, SliceOrientation::Sagittal), 0);

    MNE_COMPARE(MRISlicer::dimensionForOrientation(dims, fsTkr, SliceOrientation::Axial), dims[1]);
    MNE_COMPARE(MRISlicer::dimensionForOrientation(dims, fsTkr, SliceOrientation::Coronal), dims[2]);
    MNE_COMPARE(MRISlicer::dimensionForOrientation(dims, fsTkr, SliceOrientation::Sagittal), dims[0]);

    const Vec3<int> voxel{1, 2, 3};
    const Vec3<float> ras = MRISlicer::voxelToRas(fsTkr, voxel);
    const std::vector<MRISliceImage> slices = MRISlicer::extractOrthogonal(volData, dims, fsTkr, ras);

    MNE_COMPARE(slices.size(), 3);
    MNE_COMPARE(slices[0].orientation, SliceOrientation::Axial);
    MNE_COMPARE(slices[0].sliceIndex, voxel[1]);
    MNE_COMPARE(slices[0].width, dims[0]);
    MNE_COMPARE(slices[0].height, dims[2]);
    MNE_VERIFY(transform_column(slices[0].sliceToRas, 2) == transform_column(fsTkr, 1));

    MNE_COMPARE(slices[1].orientation, SliceOrientation::Coronal);
    MNE_COMPARE(slices[1].sliceIndex, voxel[2]);
    MNE_COMPARE(slices[1].width, dims[0]);
    MNE_COMPARE(slices[1].height, dims[1]);
    MNE_VERIFY(transform_column(slices[1].sliceToRas, 2) == transform_column(fsTkr, 2));

    MNE_COMPARE(slices[2].orientation, SliceOrientation::Sagittal);
    MNE_COMPARE(slices[2].sliceIndex, voxel[0]);
    MNE_COMPARE(slices[2].width, dims[2]);
    MNE_COMPARE(slices[2].height, dims[1]);
    MNE_VERIFY(transform_column(slices[2].sliceToRas, 2) == transform_column(fsTkr, 0));
}

//=============================================================================================================

void TestMRISlicer::testSliceNormalization()
{
    // Slice pixels should be normalized to [0, 1]
    MRISliceImage slice = MRISlicer::extractSlice(m_volData, m_dims, m_vox2ras,
                                                  SliceOrientation::Axial, m_dims[2] / 2);

    const auto pixels = pixels_of(slice);
    const float minVal = std::ranges::min(pixels);
    const float maxVal = std::ranges::max(pixels);

    MNE_VERIFY2(minVal >= 0.0f,
                std::format("Pixel min={}, expected >= 0", minVal));
    MNE_VERIFY2(maxVal <= 1.0f,
                std::format("Pixel max={}, expected <= 1", maxVal));

    // Slice should not be all zero (contains brain anatomy)
    MNE_VERIFY2(maxVal > 0.0f, "Slice should contain non-zero pixels (brain anatomy)");
}

//=============================================================================================================
// MRIVolume convenience-API tests
//=============================================================================================================

void TestMRISlicer::testVolDataDimAccessors()
{
    MNE_COMPARE(m_vol.dimX(), m_dims[0]);
    MNE_COMPARE(m_vol.dimY(), m_dims[1]);
    MNE_COMPARE(m_vol.dimZ(), m_dims[2]);

    std::array<int, 3> dims = m_vol.dims();
    MNE_COMPARE(dims.size(), 3);
    MNE_COMPARE(dims[0], m_dims[0]);
    MNE_COMPARE(dims[1], m_dims[1]);
    MNE_COMPARE(dims[2], m_dims[2]);
}

//=============================================================================================================

void TestMRISlicer::testVolDataVoxelDataAsFloat()
{
    std::vector<float> flat = m_vol.voxelDataAsFloat();
    MNE_COMPARE(flat.size(), m_volData.size());

    // Verify content matches the flat-array data
    for (std::size_t i = 0; i < flat.size(); ++i) {
        MNE_COMPARE(flat[i], m_volData[i]);
    }
}

//=============================================================================================================

void TestMRISlicer::testVolDataSliceOverload()
{
    int midAxial = m_dims[2] / 2;

    // Extract via flat-array API using the same tkRAS transform as the
    // MRIVolume convenience overloads.
    Transform3D<float> volVox2ras = m_vol.computeVox2RasTkr();
    std::vector<float> flat = m_vol.voxelDataAsFloat();
    std::array<int, 3> dims = m_vol.dims();

    MRISliceImage refSlice = MRISlicer::extractSlice(flat, dims, volVox2ras,
                                                     SliceOrientation::Axial, midAxial);
    // Extract via MRIVolume overload
    MRISliceImage volSlice = MRISlicer::extractSlice(m_vol, SliceOrientation::Axial, midAxial);

    MNE_COMPARE(volSlice.orientation, refSlice.orientation);
    MNE_COMPARE(volSlice.sliceIndex, refSlice.sliceIndex);
    MNE_COMPARE(volSlice.width, refSlice.width);
    MNE_COMPARE(volSlice.height, refSlice.height);

    // Pixel data must match
    MNE_COMPARE(volSlice.pixels.extent(0), refSlice.pixels.extent(0));
    MNE_COMPARE(volSlice.pixels.extent(1), refSlice.pixels.extent(1));
    MNE_VERIFY(std::ranges::equal(pixels_of(volSlice), pixels_of(refSlice)));
}

//=============================================================================================================

void TestMRISlicer::testVolDataOrthogonalOverload()
{
    // Use a RAS point in meters (computeVox2RasTkr returns meters), matching
    // the MRIVolume convenience overloads.
    Transform3D<float> volVox2ras = m_vol.computeVox2RasTkr();
    std::vector<float> flat = m_vol.voxelDataAsFloat();
    std::array<int, 3> dims = m_vol.dims();

    // Centre voxel in RAS (meters)
    const Vec3<int> centerVox{m_dims[0] / 2, m_dims[1] / 2, m_dims[2] / 2};
    Vec3<float> centerRas = MRISlicer::voxelToRas(volVox2ras, centerVox);

    std::vector<MRISliceImage> refSlices = MRISlicer::extractOrthogonal(flat, dims,
                                                                        volVox2ras, centerRas);
    std::vector<MRISliceImage> volSlices = MRISlicer::extractOrthogonal(m_vol, centerRas);

    MNE_COMPARE(volSlices.size(), 3);
    MNE_COMPARE(volSlices.size(), refSlices.size());

    for (int i = 0; i < 3; ++i) {
        MNE_COMPARE(volSlices[i].orientation, refSlices[i].orientation);
        MNE_COMPARE(volSlices[i].sliceIndex, refSlices[i].sliceIndex);
        MNE_VERIFY(std::ranges::equal(pixels_of(volSlices[i]), pixels_of(refSlices[i])));
    }
}

//=============================================================================================================

void TestMRISlicer::testVolDataRasRoundTrip()
{
    // Convert a few voxel indices to RAS and back using MRIVolume overloads
    const std::vector<Vec3<int>> testVoxels{Vec3<int>{5, 5, 5}, Vec3<int>{10, 3, 8}, Vec3<int>{1, 12, 7}};

    Transform3D<float> volVox2ras = m_vol.computeVox2RasTkr();

    for (const auto& vox : testVoxels) {
        // Via flat-array API
        Vec3<float> refRas = MRISlicer::voxelToRas(volVox2ras, vox);
        Vec3<int> refVox = MRISlicer::rasToVoxel(volVox2ras, refRas);

        // Via MRIVolume overloads
        Vec3<float> volRas = MRISlicer::voxelToRas(m_vol, vox);
        Vec3<int> volVox = MRISlicer::rasToVoxel(m_vol, volRas);

        MNE_VERIFY(volVox == vox && refVox == vox);
        const float maxErr = largest_difference(volRas, refRas);
        MNE_VERIFY2(maxErr < 1e-6f,
                    std::format("MRIVolume RAS mismatch={}", maxErr));
    }
}

//=============================================================================================================

void TestMRISlicer::testPixelValues()
{
    // Slice y = 2 of x + 10 y + 100 z: the values run from 20 to 622, columns along x and rows along z
    std::vector<float> values;
    for (int z = 0; z < 7; ++z)
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < 3; ++x)
                values.push_back(static_cast<float>(x + 10 * y + 100 * z));
    const auto fsTkr = make_transform<float>({-1, 0, 0}, {0, 0, -1}, {0, 1, 0}, {5, 6, 7});
    const MRISliceImage axial = MRISlicer::extractSlice(values, {3, 5, 7}, fsTkr, SliceOrientation::Axial, 2);
    for (std::size_t z = 0; z < 7; ++z) {
        for (std::size_t x = 0; x < 3; ++x) {
            MNE_VERIFY((std::abs(axial.pixels[x, z] - static_cast<float>(x + 100 * z) / 602.0f) < 1e-6f));
        }
    }
    // Pixel (1, 4) is voxel (1, 2, 4)
    MNE_VERIFY(transform_point(axial.sliceToRas, {1, 4, 0}) == MRISlicer::voxelToRas(fsTkr, {1, 2, 4}));

    // A slice of one value is black, and a transform without an inverse leads outside every volume
    const MRISliceImage flat = MRISlicer::extractSlice(std::vector<float>(8, 5.0f), {2, 2, 2}, m_vox2ras, SliceOrientation::Axial, 0);
    MNE_VERIFY(std::ranges::all_of(pixels_of(flat), [](float pixel) { return pixel == 0.0f; }));
    MNE_VERIFY((MRISlicer::rasToVoxel(Transform3D<float>{}, {1, 2, 3}) == Vec3<int>{-1, -1, -1}));
    MNE_VERIFY((MRISlicer::rasToVoxel(m_vox2ras, {std::numeric_limits<float>::quiet_NaN(), 2, 3}) == Vec3<int>{-1, -1, -1}));
}

//=============================================================================================================

void TestMRISlicer::cleanupTestCase()
{
}

//=============================================================================================================

MNE_TEST_MAIN(TestMRISlicer, MNE_TEST(testSliceOrientations), MNE_TEST(testRasVoxelRoundTrip), MNE_TEST(testOrthogonalExtraction), MNE_TEST(testFreeSurferTkRasAnatomicalAxes), MNE_TEST(testSliceNormalization), MNE_TEST(testVolDataDimAccessors), MNE_TEST(testVolDataVoxelDataAsFloat), MNE_TEST(testVolDataSliceOverload), MNE_TEST(testVolDataOrthogonalOverload), MNE_TEST(testVolDataRasRoundTrip), MNE_TEST(testPixelValues))
