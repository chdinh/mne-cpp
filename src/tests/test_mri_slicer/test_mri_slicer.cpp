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

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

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

    void cleanupTestCase();

private:
    // Flat-array path
    std::vector<float> m_volData;
    std::array<int, 3> m_dims;
    Matrix4f m_vox2ras;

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
    m_vox2ras = Matrix4f::Identity();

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
    m_vol.x_ras = Vector3f(1.0f, 0.0f, 0.0f);
    m_vol.y_ras = Vector3f(0.0f, 1.0f, 0.0f);
    m_vol.z_ras = Vector3f(0.0f, 0.0f, 1.0f);
    // c_ras at centre of volume so that P0 = 0 (origin at corner)
    m_vol.c_ras = Vector3f(m_dims[0] / 2.0f, m_dims[1] / 2.0f, m_dims[2] / 2.0f);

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
    const std::vector<Vector3f> testPoints{Vector3f(5.0f, 5.0f, 5.0f), Vector3f(10.0f, 3.0f, 8.0f), Vector3f(1.0f, 12.0f, 7.0f)};

    for (const auto& ras : testPoints) {
        Vector3i vox = MRISlicer::rasToVoxel(m_vox2ras, ras);
        Vector3f roundTrip = MRISlicer::voxelToRas(m_vox2ras, vox);

        // The round-trip error should be at most 1 voxel width in each dimension
        // (due to integer rounding of voxel indices)
        float maxErr = (roundTrip - ras).cwiseAbs().maxCoeff();
        MNE_VERIFY2(maxErr < 2.0f, // Allow up to 2mm (typical voxel size is 1mm)
                    std::format("RAS round-trip error={}mm for point ({},{},{})", maxErr, ras.x(), ras.y(), ras.z()));
    }
}

//=============================================================================================================

void TestMRISlicer::testOrthogonalExtraction()
{
    // Extract three orthogonal slices at a point
    Vector3f centerRas(8.0f, 8.0f, 8.0f);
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

    Matrix4f fsTkr = Matrix4f::Identity();
    fsTkr.block<3, 3>(0, 0).setZero();
    fsTkr(0, 0) = -1.0f;
    fsTkr(2, 1) = -1.0f;
    fsTkr(1, 2) = 1.0f;

    MNE_COMPARE(MRISlicer::voxelAxisForOrientation(fsTkr, SliceOrientation::Axial), 1);
    MNE_COMPARE(MRISlicer::voxelAxisForOrientation(fsTkr, SliceOrientation::Coronal), 2);
    MNE_COMPARE(MRISlicer::voxelAxisForOrientation(fsTkr, SliceOrientation::Sagittal), 0);

    MNE_COMPARE(MRISlicer::dimensionForOrientation(dims, fsTkr, SliceOrientation::Axial), dims[1]);
    MNE_COMPARE(MRISlicer::dimensionForOrientation(dims, fsTkr, SliceOrientation::Coronal), dims[2]);
    MNE_COMPARE(MRISlicer::dimensionForOrientation(dims, fsTkr, SliceOrientation::Sagittal), dims[0]);

    const Vector3i voxel(1, 2, 3);
    const Vector3f ras = MRISlicer::voxelToRas(fsTkr, voxel);
    const std::vector<MRISliceImage> slices = MRISlicer::extractOrthogonal(volData, dims, fsTkr, ras);

    MNE_COMPARE(slices.size(), 3);
    MNE_COMPARE(slices[0].orientation, SliceOrientation::Axial);
    MNE_COMPARE(slices[0].sliceIndex, voxel.y());
    MNE_COMPARE(slices[0].width, dims[0]);
    MNE_COMPARE(slices[0].height, dims[2]);
    MNE_VERIFY(slices[0].sliceToRas.col(2).head<3>().isApprox(fsTkr.col(1).head<3>()));

    MNE_COMPARE(slices[1].orientation, SliceOrientation::Coronal);
    MNE_COMPARE(slices[1].sliceIndex, voxel.z());
    MNE_COMPARE(slices[1].width, dims[0]);
    MNE_COMPARE(slices[1].height, dims[1]);
    MNE_VERIFY(slices[1].sliceToRas.col(2).head<3>().isApprox(fsTkr.col(2).head<3>()));

    MNE_COMPARE(slices[2].orientation, SliceOrientation::Sagittal);
    MNE_COMPARE(slices[2].sliceIndex, voxel.x());
    MNE_COMPARE(slices[2].width, dims[2]);
    MNE_COMPARE(slices[2].height, dims[1]);
    MNE_VERIFY(slices[2].sliceToRas.col(2).head<3>().isApprox(fsTkr.col(0).head<3>()));
}

//=============================================================================================================

void TestMRISlicer::testSliceNormalization()
{
    // Slice pixels should be normalized to [0, 1]
    MRISliceImage slice = MRISlicer::extractSlice(m_volData, m_dims, m_vox2ras,
                                                  SliceOrientation::Axial, m_dims[2] / 2);

    float minVal = slice.pixels.minCoeff();
    float maxVal = slice.pixels.maxCoeff();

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
    Matrix4f volVox2ras = m_vol.computeVox2RasTkr();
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
    MNE_COMPARE(volSlice.pixels.rows(), refSlice.pixels.rows());
    MNE_COMPARE(volSlice.pixels.cols(), refSlice.pixels.cols());
    MNE_VERIFY(volSlice.pixels.isApprox(refSlice.pixels, 1e-6f));
}

//=============================================================================================================

void TestMRISlicer::testVolDataOrthogonalOverload()
{
    // Use a RAS point in meters (computeVox2RasTkr returns meters), matching
    // the MRIVolume convenience overloads.
    Matrix4f volVox2ras = m_vol.computeVox2RasTkr();
    std::vector<float> flat = m_vol.voxelDataAsFloat();
    std::array<int, 3> dims = m_vol.dims();

    // Centre voxel in RAS (meters)
    Vector3i centerVox(m_dims[0] / 2, m_dims[1] / 2, m_dims[2] / 2);
    Vector3f centerRas = MRISlicer::voxelToRas(volVox2ras, centerVox);

    std::vector<MRISliceImage> refSlices = MRISlicer::extractOrthogonal(flat, dims,
                                                                        volVox2ras, centerRas);
    std::vector<MRISliceImage> volSlices = MRISlicer::extractOrthogonal(m_vol, centerRas);

    MNE_COMPARE(volSlices.size(), 3);
    MNE_COMPARE(volSlices.size(), refSlices.size());

    for (int i = 0; i < 3; ++i) {
        MNE_COMPARE(volSlices[i].orientation, refSlices[i].orientation);
        MNE_COMPARE(volSlices[i].sliceIndex, refSlices[i].sliceIndex);
        MNE_VERIFY(volSlices[i].pixels.isApprox(refSlices[i].pixels, 1e-6f));
    }
}

//=============================================================================================================

void TestMRISlicer::testVolDataRasRoundTrip()
{
    // Convert a few voxel indices to RAS and back using MRIVolume overloads
    const std::vector<Vector3i> testVoxels{Vector3i(5, 5, 5), Vector3i(10, 3, 8), Vector3i(1, 12, 7)};

    Matrix4f volVox2ras = m_vol.computeVox2RasTkr();

    for (const auto& vox : testVoxels) {
        // Via flat-array API
        Vector3f refRas = MRISlicer::voxelToRas(volVox2ras, vox);
        Vector3i refVox = MRISlicer::rasToVoxel(volVox2ras, refRas);

        // Via MRIVolume overloads
        Vector3f volRas = MRISlicer::voxelToRas(m_vol, vox);
        Vector3i volVox = MRISlicer::rasToVoxel(m_vol, volRas);

        MNE_COMPARE(volVox, refVox);
        float maxErr = (volRas - refRas).cwiseAbs().maxCoeff();
        MNE_VERIFY2(maxErr < 1e-6f,
                    std::format("MRIVolume RAS mismatch={}", maxErr));
    }
}

//=============================================================================================================

void TestMRISlicer::cleanupTestCase()
{
}

//=============================================================================================================

MNE_TEST_MAIN(TestMRISlicer, MNE_TEST(testSliceOrientations), MNE_TEST(testRasVoxelRoundTrip), MNE_TEST(testOrthogonalExtraction), MNE_TEST(testFreeSurferTkRasAnatomicalAxes), MNE_TEST(testSliceNormalization), MNE_TEST(testVolDataDimAccessors), MNE_TEST(testVolDataVoxelDataAsFloat), MNE_TEST(testVolDataSliceOverload), MNE_TEST(testVolDataOrthogonalOverload), MNE_TEST(testVolDataRasRoundTrip))
