//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mri_volume.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.1.0
 * @date     April, 2026
 * @brief    Tests for MRIVolume and MRISlice (header geometry, vox2ras,
 *           slice construction). Validates voxel-to-RAS transform against
 *           the FreeSurfer MGH specification.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/mri/mri_volume.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// TEST CLASS
//=============================================================================================================

class TestMRIVolume
{
public:
    //=========================================================================================================
    // MRISlice tests
    //=========================================================================================================

    void testSliceDefaults()
    {
        MRISlice slice;
        MNE_COMPARE(slice.width, 0);
        MNE_COMPARE(slice.height, 0);
        MNE_COMPARE(slice.pixelFormat, 1); // FIFFV_MRI_PIXEL_BYTE
        MNE_VERIFY(std::abs(slice.scale - 1.0f) < 1e-6f);
    }

    void testSlicePixelData()
    {
        MRISlice slice;
        slice.width = 256;
        slice.height = 256;
        slice.pixels.resize(256 * 256);
        std::fill(slice.pixels.begin(), slice.pixels.end(), 128);

        MNE_COMPARE(slice.pixels.size(), 256 * 256);
        MNE_COMPARE(slice.pixels[0], static_cast<unsigned char>(128));
    }

    //=========================================================================================================
    // MRIVolume default construction
    //=========================================================================================================

    void testVolDataDefaults()
    {
        MRIVolume vol;
        MNE_VERIFY(!vol.isValid());
        MNE_COMPARE(vol.version, 0);
        MNE_COMPARE(vol.width, 0);
        MNE_COMPARE(vol.height, 0);
        MNE_COMPARE(vol.depth, 0);
        MNE_COMPARE(vol.nframes, 0);
    }

    //=========================================================================================================
    // Vox2RAS transform — validate against FreeSurfer convention.
    //
    // Reference: FreeSurfer wiki MGH format specification
    //   M = Mdc * diag(xsize, ysize, zsize)
    //   P0 = c_ras - M * (dim/2)
    //   vox2ras = [M P0; 0 0 0 1]
    //
    // For a 256^3 volume, 1mm isotropic, default direction cosines
    // (-1,0,0), (0,0,-1), (0,1,0), c_ras=(0,0,0):
    //   M = diag(-1,0,0) * 1 = col0=(-1,0,0), etc.
    //   P0 = (0,0,0) - M*(128,128,128) = (128, 128, -128) in mm
    //   Convert to meters: (0.128, 0.128, -0.128)
    //=========================================================================================================

    void testVox2RasIdentity()
    {
        MRIVolume vol;
        vol.width = 256;
        vol.height = 256;
        vol.depth = 256;
        vol.nframes = 1;
        vol.rasGood = true;
        vol.xsize = 1.0f;
        vol.ysize = 1.0f;
        vol.zsize = 1.0f;

        // Default FreeSurfer direction cosines
        vol.x_ras = Vector3f(-1.0f, 0.0f, 0.0f);
        vol.y_ras = Vector3f(0.0f, 0.0f, -1.0f);
        vol.z_ras = Vector3f(0.0f, 1.0f, 0.0f);
        vol.c_ras = Vector3f(0.0f, 0.0f, 0.0f);

        Matrix4f V = vol.computeVox2Ras();

        // Check it's 4x4
        MNE_COMPARE(V.rows(), 4);
        MNE_COMPARE(V.cols(), 4);

        // Bottom row should be (0,0,0,1)
        MNE_VERIFY(std::abs(V(3, 0)) < 1e-6f);
        MNE_VERIFY(std::abs(V(3, 1)) < 1e-6f);
        MNE_VERIFY(std::abs(V(3, 2)) < 1e-6f);
        MNE_VERIFY(std::abs(V(3, 3) - 1.0f) < 1e-6f);

        // Rotation part: M = Mdc * diag(xsize, ysize, zsize) in meters
        // x_ras * xsize/1000 = (-0.001, 0, 0), etc.
        MNE_VERIFY(std::abs(V(0, 0) - (-0.001f)) < 1e-7f);

        // Translation P0 should place center voxel at c_ras
        // Center voxel (128,128,128) should map to c_ras (0,0,0)
        Vector4f center;
        center << 128.0f, 128.0f, 128.0f, 1.0f;
        Vector4f ras = V * center;
        MNE_VERIFY(std::abs(ras(0)) < 1e-3f); // Should be ~0
        MNE_VERIFY(std::abs(ras(1)) < 1e-3f);
        MNE_VERIFY(std::abs(ras(2)) < 1e-3f);
    }

    //=========================================================================================================
    // Vox2RAS with non-zero c_ras — validates translation offset
    //=========================================================================================================

    void testVox2RasWithOffset()
    {
        MRIVolume vol;
        vol.width = 256;
        vol.height = 256;
        vol.depth = 256;
        vol.nframes = 1;
        vol.rasGood = true;
        vol.xsize = 1.0f;
        vol.ysize = 1.0f;
        vol.zsize = 1.0f;
        vol.x_ras = Vector3f(-1.0f, 0.0f, 0.0f);
        vol.y_ras = Vector3f(0.0f, 0.0f, -1.0f);
        vol.z_ras = Vector3f(0.0f, 1.0f, 0.0f);

        // Offset from origin
        vol.c_ras = Vector3f(10.0f, 20.0f, 30.0f);

        Matrix4f V = vol.computeVox2Ras();

        // Center voxel should now map to c_ras (10,20,30) mm → (0.01, 0.02, 0.03) m
        Vector4f center;
        center << 128.0f, 128.0f, 128.0f, 1.0f;
        Vector4f ras = V * center;
        MNE_VERIFY(std::abs(ras(0) - 0.01f) < 1e-3f);
        MNE_VERIFY(std::abs(ras(1) - 0.02f) < 1e-3f);
        MNE_VERIFY(std::abs(ras(2) - 0.03f) < 1e-3f);
    }

    //=========================================================================================================
    // Non-isotropic spacing
    //=========================================================================================================

    void testVox2RasAnisotropic()
    {
        MRIVolume vol;
        vol.width = 128;
        vol.height = 128;
        vol.depth = 64;
        vol.nframes = 1;
        vol.rasGood = true;
        vol.xsize = 2.0f; // 2mm
        vol.ysize = 2.0f; // 2mm
        vol.zsize = 3.0f; // 3mm
        vol.x_ras = Vector3f(-1.0f, 0.0f, 0.0f);
        vol.y_ras = Vector3f(0.0f, 0.0f, -1.0f);
        vol.z_ras = Vector3f(0.0f, 1.0f, 0.0f);
        vol.c_ras = Vector3f(0.0f, 0.0f, 0.0f);

        Matrix4f V = vol.computeVox2Ras();

        // Voxel spacing should scale the direction cosines
        // x_ras * 2mm/1000 = (-0.002, 0, 0)
        MNE_VERIFY(std::abs(V(0, 0) - (-0.002f)) < 1e-7f);
    }
};

MNE_TEST_MAIN(TestMRIVolume, MNE_TEST(testSliceDefaults), MNE_TEST(testSlicePixelData), MNE_TEST(testVolDataDefaults), MNE_TEST(testVox2RasIdentity), MNE_TEST(testVox2RasWithOffset), MNE_TEST(testVox2RasAnisotropic))
