//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mri_io.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     February, 2026
 * @brief    Unit tests for the mne_mri library.
 *
 *           Tests cover:
 *             - MRIVolume: default construction, isValid(), computeVox2Ras()
 *             - MGHReader: reading .mgz files, header parsing, slice data, transforms
 *             - CORFIFFWriter: write-then-read round-trip of COR.fif
 *             - MriTypes: constant values
 *
 *           Uses FreeSurfer sample data from MNE-sample-data when available.
 *           Unit tests that don't require sample data always run.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/endian.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/log.h>
#include <mne/mri/mri_types.h>
#include <mne/mri/mri_volume.h>
#include <mne/mri/mgh_reader.h>
#include <mne/mri/freesurfer_cor_reader.h>
#include <mne/mri/cor_fiff_writer.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/io/fiff/fiff_tag.h>
#include <mne/core/transform.h>
#include <mne/io/fiff/fiff_constants.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <format>
#include <fstream>
#include <bit>
#include <cstdlib>
#include <type_traits>
#include <algorithm>
#include <string>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * DECLARE CLASS TestMriIO
 *
 * @brief Unit tests for the mne_mri library (MRIVolume, MGHReader, CORFIFFWriter).
 */

namespace
{

/** Bytes with numbers most significant byte first, as QDataStream with single precision floats wrote them. */
class BigEndianBytes
{
public:
    template<typename T>
    BigEndianBytes& operator<<(T value)
    {
        static_assert(std::is_arithmetic_v<T> && (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8));
        using Bits = std::conditional_t<sizeof(T) == 1, std::uint8_t,
                                        std::conditional_t<sizeof(T) == 2, std::uint16_t, std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>>;
        const auto bits = std::bit_cast<Bits>(value);
        for (std::size_t k = sizeof(T); k-- > 0;) {
            m_bytes.push_back(static_cast<char>((bits >> (8 * k)) & 0xFFu));
        }
        return *this;
    }

    void writeRawData(const char* data, std::size_t size)
    {
        m_bytes.append(data, size);
    }

    const std::string& bytes() const
    {
        return m_bytes;
    }

private:
    std::string m_bytes;
};

/** Qt's qFuzzyCompare for float: equal up to a relative 1e-5. */
bool fuzzyCompare(float a, float b)
{
    return std::abs(a - b) * 100000.f <= std::min(std::abs(a), std::abs(b));
}

} // namespace

class TestMriIO
{
public:
    TestMriIO();

public:
    void initTestCase();

    // MriTypes constants
    void testConstants();

    // MRIVolume unit tests
    void testVolDataDefaultConstruction();
    void testVolDataIsValid();
    void testVolDataComputeVox2Ras_identity();
    void testVolDataComputeVox2Ras_sampleGeometry();

    // MGHReader tests (require sample data)
    void testMghReadT1();
    void testMghReadBrain();
    void testMghHeaderGeometry();
    void testMghSliceTransforms();
    void testMghT1VoxelChecksum();
    void testMghInvalidFile();

    // MGHReader synthetic unit tests (no sample data needed)
    void testMghReadSyntheticUchar();
    void testMghReadSyntheticShort();
    void testMghReadSyntheticInt();
    void testMghReadSyntheticFloat();
    void testMghDefaultDirectionCosines();
    void testMghFooterScanParams();
    void testMghFooterTalairachTag_data();
    void testMghFooterTalairachTag();
    void testMghUnsupportedDataType();
    void testMghCorruptedMgz();
    void testMghEmptyFile();

    // CORFIFFWriter round-trip tests
    void testCorFifWriteRead();
    void testCorFifWriteReadSynthetic();

    void cleanupTestCase();

private:
    /** Find the MNE sample data subjects directory. */
    std::string findSubjectsDir();

    /** Create a synthetic MGH byte array for testing. */
    static std::string createSyntheticMgh(int width, int height, int depth, int type,
                                          bool setRas, bool addScanParams = false,
                                          float tr = 0.0f, float flipAngle = 0.0f,
                                          float te = 0.0f, float ti = 0.0f, float fov = 0.0f);

    /** Write bytes to a file. */
    bool writeToFile(const std::string& path, const std::string& data);

    bool m_bDataAvailable;                                  /**< Whether sample data is found. */
    std::string m_sSubjectsDir;                             /**< Path to subjects dir. */
    std::string m_sMriDir;                                  /**< Path to sample/mri/. */
    MRIVolume m_volT1;                                      /**< Loaded T1 volume (populated in initTestCase). */
    std::vector<mne::Transform> m_transT1;                  /**< Additional transforms from T1. */
    const mne::TemporaryDirectory m_tempDir{"test_mri_io"}; /**< Temporary directory for output files. */
};

//=============================================================================================================

TestMriIO::TestMriIO()
: m_bDataAvailable(false)
{
}

//=============================================================================================================

std::string TestMriIO::createSyntheticMgh(int width, int height, int depth, int type,
                                          bool setRas, bool addScanParams,
                                          float tr, float flipAngle,
                                          float te, float ti, float fov)
{
    BigEndianBytes stream;

    // Header (7 × int32 + 1 × int16 = 30 bytes)
    stream << std::int32_t(MRI_MGH_VERSION)
           << std::int32_t(width) << std::int32_t(height) << std::int32_t(depth)
           << std::int32_t(1) // nframes
           << std::int32_t(type)
           << std::int32_t(0); // dof

    if (setRas) {
        stream << std::int16_t(1);       // goodRASflag
        stream << 1.0f << 1.0f << 1.0f;  // xsize, ysize, zsize
        stream << -1.0f << 0.0f << 0.0f; // x_ras
        stream << 0.0f << 0.0f << -1.0f; // y_ras
        stream << 0.0f << 1.0f << 0.0f;  // z_ras
        stream << 0.0f << 0.0f << 0.0f;  // c_ras
    } else {
        stream << std::int16_t(0); // goodRASflag
    }

    // Pad header to 284 bytes
    const int bytesWritten = static_cast<int>(stream.bytes().size());
    for (int i = bytesWritten; i < MRI_MGH_DATA_OFFSET; ++i) {
        stream << std::uint8_t(0);
    }

    // Voxel data
    int nVoxels = width * height * depth;
    for (int i = 0; i < nVoxels; ++i) {
        switch (type) {
            case MRI_UCHAR:
                stream << std::uint8_t(i % 256);
                break;
            case MRI_SHORT:
                stream << std::int16_t(i % 1000);
                break;
            case MRI_INT:
                stream << std::int32_t(i);
                break;
            case MRI_FLOAT:
                stream << float(i * 0.5f);
                break;
            default:
                stream << std::uint8_t(0);
                break;
        }
    }

    // Footer: scan parameters
    if (addScanParams) {
        stream << tr << flipAngle << te << ti << fov;
    }

    return stream.bytes();
}

//=============================================================================================================

bool TestMriIO::writeToFile(const std::string& path, const std::string& data)
{
    std::ofstream f(mne::path_from_utf8(path), std::ios::binary);
    if (!f.is_open())
        return false;
    f << data;
    f.close();
    return f.good();
}

//=============================================================================================================

std::string TestMriIO::findSubjectsDir()
{
    // Try environment variable first
    const char* subjectsDir = std::getenv("SUBJECTS_DIR"); // NOLINT(concurrency-mt-unsafe): read-only
    std::string envDir = subjectsDir != nullptr ? subjectsDir : "";
    if (!envDir.empty() && std::filesystem::is_directory(mne::path_from_utf8(envDir + "/sample/mri"))) {
        return envDir;
    }

    // Try standard MNE-sample-data location
#ifdef _WIN32
    const char* homeDir = std::getenv("USERPROFILE"); // NOLINT(concurrency-mt-unsafe): read-only
#else
    const char* homeDir = std::getenv("HOME"); // NOLINT(concurrency-mt-unsafe): read-only
#endif
    std::string home = homeDir != nullptr ? homeDir : "";
    std::string stdPath = home + "/mne_data/MNE-sample-data/subjects";
    if (std::filesystem::is_directory(mne::path_from_utf8(stdPath + "/sample/mri"))) {
        return stdPath;
    }

    return std::string();
}

//=============================================================================================================

void TestMriIO::initTestCase()
{
    MNE_VERIFY(m_tempDir.is_valid());

    m_sSubjectsDir = findSubjectsDir();
    if (!m_sSubjectsDir.empty()) {
        m_sMriDir = m_sSubjectsDir + "/sample/mri";
        m_bDataAvailable = true;
        Log::debug("Sample data found at {}", m_sMriDir);

        // Pre-load T1 volume for multiple tests
        std::string t1Path = m_sMriDir + "/T1.mgz";
        if (std::filesystem::exists(mne::path_from_utf8(t1Path))) {
            bool ok = MGHReader::read(t1Path, m_volT1, m_transT1, m_sMriDir, false);
            MNE_VERIFY2(ok, "Failed to pre-load T1.mgz in initTestCase");
        }
    } else {
        Log::debug("MNE sample data not found — skipping data-dependent tests");
    }
}

//=============================================================================================================
// MriTypes constant tests
//=============================================================================================================

void TestMriIO::testConstants()
{
    // Verify MGH format constants match FreeSurfer specification
    MNE_COMPARE(MRI_MGH_VERSION, 1);
    MNE_COMPARE(MRI_MGH_DATA_OFFSET, 284);
    MNE_COMPARE(MRI_UCHAR, 0);
    MNE_COMPARE(MRI_INT, 1);
    MNE_COMPARE(MRI_FLOAT, 3);
    MNE_COMPARE(MRI_SHORT, 4);
    MNE_COMPARE(MGH_TAG_MGH_XFORM, 31);

    // COR constants
    MNE_COMPARE(COR_NSLICE, 256);
    MNE_COMPARE(COR_WIDTH, 256);
    MNE_COMPARE(COR_HEIGHT, 256);
    MNE_VERIFY(fuzzyCompare(COR_PIXEL_SIZE, 1e-3f));
}

//=============================================================================================================
// MRIVolume unit tests
//=============================================================================================================

void TestMriIO::testVolDataDefaultConstruction()
{
    MRIVolume vol;

    // Default construction should leave fields at zero/default
    MNE_COMPARE(vol.version, 0);
    MNE_COMPARE(vol.width, 0);
    MNE_COMPARE(vol.height, 0);
    MNE_COMPARE(vol.depth, 0);
    MNE_COMPARE(vol.nframes, 0);
    MNE_COMPARE(vol.type, MRI_UCHAR);
    MNE_COMPARE(vol.dof, 0);
    MNE_COMPARE(vol.rasGood, false);
    MNE_VERIFY(fuzzyCompare(vol.xsize, 1.0f));
    MNE_VERIFY(fuzzyCompare(vol.ysize, 1.0f));
    MNE_VERIFY(fuzzyCompare(vol.zsize, 1.0f));

    // Default direction cosines (FreeSurfer defaults)
    MNE_VERIFY(fuzzyCompare(vol.x_ras[0], -1.0f));
    MNE_VERIFY(fuzzyCompare(1.0f + vol.x_ras[1], 1.0f)); // ~0
    MNE_VERIFY(fuzzyCompare(1.0f + vol.x_ras[2], 1.0f));
    MNE_VERIFY(fuzzyCompare(1.0f + vol.y_ras[0], 1.0f));
    MNE_VERIFY(fuzzyCompare(1.0f + vol.y_ras[1], 1.0f));
    MNE_VERIFY(fuzzyCompare(vol.y_ras[2], -1.0f));
    MNE_VERIFY(fuzzyCompare(1.0f + vol.z_ras[0], 1.0f));
    MNE_VERIFY(fuzzyCompare(vol.z_ras[1], 1.0f));
    MNE_VERIFY(fuzzyCompare(1.0f + vol.z_ras[2], 1.0f));

    // Center RAS defaults to zero
    MNE_VERIFY(fuzzyCompare(1.0f + vol.c_ras[0], 1.0f));
    MNE_VERIFY(fuzzyCompare(1.0f + vol.c_ras[1], 1.0f));
    MNE_VERIFY(fuzzyCompare(1.0f + vol.c_ras[2], 1.0f));

    // Should have no slices
    MNE_VERIFY(vol.slices.empty());
    MNE_VERIFY(vol.talairachXfmPath.empty());
}

//=============================================================================================================

void TestMriIO::testVolDataIsValid()
{
    MRIVolume vol;
    // Default-constructed should be invalid
    MNE_VERIFY(!vol.isValid());

    // Set version and dimensions — should become valid
    vol.version = MRI_MGH_VERSION;
    vol.width = 256;
    vol.height = 256;
    vol.depth = 256;
    MNE_VERIFY(vol.isValid());

    // Wrong version — invalid
    vol.version = 99;
    MNE_VERIFY(!vol.isValid());

    // Zero dimension — invalid
    vol.version = MRI_MGH_VERSION;
    vol.width = 0;
    MNE_VERIFY(!vol.isValid());
}

//=============================================================================================================

void TestMriIO::testVolDataComputeVox2Ras_identity()
{
    // With default direction cosines and 1mm voxels, center at origin,
    // and 256^3 volume, the vox2ras should produce known values.
    MRIVolume vol;
    vol.version = MRI_MGH_VERSION;
    vol.width = 256;
    vol.height = 256;
    vol.depth = 256;
    vol.xsize = 1.0f;
    vol.ysize = 1.0f;
    vol.zsize = 1.0f;
    // Default direction cosines: x=(-1,0,0), y=(0,0,-1), z=(0,1,0)
    // center at (0,0,0)

    const Transform3D<float> voxelToRas = vol.computeVox2Ras();
    const Matrix4f vox2ras = Map<const Matrix4f>(voxelToRas.data());

    // Check that it's a proper 4x4 with [0,0,0,1] bottom row
    MNE_VERIFY(fuzzyCompare(vox2ras(3, 0), 0.0f));
    MNE_VERIFY(fuzzyCompare(vox2ras(3, 1), 0.0f));
    MNE_VERIFY(fuzzyCompare(vox2ras(3, 2), 0.0f));
    MNE_VERIFY(fuzzyCompare(vox2ras(3, 3), 1.0f));

    // The diagonal should be (-0.001, 0, 0) for x, etc. (1mm / 1000)
    float eps = 1e-6f;
    MNE_VERIFY(std::abs(vox2ras(0, 0) - (-0.001f)) < eps); // x_ras[0]*xsize/1000
    MNE_VERIFY(std::abs(vox2ras(1, 2) - (0.001f)) < eps);  // z_ras[1]*zsize/1000

    // P0 = c_ras - M * center = 0 - M * 128
    // P0_x = 0 - (-0.001)*128 = 0.128
    MNE_VERIFY(std::abs(vox2ras(0, 3) - 0.128f) < eps);

    // Independent nibabel MGHHeader.get_vox2ras_tkr result for a 4 x 6 x 8 volume.
    // Scanner axes are intentionally different from the FreeSurfer surface axes.
    vol.width = 4;
    vol.height = 6;
    vol.depth = 8;
    vol.xsize = 0.8f;
    vol.ysize = 1.5f;
    vol.zsize = 2.0f;
    vol.x_ras = {1, 0, 0};
    vol.y_ras = {0, 1, 0};
    vol.z_ras = {0, 0, 1};
    vol.c_ras = {10.0f, 20.0f, 30.0f};
    Matrix4f expected;
    expected << -0.0008f, 0, 0, 0.0016f, 0, 0, 0.002f, -0.008f, 0, -0.0015f, 0, 0.0045f, 0, 0, 0, 1;
    const Transform3D<float> voxelToSurface = vol.computeVox2RasTkr();
    MNE_VERIFY((Map<const Matrix4f>(voxelToSurface.data()) - expected).cwiseAbs().maxCoeff() < 1e-8f);
    MNE_VERIFY(std::abs(vol.computeVox2Ras()[12] - 0.0084f) < eps);
}

//=============================================================================================================

void TestMriIO::testVolDataComputeVox2Ras_sampleGeometry()
{
    if (!m_bDataAvailable) {
        MNE_SKIP("Sample data not available");
    }

    // The T1.mgz from MNE sample data has known geometry
    MNE_VERIFY(m_volT1.isValid());

    const Transform3D<float> voxelToRas = m_volT1.computeVox2Ras();
    const Matrix4f vox2ras = Map<const Matrix4f>(voxelToRas.data());

    // Known values from previous successful test runs:
    // Voxel sizes: 1.0 x 1.0 x 1.0 mm
    // c_ras: -5.2736 9.0391 -27.2880
    // vox2ras(0,3) = 0.122726  (P0_x in meters)
    float eps = 1e-4f;
    MNE_VERIFY(std::abs(vox2ras(0, 3) - 0.122726f) < eps);
    MNE_VERIFY(std::abs(vox2ras(1, 3) - (-0.118961f)) < eps);
    MNE_VERIFY(std::abs(vox2ras(2, 3) - 0.100712f) < eps);

    // Diagonal should be close to ±0.001 (1mm voxels in meters)
    MNE_VERIFY(std::abs(std::abs(vox2ras(0, 0)) - 0.001f) < eps);
}

//=============================================================================================================
// MGHReader tests
//=============================================================================================================

void TestMriIO::testMghReadT1()
{
    if (!m_bDataAvailable) {
        MNE_SKIP("Sample data not available");
    }

    // T1 was pre-loaded in initTestCase
    MNE_VERIFY(m_volT1.isValid());
    MNE_COMPARE(m_volT1.version, MRI_MGH_VERSION);
    MNE_COMPARE(m_volT1.width, 256);
    MNE_COMPARE(m_volT1.height, 256);
    MNE_COMPARE(m_volT1.depth, 256);
    MNE_COMPARE(m_volT1.nframes, 1);
    MNE_COMPARE(m_volT1.type, MRI_UCHAR);
    MNE_VERIFY(m_volT1.rasGood);
    MNE_VERIFY(fuzzyCompare(m_volT1.xsize, 1.0f));
    MNE_VERIFY(fuzzyCompare(m_volT1.ysize, 1.0f));
    MNE_VERIFY(fuzzyCompare(m_volT1.zsize, 1.0f));

    // Should have 256 slices (one per depth)
    MNE_COMPARE(m_volT1.slices.size(), 256);

    // Verify scan parameters were parsed from footer
    MNE_VERIFY(m_volT1.TR > 0.0f);        // T1 MPRAGE has non-zero TR
    MNE_VERIFY(m_volT1.flipAngle > 0.0f); // Non-zero flip angle
}

//=============================================================================================================

void TestMriIO::testMghReadBrain()
{
    if (!m_bDataAvailable) {
        MNE_SKIP("Sample data not available");
    }

    std::string brainPath = m_sMriDir + "/brain.mgz";
    if (!std::filesystem::exists(mne::path_from_utf8(brainPath))) {
        MNE_SKIP("brain.mgz not found");
    }

    MRIVolume vol;
    std::vector<mne::Transform> trans;
    bool ok = MGHReader::read(brainPath, vol, trans, m_sMriDir, false);
    MNE_VERIFY(ok);
    MNE_VERIFY(vol.isValid());
    MNE_COMPARE(vol.width, 256);
    MNE_COMPARE(vol.height, 256);
    MNE_COMPARE(vol.depth, 256);
    MNE_COMPARE(vol.slices.size(), 256);

    // brain.mgz should have the same geometry as T1 (same volume, just skull-stripped)
    float eps = 1e-4f;
    MNE_VERIFY(std::abs(vol.c_ras[0] - m_volT1.c_ras[0]) < eps);
    MNE_VERIFY(std::abs(vol.c_ras[1] - m_volT1.c_ras[1]) < eps);
    MNE_VERIFY(std::abs(vol.c_ras[2] - m_volT1.c_ras[2]) < eps);
}

//=============================================================================================================

void TestMriIO::testMghHeaderGeometry()
{
    if (!m_bDataAvailable) {
        MNE_SKIP("Sample data not available");
    }

    // Verify direction cosines are valid unit vectors
    float lenX = std::sqrt(m_volT1.x_ras[0] * m_volT1.x_ras[0] + m_volT1.x_ras[1] * m_volT1.x_ras[1] + m_volT1.x_ras[2] * m_volT1.x_ras[2]);
    float lenY = std::sqrt(m_volT1.y_ras[0] * m_volT1.y_ras[0] + m_volT1.y_ras[1] * m_volT1.y_ras[1] + m_volT1.y_ras[2] * m_volT1.y_ras[2]);
    float lenZ = std::sqrt(m_volT1.z_ras[0] * m_volT1.z_ras[0] + m_volT1.z_ras[1] * m_volT1.z_ras[1] + m_volT1.z_ras[2] * m_volT1.z_ras[2]);

    float eps = 1e-5f;
    MNE_VERIFY(std::abs(lenX - 1.0f) < eps);
    MNE_VERIFY(std::abs(lenY - 1.0f) < eps);
    MNE_VERIFY(std::abs(lenZ - 1.0f) < eps);
}

//=============================================================================================================

void TestMriIO::testMghSliceTransforms()
{
    if (!m_bDataAvailable) {
        MNE_SKIP("Sample data not available");
    }

    MNE_COMPARE(m_volT1.slices.size(), 256);

    // Each slice should have valid dimensions and pixel data
    for (int k = 0; k < int(m_volT1.slices.size()); ++k) {
        const MRISlice& slice = m_volT1.slices[k];
        MNE_COMPARE(slice.width, 256);
        MNE_COMPARE(slice.height, 256);
        MNE_COMPARE(slice.pixels.size(), 256 * 256);
        MNE_COMPARE(slice.pixelFormat, FIFFV_MRI_PIXEL_BYTE);

        // Pixel dimensions should be in meters (1mm = 0.001m)
        float eps = 1e-6f;
        MNE_VERIFY(std::abs(slice.dimx - 0.001f) < eps);
        MNE_VERIFY(std::abs(slice.dimy - 0.001f) < eps);

        // Each slice transform should have correct coordinate frames
        MNE_COMPARE(slice.trans.from, FIFFV_COORD_MRI_SLICE);
        MNE_COMPARE(slice.trans.to, FIFFV_COORD_MRI);
    }

    // First and last slice should have different origin translations
    // The slice origin = vox2ras * [0, 0, k, 1]^T, so translation differs
    // by vox2ras.col(2) * 255 across the volume
    Vector3f t0(mne::matrix_view(m_volT1.slices[0].trans.trans)[0, 3],
                mne::matrix_view(m_volT1.slices[0].trans.trans)[1, 3],
                mne::matrix_view(m_volT1.slices[0].trans.trans)[2, 3]);
    Vector3f t255(mne::matrix_view(m_volT1.slices[255].trans.trans)[0, 3],
                  mne::matrix_view(m_volT1.slices[255].trans.trans)[1, 3],
                  mne::matrix_view(m_volT1.slices[255].trans.trans)[2, 3]);
    float dist = (t255 - t0).norm();
    MNE_VERIFY(dist > 0.01f); // Should be ~0.255 m (255 × 1mm)
}

//=============================================================================================================

void TestMriIO::testMghInvalidFile()
{
    MRIVolume vol;
    std::vector<mne::Transform> trans;

    // Non-existent file
    bool ok = MGHReader::read("/nonexistent/file.mgz", vol, trans);
    MNE_VERIFY(!ok);

    // Create a file that is too small
    std::string tinyFile = mne::utf8_from_path(m_tempDir.path()) + "/tiny.mgh";
    {
        std::ofstream f(mne::path_from_utf8(tinyFile), std::ios::binary);
        MNE_VERIFY(f.is_open());
        f << "TOO_SMALL";
        f.close();
    }
    ok = MGHReader::read(tinyFile, vol, trans);
    MNE_VERIFY(!ok);

    // Create a file with wrong version
    std::string badVersion = mne::utf8_from_path(m_tempDir.path()) + "/badversion.mgh";
    {
        std::ofstream f(mne::path_from_utf8(badVersion), std::ios::binary);
        MNE_VERIFY(f.is_open());
        BigEndianBytes ds;
        std::int32_t wrongVersion = 99;
        ds << wrongVersion;
        f << ds.bytes();
        // Pad to at least 284 bytes
        const std::string padding(280, '\0');
        f << padding;
        f.close();
    }
    ok = MGHReader::read(badVersion, vol, trans);
    MNE_VERIFY(!ok);

    const auto valid = createSyntheticMgh(4, 4, 3, MRI_UCHAR, true);
    for (int offset : {4, 8, 12, 16, 30}) {
        auto malformed = valid;
        malformed.replace(offset, 4, 4, '\0');
        MNE_VERIFY(writeToFile(badVersion, malformed));
        MNE_VERIFY(!MGHReader::read(badVersion, vol, trans));
    }
    auto truncated = valid;
    truncated[19] = 2;
    MNE_VERIFY(writeToFile(badVersion, truncated));
    MNE_VERIFY(!MGHReader::read(badVersion, vol, trans));
}

//=============================================================================================================

void TestMriIO::testCorFifWriteRead()
{
    if (!m_bDataAvailable) {
        MNE_SKIP("Sample data not available");
    }

    // Write COR.fif from T1 data, then read it back and verify structure
    std::string corFifPath = mne::utf8_from_path(m_tempDir.path()) + "/COR_test.fif";

    bool ok = CORFIFFWriter::write(corFifPath, m_volT1.slices, m_transT1);
    MNE_VERIFY2(ok, "CORFIFFWriter::write failed");
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(corFifPath)));

    // Verify file size is reasonable (256 slices × 256×256 bytes + overhead ≈ 16MB)
    const std::uintmax_t fileSize = std::filesystem::file_size(mne::path_from_utf8(corFifPath));
    MNE_VERIFY(fileSize > 10 * 1024 * 1024); // > 10 MB
    MNE_VERIFY(fileSize < 30 * 1024 * 1024); // < 30 MB

    // Read back and verify FIFF structure
    const std::filesystem::path file = mne::path_from_utf8(corFifPath);
    FIFFStream stream(mne::path_from_utf8(corFifPath));
    MNE_VERIFY(stream.open());

    // Find and verify blocks
    // The file should have FIFFB_MRI block
    std::optional<FIFFTag> tag;
    bool foundMriBlock = false;
    bool foundMriSet = false;
    int sliceCount = 0;

    // Scan through the file tags
    stream.byte_stream().seek(0);
    while (!stream.byte_stream().at_end()) {
        tag = stream.read_tag();
        if (!tag)
            break;

        if (tag->kind == FIFF_BLOCK_START) {
            fiff_int_t blockKind = *tag->to_int();
            if (blockKind == FIFFB_MRI)
                foundMriBlock = true;
            if (blockKind == FIFFB_MRI_SET)
                foundMriSet = true;
            if (blockKind == FIFFB_MRI_SLICE)
                sliceCount++;
        }
    }

    MNE_VERIFY2(foundMriBlock, "No FIFFB_MRI block found");
    MNE_VERIFY2(foundMriSet, "No FIFFB_MRI_SET block found");
    MNE_COMPARE(sliceCount, 256);

    stream.close();
}

//=============================================================================================================
// Synthetic MGH unit tests (no sample data needed)
//=============================================================================================================

void TestMriIO::testMghReadSyntheticUchar()
{
    // 4×4×2 UCHAR volume with RAS info
    std::string mghData = createSyntheticMgh(4, 4, 2, MRI_UCHAR, true);
    std::string path = mne::utf8_from_path(m_tempDir.path()) + "/synth_uchar.mgh";
    MNE_VERIFY(writeToFile(path, mghData));

    MRIVolume vol;
    std::vector<mne::Transform> trans;
    bool ok = MGHReader::read(path, vol, trans);
    MNE_VERIFY(ok);
    MNE_VERIFY(vol.isValid());
    MNE_COMPARE(vol.width, 4);
    MNE_COMPARE(vol.height, 4);
    MNE_COMPARE(vol.depth, 2);
    MNE_COMPARE(vol.type, MRI_UCHAR);
    MNE_VERIFY(vol.rasGood);
    MNE_COMPARE(vol.slices.size(), 2);
    MNE_COMPARE(vol.slices[0].pixelFormat, FIFFV_MRI_PIXEL_BYTE);
    MNE_COMPARE(vol.slices[0].pixels.size(), 16);

    // Verify first pixel values (cycling through 0..255)
    MNE_COMPARE(static_cast<int>(vol.slices[0].pixels[0]), 0);
    MNE_COMPARE(static_cast<int>(vol.slices[0].pixels[1]), 1);
}

//=============================================================================================================

void TestMriIO::testMghReadSyntheticShort()
{
    std::string mghData = createSyntheticMgh(4, 4, 2, MRI_SHORT, true);
    std::string path = mne::utf8_from_path(m_tempDir.path()) + "/synth_short.mgh";
    MNE_VERIFY(writeToFile(path, mghData));

    MRIVolume vol;
    std::vector<mne::Transform> trans;
    bool ok = MGHReader::read(path, vol, trans);
    MNE_VERIFY(ok);
    MNE_VERIFY(vol.isValid());
    MNE_COMPARE(vol.type, MRI_SHORT);
    MNE_COMPARE(vol.slices.size(), 2);
    MNE_COMPARE(vol.slices[0].pixelFormat, FIFFV_MRI_PIXEL_WORD);
    MNE_COMPARE(vol.slices[0].pixelsWord.size(), 16);

    // Verify first pixel values
    MNE_COMPARE(static_cast<int>(vol.slices[0].pixelsWord[0]), 0);
    MNE_COMPARE(static_cast<int>(vol.slices[0].pixelsWord[1]), 1);

    // Air in a CT has -1000 Hounsfield units: negative values keep their sign in every slice
    const std::int16_t air = mne::to_big_endian(std::int16_t{-1000});
    std::memcpy(mghData.data() + MRI_MGH_DATA_OFFSET + 2 * 20, &air, 2);
    MNE_VERIFY(writeToFile(path, mghData));
    MNE_VERIFY(MGHReader::read(path, vol, trans));
    const std::vector<float> values = vol.voxelDataAsFloat();
    MNE_COMPARE(values.size(), 32);
    for (int i = 0; i < 32; ++i) {
        MNE_COMPARE(values[static_cast<std::size_t>(i)], i == 20 ? -1000.0f : static_cast<float>(i));
    }
    MNE_COMPARE(vol.slices[0].pixelFormat, vol.slices[1].pixelFormat);
}

//=============================================================================================================

void TestMriIO::testMghReadSyntheticInt()
{
    std::string mghData = createSyntheticMgh(4, 4, 2, MRI_INT, true);
    std::string path = mne::utf8_from_path(m_tempDir.path()) + "/synth_int.mgh";
    MNE_VERIFY(writeToFile(path, mghData));

    MRIVolume vol;
    std::vector<mne::Transform> trans;
    bool ok = MGHReader::read(path, vol, trans);
    MNE_VERIFY(ok);
    MNE_VERIFY(vol.isValid());
    MNE_COMPARE(vol.type, MRI_INT);
    MNE_COMPARE(vol.slices.size(), 2);
    // INT is converted to FLOAT in the reader
    MNE_COMPARE(vol.slices[0].pixelFormat, FIFFV_MRI_PIXEL_FLOAT);
    MNE_COMPARE(vol.slices[0].pixelsFloat.size(), 16);

    // Verify conversion: voxel i -> float(i)
    float eps = 1e-5f;
    MNE_VERIFY(std::abs(vol.slices[0].pixelsFloat[0] - 0.0f) < eps);
    MNE_VERIFY(std::abs(vol.slices[0].pixelsFloat[1] - 1.0f) < eps);
}

//=============================================================================================================

void TestMriIO::testMghReadSyntheticFloat()
{
    std::string mghData = createSyntheticMgh(4, 4, 2, MRI_FLOAT, true);
    std::string path = mne::utf8_from_path(m_tempDir.path()) + "/synth_float.mgh";
    MNE_VERIFY(writeToFile(path, mghData));

    MRIVolume vol;
    std::vector<mne::Transform> trans;
    bool ok = MGHReader::read(path, vol, trans);
    MNE_VERIFY(ok);
    MNE_VERIFY(vol.isValid());
    MNE_COMPARE(vol.type, MRI_FLOAT);
    MNE_COMPARE(vol.slices.size(), 2);
    MNE_COMPARE(vol.slices[0].pixelFormat, FIFFV_MRI_PIXEL_FLOAT);
    MNE_COMPARE(vol.slices[0].pixelsFloat.size(), 16);

    // Verify values: voxel i -> i * 0.5f
    float eps = 1e-5f;
    MNE_VERIFY(std::abs(vol.slices[0].pixelsFloat[0] - 0.0f) < eps);
    MNE_VERIFY(std::abs(vol.slices[0].pixelsFloat[1] - 0.5f) < eps);
    MNE_VERIFY(std::abs(vol.slices[0].pixelsFloat[2] - 1.0f) < eps);
}

//=============================================================================================================

void TestMriIO::testMghDefaultDirectionCosines()
{
    // Create MGH with goodRASflag = 0 → defaults should be used
    std::string mghData = createSyntheticMgh(4, 4, 2, MRI_UCHAR, false);
    std::string path = mne::utf8_from_path(m_tempDir.path()) + "/synth_noras.mgh";
    MNE_VERIFY(writeToFile(path, mghData));

    MRIVolume vol;
    std::vector<mne::Transform> trans;
    bool ok = MGHReader::read(path, vol, trans);
    MNE_VERIFY(ok);
    MNE_VERIFY(vol.isValid());
    MNE_VERIFY(!vol.rasGood);

    // Default direction cosines: x=(-1,0,0), y=(0,0,-1), z=(0,1,0)
    float eps = 1e-6f;
    MNE_VERIFY(std::abs(vol.x_ras[0] - (-1.0f)) < eps);
    MNE_VERIFY(std::abs(vol.x_ras[1]) < eps);
    MNE_VERIFY(std::abs(vol.x_ras[2]) < eps);
    MNE_VERIFY(std::abs(vol.y_ras[0]) < eps);
    MNE_VERIFY(std::abs(vol.y_ras[1]) < eps);
    MNE_VERIFY(std::abs(vol.y_ras[2] - (-1.0f)) < eps);
    MNE_VERIFY(std::abs(vol.z_ras[0]) < eps);
    MNE_VERIFY(std::abs(vol.z_ras[1] - 1.0f) < eps);
    MNE_VERIFY(std::abs(vol.z_ras[2]) < eps);

    // Default voxel sizes should be 1mm
    MNE_VERIFY(fuzzyCompare(vol.xsize, 1.0f));
    MNE_VERIFY(fuzzyCompare(vol.ysize, 1.0f));
    MNE_VERIFY(fuzzyCompare(vol.zsize, 1.0f));
}

//=============================================================================================================

void TestMriIO::testMghFooterScanParams()
{
    // Create MGH with footer containing scan parameters
    float testTR = 2300.0f;
    float testFlip = 0.1396f; // ~8 degrees in radians
    float testTE = 2.98f;
    float testTI = 900.0f;
    float testFoV = 256.0f;

    std::string mghData = createSyntheticMgh(2, 2, 2, MRI_UCHAR, true,
                                             true, testTR, testFlip, testTE, testTI, testFoV);
    std::string path = mne::utf8_from_path(m_tempDir.path()) + "/synth_footer.mgh";
    MNE_VERIFY(writeToFile(path, mghData));

    MRIVolume vol;
    std::vector<mne::Transform> trans;
    bool ok = MGHReader::read(path, vol, trans);
    MNE_VERIFY(ok);
    MNE_VERIFY(vol.isValid());

    // Verify scan parameters were read from footer
    float eps = 1e-2f;
    MNE_VERIFY2(std::abs(vol.TR - testTR) < eps,
                std::format("TR: expected {}, got {}", testTR, vol.TR));
    MNE_VERIFY(std::abs(vol.flipAngle - testFlip) < eps);
    MNE_VERIFY(std::abs(vol.TE - testTE) < eps);
    MNE_VERIFY(std::abs(vol.TI - testTI) < eps);
    MNE_VERIFY(std::abs(vol.FoV - testFoV) < eps);
}

//=============================================================================================================

void TestMriIO::testMghFooterTalairachTag_data()
{
    mne::test::add_column<std::string>("tagData");
    mne::test::new_row("exact length") << std::string("talairach.xfm");
    // FreeSurfer's mriio writes strlen + 1 bytes, so the tag ends with the terminating NUL
    mne::test::new_row("NUL terminated") << std::string("talairach.xfm", 14);
}

void TestMriIO::testMghFooterTalairachTag()
{
    MNE_FETCH(std::string, tagData);

    // Create an MGH with a TAG_MGH_XFORM in the footer pointing to a dummy xfm
    std::string mghData = createSyntheticMgh(2, 2, 2, MRI_UCHAR, true, true, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f);

    // Append TAG_MGH_XFORM tag
    const std::string& xfmPath = tagData;
    BigEndianBytes tagStream;
    tagStream << std::int32_t(MGH_TAG_MGH_XFORM);           // tag type
    tagStream << static_cast<std::int64_t>(xfmPath.size()); // tag length (int64 for new tags)
    tagStream.writeRawData(xfmPath.data(), xfmPath.size());
    mghData += tagStream.bytes();

    std::string path = mne::utf8_from_path(m_tempDir.path()) + "/synth_xfm.mgh";
    MNE_VERIFY(writeToFile(path, mghData));

    // Create a dummy .xfm file in a transforms/ subdirectory
    std::string xfmDir = mne::utf8_from_path(m_tempDir.path()) + "/transforms";
    std::filesystem::create_directories(mne::path_from_utf8(xfmDir));
    std::string xfmFilePath = xfmDir + "/talairach.xfm";
    {
        std::ofstream f(mne::path_from_utf8(xfmFilePath));
        MNE_VERIFY(f.is_open());
        f << "MNI Transform File\n";
        f << "% id\n";
        f << "Transform_Type = Linear;\n";
        f << "Linear_Transform =\n";
        f << "1.0 0.0 0.0 0.0\n";
        f << "0.0 1.0 0.0 0.0\n";
        f << "0.0 0.0 1.0 0.0 ;\n";
        f.close();
    }

    MRIVolume vol;
    std::vector<mne::Transform> trans;
    bool ok = MGHReader::read(path, vol, trans, utf8_from_path(m_tempDir.path()));
    MNE_VERIFY(ok);
    MNE_VERIFY(!vol.talairachXfmPath.empty());
    MNE_COMPARE(vol.talairachXfmPath, std::string("talairach.xfm"));

    // Surface RAS -> RAS, then the Talairach chain (MNE-C mne_mri_add_talairach_transforms)
    MNE_COMPARE(trans.size(), 4);
    MNE_COMPARE(trans[0].from, FIFFV_COORD_MRI);
    MNE_COMPARE(trans[0].to, FIFFV_MNE_COORD_RAS);
    MNE_COMPARE(trans[1].from, FIFFV_MNE_COORD_RAS);
    MNE_COMPARE(trans[1].to, FIFFV_MNE_COORD_MNI_TAL);
    MNE_COMPARE(trans[2].to, FIFFV_MNE_COORD_FS_TAL_GTZ);
    MNE_COMPARE(trans[3].to, FIFFV_MNE_COORD_FS_TAL_LTZ);
}

//=============================================================================================================

void TestMriIO::testMghUnsupportedDataType()
{
    // Create MGH with an unsupported data type (MRI_BITMAP = 5)
    BigEndianBytes stream;
    stream << std::int32_t(MRI_MGH_VERSION)
           << std::int32_t(4) << std::int32_t(4) << std::int32_t(2)
           << std::int32_t(1) << std::int32_t(MRI_BITMAP) << std::int32_t(0);
    stream << std::int16_t(0);
    // Pad header
    for (int i = static_cast<int>(stream.bytes().size()); i < MRI_MGH_DATA_OFFSET; ++i)
        stream << std::uint8_t(0);
    // Write some dummy voxel data (1 byte per voxel for bitmap)
    for (int i = 0; i < 4 * 4 * 2; ++i)
        stream << std::uint8_t(0);

    std::string path = mne::utf8_from_path(m_tempDir.path()) + "/synth_bitmap.mgh";
    MNE_VERIFY(writeToFile(path, stream.bytes()));

    MRIVolume vol;
    std::vector<mne::Transform> trans;
    bool ok = MGHReader::read(path, vol, trans);
    MNE_VERIFY(!ok); // Should fail for unsupported type
}

//=============================================================================================================

void TestMriIO::testMghCorruptedMgz()
{
    // Write random bytes with .mgz extension — decompression should fail
    std::string path = mne::utf8_from_path(m_tempDir.path()) + "/corrupt.mgz";
    {
        std::ofstream f(mne::path_from_utf8(path), std::ios::binary);
        MNE_VERIFY(f.is_open());
        const std::string garbage(1024, 'X');
        f << garbage;
        f.close();
    }

    MRIVolume vol;
    std::vector<mne::Transform> trans;
    bool ok = MGHReader::read(path, vol, trans);
    MNE_VERIFY(!ok);
}

//=============================================================================================================

void TestMriIO::testMghEmptyFile()
{
    // Empty .mgh file
    std::string path = mne::utf8_from_path(m_tempDir.path()) + "/empty.mgh";
    {
        std::ofstream f(mne::path_from_utf8(path), std::ios::binary);
        MNE_VERIFY(f.is_open());
        f.close();
    }

    MRIVolume vol;
    std::vector<mne::Transform> trans;
    bool ok = MGHReader::read(path, vol, trans);
    MNE_VERIFY(!ok);

    // Empty .mgz file
    std::string pathMgz = mne::utf8_from_path(m_tempDir.path()) + "/empty.mgz";
    {
        std::ofstream f(mne::path_from_utf8(pathMgz), std::ios::binary);
        MNE_VERIFY(f.is_open());
        f.close();
    }
    ok = MGHReader::read(pathMgz, vol, trans);
    MNE_VERIFY(!ok);
}

//=============================================================================================================

void TestMriIO::testCorFifWriteReadSynthetic()
{
    // Create a small synthetic volume AND round-trip through COR.fif
    // This test does not require sample data
    std::string mghData = createSyntheticMgh(4, 4, 3, MRI_UCHAR, true);
    std::string mghPath = mne::utf8_from_path(m_tempDir.path()) + "/synth_roundtrip.mgh";
    MNE_VERIFY(writeToFile(mghPath, mghData));

    MRIVolume vol;
    std::vector<mne::Transform> trans;
    bool ok = MGHReader::read(mghPath, vol, trans);
    MNE_VERIFY(ok);
    MNE_COMPARE(vol.slices.size(), 3);

    // Scanner axes are +X, +Y, +Z while tkregister axes are -X, -Z, +Y.
    // Compare the composed transform at every voxel of this translated, anisotropic grid.
    BigEndianBytes geometry;
    geometry << 1.5f << 2.0f << 2.5f << 1.0f << 0.0f << 0.0f << 0.0f << 1.0f << 0.0f << 0.0f << 0.0f << 1.0f << 10.0f << -20.0f << 30.0f;
    mghData.replace(30, geometry.bytes().size(), geometry.bytes());
    MNE_VERIFY(writeToFile(mghPath, mghData));
    MNE_VERIFY(MGHReader::read(mghPath, vol, trans));
    MNE_COMPARE(trans.size(), 1);
    const Transform3D<float> voxelToSurface = vol.computeVox2RasTkr();
    const Matrix4f scanner = Eigen::Map<const Eigen::Matrix4f>(trans.front().trans.data()) * Map<const Matrix4f>(voxelToSurface.data());
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 3; ++k) {
                const Vector4f pos = scanner * Vector4f(static_cast<float>(i), static_cast<float>(j), static_cast<float>(k), 1);
                const Vector4f expected(0.007f + static_cast<float>(i) * 0.0015f, -0.024f + static_cast<float>(j) * 0.002f, 0.02625f + static_cast<float>(k) * 0.0025f, 1);
                MNE_VERIFY((pos - expected).cwiseAbs().maxCoeff() < 1e-8f);
            }

    // Write to COR.fif
    std::string corPath = mne::utf8_from_path(m_tempDir.path()) + "/COR_synth.fif";
    auto truncated = vol.slices;
    truncated.back().pixels.pop_back();
    MNE_VERIFY(!CORFIFFWriter::write(corPath, truncated, trans));
    MNE_VERIFY(!std::filesystem::exists(mne::path_from_utf8(corPath)));
    ok = CORFIFFWriter::write(corPath, vol.slices, trans);
    MNE_VERIFY(ok);
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(corPath)));

    // Read back and verify structure
    FIFFStream stream(mne::path_from_utf8(corPath));
    MNE_VERIFY(stream.open());

    std::optional<FIFFTag> tag;
    int sliceCount = 0;
    stream.byte_stream().seek(0);
    while (!stream.byte_stream().at_end()) {
        tag = stream.read_tag();
        if (!tag)
            break;
        if (tag->kind == FIFF_BLOCK_START) {
            fiff_int_t blockKind = *tag->to_int();
            if (blockKind == FIFFB_MRI_SLICE)
                sliceCount++;
        }
    }
    MNE_COMPARE(sliceCount, 3);
    stream.close();
}

//=============================================================================================================

void TestMriIO::testMghT1VoxelChecksum()
{
    if (!m_bDataAvailable || !m_volT1.isValid())
        MNE_SKIP("Sample data not available");

    // FNV-1a over the float voxels pins the decoded intensities, not only the geometry
    std::uint64_t hash = 1469598103934665603ULL;
    double sum = 0.0;
    for (const float v : m_volT1.voxelDataAsFloat()) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ULL;
        sum += v;
    }
    MNE_COMPARE(hash, std::uint64_t{0x739b754670d00383ULL});
    MNE_COMPARE(sum, 375391345.0);
}

//=============================================================================================================

void TestMriIO::cleanupTestCase()
{
    // m_tempDir cleans up automatically
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestMriIO, MNE_TEST(testConstants), MNE_TEST(testVolDataDefaultConstruction), MNE_TEST(testVolDataIsValid), MNE_TEST(testVolDataComputeVox2Ras_identity), MNE_TEST(testVolDataComputeVox2Ras_sampleGeometry), MNE_TEST(testMghReadT1), MNE_TEST(testMghReadBrain), MNE_TEST(testMghHeaderGeometry), MNE_TEST(testMghSliceTransforms), MNE_TEST(testMghT1VoxelChecksum), MNE_TEST(testMghInvalidFile), MNE_TEST(testMghReadSyntheticUchar), MNE_TEST(testMghReadSyntheticShort), MNE_TEST(testMghReadSyntheticInt), MNE_TEST(testMghReadSyntheticFloat), MNE_TEST(testMghDefaultDirectionCosines), MNE_TEST(testMghFooterScanParams), MNE_TEST_DATA(testMghFooterTalairachTag), MNE_TEST(testMghUnsupportedDataType), MNE_TEST(testMghCorruptedMgz), MNE_TEST(testMghEmptyFile), MNE_TEST(testCorFifWriteRead), MNE_TEST(testCorFifWriteReadSynthetic))
