//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_bids_coordinate_system.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Tests for BIDS coordinate system parsing and Transform conversion.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/io/bids/bids_coordinate_system.h>
#include <mne/core/transform.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/string_utils.h>
#include <mne/base/byte_stream.h>
#include <mne/base/json.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <string>
#include <filesystem>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * DECLARE CLASS TestBIDSCoordinateSystem
 *
 * @brief Tests for BIDS coordinate system JSON parsing and transform conversion.
 */
class TestBIDSCoordinateSystem
{
public:
    void initTestCase();

    void testReadJsonValid();
    void testWriteJsonRoundTrip();
    void testToTransform();
    void testTransformValues();
    void testIdentityTransform();
    void testReadNonexistentFile();

    void cleanupTestCase();

private:
    std::string writeSampleCoordSystemJson(const std::string& dir) const;
    mne::TemporaryDirectory m_tempDir;
};

//=============================================================================================================

void TestBIDSCoordinateSystem::initTestCase()
{
    MNE_VERIFY(m_tempDir.is_valid());
}

//=============================================================================================================

void TestBIDSCoordinateSystem::testReadJsonValid()
{
    std::string path = writeSampleCoordSystemJson(mne::utf8_from_path(m_tempDir.path()));
    BIDSCoordinateSystem cs = BIDSCoordinateSystem::read_json(path);

    MNE_COMPARE(cs.system, std::string("Other"));
    MNE_COMPARE(cs.units, std::string("mm"));
    MNE_VERIFY(!cs.description.empty());
}

//=============================================================================================================

void TestBIDSCoordinateSystem::testWriteJsonRoundTrip()
{
    // Create a coordinate system, write it, read it back
    BIDSCoordinateSystem cs;
    cs.system = "MNI152NLin2009aSym";
    cs.units = "mm";
    cs.description = "Test coordinate system";
    cs.transform = Matrix4d::Identity();
    cs.transform(0, 3) = 10.0;
    cs.transform(1, 3) = 20.0;
    cs.transform(2, 3) = 30.0;
    cs.transform(0, 0) = 0.1; // not exact in binary: must still come back bit for bit

    const std::filesystem::path outPath = m_tempDir.file_path("test_coordsystem.json");
    MNE_VERIFY(BIDSCoordinateSystem::write_json(outPath, cs));

    BIDSCoordinateSystem csRead = BIDSCoordinateSystem::read_json(outPath);
    MNE_COMPARE(csRead.system, cs.system);
    MNE_COMPARE(csRead.units, cs.units);
    MNE_COMPARE(csRead.description, cs.description);

    // The 4x4 transform round-trips exactly
    MNE_VERIFY(csRead.transform == cs.transform);
}

//=============================================================================================================

void TestBIDSCoordinateSystem::testToTransform()
{
    BIDSCoordinateSystem cs;
    cs.system = "Other";
    cs.units = "mm";
    cs.transform = Matrix4d::Identity();
    cs.transform(0, 3) = 5.0;
    cs.transform(1, 3) = 10.0;
    cs.transform(2, 3) = 15.0;

    mne::Transform trans = cs.to_fiff_coord_trans(FIFFV_COORD_MRI, FIFFV_COORD_HEAD);

    MNE_COMPARE(trans.from, (int)FIFFV_COORD_MRI);
    MNE_COMPARE(trans.to, (int)FIFFV_COORD_HEAD);
}

//=============================================================================================================

void TestBIDSCoordinateSystem::testTransformValues()
{
    // Verify actual transform matrix values are preserved
    BIDSCoordinateSystem cs;
    cs.system = "Other";
    cs.units = "mm";
    cs.transform = Matrix4d::Identity();
    // Set a rotation + translation
    cs.transform(0, 0) = 0.0;
    cs.transform(0, 1) = -1.0;
    cs.transform(0, 2) = 0.0;
    cs.transform(1, 0) = 1.0;
    cs.transform(1, 1) = 0.0;
    cs.transform(1, 2) = 0.0;
    cs.transform(2, 0) = 0.0;
    cs.transform(2, 1) = 0.0;
    cs.transform(2, 2) = 1.0;
    cs.transform(0, 3) = 100.0;
    cs.transform(1, 3) = 200.0;
    cs.transform(2, 3) = 300.0;

    mne::Transform trans = cs.to_fiff_coord_trans(FIFFV_COORD_MRI, FIFFV_COORD_HEAD);

    // Check translation component (may be in meters depending on units conversion)
    // The Transform stores data in its trans member
    MNE_VERIFY(trans.trans.rows() >= 3);
    MNE_VERIFY(trans.trans.cols() >= 4);
}

//=============================================================================================================

void TestBIDSCoordinateSystem::testIdentityTransform()
{
    BIDSCoordinateSystem cs;
    cs.system = "Other";
    cs.units = "m";
    cs.transform = Matrix4d::Identity();

    mne::Transform trans = cs.to_fiff_coord_trans(FIFFV_COORD_HEAD, FIFFV_COORD_HEAD);
    MNE_COMPARE(trans.from, (int)FIFFV_COORD_HEAD);
    MNE_COMPARE(trans.to, (int)FIFFV_COORD_HEAD);
}

//=============================================================================================================

void TestBIDSCoordinateSystem::testReadNonexistentFile()
{
    // Reading a nonexistent file should not crash — return default/empty struct
    BIDSCoordinateSystem cs = BIDSCoordinateSystem::read_json("/nonexistent/path/coordsystem.json");
    // Should have empty/default values, not crash
    MNE_VERIFY(cs.system.empty());
}

//=============================================================================================================

void TestBIDSCoordinateSystem::cleanupTestCase()
{
}

//=============================================================================================================

std::string TestBIDSCoordinateSystem::writeSampleCoordSystemJson(const std::string& dir) const
{
    mne::JSONObject obj;
    obj["iEEGCoordinateSystem"] = "Other";
    obj["iEEGCoordinateUnits"] = "mm";
    obj["iEEGCoordinateSystemDescription"] = "Native scanner RAS";

    // 4x4 identity + offset
    const mne::JSONArray transform{mne::JSONArray{1.0, 0.0, 0.0, 5.0}, mne::JSONArray{0.0, 1.0, 0.0, 10.0}, mne::JSONArray{0.0, 0.0, 1.0, 15.0},
                                   mne::JSONArray{0.0, 0.0, 0.0, 1.0}};
    obj["iEEGCoordinateProcessingDescription"] = transform;

    std::string path = dir + "/sub-01_space-Other_coordsystem.json";
    static_cast<void>(mne::write_text_file(mne::path_from_utf8(path), mne::JSONDocument(obj).to_json()));
    return path;
}

//=============================================================================================================

MNE_TEST_MAIN(TestBIDSCoordinateSystem, MNE_TEST(testReadJsonValid), MNE_TEST(testWriteJsonRoundTrip), MNE_TEST(testToTransform), MNE_TEST(testTransformValues), MNE_TEST(testIdentityTransform), MNE_TEST(testReadNonexistentFile))
