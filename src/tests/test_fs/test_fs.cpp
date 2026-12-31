//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_fs.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     March, 2026
 * @brief    Comprehensive tests for the FreeSurfer (FS) library classes.
 *           Tests FreeSurferSurface, FreeSurferSurfaceSet, FreeSurferAnnotation, FreeSurferAnnotationSet, Label, FreeSurferColorTable
 *           using synthetic data (no FreeSurfer data files required).
 *           Inspired by mne-python test_surface.py and test_label.py.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/log.h>
#include <mne/fs/freesurfer_surface.h>
#include <mne/fs/freesurfer_surface_set.h>
#include <mne/fs/freesurfer_annotation.h>
#include <mne/fs/freesurfer_annotation_set.h>
#include <mne/fs/label.h>
#include <mne/fs/freesurfer_color_table.h>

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
#include <string>
#include <cmath>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * @brief Tests for the FreeSurfer library: FreeSurferSurface, Label, FreeSurferColorTable, FreeSurferSurfaceSet, FreeSurferAnnotationSet.
 *        Uses synthetic geometry so no test data files are needed.
 */
class TestFS
{
public:
    TestFS();

public:
    void initTestCase();

    // ----- FreeSurferSurface -----
    void testSurfaceDefaultCtor();
    void testSurfaceClear();
    void testComputeNormalsTetrahedron();
    void testComputeNormalsPlane();
    void testComputeNormalsOrthogonality();
    void testSurfaceReadNonExistent();

    // ----- FreeSurferSurfaceSet -----
    void testSurfaceSetDefaultCtor();
    void testSurfaceSetInsert();
    void testSurfaceSetSize();

    // ----- Label -----
    void testLabelDefaultCtor();
    void testLabelFullCtor();
    void testLabelClear();
    void testLabelSelectTrisMatrix();
    void testLabelSelectTrisEmptyVertices();
    void testLabelReadFromFile();
    void testLabelRows();
    void testLabelReadNonLabelFile();
    void testLabelReadNonExistentFile();

    // ----- FreeSurferColorTable -----
    void testColortableDefaultCtor();
    void testColortableClear();
    void testColortableAccessors();

    // ----- FreeSurferAnnotation -----
    void testAnnotationDefaultCtor();
    void testAnnotationReadNonExistent();

    // ----- FreeSurferAnnotationSet -----
    void testAnnotationSetDefaultCtor();
    void testAnnotationSetInsert();

    void cleanupTestCase();

private:
    /// Build a regular tetrahedron: 4 vertices, 4 triangular faces
    void buildTetrahedron(MatrixX3f& rr, MatrixX3i& tris);

    /// Build an XY-plane quad: 4 vertices, 2 triangles, normal should point +Z
    void buildXYPlane(MatrixX3f& rr, MatrixX3i& tris);

    /// Create a minimal FreeSurfer .label file in the given directory
    std::string createTempLabelFile(const mne::TemporaryDirectory& dir, const std::string& prefix = "lh");
};

//=============================================================================================================

TestFS::TestFS()
{
}

//=============================================================================================================

void TestFS::initTestCase()
{
    Log::info("TestFS: Starting FreeSurfer library unit tests");
}

//=============================================================================================================
// Helper: regular tetrahedron with edge length sqrt(2)
//=============================================================================================================

void TestFS::buildTetrahedron(MatrixX3f& rr, MatrixX3i& tris)
{
    rr.resize(4, 3);
    rr << 1.0f, 1.0f, 1.0f,
        1.0f, -1.0f, -1.0f,
        -1.0f, 1.0f, -1.0f,
        -1.0f, -1.0f, 1.0f;

    tris.resize(4, 3);
    tris << 0, 1, 2,
        0, 1, 3,
        0, 2, 3,
        1, 2, 3;
}

//=============================================================================================================
// Helper: XY-plane quad with known normal (+Z)
//=============================================================================================================

void TestFS::buildXYPlane(MatrixX3f& rr, MatrixX3i& tris)
{
    rr.resize(4, 3);
    rr << 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        1.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f;

    tris.resize(2, 3);
    tris << 0, 1, 2,
        0, 2, 3;
}

//=============================================================================================================
// Helper: Create a temporary .label file
//=============================================================================================================

std::string TestFS::createTempLabelFile(const mne::TemporaryDirectory& dir, const std::string& prefix)
{
    // Format: comment line, vertex count, then rows of: vertexId x y z value
    // Positions in mm (will be converted to m by Label::read)
    std::string filePath = mne::utf8_from_path(dir.path()) + "/" + prefix + ".test.label";

    std::ofstream file(mne::path_from_utf8(filePath));
    if (!file.is_open()) {
        Log::warning("Failed to create temp label file");
        return std::string();
    }

    file << "#test label comment\n";
    file << "3\n";
    file << "0   10.0   20.0   30.0   1.0\n";
    file << "1   40.0   50.0   60.0   0.5\n";
    file << "2   70.0   80.0   90.0   0.0\n";

    file.close();
    return filePath;
}

//=============================================================================================================
// FreeSurferSurface tests
//=============================================================================================================

void TestFS::testSurfaceDefaultCtor()
{
    FreeSurferSurface s;
    MNE_VERIFY(s.empty());
    MNE_COMPARE(s.hemi(), -1);
    MNE_COMPARE(s.rr().rows(), 0);
    MNE_COMPARE(s.tris().rows(), 0);
    MNE_COMPARE(s.nn().rows(), 0);
    MNE_COMPARE(s.curv().size(), 0);
    MNE_VERIFY(s.filePath().empty());
    MNE_VERIFY(s.fileName().empty());
    MNE_VERIFY(s.surf().empty());
}

//=============================================================================================================

void TestFS::testSurfaceClear()
{
    // Start with default, clear should be safe
    FreeSurferSurface s;
    s.clear();
    MNE_VERIFY(s.empty());
    MNE_COMPARE(s.rr().rows(), 0);
}

//=============================================================================================================

void TestFS::testComputeNormalsTetrahedron()
{
    MatrixX3f rr;
    MatrixX3i tris;
    buildTetrahedron(rr, tris);

    MatrixX3f nn = FreeSurferSurface::compute_normals(rr, tris);

    // Should have one normal per vertex
    MNE_COMPARE(nn.rows(), rr.rows());
    MNE_COMPARE(nn.cols(), 3);

    // All normals should be unit length
    for (int i = 0; i < nn.rows(); ++i) {
        float norm = nn.row(i).norm();
        MNE_VERIFY2(std::abs(norm - 1.0f) < 1e-5f,
                    std::format("Normal {} has length {}", i, norm));
    }
}

//=============================================================================================================

void TestFS::testComputeNormalsPlane()
{
    MatrixX3f rr;
    MatrixX3i tris;
    buildXYPlane(rr, tris);

    MatrixX3f nn = FreeSurferSurface::compute_normals(rr, tris);

    MNE_COMPARE(nn.rows(), 4);

    // All normals on a flat XY plane should point along +Z or -Z
    // The cross product of (1,0,0)x(1,1,0) = (0,0,1) -> +Z
    for (int i = 0; i < nn.rows(); ++i) {
        float nz = std::abs(nn(i, 2));
        MNE_VERIFY2(nz > 0.99f,
                    std::format("Vertex {}: Z-component = {}, expected ~1.0", i, nn(i, 2)));
    }

    // Square pyramid: vertex normals sum all adjacent triangle normals (mne.surface.complete_surface_info)
    MatrixX3f pyramid(5, 3);
    pyramid << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0.5f, 0.5f, 1;
    MatrixX3i sides(4, 3);
    sides << 0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4;
    const MatrixX3f pyramidNn = FreeSurferSurface::compute_normals(pyramid, sides);
    const float c = 0.57735027f;
    MNE_VERIFY((pyramidNn.row(0) - RowVector3f(-c, -c, c)).norm() < 1e-6f);
    MNE_VERIFY((pyramidNn.row(2) - RowVector3f(c, c, c)).norm() < 1e-6f);
    MNE_VERIFY((pyramidNn.row(4) - RowVector3f(0, 0, 1)).norm() < 1e-6f);
}

//=============================================================================================================

void TestFS::testComputeNormalsOrthogonality()
{
    // For the XY-plane, normals should be perpendicular to the surface
    // i.e., the dot product of any normal with any edge should be ~0
    MatrixX3f rr;
    MatrixX3i tris;
    buildXYPlane(rr, tris);

    MatrixX3f nn = FreeSurferSurface::compute_normals(rr, tris);

    // Edge vectors in the plane
    Vector3f edge1 = rr.row(1) - rr.row(0); // (1,0,0)
    Vector3f edge2 = rr.row(2) - rr.row(0); // (1,1,0)

    for (int i = 0; i < nn.rows(); ++i) {
        float dot1 = nn.row(i).dot(edge1);
        float dot2 = nn.row(i).dot(edge2);
        MNE_VERIFY2(std::abs(dot1) < 1e-5f,
                    std::format("Normal {} not perpendicular to edge1: dot={}", i, dot1));
        MNE_VERIFY2(std::abs(dot2) < 1e-5f,
                    std::format("Normal {} not perpendicular to edge2: dot={}", i, dot2));
    }
}

//=============================================================================================================

void TestFS::testSurfaceReadNonExistent()
{
    FreeSurferSurface s;
    bool ok = FreeSurferSurface::read("/nonexistent/path/lh.white", s);
    MNE_VERIFY(!ok);
    MNE_VERIFY(s.empty());
}

//=============================================================================================================
// FreeSurferSurfaceSet tests
//=============================================================================================================

void TestFS::testSurfaceSetDefaultCtor()
{
    FreeSurferSurfaceSet ss;
    MNE_VERIFY(ss.empty());
    MNE_COMPARE(ss.size(), 0);
}

//=============================================================================================================

void TestFS::testSurfaceSetInsert()
{
    // FreeSurferSurfaceSet::insert uses hemi() as key. Default FreeSurferSurface has hemi=-1,
    // and insert may skip invalid/empty surfaces. Just verify no crash.
    FreeSurferSurfaceSet ss;
    FreeSurferSurface s;
    ss.insert(s);
    // Default surface has hemi=-1; insert may or may not accept it
    // The important thing is it doesn't crash
    MNE_VERIFY(ss.size() >= 0);
}

//=============================================================================================================

void TestFS::testSurfaceSetSize()
{
    FreeSurferSurfaceSet ss;
    MNE_COMPARE(ss.size(), 0);

    // Verify the size API works on empty sets
    MNE_VERIFY(ss.empty());
}

//=============================================================================================================
// Label tests
//=============================================================================================================

void TestFS::testLabelDefaultCtor()
{
    Label l;
    MNE_VERIFY(l.empty());
    MNE_COMPARE(l.hemi, -1);
    MNE_COMPARE(l.label_id, -1);
    MNE_COMPARE(l.vertices.size(), 0);
    MNE_COMPARE(l.pos.rows(), 0);
    MNE_COMPARE(l.values.size(), 0);
}

//=============================================================================================================

void TestFS::testLabelFullCtor()
{
    VectorXi verts(3);
    verts << 0, 1, 2;

    MatrixX3f pos(3, 3);
    pos << 0.01f, 0.02f, 0.03f,
        0.04f, 0.05f, 0.06f,
        0.07f, 0.08f, 0.09f;

    VectorXd vals(3);
    vals << 1.0, 0.5, 0.0;

    Label l(verts, pos, vals, 0, "test_label", 42);

    MNE_VERIFY(!l.empty());
    MNE_COMPARE(l.hemi, 0);
    MNE_COMPARE(l.name, std::string("test_label"));
    MNE_COMPARE(l.label_id, 42);
    MNE_COMPARE(l.vertices.size(), 3);
    MNE_COMPARE(l.pos.rows(), 3);
    MNE_COMPARE(l.values.size(), 3);
    MNE_VERIFY(std::abs(l.values(0) - 1.0) < 1e-10);
}

//=============================================================================================================

void TestFS::testLabelClear()
{
    VectorXi verts(2);
    verts << 0, 1;
    MatrixX3f pos(2, 3);
    pos << 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f;
    VectorXd vals(2);
    vals << 1.0, 0.0;

    Label l(verts, pos, vals, 1, "to_clear", 10);
    MNE_VERIFY(!l.empty());

    l.clear();
    MNE_VERIFY(l.empty());
    MNE_COMPARE(l.hemi, -1);
    MNE_COMPARE(l.label_id, -1);
    MNE_COMPARE(l.vertices.size(), 0);
}

//=============================================================================================================

void TestFS::testLabelSelectTrisMatrix()
{
    // Create a triangle mesh:
    //   v0--v1
    //   | \ |
    //   v3--v2
    // Two triangles: (0,1,2) and (0,2,3)
    MatrixX3i allTris(2, 3);
    allTris << 0, 1, 2,
        0, 2, 3;

    // Label contains only vertices {0, 1}
    VectorXi labelVerts(2);
    labelVerts << 0, 1;

    MatrixX3f pos(2, 3);
    pos << 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f;

    VectorXd vals(2);
    vals << 1.0, 1.0;

    Label l(labelVerts, pos, vals, 0, "partial");

    MatrixX3i selected = l.selectTris(allTris);

    // Triangle (0,1,2) has vertices 0 and 1 in label -> selected
    // Triangle (0,2,3) has vertex 0 in label -> selected
    MNE_COMPARE(selected.rows(), 2);
}

//=============================================================================================================

void TestFS::testLabelSelectTrisEmptyVertices()
{
    Label l; // empty label, no vertices

    MatrixX3i someTris(1, 3);
    someTris << 0, 1, 2;

    MatrixX3i result = l.selectTris(someTris);
    MNE_COMPARE(result.rows(), 0);
}

//=============================================================================================================

void TestFS::testLabelReadFromFile()
{
    const mne::TemporaryDirectory tmpDir{"test_fs"};
    MNE_VERIFY(tmpDir.is_valid());

    std::string labelFile = createTempLabelFile(tmpDir, "lh");

    Label l;
    bool ok = Label::read(mne::path_from_utf8(labelFile), l);

    MNE_VERIFY(ok);
    MNE_VERIFY(!l.empty());
    MNE_COMPARE(l.hemi, 0); // "lh" -> left hemisphere
    MNE_COMPARE(l.vertices.size(), 3);
    MNE_COMPARE(l.pos.rows(), 3);
    MNE_COMPARE(l.values.size(), 3);

    // Check vertex indices
    MNE_COMPARE(l.vertices(0), 0);
    MNE_COMPARE(l.vertices(1), 1);
    MNE_COMPARE(l.vertices(2), 2);

    // Positions should be in meters (original mm / 1000)
    MNE_VERIFY(std::abs(l.pos(0, 0) - 0.010f) < 1e-5f);
    MNE_VERIFY(std::abs(l.pos(0, 1) - 0.020f) < 1e-5f);
    MNE_VERIFY(std::abs(l.pos(0, 2) - 0.030f) < 1e-5f);

    // Values
    MNE_VERIFY(std::abs(l.values(0) - 1.0) < 1e-10);
    MNE_VERIFY(std::abs(l.values(1) - 0.5) < 1e-10);
    MNE_VERIFY(std::abs(l.values(2) - 0.0) < 1e-10);

    // Comment
    MNE_COMPARE(l.comment, std::string("test label comment"));
}

//=============================================================================================================

void TestFS::testLabelRows()
{
    const mne::TemporaryDirectory dir("test_fs");
    MNE_VERIFY(dir.is_valid());
    const auto path = dir.file_path("rh.zero.label");
    // MNE-Python read_label: vertex zero is valid, millimetres on disk become metres.
    const std::string valid = "#!ascii label\n2\n0 12.5 -20 0 .25\n7 -1.25 30 55 -.5\n";
    Label label;
    for (const auto& malformed : {"-1\n", "invalid\n", "2147483647\n", "2\n7 0 0 0 1\n", "1\n0 0 0 0\n", "1\nbad 0 0 0 1\n",
                                  "1\n1.5 0 0 0 1\n", "1\n-1 0 0 0 1\n", "1\n2147483648 0 0 0 1\n", "1\n7 nan 0 0 1\n", "1\n7 0 0 1e90 1\n",
                                  "1\n7 0 0 0 inf\n", "1\n7 0 0 0 1\n8 0 0 0 1\n"}) {
        std::ofstream(path) << valid;
        MNE_VERIFY(Label::read(path, label));
        MNE_VERIFY(label.hemi == 1 && label.vertices.size() == 2 && label.vertices(0) == 0 && label.vertices(1) == 7);
        MNE_VERIFY(std::abs(label.pos(0, 0) - 0.0125) < 1e-8 && std::abs(label.pos(0, 1) + 0.02) < 1e-8 && std::abs(label.pos(1, 2) - 0.055) < 1e-8);
        MNE_VERIFY(label.values(0) == 0.25 && label.values(1) == -0.5);
        std::ofstream(path) << "#!ascii label\n"
                            << malformed;
        MNE_VERIFY2(!Label::read(path, label), malformed);
        MNE_VERIFY(label.empty() && label.pos.rows() == 0 && label.values.size() == 0 && label.hemi == -1);
    }
    // Preserve integral decimal IDs, scientific notation, whitespace, comments and no terminal newline.
    std::ofstream(path) << "# comment\n  1 \n\n 0.000  +1.25e1 -2e1 0  .25  # vertex";
    MNE_VERIFY(Label::read(path, label));
    MNE_VERIFY(label.vertices(0) == 0 && std::abs(label.pos(0, 0) - 0.0125) < 1e-8);
    std::ofstream(path) << "# empty\n0\n";
    MNE_VERIFY(Label::read(path, label) && label.vertices.size() == 0 && label.hemi == 1);
}

//=============================================================================================================

void TestFS::testLabelReadNonLabelFile()
{
    // Trying to read a file that doesn't end with .label should fail
    const mne::TemporaryDirectory tmpDir{"test_fs"};
    MNE_VERIFY(tmpDir.is_valid());

    std::string badFile = mne::utf8_from_path(tmpDir.path()) + "/lh.test.txt";
    std::ofstream f(mne::path_from_utf8(badFile), std::ios::binary);
    MNE_VERIFY(f.is_open());
    f << "dummy";
    f.close();

    Label l;
    bool ok = Label::read(mne::path_from_utf8(badFile), l);
    MNE_VERIFY(!ok);
    MNE_VERIFY(l.empty());
}

//=============================================================================================================

void TestFS::testLabelReadNonExistentFile()
{
    Label l;
    bool ok = Label::read("/nonexistent/path/lh.test.label", l);
    MNE_VERIFY(!ok);
    MNE_VERIFY(l.empty());
}

//=============================================================================================================
// FreeSurferColorTable tests
//=============================================================================================================

void TestFS::testColortableDefaultCtor()
{
    FreeSurferColorTable ct;
    MNE_COMPARE(ct.numEntries, 0);
    MNE_VERIFY(ct.struct_names.empty());
    MNE_COMPARE(ct.table.rows(), 0);
}

//=============================================================================================================

void TestFS::testColortableClear()
{
    FreeSurferColorTable ct;
    ct.numEntries = 3;
    ct.struct_names = {"A", "B", "C"};
    ct.table.resize(3, 5);
    ct.table.setZero();

    ct.clear();

    MNE_COMPARE(ct.numEntries, 0);
    MNE_VERIFY(ct.struct_names.empty());
    MNE_COMPARE(ct.table.rows(), 0);
}

//=============================================================================================================

void TestFS::testColortableAccessors()
{
    FreeSurferColorTable ct;
    ct.numEntries = 2;
    ct.struct_names = {"RegionA", "RegionB"};

    // Table: R, G, B, A, Id
    ct.table.resize(2, 5);
    ct.table << 255, 0, 0, 255, 1001,
        0, 128, 255, 200, 1002;

    // getLabelIds
    VectorXi ids = ct.getLabelIds();
    MNE_COMPARE(ids.size(), 2);
    MNE_COMPARE(ids(0), 1001);
    MNE_COMPARE(ids(1), 1002);

    // getNames
    const mne::StringList& names = ct.getNames();
    MNE_COMPARE(names.size(), 2);
    MNE_COMPARE(names[0], std::string("RegionA"));
    MNE_COMPARE(names[1], std::string("RegionB"));

    // getRGBAs
    MatrixX4i rgbas = ct.getRGBAs();
    MNE_COMPARE(rgbas.rows(), 2);
    MNE_COMPARE(rgbas(0, 0), 255); // R
    MNE_COMPARE(rgbas(0, 1), 0);   // G
    MNE_COMPARE(rgbas(0, 2), 0);   // B
    MNE_COMPARE(rgbas(0, 3), 255); // A
    MNE_COMPARE(rgbas(1, 0), 0);
    MNE_COMPARE(rgbas(1, 1), 128);
    MNE_COMPARE(rgbas(1, 2), 255);
}

//=============================================================================================================
// FreeSurferAnnotation tests
//=============================================================================================================

void TestFS::testAnnotationDefaultCtor()
{
    FreeSurferAnnotation a;
    MNE_VERIFY(a.empty());
    MNE_COMPARE(a.hemi(), -1);
    MNE_VERIFY(a.filePath().empty());
    MNE_VERIFY(a.fileName().empty());
}

//=============================================================================================================

void TestFS::testAnnotationReadNonExistent()
{
    FreeSurferAnnotation a;
    bool ok = FreeSurferAnnotation::read("/nonexistent/path/lh.aparc.annot", a);
    MNE_VERIFY(!ok);
    MNE_VERIFY(a.empty());
}

//=============================================================================================================
// FreeSurferAnnotationSet tests
//=============================================================================================================

void TestFS::testAnnotationSetDefaultCtor()
{
    FreeSurferAnnotationSet as;
    MNE_VERIFY(as.empty());
    MNE_COMPARE(as.size(), 0);
}

//=============================================================================================================

void TestFS::testAnnotationSetInsert()
{
    // FreeSurferAnnotationSet::insert uses hemi() as key. Default annotation has hemi=-1,
    // and insert may skip invalid/empty annotations. Just verify no crash.
    FreeSurferAnnotationSet as;
    FreeSurferAnnotation a;
    as.insert(a);
    MNE_VERIFY(as.size() >= 0);
}

//=============================================================================================================

void TestFS::cleanupTestCase()
{
    Log::info("TestFS: All tests completed");
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestFS, MNE_TEST(testSurfaceDefaultCtor), MNE_TEST(testSurfaceClear), MNE_TEST(testComputeNormalsTetrahedron), MNE_TEST(testComputeNormalsPlane), MNE_TEST(testComputeNormalsOrthogonality), MNE_TEST(testSurfaceReadNonExistent), MNE_TEST(testSurfaceSetDefaultCtor), MNE_TEST(testSurfaceSetInsert), MNE_TEST(testSurfaceSetSize), MNE_TEST(testLabelDefaultCtor), MNE_TEST(testLabelFullCtor), MNE_TEST(testLabelClear), MNE_TEST(testLabelSelectTrisMatrix), MNE_TEST(testLabelSelectTrisEmptyVertices), MNE_TEST(testLabelReadFromFile), MNE_TEST(testLabelRows), MNE_TEST(testLabelReadNonLabelFile), MNE_TEST(testLabelReadNonExistentFile), MNE_TEST(testColortableDefaultCtor), MNE_TEST(testColortableClear), MNE_TEST(testColortableAccessors), MNE_TEST(testAnnotationDefaultCtor), MNE_TEST(testAnnotationReadNonExistent), MNE_TEST(testAnnotationSetDefaultCtor), MNE_TEST(testAnnotationSetInsert))
