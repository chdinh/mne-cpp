//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_tool_forward_generation.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.1.0
 * @date     June, 2026
 * @brief    Tests for forward tool functions (icosahedron, icosphere, source space).
 */

//=============================================================================================================
// Include tool sources
//=============================================================================================================

// --- mne_make_source_space ---
#define main _make_src_main_unused
#include "../../tools/forward/mne_make_source_space/main.cpp"
#undef main

// --- mne_make_sphere_bem ---
#define main _sphere_bem_main_unused
#include "../../tools/forward/mne_make_sphere_bem/main.cpp"
#undef main

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <vector>
#include <string>
#include <cmath>

//=============================================================================================================

class TestToolForwardGeneration
{
public:
    void initTestCase();

    // --- makeIcosahedron tests ---
    void testIcosahedronGrade0();
    void testIcosahedronGrade1();
    void testIcosahedronGrade2();
    void testIcosahedronGrade3();
    void testIcosahedronGrade4();
    void testIcosahedronOnUnitSphere();
    void testIcosahedronVertexCount();

    // --- selectVerticesIco tests ---
    void testSelectVerticesIcoBasic();
    void testSelectVerticesIcoCount();
    void testSelectVerticesIcoInuseVector();

    // --- makeIcosphere tests ---
    void testIcosphereGrade0();
    void testIcosphereGrade1();
    void testIcosphereGrade2();
    void testIcosphereGrade3();
    void testIcosphereOnUnitSphere();
    void testIcosphereTriangleCount();
    void testIcosphereClosedSurface();

    void cleanupTestCase();

private:
    std::string m_sResourcePath;
};

//=============================================================================================================

void TestToolForwardGeneration::initTestCase()
{
    std::string binDir = mne::utf8_from_path(mne::executable_dir());
    m_sResourcePath = binDir + "/../resources/data/mne-cpp-test-data/";
}

//=============================================================================================================
// makeIcosahedron tests
//=============================================================================================================

void TestToolForwardGeneration::testIcosahedronGrade0()
{
    MatrixX3f verts;
    MNE_VERIFY(makeIcosahedron(0, verts));
    MNE_COMPARE(verts.rows(), (Eigen::Index)12); // Base icosahedron
}

void TestToolForwardGeneration::testIcosahedronGrade1()
{
    MatrixX3f verts;
    MNE_VERIFY(makeIcosahedron(1, verts));
    // After 1 subdivision: 12 + 30 = 42 vertices
    MNE_COMPARE(verts.rows(), (Eigen::Index)42);
}

void TestToolForwardGeneration::testIcosahedronGrade2()
{
    MatrixX3f verts;
    MNE_VERIFY(makeIcosahedron(2, verts));
    // After 2 subdivisions: 162 vertices
    MNE_COMPARE(verts.rows(), (Eigen::Index)162);
}

void TestToolForwardGeneration::testIcosahedronGrade3()
{
    MatrixX3f verts;
    MNE_VERIFY(makeIcosahedron(3, verts));
    // After 3 subdivisions: 642 vertices
    MNE_COMPARE(verts.rows(), (Eigen::Index)642);
}

void TestToolForwardGeneration::testIcosahedronGrade4()
{
    MatrixX3f verts;
    MNE_VERIFY(makeIcosahedron(4, verts));
    // After 4 subdivisions: 2562 vertices
    MNE_COMPARE(verts.rows(), (Eigen::Index)2562);
}

void TestToolForwardGeneration::testIcosahedronOnUnitSphere()
{
    MatrixX3f verts;
    MNE_VERIFY(makeIcosahedron(2, verts));

    // All vertices should be on the unit sphere
    for (int i = 0; i < verts.rows(); i++) {
        float norm = verts.row(i).norm();
        MNE_VERIFY(std::abs(norm - 1.0f) < 1e-4f);
    }
}

void TestToolForwardGeneration::testIcosahedronVertexCount()
{
    // Formula: V = 10 * 4^grade + 2
    for (int grade = 0; grade <= 4; grade++) {
        MatrixX3f verts;
        MNE_VERIFY(makeIcosahedron(grade, verts));
        int expected = 10 * (int)std::pow(4, grade) + 2;
        MNE_COMPARE(verts.rows(), (Eigen::Index)expected);
    }
}

//=============================================================================================================
// selectVerticesIco tests
//=============================================================================================================

void TestToolForwardGeneration::testSelectVerticesIcoBasic()
{
    // Create a surface and icosphere, select vertices
    MatrixX3f surfVerts;
    MNE_VERIFY(makeIcosahedron(3, surfVerts)); // 642 surface vertices

    MatrixX3f icoVerts;
    MNE_VERIFY(makeIcosahedron(1, icoVerts)); // 42 ico points

    VectorXi inuse;
    std::vector<VertexIndex> vertno;
    int nSelected = selectVerticesIco(surfVerts, icoVerts, inuse, vertno);

    MNE_VERIFY(nSelected > 0);
    MNE_VERIFY(nSelected <= icoVerts.rows());
    MNE_COMPARE(std::ssize(vertno), (Eigen::Index)nSelected);
    MNE_COMPARE(inuse.size(), surfVerts.rows());
}

void TestToolForwardGeneration::testSelectVerticesIcoCount()
{
    MatrixX3f surfVerts;
    MNE_VERIFY(makeIcosahedron(4, surfVerts)); // 2562 surface vertices

    MatrixX3f icoVerts;
    MNE_VERIFY(makeIcosahedron(2, icoVerts)); // 162 ico points

    VectorXi inuse;
    std::vector<VertexIndex> vertno;
    int nSelected = selectVerticesIco(surfVerts, icoVerts, inuse, vertno);

    // Should select roughly as many as ico points
    MNE_VERIFY(nSelected >= icoVerts.rows() * 0.8); // Some may overlap
    MNE_VERIFY(nSelected <= icoVerts.rows());
}

void TestToolForwardGeneration::testSelectVerticesIcoInuseVector()
{
    MatrixX3f surfVerts;
    MNE_VERIFY(makeIcosahedron(3, surfVerts));

    MatrixX3f icoVerts;
    MNE_VERIFY(makeIcosahedron(0, icoVerts)); // 12 ico points

    VectorXi inuse;
    std::vector<VertexIndex> vertno;
    int nSelected = selectVerticesIco(surfVerts, icoVerts, inuse, vertno);

    // inuse should be binary (0 or 1)
    for (int i = 0; i < inuse.size(); i++) {
        MNE_VERIFY(inuse(i) == 0 || inuse(i) == 1);
    }

    // Sum of inuse should equal nSelected
    MNE_COMPARE(inuse.sum(), nSelected);

    // vertno entries should correspond to 1s in inuse
    for (const VertexIndex vertex : vertno) {
        MNE_COMPARE(inuse(vertex.value()), 1);
    }
}

//=============================================================================================================
// makeIcosphere tests
//=============================================================================================================

void TestToolForwardGeneration::testIcosphereGrade0()
{
    MatrixX3f verts;
    MatrixX3i tris;
    makeIcosphere(0, verts, tris);
    MNE_COMPARE(verts.rows(), (Eigen::Index)12);
    MNE_COMPARE(tris.rows(), (Eigen::Index)20);
}

void TestToolForwardGeneration::testIcosphereGrade1()
{
    MatrixX3f verts;
    MatrixX3i tris;
    makeIcosphere(1, verts, tris);
    MNE_COMPARE(verts.rows(), (Eigen::Index)42);
    MNE_COMPARE(tris.rows(), (Eigen::Index)80);
}

void TestToolForwardGeneration::testIcosphereGrade2()
{
    MatrixX3f verts;
    MatrixX3i tris;
    makeIcosphere(2, verts, tris);
    MNE_COMPARE(verts.rows(), (Eigen::Index)162);
    MNE_COMPARE(tris.rows(), (Eigen::Index)320);
}

void TestToolForwardGeneration::testIcosphereGrade3()
{
    MatrixX3f verts;
    MatrixX3i tris;
    makeIcosphere(3, verts, tris);
    MNE_COMPARE(verts.rows(), (Eigen::Index)642);
    MNE_COMPARE(tris.rows(), (Eigen::Index)1280);
}

void TestToolForwardGeneration::testIcosphereOnUnitSphere()
{
    MatrixX3f verts;
    MatrixX3i tris;
    makeIcosphere(3, verts, tris);

    for (int i = 0; i < verts.rows(); i++) {
        float norm = verts.row(i).norm();
        MNE_VERIFY(std::abs(norm - 1.0f) < 1e-4f);
    }
}

void TestToolForwardGeneration::testIcosphereTriangleCount()
{
    // Formula: F = 20 * 4^level
    for (int level = 0; level <= 4; level++) {
        MatrixX3f verts;
        MatrixX3i tris;
        makeIcosphere(level, verts, tris);
        int expectedFaces = 20 * (int)std::pow(4, level);
        MNE_COMPARE(tris.rows(), (Eigen::Index)expectedFaces);
    }
}

void TestToolForwardGeneration::testIcosphereClosedSurface()
{
    // Euler formula for closed surface: V - E + F = 2
    // For triangulated sphere: E = 3*F/2 (each edge shared by 2 faces)
    MatrixX3f verts;
    MatrixX3i tris;
    makeIcosphere(2, verts, tris);

    int V = verts.rows();
    int F = tris.rows();
    int E = 3 * F / 2;

    MNE_COMPARE(V - E + F, 2);
}

//=============================================================================================================

void TestToolForwardGeneration::cleanupTestCase()
{
}

//=============================================================================================================

MNE_TEST_MAIN(TestToolForwardGeneration, MNE_TEST(testIcosahedronGrade0), MNE_TEST(testIcosahedronGrade1), MNE_TEST(testIcosahedronGrade2), MNE_TEST(testIcosahedronGrade3), MNE_TEST(testIcosahedronGrade4), MNE_TEST(testIcosahedronOnUnitSphere), MNE_TEST(testIcosahedronVertexCount), MNE_TEST(testSelectVerticesIcoBasic), MNE_TEST(testSelectVerticesIcoCount), MNE_TEST(testSelectVerticesIcoInuseVector), MNE_TEST(testIcosphereGrade0), MNE_TEST(testIcosphereGrade1), MNE_TEST(testIcosphereGrade2), MNE_TEST(testIcosphereGrade3), MNE_TEST(testIcosphereOnUnitSphere), MNE_TEST(testIcosphereTriangleCount), MNE_TEST(testIcosphereClosedSurface))
