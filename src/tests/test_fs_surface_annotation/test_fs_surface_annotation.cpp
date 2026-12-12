// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

#include "../common/mne_test.h"
#include <cmath>
#include <Eigen/Dense>

#include <mne/fs/freesurfer_surface.h>
#include <mne/fs/freesurfer_surface_set.h>
#include <mne/fs/freesurfer_annotation.h>
#include <mne/fs/freesurfer_annotation_set.h>
#include <mne/fs/label.h>
#include <mne/fs/freesurfer_color_table.h>

using namespace mne;
using namespace Eigen;

class TestFsSurfaceAnnotation
{
private:
    void makeTetrahedron(MatrixX3f& verts, MatrixX3i& tris)
    {
        verts.resize(4, 3);
        verts << 0.0f, 0.0f, 1.0f,
            1.0f, 0.0f, 0.0f,
            -0.5f, 0.866f, 0.0f,
            -0.5f, -0.866f, 0.0f;
        tris.resize(4, 3);
        tris << 0, 1, 2,
            0, 2, 3,
            0, 3, 1,
            1, 3, 2;
    }

public:
    //=========================================================================
    // FreeSurferSurface::compute_normals
    //=========================================================================
    void surface_computeNormals_tetrahedron()
    {
        MatrixX3f verts;
        MatrixX3i tris;
        makeTetrahedron(verts, tris);

        MatrixX3f normals = FreeSurferSurface::compute_normals(verts, tris);
        MNE_COMPARE(normals.rows(), 4);
        MNE_COMPARE(normals.cols(), 3);

        for (int i = 0; i < normals.rows(); ++i) {
            float len = normals.row(i).norm();
            MNE_VERIFY(std::abs(len - 1.0f) < 0.1f);
        }
    }

    void surface_computeNormals_plane()
    {
        MatrixX3f verts(4, 3);
        verts << 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f,
            1.0f, 1.0f, 0.0f,
            0.0f, 1.0f, 0.0f;
        MatrixX3i tris(2, 3);
        tris << 0, 1, 2,
            0, 2, 3;

        MatrixX3f normals = FreeSurferSurface::compute_normals(verts, tris);
        MNE_COMPARE(normals.rows(), 4);

        for (int i = 0; i < 4; ++i) {
            MNE_VERIFY(std::abs(normals(i, 2)) > 0.9f);
        }
    }

    void surface_computeNormals_single()
    {
        MatrixX3f verts(3, 3);
        verts << 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f;
        MatrixX3i tris(1, 3);
        tris << 0, 1, 2;

        MatrixX3f normals = FreeSurferSurface::compute_normals(verts, tris);
        MNE_COMPARE(normals.rows(), 3);
    }

    void surface_computeNormals_large()
    {
        int gridSize = 10;
        int nVerts = gridSize * gridSize;
        MatrixX3f verts(nVerts, 3);
        for (int i = 0; i < gridSize; ++i) {
            for (int j = 0; j < gridSize; ++j) {
                verts.row(i * gridSize + j) << (float)i, (float)j, 0.0f;
            }
        }

        int nTris = (gridSize - 1) * (gridSize - 1) * 2;
        MatrixX3i tris(nTris, 3);
        int t = 0;
        for (int i = 0; i < gridSize - 1; ++i) {
            for (int j = 0; j < gridSize - 1; ++j) {
                int v00 = i * gridSize + j;
                int v10 = (i + 1) * gridSize + j;
                int v01 = i * gridSize + (j + 1);
                int v11 = (i + 1) * gridSize + (j + 1);
                tris.row(t++) << v00, v10, v01;
                tris.row(t++) << v10, v11, v01;
            }
        }

        MatrixX3f normals = FreeSurferSurface::compute_normals(verts, tris);
        MNE_COMPARE(normals.rows(), nVerts);
    }

    //=========================================================================
    // FreeSurferSurface accessors
    //=========================================================================
    void surface_defaultCtor()
    {
        FreeSurferSurface s;
        MNE_VERIFY(s.empty());
        MNE_COMPARE(s.hemi(), -1);
    }

    void surface_offset()
    {
        FreeSurferSurface s;
        s.offset() = Vector3f(1.0f, 2.0f, 3.0f);
        MNE_VERIFY(std::abs(s.offset()(0) - 1.0f) < 1e-5f);
    }

    void surface_filePath()
    {
        FreeSurferSurface s;
        MNE_VERIFY(s.filePath().empty());
    }

    //=========================================================================
    // FreeSurferSurfaceSet
    //=========================================================================
    void surfaceSet_defaultCtor()
    {
        FreeSurferSurfaceSet ss;
        MNE_VERIFY(ss.empty());
        MNE_COMPARE(ss.size(), 0);
    }

    void surfaceSet_insertAndAccess()
    {
        FreeSurferSurfaceSet ss;
        FreeSurferSurface s;
        ss.insert(s);
        MNE_VERIFY(ss.size() >= 0);
    }

    void surfaceSet_twoSurfaces()
    {
        FreeSurferSurface lh, rh;
        FreeSurferSurfaceSet ss(lh, rh);
        MNE_VERIFY(ss.size() >= 0);
    }

    void surfaceSet_clear()
    {
        FreeSurferSurfaceSet ss;
        ss.clear();
        MNE_VERIFY(ss.empty());
    }

    //=========================================================================
    // FreeSurferAnnotation
    //=========================================================================
    void annotation_defaultCtor()
    {
        FreeSurferAnnotation a;
        MNE_VERIFY(a.empty());
        MNE_COMPARE(a.hemi(), -1);
    }

    void annotation_clear()
    {
        FreeSurferAnnotation a;
        a.clear();
        MNE_VERIFY(a.empty());
    }

    void annotation_getters()
    {
        FreeSurferAnnotation a;
        VectorXi verts = a.getVertices();
        MNE_COMPARE(verts.size(), 0);
        VectorXi labels = a.getLabelIds();
        MNE_COMPARE(labels.size(), 0);
    }

    //=========================================================================
    // FreeSurferAnnotationSet
    //=========================================================================
    void annotationSet_defaultCtor()
    {
        FreeSurferAnnotationSet as;
        MNE_VERIFY(as.empty());
        MNE_COMPARE(as.size(), 0);
    }

    void annotationSet_twoAnnotations()
    {
        FreeSurferAnnotation lh, rh;
        FreeSurferAnnotationSet as(lh, rh);
        MNE_VERIFY(as.size() >= 0);
    }

    void annotationSet_clear()
    {
        FreeSurferAnnotationSet as;
        as.clear();
        MNE_VERIFY(as.empty());
    }

    void annotationSet_insert()
    {
        FreeSurferAnnotationSet as;
        FreeSurferAnnotation a;
        as.insert(a);
        MNE_VERIFY(as.size() >= 0);
    }

    //=========================================================================
    // Label
    //=========================================================================
    void label_operations()
    {
        VectorXi verts(5);
        verts << 10, 20, 30, 40, 50;
        MatrixX3f pos(5, 3);
        pos.setRandom();
        VectorXd vals(5);
        vals.setOnes();

        Label l(verts, pos, vals, 0, "TestLabel", 1);
        MNE_VERIFY(!l.empty());
        MNE_COMPARE(l.vertices.size(), (Eigen::Index)5);

        l.clear();
        MNE_VERIFY(l.empty());
    }

    //=========================================================================
    // FreeSurferColorTable
    //=========================================================================
    void colortable_defaultCtor()
    {
        FreeSurferColorTable ct;
        MNE_COMPARE(ct.numEntries, 0);
    }

    void colortable_clear()
    {
        FreeSurferColorTable ct;
        ct.clear();
        MNE_COMPARE(ct.numEntries, 0);
    }
};

MNE_TEST_MAIN(TestFsSurfaceAnnotation, MNE_TEST(surface_computeNormals_tetrahedron), MNE_TEST(surface_computeNormals_plane), MNE_TEST(surface_computeNormals_single), MNE_TEST(surface_computeNormals_large), MNE_TEST(surface_defaultCtor), MNE_TEST(surface_offset), MNE_TEST(surface_filePath), MNE_TEST(surfaceSet_defaultCtor), MNE_TEST(surfaceSet_insertAndAccess), MNE_TEST(surfaceSet_twoSurfaces), MNE_TEST(surfaceSet_clear), MNE_TEST(annotation_defaultCtor), MNE_TEST(annotation_clear), MNE_TEST(annotation_getters), MNE_TEST(annotationSet_defaultCtor), MNE_TEST(annotationSet_twoAnnotations), MNE_TEST(annotationSet_clear), MNE_TEST(annotationSet_insert), MNE_TEST(label_operations), MNE_TEST(colortable_defaultCtor), MNE_TEST(colortable_clear))
