// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

#include "../common/mne_test.h"
#include <format>
#include <string>
#include <vector>
#include <cstdint>
#include <cmath>
#include <mne/base/string_utils.h>
#include <Eigen/Dense>

#include <mne/fs/freesurfer_surface.h>
#include <mne/fs/freesurfer_surface_set.h>
#include <mne/fs/freesurfer_annotation.h>
#include <mne/fs/freesurfer_annotation_set.h>
#include <mne/fs/label.h>
#include <mne/fs/label_utils.h>
#include <mne/fs/freesurfer_color_table.h>

using namespace mne;
using namespace Eigen;

class TestFsAnnotationLabels
{
public:
    //=========================================================================
    // Label
    //=========================================================================
    void label_defaultCtor()
    {
        Label l;
        MNE_VERIFY(l.empty());
        MNE_COMPARE(l.hemi, -1);
    }

    void label_paramCtor()
    {
        VectorXi verts(3);
        verts << 0, 1, 2;
        MatrixX3f pos(3, 3);
        pos << 0, 0, 0, 1, 0, 0, 0, 1, 0;
        VectorXd vals = VectorXd::Ones(3);

        Label l(verts, pos, vals, 0, "test-lh", 42);
        MNE_VERIFY(!l.empty());
        MNE_COMPARE(l.hemi, 0);
        MNE_COMPARE(l.name, std::string("test-lh"));
        MNE_COMPARE(l.label_id, 42);
        MNE_COMPARE(l.vertices.size(), (Eigen::Index)3);
    }

    void label_clear()
    {
        VectorXi verts(2);
        verts << 0, 1;
        MatrixX3f pos(2, 3);
        pos << 0, 0, 0, 1, 0, 0;
        VectorXd vals = VectorXd::Ones(2);

        Label l(verts, pos, vals, 0, "test", 1);
        MNE_VERIFY(!l.empty());
        l.clear();
        MNE_VERIFY(l.empty());
    }

    void label_selectTrisMatrix()
    {
        // Create label with vertices {0, 2}
        VectorXi verts(2);
        verts << 0, 2;
        MatrixX3f pos(2, 3);
        pos << 0, 0, 0, 0, 1, 0;
        VectorXd vals = VectorXd::Ones(2);
        Label l(verts, pos, vals, 0, "test", 1);

        // triangles: only tri(0,1,2) contains both label vertices
        MatrixX3i tris(2, 3);
        tris << 0, 1, 2,
            3, 4, 5;

        MatrixX3i sel = l.selectTris(tris);
        // At least one triangle should be selected (0,1,2 includes vertex 0 and 2)
        MNE_VERIFY(sel.rows() >= 1);
    }

    //=========================================================================
    // FreeSurferSurface - synthetic data
    //=========================================================================
    void surface_defaultCtor()
    {
        FreeSurferSurface s;
        MNE_VERIFY(s.empty());
        MNE_COMPARE(s.hemi(), -1);
    }

    void surface_computeNormals()
    {
        // Simple triangle: three vertices, one triangle
        MatrixX3f rr(3, 3);
        rr << 0, 0, 0,
            1, 0, 0,
            0, 1, 0;
        MatrixX3i tris(1, 3);
        tris << 0, 1, 2;

        MatrixX3f nn = FreeSurferSurface::compute_normals(rr, tris);
        MNE_COMPARE(nn.rows(), (Eigen::Index)3);
        MNE_COMPARE(nn.cols(), (Eigen::Index)3);

        // All normals for this flat triangle should be roughly (0,0,1)
        for (int i = 0; i < 3; ++i) {
            MNE_VERIFY(std::abs(nn(i, 2)) > 0.9f);
        }
    }

    void surface_computeNormals_quad()
    {
        // Two triangles forming a quad
        MatrixX3f rr(4, 3);
        rr << 0, 0, 0,
            1, 0, 0,
            1, 1, 0,
            0, 1, 0;
        MatrixX3i tris(2, 3);
        tris << 0, 1, 2,
            0, 2, 3;

        MatrixX3f nn = FreeSurferSurface::compute_normals(rr, tris);
        MNE_COMPARE(nn.rows(), (Eigen::Index)4);
        // All normals should point in Z direction
        for (int i = 0; i < 4; ++i) {
            MNE_VERIFY(std::abs(nn(i, 2)) > 0.9f);
        }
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
        FreeSurferSurface s;
        // An empty surface has hemi == -1, so insert will skip it
        FreeSurferSurfaceSet ss;
        ss.insert(s);
        // Should still be empty because the surface is empty/invalid
        MNE_COMPARE(ss.size(), 0);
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

    void annotation_getters()
    {
        FreeSurferAnnotation a;
        VectorXi& verts = a.getVertices();
        MNE_COMPARE(verts.size(), (Eigen::Index)0);

        VectorXi& labels = a.getLabelIds();
        MNE_COMPARE(labels.size(), (Eigen::Index)0);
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

    void annotationSet_insertEmpty()
    {
        FreeSurferAnnotationSet as;
        FreeSurferAnnotation a; // empty
        as.insert(a);
        // Should remain empty because the annotation is empty
        MNE_COMPARE(as.size(), 0);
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
        ct.numEntries = 10;
        ct.clear();
        MNE_COMPARE(ct.numEntries, 0);
    }

    //=========================================================================
    // FreeSurferAnnotation::toLabels with synthetic data
    //=========================================================================
    void annotation_toLabels_emptyAnnotation()
    {
        FreeSurferAnnotation a;
        FreeSurferSurface s;
        std::vector<Label> labels;
        std::vector<RowVector4i> rgbas;

        MNE_VERIFY(!a.toLabels(s, labels, rgbas));
        MNE_VERIFY(labels.empty());
    }

    //=========================================================================
    // FreeSurferSurface - file based (QSKIP if not available)
    //=========================================================================
    void surface_readFile()
    {
        std::string testData = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/surf/lh.white";
        if (!std::filesystem::exists(mne::path_from_utf8(testData))) {
            MNE_SKIP("Test data not available");
        }
        FreeSurferSurface s(mne::path_from_utf8(testData));
        MNE_VERIFY(!s.empty());
        MNE_VERIFY(s.rr().rows() > 0);
        MNE_VERIFY(s.tris().rows() > 0);
    }

    void annotation_readFile()
    {
        std::string testData = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/label/lh.aparc.annot";
        if (!std::filesystem::exists(mne::path_from_utf8(testData))) {
            MNE_SKIP("Test data not available");
        }
        FreeSurferAnnotation a(mne::path_from_utf8(testData));
        MNE_VERIFY(!a.empty());
    }

    //=========================================================================
    // FreeSurferSurface combined: read + toLabels
    //=========================================================================
    void annotation_toLabels_withFile()
    {
        std::string surfFile = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/surf/lh.white";
        std::string annotFile = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/label/lh.aparc.annot";
        if (!std::filesystem::exists(mne::path_from_utf8(surfFile)) || !std::filesystem::exists(mne::path_from_utf8(annotFile))) {
            MNE_SKIP("Test data not available");
        }

        FreeSurferSurface surf(mne::path_from_utf8(surfFile));
        FreeSurferAnnotation annot(mne::path_from_utf8(annotFile));

        std::vector<Label> labels;
        std::vector<RowVector4i> rgbas;
        bool ok = annot.toLabels(surf, labels, rgbas);
        MNE_VERIFY(ok);
        MNE_COMPARE(labels.size(), rgbas.size());

        // Reference values produced by mne.read_labels_from_annot("sample", "aparc", hemi="lh", surf_name="white"):
        // 34 labels sorted by name, values all 1, positions in metres
        MNE_COMPARE(labels.size(), 34);
        MNE_COMPARE(labels.front().name, std::string("bankssts-lh"));
        MNE_COMPARE(labels.front().vertices.size(), Eigen::Index(1604));
        MNE_COMPARE(labels.front().vertices.head(3), Eigen::Vector3i(44200, 44201, 44210));
        MNE_VERIFY((labels.front().pos.row(0).cast<double>() - Eigen::RowVector3d(-0.04911366, -0.04209778, 0.02796338)).norm() < 1e-6);
        MNE_COMPARE(rgbas.front(), RowVector4i(25, 100, 40, 0));
        MNE_COMPARE(labels.back().name, std::string("transversetemporal-lh"));
        MNE_COMPARE(labels.back().vertices.size(), Eigen::Index(770));
        const auto st = std::find_if(labels.cbegin(), labels.cend(), [](const Label& l) { return l.name == std::string("superiortemporal-lh"); });
        MNE_VERIFY(st != labels.cend());
        MNE_COMPARE(st->vertices.size(), Eigen::Index(5433));
        MNE_COMPARE(st->vertices.cast<std::int64_t>().sum(), std::int64_t(511158088));
        MNE_VERIFY(st->values.isOnes());
        for (int k = 1; k < std::ssize(labels); ++k) {
            MNE_VERIFY2(labels[k - 1].name < labels[k].name, labels[k].name.c_str());
        }

        // Lists of different lengths: the right hemisphere's labels appended to the left's, its colours to a list that
        // holds two entries of its own; each colour follows its label and nothing before the new entries is touched
        const std::string rhSurfFile = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/surf/rh.white";
        const std::string rhAnnotFile = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/label/rh.aparc.annot";
        FreeSurferSurface rhSurf(mne::path_from_utf8(rhSurfFile));
        FreeSurferAnnotation rhAnnot(mne::path_from_utf8(rhAnnotFile));
        std::vector<Label> alone;
        std::vector<RowVector4i> aloneRgbas;
        MNE_VERIFY(rhAnnot.toLabels(rhSurf, alone, aloneRgbas));
        std::vector<RowVector4i> rhRgbas{RowVector4i(1, 2, 3, 4), RowVector4i(5, 6, 7, 8)};
        MNE_VERIFY(rhAnnot.toLabels(rhSurf, labels, rhRgbas));
        MNE_COMPARE(labels.size(), std::size_t{34} + alone.size());
        MNE_COMPARE(rhRgbas.size(), std::size_t{2} + alone.size());
        MNE_COMPARE(rhRgbas[0], RowVector4i(1, 2, 3, 4));
        MNE_COMPARE(rhRgbas[1], RowVector4i(5, 6, 7, 8));
        for (std::size_t k = 0; k < alone.size(); ++k) {
            MNE_COMPARE(labels[34 + k].name, alone[k].name);
            MNE_COMPARE(rhRgbas[2 + k], aloneRgbas[k]);
        }
    }

    //=========================================================================
    // LabelUtils::splitLabel vs mne.Label.split("contiguous")
    //=========================================================================
    void labelUtils_splitContiguous()
    {
        const std::string surfFile = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/surf/lh.white";
        FreeSurferSurface surf(mne::path_from_utf8(surfFile));
        MNE_VERIFY(!surf.empty());
        // First rings around vertices 10 and 50000 plus the lone vertex 100000
        const std::vector<std::vector<int>> parts{{48768, 48782, 48794, 49980, 50000, 50001, 50018, 51392, 51393, 51412},
                                                  {6, 7, 10, 11, 14, 15, 143, 150},
                                                  {100000}};
        std::vector<int> all;
        for (const std::vector<int>& part : parts) {
            all.insert(all.end(), part.begin(), part.end());
        }
        std::sort(all.begin(), all.end());
        Eigen::VectorXi vertices(std::ssize(all));
        Eigen::VectorXd values(std::ssize(all));
        Eigen::MatrixX3f pos(all.size(), 3);
        for (int k = 0; k < std::ssize(all); ++k) {
            vertices[k] = all[k];
            values[k] = 1.0 + 0.001 * all[k];
            pos.row(k) = surf.rr().row(all[k]) * 2.0f; // not the surface positions: they must be kept
        }
        const Label label(vertices, pos, values, 0, "V1-lh");

        // mne: components by descending size, named <name>_div<i>-lh, vertices sorted, values and pos kept
        const std::vector<Label> split = LabelUtils::splitLabel(label, surf);
        MNE_COMPARE(split.size(), 3);
        for (int k = 0; k < 3; ++k) {
            MNE_COMPARE(split[k].name, std::format("V1_div{}-lh", k + 1));
            MNE_COMPARE(split[k].vertices.size(), Eigen::Index(parts[k].size()));
            for (int j = 0; j < std::ssize(parts[k]); ++j) {
                MNE_COMPARE(split[k].vertices[j], parts[k][j]);
                MNE_COMPARE(split[k].values[j], 1.0 + 0.001 * parts[k][j]);
                MNE_COMPARE(split[k].pos.row(j), RowVector3f(surf.rr().row(parts[k][j]) * 2.0f));
            }
        }
    }

    //=========================================================================
    // LabelUtils::growCircularLabel vs mne.grow_labels
    //=========================================================================
    void labelUtils_growCircular_data()
    {
        // Reference values produced by mne.label._verts_within_dist(mesh_dist(tris, rr), seeds, extent) on this
        // lh.white, the core of mne.grow_labels(..., surface="white") (mne 1.11): vertex count, first and last
        // vertices, sum of the (int mm) label values.
        mne::test::add_column<std::vector<int>>("seeds");
        mne::test::add_column<double>("extent");
        mne::test::add_column<int>("count");
        mne::test::add_column<std::vector<int>>("head");
        mne::test::add_column<std::vector<int>>("tail");
        mne::test::add_column<double>("valueSum");
        mne::test::new_row("one seed, 4.5 mm") << std::vector<int>{1000} << 4.5 << 98 << std::vector<int>{74, 83, 215, 216, 217}
                                               << std::vector<int>{2398, 2399, 2408} << 236.0;
        mne::test::new_row("two seeds, 2.5 mm") << std::vector<int>{1000, 50000} << 2.5 << 62 << std::vector<int>{242, 250, 251, 575, 589}
                                                << std::vector<int>{52795, 52796, 52818} << 62.0;
    }

    void labelUtils_growCircular()
    {
        MNE_FETCH(std::vector<int>, seeds);
        MNE_FETCH(double, extent);
        MNE_FETCH(int, count);
        MNE_FETCH(std::vector<int>, head);
        MNE_FETCH(std::vector<int>, tail);
        MNE_FETCH(double, valueSum);

        const FreeSurferSurface surf(mne::path_from_utf8((mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/surf/lh.white")));
        MNE_VERIFY(!surf.empty());
        const Label label = LabelUtils::growCircularLabel(surf, seeds, extent, 0, "seed");
        MNE_COMPARE(static_cast<int>(label.vertices.size()), count);
        for (int i = 0; i < std::ssize(head); ++i)
            MNE_COMPARE(label.vertices[i], head[i]);
        for (int i = 0; i < std::ssize(tail); ++i)
            MNE_COMPARE(label.vertices[count - tail.size() + i], tail[i]);
        MNE_COMPARE(label.values.sum(), valueSum);
        MNE_COMPARE(label.name, std::string("seed-lh"));
        MNE_COMPARE(label.pos.row(0), surf.rr().row(head[0]));
    }
};

MNE_TEST_MAIN(TestFsAnnotationLabels, MNE_TEST(label_defaultCtor), MNE_TEST(label_paramCtor), MNE_TEST(label_clear), MNE_TEST(label_selectTrisMatrix), MNE_TEST(surface_defaultCtor), MNE_TEST(surface_computeNormals), MNE_TEST(surface_computeNormals_quad), MNE_TEST(surfaceSet_defaultCtor), MNE_TEST(surfaceSet_insertAndAccess), MNE_TEST(annotation_defaultCtor), MNE_TEST(annotation_getters), MNE_TEST(annotationSet_defaultCtor), MNE_TEST(annotationSet_insertEmpty), MNE_TEST(colortable_defaultCtor), MNE_TEST(colortable_clear), MNE_TEST(annotation_toLabels_emptyAnnotation), MNE_TEST(surface_readFile), MNE_TEST(annotation_readFile), MNE_TEST(annotation_toLabels_withFile), MNE_TEST(labelUtils_splitContiguous), MNE_TEST_DATA(labelUtils_growCircular))
