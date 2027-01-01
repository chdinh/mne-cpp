//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_fwd_source_space_ops_python.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     October 2026
 * @brief    Cross validates SourceSpace patch statistics, volume grids and write round trips against mne-python.
 *
 * test_fwd_source_space_python covers reading. This test covers what MNE-CPP
 * computes from a source space: cortical patch statistics (used by the
 * cortical-patch orientation prior), volume source spaces bounded by a BEM
 * surface, and writing a source space back. Expected values come from
 * mne-python on the same files:
 *
 *   src = mne.read_source_spaces('sample-oct-6-src.fif', patch_stats=True)
 *   len(pinfo[i]), sum of vertex areas (1/3 of adjacent triangles) over each
 *   patch, the normalised mean normal and mean angle of member normals to it
 *
 *   s = read_bem_surfaces('sample-5120-bem.fif')[0]; s['rr'] *= 1e3   # mm
 *   setup_volume_source_space(pos=10.0, surface=s, mindist=5.0, exclude=ex)
 *
 * data/ico2-bem.fif (make_bem_normals_fixture.py) checks the vertex normals
 * BEMSurfaceSet reads against mne.read_bem_surfaces(patch_stats=False / True).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "../common/scoped_log_capture.h"
#include <mne/fwd/source_space/source_space.h>
#include <mne/base/log.h>
#include <mne/fwd/source_space/source_space_hemisphere.h>
#include <mne/fwd/surface/mesh_surface.h>
#include <mne/fwd/source_space/source_patch.h>
#include <mne/fwd/bem/bem_surface_set.h>
#include <mne/fwd/surface/morph_map.h>
#include <mne/fs/freesurfer_surface.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <memory>
#include <vector>
#include <tuple>
#include <format>
#include <string>
#include <algorithm>
#include <filesystem>
#include <fstream>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

namespace
{

bool closeTo(double actual, double expected, double rel)
{
    return std::abs(actual - expected) <= rel * std::abs(expected);
}

} // namespace

//=============================================================================================================
/**
 * Cross validates SourceSpace operations against mne-python.
 */
class TestMneSourceSpaceOpsPython
{
public:
    void initTestCase();
    void patchStatistics_data();
    void patchStatistics();
    void volumeGrid_data();
    void volumeGrid();
    void writeRoundTrip();
    void volumeNeighborsRoundTrip();
    void readsPythonVolumeSpace();
    void morphMap_matchesPython();
    void icoDownsample_matchesPythonIco();
    void gradeToVertices_matchesPython();
    void bemNormals_matchPython_data();
    void bemNormals_matchPython();

private:
    std::string m_srcPath;
    std::string m_bemPath;
    mne::TemporaryDirectory m_dir;
    std::vector<std::unique_ptr<SourceSpace>> m_spaces;
};

//=============================================================================================================

void TestMneSourceSpaceOpsPython::initTestCase()
{
    const std::string base = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/bem";
    m_srcPath = base + "/sample-oct-6-src.fif";
    m_bemPath = base + "/sample-5120-bem.fif";
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(m_srcPath)) && std::filesystem::exists(mne::path_from_utf8(m_bemPath)), "test data missing");
    MNE_VERIFY(m_dir.is_valid());
    MNE_COMPARE(SourceSpace::read_source_spaces(m_srcPath, m_spaces), 0);
    MNE_COMPARE(static_cast<int>(m_spaces.size()), 2);
}

//=============================================================================================================

void TestMneSourceSpaceOpsPython::patchStatistics_data()
{
    mne::test::add_column<int>("hemi");
    mne::test::add_column<int>("memberSum");
    mne::test::add_column<int>("memberMax");
    mne::test::add_column<double>("areaSum");
    mne::test::add_column<double>("area0");
    mne::test::add_column<Vector3d>("aveNn0");
    mne::test::add_column<double>("devMean");

    mne::test::new_row("lh") << 0 << 155407 << 119 << 0.10062765177509901 << 3.6272687673290817e-05
                             << Vector3d(0.4407139718532562, -0.8963643908500671, 0.04797911271452904) << 0.4507984220981598;
    mne::test::new_row("rh") << 1 << 156866 << 120 << 0.10180982473617825 << 3.594727340331317e-05
                             << Vector3d(0.18588027358055115, -0.7848595380783081, 0.5911378860473633) << 0.45684412121772766;
}

void TestMneSourceSpaceOpsPython::patchStatistics()
{
    MNE_FETCH(int, hemi);
    MNE_FETCH(int, memberSum);
    MNE_FETCH(int, memberMax);
    MNE_FETCH(double, areaSum);
    MNE_FETCH(double, area0);
    MNE_FETCH(Vector3d, aveNn0);
    MNE_FETCH(double, devMean);

    SourceSpace& s = *m_spaces[hemi];
    MNE_COMPARE(s.add_patch_stats(), 0);
    MNE_COMPARE(static_cast<int>(s.patches.size()), s.nuse);

    int members = 0;
    int largest = 0;
    double area = 0.0;
    double dev = 0.0;
    for (int k = 0; k < s.nuse; ++k) {
        MNE_VERIFY(s.patches[k].has_value());
        const SourcePatch& p = *s.patches[k];
        MNE_COMPARE(p.vert, s.vertno[static_cast<std::size_t>(k)].value());
        members += static_cast<int>(p.memb_vert.size());
        largest = std::max(largest, static_cast<int>(p.memb_vert.size()));
        area += p.area;
        dev += p.dev_nn;
    }
    // Every vertex of the surface belongs to exactly one patch.
    MNE_COMPARE(members, s.np);
    MNE_COMPARE(members, memberSum);
    MNE_COMPARE(largest, memberMax);
    MNE_VERIFY2(closeTo(area, areaSum, 1e-4), std::format("area sum {:.10g}", area));
    MNE_VERIFY2(closeTo(s.patches[0]->area, area0, 1e-4), std::format("area0 {:.10g}", s.patches[0]->area));
    const Vector3d ave(s.patches[0]->ave_nn[0], s.patches[0]->ave_nn[1], s.patches[0]->ave_nn[2]);
    MNE_VERIFY2((ave - aveNn0).norm() < 1e-5, std::format("ave_nn {} {} {}", ave[0], ave[1], ave[2]));
    MNE_VERIFY2(closeTo(dev / s.nuse, devMean, 1e-4), std::format("dev mean {:.10g}", dev / s.nuse));
}

//=============================================================================================================

void TestMneSourceSpaceOpsPython::volumeGrid_data()
{
    mne::test::add_column<double>("exclude");
    mne::test::add_column<int>("nuse");
    mne::test::add_column<int>("vertnoSum");
    mne::test::add_column<double>("rrUsedSum");

    mne::test::new_row("no exclusion") << 0.0 << 1306 << 3227661 << 31.28;
    mne::test::new_row("exclude 30 mm") << 0.03 << 1194 << 2926151 << 27.3;
}

void TestMneSourceSpaceOpsPython::volumeGrid()
{
    MNE_FETCH(double, exclude);
    MNE_FETCH(int, nuse);
    MNE_FETCH(int, vertnoSum);
    MNE_FETCH(double, rrUsedSum);

    std::unique_ptr<MeshSurface> surf = MeshSurface::read_bem_surface(m_bemPath, FIFFV_BEM_SURF_ID_BRAIN, true);
    MNE_VERIFY(surf);
    MNE_COMPARE(surf->np, 2562);

    std::unique_ptr<SourceSpace> vol(SourceSpace::make_volume_source_space(*surf, 0.01f, static_cast<float>(exclude), 0.005f));
    MNE_VERIFY(vol);
    MNE_COMPARE(vol->np, 4590);
    MNE_COMPARE(vol->vol_dims[0], 15);
    MNE_COMPARE(vol->vol_dims[1], 18);
    MNE_COMPARE(vol->vol_dims[2], 17);
    MNE_VERIFY((vol->rr.row(0).cast<double>() - RowVector3d(-0.07, -0.09, -0.05)).norm() < 1e-6);
    MNE_VERIFY((vol->rr.row(vol->np - 1).cast<double>() - RowVector3d(0.07, 0.08, 0.11)).norm() < 1e-6);

    MNE_COMPARE(vol->nuse, nuse);
    MNE_COMPARE(index_values<VectorXi>(vol->vertno).sum(), vertnoSum);
    double used = 0.0;
    for (int k = 0; k < vol->nuse; ++k)
        used += vol->rr.row(vol->vertno[static_cast<std::size_t>(k)].value()).cast<double>().sum();
    MNE_VERIFY2(closeTo(used, rrUsedSum, 1e-5), std::format("rr used sum {:.10g}", used));
}

//=============================================================================================================

void TestMneSourceSpaceOpsPython::writeRoundTrip()
{
    const std::string path = mne::utf8_from_path(m_dir.file_path("roundtrip-src.fif"));
    {
        auto stream = FIFFStream::start_file(path);
        MNE_VERIFY(stream);
        for (const auto& s : m_spaces)
            MNE_COMPARE(s->writeToStream(*stream, false), 0);
        stream->end_file();
    }

    std::vector<std::unique_ptr<SourceSpace>> back;
    MNE_COMPARE(SourceSpace::read_source_spaces(path, back), 0);
    MNE_COMPARE(static_cast<int>(back.size()), 2);
    for (int h = 0; h < 2; ++h) {
        const SourceSpace& a = *m_spaces[h];
        const SourceSpace& b = *back[h];
        MNE_COMPARE(b.np, a.np);
        MNE_COMPARE(b.nuse, a.nuse);
        MNE_COMPARE(b.ntri, a.ntri);
        MNE_COMPARE(b.id, a.id);
        MNE_COMPARE(b.coord_frame, a.coord_frame);
        MNE_VERIFY(b.vertno == a.vertno);
        MNE_VERIFY((b.rr - a.rr).cwiseAbs().maxCoeff() < 1e-7f);
        MNE_VERIFY((b.nn - a.nn).cwiseAbs().maxCoeff() < 1e-6f);
    }

    // Writing only the selected points keeps exactly the used vertices.
    const std::string selPath = mne::utf8_from_path(m_dir.file_path("selected-src.fif"));
    {
        auto stream = FIFFStream::start_file(selPath);
        MNE_VERIFY(stream);
        MNE_COMPARE(m_spaces[0]->writeToStream(*stream, true), 0);
        stream->end_file();
    }
    std::vector<std::unique_ptr<SourceSpace>> sel;
    MNE_COMPARE(SourceSpace::read_source_spaces(selPath, sel), 0);
    MNE_COMPARE(static_cast<int>(sel.size()), 1);
    MNE_COMPARE(sel[0]->np, m_spaces[0]->nuse);
    // Like MNE-C, the point list carries no selection, so a surface space reads back with none in use.
    MNE_COMPARE(sel[0]->nuse, 0);
    for (int k = 0; k < sel[0]->np; ++k)
        MNE_VERIFY((sel[0]->rr.row(k) - m_spaces[0]->rr.row(m_spaces[0]->vertno[static_cast<std::size_t>(k)].value())).cwiseAbs().maxCoeff() < 1e-7f);
}

//=============================================================================================================

void TestMneSourceSpaceOpsPython::volumeNeighborsRoundTrip()
{
    // Brute force on mne-python's grid (no exclusion): pairs of used points at most
    // sqrt(3) grid apart. 28158 pairs, neighbour vertex numbers summing to 69766539.
    // mne-python's own neighbor_vert keeps one entry per used point: its mask
    // (_source_space.py, "removes = ...") tests flat array positions against vertno.
    std::unique_ptr<MeshSurface> surf = MeshSurface::read_bem_surface(m_bemPath, FIFFV_BEM_SURF_ID_BRAIN, true);
    MNE_VERIFY(surf);
    std::unique_ptr<SourceSpace> vol(SourceSpace::make_volume_source_space(*surf, 0.01f, 0.0f, 0.005f));
    MNE_VERIFY(vol);
    MNE_COMPARE(vol->nuse, 1306);

    auto usedNeighbors = [](const SourceSpace& s, std::int64_t& indexSum) {
        int pairs = 0;
        indexSum = 0;
        for (int k = 0; k < s.np; ++k) {
            if (!s.inuse[k])
                continue;
            for (int n : s.neighbor_vert[k]) {
                if (n >= 0) {
                    ++pairs;
                    indexSum += n;
                }
            }
        }
        return pairs;
    };
    std::int64_t indexSum = 0;
    MNE_COMPARE(usedNeighbors(*vol, indexSum), 28158);
    MNE_COMPARE(indexSum, std::int64_t(69766539));

    const std::string path = mne::utf8_from_path(m_dir.file_path("volume-src.fif"));
    const std::string selPath = mne::utf8_from_path(m_dir.file_path("volume-selected-src.fif"));
    for (bool selected : {false, true}) {
        auto stream = FIFFStream::start_file(std::string(selected ? selPath : path));
        MNE_VERIFY(stream);
        MNE_COMPARE(vol->writeToStream(*stream, selected), 0);
        stream->end_file();
    }

    std::vector<std::unique_ptr<SourceSpace>> back;
    MNE_COMPARE(SourceSpace::read_source_spaces(path, back), 0);
    MNE_COMPARE(static_cast<int>(back.size()), 1);
    const SourceSpace& b = *back[0];
    MNE_COMPARE(b.type, static_cast<int>(FIFFV_MNE_SPACE_VOLUME));
    MNE_COMPARE(b.np, vol->np);
    MNE_COMPARE(b.nuse, vol->nuse);
    MNE_VERIFY(b.vertno == vol->vertno);
    for (int c = 0; c < 3; ++c)
        MNE_COMPARE(b.vol_dims[c], vol->vol_dims[c]);
    MNE_COMPARE(b.nneighbor_vert, vol->nneighbor_vert);
    for (int k = 0; k < vol->np; ++k)
        MNE_COMPARE(b.neighbor_vert[k], vol->neighbor_vert[k]);

    // The selected-only file renumbers neighbours to positions among the used points
    // and, carrying no selection, reads back with every point in use.
    std::vector<std::unique_ptr<SourceSpace>> sel;
    MNE_COMPARE(SourceSpace::read_source_spaces(selPath, sel), 0);
    MNE_COMPARE(sel[0]->np, 1306);
    MNE_COMPARE(sel[0]->nuse, 1306);
    std::int64_t selSum = 0;
    MNE_COMPARE(usedNeighbors(*sel[0], selSum), 28158);
    for (int k = 0; k < sel[0]->np; ++k) {
        for (int n : sel[0]->neighbor_vert[k]) {
            if (n >= 0)
                MNE_VERIFY((sel[0]->rr.row(n) - vol->rr.row(vol->vertno[static_cast<std::size_t>(k)].value())).norm() < 0.0175f);
        }
    }
}

//=============================================================================================================

void TestMneSourceSpaceOpsPython::icoDownsample_matchesPythonIco()
{
    // make_ico_fixture.py: a shuffled, radially scaled mne-python ico-4 sphere; its ico-2 vertices are known.
    std::ifstream in(MNE_SOURCE_SPACE_DATA_DIR "/ico4-perm.txt");
    MNE_VERIFY(in.is_open());
    SourceSpaceHemisphere hemi;
    hemi.np = 2562;
    hemi.rr.resize(hemi.np, 3);
    for (int i = 0; i < hemi.np; ++i)
        in >> hemi.rr(i, 0) >> hemi.rr(i, 1) >> hemi.rr(i, 2);
    hemi.inuse = VectorXi::Ones(hemi.np);
    hemi.nuse = hemi.np;

    std::ifstream selIn(MNE_SOURCE_SPACE_DATA_DIR "/ico2-in-ico4-perm.txt");
    MNE_VERIFY(selIn.is_open());
    std::vector<int> fields;
    for (int value = 0; selIn >> value;)
        fields.push_back(value);
    VectorXi expected(static_cast<Index>(fields.size()));
    for (int i = 0; i < static_cast<int>(fields.size()); ++i)
        expected(i) = fields[static_cast<std::size_t>(i)];

    const SourceSpaceHemisphere down = SourceSpace::icoDownsample(hemi, 2);
    MNE_COMPARE(down.nuse, 162);
    MNE_COMPARE(down.inuse.sum(), 162);
    MNE_VERIFY(index_values<VectorXi>(down.vertno) == expected);
    MNE_COMPARE(SourceSpace::icoDownsample(hemi, 0).nuse, 12);

    ScopedLogCapture capture;
    MNE_COMPARE(SourceSpace::icoDownsample(SourceSpaceHemisphere(), 2).nuse, SourceSpaceHemisphere().nuse);
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "SourceSpace::icoDownsample - Hemisphere has no vertices."), capture.dump().c_str());
}

//=============================================================================================================

void TestMneSourceSpaceOpsPython::gradeToVertices_matchesPython()
{
    // Reference values produced by mne.grade_to_vertices("large", 2, subjects_dir=data/morph-subjects) (mne 1.11).
    const std::string subjectsDir = std::string(MNE_SOURCE_SPACE_DATA_DIR "/morph-subjects");
    const std::vector<int> lh = {1, 9, 18, 22, 24, 25, 30, 32, 61, 62, 63, 64, 79, 84, 85, 86, 87, 88, 89, 90, 108, 115, 116, 117, 118, 119, 137, 140, 162, 165, 168, 171, 174, 177, 182, 184, 185, 190, 196, 199, 202, 205, 209, 210, 212, 216, 219, 221, 224, 228, 244, 246, 249, 251, 254, 257, 261, 262, 267, 272, 275, 276, 277, 281, 282, 289, 294, 297, 305, 309, 310, 312, 316, 346, 350, 352, 355, 356, 363, 366, 368, 371, 373, 376, 379, 383, 384, 386, 390, 394, 398, 400, 403, 404, 411, 419, 421, 425, 427, 431, 432, 434, 438, 466, 471, 474, 477, 478, 485, 487, 488, 489, 492, 493, 495, 498, 503, 505, 506, 509, 512, 516, 518, 521, 522, 529, 533, 538, 541, 547, 550, 555, 560, 562, 563, 565, 568, 573, 575, 576, 579, 582, 586, 589, 591, 592, 599, 603, 605, 607, 609, 612, 617, 619, 620, 623, 624, 625, 628, 629, 637, 640};
    const std::vector<int> rh = {1, 2, 9, 10, 16, 17, 18, 19, 20, 22, 24, 25, 28, 30, 32, 36, 37, 39, 44, 48, 52, 58, 61, 63, 64, 66, 74, 85, 86, 87, 88, 89, 90, 93, 95, 115, 116, 117, 118, 120, 124, 137, 142, 147, 151, 153, 154, 161, 167, 169, 176, 177, 182, 186, 187, 190, 192, 194, 201, 202, 205, 209, 211, 215, 226, 233, 236, 244, 257, 263, 267, 271, 273, 277, 280, 282, 286, 290, 296, 302, 305, 309, 310, 312, 316, 318, 347, 352, 355, 356, 366, 368, 371, 373, 379, 383, 384, 385, 389, 394, 398, 400, 403, 404, 411, 414, 419, 422, 425, 428, 431, 432, 434, 438, 461, 471, 474, 478, 483, 484, 487, 490, 492, 493, 498, 502, 503, 505, 506, 509, 512, 516, 518, 521, 522, 529, 533, 540, 543, 549, 552, 557, 560, 563, 572, 579, 580, 581, 590, 592, 596, 597, 607, 610, 615, 617, 621, 626, 628, 629, 633, 636};
    // A surface without trailing tags ends cleanly; reaching EOF must not be reported as an error.
    ScopedLogCapture capture;
    const std::vector<std::vector<VertexIndex>> v = SourceSpace::gradeToVertices(subjectsDir, "large", 2);
    MNE_VERIFY2(!capture.contains(mne::Log::Level::Critical), capture.dump().c_str());
    MNE_COMPARE(v.size(), 2);
    MNE_VERIFY(v[0] == make_indices<VertexIndex>(lh));
    MNE_VERIFY(v[1] == make_indices<VertexIndex>(rh));

    // mne raises for grades that map two ico vertices onto one surface vertex (162 vertices, grade 2).
    capture.clear();
    MNE_VERIFY(SourceSpace::gradeToVertices(subjectsDir, "small", 2).empty());
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "Cannot use icosahedral grade 2"), capture.dump().c_str());
}

//=============================================================================================================

void TestMneSourceSpaceOpsPython::readsPythonVolumeSpace()
{
    // data/sample-vol25-src.fif from make_volume_src_fixture.py: mne-python's 25 mm volume grid
    // with neighbourhoods, voxel / MRI transforms and the parent-MRI block (MRI shrunk to 32^3).
    std::vector<std::unique_ptr<SourceSpace>> spaces;
    MNE_COMPARE(SourceSpace::read_source_spaces(std::string(MNE_SOURCE_SPACE_DATA_DIR "/sample-vol25-src.fif"), spaces), 0);
    MNE_COMPARE(static_cast<int>(spaces.size()), 1);
    const SourceSpace& v = *spaces[0];
    MNE_COMPARE(v.type, static_cast<int>(FIFFV_MNE_SPACE_VOLUME));
    MNE_COMPARE(v.np, 504);
    MNE_COMPARE(v.nuse, 87);
    MNE_COMPARE(index_values<VectorXi>(v.vertno).sum(), 20591);
    double used = 0.0;
    for (int k = 0; k < v.nuse; ++k)
        used += v.rr.row(v.vertno[static_cast<std::size_t>(k)].value()).cast<double>().sum();
    MNE_VERIFY(closeTo(used, 1.4000000320374966, 1e-6));

    // 26 entries per grid point; mne-python keeps one non-negative neighbour per used point.
    MNE_COMPARE(static_cast<int>(v.neighbor_vert.size()), 504);
    MNE_COMPARE(v.nneighbor_vert.sum(), 13104);
    int nonneg = 0;
    std::int64_t nsum = 0;
    for (const VectorXi& n : v.neighbor_vert)
        for (int j : n)
            if (j >= 0) {
                ++nonneg;
                nsum += j;
            }
    MNE_COMPARE(nonneg, 87);
    MNE_COMPARE(nsum, std::int64_t(15110));

    MNE_COMPARE(v.vol_dims[0], 7);
    MNE_COMPARE(v.vol_dims[1], 9);
    MNE_COMPARE(v.vol_dims[2], 8);
    MNE_COMPARE(v.MRI_vol_dims[0], 32);
    MNE_COMPARE(v.MRI_vol_dims[1], 32);
    MNE_COMPARE(v.MRI_vol_dims[2], 32);
    MNE_COMPARE(v.MRI_volume, std::string("T1.mgz"));

    MNE_VERIFY(v.voxel_surf_RAS_t && !v.voxel_surf_RAS_t->empty());
    Eigen::Matrix<float, 3, 4> srcMri;
    srcMri << 0.025f, 0.0f, 0.0f, -0.075f, 0.0f, 0.025f, 0.0f, -0.1f, 0.0f, 0.0f, 0.025f, -0.05f;
    MNE_VERIFY((Eigen::Map<const Eigen::Matrix4f>(v.voxel_surf_RAS_t->trans.data()).topRows<3>() - srcMri).cwiseAbs().maxCoeff() < 1e-7f);

    MNE_VERIFY(v.MRI_voxel_surf_RAS_t && !v.MRI_voxel_surf_RAS_t->empty());
    Eigen::Matrix<float, 3, 4> voxMri;
    voxMri << -0.001f, 0.0f, 0.0f, 0.128f, 0.0f, 0.0f, 0.001f, -0.128f, 0.0f, -0.001f, 0.0f, 0.128f;
    MNE_VERIFY((Eigen::Map<const Eigen::Matrix4f>(v.MRI_voxel_surf_RAS_t->trans.data()).topRows<3>() - voxMri).cwiseAbs().maxCoeff() < 1e-7f);

    MNE_VERIFY(v.MRI_surf_RAS_RAS_t && !v.MRI_surf_RAS_RAS_t->empty());
    MNE_VERIFY((Eigen::Map<const Eigen::Matrix4f>(v.MRI_surf_RAS_RAS_t->trans.data()).block<3, 1>(0, 3) - Vector3f(-0.0052736131f, 0.0090390854f, -0.0272879638f)).cwiseAbs().maxCoeff() < 1e-8f);

    MNE_VERIFY(v.interpolator);
    MNE_COMPARE(v.interpolator->rows(), 32 * 32 * 32);
    MNE_COMPARE(v.interpolator->cols(), 504);

    // Writing it back keeps the volume information; mne-python reads that file back
    // identically (type, vertno, rr, shape, MRI dims and name, all three transforms, neighbours).
    const std::string path = mne::utf8_from_path(m_dir.file_path("python-vol-src.fif"));
    {
        auto stream = FIFFStream::start_file(path);
        MNE_VERIFY(stream);
        MNE_COMPARE(v.writeToStream(*stream, false), 0);
        stream->end_file();
    }
    std::vector<std::unique_ptr<SourceSpace>> back;
    MNE_COMPARE(SourceSpace::read_source_spaces(path, back), 0);
    const SourceSpace& b = *back[0];
    MNE_VERIFY(b.vertno == v.vertno);
    MNE_COMPARE(b.nneighbor_vert, v.nneighbor_vert);
    for (int c = 0; c < 3; ++c) {
        MNE_COMPARE(b.vol_dims[c], v.vol_dims[c]);
        MNE_COMPARE(b.MRI_vol_dims[c], v.MRI_vol_dims[c]);
    }
    MNE_COMPARE(b.MRI_volume, v.MRI_volume);
    MNE_VERIFY(b.voxel_surf_RAS_t && b.MRI_voxel_surf_RAS_t && b.MRI_surf_RAS_RAS_t);
    MNE_VERIFY((Eigen::Map<const Eigen::Matrix4f>(b.voxel_surf_RAS_t->trans.data()) - Eigen::Map<const Eigen::Matrix4f>(v.voxel_surf_RAS_t->trans.data())).cwiseAbs().maxCoeff() < 1e-7f);
    MNE_VERIFY((Eigen::Map<const Eigen::Matrix4f>(b.MRI_voxel_surf_RAS_t->trans.data()) - Eigen::Map<const Eigen::Matrix4f>(v.MRI_voxel_surf_RAS_t->trans.data())).cwiseAbs().maxCoeff() < 1e-7f);
    MNE_VERIFY((Eigen::Map<const Eigen::Matrix4f>(b.MRI_surf_RAS_RAS_t->trans.data()) - Eigen::Map<const Eigen::Matrix4f>(v.MRI_surf_RAS_RAS_t->trans.data())).cwiseAbs().maxCoeff() < 1e-7f);
    MNE_VERIFY(b.interpolator);
    MNE_COMPARE(b.interpolator->rows(), v.interpolator->rows());
}

//=============================================================================================================

void TestMneSourceSpaceOpsPython::bemNormals_matchPython_data()
{
    mne::test::add_column<bool>("addGeom");
    mne::test::add_column<int>("surface");
    mne::test::add_column<double>("absSum");
    mne::test::add_column<Vector3d>("normal17");

    // The inner skull stores no normals, the outer skull stores +z everywhere.
    const Vector3d fromTris(0.5611954153999911, 1.8265034145236605e-09, 0.827683336629433);
    mne::test::new_row("inner skull, computed") << false << 0 << 241.34681585493314 << fromTris;
    mne::test::new_row("outer skull, stored") << false << 1 << 162.0 << Vector3d(0.0, 0.0, 1.0);
    mne::test::new_row("inner skull, add geometry") << true << 0 << 241.34681585493314 << fromTris;
    mne::test::new_row("outer skull, add geometry") << true << 1 << 241.3468137193307
                                                    << Vector3d(0.5611953385795905, 1.6235588582961614e-09, 0.827683388716083);
}

void TestMneSourceSpaceOpsPython::bemNormals_matchPython()
{
    MNE_FETCH(bool, addGeom);
    MNE_FETCH(int, surface);
    MNE_FETCH(double, absSum);
    MNE_FETCH(Vector3d, normal17);

    const BEMSurfaceSet bem = BEMSurfaceSet::read(MNE_SOURCE_SPACE_DATA_DIR "/ico2-bem.fif", addGeom).value();
    MNE_COMPARE(bem.size(), 2);

    // mne.read_bem_surfaces(patch_stats=addGeom): normals from the triangles when
    // none are stored or when the geometry is completed, else the stored ones.
    const BEMSurface& s = bem[surface];
    MNE_COMPARE(static_cast<int>(s.nn.rows()), 162);
    MNE_VERIFY2(closeTo(s.nn.cwiseAbs().cast<double>().sum(), absSum, 1e-6),
                std::format("|nn| sum {:.17g}", s.nn.cwiseAbs().cast<double>().sum()));
    MNE_VERIFY((s.nn.row(17).cast<double>().transpose() - normal17).norm() < 1e-6);
}

//=============================================================================================================

void TestMneSourceSpaceOpsPython::morphMap_matchesPython()
{
    // data/morph-subjects (make_morph_fixture.py): ico-2 and rotated ico-3 spheres of two subjects and
    // the morph maps mne.read_morph_map computed between them.
    const std::string subjects = std::string(MNE_SOURCE_SPACE_DATA_DIR "/morph-subjects");
    const std::string file = subjects + "/morph-maps/large-small-morph.fif";
    for (int hemi = 0; hemi < 2; ++hemi) {
        const std::string name = std::string(hemi == 0 ? "/lh" : "/rh") + ".sphere.reg";
        FreeSurferSurface small;
        FreeSurferSurface large;
        MNE_VERIFY(FreeSurferSurface::read((subjects + "/small/surf" + name), small, false));
        MNE_VERIFY(FreeSurferSurface::read((subjects + "/large/surf" + name), large, false));
        for (const auto& [from, to, fromSurf, toSurf] : {std::tuple{"small", "large", &small, &large}, std::tuple{"large", "small", &large, &small}}) {
            const auto python = MorphMap::read(file, from, to, hemi);
            MNE_VERIFY(python);
            const MorphMap ours = MorphMap::compute(fromSurf->rr(), fromSurf->tris(), toSurf->rr());
            MNE_COMPARE(ours.map->rows(), python->map->rows());
            MNE_COMPARE(ours.map->cols(), python->map->cols());
            // Every row must pick python's triangle and weights, up to float storage precision.
            const Eigen::MatrixXd diff = Eigen::MatrixXd(ours.toEigen() - python->toEigen()).cwiseAbs();
            const double worstRow = diff.rowwise().sum().maxCoeff();
            MNE_VERIFY2(worstRow < 1e-4, std::format("{} -> {} hemi {}: {}", from, to, hemi, worstRow));
            // Rows are interpolation weights.
            MNE_VERIFY((Eigen::VectorXd(ours.toEigen() * Eigen::VectorXd::Ones(ours.map->cols())).array() - 1.0).abs().maxCoeff() < 1e-5);
        }
    }

    // Round trip through our writer.
    MorphMap left = *MorphMap::read(file, "small", "large", 0);
    left.from_subj = "a";
    left.to_subj = "b";
    mne::TemporaryDirectory dir;
    MNE_VERIFY(MorphMap::write(dir.file_path("a-b-morph.fif"), {&left}));
    const auto back = MorphMap::read(dir.file_path("a-b-morph.fif"), "a", "b", 0);
    MNE_VERIFY(back);
    MNE_COMPARE((back->toEigen() - left.toEigen()).norm(), 0.0);
    MNE_VERIFY(!MorphMap::read(dir.file_path("a-b-morph.fif"), "a", "b", 1));
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestMneSourceSpaceOpsPython, MNE_TEST_DATA(patchStatistics), MNE_TEST_DATA(volumeGrid), MNE_TEST(writeRoundTrip), MNE_TEST(volumeNeighborsRoundTrip), MNE_TEST(readsPythonVolumeSpace), MNE_TEST(morphMap_matchesPython), MNE_TEST(icoDownsample_matchesPythonIco), MNE_TEST(gradeToVertices_matchesPython), MNE_TEST_DATA(bemNormals_matchPython))
