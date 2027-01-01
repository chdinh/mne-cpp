//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_fwd_source_space_python.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     July, 2026
 * @brief    Checks SourceSpace against values read by mne-python.
 *
 * The existing source space test asserts that np and nuse are greater than
 * zero and discards the return of find_source_space_hemi, so it would pass
 * with every coordinate wrong. The expectations here instead come from
 * mne.read_source_spaces on the same file, an independent implementation, so
 * a passing run is evidence that MNE-CPP reads the geometry correctly rather
 * than merely consistently.
 *
 * Reference values were produced with:
 *
 *   import mne
 *   src = mne.read_source_spaces('sample-oct-6-src.fif')
 *   for s in src:
 *       print(s['id'], s['np'], s['ntri'], s['nuse'], s['coord_frame'],
 *             s['rr'][0], s['rr'].sum(), s['nn'][0],
 *             s['vertno'][:5], s['vertno'].sum())
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/fwd/source_space/source_space.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/core/transform.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <memory>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * DECLARE CLASS TestMneSourceSpacePython
 *
 * @brief Compares SourceSpace against mne-python reference values.
 */
class TestMneSourceSpacePython
{
public:
    TestMneSourceSpacePython() = default;

private:
    static std::string srcPath();

    std::vector<std::unique_ptr<SourceSpace>> m_spaces;

public:
    void initTestCase();

    void geometry_matchesPython_data();
    void geometry_matchesPython();

    void firstVertex_matchesPython_data();
    void firstVertex_matchesPython();

    void hemisphereIdentification_data();
    void hemisphereIdentification();

    void transform_isRigidAndUpdatesFrame();
};

//=============================================================================================================
// DEFINE METHODS
//=============================================================================================================

std::string TestMneSourceSpacePython::srcPath()
{
    return mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/bem/sample-oct-6-src.fif";
}

//=============================================================================================================

void TestMneSourceSpacePython::initTestCase()
{
    if (!std::filesystem::exists(mne::path_from_utf8(srcPath()))) {
        MNE_SKIP("Source space test data not found");
    }

    const int res = SourceSpace::read_source_spaces(srcPath(), m_spaces);
    MNE_VERIFY2(res != FIFF_FAIL, "read_source_spaces reported failure");

    // mne-python reports two hemispheres for this file. Getting a different
    // number means the rest of the comparison is meaningless.
    MNE_COMPARE(static_cast<int>(m_spaces.size()), 2);
}

//=============================================================================================================

void TestMneSourceSpacePython::geometry_matchesPython_data()
{
    mne::test::add_column<int>("hemi");
    mne::test::add_column<int>("id");
    mne::test::add_column<int>("np");
    mne::test::add_column<int>("ntri");
    mne::test::add_column<int>("nuse");
    mne::test::add_column<int>("coordFrame");
    mne::test::add_column<int>("vertnoSum");

    // From mne.read_source_spaces. FIFFV_MNE_SURF_LEFT_HEMI is 101 and
    // FIFFV_MNE_SURF_RIGHT_HEMI is 102; coord frame 5 is FIFFV_COORD_MRI.
    mne::test::new_row("left") << 0 << 101 << 155407 << 310810 << 4098 << 5 << 318245580;
    mne::test::new_row("right") << 1 << 102 << 156866 << 313728 << 4098 << 5 << 322212481;
}

//=============================================================================================================

void TestMneSourceSpacePython::geometry_matchesPython()
{
    MNE_FETCH(int, hemi);
    MNE_FETCH(int, id);
    MNE_FETCH(int, np);
    MNE_FETCH(int, ntri);
    MNE_FETCH(int, nuse);
    MNE_FETCH(int, coordFrame);
    MNE_FETCH(int, vertnoSum);

    const SourceSpace& s = *m_spaces.at(static_cast<size_t>(hemi));

    MNE_COMPARE(s.id, id);
    MNE_COMPARE(s.np, np);
    MNE_COMPARE(s.ntri, ntri);
    MNE_COMPARE(s.nuse, nuse);
    MNE_COMPARE(s.coord_frame, coordFrame);

    // Sizes have to follow from the counts, otherwise a later index is unsafe.
    MNE_COMPARE(static_cast<int>(s.rr.rows()), np);
    MNE_COMPARE(static_cast<int>(s.nn.rows()), np);
    MNE_COMPARE(static_cast<int>(s.vertno.size()), nuse);
    MNE_COMPARE(static_cast<int>(s.inuse.size()), np);

    // The sum pins every entry of vertno at once. Comparing only the first few
    // would miss a reader that goes wrong partway through the list.
    MNE_COMPARE(static_cast<int>(index_values<VectorXi>(s.vertno).sum()), vertnoSum);

    // inuse is the boolean form of vertno, so the two have to agree.
    MNE_COMPARE(static_cast<int>(s.inuse.sum()), nuse);
    for (const mne::VertexIndex vertex : s.vertno) {
        MNE_VERIFY2(s.inuse(vertex.value()) != 0, std::format("vertex {} is in vertno but not marked in inuse", vertex.value()));
    }
}

//=============================================================================================================

void TestMneSourceSpacePython::firstVertex_matchesPython_data()
{
    mne::test::add_column<int>("hemi");
    mne::test::add_column<double>("rrX");
    mne::test::add_column<double>("rrY");
    mne::test::add_column<double>("rrZ");
    mne::test::add_column<double>("nnX");
    mne::test::add_column<double>("nnY");
    mne::test::add_column<double>("nnZ");
    mne::test::add_column<double>("rrSum");

    // Positions are in metres and normals are unit length, both straight from
    // mne-python. rrSum covers all 155407 or 156866 vertices at once, so a
    // reader that mangles anything after the first row still fails.
    mne::test::new_row("left")
        << 0
        << -0.02095193 << -0.086276777 << 0.013240334
        << -0.018733552 << -0.9565033 << 0.29111955
        << 153.167290269;
    mne::test::new_row("right")
        << 1
        << 0.017825179 << -0.085788988 << 0.008352406
        << 0.20627107 << -0.937107 << 0.2815719
        << 8699.537465011;
}

//=============================================================================================================

void TestMneSourceSpacePython::firstVertex_matchesPython()
{
    MNE_FETCH(int, hemi);
    MNE_FETCH(double, rrX);
    MNE_FETCH(double, rrY);
    MNE_FETCH(double, rrZ);
    MNE_FETCH(double, nnX);
    MNE_FETCH(double, nnY);
    MNE_FETCH(double, nnZ);
    MNE_FETCH(double, rrSum);

    const SourceSpace& s = *m_spaces.at(static_cast<size_t>(hemi));

    // The file stores single precision, so the tolerance is set by float, not
    // by the algorithm.
    const double eps = 1.0e-6;

    MNE_VERIFY2(std::fabs(s.rr(0, 0) - rrX) < eps,
                std::format("rr[0].x is {}, mne-python says {}", s.rr(0, 0), rrX));
    MNE_VERIFY2(std::fabs(s.rr(0, 1) - rrY) < eps,
                std::format("rr[0].y is {}, mne-python says {}", s.rr(0, 1), rrY));
    MNE_VERIFY2(std::fabs(s.rr(0, 2) - rrZ) < eps,
                std::format("rr[0].z is {}, mne-python says {}", s.rr(0, 2), rrZ));

    MNE_VERIFY2(std::fabs(s.nn(0, 0) - nnX) < eps,
                std::format("nn[0].x is {}, mne-python says {}", s.nn(0, 0), nnX));
    MNE_VERIFY2(std::fabs(s.nn(0, 1) - nnY) < eps,
                std::format("nn[0].y is {}, mne-python says {}", s.nn(0, 1), nnY));
    MNE_VERIFY2(std::fabs(s.nn(0, 2) - nnZ) < eps,
                std::format("nn[0].z is {}, mne-python says {}", s.nn(0, 2), nnZ));

    // Accumulating 150k single precision values leaves more room than a single
    // coordinate does, so the tolerance is relative to the magnitude.
    const double sum = s.rr.cast<double>().sum();
    MNE_VERIFY2(std::fabs(sum - rrSum) < 1.0e-3 * std::fabs(rrSum),
                std::format("rr sums to {}, mne-python says {}", sum, rrSum));

    // Normals must be unit length; a reader that swapped rr and nn would pass
    // the component checks above on a lucky file but not this.
    for (int i = 0; i < std::min<int>(64, s.nn.rows()); ++i) {
        const double len = s.nn.row(i).cast<double>().norm();
        MNE_VERIFY2(std::fabs(len - 1.0) < 1.0e-4,
                    std::format("normal {} has length {}", i, len));
    }
}

//=============================================================================================================

void TestMneSourceSpacePython::hemisphereIdentification_data()
{
    mne::test::add_column<int>("hemi");
    mne::test::add_column<int>("expectedHemiId");
    mne::test::add_column<bool>("expectedIsLeft");

    mne::test::new_row("left") << 0 << 101 << true;
    mne::test::new_row("right") << 1 << 102 << false;
}

//=============================================================================================================

void TestMneSourceSpacePython::hemisphereIdentification()
{
    MNE_FETCH(int, hemi);
    MNE_FETCH(int, expectedHemiId);
    MNE_FETCH(bool, expectedIsLeft);

    const SourceSpace& s = *m_spaces.at(static_cast<size_t>(hemi));

    // The existing test called this and discarded the result with Q_UNUSED.
    MNE_COMPARE(static_cast<int>(s.find_source_space_hemi()), expectedHemiId);
    MNE_COMPARE(s.is_left_hemi(), expectedIsLeft);
}

//=============================================================================================================

void TestMneSourceSpacePython::transform_isRigidAndUpdatesFrame()
{
    SourceSpace& s = *m_spaces.at(0);

    const MatrixX3f rrBefore = s.rr;
    const int frameBefore = s.coord_frame;
    MNE_COMPARE(frameBefore, 5); // FIFFV_COORD_MRI

    // A pure translation of 10 mm along x, expressed MRI to head.
    mne::Transform t;
    t.from = 5; // FIFFV_COORD_MRI
    t.to = 4;   // FIFFV_COORD_HEAD
    t.trans = mne::identity_transform<float>();
    mne::matrix_view(t.trans)[0, 3] = 0.01f;

    // The inverse of a pure translation is the opposite translation, so it can
    // be written down rather than computed. That keeps this test off Eigen's
    // LU module, which the library does not otherwise pull in.
    t.invtrans = mne::identity_transform<float>();
    mne::matrix_view(t.invtrans)[0, 3] = -0.01f;

    MNE_COMPARE(s.transform_source_space(t), 0);

    // The frame has to follow the transform, otherwise later stages combine
    // coordinates from two different spaces without noticing.
    MNE_COMPARE(s.coord_frame, 4);

    // Every vertex moves by exactly the translation.
    for (int i = 0; i < std::min<int>(128, s.rr.rows()); ++i) {
        MNE_VERIFY2(std::fabs(s.rr(i, 0) - (rrBefore(i, 0) + 0.01f)) < 1.0e-6f,
                    std::format("vertex {} x moved to {}, expected {}", i, s.rr(i, 0), rrBefore(i, 0) + 0.01f));
        MNE_VERIFY2(std::fabs(s.rr(i, 1) - rrBefore(i, 1)) < 1.0e-6f, "y should not move");
        MNE_VERIFY2(std::fabs(s.rr(i, 2) - rrBefore(i, 2)) < 1.0e-6f, "z should not move");
    }

    // Distances survive a rigid transform.
    const double dBefore = (rrBefore.row(0) - rrBefore.row(1)).cast<double>().norm();
    const double dAfter = (s.rr.row(0) - s.rr.row(1)).cast<double>().norm();
    MNE_VERIFY2(std::fabs(dBefore - dAfter) < 1.0e-6,
                std::format("distance changed from {} to {}", dBefore, dAfter));
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestMneSourceSpacePython, MNE_TEST_DATA(geometry_matchesPython), MNE_TEST_DATA(firstVertex_matchesPython), MNE_TEST_DATA(hemisphereIdentification), MNE_TEST(transform_isRigidAndUpdatesFrame))
