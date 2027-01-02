//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2017-2026 MNE-CPP Authors
 *
 * @file     test_fwd_coregistration.cpp
 * @author   Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>
 * @since    0.1.0
 * @date     April, 2017
 * @brief    Tests the coregistration of digitizer data with a head surface (Coregistration).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/log.h>
#include <mne/core/dig_point.h>
#include <mne/core/digitizer_data.h>
#include <mne/core/transform.h>
#include <mne/fwd/bem/bem_surface.h>
#include <mne/fwd/bem/bem_surface_set.h>
#include <mne/fwd/surface/coregistration.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/io/fiff/fiff_dig_io.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Geometry>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <numbers>
#include <format>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * DECLARE CLASS TestFwdCoregistration
 *
 * @brief Tests the head surface geometry and the alignment of Coregistration.
 *
 */
class TestFwdCoregistration
{
public:
    TestFwdCoregistration();

public:
    void initTestCase();
    void headSurfaceGeometry();
    void scale();
    void alignFiducials_data();
    void alignFiducials();
    void digitizerDistances();
    void cleanupTestCase();

private:
    std::string m_sBemPath;
};

//=============================================================================================================

TestFwdCoregistration::TestFwdCoregistration() = default;

//=============================================================================================================

void TestFwdCoregistration::initTestCase()
{
    m_sBemPath = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/bem/sample-5120-bem.fif";
}

//=============================================================================================================

void TestFwdCoregistration::headSurfaceGeometry()
{
    // The inner skull of a one-layer BEM, completed with the neighbourhood the closest-point searches use
    const BEMSurfaceSet bem = BEMSurfaceSet::read(m_sBemPath, false).value();
    MNE_COMPARE(bem.size(), std::size_t{1});
    const Coregistration coreg(bem[0]);
    MNE_COMPARE(coreg.head().id, FIFFV_BEM_SURF_ID_BRAIN);
    MNE_COMPARE(coreg.head().np, 2562);
    MNE_COMPARE(coreg.head().ntri, 5120);
    MNE_COMPARE(coreg.head().nneighbor_tri.size(), Eigen::Index(2562));
    MNE_VERIFY(coreg.head().nneighbor_tri.minCoeff() >= 3);
    MNE_COMPARE(coreg.head().nneighbor_vert.size(), Eigen::Index(2562));
}

//=============================================================================================================

void TestFwdCoregistration::scale()
{
    BEMSurface head;
    head.np = 3;
    head.rr = MatrixXf::Ones(3, 3);
    Coregistration coreg(head);
    coreg.scale(Vector3f(2.0f, 0.5f, 3.0f));
    MNE_COMPARE(coreg.head().rr(0, 0), 2.0f);
    MNE_COMPARE(coreg.head().rr(1, 1), 0.5f);
    MNE_COMPARE(coreg.head().rr(2, 2), 3.0f);
}

//=============================================================================================================

void TestFwdCoregistration::alignFiducials_data()
{
    mne::test::add_column<int>("niter");
    mne::test::add_column<bool>("scaleHead");
    mne::test::add_column<double>("headScale");
    mne::test::add_column<double>("tiltDeg");
    mne::test::add_column<double>("tolMm");
    mne::test::add_column<int>("outliers");
    // The fiducials alone define the head frame exactly; ICP must keep it there. A digitization
    // tilted 3 degrees about the nasion is off by several mm until ICP pulls the points onto the
    // scalp; points may slide along it, so that row checks the distance to the surface instead.
    // Outliers are pushed 30 mm outward (16-30 mm from the scalp per scipy cKDTree on the
    // vertices) and must be discarded at a 10 mm limit before ICP.
    mne::test::new_row("fiducials only") << 0 << false << 1.0 << 0.0 << 0.01 << 0;
    mne::test::new_row("ICP from the exact start") << 10 << false << 1.0 << 0.0 << 0.3 << 0;
    mne::test::new_row("ICP, tilted digitization") << 10 << false << 1.0 << 3.0 << 1.0 << 0;
    mne::test::new_row("head 10% larger, scaled") << 0 << true << 1.1 << 0.0 << 2.0 << 0;
    mne::test::new_row("ICP, outliers discarded") << 10 << false << 1.0 << 0.0 << 0.3 << 5;
}

void TestFwdCoregistration::alignFiducials()
{
    MNE_FETCH(int, niter);
    MNE_FETCH(bool, scaleHead);
    MNE_FETCH(double, headScale);
    MNE_FETCH(double, tiltDeg);
    MNE_FETCH(double, tolMm);
    MNE_FETCH(int, outliers);

    const std::string dir = mne::utf8_from_path(mne::executable_dir()) + "/../resources/general/hpiAlignment/";
    const BEMSurfaceSet bem = BEMSurfaceSet::read((dir + "fsaverage-head.fif"), false).value();
    const auto head = std::ranges::find_if(bem, [](const BEMSurface& s) { return s.id == FIFFV_BEM_SURF_ID_HEAD; });
    MNE_VERIFY(head != bem.end());
    Coregistration coreg(*head);
    const MatrixX3f mriRr = coreg.head().rr;
    DigitizerData mriDig = read_digitizer_data((dir + "fsaverage-fiducials.fif")).value();
    MNE_COMPARE(mriDig.points.size(), std::size_t{3});

    // mne-python get_ras_to_neuromag_trans(nasion, lpa, rpa) of the fsaverage fiducials.
    Matrix4f mriHead;
    mriHead << 0.999993682f, 0.003551874f, 0.000202048f, -0.001762732f,
        -0.003557634f, 0.998389125f, 0.056625858f, 0.031094351f,
        -0.000000595f, -0.056626219f, 0.998395443f, 0.039597249f,
        0.0f, 0.0f, 0.0f, 1.0f;
    const float s = static_cast<float>(headScale);
    Vector3f nasionHead = Vector3f::Zero();
    for (const DigPoint& fid : mriDig.points)
        if (fid.ident == FIFFV_POINT_NASION)
            nasionHead = s * (mriHead.topLeftCorner<3, 3>() * Map<const Vector3f>(fid.r) + mriHead.topRightCorner<3, 1>());
    const Matrix3f tilt = AngleAxisf(static_cast<float>(tiltDeg * std::numbers::pi / 180.0), Vector3f::UnitX()).toRotationMatrix();
    auto toHead = [&](const Vector3f& rMri) {
        const Vector3f h = s * (mriHead.topLeftCorner<3, 3>() * rMri + mriHead.topRightCorner<3, 1>());
        return Vector3f(tilt * (h - nasionHead) + nasionHead);
    };

    DigitizerData headDig;
    headDig.coord_frame = FIFFV_COORD_HEAD;
    for (const DigPoint& fid : mriDig.points) {
        DigPoint p = fid;
        Map<Vector3f>(p.r) = toHead(Map<const Vector3f>(fid.r));
        headDig.points.push_back(p);
    }
    for (int k = 0; k < coreg.head().np; k += 20) {
        if (mriRr(k, 2) < 0.0f)
            continue;
        DigPoint p;
        p.kind = FIFFV_POINT_EXTRA;
        p.ident = k;
        Map<Vector3f>(p.r) = toHead(Vector3f(mriRr.row(k).transpose()));
        headDig.points.push_back(p);
    }
    for (int i = 0; i < outliers; ++i) {
        const Vector3f r = mriRr.row(350 * (i + 1)).transpose();
        DigPoint p;
        p.kind = FIFFV_POINT_EXTRA;
        p.ident = -1;
        Map<Vector3f>(p.r) = toHead(Vector3f(r + 0.03f * r.normalized()));
        headDig.points.push_back(p);
    }
    headDig.active.assign(headDig.points.size(), true);
    headDig.discard.assign(headDig.points.size(), false);
    headDig.head_mri_t = mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_MRI);

    Vector3f scales;
    MNE_COMPARE(coreg.align_fiducials(headDig, mriDig, niter, scaleHead, outliers > 0 ? 0.01f : 0.0f, scales), 0);
    for (std::size_t k = 0; k < headDig.points.size(); ++k)
        MNE_COMPARE(static_cast<bool>(headDig.discard[k]), headDig.points[k].ident == -1);
    MNE_VERIFY(headDig.head_mri_t_adj);
    MNE_COMPARE(headDig.nfids(), 3);
    if (scaleHead)
        MNE_VERIFY2(std::abs(scales[0] - headScale) < 0.03, std::format("{}", scales[0]));

    if (tiltDeg > 0.0) {
        const double before = 1e3 * tiltDeg * std::numbers::pi / 180.0 * 0.1;
        const double surfRmsMm = 1e3 * coreg.rms_digitizer_distance(headDig);
        MNE_VERIFY2(surfRmsMm < tolMm, std::format("surface rms {} mm (tilt displaces ~{} mm)", surfRmsMm, before));
        return;
    }
    // Scalp points must land back on their MRI vertices (align_fiducials scales the surface in place).
    double sum2 = 0.0;
    const int nScalp = static_cast<int>(headDig.points.size()) - 3 - outliers;
    for (int k = 3; k < 3 + nScalp; ++k) {
        Vector3f r = Map<const Vector3f>(headDig.points[k].r);
        mne::Transform::apply_trans(r.data(), *headDig.head_mri_t_adj, FIFFV_MOVE);
        sum2 += (r - coreg.head().rr.row(headDig.points[k].ident).transpose()).squaredNorm();
    }
    const double rmsMm = 1e3 * std::sqrt(sum2 / nScalp);
    MNE_VERIFY2(rmsMm < tolMm, std::format("rms {} mm", rmsMm));
}

//=============================================================================================================

void TestFwdCoregistration::digitizerDistances()
{
    const BEMSurfaceSet bem = BEMSurfaceSet::read(m_sBemPath, false).value();
    Coregistration coreg(bem[0]);
    MNE_VERIFY(coreg.head().np > 0);

    DigitizerData headDig;
    headDig.coord_frame = FIFFV_COORD_HEAD;

    float cardinals[3][3] = {{-0.07f, 0, 0}, {0, 0.08f, 0}, {0.07f, 0, 0}};
    int cardIdents[3] = {FIFFV_POINT_LPA, FIFFV_POINT_NASION, FIFFV_POINT_RPA};
    for (int i = 0; i < 3; i++) {
        DigPoint pt;
        pt.kind = FIFFV_POINT_CARDINAL;
        pt.ident = cardIdents[i];
        pt.r[0] = cardinals[i][0];
        pt.r[1] = cardinals[i][1];
        pt.r[2] = cardinals[i][2];
        headDig.points.push_back(pt);
        headDig.active.push_back(true);
        headDig.discard.push_back(false);
    }
    for (int i = 0; i < 10; i++) {
        DigPoint pt;
        pt.kind = FIFFV_POINT_EXTRA;
        pt.ident = i;
        float theta = (float)i / 10 * 2.0f * (float)std::numbers::pi;
        pt.r[0] = 0.08f * cosf(theta);
        pt.r[1] = 0.08f * sinf(theta);
        pt.r[2] = 0.06f;
        headDig.points.push_back(pt);
        headDig.active.push_back(true);
        headDig.discard.push_back(false);
    }
    headDig.head_mri_t = mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
    const auto npoint = static_cast<Index>(headDig.points.size());
    headDig.dist.assign(static_cast<std::size_t>(npoint), 0.0f);
    headDig.closest.assign(static_cast<std::size_t>(npoint), -1);
    headDig.closest_point.assign(static_cast<std::size_t>(npoint), {});
    headDig.dist_valid = false;

    coreg.calculate_digitizer_distances(headDig, 1, 0);
    MNE_VERIFY(headDig.dist_valid);
    coreg.discard_outlier_digitizer_points(headDig, 0.1f);
    float rms = coreg.rms_digitizer_distance(headDig);
    MNE_VERIFY(rms >= 0.0f);
}

//=============================================================================================================

void TestFwdCoregistration::cleanupTestCase()
{
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestFwdCoregistration, MNE_TEST(headSurfaceGeometry), MNE_TEST(scale), MNE_TEST_DATA(alignFiducials), MNE_TEST(digitizerDistances))
