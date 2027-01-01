//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_fwd_head_to_mri_fit.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    HeadToMriFit against MNE-Python's mne.coreg.Coregistration on the subject sample with the digitization of
 *           sample_audvis_raw.fif (data/coreg_oracle.json, generated with MNE-Python by data/make_coreg_oracle.py): the
 *           fiducials estimated through fsaverage, fit_fiducials, fit_icp, omit_head_shape_points and fit_icp again, with
 *           the transform, iterations, distances and where the fiducials land; the nasion picked on the scalp with the
 *           fiducials matched; the Talairach alignment of mne.viz.Brain's views; and the fit on a sphere in closed form.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/json.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/core/constants.h>
#include <mne/core/dig_point.h>
#include <mne/core/dig_point_set.h>
#include <mne/fwd/bem/bem_surface.h>
#include <mne/fwd/surface/head_to_mri_fit.h>
#include <mne/io/fiff/fiff_dig_io.h>
#include <mne/io/fiff/fiff_trans_io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/Geometry>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

int g_failures = 0; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables): counted by CHECK

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (false)

std::filesystem::path sample_dir()
{
    return resource_path("data") / "MNE-sample-data";
}

JSONDocument read_json(const std::filesystem::path& path)
{
    std::ifstream in(path);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return JSONDocument::from_json(text);
}

bool near(double a, double b, double tolerance)
{
    return std::abs(a - b) <= tolerance;
}

Eigen::Vector3d vector_of(const JSONValue& value)
{
    const JSONArray a = value.to_array();
    return {a.at(0).to_double(), a.at(1).to_double(), a.at(2).to_double()};
}

Eigen::Matrix4d matrix_of(const JSONValue& value)
{
    Eigen::Matrix4d m;
    const JSONArray rows = value.to_array();
    for (int r = 0; r < 4; ++r) {
        const JSONArray row = rows.at(static_cast<std::size_t>(r)).to_array();
        for (int c = 0; c < 4; ++c) {
            m(r, c) = row.at(static_cast<std::size_t>(c)).to_double();
        }
    }
    return m;
}

double median_of(Eigen::VectorXd values)
{
    std::sort(values.data(), values.data() + values.size());
    const Eigen::Index n = values.size();
    return n % 2 == 1 ? values(n / 2) : 0.5 * (values(n / 2 - 1) + values(n / 2));
}

DigPoint dig_point(int kind, int ident, const Eigen::Vector3d& r, int frame = FIFFV_COORD_HEAD)
{
    DigPoint point;
    point.kind = kind;
    point.ident = ident;
    point.coord_frame = frame;
    for (int c = 0; c < 3; ++c) {
        point.r[c] = static_cast<float>(r(c));
    }
    return point;
}

/** A unit-sphere-like scalp of 9 cm radius on a dense grid of directions, and a head frame turned and shifted. */
Eigen::MatrixX3d sphere_scalp()
{
    std::vector<Eigen::Vector3d> rr;
    for (int i = 0; i <= 90; ++i) {
        const double theta = std::numbers::pi * i / 90.0;
        for (int j = 0; j < 180; ++j) {
            const double phi = 2.0 * std::numbers::pi * j / 180.0;
            rr.emplace_back(0.09 * std::sin(theta) * std::cos(phi), 0.09 * std::sin(theta) * std::sin(phi), 0.09 * std::cos(theta));
        }
    }
    Eigen::MatrixX3d m(static_cast<Eigen::Index>(rr.size()), 3);
    for (std::size_t i = 0; i < rr.size(); ++i) {
        m.row(static_cast<Eigen::Index>(i)) = rr[i].transpose();
    }
    return m;
}

//=============================================================================================================

void test_closed_form()
{
    // MRI fiducials on the sphere and a known head to MRI transform: the digitization is the MRI points mapped back
    const Eigen::MatrixX3d scalp = sphere_scalp();
    Eigen::Matrix3d mriFid;
    mriFid << -0.09, 0.0, 0.0, 0.0, 0.09, 0.0, 0.09, 0.0, 0.0;
    Eigen::Matrix4d headToMri = Eigen::Matrix4d::Identity();
    headToMri.block<3, 3>(0, 0) = Eigen::AngleAxisd(0.12, Eigen::Vector3d(0.3, -0.5, 0.8).normalized()).toRotationMatrix();
    headToMri.block<3, 1>(0, 3) = Eigen::Vector3d(0.004, -0.011, 0.023);
    const Eigen::Matrix4d mriToHead = headToMri.inverse();
    const auto to_head = [&mriToHead](const Eigen::Vector3d& mri) -> Eigen::Vector3d {
        return mriToHead.block<3, 3>(0, 0) * mri + mriToHead.block<3, 1>(0, 3);
    };
    DigPointSet dig;
    for (int f = 0; f < 3; ++f) {
        dig.push_back(dig_point(FIFFV_POINT_CARDINAL, FIFFV_POINT_LPA + f, to_head(mriFid.row(f).transpose())));
    }
    // Head shape points on the upper half, one of them 2 cm off the scalp
    for (int k = 0; k < 40; ++k) {
        const double theta = 0.2 + 1.2 * (k % 8) / 8.0;
        const double phi = 2.0 * std::numbers::pi * (k / 8) / 5.0 + 0.1 * k;
        const double radius = k == 17 ? 0.11 : 0.09;
        dig.push_back(dig_point(FIFFV_POINT_EXTRA, k + 1, to_head(Eigen::Vector3d(radius * std::sin(theta) * std::cos(phi), radius * std::sin(theta) * std::sin(phi), radius * std::cos(theta)))));
    }
    dig.push_back(dig_point(FIFFV_POINT_EEG, 0, to_head(Eigen::Vector3d(0.0, 0.0, 0.09))));
    dig.push_back(dig_point(FIFFV_POINT_HPI, 1, to_head(Eigen::Vector3d(0.0, 0.0636, 0.0636))));

    Expected<HeadToMriFit> fit = HeadToMriFit::create(scalp, dig, mriFid);
    CHECK(fit.has_value());
    if (!fit) {
        return;
    }
    CHECK(fit->headShapeCount() == 40);
    CHECK((fit->eegHpiCount() == std::array<int, 2>{1, 1}));
    // The fiducials alone recover the transform exactly
    fit->fitFiducials();
    CHECK((fit->headToMri() - headToMri).cwiseAbs().maxCoeff() < 1e-6);
    CHECK(fit->fiducialDistances().maxCoeff() < 1e-6);
    // The transform round-trips through its parameters
    HeadToMriFit copy = *fit;
    copy.reset();
    CHECK(copy.headToMri().isIdentity(1e-15));
    copy.setHeadToMri(headToMri);
    CHECK((copy.headToMri() - headToMri).cwiseAbs().maxCoeff() < 1e-12);
    // The off-scalp point is 2 cm away; omitting at 5 mm leaves it out alone, and the ICP stays on the sphere
    const std::vector<HeadPoint> points = fit->points();
    CHECK(points.size() == 45);
    CHECK(near(points[17].distance, 0.02, 2e-3));
    CHECK(fit->omitHeadShapePoints(0.005) == 1);
    CHECK(fit->points()[17].omitted);
    CHECK(fit->distances().size() == 39 + 3 + 2);
    const int iterations = fit->fitIcp(20, HeadToMriWeights{});
    CHECK(iterations >= 1 && iterations <= 20);
    CHECK(fit->distances().maxCoeff() < 2e-3);
    fit->includeAllHeadShapePoints();
    CHECK(fit->omittedCount() == 0);
    CHECK(fit->omitHeadShapePoints(0.0) == 0);
    // The ICP's progress can stop it
    HeadToMriFit stopped = *fit;
    stopped.reset();
    CHECK(stopped.fitIcp(20, HeadToMriWeights{}, [](int, int) { return false; }) == 1);

    // MRI fiducials round-trip through a file in MRI coordinates
    const TemporaryDirectory dir;
    const std::filesystem::path file = dir.path() / "test-fiducials.fif";
    CHECK(write_mri_fiducials(file, mriFid).has_value());
    const Expected<Eigen::Matrix3d> read = read_mri_fiducials(file);
    CHECK(read.has_value() && (*read - mriFid).cwiseAbs().maxCoeff() < 1e-7);
    // A digitization in the wrong frame or without its cardinal points is refused, as are fiducials in head coordinates
    DigPointSet device;
    device.push_back(dig_point(FIFFV_POINT_CARDINAL, FIFFV_POINT_LPA, Eigen::Vector3d::Zero(), FIFFV_COORD_DEVICE));
    CHECK(!HeadToMriFit::create(scalp, device, mriFid).has_value());
    DigPointSet noNasion;
    noNasion.push_back(dig_point(FIFFV_POINT_CARDINAL, FIFFV_POINT_LPA, Eigen::Vector3d::UnitX()));
    noNasion.push_back(dig_point(FIFFV_POINT_CARDINAL, FIFFV_POINT_RPA, -Eigen::Vector3d::UnitX()));
    CHECK(!HeadToMriFit::create(scalp, noNasion, mriFid).has_value());
    CHECK(!HeadToMriFit::create(Eigen::MatrixX3d(0, 3), dig, mriFid).has_value());
    DigPointSet headFrame;
    for (int f = 0; f < 3; ++f) {
        headFrame.push_back(dig_point(FIFFV_POINT_CARDINAL, FIFFV_POINT_LPA + f, mriFid.row(f).transpose()));
    }
    const std::filesystem::path headFile = dir.path() / "head-fiducials.fif";
    CHECK(write_dig(headFile, headFrame).has_value());
    CHECK(!read_mri_fiducials(headFile).has_value());
}

//=============================================================================================================

/** Compares a stage of the fit with the oracle's. */
void check_stage(const HeadToMriFit& fit, const JSONObject& want, const char* name)
{
    const Eigen::Matrix4d expected = matrix_of(want["head_mri_t"]);
    const Eigen::Matrix4d got = fit.headToMri();
    const double rotation = (got.block<3, 3>(0, 0) - expected.block<3, 3>(0, 0)).cwiseAbs().maxCoeff();
    const double translation = (got.block<3, 1>(0, 3) - expected.block<3, 1>(0, 3)).norm();
    std::printf("%-14s rotation |dR| %.2e, translation %.2e m\n", name, rotation, translation);
    CHECK(rotation < 1e-8);
    CHECK(translation < 1e-8);
    const Eigen::VectorXd d = fit.distances() * 1000.0;
    const JSONObject dist = want["distances_mm"].to_object();
    const JSONArray values = dist["values"].to_array();
    CHECK(d.size() == dist["n"].to_integer());
    double worst = 0.0;
    for (Eigen::Index i = 0; i < std::min<Eigen::Index>(d.size(), static_cast<Eigen::Index>(values.size())); ++i) {
        worst = std::max(worst, std::abs(d(i) - values.at(static_cast<std::size_t>(i)).to_double()));
    }
    std::printf("%-14s distances mean %.4f median %.4f max %.4f mm (MNE-Python %.4f %.4f %.4f), worst point %.2e mm\n", name, d.mean(), median_of(d), d.maxCoeff(),
                dist["mean"].to_double(), dist["median"].to_double(), dist["max"].to_double(), worst);
    CHECK(worst < 1e-5);
    CHECK(near(d.mean(), dist["mean"].to_double(), 1e-6));
    CHECK(near(median_of(d), dist["median"].to_double(), 1e-6));
    CHECK(near(d.maxCoeff(), dist["max"].to_double(), 1e-6));
    const Eigen::Vector3d fid = fit.fiducialDistances() * 1000.0;
    CHECK((fid - vector_of(want["fiducial_distances_mm"])).cwiseAbs().maxCoeff() < 1e-6);
    const JSONObject landing = want["fiducials_in_mri_mm"].to_object();
    const Eigen::Matrix4d toMri = fit.headToMri();
    const char* names[3] = {"lpa", "nasion", "rpa"};
    for (int f = 0; f < 3; ++f) {
        const Eigen::Vector3d inMri = (toMri.block<3, 3>(0, 0) * fit.headFiducials().row(f).transpose() + toMri.block<3, 1>(0, 3)) * 1000.0;
        CHECK((inMri - vector_of(landing[names[f]])).cwiseAbs().maxCoeff() < 1e-6);
    }
}

//=============================================================================================================

void test_sample(const JSONObject& oracle)
{
    const std::filesystem::path sample = sample_dir();
    const std::filesystem::path subjects = sample / "subjects";
    std::error_code error;
    if (!std::filesystem::exists(subjects / "sample" / "surf" / "lh.seghead", error)) {
        std::printf("SKIP: the MNE sample data is not in resources/data\n");
        return;
    }
    // The scalp and the fiducials MNE-Python's Coregistration finds for "auto"
    const std::filesystem::path dense = find_head_surface(subjects, "sample", true);
    CHECK(dense.filename() == "lh.seghead");
    CHECK(find_head_surface(subjects, "sample", false).filename() == "outer_skin.surf");
    CHECK(find_mri_fiducials(subjects, "sample").empty());
    const Expected<BEMSurface> scalp = read_head_surface(dense);
    CHECK(scalp.has_value());
    if (!scalp) {
        return;
    }
    CHECK(scalp->np == oracle["scalp_vertices"].to_integer());
    const Expected<Eigen::Matrix3d> mriFid = estimate_mri_fiducials(subjects, "sample");
    CHECK(mriFid.has_value());
    if (!mriFid) {
        return;
    }
    const JSONObject wantFid = oracle["mri_fiducials_mm"].to_object();
    const char* names[3] = {"lpa", "nasion", "rpa"};
    for (int f = 0; f < 3; ++f) {
        const Eigen::Vector3d got = mriFid->row(f).transpose() * 1000.0;
        std::printf("MRI %-6s %8.3f %8.3f %8.3f mm (MNE-Python %8.3f %8.3f %8.3f)\n", names[f], got.x(), got.y(), got.z(), vector_of(wantFid[names[f]]).x(),
                    vector_of(wantFid[names[f]]).y(), vector_of(wantFid[names[f]]).z());
        CHECK((got - vector_of(wantFid[names[f]])).cwiseAbs().maxCoeff() < 1e-6);
    }

    // The Talairach alignment of mne.viz.Brain's views: mne.read_talxfm and its rigid part, and where the lateral view
    // of the left hemisphere looks from and its up in the MRI - the sample subject's head is pitched by about 23 degrees
    const JSONObject talairach = oracle["talairach"].to_object();
    const Expected<Eigen::Matrix4d> mriToMni = read_mri_to_mni(subjects, "sample");
    CHECK(mriToMni.has_value() && (*mriToMni - matrix_of(talairach["mri_mni_t"])).cwiseAbs().maxCoeff() < 1e-8);
    const Expected<Eigen::Matrix4d> rigid = estimate_talairach_rigid(subjects, "sample");
    CHECK(rigid.has_value());
    if (rigid) {
        const Eigen::Matrix4d wantRigid = matrix_of(talairach["rigid"]);
        std::printf("Talairach rigid rotation off by %.2e, translation by %.2e m (MNE-Python)\n", (rigid->topLeftCorner<3, 3>() - wantRigid.topLeftCorner<3, 3>()).cwiseAbs().maxCoeff(),
                    (rigid->topRightCorner<3, 1>() - wantRigid.topRightCorner<3, 1>()).cwiseAbs().maxCoeff());
        CHECK((rigid->topLeftCorner<3, 3>() - wantRigid.topLeftCorner<3, 3>()).cwiseAbs().maxCoeff() < 1e-6);
        CHECK((rigid->topRightCorner<3, 1>() - wantRigid.topRightCorner<3, 1>()).cwiseAbs().maxCoeff() < 1e-6);
        const Eigen::Matrix3d toMri = rigid->topLeftCorner<3, 3>().transpose();
        CHECK((toMri * Eigen::Vector3d(-1.0, 0.0, 0.0) - vector_of(talairach["lateral_lh_from"])).cwiseAbs().maxCoeff() < 1e-6);
        CHECK((toMri * Eigen::Vector3d::UnitZ() - vector_of(talairach["lateral_lh_up"])).cwiseAbs().maxCoeff() < 1e-6);
    }
    CHECK(!estimate_talairach_rigid(subjects, "nobody").has_value());

    const Expected<DigPointSet> dig = read_dig_fif(sample / "MEG" / "sample" / "sample_audvis_raw.fif");
    CHECK(dig.has_value());
    if (!dig) {
        return;
    }
    const Expected<Eigen::MatrixX3d> vertices = read_scalp_vertices(dense);
    CHECK(vertices.has_value() && vertices->rows() == scalp->np);
    if (!vertices) {
        return;
    }
    Expected<HeadToMriFit> fit = HeadToMriFit::create(*vertices, *dig, *mriFid);
    CHECK(fit.has_value());
    if (!fit) {
        return;
    }
    const JSONObject points = oracle["points"].to_object();
    CHECK(fit->headShapeCount() == points["hsp"].to_integer());
    CHECK(fit->eegHpiCount()[0] == points["eeg"].to_integer());
    CHECK(fit->eegHpiCount()[1] == points["hpi"].to_integer());
    // The estimated MRI fiducials are not on the subject's scalp: how far off, as MNE-Python measures it
    const JSONObject wantOff = oracle["mri_fiducials_off_scalp_mm"].to_object();
    for (int f = 0; f < 3; ++f) {
        const double got = fit->scalpDistances(fit->mriFiducials())(f) * 1000.0;
        std::printf("MRI %-6s %6.3f mm off the scalp (MNE-Python %6.3f mm)\n", names[f], got, wantOff[names[f]].to_double());
        CHECK(std::abs(got - wantOff[names[f]].to_double()) < 1e-6);
    }

    const JSONObject stages = oracle["stages"].to_object();
    check_stage(*fit, stages["start"].to_object(), "start");
    fit->fitFiducials();
    check_stage(*fit, stages["fit_fiducials"].to_object(), "fit_fiducials");
    HeadToMriWeights weights;
    weights.nasion = 2.0;
    int iterations = fit->fitIcp(20, weights);
    std::printf("fit_icp        %d iterations (MNE-Python %lld)\n", iterations, static_cast<long long>(stages["fit_icp"]["iterations"].to_integer()));
    CHECK(iterations == stages["fit_icp"]["iterations"].to_integer());
    check_stage(*fit, stages["fit_icp"].to_object(), "fit_icp");
    const JSONObject omit = oracle["omit"].to_object();
    CHECK(fit->omitHeadShapePoints(omit["distance_mm"].to_double() / 1000.0) == omit["omitted"].to_integer());
    std::vector<std::int64_t> omitted;
    for (const HeadPoint& point : fit->points()) {
        if (point.omitted) {
            omitted.push_back(point.index);
        }
    }
    std::vector<std::int64_t> wantOmitted;
    for (const JSONValue& index : omit["indices"].to_array()) {
        wantOmitted.push_back(index.to_integer());
    }
    CHECK(omitted == wantOmitted);
    check_stage(*fit, stages["omit"].to_object(), "omit");
    iterations = fit->fitIcp(20, weights);
    std::printf("refit_icp      %d iterations (MNE-Python %lld)\n", iterations, static_cast<long long>(stages["refit_icp"]["iterations"].to_integer()));
    CHECK(iterations == stages["refit_icp"]["iterations"].to_integer());
    check_stage(*fit, stages["refit_icp"].to_object(), "refit_icp");

    // The nasion picked on the scalp, the ear points estimated, the fiducials matched to the MRI fiducials
    const JSONObject picked = oracle["picked_nasion"].to_object();
    Eigen::Matrix3d pickedFid = *mriFid;
    pickedFid.row(1) = vector_of(picked["nasion_mm"]).transpose() / 1000.0;
    Expected<HeadToMriFit> matched = HeadToMriFit::create(*vertices, *dig, pickedFid);
    CHECK(matched.has_value());
    if (matched) {
        matched->setFiducialMatch(HeadToMriFit::FiducialMatch::Matched);
        HeadToMriWeights strong;
        strong.nasion = 10.0;
        matched->fitFiducials();
        CHECK(matched->fitIcp(20, strong) == picked["first_iterations"].to_integer());
        CHECK(matched->omitHeadShapePoints(0.005) == picked["omitted"].to_integer());
        const JSONObject final = picked["final"].to_object();
        CHECK(matched->fitIcp(20, strong) == final["iterations"].to_integer());
        check_stage(*matched, final, "picked nasion");
    }

    // The shipped transform: as far from the fit as MNE-Python's is
    const JSONObject shipped = oracle["shipped"].to_object();
    const Expected<Transform> trans = read_trans(sample / "MEG" / "sample" / "sample_audvis_raw-trans.fif");
    CHECK(trans.has_value());
    if (!trans) {
        return;
    }
    Eigen::Matrix4d headToMri = Eigen::Map<const Eigen::Matrix4f>(trans->trans.data()).cast<double>();
    if (trans->from == FIFFV_COORD_MRI) {
        headToMri = headToMri.inverse().eval();
    }
    CHECK((headToMri - matrix_of(shipped["head_mri_t"])).cwiseAbs().maxCoeff() < 1e-6);
    const Eigen::Matrix4d fitted = fit->headToMri();
    const double angle = Eigen::AngleAxisd(Eigen::Matrix3d(fitted.block<3, 3>(0, 0).transpose() * headToMri.block<3, 3>(0, 0))).angle() * 180.0 / std::numbers::pi;
    const double translation = (fitted.block<3, 1>(0, 3) - headToMri.block<3, 1>(0, 3)).norm() * 1000.0;
    std::printf("shipped trans  %.3f deg, %.3f mm from the fit (MNE-Python %.3f deg, %.3f mm)\n", angle, translation, shipped["angle_deg"].to_double(),
                shipped["translation_mm"].to_double());
    CHECK(near(angle, shipped["angle_deg"].to_double(), 1e-6));
    CHECK(near(translation, shipped["translation_mm"].to_double(), 1e-6));
    HeadToMriFit manual = *fit;
    manual.setHeadToMri(headToMri);
    const Eigen::VectorXd d = manual.distances() * 1000.0;
    const JSONObject want = shipped["distances_mm"].to_object();
    std::printf("shipped trans  distances mean %.4f median %.4f max %.4f mm (MNE-Python %.4f %.4f %.4f)\n", d.mean(), median_of(d), d.maxCoeff(), want["mean"].to_double(),
                want["median"].to_double(), want["max"].to_double());
    // The fit holds the stored single-precision rotation as the nearest proper rotation: 1e-4 mm
    CHECK(near(d.mean(), want["mean"].to_double(), 1e-4));
    CHECK(near(median_of(d), want["median"].to_double(), 1e-4));
    CHECK(near(d.maxCoeff(), want["max"].to_double(), 1e-4));
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main()
{
    test_closed_form();
    const JSONDocument oracle = read_json(std::filesystem::path(DATA_DIR) / "coreg_oracle.json");
    CHECK(oracle.is_object());
    if (oracle.is_object()) {
        test_sample(oracle.object());
    }
    if (g_failures > 0) {
        std::fprintf(stderr, "%d coregistration check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("All coregistration tests passed\n");
    return 0;
}
