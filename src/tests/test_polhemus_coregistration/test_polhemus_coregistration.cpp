//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_polhemus_coregistration.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     July, 2026
 * @brief    Tests for PolhemusCoregistration and PolhemusDigitizer.
 *
 * The registration is a Kabsch / Procrustes fit of three fiducials, which has
 * a property that makes it checkable without any hardware: if the model points
 * are produced from the pen points by a known rigid transform, the fit has to
 * recover exactly that transform. Every expectation here is derived that way
 * rather than from what the code currently returns, so the test can fail.
 * The expectations are built from axis-angle rotations and translations in
 * float, as Qt's QQuaternion::fromAxisAndAngle() built them before, not with
 * the library's own arithmetic.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/acq/devices/polhemus/polhemus_coregistration.h>
#include <mne/acq/devices/polhemus/digitized_point_set.h>
#include <mne/acq/eigen_adapters.h>
#include <mne/base/json.h>
#include <mne/acq/devices/polhemus/polhemus_digitizer.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/Geometry>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>
#include <vector>
#include <string>
#include <cmath>
#include <utility>
#include <array>
#include <chrono>
#include <numbers>
#include <thread>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================

namespace
{

using Vec3 = Eigen::Vector3f;
using Quat = Eigen::Quaternionf;
using Mat4 = Eigen::Matrix4f;

Vec3 eigen(const std::array<float, 3>& v)
{
    return mne::to_eigen(v);
}

Quat eigen(const std::array<float, 4>& q)
{
    return mne::to_eigen_quaternion(q);
}

// The transforms are column-major.
Mat4 eigen(const std::array<float, 16>& m)
{
    return mne::to_eigen(m);
}

/** @p degrees in radians, as qDegreesToRadians(float). */
float radians(float degrees)
{
    return degrees * static_cast<float>(std::numbers::pi / 180.0);
}

/** The rotation by @p angleDeg degrees about @p axis, computed in float as QQuaternion::fromAxisAndAngle(). */
Quat from_axis_and_angle(const Vec3& axis, float angleDeg)
{
    const float a = radians(angleDeg / 2.0f);
    const float s = std::sin(a);
    const float c = std::cos(a);
    const Vec3 ax = axis.normalized();
    return Quat(c, ax.x() * s, ax.y() * s, ax.z() * s).normalized();
}

/** @p v rotated by @p q, as QQuaternion::rotatedVector(). */
Vec3 rotated(const Quat& q, const Vec3& v)
{
    return q * v;
}

/** The point @p p transformed by @p m, as QMatrix4x4::map(). */
Vec3 map_point(const Mat4& m, const Vec3& p)
{
    return (m * p.homogeneous()).hnormalized();
}

/** The direction @p v transformed by @p m (without the translation), as QMatrix4x4::mapVector(). */
Vec3 map_vector(const Mat4& m, const Vec3& v)
{
    return m.topLeftCorner<3, 3>() * v;
}

/** Whether @p m is exactly the identity, as QMatrix4x4::isIdentity(). */
bool is_identity(const Mat4& m)
{
    return m == Mat4::Identity();
}

constexpr std::array<float, 4> kIdentity{1.0f, 0.0f, 0.0f, 0.0f};

bool optical_ray_in_world(const PolhemusCoregistration& coreg, Vec3& origin, Vec3& direction)
{
    std::array<float, 3> o{};
    std::array<float, 3> d{};
    const bool ok = coreg.optical_ray_in_world(o, d);
    origin = eigen(o);
    direction = eigen(d);
    return ok;
}

bool optical_up_in_world(const PolhemusCoregistration& coreg, Vec3& up)
{
    std::array<float, 3> u{};
    const bool ok = coreg.optical_up_in_world(u);
    up = eigen(u);
    return ok;
}

/** Counts the events a coregistration reports through its listener. */
struct Events
{
    explicit Events(PolhemusCoregistration& coreg)
    {
        PolhemusCoregistration::Listener listener;
        listener.device_pose_changed = [this](const std::array<float, 16>&) {
            ++device_poses;
        };
        listener.pen_pose_changed = [this](const std::array<float, 3>&, const std::array<float, 4>&) {
            ++pen_poses;
        };
        listener.probe_pose_changed = [this](const std::array<float, 3>&, const std::array<float, 4>&) {
            ++probe_poses;
        };
        listener.pen_button_pressed = [this](const std::array<float, 3>& position, const std::array<float, 4>&) {
            button_presses.push_back(position);
        };
        listener.registration_changed = [this] {
            ++registrations;
        };
        listener.pivot_state_changed = [this](PolhemusCoregistration::PivotState) {
            ++pivot_states;
        };
        listener.pivot_calibration_done = [this](const std::array<float, 3>&, float) {
            ++pivot_done;
        };
        listener.pivot_sample_collected = [this](int, float span) {
            pivot_spans.push_back(span);
        };
        listener.optical_calibration_changed = [this] {
            ++optical_changes;
        };
        coreg.set_listener(std::move(listener));
    }
    Events(const Events&) = delete;
    Events& operator=(const Events&) = delete;

    int device_poses = 0;
    int pen_poses = 0;
    int probe_poses = 0;
    std::vector<std::array<float, 3>> button_presses;
    int registrations = 0;
    int pivot_states = 0;
    int pivot_done = 0;
    std::vector<float> pivot_spans;
    int optical_changes = 0;
};

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestPolhemusCoregistration
 *
 * @brief The TestPolhemusCoregistration class provides tests for PolhemusCoregistration.
 */
class TestPolhemusCoregistration
{
public:
    TestPolhemusCoregistration() = default;

private:
    //=========================================================================================================
    /**
     * Loads a coregistration with the given pen and model fiducials.
     *
     * Fiducials normally arrive from the tracker, so they are injected through
     * the session-restore path, which is the only hardware free way in and is
     * itself worth covering.
     */
    static void seedFiducials(PolhemusCoregistration& coreg,
                              const Vec3& penLpa,
                              const Vec3& penNas,
                              const Vec3& penRpa,
                              const Vec3& modelLpa,
                              const Vec3& modelNas,
                              const Vec3& modelRpa);

    //=========================================================================================================
    /**
     * Stores a fiducial the way session_state() does, so restore_session_state() reads it back.
     */
    static void writeFid(JSONObject& state, const char* group, const char* name, const Vec3& v);

public:
    void defaultsAndConfiguration();
    void liveDataOperationsRequireSamples();
    void pivotAndRegistrationReset();

    void registration_recoversKnownTransform_data();
    void registration_recoversKnownTransform();

    void registration_rejectsDegenerateFiducials_data();
    void registration_rejectsDegenerateFiducials();

    void registration_requiresAllFiducials();

    void sessionState_roundTrip();
    void sessionState_keepsTheStations();
    void sessionState_namesTheFiducials();

    void liveTracking_stationsMirrorTipAndGimbalGuard();
    void liveCapture_fiducialsHeadShapeVertexAndButton();
    void headFrameFallback_buildsFrameFromCapturedFiducials();
    void pivotCalibration_recoversTipOffset();
    void pivotCalibration_rejectsTooFewOrSingleAxisSamples();
    void opticalCalibration_recoversAxis_data();
    void opticalCalibration_recoversAxis();
    void opticalSession_roundTripAndRestoreReplacesFiducials();
    void digitizer_feedsTheSimulatedStylusAndTracker();
    void digitizer_reportsAMissingPort();

private:
    static void feed(PolhemusCoregistration& coreg, int station, const Vec3& pos, const Quat& ori);
    static void calibrateOptics(PolhemusCoregistration& coreg, const Vec3& center, const Vec3& axis);
};

//=============================================================================================================
// DEFINE METHODS
//=============================================================================================================

void TestPolhemusCoregistration::defaultsAndConfiguration()
{
    PolhemusCoregistration coreg;

    MNE_COMPARE(coreg.tracker_station(), 2);
    MNE_COMPARE(coreg.pen_station(), 1);
    MNE_COMPARE(coreg.probe_station(), 3);
    MNE_VERIFY(is_identity(eigen(coreg.device_to_world())));
    MNE_VERIFY(is_identity(eigen(coreg.head_to_world())));
    MNE_VERIFY(is_identity(eigen(coreg.head_to_device())));
    MNE_VERIFY(is_identity(eigen(coreg.world_to_model())));
    MNE_VERIFY(!coreg.registration_valid());
    MNE_VERIFY(!coreg.have_live_pen_position());
    MNE_VERIFY(!coreg.have_live_probe_position());

    coreg.set_tracker_station(5);
    coreg.set_pen_station(6);
    coreg.set_probe_station(7);
    MNE_COMPARE(coreg.tracker_station(), 5);
    MNE_COMPARE(coreg.pen_station(), 6);
    MNE_COMPARE(coreg.probe_station(), 7);

    const Vec3 tipOffset(0.001f, -0.002f, 0.003f);
    coreg.set_pen_tip_offset(to_array(tipOffset));
    coreg.set_tip_offset_enabled(true);
    MNE_COMPARE(eigen(coreg.pen_tip_offset()), tipOffset);
    MNE_VERIFY(coreg.tip_offset_enabled());

    coreg.set_axis_mirror(true, true);
    MNE_VERIFY(coreg.mirror_x());
    MNE_VERIFY(coreg.mirror_y());

    const Vec3 trackerOffset(0.01f, 0.02f, -0.03f);
    const Quat trackerRotation = from_axis_and_angle(Vec3(0, 0, 1), 25.0f);
    coreg.set_tracker_to_device_offset(to_array(trackerOffset), to_array(trackerRotation));
    MNE_COMPARE(eigen(coreg.tracker_to_device_translation()), trackerOffset);
    MNE_COMPARE(eigen(coreg.tracker_to_device_rotation()).coeffs(), trackerRotation.coeffs());

    coreg.set_known_tracker_to_objective_distance(0.15f);
    MNE_COMPARE(coreg.known_tracker_to_objective_distance(), 0.15f);
}

//=============================================================================================================

void TestPolhemusCoregistration::liveDataOperationsRequireSamples()
{
    PolhemusCoregistration coreg;

    MNE_VERIFY(!coreg.capture_current_pen_position_as_fiducial(FiducialId::LPA));
    MNE_VERIFY(!coreg.capture_current_pen_position_as_head_shape());
    MNE_VERIFY(!coreg.capture_current_pen_position_as_vertex());
    MNE_VERIFY(!coreg.capture_optical_calib_sample());
    MNE_VERIFY(!coreg.capture_objective_center());
    MNE_VERIFY(!coreg.solve_optical_calibration());

    Vec3 origin = Vec3::Zero();
    Vec3 direction = Vec3::Zero();
    Vec3 up = Vec3::Zero();
    float correctionDeg = -1.0f;
    MNE_VERIFY(!optical_ray_in_world(coreg, origin, direction));
    MNE_VERIFY(!optical_up_in_world(coreg, up));
    MNE_VERIFY(!coreg.apply_optical_axis_fine_adjust(to_array(Vec3(0.0f, 0.0f, 1.0f)), correctionDeg));

    coreg.clear_optical_calib_samples();
    coreg.clear_objective_center();
    coreg.clear_optical_fine_adjust();
    MNE_COMPARE(coreg.optical_calib_sample_count(), 0);
    MNE_VERIFY(!coreg.optical_calibration_valid());
    MNE_VERIFY(!coreg.has_objective_center());
    MNE_VERIFY(!coreg.optical_fine_adjust_applied());
}

//=============================================================================================================

void TestPolhemusCoregistration::pivotAndRegistrationReset()
{
    PolhemusCoregistration coreg;
    Events events(coreg);

    MNE_COMPARE(coreg.pivot_state(), PolhemusCoregistration::PivotState::Idle);
    coreg.start_pivot_calibration();
    MNE_COMPARE(coreg.pivot_state(), PolhemusCoregistration::PivotState::WaitingForStart);
    MNE_COMPARE(coreg.pivot_sample_count(), 0);
    MNE_COMPARE(events.pivot_states, 1);

    coreg.cancel_pivot_calibration();
    MNE_COMPARE(coreg.pivot_state(), PolhemusCoregistration::PivotState::Idle);
    MNE_COMPARE(coreg.pivot_sample_count(), 0);
    MNE_COMPARE(events.pivot_states, 2);

    coreg.set_model_vertex(to_array(Vec3(0.0f, 0.1f, 0.1f)));
    MNE_VERIFY(coreg.has_model_vertex());
    coreg.reset_registration();
    MNE_VERIFY(!coreg.registration_valid());
    MNE_VERIFY(is_identity(eigen(coreg.head_to_world())));
    MNE_VERIFY(is_identity(eigen(coreg.head_to_device())));
    MNE_VERIFY(is_identity(eigen(coreg.world_to_model())));
    MNE_VERIFY(!coreg.has_pen_vertex());
    MNE_VERIFY(!coreg.has_all_pen_fiducials());
    MNE_COMPARE(events.registrations, 1);
}

//=============================================================================================================

void TestPolhemusCoregistration::writeFid(JSONObject& state, const char* group, const char* name, const Vec3& v)
{
    if (!state[group].is_object())
        state[group] = JSONObject();
    JSONObject fids = state[group].to_object();
    JSONObject xyz;
    xyz["x"] = static_cast<double>(v.x());
    xyz["y"] = static_cast<double>(v.y());
    xyz["z"] = static_cast<double>(v.z());
    fids[name] = xyz;
    state[group] = fids;
}

//=============================================================================================================

void TestPolhemusCoregistration::seedFiducials(PolhemusCoregistration& coreg,
                                               const Vec3& penLpa,
                                               const Vec3& penNas,
                                               const Vec3& penRpa,
                                               const Vec3& modelLpa,
                                               const Vec3& modelNas,
                                               const Vec3& modelRpa)
{
    JSONObject state;
    writeFid(state, "penFid", "LPA", penLpa);
    writeFid(state, "penFid", "NAS", penNas);
    writeFid(state, "penFid", "RPA", penRpa);
    writeFid(state, "modelFid", "LPA", modelLpa);
    writeFid(state, "modelFid", "NAS", modelNas);
    writeFid(state, "modelFid", "RPA", modelRpa);

    // restore_session_state reports whether a valid registration came back, not
    // whether the state was read, so a state that only carries fiducials
    // returns false while still loading them. That is the contract,
    // hence no QVERIFY on the return here.
    coreg.restore_session_state(state);
    MNE_VERIFY2(coreg.has_all_pen_fiducials(),
                "fiducials did not load, the rest of the test would be meaningless");
}

//=============================================================================================================

void TestPolhemusCoregistration::registration_recoversKnownTransform_data()
{
    mne::test::add_column<Vec3>("axis");
    mne::test::add_column<float>("angleDeg");
    mne::test::add_column<Vec3>("translation");

    // A rigid transform applied to the pen fiducials to make the model ones.
    // Whatever the fit produces has to map pen onto model again, so each row
    // is an independent check of the Kabsch implementation.
    mne::test::new_row("identity") << Vec3(0, 0, 1) << 0.0f << Vec3(0.0f, 0.0f, 0.0f);
    mne::test::new_row("yaw 30") << Vec3(0, 0, 1) << 30.0f << Vec3(0.0f, 0.0f, 0.0f);
    mne::test::new_row("pitch 45") << Vec3(1, 0, 0) << 45.0f << Vec3(0.0f, 0.0f, 0.0f);
    mne::test::new_row("roll 90") << Vec3(0, 1, 0) << 90.0f << Vec3(0.0f, 0.0f, 0.0f);
    mne::test::new_row("translation") << Vec3(0, 0, 1) << 0.0f << Vec3(0.05f, -0.03f, 0.10f);
    mne::test::new_row("yaw + shift") << Vec3(0, 0, 1) << 60.0f << Vec3(0.02f, 0.04f, -0.01f);
    mne::test::new_row("oblique axis") << Vec3(1, 1, 1) << 120.0f << Vec3(-0.07f, 0.01f, 0.03f);
    mne::test::new_row("near 180") << Vec3(0, 1, 0) << 179.0f << Vec3(0.0f, 0.0f, 0.0f);
}

//=============================================================================================================

void TestPolhemusCoregistration::registration_recoversKnownTransform()
{
    MNE_FETCH(Vec3, axis);
    MNE_FETCH(float, angleDeg);
    MNE_FETCH(Vec3, translation);

    // Head scale fiducials in metres, well spread so the degeneracy guard
    // does not trip.
    const Vec3 penLpa(-0.075f, 0.000f, 0.000f);
    const Vec3 penNas(0.000f, 0.095f, 0.000f);
    const Vec3 penRpa(0.075f, 0.000f, 0.000f);

    Mat4 expected = Mat4::Identity();
    expected.topRightCorner<3, 1>() = translation;
    expected.topLeftCorner<3, 3>() = from_axis_and_angle(axis.normalized(), angleDeg).toRotationMatrix();

    const Vec3 modelLpa = map_point(expected, penLpa);
    const Vec3 modelNas = map_point(expected, penNas);
    const Vec3 modelRpa = map_point(expected, penRpa);

    PolhemusCoregistration coreg;
    seedFiducials(coreg, penLpa, penNas, penRpa, modelLpa, modelNas, modelRpa);

    MNE_VERIFY(coreg.compute_registration());
    MNE_VERIFY(coreg.registration_valid());

    // The paired SVD path writes its result into world_to_model: that is the
    // pen-to-model fit. head_to_device is a different quantity, derived from
    // the tracker's device-to-world transform, and stays identity here since
    // no tracker is attached.
    //
    // The fit is only meaningful through what it does to points, so check the
    // mapping rather than the matrix entries, which lets an equally valid but
    // differently expressed transform pass.
    const Mat4 actual = eigen(coreg.world_to_model());

    struct
    {
        const char* name;
        Vec3 from;
        Vec3 to;
    } cases[] = {
        {"LPA", penLpa, modelLpa},
        {"NAS", penNas, modelNas},
        {"RPA", penRpa, modelRpa}};

    for (const auto& c : cases) {
        const Vec3 mapped = map_point(actual, c.from);
        const float err = (mapped - c.to).norm();
        MNE_VERIFY2(err < 1.0e-4f,
                    std::format("{} maps to ({}, {}, {}), expected ({}, {}, {}), error {} m", c.name, mapped.x(), mapped.y(), mapped.z(), c.to.x(), c.to.y(), c.to.z(), err));
    }

    // A rigid transform preserves distances. This catches a fit that happens
    // to land the three fiducials while scaling or shearing everything else,
    // which the three point checks above cannot see on their own.
    const Vec3 probe(0.01f, 0.02f, 0.03f);
    const Vec3 probe2(-0.04f, 0.01f, 0.05f);
    const float distBefore = (probe - probe2).norm();
    const float distAfter = (map_point(actual, probe) - map_point(actual, probe2)).norm();
    MNE_VERIFY2(std::fabs(distBefore - distAfter) < 1.0e-5f,
                std::format("transform is not rigid: {} m became {} m", distBefore, distAfter));
}

//=============================================================================================================

void TestPolhemusCoregistration::registration_rejectsDegenerateFiducials_data()
{
    mne::test::add_column<Vec3>("lpa");
    mne::test::add_column<Vec3>("nas");
    mne::test::add_column<Vec3>("rpa");
    mne::test::add_column<bool>("expectSuccess");

    // The guard rejects fiducials closer than 20 mm to each other, because a
    // fit from points that close is dominated by digitizer noise.
    mne::test::new_row("well spread")
        << Vec3(-0.075f, 0.0f, 0.0f) << Vec3(0.0f, 0.095f, 0.0f) << Vec3(0.075f, 0.0f, 0.0f)
        << true;
    mne::test::new_row("just above 20 mm")
        << Vec3(-0.011f, 0.0f, 0.0f) << Vec3(0.0f, 0.021f, 0.0f) << Vec3(0.011f, 0.0f, 0.0f)
        << true;
    mne::test::new_row("all coincident")
        << Vec3(0.0f, 0.0f, 0.0f) << Vec3(0.0f, 0.0f, 0.0f) << Vec3(0.0f, 0.0f, 0.0f)
        << false;
    mne::test::new_row("two coincident")
        << Vec3(-0.075f, 0.0f, 0.0f) << Vec3(0.075f, 0.0f, 0.0f) << Vec3(0.075f, 0.0f, 0.0f)
        << false;
    mne::test::new_row("5 mm apart")
        << Vec3(-0.005f, 0.0f, 0.0f) << Vec3(0.0f, 0.005f, 0.0f) << Vec3(0.005f, 0.0f, 0.0f)
        << false;
}

//=============================================================================================================

void TestPolhemusCoregistration::registration_rejectsDegenerateFiducials()
{
    MNE_FETCH(Vec3, lpa);
    MNE_FETCH(Vec3, nas);
    MNE_FETCH(Vec3, rpa);
    MNE_FETCH(bool, expectSuccess);

    PolhemusCoregistration coreg;
    // Model side identical to the pen side, so only the spread decides.
    seedFiducials(coreg, lpa, nas, rpa, lpa, nas, rpa);

    MNE_COMPARE(coreg.compute_registration(), expectSuccess);
    MNE_COMPARE(coreg.registration_valid(), expectSuccess);
}

//=============================================================================================================

void TestPolhemusCoregistration::registration_requiresAllFiducials()
{
    PolhemusCoregistration coreg;

    // Nothing captured at all.
    MNE_VERIFY(!coreg.compute_registration());

    // Only two of the three captured, which is not enough to fix a rigid
    // transform and must be refused rather than fitted.
    JSONObject state;
    writeFid(state, "penFid", "LPA", Vec3(-0.075f, 0.0f, 0.0f));
    writeFid(state, "penFid", "NAS", Vec3(0.0f, 0.095f, 0.0f));
    coreg.restore_session_state(state);
    MNE_VERIFY(!coreg.has_all_pen_fiducials());
    MNE_VERIFY(!coreg.compute_registration());
}

//=============================================================================================================

void TestPolhemusCoregistration::sessionState_keepsTheStations()
{
    // Every station comes back, the probe station included
    PolhemusCoregistration first;
    first.set_tracker_station(4);
    first.set_pen_station(5);
    first.set_probe_station(7);
    PolhemusCoregistration second;
    second.restore_session_state(first.session_state());
    MNE_COMPARE(second.tracker_station(), 4);
    MNE_COMPARE(second.pen_station(), 5);
    MNE_COMPARE(second.probe_station(), 7);

    // A state without stations leaves the default assignment, not pen and tracker swapped
    JSONObject partial;
    partial["mirrorX"] = true;
    PolhemusCoregistration third;
    third.restore_session_state(partial);
    MNE_COMPARE(third.tracker_station(), 2);
    MNE_COMPARE(third.pen_station(), 1);
    MNE_COMPARE(third.probe_station(), 3);
}

//=============================================================================================================

void TestPolhemusCoregistration::sessionState_namesTheFiducials()
{
    // A fiducial captured as LPA is stored under LPA, not under the name of the next one
    PolhemusCoregistration coreg;
    const Vec3 lpa(-0.075f, 0.0f, 0.0f), nas(0.0f, 0.095f, 0.0f), rpa(0.075f, 0.0f, 0.0f);
    for (const auto& [id, pos] : {std::pair{FiducialId::LPA, lpa}, std::pair{FiducialId::NAS, nas}, std::pair{FiducialId::RPA, rpa}}) {
        feed(coreg, 1, pos, Quat::Identity());
        MNE_VERIFY(coreg.capture_current_pen_position_as_fiducial(id));
        coreg.set_model_fiducial(id, to_array(pos));
    }
    const JSONObject saved = coreg.session_state();
    for (const auto& [name, pos] : {std::pair{"LPA", lpa}, std::pair{"NAS", nas}, std::pair{"RPA", rpa}}) {
        MNE_COMPARE(static_cast<float>(saved["penFid"][name]["x"].to_double()), pos.x());
        MNE_COMPARE(static_cast<float>(saved["penFid"][name]["y"].to_double()), pos.y());
        MNE_COMPARE(static_cast<float>(saved["modelFid"][name]["x"].to_double()), pos.x());
    }
    MNE_COMPARE(saved["penFid"].to_object().size(), std::size_t(3));
}

//=============================================================================================================

void TestPolhemusCoregistration::sessionState_roundTrip()
{
    const Vec3 penLpa(-0.075f, 0.001f, 0.002f);
    const Vec3 penNas(0.003f, 0.095f, 0.004f);
    const Vec3 penRpa(0.075f, 0.005f, 0.006f);

    PolhemusCoregistration first;
    seedFiducials(first, penLpa, penNas, penRpa, penLpa, penNas, penRpa);
    first.set_tracker_station(3);
    first.set_pen_station(4);
    MNE_VERIFY(first.compute_registration());

    // Through text, the way an application stores it
    const JSONObject saved = JSONDocument::from_json(JSONDocument(first.session_state()).to_json()).object();

    PolhemusCoregistration second;
    // Here the saved state does carry a valid registration, so the return
    // value is expected to be true, unlike in seedFiducials.
    MNE_VERIFY(second.restore_session_state(saved));

    // What was written has to come back. Comparing only a flag would pass even
    // if every coordinate were lost.
    MNE_COMPARE(second.has_all_pen_fiducials(), first.has_all_pen_fiducials());

    MNE_VERIFY(second.compute_registration());

    const Vec3 probe(0.01f, 0.02f, 0.03f);
    const Vec3 mappedFirst = map_point(eigen(first.world_to_model()), probe);
    const Vec3 mappedSecond = map_point(eigen(second.world_to_model()), probe);
    MNE_VERIFY2((mappedFirst - mappedSecond).norm() < 1.0e-5f,
                "registration differs after a save and restore cycle");
}

//=============================================================================================================

void TestPolhemusCoregistration::feed(PolhemusCoregistration& coreg, int station, const Vec3& pos, const Quat& ori)
{
    coreg.on_pose(station, to_array(pos), to_array(ori));
}

//=============================================================================================================

void TestPolhemusCoregistration::liveTracking_stationsMirrorTipAndGimbalGuard()
{
    PolhemusCoregistration coreg;
    Events events(coreg);

    // Tracker (station 2): device_to_world = T(pos) R(ori) T(offset) R(offsetRot)
    const Quat tracker_ori = from_axis_and_angle(Vec3(0, 0, 1), 30.0f);
    const Quat offsetRot = from_axis_and_angle(Vec3(1, 0, 0), 90.0f);
    coreg.set_tracker_to_device_offset(std::array<float, 3>{0.01f, 0.0f, 0.0f}, to_array(offsetRot));
    feed(coreg, 2, Vec3(0.1f, 0.2f, 0.3f), tracker_ori);
    MNE_COMPARE(events.device_poses, 1);
    const Vec3 deviceOrigin = map_point(eigen(coreg.device_to_world()), Vec3::Zero());
    const Vec3 expectedOrigin = Vec3(0.1f, 0.2f, 0.3f) + rotated(tracker_ori, Vec3(0.01f, 0, 0));
    MNE_VERIFY((deviceOrigin - expectedOrigin).norm() < 1e-6f);
    const Vec3 deviceY = map_vector(eigen(coreg.device_to_world()), Vec3(0, 1, 0));
    MNE_VERIFY((deviceY - rotated(tracker_ori * offsetRot, Vec3(0, 1, 0))).norm() < 1e-6f);

    // Pen (station 1): mirrored X/Y, tip offset rotated by the sensor orientation
    const Quat penOri = from_axis_and_angle(Vec3(1, 0, 0), 90.0f);
    coreg.set_axis_mirror(true, true);
    coreg.set_pen_tip_offset(to_array(Vec3(0.0f, 0.0f, -0.1f)));
    coreg.set_tip_offset_enabled(true);
    feed(coreg, 1, Vec3(0.05f, 0.06f, 0.07f), penOri);
    MNE_VERIFY(coreg.have_live_pen_position());
    MNE_VERIFY((eigen(coreg.pen_position()) - Vec3(-0.05f, 0.04f, 0.07f)).norm() < 1e-6f);
    MNE_COMPARE(events.pen_poses, 1);

    // Near gimbal lock (pitch 85 deg about Y) the pose is frozen, but the signal still fires
    feed(coreg, 1, Vec3(0.5f, 0.5f, 0.5f), from_axis_and_angle(Vec3(0, 1, 0), 85.0f));
    MNE_VERIFY((eigen(coreg.pen_position()) - Vec3(-0.05f, 0.04f, 0.07f)).norm() < 1e-6f);
    MNE_COMPARE(events.pen_poses, 2);

    // Probe (station 3) and an unknown station
    feed(coreg, 3, Vec3(0.2f, 0.1f, 0.0f), penOri);
    MNE_VERIFY(coreg.have_live_probe_position());
    MNE_COMPARE(eigen(coreg.probe_position()), Vec3(-0.2f, -0.1f, 0.0f));
    MNE_COMPARE(eigen(coreg.probe_orientation()).coeffs(), penOri.coeffs());
    feed(coreg, 4, Vec3::Zero(), Quat::Identity());
    MNE_COMPARE(events.device_poses + events.pen_poses + events.probe_poses, 4);
}

//=============================================================================================================

void TestPolhemusCoregistration::liveCapture_fiducialsHeadShapeVertexAndButton()
{
    PolhemusCoregistration coreg;
    Events events(coreg);

    const Vec3 lpa(-0.075f, 0.0f, 0.0f), nas(0.0f, 0.095f, 0.0f), rpa(0.075f, 0.0f, 0.0f);
    const std::vector<std::pair<FiducialId, Vec3>> fids = {
        {FiducialId::LPA, lpa + Vec3(0, 0, 0.01f)}, {FiducialId::LPA, lpa}, {FiducialId::NAS, nas}, {FiducialId::RPA, rpa}};
    for (const auto& [id, pos] : fids) {
        feed(coreg, 1, pos, Quat::Identity());
        MNE_VERIFY(coreg.capture_current_pen_position_as_fiducial(id));
    }
    // Re-capturing LPA replaced the first one
    MNE_COMPARE(coreg.acquired_points().count_of(DigitizedPointKind::Fiducial), 3);
    MNE_COMPARE(eigen(coreg.acquired_points().fiducial(FiducialId::LPA)), lpa);
    MNE_VERIFY(coreg.has_all_pen_fiducials());

    for (int i = 0; i < 2; ++i) {
        feed(coreg, 1, Vec3(0.01f * i, 0.02f, 0.09f), Quat::Identity());
        MNE_VERIFY(coreg.capture_current_pen_position_as_head_shape());
    }
    MNE_COMPARE(coreg.acquired_points().count_of(DigitizedPointKind::HeadShape), 2);
    MNE_COMPARE(coreg.acquired_points().points().back().label, std::string("HSP-2"));

    feed(coreg, 1, Vec3(0.0f, 0.02f, 0.1f), Quat::Identity());
    MNE_VERIFY(coreg.capture_current_pen_position_as_vertex());
    MNE_VERIFY(coreg.has_pen_vertex());
    MNE_COMPARE(eigen(coreg.pen_vertex()), Vec3(0.0f, 0.02f, 0.1f));

    // The pen button is forwarded only for the pen station, with the tip-adjusted position
    coreg.on_button(3, to_array(Vec3(1, 1, 1)), kIdentity);
    MNE_COMPARE(events.button_presses.size(), std::size_t(0));
    coreg.on_button(1, to_array(Vec3(0.03f, 0.0f, 0.0f)), kIdentity);
    MNE_COMPARE(events.button_presses.size(), std::size_t(1));
    MNE_COMPARE(eigen(events.button_presses.front()), Vec3(0.03f, 0.0f, 0.0f));
}

//=============================================================================================================

void TestPolhemusCoregistration::headFrameFallback_buildsFrameFromCapturedFiducials()
{
    PolhemusCoregistration coreg;
    // A rotated head: NAS along world +y, LPA along world -x around origin (0.01, 0.02, 0.03)
    const Vec3 o(0.01f, 0.02f, 0.03f);
    const std::vector<std::pair<FiducialId, Vec3>> fids = {
        {FiducialId::LPA, o + Vec3(-0.07f, 0, 0)}, {FiducialId::NAS, o + Vec3(0.01f, 0.1f, 0)}, {FiducialId::RPA, o + Vec3(0.07f, 0, 0)}};
    for (const auto& [id, pos] : fids) {
        feed(coreg, 1, pos, Quat::Identity());
        MNE_VERIFY(coreg.capture_current_pen_position_as_fiducial(id));
    }
    feed(coreg, 2, Vec3(0.2f, 0.0f, 0.0f), Quat::Identity());

    MNE_VERIFY(coreg.compute_registration());
    // Head frame: origin midway between the ears, x towards NAS, y towards LPA (orthogonalised), z = x cross y
    const Mat4 h = eigen(coreg.head_to_world());
    MNE_VERIFY((map_point(h, Vec3::Zero()) - o).norm() < 1e-6f);
    const Vec3 ex = Vec3(0.01f, 0.1f, 0).normalized();
    MNE_VERIFY((map_vector(h, Vec3(1, 0, 0)) - ex).norm() < 1e-5f);
    const Vec3 ey = map_vector(h, Vec3(0, 1, 0));
    MNE_VERIFY(std::fabs(ey.dot(ex)) < 1e-5f);
    MNE_VERIFY(ey.x() < 0.0f);
    MNE_VERIFY((map_vector(h, Vec3(0, 0, 1)) - Vec3(0, 0, 1)).norm() < 1e-5f);
    MNE_VERIFY(is_identity(eigen(coreg.world_to_model())));
    MNE_VERIFY((map_point(eigen(coreg.head_to_device()), Vec3::Zero()) - (o - Vec3(0.2f, 0, 0))).norm() < 1e-6f);

    // NAS on the ear line: no frame can be built
    PolhemusCoregistration flat;
    const std::vector<std::pair<FiducialId, Vec3>> line = {
        {FiducialId::LPA, Vec3(-0.07f, 0, 0)}, {FiducialId::NAS, Vec3(0.03f, 0, 0)}, {FiducialId::RPA, Vec3(0.07f, 0, 0)}};
    for (const auto& [id, pos] : line) {
        feed(flat, 1, pos, Quat::Identity());
        MNE_VERIFY(flat.capture_current_pen_position_as_fiducial(id));
    }
    MNE_VERIFY(!flat.compute_registration());
}

//=============================================================================================================

void TestPolhemusCoregistration::pivotCalibration_recoversTipOffset()
{
    PolhemusCoregistration coreg;
    Events events(coreg);

    // The pen pivots about a fixed tip T; the sensor sits at T - R_i * offset
    const Vec3 tip(0.1f, 0.2f, 0.05f);
    const Vec3 offset(0.01f, -0.02f, -0.12f);
    coreg.start_pivot_calibration();
    coreg.on_button(1, to_array(tip), kIdentity);
    MNE_COMPARE(coreg.pivot_state(), PolhemusCoregistration::PivotState::Collecting);

    for (int i = 0; i < 14; ++i) {
        const float phi = radians(25.0f * i);
        const Quat r = from_axis_and_angle(Vec3(std::cos(phi), std::sin(phi), 0.3f), 30.0f);
        feed(coreg, 1, tip - rotated(r, offset), r);
        // A repeat of the same orientation and a gimbal-locked pose are not collected
        feed(coreg, 1, tip - rotated(r, offset), r);
        feed(coreg, 1, tip, from_axis_and_angle(Vec3(0, 1, 0), 85.0f));
    }
    MNE_COMPARE(coreg.pivot_sample_count(), 14);
    MNE_COMPARE(events.pivot_spans.size(), std::size_t(14));
    MNE_VERIFY(events.pivot_spans.back() > 30.0f);

    coreg.on_button(1, to_array(tip), kIdentity);
    MNE_COMPARE(coreg.pivot_state(), PolhemusCoregistration::PivotState::Done);
    MNE_COMPARE(events.pivot_done, 1);
    MNE_VERIFY2((eigen(coreg.pen_tip_offset()) - offset).norm() < 1e-5f,
                std::format("offset {} {} {}", eigen(coreg.pen_tip_offset()).x(), eigen(coreg.pen_tip_offset()).y(), eigen(coreg.pen_tip_offset()).z()));
    MNE_VERIFY(coreg.pivot_residual_mm() < 0.01f);
}

//=============================================================================================================

void TestPolhemusCoregistration::pivotCalibration_rejectsTooFewOrSingleAxisSamples()
{
    PolhemusCoregistration coreg;
    const Vec3 offset(0.0f, 0.0f, -0.12f);

    // Fewer than 10 samples
    coreg.start_pivot_calibration();
    coreg.on_button(1, to_array(Vec3(0, 0, 0)), kIdentity);
    for (int i = 0; i < 5; ++i) {
        const Quat r = from_axis_and_angle(Vec3(1, 0, 0), 10.0f * i);
        feed(coreg, 1, -rotated(r, offset), r);
    }
    coreg.on_button(1, to_array(Vec3(0, 0, 0)), kIdentity);
    MNE_COMPARE(coreg.pivot_state(), PolhemusCoregistration::PivotState::Idle);

    // Rotations about the pen's own axis leave tip depth and offset length indistinguishable
    coreg.start_pivot_calibration();
    coreg.on_button(1, to_array(Vec3(0, 0, 0)), kIdentity);
    for (int i = 0; i < 12; ++i) {
        const Quat r = from_axis_and_angle(Vec3(0, 0, 1), 10.0f * i);
        feed(coreg, 1, -rotated(r, offset), r);
    }
    MNE_COMPARE(coreg.pivot_sample_count(), 12);
    coreg.on_button(1, to_array(Vec3(0, 0, 0)), kIdentity);
    MNE_COMPARE(coreg.pivot_state(), PolhemusCoregistration::PivotState::Idle);
    MNE_COMPARE(eigen(coreg.pen_tip_offset()), Vec3::Zero());
}

//=============================================================================================================

void TestPolhemusCoregistration::calibrateOptics(PolhemusCoregistration& coreg, const Vec3& center, const Vec3& axis)
{
    // Focus points on the optical axis, seen from five different tracker poses
    for (int k = 0; k < 5; ++k) {
        const Quat tracker_ori = from_axis_and_angle(Vec3(0.2f * k, 1.0f, 0.5f), 15.0f + 7.0f * k);
        const Vec3 tracker_pos(0.3f + 0.01f * k, -0.1f, 0.4f - 0.02f * k);
        feed(coreg, 2, tracker_pos, tracker_ori);
        feed(coreg, 1, tracker_pos + rotated(tracker_ori, center + (0.10f + 0.06f * k) * axis), Quat::Identity());
        MNE_VERIFY(coreg.capture_optical_calib_sample());
    }
    MNE_COMPARE(coreg.optical_calib_sample_count(), 5);
}

//=============================================================================================================

void TestPolhemusCoregistration::opticalCalibration_recoversAxis_data()
{
    mne::test::add_column<int>("mode");
    mne::test::new_row("captured objective center") << 0;
    mne::test::new_row("known distance") << 1;
    mne::test::new_row("unconstrained") << 2;
}

//=============================================================================================================

void TestPolhemusCoregistration::opticalCalibration_recoversAxis()
{
    MNE_FETCH(int, mode);
    PolhemusCoregistration coreg;
    Events events(coreg);

    const Vec3 center(0.05f, 0.18f, -0.03f);
    const Vec3 axis = Vec3(0.1f, 1.0f, -0.3f).normalized();
    coreg.set_known_tracker_to_objective_distance(mode == 1 ? center.norm() : 0.0f);

    calibrateOptics(coreg, center, axis);
    if (mode == 0) {
        const Quat tracker_ori = from_axis_and_angle(Vec3(0, 0, 1), 40.0f);
        feed(coreg, 2, Vec3(0.1f, 0.1f, 0.1f), tracker_ori);
        feed(coreg, 1, Vec3(0.1f, 0.1f, 0.1f) + rotated(tracker_ori, center), Quat::Identity());
        MNE_VERIFY(coreg.capture_objective_center());
        MNE_VERIFY((eigen(coreg.objective_center_local()) - center).norm() < 1e-5f);
    }
    MNE_VERIFY(coreg.solve_optical_calibration());
    MNE_VERIFY(coreg.optical_calibration_valid());
    MNE_COMPARE(events.optical_changes, 1);

    MNE_VERIFY2(eigen(coreg.optical_axis_local()).dot(axis) > 1.0f - 1e-5f,
                std::format("axis {} {} {}", eigen(coreg.optical_axis_local()).x(), eigen(coreg.optical_axis_local()).y(), eigen(coreg.optical_axis_local()).z()));
    MNE_VERIFY(coreg.optical_calib_residual_mm() < 0.05f);
    MNE_VERIFY(std::fabs(coreg.optical_calib_depth_spread_mm() - 240.0f) < 0.1f);
    // The centre lies on the axis; with a captured centre or a known distance it is the true one
    const Vec3 c = eigen(coreg.optical_center_local());
    const Vec3 rel = c - center;
    MNE_VERIFY((rel - rel.dot(axis) * axis).norm() < 1e-5f);
    if (mode != 2) {
        MNE_VERIFY2(rel.norm() < 1e-4f, std::format("centre off by {} m", rel.norm()));
    }

    // World ray and up vector for the current tracker pose
    const Quat tracker_ori = from_axis_and_angle(Vec3(1, 0, 0), 20.0f);
    const Vec3 tracker_pos(0.2f, 0.0f, 0.1f);
    feed(coreg, 2, tracker_pos, tracker_ori);
    Vec3 origin = Vec3::Zero();
    Vec3 direction = Vec3::Zero();
    Vec3 up = Vec3::Zero();
    MNE_VERIFY(optical_ray_in_world(coreg, origin, direction));
    MNE_VERIFY((origin - (tracker_pos + rotated(tracker_ori, c))).norm() < 1e-5f);
    MNE_VERIFY((direction - rotated(tracker_ori, axis)).norm() < 1e-4f);
    MNE_VERIFY(optical_up_in_world(coreg, up));
    MNE_VERIFY(std::fabs(up.dot(direction)) < 1e-5f);
    MNE_VERIFY(up.dot(rotated(tracker_ori, Vec3(0, 0, 1))) > 0.9f);

    // Fine adjustment towards a target 2 degrees off the axis, then undo
    const Vec3 tilted = rotated(from_axis_and_angle(up, 2.0f), direction);
    float correction = 0.0f;
    MNE_VERIFY(coreg.apply_optical_axis_fine_adjust(to_array(Vec3(origin + 0.3f * tilted)), correction));
    MNE_VERIFY(std::fabs(correction - 2.0f) < 0.01f);
    MNE_VERIFY(coreg.optical_fine_adjust_applied());
    MNE_COMPARE(coreg.optical_fine_adjust_deg(), correction);
    MNE_VERIFY(optical_ray_in_world(coreg, origin, direction));
    MNE_VERIFY((direction - tilted).norm() < 1e-4f);
    MNE_VERIFY(!coreg.apply_optical_axis_fine_adjust(to_array(Vec3(origin + 0.3f * rotated(from_axis_and_angle(up, 20.0f), direction))), correction));
    MNE_VERIFY(correction > 10.0f);
    MNE_VERIFY(!coreg.apply_optical_axis_fine_adjust(to_array(origin), correction));
    coreg.clear_optical_fine_adjust();
    MNE_VERIFY(!coreg.optical_fine_adjust_applied());
    MNE_VERIFY((eigen(coreg.optical_axis_local()) - axis).norm() < 1e-4f);

    coreg.clear_optical_calib_samples();
    MNE_VERIFY(!coreg.optical_calibration_valid());
    MNE_VERIFY(!coreg.solve_optical_calibration());
}

//=============================================================================================================

void TestPolhemusCoregistration::opticalSession_roundTripAndRestoreReplacesFiducials()
{
    PolhemusCoregistration first;
    const Vec3 center(0.0f, 0.2f, 0.0f);
    const Vec3 axis = Vec3(0.0f, 1.0f, 0.2f).normalized();
    calibrateOptics(first, center, axis);
    feed(first, 1, Vec3(0.3f, 0.0f, 0.4f) + center, Quat::Identity());
    feed(first, 2, Vec3(0.3f, 0.0f, 0.4f), Quat::Identity());
    MNE_VERIFY(first.capture_objective_center());
    MNE_VERIFY(first.solve_optical_calibration());
    Vec3 origin = Vec3::Zero();
    Vec3 direction = Vec3::Zero();
    MNE_VERIFY(optical_ray_in_world(first, origin, direction));
    float correction = 0.0f;
    MNE_VERIFY(first.apply_optical_axis_fine_adjust(to_array(Vec3(origin + 0.3f * rotated(from_axis_and_angle(Vec3(1, 0, 0), 1.0f), direction))), correction));
    first.set_model_vertex(to_array(Vec3(0.0f, 0.0f, 0.12f)));
    feed(first, 1, Vec3(0.0f, 0.01f, 0.11f), Quat::Identity());
    MNE_VERIFY(first.capture_current_pen_position_as_vertex());
    const std::vector<std::pair<FiducialId, Vec3>> fids = {
        {FiducialId::LPA, Vec3(-0.07f, 0, 0)}, {FiducialId::NAS, Vec3(0, 0.1f, 0)}, {FiducialId::RPA, Vec3(0.07f, 0, 0)}};
    for (const auto& [id, pos] : fids) {
        feed(first, 1, pos, Quat::Identity());
        MNE_VERIFY(first.capture_current_pen_position_as_fiducial(id));
    }
    MNE_VERIFY(first.compute_registration());

    const JSONObject saved = first.session_state();

    // The restoring side already holds different live fiducials; the restored ones must replace them
    PolhemusCoregistration second;
    for (const auto& [id, pos] : fids) {
        feed(second, 1, pos + Vec3(0.0f, 0.0f, 0.05f), Quat::Identity());
        MNE_VERIFY(second.capture_current_pen_position_as_fiducial(id));
    }
    MNE_VERIFY(second.restore_session_state(saved));
    MNE_VERIFY(second.restore_session_state(saved));
    MNE_COMPARE(second.acquired_points().count_of(DigitizedPointKind::Fiducial), 3);
    for (const auto& [id, pos] : fids) {
        MNE_COMPARE(eigen(second.acquired_points().fiducial(id)), pos);
    }

    MNE_COMPARE(second.optical_calibration_valid(), true);
    MNE_COMPARE(second.optical_calib_sample_count(), 5);
    MNE_COMPARE(second.has_objective_center(), true);
    MNE_VERIFY((eigen(second.objective_center_local()) - eigen(first.objective_center_local())).norm() < 1e-6f);
    MNE_VERIFY((eigen(second.optical_axis_local()) - eigen(first.optical_axis_local())).norm() < 1e-6f);
    MNE_VERIFY((eigen(second.optical_center_local()) - eigen(first.optical_center_local())).norm() < 1e-6f);
    MNE_COMPARE(second.optical_fine_adjust_applied(), true);
    MNE_VERIFY(std::fabs(second.optical_fine_adjust_deg() - first.optical_fine_adjust_deg()) < 1e-6f);
    MNE_VERIFY(std::fabs(second.optical_calib_residual_mm() - first.optical_calib_residual_mm()) < 1e-4f);
    MNE_VERIFY(std::fabs(second.optical_calib_depth_spread_mm() - first.optical_calib_depth_spread_mm()) < 1e-3f);
    MNE_COMPARE(second.has_pen_vertex(), true);
    MNE_COMPARE(second.has_model_vertex(), true);
    MNE_COMPARE(eigen(second.pen_vertex()), eigen(first.pen_vertex()));
    MNE_COMPARE(eigen(second.model_vertex()), eigen(first.model_vertex()));
    MNE_COMPARE(eigen(second.head_to_world()), eigen(first.head_to_world()));
    second.clear_optical_fine_adjust();
    MNE_VERIFY((eigen(second.optical_axis_local()) - axis).norm() < 1e-4f);
    MNE_VERIFY(second.solve_optical_calibration());

    MNE_VERIFY(!second.restore_session_state(JSONObject()));
}

//=============================================================================================================

void TestPolhemusCoregistration::digitizer_feedsTheSimulatedStylusAndTracker()
{
    PolhemusDigitizer digitizer;
    PolhemusCoregistration coreg;
    std::vector<bool> connected;
    std::vector<int> stations;
    PolhemusDigitizer::Listener listener;
    listener.point_received = [&coreg, &stations](int station, const std::array<float, 3>& position, const std::array<float, 4>& orientation) {
        coreg.on_pose(station, position, orientation);
        stations.push_back(station);
    };
    listener.connected_changed = [&connected](bool isConnected) {
        connected.push_back(isConnected);
    };
    digitizer.set_listener(std::move(listener));
    Events events(coreg);

    MNE_VERIFY(digitizer.open(std::string()));
    MNE_VERIFY(digitizer.is_connected());
    MNE_VERIFY(digitizer.description().find("simulated") != std::string::npos);
    MNE_VERIFY(digitizer.open(std::string())); // already open
    MNE_COMPARE(connected, std::vector<bool>{true});

    MNE_TRY_VERIFY_WITH_TIMEOUT([&] {
        digitizer.poll();
        return coreg.have_live_pen_position() && events.device_poses > 0;
    }(),
                                5000);
    // The simulated stylus sweeps a head of 10 cm radius
    MNE_VERIFY(std::abs(mne::to_eigen(coreg.pen_position()).head<2>().norm() - 0.10f) < 1e-3f);
    MNE_TRY_VERIFY_WITH_TIMEOUT([&] {
        digitizer.poll();
        return stations.size() >= 20;
    }(),
                                5000);
    for (int station : stations) {
        MNE_VERIFY(station == 1 || station == 2);
    }

    digitizer.close();
    MNE_VERIFY(!digitizer.is_connected());
    MNE_COMPARE(connected, (std::vector<bool>{true, false}));
    MNE_VERIFY(digitizer.description().empty());
    const std::size_t points = stations.size();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    digitizer.poll(); // closed: nothing more
    MNE_COMPARE(stations.size(), points);
}

//=============================================================================================================

void TestPolhemusCoregistration::digitizer_reportsAMissingPort()
{
    PolhemusDigitizer digitizer;
    std::vector<std::string> errors;
    PolhemusDigitizer::Listener listener;
    listener.error_occurred = [&errors](const std::string& message) {
        errors.push_back(message);
    };
    digitizer.set_listener(std::move(listener));
    MNE_VERIFY(!digitizer.open("/no/such/port"));
    MNE_VERIFY(!digitizer.is_connected());
    MNE_COMPARE(errors.size(), std::size_t(1));
    MNE_VERIFY(errors.front().find("/no/such/port") != std::string::npos);
}

//=============================================================================================================

MNE_TEST_MAIN(TestPolhemusCoregistration, MNE_TEST(defaultsAndConfiguration), MNE_TEST(liveDataOperationsRequireSamples), MNE_TEST(pivotAndRegistrationReset), MNE_TEST_DATA(registration_recoversKnownTransform), MNE_TEST_DATA(registration_rejectsDegenerateFiducials), MNE_TEST(registration_requiresAllFiducials), MNE_TEST(sessionState_roundTrip), MNE_TEST(sessionState_keepsTheStations), MNE_TEST(sessionState_namesTheFiducials), MNE_TEST(liveTracking_stationsMirrorTipAndGimbalGuard), MNE_TEST(liveCapture_fiducialsHeadShapeVertexAndButton), MNE_TEST(headFrameFallback_buildsFrameFromCapturedFiducials), MNE_TEST(pivotCalibration_recoversTipOffset), MNE_TEST(pivotCalibration_rejectsTooFewOrSingleAxisSamples), MNE_TEST_DATA(opticalCalibration_recoversAxis), MNE_TEST(opticalSession_roundTripAndRestoreReplacesFiducials), MNE_TEST(digitizer_feedsTheSimulatedStylusAndTracker), MNE_TEST(digitizer_reportsAMissingPort))
