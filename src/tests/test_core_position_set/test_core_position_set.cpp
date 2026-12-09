//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_core_position_set.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests that positions of one coordinate frame are not combined with those of another without a transform.
 *
 * The run-time frame test of T19.2: a PositionSet in head coordinates cannot be appended to one in MRI coordinates,
 * a Transform refuses positions of another frame than its source frame, and both errors are
 * ErrorCode::InvalidArgument tagged [placement/frame-mismatch] naming both frames, leaving the set unchanged. Moved
 * with the head to MRI transform the same positions combine, at the coordinates Transform::apply_trans() gives.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/error.h>
#include <mne/core/position_set.h>
#include <mne/core/constants.h>
#include <mne/core/transform.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/Geometry>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdio>
#include <string>
#include <string_view>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{

int g_failures = 0;

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (false)

/** Whether @p result failed as a frame mismatch whose message names both frames. */
template<class T>
bool is_frame_mismatch(const Expected<T>& result, std::string_view frame, std::string_view expected)
{
    if (result) {
        return false;
    }
    const std::string message = result.error().what();
    return result.error().code == ErrorCode::InvalidArgument && message.starts_with("[placement/frame-mismatch]") && message.find(frame) != std::string::npos &&
        message.find(expected) != std::string::npos;
}

/** A head to MRI transform: a rotation about z and a shift of a few centimetres, as a coregistration gives. */
Transform head_to_mri()
{
    const Eigen::Matrix3f rotation = Eigen::AngleAxisf(0.1f, Eigen::Vector3f::UnitZ()).toRotationMatrix();
    return Transform(FIFFV_COORD_HEAD, FIFFV_COORD_MRI, rotation, Eigen::Vector3f(0.002f, -0.015f, 0.03f));
}

//=============================================================================================================

void test_combine()
{
    Eigen::MatrixX3f electrodes(2, 3);
    electrodes << 0.07f, 0.0f, 0.04f, -0.07f, 0.0f, 0.04f;
    const PositionSet inHead(electrodes, FIFFV_COORD_HEAD);
    Eigen::MatrixX3f vertices(3, 3);
    vertices << 0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, -0.01f, -0.02f, 0.05f;
    PositionSet inMri(vertices, FIFFV_COORD_MRI);

    // A head-frame set is not combined with an MRI-frame one, and the set stays as it was
    CHECK(is_frame_mismatch(inMri.append(inHead), "head", "MRI"));
    CHECK(inMri.size() == 3 && inMri.frame() == FIFFV_COORD_MRI && inMri.rr() == vertices);
    CHECK(is_frame_mismatch(inMri.append(inHead.at(0)), "head", "MRI"));
    CHECK(inMri.size() == 3);
    CHECK(is_frame_mismatch(inHead.expect_frame(FIFFV_COORD_MRI, "EEG electrodes on the white surface"), "head", "MRI"));
    CHECK(is_frame_mismatch(Position(Eigen::Vector3f::Zero(), FIFFV_COORD_DEVICE).expect_frame(FIFFV_COORD_HEAD, "a coil"), "device", "head"));
    CHECK(inHead.expect_frame(FIFFV_COORD_HEAD, "EEG electrodes").has_value());

    // An unknown frame is a frame of its own: positions without a frame are not taken for MRI ones
    CHECK(is_frame_mismatch(inMri.append(PositionSet(vertices, FIFFV_COORD_UNKNOWN)), "unknown", "MRI"));

    // The same frame combines
    PositionSet more(FIFFV_COORD_MRI);
    CHECK(more.empty() && more.append(inMri).has_value() && more.append(inMri.at(2)).has_value());
    CHECK(more.size() == 4 && more.rr().topRows(3) == vertices && more.rr().row(3) == vertices.row(2));
}

//=============================================================================================================

void test_transform()
{
    const Transform headMri = head_to_mri();
    Eigen::MatrixX3f electrodes(2, 3);
    electrodes << 0.07f, 0.0f, 0.04f, -0.07f, 0.0f, 0.04f;
    const PositionSet inHead(electrodes, FIFFV_COORD_HEAD);

    // The transform moves head positions into MRI coordinates, exactly as apply_trans() moves the coordinates
    const Expected<PositionSet> moved = headMri.apply(inHead);
    CHECK(moved.has_value());
    if (!moved) {
        return;
    }
    CHECK(moved->frame() == FIFFV_COORD_MRI && moved->rr() == headMri.apply_trans(electrodes));
    PositionSet inMri(Eigen::MatrixX3f::Zero(1, 3), FIFFV_COORD_MRI);
    CHECK(inMri.append(*moved).has_value() && inMri.size() == 3);
    const Expected<Position> one = headMri.apply(inHead.at(1));
    CHECK(one.has_value() && one->frame() == FIFFV_COORD_MRI && one->r() == moved->rr().row(1).transpose());

    // It refuses positions of another frame than its source frame: MRI ones, or device ones that need the device to
    // head transform first
    CHECK(is_frame_mismatch(headMri.apply(*moved), "MRI", "head"));
    CHECK(is_frame_mismatch(headMri.apply(PositionSet(electrodes, FIFFV_COORD_DEVICE)), "device", "head"));
    CHECK(is_frame_mismatch(headMri.apply(Position(Eigen::Vector3f::Zero(), FIFFV_COORD_MRI)), "MRI", "head"));

    // Its inverse brings them back
    const Expected<PositionSet> back = headMri.inverted().apply(*moved);
    CHECK(back.has_value() && back->frame() == FIFFV_COORD_HEAD && back->rr().isApprox(electrodes, 1e-6f));
}

} // namespace

//=============================================================================================================

int main()
{
    test_combine();
    test_transform();
    std::printf("%d failure(s)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
