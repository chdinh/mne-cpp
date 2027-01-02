//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     position_set.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Definition of Position and PositionSet: positions that carry their coordinate frame.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "position_set.h"
#include "constants.h"
#include "transform.h"
#include <mne/base/error.h>
#include <mne/base/placement_issue.h>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

static_assert(FIFFV_COORD_UNKNOWN == 0, "the default frame of the header is FIFFV_COORD_UNKNOWN");

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

std::unexpected<Error> mne::frame_mismatch(std::string_view what, std::int32_t frame, std::int32_t expected)
{
    return fail(ErrorCode::InvalidArgument,
                "{} {}: positions in {} coordinates ({}), needed in {} coordinates ({}); transform them first",
                placement_issue_tag(PlacementIssue::FrameMismatch),
                what,
                Transform::frame_name(frame),
                frame,
                Transform::frame_name(expected),
                expected);
}

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Expected<void> Position::expect_frame(std::int32_t frame, std::string_view what) const
{
    if (m_frame != frame) {
        return frame_mismatch(what, m_frame, frame);
    }
    return {};
}

//=============================================================================================================

Expected<void> PositionSet::append(const PositionSet& other)
{
    if (other.m_frame != m_frame) {
        return frame_mismatch("PositionSet::append", other.m_frame, m_frame);
    }
    Matrix<float> all(m_rr.extent(0) + other.m_rr.extent(0), 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const auto joined = column(all, axis);
        const auto end = std::ranges::copy(column(std::as_const(m_rr), axis), joined.begin()).out;
        std::ranges::copy(column(other.m_rr, axis), end);
    }
    m_rr = std::move(all);
    return {};
}

//=============================================================================================================

Expected<void> PositionSet::append(const Position& position)
{
    if (position.frame() != m_frame) {
        return frame_mismatch("PositionSet::append", position.frame(), m_frame);
    }
    Matrix<float> one(1, 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        one[0, axis] = position.r()[axis];
    }
    return append(PositionSet(one, m_frame));
}

//=============================================================================================================

Expected<void> PositionSet::expect_frame(std::int32_t frame, std::string_view what) const
{
    if (m_frame != frame) {
        return frame_mismatch(what, m_frame, frame);
    }
    return {};
}
