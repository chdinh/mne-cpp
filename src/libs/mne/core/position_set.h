//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     position_set.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Position and PositionSet: positions that carry their coordinate frame, checked when they are combined.
 *
 * A sensor in device coordinates, an electrode in head coordinates and a vertex of a FreeSurfer surface in MRI
 * coordinates are all three floats in m; combined without the transform between their frames they land centimetres
 * apart. A Position and a PositionSet carry the frame of their coordinates as a FIFF frame id
 * (@c FIFFV_COORD_DEVICE, @c FIFFV_COORD_HEAD, @c FIFFV_COORD_MRI, @c FIFFV_MNE_COORD_MNI_TAL, ...), the same ids a
 * Transform names as its @c from and @c to. Adding positions of another frame, applying a Transform whose @c from is
 * another frame or drawing positions on a surface of another frame is refused with ErrorCode::InvalidArgument and
 * the stable tag @c [placement/frame-mismatch]; the frame is checked at run time, where the data come from files.
 */

#ifndef CORE_POSITION_SET_H
#define CORE_POSITION_SET_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "core_global.h"

#include <mne/math/geometry.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <expected>
#include <string_view>
#include <utility>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

class Error;
template<class T>
class Expected;

//=============================================================================================================
/**
 * @param[in] what       What holds the positions, e.g. "EEG electrodes"; starts the message.
 * @param[in] frame      The frame of the positions (FIFFV_COORD_...).
 * @param[in] expected   The frame they are needed in.
 *
 * @return ErrorCode::InvalidArgument whose message starts with @c [placement/frame-mismatch] and names both frames.
 *
 * @since 3.0.0
 */
CORESHARED_EXPORT std::unexpected<Error> frame_mismatch(std::string_view what, std::int32_t frame, std::int32_t expected);

//=============================================================================================================
/**
 * One position in m with the coordinate frame of its coordinates, e.g. a dipole in head coordinates or the vertex
 * a source stands on in MRI coordinates.
 *
 * @brief A position and its coordinate frame.
 *
 * @snippet ex_core_api/main.cpp position_set_usage
 *
 * @since 3.0.0
 */
class CORESHARED_EXPORT Position
{
public:
    /** Constructs the origin of an unknown frame (FIFFV_COORD_UNKNOWN). @since 3.0.0 */
    Position() = default;

    //=========================================================================================================
    /**
     * @param[in] r       The coordinates, in m.
     * @param[in] frame   Their coordinate frame (FIFFV_COORD_...).
     *
     * @since 3.0.0
     */
    template<typename Derived>
    Position(const Eigen::MatrixBase<Derived>& r, std::int32_t frame)
    : m_r(r)
    , m_frame(frame)
    {
    }

    //=========================================================================================================
    /**
     * @param[in] r         Coordinates in m.
     * @param[in] frame     Coordinate frame (FIFFV_COORD_...).
     */
    Position(const Vec3<float>& r, std::int32_t frame)
    : m_r(r[0], r[1], r[2])
    , m_frame(frame)
    {
    }

    /** @return The coordinates, in m. @since 3.0.0 */
    const Eigen::Vector3f& r() const noexcept
    {
        return m_r;
    }

    /** @return The coordinate frame of the coordinates (FIFFV_COORD_...). @since 3.0.0 */
    std::int32_t frame() const noexcept
    {
        return m_frame;
    }

    //=========================================================================================================
    /**
     * @param[in] frame   The frame the position is needed in.
     * @param[in] what    What holds the position, for the message.
     *
     * @return Nothing if the position is in @p frame, else frame_mismatch().
     *
     * @since 3.0.0
     */
    [[nodiscard]] Expected<void> expect_frame(std::int32_t frame, std::string_view what) const;

private:
    Eigen::Vector3f m_r = Eigen::Vector3f::Zero(); /**< Coordinates in m. */
    std::int32_t m_frame = 0;                      /**< Coordinate frame (FIFFV_COORD_...), FIFFV_COORD_UNKNOWN (0) by default. */
};

//=============================================================================================================
/**
 * Positions in m, one per row, all in the same coordinate frame, e.g. the electrodes of a montage in head
 * coordinates or the vertices of a surface in MRI coordinates. Positions of another frame cannot be added; a
 * Transform moves the whole set into its destination frame (Transform::apply()).
 *
 * @brief Positions and their common coordinate frame.
 *
 * @snippet ex_core_api/main.cpp position_set_usage
 *
 * @since 3.0.0
 */
class CORESHARED_EXPORT PositionSet
{
public:
    /** Constructs an empty set of an unknown frame (FIFFV_COORD_UNKNOWN). @since 3.0.0 */
    PositionSet() = default;

    //=========================================================================================================
    /**
     * @param[in] frame   The coordinate frame of the positions added later (FIFFV_COORD_...).
     *
     * @since 3.0.0
     */
    explicit PositionSet(std::int32_t frame)
    : m_frame(frame)
    {
    }

    //=========================================================================================================
    /**
     * @param[in] rr      The positions, one per row, in m.
     * @param[in] frame   Their coordinate frame (FIFFV_COORD_...).
     *
     * @since 3.0.0
     */
    PositionSet(Eigen::MatrixX3f rr, std::int32_t frame)
    : m_rr(std::move(rr))
    , m_frame(frame)
    {
    }

    /** @return The positions, one per row, in m. @since 3.0.0 */
    const Eigen::MatrixX3f& rr() const noexcept
    {
        return m_rr;
    }

    /** @return The coordinate frame of the positions (FIFFV_COORD_...). @since 3.0.0 */
    std::int32_t frame() const noexcept
    {
        return m_frame;
    }

    /** @return The number of positions. @since 3.0.0 */
    Eigen::Index size() const noexcept
    {
        return m_rr.rows();
    }

    /** @return Whether the set holds no position. @since 3.0.0 */
    bool empty() const noexcept
    {
        return m_rr.rows() == 0;
    }

    //=========================================================================================================
    /**
     * @param[in] i   Row of the position, 0 to size() - 1.
     *
     * @return The position with the frame of the set.
     *
     * @since 3.0.0
     */
    Position at(Eigen::Index i) const
    {
        return Position(m_rr.row(i).transpose(), m_frame);
    }

    //=========================================================================================================
    /**
     * Adds positions at the end of the set.
     *
     * @param[in] other   Positions of the frame of this set.
     *
     * @return Nothing, or frame_mismatch() if @p other is in another frame; the set is then unchanged.
     *
     * @since 3.0.0
     */
    [[nodiscard]] Expected<void> append(const PositionSet& other);

    //=========================================================================================================
    /**
     * Adds a position at the end of the set.
     *
     * @param[in] position   A position in the frame of this set.
     *
     * @return Nothing, or frame_mismatch() if @p position is in another frame; the set is then unchanged.
     *
     * @since 3.0.0
     */
    [[nodiscard]] Expected<void> append(const Position& position);

    //=========================================================================================================
    /**
     * @param[in] frame   The frame the positions are needed in.
     * @param[in] what    What holds the positions, for the message.
     *
     * @return Nothing if the set is in @p frame, else frame_mismatch().
     *
     * @since 3.0.0
     */
    [[nodiscard]] Expected<void> expect_frame(std::int32_t frame, std::string_view what) const;

private:
    Eigen::MatrixX3f m_rr = Eigen::MatrixX3f(0, 3); /**< Positions in m, one per row. */
    std::int32_t m_frame = 0;                       /**< Coordinate frame (FIFFV_COORD_...), FIFFV_COORD_UNKNOWN (0) by default. */
};

} // namespace mne

#endif // CORE_POSITION_SET_H
