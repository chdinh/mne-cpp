//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     rigid_transform.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    Coordinate transforms of the rotations and translations a test computes with any matrix type.
 */

#ifndef MNE_TESTFRAMES_RIGID_TRANSFORM_H
#define MNE_TESTFRAMES_RIGID_TRANSFORM_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/core/transform.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>

namespace mne::test
{

/**
 * @param[in] from          Source frame.
 * @param[in] to            Destination frame.
 * @param[in] rotation      Rotation, read as rotation(row, column).
 * @param[in] translation   Translation in metres, read as translation(row).
 * @return The coordinate transform.
 */
template<typename Rotation, typename Translation>
Transform rigid_transform(int from, int to, const Rotation& rotation, const Translation& translation)
{
    auto matrix = identity_transform<float>();
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            matrix[static_cast<std::size_t>(4 * column + row)] = static_cast<float>(rotation(row, column));
        }
        matrix[static_cast<std::size_t>(12 + row)] = static_cast<float>(translation(row));
    }
    return {from, to, matrix};
}

} // namespace mne::test

#endif // MNE_TESTFRAMES_RIGID_TRANSFORM_H
