//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2027 MNE-CPP Authors
 *
 * @file     stream_info.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    Checks of a stream description that run when a stream is created or its metadata change.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "stream_info.h"

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

bool mne::reaches_person(const StreamInfo& info) noexcept
{
    if (info.direction != StreamDirection::Output) {
        return false;
    }
    for (const StreamChannelInfo& channel : info.channels) {
        if (reaches_person(channel.kind)) {
            return true;
        }
    }
    return false;
}

//=============================================================================================================

bool mne::geometry_fits(const StreamInfo& info) noexcept
{
    const StreamGeometry& geometry = info.geometry;
    if (geometry.kind == StreamGeometryKind::None) {
        return true;
    }
    for (const double size : geometry.voxelSize) {
        if (!(size >= 0.0)) {
            return false;
        }
    }
    if (geometry.kind == StreamGeometryKind::KSpace) {
        return geometry.shape[0] > 0 && geometry.shape[1] > 0 && geometry.shape[2] > 0;
    }
    return (geometry.kind != StreamGeometryKind::ImageFrame || geometry.shape[2] == 1) && geometry.voxelCount() == info.channels.size();
}
