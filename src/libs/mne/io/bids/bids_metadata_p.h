//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     bids_metadata_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Internal BIDS recording metadata and event clock helpers.
 */

#ifndef IO_BIDS_METADATA_P_H
#define IO_BIDS_METADATA_P_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "bids_event.h"
#include "bids_coordinate_system.h"
#include <mne/base/error.h>
#include <mne/base/json.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <span>
#include <vector>

namespace mne::detail
{

/** Merge JSON keys in order from the dataset root towards the recording. @since 3.0.0 */
Expected<JSONObject> read_bids_metadata(std::span<const std::filesystem::path> paths);

/** Decode spatial fields after inheriting the recording's coordinate metadata. @since 3.0.0 */
BIDSCoordinateSystem bids_coordinate_system(const JSONObject& json);

/** Keep explicit sample numbers. Convert missing ones from seconds on the recording clock. @since 3.0.0 */
Expected<std::vector<BIDSEvent>> read_bids_events(const std::filesystem::path& path, double sfreq);

} // namespace mne::detail

#endif // IO_BIDS_METADATA_P_H
