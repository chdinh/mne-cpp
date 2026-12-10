//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_command_model.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    ScanCommandModel: the commands of the MNE Scan window generated from the service's command registry
 *           (D40) by the frame's viz::CommandModel, with MNE Scan's menus and icons and the live entries of devices
 *           and pipeline nodes.
 */

#ifndef MNE_SCAN_COMMAND_MODEL_H
#define MNE_SCAN_COMMAND_MODEL_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/viz/viz.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief The commands of the MNE Scan window: the service's registry plus the window's own commands, turned into
 * palette entries, menus and generated controls by viz::CommandModel. MNE Scan orders its menus File, Acquisition,
 * Recording, Devices, Pipeline, Observe, View, Window, Help, gives the service's commands icons by their groups and
 * leaves the live entries of devices and pipeline nodes ("devices/...", "pipeline/...") and the status values out of
 * the palette: its panels show them.
 *
 * @since 3.0.0
 */
class ScanCommandModel : public viz::CommandModel
{
public:
    ScanCommandModel();

    //=========================================================================================================
    /**
     * @param[in] prefix    "devices/<device>/" or "pipeline/<node>/".
     *
     * @return The ids of the live entries below @p prefix, parameters, commands and status values, in registry order;
     *         published results ("/results/") are left out.
     *
     * @since 3.0.0
     */
    [[nodiscard]] std::vector<std::string> live_entries(std::string_view prefix) const;

    //=========================================================================================================
    /**
     * @return The nodes of the loaded setup with live parameters, from "pipeline/<node>/<parameter>".
     *
     * @since 3.0.0
     */
    [[nodiscard]] std::vector<std::string> parameter_nodes() const;

    //=========================================================================================================
    /**
     * @return The opened devices with controls, from "devices/<device>/<control>".
     *
     * @since 3.0.0
     */
    [[nodiscard]] std::vector<std::string> device_names() const;

    //=========================================================================================================
    /**
     * @param[in] id    A live entry id, e.g. "pipeline/filter/h_freq".
     *
     * @return Its owner, e.g. "filter"; empty for other ids.
     *
     * @since 3.0.0
     */
    [[nodiscard]] static std::string owner_of(std::string_view id);
};

} // namespace mne

#endif // MNE_SCAN_COMMAND_MODEL_H
