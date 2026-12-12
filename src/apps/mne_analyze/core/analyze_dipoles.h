//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     analyze_dipoles.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The Dipoles step of MNE Analyze: the dipoles fitted to evoked responses or read from .dip and .bdip
 *           files, and where each lies in the head and in the MRI.
 */

#ifndef MNE_ANALYZE_DIPOLES_H
#define MNE_ANALYZE_DIPOLES_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/inv/inv.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <optional>
#include <string>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief The dipoles of the Dipoles step: fitted (mne.fit_dipole, RAP-MUSIC, TRAP-MUSIC) or read from a file.
 *
 * @since 3.0.0
 */
struct AnalyzeDipoles
{
    Dipole set;                 /**< The dipoles, positions and moments in head coordinates. */
    std::string method;         /**< "ecd" (sequential single dipoles), "rap_music", "trap_music" or "file". */
    std::string condition;      /**< The condition of the evoked responses they were fitted to; empty for a file. */
    std::filesystem::path file; /**< The file they were read from or saved to last; empty for none. */
    int nave = 0;               /**< The number of averages of the responses fitted; 0 for a file. */
    JSONObject parameters;      /**< The parameters of the fit: model, channels, window, guess grid, noise. */
    int selected = -1;          /**< The dipole selected; -1 for none. */

    /** @return The dipole of the best goodness of fit; -1 without dipoles. */
    [[nodiscard]] int best() const;
};

//=============================================================================================================
/**
 * @brief Where a dipole lies: in the head, in the MRI and next to which vertex of the white matter surface.
 *
 * @since 3.0.0
 */
struct AnalyzeDipolePlace
{
    Eigen::Vector3d head = Eigen::Vector3d::Zero(); /**< Position in head coordinates, m. */
    std::optional<Eigen::Vector3d> mri;             /**< Position in MRI surface RAS, m; none without a head to MRI transform. */
    std::optional<Eigen::Vector3d> mri_moment;      /**< The moment's direction in MRI surface RAS; none without a transform. */
    int hemisphere = -1;                            /**< Hemisphere of the nearest white matter vertex: 0 left, 1 right; -1 without a subject. */
    int vertex = -1;                                /**< The nearest vertex of <hemi>.white; -1 without a subject or transform. */
    double distance = 0.0;                          /**< Distance to it, m. */
    std::string label = "unknown";                  /**< Its aparc label; "unknown" without a parcellation. */

    /**
     * @return {"frame": "MRI (surface RAS)", "position_mm", "head_mm", "hemisphere", "vertex", "label",
     *         "white_distance_mm"}; without a transform the frame is "head" and the MRI fields are null.
     */
    [[nodiscard]] JSONObject to_json() const;
};

//=============================================================================================================
/**
 * @param[in] ecd       A dipole.
 * @param[in] index     Its index in the set.
 *
 * @return {"index", "time_ms", "head_mm", "orientation", "amplitude_nam", "gof", "khi2", "nfree", "conf_vol_mm3"}:
 *         goodness of fit in %, the confidence volume null when it was not computed.
 *
 * @since 3.0.0
 */
JSONObject analyze_dipole_json(const ECD& ecd, int index);

//=============================================================================================================
/**
 * @param[in] evoked    The evoked responses the dipoles were fitted to, or a file of dipoles.
 * @param[in] condition The condition, e.g. "Left Auditory"; empty for none.
 * @param[in] method    The method, e.g. "ecd".
 * @param[in] binary    Whether the file is .bdip, else .dip.
 *
 * @return The dipole file next to @p evoked: <stem>-left_auditory-ecd.dip (or .bdip).
 *
 * @since 3.0.0
 */
std::filesystem::path analyze_dipole_file(const std::filesystem::path& evoked, const std::string& condition, const std::string& method, bool binary);

} // namespace mne

#endif // MNE_ANALYZE_DIPOLES_H
