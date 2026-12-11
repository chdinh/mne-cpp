//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     analyze_coreg.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The Alignment step of MNE Analyze: the coregistration of the head and MRI frames as mne coreg does it,
 *           with its digitized points, scalp and MRI fiducials.
 */

#ifndef MNE_ANALYZE_COREG_H
#define MNE_ANALYZE_COREG_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/fwd/fwd.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

/**
 * @brief The coregistration of the Alignment step: the fit of the head to MRI transform with its points, the scalp it
 * measures on, the head surface the views show and the MRI fiducials.
 *
 * Positions are in metres: the digitized points in head coordinates, the scalp, head surface and MRI fiducials in MRI
 * surface RAS. Copies share the scalp and the head surface, so a copy is an undo step.
 *
 * @since 3.0.0
 */
struct AnalyzeCoregistration
{
    std::optional<HeadToMriFit> fit;              /**< The fit; none before points are loaded. */
    std::filesystem::path digitization;           /**< The measurement file the points come from. */
    std::filesystem::path scalp;                  /**< The high-resolution scalp the distances are measured on. */
    std::shared_ptr<const BEMSurface> head;       /**< The head surface the views show, MRI surface RAS. */
    std::filesystem::path head_file;              /**< Its file. */
    std::optional<Eigen::Matrix3d> mri_fiducials; /**< LPA, nasion and RPA as rows, MRI surface RAS; none before they are known. */
    std::string fiducials_source;                 /**< "file", "estimated" (through fsaverage) or "picked". */
    std::filesystem::path fiducials_file;         /**< The file of fiducials read or written last. */
    int iterations = 0;                           /**< The iterations of the last ICP fit. */
    double omit_distance = 0.0;                   /**< The distance of the last omission, m; 0 for none. */
    std::string last_fit;                         /**< What fitted the transform last: "", "fiducials", "icp", "nudge", "trans". */
    std::optional<Eigen::Matrix4d> transform;     /**< The head to MRI transform of a -trans.fif taken before points are loaded (m); the fit holds it once they are. @since 3.0.0 */
    std::filesystem::path transform_file;         /**< The -trans.fif taken last; empty for none. @since 3.0.0 */

    /** @return Whether points are loaded. */
    [[nodiscard]] bool active() const
    {
        return fit.has_value();
    }

    /**
     * @return The head to MRI transform: of the fit while points are loaded, else of the -trans.fif taken; nothing
     *         before either.
     *
     * @since 3.0.0
     */
    [[nodiscard]] std::optional<Transform> head_to_mri() const;

    /**
     * @param[in] points    Whether every point is listed with its kind, position in the MRI and distance.
     *
     * @return The coregistration for analyze.coreg.status: files, counts, the transform and its parameters, the
     *         distances (mean, median, maximum per kind, mm), the fiducials and where the digitized ones land.
     */
    [[nodiscard]] JSONObject status(bool points = false) const;

    /** @return What a session document keeps: files, fiducials, transform, the head shape points left out. */
    [[nodiscard]] JSONObject to_json() const;
};

/**
 * @param[in] kind  A kind of point.
 *
 * @return Its name: "hsp", "lpa", "nasion", "rpa", "eeg" or "hpi".
 *
 * @since 3.0.0
 */
std::string_view analyze_head_point_name(HeadPointKind kind);

/**
 * @param[in] distance  The distance of a digitized point from the scalp, m.
 *
 * @return Its colour in the views, RGB: green at the scalp, yellow at 2.5 mm, red from 5 mm (the distance at which
 *         analyze.coreg.omit leaves head shape points out by default).
 *
 * @since 3.0.0
 */
std::array<std::uint8_t, 3> analyze_distance_color(double distance);

/**
 * @param[in] kind  LPA, nasion or RPA.
 *
 * @return The colour of the fiducial in the views, RGB, as MNE-Python draws them: LPA red, nasion green, RPA blue.
 *
 * @since 3.0.0
 */
std::array<std::uint8_t, 3> analyze_fiducial_color(HeadPointKind kind);

/**
 * Starts a coregistration: the digitized points of a measurement fitted from the identity to the subject's scalp
 * (find_head_surface(), high resolution), with the head surface the views show (bem/\<subject\>-head.fif, else the
 * low-resolution head) and the MRI fiducials of @p previous, else of bem/\<subject\>-fiducials.fif, else estimated
 * through fsaverage, as mne.coreg.Coregistration(fiducials="auto").
 *
 * @param[in] subjects_dir  SUBJECTS_DIR.
 * @param[in] subject       The subject.
 * @param[in] measurement   A FIFF file with digitized points in head coordinates (raw, evoked or digitizer).
 * @param[in] previous      The coregistration so far; its MRI fiducials are kept.
 *
 * @return The coregistration, or why there is none.
 *
 * @since 3.0.0
 */
Expected<AnalyzeCoregistration> analyze_coreg_start(const std::filesystem::path& subjects_dir, const std::string& subject,
                                                    const std::filesystem::path& measurement, const AnalyzeCoregistration& previous);

/**
 * Sets the MRI fiducials of a coregistration.
 *
 * @param[in, out] coreg        The coregistration.
 * @param[in] subjects_dir      SUBJECTS_DIR.
 * @param[in] subject           The subject.
 * @param[in] source            "auto" (the subject's file, else estimated), "file" or "estimated".
 * @param[in] file              The fiducials file for "file".
 *
 * @return Nothing, or why they are not set.
 *
 * @since 3.0.0
 */
Expected<void> analyze_coreg_set_fiducials(AnalyzeCoregistration& coreg, const std::filesystem::path& subjects_dir, const std::string& subject,
                                           std::string_view source, const std::filesystem::path& file = {});

/**
 * Makes the coregistration a session document kept: its files and fiducials read again, the transform and the head
 * shape points left out restored.
 *
 * @param[in] subjects_dir  SUBJECTS_DIR.
 * @param[in] subject       The subject.
 * @param[in] json          What AnalyzeCoregistration::to_json() wrote.
 *
 * @return The coregistration, or why not.
 *
 * @since 3.0.0
 */
Expected<AnalyzeCoregistration> analyze_coreg_from_json(const std::filesystem::path& subjects_dir, const std::string& subject, const JSONObject& json);

} // namespace mne

#endif // MNE_ANALYZE_COREG_H
