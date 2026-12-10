//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     analyze_anatomy.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The Anatomy step of MNE Analyze: FreeSurfer, the files the cookbook makes in the subject's bem folder,
 *           and the contours of BEM surfaces on the MRI planes.
 */

#ifndef MNE_ANALYZE_ANATOMY_H
#define MNE_ANALYZE_ANATOMY_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "analyze_mri_planes.h"
#include <mne/base/base.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <filesystem>
#include <map>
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
 * @brief The FreeSurfer installation MNE Analyze runs recon-all, mri_watershed and mkheadsurf of.
 *
 * @since 3.0.0
 */
struct AnalyzeFreeSurfer
{
    std::filesystem::path home;                            /**< FREESURFER_HOME; empty if it is not set. */
    std::map<std::string, std::filesystem::path> programs; /**< The programs found in home/bin, by name. */

    /** @return Whether FREESURFER_HOME is set and holds @p program. */
    [[nodiscard]] bool has(const std::string& program) const
    {
        return programs.contains(program);
    }

    /** @return {"home", "available", "programs": {name: path}, "explanation"}. */
    [[nodiscard]] JSONObject to_json() const;

    /** @return Why a FreeSurfer step cannot run here, for people; empty when every program is there. */
    [[nodiscard]] std::string explanation() const;
};

//=============================================================================================================
/**
 * @return The FreeSurfer installation of $FREESURFER_HOME: recon-all, mri_watershed and mkheadsurf in its bin folder.
 *
 * @since 3.0.0
 */
AnalyzeFreeSurfer analyze_freesurfer();

//=============================================================================================================
/**
 * @param[in] spacing   A spacing, e.g. "oct6", "ico4", "all".
 *
 * @return Its name in MNE's file names: "oct-6", "ico-4", "all".
 *
 * @since 3.0.0
 */
std::string analyze_spacing_file_name(std::string_view spacing);

//=============================================================================================================
/**
 * @brief A line of a BEM surface where it cuts a plane of the MRI, in the image of the plane.
 *
 * @since 3.0.0
 */
struct AnalyzeContourSegment
{
    Eigen::Vector2d from; /**< One end: u across, v down, 0 to 1. */
    Eigen::Vector2d to;   /**< The other end. */
};

//=============================================================================================================
/**
 * Where a surface cuts a plane of the MRI: every triangle whose corners lie on both sides of the plane gives a
 * segment between the two points where its edges cross it. The surface and the planes share MRI surface RAS.
 *
 * @param[in] planes    The planes of the MRI.
 * @param[in] plane     The plane.
 * @param[in] point     The point the plane goes through, MRI surface RAS in metres.
 * @param[in] rr        The vertices of the surface, MRI surface RAS in metres.
 * @param[in] tris      Its triangles.
 *
 * @return The segments in the image of the plane.
 *
 * @since 3.0.0
 */
std::vector<AnalyzeContourSegment> analyze_plane_contour(const AnalyzeMriPlanes& planes, AnalyzeMriPlanes::Plane plane, const Eigen::Vector3d& point,
                                                         const Eigen::MatrixX3f& rr, const Eigen::MatrixX3i& tris);

} // namespace mne

#endif // MNE_ANALYZE_ANATOMY_H
