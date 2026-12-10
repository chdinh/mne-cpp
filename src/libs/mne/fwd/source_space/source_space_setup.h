//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     source_space_setup.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Sets up the cortical source space of a FreeSurfer subject, as mne.setup_source_space does.
 */

#ifndef FWD_SOURCE_SPACE_SETUP_H
#define FWD_SOURCE_SPACE_SETUP_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/fwd/fwd_global.h>
#include "source_spaces.h"
#include <mne/base/error.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE MNE
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * Reports the progress of a long setup step and asks whether to go on.
 *
 * @param[in] fraction  How much is done, 0 to 1.
 * @param[in] message   What is being done.
 *
 * @return false to cancel the step.
 *
 * @since 3.0.0
 */
using SetupProgress = std::function<bool(double fraction, std::string_view message)>;

//=============================================================================================================
/**
 * @brief The spacing of a cortical source space: a subdivided icosahedron ("ico4"), a subdivided octahedron
 * ("oct6") or every vertex ("all"), as the spacing of mne.setup_source_space.
 *
 * @snippet ex_bem_source_spaces/main.cpp mne_source_space_setup_usage
 *
 * @since 3.0.0
 */
struct FWDSHARED_EXPORT SourceSpacing
{
    /** How the sources are chosen. */
    enum class Kind
    {
        Ico, /**< The vertices nearest to a subdivided icosahedron on the sphere. */
        Oct, /**< The vertices nearest to a subdivided octahedron on the sphere. */
        All  /**< Every vertex of the surface. */
    };

    Kind kind = Kind::Oct; /**< How the sources are chosen. */
    int grade = 6;         /**< The subdivision grade: ico 0 to 7, oct 1 to 7. */

    //=========================================================================================================
    /**
     * @param[in] text  "ico#", "oct#" or "all".
     *
     * @return The spacing, or InvalidArgument.
     */
    [[nodiscard]] static Expected<SourceSpacing> parse(std::string_view text);

    /** @return The spacing as text, e.g. "oct6". */
    [[nodiscard]] std::string name() const;

    /** @return The number of sources of one hemisphere: 10 * 4^grade + 2 for ico, 4^grade + 2 for oct; 0 for all. */
    [[nodiscard]] int sources_per_hemisphere() const;
};

//=============================================================================================================
/**
 * @brief How setup_source_space() works.
 *
 * @since 3.0.0
 */
struct FWDSHARED_EXPORT SourceSpaceSetup
{
    SourceSpacing spacing;         /**< The spacing of the sources. */
    std::string surface = "white"; /**< The surface the sources lie on: surf/?h.\<surface\>. */
    bool patch_info = true;        /**< Add the nearest source of every vertex and the patches (add_dist="patch"). */
    SetupProgress progress;        /**< Reports progress; returning false cancels. */
};

//=============================================================================================================
/**
 * Sets up the cortical source space of a subject as mne.setup_source_space(subject, spacing, surface,
 * add_dist="patch") does: the sphere surface surf/?h.sphere is normalized, every point of a subdivided
 * icosahedron (the ico-N surfaces of icos.fif) or octahedron takes its nearest sphere vertex (a vertex taken
 * twice moves to the last free neighbor), the triangles of the icosahedron become the source triangulation, and
 * with patch_info the surface distances from the sources (Dijkstra) give the nearest source of every vertex and
 * the patch of every source. The positions are in MRI (surface RAS) coordinates in m.
 *
 * @param[in] subjects_dir  The FreeSurfer SUBJECTS_DIR.
 * @param[in] subject       The subject.
 * @param[in] setup         The spacing, surface and patch information.
 *
 * @return The left and right hemisphere, or NotFound for a missing surface, Format for surfaces that do not
 *         match, InvalidArgument for an impossible spacing, Cancelled when the progress callback cancels.
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT Expected<SourceSpaces> setup_source_space(const std::filesystem::path& subjects_dir, const std::string& subject,
                                                           const SourceSpaceSetup& setup = {});

//=============================================================================================================
/**
 * The surface of a subdivided octahedron on the unit sphere, as _tessellate_sphere of MNE-Python: the octahedron
 * subdivided grade - 1 times, the corners of every triangle numbered in their first appearance.
 *
 * @param[in] grade     The grade, 1 or more.
 * @param[out] rr       The vertices (n x 3).
 * @param[out] tris     The triangles (8 * 4^(grade - 1) x 3).
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT void tessellate_octahedron(int grade, Eigen::MatrixX3d& rr, Eigen::MatrixX3i& tris);

//=============================================================================================================
/**
 * The nearest source of every vertex of a surface along its edges: Dijkstra from all sources at once, as
 * scipy.sparse.csgraph.dijkstra(min_only=True) on mne.surface.mesh_dist does in add_source_space_distances.
 *
 * @param[in] rr        The vertices (np x 3), in m.
 * @param[in] tris      The triangles (ntri x 3).
 * @param[in] sources   The source vertices.
 * @param[out] nearest  The nearest source of every vertex; -1 if it cannot be reached.
 * @param[out] dist     The distance to it along the surface, in m.
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT void nearest_sources_on_surface(const Eigen::MatrixX3d& rr, const Eigen::MatrixX3i& tris, const std::vector<int>& sources,
                                                 Eigen::VectorXi& nearest, Eigen::VectorXd& dist);

//=============================================================================================================
/**
 * The vertex normals of a surface as mne.surface.complete_surface_info computes them: the sum of the unit normals
 * of the triangles of every vertex, normalized (a vertex without triangles keeps a zero normal).
 *
 * @param[in] rr    The vertices (np x 3).
 * @param[in] tris  The triangles (ntri x 3), counter-clockwise from outside.
 *
 * @return The unit normals (np x 3).
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT Eigen::MatrixX3d surface_vertex_normals(const Eigen::MatrixX3d& rr, const Eigen::MatrixX3i& tris);

} // namespace mne

#endif // FWD_SOURCE_SPACE_SETUP_H
