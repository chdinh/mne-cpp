//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     source_morph.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Sparse morph operator that re-samples an @ref mne::SourceEstimate from one subject's source space onto another.
 *
 * @ref mne::SourceMorph is the C++ peer of mne-python's
 * @c mne.compute_source_morph + @c SourceMorph.apply. It consumes the
 * sparse vertex-to-vertex interpolation matrix produced by
 * @ref mne::MorphMap (barycentric weights on the registered sphere)
 * and stores it together with the from/to vertex lists so a precomputed
 * morph can be re-applied to many source estimates from the same
 * subject pair without re-doing the surface interpolation. The
 * resulting morphed estimate carries the @em to subject's vertex list
 * and time axis untouched, making it directly comparable to estimates
 * that were inverse-solved natively on the target subject.
 */

#ifndef SOURCE_MORPH_H
#define SOURCE_MORPH_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../inv_global.h"
#include "../source_estimate.h"

#include <mne/base/error.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/Sparse>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief Morphs source estimates from one subject's source space to another.
 *
 * Usage:
 *
 * @snippet ex_inv_api/main.cpp source_morph_usage
 */
class INVSHARED_EXPORT SourceMorph
{
public:
    SourceMorph() = default;

    //=========================================================================================================
    /**
     * @brief Compute the morphing transformation.
     *
     * Builds a sparse interpolation matrix that maps source estimate data
     * from one vertex set to another using nearest-neighbor interpolation.
     *
     * @param[in] verticesFrom  Source vertices in the "from" subject's source space.
     * @param[in] verticesTo    Target vertices in the "to" subject's source space.
     * @param[in] morphMap      Sparse interpolation matrix (nTo x nFrom), e.g. MorphMap::toEigen().
     */
    void compute(const std::vector<mne::VertexIndex>& verticesFrom,
                 const std::vector<mne::VertexIndex>& verticesTo,
                 const Eigen::SparseMatrix<double>& morphMap);

    //=========================================================================================================
    /**
     * The morph of surface source estimates from one subject to another, as mne.compute_source_morph(src,
     * subject_from, subject_to, subjects_dir=subjectsDir, spacing=spacing, smooth=smooth): per hemisphere the data
     * are spread over the surface of @p subjectFrom by smoothing steps on the triangulation of its ?h.sphere.reg (each
     * vertex the mean of its neighbours and itself among the vertices reached, until every vertex is reached or for
     * @p smooth steps), then taken to the vertices of @p subjectTo nearest to an icosahedron of grade @p spacing by
     * the morph map of the registered spheres: as mne.read_morph_map, the one of
     * <tt>morph-maps/&lt;from&gt;-&lt;to&gt;-morph.fif</tt> (or <tt>&lt;to&gt;-&lt;from&gt;</tt>) in @p subjectsDir if there is one, else one computed
     * (MorphMap::compute).
     *
     * @param[in] verticesFrom  The vertices of the estimates to morph, left and right hemisphere (of the source space
     *                          of the inverse operator).
     * @param[in] subjectsDir   The FreeSurfer subjects directory with both subjects.
     * @param[in] subjectFrom   The subject of the estimates.
     * @param[in] subjectTo     The subject to morph to, e.g. "fsaverage".
     * @param[in] spacing       The icosahedron grade of the target vertices; 5 gives the 10242 vertices per hemisphere
     *                          of fsaverage's ico-5.
     * @param[in] smooth        The number of smoothing steps; nothing for as many as it takes to reach every vertex.
     *
     * @return The morph, or why there is none (NotFound for a sphere that cannot be read, InvalidArgument for no
     *         vertices).
     *
     * @since 3.0.0
     */
    static mne::Expected<SourceMorph> computeSurface(const std::array<std::vector<mne::VertexIndex>, 2>& verticesFrom,
                                                     const std::filesystem::path& subjectsDir,
                                                     const std::string& subjectFrom,
                                                     const std::string& subjectTo,
                                                     int spacing = 5,
                                                     std::optional<int> smooth = std::nullopt);

    //=========================================================================================================
    /**
     * @brief Apply the morphing to a source estimate.
     *
     * @param[in] stcFrom  Source estimate in the "from" subject's space.
     *
     * @return Morphed source estimate in the "to" subject's space.
     */
    SourceEstimate apply(const SourceEstimate& stcFrom) const;

    //=========================================================================================================
    /**
     * @brief Check if the morph has been computed.
     *
     * @return True if the morph matrix is available for apply().
     */
    bool isComputed() const
    {
        return m_bComputed;
    }

    //=========================================================================================================
    /**
     * @brief Get the number of target vertices.
     *
     * @return Number of vertices in the target subject's source space.
     */
    int nVerticesTo() const
    {
        return static_cast<int>(m_verticesTo.size());
    }

    //=========================================================================================================
    /**
     * @return The target vertices, those of the left hemisphere first.
     *
     * @since 3.0.0
     */
    const std::vector<mne::VertexIndex>& verticesTo() const
    {
        return m_verticesTo;
    }

    //=========================================================================================================
    /**
     * @return The number of target vertices of the left hemisphere; -1 for a morph of compute().
     *
     * @since 3.0.0
     */
    int nVerticesToLh() const
    {
        return m_nVerticesToLh;
    }

    //=========================================================================================================
    /**
     * @return The smoothing steps computeSurface() made per hemisphere, left and right; zeros for compute().
     *
     * @since 3.0.0
     */
    const std::array<int, 2>& smoothSteps() const
    {
        return m_smoothSteps;
    }

    //=========================================================================================================
    /**
     * @return The morph matrix (target vertices x source vertices).
     *
     * @since 3.0.0
     */
    const Eigen::SparseMatrix<double>& matrix() const
    {
        return m_morphMatrix;
    }

private:
    bool m_bComputed = false;
    int m_nVerticesToLh = -1;
    std::array<int, 2> m_smoothSteps{0, 0};
    std::vector<mne::VertexIndex> m_verticesFrom;
    std::vector<mne::VertexIndex> m_verticesTo;
    Eigen::SparseMatrix<double> m_morphMatrix; /**< (nTo x nFrom) interpolation matrix. */
};

} // namespace mne

#endif // SOURCE_MORPH_H
