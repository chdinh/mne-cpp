//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     analyze_mri_planes.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    AnalyzeMriPlanes: the axial, coronal and sagittal planes of an MRI volume through a point of MRI surface
 *           RAS, sampled in RAS so each plane is anatomically oriented whatever the voxel order of the volume.
 */

#ifndef MNE_ANALYZE_MRI_PLANES_H
#define MNE_ANALYZE_MRI_PLANES_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/mri/mri.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief The three planes of an MRI volume through a point, sampled on a square grid of MRI surface RAS.
 *
 * Each plane is drawn in the neurological convention, the subject's left on the left: axial seen from above
 * (anterior up), coronal seen from behind (superior up); sagittal is seen from the left, anterior on the left. A pixel
 * takes the voxel nearest to its centre (vox2ras-tkr), grey values scaled so the 99.5th percentile is white.
 *
 * @since 3.0.0
 */
class AnalyzeMriPlanes
{
public:
    /** @brief A plane. */
    enum class Plane
    {
        Axial,   /**< z constant, seen from above. */
        Coronal, /**< y constant, seen from behind. */
        Sagittal /**< x constant, seen from the left. */
    };

    /** @brief A sampled plane: grey values by row, the top row first. */
    struct Slice
    {
        int size = 0;                   /**< Pixels along each side. */
        std::vector<std::uint8_t> grey; /**< size * size values. */
    };

    //=========================================================================================================
    /**
     * @param[in] volume    The volume; nullptr or an invalid one gives empty planes.
     */
    explicit AnalyzeMriPlanes(std::shared_ptr<const MRIVolume> volume);

    /** @return Whether the volume has voxels. */
    [[nodiscard]] bool valid() const;

    /** @return The volume. */
    [[nodiscard]] const std::shared_ptr<const MRIVolume>& volume() const
    {
        return m_volume;
    }

    /** @return Half the side of the square shown, in metres: half the largest extent of the volume. */
    [[nodiscard]] double half_size() const
    {
        return m_halfSize;
    }

    //=========================================================================================================
    /**
     * @param[in] plane     The plane.
     * @param[in] point     The point it goes through, MRI surface RAS in metres.
     * @param[in] size      Pixels along each side.
     *
     * @return The plane around the centre of the volume (surface RAS 0) through @p point.
     */
    [[nodiscard]] Slice sample(Plane plane, const Eigen::Vector3d& point, int size = 256) const;

    //=========================================================================================================
    /**
     * @param[in] plane     The plane.
     * @param[in] point     The point the plane goes through, metres.
     * @param[in] u         Across the image, 0 at the left edge, 1 at the right.
     * @param[in] v         Down the image, 0 at the top, 1 at the bottom.
     *
     * @return The point of surface RAS at (u, v) of the plane.
     */
    [[nodiscard]] Eigen::Vector3d point_at(Plane plane, const Eigen::Vector3d& point, double u, double v) const;

    //=========================================================================================================
    /**
     * @param[in] plane     The plane.
     * @param[in] point     A point of surface RAS, metres.
     *
     * @return Where @p point lies in the image of the plane: u across, v down, both 0 to 1.
     */
    [[nodiscard]] Eigen::Vector2d image_position(Plane plane, const Eigen::Vector3d& point) const;

    //=========================================================================================================
    /**
     * @param[in] point     A point of surface RAS, metres.
     *
     * @return Its voxel, rounded; nothing outside the volume.
     */
    [[nodiscard]] std::optional<Eigen::Vector3i> voxel_of(const Eigen::Vector3d& point) const;

    //=========================================================================================================
    /**
     * @param[in] point     A point of surface RAS, metres.
     *
     * @return The grey value 0 to 255 of its voxel; nothing outside the volume.
     */
    [[nodiscard]] std::optional<std::uint8_t> grey_at(const Eigen::Vector3d& point) const;

    /** @param[in] plane  A plane. @return "Axial", "Coronal" or "Sagittal". */
    static std::string_view name(Plane plane);

private:
    std::shared_ptr<const MRIVolume> m_volume;
    std::vector<std::uint8_t> m_grey;
    Eigen::Matrix4d m_rasToVoxel = Eigen::Matrix4d::Identity();
    int m_width = 0;
    int m_height = 0;
    int m_depth = 0;
    double m_halfSize = 0.128;
};

} // namespace mne

#endif // MNE_ANALYZE_MRI_PLANES_H
