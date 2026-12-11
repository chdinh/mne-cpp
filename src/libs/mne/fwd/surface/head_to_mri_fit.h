//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     head_to_mri_fit.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    HeadToMriFit fits the head to MRI transform of a coregistration to the scalp, as mne.coreg.Coregistration.
 *
 * The digitized points of a measurement (head coordinates) are fitted to the scalp of a FreeSurfer subject (MRI
 * surface RAS) as mne.coreg.Coregistration does without scaling: the fiducials first, then an iterative closest
 * point fit of the head shape, EEG and HPI points and the fiducials, with the head shape points far from the scalp
 * omitted. The MRI fiducials come from bem/\<subject\>-fiducials.fif or are estimated through fsaverage
 * (mne.coreg.get_mni_fiducials).
 */

#ifndef FWD_HEAD_TO_MRI_FIT_H
#define FWD_HEAD_TO_MRI_FIT_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/fwd/fwd_global.h>
#include <mne/base/error.h>
#include <mne/core/transform.h>
#include <mne/fwd/bem/bem_surface.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
// mne FORWARD DECLARATIONS
//=============================================================================================================

class DigPointSet;

//=============================================================================================================
/**
 * @brief The kinds of digitized points a HeadToMriFit uses.
 *
 * @since 3.0.0
 */
enum class HeadPointKind
{
    HeadShape, /**< A head shape point (FIFFV_POINT_EXTRA). */
    Lpa,       /**< The left preauricular point (FIFFV_POINT_CARDINAL, ident 1). */
    Nasion,    /**< The nasion (FIFFV_POINT_CARDINAL, ident 2). */
    Rpa,       /**< The right preauricular point (FIFFV_POINT_CARDINAL, ident 3). */
    Eeg,       /**< An EEG electrode (FIFFV_POINT_EEG, the reference included). */
    Hpi        /**< An HPI coil (FIFFV_POINT_HPI). */
};

//=============================================================================================================
/**
 * @brief The relative weights of the points in a fit, as the weights of mne.coreg.Coregistration.fit_icp.
 *
 * @snippet ex_coreg/main.cpp head_to_mri_fit_usage
 *
 * @since 3.0.0
 */
struct HeadToMriWeights
{
    double lpa = 1.0;        /**< Weight of the LPA. */
    double nasion = 10.0;    /**< Weight of the nasion. */
    double rpa = 1.0;        /**< Weight of the RPA. */
    double head_shape = 1.0; /**< Weight of every head shape point; 0 leaves them out. */
    double eeg = 1.0;        /**< Weight of every EEG electrode; 0 leaves them out. */
    double hpi = 1.0;        /**< Weight of every HPI coil; 0 leaves them out. */
};

//=============================================================================================================
/**
 * @brief A digitized point with where the current transform puts it in the MRI and how far it lies from the scalp.
 *
 * @since 3.0.0
 */
struct HeadPoint
{
    HeadPointKind kind = HeadPointKind::HeadShape;  /**< Its kind. */
    int index = 0;                                  /**< Its number among the points of its kind, from 0. */
    Eigen::Vector3d head = Eigen::Vector3d::Zero(); /**< Position in head coordinates, m. */
    Eigen::Vector3d mri = Eigen::Vector3d::Zero();  /**< Position in MRI surface RAS through the transform, m. */
    int nearest = -1;                               /**< The scalp vertex nearest to it. */
    double distance = 0.0;                          /**< Its distance from that vertex, m. */
    bool omitted = false;                           /**< Whether it is a head shape point the fit leaves out. */
};

//=============================================================================================================
/**
 * Fits the head to MRI transform of a coregistration to the scalp of a subject, as mne.coreg.Coregistration does
 * with scaling off.
 *
 * The transform is held as MNE-Python holds it: a rotation (Euler angles about x, y and z, radians) and a
 * translation (m) that map MRI surface RAS to head coordinates, so head = R mri + t and the head to MRI transform is
 * [R^T, -R^T t]. Distances are measured to the nearest vertex of the scalp, as MNE-Python's _DistanceQuery does.
 * fitFiducials() aligns the digitized LPA, nasion and RPA with the MRI fiducials; fitIcp() then iterates the closed
 * form of Horn (1987) over every point and its nearest scalp vertex (the fiducials matched to the nearest vertex or
 * to the MRI fiducials) until a step moves less than 0.2 mm and turns less than 0.2 degrees;
 * omitHeadShapePoints() leaves out the head shape points farther from the scalp than a distance.
 *
 * Copies share the scalp, so a copy is cheap (an undo step).
 *
 * @snippet ex_coreg/main.cpp head_to_mri_fit_usage
 *
 * @since 3.0.0
 */
class FWDSHARED_EXPORT HeadToMriFit
{
public:
    /** @brief What the digitized fiducials are fitted to in fitIcp(). */
    enum class FiducialMatch
    {
        Nearest, /**< The scalp vertex nearest to each (mne's "nearest", the default). */
        Matched  /**< The MRI fiducial of the same name (mne's "matched"). */
    };

    //=========================================================================================================
    /**
     * Makes a fit of the digitized points of a measurement to a scalp, starting from the identity.
     *
     * @param[in] scalp            The vertices of the scalp in MRI surface RAS, m: the high-resolution head of
     *                             find_head_surface().
     * @param[in] digitization     The digitized points in head coordinates: the cardinal points, head shape, EEG and
     *                             HPI points; others are skipped.
     * @param[in] mri_fiducials    The MRI fiducials LPA, nasion and RPA as rows, MRI surface RAS in m.
     *
     * @return The fit, or why there is none: InvalidArgument for an empty scalp, a point in another frame than the
     *         head frame or a missing cardinal point.
     *
     * @since 3.0.0
     */
    static Expected<HeadToMriFit> create(const Eigen::MatrixX3d& scalp, const DigPointSet& digitization, const Eigen::Matrix3d& mri_fiducials);

    //=========================================================================================================
    /** @return The scalp vertices, MRI surface RAS in m. @since 3.0.0 */
    const Eigen::MatrixX3d& scalp() const;

    /** @return The MRI fiducials LPA, nasion and RPA as rows, MRI surface RAS in m. @since 3.0.0 */
    const Eigen::Matrix3d& mriFiducials() const
    {
        return m_mriFiducials;
    }

    /** @param[in] fiducials  The MRI fiducials LPA, nasion and RPA as rows, MRI surface RAS in m. @since 3.0.0 */
    void setMriFiducials(const Eigen::Matrix3d& fiducials)
    {
        m_mriFiducials = fiducials;
    }

    /** @return The digitized LPA, nasion and RPA as rows, head coordinates in m. @since 3.0.0 */
    const Eigen::Matrix3d& headFiducials() const
    {
        return m_headFiducials;
    }

    /** @return What fitIcp() fits the digitized fiducials to. @since 3.0.0 */
    FiducialMatch fiducialMatch() const
    {
        return m_match;
    }

    /** @param[in] match  What fitIcp() fits the digitized fiducials to. @since 3.0.0 */
    void setFiducialMatch(FiducialMatch match)
    {
        m_match = match;
    }

    /** @return The weights of the last fit; distances() measures the points they include. @since 3.0.0 */
    const HeadToMriWeights& weights() const
    {
        return m_weights;
    }

    //=========================================================================================================
    /** @return The rotation of MRI to head coordinates: Euler angles about x, y and z in radians. @since 3.0.0 */
    const Eigen::Vector3d& rotation() const
    {
        return m_rotation;
    }

    /** @return The translation of MRI to head coordinates, m. @since 3.0.0 */
    const Eigen::Vector3d& translation() const
    {
        return m_translation;
    }

    /**
     * Sets the transform by its parameters, as Coregistration.set_rotation and set_translation.
     *
     * @param[in] rotation      Euler angles about x, y and z in radians (MRI to head).
     * @param[in] translation   Translation in m (MRI to head).
     *
     * @since 3.0.0
     */
    void setParameters(const Eigen::Vector3d& rotation, const Eigen::Vector3d& translation);

    /**
     * Sets the transform from a head to MRI transform, e.g. one read from a -trans.fif.
     *
     * @param[in] head_to_mri   A rigid transform from head coordinates to MRI surface RAS.
     *
     * @since 3.0.0
     */
    void setHeadToMri(const Eigen::Matrix4d& head_to_mri);

    /** @return The head to MRI transform, [R^T, -R^T t]. @since 3.0.0 */
    Eigen::Matrix4d headToMri() const;

    /** @return The head to MRI transform with its inverse, from FIFFV_COORD_HEAD to FIFFV_COORD_MRI. @since 3.0.0 */
    Transform headToMriTransform() const;

    //=========================================================================================================
    /**
     * Fits the transform to the three fiducials, as Coregistration.fit_fiducials: the weighted closed form of Horn
     * (1987) maps the MRI fiducials onto the digitized ones.
     *
     * @param[in] lpa       Weight of the LPA.
     * @param[in] nasion    Weight of the nasion.
     * @param[in] rpa       Weight of the RPA.
     *
     * @since 3.0.0
     */
    void fitFiducials(double lpa = 1.0, double nasion = 10.0, double rpa = 1.0);

    /**
     * Fits the transform to the head shape, as Coregistration.fit_icp: every iteration fits the points to their
     * nearest scalp vertices (the fiducials as fiducialMatch() says) and stops once a step moves at most 0.2 mm and
     * turns at most 0.2 degrees.
     *
     * @param[in] iterations    The most iterations.
     * @param[in] weights       The weights of the points.
     * @param[in] progress      Called after every iteration with its number (from 1) and @p iterations; returning
     *                          false stops the fit there. Empty for none.
     *
     * @return The iterations done.
     *
     * @since 3.0.0
     */
    int fitIcp(int iterations = 20, const HeadToMriWeights& weights = {}, const std::function<bool(int iteration, int iterations)>& progress = {});

    /**
     * Leaves out the head shape points farther from the scalp than a distance, as
     * Coregistration.omit_head_shape_points: every head shape point is measured again, so a larger distance brings
     * points back.
     *
     * @param[in] distance  The distance in m; 0 or less changes nothing.
     *
     * @return The head shape points left out.
     *
     * @since 3.0.0
     */
    int omitHeadShapePoints(double distance);

    /** Takes every head shape point into the fit again. @since 3.0.0 */
    void includeAllHeadShapePoints();

    /** @return The head shape points left out, by their number among the head shape points. @since 3.0.0 */
    std::vector<int> omittedHeadShapePoints() const;

    /**
     * Leaves out exactly these head shape points, e.g. those of a saved session.
     *
     * @param[in] indices   Numbers among the head shape points; others are ignored.
     *
     * @since 3.0.0
     */
    void setOmittedHeadShapePoints(const std::vector<int>& indices);

    /** Resets the transform to the identity and takes every head shape point again, as Coregistration.reset. @since 3.0.0 */
    void reset();

    //=========================================================================================================
    /** @return Every digitized point: the head shape points (those left out marked), LPA, nasion, RPA, the EEG and HPI points, each with where it lies in the MRI and its distance from the scalp. @since 3.0.0 */
    std::vector<HeadPoint> points() const;

    /**
     * @return The distances of the points to the scalp, m, as Coregistration.compute_dig_mri_distances: the head shape
     *         points kept, the LPA, nasion and RPA, the EEG and the HPI points (those whose weight is not 0).
     *
     * @since 3.0.0
     */
    Eigen::VectorXd distances() const;

    /** @return The distances of the digitized LPA, nasion and RPA from the MRI fiducials through the transform, m. @since 3.0.0 */
    Eigen::Vector3d fiducialDistances() const;

    /**
     * @param[in] points   Positions in MRI surface RAS as rows, m.
     *
     * @return The distance of each to the nearest scalp vertex, m; e.g. how far the MRI fiducials lie off the scalp.
     *
     * @since 3.0.0
     */
    Eigen::VectorXd scalpDistances(const Eigen::MatrixX3d& points) const;

    /** @return The number of head shape points. @since 3.0.0 */
    int headShapeCount() const
    {
        return static_cast<int>(m_headShape.rows());
    }

    /** @return The number of head shape points left out. @since 3.0.0 */
    int omittedCount() const;

    /** @return The number of EEG and of HPI points. @since 3.0.0 */
    std::array<int, 2> eegHpiCount() const
    {
        return {static_cast<int>(m_eeg.rows()), static_cast<int>(m_hpi.rows())};
    }

private:
    class Scalp;

    HeadToMriFit() = default;

    struct Pairs
    {
        Eigen::MatrixX3d head;
        Eigen::MatrixX3d mri;
        Eigen::VectorXd weights;
    };

    Pairs pairs() const;
    void setParametersTracked(const Eigen::Vector3d& rotation, const Eigen::Vector3d& translation);
    Eigen::MatrixX3d keptHeadShape() const;

    std::shared_ptr<const Scalp> m_scalp;
    Eigen::MatrixX3d m_headShape;
    Eigen::MatrixX3d m_eeg;
    Eigen::MatrixX3d m_hpi;
    Eigen::Matrix3d m_headFiducials = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d m_mriFiducials = Eigen::Matrix3d::Zero();
    std::vector<bool> m_kept;
    HeadToMriWeights m_weights;
    FiducialMatch m_match = FiducialMatch::Nearest;
    Eigen::Vector3d m_rotation = Eigen::Vector3d::Zero();
    Eigen::Vector3d m_translation = Eigen::Vector3d::Zero();
    Eigen::Vector3d m_lastRotation = Eigen::Vector3d::Zero();
    Eigen::Vector3d m_lastTranslation = Eigen::Vector3d::Zero();
};

//=============================================================================================================
/**
 * Finds the head surface of a subject as MNE-Python's coregistration does: the high-resolution one is
 * bem/\<subject\>-head-dense.fif, surf/lh.seghead or surf/lh.smseghead, the low-resolution one bem/outer_skin.surf,
 * bem/\<subject\>-head-sparse.fif or bem/\<subject\>-head.fif, the first that exists.
 *
 * @param[in] subjects_dir      SUBJECTS_DIR.
 * @param[in] subject           The subject.
 * @param[in] high_resolution   Whether the high-resolution head is looked for.
 *
 * @return The file; empty if there is none.
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT std::filesystem::path find_head_surface(const std::filesystem::path& subjects_dir, const std::string& subject, bool high_resolution);

//=============================================================================================================
/**
 * Reads a head surface: the head surface of a BEM file (.fif), or a FreeSurfer surface in mm (lh.seghead,
 * outer_skin.surf), as a BEM surface of the head (id 4) in MRI surface RAS, m.
 *
 * @param[in] path  The file.
 *
 * @return The surface, or why it cannot be read (NotFound, Format, or InvalidArgument for a BEM file whose head is
 *         not in MRI coordinates).
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT Expected<BEMSurface> read_head_surface(const std::filesystem::path& path);

//=============================================================================================================
/**
 * Reads the vertices of a head surface for a HeadToMriFit as MNE-Python's coregistration reads them: a FreeSurfer
 * surface's millimetres in double precision times 1e-3, a BEM file's stored metres.
 *
 * @param[in] path  The file of find_head_surface().
 *
 * @return The vertices in MRI surface RAS, m; or why they cannot be read.
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT Expected<Eigen::MatrixX3d> read_scalp_vertices(const std::filesystem::path& path);

//=============================================================================================================
/**
 * @param[in] subjects_dir  SUBJECTS_DIR.
 * @param[in] subject       The subject.
 *
 * @return The MRI fiducials file of a subject as MNE-Python's "auto" finds it: bem/\<subject\>-fiducials.fif, else
 *         the first bem/\*-fiducials.fif; empty if there is none.
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT std::filesystem::path find_mri_fiducials(const std::filesystem::path& subjects_dir, const std::string& subject);

//=============================================================================================================
/**
 * Reads MRI fiducials, as mne.io.read_fiducials.
 *
 * @param[in] path  A fiducials file (FIFFB_ISOTRAK with the cardinal points in MRI coordinates).
 *
 * @return LPA, nasion and RPA as rows, MRI surface RAS in m; or why not: InvalidArgument if a cardinal point is
 *         missing or the points are not in MRI coordinates.
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT Expected<Eigen::Matrix3d> read_mri_fiducials(const std::filesystem::path& path);

//=============================================================================================================
/**
 * Writes MRI fiducials, as mne.io.write_fiducials with coord_frame "mri".
 *
 * @param[in] path          The file, e.g. bem/\<subject\>-fiducials.fif.
 * @param[in] fiducials     LPA, nasion and RPA as rows, MRI surface RAS in m.
 *
 * @return Nothing, or why it was not written.
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT Expected<void> write_mri_fiducials(const std::filesystem::path& path, const Eigen::Matrix3d& fiducials);

//=============================================================================================================
/**
 * Estimates the MRI fiducials of a subject through fsaverage, as mne.coreg.get_mni_fiducials: the fiducials of
 * fsaverage (MNI305) mapped by the inverse of the subject's MRI to MNI transform (mri/transforms/talairach.xfm and
 * the scanner RAS of mri/orig.mgz, else mri/T1.mgz).
 *
 * @param[in] subjects_dir  SUBJECTS_DIR.
 * @param[in] subject       The subject.
 *
 * @return LPA, nasion and RPA as rows, MRI surface RAS in m; or why not (NotFound without the transform or volume).
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT Expected<Eigen::Matrix3d> estimate_mri_fiducials(const std::filesystem::path& subjects_dir, const std::string& subject);

//=============================================================================================================
/**
 * Reads the MRI to MNI Talairach transform of a subject as mne.read_talxfm: MRI surface RAS to the scanner RAS of
 * mri/orig.mgz (else mri/T1.mgz) by its header, then to MNI Talairach (MNI305) by mri/transforms/talairach.xfm.
 *
 * @param[in] subjects_dir  SUBJECTS_DIR.
 * @param[in] subject       The subject.
 *
 * @return The transform, metres to metres; or why not (NotFound without the transform or volume).
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT Expected<Eigen::Matrix4d> read_mri_to_mni(const std::filesystem::path& subjects_dir, const std::string& subject);

//=============================================================================================================
/**
 * Estimates the rigid part of the MRI to MNI Talairach transform of a subject as MNE-Python's _estimate_talxfm_rigid:
 * a translation, rotation and three scalings fitted by least squares to the MNI origin, unit axes and half unit axes
 * mapped into the MRI, without the scalings. mne.viz.Brain aligns its views (lateral, dorsal, ...) with it, so they
 * look at the anatomy of a head tilted in the scanner from the same side as at any other.
 *
 * @param[in] subjects_dir  SUBJECTS_DIR.
 * @param[in] subject       The subject.
 *
 * @return The rigid transform, MRI surface RAS to the Talairach-aligned axes, metres; or why not (as read_mri_to_mni()).
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT Expected<Eigen::Matrix4d> estimate_talairach_rigid(const std::filesystem::path& subjects_dir, const std::string& subject);

} // namespace mne

#endif // FWD_HEAD_TO_MRI_FIT_H
