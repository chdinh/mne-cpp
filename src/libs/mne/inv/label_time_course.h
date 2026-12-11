//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     label_time_course.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    ROI-level aggregation of vertex-wise source estimates — the C++ peer of MNE-Python's @c extract_label_time_course.
 *
 * @ref mne::LabelTimeCourse provides the modes of mne-python's
 * @c extract_label_time_course — @c mean, @c mean_flip, @c pca_flip, @c max
 * and @c auto — to collapse a per-vertex @ref mne::SourceEstimate into one
 * time-course per FreeSurfer label. The sign flips come from the source
 * normals of the label as in @c mne.label_sign_flip, so that averaging
 * signed estimates on the folded cortex does not cancel. The output matrix
 * is @c (n_labels × n_times).
 */

#ifndef INV_LABEL_TIME_COURSE_H
#define INV_LABEL_TIME_COURSE_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "inv_global.h"
#include "source_estimate.h"

#include <mne/base/error.h>
#include <mne/fs/label.h>
#include <mne/fwd/source_space/source_spaces.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <string_view>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief Extract ROI-level time courses from vertex-level source estimates.
 *
 * The modes of MNE-Python's `extract_label_time_course()` for an estimate of the two cortical hemispheres of a source
 * space:
 * - **mean**: the average over the sources of the label.
 * - **mean_flip**: the average with the sign of every source whose normal points against the dominant normal of the
 *   label flipped (mne.label_sign_flip).
 * - **pca_flip**: the first right singular vector of the label's data, its sign by the flip of mean_flip and scaled
 *   by the norm of the singular values over the square root of the number of sources.
 * - **max**: the largest absolute value at each time.
 * - **auto**: mean_flip.
 *
 * @snippet ex_inv_api/main.cpp inv_label_time_course_usage
 */
class INVSHARED_EXPORT LabelTimeCourse
{
public:
    //=========================================================================================================
    /**
     * Extract label time courses from a source estimate, as mne.extract_label_time_course(stc, labels, src, mode,
     * allow_empty).
     *
     * @param[in] stc              Source estimate whose rows are the sources of @p src, its first hemisphere first.
     * @param[in] labels           Labels of the subject of @p src.
     * @param[in] src              The source spaces of the estimate (of the inverse operator or forward solution): its
     *                             normals give the flips.
     * @param[in] sMode            "mean", "mean_flip", "pca_flip", "max" or "auto".
     * @param[in] bAllowEmpty      If true, a label without a source of the estimate gives a row of zeros; if false, it is
     *                             an error.
     *
     * @return The time courses, one row per label (n_labels x n_times); InvalidArgument for an unknown mode, an
     *         estimate whose rows are not the sources of @p src, or an empty label not allowed.
     *
     * @since 3.0.0
     */
    static mne::Expected<Eigen::MatrixXd> extract(const SourceEstimate& stc,
                                                  const std::vector<mne::Label>& labels,
                                                  const mne::SourceSpaces& src,
                                                  std::string_view sMode = "auto",
                                                  bool bAllowEmpty = false);

    //=========================================================================================================
    /**
     * The sign flip of the sources of a label, as mne.label_sign_flip: +1 for a source whose normal points along the
     * first right singular vector of the normals of the label's sources (oriented outward, to the side of their
     * mean), -1 otherwise.
     *
     * @param[in] label     A label of one hemisphere.
     * @param[in] src       The source spaces; the sources of the label are those of its hemisphere inside it.
     *
     * @return One sign per source of the label, in the order of the vertices of the source space; empty if the label
     *         holds none.
     *
     * @since 3.0.0
     */
    static Eigen::VectorXd signFlip(const mne::Label& label, const mne::SourceSpaces& src);
};

} // namespace mne

#endif // INV_LABEL_TIME_COURSE_H
