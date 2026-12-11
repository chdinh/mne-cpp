//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     analyze_results.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The Labels, Morph and Movie steps of MNE Analyze: the files they write and the frames of a movie.
 */

#ifndef MNE_ANALYZE_RESULTS_H
#define MNE_ANALYZE_RESULTS_H

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <string>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @param[in] text  A name, e.g. the condition "Left Auditory".
 *
 * @return It for a file name: lower case, letters and digits, other characters as single "_": "left_auditory".
 *
 * @since 3.0.0
 */
std::string analyze_file_slug(const std::string& text);

//=============================================================================================================
/**
 * @param[in] evoked        The evoked responses the estimate was computed from.
 * @param[in] method        The method, e.g. "dSPM".
 * @param[in] condition     The condition, e.g. "Left Auditory".
 * @param[in] subject_to    The subject morphed to, e.g. "fsaverage".
 *
 * @return The base of the morphed estimate's files next to the evoked responses, as stc.save names them:
 *         <stem>-dspm-left_auditory-fsaverage (written as -lh.stc and -rh.stc).
 *
 * @since 3.0.0
 */
std::filesystem::path analyze_morph_file(const std::filesystem::path& evoked, const std::string& method, const std::string& condition, const std::string& subject_to);

//=============================================================================================================
/**
 * The samples of a movie of an estimate: one frame every @p step seconds from @p tmin to @p tmax, each the sample
 * nearest to its time (no interpolation between samples).
 *
 * @param[in] times     The times of the estimate's samples, s.
 * @param[in] tmin      The time of the first frame, s.
 * @param[in] tmax      The time of the last frame, s.
 * @param[in] step      The time between frames, s; at most one frame per sample.
 *
 * @return The samples of the frames, in order, without repeats; empty if the window holds no sample.
 *
 * @since 3.0.0
 */
std::vector<Eigen::Index> analyze_movie_samples(const Eigen::RowVectorXf& times, double tmin, double tmax, double step);

} // namespace mne

#endif // MNE_ANALYZE_RESULTS_H
