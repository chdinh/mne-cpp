//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     simulate.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Simulation utilities for source estimates and evoked data.
 *
 * Provides functions equivalent to MNE-Python's mne.simulation module:
 *   - simulate_stc(): create synthetic source time courses
 *   - simulate_evoked(): generate synthetic evoked data from forward model
 *
 * @snippet ex_dsp_analysis/main.cpp simulate_stc_usage
 */

#ifndef SIMULATE_DSP_H
#define SIMULATE_DSP_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "dsp_global.h"

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <vector>

//=============================================================================================================
// FORWARD DECLARATIONS
//=============================================================================================================

namespace mne
{
class SourceEstimate;
class VertexIndex;
}
namespace mne
{
class Evoked;
class Info;
class Covariance;
}
namespace mne
{
class Forward;
}

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief Parameters for source time course simulation.
 *
 * @snippet ex_dsp_analysis/main.cpp simulate_stc_usage
 */
struct DSPSHARED_EXPORT SimulateSTCParams
{
    float sfreq = 1000.0f; /**< Sampling frequency (Hz). */
    float tmin = 0.0f;     /**< Start time (seconds). */
    float duration = 0.5f; /**< Duration (seconds). */
    int seed = 42;         /**< Random seed for reproducibility. */
};

//=============================================================================================================
/**
 * @brief Create a synthetic source time course.
 *
 * Generates an SourceEstimate with Gaussian-envelope waveforms at
 * specified source vertices. Each active source has a Gaussian
 * temporal profile centered at different times.
 *
 * The vertices are given per source space (left, then right hemisphere, as mne.SourceEstimate.vertices): a vertex
 * number names a vertex of its own hemisphere only, so the same number in both hemispheres stays two sources.
 *
 * @param[in] activeVertices  Vertices of the active sources, per source space of @p allVertices.
 * @param[in] allVertices     Vertices of each source space, e.g. SourceSpaces::get_vertno() (since 3.0.0 one list
 *                            per source space; before, one list of all vertices).
 * @param[in] params          Simulation parameters (sfreq, tmin, duration).
 *
 * @return Simulated source estimate, one row per vertex of @p allVertices with nVerticesLh set for two hemispheres;
 *         empty if an active vertex is not in its source space.
 */
DSPSHARED_EXPORT mne::SourceEstimate simulate_stc(
    const std::vector<std::vector<mne::VertexIndex>>& activeVertices,
    const std::vector<std::vector<mne::VertexIndex>>& allVertices,
    const SimulateSTCParams& params = SimulateSTCParams());

//=============================================================================================================
/**
 * @brief Create a synthetic source time course from custom waveforms.
 *
 * The vertices are given per source space (left, then right hemisphere, as mne.SourceEstimate.vertices): a vertex
 * number names a vertex of its own hemisphere only.
 *
 * @param[in] waveforms       Waveform data (n_active_sources x n_times), one row per active vertex in the order of
 *                            @p activeVertices, hemisphere after hemisphere.
 * @param[in] activeVertices  Vertices of the active sources, per source space of @p allVertices.
 * @param[in] allVertices     Vertices of each source space, e.g. SourceSpaces::get_vertno() (since 3.0.0 one list
 *                            per source space; before, one list of all vertices).
 * @param[in] tmin            Start time (s).
 * @param[in] tstep           Time step (s).
 *
 * @return Simulated source estimate with zeros at inactive vertices and nVerticesLh set for two hemispheres; empty
 *         if an active vertex is not in its source space.
 */
DSPSHARED_EXPORT mne::SourceEstimate simulate_stc_from_waveforms(
    const Eigen::MatrixXd& waveforms,
    const std::vector<std::vector<mne::VertexIndex>>& activeVertices,
    const std::vector<std::vector<mne::VertexIndex>>& allVertices,
    float tmin = 0.0f,
    float tstep = 0.001f);

//=============================================================================================================
/**
 * @brief Simulate evoked data from a source estimate and forward model.
 *
 * Projects the source estimate with mne::apply_forward and optionally adds noise from a noise
 * covariance. As in MNE-Python the noise follows the prepared covariance (SSP applied, MEG and EEG
 * decomposed separately), so MEG and EEG noise are independent.
 *
 * Equivalent to MNE-Python's mne.simulation.simulate_evoked().
 *
 * @param[in] fwd         Forward solution (gain matrix).
 * @param[in] stc         Source time course.
 * @param[in] info        Measurement info (for output channel info).
 * @param[in] noiseCov    Noise covariance for additive noise (optional).
 * @param[in] nave        Number of averages (noise scaled by 1/sqrt(nave)).
 * @param[in] seed        Random seed for noise generation.
 *
 * @return Simulated evoked data.
 */
DSPSHARED_EXPORT mne::Evoked simulate_evoked(
    const mne::Forward& fwd,
    const mne::SourceEstimate& stc,
    const mne::Info& info,
    const mne::Covariance& noiseCov,
    int nave = 1,
    int seed = 42);

//=============================================================================================================
/**
 * @brief Simulate evoked data without noise.
 *
 * Projects the source estimate through the forward model (no noise added); mne::apply_forward.
 *
 * @param[in] fwd         Forward solution.
 * @param[in] stc         Source time course.
 * @param[in] info        Measurement info.
 *
 * @return Simulated noiseless evoked data.
 */
DSPSHARED_EXPORT mne::Evoked simulate_evoked_noiseless(
    const mne::Forward& fwd,
    const mne::SourceEstimate& stc,
    const mne::Info& info);

} // namespace mne

#endif // SIMULATE_DSP_H
