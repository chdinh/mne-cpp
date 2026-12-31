//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     analyze_ubm_probe.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Analyze commands for supplied embeddings and offline decoding from local EEG or MEG recordings.
 */

#ifndef MNE_ANALYZE_UBM_PROBE_H
#define MNE_ANALYZE_UBM_PROBE_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/engine/engine.h>

namespace mne
{
namespace viz
{
struct ComputePlan;
}

/** @return The stateless analyze.ubm.probe command, including its input and result schemas. @since 3.0.0 */
CommandEntry analyze_ubm_probe_command();

/** @return The offline analyze.ubm.decode command for disjoint spans of one recording. @since 3.0.0 */
CommandEntry analyze_ubm_decode_command();

/**
 * @brief Prepare a recording decode off the window thread. Only the commit writes the probe.
 * @param[in] params Validated parameters of analyze.ubm.decode.
 * @return Computation and commit for a single invocation.
 * @since 3.0.0
 */
viz::ComputePlan analyze_ubm_decode_plan(const JSONObject& params);
} // namespace mne

#endif // MNE_ANALYZE_UBM_PROBE_H
