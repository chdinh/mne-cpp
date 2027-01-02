//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2027 MNE-CPP Authors
 *
 * @file     analyze_ubm_crossvalidation.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    How well the events of a recording can be told apart with the Universal Brain Model (T20.8).
 */

#ifndef MNE_ANALYZE_UBM_CROSSVALIDATION_H
#define MNE_ANALYZE_UBM_CROSSVALIDATION_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/engine/engine.h>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{
namespace viz
{
struct ComputePlan;
}

/** @return The command analyze.ubm.crossvalidate: the protocol of the eeg_meg_decoding tutorial. @since 3.0.0 */
CommandEntry analyze_ubm_crossvalidate_command();

/**
 * @param[in] params   Validated parameters of analyze.ubm.crossvalidate.
 * @return The computation off the window's thread; its commit returns the report and changes nothing.
 * @since 3.0.0
 */
viz::ComputePlan analyze_ubm_crossvalidate_plan(const JSONObject& params);
} // namespace mne

#endif // MNE_ANALYZE_UBM_CROSSVALIDATION_H
