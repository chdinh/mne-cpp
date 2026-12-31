//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_alpha.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Scan's single-channel EEG alpha feedback sink.
 */

#ifndef MNE_SCAN_ALPHA_H
#define MNE_SCAN_ALPHA_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <atomic>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>

namespace mne
{
class NodeRegistry;

using ScanAlphaTicks = std::uint64_t (*)() noexcept MNE_NONBLOCKING;

/**
 * Register alpha_feedback in a Scan session. The session owns runEnded for the lifetime of its nodes.
 * The cycle counter expires decisions on a stalled stream; it never determines their sample stamps.
 * @since 3.0.0
 */
void register_scan_alpha(NodeRegistry& nodes, const std::atomic<bool>& runEnded, ScanAlphaTicks ticks = CycleClock::now);


/**
 * Replay calibrated EEG samples offline, retaining all clean hops and immediate blanks.
 * @param[in] volts Selected contiguous EEG channel in volts.
 * @param[in] first Absolute recording index of the first sample.
 * @param[in] rate Nominal sampling rate in Hz.
 * @param[in] baseline "frozen" for the first four or "sliding" for the last four eligible clean powers.
 * @return Recorded powers and scores, or an error if no complete window or too many updates.
 * @since 3.0.0
 */
[[nodiscard]] std::expected<JSONObject, std::string> scan_alpha_series(std::span<const double> volts, std::int64_t first, double rate, std::string_view baseline = "frozen");
} // namespace mne

#endif // MNE_SCAN_ALPHA_H
