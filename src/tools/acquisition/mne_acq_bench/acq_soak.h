//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     acq_soak.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Soak runs of mne_acq_bench: sources opened by URI at their nominal rate, checked sample by sample.
 *
 * Each run opens a source at its nominal rate and checks the delivered frames against a reference.
 * synthetic:// uses an unpaced session of the same seed. fiff:// uses the original file. lsl:// uses
 * an in-process outlet whose payload carries the sample index. brainflow://-1 uses the software board,
 * checks every package counter and requires finite samples and ordered UTC timestamps.
 *
 * The lossless reader must receive contiguous indices except where it reports lost samples. Delivered
 * plus lost samples must match the committed count. Gap runs stall the reader for one ring plus a known
 * gap and require exactly that loss in one discontinuity. Gap runs omit the rate test while stalled.
 */

#ifndef MNE_ACQ_BENCH_ACQ_SOAK_H
#define MNE_ACQ_BENCH_ACQ_SOAK_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace acqbench
{

//=============================================================================================================
/**
 * What the soak runs and for how long.
 *
 * @since 3.0.0
 */
struct SoakSettings
{
    std::vector<std::string> sources; /**< Selected sources in order. Amplifier simulators require profile mode. */
    double seconds = 10.0;            /**< Duration of each run. */
    std::uint64_t gap = 0;            /**< Samples to drop on purpose in each run (gap runs); 0 = none. */
    double minRate = 0.98;            /**< Soak runs: least committed samples per second, as a fraction of the nominal rate; 0 = not checked. */
    bool profile = false;             /**< After a clean soak, profile the paced backend alone. */
    std::string fiffPath;             /**< Raw FIFF file of the fiff:// runs, replayed in a loop. */
};

//=============================================================================================================
/**
 * The counts of one soak run and what it violated.
 *
 * @since 3.0.0
 */
struct SoakResult
{
    std::string source;                  /**< A soak source or amplifier simulator name. */
    std::string backendVersion;          /**< Version reported by the runtime library, when present. */
    std::string uri;                     /**< URI the run opened. */
    bool gapRun = false;                 /**< Whether samples were dropped on purpose. */
    std::size_t channels = 0;            /**< Channels of the stream. */
    double nominalRate = 0.0;            /**< Nominal samples per second and channel. */
    double rate = 0.0;                   /**< Committed samples per second and channel, over the run. */
    double seconds = 0.0;                /**< Duration of the run. */
    std::uint64_t committed = 0;         /**< Samples the source committed. */
    std::uint64_t samples = 0;           /**< Samples the reader delivered. */
    std::uint64_t blocks = 0;            /**< Views the reader acquired. */
    std::uint64_t lost = 0;              /**< Samples missing from the delivered sequence (lsl: from the payload index). */
    std::uint64_t reported = 0;          /**< Samples the reader reported as lost. */
    std::uint64_t upstream = 0;          /**< lsl: samples pushed to the outlet that never became stream samples (lsl:// does not report them). */
    std::uint64_t gaps = 0;              /**< Discontinuities: views whose first sample index skipped samples. */
    std::uint64_t skippedByIndex = 0;    /**< Samples skipped by the sample index at the discontinuities. */
    std::uint64_t requestedGap = 0;      /**< Samples the gap run was asked to drop. */
    std::uint64_t injected = 0;          /**< Samples the gap run dropped, as the held producer overwrote them (synthetic, fiff: the request in whole blocks). */
    std::uint64_t mismatched = 0;        /**< Delivered samples whose data differ from the reference. */
    std::uint64_t overruns = 0;          /**< Views overwritten while they were held. */
    std::vector<std::string> warnings;   /**< Nonfatal device diagnostics, without the input path. */
    mne::JSONObject backend;             /**< Optional measured second pass without the oracle. */
    std::vector<std::string> violations; /**< Every failed check, empty if the run passed. */

    /** @return Samples missing from the sequence that the reader did not report (negative: over-reported). */
    [[nodiscard]] std::int64_t unreported() const noexcept
    {
        return static_cast<std::int64_t>(lost) - static_cast<std::int64_t>(reported);
    }
};

//=============================================================================================================
/**
 * @param[in] source   A soak source or amplifier simulator name.
 *
 * @param[in] profile  Allow the fixed software-only amplifier sessions of --backend.
 *
 * @return Empty if this build can soak @p source, else why not.
 *
 * @since 3.0.0
 */
std::string soakUnavailable(std::string_view source, bool profile = false);

//=============================================================================================================
/**
 * Runs every source of @p settings once, one after the other.
 *
 * @param[in] settings   Sources, duration, gap and FIFF file.
 *
 * @return One result per source, in the order of SoakSettings::sources.
 *
 * @since 3.0.0
 */
std::vector<SoakResult> runSoak(const SoakSettings& settings);

//=============================================================================================================
/**
 * @param[in] result   A soak run.
 *
 * @return The run as a JSON object (source, uri, samples, blocks, lost, reported, unreported, gaps, ...).
 *
 * @since 3.0.0
 */
mne::JSONObject soakJson(const SoakResult& result);

} // namespace acqbench

#endif // MNE_ACQ_BENCH_ACQ_SOAK_H
