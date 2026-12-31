//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     brainflow_stream.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    BrainFlow's rows as an acquisition stream.
 *
 * A BrainFlow board delivers samples of num_rows doubles: EEG and other channels in the board's units
 * (microvolts for ExG), a package counter, the timestamp in seconds since 1970 and a marker. Its streamer sends
 * them to a UDP address as datagrams of whole samples, double after double in the sender's byte order
 * (mne::BrainFlowStreamer).
 */

#ifndef BRAINFLOW_STREAM_H
#define BRAINFLOW_STREAM_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "brainflow_library.h"
#include <mne/acq/acq_global.h>
#include "../../sample_stream.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne::detail
//=============================================================================================================

namespace mne::detail
{

ACQ_STD_MEMBERS_BEGIN

/**
 * @param[in] board   A BrainFlow board id or name, e.g. -1 or "synthetic".
 * @return The board's id and description from the table generated from BrainFlow, nullopt for a board it does not
 *         hold.
 */
ACQSHARED_EXPORT std::optional<std::pair<int, BrainFlowDescription>> builtin_brainflow_board(std::string_view board);

/**
 * @param[in] board   A BrainFlow board id or name.
 * @return The board's id and description: from the generated table, else from BrainFlow if it is installed.
 */
ACQSHARED_EXPORT StreamExpected<std::pair<int, BrainFlowDescription>> brainflow_board(std::string_view board);

/**
 * @param[in] timeout   Maximum wait for the local Python package lookup.
 * @return Candidate BoardController locations from MNE_CPP_BRAINFLOW_LIB, the Python package and system paths.
 */
std::vector<std::string> brainflow_library_candidates(std::chrono::milliseconds timeout = std::chrono::seconds(5));

/**
 * @param[in] description   The board.
 * @param[in] sourceId      The stream's source id.
 * @return The stream of the board: a double channel per row, ExG in volts.
 */
StreamInfo brainflow_stream_info(const BrainFlowDescription& description, std::string sourceId);

/** Writes samples of BrainFlow's rows into an input stream, with the marker row as events and the timestamp row as clock. */
class BrainFlowRowWriter
{
public:
    BrainFlowRowWriter() = default;
    BrainFlowRowWriter(StreamWriter& writer, const BrainFlowDescription& description);

    /** Make the original UTC epoch of a file available before a recorder opens its output.
     * @param[in] first First sample in BrainFlow row order, including its UTC timestamp in seconds.
     */
    void anchorFile(const double* first)
    {
        if (m_timestamp_row) {
            publishClock(0, first[*m_timestamp_row]);
        }
    }

    /** Anchors the clock at the next write, as after a start. */
    void restart() noexcept
    {
        m_clocked = false;
    }

    /** Ends the stream after the samples written. */
    void finish() noexcept
    {
        m_writer->finish();
    }

    /**
     * Writes @p samples samples; row r of sample s is data[s * sampleStride + r * rowStride].
     * If a gating reader leaves less space than a batch, publish the prefix that fits. This lets a
     * reader waiting for a full ring advance even when the gate falls inside a board packet.
     *
     * @param[in] data           The samples.
     * @param[in] samples        Samples to write.
     * @param[in] sampleStride   Doubles from a sample to the next.
     * @param[in] rowStride      Doubles from a row to the next.
     * @param[in] stopping       Whether to give up waiting for space.
     * @return Success, DeviceStopped if @p stopping became true while waiting, or the writer's error.
     */
    template<typename Stopping>
    StreamError write(const double* data, std::size_t samples, std::size_t sampleStride, std::size_t rowStride, Stopping stopping)
    {
        std::size_t done = 0;
        while (done < samples) {
            if (stopping())
                return StreamError(StreamErrorCode::DeviceStopped);
            std::size_t count = samples - done;
            auto view = m_writer->beginWrite(count, std::chrono::milliseconds(2));
            if (!view && view.error() == StreamErrorCode::Timeout) {
                count = std::min(count, m_writer->space());
                if (count == 0)
                    continue;
                view = m_writer->beginWrite(count, std::chrono::nanoseconds::zero());
            }
            if (!view) {
                if (view.error() == StreamErrorCode::Timeout)
                    continue;
                return view.error();
            }
            if (auto error = commit(*view, data + done * sampleStride, count, sampleStride, rowStride); !error.ok())
                return error;
            done += count;
        }
        return {};
    }

private:
    StreamError commit(const SampleBlockWriter& view, const double* data, std::size_t samples, std::size_t sampleStride, std::size_t rowStride);
    void publishClock(std::uint64_t sample, double timestamp);

    StreamWriter* m_writer = nullptr;
    std::size_t m_rows = 0;
    double m_sfreq = 0.0;
    std::optional<std::size_t> m_timestamp_row;
    std::optional<std::size_t> m_marker_row;
    bool m_clocked = false;
    std::chrono::steady_clock::time_point m_last_clock;
};

ACQ_STD_MEMBERS_END

} // namespace mne::detail

#endif // BRAINFLOW_STREAM_H
