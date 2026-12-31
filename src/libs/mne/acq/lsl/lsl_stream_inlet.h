//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     lsl_stream_inlet.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     March 2026
 * @brief    Declares LSLStreamInlet, the client side of an LSL connection that pulls multichannel sample chunks from a remote outlet.
 *
 * A @ref mne::LSLStreamInlet is constructed from a resolved
 * @ref mne::LSLStreamInfo (typically obtained via
 * @ref mne::resolve_streams) and represents a one-way TCP
 * connection to the corresponding outlet, of this library or of
 * liblsl, speaking liblsl's data protocol 1.10. The class wraps the
 * TCP connection (mne_network's @c TCPSocket) and the sample decoding behind a
 * PIMPL so that the public header pulls in no socket headers.
 *
 * The data path is intentionally chunked rather than
 * sample-at-a-time: @ref mne::LSLStreamInlet::samples_available "samples_available" drains pending bytes off
 * the socket in a non-blocking pass and @ref mne::LSLStreamInlet::pull_chunk "pull_chunk" returns
 * every fully-received multichannel sample in one call, which is the
 * pattern that real-time acquisition pipelines in mne-cpp (the
 * @c lsl:// source of mne_acq that MNE Scan opens) consume most
 * efficiently. The templated @ref mne::LSLStreamInlet::pull_chunk "pull_chunk" mirrors liblsl's; samples
 * are decoded as double, which holds every float32, double64, int32, int16 and int8 value exactly, so
 * @ref mne::LSLStreamInlet::pull_chunk_double "pull_chunk_double" delivers the native values without loss
 * (int64 beyond 2^53 excepted). @ref mne::LSLStreamInlet::pull_chunk_float "pull_chunk_float" rounds to float.
 * @ref mne::LSLStreamInlet::info "info" fetches the outlet's full info, including the channel description.
 */

#ifndef ACQ_LSL_STREAM_INLET_H
#define ACQ_LSL_STREAM_INLET_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../acq_global.h"
#include "../stream_error.h"
#include "lsl_stream_info.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <vector>
#include <memory>
#include <type_traits>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
// FORWARD DECLARATIONS
//=============================================================================================================

/**
 * @brief PIMPL backend of LSLStreamInlet that owns the TCP connection and the per-sample reassembly buffer.
 */
class StreamInletPrivate;

ACQ_STD_MEMBERS_BEGIN
//=============================================================================================================
/**
 * @brief Client-side LSL endpoint: connects to a resolved outlet over TCP and exposes pulled samples as float or double chunks.
 *
 * @snippet ex_lsl/main.cpp lsl_stream_inlet_usage
 *
 * @snippet ex_lsl/main.cpp lsl_resolve_stream_usage
 */
class ACQSHARED_EXPORT LSLStreamInlet
{
public:
    //=========================================================================================================
    /**
     * Construct a new LSLStreamInlet from a resolved LSLStreamInfo.
     *
     * @param[in] info  A LSLStreamInfo object (typically obtained from resolve_streams).
     */
    explicit LSLStreamInlet(const LSLStreamInfo& info);

    //=========================================================================================================
    /**
     * Destructor. Closes the connection if still open.
     */
    ~LSLStreamInlet();

    //=========================================================================================================
    /**
     * Open the TCP connection to the outlet and begin receiving data. Unlike liblsl's open_stream(), which throws,
     * it reports failure as an error value, as everything in mne_acq does (mne_acq builds without exceptions).
     *
     * @return Success (also if the stream is already open); InvalidParameter if the info names no data host and
     *         port or no channel format; DeviceNotFound if the outlet cannot be reached; DeviceIo if the outlet
     *         refuses the stream or its test-pattern samples do not match the protocol.
     */
    [[nodiscard]] StreamError open_stream();

    //=========================================================================================================
    /**
     * Close the TCP connection to the outlet.
     */
    void close_stream();

    //=========================================================================================================
    /**
     * Check whether new samples are available in the internal buffer.
     *
     * If the buffer holds no complete sample, poll the TCP socket without blocking.
     *
     * @return True if at least one complete sample is available.
     */
    [[nodiscard]] bool samples_available();

    //=========================================================================================================
    /**
     * Wait for at least one complete sample without consuming it. After the outlet
     * disconnects, drain buffered samples before handling the end of the stream.
     *
     * @param[in] timeout   Maximum wait in milliseconds. Zero polls once.
     * @return Success, Timeout, EndOfStream, DeviceIo for malformed or truncated samples,
     *         or InvalidParameter for a negative or unrepresentable socket timeout.
     * @since 3.0.0
     */
    [[nodiscard]] StreamError wait_for_samples(std::chrono::milliseconds timeout);

    //=========================================================================================================
    /**
     * Pull a chunk of multichannel data from the inlet.
     *
     * Returns all complete samples currently in the buffer, converted to @p T as liblsl's pull_chunk<T> does
     * (integers rounded to the nearest value).
     *
     * @tparam T  The data type: float, double or an integer type.
     * @return    A vector of samples, where each sample is a vector of channel values.
     */
    template<typename T>
    [[nodiscard]] std::vector<std::vector<T>> pull_chunk()
    {
        static_assert(std::is_arithmetic_v<T>, "mne::LSLStreamInlet::pull_chunk<T>: T must be a numeric type");
        if constexpr (std::is_same_v<T, float>) {
            return pull_chunk_float();
        } else if constexpr (std::is_same_v<T, double>) {
            return pull_chunk_double();
        } else {
            std::vector<std::vector<T>> chunk;
            for (const std::vector<double>& sample : pull_chunk_double()) {
                std::vector<T>& out = chunk.emplace_back(sample.size());
                for (std::size_t c = 0; c < sample.size(); ++c) {
                    out[c] = static_cast<T>(std::llround(sample[c]));
                }
            }
            return chunk;
        }
    }

    //=========================================================================================================
    /**
     * Pull a chunk of float data (non-template version).
     *
     * @return A vector of samples, where each sample is a vector of float channel values.
     */
    [[nodiscard]] std::vector<std::vector<float>> pull_chunk_float();

    //=========================================================================================================
    /**
     * Pull a chunk of float data with the timestamp of every sample.
     *
     * @param[out] timestamps   One timestamp per returned sample, in the outlet host's local_clock() seconds.
     *
     * @return A vector of samples, where each sample is a vector of float channel values.
     */
    [[nodiscard]] std::vector<std::vector<float>> pull_chunk_float(std::vector<double>& timestamps);

    //=========================================================================================================
    /**
     * Pull a chunk of double data: the native values of float32, double64, int32, int16 and int8 streams.
     *
     * @return A vector of samples, where each sample is a vector of double channel values.
     */
    [[nodiscard]] std::vector<std::vector<double>> pull_chunk_double();

    //=========================================================================================================
    /**
     * Pull a chunk of double data with the timestamp of every sample.
     *
     * @param[out] timestamps   One timestamp per returned sample, in the outlet host's local_clock() seconds.
     *
     * @return A vector of samples, where each sample is a vector of double channel values.
     */
    [[nodiscard]] std::vector<std::vector<double>> pull_chunk_double(std::vector<double>& timestamps);

    //=========================================================================================================
    /**
     * Read a bounded chunk from a numeric stream into caller-owned storage.
     *
     * Wait for the first complete frame, then return as many complete buffered frames as fit
     * without waiting for more data. The next pull resumes at the first unread frame. Values
     * retain the outlet's units. As in the vector overload, converting 64-bit integers outside
     * the exact integer range of double may lose precision.
     *
     * @param[out] samples     Channels vary fastest. Frame @c s and channel @c c are stored at
     *                         @c s*channel_count+c. Provide exactly channel_count doubles per timestamp.
     * @param[out] timestamps  Nonempty storage, separate from @p samples. Each entry holds one frame's
     *                         timestamp in seconds on the outlet host's local_clock().
     * @param[in]  timeout     Maximum wait for the first complete frame in milliseconds. Zero polls once.
     * @return Number of frames written (1 through timestamps.size()). Unused entries stay unchanged.
     *         ShapeMismatch for a wrong buffer size, InvalidParameter for overlap or an invalid timeout,
     *         UnsupportedFormat for nonnumeric channels, Timeout if no frame arrived, EndOfStream after
     *         the last complete frame, or DeviceIo for malformed or truncated data.
     * @since 3.0.0
     */
    [[nodiscard]] StreamExpected<std::size_t> pull_chunk_double(std::span<double> samples, std::span<double> timestamps, std::chrono::milliseconds timeout);

    //=========================================================================================================
    /**
     * Pull complete string markers without interpreting labels or identifiers as numbers.
     * A numeric inlet returns an empty result without consuming any samples.
     *
     * @param[out] timestamps One timestamp per marker, in the outlet's local_clock() seconds.
     * @return One vector of original channel strings per sample, preserving all bytes.
     * @since 3.0.0
     */
    [[nodiscard]] std::vector<std::vector<std::string>> pull_chunk_string(std::vector<double>& timestamps);

    //=========================================================================================================
    /**
     * The full info of the stream, as liblsl's stream_inlet::info(): fetched from the outlet once (fullinfo
     * request), then cached. Unlike the info from discovery it carries the channel description.
     *
     * @param[in] timeout   Maximum wait in seconds.
     *
     * @return The stream info with its channel description; InvalidParameter if the info names no data host and
     *         port, DeviceNotFound if the outlet cannot be reached, DeviceIo if it sends no valid info within
     *         @p timeout.
     */
    [[nodiscard]] StreamExpected<LSLStreamInfo> info(double timeout = 5.0);

    //=========================================================================================================
    /**
     * Estimates the offset between the outlet host's clock and local_clock() from round trips to the outlet's
     * service port, keeping the one with the shortest round-trip time. It sends at least 8 probes and goes on,
     * up to 64, until one returns within 1 ms, so a host that delays a burst of replies does not bias the result.
     *
     * @param[in] timeout   Maximum wait in seconds.
     *
     * @return Seconds to add to the outlet's timestamps to express them in local_clock(), or NaN if the outlet
     *         did not answer within @p timeout.
     */
    [[nodiscard]] double time_correction(double timeout = 2.0);

private:
    /** Opaque implementation pointer (PIMPL). */
    std::unique_ptr<StreamInletPrivate> m_pImpl;
};
ACQ_STD_MEMBERS_END

} // namespace mne

#endif // ACQ_LSL_STREAM_INLET_H
