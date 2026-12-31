//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     lsl_stream_inlet.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     March 2026
 * @brief    Implements the receive path of liblsl's data protocol 1.10, its fullinfo request and its time-correction exchange.
 *
 * open_stream() sends the stream-feed request, checks the response headers and the two test-pattern samples,
 * and keeps the bytes that follow. Pulls decode every complete sample in the buffer; a sample whose timestamp
 * was not transmitted gets the previous one plus 1 / nominal rate, as liblsl does.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "lsl_stream_inlet.h"
#include <mne/base/log.h>
#include "detail/lsl_protocol.h"

#include <mne/base/process.h>
#include <mne/base/string_utils.h>
#include <mne/network/tcp_socket.h>
#include <mne/network/udp_socket.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <limits>
#include <type_traits>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::detail;

namespace
{

constexpr std::chrono::milliseconds kConnect{5000};
constexpr std::size_t kReadBytes = 65536;

using Clock = std::chrono::steady_clock;

std::span<const std::byte> bytes(std::string_view text)
{
    return std::as_bytes(std::span(text));
}


/** @return The time left until @p deadline, at least zero. */
std::chrono::milliseconds left(Clock::time_point deadline)
{
    return std::max(std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()), std::chrono::milliseconds(0));
}

} // namespace

//=============================================================================================================

class mne::StreamInletPrivate
{
public:
    explicit StreamInletPrivate(const LSLStreamInfo& info)
    : m_info(info)
    {
    }

    ~StreamInletPrivate()
    {
        closeStream();
    }

    StreamInletPrivate(const StreamInletPrivate&) = delete;
    StreamInletPrivate& operator=(const StreamInletPrivate&) = delete;

    StreamError openStream()
    {
        if (m_socket.is_open()) {
            return {};
        }
        // Never prepend unread bytes from a previous connection to the handshake.
        closeStream();
        const std::string& host = m_info.data_host();
        const int port = m_info.data_port();
        if (host.empty() || port <= 0 || port > 65535) {
            return StreamError(StreamErrorCode::InvalidParameter, "Invalid data host or port in LSLStreamInfo");
        }
        if (m_info.channel_format() == LSLChannelFormat::Undefined || m_info.channel_count() <= 0) {
            return StreamError(StreamErrorCode::InvalidParameter, "LSLStreamInfo has no channel format or channels");
        }
        if (!(m_info.nominal_srate() >= 0.0 && 360.0 * m_info.nominal_srate() < static_cast<double>(std::numeric_limits<long long>::max()))) {
            return StreamError(StreamErrorCode::InvalidParameter, "Invalid sampling rate in LSLStreamInfo");
        }
        const std::size_t width = valueSize(m_info.channel_format());
        const auto channels = static_cast<std::size_t>(m_info.channel_count());
        if (width && channels > (m_buffer.max_size() - kReadBytes - 9) / width) {
            return StreamErrorCode::UnsupportedFormat;
        }
        auto connection = TCPSocket::connect(host, static_cast<std::uint16_t>(port), kConnect);
        if (!connection) {
            return StreamError(StreamErrorCode::DeviceNotFound, "Failed to connect to outlet: " + connection.error().message());
        }
        m_socket = std::move(*connection);
        // The outlet buffers this many samples for us (liblsl: 360 s, or 36000 samples for irregular streams).
        const auto bufferSamples = static_cast<long long>(m_info.nominal_srate() > 0.0 ? 360.0 * m_info.nominal_srate() : 36000.0);
        const std::string request = "LSL:streamfeed/110 " + m_info.uid() + "\r\nNative-Byte-Order: " + byteOrderName() +
            "\r\nEndian-Performance: 0\r\nHas-IEEE754-Floats: 1\r\nSupports-Subnormals: 1\r\nValue-Size: " +
            std::to_string(valueSize(m_info.channel_format())) + "\r\nData-Protocol-Version: 110\r\nMax-Buffer-Length: " +
            std::to_string(bufferSamples) + "\r\nMax-Chunk-Length: 0\r\nHostname: " + host_name() + "\r\nSource-Id: " +
            m_info.source_id() + "\r\nSession-Id: default\r\n\r\n";
        StreamError result;
        if (const std::error_code error = m_socket.write(bytes(request))) {
            result = StreamError(StreamErrorCode::DeviceIo, "Failed to send the request: " + error.message());
        } else {
            result = readHeaders();
            if (result.ok()) {
                result = checkTestPatterns();
            }
        }
        if (!result.ok()) {
            closeStream();
        } else if (width) {
            // At most an incomplete frame (tag, timestamp and payload) plus one socket read.
            // The test patterns have already sized the decoder's scratch values.
            m_buffer.reserve(kReadBytes + 9 + channels * width);
        }
        return result;
    }

    void closeStream()
    {
        m_socket.close();
        m_buffer.clear();
        m_pos = 0;
        m_lastTimestamp = 0.0;
    }

    StreamError waitForSamples(std::chrono::milliseconds timeout, bool consume = false)
    {
        if (timeout.count() < 0 || timeout.count() > std::numeric_limits<int>::max()) {
            return StreamErrorCode::InvalidParameter;
        }
        const auto deadline = Clock::now() + timeout;
        bool polled = false;
        for (;;) {
            if (m_pos < m_buffer.size()) {
                std::size_t pos = m_pos;
                std::uint8_t tag = 0;
                double timestamp = 0.0;
                const int result = m_reader.read(m_buffer, pos, tag, timestamp, m_values);
                if (result == 1) {
                    if (consume) {
                        m_lastTimestamp = stamp(tag, timestamp);
                        m_pos = pos;
                    }
                    return {};
                }
                if (result < 0 || !m_socket.is_open()) {
                    closeStream();
                    return StreamError(StreamErrorCode::DeviceIo, "Malformed or truncated LSL sample");
                }
            }
            if (!m_socket.is_open()) {
                return StreamErrorCode::EndOfStream;
            }
            const auto remaining = left(deadline);
            if (polled && remaining.count() == 0) {
                return StreamErrorCode::Timeout;
            }
            // Keep only the partial frame before appending more data.
            if (m_pos != 0) {
                m_buffer.erase(0, m_pos);
                m_pos = 0;
            }
            receive(remaining, false);
            polled = true;
        }
    }

    StreamExpected<std::size_t> pullChunkDouble(std::span<double> samples, std::span<double> timestamps, std::chrono::milliseconds timeout)
    {
        if (valueSize(m_info.channel_format()) == 0 || m_info.channel_count() <= 0) {
            return StreamErrorCode::UnsupportedFormat;
        }
        const auto channels = static_cast<std::size_t>(m_info.channel_count());
        if (timestamps.empty() || samples.size() % channels != 0 || samples.size() / channels != timestamps.size()) {
            return StreamErrorCode::ShapeMismatch;
        }
        const std::less<const double*> before;
        if (before(samples.data(), timestamps.data() + timestamps.size()) && before(timestamps.data(), samples.data() + samples.size())) {
            return StreamErrorCode::InvalidParameter;
        }
        if (auto ready = waitForSamples(timeout, true); !ready.ok()) {
            return ready;
        }
        std::size_t count = 0;
        for (;;) {
            std::copy(m_values.begin(), m_values.end(), samples.data() + count * channels);
            timestamps[count++] = m_lastTimestamp;
            if (count == timestamps.size()) {
                return count;
            }
            std::uint8_t tag = 0;
            double timestamp = 0.0;
            // Do not discard a valid prefix. The next call checks the unconsumed frame,
            // waiting for its remaining bytes or reporting a malformed sample.
            if (m_reader.read(m_buffer, m_pos, tag, timestamp, m_values) != 1) {
                return count;
            }
            m_lastTimestamp = stamp(tag, timestamp);
        }
    }

    template<typename T>
    std::vector<std::vector<T>> pullChunk(std::vector<double>* timestamps)
    {
        std::vector<std::vector<T>> chunk;
        if (timestamps != nullptr) {
            timestamps->clear();
        }
        constexpr bool text = std::is_same_v<T, std::string>;
        if (text && m_info.channel_format() != LSLChannelFormat::String) {
            return chunk;
        }
        // A socket read can drain the last complete chunk and see EOF in the
        // same call. The buffered bytes still belong to this reader.
        if (m_socket.is_open()) {
            receive(std::chrono::milliseconds(0));
        }
        std::uint8_t tag = 0;
        double timestamp = 0.0;
        int result = 0;
        std::vector<std::string> values;
        while ((result = m_reader.read(m_buffer, m_pos, tag, timestamp, m_values, text ? &values : nullptr)) == 1) {
            m_lastTimestamp = stamp(tag, timestamp);
            if constexpr (text) {
                chunk.push_back(std::move(values));
            } else {
                chunk.emplace_back(m_values.begin(), m_values.end());
            }
            if (timestamps != nullptr) {
                timestamps->push_back(m_lastTimestamp);
            }
        }
        if (result < 0) {
            mne::Log::warning("[lsl::LSLStreamInlet] Malformed sample from the outlet; closing the stream");
            closeStream();
            return chunk;
        }
        if (m_pos > (1 << 20)) {
            m_buffer.erase(0, m_pos);
            m_pos = 0;
        }
        return chunk;
    }

    StreamExpected<LSLStreamInfo> fullInfo(double timeout)
    {
        if (m_hasFullInfo) {
            return m_info;
        }
        const std::string& host = m_info.data_host();
        const int port = m_info.data_port();
        if (host.empty() || port <= 0 || port > 65535) {
            return StreamError(StreamErrorCode::InvalidParameter, "Invalid data host or port in LSLStreamInfo");
        }
        const Clock::time_point deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(timeout));
        auto connection = TCPSocket::connect(host, static_cast<std::uint16_t>(port), left(deadline));
        if (!connection) {
            return StreamError(StreamErrorCode::DeviceNotFound, "Failed to connect to outlet: " + connection.error().message());
        }
        if (const std::error_code error = connection->write(bytes("LSL:fullinfo\r\n"))) {
            return StreamError(StreamErrorCode::DeviceIo, "Failed to send the fullinfo request: " + error.message());
        }
        // The outlet sends the XML and closes the connection.
        std::string xml;
        std::array<std::byte, kReadBytes> chunk;
        while (xml.find("</info>") == std::string::npos) {
            const auto got = connection->read_some(chunk, left(deadline));
            if (!got) {
                break;
            }
            xml.append(reinterpret_cast<const char*>(chunk.data()), *got);
        }
        const LSLStreamInfo full = LSLStreamInfo::from_string(xml);
        if (full.name().empty()) {
            return StreamError(StreamErrorCode::DeviceIo, "The outlet sent no valid stream info");
        }
        // The data port can be reused between the discovery reply and this TCP request.
        // Never attach another stream's channel names or physical units to our samples.
        if (full.uid() != m_info.uid() || full.source_id() != m_info.source_id() || full.name() != m_info.name() ||
            full.type() != m_info.type() || full.channel_count() != m_info.channel_count() ||
            full.channel_format() != m_info.channel_format() || full.nominal_srate() != m_info.nominal_srate()) {
            return StreamError(StreamErrorCode::DeviceIo, "LSL outlet or stream metadata changed. Discover the stream again.");
        }
        m_info.set_channels(full.channels());
        m_hasFullInfo = true;
        return m_info;
    }

    double timeCorrection(double timeout)
    {
        if (!(timeout > 0.0 && timeout < std::chrono::duration<double>(Clock::duration::max()).count())) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const auto budget = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(timeout));
        const int port = m_info.service_port();
        if (port <= 0 || port > 65535 || m_info.data_host().empty()) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        auto socket = detail::bindQuerySocket(0);
        if (!socket) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        // The estimate is off by at most half the round trip of the probe it uses. A loaded host can delay
        // every reply of a short burst, so probing goes on past the first few until one returns promptly.
        constexpr int kMinProbes = 8;
        constexpr int kMaxProbes = 64;
        constexpr double kPromptRtt = 1e-3;
        double bestRtt = std::numeric_limits<double>::infinity();
        double best = std::numeric_limits<double>::quiet_NaN();
        const auto start = Clock::now();
        if (start > Clock::time_point::max() - budget) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const auto deadline = start + budget;
        std::array<std::byte, 512> buffer{};
        for (int wave = 0; wave < kMaxProbes && Clock::now() < deadline && (wave < kMinProbes || bestRtt > kPromptRtt); ++wave) {
            const double t0 = local_clock();
            const std::string probe = std::format("LSL:timedata\r\n{} {:.17g}\r\n", wave, t0);
            if (socket->send_to(bytes(probe), m_info.data_host(), static_cast<std::uint16_t>(port))) {
                break;
            }
            const Clock::time_point waitUntil = std::min(deadline, Clock::now() + std::chrono::milliseconds(100));
            bool answered = false;
            while (!answered && Clock::now() < waitUntil) {
                const auto datagram = socket->receive_from(buffer, left(waitUntil));
                if (!datagram) {
                    continue;
                }
                const double t3 = local_clock();
                const std::vector<std::string> reply = split(trimmed(std::string_view(reinterpret_cast<const char*>(buffer.data()), datagram->size)), ' ');
                if (reply.size() != 4 || to_int(reply[0]) != wave) {
                    continue;
                }
                // Wave numbers restart at zero for every estimate. Match the echoed local
                // request time too, allowing the last digits rounded by liblsl's text format.
                const auto echoed = to_double(reply[1]);
                const double precision = 16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(t0));
                if (!echoed || !std::isfinite(*echoed) || std::abs(*echoed - t0) > precision) {
                    continue;
                }
                const double t1 = to_double(reply[2]).value_or(std::numeric_limits<double>::quiet_NaN());
                const double t2 = to_double(reply[3]).value_or(std::numeric_limits<double>::quiet_NaN());
                const double rtt = (t3 - t0) - (t2 - t1);
                // A reset during a probe can reverse the remote timestamps
                // or make remote processing longer than the entire exchange.
                // Neither is a fast round trip, even if its computed RTT is negative.
                const double correction = 0.5 * (t0 - t1) + 0.5 * (t3 - t2);
                if (t2 < t1 || !(rtt >= 0.0) || !std::isfinite(correction)) {
                    continue;
                }
                if (rtt < bestRtt) {
                    bestRtt = rtt;
                    best = correction;
                }
                answered = true;
            }
        }
        return best;
    }

private:
    /** Appends what has arrived within @p timeout to m_buffer; closes the stream if the outlet went away. */
    bool receive(std::chrono::milliseconds timeout, bool drain = true)
    {
        std::array<std::byte, kReadBytes> chunk;
        bool any = false;
        while (true) {
            const auto got = m_socket.read_some(chunk, any ? std::chrono::milliseconds(0) : timeout);
            if (!got) {
                if (got.error() != std::errc::timed_out) {
                    m_socket.close();
                }
                return any;
            }
            m_buffer.append(reinterpret_cast<const char*>(chunk.data()), *got);
            if (!drain) {
                return true;
            }
            any = true;
        }
    }

    /** Reads the response headers; the bytes after them start the sample stream. */
    StreamError readHeaders()
    {
        const Clock::time_point deadline = Clock::now() + kConnect;
        std::size_t end = std::string::npos;
        while ((end = m_buffer.find("\r\n\r\n")) == std::string::npos) {
            if (Clock::now() >= deadline || m_buffer.size() > 65536 || !m_socket.is_open() || !receive(left(deadline), false)) {
                return StreamError(StreamErrorCode::DeviceIo, "Timeout waiting for the outlet's response");
            }
        }
        const std::vector<std::string> lines = split(std::string_view(m_buffer).substr(0, end), '\n');
        const std::vector<std::string> status = split(trimmed(lines.front()), ' ');
        if (status.size() < 2 || !status[0].starts_with("LSL/") || status[1] != "200") {
            return StreamError(StreamErrorCode::DeviceIo, "Outlet refused the stream: " + std::string(trimmed(lines.front())));
        }
        bool reverse = false;
        for (const std::string& line : lines) {
            const std::size_t colon = line.find(':');
            if (colon == std::string::npos) {
                continue;
            }
            const std::string key(trimmed(std::string_view(line).substr(0, colon)));
            const std::string value(trimmed(std::string_view(line).substr(colon + 1)));
            if (key == "Byte-Order") {
                reverse = value != byteOrderName();
            } else if (key == "Data-Protocol-Version" && to_int(value) != kProtocolVersion) {
                return StreamError(StreamErrorCode::DeviceIo, "Outlet speaks data protocol " + value + "; 110 is supported");
            }
        }
        m_reader = LSLSampleDecoder(m_info.channel_format(), m_info.channel_count(), reverse);
        m_buffer.erase(0, end + 4);
        m_pos = 0;
        return {};
    }

    /** Reads the two test-pattern samples and checks them against the protocol's values. */
    StreamError checkTestPatterns()
    {
        const Clock::time_point deadline = Clock::now() + kConnect;
        for (const int offset : {4, 2}) {
            std::uint8_t tag = 0;
            double timestamp = 0.0;
            int result = 0;
            while ((result = m_reader.read(m_buffer, m_pos, tag, timestamp, m_values)) == 0) {
                if (Clock::now() >= deadline || !m_socket.is_open() || !receive(left(deadline), false)) {
                    return StreamError(StreamErrorCode::DeviceIo, "Timeout waiting for the test-pattern samples");
                }
            }
            bool match = result == 1 && tag == kTagTransmitted && timestamp == kTestPatternTime;
            for (std::size_t k = 0; match && k < m_values.size(); ++k) {
                const double expected = testPatternValue(m_info.channel_format(), static_cast<int>(k), offset);
                match = m_info.channel_format() == LSLChannelFormat::Float32 ? static_cast<float>(m_values[k]) == static_cast<float>(expected)
                                                                             : m_values[k] == expected;
            }
            if (!match) {
                return StreamError(StreamErrorCode::DeviceIo, "The outlet's test-pattern samples do not match; the protocol formats are incompatible");
            }
        }
        return {};
    }

    double stamp(std::uint8_t tag, double timestamp) const noexcept
    {
        if (tag == kTagTransmitted) {
            return timestamp;
        }
        return m_info.nominal_srate() > 0.0 ? m_lastTimestamp + 1.0 / m_info.nominal_srate() : m_lastTimestamp;
    }

    LSLStreamInfo m_info;         /**< The stream info for this inlet. */
    TCPSocket m_socket;           /**< TCP connection of the stream feed; closed while not streaming. */
    LSLSampleDecoder m_reader;    /**< Decoder for the negotiated format and byte order. */
    std::string m_buffer;         /**< Received bytes not yet decoded, from m_pos on. */
    std::size_t m_pos = 0;        /**< Read position in m_buffer. */
    std::vector<double> m_values; /**< Scratch for one decoded sample. */
    double m_lastTimestamp = 0.0; /**< Timestamp of the last decoded sample. */
    bool m_hasFullInfo = false;   /**< Whether m_info holds the description from the outlet's full info. */
};

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

LSLStreamInlet::LSLStreamInlet(const LSLStreamInfo& info)
: m_pImpl(std::make_unique<StreamInletPrivate>(info))
{
}

//=============================================================================================================

LSLStreamInlet::~LSLStreamInlet() = default;

//=============================================================================================================

StreamError LSLStreamInlet::open_stream()
{
    return m_pImpl->openStream();
}

//=============================================================================================================

void LSLStreamInlet::close_stream()
{
    m_pImpl->closeStream();
}

//=============================================================================================================

bool LSLStreamInlet::samples_available()
{
    return wait_for_samples(std::chrono::milliseconds(0)).ok();
}

//=============================================================================================================

StreamError LSLStreamInlet::wait_for_samples(std::chrono::milliseconds timeout)
{
    return m_pImpl->waitForSamples(timeout);
}

//=============================================================================================================

std::vector<std::vector<float>> LSLStreamInlet::pull_chunk_float()
{
    return m_pImpl->pullChunk<float>(nullptr);
}

//=============================================================================================================

std::vector<std::vector<float>> LSLStreamInlet::pull_chunk_float(std::vector<double>& timestamps)
{
    return m_pImpl->pullChunk<float>(&timestamps);
}

//=============================================================================================================

std::vector<std::vector<double>> LSLStreamInlet::pull_chunk_double()
{
    return m_pImpl->pullChunk<double>(nullptr);
}

//=============================================================================================================

std::vector<std::vector<double>> LSLStreamInlet::pull_chunk_double(std::vector<double>& timestamps)
{
    return m_pImpl->pullChunk<double>(&timestamps);
}

//=============================================================================================================

StreamExpected<std::size_t> LSLStreamInlet::pull_chunk_double(std::span<double> samples, std::span<double> timestamps, std::chrono::milliseconds timeout)
{
    return m_pImpl->pullChunkDouble(samples, timestamps, timeout);
}

//=============================================================================================================

std::vector<std::vector<std::string>> LSLStreamInlet::pull_chunk_string(std::vector<double>& timestamps)
{
    return m_pImpl->pullChunk<std::string>(&timestamps);
}

//=============================================================================================================

StreamExpected<LSLStreamInfo> LSLStreamInlet::info(double timeout)
{
    return m_pImpl->fullInfo(timeout);
}

//=============================================================================================================

double LSLStreamInlet::time_correction(double timeout)
{
    return m_pImpl->timeCorrection(timeout);
}
