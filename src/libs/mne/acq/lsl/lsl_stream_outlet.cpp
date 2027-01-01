//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     lsl_stream_outlet.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     March 2026
 * @brief    Implements the outlet worker: liblsl's UDP query and time-correction responders and its TCP data server.
 *
 * The PIMPL class @c StreamOutletPrivate answers discovery queries on the LSL discovery port 16571
 * (multicast groups, broadcast and localhost). Its TCP server answers shortinfo and fullinfo requests
 * and serves stream feeds of data protocol 1.10. A separate worker answers time-correction and discovery
 * requests on the UDP service port. Each socket is serviced by a single worker.
 *
 * Pushed samples are encoded once, on the producing thread, into blocks whose first sample carries its
 * timestamp; the worker appends each block to every inlet that is streaming, so an inlet always starts at a
 * sample with an explicit timestamp.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "lsl_stream_outlet.h"
#include "detail/lsl_protocol.h"

#include <mne/base/log.h>
#include <mne/base/string_utils.h>
#include <mne/network/tcp_server.h>
#include <mne/network/tcp_socket.h>
#include <mne/network/udp_socket.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <future>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <sstream>
#include <system_error>
#include <thread>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::detail;

namespace
{

constexpr std::size_t kMaxRequestBytes = 65536;

/** One accepted TCP connection: reading its request, or receiving the stream. */
struct Client
{
    TCPSocket socket;
    std::string request;
    bool streaming = false;
    bool closing = false;
};

std::span<const std::byte> bytes(std::string_view text)
{
    return std::as_bytes(std::span(text));
}

/** Sends a reply; a resolver or inlet that went away is not an error of the outlet. */
void reply(UDPSocket& socket, std::string_view text, const std::string& address, std::uint16_t port)
{
    if (const std::error_code error = socket.send_to(bytes(text), address, port)) {
        mne::Log::debug("[lsl::LSLStreamOutlet] Cannot answer {}:{}: {}", address, port, error.message());
    }
}


std::string number(double value)
{
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text.precision(17);
    text << value;
    return text.str();
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

class mne::StreamOutletPrivate
{
public:
    explicit StreamOutletPrivate(const LSLStreamInfo& info)
    : m_info(info)
    {
    }

    ~StreamOutletPrivate()
    {
        stop();
    }

    StreamOutletPrivate(const StreamOutletPrivate&) = delete;
    StreamOutletPrivate& operator=(const StreamOutletPrivate&) = delete;

    void start()
    {
        m_bRunning = true;
        std::future<void> listening = m_listening.get_future();
        m_bgThread = std::thread(&StreamOutletPrivate::run, this);
        listening.wait(); // m_info (with its ports) is not modified after this point
    }

    void stop()
    {
        {
            const std::lock_guard lock(m_queueMutex);
            m_bRunning = false;
        }
        m_queueWake.notify_one();
        if (m_bgThread.joinable()) {
            m_bgThread.join();
        }
    }

    /** Encodes @p samples as one block; the first sample carries the timestamp of the first, the others are deduced. */
    template<typename T>
    void enqueue(const std::vector<std::vector<T>>& samples)
    {
        if (samples.empty()) {
            return;
        }
        const double rate = m_info.nominal_srate();
        const double now = local_clock();
        const double first = rate > 0.0 ? now - static_cast<double>(samples.size() - 1) / rate : now;
        std::string block;
        std::vector<double> values(static_cast<std::size_t>(m_info.channel_count()));
        for (std::size_t s = 0; s < samples.size(); ++s) {
            for (std::size_t c = 0; c < values.size(); ++c) {
                values[c] = c < samples[s].size() ? static_cast<double>(samples[s][c]) : 0.0;
            }
            appendSample(block, m_info.channel_format(), values, first, s > 0 && rate > 0.0);
        }
        queueBlock(std::move(block));
    }

    bool enqueueTimed(std::span<const double> values, std::span<const double> timestamps)
    {
        if (m_info.channel_format() == LSLChannelFormat::String || m_info.channel_format() == LSLChannelFormat::Undefined ||
            m_info.channel_count() <= 0 || timestamps.empty()) {
            return false;
        }
        const auto channels = static_cast<std::size_t>(m_info.channel_count());
        if (values.size() % channels != 0 || values.size() / channels != timestamps.size() ||
            !std::ranges::all_of(timestamps, [](double t) { return std::isfinite(t); })) {
            return false;
        }
        std::string block;
        for (const double timestamp : timestamps) {
            appendSample(block, m_info.channel_format(), values.first(channels), timestamp, false);
            values = values.subspan(channels);
        }
        queueBlock(std::move(block));
        return true;
    }

    bool enqueueString(std::span<const std::string> values, double timestamp)
    {
        if (m_info.channel_format() != LSLChannelFormat::String || values.empty() ||
            values.size() != static_cast<std::size_t>(m_info.channel_count()) || !std::isfinite(timestamp)) {
            return false;
        }
        std::string block;
        append_string_sample(block, values, timestamp);
        queueBlock(std::move(block));
        return true;
    }

    LSLStreamInfo info() const
    {
        return m_info;
    }

    bool haveConsumers() const
    {
        return m_nClients.load() > 0;
    }

private:
    void run()
    {
        auto server = TCPServer::listen("0.0.0.0", 0);
        if (!server) {
            m_listening.set_value();
            return;
        }
        // The service port has the data port's number where it is free, as in liblsl.
        auto service = UDPSocket::bind("0.0.0.0", server->port());
        if (!service) {
            service = UDPSocket::bind("0.0.0.0", 0);
        }
        auto discovery = UDPSocket::bind("0.0.0.0", kDiscoveryPort, true);
        if (discovery) {
            joinDiscoveryGroups(*discovery);
        }
        m_info.set_data_port(server->port());
        m_info.set_service_port(service ? service->port() : 0);
        m_shortinfo = m_info.to_string();
        m_fullinfo = m_info.as_xml();

        // Timestamp probes at socket readiness. The data worker can be asleep until a producer push
        // or blocked sending to a slow client. Either delay looks like a clock offset to the inlet.
        // Join before the local service socket is destroyed and only read the published stream info.
        std::jthread clockWorker;
        if (service) {
            const auto answerProbes = [this, &service] {
                while (m_bRunning) {
                    answerQueries(*service, true, std::chrono::milliseconds(20));
                }
            };
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
            try {
                clockWorker = std::jthread(answerProbes);
            } catch (const std::system_error& error) {
                mne::Log::warning("[lsl::LSLStreamOutlet] Polling clock requests on the data worker: {}", error.what());
            }
#else
            clockWorker = std::jthread(answerProbes); // the embedded build has no exceptions: a failure ends the program
#endif
        }
        m_listening.set_value();

        std::vector<Client> clients;
        std::array<std::byte, 4096> chunk{};
        while (m_bRunning) {
            while (auto connection = server->accept(std::chrono::milliseconds(0))) {
                Client client;
                client.socket = std::move(*connection);
                clients.push_back(std::move(client));
            }
            if (discovery) {
                answerQueries(*discovery, false);
            }
            if (service && !clockWorker.joinable()) {
                answerQueries(*service, true);
            }
            for (Client& client : clients) {
                if (client.closing) {
                    continue;
                }
                // A streaming inlet sends nothing; reading still notices when it goes away
                while (true) {
                    const auto got = client.socket.read_some(chunk, std::chrono::milliseconds(0));
                    if (!got) {
                        if (got.error() != std::errc::timed_out) {
                            client.socket.close();
                        }
                        break;
                    }
                    if (!client.streaming) {
                        client.request.append(reinterpret_cast<const char*>(chunk.data()), *got);
                    }
                }
                if (!client.streaming && client.socket.is_open()) {
                    handleRequest(client);
                }
            }
            sendQueued(clients);
            std::erase_if(clients, [](const Client& client) { return client.closing || !client.socket.is_open(); });
            m_nClients.store(static_cast<int>(std::count_if(clients.begin(), clients.end(),
                                                            [](const Client& c) { return c.streaming; })));
            // Wake immediately on a producer push. Keep polling discovery and
            // control sockets while idle, including before the first sample.
            std::unique_lock lock(m_queueMutex);
            m_queueWake.wait_for(lock, std::chrono::milliseconds(1), [this] { return !m_bRunning || !m_blocks.empty(); });
        }
        // The producer can close immediately after its last push, while the worker is
        // sleeping. Flush that final block to already connected inlets before closing.
        sendQueued(clients);
        m_nClients.store(0);
    }

    void queueBlock(std::string block)
    {
        bool wake = false;
        {
            const std::lock_guard lock(m_queueMutex);
            wake = m_blocks.empty();
            m_blocks.push_back(std::move(block));
        }
        if (wake) {
            m_queueWake.notify_one();
        }
    }

    void sendQueued(std::vector<Client>& clients)
    {
        std::vector<std::string> blocks;
        {
            std::lock_guard<std::mutex> lock(m_queueMutex);
            blocks.swap(m_blocks);
        }
        for (Client& client : clients) {
            if (!client.streaming || !client.socket.is_open()) {
                continue;
            }
            for (const std::string& block : blocks) {
                if (client.socket.write(bytes(block))) {
                    client.socket.close();
                    break;
                }
            }
        }
    }

    /** Answers shortinfo queries and, on the service port, time-correction requests. */
    void answerQueries(UDPSocket& socket, bool timedata, std::chrono::milliseconds timeout = {})
    {
        std::array<std::byte, 65536> buffer{};
        while (m_bRunning) {
            const auto datagram = socket.receive_from(buffer, timeout);
            if (!datagram) {
                if (datagram.error() != std::errc::timed_out && timeout.count() > 0) {
                    std::this_thread::sleep_for(timeout);
                }
                return;
            }
            const double received = local_clock();
            const std::vector<std::string> lines = split(std::string_view(reinterpret_cast<const char*>(buffer.data()), datagram->size), '\n');
            if (lines.size() < 2) {
                continue;
            }
            const std::string_view kind = trimmed(lines[0]);
            const std::vector<std::string> words = lines.size() > 2 ? split(trimmed(lines[2]), ' ') : std::vector<std::string>();
            if (kind == "LSL:shortinfo" && words.size() == 2) {
                const std::optional<int> port = to_int(words[0]);
                if (matchesQuery(m_info, std::string(trimmed(lines[1]))) && port && *port > 0 && *port <= 65535) {
                    reply(socket, words[1] + "\r\n" + m_shortinfo, datagram->address, static_cast<std::uint16_t>(*port));
                }
            } else if (timedata && kind == "LSL:timedata") {
                const std::vector<std::string> request = split(trimmed(lines[1]), ' ');
                if (request.size() == 2) {
                    reply(socket, " " + request[0] + " " + request[1] + " " + number(received) + " " + number(local_clock()), datagram->address, datagram->port);
                }
            }
        }
    }

    /** Writes the stream info, with its description if @p full, to a client that asked for it. */
    void sendInfo(Client& client, bool full) const
    {
        if (const std::error_code error = client.socket.write(bytes(full ? m_fullinfo : m_shortinfo))) {
            mne::Log::debug("[lsl::LSLStreamOutlet] Cannot send the stream info: {}", error.message());
        }
    }

    void handleRequest(Client& client)
    {
        const std::string& r = client.request;
        if (r.starts_with("LSL:streamfeed/")) {
            if (r.find("\r\n\r\n") == std::string::npos) {
                client.closing = r.size() > kMaxRequestBytes;
                return;
            }
            const std::vector<std::string> head = split(std::string_view(r).substr(0, r.find("\r\n")), ' ');
            const bool ours = head.size() < 2 || head[1].empty() || head[1] == m_info.uid();
            if (!ours) {
                client.closing = true;
                if (const std::error_code error = client.socket.write(bytes("LSL/110 404 Not found\r\n\r\n"))) {
                    mne::Log::debug("[lsl::LSLStreamOutlet] Cannot refuse a stream feed: {}", error.message());
                }
                return;
            }
            std::string reply = "LSL/110 200 OK\r\nUID: " + m_info.uid() + "\r\nByte-Order: " + byteOrderName() +
                "\r\nSuppress-Subnormals: 0\r\nData-Protocol-Version: " + std::to_string(kProtocolVersion) + "\r\n\r\n";
            std::vector<double> pattern(static_cast<std::size_t>(m_info.channel_count()));
            for (const int offset : {4, 2}) {
                for (std::size_t k = 0; k < pattern.size(); ++k) {
                    pattern[k] = testPatternValue(m_info.channel_format(), static_cast<int>(k), offset);
                }
                appendSample(reply, m_info.channel_format(), pattern, kTestPatternTime, false);
            }
            if (client.socket.write(bytes(reply))) {
                client.closing = true;
                return;
            }
            client.streaming = true;
            client.request.clear();
        } else if (r.starts_with("LSL:shortinfo\r\n")) {
            const std::size_t end = r.find("\r\n", 15);
            if (end == std::string::npos) {
                client.closing = r.size() > kMaxRequestBytes;
                return;
            }
            client.closing = true;
            if (matchesQuery(m_info, std::string(trimmed(std::string_view(r).substr(15, end - 15))))) {
                sendInfo(client, false);
            }
        } else if (r.starts_with("LSL:fullinfo")) {
            if (r.find('\n') != std::string::npos) {
                client.closing = true;
                sendInfo(client, true);
            }
        } else if (r.find('\n') != std::string::npos || r.size() > kMaxRequestBytes) {
            client.closing = true; // e.g. a protocol 1.00 stream feed, which is not served
        }
    }

    LSLStreamInfo m_info;                /**< Stream description, ports set once listening. */
    std::string m_shortinfo;             /**< m_info as XML, written by the worker before m_listening. */
    std::string m_fullinfo;              /**< m_info as XML with its description, written with m_shortinfo. */
    std::atomic<bool> m_bRunning{false}; /**< Worker running flag. */
    std::thread m_bgThread;              /**< Worker thread owning all sockets. */
    std::promise<void> m_listening;      /**< Fulfilled once the ports are recorded in m_info. */
    std::condition_variable m_queueWake;
    std::mutex m_queueMutex;           /**< Protects m_blocks. */
    std::vector<std::string> m_blocks; /**< Encoded sample blocks not yet sent. */
    std::atomic<int> m_nClients{0};    /**< Number of streaming inlets. */
};

//=============================================================================================================

LSLStreamOutlet::LSLStreamOutlet(const LSLStreamInfo& info)
: m_pImpl(std::make_unique<StreamOutletPrivate>(info))
{
    m_pImpl->start();
}

//=============================================================================================================

LSLStreamOutlet::~LSLStreamOutlet() = default;

//=============================================================================================================

void LSLStreamOutlet::push_sample(const std::vector<float>& sample)
{
    m_pImpl->enqueue(std::vector<std::vector<float>>{sample});
}

//=============================================================================================================

bool LSLStreamOutlet::push_sample_string(std::span<const std::string> values, double timestamp)
{
    return m_pImpl->enqueueString(values, timestamp);
}

//=============================================================================================================

void LSLStreamOutlet::push_chunk(const std::vector<std::vector<float>>& chunk)
{
    m_pImpl->enqueue(chunk);
}

//=============================================================================================================

bool LSLStreamOutlet::push_chunk(std::span<const double> values, std::span<const double> timestamps)
{
    return m_pImpl->enqueueTimed(values, timestamps);
}

//=============================================================================================================

void LSLStreamOutlet::push_chunk_double(const std::vector<std::vector<double>>& chunk)
{
    m_pImpl->enqueue(chunk);
}

//=============================================================================================================

LSLStreamInfo LSLStreamOutlet::info() const
{
    return m_pImpl->info();
}

//=============================================================================================================

bool LSLStreamOutlet::have_consumers() const
{
    return m_pImpl->haveConsumers();
}
