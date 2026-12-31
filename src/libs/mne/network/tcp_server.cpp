//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     tcp_server.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    TCPServer on BSD sockets and Winsock.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "tcp_server.h"

#include "detail/socket_platform.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstring>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::detail;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

TCPServer::~TCPServer()
{
    if (m_socket != kInvalidHandle) {
        close_native(static_cast<Native>(m_socket));
    }
}

//=============================================================================================================

TCPServer::TCPServer(TCPServer&& other) noexcept
: m_socket(std::exchange(other.m_socket, kInvalidHandle))
{
}

//=============================================================================================================

TCPServer& TCPServer::operator=(TCPServer&& other) noexcept
{
    if (this != &other) {
        TCPServer closing(std::move(*this));
        m_socket = std::exchange(other.m_socket, kInvalidHandle);
    }
    return *this;
}

//=============================================================================================================

std::expected<TCPServer, std::error_code> TCPServer::listen(const std::string& address, std::uint16_t port)
{
    if (!started()) {
        return std::unexpected(std::make_error_code(std::errc::not_supported));
    }
    sockaddr_in ipv4{};
    sockaddr_storage path{};
    const bool local = address.starts_with("unix:");
    socklen_t length = sizeof(ipv4);
    if (local) {
        if (const auto error = local_address(address, port, path, length)) {
            return std::unexpected(error);
        }
    } else {
        ipv4.sin_family = AF_INET;
        ipv4.sin_port = htons(port);
        if (::inet_pton(AF_INET, address.c_str(), &ipv4.sin_addr) != 1) {
            return std::unexpected(std::make_error_code(std::errc::invalid_argument));
        }
    }
    const Native s = ::socket(local ? path.ss_family : AF_INET, SOCK_STREAM, 0);
    if (s == kInvalid) {
        return std::unexpected(last_error());
    }
    TCPServer server;
    server.m_socket = static_cast<Handle>(s);
#ifndef _WIN32
    if (!local) {
        const int on = 1; // a restarted server gets its port back while old connections linger
        ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    }
#endif
    const auto* endpoint = local ? reinterpret_cast<const sockaddr*>(&path) : reinterpret_cast<const sockaddr*>(&ipv4);
    if (::bind(s, endpoint, length) != 0 || ::listen(s, SOMAXCONN) != 0 ||
        !set_non_blocking(s)) {
        return std::unexpected(last_error());
    }
    return server;
}

//=============================================================================================================

std::uint16_t TCPServer::port() const noexcept
{
    sockaddr_storage endpoint{};
    socklen_t length = sizeof(endpoint);
    if (::getsockname(static_cast<Native>(m_socket), reinterpret_cast<sockaddr*>(&endpoint), &length) != 0 || endpoint.ss_family != AF_INET) {
        return 0;
    }
    sockaddr_in ipv4{};
    std::memcpy(&ipv4, &endpoint, sizeof(ipv4));
    return ntohs(ipv4.sin_port);
}

//=============================================================================================================

std::expected<TCPSocket, std::error_code> TCPServer::accept(std::chrono::milliseconds timeout)
{
    const auto s = static_cast<Native>(m_socket);
    while (true) {
        const int ready = wait_for(s, POLLIN, timeout);
        if (ready == 0) {
            return std::unexpected(std::make_error_code(std::errc::timed_out));
        }
        if (ready < 0) {
            return std::unexpected(last_error());
        }
        const Native client = ::accept(s, nullptr, nullptr);
        if (client == kInvalid) {
            const std::error_code error = last_error();
            if (would_block(error)) {
                continue; // the client gave up between poll and accept
            }
            return std::unexpected(error);
        }
        TCPSocket socket;
        socket.m_socket = static_cast<Handle>(client);
        if (!set_non_blocking(client)) {
            return std::unexpected(last_error());
        }
#ifdef SO_NOSIGPIPE
        int no_signal = 1;
        ::setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &no_signal, sizeof(no_signal));
#endif
        if (port() != 0) {
            int on = 1;
            ::setsockopt(client, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&on), sizeof(on));
        }
        return socket;
    }
}
