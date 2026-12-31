//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     control_websocket_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Private RFC 6455 framing for the optional browser observer.
 */

#ifndef ENGINE_CONTROL_WEBSOCKET_P_H
#define ENGINE_CONTROL_WEBSOCKET_P_H

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace mne::detail
{

/** One browser connection: an exact-origin upgrade, then masked UTF-8 requests. */
class ControlWebSocket
{
public:
    static constexpr std::size_t kMaxHeaders = 8192;

    enum class Kind
    {
        Incomplete,
        Text,
        Ping,
        Ignore,
        Close
    };

    struct Message
    {
        Kind kind;
        std::size_t consumed;
        std::string payload;
    };

    /** @return Whether this is the serialized origin of a loopback browser client. */
    static bool validOrigin(std::string_view origin);

    /** @return The HTTP upgrade response, empty if the request is not accepted. */
    static std::string upgrade(std::string_view request, std::string_view origin, std::uint16_t port);

    /** @return An unmasked server-to-client frame. */
    static std::string frame(std::uint8_t opcode, std::string_view payload);

    /** @return One decoded frame, preserving any fragmented text until the final continuation. */
    Message receive(std::string_view wire, bool authenticated);

private:
    std::string m_fragments;
    bool m_continuing = false;
};
} // namespace mne::detail

#endif // ENGINE_CONTROL_WEBSOCKET_P_H
