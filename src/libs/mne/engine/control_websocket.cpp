//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     control_websocket.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Loopback browser upgrade and bounded WebSocket text frames for the control channel.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "control_websocket_p.h"
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <format>
#include <map>
#include <utility>

namespace mne::detail
{
namespace
{

/**
 * RFC 6455 section 4.2.2. The public upgrade challenge is always 60 ASCII bytes
 * (a validated 24-byte key and the 36-byte GUID). SHA-1 is required for this
 * wire format only. It never authenticates the client or processes the token.
 */
std::string accept_key(std::string_view key)
{
    constexpr std::string_view guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    std::array<unsigned char, 128> message{};
    std::ranges::copy(key, message.begin());
    std::ranges::copy(guid, message.begin() + 24);
    message[60] = 0x80;
    message[126] = 0x01;
    message[127] = 0xe0; // 480 message bits
    std::array<std::uint32_t, 5> digest{0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u, 0xc3d2e1f0u};
    for (std::size_t base = 0; base < message.size(); base += 64) {
        std::array<std::uint32_t, 80> schedule{};
        for (std::size_t i = 0; i < 64; ++i) {
            schedule[i / 4] = (schedule[i / 4] << 8) | message[base + i];
        }
        for (std::size_t i = 16; i < 80; ++i) {
            schedule[i] = std::rotl(schedule[i - 3] ^ schedule[i - 8] ^ schedule[i - 14] ^ schedule[i - 16], 1);
        }
        auto [a, b, c, d, e] = digest;
        for (std::size_t i = 0; i < 80; ++i) {
            constexpr std::array<std::uint32_t, 4> constants{0x5a827999u, 0x6ed9eba1u, 0x8f1bbcdcu, 0xca62c1d6u};
            auto f = b ^ c ^ d;
            if (i < 20) {
                f = (b & c) | (~b & d);
            } else if (i >= 40 && i < 60) {
                f = (b & c) | (b & d) | (c & d);
            }
            const auto temp = std::rotl(a, 5) + f + e + constants[i / 20] + schedule[i];
            e = d;
            d = c;
            c = std::rotl(b, 30);
            b = a;
            a = temp;
        }
        digest[0] += a;
        digest[1] += b;
        digest[2] += c;
        digest[3] += d;
        digest[4] += e;
    }
    std::array<std::byte, 20> bytes{};
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::byte>((digest[i / 4] >> (24 - 8 * (i % 4))) & 0xffu);
    }
    return to_base64(bytes);
}

bool valid_close_code(int status)
{
    return (status >= 1000 && status <= 1014 && status != 1004 && status != 1005 && status != 1006) || (status >= 3000 && status <= 4999);
}

} // namespace

//=============================================================================================================

bool ControlWebSocket::validOrigin(std::string_view origin)
{
    constexpr std::string_view prefix = "http://127.0.0.1:";
    if (!origin.starts_with(prefix)) {
        return false;
    }
    const auto port = origin.substr(prefix.size());
    std::uint16_t number = 0;
    const auto result = std::from_chars(port.data(), port.data() + port.size(), number);
    return result.ec == std::errc{} && result.ptr == port.data() + port.size() && number != 0 && number != 80 && !port.starts_with('0');
}

//=============================================================================================================

std::string ControlWebSocket::upgrade(std::string_view request, std::string_view origin, std::uint16_t port)
{
    constexpr std::string_view get = "GET /control HTTP/1.1\r\n";
    if (!request.starts_with(get) || request.size() > kMaxHeaders || !request.ends_with("\r\n\r\n") || !validOrigin(origin)) {
        return {};
    }
    std::map<std::string, std::string_view> fields;
    request.remove_prefix(get.size());
    while (request != "\r\n") {
        const auto end = request.find("\r\n");
        if (end == std::string_view::npos || end == 0) {
            return {};
        }
        const auto line = request.substr(0, end);
        request.remove_prefix(end + 2);
        const auto colon = line.find(':');
        if (colon == 0 || colon == std::string_view::npos || line.substr(0, colon).find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-") != std::string_view::npos ||
            std::ranges::any_of(line, [](unsigned char value) { return (value < 0x20 && value != '\t') || value == 0x7f; })) {
            return {};
        }
        if (!fields.emplace(to_lower(line.substr(0, colon)), trimmed(line.substr(colon + 1))).second) {
            return {};
        }
    }
    if (fields["host"] != std::format("127.0.0.1:{}", port) || fields["origin"] != origin ||
        !iequals(fields["upgrade"], "websocket") || fields["sec-websocket-version"] != "13" ||
        fields["sec-websocket-protocol"] != "mne-cpp.control.v1" || fields.contains("content-length") || fields.contains("transfer-encoding")) {
        return {};
    }
    const auto tokens = split(fields["connection"], ',');
    if (!std::ranges::any_of(tokens, [](const auto& token) { return iequals(trimmed(token), "upgrade"); })) {
        return {};
    }
    const auto key = fields["sec-websocket-key"];
    if (key.size() != 24) {
        return {};
    }
    const auto decoded = from_base64(key);
    if (!decoded || decoded->size() != 16 || to_base64(*decoded) != key) {
        return {};
    }
    return std::format("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Protocol: mne-cpp.control.v1\r\nSec-WebSocket-Accept: {}\r\n\r\n", accept_key(key));
}

//=============================================================================================================

std::string ControlWebSocket::frame(std::uint8_t opcode, std::string_view payload)
{
    std::string result;
    result.reserve(payload.size() + 10);
    result.push_back(static_cast<char>(0x80u | opcode));
    const std::uint64_t size = payload.size();
    if (size < 126) {
        result.push_back(static_cast<char>(size));
    } else {
        const int length = size <= 65535 ? 2 : 8;
        result.push_back(length == 2 ? 126 : 127);
        for (int i = length - 1; i >= 0; --i) {
            result.push_back(static_cast<char>((size >> (8 * i)) & 0xffu));
        }
    }
    result.append(payload);
    return result;
}

//=============================================================================================================

ControlWebSocket::Message ControlWebSocket::receive(std::string_view wire, bool authenticated)
{
    const auto close = [](int status) {
        return Message{Kind::Close, 0, {static_cast<char>(status >> 8), static_cast<char>(status & 255)}};
    };
    const auto byte = [&](std::size_t index) {
        return static_cast<unsigned char>(wire[index]);
    };
    if (wire.size() < 2) {
        return {Kind::Incomplete, 0, {}};
    }
    const bool final = (byte(0) & 0x80) != 0;
    const auto opcode = byte(0) & 0xf;
    const bool control = opcode >= 8;
    const auto shortSize = byte(1) & 0x7f;
    if ((byte(0) & 0x70) != 0 || !(byte(1) & 0x80) || (control && (!final || shortSize > 125)) ||
        (opcode > 2 && opcode < 8) || opcode > 10 || (!control && (opcode == 0) != m_continuing)) {
        return close(1002);
    }
    if (opcode == 2) {
        return close(1003);
    }
    std::size_t offset = 2;
    std::uint64_t size = static_cast<std::uint64_t>(shortSize);
    if (shortSize >= 126) {
        const std::size_t length = shortSize == 126 ? 2 : 8;
        if (wire.size() < offset + length) {
            return {Kind::Incomplete, 0, {}};
        }
        size = 0;
        for (std::size_t i = 0; i < length; ++i) {
            size = (size << 8) | byte(offset++);
        }
        if (size < 126 || (length == 8 && (size < 65536 || (size >> 63) != 0))) {
            return close(1002);
        }
    }
    const std::size_t limit = authenticated ? 1024 * 1024 : kMaxHeaders;
    if (!control && size > limit - m_fragments.size()) {
        return close(1009);
    }
    if (wire.size() < offset + 4 + size) {
        return {Kind::Incomplete, 0, {}};
    }
    std::string payload(wire.substr(offset + 4, static_cast<std::size_t>(size)));
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<char>(static_cast<unsigned char>(payload[i]) ^ byte(offset + i % 4));
    }
    const auto consumed = offset + 4 + payload.size();
    if (opcode == 8) {
        if (size == 1 || (size > 1 && !valid_close_code(static_cast<unsigned char>(payload[0]) * 256 + static_cast<unsigned char>(payload[1])))) {
            return close(1002);
        }
        if (size > 2 && !is_utf8(std::string_view(payload).substr(2))) {
            return close(1007);
        }
        return {Kind::Close, consumed, std::move(payload)};
    }
    if (opcode == 9 || opcode == 10) {
        return {opcode == 9 ? Kind::Ping : Kind::Ignore, consumed, std::move(payload)};
    }
    if (m_continuing || !final) {
        m_fragments += payload;
        m_continuing = !final;
        if (!final) {
            return {Kind::Ignore, consumed, {}};
        }
        payload = std::exchange(m_fragments, {});
    }
    if (!is_utf8(payload)) {
        return close(1007);
    }
    return {Kind::Text, consumed, std::move(payload)};
}

} // namespace mne::detail
