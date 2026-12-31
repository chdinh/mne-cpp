//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_engine_control_channel.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests of the control channel (T15.6, D40): the JSON-RPC protocol and its errors, the token, client kinds and
 *           the observe-only policy for agents with the operator's grant, subscriptions and notifications; instance
 *           files; display rings in named shared memory, read by this process and by a second one.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/json.h>
#include <mne/base/process.h>
#include <mne/base/string_utils.h>
#include <mne/engine/agent_grant.h>
#include <mne/engine/application_instance.h>
#include <mne/engine/command_registry.h>
#include <mne/engine/control_channel.h>
#include <mne/engine/nodes/display_output.h>
#include <mne/engine/shared_display_memory.h>
#include <mne/engine/user_settings.h>
#include <mne/network/tcp_socket.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include <utility>
#include <cstddef>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

constexpr std::string_view kRingReader = "--ring-reader";
#ifdef _WIN32
constexpr const char* kSelf = "test_engine_control_channel.exe";
#else
constexpr const char* kSelf = "test_engine_control_channel";
#endif

/** The value of channel @p c at sample @p s in the rings of these tests. */
double ring_value(Eigen::Index c, std::uint64_t s)
{
    return static_cast<double>(c * 1000) + static_cast<double>(s);
}

/** What this executable does with --ring-reader <segment> <frames>: attaches, reads and checks every frame. */
int ring_reader(const char* segment, const char* frames)
{
    auto memory = SharedDisplayMemory::attach(segment);
    if (!memory) {
        return 2;
    }
    auto ring = DisplayRing::attach(*memory);
    if (!ring) {
        return 3;
    }
    Eigen::MatrixXd data;
    std::vector<std::uint64_t> samples;
    const Eigen::Index read = (*ring)->read(data, samples);
    if (read != std::stoll(frames)) {
        return 4;
    }
    for (Eigen::Index f = 0; f < read; ++f) {
        for (Eigen::Index c = 0; c < data.rows(); ++c) {
            if (data(c, f) != ring_value(c, samples[static_cast<std::size_t>(f)])) {
                return 5;
            }
        }
    }
    return 0;
}

/** A registry with an observing command, a configuring command and a parameter. */
void fill(CommandRegistry& registry)
{
    CommandEntry echo;
    echo.id = "test.echo";
    echo.kind = CommandKind::Command;
    echo.params = JSONObject{{"type", "object"},
                             {"properties", JSONObject{{"text", JSONObject{{"type", "string"}}}}},
                             {"required", JSONArray{"text"}},
                             {"additionalProperties", false}};
    echo.effects = EffectObserve;
    echo.handler = [](const JSONObject& params) -> CommandOutcome {
        return JSONValue(JSONObject{{"echo", params["text"]}});
    };
    MNE_VERIFY(registry.add(std::move(echo)));

    CommandEntry set;
    set.id = "test.set";
    set.kind = CommandKind::Instant;
    set.effects = EffectConfigure;
    set.handler = [](const JSONObject&) -> CommandOutcome {
        return JSONValue(JSONObject{{"set", true}});
    };
    MNE_VERIFY(registry.add(std::move(set)));

    CommandEntry fail;
    fail.id = "test.fail";
    fail.effects = EffectObserve;
    fail.handler = [](const JSONObject&) -> CommandOutcome {
        return std::unexpected(CommandError{"busy", "not now", "later"});
    };
    MNE_VERIFY(registry.add(std::move(fail)));

    auto value = std::make_shared<std::atomic<double>>(1.0);
    CommandEntry gain;
    gain.id = "devices/amp/gain";
    gain.kind = CommandKind::Parameter;
    gain.effects = EffectConfigure;
    gain.params = JSONObject{{"type", "object"}, {"properties", JSONObject{{"value", JSONObject{{"type", "number"}, {"default", 7.0}}}}}, {"additionalProperties", false}};
    gain.handler = [value](const JSONObject& params) -> CommandOutcome {
        if (params.contains("value")) {
            value->store(params["value"].to_double());
        }
        return JSONValue(JSONObject{{"value", value->load()}});
    };
    MNE_VERIFY(registry.add(std::move(gain)));

    CommandEntry stimulate;
    stimulate.id = "test.stimulate";
    stimulate.effects = EffectStimulate;
    stimulate.handler = [](const JSONObject&) -> CommandOutcome {
        return JSONValue(JSONObject{{"stimulated", true}});
    };
    MNE_VERIFY(registry.add(std::move(stimulate)));

    CommandEntry consent;
    consent.id = "test.grant";
    consent.effects = EffectConfigure | EffectConsent;
    consent.handler = [](const JSONObject&) -> CommandOutcome {
        return JSONValue(JSONObject{{"granted", true}});
    };
    MNE_VERIFY(registry.add(std::move(consent)));
}

constexpr std::string_view kOrigin = "http://127.0.0.1:8080";
constexpr std::string_view kHello = R"({"jsonrpc":"2.0","id":1,"method":"control.hello","params":{"token":"secret","client":{"kind":"agent","name":"observer"}}})";

std::string browser_request(std::uint16_t port)
{
    return std::format("GET /control HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: {}\r\n"
                       "Upgrade: websocket\r\nConnection: keep-alive, Upgrade\r\nSec-WebSocket-Version: 13\r\n"
                       "Sec-WebSocket-Protocol: mne-cpp.control.v1\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
                       port, kOrigin);
}

bool write_bytes(TCPSocket& socket, std::string_view bytes)
{
    return !socket.write(std::as_bytes(std::span(bytes)), 2s);
}

std::string upgrade(TCPSocket& socket, std::string_view request)
{
    if (!write_bytes(socket, request)) {
        return {};
    }
    std::string response;
    std::array<std::byte, 1024> buffer{};
    while (!response.ends_with("\r\n\r\n") && response.size() < 1024) {
        const auto count = socket.read_some(buffer, 2s);
        if (!count || !*count) {
            return {};
        }
        response.append(reinterpret_cast<const char*>(buffer.data()), *count);
    }
    return response;
}

/** Short test messages with a deterministic mask, independent of the server decoder. */
std::string masked_text(std::string_view payload, unsigned char header = 0x81)
{
    std::string frame{static_cast<char>(header)};
    if (payload.size() < 126) {
        frame += static_cast<char>(0x80 + payload.size());
    } else {
        frame += '\xfe';
        frame += static_cast<char>(payload.size() >> 8);
        frame += static_cast<char>(payload.size() & 255);
    }
    constexpr std::string_view key = "test";
    frame += key;
    for (std::size_t i = 0; i < payload.size(); ++i) {
        frame += static_cast<char>(payload[i] ^ key[i % 4]);
    }
    return frame;
}

std::string browser_payload(TCPSocket& socket, unsigned char header = 0x81)
{
    std::array<std::byte, 2> prefix{};
    if (socket.read(prefix, 2s) || std::to_integer<unsigned char>(prefix[0]) != header) {
        return {};
    }
    auto size = std::to_integer<std::size_t>(prefix[1]);
    if (size > 126) {
        return {};
    }
    if (size == 126) {
        if (socket.read(prefix, 2s)) {
            return {};
        }
        size = std::to_integer<std::size_t>(prefix[0]) * 256 + std::to_integer<std::size_t>(prefix[1]);
    }
    std::string text(size, '\0');
    if (socket.read(std::as_writable_bytes(std::span(text)), 2s)) {
        return {};
    }
    return text;
}

JSONObject browser_call(TCPSocket& socket, std::string_view request)
{
    if (!write_bytes(socket, masked_text(request))) {
        return {};
    }
    return JSONDocument::from_json(browser_payload(socket)).object();
}

/** Sends one raw line and reads one reply line. */
JSONObject exchange(TCPSocket& socket, const std::string& line)
{
    const std::string framed = line + "\n";
    if (socket.write(std::as_bytes(std::span<const char>(framed.data(), framed.size())))) {
        return {};
    }
    std::string received;
    std::array<std::byte, 4096> buffer{};
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (received.find('\n') == std::string::npos && std::chrono::steady_clock::now() < deadline) {
        auto count = socket.read_some(buffer, 100ms);
        if (count) {
            received.append(reinterpret_cast<const char*>(buffer.data()), *count);
        } else if (count.error() != std::errc::timed_out) {
            break;
        }
    }
    return JSONDocument::from_json(received.substr(0, received.find('\n'))).object();
}

/** @return The JSON-RPC error code of a reply. */
int code_of(const JSONObject& reply)
{
    return reply["error"]["code"].to_int(0);
}

} // namespace

//=============================================================================================================
/**
 * @brief Tests the control channel, instance files and shared display rings.
 */
class TestEngineControlChannel
{
public:
    void initTestCase();
    void refusesWrongTokensAndBadRequests();
    void restrictsBrowserUpgrades();
    void observesThroughBrowser();
    void callsTheRegistry();
    void checksTheEffectsOfReplacedCommands();
    void keepsAgentsObservingUntilTheOperatorGrants();
    void ordersAndRemembersTheGrant();
    void keepsTheRememberedGrantWithinItsLimits();
    void auditsAgentCallsBeforeAndAfterDispatch();
    void notifiesSubscribers();
    void reportsClientsAndStops();
    void writesFindsAndRemovesInstanceFiles();
    void sharesDisplayRingsWithAnotherProcess();

private:
    mne::TemporaryDirectory m_settings;
};

//=============================================================================================================

void TestEngineControlChannel::initTestCase()
{
    MNE_VERIFY(m_settings.is_valid());
    MNE_VERIFY(mne::test::unset_environment("MNE_CPP_CONTROL_BROWSER_ORIGIN"));
    MNE_VERIFY(mne::test::set_environment("MNE_CPP_SETTINGS_DIR", utf8_from_path(m_settings.path())));
    MNE_VERIFY(mne::test::set_environment("MNE_CPP_POLICY", utf8_from_path(m_settings.path() / "policy.json")));
}

//=============================================================================================================

void TestEngineControlChannel::restrictsBrowserUpgrades()
{
    CommandRegistry registry;
    fill(registry);
    auto native = ControlServer::start(registry, {});
    MNE_VERIFY(native);
    auto disabled = TCPSocket::connect("127.0.0.1", (*native)->port(), 2s);
    MNE_VERIFY(disabled);
    MNE_VERIFY(upgrade(*disabled, browser_request((*native)->port())).starts_with("HTTP/1.1 403"));
    for (const auto* invalid : {"*", "null", "http://localhost:9000", "http://127.0.0.1:0", "http://127.0.0.1:9000/", "http://127.0.0.1:65536"}) {
        MNE_VERIFY(!ControlServer::start(registry, {.browser_origin = invalid}));
    }
    MNE_VERIFY(!ControlServer::start(registry, {.address = "local", .browser_origin = std::string(kOrigin)}));
    MNE_VERIFY(!ControlServer::start(registry, {.address = "0.0.0.0", .browser_origin = std::string(kOrigin)}));

    auto server = ControlServer::start(registry, {.token = "secret", .browser_origin = std::string(kOrigin)});
    MNE_VERIFY(server);
    const auto port = (*server)->port();
    const auto request = browser_request(port);
    for (const auto& [key, value] : std::vector<std::pair<std::string, std::string>>{
             {"8080", "8081"}, {"Origin:", "Ignored:"}, {"Origin:", "Origin: null\r\nOrigin:"}, {"Host: 127.0.0.1", "Host: localhost"}, {"/control", "/control?token=secret"}, {"control.v1", "control.v2"}, {"dGhl", "!Ghl"}, {"GET", "POST"}, {"keep-alive", std::string(8192, 'x')}}) {
        auto socket = TCPSocket::connect("127.0.0.1", port, 2s);
        MNE_VERIFY(socket);
        auto refused = request;
        refused.replace(refused.find(key), key.size(), value);
        MNE_VERIFY(upgrade(*socket, refused).starts_with("HTTP/1.1 403"));
    }
    for (const auto& [invalid, code] : std::vector<std::pair<std::string, std::string>>{
             {"\x81\x01x", "\x03\xea"}, {masked_text("x", 0x82), "\x03\xeb"}, {masked_text("\xff"), "\x03\xef"}, {masked_text("x", 0x80), "\x03\xea"}, {masked_text(std::string(4096, 'a'), 0x01) + masked_text(std::string(4097, 'b'), 0x80), "\x03\xf1"}}) {
        auto socket = TCPSocket::connect("127.0.0.1", port, 2s);
        MNE_VERIFY(socket);
        MNE_VERIFY(upgrade(*socket, request).starts_with("HTTP/1.1 101"));
        MNE_VERIFY(write_bytes(*socket, invalid));
        MNE_COMPARE(browser_payload(*socket, 0x88), code);
    }
    {
        auto socket = TCPSocket::connect("127.0.0.1", port, 2s);
        MNE_VERIFY(socket);
        MNE_VERIFY(upgrade(*socket, request).starts_with("HTTP/1.1 101"));
        MNE_VERIFY(browser_call(*socket, kHello).contains("result"));
        // A declared 1 MiB + 1 must be rejected before the mask or payload arrives.
        MNE_VERIFY(write_bytes(*socket, std::string_view("\x81\xff\x00\x00\x00\x00\x00\x10\x00\x01", 10)));
        MNE_COMPARE(browser_payload(*socket, 0x88), std::string("\x03\xf1"));
    }
    for (const bool wrongToken : {true, false}) {
        auto socket = TCPSocket::connect("127.0.0.1", port, 2s);
        MNE_VERIFY(socket);
        MNE_VERIFY(upgrade(*socket, request).starts_with("HTTP/1.1 101"));
        std::string hello(kHello);
        if (wrongToken) {
            hello.replace(hello.find("secret"), 6, "wrong");
        } else {
            hello.replace(hello.find("agent"), 5, "operator");
        }
        MNE_COMPARE(code_of(browser_call(*socket, hello)), wrongToken ? -32001 : -32003);
        MNE_COMPARE(browser_payload(*socket, 0x88), std::string("\x03\xf0"));
    }
}

//=============================================================================================================

void TestEngineControlChannel::observesThroughBrowser()
{
    CommandRegistry registry;
    fill(registry);
    std::atomic<int> observations{0};
    ControlServer::Options options{.token = "secret", .agents_may_act = true, .remembered = true, .browser_origin = std::string(kOrigin)};
    options.agent_audit = [&](const ControlClientInfo& client, const AgentGrant& access, std::string_view method, const JSONObject&, std::string_view outcome) {
        if (!client.may_act && !access.may_act() && method == "test.echo" && outcome == "ok") {
            ++observations;
        }
        return true;
    };
    auto server = ControlServer::start(registry, options);
    MNE_VERIFY(server);
    const auto port = (*server)->port();
    auto socket = TCPSocket::connect("127.0.0.1", port, 2s);
    MNE_VERIFY(socket);
    const auto request = browser_request(port);
    MNE_VERIFY(write_bytes(*socket, request.substr(0, 6)));
    const auto response = upgrade(*socket, request.substr(6));
    MNE_VERIFY(response.starts_with("HTTP/1.1 101"));
    MNE_VERIFY(response.contains("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n"));
    MNE_VERIFY(response.contains("Sec-WebSocket-Protocol: mne-cpp.control.v1\r\n"));
    MNE_COMPARE(code_of(browser_call(*socket, R"({"jsonrpc":"2.0","id":0,"method":"control.registry"})")), -32001);
    const auto hello = browser_call(*socket, kHello);
    MNE_COMPARE(hello["result"]["client"]["access"].to_std_string(), std::string("observe"));
    MNE_VERIFY(!hello["result"]["server"]["agents_may_act"].to_bool(true));
    const auto clients = (*server)->clients();
    MNE_VERIFY(clients.size() == 1 && !clients.front().may_act);
    const auto text = std::string(300, 'x') + "µV";
    const auto echo = R"({"jsonrpc":"2.0","id":2,"method":"test.echo","params":{"text":")" + text + R"("}})";
    const auto split = echo.find("µ") + 1;
    MNE_VERIFY(write_bytes(*socket, masked_text(echo.substr(0, split), 0x01) + masked_text("ping", 0x89) + masked_text(echo.substr(split), 0x80)));
    MNE_COMPARE(browser_payload(*socket, 0x8a), std::string("ping"));
    MNE_COMPARE(JSONDocument::from_json(browser_payload(*socket)).object()["result"]["echo"].to_std_string(), text);
    MNE_COMPARE(observations.load(), 1);
    MNE_COMPARE(code_of(browser_call(*socket, R"({"jsonrpc":"2.0","id":3,"method":"test.set"})")), -32003);
    MNE_COMPARE(code_of(browser_call(*socket, R"({"jsonrpc":"2.0","id":4,"method":"control.grant"})")), -32003);
    const auto native = ControlClient::connect("127.0.0.1", port, "secret", "desktop", ControlClientKind::Agent);
    MNE_VERIFY(native && (*native)->call("test.set"));

    const auto subscribed = browser_call(*socket, R"({"jsonrpc":"2.0","id":5,"method":"control.subscribe","params":{"topics":["observe.status","control.access"]}})");
    MNE_VERIFY(subscribed.contains("result"));
    MNE_VERIFY((*server)->set_remembered(true));
    const auto access = JSONDocument::from_json(browser_payload(*socket)).object();
    MNE_COMPARE(access["method"].to_std_string(), std::string("control.access"));
    MNE_VERIFY(!access["params"]["agents_may_act"].to_bool(true));
    MNE_COMPARE((*server)->publish("observe.status", JSONObject{{"sample", 16777219}}), std::size_t{1});
    MNE_COMPARE(JSONDocument::from_json(browser_payload(*socket)).object()["params"]["sample"].to_int(), 16777219);
    const auto policy = m_settings.path() / "policy.json";
    MNE_VERIFY(write_setting(policy, "agents", "allowed", JSONValue(false)));
    const auto sent = (*server)->publish("observe.status", {});
    MNE_VERIFY(write_setting(policy, "agents", "allowed", JSONValue(nullptr)));
    MNE_COMPARE(sent, std::size_t{0});
    MNE_COMPARE(code_of(browser_call(*socket, R"({"jsonrpc":"2.0","id":6,"method":"control.registry"})")), -32003);
    MNE_VERIFY(write_bytes(*socket, masked_text("\x03\xe8", 0x88)));
    MNE_COMPARE(browser_payload(*socket, 0x88), std::string("\x03\xe8"));
}

//=============================================================================================================

void TestEngineControlChannel::refusesWrongTokensAndBadRequests()
{
    CommandRegistry registry;
    fill(registry);
    auto server = ControlServer::start(registry, ControlServer::Options{.application = "test", .version = "1", .address = "127.0.0.1", .port = 0, .token = "secret", .agents_may_act = false});
    MNE_VERIFY2(server, server ? "" : server.error().message.c_str());
    MNE_COMPARE((*server)->token(), std::string("secret"));
    MNE_COMPARE((*server)->address(), std::string("127.0.0.1"));

    const auto wrong = ControlClient::connect("127.0.0.1", (*server)->port(), "guess", "intruder", ControlClientKind::Operator, 2s);
    MNE_VERIFY(!wrong);
    MNE_COMPARE(wrong.error().code, EngineErrorCode::Failed);
    MNE_VERIFY(wrong.error().message.contains("wrong token"));
    MNE_VERIFY(!ControlClient::connect("127.0.0.1", 1, "secret", "nobody", ControlClientKind::Operator, 500ms));

    auto socket = TCPSocket::connect("127.0.0.1", (*server)->port(), 2s);
    MNE_VERIFY(socket);
    MNE_COMPARE(code_of(exchange(*socket, R"({"jsonrpc":"2.0","id":1,"method":"test.echo","params":{"text":"x"}})")), -32001);
    MNE_COMPARE(code_of(exchange(*socket, "this is no json")), -32700);
    MNE_COMPARE(code_of(exchange(*socket, R"({"jsonrpc":"1.0","id":2,"method":"test.echo"})")), -32600);
    MNE_COMPARE(code_of(exchange(*socket, R"({"jsonrpc":"2.0","id":3,"method":"test.echo","params":[1]})")), -32602);
    const JSONObject hello = exchange(*socket, R"({"jsonrpc":"2.0","id":4,"method":"control.hello","params":{"token":"secret","client":{"name":"raw","kind":"agent"}}})");
    MNE_COMPARE(hello["result"]["protocol"].to_std_string(), std::string("mne-cpp.control/1"));
    MNE_COMPARE(hello["result"]["client"]["kind"].to_std_string(), std::string("agent"));
    MNE_COMPARE(hello["result"]["client"]["access"].to_std_string(), std::string("observe"));
    MNE_COMPARE(hello["result"]["server"]["application"].to_std_string(), std::string("test"));
    // A subscription remains bound to the identity that opened the connection.
    const auto repeated = exchange(*socket, R"({"jsonrpc":"2.0","id":"again","method":"control.hello","params":{"token":"secret","client":{"kind":"operator"}}})");
    MNE_COMPARE(code_of(repeated), -32600);
    MNE_COMPARE(code_of(exchange(*socket, R"({"jsonrpc":"2.0","id":"after","method":"test.set"})")), -32003);
    const JSONObject echoed = exchange(*socket, R"({"jsonrpc":"2.0","id":"five","method":"test.echo","params":{"text":"hi"}})");
    MNE_COMPARE(echoed["id"].to_std_string(), std::string("five"));
    MNE_COMPARE(echoed["result"]["echo"].to_std_string(), std::string("hi"));
    MNE_COMPARE(code_of(exchange(*socket, R"({"jsonrpc":"2.0","id":6,"method":"no.such"})")), -32601);
    MNE_COMPARE(exchange(*socket, R"({"jsonrpc":"2.0","id":7,"method":"no.such"})")["error"]["data"]["code"].to_std_string(), std::string("unknown_command"));
}

//=============================================================================================================

void TestEngineControlChannel::callsTheRegistry()
{
    CommandRegistry registry;
    fill(registry);
    auto server = ControlServer::start(registry, ControlServer::Options{});
    MNE_VERIFY(server);
    MNE_COMPARE((*server)->token().size(), std::size_t{32});
    auto client = ControlClient::connect("127.0.0.1", (*server)->port(), (*server)->token(), "window", ControlClientKind::Operator);
    MNE_VERIFY2(client, client ? "" : client.error().message.c_str());
    MNE_VERIFY((*client)->connected());
    MNE_COMPARE((*client)->welcome()["client"]["access"].to_std_string(), std::string("act"));

    const CommandOutcome echoed = (*client)->call("test.echo", JSONObject{{"text", "hello"}});
    MNE_VERIFY(echoed);
    MNE_COMPARE(echoed->to_object()["echo"].to_std_string(), std::string("hello"));
    const CommandOutcome invalid = (*client)->call("test.echo", JSONObject{{"words", 3}});
    MNE_VERIFY(!invalid);
    MNE_COMPARE(invalid.error().code, std::string("invalid_params"));
    const CommandOutcome unknown = (*client)->call("test.unknown");
    MNE_VERIFY(!unknown);
    MNE_COMPARE(unknown.error().code, std::string("unknown_command"));
    const CommandOutcome failed = (*client)->call("test.fail");
    MNE_VERIFY(!failed);
    MNE_COMPARE(failed.error().code, std::string("busy"));
    MNE_COMPARE(failed.error().hint, std::string("later"));
    MNE_VERIFY((*client)->call("test.set"));
    // A command the registry's admission withholds answers with its reason, not as unknown
    registry.set_admission([](const CommandEntry& entry) -> std::optional<CommandError> {
        return entry.id == "test.set" ? std::optional<CommandError>(CommandError{"read_only", "a viewer", "use the full application"}) : std::nullopt;
    });
    const CommandOutcome withheld = (*client)->call("test.set");
    MNE_VERIFY(!withheld);
    MNE_COMPARE(withheld.error().code, std::string("read_only"));
    MNE_COMPARE(withheld.error().hint, std::string("use the full application"));

    const CommandOutcome described = (*client)->call("control.registry");
    MNE_VERIFY(described);
    MNE_COMPARE(described->to_object()["schema"].to_std_string(), std::string("mne-cpp.command-registry/1"));
    MNE_COMPARE(described->to_object()["commands"].to_array().size(), registry.size());
    const CommandOutcome clients = (*client)->call("control.clients");
    MNE_VERIFY(clients);
    MNE_COMPARE(clients->to_object()["clients"].to_array().size(), std::size_t{1});
    MNE_COMPARE(clients->to_object()["clients"][0]["name"].to_std_string(), std::string("window"));
}

//=============================================================================================================

void TestEngineControlChannel::checksTheEffectsOfReplacedCommands()
{
    std::atomic<int> changes{0};
    CommandRegistry registry;
    CommandEntry change;
    change.id = "test.switch";
    change.effects = EffectConfigure;
    change.handler = [&changes](const JSONObject&) -> CommandOutcome {
        return JSONValue(++changes);
    };
    CommandEntry read;
    read.id = change.id;
    read.effects = EffectObserve;
    read.handler = [&changes](const JSONObject&) -> CommandOutcome {
        return JSONValue(changes.load());
    };
    // A setup refresh replaces the command under the same name while its availability is checked.
    read.enabled = [&registry, change]() {
        return registry.add(change, true).has_value();
    };
    MNE_VERIFY(registry.add(std::move(read)));
    auto server = ControlServer::start(registry, ControlServer::Options{});
    MNE_VERIFY(server);
    auto agent = ControlClient::connect("127.0.0.1", (*server)->port(), (*server)->token(), "assistant", ControlClientKind::Agent);
    MNE_VERIFY(agent);
    ControlTrace trace;
    const auto first = (*agent)->call("test.switch", {}, 5s, trace);
    MNE_VERIFY(first);
    MNE_COMPARE(first->to_int(-1), 0);
    MNE_VERIFY(trace.trace_id == 0);
    const auto refused = (*agent)->call("test.switch", {}, 5s, trace);
    MNE_VERIFY(!refused && refused.error().code == "forbidden");
    MNE_VERIFY(trace.trace_id == 0);
    MNE_COMPARE(changes.load(), 0);
    (*server)->grant_agents(true);
    const auto next = (*agent)->call("test.switch", {}, 5s, trace);
    MNE_VERIFY(next);
    MNE_COMPARE(next->to_int(-1), 1);
    MNE_VERIFY(trace.trace_id != 0);
}

//=============================================================================================================

void TestEngineControlChannel::keepsAgentsObservingUntilTheOperatorGrants()
{
    // What the listeners and handlers write outlives the server and the clients, whose threads call them
    std::mutex mutex;
    std::vector<ControlChange> changes;
    CommandRegistry registry;
    fill(registry);
    auto server = ControlServer::start(registry, ControlServer::Options{});
    MNE_VERIFY(server);
    (*server)->set_change_listener([&](const ControlChange& change) {
        const std::lock_guard lock(mutex);
        changes.push_back(change);
    });
    auto agent = ControlClient::connect("127.0.0.1", (*server)->port(), (*server)->token(), "assistant", ControlClientKind::Agent);
    auto operatorClient = ControlClient::connect("127.0.0.1", (*server)->port(), (*server)->token(), "window", ControlClientKind::Operator);
    MNE_VERIFY(agent && operatorClient);

    MNE_VERIFY((*agent)->call("test.echo", JSONObject{{"text", "look"}}));
    const auto initialGain = (*agent)->call("devices/amp/gain");
    MNE_VERIFY(initialGain);
    MNE_COMPARE((*initialGain)["value"].to_double(), 1.0); // observing must not apply the schema default of 7
    const auto gainEntry = registry.find("devices/amp/gain");
    MNE_VERIFY(gainEntry);
    MNE_COMPARE(gainEntry->ui_hints["default"].to_double(), 7.0);
    MNE_VERIFY(!gainEntry->params["properties"]["value"].to_object().contains("default"));
    const CommandOutcome refused = (*agent)->call("test.set");
    MNE_VERIFY(!refused);
    MNE_COMPARE(refused.error().code, std::string("forbidden"));
    MNE_VERIFY(!refused.error().hint.empty());
    // Worded by what the command does, not by an acquisition every application would have
    MNE_VERIFY(refused.error().message.find("acquisition") == std::string::npos);
    MNE_VERIFY(refused.error().message.find("changes the session") != std::string::npos);
    MNE_COMPARE((*agent)->call("devices/amp/gain", JSONObject{{"value", 3.0}}).error().code, std::string("forbidden"));
    MNE_COMPARE((*agent)->call("control.grant").error().code, std::string("forbidden"));
    MNE_VERIFY(!(*server)->agents_may_act());

    // Malformed operator choices must neither change consent nor produce a change receipt.
    ControlTrace consent;
    for (const auto* method : {"control.grant", "control.revoke", "control.remember"}) {
        for (const auto& invalid : {JSONObject{{"always", "false"}}, JSONObject{{"alway", true}}, JSONObject{{"always", true}, {"extra", 1}}}) {
            const auto response = (*operatorClient)->call(method, invalid, 5s, consent);
            MNE_VERIFY(!response && response.error().code == "invalid_params");
            MNE_VERIFY(consent.trace_id == 0);
        }
    }
    const auto missingChoice = (*operatorClient)->call("control.remember");
    MNE_VERIFY(!missingChoice && missingChoice.error().code == "invalid_params");
    MNE_VERIFY(!(*server)->agents_may_act());
    MNE_VERIFY((*operatorClient)->call("control.grant", {}, 5s, consent));
    MNE_VERIFY((*server)->agents_may_act());
    ControlTrace setting;
    MNE_VERIFY((*agent)->call("test.set", {}, 5s, setting));
    ControlTrace gainTrace;
    const CommandOutcome gain = (*agent)->call("devices/amp/gain", JSONObject{{"value", 3.0}}, 5s, gainTrace);
    MNE_VERIFY(gain);
    MNE_COMPARE(gain->to_object()["value"].to_double(), 3.0);
    auto reused = gainTrace;
    const auto observed = (*agent)->call("devices/amp/gain", {}, 5s, reused);
    MNE_VERIFY(observed);
    MNE_COMPARE((*observed)["value"].to_double(), 3.0);
    MNE_VERIFY(reused.client_id == 0 && reused.trace_id == 0);
    MNE_VERIFY((*operatorClient)->call("control.revoke"));
    reused = gainTrace;
    MNE_COMPARE((*agent)->call("test.set", {}, 5s, reused).error().code, std::string("forbidden"));
    MNE_VERIFY(reused.client_id == 0 && reused.trace_id == 0);
    (*server)->grant_agents(true);
    MNE_VERIFY((*agent)->call("test.set"));
    (*server)->grant_agents(false);

    const std::lock_guard lock(mutex);
    // control.grant, test.set and the gain by the agent, control.revoke, the application's grant, test.set, its revoke
    MNE_COMPARE(changes.size(), std::size_t{7});
    MNE_COMPARE(changes[0].method, std::string("control.grant"));
    MNE_COMPARE(consent.client_id, changes[0].client.id);
    MNE_COMPARE(consent.trace_id, changes[0].trace_id);
    MNE_COMPARE(setting.client_id, changes[1].client.id);
    MNE_COMPARE(setting.trace_id, changes[1].trace_id);
    MNE_COMPARE(gainTrace.client_id, changes[2].client.id);
    MNE_COMPARE(gainTrace.trace_id, changes[2].trace_id);
    MNE_COMPARE(changes[0].client.kind, ControlClientKind::Operator);
    for (std::size_t i = 0; i < changes.size(); ++i) {
        MNE_VERIFY(changes[i].trace_id > 0);
        for (std::size_t j = 0; j < i; ++j) {
            MNE_VERIFY(changes[i].trace_id != changes[j].trace_id);
        }
    }
    MNE_COMPARE(changes[1].method, std::string("test.set"));
    MNE_COMPARE(changes[1].client.name, std::string("assistant"));
    MNE_COMPARE(changes[1].client.kind, ControlClientKind::Agent);
    MNE_COMPARE(changes[2].params["value"].to_double(), 3.0);
    MNE_COMPARE(changes[2].effects, std::uint32_t{EffectConfigure});
}

//=============================================================================================================

void TestEngineControlChannel::notifiesSubscribers()
{
    std::mutex mutex;
    std::vector<std::string> received;
    std::vector<std::string> all;
    CommandRegistry registry;
    fill(registry);
    auto server = ControlServer::start(registry, ControlServer::Options{});
    MNE_VERIFY(server);
    auto client = ControlClient::connect("127.0.0.1", (*server)->port(), (*server)->token(), "window", ControlClientKind::Operator);
    auto everything = ControlClient::connect("127.0.0.1", (*server)->port(), (*server)->token(), "logger", ControlClientKind::Agent);
    MNE_VERIFY(client && everything);
    (*client)->set_notification_handler([&](std::string_view method, const JSONObject& params) {
        const std::lock_guard lock(mutex);
        received.push_back(std::format("{}:{}", method, params["n"].to_int(-1)));
    });
    (*everything)->set_notification_handler([&](std::string_view method, const JSONObject&) {
        const std::lock_guard lock(mutex);
        all.emplace_back(method);
    });
    const CommandOutcome topics = (*client)->subscribe({"custom.topic", "registry.changed"});
    MNE_VERIFY(topics);
    MNE_COMPARE(topics->to_object()["topics"].to_array().size(), std::size_t{2});
    MNE_VERIFY((*everything)->subscribe({"*"}));

    MNE_COMPARE((*server)->publish("custom.topic", JSONObject{{"n", 1}}), std::size_t{2});
    MNE_COMPARE((*server)->publish("other.topic", JSONObject{{"n", 2}}), std::size_t{1});
    CommandEntry added;
    added.id = "test.added";
    added.handler = [](const JSONObject&) -> CommandOutcome {
        return JSONValue(JSONObject());
    };
    MNE_VERIFY(registry.add(std::move(added)));
    MNE_TRY_VERIFY_WITH_TIMEOUT(
        [&] {
            const std::lock_guard lock(mutex);
            return received.size() == 2 && all.size() == 3;
        }(),
        5000);
    {
        const std::lock_guard lock(mutex);
        MNE_COMPARE(received[0], std::string("custom.topic:1"));
        MNE_COMPARE(received[1], std::string("registry.changed:-1"));
    }
    MNE_VERIFY((*client)->call("control.unsubscribe", JSONObject{{"topics", JSONArray{"custom.topic"}}}));
    MNE_COMPARE((*server)->publish("custom.topic", JSONObject{{"n", 3}}), std::size_t{1});

    // A policy change must take effect even for an idle agent subscribed
    // before the refusal. Only the operator still receives the event.
    MNE_VERIFY((*client)->subscribe({"custom.topic"}));
    MNE_VERIFY((*client)->call("control.grant"));
    const auto policy = m_settings.path() / "policy.json";
    MNE_VERIFY(write_setting(user_settings_file(), "agents", "allowed", JSONValue(true)));
    MNE_VERIFY(write_setting(policy, "agents", "allowed", JSONValue(false)));
    const auto delivered = (*server)->publish("custom.topic", JSONObject{{"n", 4}});
    MNE_VERIFY(write_setting(policy, "agents", "allowed", JSONValue(nullptr)));
    MNE_COMPARE(delivered, std::size_t{1});
    MNE_VERIFY(!(*server)->agents_may_act());
    MNE_VERIFY((*server)->agent_grant().refused);
    MNE_VERIFY((*client)->call("control.registry"));
    MNE_COMPARE((*client)->call("control.grant").error().code, std::string("refused"));
    MNE_COMPARE((*everything)->call("control.registry").error().code, std::string("forbidden"));
    MNE_COMPARE((*server)->publish("custom.topic", JSONObject{{"n", 5}}), std::size_t{1});
    MNE_VERIFY((*client)->call("control.clients"));
    MNE_VERIFY(!(*everything)->call("test.set"));
    {
        const std::lock_guard lock(mutex);
        MNE_COMPARE(received.back(), std::string("custom.topic:5"));
        MNE_COMPARE(std::ranges::count(all, "custom.topic"), 2);
    }

    // Revocation during a command: the handler completed, but its result
    // cannot leave the server. Restoring consent requires a new session.
    CommandEntry changeConsent;
    changeConsent.id = "test.pending";
    changeConsent.effects = EffectObserve;
    changeConsent.handler = [](const JSONObject&) -> CommandOutcome {
        if (!write_setting(user_settings_file(), "agents", "allowed", JSONValue(false))) {
            return std::unexpected(CommandError{"write_error", "Failed to write test settings.", {}});
        }
        return JSONValue("private result");
    };
    MNE_VERIFY(registry.add(std::move(changeConsent)));
    auto running = ControlServer::start(registry, ControlServer::Options{});
    MNE_VERIFY(running);
    auto active = ControlClient::connect("127.0.0.1", (*running)->port(), (*running)->token(), "active", ControlClientKind::Agent);
    MNE_VERIFY(active && (*active)->call("control.registry"));
    const CommandOutcome pending = (*active)->call("test.pending");
    MNE_VERIFY(write_setting(user_settings_file(), "agents", "allowed", JSONValue(true)));
    MNE_VERIFY(!pending && pending.error().code == "forbidden" && pending.error().hint.contains("restart"));
    MNE_VERIFY(!(*active)->call("control.registry"));
    auto restored = ControlServer::start(registry, ControlServer::Options{});
    MNE_VERIFY(restored);
    auto fresh = ControlClient::connect("127.0.0.1", (*restored)->port(), (*restored)->token(), "fresh", ControlClientKind::Agent);
    MNE_VERIFY(fresh && (*fresh)->call("control.registry"));
}

//=============================================================================================================

void TestEngineControlChannel::reportsClientsAndStops()
{
    std::mutex mutex;
    std::vector<std::string> events;
    CommandRegistry registry;
    fill(registry);
    auto server = ControlServer::start(registry, ControlServer::Options{});
    MNE_VERIFY(server);
    (*server)->set_client_listener([&](const ControlClientInfo& client, bool connected) {
        const std::lock_guard lock(mutex);
        events.push_back(std::format("{} {} {}", client.name, to_string(client.kind), connected ? "in" : "out"));
    });
    {
        auto client = ControlClient::connect("127.0.0.1", (*server)->port(), (*server)->token(), "brief", ControlClientKind::Agent);
        MNE_VERIFY(client);
        MNE_COMPARE((*server)->clients().size(), std::size_t{1});
        MNE_COMPARE((*server)->clients().front().to_json()["access"].to_std_string(), std::string("observe"));
    }
    MNE_TRY_VERIFY_WITH_TIMEOUT(
        [&] {
            const std::lock_guard lock(mutex);
            return events.size() == 2;
        }(),
        5000);
    {
        const std::lock_guard lock(mutex);
        MNE_COMPARE(events[0], std::string("brief agent in"));
        MNE_COMPARE(events[1], std::string("brief agent out"));
    }
    auto client = ControlClient::connect("127.0.0.1", (*server)->port(), (*server)->token(), "stays", ControlClientKind::Operator);
    MNE_VERIFY(client);
    (*server)->stop();
    (*server)->stop();
    MNE_TRY_VERIFY_WITH_TIMEOUT(!(*client)->connected(), 5000);
    const CommandOutcome after = (*client)->call("test.echo", JSONObject{{"text", "x"}}, 1s);
    MNE_VERIFY(!after);
    MNE_COMPARE(after.error().code, std::string("disconnected"));
    (*client)->close();
    (*client)->close();
}

//=============================================================================================================

void TestEngineControlChannel::writesFindsAndRemovesInstanceFiles()
{
    MNE_COMPARE(instances_dir(), m_settings.path() / "instances");
    CommandRegistry registry;
    fill(registry);
    auto server = ControlServer::start(registry, ControlServer::Options{});
    MNE_VERIFY(server);

    ApplicationInstance instance;
    instance.application = "test_app";
    instance.version = "3.0.0";
    instance.pid = current_process_id();
    instance.port = (*server)->port();
    instance.token = (*server)->token();
    instance.devices = {"meg", "eeg"};
    instance.setup = "auditory";
    instance.started = "2026-12-06T10:00:00.000Z";
    const auto file = write_instance_file(instance);
    MNE_VERIFY2(file, file ? "" : file.error().message.c_str());
    MNE_COMPARE(file->filename().string(), std::format("test_app-{}.json", instance.pid));
    MNE_COMPARE(instance.file, *file);
#ifndef _WIN32
    const auto perms = std::filesystem::status(*file).permissions();
    MNE_VERIFY((perms & (std::filesystem::perms::group_all | std::filesystem::perms::others_all)) == std::filesystem::perms::none);
#endif
    ApplicationInstance bad;
    MNE_COMPARE(write_instance_file(bad).error().code, EngineErrorCode::InvalidParameter);

    // A file whose process is gone is stale
    ApplicationInstance stale = instance;
    stale.pid = 2147483000;
    MNE_VERIFY(write_instance_file(stale));
    MNE_VERIFY(std::filesystem::exists(stale.file));
    {
        std::ofstream(instances_dir() / "broken.json") << "{ not json";
    }

    const std::vector<ApplicationInstance> found = find_instances("test_app");
    MNE_COMPARE(found.size(), std::size_t{1});
    MNE_COMPARE(found.front().pid, instance.pid);
    MNE_COMPARE(found.front().port, instance.port);
    MNE_COMPARE(found.front().token, instance.token);
    MNE_COMPARE(found.front().devices, instance.devices);
    MNE_COMPARE(found.front().setup, std::string("auditory"));
    MNE_COMPARE(found.front().protocol, std::string("mne-cpp.control/1"));
    MNE_VERIFY(!std::filesystem::exists(stale.file));
    MNE_VERIFY(find_instances("other_app").empty());
    MNE_COMPARE(find_instances().size(), std::size_t{1});

    auto client = ControlClient::connect(found.front(), "finder", ControlClientKind::Agent);
    MNE_VERIFY2(client, client ? "" : client.error().message.c_str());
    MNE_VERIFY((*client)->call("test.echo", JSONObject{{"text", "found"}}));

    MNE_VERIFY(remove_instance_file(instance));
    MNE_VERIFY(!remove_instance_file(instance));
    MNE_VERIFY(find_instances("test_app").empty());

    // Local control uses the same registry, token and grants. Discovery follows
    // the socket address in the instance file, with no secondary TCP listener.
    ControlServer::Options local;
    local.address = "local";
    local.port = 11;
    const auto invalid = ControlServer::start(registry, local);
    MNE_VERIFY(!invalid && invalid.error().code == EngineErrorCode::InvalidParameter);
    local.port = 0;
    auto session = ControlServer::start(registry, local);
    MNE_VERIFY2(session, session ? "" : session.error().message.c_str());
    instance.host = (*session)->address();
    instance.port = (*session)->port();
    instance.token = (*session)->token();
    MNE_COMPARE(instance.port, 0);
    MNE_VERIFY(instance.host.starts_with("unix:"));
    const auto endpoint = path_from_utf8(instance.host.substr(5));
    MNE_VERIFY(endpoint.is_absolute() && std::filesystem::is_directory(endpoint.parent_path()));
    MNE_COMPARE(instance.endpoint(), instance.host);
#ifndef _WIN32
    MNE_VERIFY(std::filesystem::is_socket(endpoint));
    const auto access = std::filesystem::status(endpoint.parent_path()).permissions();
    MNE_VERIFY((access & (std::filesystem::perms::group_all | std::filesystem::perms::others_all)) == std::filesystem::perms::none);
#endif
    MNE_VERIFY(write_instance_file(instance));
    const auto sockets = find_instances(instance.application);
    MNE_COMPARE(sockets.size(), std::size_t{1});
    MNE_COMPARE(sockets.front().host, instance.host);
    MNE_VERIFY(!TCPSocket::connect("unix:relative", 0, 100ms));
    MNE_VERIFY(!TCPSocket::connect(instance.host + std::string(200, 'x'), 0, 100ms));
    MNE_VERIFY(!TCPSocket::connect(instance.host, 1, 100ms));
    const auto wrong = ControlClient::connect(instance.host, 0, "wrong", "unknown", ControlClientKind::Agent, 2s);
    MNE_VERIFY(!wrong && wrong.error().message.contains("wrong token"));
    auto connected = ControlClient::connect(sockets.front(), "finder", ControlClientKind::Agent);
    MNE_VERIFY2(connected, connected ? "" : connected.error().message.c_str());
    const auto echoed = (*connected)->call("test.echo", JSONObject{{"text", "local"}});
    MNE_VERIFY(echoed && (*echoed)["echo"].to_string() == "local");
    auto denied = (*connected)->call("test.set");
    MNE_VERIFY(!denied && denied.error().code == "forbidden");
    auto window = ControlClient::connect(sockets.front(), "operator", ControlClientKind::Operator);
    MNE_VERIFY(window && (*window)->call("control.grant"));
    MNE_VERIFY((*connected)->call("test.set"));
    (*session)->stop();
    MNE_VERIFY(!std::filesystem::exists(endpoint.parent_path()));
    MNE_VERIFY(!ControlClient::connect(sockets.front(), "late", ControlClientKind::Agent, 200ms));
    MNE_VERIFY(remove_instance_file(instance));
}

//=============================================================================================================

void TestEngineControlChannel::sharesDisplayRingsWithAnotherProcess()
{
    const auto provider = std::make_shared<SharedDisplayMemoryProvider>(std::format("mnet{}", current_process_id()));
    MNE_COMPARE(provider->allocated(), std::size_t{0});
    MNE_VERIFY(SharedDisplayMemoryProvider().prefix().starts_with("mne"));
    MNE_COMPARE(SharedDisplayMemoryProvider("a-very-long-prefix-beyond-the-limit").prefix().size(), std::size_t{18});

    DisplayOutput display(DisplayOutput::Settings{.decimation = 1, .picks = {}, .seconds = 1.0, .name = "test/view", .memory = provider});
    const std::vector<SignalInfo> inputs{{.channels = 3, .sfreq = 100.0, .info = nullptr, .geometry = {}}};
    MNE_VERIFY(display.prepare(inputs, 10));
    MNE_COMPARE(provider->allocated(), std::size_t{1});
    const std::shared_ptr<DisplayRing> ring = display.ring();
    MNE_VERIFY(ring);
    const std::string segment(ring->memory()->name());
    MNE_VERIFY(segment.starts_with(provider->prefix()));

    Eigen::MatrixXd block(3, 10);
    std::uint64_t first = 0;
    for (int b = 0; b < 4; ++b, first += 10) {
        for (Eigen::Index s = 0; s < 10; ++s) {
            for (Eigen::Index c = 0; c < 3; ++c) {
                block(c, s) = ring_value(c, first + static_cast<std::uint64_t>(s));
            }
        }
        const std::vector<BlockView> views{BlockView(block.data(), 3, 10, first, 100.0)};
        MNE_VERIFY(display.process(views, {}));
    }
    MNE_COMPARE(ring->written(), std::uint64_t{40});

    // Another process maps the segment by its name, attaches and reads every frame
    const ProcessResult reader = run_process(executable_dir() / kSelf,
                                             std::vector<std::string>{std::string(kRingReader), segment, "40"});
    MNE_VERIFY2(reader.ok(), std::format("reader exit code {}: {}", reader.exit_code, reader.std_err).c_str());
    MNE_COMPARE(ring->available(), Eigen::Index{0});

    // And this process too, through the same name
    for (Eigen::Index s = 0; s < 10; ++s) {
        for (Eigen::Index c = 0; c < 3; ++c) {
            block(c, s) = ring_value(c, 40 + static_cast<std::uint64_t>(s));
        }
    }
    const std::vector<BlockView> views{BlockView(block.data(), 3, 10, 40, 100.0)};
    MNE_VERIFY(display.process(views, {}));
    auto memory = SharedDisplayMemory::attach(segment);
    MNE_VERIFY(memory);
    MNE_COMPARE(std::string((*memory)->name()), segment);
    auto attached = DisplayRing::attach(*memory);
    MNE_VERIFY(attached);
    Eigen::MatrixXd frames;
    std::vector<std::uint64_t> samples;
    MNE_COMPARE((*attached)->read(frames, samples), Eigen::Index{10});
    MNE_COMPARE(samples.front(), std::uint64_t{40});
    MNE_COMPARE(frames(2, 9), ring_value(2, 49));

    const auto missing = SharedDisplayMemory::attach(std::format("mnet{}-none", current_process_id()));
    MNE_VERIFY(!missing);
    MNE_COMPARE(missing.error().code, EngineErrorCode::UnknownData);
    MNE_COMPARE(SharedDisplayMemory::create("bad name", 64).error().code, EngineErrorCode::Failed);
}

//=============================================================================================================

void TestEngineControlChannel::ordersAndRemembersTheGrant()
{
    // Precedence (D67): the policy and the consent switch refuse; then a revocation for this session, the session
    // grant, the remembered grant
    const std::uint32_t configure = EffectConfigure;
    const std::uint32_t stimulate = EffectStimulate;
    AgentGrant grant;
    MNE_COMPARE(grant.level(), AgentGrantLevel::Observe);
    MNE_VERIFY(grant.allows(EffectObserve) && !grant.allows(configure));
    grant.remembered = true;
    MNE_COMPARE(grant.level(), AgentGrantLevel::Remembered);
    MNE_VERIFY(grant.allows(configure | EffectRecord | EffectAcquire | EffectWriteFile) && !grant.allows(stimulate) && !grant.allows(configure | stimulate));
    grant.session = SessionGrant::Granted;
    MNE_COMPARE(grant.level(), AgentGrantLevel::Session);
    MNE_VERIFY(grant.allows(stimulate));
    MNE_VERIFY(!grant.allows(EffectConfigure | EffectConsent)); // never an agent's
    grant.session = SessionGrant::Revoked;
    MNE_COMPARE(grant.level(), AgentGrantLevel::Observe);
    grant.session = SessionGrant::Granted;
    grant.refused = true;
    MNE_COMPARE(grant.level(), AgentGrantLevel::Refused);
    MNE_VERIFY(!grant.may_act() && !grant.allows(configure) && !grant.allows(EffectObserve)); // not even observing (D67)
    MNE_COMPARE(grant.to_json()["level"].to_std_string(), std::string("refused"));

    // Remembered per application in settings.json, beside the other settings; the policy and the switch win over it
    const TemporaryDirectory dir("test_engine_control_channel");
    MNE_VERIFY(dir.is_valid());
    const std::filesystem::path settings = dir.path() / "settings.json";
    const std::filesystem::path policy = dir.path() / "policy.json";
    MNE_VERIFY(write_setting(settings, "updates", "check_at_startup", JSONValue(false)).has_value());
    MNE_VERIFY(!read_remembered_grant(settings, "mne_browse"));
    MNE_VERIFY(write_remembered_grant(settings, "mne_browse", true).has_value());
    MNE_VERIFY(write_remembered_grant(settings, "mne_scan", true).has_value());
    MNE_VERIFY(read_remembered_grant(settings, "mne_browse") && read_remembered_grant(settings, "mne_scan") && !read_remembered_grant(settings, "mne_analyze"));
    MNE_COMPARE(read_setting(settings, "agents", "act").value_or(JSONValue())["mne_browse"].to_bool(), true);
    MNE_COMPARE(read_setting(settings, "updates", "check_at_startup").value_or(JSONValue(true)).to_bool(), false);
    MNE_VERIFY(write_remembered_grant(settings, "mne_scan", false).has_value());
    MNE_VERIFY(!read_remembered_grant(settings, "mne_scan") && read_remembered_grant(settings, "mne_browse"));
    const std::vector<std::filesystem::path> none;
    const std::vector<std::filesystem::path> policies{policy};
    AgentGrant started = read_agent_grant(settings, none, "mne_browse");
    MNE_VERIFY(started.remembered && !started.refused && started.level() == AgentGrantLevel::Remembered);
    MNE_VERIFY(write_setting(settings, "agents", "allowed", JSONValue(false)).has_value());
    started = read_agent_grant(settings, none, "mne_browse");
    MNE_COMPARE(started.level(), AgentGrantLevel::Refused);
    MNE_VERIFY(write_setting(settings, "agents", "allowed", JSONValue(true)).has_value());
    MNE_VERIFY(write_setting(policy, "agents", "allowed", JSONValue(false)).has_value());
    MNE_COMPARE(read_agent_grant(settings, policies, "mne_browse").level(), AgentGrantLevel::Refused);
}

//=============================================================================================================

void TestEngineControlChannel::auditsAgentCallsBeforeAndAfterDispatch()
{
    CommandRegistry registry;
    fill(registry);
    std::mutex mutex;
    std::vector<std::string> events;
    ControlServer::Options options;
    options.agent_audit = [&](const ControlClientInfo& client, const AgentGrant& grant, std::string_view method,
                              const JSONObject& params, std::string_view outcome) {
        const std::lock_guard lock(mutex);
        events.push_back(client.name + (grant.may_act() ? ":act:" : ":observe:") + std::string(method) + ":" +
                         params["text"].to_std_string() + ":" + std::string(outcome));
        return method != "test.fail";
    };
    auto server = ControlServer::start(registry, options);
    MNE_VERIFY(server);
    auto agent = ControlClient::connect("127.0.0.1", (*server)->port(), (*server)->token(), "assistant", ControlClientKind::Agent);
    MNE_VERIFY(agent);
    MNE_VERIFY((*agent)->call("test.echo", JSONObject{{"text", "hello"}}));
    MNE_VERIFY(!(*agent)->call("test.set"));
    MNE_VERIFY(!(*agent)->call("control.grant"));
    (*server)->grant_agents(true);
    MNE_VERIFY((*agent)->call("test.set"));
    MNE_COMPARE((*agent)->call("test.fail").error().code, std::string("audit_unavailable"));
    const std::lock_guard lock(mutex);
    const std::vector<std::string> expected{
        "assistant:observe:test.echo:hello:", "assistant:observe:test.echo:hello:ok",
        "assistant:observe:test.set::", "assistant:observe:test.set::forbidden",
        "assistant:observe:control.grant::", "assistant:observe:control.grant::forbidden",
        "assistant:act:test.set::", "assistant:act:test.set::ok", "assistant:act:test.fail::"};
    MNE_VERIFY(events == expected);
}

//=============================================================================================================

void TestEngineControlChannel::keepsTheRememberedGrantWithinItsLimits()
{
    CommandRegistry registry;
    fill(registry);
    ControlServer::Options options;
    options.remembered = true;
    auto server = ControlServer::start(registry, options);
    MNE_VERIFY(server);
    std::mutex mutex;
    std::vector<bool> remembered;
    (*server)->set_remember_listener([&](bool always) {
        const std::lock_guard lock(mutex);
        remembered.push_back(always);
    });
    auto agent = ControlClient::connect("127.0.0.1", (*server)->port(), (*server)->token(), "assistant", ControlClientKind::Agent);
    auto operatorClient = ControlClient::connect("127.0.0.1", (*server)->port(), (*server)->token(), "window", ControlClientKind::Operator);
    MNE_VERIFY(agent && operatorClient);

    // A new instance with a remembered grant: agents act at once, but never stimulate nor change what they may do
    MNE_VERIFY((*server)->agents_may_act());
    MNE_VERIFY((*agent)->call("test.set"));
    const CommandOutcome stimulation = (*agent)->call("test.stimulate");
    MNE_VERIFY(!stimulation && stimulation.error().code == "forbidden" && stimulation.error().message.contains("remembered grant never covers"));
    const CommandOutcome consent = (*agent)->call("test.grant");
    MNE_VERIFY(!consent && consent.error().code == "forbidden" && !consent.error().hint.empty());
    MNE_COMPARE((*agent)->call("control.grant", JSONObject{{"always", true}}).error().code, std::string("forbidden"));
    MNE_VERIFY((*operatorClient)->call("test.grant")); // the operator may

    // The operator's grant for this session covers stimulation; revoked for this session, even the remembered grant
    // is suspended; revoked always, it is forgotten
    MNE_VERIFY((*operatorClient)->call("control.grant"));
    MNE_VERIFY((*agent)->call("test.stimulate"));
    MNE_VERIFY((*operatorClient)->call("control.revoke"));
    MNE_COMPARE((*agent)->call("test.set").error().code, std::string("forbidden"));
    MNE_VERIFY((*server)->agent_grant().remembered);
    const CommandOutcome forgotten = (*operatorClient)->call("control.revoke", JSONObject{{"always", true}});
    MNE_VERIFY(forgotten && !(*forgotten)["remembered"].to_bool(true) && (*forgotten)["level"].to_std_string() == "observe");
    MNE_VERIFY((*operatorClient)->call("control.grant", JSONObject{{"always", true}}));
    MNE_VERIFY((*server)->agent_grant().remembered && (*server)->agent_grant().level() == AgentGrantLevel::Session);
    {
        const std::lock_guard lock(mutex);
        MNE_COMPARE(remembered, (std::vector<bool>{false, true}));
    }

    // The operator's setting remembers or forgets the grant without changing this session's; an agent may do neither
    MNE_COMPARE((*agent)->call("control.remember", JSONObject{{"always", false}}).error().code, std::string("forbidden"));
    const CommandOutcome kept = (*operatorClient)->call("control.remember", JSONObject{{"always", false}});
    MNE_VERIFY(kept && !(*kept)["remembered"].to_bool(true) && (*kept)["level"].to_std_string() == "session");
    MNE_VERIFY((*operatorClient)->call("control.remember", JSONObject{{"always", true}}));
    MNE_VERIFY((*server)->agent_grant().remembered);
    {
        const std::lock_guard lock(mutex);
        MNE_COMPARE(remembered, (std::vector<bool>{false, true, false, true}));
    }

    // A handler learns who calls it, with the grant at that moment, to refuse what it would run for an agent
    CommandEntry who;
    who.id = "test.who";
    who.effects = EffectObserve;
    who.handler = [](const JSONObject&) -> CommandOutcome {
        const std::optional<ControlCaller> caller = ControlServer::calling_client();
        if (!caller) {
            return JSONValue(JSONObject{{"caller", nullptr}});
        }
        const std::optional<CommandError> stimulate = agent_refusal("test.stimulate", EffectStimulate, caller->grant);
        return JSONValue(JSONObject{{"caller", to_string(caller->client.kind)}, {"level", agent_grant_level_name(caller->grant.level())}, {"stimulate", !stimulate}});
    };
    MNE_VERIFY(registry.add(std::move(who)));
    const CommandOutcome agentCalls = (*agent)->call("test.who");
    MNE_VERIFY(agentCalls && (*agentCalls)["caller"].to_std_string() == "agent" && (*agentCalls)["level"].to_std_string() == "session" && (*agentCalls)["stimulate"].to_bool());
    const CommandOutcome operatorCalls = (*operatorClient)->call("test.who");
    MNE_VERIFY(operatorCalls && (*operatorCalls)["caller"].to_std_string() == "operator");
    MNE_VERIFY(!ControlServer::calling_client());
    MNE_VERIFY(registry.invoke("test.who", JSONObject{}).value()["caller"].is_null());
    // The refusal by itself: consent never, the rest as the grant allows, observing always
    const AgentGrant only = AgentGrant{.refused = false, .remembered = true, .session = SessionGrant::None};
    MNE_VERIFY(!agent_refusal("x", EffectObserve, AgentGrant{}));
    MNE_VERIFY(agent_refusal("x", EffectObserve, AgentGrant{.refused = true, .remembered = true, .session = SessionGrant::Granted})->message.contains("not allowed here at all"));
    MNE_VERIFY(agent_refusal("x", EffectConfigure, AgentGrant{})->message.contains("may only observe"));
    MNE_VERIFY(!agent_refusal("x", EffectConfigure, only));
    MNE_VERIFY(agent_refusal("x", EffectStimulate, only)->message.contains("remembered grant never covers"));
    MNE_VERIFY(agent_refusal("x", EffectConfigure | EffectConsent, AgentGrant{.refused = false, .remembered = false, .session = SessionGrant::Granted})->message.contains("only the person"));

    // Refused by the policy or the switch, nothing grants agents, not even the operator
    ControlServer::Options refusedOptions;
    refusedOptions.refused = true;
    refusedOptions.remembered = true;
    std::atomic<int> attempts{0};
    std::atomic<int> denials{0};
    refusedOptions.agent_audit = [&](const ControlClientInfo&, const AgentGrant& access, std::string_view, const JSONObject&, std::string_view outcome) {
        if (access.refused && outcome.empty()) {
            ++attempts;
        } else if (access.refused && outcome == "forbidden") {
            ++denials;
        }
        return true;
    };
    auto refusing = ControlServer::start(registry, refusedOptions);
    MNE_VERIFY(refusing);
    auto agent2 = ControlClient::connect("127.0.0.1", (*refusing)->port(), (*refusing)->token(), "assistant", ControlClientKind::Agent);
    auto operator2 = ControlClient::connect("127.0.0.1", (*refusing)->port(), (*refusing)->token(), "window", ControlClientKind::Operator);
    MNE_VERIFY(agent2 && operator2);
    MNE_VERIFY(!(*refusing)->agents_may_act());
    const JSONObject topics{{"topics", JSONArray{"observe.status", "events.appended"}}};
    for (const auto* method : {"control.registry", "control.clients", "control.subscribe"}) {
        const auto params = std::string_view(method) == "control.subscribe" ? topics : JSONObject{};
        const CommandOutcome refused = (*agent2)->call(method, params);
        MNE_VERIFY(!refused && refused.error().code == "forbidden");
        MNE_VERIFY((*operator2)->call(method, params));
    }
    const CommandOutcome refusedSet = (*agent2)->call("test.set");
    MNE_VERIFY(!refusedSet && refusedSet.error().message.contains("policy or the consent switch"));
    MNE_COMPARE((*operator2)->call("control.grant").error().code, std::string("refused"));
    MNE_COMPARE((*operator2)->call("control.remember", JSONObject{{"always", true}}).error().code, std::string("refused"));
    const CommandOutcome refusedLook = (*agent2)->call("test.echo", JSONObject{{"text", "look"}}); // not even observing (D67)
    MNE_VERIFY(!refusedLook && refusedLook.error().code == "forbidden" && refusedLook.error().message.contains("not allowed here at all"));
    MNE_VERIFY((*operator2)->call("test.echo", JSONObject{{"text", "look"}}));
    // Both special control methods and ordinary registry calls must record a refusal.
    // The operator's own requests do not enter the agent audit.
    MNE_COMPARE(attempts.load(), 5);
    MNE_COMPARE(denials.load(), 5);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    if (argc > 3 && std::string_view(argv[1]) == kRingReader) {
        return ring_reader(argv[2], argv[3]);
    }
    using MneTestSuite = TestEngineControlChannel;
    return mne::test::run<TestEngineControlChannel>("TestEngineControlChannel", {MNE_TEST(refusesWrongTokensAndBadRequests), MNE_TEST(restrictsBrowserUpgrades), MNE_TEST(observesThroughBrowser), MNE_TEST(callsTheRegistry), MNE_TEST(keepsAgentsObservingUntilTheOperatorGrants), MNE_TEST(ordersAndRemembersTheGrant), MNE_TEST(keepsTheRememberedGrantWithinItsLimits), MNE_TEST(auditsAgentCallsBeforeAndAfterDispatch), MNE_TEST(notifiesSubscribers), MNE_TEST(reportsClientsAndStops), MNE_TEST(writesFindsAndRemovesInstanceFiles), MNE_TEST(checksTheEffectsOfReplacedCommands), MNE_TEST(sharesDisplayRingsWithAnotherProcess)}, argc, argv);
}
