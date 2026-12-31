//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     control_channel.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Definition of ControlServer and ControlClient.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "control_channel.h"
#include "application_instance.h"
#include "command_dispatch_p.h"
#include "control_websocket_p.h"
#include "mcp_clients.h"
#include "user_settings.h"
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/network/tcp_server.h>
#include <mne/network/tcp_socket.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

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

constexpr const char* kProtocol = "mne-cpp.control/1";
constexpr std::size_t kMaxLine = std::size_t{16} << 20U; // 16 MiB: a longer line closes the connection
constexpr std::chrono::milliseconds kPoll{100};          // how often a reading thread looks at its stop flag
constexpr std::chrono::milliseconds kReplyTimeout{5000}; // longest wait for a client to take a reply
constexpr std::chrono::milliseconds kPushTimeout{250};   // longest wait for a client to take a notification

constexpr int kParseError = -32700;
constexpr int kInvalidRequest = -32600;
constexpr int kMethodNotFound = -32601;
constexpr int kInvalidParams = -32602;
constexpr int kCommandFailed = -32000;
constexpr int kUnauthorized = -32001;
constexpr int kForbidden = -32003;

/** @return The JSON-RPC code of a structured error. */
int rpc_code(const CommandError& error)
{
    if (error.code == "parse_error") {
        return kParseError;
    }
    if (error.code == "invalid_request") {
        return kInvalidRequest;
    }
    if (error.code == "unknown_command") {
        return kMethodNotFound;
    }
    if (error.code == "invalid_params") {
        return kInvalidParams;
    }
    if (error.code == "unauthorized") {
        return kUnauthorized;
    }
    if (error.code == "forbidden") {
        return kForbidden;
    }
    return kCommandFailed;
}

/** @return The structured error of a JSON-RPC error object: its data, or one derived from its code. */
CommandError command_error_of(const JSONObject& error)
{
    const JSONObject data = error["data"].to_object(JSONObject());
    if (data.contains("code")) {
        return {data["code"].to_std_string(), data["message"].to_std_string(), data["hint"].to_std_string()};
    }
    std::string code = "failed";
    switch (error["code"].to_int()) {
        case kParseError:
            code = "parse_error";
            break;
        case kInvalidRequest:
            code = "invalid_request";
            break;
        case kMethodNotFound:
            code = "unknown_command";
            break;
        case kInvalidParams:
            code = "invalid_params";
            break;
        case kUnauthorized:
            code = "unauthorized";
            break;
        case kForbidden:
            code = "forbidden";
            break;
        default:
            break;
    }
    return {code, error["message"].to_std_string(), {}};
}

/** @return A JSON-RPC response with a result. */
JSONObject result_message(const JSONValue& id, JSONValue result, ControlTrace trace = {})
{
    JSONObject message{{"jsonrpc", "2.0"}, {"id", id}, {"result", std::move(result)}};
    // Keep correlation outside the command result. A handler can return any JSON type.
    if (trace.trace_id != 0) {
        message.insert("control_trace", JSONObject{{"client_id", static_cast<std::int64_t>(trace.client_id)}, {"trace_id", static_cast<std::int64_t>(trace.trace_id)}});
    }
    return message;
}

constexpr auto kRestoreAccess = "Check agents.allowed in settings.json (MNE Launcher, Settings) or policy.json. After permission is restored, restart the application and reconnect.";

/** @return What a command with @p effects does, in words for a client it is refused to, e.g. "writes files". */
std::string what_it_does(std::uint32_t effects)
{
    static constexpr std::array<std::pair<CommandEffect, std::string_view>, 6> kDoes{{{EffectAcquire, "starts or stops the acquisition"},
                                                                                      {EffectRecord, "starts or stops a recording"},
                                                                                      {EffectStimulate, "drives an output to a person"},
                                                                                      {EffectWriteFile, "writes files"},
                                                                                      {EffectNetwork, "talks to the network"},
                                                                                      {EffectConfigure, "changes the session"}}};
    std::string does;
    for (const auto& [effect, words] : kDoes) {
        if ((effects & effect) != 0) {
            does += does.empty() ? std::string(words) : std::format(" and {}", words);
        }
    }
    return does.empty() ? std::string("changes the session") : does;
}

/** @return A JSON-RPC response with an error; its data is the structured error. */
JSONObject error_message(const JSONValue& id, const CommandError& error)
{
    JSONObject body{{"code", rpc_code(error)}, {"message", error.message}, {"data", error.to_json()}};
    return JSONObject{{"jsonrpc", "2.0"}, {"id", id}, {"error", std::move(body)}};
}

/** @return @p message as one line of the wire format. */
std::string line_of(const JSONObject& message)
{
    std::string line = JSONDocument(message).to_json(JSONDocument::Compact);
    line += '\n';
    return line;
}

/** @return The bytes of a text. */
std::span<const std::byte> bytes_of(std::string_view text)
{
    return std::as_bytes(std::span<const char>(text.data(), text.size()));
}

/**
 * Splits what arrived into lines and hands each complete one to @p handle; keeps the rest.
 *
 * @return false if a line is longer than kMaxLine.
 */
template<class Handle>
bool take_lines(std::string& pending, const Handle& handle)
{
    std::size_t start = 0;
    for (std::size_t end = pending.find('\n'); end != std::string::npos; end = pending.find('\n', start)) {
        std::string_view line(pending.data() + start, end - start);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        if (!line.empty()) {
            handle(line);
        }
        start = end + 1;
    }
    pending.erase(0, start);
    return pending.size() <= kMaxLine;
}

/** One connection of the server. */
struct Connection
{
    explicit Connection(TCPSocket accepted)
    : socket(std::move(accepted))
    {
    }

    TCPSocket socket;
    std::mutex writeMutex;                     /**< Replies and notifications come from different threads. */
    std::thread thread;                        /**< Serves the connection. */
    std::atomic<bool> done{false};             /**< The thread has finished. */
    std::atomic<bool> closing{false};          /**< Closed: nothing is sent any more. */
    std::atomic<bool> closeAfterReply{false};  /**< Close once the current reply is sent, e.g. after a wrong token. */
    ControlClientInfo info;                    /**< Guarded by the server's mutex. */
    bool hello = false;                        /**< Guarded by the server's mutex. */
    std::set<std::string, std::less<>> topics; /**< Guarded by the server's mutex. */

    bool native = false;
    std::optional<detail::ControlWebSocket> browser; /**< Fixed before hello publishes the client. */

    /** An operator grant to native agents never widens the rights of the browser. */
    AgentGrant effectiveGrant(AgentGrant grant) const
    {
        return browser ? AgentGrant{.refused = grant.refused} : grant;
    }

    bool send(const JSONObject& message, std::chrono::milliseconds timeout)
    {
        if (!browser) {
            return write(line_of(message), timeout);
        }
        const auto text = JSONDocument(message).to_json(JSONDocument::Compact);
        if (text.size() > kMaxLine) {
            closeBrowser("\x03\xf1"); // 1009: message too large
            return false;
        }
        if (!is_utf8(text)) {
            closeBrowser("\x03\xef"); // 1007: invalid UTF-8
            return false;
        }
        return write(detail::ControlWebSocket::frame(1, text), timeout);
    }

    void closeBrowser(std::string_view reason)
    {
        write(detail::ControlWebSocket::frame(8, reason), kPushTimeout, true);
    }

    /** Choose the transport once. Never dispatch lines of an HTTP request as native commands. */
    template<typename Handler>
    bool receive(std::string& pending, std::string_view origin, std::uint16_t port, Handler handle)
    {
        using Socket = detail::ControlWebSocket;
        if (!browser && !native) {
            if (pending.empty()) {
                return true;
            }
            if (pending.front() >= 'A' && pending.front() <= 'Z') {
                const auto end = pending.find("\r\n\r\n");
                if (!origin.empty() && pending.front() == 'G' && end == std::string::npos && pending.size() <= Socket::kMaxHeaders) {
                    return true;
                }
                const auto response = end == std::string::npos ? std::string{} : Socket::upgrade(std::string_view(pending).substr(0, end + 4), origin, port);
                if (response.empty()) {
                    write("HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Length: 0\r\n\r\n", kReplyTimeout);
                    return false;
                }
                if (!write(response, kReplyTimeout)) {
                    return false;
                }
                browser.emplace();
                pending.erase(0, end + 4);
            } else {
                native = true;
            }
        }
        if (native) {
            return take_lines(pending, handle);
        }
        std::size_t offset = 0;
        while (!closing.load() && offset < pending.size()) {
            const auto part = browser->receive(std::string_view(pending).substr(offset), hello);
            if (part.kind == Socket::Kind::Incomplete) {
                break;
            }
            if (part.kind == Socket::Kind::Close) {
                closeBrowser(part.payload);
                return false;
            }
            if (part.kind == Socket::Kind::Ping) {
                write(Socket::frame(10, part.payload), kPushTimeout);
            } else if (part.kind == Socket::Kind::Text) {
                handle(part.payload);
            }
            offset += part.consumed;
        }
        pending.erase(0, offset);
        return true;
    }

    /** A client that does not take a message in time is closed. */
    bool write(std::string_view line, std::chrono::milliseconds timeout, bool last = false)
    {
        const std::lock_guard lock(writeMutex);
        if (closing.load()) {
            return false;
        }
        if (socket.write(bytes_of(line), timeout)) {
            closing.store(true);
            return false;
        }
        if (last) {
            closing.store(true);
        }
        return true;
    }
};

/** The caller of the command the control channel runs on this thread; null outside such a call. */
thread_local const ControlCaller* t_caller = nullptr;

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS

std::optional<CommandError> mne::agent_refusal(std::string_view method, std::uint32_t effects, const AgentGrant& grant)
{
    if ((effects & EffectConsent) != 0U) {
        return CommandError{"forbidden", std::format("'{}' changes what agents may do, which only the person at the application may", method), "ask the person at the application; an agent can never grant, revoke or remember its own rights"};
    }
    if (grant.level() == AgentGrantLevel::Refused) {
        return CommandError{"forbidden", std::format("'{}' {}, and agents are not allowed here at all: the administrator's policy or the consent switch refuses them", method, what_it_does(effects)),
                            kRestoreAccess};
    }
    if ((effects & ~std::uint32_t{EffectObserve}) == 0U || grant.allows(effects)) {
        return std::nullopt;
    }
    if (grant.may_act()) {
        return CommandError{"forbidden", std::format("'{}' {}, which the remembered grant never covers", method, what_it_does(effects)), "the person at the application grants agents to act in this session (control.grant, or Allow Agents to Act in its window)"};
    }
    return CommandError{"forbidden", std::format("'{}' {}, and agents may only observe until they may act", method, what_it_does(effects)), "the person at the application lets agents act in this session (control.grant, or Allow Agents to Act in its window)"};
}

//=============================================================================================================

std::optional<ControlCaller> ControlServer::calling_client()
{
    return t_caller != nullptr ? std::optional<ControlCaller>(*t_caller) : std::nullopt;
}
//=============================================================================================================

std::string_view mne::to_string(ControlClientKind kind) noexcept
{
    return kind == ControlClientKind::Operator ? "operator" : "agent";
}

//=============================================================================================================

JSONObject ControlClientInfo::to_json() const
{
    return JSONObject{{"id", static_cast<std::int64_t>(id)}, {"name", name}, {"kind", to_string(kind)}, {"access", may_act ? "act" : "observe"}};
}

//=============================================================================================================
// ControlServer
//=============================================================================================================

struct ControlServer::Impl
{
    Impl(CommandRegistry& commands, Options settings)
    : registry(commands)
    , options(std::move(settings))
    {
        grant.refused = options.refused;
        grant.remembered = options.remembered;
        grant.session = options.agents_may_act ? SessionGrant::Granted : SessionGrant::None;
    }

    CommandRegistry& registry;
    Options options;
    std::unique_ptr<TemporaryDirectory> socketDirectory; /**< Local only. Outlives the listening socket. */
    TCPServer listener;
    std::thread acceptor;
    std::atomic<bool> stopping{false};
    mutable std::mutex grantMutex; /**< The grant. */
    AgentGrant grant;
    std::function<void(bool always)> rememberListener;
    std::uint64_t registrySubscription = 0;

    mutable std::mutex mutex; /**< Connections, client infos, topics, listeners. */
    std::vector<std::shared_ptr<Connection>> connections;
    std::uint64_t nextClient = 1;
    std::atomic<std::uint64_t> nextTrace{1};
    ChangeListener changeListener;
    ClientListener clientListener;

    void accept_loop();
    void serve(const std::shared_ptr<Connection>& connection);
    std::optional<JSONObject> handle(Connection& connection, std::string_view line);
    JSONObject hello(Connection& connection, const JSONValue& id, const JSONObject& params);
    std::optional<JSONObject> dispatch(Connection& connection, const ControlClientInfo& client, const AgentGrant& access,
                                       const JSONValue& id, bool notification, std::string_view method, const JSONObject& params);
    std::optional<JSONObject> invoke(bool browser, const AgentGrant& access, const ControlClientInfo& client, const JSONValue& id, bool notification,
                                     std::string_view method, const JSONObject& params);
    std::size_t publish(std::string_view topic, const JSONObject& params);
    [[nodiscard]] AgentGrant current_grant() const;
    bool consent_refused();
    std::optional<CommandError> set_access(bool act, bool always, const ControlClientInfo& by, ControlTrace* trace = nullptr);
    bool remember(bool always);
    void report(const ControlChange& change);
};

//=============================================================================================================

void ControlServer::Impl::accept_loop()
{
    while (!stopping.load()) {
        auto accepted = listener.accept(kPoll);
        {
            const std::lock_guard lock(mutex);
            // Collect the threads of closed connections
            for (auto it = connections.begin(); it != connections.end();) {
                if ((*it)->done.load()) {
                    (*it)->thread.join();
                    it = connections.erase(it);
                } else {
                    ++it;
                }
            }
        }
        if (!accepted) {
            continue;
        }
        auto connection = std::make_shared<Connection>(std::move(*accepted));
        const std::lock_guard lock(mutex);
        connection->thread = std::thread([this, connection] { serve(connection); });
        connections.push_back(std::move(connection));
    }
}

//=============================================================================================================

void ControlServer::Impl::serve(const std::shared_ptr<Connection>& connection)
{
    std::string pending;
    std::array<std::byte, 65536> buffer{};
    const std::uint16_t browserPort = options.browser_origin.empty() ? 0 : listener.port();
    const auto helloDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!stopping.load() && !connection->closing.load()) {
        if (!connection->native && !connection->hello && (connection->browser || !pending.empty()) && std::chrono::steady_clock::now() > helloDeadline) {
            break;
        }
        auto received = connection->socket.read_some(buffer, kPoll);
        if (!received) {
            if (received.error() == std::errc::timed_out) {
                continue;
            }
            break;
        }
        pending.append(reinterpret_cast<const char*>(buffer.data()), *received);
        const bool fits = connection->receive(pending, options.browser_origin, browserPort, [&](std::string_view line) {
            if (connection->closing.load()) {
                return;
            }
            // The first hello must still disclose the refusal. Later replies can
            // contain data computed while the operator was withdrawing consent.
            const bool agent = connection->hello && connection->info.kind == ControlClientKind::Agent;
            if (auto reply = handle(*connection, line)) {
                if (agent && consent_refused()) {
                    connection->send(error_message((*reply)["id"], {"forbidden", "Agents are not allowed here at all. The administrator's policy or the consent switch refuses agents.", kRestoreAccess}), kReplyTimeout);
                } else {
                    connection->send(*reply, kReplyTimeout);
                }
            }
            if (connection->closeAfterReply.load()) {
                if (connection->browser) {
                    connection->closeBrowser("\x03\xf0"); // 1008: policy violation
                }
                connection->closing.store(true);
            }
        });
        if (!fits) {
            break;
        }
    }
    ControlClientInfo client;
    bool said = false;
    ClientListener notify;
    {
        const std::lock_guard lock(mutex);
        said = connection->hello;
        client = connection->info;
        connection->hello = false;
        notify = clientListener;
    }
    {
        const std::lock_guard lock(connection->writeMutex);
        connection->closing.store(true);
        connection->socket.close();
    }
    if (said && notify) {
        notify(client, false);
    }
    connection->done.store(true);
}

//=============================================================================================================

std::optional<JSONObject> ControlServer::Impl::handle(Connection& connection, std::string_view line)
{
    JSONParseError parseError;
    const JSONDocument document = JSONDocument::from_json(line, &parseError);
    if (!document.is_object()) {
        if (connection.browser) {
            return error_message(nullptr, {"parse_error", "Expected a JSON object.", "Send one JSON-RPC 2.0 request per WebSocket text message."});
        }
        return error_message(nullptr, {"parse_error", "the line is no JSON object", "send one JSON-RPC 2.0 request per line"});
    }
    const JSONObject& request = document.object();
    const bool notification = !request.contains("id");
    const JSONValue id = notification ? JSONValue(nullptr) : request["id"];
    if (request["jsonrpc"].to_string() != "2.0" || !request["method"].is_string()) {
        return error_message(id, {"invalid_request", "a request needs \"jsonrpc\": \"2.0\" and a method", {}});
    }
    if (request.contains("params") && !request["params"].is_object()) {
        return error_message(id, {"invalid_params", "the parameters must be an object", "pass named parameters"});
    }
    const std::string method = request["method"].to_std_string();
    const JSONObject params = request["params"].to_object(JSONObject());
    if (method == "control.hello") {
        return hello(connection, id, params);
    }
    ControlClientInfo client;
    {
        const std::lock_guard lock(mutex);
        if (!connection.hello) {
            return error_message(id, {"unauthorized", "say control.hello with the token first", "the token is in the application's instance file"});
        }
        client = connection.info;
    }
    if (client.kind == ControlClientKind::Agent) {
        consent_refused();
    }
    const AgentGrant access = connection.effectiveGrant(current_grant());
    client.may_act = client.kind == ControlClientKind::Operator || access.may_act();
    if (client.kind != ControlClientKind::Agent || !options.agent_audit) {
        return dispatch(connection, client, access, id, notification, method, params);
    }
    if (!options.agent_audit(client, access, method, params, {})) {
        return notification ? std::nullopt : std::optional<JSONObject>(error_message(id, {"audit_unavailable", "the agent call could not be logged", "ask the operator to check the audit log"}));
    }
    // Even for a notification, keep the outcome until it has been logged.
    auto response = dispatch(connection, client, access, id, false, method, params);
    const std::string outcome = response->contains("error") ? command_error_of((*response)["error"].to_object()).code : "ok";
    options.agent_audit(client, access, method, params, outcome);
    return notification ? std::nullopt : std::move(response);
}

//=============================================================================================================

std::optional<JSONObject> ControlServer::Impl::dispatch(Connection& connection, const ControlClientInfo& client, const AgentGrant& access,
                                                        const JSONValue& id, bool notification, std::string_view method, const JSONObject& params)
{
    // Policy-refused agents may authenticate to learn the refusal, but D67 also excludes registry
    // introspection, client names and subscriptions. These methods do not pass through invoke().
    if (client.kind == ControlClientKind::Agent && access.refused) {
        if (const auto refusal = agent_refusal(method, EffectObserve, access)) {
            return notification ? std::nullopt : std::optional<JSONObject>(error_message(id, *refusal));
        }
    }
    JSONValue result;
    ControlTrace trace;
    if (method == "control.registry") {
        result = registry.to_json();
    } else if (method == "control.subscribe" || method == "control.unsubscribe") {
        const std::vector<std::string> topics = params["topics"].to_array().to_string_list();
        const std::lock_guard lock(mutex);
        for (const std::string& topic : topics) {
            if (method == "control.subscribe") {
                connection.topics.insert(topic);
            } else {
                connection.topics.erase(topic);
            }
        }
        result = JSONObject{{"topics", JSONArray::from_string_list(std::vector<std::string>(connection.topics.begin(), connection.topics.end()))}};
    } else if (method == "control.clients") {
        JSONArray list;
        const std::lock_guard lock(mutex);
        for (const auto& other : connections) {
            if (other->hello) {
                ControlClientInfo info = other->info;
                info.may_act = info.kind == ControlClientKind::Operator || other->effectiveGrant(current_grant()).may_act();
                list.append(info.to_json());
            }
        }
        result = JSONObject{{"clients", list}};
    } else if (method == "control.grant" || method == "control.revoke") {
        if (client.kind != ControlClientKind::Operator) {
            return error_message(id, {"forbidden", "only an operator may grant or revoke access", "ask the operator at the acquisition computer"});
        }
        if (!params.empty() && (params.size() != 1 || !params["always"].is_bool())) {
            return error_message(id, {"invalid_params", "grant and revoke accept only an optional boolean 'always'", "omit it for the current session or send true to remember the choice"});
        }
        if (std::optional<CommandError> refused = set_access(method == "control.grant", params["always"].to_bool(false), client, &trace)) {
            return error_message(id, *refused);
        }
        result = current_grant().to_json();
    } else if (method == "control.remember") {
        // The operator's settings: always allow agents to act in this application, or no longer, without changing the
        // grant of this session
        if (client.kind != ControlClientKind::Operator) {
            return error_message(id, {"forbidden", "only an operator may remember or forget the grant of agents", "ask the person at the application; an agent can never grant, revoke or remember its own rights"});
        }
        if (params.size() != 1 || !params["always"].is_bool()) {
            return error_message(id, {"invalid_params", "control.remember needs a boolean 'always'", "send true to remember or false to forget the application grant"});
        }
        if (!remember(params["always"].to_bool(false))) {
            return error_message(id, {"refused", "agents are refused here: the administrator's policy or the consent switch refuses them", kRestoreAccess});
        }
        result = current_grant().to_json();
    } else {
        return invoke(connection.browser.has_value(), access, client, id, notification, method, params);
    }
    if (notification) {
        return std::nullopt;
    }
    return result_message(id, std::move(result), trace);
}

//=============================================================================================================

JSONObject ControlServer::Impl::hello(Connection& connection, const JSONValue& id, const JSONObject& params)
{
    if (params["token"].to_string() != options.token) {
        connection.closeAfterReply.store(true);
        return error_message(id, {"unauthorized", "wrong token", "read the token from the application's instance file"});
    }
    consent_refused();
    const JSONObject client = params["client"].to_object(JSONObject());
    if (connection.browser && client["kind"].to_string() != "agent") {
        connection.closeAfterReply.store(true);
        return error_message(id, {"forbidden", "The browser endpoint only accepts observing agents.", "Reconnect with client.kind set to agent."});
    }
    ControlClientInfo info;
    ClientListener notify;
    {
        const std::lock_guard lock(mutex);
        if (connection.hello) {
            return error_message(id, {"invalid_request", "This connection is already authenticated.", "Open a new connection to change clients."});
        }
        connection.info.id = nextClient++;
        connection.info.name = client["name"].to_std_string();
        connection.info.kind = client["kind"].to_string() == "operator" ? ControlClientKind::Operator : ControlClientKind::Agent;
        connection.info.may_act = connection.info.kind == ControlClientKind::Operator || connection.effectiveGrant(current_grant()).may_act();
        connection.hello = true;
        info = connection.info;
        notify = clientListener;
    }
    if (notify) {
        notify(info, true);
    }
    const AgentGrant now = connection.effectiveGrant(current_grant());
    JSONObject server{{"application", options.application}, {"version", options.version}, {"agents_may_act", now.may_act()}, {"grant", now.to_json()}};
    return result_message(id, JSONObject{{"protocol", kProtocol}, {"client", info.to_json()}, {"server", server}});
}

//=============================================================================================================

std::optional<JSONObject> ControlServer::Impl::invoke(bool browser, const AgentGrant& access, const ControlClientInfo& client, const JSONValue& id, bool notification,
                                                      std::string_view method, const JSONObject& params)
{
    const std::optional<CommandEntry> entry = registry.find(method);
    if (!entry) {
        // A command the registry withholds (a read-only profile) answers with the registry's reason
        if (std::optional<CommandError> withheld = registry.withheld(method)) {
            return error_message(id, *withheld);
        }
        return error_message(id, {"unknown_command", std::format("no method '{}'", method), "control.registry lists the methods"});
    }
    // Reading a parameter (no "value") only observes
    const bool reads = entry->kind == CommandKind::Parameter && !params.contains("value");
    const std::uint32_t effects = reads ? std::uint32_t{EffectObserve} : entry->effects;
    const bool changes = (effects & ~std::uint32_t{EffectObserve}) != 0;
    if (browser && changes) {
        return notification ? std::nullopt : std::optional<JSONObject>(error_message(id, {"forbidden", "Browser clients may only observe.", "Use the native application to change this session."}));
    }
    const ControlCaller caller{.client = client, .grant = access, .method = std::string(method), .params = changes ? params : JSONObject{}, .trace_id = changes ? nextTrace.fetch_add(1, std::memory_order_relaxed) : 0};
    // Refused by the policy or the consent switch, an agent does not even observe (D67)
    if ((changes || caller.grant.refused) && client.kind == ControlClientKind::Agent) {
        if (std::optional<CommandError> refused = agent_refusal(method, effects, caller.grant)) {
            return error_message(id, *refused);
        }
    }
    // The handler may ask who calls (calling_client()), e.g. ui.invoke for the window commands it runs
    const ControlCaller* outer = std::exchange(t_caller, &caller);
    // A device or setup change can replace the entry under the same id after the access check.
    // Invoke the exact handler whose effects we authorized and whose change we will report.
    const CommandOutcome outcome = detail::dispatch_command(method, params, entry->params, entry->when, entry->enabled, entry->handler);
    t_caller = outer;
    if (!outcome) {
        return notification ? std::nullopt : std::optional<JSONObject>(error_message(id, outcome.error()));
    }
    if (changes) {
        report(ControlChange{.client = client, .method = std::string(method), .params = params, .result = *outcome, .effects = effects, .trace_id = caller.trace_id});
    }
    if (notification) {
        return std::nullopt;
    }
    return result_message(id, *outcome, ControlTrace{client.id, caller.trace_id});
}

//=============================================================================================================

std::size_t ControlServer::Impl::publish(std::string_view topic, const JSONObject& params)
{
    std::vector<std::shared_ptr<Connection>> receivers;
    {
        const std::lock_guard lock(mutex);
        for (const auto& connection : connections) {
            if (connection->hello && !connection->closing.load() && (connection->topics.contains(topic) || connection->topics.contains("*"))) {
                receivers.push_back(connection);
            }
        }
    }
    // Only check settings for an agent subscriber. No settings I/O under
    // the connection or grant lock, or for an operator-only publication.
    const bool refused = std::ranges::any_of(receivers, [](const auto& connection) { return connection->info.kind == ControlClientKind::Agent; }) && consent_refused();
    const JSONObject message{{"jsonrpc", "2.0"}, {"method", std::string(topic)}, {"params", params}};
    return static_cast<std::size_t>(std::ranges::count_if(receivers, [&](const auto& connection) {
        if (refused && connection->info.kind != ControlClientKind::Operator) {
            return false;
        }
        // The access event must agree with hello and control.clients even after a native grant.
        if (connection->browser && topic == "control.access") {
            auto observer = AgentGrant{}.to_json();
            if (params.contains("by")) {
                observer.insert("by", params["by"]);
            }
            return connection->send(JSONObject{{"jsonrpc", "2.0"}, {"method", "control.access"}, {"params", observer}}, kPushTimeout);
        }
        return connection->send(message, kPushTimeout);
    }));
}

//=============================================================================================================

AgentGrant ControlServer::Impl::current_grant() const
{
    const std::lock_guard lock(grantMutex);
    return grant;
}

//=============================================================================================================

bool ControlServer::Impl::consent_refused()
{
    // Latch the refusal for this server. Turning the switch back on must
    // never revive a previous grant or send events to stale subscribers.
    if (!current_grant().refused && read_agent_consent(user_settings_file(), policy_files()).refused()) {
        const std::lock_guard lock(grantMutex);
        grant.refused = true;
    }
    return current_grant().refused;
}

//=============================================================================================================

std::optional<CommandError> ControlServer::Impl::set_access(bool act, bool always, const ControlClientInfo& by, ControlTrace* trace)
{
    AgentGrant now;
    std::function<void(bool)> remember;
    if (act) {
        consent_refused();
    }
    {
        const std::lock_guard lock(grantMutex);
        if (act && grant.refused) {
            return CommandError{"refused", "the administrator's policy or the consent switch refuses agents in MNE-CPP, so nothing grants them",
                                kRestoreAccess};
        }
        grant.session = act ? SessionGrant::Granted : SessionGrant::Revoked;
        if (always) {
            grant.remembered = act;
        }
        now = grant;
        if (always) {
            remember = rememberListener;
        }
    }
    if (remember) {
        remember(act);
    }
    JSONObject access = now.to_json();
    access.insert("by", by.to_json());
    publish("control.access", access);
    const auto traceId = nextTrace.fetch_add(1, std::memory_order_relaxed);
    if (trace) {
        *trace = ControlTrace{by.id, traceId};
    }
    report(ControlChange{.client = by, .method = act ? "control.grant" : "control.revoke", .params = JSONObject{{"always", always}}, .result = now.to_json(), .effects = EffectConfigure | EffectConsent, .trace_id = traceId});
    return std::nullopt;
}

//=============================================================================================================

void ControlServer::Impl::report(const ControlChange& change)
{
    ChangeListener notify;
    {
        const std::lock_guard lock(mutex);
        notify = changeListener;
    }
    if (notify) {
        notify(change);
    }
}

//=============================================================================================================

ControlServer::ControlServer(std::unique_ptr<Impl> impl)
: m_impl(std::move(impl))
{
}

//=============================================================================================================

ControlServer::~ControlServer()
{
    stop();
}

//=============================================================================================================

EngineExpected<std::unique_ptr<ControlServer>> ControlServer::start(CommandRegistry& registry, Options options)
{
    if (options.token.empty()) {
        options.token = random_token();
    }
    std::unique_ptr<TemporaryDirectory> directory;
    const char* transport = std::getenv("MNE_CPP_CONTROL_TRANSPORT"); // NOLINT(concurrency-mt-unsafe): read-only
    const bool local = options.address == "local" || (transport && std::string_view(transport) == "local");
    if (options.browser_origin.empty()) {
        if (const auto* origin = std::getenv("MNE_CPP_CONTROL_BROWSER_ORIGIN")) { // NOLINT(concurrency-mt-unsafe): read-only
            options.browser_origin = origin;
        }
    }
    if (!options.browser_origin.empty() && (local || options.address != "127.0.0.1" || !detail::ControlWebSocket::validOrigin(options.browser_origin))) {
        return engine_error(EngineErrorCode::InvalidParameter, "Browser observation requires a control server on 127.0.0.1 and an exact origin such as http://127.0.0.1:8080. Remove MNE_CPP_CONTROL_BROWSER_ORIGIN to disable it.");
    }
    if (options.address.starts_with("unix:")) {
        return engine_error(EngineErrorCode::InvalidParameter, "Use address 'local' for a private socket. The server chooses its path.");
    }
    if (local) {
        if (options.port != 0 || (options.address != "local" && options.address != "127.0.0.1")) {
            return engine_error(EngineErrorCode::InvalidParameter, "A local control socket needs no TCP port or network address. Leave the port at zero.");
        }
        directory = std::make_unique<TemporaryDirectory>("mne");
        if (!directory->is_valid()) {
            return engine_error(EngineErrorCode::Failed, "Cannot create a temporary directory for the local control socket.");
        }
#ifndef _WIN32
        std::error_code error;
        std::filesystem::permissions(directory->path(), std::filesystem::perms::owner_all, std::filesystem::perm_options::replace, error);
        if (error) {
            return engine_error(EngineErrorCode::Failed, std::format("Cannot make the local control directory private: {}", error.message()));
        }
#endif
        options.address = "unix:" + utf8_from_path(directory->file_path("control"));
    }
    auto listening = TCPServer::listen(options.address, options.port);
    if (!listening) {
        if (local) {
            const auto hint = listening.error() == std::errc::filename_too_long
                ? "Choose a shorter temporary directory."
                : "Check local socket support and write access to the temporary directory.";
            return engine_error(EngineErrorCode::Failed, std::format("Cannot open a local control socket: {}. {}", listening.error().message(), hint));
        }
        return engine_error(EngineErrorCode::Failed, std::format("cannot open the control channel on {}:{}: {}", options.address, options.port, listening.error().message()));
    }
    auto impl = std::make_unique<Impl>(registry, std::move(options));
    impl->socketDirectory = std::move(directory);
    impl->listener = std::move(*listening);
    Impl* state = impl.get();
    impl->registrySubscription = registry.subscribe([state](std::uint64_t version) {
        state->publish("registry.changed", JSONObject{{"version", static_cast<std::int64_t>(version)}});
    });
    impl->acceptor = std::thread([state] { state->accept_loop(); });
    return std::unique_ptr<ControlServer>(new ControlServer(std::move(impl))); // NOLINT(cppcoreguidelines-owning-memory): private constructor
}

//=============================================================================================================

void ControlServer::stop()
{
    if (!m_impl || m_impl->stopping.exchange(true)) {
        return;
    }
    m_impl->registry.unsubscribe(m_impl->registrySubscription);
    if (m_impl->acceptor.joinable()) {
        m_impl->acceptor.join();
    }
    std::vector<std::shared_ptr<Connection>> connections;
    {
        const std::lock_guard lock(m_impl->mutex);
        connections.swap(m_impl->connections);
    }
    for (const auto& connection : connections) {
        connection->closing.store(true);
        if (connection->thread.joinable()) {
            connection->thread.join();
        }
    }
    m_impl->listener = TCPServer();
    m_impl->socketDirectory.reset();
}

//=============================================================================================================

std::uint16_t ControlServer::port() const noexcept
{
    return m_impl->listener.port();
}

//=============================================================================================================

const std::string& ControlServer::address() const noexcept
{
    return m_impl->options.address;
}

//=============================================================================================================

const std::string& ControlServer::token() const noexcept
{
    return m_impl->options.token;
}

//=============================================================================================================

std::size_t ControlServer::publish(std::string_view topic, const JSONObject& params)
{
    return m_impl->publish(topic, params);
}

//=============================================================================================================

void ControlServer::set_change_listener(ChangeListener listener)
{
    const std::lock_guard lock(m_impl->mutex);
    m_impl->changeListener = std::move(listener);
}

//=============================================================================================================

void ControlServer::set_client_listener(ClientListener listener)
{
    const std::lock_guard lock(m_impl->mutex);
    m_impl->clientListener = std::move(listener);
}

//=============================================================================================================

void ControlServer::grant_agents(bool act, bool always)
{
    static_cast<void>(m_impl->set_access(act, always, ControlClientInfo{.id = 0, .name = m_impl->options.application, .kind = ControlClientKind::Operator, .may_act = true}));
}

//=============================================================================================================

bool ControlServer::Impl::remember(bool always)
{
    AgentGrant now;
    std::function<void(bool)> store;
    if (always) {
        consent_refused();
    }
    {
        const std::lock_guard lock(grantMutex);
        if (always && grant.refused) {
            return false;
        }
        grant.remembered = always;
        now = grant;
        store = rememberListener;
    }
    if (store) {
        store(always);
    }
    publish("control.access", now.to_json());
    return true;
}

//=============================================================================================================

bool ControlServer::set_remembered(bool always)
{
    return m_impl->remember(always);
}

//=============================================================================================================

AgentGrant ControlServer::agent_grant() const
{
    return m_impl->current_grant();
}

//=============================================================================================================

void ControlServer::set_remember_listener(std::function<void(bool always)> listener)
{
    const std::lock_guard lock(m_impl->grantMutex);
    m_impl->rememberListener = std::move(listener);
}

//=============================================================================================================

bool ControlServer::agents_may_act() const noexcept
{
    return m_impl->current_grant().may_act();
}

//=============================================================================================================

std::vector<ControlClientInfo> ControlServer::clients() const
{
    std::vector<ControlClientInfo> list;
    const std::lock_guard lock(m_impl->mutex);
    list.reserve(m_impl->connections.size());
    for (const auto& connection : m_impl->connections) {
        if (connection->hello) {
            ControlClientInfo info = connection->info;
            info.may_act = info.kind == ControlClientKind::Operator || connection->effectiveGrant(m_impl->current_grant()).may_act();
            list.push_back(std::move(info));
        }
    }
    return list;
}

//=============================================================================================================

std::string ControlServer::random_token()
{
    std::random_device device;
    std::uniform_int_distribution<int> digit(0, 15);
    std::string token(32, '0');
    for (char& c : token) {
        c = "0123456789abcdef"[digit(device)];
    }
    return token;
}

//=============================================================================================================
// ControlClient
//=============================================================================================================

struct ControlClient::Impl
{
    TCPSocket socket;
    std::mutex writeMutex;
    std::thread reader;
    std::atomic<bool> open{false};

    std::mutex mutex; /**< Pending calls, the handler. */
    std::map<std::int64_t, std::promise<JSONObject>> pending;
    std::int64_t nextId = 1;
    NotificationHandler handler;
    JSONObject welcome;

    void read_loop();
    void fail_pending();
};

//=============================================================================================================

void ControlClient::Impl::read_loop()
{
    std::string received;
    std::array<std::byte, 65536> buffer{};
    while (open.load()) {
        auto count = socket.read_some(buffer, kPoll);
        if (!count) {
            if (count.error() == std::errc::timed_out) {
                continue;
            }
            break;
        }
        received.append(reinterpret_cast<const char*>(buffer.data()), *count);
        const bool fits = take_lines(received, [&](std::string_view line) {
            const JSONDocument document = JSONDocument::from_json(line);
            const JSONObject& message = document.object();
            if (message.contains("id") && (message.contains("result") || message.contains("error"))) {
                const std::lock_guard lock(mutex);
                const auto it = pending.find(message["id"].to_integer(-1));
                if (it != pending.end()) {
                    it->second.set_value(message);
                    pending.erase(it);
                }
            } else if (message["method"].is_string()) {
                NotificationHandler notify;
                {
                    const std::lock_guard lock(mutex);
                    notify = handler;
                }
                if (notify) {
                    notify(message["method"].to_string(), message["params"].to_object(JSONObject()));
                }
            }
        });
        if (!fits) {
            break;
        }
    }
    open.store(false);
    fail_pending();
}

//=============================================================================================================

void ControlClient::Impl::fail_pending()
{
    const std::lock_guard lock(mutex);
    for (auto& [id, promise] : pending) {
        const JSONObject error{{"code", kCommandFailed}, {"message", "the connection is closed"}, {"data", JSONObject{{"code", "disconnected"}, {"message", "the connection is closed"}, {"hint", ""}}}};
        promise.set_value(JSONObject{{"jsonrpc", "2.0"}, {"id", id}, {"error", error}});
    }
    pending.clear();
}

//=============================================================================================================

ControlClient::ControlClient(std::unique_ptr<Impl> impl)
: m_impl(std::move(impl))
{
}

//=============================================================================================================

ControlClient::~ControlClient()
{
    close();
}

//=============================================================================================================

EngineExpected<std::unique_ptr<ControlClient>> ControlClient::connect(const std::string& host, std::uint16_t port, std::string_view token, std::string_view name,
                                                                      ControlClientKind kind, std::chrono::milliseconds timeout)
{
    auto socket = TCPSocket::connect(host, port, timeout);
    if (!socket) {
        return engine_error(EngineErrorCode::Source, std::format("cannot connect to {}:{}: {}", host, port, socket.error().message()));
    }
    auto impl = std::make_unique<Impl>();
    impl->socket = std::move(*socket);
    impl->open.store(true);
    Impl* state = impl.get();
    impl->reader = std::thread([state] { state->read_loop(); });
    std::unique_ptr<ControlClient> client(new ControlClient(std::move(impl))); // NOLINT(cppcoreguidelines-owning-memory): private constructor
    const CommandOutcome welcome = client->call(
        "control.hello", JSONObject{{"token", std::string(token)}, {"client", JSONObject{{"name", std::string(name)}, {"kind", to_string(kind)}}}}, timeout);
    if (!welcome) {
        return engine_error(EngineErrorCode::Failed, std::format("{}:{} refused the hello: {}", host, port, welcome.error().message));
    }
    client->m_impl->welcome = welcome->to_object();
    return client;
}

//=============================================================================================================

EngineExpected<std::unique_ptr<ControlClient>> ControlClient::connect(const ApplicationInstance& instance, std::string_view name, ControlClientKind kind,
                                                                      std::chrono::milliseconds timeout)
{
    return connect(instance.host, instance.port, instance.token, name, kind, timeout);
}

//=============================================================================================================

CommandOutcome ControlClient::call(std::string_view method, const JSONObject& params, std::chrono::milliseconds timeout)
{
    ControlTrace trace;
    return call(method, params, timeout, trace);
}

//=============================================================================================================

CommandOutcome ControlClient::call(std::string_view method, const JSONObject& params, std::chrono::milliseconds timeout, ControlTrace& trace)
{
    trace = {};
    if (!m_impl->open.load()) {
        return std::unexpected(CommandError{"disconnected", "the connection is closed", "connect again"});
    }
    std::int64_t id = 0;
    std::future<JSONObject> reply;
    {
        const std::lock_guard lock(m_impl->mutex);
        id = m_impl->nextId++;
        reply = m_impl->pending[id].get_future();
    }
    const std::string line = line_of(JSONObject{{"jsonrpc", "2.0"}, {"id", id}, {"method", std::string(method)}, {"params", params}});
    std::error_code written;
    {
        const std::lock_guard lock(m_impl->writeMutex);
        written = m_impl->socket.write(bytes_of(line), timeout);
    }
    if (written) {
        const std::lock_guard lock(m_impl->mutex);
        m_impl->pending.erase(id);
        return std::unexpected(CommandError{"disconnected", std::format("cannot send '{}': {}", method, written.message()), "connect again"});
    }
    if (reply.wait_for(timeout) != std::future_status::ready) {
        const std::lock_guard lock(m_impl->mutex);
        m_impl->pending.erase(id);
        return std::unexpected(CommandError{"timeout", std::format("no reply to '{}' within {} ms", method, timeout.count()), "the application may be busy"});
    }
    const JSONObject message = reply.get();
    if (message.contains("error")) {
        return std::unexpected(command_error_of(message["error"].to_object()));
    }
    if (message.contains("control_trace")) {
        const auto client = message["control_trace"]["client_id"].to_integer();
        const auto change = message["control_trace"]["trace_id"].to_integer();
        if (client > 0 && change > 0) {
            trace = ControlTrace{static_cast<std::uint64_t>(client), static_cast<std::uint64_t>(change)};
        }
    }
    return message["result"];
}

//=============================================================================================================

CommandOutcome ControlClient::subscribe(const std::vector<std::string>& topics)
{
    return call("control.subscribe", JSONObject{{"topics", JSONArray::from_string_list(topics)}});
}

//=============================================================================================================

void ControlClient::set_notification_handler(NotificationHandler handler)
{
    const std::lock_guard lock(m_impl->mutex);
    m_impl->handler = std::move(handler);
}

//=============================================================================================================

const JSONObject& ControlClient::welcome() const noexcept
{
    return m_impl->welcome;
}

//=============================================================================================================

bool ControlClient::connected() const noexcept
{
    return m_impl->open.load();
}

//=============================================================================================================

void ControlClient::close()
{
    if (!m_impl) {
        return;
    }
    m_impl->open.store(false);
    if (m_impl->reader.joinable() && m_impl->reader.get_id() != std::this_thread::get_id()) {
        m_impl->reader.join();
    }
    {
        const std::lock_guard lock(m_impl->writeMutex);
        m_impl->socket.close();
    }
    m_impl->fail_pending();
}
