//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     events.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Poll delivery for the MCP Events extension from the MNE Scan session log.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "mcp_server.h"
#include <mne/base/base.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mcpgateway;

//=============================================================================================================
// DEFINE LOCAL METHODS
//=============================================================================================================

namespace
{
constexpr auto kName = "scan.event";
constexpr int kNotFound = -32023;
constexpr int kForbidden = -32024;
constexpr int kInvalid = -32602;
constexpr std::int64_t kBatch = 64;

JSONObject event_type()
{
    const JSONObject text{{"type", "string"}};
    const JSONObject instance{{"type", "string"}, {"minLength", 1}, {"description", "A running MNE Scan id from mne_instances list."}};
    const JSONObject input{{"type", "object"}, {"properties", JSONObject{{"instance", instance}}}, {"required", JSONArray{"instance"}}, {"additionalProperties", false}};
    const JSONObject fields{{"instance", instance},
                            {"sequence", JSONObject{{"type", "integer"}, {"minimum", 1}}},
                            {"kind", text},
                            {"severity", text},
                            {"sample", JSONObject{{"type", "integer"}, {"description", "Reference source sample number, or -1 when unknown."}}}};
    const JSONObject payload{{"type", "object"}, {"properties", fields}, {"required", JSONArray{"instance", "sequence", "kind", "severity", "sample"}}, {"additionalProperties", false}};
    return JSONObject{{"name", kName}, {"title", "MNE Scan session event"}, {"description", "An event from a running Scan session. Use mne_observe events for details. Timestamps are UTC. Use sample for signal timing."}, {"delivery", JSONArray{"poll"}}, {"inputSchema", input}, {"payloadSchema", payload}};
}
}

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

std::expected<JSONObject, MCPProtocolError> MCPServer::event_result(const std::string& method, const JSONObject& params)
{
    const auto fail = [](int code, std::string message, JSONObject data = {}) {
        return std::unexpected(MCPProtocolError{code, std::move(message), std::move(data)});
    };
    if (method == "events/list") {
        if (params.contains("cursor") && !params["cursor"].is_null()) {
            return fail(kInvalid, "The complete list is returned at once. Omit the pagination cursor.");
        }
        return JSONObject{{"events", JSONArray{event_type()}}};
    }
    if (method != "events/poll") {
        return fail(-32026, "Use events/poll for MNE Scan.", JSONObject{{"feature", "deliveryMode"}, {"value", method == "events/stream" ? "push" : "webhook"}});
    }
    if (!params["name"].is_string()) {
        return fail(kInvalid, "Supply the event name from events/list.");
    }
    if (params["name"].to_string() != kName) {
        return fail(kNotFound, "Unknown event type.", JSONObject{{"kind", "event"}});
    }
    const auto args = params["arguments"].to_object();
    const auto instance = args["instance"].to_std_string();
    if (args.size() != 1 || !args["instance"].is_string() || instance.empty() ||
        (params.contains("cursor") && !params["cursor"].is_null() && !params["cursor"].is_string()) ||
        (params.contains("maxEvents") && (!params["maxEvents"].is_integer() || params["maxEvents"].to_integer() < 1)) ||
        (params.contains("maxAgeMs") && (!params["maxAgeMs"].is_integer() || params["maxAgeMs"].to_integer() < 0))) {
        return fail(kInvalid, "Supply arguments.instance, a string or null cursor, a positive integer maxEvents and a nonnegative integer maxAgeMs.");
    }
    auto view = m_hub.instance(instance);
    if (!view) {
        m_hub.refresh();
        view = m_hub.instance(instance);
    }
    if (!view || view->instance.application != "mne_scan" || view->instance.started.empty()) {
        return fail(kNotFound, "Choose a running MNE Scan instance from mne_instances list.");
    }
    // A pid may be reused. Bind the cursor to this process start, never to the channel token.
    const std::string prefix = std::format("scan/{}/{}/", instance, view->instance.started);
    const bool initial = !params["cursor"].is_string();
    const std::string_view cursor = params["cursor"].to_string();
    bool truncated = false;
    std::int64_t after = 0;
    if (!initial) {
        if (cursor.starts_with(prefix)) {
            const auto* end = cursor.data() + cursor.size();
            const auto parsed = std::from_chars(cursor.data() + prefix.size(), end, after);
            truncated = parsed.ec != std::errc{} || parsed.ptr != end || after < 0;
        } else {
            truncated = true;
        }
    }
    const auto limit = std::min(kBatch, params["maxEvents"].to_integer(kBatch));
    const bool reset = initial || truncated;
    const JSONObject query{{"after", reset ? 0 : after}, {"limit", reset ? 1 : limit}};
    const auto outcome = m_hub.call(instance, "observe.events", query, std::chrono::seconds(5));
    if (!outcome) {
        if (outcome.error().code == "forbidden" || outcome.error().code == "refused") {
            return fail(kForbidden, "Observation is disabled for this Scan session.");
        } else {
            return fail(-32000, "Cannot read the Scan event log. Check that the selected instance is running.");
        }
    }
    const auto& log = *outcome;
    const auto last = log["last"].to_integer(-1);
    if (!log["last"].is_integer() || last < 0 || !log["events"].is_array()) {
        return fail(-32000, "Scan returned an invalid log position.");
    }
    JSONArray events;
    if (reset || after > last) {
        truncated = truncated || after > last;
        after = last;
    } else {
        const auto now = std::chrono::time_point_cast<std::chrono::milliseconds>(std::chrono::system_clock::now());
        for (const auto& event : log["events"].to_array()) {
            const auto sequence = event["sequence"].to_integer();
            const auto time = parse_iso8601(event["time"].to_string());
            if (!event["sequence"].is_integer() || sequence <= after || sequence > last || !time || !event["kind"].is_string() ||
                !event["severity"].is_string() || !event["sample"].is_integer()) {
                return fail(-32000, "Scan returned an invalid event. Recheck the session log.");
            }
            truncated = truncated || sequence - after != 1;
            after = sequence;
            if (params.contains("maxAgeMs") && (now - *time).count() > params["maxAgeMs"].to_integer()) {
                truncated = true;
                continue;
            }
            // Do not forward free text, recording paths, client arguments or operator identifiers.
            const JSONObject data{{"instance", instance}, {"sequence", sequence}, {"kind", event["kind"]}, {"severity", event["severity"]}, {"sample", event["sample"]}};
            events.append(JSONObject{{"eventId", prefix + std::to_string(sequence)}, {"name", kName}, {"timestamp", event["time"]}, {"data", data}});
            if (events.size() == static_cast<std::size_t>(limit)) {
                break;
            }
        }
    }
    return JSONObject{{"events", events}, {"cursor", prefix + std::to_string(after)}, {"truncated", truncated}, {"hasMore", after < last}, {"nextPollMs", 1000}};
}
