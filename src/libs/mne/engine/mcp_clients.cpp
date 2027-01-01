//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     mcp_clients.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The `mne mcp` entry of MCP clients and the agent consent switch: definitions.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "mcp_clients.h"
#include "user_settings.h"
#include <mne/base/byte_stream.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cstdlib>
#include <system_error>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE LOCAL METHODS
//=============================================================================================================

namespace
{

constexpr std::array kClients{McpClient::ClaudeDesktop, McpClient::ClaudeCode, McpClient::VSCode, McpClient::Cursor, McpClient::LMStudio};

std::filesystem::path environment_path(const char* name)
{
    const char* value = std::getenv(name); // NOLINT(concurrency-mt-unsafe): read-only
    return value == nullptr || *value == '\0' ? std::filesystem::path() : path_from_utf8(value);
}

/** The key that holds the servers in the client's file. */
std::string_view servers_key(McpClient client)
{
    return client == McpClient::VSCode ? "servers" : "mcpServers";
}

/** The folder whose existence says that the client is installed. */
std::filesystem::path client_folder(McpClient client, const McpClientHome& home)
{
    const std::filesystem::path file = mcp_client_config_file(client, home);
    return client == McpClient::ClaudeCode ? home.home / ".claude" : file.parent_path();
}

JSONObject server_entry(McpClient client, const McpServerCommand& command)
{
    JSONObject entry;
    if (client == McpClient::VSCode || client == McpClient::ClaudeCode) {
        entry.insert("type", "stdio");
    }
    entry.insert("command", command.command);
    entry.insert("args", JSONArray::from_string_list(command.args));
    return entry;
}

/** Whether a server entry starts the gateway of @p identity: its program, or for mne_mcp the dispatcher "mne mcp". */
bool starts_gateway(const JSONObject& entry, const McpServerIdentity& identity)
{
    const std::filesystem::path command = path_from_utf8(entry["command"].to_string());
    const std::string stem = utf8_from_path(command.stem());
    if (stem == identity.program) {
        return true;
    }
    const JSONArray& args = entry["args"].to_array();
    return identity.program == "mne_mcp" && stem == "mne" && !args.empty() && args.at(0).to_string() == "mcp";
}

/** The file's object; an empty object if it does not exist; Format if it is not plain JSON. */
Expected<JSONObject> read_client_file(const std::filesystem::path& file)
{
    std::error_code ec;
    if (!std::filesystem::exists(file, ec)) {
        return JSONObject{};
    }
    const auto content = read_text_file(file);
    if (!content) {
        return std::unexpected(content.error());
    }
    if (trimmed(*content).empty()) {
        return JSONObject{};
    }
    JSONParseError error;
    const JSONDocument document = JSONDocument::from_json(*content, &error);
    if (!document.is_object()) {
        return fail(ErrorCode::Format, "{} is not plain JSON ({}); it is left as it is: add the server \"mne\" by hand", utf8_from_path(file),
                    std::string(error.error_string()));
    }
    return document.object();
}

std::filesystem::path backup_file(const std::filesystem::path& file)
{
    return path_from_utf8(utf8_from_path(file) + ".mne-cpp.bak");
}

/** Marks a client file that MNE-CPP created, so removing its last entry removes the file again. */
std::filesystem::path created_marker(const std::filesystem::path& file)
{
    return path_from_utf8(utf8_from_path(file) + ".mne-cpp.new");
}

/** Keeps the original once (the copy is never replaced, so it stays the file before MNE-CPP's first change), then replaces the file. */
Expected<void> write_client_file(McpClientEdit& edit, const JSONObject& object, bool dry_run)
{
    std::error_code ec;
    const std::filesystem::path backup = backup_file(edit.config_file);
    const bool created = !std::filesystem::exists(edit.config_file, ec);
    if (!created) {
        edit.backup = backup;
        if (!dry_run && !std::filesystem::exists(backup, ec)) {
            std::filesystem::copy_file(edit.config_file, backup, ec);
            if (ec) {
                return fail(ErrorCode::Io, "cannot keep a copy of {} in {}: {}", utf8_from_path(edit.config_file), utf8_from_path(backup), ec.message());
            }
        }
    }
    if (dry_run) {
        return {};
    }
    if (auto written = write_json_object_file(edit.config_file, object); !written) {
        return written;
    }
    if (created && !std::filesystem::exists(backup, ec)) {
        static_cast<void>(write_text_file(created_marker(edit.config_file), ""));
    }
    edit.written = true;
    return {};
}

/**
 * After removing an entry: if the file is now what it was before MNE-CPP first changed it, put back its original bytes
 * (or remove a file MNE-CPP created), so add then remove leaves no trace. @return Whether it was restored.
 */
Expected<bool> restore_original(McpClientEdit& edit, const JSONObject& object, std::string_view key)
{
    std::error_code ec;
    JSONObject without = object;
    if (object[key].to_object(JSONObject{}).is_empty()) {
        without.remove(key);
    }
    const std::filesystem::path backup = backup_file(edit.config_file);
    const std::filesystem::path marker = created_marker(edit.config_file);
    if (std::filesystem::exists(backup, ec)) {
        const auto original = read_text_file(backup);
        if (!original) {
            return false;
        }
        const JSONDocument document = JSONDocument::from_json(*original);
        const JSONObject before = document.is_object() ? document.object() : JSONObject{};
        if (!document.is_object() || (before != object && before != without)) {
            return false;
        }
        if (auto written = write_text_file(edit.config_file, *original); !written) {
            return std::unexpected(written.error());
        }
        std::filesystem::remove(backup, ec);
        edit.backup.clear();
        return true;
    }
    if (std::filesystem::exists(marker, ec) && without.is_empty()) {
        std::filesystem::remove(edit.config_file, ec);
        if (ec) {
            return fail(ErrorCode::Io, "cannot remove {}: {}", utf8_from_path(edit.config_file), ec.message());
        }
        std::filesystem::remove(marker, ec);
        return true;
    }
    return false;
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

std::string_view mne::mcp_entry_change_name(McpEntryChange change) noexcept
{
    switch (change) {
        case McpEntryChange::Added:
            return "added";
        case McpEntryChange::Updated:
            return "updated";
        case McpEntryChange::Removed:
            return "removed";
        case McpEntryChange::Unchanged:
            break;
    }
    return "unchanged";
}

//=============================================================================================================

JSONObject McpClientEdit::to_json() const
{
    return JSONObject{{"client", std::string(mcp_client_id(client))},
                      {"config_file", utf8_from_path(config_file)},
                      {"change", std::string(mcp_entry_change_name(change))},
                      {"written", written},
                      {"backup", utf8_from_path(backup)},
                      {"entry", entry}};
}

//=============================================================================================================

std::span<const McpClient> mne::mcp_clients() noexcept
{
    return kClients;
}

//=============================================================================================================

std::string_view mne::mcp_client_id(McpClient client) noexcept
{
    switch (client) {
        case McpClient::ClaudeCode:
            return "claude-code";
        case McpClient::VSCode:
            return "vscode";
        case McpClient::Cursor:
            return "cursor";
        case McpClient::LMStudio:
            return "lmstudio";
        case McpClient::ClaudeDesktop:
            break;
    }
    return "claude-desktop";
}

//=============================================================================================================

std::string_view mne::mcp_client_name(McpClient client) noexcept
{
    switch (client) {
        case McpClient::ClaudeCode:
            return "Claude Code";
        case McpClient::VSCode:
            return "VS Code";
        case McpClient::Cursor:
            return "Cursor";
        case McpClient::LMStudio:
            return "LM Studio";
        case McpClient::ClaudeDesktop:
            break;
    }
    return "Claude Desktop";
}

//=============================================================================================================

std::optional<McpClient> mne::parse_mcp_client(std::string_view id) noexcept
{
    for (const McpClient client : kClients) {
        if (mcp_client_id(client) == id) {
            return client;
        }
    }
    return std::nullopt;
}

//=============================================================================================================

McpClientHome McpClientHome::detect()
{
    McpClientHome folders;
#if defined(_WIN32)
    folders.platform = McpPlatform::Windows;
    folders.home = environment_path("USERPROFILE");
    folders.app_data = environment_path("APPDATA");
    if (folders.app_data.empty() && !folders.home.empty()) {
        folders.app_data = folders.home / "AppData" / "Roaming";
    }
#elif defined(__APPLE__)
    folders.platform = McpPlatform::MacOS;
    folders.home = environment_path("HOME");
#else
    folders.platform = McpPlatform::Linux;
    folders.home = environment_path("HOME");
    folders.config_home = environment_path("XDG_CONFIG_HOME");
    if (folders.config_home.empty()) {
        folders.config_home = folders.home / ".config";
    }
#endif
    return folders;
}

//=============================================================================================================

std::filesystem::path mne::mcp_client_config_file(McpClient client, const McpClientHome& home)
{
    const auto user_data = [&home](std::string_view application) {
        switch (home.platform) {
            case McpPlatform::Windows:
                return home.app_data / path_from_utf8(application);
            case McpPlatform::MacOS:
                return home.home / "Library" / "Application Support" / path_from_utf8(application);
            case McpPlatform::Linux:
                break;
        }
        return (home.config_home.empty() ? home.home / ".config" : home.config_home) / path_from_utf8(application);
    };
    switch (client) {
        case McpClient::ClaudeCode:
            return home.home / ".claude.json";
        case McpClient::VSCode:
            return user_data("Code") / "User" / "mcp.json";
        case McpClient::Cursor:
            return home.home / ".cursor" / "mcp.json";
        case McpClient::LMStudio:
            return home.home / ".lmstudio" / "mcp.json";
        case McpClient::ClaudeDesktop:
            break;
    }
    return user_data("Claude") / "claude_desktop_config.json";
}

//=============================================================================================================

JSONObject McpClientState::to_json() const
{
    return JSONObject{{"client", std::string(mcp_client_id(client))},
                      {"name", std::string(mcp_client_name(client))},
                      {"config_file", utf8_from_path(config_file)},
                      {"detected", detected},
                      {"has_entry", has_entry},
                      {"entry_is_ours", entry_is_ours},
                      {"command", command}};
}

//=============================================================================================================

McpClientState mne::mcp_client_state(McpClient client, const McpClientHome& home, const McpServerIdentity& identity)
{
    McpClientState state;
    state.client = client;
    state.config_file = mcp_client_config_file(client, home);
    std::error_code ec;
    state.detected = std::filesystem::is_directory(client_folder(client, home), ec) || std::filesystem::exists(state.config_file, ec);
    if (const auto object = read_client_file(state.config_file); object) {
        const JSONValue& entry = (*object)[servers_key(client)][identity.name];
        if (entry.is_object()) {
            state.has_entry = true;
            state.entry_is_ours = starts_gateway(entry.to_object(), identity);
            state.command = entry["command"].to_std_string();
        }
    }
    return state;
}

//=============================================================================================================

JSONObject mne::mcp_client_snippet(McpClient client, const McpServerCommand& command, const McpServerIdentity& identity)
{
    return JSONObject{{servers_key(client), JSONObject{{identity.name, server_entry(client, command)}}}};
}

//=============================================================================================================

Expected<McpClientEdit> mne::add_mcp_client_entry(McpClient client, const McpClientHome& home, const McpServerCommand& command, bool dry_run,
                                                  const McpServerIdentity& identity)
{
    if (identity.name.empty() || identity.program.empty()) {
        return fail(ErrorCode::InvalidArgument, "the server needs a name and a program");
    }
    if (command.command.empty()) {
        return fail(ErrorCode::InvalidArgument, "the server needs a command");
    }
    McpClientEdit edit;
    edit.client = client;
    edit.config_file = mcp_client_config_file(client, home);
    edit.entry = server_entry(client, command);
    auto object = read_client_file(edit.config_file);
    if (!object) {
        return std::unexpected(object.error());
    }
    const std::string_view key = servers_key(client);
    const JSONValue& servers = std::as_const(*object)[key];
    if (!servers.is_undefined() && !servers.is_null() && !servers.is_object()) {
        return fail(ErrorCode::Format, "\"{}\" of {} is no object; it is left as it is", key, utf8_from_path(edit.config_file));
    }
    JSONObject entries = servers.to_object(JSONObject{});
    const JSONValue& existing = std::as_const(entries)[identity.name];
    if (existing.is_object() && !starts_gateway(existing.to_object(), identity)) {
        return fail(ErrorCode::InvalidArgument, "{} has a server \"{}\" that does not start {} ({}); it is left as it is", utf8_from_path(edit.config_file),
                    identity.name, identity.program, existing["command"].to_string());
    }
    if (existing.is_object() && existing.to_object() == edit.entry) {
        edit.change = McpEntryChange::Unchanged;
        return edit;
    }
    edit.change = existing.is_object() ? McpEntryChange::Updated : McpEntryChange::Added;
    entries.insert(identity.name, edit.entry);
    object->insert(key, entries);
    if (auto written = write_client_file(edit, *object, dry_run); !written) {
        return std::unexpected(written.error());
    }
    return edit;
}

//=============================================================================================================

Expected<McpClientEdit> mne::remove_mcp_client_entry(McpClient client, const McpClientHome& home, bool dry_run, const McpServerIdentity& identity)
{
    McpClientEdit edit;
    edit.client = client;
    edit.config_file = mcp_client_config_file(client, home);
    std::error_code ec;
    if (!std::filesystem::exists(edit.config_file, ec)) {
        return edit;
    }
    auto object = read_client_file(edit.config_file);
    if (!object) {
        return std::unexpected(object.error());
    }
    const std::string_view key = servers_key(client);
    JSONObject entries = std::as_const(*object)[key].to_object(JSONObject{});
    const JSONValue& existing = std::as_const(entries)[identity.name];
    if (!existing.is_object() || !starts_gateway(existing.to_object(), identity)) {
        return edit;
    }
    edit.entry = existing.to_object();
    edit.change = McpEntryChange::Removed;
    entries.remove(identity.name);
    object->insert(key, entries);
    if (dry_run) {
        return edit;
    }
    auto restored = restore_original(edit, *object, key);
    if (!restored) {
        return std::unexpected(restored.error());
    }
    if (*restored) {
        edit.written = true;
        return edit;
    }
    if (auto written = write_client_file(edit, *object, dry_run); !written) {
        return std::unexpected(written.error());
    }
    return edit;
}

//=============================================================================================================

bool AgentConsent::refused() const noexcept
{
    return allowed.has_value() && !*allowed;
}

//=============================================================================================================

JSONObject AgentConsent::to_json() const
{
    JSONObject json;
    if (allowed) {
        json.insert("allowed", *allowed);
    } else {
        json.insert("allowed", nullptr);
    }
    json.insert("managed", managed);
    json.insert("policy_file", utf8_from_path(policy_file));
    return json;
}

//=============================================================================================================

AgentConsent mne::read_agent_consent(const std::filesystem::path& settings_file, std::span<const std::filesystem::path> policies)
{
    AgentConsent consent;
    if (const auto policy = read_policy(policies, "agents", "allowed"); policy && policy->value.is_bool()) {
        consent.allowed = policy->value.to_bool();
        consent.managed = true;
        consent.policy_file = policy->file;
        return consent;
    }
    if (const auto setting = read_setting(settings_file, "agents", "allowed"); setting && setting->is_bool()) {
        consent.allowed = setting->to_bool();
    }
    return consent;
}

//=============================================================================================================

Expected<void> mne::write_agent_consent(bool allowed, const std::filesystem::path& settings_file, std::span<const std::filesystem::path> policies)
{
    if (const AgentConsent consent = read_agent_consent(settings_file, policies); consent.managed) {
        return fail(ErrorCode::InvalidArgument, "the administrator's policy ({}) decides whether AI agents may use MNE-CPP", utf8_from_path(consent.policy_file));
    }
    return write_setting(settings_file, "agents", "allowed", JSONValue(allowed));
}
