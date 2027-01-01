//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_engine_mcp_clients.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The `mne mcp` entry of MCP clients (T17.4): written into and removed from the configuration files of
 *           Claude Desktop, Claude Code, VS Code, Cursor and LM Studio in temporary home folders of Windows, macOS
 *           and Linux, keeping everything else of the files; foreign entries and files with comments are left as
 *           they are; the agent consent switch in the settings and the administrator's policy.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/byte_stream.h>
#include <mne/base/json.h>
#include <mne/base/process.h>
#include <mne/base/string_utils.h>
#include <mne/engine/mcp_clients.h>
#include <mne/engine/user_settings.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

int g_failures = 0; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables): counted by CHECK

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (false)

JSONObject read_object(const std::filesystem::path& file)
{
    const JSONDocument document = JSONDocument::from_json(read_text_file(file).value_or(""));
    return document.is_object() ? document.object() : JSONObject{};
}

McpClientHome home_of(const std::filesystem::path& root, McpPlatform platform)
{
    McpClientHome home;
    home.platform = platform;
    home.home = root / "home";
    if (platform == McpPlatform::Windows) {
        home.app_data = root / "home" / "AppData" / "Roaming";
    }
    if (platform == McpPlatform::Linux) {
        home.config_home = root / "home" / ".config";
    }
    return home;
}

const McpServerCommand kCommand{.command = "/opt/MNE-CPP/bin/mne_mcp", .args = {"--read-root", "/data/study"}};

void test_paths(const std::filesystem::path& root)
{
    const McpClientHome mac = home_of(root, McpPlatform::MacOS);
    const McpClientHome win = home_of(root, McpPlatform::Windows);
    const McpClientHome lin = home_of(root, McpPlatform::Linux);
    const std::filesystem::path home = root / "home";
    CHECK(mcp_client_config_file(McpClient::ClaudeDesktop, mac) == home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json");
    CHECK(mcp_client_config_file(McpClient::ClaudeDesktop, win) == home / "AppData" / "Roaming" / "Claude" / "claude_desktop_config.json");
    CHECK(mcp_client_config_file(McpClient::ClaudeDesktop, lin) == home / ".config" / "Claude" / "claude_desktop_config.json");
    CHECK(mcp_client_config_file(McpClient::VSCode, mac) == home / "Library" / "Application Support" / "Code" / "User" / "mcp.json");
    CHECK(mcp_client_config_file(McpClient::VSCode, win) == home / "AppData" / "Roaming" / "Code" / "User" / "mcp.json");
    CHECK(mcp_client_config_file(McpClient::VSCode, lin) == home / ".config" / "Code" / "User" / "mcp.json");
    for (const McpClientHome& any : {mac, win, lin}) {
        CHECK(mcp_client_config_file(McpClient::ClaudeCode, any) == home / ".claude.json");
        CHECK(mcp_client_config_file(McpClient::Cursor, any) == home / ".cursor" / "mcp.json");
        CHECK(mcp_client_config_file(McpClient::LMStudio, any) == home / ".lmstudio" / "mcp.json");
    }
    CHECK(mcp_clients().size() == 5);
    for (const McpClient client : mcp_clients()) {
        CHECK(parse_mcp_client(mcp_client_id(client)) == client);
    }
    CHECK(!parse_mcp_client("chatgpt").has_value());
}

void test_add_and_remove(const std::filesystem::path& root, McpPlatform platform)
{
    const McpClientHome home = home_of(root, platform);
    for (const McpClient client : mcp_clients()) {
        const std::filesystem::path file = mcp_client_config_file(client, home);
        const std::string key = client == McpClient::VSCode ? "servers" : "mcpServers";
        CHECK(!mcp_client_state(client, home).detected && !mcp_client_state(client, home).has_entry);

        // A dry run says what would change and writes nothing
        const auto planned = add_mcp_client_entry(client, home, kCommand, true);
        CHECK(planned.has_value() && planned->change == McpEntryChange::Added && !planned->written && planned->backup.empty());
        CHECK(planned.has_value() && planned->entry["command"].to_string() == kCommand.command);
        CHECK(!std::filesystem::exists(file));

        // A new file
        const auto added = add_mcp_client_entry(client, home, kCommand);
        CHECK(added.has_value() && added->change == McpEntryChange::Added && added->written);
        CHECK(added.has_value() && added->to_json()["change"].to_string() == "added");
        JSONObject written = read_object(file);
        CHECK(written[key]["mne"]["command"].to_string() == kCommand.command);
        CHECK(written[key]["mne"]["args"].to_array().to_string_list() == kCommand.args);
        CHECK((client == McpClient::VSCode || client == McpClient::ClaudeCode) == (written[key]["mne"]["type"].to_string() == "stdio"));
        McpClientState state = mcp_client_state(client, home);
        CHECK(state.detected && state.has_entry && state.entry_is_ours && state.command == kCommand.command);
        CHECK(!std::filesystem::exists(path_from_utf8(utf8_from_path(file) + ".mne-cpp.bak")));

        // The same entry again: idempotent, the file is not written
        const std::string before = read_text_file(file).value_or("");
        const auto same = add_mcp_client_entry(client, home, kCommand);
        CHECK(same.has_value() && same->change == McpEntryChange::Unchanged && !same->written);
        CHECK(read_text_file(file).value_or("") == before);

        // Other servers and keys of the file stay; the original is kept once
        JSONObject existing = written;
        JSONObject servers = existing[key].to_object();
        servers.insert("other", JSONObject{{"command", "other-server"}});
        existing.insert(key, servers);
        existing.insert("theme", "dark");
        CHECK(write_json_object_file(file, existing).has_value());
        const std::string original = read_text_file(file).value_or("");
        const std::filesystem::path backup = path_from_utf8(utf8_from_path(file) + ".mne-cpp.bak");
        const McpServerCommand moved{.command = "/Applications/MNE-CPP/bin/mne_mcp", .args = {}};
        const auto dry = add_mcp_client_entry(client, home, moved, true);
        CHECK(dry.has_value() && dry->change == McpEntryChange::Updated && !dry->written && dry->backup == backup);
        CHECK(read_text_file(file).value_or("") == original && !std::filesystem::exists(backup));
        const auto updated = add_mcp_client_entry(client, home, moved);
        CHECK(updated.has_value() && updated->change == McpEntryChange::Updated && updated->written && updated->backup == backup);
        written = read_object(file);
        CHECK(written["theme"].to_string() == "dark" && written[key]["other"]["command"].to_string() == "other-server");
        CHECK(written[key]["mne"]["command"].to_string() == moved.command && written[key]["mne"]["args"].to_array().empty());
        CHECK(read_text_file(backup).value_or("") == original);

        // Removed again; the rest stays, and the copy of the original is not replaced
        const auto dryRemoval = remove_mcp_client_entry(client, home, true);
        CHECK(dryRemoval.has_value() && dryRemoval->change == McpEntryChange::Removed && !dryRemoval->written);
        CHECK(read_object(file)[key]["mne"].is_object());
        const auto removed = remove_mcp_client_entry(client, home);
        CHECK(removed.has_value() && removed->change == McpEntryChange::Removed && removed->written);
        CHECK(removed.has_value() && removed->entry["command"].to_string() == moved.command);
        written = read_object(file);
        CHECK(!written[key].to_object().contains("mne") && written[key]["other"]["command"].to_string() == "other-server");
        CHECK(written["theme"].to_string() == "dark");
        CHECK(read_text_file(backup).value_or("") == original);
        const auto again = remove_mcp_client_entry(client, home);
        CHECK(again.has_value() && again->change == McpEntryChange::Unchanged && !again->written);

        // A server "mne" of someone else is neither replaced nor removed
        servers = written[key].to_object();
        servers.insert("mne", JSONObject{{"command", "/usr/local/bin/some-other-mne"}});
        written.insert(key, servers);
        CHECK(write_json_object_file(file, written).has_value());
        const auto foreign = add_mcp_client_entry(client, home, kCommand);
        CHECK(!foreign.has_value() && foreign.error().code == ErrorCode::InvalidArgument);
        const auto kept = remove_mcp_client_entry(client, home);
        CHECK(kept.has_value() && kept->change == McpEntryChange::Unchanged);
        CHECK(read_object(file)[key]["mne"]["command"].to_string() == "/usr/local/bin/some-other-mne");
        state = mcp_client_state(client, home);
        CHECK(state.has_entry && !state.entry_is_ours);
    }
}

void test_another_gateway_leaves_no_trace(const std::filesystem::path& root)
{
    // A product's own gateway on MNE-CPP's: its own server name, beside "mne", and add then remove leaves no trace
    const McpClientHome home = home_of(root, McpPlatform::MacOS);
    const McpServerIdentity zeiss{.name = "zeiss-intent", .program = "zi_mcp"};
    const McpServerCommand zi{.command = "/Applications/ZEISS Intent/bin/zi_mcp", .args = {}};
    for (const McpClient client : mcp_clients()) {
        const std::filesystem::path file = mcp_client_config_file(client, home);
        const std::string key = client == McpClient::VSCode ? "servers" : "mcpServers";
        const std::filesystem::path backup = path_from_utf8(utf8_from_path(file) + ".mne-cpp.bak");
        const std::filesystem::path marker = path_from_utf8(utf8_from_path(file) + ".mne-cpp.new");

        // No file before: add creates it, remove takes it away again
        const auto created = add_mcp_client_entry(client, home, zi, false, zeiss);
        CHECK(created.has_value() && created->change == McpEntryChange::Added);
        CHECK(read_object(file)[key]["zeiss-intent"]["command"].to_string() == zi.command);
        CHECK(mcp_client_state(client, home, zeiss).entry_is_ours && !mcp_client_state(client, home).has_entry);
        CHECK(mcp_client_snippet(client, zi, zeiss)[key]["zeiss-intent"]["command"].to_string() == zi.command);
        const auto gone = remove_mcp_client_entry(client, home, false, zeiss);
        CHECK(gone.has_value() && gone->change == McpEntryChange::Removed);
        CHECK(!std::filesystem::exists(file) && !std::filesystem::exists(marker) && !std::filesystem::exists(backup));

        // A file of the user's, as the user wrote it, with MNE-CPP's server: byte-identical after add and remove
        const std::string original = "{\n    \"" + key + "\": {\"mne\": {\"command\": \"/opt/MNE-CPP/bin/mne_mcp\"}},\n  \"theme\":\"dark\" }\n";
        CHECK(write_text_file(file, original).has_value());
        CHECK(add_mcp_client_entry(client, home, zi, false, zeiss).has_value());
        CHECK(read_object(file)[key]["mne"]["command"].to_string() == "/opt/MNE-CPP/bin/mne_mcp");
        // Removing MNE-CPP's server or ZEISS Intent's touches only that one
        CHECK(remove_mcp_client_entry(client, home, true).has_value());
        CHECK(read_object(file)[key]["zeiss-intent"].is_object());
        const auto removed = remove_mcp_client_entry(client, home, false, zeiss);
        CHECK(removed.has_value() && removed->change == McpEntryChange::Removed && removed->written);
        CHECK(read_text_file(file).value_or("") == original);
        CHECK(!std::filesystem::exists(backup) && !std::filesystem::exists(marker));

        // A server "zeiss-intent" that starts something else is someone else's: neither replaced nor removed
        const std::string foreign = "{\"" + key + "\": {\"zeiss-intent\": {\"command\": \"/usr/bin/other\"}}}";
        CHECK(write_text_file(file, foreign).has_value());
        CHECK(!add_mcp_client_entry(client, home, zi, false, zeiss).has_value());
        const auto kept = remove_mcp_client_entry(client, home, false, zeiss);
        CHECK(kept.has_value() && kept->change == McpEntryChange::Unchanged);
        CHECK(read_text_file(file).value_or("") == foreign);
        std::filesystem::remove(file);
    }
}

void test_unreadable_files(const std::filesystem::path& root)
{
    const McpClientHome home = home_of(root, McpPlatform::MacOS);
    // VS Code's mcp.json may have comments: never rewritten
    const std::filesystem::path file = mcp_client_config_file(McpClient::VSCode, home);
    std::filesystem::create_directories(file.parent_path());
    const std::string commented = "{\n  // my servers\n  \"servers\": {}\n}\n";
    CHECK(write_text_file(file, commented).has_value());
    const auto added = add_mcp_client_entry(McpClient::VSCode, home, kCommand);
    CHECK(!added.has_value() && added.error().code == ErrorCode::Format);
    CHECK(read_text_file(file).value_or("") == commented);
    const auto removed = remove_mcp_client_entry(McpClient::VSCode, home);
    CHECK(!removed.has_value() && read_text_file(file).value_or("") == commented);

    // "Copy": the snippet to paste by hand
    const JSONObject snippet = mcp_client_snippet(McpClient::VSCode, kCommand);
    CHECK(snippet["servers"]["mne"]["type"].to_string() == "stdio" && snippet["servers"]["mne"]["command"].to_string() == kCommand.command);
    CHECK(mcp_client_snippet(McpClient::Cursor, kCommand)["mcpServers"]["mne"]["command"].to_string() == kCommand.command);

    // An empty file is a new one
    const std::filesystem::path cursor = mcp_client_config_file(McpClient::Cursor, home);
    std::filesystem::create_directories(cursor.parent_path());
    CHECK(write_text_file(cursor, "").has_value());
    CHECK(add_mcp_client_entry(McpClient::Cursor, home, kCommand).has_value());
    CHECK(read_object(cursor)["mcpServers"]["mne"]["command"].to_string() == kCommand.command);

    // The dispatcher form "mne mcp" is MNE-CPP's too
    const std::filesystem::path lmstudio = mcp_client_config_file(McpClient::LMStudio, home);
    std::filesystem::create_directories(lmstudio.parent_path());
    CHECK(write_text_file(lmstudio, R"({"mcpServers": {"mne": {"command": "mne", "args": ["mcp"]}}})").has_value());
    CHECK(mcp_client_state(McpClient::LMStudio, home).entry_is_ours);
    const auto dispatcher = remove_mcp_client_entry(McpClient::LMStudio, home);
    CHECK(dispatcher.has_value() && dispatcher->change == McpEntryChange::Removed);
}

void test_consent(const std::filesystem::path& root)
{
    std::filesystem::create_directories(root);
    const std::filesystem::path settings = root / "settings.json";
    const std::vector<std::filesystem::path> policies{root / "policy.json"};
    AgentConsent consent = read_agent_consent(settings, policies);
    CHECK(!consent.allowed.has_value() && !consent.refused() && !consent.managed); // unset: nothing written, mne_mcp serves
    CHECK(consent.to_json()["allowed"].is_null());

    CHECK(write_text_file(settings, R"({"updates": {"check_at_startup": false}})").has_value());
    CHECK(write_agent_consent(true, settings, policies).has_value());
    consent = read_agent_consent(settings, policies);
    CHECK(consent.allowed == true && !consent.refused());
    CHECK(read_object(settings)["updates"]["check_at_startup"].is_bool()); // the other settings stay
    CHECK(write_agent_consent(false, settings, policies).has_value());
    CHECK(read_agent_consent(settings, policies).refused());

    // The administrator decides for every user
    CHECK(write_agent_consent(true, settings, policies).has_value());
    CHECK(write_text_file(policies[0], R"({"agents": {"allowed": false}})").has_value());
    consent = read_agent_consent(settings, policies);
    CHECK(consent.refused() && consent.managed && consent.policy_file == policies[0]);
    const auto refused = write_agent_consent(true, settings, policies);
    CHECK(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument);
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main()
{
    const std::filesystem::path dir = user_settings_dir() / "test_engine_mcp_clients";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    test_paths(dir / "paths");
    test_add_and_remove(dir / "macos", McpPlatform::MacOS);
    test_add_and_remove(dir / "windows", McpPlatform::Windows);
    test_add_and_remove(dir / "linux", McpPlatform::Linux);
    test_another_gateway_leaves_no_trace(dir / "zeiss");
    test_unreadable_files(dir / "unreadable");
    test_consent(dir / "consent");

    std::filesystem::remove_all(dir, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::puts("test_engine_mcp_clients: all checks passed");
    return 0;
}
