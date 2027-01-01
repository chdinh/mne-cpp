//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     mcp_clients.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The `mne mcp` entry in the configuration files of MCP clients (Claude Desktop, Claude Code, VS Code,
 *           Cursor, LM Studio), and the agent consent switch.
 *
 * T17.4, D50. The maintenance tool's *Add to* choices write the server "mne" (the gateway mne_mcp) into a client's
 * configuration file and remove it again, through `mne_mcp --add-to <client>` and `--remove-from <client>` (with
 * `--dry-run` to see the change first). Only the server "mne" is touched; every other content of the file stays as it
 * was, a file that already has the same entry is not written at all, a changed file is replaced at once and the
 * original is kept once as \<file\>.mne-cpp.bak. A file that is not plain JSON (VS Code's mcp.json may have comments)
 * is never rewritten: the error says so and mcp_client_snippet() gives the entry to paste by hand. An entry named
 * "mne" that does not start mne_mcp belongs to someone else and is neither replaced nor removed.
 *
 * | Client | File (macOS; Windows; Linux) | Servers key |
 * |---|---|---|
 * | Claude Desktop | ~/Library/Application Support/Claude/claude_desktop_config.json; %APPDATA%\\Claude\\...; ~/.config/Claude/... | mcpServers |
 * | Claude Code | ~/.claude.json (user scope) | mcpServers |
 * | VS Code | ~/Library/Application Support/Code/User/mcp.json; %APPDATA%\\Code\\User\\mcp.json; ~/.config/Code/User/mcp.json | servers |
 * | Cursor | ~/.cursor/mcp.json | mcpServers |
 * | LM Studio | ~/.lmstudio/mcp.json | mcpServers |
 *
 * The agent consent switch ("Let AI agents use MNE-CPP") is the key agents.allowed of settings.json
 * (user_settings_file()); an administrator can switch agents off for every user with agents.allowed = false in
 * the policy file (policy_files()). Unset, nothing is written into any client (the default of the maintenance tool
 * is off) and mne_mcp serves a client a person configured by hand; false, mne_mcp refuses to serve and the entries
 * MNE-CPP wrote are removed.
 */

#ifndef ENGINE_MCP_CLIENTS_H
#define ENGINE_MCP_CLIENTS_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "engine_global.h"
#include <mne/base/error.h>
#include <mne/base/json.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * The MCP clients whose configuration files MNE-CPP writes.
 *
 * @since 3.0.0
 */
enum class McpClient
{
    ClaudeDesktop,
    ClaudeCode,
    VSCode,
    Cursor,
    LMStudio
};

/** @return Every supported client. @since 3.0.0 */
ENGINESHARED_EXPORT std::span<const McpClient> mcp_clients() noexcept;

/** @param[in] client   A client. @return Its id: "claude-desktop", "claude-code", "vscode", "cursor" or "lmstudio". @since 3.0.0 */
ENGINESHARED_EXPORT std::string_view mcp_client_id(McpClient client) noexcept;

/** @param[in] client   A client. @return Its name, e.g. "Claude Desktop". @since 3.0.0 */
ENGINESHARED_EXPORT std::string_view mcp_client_name(McpClient client) noexcept;

/** @param[in] id   A client id. @return The client, or nothing. @since 3.0.0 */
ENGINESHARED_EXPORT std::optional<McpClient> parse_mcp_client(std::string_view id) noexcept;

//=============================================================================================================
/**
 * The operating system whose file locations apply.
 *
 * @since 3.0.0
 */
enum class McpPlatform
{
    Windows,
    MacOS,
    Linux
};

//=============================================================================================================
/**
 * @brief The folders the client configuration files are found in: the home folder, %APPDATA% on Windows and
 * the XDG configuration folder on Linux. Tests point them at temporary folders.
 *
 * @since 3.0.0
 */
struct ENGINESHARED_EXPORT McpClientHome
{
    std::filesystem::path home{};              /**< The home folder (HOME, USERPROFILE). */
    std::filesystem::path app_data{};          /**< %APPDATA% (Windows); empty elsewhere. */
    std::filesystem::path config_home{};       /**< $XDG_CONFIG_HOME or ~/.config (Linux); empty elsewhere. */
    McpPlatform platform = McpPlatform::Linux; /**< The operating system. */

    /** @return The folders of this user on this computer. @since 3.0.0 */
    [[nodiscard]] static McpClientHome detect();
};

//=============================================================================================================
/**
 * @brief The command an MCP client starts for the server "mne".
 *
 * @since 3.0.0
 */
struct ENGINESHARED_EXPORT McpServerCommand
{
    std::string command{};           /**< The gateway, with its full path, e.g. "/Applications/MNE-CPP/bin/mne_mcp". */
    std::vector<std::string> args{}; /**< Its arguments, e.g. {"--read-root", "/data/study"}. */
};

//=============================================================================================================
/**
 * @brief Whether a client is installed and has the server "mne".
 *
 * @since 3.0.0
 */
struct ENGINESHARED_EXPORT McpClientState
{
    McpClient client = McpClient::ClaudeDesktop; /**< The client. */
    std::filesystem::path config_file{};         /**< Its configuration file. */
    bool detected = false;                       /**< Whether the client's configuration folder exists. */
    bool has_entry = false;                      /**< Whether the file has a server "mne". */
    bool entry_is_ours = false;                  /**< Whether that server starts mne_mcp. */
    std::string command{};                       /**< The command of that server. */

    /** @return {"client", "name", "config_file", "detected", "has_entry", "entry_is_ours", "command"}. @since 3.0.0 */
    [[nodiscard]] JSONObject to_json() const;
};

/** The name of the server MNE-CPP writes into the clients. @since 3.0.0 */
inline constexpr std::string_view kMcpServerName = "mne";

//=============================================================================================================
/**
 * @brief Which server entry a gateway owns: its name in the client's servers, and the program that entry starts.
 *
 * MNE-CPP's is {"mne", "mne_mcp"} (the dispatcher "mne mcp" counts as mne_mcp); a product that builds its own gateway on
 * MNE-CPP's, e.g. ZEISS Intent's zi_mcp, names its own, so each adds and removes only its entry.
 *
 * @snippet ex_engine_live/main.cpp engine_live_mcp_server
 *
 * @since 3.0.0
 */
struct ENGINESHARED_EXPORT McpServerIdentity
{
    std::string name{kMcpServerName}; /**< Key under the client's servers, e.g. "mne". */
    std::string program{"mne_mcp"};   /**< Stem of the executable the entry starts, e.g. "mne_mcp". */
};

//=============================================================================================================
/**
 * What adding or removing the server "mne" changes in a client's configuration file.
 *
 * @since 3.0.0
 */
enum class McpEntryChange
{
    Added,     /**< The file had no server "mne"; it gets one. */
    Updated,   /**< The file had a server "mne" that starts mne_mcp differently; it is replaced. */
    Unchanged, /**< The file already has the same entry, or (removing) none of MNE-CPP; it is not written. */
    Removed    /**< The server "mne" of MNE-CPP is removed. */
};

/** @param[in] change   A change. @return Its name: "added", "updated", "unchanged" or "removed". @since 3.0.0 */
ENGINESHARED_EXPORT std::string_view mcp_entry_change_name(McpEntryChange change) noexcept;

//=============================================================================================================
/**
 * @brief The change of one client's configuration file: what changes, whether it was written and where the copy of
 * the original is.
 *
 * @since 3.0.0
 */
struct ENGINESHARED_EXPORT McpClientEdit
{
    McpClient client = McpClient::ClaudeDesktop;       /**< The client. */
    std::filesystem::path config_file{};               /**< Its configuration file. */
    McpEntryChange change = McpEntryChange::Unchanged; /**< What changes. */
    bool written = false;                              /**< Whether the file was written (never in a dry run). */
    std::filesystem::path backup{};                    /**< The copy of the original (\<file\>.mne-cpp.bak); empty if none is made. */
    JSONObject entry{};                                /**< The server "mne" written, or removed. */

    /** @return {"client", "config_file", "change", "written", "backup", "entry"}. @since 3.0.0 */
    [[nodiscard]] JSONObject to_json() const;
};

//=============================================================================================================
/**
 * @param[in] client    A client.
 * @param[in] home      The folders of the user.
 *
 * @return The client's configuration file on the platform of @p home.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT std::filesystem::path mcp_client_config_file(McpClient client, const McpClientHome& home);

//=============================================================================================================
/**
 * @param[in] client    A client.
 * @param[in] home      The folders of the user.
 * @param[in] identity  The name and program of the entry; by default the server "mne" of MNE-CPP.
 *
 * @return Whether the client is there and has the server "mne".
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT McpClientState mcp_client_state(McpClient client, const McpClientHome& home, const McpServerIdentity& identity = {});

//=============================================================================================================
/**
 * @param[in] client    A client.
 * @param[in] command   The gateway's command.
 * @param[in] identity  The name and program of the entry; by default the server "mne" of MNE-CPP.
 *
 * @return The object to paste into the client's configuration file: {"mcpServers": {"mne": {...}}} or, for VS Code,
 *         {"servers": {"mne": {"type": "stdio", ...}}}.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT JSONObject mcp_client_snippet(McpClient client, const McpServerCommand& command, const McpServerIdentity& identity = {});

//=============================================================================================================
/**
 * Writes or updates the server "mne" in the client's configuration file; creates the file and its folder if needed.
 * Every other server and key of the file is kept; a file that already has the same entry is not written; before the
 * first change the original is copied to \<file\>.mne-cpp.bak.
 *
 * @param[in] client    A client.
 * @param[in] home      The folders of the user.
 * @param[in] command   The gateway's command.
 * @param[in] dry_run   Only say what would change; write nothing.
 * @param[in] identity  The name and program of the entry; by default the server "mne" of MNE-CPP.
 *
 * @return The change, or Format (the file is not plain JSON, e.g. it has comments: nothing is written), InvalidArgument
 *         (a server "mne" that does not start mne_mcp is there) or Io.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT Expected<McpClientEdit> add_mcp_client_entry(McpClient client, const McpClientHome& home, const McpServerCommand& command,
                                                                 bool dry_run = false, const McpServerIdentity& identity = {});

//=============================================================================================================
/**
 * Removes the server "mne" from the client's configuration file if it starts mne_mcp; everything else is kept. If
 * the file is then what it was before the first add, its original bytes come back (the backup is used up), and a
 * file that add created is removed: add then remove leaves the file as it was.
 *
 * @param[in] client    A client.
 * @param[in] home      The folders of the user.
 * @param[in] dry_run   Only say what would change; write nothing.
 * @param[in] identity  The name and program of the entry; by default the server "mne" of MNE-CPP.
 *
 * @return The change (Removed or Unchanged), or Format (the file is not plain JSON) or Io.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT Expected<McpClientEdit> remove_mcp_client_entry(McpClient client, const McpClientHome& home, bool dry_run = false,
                                                                    const McpServerIdentity& identity = {});

//=============================================================================================================
/**
 * @brief The agent consent switch: whether a person let AI agents use MNE-CPP, and whether an administrator decides.
 *
 * @since 3.0.0
 */
struct ENGINESHARED_EXPORT AgentConsent
{
    std::optional<bool> allowed{};       /**< The switch; nothing if no one set it. */
    bool managed = false;                /**< Whether the administrator's policy decides it. */
    std::filesystem::path policy_file{}; /**< The policy file that decides it, if any. */

    /** @return Whether agents are refused: the switch is off. @since 3.0.0 */
    [[nodiscard]] bool refused() const noexcept;

    /** @return {"allowed": true, false or null, "managed", "policy_file"}. @since 3.0.0 */
    [[nodiscard]] JSONObject to_json() const;
};

//=============================================================================================================
/**
 * @param[in] settings_file     The person's settings (user_settings_file()).
 * @param[in] policies          The administrator's policy files (policy_files()).
 *
 * @return The switch: agents.allowed of the first policy file that sets it, else of the settings.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT AgentConsent read_agent_consent(const std::filesystem::path& settings_file, std::span<const std::filesystem::path> policies);

//=============================================================================================================
/**
 * Sets the switch in the person's settings.
 *
 * @param[in] allowed           Whether AI agents may use MNE-CPP.
 * @param[in] settings_file     The person's settings (user_settings_file()).
 * @param[in] policies          The administrator's policy files (policy_files()).
 *
 * @return Nothing, or InvalidArgument (the policy decides it) or the settings file's error.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT Expected<void> write_agent_consent(bool allowed, const std::filesystem::path& settings_file, std::span<const std::filesystem::path> policies);

} // namespace mne

#endif // ENGINE_MCP_CLIENTS_H
