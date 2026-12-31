//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     cli_tools.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    MCPToolDirectory: the command-line tools of MNE-CPP as MCP tools, described by their --describe-json and
 *           run as subprocesses within the read and write roots the user gave the gateway.
 *
 * Each tool installed next to the gateway (or in --tools-dir) describes itself with --describe-json (T15.1): its
 * options and arguments as JSON Schema, its effects, whether it writes a --json result and --progress json lines. The
 * directory turns each description into an MCP tool "mne_tool_<name>" (mne_show_fiff becomes mne_tool_show_fiff),
 * remembers the descriptions per executable path and modification time, maps the arguments of a call to a command
 * line and runs the tool with a timeout. Consent (D23, Automation Architecture "Safety and data protection"): input
 * paths must lie in a read root, output paths in a write root, and a tool that may write files runs only when the
 * user gave a write root; tools that acquire, record, stimulate or use the network are not offered at all.
 */

#ifndef MNE_MCP_CLI_TOOLS_H
#define MNE_MCP_CLI_TOOLS_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mcpgateway
//=============================================================================================================

namespace mcpgateway
{

//=============================================================================================================
/**
 * @brief What a running tool call may use: whether it was cancelled, and where its progress goes.
 *
 * @since 3.0.0
 */
struct MCPCallContext
{
    /** Receives progress: done so far, the total and what happens now. */
    using Progress = std::function<void(double progress, double total, std::string_view message)>;

    const std::atomic<bool>* cancelled = nullptr; /**< Set when the client cancels; null for never. */
    Progress progress{};                          /**< Progress receiver; empty for none. */

    std::function<bool()> access_revoked{}; /**< Recheck the grant on each batch item and while a process runs. */
    bool as_task = false;                   /**< The client requested an MCP task for a job. */

    /** @return Whether the call was cancelled. */
    [[nodiscard]] bool is_cancelled() const
    {
        return (cancelled != nullptr && cancelled->load()) || (access_revoked && access_revoked());
    }

    /** Reports progress, if anyone listens. */
    void report(double done, double total, std::string_view message) const
    {
        if (progress) {
            progress(done, total, message);
        }
    }
};

//=============================================================================================================
/**
 * @brief The command-line tools as MCP tools: discovery through --describe-json, consent through read and write
 * roots, and runs as subprocesses.
 *
 * @since 3.0.0
 */
class MCPToolDirectory
{
public:
    /** @brief Where the tools are, what they may touch and how long they may run. */
    struct Options
    {
        std::filesystem::path dir{};                                          /**< Folder of the tools. */
        std::vector<std::string> names{};                                     /**< The tools of the folder; empty: every mne_* executable in it. */
        std::vector<std::filesystem::path> files{};                           /**< Single tools offered besides those of the folder. */
        std::vector<std::string> skip{};                                      /**< Executables never run (applications, this gateway, servers). */
        std::filesystem::path cache_dir{};                                    /**< Folder of the remembered descriptions; empty for none. */
        std::vector<std::filesystem::path> read_roots{};                      /**< Folders input paths may lie in. */
        std::vector<std::filesystem::path> write_roots{};                     /**< Folders output paths may lie in; empty: no tool writes. */
        std::chrono::milliseconds describe_timeout{std::chrono::seconds(20)}; /**< Longest wait for --describe-json. */
        std::chrono::milliseconds run_timeout{std::chrono::seconds(3600)};    /**< Longest run of a tool. */
        std::size_t output_limit = 20000;                                     /**< Bytes of standard output and error kept in a result. */
    };

    /** @param[in] options   Folder, roots and timeouts. */
    explicit MCPToolDirectory(Options options);

    /** Finds the tools and reads their descriptions: remembered ones as they are, the others from --describe-json. */
    void discover();

    /** @return The MCP tools, ascending by name. */
    [[nodiscard]] mne::JSONArray tools() const;

    /** @param[in] name   An MCP tool name. @return Whether it is one of the command-line tools. */
    [[nodiscard]] bool has(std::string_view name) const;

    /** @return "<executable>: <why>" for each tool that is not offered (no description, or effects agents may not use). */
    [[nodiscard]] std::vector<std::string> skipped() const;

    //=========================================================================================================
    /**
     * Runs a tool: checks the arguments against its input schema and the roots, runs it with --json and
     * --progress json where it has them, and returns the CallToolResult.
     *
     * @param[in] name        The MCP tool.
     * @param[in] arguments   Its arguments.
     * @param[in] context     Cancellation and progress.
     *
     * @return {"content", "structuredContent": {"tool", "exit_code", "result", "stdout", "stderr", "error"}, "isError"}.
     */
    [[nodiscard]] mne::JSONObject call(std::string_view name, const mne::JSONObject& arguments, const MCPCallContext& context) const;

    /** @param[in] executable   E.g. "mne_show_fiff". @return Its MCP tool name, e.g. "mne_tool_show_fiff". */
    [[nodiscard]] static std::string tool_name(std::string_view executable);

private:
    /** @brief A described tool. */
    struct Tool
    {
        std::string executable;      /**< E.g. "mne_show_fiff". */
        std::filesystem::path path;  /**< Its file. */
        mne::JSONObject description; /**< Its --describe-json. */
    };

    /** Run only an individually registered executable. Validation never starts it. */
    enum class Phase
    {
        Validate,
        Execute
    };
    [[nodiscard]] mne::JSONObject runOne(std::string_view name, const mne::JSONObject& arguments, const MCPCallContext& context, Phase phase) const;
    [[nodiscard]] mne::JSONObject runBatch(const mne::JSONObject& arguments, const MCPCallContext& context) const;
    [[nodiscard]] std::vector<std::filesystem::path> candidates() const;
    [[nodiscard]] mne::JSONObject describe(const std::filesystem::path& path, std::string& why) const;

    Options m_options;
    std::map<std::filesystem::path, std::filesystem::path> m_rootTargets; /**< Original grants, before any tool starts. */
    mutable std::mutex m_mutex;                                           /**< The members below. */
    std::map<std::string, Tool, std::less<>> m_tools;
    std::vector<std::string> m_skipped;
};

} // namespace mcpgateway

#endif // MNE_MCP_CLI_TOOLS_H
