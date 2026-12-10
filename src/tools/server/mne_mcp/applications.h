//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     applications.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    MCPApplications: the MNE-CPP applications the gateway knows before they run (their registries from
 *           --registry-json), started headless on demand and stopped again when idle (D50).
 *
 * The manifest next to the gateway (mne_mcp.json) names the applications on the shared application frame and how to
 * ask each for its registry and how to start it headless. Their registries are read once per executable and
 * modification time, so their commands are MCP tools before the application runs. When an agent calls a command of
 * an application that does not run, the gateway starts it headless (`<app> --headless --control --grant-agents`),
 * waits for its instance file and forwards the call through MCPInstanceHub. An instance the gateway started may act
 * (D50) and is stopped after it was idle for a while and when the gateway ends; an instance the user started is
 * never stopped and keeps the user's consent: its agents observe until the user grants them to act.
 */

#ifndef MNE_MCP_APPLICATIONS_H
#define MNE_MCP_APPLICATIONS_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "instance_hub.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mcpgateway
//=============================================================================================================

namespace mcpgateway
{

//=============================================================================================================
/**
 * @brief An application of the manifest: how to ask for its registry and how to start it headless.
 *
 * @since 3.0.0
 */
struct MCPApplicationSpec
{
    std::string application{};                /**< Its name in instance files, e.g. "mne_scan". */
    std::string executable{};                 /**< Its executable without suffix. */
    std::string title{};                      /**< E.g. "MNE Scan". */
    std::string description{};                /**< What it is for, in the description of its tool. */
    std::vector<std::string> registry_args{}; /**< Arguments that print its registry; "{file}" stands for a file to write it to. */
    std::vector<std::string> launch_args{};   /**< Arguments that start it headless with its control channel. */
    std::string quit_command{};               /**< The command that ends it, e.g. "app.quit"; empty: it is ended by a signal. */
    bool own_tool = true;                     /**< Whether it gets a tool mne_app_<name>; false: the consolidated tools serve it. */
    bool enabled = true;                      /**< Whether it is on the shared frame yet; disabled ones are never run. */
    std::filesystem::path path{};             /**< Its executable, where it was found; empty if it is not installed. */
    std::vector<mne::JSONObject> commands{};  /**< Its static registry entries, ascending by id. */
    std::string error{};                      /**< Why its registry is unknown; empty if it is known. */

    /** @return The name of its tool: mne_app_<application without the mne_ prefix>. */
    [[nodiscard]] std::string tool_name() const;
};

//=============================================================================================================
/**
 * @brief The applications of the manifest: their registries before they run, headless instances on demand and the
 * idle shutdown of the instances the gateway started.
 *
 * @since 3.0.0
 */
class MCPApplications
{
public:
    /** @brief Where the manifest and the applications are, and how long the gateway waits for them. */
    struct Options
    {
        std::filesystem::path manifest{};                                        /**< mne_mcp.json; empty for none. */
        std::vector<std::filesystem::path> dirs{};                               /**< Folders the executables are looked up in. */
        std::filesystem::path cache_dir{};                                       /**< Folder of the remembered registries; empty for none. */
        std::filesystem::path log_dir{};                                         /**< Folder of the logs of started instances; empty for none. */
        std::chrono::milliseconds registry_timeout{std::chrono::seconds(60)};    /**< Longest wait for --registry-json. */
        std::chrono::milliseconds launch_timeout{std::chrono::seconds(60)};      /**< Longest wait for a started instance. */
        std::chrono::milliseconds idle_timeout{std::chrono::seconds(600)};       /**< Idle time after which a started instance is stopped. */
        std::chrono::milliseconds poll_interval{std::chrono::milliseconds(100)}; /**< Interval of the waits. */
    };

    //=========================================================================================================
    /**
     * @param[in] hub       The running applications; it must outlive this object.
     * @param[in] options   Manifest, folders and timeouts.
     */
    MCPApplications(MCPInstanceHub& hub, Options options);

    /** Stops every instance the gateway started. */
    ~MCPApplications();

    MCPApplications(const MCPApplications&) = delete;
    MCPApplications& operator=(const MCPApplications&) = delete;
    MCPApplications(MCPApplications&&) = delete;
    MCPApplications& operator=(MCPApplications&&) = delete;

    /** Reads the manifest, finds the executables and reads their registries (remembered ones as they are). */
    void load();

    /** @return The applications of the manifest, installed or not, in its order. */
    [[nodiscard]] std::vector<MCPApplicationSpec> applications() const;

    /** @param[in] application   A name. @return Its specification, or nullopt. */
    [[nodiscard]] std::optional<MCPApplicationSpec> find(std::string_view application) const;

    /** @param[in] tool   An MCP tool name. @return The application whose tool it is, or nullopt. */
    [[nodiscard]] std::optional<MCPApplicationSpec> find_tool(std::string_view tool) const;

    /** @return The executables an application of the manifest has, enabled or not: never described as tools. */
    [[nodiscard]] std::vector<std::string> executables() const;

    //=========================================================================================================
    /**
     * Starts an application headless and waits for its instance file.
     *
     * @param[in] application   The application.
     * @param[in] cancelled     Set when the caller gives up; null for never.
     *
     * @return The id of its instance ("<application>-<pid>"), or not_found / failed / timeout / cancelled.
     */
    [[nodiscard]] std::expected<std::string, mne::CommandError> launch(std::string_view application, const std::atomic<bool>* cancelled = nullptr);

    /** @param[in] instance   An instance id. @return Whether the gateway started it. */
    [[nodiscard]] bool started_here(std::string_view instance) const;

    /** @param[in] instance   An instance the gateway started: it was just used, so its idle time starts again. */
    void touch(std::string_view instance);

    /** Stops the instances the gateway started that were idle longer than the idle timeout. */
    void stop_idle();

    /** Stops every instance the gateway started. */
    void stop_all();

    /** Starts a thread that runs stop_idle() every @p period; idempotent. */
    void start_reaper(std::chrono::milliseconds period);

private:
    /** @brief An instance the gateway started. */
    struct Started
    {
        std::string application;
        std::int64_t pid = 0;
        std::chrono::steady_clock::time_point used;
    };

    void read_registry(MCPApplicationSpec& spec) const;
    void stop(const std::string& instance, const Started& started);
    [[nodiscard]] std::filesystem::path locate(const std::string& executable) const;

    MCPInstanceHub& m_hub;
    Options m_options;
    mutable std::mutex m_mutex; /**< The members below. */
    std::vector<MCPApplicationSpec> m_specs;
    std::map<std::string, Started, std::less<>> m_started;

    std::mutex m_launchMutex; /**< One launch at a time, so two calls do not start two instances. */
    std::mutex m_reaperMutex;
    std::condition_variable m_reaperWake;
    bool m_reaperStop = false;
    std::thread m_reaper;
};

} // namespace mcpgateway

#endif // MNE_MCP_APPLICATIONS_H
