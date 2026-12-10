//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     applications.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    MCPApplications: the manifest, the registries of applications before they run, headless instances on
 *           demand and their idle shutdown.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "applications.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <format>
#include <fstream>
#include <sstream>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mcpgateway;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

constexpr std::string_view kFilePlaceholder = "{file}";

/** How long a started instance has to end after it was asked to, before it is ended by force. */
constexpr std::chrono::seconds kStopGrace{5};

#if defined(_WIN32)
constexpr std::string_view kExecutableSuffix = ".exe";
#else
constexpr std::string_view kExecutableSuffix = "";
#endif

/** @return The text of a file, or empty. */
std::string read_text(const std::filesystem::path& file)
{
    std::ifstream in(file, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

/** @return The modification time of a file as a number, or 0. */
std::int64_t modified(const std::filesystem::path& file)
{
    std::error_code error;
    const auto time = std::filesystem::last_write_time(file, error);
    return error ? 0 : static_cast<std::int64_t>(time.time_since_epoch().count());
}

/** @return The static entries of a registry document: without device controls, node parameters and state. */
std::vector<JSONObject> static_entries(const JSONObject& registry)
{
    std::vector<JSONObject> entries;
    for (const JSONValue& value : registry["commands"].to_array()) {
        JSONObject entry = value.to_object();
        const std::string_view source = entry["source"].to_string();
        if (entry["id"].to_string().empty() || source == "device" || source == "pipeline") {
            continue;
        }
        entry.remove("enabled");
        entries.push_back(std::move(entry));
    }
    std::ranges::sort(entries, {}, [](const JSONObject& entry) { return entry["id"].to_std_string(); });
    return entries;
}

/** Waits until a process ended or @p timeout passed; @return whether it ended. */
bool wait_for_end(std::int64_t pid, std::chrono::milliseconds timeout)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (process_running(pid)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return true;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

std::string MCPApplicationSpec::tool_name() const
{
    std::string_view stem = application;
    if (stem.starts_with("mne_")) {
        stem.remove_prefix(4);
    }
    return "mne_app_" + std::string(stem);
}

//=============================================================================================================

MCPApplications::MCPApplications(MCPInstanceHub& hub, Options options)
: m_hub(hub)
, m_options(std::move(options))
{
}

//=============================================================================================================

MCPApplications::~MCPApplications()
{
    {
        const std::lock_guard lock(m_reaperMutex);
        m_reaperStop = true;
    }
    m_reaperWake.notify_all();
    if (m_reaper.joinable()) {
        m_reaper.join();
    }
    stop_all();
}

//=============================================================================================================

std::filesystem::path MCPApplications::locate(const std::string& executable) const
{
    std::error_code error;
    for (const std::filesystem::path& dir : m_options.dirs) {
        const std::filesystem::path plain = dir / (executable + std::string(kExecutableSuffix));
        if (std::filesystem::is_regular_file(plain, error)) {
            return plain;
        }
#if defined(__APPLE__)
        const std::filesystem::path bundled = dir / (executable + ".app") / "Contents" / "MacOS" / executable;
        if (std::filesystem::is_regular_file(bundled, error)) {
            return bundled;
        }
#endif
    }
    return {};
}

//=============================================================================================================

void MCPApplications::load()
{
    std::vector<MCPApplicationSpec> specs;
    const JSONDocument manifest = m_options.manifest.empty() ? JSONDocument() : JSONDocument::from_json(read_text(m_options.manifest));
    if (manifest.is_object()) {
        for (const JSONValue& value : manifest.object()["applications"].to_array()) {
            const JSONObject& entry = value.to_object();
            MCPApplicationSpec spec;
            spec.application = entry["application"].to_std_string();
            if (spec.application.empty()) {
                continue;
            }
            spec.executable = std::string(entry["executable"].to_string(spec.application));
            spec.title = std::string(entry["title"].to_string(spec.application));
            spec.description = entry["description"].to_std_string();
            spec.registry_args = entry["registry"].to_array().to_string_list();
            spec.launch_args = entry["launch"].to_array().to_string_list();
            spec.quit_command = entry["quit"].to_std_string();
            spec.own_tool = entry["tool"].to_string("application") == "application";
            spec.enabled = entry["enabled"].to_bool(true);
            if (spec.enabled) {
                spec.path = locate(spec.executable);
            }
            specs.push_back(std::move(spec));
        }
    }
    for (MCPApplicationSpec& spec : specs) {
        if (spec.enabled && !spec.path.empty()) {
            read_registry(spec);
        }
        if (!spec.own_tool && !spec.commands.empty()) {
            // The consolidated tools describe it before it runs
            m_hub.remember_registry(spec.application, spec.commands);
        }
    }
    const std::lock_guard lock(m_mutex);
    m_specs = std::move(specs);
}

//=============================================================================================================

void MCPApplications::read_registry(MCPApplicationSpec& spec) const
{
    const std::int64_t mtime = modified(spec.path);
    std::error_code error;
    const auto size = static_cast<std::int64_t>(std::filesystem::file_size(spec.path, error));
    const std::filesystem::path cached = m_options.cache_dir.empty() ? std::filesystem::path() : m_options.cache_dir / (spec.application + ".registry.json");
    if (!cached.empty()) {
        const JSONDocument document = JSONDocument::from_json(read_text(cached));
        if (document.is_object() && document.object()["path"].to_string() == spec.path.generic_string() && document.object()["mtime"].to_integer() == mtime &&
            document.object()["size"].to_integer() == size) {
            spec.commands = static_entries(document.object());
            return;
        }
    }
    TemporaryDirectory scratch("mne_mcp");
    const std::filesystem::path exported = scratch.file_path("registry.json");
    std::vector<std::string> args;
    bool toFile = false;
    for (const std::string& arg : spec.registry_args) {
        if (arg == kFilePlaceholder) {
            args.push_back(exported.string());
            toFile = true;
        } else {
            args.push_back(arg);
        }
    }
    ProcessOptions options;
    options.timeout = m_options.registry_timeout;
    const ProcessResult run = run_process(spec.path, args, options);
    if (!run.ok()) {
        spec.error = run.timed_out ? "--registry-json timed out" : std::format("its registry export failed (exit code {}): {}", run.exit_code, run.std_err.substr(0, 400));
        return;
    }
    const JSONDocument document = JSONDocument::from_json(toFile ? read_text(exported) : run.std_out);
    if (!document.is_object() || !document.object()["commands"].is_array()) {
        spec.error = "its registry export is no registry document";
        return;
    }
    spec.commands = static_entries(document.object());
    if (!cached.empty()) {
        JSONArray commands;
        for (const JSONObject& entry : spec.commands) {
            commands.append(entry);
        }
        std::filesystem::create_directories(cached.parent_path(), error);
        const std::filesystem::path temporary = cached.string() + ".tmp";
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            out << JSONDocument(JSONObject{{"schema", "mne-cpp.command-registry/1"},
                                           {"application", spec.application},
                                           {"path", spec.path.generic_string()},
                                           {"mtime", mtime},
                                           {"size", size},
                                           {"commands", commands}})
                       .to_json();
        }
        std::filesystem::rename(temporary, cached, error);
    }
}

//=============================================================================================================

std::vector<MCPApplicationSpec> MCPApplications::applications() const
{
    const std::lock_guard lock(m_mutex);
    return m_specs;
}

//=============================================================================================================

std::optional<MCPApplicationSpec> MCPApplications::find(std::string_view application) const
{
    const std::lock_guard lock(m_mutex);
    const auto it = std::ranges::find(m_specs, application, &MCPApplicationSpec::application);
    return it == m_specs.end() ? std::nullopt : std::optional<MCPApplicationSpec>(*it);
}

//=============================================================================================================

std::optional<MCPApplicationSpec> MCPApplications::find_tool(std::string_view tool) const
{
    const std::lock_guard lock(m_mutex);
    const auto it = std::ranges::find_if(m_specs, [&](const MCPApplicationSpec& spec) { return spec.own_tool && spec.tool_name() == tool; });
    return it == m_specs.end() ? std::nullopt : std::optional<MCPApplicationSpec>(*it);
}

//=============================================================================================================

std::vector<std::string> MCPApplications::executables() const
{
    const std::lock_guard lock(m_mutex);
    std::vector<std::string> names;
    names.reserve(m_specs.size());
    for (const MCPApplicationSpec& spec : m_specs) {
        names.push_back(spec.executable);
    }
    return names;
}

//=============================================================================================================

std::expected<std::string, CommandError> MCPApplications::launch(std::string_view application, const std::atomic<bool>* cancelled)
{
    const std::lock_guard launching(m_launchMutex);
    const std::optional<MCPApplicationSpec> spec = find(application);
    if (!spec || !spec->enabled) {
        return std::unexpected(CommandError{"not_found", std::format("'{}' is no application the gateway can start", application), "mne_instances lists the applications."});
    }
    if (spec->path.empty()) {
        return std::unexpected(CommandError{"not_found", std::format("{} is not installed next to the gateway", spec->executable),
                                            "Install it, or start mne_mcp with --apps-dir <folder of the executable>."});
    }
    // An instance started earlier that still runs serves again
    {
        const std::lock_guard lock(m_mutex);
        for (auto& [id, started] : m_started) {
            if (started.application == application && process_running(started.pid) && m_hub.instance(id)) {
                started.used = std::chrono::steady_clock::now();
                return id;
            }
        }
    }
    std::error_code error;
    std::filesystem::path log;
    if (!m_options.log_dir.empty()) {
        std::filesystem::create_directories(m_options.log_dir, error);
        log = m_options.log_dir / (spec->application + "_mcp.log");
    }
    const Expected<std::int64_t> pid = start_detached_process(spec->path, spec->launch_args, log);
    if (!pid) {
        return std::unexpected(CommandError{"failed", std::format("cannot start {}: {}", spec->executable, pid.error().what()), {}});
    }
    const auto deadline = std::chrono::steady_clock::now() + m_options.launch_timeout;
    for (;;) {
        m_hub.refresh();
        for (const MCPInstanceView& view : m_hub.instances()) {
            if (view.instance.pid == *pid && view.connected) {
                const std::lock_guard lock(m_mutex);
                m_started[view.id] = Started{spec->application, *pid, std::chrono::steady_clock::now()};
                return view.id;
            }
        }
        if (!process_running(*pid)) {
            return std::unexpected(CommandError{"failed", std::format("{} (process {}) ended before it opened its control channel", spec->executable, *pid),
                                                log.empty() ? std::string() : std::format("Its log is {}.", log.string())});
        }
        if (cancelled != nullptr && cancelled->load()) {
            terminate_process(*pid);
            return std::unexpected(CommandError{"cancelled", std::format("the start of {} was cancelled", spec->executable), {}});
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            terminate_process(*pid);
            return std::unexpected(CommandError{"timeout", std::format("{} (process {}) wrote no instance file in time", spec->executable, *pid), {}});
        }
        std::this_thread::sleep_for(m_options.poll_interval);
    }
}

//=============================================================================================================

bool MCPApplications::started_here(std::string_view instance) const
{
    const std::lock_guard lock(m_mutex);
    return m_started.contains(instance);
}

//=============================================================================================================

void MCPApplications::touch(std::string_view instance)
{
    const std::lock_guard lock(m_mutex);
    if (const auto it = m_started.find(instance); it != m_started.end()) {
        it->second.used = std::chrono::steady_clock::now();
    }
}

//=============================================================================================================

void MCPApplications::stop(const std::string& instance, const Started& started)
{
    if (!process_running(started.pid)) {
        return;
    }
    const std::optional<MCPApplicationSpec> spec = find(started.application);
    if (spec && !spec->quit_command.empty()) {
        if (const std::optional<MCPInstanceView> view = m_hub.instance(instance); view && view->may_act) {
            std::ignore = m_hub.call(instance, spec->quit_command, JSONObject(), std::chrono::seconds(5));
        }
    }
    if (wait_for_end(started.pid, kStopGrace)) {
        return;
    }
    terminate_process(started.pid);
    if (!wait_for_end(started.pid, kStopGrace)) {
        terminate_process(started.pid, true);
    }
}

//=============================================================================================================

void MCPApplications::stop_idle()
{
    const auto now = std::chrono::steady_clock::now();
    std::vector<std::pair<std::string, Started>> idle;
    {
        const std::lock_guard lock(m_mutex);
        for (auto it = m_started.begin(); it != m_started.end();) {
            if (!process_running(it->second.pid) || now - it->second.used >= m_options.idle_timeout) {
                idle.emplace_back(it->first, it->second);
                it = m_started.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (const auto& [instance, started] : idle) {
        stop(instance, started);
    }
    if (!idle.empty()) {
        m_hub.refresh();
    }
}

//=============================================================================================================

void MCPApplications::stop_all()
{
    std::map<std::string, Started, std::less<>> started;
    {
        const std::lock_guard lock(m_mutex);
        started.swap(m_started);
    }
    for (const auto& [instance, entry] : started) {
        stop(instance, entry);
    }
}

//=============================================================================================================

void MCPApplications::start_reaper(std::chrono::milliseconds period)
{
    if (m_reaper.joinable()) {
        return;
    }
    m_reaper = std::thread([this, period] {
        std::unique_lock lock(m_reaperMutex);
        while (!m_reaperStop) {
            m_reaperWake.wait_for(lock, period, [this] { return m_reaperStop; });
            if (m_reaperStop) {
                break;
            }
            lock.unlock();
            stop_idle();
            lock.lock();
        }
    });
}
