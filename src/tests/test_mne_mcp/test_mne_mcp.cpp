//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mne_mcp.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests of mne_mcp, the MCP gateway: the protocol over stdio (both eras) against fake applications in this
 *           process, an agent session against the MNE Scan acquisition service whose changes end up annotated in the
 *           recording, the command-line tools as MCP tools (descriptions, consent, --json results, progress and the
 *           Tasks extension) and ex_viz_application started headless on demand and stopped when idle (D50).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/child_process.h"
#include "../common/mne_test.h"
#include <mne/base/byte_stream.h>
#include <mne/base/json.h>
#include <mne/base/process.h>
#include <mne/base/sha256.h>
#include <mne/base/string_utils.h>
#include <mne/core/annotations.h>
#include <mne/core/raw.h>
#include <mne/io/raw_reader.h>
#include <mne/math/matrix.h>
#include <mne/engine/application_instance.h>
#include <mne/engine/command_registry.h>
#include <mne/engine/control_channel.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>
#include <variant>
#include <utility>
#include <cstdint>
#include <thread>
#include <system_error>
#include <sstream>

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

constexpr const char* kModern = "2026-07-28";

/** @return The folder of the executables next to the tests. */
std::filesystem::path bin_dir()
{
#if defined(_WIN32)
    return mne::executable_dir();
#else
    return mne::executable_dir() / ".." / "bin";
#endif
}

/** @return An executable of MNE-CPP. */
std::filesystem::path executable(std::string_view name)
{
#if defined(_WIN32)
    return bin_dir() / (std::string(name) + ".exe");
#else
    return bin_dir() / std::string(name);
#endif
}

/** @return The folder of the test, where mne_mcp_fake_tool is built too. */
std::filesystem::path test_dir()
{
    return mne::executable_dir();
}

/** @return The folder of the examples. */
std::filesystem::path examples_dir()
{
#if defined(_WIN32)
    return bin_dir();
#else
    return test_dir() / ".." / "examples";
#endif
}

/** @return The fake tool next to the test. */
std::filesystem::path fake_tool()
{
#if defined(_WIN32)
    return test_dir() / "mne_mcp_fake_tool.exe";
#else
    return test_dir() / "mne_mcp_fake_tool";
#endif
}

/** @return ex_viz_application, plain or in its macOS bundle; empty if it is not built. */
std::filesystem::path viz_application()
{
    const std::filesystem::path dir = examples_dir();
    std::error_code error;
    for (const std::filesystem::path& candidate : {dir / "ex_viz_application", dir / "ex_viz_application.exe",
                                                   dir / "ex_viz_application.app" / "Contents" / "MacOS" / "ex_viz_application"}) {
        if (std::filesystem::is_regular_file(candidate, error)) {
            return candidate;
        }
    }
    return {};
}

/** Waits until @p predicate holds or @p timeout passes; @return whether it held. */
bool eventually(const std::function<bool()>& predicate, std::chrono::milliseconds timeout)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return true;
}

/** @return Compact JSON of an object. */
std::string text_of(const JSONObject& object)
{
    return JSONDocument(object).to_json(JSONDocument::Compact);
}

/** @return The _meta of a modern request. */
JSONObject modern_meta(std::string_view version = kModern)
{
    return JSONObject{{"io.modelcontextprotocol/protocolVersion", version},
                      {"io.modelcontextprotocol/clientCapabilities", JSONObject()},
                      {"io.modelcontextprotocol/clientInfo", JSONObject{{"name", "test_mne_mcp"}, {"version", "1"}}}};
}

/** @return The schema of an object with these properties. */
JSONObject object_schema(JSONObject properties, const std::vector<std::string>& required = {})
{
    JSONObject schema{{"type", "object"}, {"properties", std::move(properties)}, {"additionalProperties", false}};
    if (!required.empty()) {
        schema.insert("required", JSONArray::from_string_list(required));
    }
    return schema;
}

/** @return A registry entry. */
CommandEntry make_entry(std::string id, CommandKind kind, std::uint32_t effects, JSONObject params, CommandEntry::Handler handler)
{
    CommandEntry made;
    made.id = std::move(id);
    made.label = made.id;
    made.description = "Test entry " + made.id + ".";
    made.kind = kind;
    made.effects = effects;
    made.params = std::move(params);
    made.result = JSONObject{{"type", "object"}};
    made.handler = std::move(handler);
    return made;
}

/**
 * An application with a control channel in this process, as mne_mcp finds it: a registry with a few commands of
 * MNE Scan's shape, a ControlServer and an instance file.
 */
class FakeApplication
{
public:
    explicit FakeApplication(std::string application)
    : m_application(std::move(application))
    {
        add_entries();
        ControlServer::Options options;
        options.application = m_application;
        options.version = "3.0.0";
        auto started = ControlServer::start(m_registry, options);
        if (!started) {
            return;
        }
        m_server = std::move(*started);
        m_server->set_change_listener([this](const ControlChange& change) {
            const std::lock_guard lock(m_mutex);
            m_changes.push_back(change);
        });
        m_instance.application = m_application;
        m_instance.version = "3.0.0";
        m_instance.pid = current_process_id();
        m_instance.host = m_server->address();
        m_instance.port = m_server->port();
        m_instance.token = m_server->token();
        m_instance.setup = "fake";
        m_instance.started = "2026-01-02T03:04:05.000Z";
        std::ignore = write_instance_file(m_instance);
    }

    ~FakeApplication()
    {
        close();
    }

    FakeApplication(const FakeApplication&) = delete;
    FakeApplication& operator=(const FakeApplication&) = delete;
    FakeApplication(FakeApplication&&) = delete;
    FakeApplication& operator=(FakeApplication&&) = delete;

    /** Removes the instance file and closes the channel. */
    void close()
    {
        if (m_server) {
            remove_instance_file(m_instance);
            m_server->stop();
            m_server.reset();
        }
    }

    [[nodiscard]] bool ok() const
    {
        return m_server != nullptr && !m_instance.file.empty();
    }

    [[nodiscard]] std::string id() const
    {
        return std::format("{}-{}", m_application, m_instance.pid);
    }

    [[nodiscard]] ControlServer& server()
    {
        return *m_server;
    }

    [[nodiscard]] CommandRegistry& registry()
    {
        return m_registry;
    }

    /** @return The changes agents made. */
    [[nodiscard]] std::vector<ControlChange> agent_changes() const
    {
        const std::lock_guard lock(m_mutex);
        std::vector<ControlChange> changes;
        std::ranges::copy_if(m_changes, std::back_inserter(changes), [](const ControlChange& change) { return change.client.kind == ControlClientKind::Agent; });
        return changes;
    }

    std::atomic<bool> running{false};
    std::atomic<double> gain{1.0};
    std::atomic<double> cutoff{40.0};

private:
    void add_entries()
    {
        const JSONObject none = object_schema(JSONObject());
        std::ignore = m_registry.add(make_entry("observe.status", CommandKind::Status, EffectObserve, none, [this](const JSONObject&) -> CommandOutcome {
            return JSONValue(JSONObject{{"state", running.load() ? "running" : "ready"},
                                        {"run", JSONObject{{"seconds", running.load() ? 12.5 : 0.0}}},
                                        {"recording", JSONObject{{"state", "idle"}}}});
        }));
        std::ignore = m_registry.add(make_entry("observe.events", CommandKind::Status, EffectObserve,
                                                object_schema(JSONObject{{"after", JSONObject{{"type", "integer"}}}, {"limit", JSONObject{{"type", "integer"}}}}),
                                                [](const JSONObject&) -> CommandOutcome {
                                                    JSONArray events;
                                                    for (int i = 0; i < 150; ++i) {
                                                        events.append(JSONObject{{"sequence", i}, {"text", std::string(6000, 'x')}});
                                                    }
                                                    return JSONValue(JSONObject{{"events", events}});
                                                }));
        std::ignore = m_registry.add(make_entry("observe.alerts", CommandKind::Status, EffectObserve, none, [](const JSONObject&) -> CommandOutcome {
            JSONArray alerts;
            for (int i = 0; i < 25; ++i) {
                alerts.append(JSONObject{{"sequence", i}, {"severity", "medium"}});
            }
            return JSONValue(JSONObject{{"alerts", alerts}, {"last", 25}});
        }));
        std::ignore = m_registry.add(make_entry("observe.results", CommandKind::Status, EffectObserve, none, [](const JSONObject&) -> CommandOutcome {
            return JSONValue(JSONObject{{"average", JSONObject{{"evoked", JSONObject{{"nave", 40}}}}}});
        }));
        CommandEntry start = make_entry("scan.start", CommandKind::Instant, EffectAcquire, none, [this](const JSONObject&) -> CommandOutcome {
            running.store(true);
            return JSONValue(JSONObject{{"state", "running"}});
        });
        start.label = "Start acquisition";
        start.when = "ready|stopped";
        std::ignore = m_registry.add(std::move(start));
        CommandEntry marker = make_entry("marker.add", CommandKind::Instant, EffectRecord,
                                         object_schema(JSONObject{{"label", JSONObject{{"type", "string"}, {"description", "Its text."}}},
                                                                  {"code", JSONObject{{"type", "integer"}, {"minimum", 0}}}},
                                                       {"label"}),
                                         [](const JSONObject& params) -> CommandOutcome { return JSONValue(JSONObject{{"text", params["label"]}}); });
        marker.description = "Adds a marker to the event log and the recording.";
        marker.examples = {JSONObject{{"label", "eyes closed"}, {"code", 1}}};
        std::ignore = m_registry.add(std::move(marker));
        std::ignore = m_registry.add(make_entry("setup.load", CommandKind::Dialog, EffectConfigure,
                                                object_schema(JSONObject{{"file", JSONObject{{"type", "string"}}}}, {"file"}),
                                                [](const JSONObject& params) -> CommandOutcome { return JSONValue(JSONObject{{"setup", params["file"]}}); }));
        std::ignore = m_registry.add(make_entry("device.open", CommandKind::Dialog, EffectConfigure, object_schema(JSONObject{{"name", JSONObject{{"type", "string"}}}}),
                                                [this](const JSONObject& params) -> CommandOutcome {
                                                    const std::string name = params["name"].to_std_string();
                                                    CommandEntry control = make_entry("devices/" + name + "/gain", CommandKind::Parameter, EffectConfigure,
                                                                                      object_schema(JSONObject{{"value", JSONObject{{"type", "number"}}}}),
                                                                                      [this](const JSONObject& values) -> CommandOutcome {
                                                                                          if (values.contains("value")) {
                                                                                              gain.store(values["value"].to_double());
                                                                                          }
                                                                                          return JSONValue(JSONObject{{"value", gain.load()}});
                                                                                      });
                                                    control.source = "device";
                                                    std::ignore = m_registry.add(std::move(control), true);
                                                    return JSONValue(JSONObject{{"name", name}});
                                                }));
        CommandEntry parameter = make_entry("pipeline/filter/h_freq", CommandKind::Parameter, EffectConfigure,
                                            object_schema(JSONObject{{"value", JSONObject{{"type", "number"}}}, {"at", JSONObject{{"type", "string"}}}}),
                                            [this](const JSONObject& params) -> CommandOutcome {
                                                if (params.contains("value")) {
                                                    cutoff.store(params["value"].to_double());
                                                }
                                                return JSONValue(JSONObject{{"value", cutoff.load()}});
                                            });
        parameter.source = "pipeline";
        std::ignore = m_registry.add(std::move(parameter));
    }

    std::string m_application;
    CommandRegistry m_registry;
    std::unique_ptr<ControlServer> m_server;
    ApplicationInstance m_instance;
    mutable std::mutex m_mutex;
    std::vector<ControlChange> m_changes;
};

/** mne_mcp in a process of its own, spoken to over its standard input and output. */
class Gateway
{
public:
    Gateway() = default;

    ~Gateway()
    {
        if (m_process) {
            m_process->kill();
        }
    }

    Gateway(const Gateway&) = delete;
    Gateway& operator=(const Gateway&) = delete;
    Gateway(Gateway&&) = delete;
    Gateway& operator=(Gateway&&) = delete;

    /** Starts the gateway; without @p everything without the command-line tools and the applications of its manifest. */
    [[nodiscard]] bool start(const mne::StringList& arguments = {}, bool everything = false, std::string_view program = "mne_mcp", const ProcessOptions& options = {})
    {
        mne::StringList all = arguments;
        if (!everything) {
            all.push_back("--no-tools");
            all.push_back("--no-apps");
        }
        m_process = std::make_unique<mne::test::ChildProcess>(executable(program), all, options, mne::test::ChildInput::Writable);
        return m_process->wait_for_started(std::chrono::milliseconds(10000));
    }

    /** Writes one line as it is. */
    void send_line(const std::string& line)
    {
        m_process->write(line + "\n");
    }

    /** Sends a request; @return its id. */
    std::int64_t send(std::string_view method, JSONObject params, bool modern = true)
    {
        if (modern) {
            JSONObject meta = params["_meta"].to_object(JSONObject());
            for (const auto& [key, value] : modern_meta()) {
                if (!meta.contains(key)) {
                    meta.insert(key, value);
                }
            }
            params.insert("_meta", meta);
        }
        const std::int64_t id = m_nextId++;
        send_line(text_of(JSONObject{{"jsonrpc", "2.0"}, {"id", id}, {"method", method}, {"params", params}}));
        return id;
    }

    /** Sends a notification. */
    void notify(std::string_view method, const JSONObject& params)
    {
        send_line(text_of(JSONObject{{"jsonrpc", "2.0"}, {"method", method}, {"params", params}}));
    }

    /** @return The first message received that @p match accepts, waiting up to @p timeout; an empty object if none came. */
    JSONObject wait_for(const std::function<bool(const JSONObject&)>& match, std::chrono::milliseconds timeout = 30s)
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        for (;;) {
            // The output seen before it is taken: what arrives meanwhile ends the wait below at once
            const std::size_t seen = m_process->output_size();
            take_lines();
            for (auto it = m_messages.begin(); it != m_messages.end(); ++it) {
                if (match(*it)) {
                    JSONObject found = *it;
                    m_messages.erase(it);
                    return found;
                }
            }
            if (std::chrono::steady_clock::now() >= deadline || !m_process->running()) {
                return {};
            }
            m_process->wait_for_more_output(seen, std::chrono::milliseconds(50));
        }
    }

    /** @return The response to request @p id. */
    JSONObject response(std::int64_t id, std::chrono::milliseconds timeout = 30s)
    {
        return wait_for([id](const JSONObject& message) { return message["id"].to_integer(-1) == id && !message.contains("method"); }, timeout);
    }

    /** @return The response to a request. */
    JSONObject request(std::string_view method, JSONObject params = {}, bool modern = true)
    {
        return response(send(method, std::move(params), modern));
    }

    /** @return The result of tools/call. */
    JSONObject call(std::string_view tool, const JSONObject& arguments)
    {
        return request("tools/call", JSONObject{{"name", tool}, {"arguments", arguments}})["result"].to_object();
    }

    /** @return A notification of @p method, waiting up to @p timeout. */
    JSONObject notification(std::string_view method, std::chrono::milliseconds timeout = 30s)
    {
        return wait_for([method](const JSONObject& message) { return message["method"].to_string() == method; }, timeout);
    }

    /** Closes standard input; @return the exit code, or -1. */
    int finish()
    {
        m_process->close_input();
        if (!m_process->wait_for_finished(std::chrono::milliseconds(60000))) {
            return -1;
        }
        take_lines();
        const mne::ProcessResult result = m_process->result();
        return result.started && !result.crashed && !result.cancelled ? result.exit_code : -1;
    }

private:
    void take_lines()
    {
        const std::string out = m_process->std_out_after(m_read);
        m_buffer += out;
        m_read += out.size();
        for (std::size_t end = m_buffer.find('\n'); end != std::string::npos; end = m_buffer.find('\n')) {
            const JSONDocument document = JSONDocument::from_json(std::string_view(m_buffer).substr(0, end));
            m_buffer.erase(0, end + 1);
            m_messages.push_back(document.is_object() ? document.object() : JSONObject{{"invalid", true}});
        }
    }

    std::unique_ptr<mne::test::ChildProcess> m_process;
    std::size_t m_read = 0; /**< The part of the standard output in m_buffer already. */
    std::string m_buffer;
    std::vector<JSONObject> m_messages;
    std::int64_t m_nextId = 1;
};

/** @brief A finished run of mne_mcp with its exit code and output. */
struct ToolRun
{
    int exit_code = -1;
    std::string out;
    std::string err;
};

ToolRun run_tool(const mne::StringList& arguments, bool everything = false, const std::vector<std::pair<std::string, std::string>>& environment = {})
{
    mne::ProcessOptions options;
    options.environment = environment;
    options.timeout = std::chrono::milliseconds(60000);
    mne::StringList all = arguments;
    if (!everything) {
        all.push_back("--no-tools");
        all.push_back("--no-apps");
    }
    // The standard input is empty: closed at once
    const mne::ProcessResult process = mne::run_process(executable("mne_mcp"), all, options);
    ToolRun run;
    if (process.timed_out) {
        return run;
    }
    run.exit_code = process.started && !process.crashed ? process.exit_code : -1;
    run.out = process.std_out;
    run.err = process.std_err;
    return run;
}

/** @return The tool of a tools/list result called @p name, or an empty object. */
JSONObject tool_named(const JSONArray& tools, std::string_view name)
{
    for (const JSONValue& tool : tools) {
        if (tool["name"].to_string() == name) {
            return tool.to_object();
        }
    }
    return {};
}

/** @return Whether an annotation of the file contains @p text. */
bool annotated(const Annotations& annotations, std::string_view text)
{
    return std::ranges::any_of(annotations, [&](const Annotation& annotation) { return annotation.description.find(text) != std::string::npos; });
}

/** @return The error code in a tools/call result. */
std::string error_code(const JSONObject& result)
{
    return result["structuredContent"]["error"]["code"].to_std_string();
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestMneMcp
 *
 * @brief Tests mne_mcp over stdio against fake applications and against the MNE Scan service.
 */
class TestMneMcp
{
public:
    void initTestCase();
    void init();
    void commandLine();
    void dispatchesInstalledCommands();
    void readsLocalRecordings();
    void discoversAnalysisSkills();
    void negotiatesBrowserApps();
    void pollsScanEvents();
    void configuresClients();
    void listsToolsWithoutApplications();
    void checksProtocolVersionsAndMessages();
    void servesTheInitializeHandshake();
    void generatesToolsFromTheRegistry();
    void observesAndIsRefusedUntilGranted();
    void logsToolCalls();
    void addressesControlsParametersAndCommands();
    void reportsRegistryChangesAndResourceUpdates();
    void waitsAndCancels();
    void choosesAmongSeveralApplications();
    void remembersRegistries();
    void agentControlsTheScanService();
    void drivesSyntheticControls();
    void describesItselfAndOffersTheTools();
    void refusesToolsWithoutConsent();
    void keepsSubjectToolsInsideTheGrant();
    void reportsProgressAndServesTasks();
    void runsBatchesWithIndividualPermissions();
    void revokesActiveSessions();
    void startsApplicationsOnDemand();
    void leavesTheUsersInstanceAlone();
    void reportsBrokenToolsAndApplications();

private:
    [[nodiscard]] static std::filesystem::path resources();

    mne::TemporaryDirectory m_settings;
    mne::TemporaryDirectory m_dir;
};

//=============================================================================================================

std::filesystem::path TestMneMcp::resources()
{
    return mne::executable_dir() / ".." / "resources";
}

//=============================================================================================================

void TestMneMcp::initTestCase()
{
    MNE_VERIFY(m_settings.is_valid());
    MNE_VERIFY(m_dir.is_valid());
    static_cast<void>(mne::test::set_environment("MNE_CPP_SETTINGS_DIR", utf8_from_path(m_settings.path())));
    if (!std::filesystem::exists(executable("mne_mcp"))) {
        MNE_SKIP("mne_mcp is not built");
    }
}

//=============================================================================================================

void TestMneMcp::init()
{
    // Every case starts without remembered registries
    std::error_code error;
    std::filesystem::remove_all(m_settings.path() / "mcp", error);
}

//=============================================================================================================

void TestMneMcp::commandLine()
{
    const ToolRun help = run_tool({"--help"});
    MNE_COMPARE(help.exit_code, 0);
    MNE_VERIFY(help.out.find("mne_mcp") != std::string::npos);
    MNE_VERIFY(help.out.find("--list-tools") != std::string::npos);
    const ToolRun version = run_tool({"--version"});
    MNE_COMPARE(version.exit_code, 0);
    MNE_VERIFY(version.out.find(MNE_CPP_VERSION) != std::string::npos);
    MNE_COMPARE(run_tool({"--colour"}).exit_code, 2);
    MNE_COMPARE(run_tool({"extra"}).exit_code, 2);
    MNE_COMPARE(run_tool({"--poll", "soon"}).exit_code, 2);
    MNE_COMPARE(run_tool({"--idle", "0"}).exit_code, 2);
    MNE_COMPARE(run_tool({"--tool-timeout", "never"}).exit_code, 2);
    MNE_COMPARE(run_tool({"--write-root", (std::filesystem::path(m_dir.path()) / "missing").string()}).exit_code, 2);
    const ToolRun tooFast = run_tool({"--poll", "1"});
    MNE_COMPARE(tooFast.exit_code, 2);
    MNE_VERIFY(tooFast.err.find("error (usage)") != std::string::npos);
    // Standard input closed at once: the gateway ends cleanly
    MNE_COMPARE(run_tool({"--no-cache"}).exit_code, 0);
}

//=============================================================================================================

void TestMneMcp::dispatchesInstalledCommands()
{
    const auto dispatch = [](const mne::StringList& args) {
        mne::ProcessOptions options;
        options.timeout = std::chrono::seconds(15);
        return mne::run_process(executable("mne"), args, options);
    };
    const auto list = dispatch({"list", "--json"});
    MNE_VERIFY(list.ok());
    const JSONArray commands = JSONDocument::from_json(list.std_out).object()["commands"].to_array();
    MNE_VERIFY(!commands.empty());
    bool gatewayListed = false;
    bool showFiffListed = false;
    for (const auto& entry : commands) {
        MNE_VERIFY(!entry["group"].to_string().empty());
        const auto tool = entry["tool"].to_string();
        gatewayListed |= tool == "mne_mcp" && entry["command"].to_string() == "mcp";
        showFiffListed |= tool == "mne_show_fiff" && entry["command"].to_string() == "show_fiff";
        MNE_VERIFY(tool != "mne_mcp_fake_tool");
    }
    MNE_VERIFY(gatewayListed);
    if (std::filesystem::exists(executable("mne_show_fiff"))) {
        MNE_VERIFY(showFiffListed);
        const auto shortName = dispatch({"show_fiff", "--describe-json"});
        const auto fullName = dispatch({"mne_show_fiff", "--describe-json"});
        MNE_VERIFY(shortName.ok() && fullName.ok());
        MNE_COMPARE(shortName.std_out, fullName.std_out);
        MNE_COMPARE(JSONDocument::from_json(shortName.std_out).object()["name"].to_string(), std::string("mne_show_fiff"));
    }
    for (const auto& name : {"../mne_mcp", "mne_mcp_fake_tool", "mne", "list_extra"}) {
        const auto rejected = dispatch({name, "--json"});
        MNE_COMPARE(rejected.exit_code, 2);
        MNE_VERIFY(rejected.std_out.empty());
        MNE_COMPARE(JSONDocument::from_json(rejected.std_err).object()["code"].to_string(), std::string("usage"));
    }

    // For people: the commands under the name of their group, the help without arguments, a hint for a stray word
    const auto text = dispatch({"list"});
    MNE_VERIFY(text.ok());
    MNE_VERIFY(text.std_out.contains(commands[0]["group"].to_std_string()) && text.std_out.contains("  mne mcp"));
    const auto help = dispatch({});
    MNE_VERIFY(help.ok() && help.std_out.contains("mne list"));
    const auto stray = dispatch({"list", "everything"});
    MNE_COMPARE(stray.exit_code, 2);
    MNE_VERIFY(stray.std_err.contains("without additional arguments"));

    // Exercise the real transport. The command must enter the gateway's stdio loop without a text preamble.
    Gateway gateway;
    MNE_VERIFY(gateway.start({"mcp", "--no-cache"}, false, "mne"));
    MNE_COMPARE(gateway.request("ping", JSONObject())["result"]["resultType"].to_string(), std::string("complete"));
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::readsLocalRecordings()
{
    namespace fs = std::filesystem;
    const fs::path fixtures = MNE_MCP_FIXTURES_DIR;
    mne::TemporaryDirectory readable;
    mne::TemporaryDirectory writable;
    mne::TemporaryDirectory empty;
    MNE_VERIFY(readable.is_valid() && writable.is_valid() && empty.is_valid());
    const auto raw = readable.file_path("auditory raw.fif");
    const auto granted = writable.file_path("granted");
    MNE_VERIFY(fs::create_directory(granted));
    const auto copy = granted / "copy_raw.fif";
    const auto source = fixtures / "test_fiff_raw_formats_python/data/raw_single_raw.fif";
    MNE_VERIFY(fs::copy_file(source, raw));
    const auto brain = fixtures / "test_io_raw_writer_python/data";
    for (const auto* name : {"mnecpp_int16.eeg", "mnecpp_int16.vhdr", "mnecpp_int16.vmrk", "mnecpp.edf"}) {
        MNE_VERIFY(fs::copy_file(brain / name, readable.file_path(name)));
    }
    std::ofstream(readable.file_path("dataset_description.json")) << R"({"Name":"Auditory","BIDSVersion":"1.8.0"})";

    // Put the tools in an empty directory to exercise only the gateway's data registry.
    Gateway session;
    MNE_VERIFY(session.start({"mcp", "--no-apps", "--tools-dir", utf8_from_path(empty.path()), "--read-root", utf8_from_path(readable.path()),
                              "--write-root", utf8_from_path(granted)},
                             true, "mne"));
    const auto call = [&](JSONObject params) {
        return session.call("mne_data", params);
    };
    const auto opened = call(JSONObject{{"action", "open"}, {"file", utf8_from_path(readable.path())}, {"recording", "auditory raw.fif"}});
    MNE_VERIFY2(!opened["isError"].to_bool(true), text_of(opened).c_str());
    const auto info = opened["structuredContent"]["result"].to_object();
    const auto handle = info["handle"].to_std_string();
    MNE_VERIFY(!handle.empty());
    MNE_COMPARE(info["first_sample"].to_integer(), std::int64_t{13900});
    MNE_COMPARE(info["last_sample"].to_integer(), std::int64_t{14019});
    MNE_COMPARE(info["sfreq_hz"].to_double(), 300.3074951171875);
    const auto details = call(JSONObject{{"action", "inspect"}, {"handle", handle}});
    MNE_COMPARE(details["structuredContent"]["result"]["channel_info"].to_array().size(), std::size_t{12});

    // MNE-Python 1.13.2, raw.get_data(picks=["MEG 0113"], start=10, stop=12), in T/m.
    const auto preview = call(JSONObject{{"action", "preview"}, {"handle", handle}, {"channels", JSONArray{"MEG 0113"}}, {"start", 10}, {"count", 2}});
    const auto window = preview["structuredContent"]["result"].to_object();
    MNE_COMPARE(window["first_sample"].to_integer(), std::int64_t{13910});
    MNE_COMPARE(window["last_sample"].to_integer(), std::int64_t{13911});
    MNE_VERIFY(std::abs(window["data"][0][0].to_double() + 3.0385543384261756e-15) < 1e-21);
    MNE_VERIFY(std::abs(window["data"][0][1].to_double() + 2.209851175460215e-15) < 1e-21);
    const auto aligned = call(JSONObject{{"action", "preview"}, {"handle", handle}, {"channels", JSONArray{"MEG 0113"}}, {"sample", 13911}, {"before", 1}, {"count", 2}})["structuredContent"]["result"].to_object();
    MNE_COMPARE(aligned["data"][0][0].to_double(), window["data"][0][0].to_double());
    MNE_COMPARE(aligned["data"][0][1].to_double(), window["data"][0][1].to_double());
    MNE_COMPARE(aligned["sample_offset"].to_integer(), std::int64_t{10});
    MNE_COMPARE(aligned["first_acquisition_s"].to_double(), 13910.0 / 300.3074951171875);
    MNE_COMPARE(aligned["times_s"].to_array().size(), std::size_t{2});
    MNE_COMPARE(aligned["times_s"][0].to_double(), 10.0 / 300.3074951171875);
    MNE_COMPARE(aligned["times_s"][1].to_double(), 11.0 / 300.3074951171875);
    for (auto invalid : {JSONObject{{"sample", 13910}, {"start", 10}}, JSONObject{{"before", 1}}, JSONObject{{"sample", 13900}, {"before", 1}}, JSONObject{{"sample", 13910}, {"before", 2}, {"count", 2}}, JSONObject{{"sample", 14020}}}) {
        invalid.insert("action", "preview");
        invalid.insert("handle", handle);
        MNE_COMPARE(error_code(call(invalid)), std::string("invalid_params"));
    }
    MNE_COMPARE(error_code(call(JSONObject{{"action", "preview"}, {"handle", handle}, {"start", 120}})), std::string("invalid_params"));

    // MNE-Python mne.find_stim_steps returns [13988, 0, 2] and [13993, 2, 0].
    // Read one transition at a time, then place the cursor on the second one.
    JSONObject steps{{"action", "events"}, {"handle", handle}, {"channel", "STI 014"}, {"transition", "step"}, {"limit", 1}};
    const auto firstPage = call(steps)["structuredContent"]["result"].to_object();
    MNE_COMPARE(firstPage["events"].to_array().size(), std::size_t{1});
    MNE_COMPARE(firstPage["events"][0]["sample"].to_int(), 13988);
    MNE_COMPARE(firstPage["events"][0]["sample_offset"].to_int(), 88);
    MNE_COMPARE(firstPage["events"][0]["onset_s"].to_double(), 88.0 / 300.3074951171875);
    MNE_COMPARE(firstPage["events"][0]["previous"].to_int(-1), 0);
    MNE_COMPARE(firstPage["events"][0]["code"].to_int(), 2);
    MNE_COMPARE(firstPage["next_start"].to_int(), 89);
    MNE_VERIFY(firstPage["has_more"].to_bool());
    steps.insert("start", firstPage["next_start"]);
    const auto secondPage = call(steps)["structuredContent"]["result"].to_object();
    MNE_COMPARE(secondPage["events"][0]["sample"].to_int(), 13993);
    MNE_COMPARE(secondPage["events"][0]["previous"].to_int(), 2);
    MNE_COMPARE(secondPage["events"][0]["code"].to_int(-1), 0);
    steps.insert("start", secondPage["next_start"]);
    const auto endPage = call(steps)["structuredContent"]["result"].to_object();
    MNE_VERIFY(endPage["events"].to_array().empty());
    MNE_VERIFY(!endPage["has_more"].to_bool(true));
    steps.insert("start", 93);
    MNE_COMPARE(call(steps)["structuredContent"]["result"]["events"][0]["sample"].to_int(), 13993);
    steps.insert("transition", "onset");
    MNE_VERIFY(call(steps)["structuredContent"]["result"]["events"].to_array().empty());
    steps.insert("start", 88);
    steps.insert("mask", 1);
    MNE_VERIFY(call(steps)["structuredContent"]["result"]["events"].to_array().empty());
    for (const auto* name : {"MEG 0113", "missing"}) {
        steps.insert("channel", name);
        MNE_COMPARE(error_code(call(steps)), std::string("invalid_params"));
    }
    MNE_COMPARE(error_code(call(JSONObject{{"action", "open"}, {"file", utf8_from_path(source)}})), std::string("forbidden"));
    MNE_COMPARE(error_code(call(JSONObject{{"action", "save"}, {"handle", handle}, {"output", utf8_from_path(readable.file_path("refused.fif"))}})),
                std::string("forbidden"));
    const JSONObject save{{"action", "save"}, {"handle", handle}, {"output", utf8_from_path(copy)}};
    JSONObject meta = modern_meta();
    meta.insert("progressToken", "copy");
    meta.insert("io.modelcontextprotocol/clientCapabilities", JSONObject{{"extensions", JSONObject{{"io.modelcontextprotocol/tasks", JSONObject()}}}});
    const auto task = session.request("tools/call", JSONObject{{"name", "mne_data"}, {"arguments", save}, {"_meta", meta}})["result"]["taskId"].to_std_string();
    MNE_VERIFY(!task.empty());
    JSONObject state;
    MNE_VERIFY(eventually([&] {
        state = session.request("tasks/get", JSONObject{{"taskId", task}})["result"].to_object();
        return state["status"].to_string() != "working";
    },
                          10s));
    MNE_COMPARE(state["status"].to_std_string(), std::string("completed"));
    MNE_VERIFY(!state["result"]["isError"].to_bool(true));
    for (const double bytes : {0.0, static_cast<double>(fs::file_size(raw))}) {
        const auto progress = session.notification("notifications/progress", 5s)["params"].to_object();
        MNE_COMPARE(progress["progressToken"].to_std_string(), std::string("copy"));
        MNE_COMPARE(progress["progress"].to_double(), bytes);
        MNE_COMPARE(progress["total"].to_double(), static_cast<double>(fs::file_size(raw)));
    }
    MNE_COMPARE(fs::file_size(copy), fs::file_size(raw));
    {
        std::ifstream original(raw, std::ios::binary);
        std::ifstream saved(copy, std::ios::binary);
        using Byte = std::istreambuf_iterator<char>;
        MNE_VERIFY(original && saved && std::equal(Byte(original), Byte(), Byte(saved), Byte()));
    }
    MNE_COMPARE(error_code(call(save)), std::string("forbidden"));
    MNE_VERIFY(!call(JSONObject{{"action", "close"}, {"handle", handle}})["isError"].to_bool(true));
    MNE_COMPARE(error_code(call(JSONObject{{"action", "inspect"}, {"handle", handle}})), std::string("not_found"));

    // MNE-BIDS 0.21, MNE-Python 1.13.2: sample positions are relative to the 13900 first sample.
    const auto recordingFile = readable.file_path("sub-01_task-test_meg.fif");
    const auto metadata = readable.file_path("sub-01_task-test_meg.json");
    const auto events = readable.file_path("sub-01_task-test_events.tsv");
    const auto channels = readable.file_path("sub-01_task-test_channels.tsv");
    MNE_VERIFY(fs::copy_file(source, recordingFile));
    std::ofstream(metadata) << R"({"SamplingFrequency":300.3074951171875,"PowerLineFrequency":60})";
    std::ofstream(channels) << "name\ttype\tunits\tstatus\n"
                               "MEG 0113\tMEGGRADPLANAR\tT/m\tbad\nMEG 0112\tMEGGRADPLANAR\tT/m\tgood\nMEG 0111\tMEGMAG\tT\tgood\n"
                               "MEG 0122\tMEGGRADPLANAR\tT/m\tgood\nMEG 0123\tMEGGRADPLANAR\tT/m\tgood\nMEG 0121\tMEGMAG\tT\tgood\n"
                               "EEG 001\tEEG\tV\tgood\nEEG 002\tEEG\tV\tgood\nEEG 003\tEEG\tV\tgood\n"
                               "STI 014\tTRIG\tV\tgood\nEOG 061\tEOG\tV\tgood\nEEG 004\tEEG\tV\tgood\n";
    std::ofstream(events) << "onset\tduration\ttrial_type\tvalue\tsample\n"
                             "0.03329920219306465\t0\ttest1\t1\t10\n"
                             "0.0466188830702905\t0\ttest2\t2\tn/a\n"
                             "0.372951064562324\t0\ttest1\t1\t112\n";
    const JSONObject openBids{{"action", "open"}, {"file", utf8_from_path(readable.path())}, {"recording", "sub-01_task-test_meg.fif"}};
    const auto bids = call(openBids);
    MNE_VERIFY2(!bids["isError"].to_bool(true), text_of(bids).c_str());
    const auto bidsHandle = bids["structuredContent"]["result"]["handle"];
    const JSONObject inspectBids{{"action", "inspect"}, {"handle", bidsHandle}};
    const auto merged = call(inspectBids)["structuredContent"]["result"].to_object();
    MNE_COMPARE(merged["bads"].to_array(), JSONArray{"MEG 0113"});
    MNE_COMPARE(merged["bids"]["power_line_frequency_hz"].to_int(), 60);
    MNE_COMPARE(merged["bids"]["events"][0]["sample"].to_int(), 13910);
    MNE_COMPARE(merged["channel_info"][9]["bids_units"].to_std_string(), std::string("V"));
    const JSONObject triggerSearch{{"action", "events"}, {"handle", bidsHandle}, {"channel", "STI 014"}};
    const auto detected = call(triggerSearch)["structuredContent"]["result"].to_object();
    MNE_COMPARE(detected["events"].to_array().size(), std::size_t{1});
    MNE_COMPARE(detected["events"][0]["sample"].to_int(), 13988);
    const auto triggerWindow = call(JSONObject{{"action", "preview"}, {"handle", bidsHandle}, {"sample", detected["events"][0]["sample"]}, {"before", 1}, {"count", 2}, {"channels", JSONArray{"STI 014"}}})["structuredContent"]["result"].to_object();
    MNE_COMPARE(triggerWindow["data"][0][0].to_int(-1), 0);
    MNE_COMPARE(triggerWindow["data"][0][1].to_int(-1), 2);
    MNE_COMPARE(merged["bids"]["events"][1]["sample"].to_int(), 13914);
    MNE_COMPARE(merged["bids"]["events"][2]["sample"].to_int(), 14012);
    MNE_COMPARE(merged["bids"]["events"][1]["sample_offset"].to_int(), 14);
    MNE_COMPARE(merged["bids"]["events"][1]["trial_type"].to_std_string(), std::string("test2"));
    MNE_COMPARE(merged["bids"]["events"][1]["onset_s"].to_double(), 0.0466188830702905);
    MNE_COMPARE(error_code(call(JSONObject{{"action", "save"}, {"handle", bidsHandle}, {"output", utf8_from_path(granted / "standalone.fif")}})), std::string("unsupported"));
    std::ofstream(events, std::ios::app) << "0.01\t0\ttest2\t2\t75\n";
    MNE_COMPARE(error_code(call(inspectBids)), std::string("forbidden"));
    MNE_COMPARE(error_code(call(inspectBids)), std::string("not_found"));
    MNE_COMPARE(error_code(call(openBids)), std::string("invalid_params"));
    MNE_VERIFY(fs::remove(events));
    std::ofstream(metadata) << R"({"SamplingFrequency":1000})";
    MNE_COMPARE(error_code(call(openBids)), std::string("invalid_params"));
    MNE_VERIFY(fs::remove(metadata));
    {
        std::ifstream input(channels, std::ios::binary);
        std::string invalidUnits((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        input.close();
        const auto trigger = invalidUnits.find("TRIG\tV");
        MNE_VERIFY(trigger != std::string::npos);
        invalidUnits.replace(trigger, 6, "TRIG\tT");
        std::ofstream(channels, std::ios::binary) << invalidUnits;
        const auto openedUnits = call(openBids)["structuredContent"]["result"].to_object();
        MNE_COMPARE(error_code(call(JSONObject{{"action", "events"}, {"channel", "STI 014"}, {"handle", openedUnits["handle"]}})), std::string("invalid_params"));
    }
    std::ofstream(channels) << "name\ttype\tunits\tstatus\nMEG 0112\tMEGGRADPLANAR\tT/m\tbad\n";
    MNE_COMPARE(error_code(call(openBids)), std::string("invalid_params"));

    // Metadata can be shared across subjects or tasks. Use the nearest whole table and merge JSON keys.
    const auto subject = readable.file_path("sub-02");
    const auto folder = subject / "meg";
    MNE_VERIFY(fs::create_directories(folder));
    MNE_VERIFY(fs::copy_file(source, folder / "sub-02_task-rest_meg.fif"));
    std::ofstream(readable.file_path("task-rest_meg.json")) << R"({"SamplingFrequency":1000,"PowerLineFrequency":50})";
    std::ofstream(subject / "sub-02_meg.json") << R"({"PowerLineFrequency":60})";
    std::ofstream(folder / "sub-02_task-rest_meg.json") << R"({"SamplingFrequency":300.3074951171875})";
    std::ofstream(readable.file_path("task-rest_events.tsv")) << "onset\tduration\n0\t0\n";
    std::ofstream(subject / "sub-02_task-rest_events.tsv") << "onset\tduration\n0.03329920219306465\t0\n";
    const JSONObject inherited{{"action", "open"}, {"file", utf8_from_path(readable.path())}, {"recording", "sub-02/meg/sub-02_task-rest_meg.fif"}};
    const auto nested = call(inherited);
    MNE_VERIFY2(!nested["isError"].to_bool(true), text_of(nested).c_str());
    const JSONObject inspectNested{{"action", "inspect"}, {"handle", nested["structuredContent"]["result"]["handle"]}};
    const auto inheritedInfo = call(inspectNested)["structuredContent"]["result"]["bids"].to_object();
    MNE_COMPARE(inheritedInfo["power_line_frequency_hz"].to_int(), 60);
    MNE_COMPARE(inheritedInfo["events"][0]["sample"].to_int(), 13910);
    MNE_COMPARE(inheritedInfo["sidecars"].to_array().size(), std::size_t{4});
    std::ofstream(subject / "sub-02_meg.json") << R"({"PowerLineFrequency":"n/a"})";
    MNE_COMPARE(error_code(call(inspectNested)), std::string("forbidden"));
    std::ofstream(folder / "sub-02_meg.json") << "{}";
    MNE_COMPARE(error_code(call(inherited)), std::string("invalid_params"));

    // MNE-BIDS 0.21, MNE-Python 1.13.2: positions from the table
    // are in mm and in a different order than the EDF channels.
    const auto eeg = readable.file_path("sub-97") / "eeg";
    MNE_VERIFY(fs::create_directories(eeg));
    MNE_VERIFY(fs::copy_file(brain / "mnecpp.edf", eeg / "sub-97_task-rest_eeg.edf"));
    const auto cap = eeg / "sub-97_electrodes.tsv";
    const auto units = eeg / "sub-97_coordsystem.json";
    std::ofstream(eeg.parent_path() / "sub-97_coordsystem.json") << R"({"EEGCoordinateSystem":"CapTrak","EEGCoordinateUnits":"cm"})";
    std::ofstream(units) << R"({"EEGCoordinateUnits":"mm"})";
    std::ofstream(cap) << "name\tx\ty\tz\nCz\t0\t0\t100\nFp1\t-25\t80\t45\nOz\t0\t-95\t20\nFp2\t25\t80\t45\n";
    const JSONObject openCap{{"action", "open"}, {"file", utf8_from_path(readable.path())}, {"recording", "sub-97/eeg/sub-97_task-rest_eeg.edf"}};
    const auto scalp = call(openCap);
    MNE_VERIFY2(!scalp["isError"].to_bool(true), text_of(scalp).c_str());
    const JSONObject queryCap{{"action", "inspect"}, {"handle", scalp["structuredContent"]["result"]["handle"]}};
    const auto positions = call(queryCap)["structuredContent"]["result"].to_object();
    MNE_COMPARE(positions["bids"]["coordinate_units"].to_std_string(), std::string("mm"));
    MNE_COMPARE(positions["bids"]["coordinate_system"].to_std_string(), std::string("CapTrak"));
    // The dataset-wide task-rest_events.tsv applies to this recording too.
    MNE_COMPARE(positions["bids"]["sidecars"].to_array().size(), std::size_t{4});
    MNE_COMPARE(positions["bids"]["events"][0]["sample"].to_int(-1), 0);
    MNE_COMPARE(positions["channel_info"][0]["name"].to_std_string(), std::string("Fp1"));
    MNE_COMPARE(positions["channel_info"][0]["fiff_coord_frame"].to_int(), 4);
    MNE_VERIFY(std::abs(positions["channel_info"][0]["position_m"][0].to_double() + 0.025) < 1e-9);
    MNE_VERIFY(std::abs(positions["channel_info"][2]["position_m"][2].to_double() - 0.1) < 2e-9);
    MNE_COMPARE(positions["digitization"][0]["ident"].to_int(), 3);
    std::ofstream(units) << R"({"EEGCoordinateUnits":"pixels"})";
    MNE_COMPARE(error_code(call(queryCap)), std::string("forbidden"));
    MNE_COMPARE(error_code(call(openCap)), std::string("invalid_params"));
    std::ofstream(units) << R"({"EEGCoordinateUnits":"mm"})";
    const auto restoredCap = call(openCap);
    MNE_VERIFY(!restoredCap["isError"].to_bool(true));
    std::ofstream(cap, std::ios::app) << "Fp1\t10\t20\t30\n";
    MNE_COMPARE(error_code(call(JSONObject{{"action", "inspect"}, {"handle", restoredCap["structuredContent"]["result"]["handle"]}})), std::string("forbidden"));
    MNE_COMPARE(error_code(call(openCap)), std::string("invalid_params"));

    const auto bv = call(JSONObject{{"action", "open"}, {"file", "mnecpp_int16.vhdr"}});
    const auto bvMetadata = call(JSONObject{{"action", "inspect"}, {"handle", bv["structuredContent"]["result"]["handle"]}})["structuredContent"]["result"].to_object();
    MNE_COMPARE(bvMetadata["markers"].to_array().size(), std::size_t{4});
    MNE_COMPARE(bvMetadata["annotations"].to_array().size(), std::size_t{3});
    MNE_COMPARE(bvMetadata["annotations"][1]["description"].to_std_string(), std::string("Comment/target"));
    MNE_COMPARE(bvMetadata["annotations"][1]["onset_acquisition_s"].to_double(), 1.25);
    MNE_COMPARE(bvMetadata["annotations"][1]["duration_s"].to_double(), 0.25);
    MNE_COMPARE(bvMetadata["annotations"][1]["sample"].to_integer(), std::int64_t{1250});
    MNE_COMPARE(bvMetadata["annotations"][1]["sample_offset"].to_integer(), std::int64_t{1250});
    MNE_COMPARE(bvMetadata["annotations"][1]["onset_s"].to_double(), 1.25);
    MNE_VERIFY(bvMetadata["annotations"][1]["channels"].is_array());
    MNE_VERIFY(bvMetadata["annotations"][1]["extras"].is_object());
    const auto bvPreview = call(JSONObject{{"action", "preview"}, {"handle", bv["structuredContent"]["result"]["handle"]}, {"channels", JSONArray{"Fp1"}}, {"start", 10}, {"count", 1}});
    MNE_VERIFY(std::abs(bvPreview["structuredContent"]["result"]["data"][0][0].to_double() - 6.52e-5) < 1e-11);
    // A BrainVision save confirms the exact sibling names and publishes the header last.
    const auto companions = bvMetadata["companion_files"].to_array();
    MNE_VERIFY(companions.to_string_list() == std::vector<std::string>({"mnecpp_int16.eeg", "mnecpp_int16.vmrk"}));
    const auto headerCopy = granted / "new header.vhdr";
    JSONObject saveBrain{{"action", "save"}, {"handle", bv["structuredContent"]["result"]["handle"]}, {"output", utf8_from_path(headerCopy)}};
    MNE_COMPARE(error_code(call(saveBrain)), std::string("invalid_params"));
    saveBrain.insert("companions", JSONArray{"mnecpp_int16.eeg", "../outside.vmrk"});
    MNE_COMPARE(error_code(call(saveBrain)), std::string("invalid_params"));
    saveBrain.insert("companions", companions);
    const auto markerCopy = granted / "mnecpp_int16.vmrk";
    const auto dataCopy = granted / "mnecpp_int16.eeg";
    std::ofstream(markerCopy) << "existing";
    MNE_COMPARE(error_code(call(saveBrain)), std::string("forbidden"));
    MNE_VERIFY(!fs::exists(headerCopy) && !fs::exists(dataCopy) && fs::file_size(markerCopy) == 8);
    MNE_VERIFY(fs::remove(markerCopy));
    const auto savedBrain = call(saveBrain);
    MNE_VERIFY2(!savedBrain["isError"].to_bool(true), text_of(savedBrain).c_str());
    const auto savedFiles = savedBrain["structuredContent"]["result"]["files"].to_array();
    // The gateway reports the real paths: the temporary folder may be named through a link (/tmp on macOS) or a short name (Windows).
    const auto realPath = [](const fs::path& path) {
        return utf8_from_path(fs::canonical(path));
    };
    MNE_COMPARE(savedFiles.to_string_list(), std::vector<std::string>({realPath(dataCopy), realPath(markerCopy), realPath(headerCopy)}));
    std::int64_t savedBytes = 0;
    for (const auto& part : {dataCopy, markerCopy, headerCopy}) {
        const auto sourceName = part == headerCopy ? fs::path("mnecpp_int16.vhdr") : part.filename();
        std::ifstream original(brain / sourceName, std::ios::binary);
        std::ifstream saved(part, std::ios::binary);
        using Byte = std::istreambuf_iterator<char>;
        MNE_VERIFY(original && saved && std::equal(Byte(original), Byte(), Byte(saved), Byte()));
        savedBytes += static_cast<std::int64_t>(fs::file_size(part));
    }
    MNE_COMPARE(savedBrain["structuredContent"]["result"]["bytes"].to_integer(), savedBytes);
    const JSONObject openCopy{{"action", "open"}, {"file", utf8_from_path(headerCopy)}};
    const auto reopened = call(openCopy);
    MNE_VERIFY2(!reopened["isError"].to_bool(true), text_of(reopened).c_str());
    const auto copyHandle = reopened["structuredContent"]["result"]["handle"];
    const auto again = call(JSONObject{{"action", "inspect"}, {"handle", copyHandle}})["structuredContent"]["result"].to_object();
    MNE_VERIFY(again["markers"] == bvMetadata["markers"] && again["annotations"] == bvMetadata["annotations"]);
    const auto copiedPreview = call(JSONObject{{"action", "preview"}, {"handle", copyHandle}, {"channels", JSONArray{"Fp1"}}, {"start", 10}, {"count", 1}});
    MNE_VERIFY(copiedPreview["structuredContent"]["result"]["data"] == bvPreview["structuredContent"]["result"]["data"]);
    MNE_VERIFY(!call(JSONObject{{"action", "close"}, {"handle", copyHandle}})["isError"].to_bool(true));
    MNE_VERIFY(bvMetadata["marker_data_file"].is_string() && bvMetadata["marker_data_file"].to_std_string().empty());
    // Renamed files keep the old name in the marker file: they open, and inspect tells the client
    std::ofstream(markerCopy) << "[Common Infos]\nDataFile=other.eeg\n[Marker Infos]\nMk1=Comment,renamed,1,1,0\n";
    const auto renamed = call(openCopy);
    MNE_VERIFY2(!renamed["isError"].to_bool(true), text_of(renamed).c_str());
    const auto renamedHandle = renamed["structuredContent"]["result"]["handle"];
    const auto renamedDetails = call(JSONObject{{"action", "inspect"}, {"handle", renamedHandle}})["structuredContent"]["result"].to_object();
    MNE_COMPARE(renamedDetails["marker_data_file"].to_std_string(), std::string("other.eeg"));
    MNE_COMPARE(renamedDetails["markers"][0]["sample"].to_int(-1), 0);
    MNE_VERIFY(!call(JSONObject{{"action", "close"}, {"handle", renamedHandle}})["isError"].to_bool(true));
    std::ofstream(markerCopy) << "[Marker Infos]\nMk1=Comment,no position,x,1,0\n";
    MNE_COMPARE(error_code(call(openCopy)), std::string("invalid_params"));

    // Even an authorized source pointer cannot survive into an independent copy.
    std::ifstream sourceHeader(brain / "mnecpp_int16.vhdr");
    std::string fields{std::istreambuf_iterator<char>(sourceHeader), std::istreambuf_iterator<char>()};
    const auto reference = fields.find("DataFile=");
    MNE_VERIFY(reference != std::string::npos);
    std::ofstream(readable.file_path("duplicate.vhdr")) << fields.substr(0, reference) << "DataFile=other.eeg\n"
                                                        << fields.substr(reference);
    MNE_COMPARE(error_code(call(JSONObject{{"action", "open"}, {"file", "duplicate.vhdr"}})), std::string("invalid_params"));
    fields.replace(reference, fields.find('\n', reference) - reference, "DataFile=" + utf8_from_path(readable.file_path("mnecpp_int16.eeg")));
    std::ofstream(readable.file_path("absolute.vhdr")) << fields;
    const auto absolute = call(JSONObject{{"action", "open"}, {"file", "absolute.vhdr"}});
    MNE_VERIFY2(!absolute["isError"].to_bool(true), text_of(absolute).c_str());
    MNE_VERIFY(fs::create_directory(granted / "absolute"));
    saveBrain.insert("handle", absolute["structuredContent"]["result"]["handle"]);
    saveBrain.insert("output", utf8_from_path(granted / "absolute" / "copy.vhdr"));
    MNE_COMPARE(error_code(call(saveBrain)), std::string("invalid_params"));
    MNE_VERIFY(fs::is_empty(granted / "absolute"));
    std::ofstream(readable.file_path("mnecpp_int16.vmrk"), std::ios::app) << "\n";
    MNE_COMPARE(error_code(call(JSONObject{{"action", "inspect"}, {"handle", bv["structuredContent"]["result"]["handle"]}})), std::string("forbidden"));
    const auto edf = call(JSONObject{{"action", "open"}, {"file", "mnecpp.edf"}});
    MNE_VERIFY2(!edf["isError"].to_bool(true), text_of(edf).c_str());
    // EDF has no channel type field. MNE-Python needs this conventional label explicitly too.
    const auto edfEvents = call(JSONObject{{"action", "events"}, {"handle", edf["structuredContent"]["result"]["handle"]}, {"channel", "STI 014"}, {"transition", "increasing"}})["structuredContent"]["result"].to_object();
    MNE_COMPARE(edfEvents["events"].to_array().size(), std::size_t{4});
    MNE_COMPARE(edfEvents["events"][0]["sample"].to_int(), 250);
    MNE_COMPARE(edfEvents["events"][3]["sample"].to_int(), 3250);
    MNE_COMPARE(edfEvents["events"][3]["code"].to_int(), 2);
    for (const auto* key : {"MarkerFile=", "DataFile="}) {
        std::ifstream input(readable.file_path("mnecpp_int16.vhdr"));
        std::string header{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
        const auto start = header.find(key);
        MNE_VERIFY(start != std::string::npos);
        header.replace(start, header.find('\n', start) - start, std::string(key) + "../outside");
        std::ofstream(readable.file_path("unsafe.vhdr")) << header;
        MNE_COMPARE(error_code(call(JSONObject{{"action", "open"}, {"file", "unsafe.vhdr"}})), std::string("forbidden"));
    }
    if (fs::exists(executable("mne_brain_vision2fiff"))) {
        Gateway convert;
        MNE_VERIFY(convert.start({"--no-apps", "--no-tools", "--tool", utf8_from_path(executable("mne_brain_vision2fiff")),
                                  "--read-root", utf8_from_path(readable.path()), "--write-root", utf8_from_path(granted)},
                                 true));
        const auto recording = [&](const char* name) {
            return convert.call("mne_tool_brain_vision2fiff", JSONObject{{"vhdr", utf8_from_path(readable.file_path(name))}, {"out", "converted_raw.fif"}});
        };
        MNE_COMPARE(error_code(recording("unsafe.vhdr")), std::string("forbidden"));
        MNE_VERIFY(!fs::exists(granted / "converted_raw.fif"));
        const auto converted = recording("mnecpp_int16.vhdr");
        MNE_VERIFY2(!converted["isError"].to_bool(true), text_of(converted).c_str());
        MNE_COMPARE(converted["structuredContent"]["result"]["annotations"].to_int(), 3);
        MNE_COMPARE(convert.finish(), 0);
    }
    // Loss of a folder invalidates old handles even when the path returns.
    const auto held = writable.file_path("held");
    const auto edfHandle = edf["structuredContent"]["result"]["handle"];
    const JSONObject inspectEdf{{"action", "inspect"}, {"handle", edfHandle}};
    fs::rename(granted, held);
    MNE_COMPARE(error_code(call(inspectEdf)), std::string("forbidden"));
    fs::rename(held, granted);
    MNE_COMPARE(error_code(call(inspectEdf)), std::string("not_found"));
    const auto fresh = call(JSONObject{{"action", "open"}, {"file", "mnecpp.edf"}});
    MNE_VERIFY(!fresh["isError"].to_bool(true));
    MNE_VERIFY(fresh["structuredContent"]["result"]["handle"] != edfHandle);
    MNE_COMPARE(session.finish(), 0);

    // A folder granted by a name that is a link, as /tmp on macOS, is open by that name and by its own; a link
    // inside it is not, and neither is a path that leaves it
    const auto named = writable.file_path("named");
    std::error_code linkError;
    fs::create_directory_symlink(readable.path(), named, linkError);
    if (!linkError) {
        fs::create_symlink(source, readable.file_path("linked_raw.fif"), linkError);
        MNE_VERIFY(!linkError);
        Gateway linked;
        MNE_VERIFY(linked.start({"mcp", "--no-apps", "--tools-dir", utf8_from_path(empty.path()), "--read-root", utf8_from_path(named)}, true, "mne"));
        const auto through = [&](const fs::path& file) {
            return linked.call("mne_data", JSONObject{{"action", "open"}, {"file", utf8_from_path(file)}});
        };
        for (const auto& file : {named / "auditory raw.fif", fs::canonical(readable.path()) / "auditory raw.fif"}) {
            const auto answer = through(file);
            MNE_VERIFY2(!answer["isError"].to_bool(true), text_of(answer).c_str());
        }
        MNE_COMPARE(error_code(through(named / "linked_raw.fif")), std::string("forbidden"));
        // The same holds for the files a BrainVision header names by absolute path
        for (const auto& [data, permitted] : {std::pair{named / "mnecpp_int16.eeg", true}, std::pair{named / ".." / "granted" / "mnecpp_int16.eeg", false}}) {
            const auto start = fields.find("DataFile=");
            fields.replace(start, fields.find('\n', start) - start, "DataFile=" + utf8_from_path(data));
            std::ofstream(readable.file_path("named.vhdr")) << fields;
            const auto answer = through(named / "named.vhdr");
            MNE_VERIFY2(answer["isError"].to_bool(true) != permitted, text_of(answer).c_str());
        }
        MNE_COMPARE(error_code(through(named / ".." / "granted" / "copy_raw.fif")), std::string("forbidden"));
        MNE_COMPARE(linked.finish(), 0);
    }

    Gateway readOnly;
    MNE_VERIFY(readOnly.start({"mcp", "--no-apps", "--tools-dir", utf8_from_path(empty.path()), "--read-root", utf8_from_path(readable.path())}, true, "mne"));
    MNE_COMPARE(error_code(readOnly.call("mne_data", save)), std::string("forbidden"));
    MNE_COMPARE(readOnly.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::pollsScanEvents()
{
    std::atomic<int> oldest{1};
    std::atomic<int> last{1};
    FakeApplication application("mne_scan");
    MNE_VERIFY(application.ok());
    auto log = application.registry().find("observe.events");
    MNE_VERIFY(log);
    log->handler = [&](const JSONObject& params) -> CommandOutcome {
        JSONArray events;
        const int end = last.load();
        const int limit = params["limit"].to_int();
        for (int i = std::max(oldest.load(), params["after"].to_int() + 1); i <= end && events.size() < static_cast<std::size_t>(limit); ++i) {
            events.append(JSONObject{{"sequence", i}, {"kind", "marker"}, {"severity", "info"}, {"sample", 12300 + i}, {"time", "2026-01-02T03:04:06.010Z"}, {"text", "private"}, {"data", JSONObject{{"file", "private.fif"}}}});
        }
        return JSONValue(JSONObject{{"last", end}, {"events", events}});
    };
    MNE_VERIFY(application.registry().add(*log, true));
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-cache"}));
    constexpr auto extension = "io.modelcontextprotocol/events";
    MNE_VERIFY(gateway.request("server/discover")["result"]["capabilities"]["extensions"][extension].is_object());
    const auto type = gateway.request("events/list")["result"]["events"][0].to_object();
    MNE_COMPARE(type["name"].to_string(), std::string_view("scan.event"));
    MNE_COMPARE(type["delivery"][0].to_string(), std::string_view("poll"));
    MNE_COMPARE(gateway.request("events/list", JSONObject{{"cursor", "next"}})["error"]["code"].to_int(), -32602);
    MNE_COMPARE(gateway.request("events/stream")["error"]["code"].to_int(), -32026);
    MNE_COMPARE(gateway.request("events/poll")["error"]["code"].to_int(), -32602);
    MNE_COMPARE(gateway.request("events/poll", JSONObject{{"name", "unknown"}})["error"]["code"].to_int(), -32023);
    JSONObject options{{"name", "scan.event"}, {"arguments", JSONObject{{"instance", application.id()}}}};
    const auto poll = [&]() {
        return gateway.request("events/poll", options);
    };
    const auto initial = poll()["result"].to_object();
    MNE_VERIFY(initial["events"].to_array().empty() && !initial["truncated"].to_bool(true));
    MNE_VERIFY(initial["cursor"].is_string());
    options.insert("cursor", nullptr);
    MNE_COMPARE(poll()["result"]["cursor"].to_std_string(), initial["cursor"].to_std_string());
    options.insert("cursor", initial["cursor"]);
    options.insert("maxEvents", 2);
    last.store(5);
    const auto first = poll()["result"].to_object();
    MNE_COMPARE(first["events"].to_array().size(), std::size_t{2});
    MNE_VERIFY(first["hasMore"].to_bool() && !first["truncated"].to_bool(true));
    const auto event = first["events"][0].to_object();
    MNE_COMPARE(event["data"]["sequence"].to_int(), 2);
    MNE_COMPARE(event["data"]["sample"].to_int(), 12302);
    MNE_COMPARE(event["timestamp"].to_std_string(), std::string("2026-01-02T03:04:06.010Z"));
    MNE_VERIFY(!event["data"].to_object().contains("text") && !event["data"].to_object().contains("data"));
    MNE_COMPARE(poll()["result"]["events"][0]["eventId"].to_std_string(), event["eventId"].to_std_string());
    options.insert("cursor", first["cursor"]);
    const auto second = poll()["result"].to_object();
    MNE_COMPARE(second["events"][1]["data"]["sequence"].to_int(), 5);
    MNE_VERIFY(!second["hasMore"].to_bool(true));
    options.insert("cursor", second["cursor"]);
    oldest.store(8);
    last.store(9);
    const auto gap = poll()["result"].to_object();
    MNE_VERIFY(gap["truncated"].to_bool());
    MNE_COMPARE(gap["events"][0]["data"]["sequence"].to_int(), 8);
    options.insert("cursor", gap["cursor"]);
    options.insert("maxAgeMs", 0);
    last.store(10);
    const auto expired = poll()["result"].to_object();
    MNE_VERIFY(expired["truncated"].to_bool() && expired["events"].to_array().empty());
    MNE_VERIFY(expired["cursor"].to_string() != gap["cursor"].to_string());
    options.insert("cursor", "different/session");
    MNE_VERIFY(poll()["result"]["truncated"].to_bool());
    options.insert("maxEvents", 0);
    MNE_COMPARE(poll()["error"]["code"].to_int(), -32602);
    options.remove("maxEvents");
    log->handler = [](const JSONObject&) -> CommandOutcome {
        return std::unexpected(CommandError{"forbidden", "Observation refused", {}});
    };
    MNE_VERIFY(application.registry().add(*log, true));
    MNE_COMPARE(poll()["error"]["code"].to_int(), -32024);

    // A log that contradicts itself is an error. Events are never made up or passed on unchecked.
    options.insert("cursor", initial["cursor"]);
    options.remove("maxAgeMs");
    const JSONObject valid{{"sequence", 2}, {"kind", "marker"}, {"severity", "info"}, {"sample", 12302}, {"time", "2026-01-02T03:04:06.010Z"}};
    const auto answers = [&](const JSONObject& reply) {
        log->handler = [reply](const JSONObject&) -> CommandOutcome {
            return JSONValue(reply);
        };
        return application.registry().add(*log, true) ? poll() : JSONObject{};
    };
    MNE_COMPARE(answers(JSONObject{{"last", 2}, {"events", JSONArray{valid}}})["result"]["events"].to_array().size(), std::size_t{1});
    MNE_COMPARE(answers(JSONObject{{"events", JSONArray{}}})["error"]["code"].to_int(), -32000);
    MNE_COMPARE(answers(JSONObject{{"last", 2}})["error"]["code"].to_int(), -32000);
    for (const auto& [key, wrong] : {std::pair<const char*, JSONValue>{"sequence", 3}, {"sequence", 1}, {"time", "yesterday"}, {"sample", "first"}, {"kind", 7}}) {
        auto broken = valid;
        broken.insert(key, wrong);
        MNE_VERIFY2(answers(JSONObject{{"last", 2}, {"events", JSONArray{broken}}})["error"]["message"].to_string().contains("invalid event"), key);
    }
    log->handler = [](const JSONObject&) -> CommandOutcome {
        return std::unexpected(CommandError{"io", "The log cannot be read", {}});
    };
    MNE_VERIFY(application.registry().add(*log, true));
    MNE_COMPARE(poll()["error"]["code"].to_int(), -32000);
    // A cursor ahead of the log belongs to another run of the session
    options.insert("cursor", initial["cursor"].to_std_string().substr(0, initial["cursor"].to_std_string().rfind('/') + 1) + "99");
    const auto ahead = answers(JSONObject{{"last", 2}, {"events", JSONArray{}}})["result"].to_object();
    MNE_VERIFY(ahead["truncated"].to_bool() && ahead["events"].to_array().empty());
    options.insert("arguments", JSONObject{{"instance", "mne_scan-0"}});
    MNE_COMPARE(poll()["error"]["code"].to_int(), -32023);
    const auto legacy = gateway.request("initialize", JSONObject{{"protocolVersion", "2025-11-25"}}, false);
    MNE_VERIFY(!legacy["result"]["capabilities"]["extensions"].to_object().contains(extension));
    MNE_COMPARE(gateway.request("events/list", {}, false)["error"]["code"].to_int(), -32601);
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::negotiatesBrowserApps()
{
    const std::string uri = "ui://mne-cpp/browser.html";
    const std::string mime = "text/html;profile=mcp-app";
    const JSONObject capability{{"extensions", JSONObject{{"io.modelcontextprotocol/ui", JSONObject{{"mimeTypes", JSONArray{mime}}}}}}};
    const JSONObject meta{{"io.modelcontextprotocol/clientCapabilities", capability}};
    const JSONObject request{{"_meta", meta}};
    const JSONObject read{{"uri", uri}, {"_meta", meta}};
    Gateway off;
    MNE_VERIFY(off.start({"--no-tools", "--no-apps"}));
    MNE_VERIFY(tool_named(off.request("tools/list", request)["result"]["tools"].to_array(), "mne_browser").empty());
    MNE_VERIFY(off.request("resources/read", read).contains("error"));
    MNE_COMPARE(off.finish(), 0);

    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-tools", "--no-apps", "--browser-apps"}));
    // Clients without an HTML renderer get the same fixed link and no view metadata.
    const auto plain = tool_named(gateway.request("tools/list")["result"]["tools"].to_array(), "mne_browser");
    MNE_VERIFY(!plain.empty() && !plain.contains("_meta"));
    MNE_VERIFY(plain["annotations"]["readOnlyHint"].to_bool());
    const auto listed = tool_named(gateway.request("tools/list", request)["result"]["tools"].to_array(), "mne_browser");
    MNE_COMPARE(listed["_meta"]["ui"]["resourceUri"].to_std_string(), uri);
    const auto resources = gateway.request("resources/list", request)["result"]["resources"].to_array();
    MNE_VERIFY(std::ranges::any_of(resources, [&](const JSONValue& item) { return item["uri"].to_string() == uri; }));
    const auto content = gateway.request("resources/read", read)["result"]["contents"][0].to_object();
    MNE_COMPARE(content["mimeType"].to_std_string(), mime);
    MNE_COMPARE(content["_meta"]["ui"]["csp"]["frameDomains"].to_array(), JSONArray{"https://mne-cpp.github.io"});
    MNE_VERIFY(content["text"].to_string().contains("ui/initialize"));
    MNE_VERIFY(content["text"].to_string().contains("ui/open-link"));
    MNE_VERIFY(gateway.request("resources/read", JSONObject{{"uri", uri}}).contains("error"));
    for (const char* application : {"mne_analyze", "mne_browse", "mne_inspect", "mne_anonymize_gui"}) {
        const auto result = gateway.call("mne_browser", JSONObject{{"application", application}});
        MNE_VERIFY(!result["isError"].to_bool(true));
        MNE_COMPARE(result["structuredContent"]["url"].to_std_string(), std::format("https://mne-cpp.github.io/wasm/dev/{}.html", application));
        MNE_VERIFY(content["text"].to_string().contains(application));
    }
    for (const auto& args : {JSONObject{{"application", "mne_scan"}}, JSONObject{{"application", "mne_browse"}, {"file", "private.fif"}}}) {
        const auto denied = gateway.request("tools/call", JSONObject{{"name", "mne_browser"}, {"arguments", args}});
        MNE_COMPARE(denied["error"]["code"].to_integer(), std::int64_t{-32602});
    }
    // A legacy handshake is session-scoped. It cannot grant capabilities to a separate stateless request.
    const JSONObject init{{"protocolVersion", "2025-06-18"}, {"capabilities", capability}, {"clientInfo", JSONObject{{"name", "host"}, {"version", "1"}}}};
    MNE_VERIFY(gateway.request("initialize", init, false).contains("result"));
    const auto legacy = tool_named(gateway.request("tools/list", {}, false)["result"]["tools"].to_array(), "mne_browser");
    MNE_COMPARE(legacy["_meta"]["ui"]["resourceUri"].to_std_string(), uri);
    MNE_VERIFY(!tool_named(gateway.request("tools/list")["result"]["tools"].to_array(), "mne_browser").contains("_meta"));
    MNE_VERIFY(gateway.call("mne_instances", JSONObject{{"action", "list"}})["structuredContent"]["result"]["instances"].to_array().empty());
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::discoversAnalysisSkills()
{
    Gateway gateway;
    MNE_VERIFY(gateway.start({"mcp", "--no-cache"}, false, "mne"));
    const auto discover = gateway.request("server/discover");
    const auto capabilities = discover["result"]["capabilities"];
    MNE_VERIFY(capabilities["resources"].is_object());
    MNE_VERIFY(capabilities["extensions"]["io.modelcontextprotocol/skills"].is_object());
    const auto direct = gateway.request("skills/get", JSONObject{{"uri", "skill://mne-inspect-raw/SKILL.md"}});
    MNE_COMPARE(direct["result"]["skill"]["frontmatter"]["name"].to_std_string(), std::string("mne-inspect-raw"));
    const auto listed = gateway.request("skills/list");
    MNE_COMPARE(listed["result"]["resultType"].to_std_string(), std::string("complete"));
    const auto entries = listed["result"]["skills"].to_array();
    MNE_COMPARE(entries.size(), std::size_t{3});
    for (const auto& entry : entries) {
        const auto uri = entry["uri"].to_std_string();
        const auto name = entry["frontmatter"]["name"].to_std_string();
        MNE_COMPARE(uri, "skill://" + name + "/SKILL.md");
        const auto single = gateway.request("skills/get", JSONObject{{"uri", uri}});
        MNE_VERIFY(single["result"]["skill"] == entry);
        const auto document = gateway.request("resources/read", JSONObject{{"uri", uri}});
        const auto content = document["result"]["contents"][0].to_object();
        MNE_COMPARE(content["uri"].to_std_string(), uri);
        MNE_COMPARE(content["mimeType"].to_std_string(), std::string("text/markdown"));
        const auto text = content["text"].to_std_string();
        MNE_VERIFY(text.starts_with("---\nname: " + name + "\ndescription: " + entry["frontmatter"]["description"].to_std_string() + "\n---\n"));
        MNE_COMPARE(entry["resources"].to_array().size(), std::size_t{1});
        const auto resource = entry["resources"][0].to_object();
        MNE_COMPARE(resource["uri"].to_std_string(), uri);
        MNE_COMPARE(resource["size"].to_integer(), static_cast<std::int64_t>(text.size()));
        MNE_COMPARE(resource["digest"].to_std_string(), "sha256:" + mne::to_hex(mne::SHA256::hash(text)));
    }
    for (const auto* method : {"skills/get", "resources/read"}) {
        const auto refused = gateway.request(method, JSONObject{{"uri", "skill://mne-inspect-raw/../SKILL.md"}});
        MNE_COMPARE(refused["error"]["code"].to_integer(), std::int64_t{-32602});
    }
    MNE_COMPARE(gateway.finish(), 0);

    Gateway standalone;
    MNE_VERIFY(standalone.start({"--no-cache"}));
    const auto standaloneList = standalone.request("skills/list");
    MNE_VERIFY(standaloneList["result"]["skills"].to_array() == listed["result"]["skills"].to_array());
    MNE_COMPARE(standalone.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::configuresClients()
{
    // The clients' files in a home folder of the test, never the user's
    const std::filesystem::path home = m_dir.path() / "home";
    std::filesystem::create_directories(home / ".cursor");
    const std::string homeText = utf8_from_path(home);
    const std::vector<std::pair<std::string, std::string>> environment{
        {"HOME", homeText}, {"USERPROFILE", homeText}, {"APPDATA", utf8_from_path(home / "AppData" / "Roaming")}, {"XDG_CONFIG_HOME", utf8_from_path(home / ".config")}};
    const std::filesystem::path cursor = home / ".cursor" / "mcp.json";
    const auto run = [&environment](const mne::StringList& arguments) {
        return run_tool(arguments, false, environment);
    };
    const auto report = [](const ToolRun& done) {
        const JSONDocument document = JSONDocument::from_json(done.out);
        return document.is_object() ? document.object() : JSONObject{};
    };

    ToolRun done = run({"--clients"});
    MNE_COMPARE(done.exit_code, 0);
    JSONObject result = report(done);
    MNE_COMPARE(result["clients"].to_array().size(), std::size_t(5));
    MNE_VERIFY(result["agents"]["allowed"].is_null());

    // A dry run writes nothing; the entry starts this mne_mcp with the roots given
    const std::string root = utf8_from_path(std::filesystem::absolute(m_dir.path()));
    done = run({"--add-to", "cursor", "--write-root", root, "--dry-run"});
    MNE_COMPARE(done.exit_code, 0);
    result = report(done);
    MNE_COMPARE(result["changes"][0]["change"].to_std_string(), std::string("added"));
    MNE_VERIFY(!result["changes"][0]["written"].to_bool() && result["dry_run"].to_bool());
    MNE_VERIFY(!std::filesystem::exists(cursor));

    done = run({"--add-to", "cursor", "--write-root", root});
    MNE_COMPARE(done.exit_code, 0);
    JSONObject written = JSONDocument::from_json(read_text_file(cursor).value_or("")).object();
    MNE_VERIFY(std::filesystem::equivalent(path_from_utf8(written["mcpServers"]["mne"]["command"].to_std_string()), executable("mne_mcp")));
    MNE_COMPARE(written["mcpServers"]["mne"]["args"].to_array().to_string_list(), (std::vector<std::string>{"--write-root", root}));
    done = run({"--add-to", "all", "--write-root", root});
    MNE_COMPARE(done.exit_code, 0);
    MNE_COMPARE(report(done)["changes"][0]["change"].to_std_string(), std::string("unchanged"));
    MNE_COMPARE(report(run({"--clients"}))["clients"].to_array().size(), std::size_t(5));

    MNE_COMPARE(run({"--add-to", "chatgpt"}).exit_code, 2);
    MNE_COMPARE(run({"--agents", "maybe"}).exit_code, 2);
    MNE_COMPARE(run({"--dry-run"}).exit_code, 2);

    // Refusing agents removes the entry, refuses new ones and stops the gateway from serving
    done = run({"--agents", "refuse"});
    MNE_COMPARE(done.exit_code, 0);
    // The file was made by --add-to; removing its only entry takes it away again, with no copy left behind
    MNE_VERIFY(!std::filesystem::exists(cursor));
    MNE_VERIFY(!std::filesystem::exists(path_from_utf8(utf8_from_path(cursor) + ".mne-cpp.bak")));
    done = run({"--add-to", "cursor"});
    MNE_COMPARE(done.exit_code, 1);
    MNE_VERIFY(done.err.find("--agents allow") != std::string::npos);
    done = run({"--no-cache"});
    MNE_COMPARE(done.exit_code, 1);
    MNE_VERIFY(done.err.find("not serving") != std::string::npos);

    done = run({"--agents", "allow"});
    MNE_COMPARE(done.exit_code, 0);
    MNE_VERIFY(report(done)["agents"]["allowed"].to_bool());
    MNE_COMPARE(run({"--no-cache"}).exit_code, 0);
    std::filesystem::remove(m_settings.path() / "settings.json");
}

//=============================================================================================================

void TestMneMcp::listsToolsWithoutApplications()
{
    const ToolRun run = run_tool({"--list-tools", "--no-cache"});
    MNE_COMPARE(run.exit_code, 0);
    const JSONArray tools = JSONDocument::from_json(run.out).object()["tools"].to_array();
    std::vector<std::string> names;
    for (const JSONValue& tool : tools) {
        names.push_back(tool["name"].to_std_string());
    }
    MNE_COMPARE(names, (std::vector<std::string>{"mne_instances", "mne_setup", "mne_device", "mne_pipeline", "mne_acquisition", "mne_observe", "mne_command"}));
    // Without a registry the gateway describes the actions, and their parameters are not constrained yet
    const JSONObject acquisition = tool_named(tools, "mne_acquisition");
    MNE_VERIFY(acquisition["description"].to_string().find("Starts the devices") != std::string::npos);
    MNE_COMPARE(acquisition["annotations"]["readOnlyHint"].to_bool(true), false);
    MNE_COMPARE(acquisition["annotations"]["destructiveHint"].to_bool(false), true);
    MNE_COMPARE(acquisition["annotations"]["openWorldHint"].to_bool(true), false);
    MNE_COMPARE(tool_named(tools, "mne_observe")["annotations"]["readOnlyHint"].to_bool(false), true);
    MNE_COMPARE(tool_named(tools, "mne_observe")["annotations"]["idempotentHint"].to_bool(false), true);
    MNE_COMPARE(tool_named(tools, "mne_instances")["annotations"]["readOnlyHint"].to_bool(true), false);
    MNE_VERIFY(acquisition["inputSchema"]["properties"]["action"]["enum"].to_array().contains(JSONValue("record_start")));
    MNE_VERIFY(acquisition["outputSchema"]["properties"].to_object().contains("result"));

    // No application: an action says how to start one
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-cache"}));
    const JSONObject result = gateway.call("mne_observe", JSONObject{{"action", "status"}});
    MNE_COMPARE(result["isError"].to_bool(false), true);
    MNE_COMPARE(error_code(result), std::string("no_instance"));
    MNE_VERIFY(result["content"][0]["text"].to_string().find("mne_instances") != std::string::npos);
    // mne_instances launch without an mne_scan to start
    Gateway noScan;
    MNE_VERIFY(noScan.start({"--no-cache", "--scan", (std::filesystem::path(m_dir.path()) / "missing").string()}));
    MNE_COMPARE(error_code(noScan.call("mne_instances", JSONObject{{"action", "launch"}})), std::string("not_found"));
    MNE_COMPARE(error_code(noScan.call("mne_instances", JSONObject{{"action", "launch"}, {"application", "mne_dipole_fit"}})), std::string("invalid_params"));
    MNE_COMPARE(noScan.call("mne_instances", JSONObject{{"action", "list"}})["structuredContent"]["result"]["instances"].to_array().size(), std::size_t{0});
    MNE_COMPARE(gateway.finish(), 0);
    MNE_COMPARE(noScan.finish(), 0);

    // Before MNE Scan ever ran, its registry export (mne_scan --headless --registry-json <file>) describes the tools
    if (std::filesystem::exists(executable("mne_scan"))) {
        const ToolRun exported = run_tool({"--list-tools", "--no-tools", "--no-cache"}, true);
        MNE_COMPARE(exported.exit_code, 0);
        const JSONArray described = JSONDocument::from_json(exported.out).object()["tools"].to_array();
        const std::string about = tool_named(described, "mne_acquisition")["description"].to_std_string();
        MNE_VERIFY2(about.find("[recording.start;") != std::string::npos, about.c_str());
        MNE_VERIFY(tool_named(described, "mne_app_scan").empty());
    }
    // MNE Browse on the shared frame: its browse.* commands are a tool before it runs (mne_browse --registry-json)
    if (std::filesystem::exists(executable("mne_browse"))) {
        const ToolRun exported = run_tool({"--list-tools", "--no-tools", "--no-cache"}, true);
        MNE_COMPARE(exported.exit_code, 0);
        const JSONObject browse = tool_named(JSONDocument::from_json(exported.out).object()["tools"].to_array(), "mne_app_browse");
        MNE_VERIFY2(!browse.empty(), "mne_browse is offered as mne_app_browse");
        const JSONArray commands = browse["inputSchema"]["properties"]["command"]["enum"].to_array();
        MNE_VERIFY(commands.contains(JSONValue("browse.average")) && commands.contains(JSONValue("browse.filter")));
    }
}

//=============================================================================================================

void TestMneMcp::checksProtocolVersionsAndMessages()
{
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-cache"}));

    const JSONObject discover = gateway.request("server/discover");
    MNE_COMPARE(discover["result"]["resultType"].to_std_string(), std::string("complete"));
    MNE_COMPARE(discover["result"]["supportedVersions"][0].to_std_string(), std::string(kModern));
    MNE_VERIFY(discover["result"]["supportedVersions"].to_array().contains(JSONValue("2025-11-25")));
    MNE_COMPARE(discover["result"]["capabilities"]["tools"]["listChanged"].to_bool(false), true);
    MNE_COMPARE(discover["result"]["capabilities"]["resources"]["subscribe"].to_bool(false), true);
    MNE_COMPARE(discover["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"].to_std_string(), std::string("mne-mcp"));
    MNE_VERIFY(discover["result"]["ttlMs"].to_integer() > 0);
    MNE_VERIFY(!discover["result"]["instructions"].to_string().empty());

    // Without the per-request metadata and without initialize
    const JSONObject bare = gateway.request("tools/list", JSONObject(), false);
    MNE_COMPARE(bare["error"]["code"].to_integer(), std::int64_t{-32602});
    MNE_VERIFY(bare["error"]["data"]["supported"].to_array().contains(JSONValue(kModern)));
    // An unknown version
    const JSONObject old = gateway.request("tools/list", JSONObject{{"_meta", modern_meta("1900-01-01")}}, false);
    MNE_COMPARE(old["error"]["code"].to_integer(), std::int64_t{-32022});
    MNE_COMPARE(old["error"]["data"]["requested"].to_std_string(), std::string("1900-01-01"));
    MNE_COMPARE(old["error"]["data"]["supported"][0].to_std_string(), std::string(kModern));
    // The capabilities are required
    const JSONObject noCapabilities = gateway.request("tools/list", JSONObject{{"_meta", JSONObject{{"io.modelcontextprotocol/protocolVersion", kModern}}}}, false);
    MNE_COMPARE(noCapabilities["error"]["code"].to_integer(), std::int64_t{-32602});
    // ping needs nothing; removed or unknown methods are not found
    MNE_COMPARE(gateway.request("ping", JSONObject(), false)["result"]["resultType"].to_std_string(), std::string("complete"));
    MNE_COMPARE(gateway.request("prompts/list")["error"]["code"].to_integer(), std::int64_t{-32601});

    // Malformed messages
    gateway.send_line("{not json");
    MNE_VERIFY(gateway.wait_for([](const JSONObject& m) { return m["error"]["code"].to_integer() == -32700; })["id"].is_null());
    gateway.send_line(R"([{"jsonrpc":"2.0","id":90,"method":"ping"}])");
    MNE_VERIFY(gateway.wait_for([](const JSONObject& m) { return m["error"]["code"].to_integer() == -32600; })["id"].is_null());
    gateway.send_line(R"({"jsonrpc":"2.0","id":91})");
    MNE_COMPARE(gateway.response(91)["error"]["code"].to_integer(), std::int64_t{-32600});
    gateway.send_line(R"({"jsonrpc":"2.0","id":92,"method":"ping","params":[1]})");
    MNE_COMPARE(gateway.response(92)["error"]["code"].to_integer(), std::int64_t{-32602});
    gateway.send_line(R"({"jsonrpc":"1.0","id":93,"method":"ping"})");
    MNE_COMPARE(gateway.response(93)["error"]["code"].to_integer(), std::int64_t{-32600});
    gateway.send_line(R"({"jsonrpc":"2.0","id":null,"method":"ping"})");
    MNE_VERIFY(!gateway.wait_for([](const JSONObject& m) { return m["error"]["code"].to_integer() == -32600; }).empty());
    gateway.send_line(R"({"jsonrpc":"2.0","id":94,"result":{}})");                // a response is ignored
    gateway.send_line(R"({"jsonrpc":"2.0","method":"tools/list","params":[1]})"); // a malformed notification too
    gateway.send_line(R"({"jsonrpc":"2.0","method":"notifications/unknown"})");   // and an unknown one
    gateway.send_line("   ");
    // tools/call and resources/read need their names
    MNE_COMPARE(gateway.request("tools/call", JSONObject{{"arguments", JSONObject()}})["error"]["code"].to_integer(), std::int64_t{-32602});
    MNE_COMPARE(gateway.request("resources/read", JSONObject())["error"]["code"].to_integer(), std::int64_t{-32602});
    MNE_COMPARE(gateway.request("tools/call", JSONObject{{"name", "mne_nothing"}})["error"]["code"].to_integer(), std::int64_t{-32602});
    MNE_COMPARE(gateway.request("resources/read", JSONObject{{"uri", "mne://nothing"}})["error"]["code"].to_integer(), std::int64_t{-32602});
    MNE_COMPARE(gateway.request("resources/read", JSONObject{{"uri", "mne://instances/x"}})["error"]["code"].to_integer(), std::int64_t{-32602});
    MNE_COMPARE(gateway.request("resources/read", JSONObject{{"uri", "mne://instances/none-1/status"}})["error"]["code"].to_integer(), std::int64_t{-32602});
    MNE_COMPARE(gateway.request("resources/subscribe", JSONObject())["error"]["code"].to_integer(), std::int64_t{-32602});
    MNE_COMPARE(gateway.request("resources/templates/list")["result"]["resourceTemplates"].to_array().size(), std::size_t{3});
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::servesTheInitializeHandshake()
{
    FakeApplication application("mne_fake");
    MNE_VERIFY(application.ok());
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-cache", "--poll", "50"}));
    const JSONObject initialized = gateway.request(
        "initialize", JSONObject{{"protocolVersion", "2025-06-18"}, {"capabilities", JSONObject()}, {"clientInfo", JSONObject{{"name", "legacy"}, {"version", "1"}}}},
        false);
    MNE_COMPARE(initialized["result"]["protocolVersion"].to_std_string(), std::string("2025-06-18"));
    MNE_COMPARE(initialized["result"]["serverInfo"]["name"].to_std_string(), std::string("mne-mcp"));
    MNE_COMPARE(initialized["result"]["capabilities"]["tools"]["listChanged"].to_bool(false), true);
    gateway.notify("notifications/initialized", JSONObject());
    // From now on requests need no metadata
    MNE_COMPARE(gateway.request("tools/list", JSONObject(), false)["result"]["tools"].to_array().size(), std::size_t{7});
    MNE_COMPARE(gateway.request("ping", JSONObject(), false)["result"]["resultType"].to_std_string(), std::string("complete"));
    const std::string status = std::format("mne://instances/{}/status", application.id());
    MNE_VERIFY(gateway.request("resources/subscribe", JSONObject{{"uri", status}}, false).contains("result"));
    // An earlier client gets the notifications without a subscription id
    application.server().publish("observe.status", JSONObject{{"state", "ready"}});
    const JSONObject updated = gateway.notification("notifications/resources/updated");
    MNE_COMPARE(updated["params"]["uri"].to_std_string(), status);
    MNE_VERIFY(!updated["params"].to_object().contains("_meta"));
    std::ignore = application.registry().add(make_entry("devices/eeg/impedance", CommandKind::Status, EffectObserve, object_schema(JSONObject()),
                                                        [](const JSONObject&) -> CommandOutcome { return JSONValue(JSONObject{{"value", 5}}); }));
    MNE_VERIFY(!gateway.notification("notifications/tools/list_changed").empty());
    MNE_VERIFY(gateway.request("resources/unsubscribe", JSONObject{{"uri", status}}, false).contains("result"));
    // An unknown version falls back to the newest earlier revision
    Gateway other;
    MNE_VERIFY(other.start({"--no-cache"}));
    MNE_COMPARE(other.request("initialize", JSONObject{{"protocolVersion", "1999-01-01"}}, false)["result"]["protocolVersion"].to_std_string(), std::string("2025-11-25"));
    MNE_COMPARE(gateway.finish(), 0);
    MNE_COMPARE(other.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::generatesToolsFromTheRegistry()
{
    FakeApplication application("mne_fake");
    MNE_VERIFY(application.ok());
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-cache"}));
    const JSONObject listed = gateway.request("tools/list");
    MNE_COMPARE(listed["result"]["resultType"].to_std_string(), std::string("complete"));
    MNE_COMPARE(listed["result"]["cacheScope"].to_std_string(), std::string("private"));
    const JSONArray tools = listed["result"]["tools"].to_array();
    // Only what the registry offers: no workspace, presets or recording commands here
    const JSONObject setup = tool_named(tools, "mne_setup");
    MNE_COMPARE(setup["inputSchema"]["properties"]["action"]["enum"].to_array(), JSONArray{"load"});
    MNE_COMPARE(setup["inputSchema"]["properties"]["file"]["type"].to_std_string(), std::string("string"));
    MNE_COMPARE(setup["inputSchema"]["additionalProperties"].to_bool(true), false);
    const JSONObject acquisition = tool_named(tools, "mne_acquisition");
    MNE_COMPARE(acquisition["inputSchema"]["properties"]["action"]["enum"].to_array(), (JSONArray{"start", "annotate"}));
    const std::string description = acquisition["description"].to_std_string();
    MNE_VERIFY2(description.find("Adds a marker to the event log and the recording.") != std::string::npos, description.c_str());
    MNE_VERIFY(description.find("Parameters: code, label*") != std::string::npos);
    MNE_VERIFY(description.find(R"(Example: {"action":"annotate","code":1,"label":"eyes closed"})") != std::string::npos);
    MNE_VERIFY(description.find("when ready|stopped") != std::string::npos);
    MNE_VERIFY(description.find("refused until the operator") != std::string::npos);
    // A property of only some actions names them
    MNE_VERIFY(acquisition["inputSchema"]["properties"]["label"]["description"].to_string().find("(action annotate)") != std::string::npos);
    MNE_COMPARE(acquisition["annotations"]["destructiveHint"].to_bool(false), true);
    MNE_COMPARE(acquisition["annotations"]["idempotentHint"].to_bool(true), false);
    const JSONObject observe = tool_named(tools, "mne_observe");
    MNE_COMPARE(observe["annotations"]["readOnlyHint"].to_bool(false), true);
    MNE_VERIFY(observe["inputSchema"]["properties"]["action"]["enum"].to_array().contains(JSONValue("wait")));
    MNE_VERIFY(!observe["inputSchema"]["properties"]["action"]["enum"].to_array().contains(JSONValue("latency")));
    MNE_COMPARE(observe["outputSchema"]["properties"]["result"]["anyOf"][0]["type"].to_std_string(), std::string("object"));
    // The live node parameters are named in the description of mne_pipeline
    const JSONObject pipeline = tool_named(tools, "mne_pipeline");
    MNE_VERIFY(pipeline["description"].to_string().find("filter/h_freq") != std::string::npos);
    MNE_COMPARE(pipeline["annotations"]["idempotentHint"].to_bool(false), true);
    // Deterministic: the same list again
    MNE_COMPARE(gateway.request("tools/list")["result"]["tools"].to_array(), tools);
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::observesAndIsRefusedUntilGranted()
{
    FakeApplication application("mne_fake");
    MNE_VERIFY(application.ok());
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-cache", "--name", "assistant"}));

    const JSONObject listed = gateway.call("mne_instances", JSONObject{{"action", "list"}});
    MNE_COMPARE(listed["isError"].to_bool(true), false);
    const JSONObject first = listed["structuredContent"]["result"]["instances"][0].to_object();
    MNE_COMPARE(first["id"].to_std_string(), application.id());
    MNE_COMPARE(first["access"].to_std_string(), std::string("observe"));
    MNE_COMPARE(first["connected"].to_bool(false), true);
    MNE_COMPARE(first["setup"].to_std_string(), std::string("fake"));
    MNE_COMPARE(error_code(gateway.call("mne_instances", JSONObject{{"action", "nothing"}})), std::string("invalid_params"));

    const JSONObject status = gateway.call("mne_observe", JSONObject{{"action", "status"}});
    MNE_COMPARE(status["structuredContent"]["result"]["state"].to_std_string(), std::string("ready"));
    MNE_COMPARE(status["structuredContent"]["instance"].to_std_string(), application.id());
    MNE_COMPARE(status["structuredContent"]["command"].to_std_string(), std::string("observe.status"));
    MNE_VERIFY(status["content"][0]["text"].to_string().find(R"("state":"ready")") != std::string::npos);

    // Long lists and texts are shortened unless the full detail is asked for
    const JSONObject events = gateway.call("mne_observe", JSONObject{{"action", "events"}, {"limit", 5}});
    MNE_COMPARE(events["structuredContent"]["truncated"].to_bool(false), true);
    MNE_COMPARE(events["structuredContent"]["result"]["events"].to_array().size(), std::size_t{100});
    MNE_VERIFY(events["structuredContent"]["result"]["events"][0]["text"].to_string().size() < 4010);
    MNE_COMPARE(gateway.call("mne_observe", JSONObject{{"action", "events"}, {"detail", "summary"}})["structuredContent"]["result"]["events"].to_array().size(),
                std::size_t{10});
    const JSONObject full = gateway.call("mne_observe", JSONObject{{"action", "events"}, {"detail", "full"}});
    MNE_COMPARE(full["structuredContent"]["result"]["events"].to_array().size(), std::size_t{150});
    MNE_VERIFY(!full["structuredContent"].to_object().contains("truncated"));

    // A parameter of another action, a missing one
    const JSONObject wrong = gateway.call("mne_acquisition", JSONObject{{"action", "start"}, {"file", "x.fif"}});
    MNE_COMPARE(error_code(wrong), std::string("invalid_params"));
    MNE_VERIFY(wrong["structuredContent"]["error"]["hint"].to_string().find("no parameters") != std::string::npos);
    const JSONObject missing = gateway.call("mne_acquisition", JSONObject{{"action", "annotate"}, {"text", "x"}});
    MNE_VERIFY(missing["structuredContent"]["error"]["hint"].to_string().find("label*") != std::string::npos);

    // Suggestions validate a live command without executing it or obtaining a grant.
    const auto suggest = [&](const char* command, const JSONValue& params = JSONObject{}) {
        return gateway.call("mne_command", JSONObject{{"action", "suggest"}, {"command", command}, {"params", params}});
    };
    const auto start = suggest("scan.start")["structuredContent"].to_object();
    MNE_COMPARE(start["instance"].to_std_string(), application.id());
    MNE_COMPARE(start["command"].to_std_string(), std::string("scan.start"));
    MNE_VERIFY(!start["result"]["executed"].to_bool(true));
    MNE_COMPARE(start["result"]["effects"][0].to_std_string(), std::string("acquire"));
    MNE_VERIFY(!start.contains("control_trace"));
    MNE_COMPARE(error_code(suggest("marker.add")), std::string("invalid_params"));
    MNE_COMPARE(error_code(suggest("marker.add", JSONObject{{"label", "trial"}, {"code", -1}})), std::string("invalid_params"));
    MNE_COMPARE(error_code(suggest("scan.start", JSONArray{})), std::string("invalid_params"));
    MNE_COMPARE(error_code(suggest("control.grant")), std::string("forbidden"));
    MNE_COMPARE(error_code(suggest("missing.command")), std::string("unknown_command"));
    const auto handler = [](const JSONObject&) -> CommandOutcome {
        return JSONValue(JSONObject{});
    };
    MNE_VERIFY(application.registry().add(make_entry("test.consent", CommandKind::Instant, EffectConsent, object_schema(JSONObject{}), handler)));
    MNE_COMPARE(error_code(suggest("test.consent")), std::string("forbidden"));
    auto proposal = make_entry("test.configure", CommandKind::Instant, EffectConfigure,
                               object_schema(JSONObject{{"limit", JSONObject{{"type", "integer"}, {"default", 30}}}}), handler);
    MNE_VERIFY(application.registry().add(proposal));
    MNE_COMPARE(suggest("test.configure")["structuredContent"]["result"]["params"]["limit"].to_int(), 30);
    proposal.enabled = []() {
        return false;
    };
    MNE_VERIFY(application.registry().add(std::move(proposal), true));
    MNE_COMPARE(error_code(suggest("test.configure")), std::string("disabled"));

    // Acting is refused, with the way to the grant
    const JSONObject refused = gateway.call("mne_acquisition", JSONObject{{"action", "start"}});
    MNE_COMPARE(refused["isError"].to_bool(false), true);
    MNE_COMPARE(error_code(refused), std::string("forbidden"));
    const std::string text = refused["content"][0]["text"].to_std_string();
    MNE_VERIFY2(text.find("grants them to act") != std::string::npos && text.find("control.grant") != std::string::npos, text.c_str());
    MNE_VERIFY(!application.running.load());
    MNE_VERIFY(application.agent_changes().empty());
    // The application's own errors come through with their hints
    const JSONObject invalid = gateway.call("mne_observe", JSONObject{{"action", "events"}, {"limit", "many"}});
    MNE_COMPARE(error_code(invalid), std::string("invalid_params"));
    MNE_VERIFY(invalid["content"][0]["text"].to_string().find("failed (invalid_params)") != std::string::npos);

    // The operator grants; the gateway sees the access change
    application.server().grant_agents(true);
    MNE_TRY_VERIFY_WITH_TIMEOUT(gateway.call("mne_instances", JSONObject{{"action", "list"}})["structuredContent"]["result"]["instances"][0]["access"].to_string() == "act",
                                20000);
    const auto filter = suggest("pipeline/filter/h_freq", JSONObject{{"value", 25}});
    MNE_COMPARE(filter["structuredContent"]["result"]["params"]["value"].to_int(), 25);
    MNE_COMPARE(filter["structuredContent"]["result"]["effects"][0].to_std_string(), std::string("configure"));
    MNE_COMPARE(suggest("pipeline/filter/h_freq")["structuredContent"]["result"]["effects"][0].to_std_string(), std::string("observe"));
    MNE_COMPARE(application.cutoff.load(), 40.0);
    MNE_COMPARE(error_code(gateway.call("mne_command", JSONObject{{"action", "run"}, {"command", "scan.start"}, {"params", JSONArray{}}})), std::string("invalid_params"));
    MNE_VERIFY(!application.running.load());
    MNE_VERIFY(application.agent_changes().empty());
    MNE_COMPARE(gateway.call("mne_acquisition", JSONObject{{"action", "start"}})["isError"].to_bool(true), false);
    MNE_VERIFY(application.running.load());
    MNE_COMPARE(gateway.call("mne_acquisition", JSONObject{{"action", "annotate"}, {"label", "agent says"}})["structuredContent"]["result"]["text"].to_std_string(),
                std::string("agent says"));
    // Every change the agent made reached the application with its name and kind
    const std::vector<ControlChange> changes = application.agent_changes();
    MNE_COMPARE(changes.size(), std::size_t{2});
    MNE_COMPARE(changes.front().method, std::string("scan.start"));
    MNE_COMPARE(changes.front().client.name, std::string("assistant"));
    MNE_COMPARE(changes.back().params["label"].to_std_string(), std::string("agent says"));
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::logsToolCalls()
{
    // A folder that does not exist cannot hold the log
    MNE_COMPARE(run_tool({"--no-cache", "--log", utf8_from_path(m_dir.path() / "missing" / "calls.jsonl")}).exit_code, 2);

    FakeApplication application("mne_fake");
    MNE_VERIFY(application.ok());
    const std::filesystem::path log = m_dir.path() / "calls.jsonl";
    std::error_code error;
    std::filesystem::remove(log, error);
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-cache", "--log", utf8_from_path(log)}));
    MNE_COMPARE(gateway.call("mne_observe", JSONObject{{"action", "status"}})["isError"].to_bool(true), false);
    MNE_COMPARE(error_code(gateway.call("mne_acquisition", JSONObject{{"action", "start"}})), std::string("forbidden"));
    MNE_COMPARE(error_code(gateway.call("mne_instances", JSONObject{{"action", "nothing"}})), std::string("invalid_params"));
    MNE_COMPARE(gateway.finish(), 0);

    // One line per call, in the order they ended: the first answered with its result, the others with their errors
    const StringList lines = split(read_text_file(log).value_or(""), '\n', true);
    MNE_COMPARE(lines.size(), std::size_t{3});
    std::vector<JSONObject> entries;
    for (const std::string& line : lines) {
        entries.push_back(JSONDocument::from_json(line).object());
    }
    MNE_COMPARE(entries[0]["tool"].to_std_string(), std::string("mne_observe"));
    MNE_COMPARE(entries[0]["arguments"]["action"].to_std_string(), std::string("status"));
    MNE_COMPARE(entries[0]["ok"].to_bool(false), true);
    MNE_COMPARE(entries[0]["result"]["state"].to_std_string(), std::string("ready"));
    MNE_COMPARE(entries[0]["instance"].to_std_string(), application.id());
    MNE_COMPARE(entries[0]["command"].to_std_string(), std::string("observe.status"));
    MNE_VERIFY(entries[0]["seconds"].to_double(-1.0) >= 0.0);
    MNE_VERIFY(!entries[0]["time"].to_string().empty());
    MNE_VERIFY(!entries[0].contains("error"));
    MNE_COMPARE(entries[1]["ok"].to_bool(true), false);
    MNE_COMPARE(entries[1]["error"]["code"].to_std_string(), std::string("forbidden"));
    MNE_VERIFY(!entries[1]["error"]["message"].to_string().empty());
    MNE_VERIFY(!entries[1].contains("result"));
    MNE_COMPARE(entries[2]["tool"].to_std_string(), std::string("mne_instances"));
    MNE_COMPARE(entries[2]["error"]["code"].to_std_string(), std::string("invalid_params"));

    // A second gateway on the same log appends
    Gateway again;
    MNE_VERIFY(again.start({"--no-cache", "--log", utf8_from_path(log)}));
    MNE_COMPARE(again.call("mne_observe", JSONObject{{"action", "status"}})["isError"].to_bool(true), false);
    application.server().grant_agents(true);
    const auto marked = again.call("mne_acquisition", JSONObject{{"action", "annotate"}, {"label", "eyes closed"}});
    MNE_VERIFY(!marked["isError"].to_bool(true));
    MNE_COMPARE(again.finish(), 0);
    const auto appended = split(read_text_file(log).value_or(""), '\n', true);
    MNE_COMPARE(appended.size(), std::size_t{5});
    // Observations and refusals have no change receipt. The changing command has the server's own ids
    // both in the gateway's response and in its optional log.
    MNE_VERIFY(!entries[0].contains("control_trace") && !entries[1].contains("control_trace"));
    const auto trace = marked["structuredContent"]["control_trace"].to_object();
    const auto changes = application.agent_changes();
    MNE_COMPARE(changes.size(), std::size_t{1});
    MNE_COMPARE(trace["client_id"].to_integer(), static_cast<std::int64_t>(changes.front().client.id));
    MNE_COMPARE(trace["trace_id"].to_integer(), static_cast<std::int64_t>(changes.front().trace_id));
    MNE_COMPARE(JSONDocument::from_json(appended.back()).object()["control_trace"].to_object(), trace);
}

//=============================================================================================================

void TestMneMcp::addressesControlsParametersAndCommands()
{
    FakeApplication application("mne_fake");
    MNE_VERIFY(application.ok());
    application.server().grant_agents(true);
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-cache"}));

    MNE_COMPARE(gateway.call("mne_device", JSONObject{{"action", "open"}, {"name", "amp"}})["isError"].to_bool(true), false);
    const JSONObject controls = gateway.call("mne_device", JSONObject{{"action", "controls"}});
    MNE_COMPARE(controls["structuredContent"]["result"]["entries"][0]["id"].to_std_string(), std::string("devices/amp/gain"));
    MNE_COMPARE(controls["structuredContent"]["result"]["entries"][0]["value"]["type"].to_std_string(), std::string("number"));
    MNE_COMPARE(gateway.call("mne_device", JSONObject{{"action", "controls"}, {"device", "other"}})["structuredContent"]["result"]["entries"].to_array().size(),
                std::size_t{0});
    const JSONObject set = gateway.call("mne_device", JSONObject{{"action", "set"}, {"device", "amp"}, {"control", "gain"}, {"value", 4.0}});
    MNE_COMPARE(set["structuredContent"]["result"]["value"].to_double(), 4.0);
    MNE_COMPARE(gateway.call("mne_device", JSONObject{{"action", "get"}, {"device", "amp"}, {"control", "gain"}})["structuredContent"]["command"].to_std_string(),
                std::string("devices/amp/gain"));
    MNE_COMPARE(application.gain.load(), 4.0);
    // Even when a command has no arguments, a get must never execute it.
    std::atomic<int> refreshed{0};
    MNE_VERIFY(application.registry().add(make_entry("devices/amp/refresh", CommandKind::Command, EffectConfigure, object_schema(JSONObject{}),
                                                     [&refreshed](const JSONObject&) -> CommandOutcome { return JSONValue(JSONObject{{"value", ++refreshed}}); })));
    MNE_COMPARE(error_code(gateway.call("mne_device", JSONObject{{"action", "get"}, {"device", "amp"}, {"control", "refresh"}})), std::string("invalid_params"));
    MNE_COMPARE(refreshed.load(), 0);
    MNE_COMPARE(gateway.call("mne_device", JSONObject{{"action", "invoke"}, {"device", "amp"}, {"control", "refresh"}})["structuredContent"]["result"]["value"].to_integer(), std::int64_t{1});
    MNE_COMPARE(gateway.call("mne_device", JSONObject{{"action", "invoke"}, {"device", "amp"}, {"control", "refresh"}, {"arguments", JSONArray{}}})["structuredContent"]["result"]["value"].to_integer(), std::int64_t{2});
    MNE_COMPARE(error_code(gateway.call("mne_device", JSONObject{{"action", "invoke"}, {"device", "amp"}, {"control", "refresh"}, {"arguments", JSONObject{}}})), std::string("invalid_params"));
    MNE_COMPARE(refreshed.load(), 2);

    // A parameter takes no arguments; set needs a value; both names are needed
    MNE_COMPARE(error_code(gateway.call("mne_device", JSONObject{{"action", "invoke"}, {"device", "amp"}, {"control", "gain"}})), std::string("invalid_params"));
    MNE_COMPARE(error_code(gateway.call("mne_device", JSONObject{{"action", "set"}, {"device", "amp"}, {"control", "gain"}})), std::string("invalid_params"));
    MNE_COMPARE(error_code(gateway.call("mne_device", JSONObject{{"action", "get"}, {"device", "amp"}})), std::string("invalid_params"));
    MNE_COMPARE(error_code(gateway.call("mne_device", JSONObject{{"action", "get"}, {"control", "gain"}})), std::string("invalid_params"));

    const JSONObject parameters = gateway.call("mne_pipeline", JSONObject{{"action", "parameters"}, {"node", "filter"}});
    MNE_COMPARE(parameters["structuredContent"]["result"]["entries"].to_array().size(), std::size_t{1});
    const JSONObject changed = gateway.call("mne_pipeline", JSONObject{{"action", "set"}, {"node", "filter"}, {"parameter", "h_freq"}, {"value", 30.0}, {"at", "now"}});
    MNE_COMPARE(changed["isError"].to_bool(true), false);
    MNE_COMPARE(gateway.call("mne_pipeline", JSONObject{{"action", "get"}, {"node", "filter"}, {"parameter", "h_freq"}})["structuredContent"]["result"]["value"].to_double(), 30.0);
    MNE_COMPARE(error_code(gateway.call("mne_pipeline", JSONObject{{"action", "get"}, {"node", "filter"}, {"parameter", "l_freq"}})), std::string("unknown_command"));

    const JSONObject found = gateway.call("mne_command", JSONObject{{"action", "search"}, {"query", "Test  OBSERVE"}});
    MNE_COMPARE(found["structuredContent"]["result"]["entries"].to_array().size(), std::size_t{4});
    MNE_COMPARE(gateway.call("mne_command", JSONObject{{"action", "search"}})["structuredContent"]["result"]["entries"].to_array().size(), application.registry().size());
    const JSONObject described = gateway.call("mne_command", JSONObject{{"action", "describe"}, {"command", "marker.add"}});
    MNE_COMPARE(described["structuredContent"]["result"]["params"]["required"][0].to_std_string(), std::string("label"));
    MNE_COMPARE(error_code(gateway.call("mne_command", JSONObject{{"action", "describe"}, {"command", "nothing"}})), std::string("unknown_command"));
    MNE_COMPARE(error_code(gateway.call("mne_command", JSONObject{{"action", "describe"}})), std::string("invalid_params"));
    const JSONObject ran = gateway.call("mne_command", JSONObject{{"action", "run"}, {"command", "marker.add"}, {"params", JSONObject{{"label", "run"}}}});
    MNE_COMPARE(ran["structuredContent"]["result"]["text"].to_std_string(), std::string("run"));
    MNE_COMPARE(error_code(gateway.call("mne_command", JSONObject{{"action", "run"}, {"command", "control.grant"}})), std::string("forbidden"));
    MNE_COMPARE(error_code(gateway.call("mne_command", JSONObject{{"action", "run"}})), std::string("invalid_params"));

    // Resources: the applications and the observation of each
    MNE_COMPARE(gateway.request("resources/list")["result"]["resources"].to_array().size(), std::size_t{4});
    const JSONObject instances = gateway.request("resources/read", JSONObject{{"uri", "mne://instances"}});
    MNE_VERIFY(instances["result"]["contents"][0]["text"].to_string().find(application.id()) != std::string::npos);
    const JSONObject alerts = gateway.request("resources/read", JSONObject{{"uri", std::format("mne://instances/{}/alerts", application.id())}});
    const JSONObject alertList = JSONDocument::from_json(alerts["result"]["contents"][0]["text"].to_string()).object();
    MNE_COMPARE(alertList["alerts"].to_array().size(), std::size_t{20});
    MNE_COMPARE(alertList["alerts"][0]["sequence"].to_integer(), std::int64_t{5});
    const JSONObject results = gateway.request("resources/read", JSONObject{{"uri", std::format("mne://instances/{}/results", application.id())}});
    MNE_COMPARE(results["result"]["contents"][0]["mimeType"].to_std_string(), std::string("application/json"));
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::reportsRegistryChangesAndResourceUpdates()
{
    auto application = std::make_unique<FakeApplication>("mne_fake");
    MNE_VERIFY(application->ok());
    application->server().grant_agents(true);
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-cache", "--poll", "50"}));
    MNE_VERIFY(gateway.call("mne_instances", JSONObject{{"action", "list"}})["structuredContent"]["result"]["instances"][0]["connected"].to_bool(false));

    const std::string status = std::format("mne://instances/{}/status", application->id());
    const std::string alerts = std::format("mne://instances/{}/alerts", application->id());
    const std::int64_t listen = gateway.send("subscriptions/listen", JSONObject{{"notifications", JSONObject{{"toolsListChanged", true}, {"resourcesListChanged", true}, {"resourceSubscriptions", JSONArray{status, alerts, status}}}}});
    const JSONObject acknowledged = gateway.notification("notifications/subscriptions/acknowledged");
    MNE_COMPARE(acknowledged["params"]["_meta"]["io.modelcontextprotocol/subscriptionId"].to_integer(), listen);
    MNE_COMPARE(acknowledged["params"]["notifications"]["resourceSubscriptions"].to_array().size(), std::size_t{2});
    // A second stream with nothing but tool changes
    const std::int64_t toolsOnly = gateway.send("subscriptions/listen", JSONObject{{"notifications", JSONObject{{"toolsListChanged", true}}}});
    MNE_VERIFY(!gateway.notification("notifications/subscriptions/acknowledged").empty());

    // A device opens: its controls appear in the description of mne_device, and both streams hear of it
    MNE_COMPARE(gateway.call("mne_device", JSONObject{{"action", "open"}, {"name", "amp"}})["isError"].to_bool(true), false);
    std::set<std::int64_t> streams;
    for (int i = 0; i < 2; ++i) {
        streams.insert(gateway.notification("notifications/tools/list_changed")["params"]["_meta"]["io.modelcontextprotocol/subscriptionId"].to_integer());
    }
    MNE_COMPARE(streams, (std::set<std::int64_t>{listen, toolsOnly}));
    MNE_VERIFY(tool_named(gateway.request("tools/list")["result"]["tools"].to_array(), "mne_device")["description"].to_string().find("amp/gain") != std::string::npos);

    // Pushed status and alerts update the subscribed resources
    application->server().publish("observe.status", JSONObject{{"state", "running"}});
    MNE_COMPARE(gateway.notification("notifications/resources/updated")["params"]["uri"].to_std_string(), status);
    application->server().publish("events.appended", JSONObject{{"kind", "alert"}, {"text", "flat channel"}});
    MNE_COMPARE(gateway.notification("notifications/resources/updated")["params"]["uri"].to_std_string(), alerts);

    // A cancelled stream ends; the application ends, and the list of resources changes
    gateway.notify("notifications/cancelled", JSONObject{{"requestId", toolsOnly}});
    application.reset();
    const JSONObject gone = gateway.notification("notifications/resources/list_changed");
    MNE_COMPARE(gone["params"]["_meta"]["io.modelcontextprotocol/subscriptionId"].to_integer(), listen);
    MNE_COMPARE(gateway.request("resources/list")["result"]["resources"].to_array().size(), std::size_t{1});
    // At the end of the input the open stream is closed with a result, the cancelled one is not
    MNE_COMPARE(gateway.finish(), 0);
    const JSONObject closed = gateway.wait_for([listen](const JSONObject& m) { return m["id"].to_integer(-1) == listen; }, 0ms);
    MNE_COMPARE(closed["result"]["_meta"]["io.modelcontextprotocol/subscriptionId"].to_integer(), listen);
    MNE_VERIFY(gateway.wait_for([toolsOnly](const JSONObject& m) { return m["id"].to_integer(-1) == toolsOnly; }, 0ms).empty());
}

//=============================================================================================================

void TestMneMcp::waitsAndCancels()
{
    FakeApplication application("mne_fake");
    MNE_VERIFY(application.ok());
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-cache"}));

    const JSONObject ready = gateway.call("mne_observe", JSONObject{{"action", "wait"}, {"field", "state"}, {"equals", "ready"}});
    MNE_COMPARE(ready["structuredContent"]["result"]["met"].to_bool(false), true);
    const JSONObject notYet = gateway.call("mne_observe", JSONObject{{"action", "wait"}, {"field", "run.seconds"}, {"at_least", 10}, {"timeout", 0.3}});
    MNE_COMPARE(notYet["structuredContent"]["result"]["met"].to_bool(true), false);
    MNE_COMPARE(notYet["structuredContent"]["result"]["value"].to_double(-1.0), 0.0);
    const JSONObject nowhere = gateway.call("mne_observe", JSONObject{{"action", "wait"}, {"field", "no.such"}, {"equals", 1}, {"timeout", 0}});
    MNE_VERIFY(nowhere["structuredContent"]["result"]["value"].is_null());
    MNE_COMPARE(error_code(gateway.call("mne_observe", JSONObject{{"action", "wait"}})), std::string("invalid_params"));

    // A long wait, cancelled: no answer to it, and the gateway goes on serving
    const std::int64_t waiting = gateway.send("tools/call", JSONObject{{"name", "mne_observe"}, {"arguments", JSONObject{{"action", "wait"}, {"field", "state"}, {"equals", "never"}, {"timeout", 300}}}});
    MNE_COMPARE(gateway.request("ping")["result"]["resultType"].to_std_string(), std::string("complete"));
    gateway.notify("notifications/cancelled", JSONObject{{"requestId", waiting}, {"reason", "the user stopped it"}});
    MNE_VERIFY(gateway.response(waiting, 2s).empty());
    MNE_VERIFY(!gateway.request("tools/list").empty());
    // A wait that runs when the input ends is cancelled, too
    std::ignore = gateway.send("tools/call", JSONObject{{"name", "mne_observe"}, {"arguments", JSONObject{{"action", "wait"}, {"equals", "never"}, {"timeout", 300}}}});
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::choosesAmongSeveralApplications()
{
    FakeApplication one("mne_fake");
    FakeApplication two("mne_other");
    MNE_VERIFY(one.ok() && two.ok());
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-cache"}));
    const JSONObject ambiguous = gateway.call("mne_observe", JSONObject{{"action", "status"}});
    MNE_COMPARE(error_code(ambiguous), std::string("ambiguous_instance"));
    MNE_VERIFY(ambiguous["structuredContent"]["error"]["message"].to_string().find(two.id()) != std::string::npos);
    two.running.store(true);
    MNE_COMPARE(gateway.call("mne_observe", JSONObject{{"action", "status"}, {"instance", two.id()}})["structuredContent"]["result"]["state"].to_std_string(),
                std::string("running"));
    MNE_COMPARE(error_code(gateway.call("mne_observe", JSONObject{{"action", "status"}, {"instance", "mne_none-1"}})), std::string("unknown_instance"));
    MNE_COMPARE(gateway.request("resources/list")["result"]["resources"].to_array().size(), std::size_t{7});
    // An application gone since the last look is reported as such
    two.close();
    MNE_VERIFY(!error_code(gateway.call("mne_observe", JSONObject{{"action", "status"}, {"instance", two.id()}})).empty());
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::remembersRegistries()
{
    {
        FakeApplication application("mne_fake");
        MNE_VERIFY(application.ok());
        Gateway gateway;
        MNE_VERIFY(gateway.start());
        MNE_COMPARE(gateway.request("tools/list")["result"]["tools"].to_array().size(), std::size_t{7});
        MNE_COMPARE(gateway.finish(), 0);
    }
    const std::filesystem::path cache = m_settings.path() / "mcp" / "mne_fake.registry.json";
    MNE_VERIFY(std::filesystem::exists(cache));
    // Without a running application the tools are described by the remembered registry, without its live entries
    const ToolRun run = run_tool({"--list-tools"});
    MNE_COMPARE(run.exit_code, 0);
    const JSONArray tools = JSONDocument::from_json(run.out).object()["tools"].to_array();
    MNE_VERIFY(tool_named(tools, "mne_acquisition")["description"].to_string().find("Adds a marker to the event log and the recording.") != std::string::npos);
    MNE_COMPARE(tool_named(tools, "mne_acquisition")["inputSchema"]["properties"]["action"]["enum"].to_array(), (JSONArray{"start", "annotate"}));
    MNE_VERIFY(tool_named(tools, "mne_pipeline")["description"].to_string().find("filter/h_freq") == std::string::npos);
    // A broken cache file is skipped
    const std::filesystem::path broken = cache.parent_path() / "mne_broken.registry.json";
    {
        std::ofstream file(broken, std::ios::binary);
        file << "{nothing";
        MNE_VERIFY(file.good());
    }
    MNE_COMPARE(run_tool({"--list-tools"}).exit_code, 0);
}

//=============================================================================================================

void TestMneMcp::drivesSyntheticControls()
{
    if (!std::filesystem::exists(executable("mne_scan"))) {
        MNE_SKIP("mne_scan is not built");
    }
    const auto output = m_dir.file_path("synthetic");
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-tools", "--no-apps", "--poll", "100"}));
    const auto launch = gateway.call("mne_instances", JSONObject{{"action", "launch"}, {"output", utf8_from_path(output)}});
    MNE_VERIFY2(!launch["isError"].to_bool(true), text_of(launch).c_str());
    const auto pid = launch["structuredContent"]["result"]["instance"]["pid"].to_integer();
    const auto services = find_instances("mne_scan");
    const auto service = std::ranges::find(services, pid, &ApplicationInstance::pid);
    MNE_VERIFY(service != services.end());
    auto window = ControlClient::connect(*service, "window", ControlClientKind::Operator);
    MNE_VERIFY2(window, window ? "" : window.error().message.c_str());

    const auto project = resources() / "mne_scan" / "setups" / "scan_default.mna";
    const JSONObject load{{"action", "load"}, {"file", utf8_from_path(project)}, {"uri", "synthetic://?eeg=2&sfreq=200&stim=0&alpha=10&noise=0&interval=0&block=20&realtime=1"}};
    MNE_COMPARE(error_code(gateway.call("mne_setup", load)), std::string("forbidden"));
    MNE_VERIFY((*window)->call("control.grant"));
    const auto loaded = gateway.call("mne_setup", load);
    MNE_VERIFY2(!loaded["isError"].to_bool(true), text_of(loaded).c_str());
    const auto controls = gateway.call("mne_device", JSONObject{{"action", "controls"}, {"device", "source"}});
    const auto& entries = controls["structuredContent"]["result"]["entries"].to_array();
    MNE_VERIFY2(std::ranges::any_of(entries, [](const auto& entry) {
                    return entry["id"].to_string() == "devices/source/inject_event" && entry["arguments"]["prefixItems"][0]["type"].to_string() == "integer";
                }),
                text_of(controls).c_str());
    MNE_VERIFY(!gateway.call("mne_acquisition", JSONObject{{"action", "start"}})["isError"].to_bool(true));
    const auto recording = gateway.call("mne_acquisition", JSONObject{{"action", "record_start"}, {"file", "synthetic_raw.fif"}});
    MNE_VERIFY2(!recording["isError"].to_bool(true), text_of(recording).c_str());
    const auto waitFor = [&](std::int64_t samples) {
        return gateway.call("mne_observe", JSONObject{{"action", "wait"}, {"field", "recording.samples"}, {"at_least", samples}, {"timeout", 30}})["structuredContent"]["result"]["met"].to_bool(false);
    };
    MNE_VERIFY(waitFor(160));
    const auto gain = gateway.call("mne_device", JSONObject{{"action", "set"}, {"device", "source"}, {"control", "gain"}, {"value", 0.0}});
    MNE_VERIFY2(!gain["isError"].to_bool(true), text_of(gain).c_str());
    MNE_COMPARE(gateway.call("mne_device", JSONObject{{"action", "get"}, {"device", "source"}, {"control", "gain"}})["structuredContent"]["result"]["value"].to_double(-1.0), 0.0);
    const auto injected = gateway.call("mne_device", JSONObject{{"action", "invoke"}, {"device", "source"}, {"control", "inject_event"}, {"arguments", JSONArray{77}}});
    MNE_VERIFY2(!injected["isError"].to_bool(true), text_of(injected).c_str());
    const auto sample = injected["structuredContent"]["result"]["value"].to_integer(-1);
    MNE_VERIFY(sample >= 160 && sample % 20 == 0);
    MNE_VERIFY(waitFor(sample + 160));
    const auto stopped = gateway.call("mne_acquisition", JSONObject{{"action", "record_stop"}});
    MNE_VERIFY2(!stopped["isError"].to_bool(true), text_of(stopped).c_str());
    MNE_VERIFY(!gateway.call("mne_acquisition", JSONObject{{"action", "stop"}})["isError"].to_bool(true));
    const auto log = gateway.call("mne_observe", JSONObject{{"action", "events"}, {"detail", "full"}});
    MNE_VERIFY((*window)->call("scan.quit"));
    MNE_TRY_VERIFY_WITH_TIMEOUT(!process_running(pid), 30000);
    MNE_COMPARE(gateway.finish(), 0);

    // A stream without a stimulus channel carries triggers on the device event clock.
    MNE_VERIFY2(std::ranges::any_of(log["structuredContent"]["result"]["events"].to_array(), [&](const auto& event) {
                    return event["kind"].to_string() == "trigger" && event["sample"].to_integer(-1) == sample && event["data"]["code"].to_integer() == 77;
                }),
                text_of(log).c_str());
    const auto raw = read_raw(path_from_utf8(stopped["structuredContent"]["result"]["file"].to_std_string()));
    MNE_VERIFY(raw.has_value());
    MNE_COMPARE(raw->info.sfreq, 200.0F);
    // The FIFF recorder creates STI 101 for a stream without a stimulus channel.
    // Five milliseconds correspond to one sample at 200 Hz.
    MNE_COMPARE(raw->info.nchan, 3);
    MNE_COMPARE(raw->info.ch_names.back(), std::string("STI 101"));
    MNE_VERIFY(sample > raw->first_samp && sample < raw->last_samp);
    Matrix<double> trigger(3, 3);
    MNE_VERIFY(raw->read_samples(trigger.view(), static_cast<std::size_t>(sample - raw->first_samp - 1)));
    MNE_COMPARE((trigger[2, 0]), 0.0);
    MNE_COMPARE((trigger[2, 1]), 77.0);
    MNE_COMPARE((trigger[2, 2]), 0.0);
    MNE_COMPARE(std::ranges::count(raw->annotations, "event 77", &Annotation::description), 1);
    const auto annotation = std::ranges::find(raw->annotations, "event 77", &Annotation::description);
    MNE_COMPARE(std::llround(annotation->onset * raw->info.sfreq), sample);
    MNE_COMPARE(std::llround(annotation->duration * raw->info.sfreq), 1LL);
    // Compare 0.5 s of alpha against 0.5 s after gain zero. The first stored sample
    // need not be the first acquired sample.
    Matrix<double> before(3, 100);
    Matrix<double> after(3, 100);
    MNE_VERIFY(raw->read_samples(before.view(), 0));
    MNE_VERIFY(raw->read_samples(after.view(), static_cast<std::size_t>(raw->last_samp - raw->first_samp + 1 - 100)));
    double peak = 0.0;
    for (std::size_t i = 0; i < 100; ++i) {
        peak = std::max(peak, std::abs(before[0, i]));
        MNE_COMPARE((after[0, i]), 0.0);
        MNE_COMPARE((after[1, i]), 0.0);
    }
    // An 8 µV sine wave at 10 Hz sampled at 200 Hz, with slowly drifting phase.
    MNE_VERIFY(peak > 7.8e-6 && peak < 8.001e-6);
}

//=============================================================================================================

void TestMneMcp::agentControlsTheScanService()
{
    if (!std::filesystem::exists(executable("mne_scan"))) {
        MNE_SKIP("mne_scan is not built");
    }
    const std::filesystem::path raw = resources() / "data" / "mne-cpp-test-data" / "MEG" / "sample" / "sample_audvis_trunc_raw.fif";
    std::error_code error;
    if (!std::filesystem::is_regular_file(raw, error)) {
        MNE_SKIP("mne-cpp-test-data is missing");
    }
    const std::filesystem::path output = std::filesystem::path(m_dir.path()) / "recordings";
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--poll", "100"}));
    std::ignore = gateway.send("subscriptions/listen", JSONObject{{"notifications", JSONObject{{"toolsListChanged", true}}}});
    MNE_VERIFY(!gateway.notification("notifications/subscriptions/acknowledged").empty());

    // The agent starts the acquisition service and finds it
    const JSONObject launched = gateway.call("mne_instances", JSONObject{{"action", "launch"}, {"output", output.string()}});
    MNE_VERIFY2(!launched["isError"].to_bool(true), text_of(launched).c_str());
    const std::string id = launched["structuredContent"]["result"]["instance"]["id"].to_std_string();
    MNE_VERIFY(id.starts_with("mne_scan-"));
    const std::int64_t pid = launched["structuredContent"]["result"]["instance"]["pid"].to_integer();

    // The tools now come from MNE Scan's registry
    const JSONArray tools = gateway.request("tools/list")["result"]["tools"].to_array();
    MNE_VERIFY(tool_named(tools, "mne_acquisition")["inputSchema"]["properties"]["action"]["enum"].to_array().contains(JSONValue("record_start")));
    MNE_VERIFY(tool_named(tools, "mne_setup")["description"].to_string().find("setup.load") != std::string::npos);
    // A parameter of several actions keeps what each says about it
    const std::string fileDescription = tool_named(tools, "mne_setup")["inputSchema"]["properties"]["file"]["description"].to_std_string();
    MNE_VERIFY2(fileDescription.find("load: ") != std::string::npos && fileDescription.find("save: ") != std::string::npos, fileDescription.c_str());
    MNE_COMPARE(tool_named(tools, "mne_observe")["annotations"]["readOnlyHint"].to_bool(false), true);
    MNE_VERIFY(!gateway.notification("notifications/tools/list_changed").empty());

    // Observing is allowed, acting is not
    MNE_COMPARE(gateway.call("mne_observe", JSONObject{{"action", "status"}})["structuredContent"]["result"]["state"].to_std_string(), std::string("idle"));
    const std::string setup = (resources() / "mne_scan" / "setups" / "mna_scan_auditory.mna").string();
    const std::string uri = "fiff://" + std::filesystem::absolute(raw).lexically_normal().generic_string() + "?realtime=1&loop=1";
    const JSONObject load{{"action", "load"}, {"file", setup}, {"uri", uri}};
    MNE_COMPARE(error_code(gateway.call("mne_setup", load)), std::string("forbidden"));

    // The operator, e.g. the MNE Scan window, grants agents to act in this session
    const std::vector<ApplicationInstance> services = find_instances("mne_scan");
    const auto service = std::ranges::find(services, pid, &ApplicationInstance::pid);
    MNE_VERIFY(service != services.end());
    auto window = ControlClient::connect(*service, "window", ControlClientKind::Operator);
    MNE_VERIFY2(window, window ? "" : window.error().message.c_str());
    MNE_VERIFY((*window)->call("control.grant"));

    const JSONObject loaded = gateway.call("mne_setup", load);
    MNE_VERIFY2(!loaded["isError"].to_bool(true), text_of(loaded).c_str());
    const auto started = gateway.call("mne_acquisition", JSONObject{{"action", "start"}});
    MNE_VERIFY(!started["isError"].to_bool(true));
    const JSONObject recording = gateway.call("mne_acquisition", JSONObject{{"action", "record_start"}, {"file", "agent_raw.fif"}});
    MNE_VERIFY2(!recording["isError"].to_bool(true), text_of(recording).c_str());
    const JSONObject recorded = gateway.call("mne_observe", JSONObject{{"action", "wait"}, {"field", "recording.samples"}, {"at_least", 600}, {"timeout", 120}});
    MNE_VERIFY2(recorded["structuredContent"]["result"]["met"].to_bool(false), text_of(recorded).c_str());
    const JSONObject changed = gateway.call("mne_pipeline", JSONObject{{"action", "set"}, {"node", "filter"}, {"parameter", "h_freq"}, {"value", 30.0}});
    MNE_VERIFY2(!changed["isError"].to_bool(true), text_of(changed).c_str());
    JSONObject poll{{"name", "scan.event"}, {"arguments", JSONObject{{"instance", id}}}};
    const auto initial = gateway.request("events/poll", poll)["result"].to_object();
    MNE_VERIFY(initial["cursor"].is_string() && initial["events"].to_array().empty());
    poll.insert("cursor", initial["cursor"]);
    const auto marker = gateway.call("mne_acquisition", JSONObject{{"action", "annotate"}, {"label", "agent marker"}});
    MNE_VERIFY(!marker["isError"].to_bool(true));
    const auto delivery = gateway.request("events/poll", poll)["result"].to_object();
    MNE_VERIFY(!delivery["truncated"].to_bool(true));
    const auto added = marker["structuredContent"]["result"].to_object();
    MNE_VERIFY(added["sample"].to_integer(-1) >= 0);
    MNE_COMPARE(std::ranges::count_if(delivery["events"].to_array(), [&](const JSONValue& event) {
                    const auto data = event["data"].to_object();
                    return data["kind"].to_string() == "marker" && data["sample"] == added["sample"] && data["sequence"] == added["sequence"] &&
                        event["timestamp"] == added["time"] && !data.contains("text") && !data.contains("data");
                }),
                1);
    MNE_COMPARE(gateway.call("mne_pipeline", JSONObject{{"action", "get"}, {"node", "filter"}, {"parameter", "h_freq"}})["structuredContent"]["result"]["value"].to_double(), 30.0);
    // Results come as summaries, never as data
    MNE_VERIFY(gateway.call("mne_observe", JSONObject{{"action", "results"}})["structuredContent"]["result"].to_object().contains("average"));
    const JSONObject evoked = gateway.call("mne_observe", JSONObject{{"action", "result"}, {"node", "average"}, {"name", "evoked"}});
    MNE_COMPARE(evoked["structuredContent"]["command"].to_std_string(), std::string("observe.result"));
    MNE_VERIFY(!evoked["structuredContent"]["result"].to_object().contains("data"));
    const JSONObject stopped = gateway.call("mne_acquisition", JSONObject{{"action", "record_stop"}});
    MNE_VERIFY2(!stopped["isError"].to_bool(true), text_of(stopped).c_str());
    const std::string recordedFile = stopped["structuredContent"]["result"]["file"].to_std_string();
    MNE_VERIFY(!gateway.call("mne_acquisition", JSONObject{{"action", "stop"}})["isError"].to_bool(true));

    // Every change the agent made is annotated in the recording, with the agent's name
    FIFFStream stream(path_from_utf8(recordedFile).u16string());
    MNE_VERIFY(stream.open());
    Annotations annotations;
    fiff_int_t origin[2] = {0, 0};
    MNE_VERIFY(stream.read_annotations(stream.dirtree(), annotations, origin));
    MNE_VERIFY(annotated(annotations, "agent 'mne mcp': recording.start"));
    MNE_COMPARE(std::ranges::count_if(annotations, [](const Annotation& note) {
                    return note.description.contains("agent 'mne mcp': recording.stop") && note.description.contains("trace ");
                }),
                1);
    MNE_VERIFY(annotated(annotations, "agent 'mne mcp': pipeline/filter/h_freq"));
    const auto matches = [](const Annotation& note, const JSONObject& reply) {
        const auto trace = reply["structuredContent"]["control_trace"].to_object();
        for (const char* key : {"client_id", "trace_id"}) {
            const auto found = note.extras.find(key);
            if (found == note.extras.end() || !std::holds_alternative<std::int64_t>(found->second) ||
                trace[key].to_integer() <= 0 || std::get<std::int64_t>(found->second) != trace[key].to_integer()) {
                return false;
            }
        }
        return true;
    };
    const auto receipt = [&](const Annotation& note, const JSONObject& reply, std::string_view command) {
        const auto before = note.extras.find("before_recording");
        return note.description.contains(command) && note.description.contains("[before recording]") && !note.description.contains(uri) && note.duration == 0 && before != note.extras.end() && before->second == Annotation::Extras::mapped_type{std::int64_t{1}} && matches(note, reply);
    };
    MNE_COMPARE(std::ranges::count_if(annotations, [&](const Annotation& note) { return receipt(note, loaded, "setup.load"); }), 1);
    MNE_COMPARE(std::ranges::count_if(annotations, [&](const Annotation& note) { return receipt(note, started, "scan.start"); }), 1);
    MNE_VERIFY(std::ranges::any_of(annotations, [&](const Annotation& note) { return note.description.contains("pipeline/filter/h_freq") && matches(note, changed); }));
    MNE_VERIFY(std::ranges::any_of(annotations, [&](const Annotation& note) { return note.description.contains("agent marker") && matches(note, marker); }));
    MNE_COMPARE(std::ranges::count(annotations, "agent marker [agent 'mne mcp': marker.add]", &Annotation::description), 1);
    MNE_COMPARE(std::ranges::count_if(annotations, [](const Annotation& note) { return note.description.find("agent marker") != std::string::npos; }), 1);

    // The operator ends the service; the gateway notices
    MNE_VERIFY((*window)->call("scan.quit"));
    MNE_TRY_VERIFY_WITH_TIMEOUT(!process_running(pid), 30000);
    MNE_TRY_VERIFY_WITH_TIMEOUT(gateway.call("mne_instances", JSONObject{{"action", "list"}})["structuredContent"]["result"]["instances"].to_array().empty(), 20000);
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::describesItselfAndOffersTheTools()
{
    // The gateway describes itself like every tool
    const ToolRun described = run_tool({"--describe-json"});
    MNE_COMPARE(described.exit_code, 0);
    const JSONObject self = JSONDocument::from_json(described.out).object();
    MNE_COMPARE(self["schema"].to_std_string(), std::string("mne-cpp.tool-description/1"));
    MNE_COMPARE(self["name"].to_std_string(), std::string("mne_mcp"));
    MNE_COMPARE(self["input_schema"]["properties"]["write-root"]["type"].to_std_string(), std::string("array"));

    const std::filesystem::path sample = resources() / "data" / "mne-cpp-test-data" / "MEG" / "sample";
    const std::filesystem::path raw = sample / "sample_audvis_trunc_raw.fif";
    const std::filesystem::path evoked = sample / "sample_audvis-ave.fif";
    std::error_code error;
    if (!std::filesystem::is_regular_file(raw, error) || !std::filesystem::is_regular_file(evoked, error)) {
        MNE_SKIP("mne-cpp-test-data is missing");
    }
    // The tools next to the gateway, as its manifest lists them, read within the read root
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-apps", "--read-root", sample.string()}, true));
    const JSONArray tools = gateway.request("tools/list")["result"]["tools"].to_array();
    const JSONObject listProj = tool_named(tools, "mne_tool_list_proj");
    MNE_VERIFY2(!listProj.empty(), "mne_list_proj is offered as mne_tool_list_proj");
    MNE_COMPARE(listProj["inputSchema"]["properties"]["meas"]["x-path"].to_std_string(), std::string("input"));
    MNE_VERIFY(listProj["inputSchema"]["required"].to_array().contains(JSONValue("meas")));
    MNE_VERIFY(!listProj["inputSchema"]["properties"].to_object().contains("json"));
    MNE_COMPARE(listProj["annotations"]["readOnlyHint"].to_bool(false), true);
    MNE_COMPARE(listProj["annotations"]["destructiveHint"].to_bool(true), false);
    MNE_VERIFY(listProj["outputSchema"]["properties"]["result"]["properties"].to_object().contains("projectors"));
    MNE_VERIFY(!tool_named(tools, "mne_tool_evoked_data_summary").empty());
    MNE_VERIFY(!tool_named(tools, "mne_tool_show_fiff").empty());
    // Tools that write may destroy; acquisition, servers and the gateway itself are not offered
    if (const JSONObject sensors = tool_named(tools, "mne_tool_sensor_locations"); !sensors.empty()) {
        MNE_COMPARE(sensors["annotations"]["destructiveHint"].to_bool(false), true);
    }
    MNE_VERIFY(tool_named(tools, "mne_tool_acq").empty());
    MNE_VERIFY(tool_named(tools, "mne_tool_rt_server").empty());
    MNE_VERIFY(tool_named(tools, "mne_tool_mcp").empty());

    // mne_list_proj: the projectors as MNE-Python reads them (mne.io.read_info: three PCA vectors over the 102
    // magnetometers and the average EEG reference over the 60 EEG channels)
    const JSONObject projectors = gateway.call("mne_tool_list_proj", JSONObject{{"meas", raw.string()}});
    MNE_VERIFY2(!projectors["isError"].to_bool(true), text_of(projectors).c_str());
    const JSONObject listed = projectors["structuredContent"]["result"].to_object();
    MNE_COMPARE(listed["channels"].to_integer(), std::int64_t{376});
    MNE_COMPARE(listed["projectors"].to_array().size(), std::size_t{4});
    MNE_COMPARE(listed["projectors"][0]["description"].to_std_string(), std::string("PCA-v1"));
    MNE_COMPARE(listed["projectors"][0]["vectors"].to_integer(), std::int64_t{1});
    MNE_COMPARE(listed["projectors"][0]["channels"].to_integer(), std::int64_t{102});
    MNE_COMPARE(listed["projectors"][3]["kind"].to_integer(), std::int64_t{10});
    MNE_COMPARE(listed["projectors"][3]["channels"].to_integer(), std::int64_t{60});
    MNE_COMPARE(projectors["structuredContent"]["exit_code"].to_integer(), std::int64_t{0});

    // mne_evoked_data_summary: the sets as mne.read_evokeds() reads them
    const JSONObject summary = gateway.call("mne_tool_evoked_data_summary", JSONObject{{"meas", evoked.string()}});
    MNE_VERIFY2(!summary["isError"].to_bool(true), text_of(summary).c_str());
    const JSONArray sets = summary["structuredContent"]["result"]["sets"].to_array();
    MNE_COMPARE(sets.size(), std::size_t{4});
    const std::vector<std::int64_t> naves{55, 61, 67, 58};
    for (std::size_t i = 0; i < sets.size(); ++i) {
        MNE_COMPARE(sets[i]["nave"].to_integer(), naves[i]);
        MNE_COMPARE(sets[i]["samples"].to_integer(), std::int64_t{421});
        MNE_VERIFY(std::abs(sets[i]["sfreq"].to_double() - 600.614990234375) < 1e-3);
        MNE_VERIFY(std::abs(sets[i]["tmin"].to_double() + 0.1998) < 1e-3);
        MNE_COMPARE(sets[i]["channel_types"]["MEG_GRAD"].to_integer(), std::int64_t{204});
        MNE_COMPARE(sets[i]["channel_types"]["MEG_MAG"].to_integer(), std::int64_t{102});
        MNE_COMPARE(sets[i]["channel_types"]["EEG"].to_integer(), std::int64_t{60});
        MNE_COMPARE(sets[i]["channel_types"]["STIM"].to_integer(), std::int64_t{9});
        MNE_COMPARE(sets[i]["channel_types"]["EOG"].to_integer(), std::int64_t{1});
    }
    MNE_COMPARE(sets[0]["comment"].to_std_string(), std::string("Left Auditory"));

    // mne_show_fiff: the block tree of the file
    const JSONObject contents = gateway.call("mne_tool_show_fiff", JSONObject{{"in", evoked.string()}, {"blocks", true}});
    MNE_VERIFY2(!contents["isError"].to_bool(true), text_of(contents).c_str());
    MNE_VERIFY(contents["structuredContent"]["result"]["entries"].to_integer() > 0);
    MNE_VERIFY(!contents["structuredContent"]["result"]["blocks"].to_array().empty());

    // Arguments are checked against the tool's input schema before it runs
    MNE_COMPARE(gateway.call("mne_tool_list_proj", JSONObject{{"meas", 5}})["structuredContent"]["error"]["code"].to_std_string(), std::string("invalid_params"));
    MNE_COMPARE(gateway.call("mne_tool_list_proj", JSONObject{{"nothing", 1}})["structuredContent"]["error"]["code"].to_std_string(), std::string("invalid_params"));
    // A file the tool cannot read is the tool's structured error
    const JSONObject missing = gateway.call("mne_tool_list_proj", JSONObject{{"meas", (sample / "missing_raw.fif").string()}});
    MNE_COMPARE(missing["isError"].to_bool(false), true);
    MNE_VERIFY(!missing["structuredContent"]["error"]["code"].to_string().empty());
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::refusesToolsWithoutConsent()
{
    if (!std::filesystem::exists(fake_tool())) {
        MNE_SKIP("mne_mcp_fake_tool is not built");
    }
    mne::TemporaryDirectory writable;
    mne::TemporaryDirectory elsewhere;
    MNE_VERIFY(writable.is_valid() && elsewhere.is_valid());
    const std::filesystem::path outside = elsewhere.path() / "data.bin";
    {
        std::ofstream file(outside, std::ios::binary);
        file << "1234";
    }
    const std::string tool = fake_tool().string();

    // Without a write root no tool that writes runs
    Gateway readOnly;
    MNE_VERIFY(readOnly.start({"--no-apps", "--no-tools", "--tool", tool, "--read-root", mne::utf8_from_path(m_dir.path())}, true));
    const JSONObject fake = tool_named(readOnly.request("tools/list")["result"]["tools"].to_array(), "mne_tool_mcp_fake_tool");
    MNE_VERIFY(!fake.empty());
    MNE_COMPARE(fake["annotations"]["destructiveHint"].to_bool(false), true);
    MNE_COMPARE(fake["inputSchema"]["properties"]["out"]["x-path"].to_std_string(), std::string("output"));
    MNE_COMPARE(fake["inputSchema"]["properties"]["label"]["x-positional"].to_integer(-1), std::int64_t{0});
    MNE_VERIFY(fake["description"].to_string().find("--write-root") != std::string::npos);
    const JSONObject refused = readOnly.call("mne_tool_mcp_fake_tool", JSONObject{{"steps", 1}});
    MNE_COMPARE(refused["isError"].to_bool(false), true);
    MNE_COMPARE(refused["structuredContent"]["error"]["code"].to_std_string(), std::string("forbidden"));
    MNE_VERIFY(refused["content"][0]["text"].to_string().find("--write-root") != std::string::npos);
    // Only the user accepts a licence (D53)
    const JSONObject licence = readOnly.call("mne_tool_mcp_fake_tool", JSONObject{{"accept-license", "tribe-v2"}});
    MNE_COMPARE(licence["structuredContent"]["error"]["code"].to_std_string(), std::string("forbidden"));
    MNE_VERIFY(licence["structuredContent"]["error"]["message"].to_string().find("licence") != std::string::npos);
    MNE_COMPARE(readOnly.finish(), 0);

    // With a write root: outputs within it, inputs within the read roots
    Gateway granted;
    MNE_VERIFY(granted.start({"--no-apps", "--no-tools", "--tool", tool, "--read-root", mne::utf8_from_path(m_dir.path()), "--write-root", mne::utf8_from_path(writable.path())}, true));
    const std::filesystem::path written = writable.path() / "steps.txt";
    const JSONObject ran = granted.call("mne_tool_mcp_fake_tool", JSONObject{{"steps", 2}, {"delay", 0}, {"out", written.string()}, {"label", "-dashed"}});
    MNE_VERIFY2(!ran["isError"].to_bool(true), text_of(ran).c_str());
    MNE_COMPARE(ran["structuredContent"]["result"]["steps"].to_integer(), std::int64_t{2});
    MNE_COMPARE(ran["structuredContent"]["result"]["label"].to_std_string(), std::string("-dashed"));
    // A repeated option takes an array
    MNE_COMPARE(granted.call("mne_tool_mcp_fake_tool", JSONObject{{"delay", 0}, {"weight", JSONArray{0.25, 1, 2.5}}})["structuredContent"]["result"]["weights"].to_double(), 3.75);
    std::ifstream content(written);
    std::string line;
    std::getline(content, line);
    MNE_COMPARE(line, std::string("steps 2"));
    // A relative output lands in the write root, where the tool runs
    MNE_VERIFY(!granted.call("mne_tool_mcp_fake_tool", JSONObject{{"delay", 0}, {"out", "relative.txt"}})["isError"].to_bool(true));
    MNE_VERIFY(std::filesystem::exists(writable.path() / "relative.txt"));
    const std::filesystem::path notWritable = m_dir.path() / "not_here.txt";
    const JSONObject outsideWrite = granted.call("mne_tool_mcp_fake_tool", JSONObject{{"delay", 0}, {"out", notWritable.string()}});
    MNE_COMPARE(outsideWrite["structuredContent"]["error"]["code"].to_std_string(), std::string("forbidden"));
    MNE_VERIFY(!std::filesystem::exists(notWritable));
    const auto nulName = written.string() + '\0' + "ignored";
    MNE_COMPARE(error_code(granted.call("mne_tool_mcp_fake_tool", JSONObject{{"out", nulName}, {"delay", 0}})), std::string("invalid_params"));
    MNE_COMPARE(error_code(granted.call("mne_tool_mcp_fake_tool", JSONObject{{"out", ""}})), std::string("forbidden"));
    // A dangling symbolic link can refer to a target that does not exist until the tool writes it.
    const auto link = writable.path() / "linked.txt";
    const auto destination = elsewhere.path() / "other.txt";
    std::error_code linkError;
    std::filesystem::create_symlink(destination, link, linkError);
    if (!linkError) {
        MNE_COMPARE(error_code(granted.call("mne_tool_mcp_fake_tool", JSONObject{{"out", link.string()}, {"delay", 0}})), std::string("forbidden"));
        MNE_VERIFY(!std::filesystem::exists(destination));
    }
    const JSONObject outsideRead = granted.call("mne_tool_mcp_fake_tool", JSONObject{{"delay", 0}, {"in", outside.string()}});
    MNE_COMPARE(outsideRead["structuredContent"]["error"]["code"].to_std_string(), std::string("forbidden"));
    MNE_COMPARE(granted.call("mne_tool_mcp_fake_tool", JSONObject{{"steps", 0}})["structuredContent"]["error"]["code"].to_std_string(), std::string("invalid_params"));
    MNE_COMPARE(granted.call("mne_tool_mcp_fake_tool", JSONObject{{"mode", "sometimes"}})["structuredContent"]["error"]["code"].to_std_string(), std::string("invalid_params"));
    // A zero exit code alone is insufficient. Neither a partial object nor one of several lines is the result.
    for (const char* mode : {"empty", "mixed", "multiple", "incomplete", "wrong_type"}) {
        const auto invalid = granted.call("mne_tool_mcp_fake_tool", JSONObject{{"mode", mode}, {"delay", 0}});
        MNE_VERIFY2(invalid["isError"].to_bool(false), mode);
        const auto envelope = invalid["structuredContent"].to_object();
        MNE_COMPARE(envelope["exit_code"].to_integer(-1), std::int64_t{0});
        MNE_VERIFY(!envelope.contains("result"));
        MNE_COMPARE(envelope["error"]["code"].to_std_string(), std::string("invalid_result"));
        MNE_VERIFY(!envelope["error"]["hint"].to_string().empty());
    }
    // A comparison that reports a difference keeps its valid result and the nonzero exit code.
    const auto difference = granted.call("mne_tool_mcp_fake_tool", JSONObject{{"mode", "difference"}});
    MNE_VERIFY(difference["isError"].to_bool(false));
    MNE_COMPARE(difference["structuredContent"]["exit_code"].to_integer(), std::int64_t{1});
    MNE_COMPARE(difference["structuredContent"]["result"]["steps"].to_integer(), std::int64_t{3});
    // A tool that fails reports its structured error and exit code
    const JSONObject failed = granted.call("mne_tool_mcp_fake_tool", JSONObject{{"mode", "fail"}});
    MNE_COMPARE(failed["isError"].to_bool(false), true);
    MNE_COMPARE(failed["structuredContent"]["exit_code"].to_integer(), std::int64_t{2});
    MNE_COMPARE(failed["structuredContent"]["error"]["code"].to_std_string(), std::string("io"));
    MNE_VERIFY(failed["content"][0]["text"].to_string().find("--mode succeed") != std::string::npos);
    MNE_COMPARE(granted.finish(), 0);

    // A crash, a hanging tool and a flood of messages are told apart, and the client gets a bounded, valid text
    Gateway limited;
    MNE_VERIFY(limited.start({"--no-apps", "--no-tools", "--tool", tool, "--write-root", mne::utf8_from_path(writable.path()), "--tool-timeout", "3"}, true));
    MNE_COMPARE(error_code(limited.call("mne_tool_mcp_fake_tool", JSONObject{{"mode", "crash"}})), std::string("crashed"));
    MNE_COMPARE(error_code(limited.call("mne_tool_mcp_fake_tool", JSONObject{{"steps", 1}, {"delay", 30000}})), std::string("timeout"));
    const JSONObject verbose = limited.call("mne_tool_mcp_fake_tool", JSONObject{{"mode", "verbose"}, {"delay", 0}});
    MNE_VERIFY(!verbose["isError"].to_bool(true) && verbose["structuredContent"]["truncated"].to_bool());
    const std::string kept = verbose["structuredContent"]["stderr"].to_std_string();
    MNE_COMPARE(kept.size(), std::size_t{1 + 2 * 9999} + std::string("\n…").size());
    MNE_VERIFY(kept.ends_with("ä\n…"));
    MNE_COMPARE(limited.finish(), 0);

    // In-place FIFF edits and subject-tree outputs need a write grant even though they also read input data.
    const auto rename = executable("mne_rename_channels");
    const auto setup = executable("mne_setup_mri");
    if (std::filesystem::exists(rename) && std::filesystem::exists(setup)) {
        Gateway editing;
        MNE_VERIFY(editing.start({"--no-apps", "--no-tools", "--tool", utf8_from_path(rename), "--tool", utf8_from_path(setup),
                                  "--read-root", utf8_from_path(elsewhere.path()), "--write-root", utf8_from_path(writable.path())},
                                 true));
        const auto offered = editing.request("tools/list")["result"]["tools"].to_array();
        const auto input = tool_named(offered, "mne_tool_setup_mri")["inputSchema"].to_object();
        MNE_VERIFY(input["required"].to_array().contains(JSONValue("subject")));
        MNE_VERIFY(input["required"].to_array().contains(JSONValue("subjects-dir")));
        MNE_COMPARE(error_code(editing.call("mne_tool_rename_channels", JSONObject{{"fif", outside.string()}, {"alias", outside.string()}})), std::string("forbidden"));
        MNE_COMPARE(error_code(editing.call("mne_tool_setup_mri", JSONObject{{"subject", "sample"}})), std::string("invalid_params"));
        MNE_COMPARE(error_code(editing.call("mne_tool_setup_mri", JSONObject{{"subject", "sample"}, {"subjects-dir", elsewhere.path().string()}})), std::string("forbidden"));
        MNE_COMPARE(error_code(editing.call("mne_tool_setup_mri", JSONObject{{"subject", "sample"}, {"subjects-dir", writable.path().string()}, {"mri", JSONArray{outside.string()}}})), std::string("forbidden"));
        MNE_COMPARE(editing.finish(), 0);
    }
}

//=============================================================================================================

void TestMneMcp::keepsSubjectToolsInsideTheGrant()
{
    namespace fs = std::filesystem;
    const auto setup = executable("mne_setup_mri");
    const auto watershed = executable("mne_watershed_bem");
    if (!fs::exists(setup) || !fs::exists(watershed)) {
        MNE_SKIP("mne_setup_mri and mne_watershed_bem are not built");
    }
    mne::TemporaryDirectory granted;
    mne::TemporaryDirectory elsewhere;
    MNE_VERIFY(granted.is_valid() && elsewhere.is_valid());
    const auto subjects = granted.path() / "subjects";
    const auto sample = subjects / "sample";
    MNE_VERIFY(fs::create_directories(sample / "mri") && fs::create_directories(subjects / "other"));

    // Only the folder of one subject is granted
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-apps", "--no-tools", "--tool", utf8_from_path(setup), "--tool", utf8_from_path(watershed), "--write-root", utf8_from_path(sample)}, true));
    const auto code = [&](const char* tool, const std::string& subject, JSONObject more = {}) {
        more.insert("subject", subject);
        more.insert("subjects-dir", utf8_from_path(subjects));
        return error_code(gateway.call(tool, more));
    };
    // The tool itself finds no MRI there, so the call passed the permission check
    MNE_COMPARE(code("mne_tool_setup_mri", "sample"), std::string("mri"));
    MNE_COMPARE(code("mne_tool_setup_mri", "sample", JSONObject{{"mri", JSONArray{"T1.mgz"}}}), std::string("mri"));
    for (const char* tool : {"mne_tool_setup_mri", "mne_tool_watershed_bem"}) {
        MNE_COMPARE(code(tool, "other"), std::string("forbidden"));
        for (const char* name : {"", ".", "..", "../other", "sample/../other", "C:other"}) {
            MNE_VERIFY2(code(tool, name) == "invalid_params", name);
        }
    }
    MNE_COMPARE(code("mne_tool_setup_mri", "sample", JSONObject{{"mri", JSONArray{utf8_from_path(elsewhere.path() / "T1.mgz")}}}), std::string("forbidden"));

    // A linked folder inside the granted subject must not lead the output out of it
    std::error_code error;
    fs::create_directory_symlink(elsewhere.path(), sample / "mri" / "T1-neuromag", error);
    if (error) {
        MNE_COMPARE(gateway.finish(), 0);
        MNE_SKIP("this account cannot create symbolic links");
    }
    MNE_COMPARE(code("mne_tool_setup_mri", "sample", JSONObject{{"mri", JSONArray{"T1.mgz"}}}), std::string("forbidden"));
    fs::create_directory_symlink(elsewhere.path(), sample / "bem", error);
    MNE_VERIFY(!error);
    MNE_COMPARE(code("mne_tool_watershed_bem", "sample"), std::string("forbidden"));
    MNE_VERIFY(fs::remove_all(sample / "mri") > 0);
    fs::create_directory_symlink(elsewhere.path(), sample / "mri", error);
    MNE_VERIFY(!error);
    MNE_COMPARE(code("mne_tool_setup_mri", "sample"), std::string("forbidden"));
    MNE_VERIFY(fs::is_empty(elsewhere.path()));
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::runsBatchesWithIndividualPermissions()
{
    if (!std::filesystem::exists(fake_tool())) {
        MNE_SKIP("mne_mcp_fake_tool is not built");
    }
    const TemporaryDirectory writable;
    const TemporaryDirectory other;
    MNE_VERIFY(writable.is_valid() && other.is_valid());
    const auto first = writable.file_path("first.txt");
    const auto last = writable.file_path("last.txt");
    const auto item = [](const JSONObject& arguments) {
        return JSONObject{{"name", "mne_tool_mcp_fake_tool"}, {"arguments", arguments}};
    };
    const auto write = item(JSONObject{{"steps", 2}, {"delay", 10}, {"out", utf8_from_path(first)}});
    const auto read = item(JSONObject{{"steps", 1}, {"delay", 10}, {"in", utf8_from_path(first)}});
    const auto skipped = item(JSONObject{{"steps", 1}, {"delay", 0}, {"out", utf8_from_path(last)}});
    Gateway observer;
    MNE_VERIFY(observer.start({"--no-apps", "--no-tools", "--tool", fake_tool().string()}, true));
    MNE_COMPARE(error_code(observer.call("mne_batch", JSONObject{{"items", JSONArray{write}}})), std::string("forbidden"));
    MNE_COMPARE(observer.finish(), 0);

    const auto secondRoot = other.file_path("second");
    MNE_VERIFY(std::filesystem::create_directory(secondRoot));
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-apps", "--no-tools", "--tool", fake_tool().string(), "--write-root", utf8_from_path(writable.path()), "--write-root", utf8_from_path(secondRoot)}, true));
    const auto description = tool_named(gateway.request("tools/list")["result"]["tools"].to_array(), "mne_batch");
    MNE_VERIFY(description["annotations"]["destructiveHint"].to_bool(false));
    const auto run = [&](const JSONArray& items) {
        return gateway.call("mne_batch", JSONObject{{"items", items}});
    };
    MNE_COMPARE(error_code(run(JSONArray{})), std::string("invalid_params"));
    MNE_COMPARE(error_code(run(JSONArray{write, JSONObject{{"name", "mne_batch"}, {"arguments", JSONObject{}}}})), std::string("unknown_tool"));
    MNE_COMPARE(error_code(run(JSONArray{write, item(JSONObject{{"accept-license", "tribe-v2"}})})), std::string("forbidden"));
    MNE_COMPARE(error_code(run(JSONArray{write, item(JSONObject{{"delay", "slow"}})})), std::string("invalid_params"));
    const auto denied = run(JSONArray{write, item(JSONObject{{"out", utf8_from_path(other.file_path("outside.txt"))}})});
    MNE_COMPARE(error_code(denied), std::string("forbidden"));
    MNE_COMPARE(denied["structuredContent"]["error"]["phase"].to_std_string(), std::string("validate"));
    MNE_COMPARE(denied["structuredContent"]["error"]["index"].to_integer(), std::int64_t{1});
    MNE_VERIFY(!std::filesystem::exists(first) && !std::filesystem::exists(other.file_path("outside.txt")));

    // A runtime error leaves a useful receipt for the successful prefix, then stops.
    const auto failed = run(JSONArray{write, item(JSONObject{{"mode", "incomplete"}}), skipped});
    MNE_COMPARE(error_code(failed), std::string("invalid_result"));
    MNE_COMPARE(failed["structuredContent"]["error"]["phase"].to_std_string(), std::string("execute"));
    MNE_COMPARE(failed["structuredContent"]["result"]["completed"].to_integer(), std::int64_t{1});
    MNE_COMPARE(failed["structuredContent"]["result"]["items"][0]["result"]["steps"].to_integer(), std::int64_t{2});
    MNE_VERIFY(std::filesystem::exists(first) && !std::filesystem::exists(last));
    std::filesystem::remove(first);

    JSONObject tasksMeta = modern_meta();
    tasksMeta.insert("io.modelcontextprotocol/clientCapabilities", JSONObject{{"extensions", JSONObject{{"io.modelcontextprotocol/tasks", JSONObject()}}}});
    const auto start = [&](const JSONArray& items) {
        return gateway.request("tools/call", JSONObject{{"name", "mne_batch"}, {"arguments", JSONObject{{"items", items}}}, {"_meta", tasksMeta}})["result"]["taskId"].to_std_string();
    };
    const auto id = start(JSONArray{write, read});
    MNE_VERIFY(!id.empty());
    JSONObject state;
    MNE_VERIFY(eventually([&] {
        state = gateway.request("tasks/get", JSONObject{{"taskId", id}})["result"].to_object();
        return state["status"].to_string() != "working";
    },
                          30s));
    MNE_COMPARE(state["status"].to_std_string(), std::string("completed"));
    const auto& result = state["result"]["structuredContent"]["result"];
    MNE_COMPARE(result["total"].to_integer(), std::int64_t{2});
    MNE_COMPARE(result["completed"].to_integer(), std::int64_t{2});
    MNE_COMPARE(result["items"][1]["result"]["input_bytes"].to_integer(), static_cast<std::int64_t>(std::filesystem::file_size(first)));

    const auto waited = gateway.send("tools/call", JSONObject{{"name", "mne_batch"}, {"arguments", JSONObject{{"items", JSONArray{write, read}}}}, {"_meta", JSONObject{{"progressToken", "batch"}}}});
    MNE_VERIFY(!gateway.response(waited)["result"]["isError"].to_bool(true));
    double previous = -1;
    for (JSONObject note = gateway.notification("notifications/progress", 1s); !note.empty(); note = gateway.notification("notifications/progress", 1s)) {
        MNE_COMPARE(note["params"]["progressToken"].to_std_string(), std::string("batch"));
        MNE_COMPARE(note["params"]["total"].to_double(), 2.0);
        const double progress = note["params"]["progress"].to_double();
        MNE_VERIFY(progress > previous);
        previous = progress;
    }
    MNE_COMPARE(previous, 2.0);

    // Remove a grant between validation and execution. An unavailable target cannot
    // become a new grant. No write is attempted until the operator restores the root.
    const auto second = item(JSONObject{{"delay", 0}, {"out", utf8_from_path(secondRoot / "receipt.txt")}});
    const auto pending = gateway.send("tools/call", JSONObject{{"name", "mne_batch"}, {"arguments", JSONObject{{"items", JSONArray{item(JSONObject{{"steps", 2}, {"delay", 750}}), second}}}}, {"_meta", JSONObject{{"progressToken", "root"}}}});
    // The gateway reports progress 0 before the first item checks its grants; the item runs once it reports its own
    double running = 0.0;
    while (running <= 0.0) {
        const JSONObject note = gateway.notification("notifications/progress", 10s);
        MNE_VERIFY(!note.empty());
        running = note["params"]["progress"].to_double();
    }
    MNE_VERIFY(running < 1.0);
    const auto held = other.file_path("held");
    std::filesystem::rename(secondRoot, held);
    const auto interrupted = gateway.response(pending)["result"].to_object();
    MNE_COMPARE(error_code(interrupted), std::string("forbidden"));
    MNE_COMPARE(interrupted["structuredContent"]["error"]["index"].to_integer(), std::int64_t{1});
    MNE_COMPARE(interrupted["structuredContent"]["error"]["phase"].to_std_string(), std::string("execute"));
    MNE_VERIFY(!std::filesystem::exists(held / "receipt.txt"));
    std::filesystem::rename(held, secondRoot);
    MNE_VERIFY(!run(JSONArray{second})["isError"].to_bool(true));
    MNE_VERIFY(std::filesystem::is_regular_file(secondRoot / "receipt.txt"));

    const auto cancel = start(JSONArray{read, item(JSONObject{{"steps", 1000}, {"delay", 100}}), skipped});
    MNE_VERIFY(eventually([&] { return gateway.request("tasks/get", JSONObject{{"taskId", cancel}})["result"]["statusMessage"].to_string().contains("Item 2 of 3"); }, 10s));
    const auto cancelling = std::chrono::steady_clock::now();
    MNE_VERIFY(gateway.request("tasks/cancel", JSONObject{{"taskId", cancel}}).contains("result"));
    MNE_COMPARE(gateway.request("tasks/get", JSONObject{{"taskId", cancel}})["result"]["status"].to_std_string(), std::string("cancelled"));
    MNE_COMPARE(gateway.finish(), 0);
    MNE_VERIFY(std::chrono::steady_clock::now() - cancelling < 30s);
    MNE_VERIFY(!std::filesystem::exists(last));
}

//=============================================================================================================

void TestMneMcp::revokesActiveSessions()
{
    if (!std::filesystem::exists(fake_tool())) {
        MNE_SKIP("mne_mcp_fake_tool is not built");
    }
    const auto denied = [](const JSONObject& response) {
        return !response.contains("result") && response["error"]["code"].to_integer() == -32003 &&
            response["error"]["data"]["code"].to_string() == "refused" && response["error"]["data"]["hint"].to_string().contains("reconnect");
    };
    for (const bool managed : {false, true}) {
        TemporaryDirectory folder;
        MNE_VERIFY(folder.is_valid());
        const auto settings = folder.file_path("settings.json");
        const auto policy = folder.file_path("policy.json");
        const auto output = folder.file_path("later.txt");
        MNE_VERIFY(write_text_file(settings, R"({"agents":{"allowed":true}})"));
        ProcessOptions options;
        options.environment = {{"MNE_CPP_SETTINGS_DIR", utf8_from_path(folder.path())}, {"MNE_CPP_POLICY", utf8_from_path(policy)}};
        Gateway gateway;
        MNE_VERIFY(gateway.start({"--no-apps", "--no-tools", "--tool", fake_tool().string(), "--write-root", utf8_from_path(folder.path())},
                                 true, "mne_mcp", options));
        const JSONArray items{JSONObject{{"name", "mne_tool_mcp_fake_tool"}, {"arguments", JSONObject{{"steps", 100}, {"delay", 100}}}},
                              JSONObject{{"name", "mne_tool_mcp_fake_tool"}, {"arguments", JSONObject{{"out", utf8_from_path(output)}}}}};
        auto meta = modern_meta();
        meta.insert("progressToken", "pending");
        if (managed) {
            meta.insert("io.modelcontextprotocol/clientCapabilities", JSONObject{{"extensions", JSONObject{{"io.modelcontextprotocol/tasks", JSONObject()}}}});
        }
        const auto pending = gateway.send("tools/call", JSONObject{{"name", "mne_batch"}, {"arguments", JSONObject{{"items", items}}}, {"_meta", meta}});
        const auto task = managed ? gateway.response(pending)["result"]["taskId"].to_std_string() : std::string();
        MNE_VERIFY(!managed || !task.empty());
        MNE_VERIFY(!gateway.notification("notifications/progress", 10s).empty());
        const auto& file = managed ? policy : settings;
        MNE_VERIFY(write_text_file(file, R"({"agents":{"allowed":false}})"));
        MNE_VERIFY(denied(gateway.request("tools/list")));
        if (!managed) {
            MNE_VERIFY(denied(gateway.response(pending, 5s)));
        }
        MNE_VERIFY(denied(gateway.request("tasks/get", JSONObject{{"taskId", task}})));
        MNE_VERIFY(denied(gateway.request("events/poll", JSONObject{{"name", "scan.event"}})));
        MNE_VERIFY(denied(gateway.request("resources/read", JSONObject{{"uri", "mne://instances"}})));
        MNE_VERIFY(write_text_file(file, R"({"agents":{"allowed":true}})"));
        // A new grant starts a new session. Old tasks and subscriptions never resume.
        MNE_VERIFY(denied(gateway.request("tools/list")));
        MNE_COMPARE(gateway.finish(), 0);
        MNE_VERIFY(!std::filesystem::exists(output));
        Gateway fresh;
        MNE_VERIFY(fresh.start({}, false, "mne_mcp", options));
        MNE_VERIFY(fresh.request("tools/list")["result"]["tools"].is_array());
        MNE_COMPARE(fresh.finish(), 0);
    }
}

//=============================================================================================================

void TestMneMcp::reportsProgressAndServesTasks()
{
    if (!std::filesystem::exists(fake_tool())) {
        MNE_SKIP("mne_mcp_fake_tool is not built");
    }
    mne::TemporaryDirectory writable;
    MNE_VERIFY(writable.is_valid());
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-apps", "--no-tools", "--tool", fake_tool().string(), "--write-root", mne::utf8_from_path(writable.path())}, true));
    MNE_VERIFY(gateway.request("server/discover")["result"]["capabilities"]["extensions"].to_object().contains("io.modelcontextprotocol/tasks"));

    // A client without the Tasks extension waits for the result and hears the progress of its token
    const std::int64_t waited =
        gateway.send("tools/call", JSONObject{{"name", "mne_tool_mcp_fake_tool"}, {"arguments", JSONObject{{"steps", 3}, {"delay", 50}}}, {"_meta", JSONObject{{"progressToken", "p1"}}}});
    const JSONObject answer = gateway.response(waited);
    MNE_COMPARE(answer["result"]["resultType"].to_std_string(), std::string("complete"));
    MNE_COMPARE(answer["result"]["structuredContent"]["result"]["steps"].to_integer(), std::int64_t{3});
    std::vector<double> progress;
    for (JSONObject note = gateway.notification("notifications/progress", 1s); !note.empty(); note = gateway.notification("notifications/progress", 1s)) {
        MNE_COMPARE(note["params"]["progressToken"].to_std_string(), std::string("p1"));
        progress.push_back(note["params"]["progress"].to_double());
    }
    MNE_VERIFY2(progress.size() >= 3, std::format("{} progress notifications", progress.size()).c_str());
    MNE_VERIFY(std::ranges::is_sorted(progress));
    MNE_COMPARE(progress.back(), 1.0);

    // A client with the Tasks extension gets a task at once and polls it
    JSONObject tasksMeta = modern_meta();
    tasksMeta.insert("io.modelcontextprotocol/clientCapabilities", JSONObject{{"extensions", JSONObject{{"io.modelcontextprotocol/tasks", JSONObject()}}}});
    const JSONObject created =
        gateway.request("tools/call", JSONObject{{"name", "mne_tool_mcp_fake_tool"}, {"arguments", JSONObject{{"steps", 5}, {"delay", 100}}}, {"_meta", tasksMeta}})["result"].to_object();
    MNE_COMPARE(created["resultType"].to_std_string(), std::string("task"));
    MNE_COMPARE(created["status"].to_std_string(), std::string("working"));
    MNE_VERIFY(created["pollIntervalMs"].to_integer() > 0);
    MNE_VERIFY(!created["createdAt"].to_string().empty());
    const std::string taskId = created["taskId"].to_std_string();
    JSONObject state;
    MNE_VERIFY(eventually(
        [&] {
            state = gateway.request("tasks/get", JSONObject{{"taskId", taskId}})["result"].to_object();
            return state["status"].to_string() != "working";
        },
        30s));
    MNE_COMPARE(state["status"].to_std_string(), std::string("completed"));
    MNE_COMPARE(state["resultType"].to_std_string(), std::string("complete"));
    MNE_COMPARE(state["result"]["structuredContent"]["result"]["steps"].to_integer(), std::int64_t{5});
    MNE_VERIFY(state["statusMessage"].to_string().find("finished") != std::string::npos);
    MNE_VERIFY(gateway.request("tasks/update", JSONObject{{"taskId", taskId}, {"inputResponses", JSONObject()}}).contains("result"));

    // A long task is cancelled
    const std::string longTask = gateway.request("tools/call", JSONObject{{"name", "mne_tool_mcp_fake_tool"}, {"arguments", JSONObject{{"steps", 1000}, {"delay", 100}}}, {"_meta", tasksMeta}})["result"]["taskId"].to_std_string();
    MNE_VERIFY(eventually([&] { return gateway.request("tasks/get", JSONObject{{"taskId", longTask}})["result"]["statusMessage"].to_string().find("step") != std::string::npos; }, 10s));
    MNE_VERIFY(gateway.request("tasks/cancel", JSONObject{{"taskId", longTask}}).contains("result"));
    MNE_COMPARE(gateway.request("tasks/get", JSONObject{{"taskId", longTask}})["result"]["status"].to_std_string(), std::string("cancelled"));
    MNE_COMPARE(gateway.request("tasks/get", JSONObject{{"taskId", "task-none"}})["error"]["code"].to_integer(), std::int64_t{-32602});
    // Tools that answer at once stay ordinary calls
    MNE_COMPARE(gateway.request("tools/call", JSONObject{{"name", "mne_instances"}, {"arguments", JSONObject{{"action", "list"}}}, {"_meta", tasksMeta}})["result"]["resultType"].to_std_string(),
                std::string("complete"));
    MNE_COMPARE(gateway.finish(), 0);
}

//=============================================================================================================

void TestMneMcp::startsApplicationsOnDemand()
{
    if (viz_application().empty()) {
        MNE_SKIP("ex_viz_application is not built");
    }
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-tools", "--apps-dir", viz_application().parent_path().string(), "--idle", "3", "--poll", "100"}, true));

    // Its commands are tools before it runs, from its --registry-json
    const JSONObject tool = tool_named(gateway.request("tools/list")["result"]["tools"].to_array(), "mne_app_ex_viz_application");
    MNE_VERIFY2(!tool.empty(), "ex_viz_application is offered as mne_app_ex_viz_application");
    const JSONArray commands = tool["inputSchema"]["properties"]["command"]["enum"].to_array();
    MNE_VERIFY(commands.contains(JSONValue("example.frequency")));
    MNE_VERIFY(commands.contains(JSONValue("edit.undo")));
    MNE_VERIFY(!commands.contains(JSONValue("control.grant")));
    MNE_VERIFY(tool["description"].to_string().find("Sets the frequency of the sine") != std::string::npos);
    MNE_COMPARE(tool["annotations"]["readOnlyHint"].to_bool(true), false);
    MNE_COMPARE(gateway.call("mne_instances", JSONObject{{"action", "list"}})["structuredContent"]["result"]["instances"].to_array().size(), std::size_t{0});
    MNE_COMPARE(error_code(gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "example.nothing"}})), std::string("unknown_command"));

    // The first call starts it headless; it may act there
    const JSONObject set = gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "example.frequency"}, {"params", JSONObject{{"hz", 4.0}}}});
    MNE_VERIFY2(!set["isError"].to_bool(true), text_of(set).c_str());
    MNE_COMPARE(set["structuredContent"]["launched"].to_bool(false), true);
    const std::string id = set["structuredContent"]["instance"].to_std_string();
    MNE_VERIFY(id.starts_with("ex_viz_application-"));
    // 4 Hz over one second: 8 half periods, 2 f - 1 = 7 sign changes
    JSONObject signal = gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "example.signal"}});
    MNE_COMPARE(signal["structuredContent"]["instance"].to_std_string(), id);
    MNE_VERIFY(!signal["structuredContent"].to_object().contains("launched"));
    MNE_COMPARE(signal["structuredContent"]["result"]["frequency"].to_double(), 4.0);
    MNE_COMPARE(signal["structuredContent"]["result"]["zero_crossings"].to_integer(), std::int64_t{7});
    // Undo through the registry: back to 10 Hz, 19 sign changes
    MNE_VERIFY(!gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "edit.undo"}})["isError"].to_bool(true));
    signal = gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "example.signal"}});
    MNE_COMPARE(signal["structuredContent"]["result"]["frequency"].to_double(), 10.0);
    MNE_COMPARE(signal["structuredContent"]["result"]["zero_crossings"].to_integer(), std::int64_t{19});
    // The application checks the parameters
    MNE_COMPARE(error_code(gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "example.frequency"}, {"params", JSONObject{{"hz", 100.0}}}})),
                std::string("invalid_params"));

    const JSONObject running = gateway.call("mne_instances", JSONObject{{"action", "list"}})["structuredContent"]["result"]["instances"][0].to_object();
    MNE_COMPARE(running["id"].to_std_string(), id);
    MNE_COMPARE(running["started_by_gateway"].to_bool(false), true);
    MNE_COMPARE(running["access"].to_std_string(), std::string("act"));
    const std::int64_t pid = running["pid"].to_integer();
    MNE_VERIFY(process_running(pid));

    // A normal client gets a job id. A client declaring Tasks gets the completed job result, including
    // the crossings of the 1 through 7 Hz sinusoids (sum of 2 f - 1 = 7 squared).
    const std::string app = "mne_app_ex_viz_application";
    const JSONObject sweep{{"command", "example.sweep"}, {"params", JSONObject{{"to", 7}}}, {"instance", id}};
    const auto job = gateway.call(app, sweep)["structuredContent"]["result"]["job"].to_std_string();
    MNE_VERIFY(!job.empty());
    const auto waited = gateway.call(app, JSONObject{{"command", "app.job"}, {"params", JSONObject{{"job", job}, {"wait_s", 10}}}});
    MNE_COMPARE(waited["structuredContent"]["result"]["result"]["crossings"].to_integer(), std::int64_t{49});
    auto tasksMeta = modern_meta();
    tasksMeta.insert("io.modelcontextprotocol/clientCapabilities", JSONObject{{"extensions", JSONObject{{"io.modelcontextprotocol/tasks", JSONObject()}}}});
    const auto taskCall = [&](const JSONObject& arguments) {
        return gateway.request("tools/call", JSONObject{{"name", app}, {"arguments", arguments}, {"_meta", tasksMeta}})["result"].to_object();
    };
    const auto created = taskCall(sweep);
    MNE_COMPARE(created["resultType"].to_std_string(), std::string("task"));
    const auto taskId = created["taskId"].to_std_string();
    MNE_VERIFY(!taskId.empty());
    JSONObject completed;
    MNE_VERIFY(eventually(
        [&] {
            completed = gateway.request("tasks/get", JSONObject{{"taskId", taskId}})["result"].to_object();
            return completed["status"].to_string() != "working";
        },
        10s));
    MNE_COMPARE(completed["status"].to_std_string(), std::string("completed"));
    const auto returned = completed["result"]["structuredContent"].to_object();
    MNE_COMPARE(returned["instance"].to_std_string(), id);
    MNE_COMPARE(returned["command"].to_std_string(), std::string("example.sweep"));
    MNE_COMPARE(returned["result"]["crossings"].to_integer(), std::int64_t{49});
    const auto instant = taskCall(JSONObject{{"command", "example.signal"}});
    MNE_COMPARE(instant["resultType"].to_std_string(), std::string("complete"));
    MNE_COMPARE(instant["structuredContent"]["result"]["frequency"].to_double(), 7.0);

    // Idle for longer than --idle: the gateway stops what it started
    MNE_VERIFY2(eventually([pid] { return !process_running(pid); }, 30s), "the idle instance was stopped");
    MNE_VERIFY(eventually([&] { return gateway.call("mne_instances", JSONObject{{"action", "list"}})["structuredContent"]["result"]["instances"].to_array().empty(); }, 10s));

    // mne_instances launches it too, once: a second launch finds the running instance
    const JSONObject launched = gateway.call("mne_instances", JSONObject{{"action", "launch"}, {"application", "ex_viz_application"}});
    MNE_VERIFY2(!launched["isError"].to_bool(true), text_of(launched).c_str());
    const std::string again = gateway.call("mne_instances", JSONObject{{"action", "launch"}, {"application", "ex_viz_application"}})["structuredContent"]["result"]["instance"]["id"].to_std_string();
    MNE_COMPARE(again, launched["structuredContent"]["result"]["instance"]["id"].to_std_string());
    MNE_COMPARE(error_code(gateway.call("mne_instances", JSONObject{{"action", "launch"}, {"application", "mne_dipole_fit"}})), std::string("invalid_params"));
    const std::int64_t relaunched = launched["structuredContent"]["result"]["instance"]["pid"].to_integer();
    MNE_COMPARE(gateway.finish(), 0);
    MNE_VERIFY2(eventually([relaunched] { return !process_running(relaunched); }, 20s), "the gateway stopped what it launched when it ended");
}

//=============================================================================================================

void TestMneMcp::leavesTheUsersInstanceAlone()
{
    if (viz_application().empty()) {
        MNE_SKIP("ex_viz_application is not built");
    }
    const std::string apps = viz_application().parent_path().string();
    // The user's own instance, without granting agents to act
    mne::test::ChildProcess user(viz_application(), {"--headless", "--control"});
    MNE_VERIFY(user.wait_for_started(std::chrono::milliseconds(10000)));
    const std::int64_t userPid = user.process_id();
    MNE_VERIFY(eventually([&] { return std::ranges::any_of(find_instances("ex_viz_application"), [&](const ApplicationInstance& found) { return found.pid == userPid; }); }, 60s));
    {
        Gateway gateway;
        MNE_VERIFY(gateway.start({"--no-tools", "--apps-dir", apps, "--idle", "1", "--poll", "100"}, true));
        // The gateway uses it as it is: observing works, acting needs the user's consent
        const JSONObject signal = gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "example.signal"}});
        MNE_VERIFY2(!signal["isError"].to_bool(true), text_of(signal).c_str());
        MNE_COMPARE(signal["structuredContent"]["instance"].to_std_string(), std::format("ex_viz_application-{}", userPid));
        MNE_VERIFY(!signal["structuredContent"].to_object().contains("launched"));
        const JSONObject refused = gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "example.frequency"}, {"params", JSONObject{{"hz", 4.0}}}});
        MNE_COMPARE(error_code(refused), std::string("forbidden"));
        MNE_VERIFY(refused["content"][0]["text"].to_string().find("grants them to act") != std::string::npos);
        MNE_COMPARE(gateway.call("mne_instances", JSONObject{{"action", "list"}})["structuredContent"]["result"]["instances"][0]["started_by_gateway"].to_bool(true), false);
        // Named instances, the channel's own methods and malformed parameters
        const std::string userId = std::format("ex_viz_application-{}", userPid);
        MNE_VERIFY(!gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "app.about"}, {"instance", userId}})["isError"].to_bool(true));
        MNE_COMPARE(error_code(gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "app.about"}, {"instance", "ex_viz_application-1"}})), std::string("unknown_instance"));
        MNE_COMPARE(error_code(gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "control.grant"}})), std::string("forbidden"));
        MNE_COMPARE(error_code(gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "example.signal"}, {"params", "none"}})), std::string("invalid_params"));
        MNE_COMPARE(error_code(gateway.call("mne_app_ex_viz_application", JSONObject{{"params", JSONObject()}})), std::string("invalid_params"));
        // Idle longer than --idle, and the gateway ends: the user's instance runs on
        std::this_thread::sleep_for(std::chrono::milliseconds(3000));
        MNE_COMPARE(user.running(), true);
        MNE_COMPARE(gateway.finish(), 0);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    MNE_COMPARE(user.running(), true);
    // Asked to end (SIGTERM; on Windows, where a headless instance has no window to close, ended at once)
    static_cast<void>(mne::terminate_process(userPid));
    MNE_VERIFY(user.wait_for_finished(std::chrono::milliseconds(20000)));

    // What the gateway started ends with it
    Gateway gateway;
    MNE_VERIFY(gateway.start({"--no-tools", "--apps-dir", apps}, true));
    const JSONObject started = gateway.call("mne_app_ex_viz_application", JSONObject{{"command", "example.signal"}});
    MNE_VERIFY2(!started["isError"].to_bool(true), text_of(started).c_str());
    MNE_COMPARE(started["structuredContent"]["launched"].to_bool(false), true);
    const std::int64_t pid = gateway.call("mne_instances", JSONObject{{"action", "list"}})["structuredContent"]["result"]["instances"][0]["pid"].to_integer();
    MNE_VERIFY(process_running(pid));
    MNE_COMPARE(gateway.finish(), 0);
    MNE_VERIFY2(eventually([pid] { return !process_running(pid); }, 20s), "the instance the gateway started ended with it");
}

//=============================================================================================================

void TestMneMcp::reportsBrokenToolsAndApplications()
{
#if defined(_WIN32)
    MNE_SKIP("the broken tools and applications are shell scripts");
#else
    // Executables that do not describe themselves are not offered; the gateway says why on standard error
    mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::filesystem::path folder = dir.path();
    const auto script = [&](const std::string& name, const std::string& body) {
        const std::filesystem::path file = folder / name;
        {
            std::ofstream out(file, std::ios::binary);
            out << "#!/bin/sh\n"
                << body << "\n";
        }
        std::filesystem::permissions(file, std::filesystem::perms::owner_all, std::filesystem::perm_options::add);
        return file;
    };
    script("mne_fails", "exit 3");
    script("mne_prints_text", "echo hello");
    script("mne_other_schema", R"(echo '{"schema": "other/1", "name": "mne_other_schema"}')");
    script("mne_wrong_name", R"(echo '{"schema": "mne-cpp.tool-description/1", "name": "mne_someone", "input_schema": {"type": "object", "properties": {}}}')");
    script("mne_no_schema", R"(echo '{"schema": "mne-cpp.tool-description/1", "name": "mne_no_schema", "input_schema": {"type": "string"}}')");
    std::ofstream(folder / "mne_not_executable") << "#!/bin/sh\n";
    std::ofstream(folder / "readme.txt") << "not a tool\n";
    // An application whose registry export fails and one that ends before it opens its channel
    script("mne_app_broken", R"(if [ "$1" = "--registry-json" ]; then exit 4; fi)");
    script("mne_app_short", R"(if [ "$1" = "--registry-json" ]; then echo '{"commands": [{"id": "short.run", "label": "Run", "effects": ["observe"]}]}'; fi; exit 0)");
    const std::filesystem::path manifest = folder / "manifest.json";
    std::ofstream(manifest) << R"({"applications": [
        {"application": "mne_app_broken", "registry": ["--registry-json"], "launch": ["--headless"]},
        {"application": "mne_app_short", "title": "Short", "registry": ["--registry-json"], "launch": ["--headless"]},
        {"application": "mne_app_missing", "registry": ["--registry-json"]},
        {"title": "no name"}]})";

    const ToolRun run = run_tool({"--list-tools", "--tools-dir", mne::utf8_from_path(dir.path()), "--manifest", manifest.string(), "--apps-dir", mne::utf8_from_path(dir.path())}, true);
    MNE_COMPARE(run.exit_code, 0);
    for (const char* reason : {"mne_fails: --describe-json failed (exit code 3)", "mne_prints_text: --describe-json wrote no JSON object",
                               "mne_other_schema: its --describe-json is not mne-cpp.tool-description/1", "mne_wrong_name: it describes itself as 'mne_someone'",
                               "mne_no_schema: its input schema is no object schema", "mne_app_broken is not described: its registry export failed (exit code 4)"}) {
        MNE_VERIFY2(run.err.find(reason) != std::string::npos, (std::string(reason) + "\n" + run.err).c_str());
    }
    const JSONArray tools = JSONDocument::from_json(run.out).object()["tools"].to_array();
    // The applications are no tools of the folder; only the one with a registry has a tool of its own
    for (const char* name : {"mne_tool_fails", "mne_tool_app_short", "mne_tool_not_executable", "mne_app_app_broken", "mne_app_app_missing"}) {
        MNE_VERIFY2(tool_named(tools, name).empty(), name);
    }
    MNE_VERIFY(!tool_named(tools, "mne_app_app_short").empty());

    Gateway gateway;
    MNE_VERIFY(gateway.start({"--tools-dir", mne::utf8_from_path(dir.path()), "--manifest", manifest.string(), "--apps-dir", mne::utf8_from_path(dir.path())}, true));
    const JSONObject ended = gateway.call("mne_app_app_short", JSONObject{{"command", "short.run"}});
    MNE_COMPARE(error_code(ended), std::string("failed"));
    MNE_VERIFY(ended["structuredContent"]["error"]["message"].to_string().find("ended before it opened its control channel") != std::string::npos);
    MNE_COMPARE(error_code(gateway.call("mne_instances", JSONObject{{"action", "launch"}, {"application", "mne_app_missing"}})), std::string("invalid_params"));
    MNE_COMPARE(gateway.finish(), 0);
#endif
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestMneMcp, MNE_TEST(commandLine), MNE_TEST(dispatchesInstalledCommands), MNE_TEST(readsLocalRecordings), MNE_TEST(discoversAnalysisSkills), MNE_TEST(negotiatesBrowserApps), MNE_TEST(pollsScanEvents), MNE_TEST(configuresClients), MNE_TEST(listsToolsWithoutApplications), MNE_TEST(checksProtocolVersionsAndMessages), MNE_TEST(servesTheInitializeHandshake), MNE_TEST(generatesToolsFromTheRegistry), MNE_TEST(observesAndIsRefusedUntilGranted), MNE_TEST(logsToolCalls), MNE_TEST(addressesControlsParametersAndCommands), MNE_TEST(reportsRegistryChangesAndResourceUpdates), MNE_TEST(waitsAndCancels), MNE_TEST(choosesAmongSeveralApplications), MNE_TEST(remembersRegistries), MNE_TEST(agentControlsTheScanService), MNE_TEST(drivesSyntheticControls), MNE_TEST(describesItselfAndOffersTheTools), MNE_TEST(refusesToolsWithoutConsent), MNE_TEST(keepsSubjectToolsInsideTheGrant), MNE_TEST(reportsProgressAndServesTasks), MNE_TEST(runsBatchesWithIndividualPermissions), MNE_TEST(revokesActiveSessions), MNE_TEST(startsApplicationsOnDemand), MNE_TEST(leavesTheUsersInstanceAlone), MNE_TEST(reportsBrokenToolsAndApplications))
