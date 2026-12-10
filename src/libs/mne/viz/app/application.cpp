//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     application.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Application: the common commands, undo and redo, the session, the control channel, the headless runner
 *           and the window of an MNE-CPP application.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "application.h"

#include "application_frame.h"
#include "window_endpoint.h"

#include <mne/engine/application_instance.h>
#include <mne/engine/command_registry.h>
#include <mne/engine/control_channel.h>

#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <csignal>
#include <cstdio>
#include <format>
#include <future>
#include <memory>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::viz;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

/** Set by SIGINT and SIGTERM while a headless application serves. */
std::atomic<bool> g_interrupted{false}; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables): signal handlers can only reach globals

extern "C" void on_signal(int /*signal*/)
{
    g_interrupted.store(true);
}

JSONObject object_schema(JSONObject properties = {}, const std::vector<std::string>& required = {})
{
    JSONObject schema{{"type", "object"}, {"properties", std::move(properties)}, {"additionalProperties", false}};
    if (!required.empty()) {
        schema.insert("required", JSONArray::from_string_list(required));
    }
    return schema;
}

JSONObject result_schema(std::string_view description)
{
    return JSONObject{{"type", "object"}, {"description", std::string(description)}};
}

JSONObject tile_schema()
{
    return object_schema(JSONObject{{"tile", JSONObject{{"type", "string"}, {"description", "The tile's id (ui.tiles)."}}}}, {"tile"});
}

CommandError no_window()
{
    return CommandError{"no_window", "the application has no window", "Start it with a window, or headless with --headless --control."};
}

std::int64_t steady_ms()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Application::Application(ApplicationDescription description, std::filesystem::path settings)
: m_description(std::move(description))
, m_registry(std::make_unique<CommandRegistry>())
, m_session(m_description.program, std::move(settings))
, m_thread(std::this_thread::get_id())
{
    register_common_commands();
}

//=============================================================================================================

Application::~Application()
{
    close_control();
}

//=============================================================================================================

const ApplicationDescription& Application::description() const noexcept
{
    return m_description;
}

//=============================================================================================================

CommandRegistry& Application::registry() noexcept
{
    return *m_registry;
}

//=============================================================================================================

CommandHistory& Application::history() noexcept
{
    return m_history;
}

//=============================================================================================================

ApplicationSession& Application::session() noexcept
{
    return m_session;
}

//=============================================================================================================

ApplicationFrame* Application::frame() noexcept
{
    return m_frame;
}

//=============================================================================================================

void Application::attach_frame(ApplicationFrame* frame)
{
    m_frame = frame;
}

//=============================================================================================================

CommandEntry Application::on_thread(CommandEntry entry)
{
    if (entry.source.empty()) {
        entry.source = "application";
    }
    if (entry.handler) {
        entry.handler = [this, handler = std::move(entry.handler)](const JSONObject& params) -> CommandOutcome {
            return on_application_thread([handler, params]() { return handler(params); });
        };
    }
    return entry;
}

//=============================================================================================================

EngineExpected<void> Application::add_command(CommandEntry entry)
{
    return m_registry->add(on_thread(std::move(entry)));
}

//=============================================================================================================

EngineExpected<void> Application::add_undoable_command(CommandEntry entry, UndoableHandler apply)
{
    const std::string id = entry.id;
    entry.handler = [this, id, apply = std::move(apply)](const JSONObject& params) -> CommandOutcome {
        std::expected<UndoableChange, CommandError> change = apply(params);
        if (!change) {
            return std::unexpected(change.error());
        }
        if (change->command.empty()) {
            change->command = id;
        }
        const std::string label = change->label;
        // Taking a change back or making it again changes the document like the command did
        change->undo = [this, undo = std::move(change->undo)]() {
            if (undo) {
                undo();
            }
            m_session.set_dirty();
        };
        change->redo = [this, redo = std::move(change->redo)]() {
            if (redo) {
                redo();
            }
            m_session.set_dirty();
        };
        m_history.push(std::move(*change));
        m_session.set_dirty();
        return JSONValue(JSONObject{{"done", label}});
    };
    if (entry.result.empty()) {
        entry.result = result_schema("{\"done\": what was done, for edit.undo}");
    }
    return add_command(std::move(entry));
}

//=============================================================================================================

CommandOutcome Application::run(std::string_view id, const JSONObject& params)
{
    return m_registry->invoke(id, params);
}

//=============================================================================================================

void Application::set_session_handlers(SessionHandler save, SessionHandler open)
{
    m_saveHandler = std::move(save);
    m_openHandler = std::move(open);
}

//=============================================================================================================

void Application::post(std::function<void()> task)
{
    const std::lock_guard lock(m_postMutex);
    m_posted.push_back(std::move(task));
}

//=============================================================================================================

void Application::process_posted()
{
    std::deque<std::function<void()>> posted;
    {
        const std::lock_guard lock(m_postMutex);
        posted.swap(m_posted);
    }
    for (const std::function<void()>& task : posted) {
        task();
    }
}

//=============================================================================================================

CommandOutcome Application::on_application_thread(const std::function<CommandOutcome()>& task, std::chrono::milliseconds timeout)
{
    if (std::this_thread::get_id() == m_thread) {
        return task();
    }
    auto promise = std::make_shared<std::promise<CommandOutcome>>();
    std::future<CommandOutcome> future = promise->get_future();
    post([promise, task]() { promise->set_value(task()); });
    if (future.wait_for(timeout) != std::future_status::ready) {
        return std::unexpected(
            CommandError{"timeout", std::format("{} did not answer in time", m_description.title), "Its commands run while its window or headless runner updates."});
    }
    return future.get();
}

//=============================================================================================================

EngineExpected<ApplicationInstance> Application::open_control(bool agents_may_act)
{
    if (m_frame == nullptr) {
        return engine_error(EngineErrorCode::Failed, "the control channel needs the application's frame");
    }
    return m_frame->endpoint().open(m_description.version, agents_may_act);
}

//=============================================================================================================

void Application::close_control()
{
    if (m_frame != nullptr) {
        m_frame->endpoint().close();
    }
}

//=============================================================================================================

ControlServer* Application::control_server() noexcept
{
    return m_frame != nullptr ? m_frame->endpoint().server() : nullptr;
}

//=============================================================================================================

void Application::request_quit()
{
    m_quit.store(true);
}

//=============================================================================================================

bool Application::quit_requested() const noexcept
{
    return m_quit.load();
}

//=============================================================================================================

void Application::save_session_state()
{
    if (m_frame != nullptr) {
        m_session.set_theme(m_frame->theme().is_dark ? "dark" : "light");
        m_session.set_workspace(JSONObject{{"layout", m_frame->layout_json()}});
    }
    if (m_saveHandler) {
        m_saveHandler(m_session);
    }
}

//=============================================================================================================

void Application::apply_session_state()
{
    if (m_frame != nullptr) {
        m_frame->set_dark(m_session.theme() == "dark");
        m_frame->apply_layout(m_session.workspace()["layout"].to_object(JSONObject()));
    }
    if (m_openHandler) {
        m_openHandler(m_session);
    }
    m_session.set_dirty(false);
}

//=============================================================================================================

void Application::register_common_commands()
{
    const std::string& title = m_description.title;
    std::vector<CommandEntry> entries;
    entries.push_back(CommandEntry{
        .id = "app.open",
        .label = "Open session",
        .group = "File",
        .menu_path = "File/Open Session",
        .default_shortcut = "Ctrl+O",
        .description = std::format("Opens a session of {}: its views, their layout, the theme and the application's state.", title),
        .kind = CommandKind::Dialog,
        .params = object_schema(JSONObject{{"file", JSONObject{{"type", "string"}, {"description", "The session file (JSON)."}}}}, {"file"}),
        .result = result_schema("{\"file\"}"),
        .effects = EffectConfigure,
        .examples = {JSONObject{{"file", "session.json"}}},
        .handler = [this](const JSONObject& params) -> CommandOutcome {
            const std::string file = params["file"].to_std_string();
            if (auto read = m_session.read(path_from_utf8(file)); !read) {
                return std::unexpected(read.error());
            }
            apply_session_state();
            m_history.clear();
            return JSONValue(JSONObject{{"file", file}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "app.save",
        .label = "Save session",
        .group = "File",
        .menu_path = "File/Save Session",
        .default_shortcut = "Ctrl+S",
        .description = "Writes the session: the views, their layout, the theme and the application's state; without a file into the file it came from.",
        .kind = CommandKind::Command,
        .params = object_schema(JSONObject{{"file", JSONObject{{"type", "string"}, {"description", "The session file (JSON); empty for the current one."}}}}),
        .result = result_schema("{\"file\"}"),
        .effects = EffectWriteFile,
        .examples = {JSONObject{}, JSONObject{{"file", "session.json"}}},
        .handler = [this](const JSONObject& params) -> CommandOutcome {
            save_session_state();
            if (auto written = m_session.write(path_from_utf8(params["file"].to_std_string())); !written) {
                return std::unexpected(written.error());
            }
            return JSONValue(JSONObject{{"file", utf8_from_path(m_session.file())}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "app.project",
        .label = "Session",
        .group = "File",
        .description = "The session document, its file, whether it has unsaved changes and the recent files.",
        .kind = CommandKind::Status,
        .params = object_schema(),
        .result = result_schema("{\"file\", \"dirty\", \"document\", \"recent\": [...]}"),
        .effects = EffectObserve,
        .handler = [this](const JSONObject&) -> CommandOutcome {
            JSONArray recent;
            for (const std::filesystem::path& file : m_session.recent_files()) {
                recent.append(utf8_from_path(file));
            }
            return JSONValue(JSONObject{{"file", utf8_from_path(m_session.file())}, {"dirty", m_session.dirty()}, {"document", m_session.to_json()}, {"recent", recent}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "app.quit",
        .label = std::format("Quit {}", title),
        .group = "File",
        .menu_path = "File/Quit",
        .default_shortcut = "Ctrl+Q",
        .description = "Ends the application; the window asks first if the session has unsaved changes.",
        .kind = CommandKind::Instant,
        .params = object_schema(),
        .result = result_schema("{\"quitting\"}"),
        .effects = EffectConfigure,
        .handler = [this](const JSONObject&) -> CommandOutcome {
            request_quit();
            if (m_frame != nullptr) {
                m_frame->trigger("window.close");
            }
            return JSONValue(JSONObject{{"quitting", true}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "app.about",
        .label = std::format("About {}", title),
        .group = "Help",
        .menu_path = std::format("Help/About {}", title),
        .description = "The application's name and version.",
        .kind = CommandKind::Status,
        .params = object_schema(),
        .result = result_schema("{\"application\", \"title\", \"version\"}"),
        .effects = EffectObserve,
        .handler = [this](const JSONObject&) -> CommandOutcome {
            return JSONValue(JSONObject{{"application", m_description.program}, {"title", m_description.title}, {"version", m_description.version}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "app.grant_agents",
        .label = "Allow agents to act in this session",
        .group = "Automation",
        .menu_path = "Help/Agents/Allow Agents to Act",
        .description = "Agents on the control channel (mne_mcp) may then run every command, not only observe; the window asks first.",
        .kind = CommandKind::Instant,
        .params = object_schema(),
        .result = result_schema("{\"agents_may_act\"}"),
        .effects = EffectConfigure,
        .handler = [this](const JSONObject&) -> CommandOutcome {
            ControlServer* server = control_server();
            if (server == nullptr) {
                return std::unexpected(CommandError{"disabled", "the control channel is closed", "Start the application with --control."});
            }
            server->grant_agents(true);
            return JSONValue(JSONObject{{"agents_may_act", true}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "app.revoke_agents",
        .label = "Make agents observe only",
        .group = "Automation",
        .menu_path = "Help/Agents/Make Agents Observe Only",
        .description = "Agents on the control channel may only observe again.",
        .kind = CommandKind::Instant,
        .params = object_schema(),
        .result = result_schema("{\"agents_may_act\"}"),
        .effects = EffectConfigure,
        .handler = [this](const JSONObject&) -> CommandOutcome {
            if (ControlServer* server = control_server()) {
                server->grant_agents(false);
            }
            return JSONValue(JSONObject{{"agents_may_act", false}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "edit.undo",
        .label = "Undo",
        .group = "Edit",
        .menu_path = "Edit/Undo",
        .default_shortcut = "Ctrl+Z",
        .description = "Takes the last change of an undoable command back.",
        .kind = CommandKind::Instant,
        .params = object_schema(),
        .result = result_schema("{\"undone\"}"),
        .enabled = [this]() { return m_history.can_undo(); },
        .effects = EffectConfigure,
        .handler = [this](const JSONObject&) -> CommandOutcome {
            const std::optional<std::string> undone = m_history.undo();
            if (!undone) {
                return std::unexpected(CommandError{"disabled", "there is nothing to undo", {}});
            }
            return JSONValue(JSONObject{{"undone", *undone}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "edit.redo",
        .label = "Redo",
        .group = "Edit",
        .menu_path = "Edit/Redo",
        .default_shortcut = "Ctrl+Shift+Z",
        .description = "Makes the last undone change again.",
        .kind = CommandKind::Instant,
        .params = object_schema(),
        .result = result_schema("{\"redone\"}"),
        .enabled = [this]() { return m_history.can_redo(); },
        .effects = EffectConfigure,
        .handler = [this](const JSONObject&) -> CommandOutcome {
            const std::optional<std::string> redone = m_history.redo();
            if (!redone) {
                return std::unexpected(CommandError{"disabled", "there is nothing to redo", {}});
            }
            return JSONValue(JSONObject{{"redone", *redone}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "view.theme",
        .label = "Toggle theme",
        .group = "View",
        .menu_path = "View/Toggle Theme",
        .description = "Switches between Clinic Light and Recording Dark, or sets one.",
        .kind = CommandKind::Command,
        .params = object_schema(JSONObject{{"theme", JSONObject{{"type", "string"}, {"enum", JSONArray{"toggle", "light", "dark"}}, {"default", "toggle"}}}}),
        .result = result_schema("{\"theme\"}"),
        .effects = EffectConfigure,
        .examples = {JSONObject{}, JSONObject{{"theme", "dark"}}},
        .handler = [this](const JSONObject& params) -> CommandOutcome {
            if (m_frame == nullptr) {
                return std::unexpected(no_window());
            }
            const std::string_view theme = params["theme"].to_string("toggle");
            const bool dark = theme == "toggle" ? !m_frame->theme().is_dark : theme == "dark";
            m_frame->set_dark(dark);
            m_session.set_theme(dark ? "dark" : "light");
            return JSONValue(JSONObject{{"theme", std::string(dark ? "dark" : "light")}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "view.palette",
        .label = "Command palette",
        .group = "View",
        .menu_path = "View/Command Palette",
        .default_shortcut = "Ctrl+K",
        .description = "Opens the palette of every command.",
        .kind = CommandKind::Instant,
        .params = object_schema(),
        .result = result_schema("{\"open\"}"),
        .effects = EffectConfigure,
        .handler = [this](const JSONObject&) -> CommandOutcome {
            if (m_frame == nullptr) {
                return std::unexpected(no_window());
            }
            m_frame->shell().open_palette();
            return JSONValue(JSONObject{{"open", true}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "view.focus",
        .label = "Focus a view",
        .group = "View",
        .description = "Brings a tile to the front of its stack and gives it the keys.",
        .kind = CommandKind::Command,
        .params = tile_schema(),
        .result = result_schema("{\"tile\"}"),
        .effects = EffectConfigure,
        .handler = [this](const JSONObject& params) -> CommandOutcome {
            if (m_frame == nullptr) {
                return std::unexpected(no_window());
            }
            const std::string tile = params["tile"].to_std_string();
            if (!m_frame->workspace().focus_tile(tile)) {
                return std::unexpected(CommandError{"unknown_tile", std::format("the window has no tile '{}'", tile), "ui.tiles lists the tiles"});
            }
            return JSONValue(JSONObject{{"tile", tile}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "view.maximise",
        .label = "Maximise a view",
        .group = "View",
        .description = "Shows a tile alone in the workspace, or restores the layout when it is maximised.",
        .kind = CommandKind::Command,
        .params = tile_schema(),
        .result = result_schema("{\"tile\"}"),
        .effects = EffectConfigure,
        .handler = [this](const JSONObject& params) -> CommandOutcome {
            if (m_frame == nullptr) {
                return std::unexpected(no_window());
            }
            const std::string tile = params["tile"].to_std_string();
            if (!m_frame->workspace().toggle_maximised(tile)) {
                return std::unexpected(CommandError{"unknown_tile", std::format("the window has no tile '{}'", tile), "ui.tiles lists the tiles"});
            }
            return JSONValue(JSONObject{{"tile", tile}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "view.layout",
        .label = "Apply a layout",
        .group = "View",
        .description = "Arranges the tiles by a layout of the same tiles, as ui.tiles reports it.",
        .kind = CommandKind::Command,
        .params = object_schema(JSONObject{{"layout", JSONObject{{"type", "object"}, {"description", "The layout (ui.tiles)."}}}}, {"layout"}),
        .result = result_schema("{\"layout\"}"),
        .effects = EffectConfigure,
        .handler = [this](const JSONObject& params) -> CommandOutcome {
            if (m_frame == nullptr) {
                return std::unexpected(no_window());
            }
            if (!m_frame->apply_layout(params["layout"].to_object(JSONObject()))) {
                return std::unexpected(CommandError{"invalid_params", "the layout does not fit the window's tiles", "ui.tiles reports the layout of the current tiles"});
            }
            m_session.set_dirty();
            return JSONValue(JSONObject{{"layout", m_frame->layout_json()}});
        },
    });
    entries.push_back(CommandEntry{
        .id = "view.reset_layout",
        .label = "Reset layout",
        .group = "View",
        .menu_path = "View/Reset Layout",
        .description = "Arranges the tiles as the application first did.",
        .kind = CommandKind::Instant,
        .params = object_schema(),
        .result = result_schema("{\"layout\"}"),
        .effects = EffectConfigure,
        .handler = [this](const JSONObject&) -> CommandOutcome {
            if (m_frame == nullptr) {
                return std::unexpected(no_window());
            }
            m_frame->reset_layout();
            return JSONValue(JSONObject{{"layout", m_frame->layout_json()}});
        },
    });
    for (CommandEntry& entry : entries) {
        entry = on_thread(std::move(entry));
    }
    if (const EngineExpected<void> added = m_registry->add_all(std::move(entries)); !added) {
        std::fputs(std::format("{}: the common commands do not register: {}\n", m_description.program, added.error().message).c_str(), stderr);
    }
}

//=============================================================================================================

ApplicationArguments Application::parse_arguments(int argc, char* argv[]) const
{
    ApplicationArguments arguments;
    arguments.window = parse_window_arguments(argc, argv, m_description, [&arguments](std::string_view option, std::span<char* const>) -> std::size_t {
        if (option == "--headless") {
            arguments.headless = true;
        } else if (option == "--grant-agents") {
            arguments.grant_agents = true;
        } else if (option == "--registry-json") {
            arguments.registry_json = true;
        } else {
            return 0;
        }
        return 1;
    });
    if (arguments.window.error.empty() && arguments.grant_agents && !arguments.headless) {
        arguments.window.error = "--grant-agents applies to --headless only; in the window the operator allows agents to act";
    }
    if (arguments.window.error.empty() && arguments.headless && !arguments.window.control) {
        arguments.window.error = "--headless serves the registry over the control channel; add --control";
    }
    return arguments;
}

//=============================================================================================================

std::string Application::usage(std::span<const ApplicationBackend> backends) const
{
    ApplicationDescription description = m_description;
    description.options_synopsis += (description.options_synopsis.empty() ? "" : " ") + std::string("[--headless] [--grant-agents] [--registry-json]");
    description.options_help += "  --headless      no window: serve the commands over the control channel (with --control) until app.quit\n"
                                "  --grant-agents  with --headless: agents may act from the start (the MCP gateway starts it so)\n"
                                "  --registry-json print the command registry as JSON and exit\n";
    return window_usage(description, backends);
}

//=============================================================================================================

JSONObject Application::registry_json()
{
    if (m_frame != nullptr) {
        return m_registry->to_json();
    }
    // The ui.* entries come with a frame, which is never shown
    const ApplicationFrame frame(*this, ApplicationFrame::Options{});
    return m_registry->to_json();
}

//=============================================================================================================

int Application::run(int argc, char* argv[], std::span<const ApplicationBackend> backends, const FrameSetup& setup)
{
    const ApplicationArguments arguments = parse_arguments(argc, argv);
    if (arguments.window.help) {
        std::fputs(usage(backends).c_str(), stdout);
        return ApplicationExitSuccess;
    }
    if (!arguments.window.error.empty()) {
        std::fputs(std::format("{}: {}\n", m_description.program, arguments.window.error).c_str(), stderr);
        std::fputs(usage(backends).c_str(), stderr);
        return ApplicationExitUsage;
    }
    if (arguments.registry_json) {
        ApplicationFrame frame(*this, ApplicationFrame::Options{});
        if (setup) {
            setup(frame);
        }
        std::fputs(JSONDocument(m_registry->to_json()).to_json().c_str(), stdout);
        return ApplicationExitSuccess;
    }
    if (arguments.headless) {
        return run_headless(arguments, setup);
    }
    return run_application_window(m_description, arguments.window, backends, [this, &setup](WorkbenchHost& host, const WindowArguments& chosen) {
        ApplicationFrame::Options options;
        options.dark = chosen.dark;
        options.drawn_menus = !host.native_menus();
        options.control = chosen.control;
        options.project = chosen.project;
        options.host = chosen.backend;
        auto frame = std::make_unique<ApplicationFrame>(*this, options);
        if (setup) {
            setup(*frame);
        }
        return std::unique_ptr<ApplicationWindow>(std::move(frame));
    });
}

//=============================================================================================================

int Application::run_headless(const ApplicationArguments& arguments, const FrameSetup& setup)
{
    ApplicationFrame::Options options;
    options.dark = arguments.window.dark;
    options.project = arguments.window.project;
    options.host = "headless";
    ApplicationFrame frame(*this, options);
    if (setup) {
        setup(frame);
    }
    frame.start();
    const EngineExpected<ApplicationInstance> opened = open_control(arguments.grant_agents);
    if (!opened) {
        std::fputs(std::format("{}: no control channel: {}\n", m_description.program, opened.error().message).c_str(), stderr);
        return ApplicationExitControl;
    }
    std::fputs(std::format("{}: serving {} commands on {}:{} ({})\n", m_description.program, m_registry->size(), opened->host, opened->port,
                           arguments.grant_agents ? "agents may act" : "agents observe")
                   .c_str(),
               stderr);
    g_interrupted.store(false);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    int ticks = 0;
    while (!quit_requested() && !g_interrupted.load() && (arguments.window.frames < 0 || ticks < arguments.window.frames)) {
        frame.update(steady_ms());
        ++ticks;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
    if (quit_requested()) {
        // The answer to app.quit and calls still under way go out before the channel closes
        for (const std::int64_t until = steady_ms() + 200; steady_ms() < until;) {
            frame.update(steady_ms());
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    close_control();
    return ApplicationExitSuccess;
}
