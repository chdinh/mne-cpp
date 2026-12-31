//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     headless.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    run_headless(): MNE Scan without a window, the acquisition service.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "headless.h"
#include "scan_alpha_replay.h"
#include "scan_imagery_replay.h"
#include "scan_p300_replay.h"
#include "scan_session.h"
#include "scan_ubm_replay.h"
#include "scan_ubm_windows.h"
#include <mne/acq/fiff/acq_fiff.h>
#include <mne/base/base.h>
#include <mne/engine/engine.h>
#include <mne/viz/app/window_endpoint.h>
#include <mne/viz/viz.h>
#include <scan_window.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

constexpr const char* kName = "mne_scan";

#if defined(MNE_CPP_VERSION)
constexpr const char* kVersion = MNE_CPP_VERSION;
#else
constexpr const char* kVersion = "3.0.0";
#endif

/** Set by SIGINT and SIGTERM. */
std::atomic<bool> g_interrupted{false}; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables): signal handlers can only reach globals

extern "C" void on_scan_signal(int /*signal*/)
{
    g_interrupted.store(true);
}

/** Writes progress for people (stderr) or as JSON lines (stdout). */
class Reporter
{
public:
    explicit Reporter(bool json)
    : m_json(json)
    {
    }

    /** Write one JSON result, including for offline replay without --json. */
    static void result(const JSONObject& json)
    {
        std::fputs((JSONDocument(json).to_json(JSONDocument::Compact) + "\n").c_str(), stdout);
        std::fflush(stdout);
    }

    /** Writes one JSON line, or the text for people. */
    void line(const std::string& type, JSONObject json, const std::string& text) const
    {
        if (m_json) {
            json["type"] = type;
            result(json);
        } else if (!text.empty()) {
            std::fputs((text + "\n").c_str(), stderr);
        }
    }

    /** Writes an error with its code. */
    int error(const std::string& code, const std::string& message, int exit_code) const
    {
        line("error", JSONObject{{"code", code}, {"message", message}, {"exit_code", exit_code}}, std::format("mne_scan: {}", message));
        return exit_code;
    }

private:
    bool m_json;
};

/** Offline replay reads only bounded, regular JSON files supplied at the command line. */
std::expected<JSONObject, CommandError> read_replay_object(const CommandLineParser& parser, const char* option, unsigned limit)
{
    const auto path = path_from_utf8(parser.value(option));
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error || !std::filesystem::is_regular_file(path, error) || size > static_cast<std::uintmax_t>(limit) * 1024U * 1024U) {
        return std::unexpected(CommandError{"io_error", std::format("--{} needs a regular JSON file up to {} MiB", option, limit), {}});
    }
    std::ifstream input(path, std::ios::binary);
    std::string bytes(static_cast<std::size_t>(size), '\0');
    if (!input.read(bytes.data(), static_cast<std::streamsize>(size)) || input.peek() != std::ifstream::traits_type::eof()) {
        return std::unexpected(CommandError{"io_error", std::format("could not read --{}", option), {}});
    }
    const auto document = JSONDocument::from_json(bytes);
    if (!document.is_object()) {
        return std::unexpected(CommandError{"format", std::format("--{} needs a JSON object", option), {}});
    }
    return document.object();
}

struct BCIReplay
{
    const char* example;
    const char* plan;
    CommandEntry (*inlineCommand)();
    const char* raw;
    CommandEntry (*fileCommand)(std::function<std::string(std::string_view)>);
};

constexpr BCIReplay replays[]{
    {"alpha-example", "alpha-replay", scan_alpha_replay_command, "alpha-raw", scan_alpha_fif_command},
    {"imagery-example", "imagery-replay", scan_imagery_replay_command, "imagery-raw", scan_imagery_fif_command},
    {"p300-example", "p300-replay", scan_p300_replay_command, "p300-raw", scan_p300_fif_command}};

/** Replay without a Scan session, live source or service. FIFF paths come only from the local invocation. */
int replay_bci(const CommandLineParser& parser, const Reporter& reporter, const BCIReplay& mode)
{
    for (const auto* option : {"setup", "uri", "duration", "record", "control", "grant-agents", "window", "port", "output", "registry-json", "presets",
                               "ubm-replay", "probe", "ubm-raw", "ubm-model", "ubm-stride-samples"}) {
        if (parser.is_set(option)) {
            return reporter.error("usage", std::format("--{} cannot be combined with offline BCI replay", option), ScanExitUsage);
        }
    }
    const auto* plan = mode.plan;
    const bool example = parser.is_set(mode.example);
    const bool raw = mode.raw && parser.is_set(mode.raw);
    if (!parser.positional_arguments().empty() || (example && (raw || parser.is_set(plan))) ||
        (!example && (parser.values(plan).size() != 1 || parser.value(plan).empty())) ||
        (raw && (parser.values(mode.raw).size() != 1 || parser.value(mode.raw).empty()))) {
        const auto file = mode.raw ? std::format(" [--{} FILE.fif]", mode.raw) : std::string{};
        return reporter.error("usage", std::format("use --headless --{} or --headless --{} PLAN.json{} without a project", mode.example, plan, file), ScanExitUsage);
    }
    if (example) {
        Reporter::result(mode.inlineCommand().examples.front());
        return ScanExitSuccess;
    }
    auto params = read_replay_object(parser, plan, 16U);
    if (!params) {
        return reporter.error(params.error().code, params.error().message, ScanExitFailure);
    }
    const auto path = raw ? parser.value(mode.raw) : std::string{};
    if (raw) {
        if (params->contains("device")) {
            return reporter.error("invalid_params", std::format("omit device from the plan when --{} selects the local file", mode.raw), ScanExitFailure);
        }
        std::error_code error;
        if (!std::filesystem::is_regular_file(path_from_utf8(path), error)) {
            return reporter.error("io_error", std::format("--{} needs a local FIFF recording", mode.raw), ScanExitFailure);
        }
        if (const auto registered = register_fiff_scheme(); !registered.ok()) {
            return reporter.error("failed", registered.text(), ScanExitFailure);
        }
        params->insert("device", "local");
    }
    auto command = raw ? mode.fileCommand([path](std::string_view) { return path; }) : mode.inlineCommand();
    const auto id = command.id;
    CommandRegistry registry;
    if (const auto added = registry.add(std::move(command)); !added) {
        return reporter.error("failed", added.error().message, ScanExitFailure);
    }
    const auto result = registry.invoke(id, *params);
    if (!result) {
        return reporter.error(result.error().code, result.error().message + " " + result.error().hint, ScanExitFailure);
    }
    Reporter::result(result->to_object());
    return ScanExitSuccess;
}

/** Only the local command line reads files. The service accepts inline objects, never client-supplied paths. */
int replay_ubm(const CommandLineParser& parser, const Reporter& reporter)
{
    for (const auto* option : {"setup", "uri", "duration", "record", "control", "grant-agents", "window", "port", "output", "registry-json", "presets"}) {
        if (parser.is_set(option)) {
            return reporter.error("usage", std::format("--{} cannot be combined with offline replay", option), ScanExitUsage);
        }
    }
    if (!parser.positional_arguments().empty() || parser.value("ubm-replay").empty() || parser.value("probe").empty()) {
        return reporter.error("usage", "use --headless --ubm-replay REPORT.json --probe PROBE.json without a project", ScanExitUsage);
    }
    std::optional<int> stride;
    if (parser.is_set("ubm-stride-samples")) {
        stride = to_int(parser.value("ubm-stride-samples"));
        if (!stride || *stride <= 0 || *stride >= ScanUBMWindow::length || parser.values("ubm-stride-samples").size() != 1) {
            return reporter.error("usage", "give --ubm-stride-samples once with an integer from 1 to 1599 (200 Hz)", ScanExitUsage);
        }
    }
    const bool fromRaw = stride || parser.is_set("ubm-raw") || parser.is_set("ubm-model");
    if (fromRaw && (parser.value("ubm-raw").empty() || parser.value("ubm-model").empty())) {
        return reporter.error("usage", "give both --ubm-raw RAW and --ubm-model MODEL.onnx to re-encode events", ScanExitUsage);
    }
    JSONObject params;
    for (const auto* option : {"ubm-replay", "probe"}) {
        const bool probe = std::string_view(option) == "probe";
        auto document = read_replay_object(parser, option, probe ? 1U : 16U);
        if (!document) {
            return reporter.error(document.error().code, document.error().message, ScanExitFailure);
        }
        params.insert(probe ? "probe" : "report", std::move(*document));
    }
    const auto outcome = [&]() -> CommandOutcome {
        if (fromRaw) {
            return scan_replay_raw_ubm(params, parser.value("ubm-raw"), parser.value("ubm-model"), stride);
        }
        CommandRegistry registry;
        if (const auto added = registry.add(scan_ubm_replay_command()); !added) {
            return std::unexpected(CommandError{"failed", added.error().message, {}});
        }
        return registry.invoke("scan.ubm.replay", params);
    }();
    if (!outcome) {
        return reporter.error(outcome.error().code, outcome.error().message + " " + outcome.error().hint, ScanExitFailure);
    }
    Reporter::result(outcome->to_object());
    return ScanExitSuccess;
}

/** @return The steady clock in milliseconds, the clock of the window's frames. */
std::int64_t steady_ms()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/**
 * @brief The window of MNE Scan without a host (--window): attached to this service as its operator's window, it
 * adds ui.inspect, ui.screenshot, ui.invoke and the other ui.* commands to the service's registry, so clients of the
 * service see and drive the window as a user would; the service's loop advances it.
 */
class HeadlessWindow
{
public:
    explicit HeadlessWindow(ScanWindow::Options options, CommandRegistry& registry)
    : m_window(std::move(options))
    , m_endpoint(m_window, registry, kName)
    {
        // Every layout of MNE Scan has the live traces ("raw"): the examples of the window's commands name them
        m_endpoint.set_example_tile("raw");
    }

    /** Attaches to the service. */
    void start()
    {
        m_window.start();
    }

    /** Advances the window by one frame. */
    void update()
    {
        const std::int64_t now = steady_ms();
        m_window.update(now);
        m_window.root().tick(now);
    }

private:
    ScanWindow m_window;
    viz::WindowEndpoint m_endpoint; /**< Goes before the window it draws. */
};

/** @return The options of the window of --window, attached to @p instance or, without one, never started. */
ScanWindow::Options headless_window_options(const std::optional<ApplicationInstance>& instance)
{
    ScanWindow::Options options;
    options.service.name = "mne_scan window (headless)";
    options.service.instance = instance;
    options.service.start_service = false;
    options.host = "headless";
    options.version = kVersion;
    return options;
}

/** Writes the session's new events; returns the last sequence written. */
std::uint64_t report_events(ScanSession& session, const Reporter& reporter, std::uint64_t cursor)
{
    for (const ScanEvent& event : session.events().since(cursor)) {
        reporter.line("event", event.to_json(), std::format("[{}] {} {}: {}", event.time, event.severity, event.kind, event.text));
        cursor = event.sequence;
    }
    return cursor;
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

int mne::run_headless(int argc, char* argv[])
{
    CommandLineParser parser("MNE Scan without a window: runs a setup, or serves as the acquisition service of the window and of agents.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"headless"}, "Run without a window (the acquisition service).", "", ""});
    parser.add_option({{"setup"}, "Name of the setup in the project; the first one if not given.", "name", ""});
    parser.add_option({{"uri"}, "Replace the URI of the setup's reference source, e.g. fiff:///data/raw.fif?realtime=0.", "uri", ""});
    parser.add_option({{"duration"}, "Stop after <seconds> of acquisition; 0 runs until the sources end or a stop.", "seconds", "0"});
    parser.add_option({{"record"}, "Record the setup's recording_output to <file> from the start.", "file", ""});
    parser.add_option({{"alpha-example"}, "Print a synthetic alpha feedback slot and frame grid as JSON for --alpha-replay.", "", ""});
    parser.add_option({{"alpha-replay"}, "Replay logged alpha feedback offline and print the gauge levels and timing report as JSON. No participant display.", "plan.json", ""});
    parser.add_option({{"alpha-raw"}, "Read one recorded EEG channel from FIFF with --alpha-replay and print all gauge updates.", "file.fif", ""});
    parser.add_option({{"imagery-example"}, "Print synthetic C3 and C4 trials as JSON for --imagery-replay.", "", ""});
    parser.add_option({{"imagery-replay"}, "Decode motor imagery offline and print signed cursor decisions as JSON. No participant display.", "plan.json", ""});
    parser.add_option({{"imagery-raw"}, "Read calibrated C3, C4 and cue pulses from this FIFF recording with --imagery-replay.", "file.fif", ""});
    parser.add_option({{"p300-example"}, "Print a synthetic EEG recording and flash plan as JSON for --p300-replay.", "", ""});
    parser.add_option({{"p300-replay"}, "Score P300 selections offline from a JSON plan with inline EEG or --p300-raw. Print one JSON result.", "plan.json", ""});
    parser.add_option({{"p300-raw"}, "Read calibrated EEG and trigger pulses from this FIFF recording, using symbol order from --p300-replay.", "file.fif", ""});
    parser.add_option({{"ubm-stream"}, "Observe this stream_source in a 200 Hz project with --ubm-calibration and --ubm-model. No participant outputs.", "node", ""});
    parser.add_option({{"ubm-calibration"}, "Frozen native Scan probe, SI statistics and ordered MNI305 features for --ubm-stream.", "calibration.json", ""});
    parser.add_option({{"ubm-replay"}, "Score an analyze.ubm.decode result offline with --probe and print JSON. No acquisition.", "report.json", ""});
    parser.add_option({{"probe"}, "Frozen probe exported with the --ubm-replay report.", "probe.json", ""});
    parser.add_option({{"ubm-raw"}, "With --ubm-model, re-encode held-out events from the original local recording, ignoring saved embeddings.", "raw", ""});
    parser.add_option({{"ubm-model"}, "Local ONNX encoder matching --ubm-raw or --ubm-stream.", "model.onnx", ""});
    parser.add_option({{"ubm-stride-samples"}, "Slide by 1–1599 samples at 200 Hz. Default 200 for --ubm-stream. Offline --ubm-raw allows 512 windows including events.", "N", ""});
    parser.add_option({{"control"}, "Open the control channel and write the instance file; without a setup, serve until scan.quit.", "", ""});
    parser.add_option({{"grant-agents"}, "With --control: the operator's grant for this session: agents may act from the start (the policy and the consent switch still refuse them; stimulation needs a protocol the operator confirms).", "", ""});
    parser.add_option({{"window"}, "With --control: run the window without showing it, attached to this service, which then serves its ui.* commands (ui.inspect, ui.screenshot); with --registry-json: list them.", "", ""});
    parser.add_option({{"port"}, "Port of the control channel; 0 lets the system choose.", "port", "0"});
    parser.add_option({{"output"}, "Folder of recordings and timestamped results written at the end of each run.", "dir", ""});
    parser.add_option({{"json"}, "Write progress, events and errors as JSON lines on standard output.", "", ""});
    parser.add_option({{"registry-json"}, "Write the command registry (with the setup's entries) as JSON to <file>; alone, write it and exit.", "file", ""});
    parser.add_option({{"presets"}, "Presets file; resources/mne_scan/presets.json if not given.", "file", ""});
    parser.add_positional_argument("project", "MNA project (.mna or .mnx) with the setup to run.");
    if (!parser.parse(argc, argv)) {
        std::fputs((parser.error_text() + "\n" + parser.help_text(kName)).c_str(), stderr);
        return ScanExitUsage;
    }
    if (parser.is_set("help")) {
        std::fputs(parser.help_text(kName).c_str(), stdout);
        return ScanExitSuccess;
    }
    if (parser.is_set("version")) {
        std::fputs(std::format("{} {}\n", kName, kVersion).c_str(), stdout);
        return ScanExitSuccess;
    }
    // Keep registry and raw-reader diagnostics out of the machine-readable stream.
    const Reporter reporter(parser.is_set("json"));
    const BCIReplay* replay = nullptr;
    for (const auto& mode : replays) {
        if (parser.is_set(mode.example) || parser.is_set(mode.plan) || (mode.raw && parser.is_set(mode.raw))) {
            if (replay) {
                return reporter.error("usage", "choose one offline workflow per invocation (alpha, motor imagery or P300)", ScanExitUsage);
            }
            replay = &mode;
        }
    }
    if ((parser.is_set("json") || parser.is_set("ubm-replay") || replay) && Log::level() < Log::Level::Warning) {
        Log::set_level(Log::Level::Warning);
    }
    const bool native = parser.is_set("ubm-stream") || parser.is_set("ubm-calibration");
    if (native) {
        for (const char* option : {"ubm-stream", "ubm-calibration", "ubm-model", "ubm-stride-samples"}) {
            if (parser.values(option).size() > 1)
                return reporter.error("usage", std::format("Give --{} only once.", option), ScanExitUsage);
        }
    }
    if (native && (replay || parser.is_set("ubm-replay") || parser.is_set("probe") || parser.is_set("ubm-raw") || parser.is_set("control") || parser.is_set("registry-json") || parser.is_set("record") || parser.positional_arguments().size() != 1 || parser.value("ubm-stream").empty() || parser.value("ubm-calibration").empty() || parser.value("ubm-model").empty())) {
        return reporter.error("usage", "Give one project, --ubm-stream NODE, --ubm-calibration FILE and --ubm-model MODEL.onnx without replay, recording or control options.", ScanExitUsage);
    }
    if (replay) {
        return replay_bci(parser, reporter, *replay);
    }
    if (!native && (parser.is_set("ubm-replay") || parser.is_set("probe") || parser.is_set("ubm-raw") || parser.is_set("ubm-model") || parser.is_set("ubm-stride-samples"))) {
        return replay_ubm(parser, reporter);
    }
    if (parser.positional_arguments().size() > 1) {
        return reporter.error("usage", "give at most one project", ScanExitUsage);
    }
    const double duration = to_double(parser.value("duration")).value_or(-1.0);
    const int port = to_int(parser.value("port")).value_or(-1);
    if (!std::isfinite(duration) || duration < 0.0) {
        return reporter.error("usage", "--duration requires a finite, non-negative number of seconds", ScanExitUsage);
    }
    if (port < 0 || port > 65535) {
        return reporter.error("usage", "--port requires an integer from 0 to 65535", ScanExitUsage);
    }
    const std::string project = parser.positional_arguments().empty() ? std::string() : parser.positional_arguments().front();
    const bool control = parser.is_set("control");
    const std::string registryFile = parser.value("registry-json");
    if (project.empty() && !control && registryFile.empty()) {
        return reporter.error("usage", "give a project to run, --control to serve commands, or --registry-json to write the registry", ScanExitUsage);
    }
    const bool grantAgents = parser.is_set("grant-agents");
    const bool window = parser.is_set("window");
    if (grantAgents && !control) {
        return reporter.error("usage", "--grant-agents lets agents on the control channel act; add --control", ScanExitUsage);
    }
    if (window && !control && registryFile.empty()) {
        return reporter.error("usage", "--window serves the window's commands on the control channel; add --control", ScanExitUsage);
    }

    // Check the observation inputs before a project can open a physical device.
    std::optional<ScanUBMStream::Calibration> calibration;
    std::optional<ScanUBMStream::Encoder> encoder;
    int stride = 200;
    if (native) {
        if (parser.is_set("ubm-stride-samples"))
            stride = to_int(parser.value("ubm-stride-samples")).value_or(0);
        if (stride <= 0 || stride >= ScanUBMWindow::length)
            return reporter.error("usage", "Use --ubm-stride-samples with an integer from 1 to 1599.", ScanExitUsage);
        const auto bundle = read_replay_object(parser, "ubm-calibration", 16);
        if (!bundle)
            return reporter.error(bundle.error().code, bundle.error().message, ScanExitFailure);
        auto loaded = ScanUBMStream::Calibration::fromJson(*bundle);
        if (!loaded)
            return reporter.error("calibration", loaded.error().what(), ScanExitFailure);
        calibration.emplace(std::move(*loaded));
        const auto model = parser.value("ubm-model");
        const auto path = path_from_utf8(model);
        std::error_code ec;
        if (path.extension() != ".onnx" || !std::filesystem::is_regular_file(path, ec))
            return reporter.error("model", "Use --ubm-model with a local .onnx file.", ScanExitFailure);
        auto bound = ScanUBMStream::loadEncoder(model);
        if (!bound)
            return reporter.error("model", bound.error().what(), ScanExitFailure);
        encoder.emplace(std::move(*bound));
    }

    ScanSession::Options options;
    options.version = kVersion;
    options.output_dir = parser.value("output");
    options.presets_file = parser.value("presets");
    options.agents_act = grantAgents;
    ScanSession session(options);
    std::unique_ptr<HeadlessWindow> headlessWindow;
    std::uint64_t cursor = 0;

    std::signal(SIGINT, on_scan_signal);
    std::signal(SIGTERM, on_scan_signal);

    if (!project.empty()) {
        auto loaded = session.load(project, parser.value("setup"), parser.value("uri"));
        cursor = report_events(session, reporter, cursor);
        if (!loaded) {
            return reporter.error("setup", loaded.error().message, ScanExitFailure);
        }
        reporter.line("loaded", *loaded, std::format("mne_scan: setup '{}' loaded", (*loaded)["setup"].to_string()));
    }
    if (!registryFile.empty()) {
        // The window's commands are listed by a window that never starts
        const std::unique_ptr<HeadlessWindow> listed = window ? std::make_unique<HeadlessWindow>(headless_window_options(std::nullopt), session.registry()) : nullptr;
        std::ofstream out(registryFile);
        out << JSONDocument(session.registry().to_json()).to_json();
        if (!out.good()) {
            return reporter.error("io", std::format("cannot write {}", registryFile), ScanExitFailure);
        }
        if (project.empty() && !control) {
            // Only the registry was asked for (the MCP gateway lists the commands before the service runs)
            return ScanExitSuccess;
        }
    }
    if (control) {
        auto instance = session.open_control_channel(static_cast<std::uint16_t>(port));
        cursor = report_events(session, reporter, cursor);
        if (!instance) {
            return reporter.error("control", instance.error().message, ScanExitControl);
        }
        reporter.line("control", JSONObject{{"port", static_cast<std::int64_t>(instance->port)}, {"instance_file", instance->file.string()}, {"agents", std::string(agent_grant_level_name(session.agent_grant().level()))}},
                      std::format("mne_scan: control channel on {} ({}){}", instance->endpoint(), instance->file.string(),
                                  grantAgents ? "; agents may act (--grant-agents)" : ""));
        if (grantAgents && session.agent_grant().level() == AgentGrantLevel::Refused) {
            reporter.line("warning", JSONObject{{"message", "--grant-agents grants nothing: the administrator's policy or the consent switch refuses agents"}},
                          "mne_scan: --grant-agents grants nothing: the administrator's policy or the consent switch refuses agents");
        }
        if (window) {
            headlessWindow = std::make_unique<HeadlessWindow>(headless_window_options(*instance), session.registry());
            headlessWindow->start();
            // The screenshots an agent writes are logged with the other files it writes (D67)
            session.guard_agent_writes("ui.screenshot", {"file"}, true, false);
        }
    }
    if (!project.empty()) {
        const std::string record = parser.value("record");
        const auto start = [&]() -> EngineExpected<JSONObject> {
            if (!native)
                return record.empty() ? session.start() : session.start_recording(record);
            return session.start_with_ubm(parser.value("ubm-stream"), std::move(calibration->channels), stride, calibration->probeJson, std::move(*encoder));
        };
        const auto started = start();
        if (!started) {
            report_events(session, reporter, cursor);
            return reporter.error(record.empty() ? "start" : "record", started.error().message, ScanExitFailure);
        }
    }

    // Serve: until the run ends (with a project), a client quits the service, or a signal
    const auto started = std::chrono::steady_clock::now();
    auto lastStatus = started;
    while (!g_interrupted.load() && !session.quit_requested()) {
        session.poll();
        if (headlessWindow) {
            headlessWindow->update();
        }
        cursor = report_events(session, reporter, cursor);
        const std::string state = session.state();
        if (duration > 0.0 && state == "running" && std::chrono::steady_clock::now() - started >= std::chrono::duration<double>(duration)) {
            std::ignore = session.stop();
        }
        if (!project.empty() && session.finished()) {
            break;
        }
        if (const auto now = std::chrono::steady_clock::now(); now - lastStatus >= std::chrono::seconds(1)) {
            lastStatus = now;
            if (state == "running") {
                const JSONObject status = session.status();
                JSONObject progress{{"run", status["run"]}, {"recording", status["recording"]["state"]}};
                if (native)
                    progress["ubm"] = status["ubm"];
                reporter.line("status", progress, {});
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (session.state() == "running") {
        std::ignore = session.stop();
    }
    // The window goes while the service it is attached to still answers
    headlessWindow.reset();
    session.poll();
    report_events(session, reporter, cursor);

    int exitCode = ScanExitSuccess;
    const JSONObject status = session.status();
    const JSONArray files = status["result_files"].to_array();
    const std::string runError = session.run_error();
    if (!runError.empty() && exitCode == ScanExitSuccess) {
        exitCode = reporter.error("run", runError, ScanExitFailure);
    }
    if (native && exitCode == ScanExitSuccess && !g_interrupted.load()) {
        const auto observation = session.final_ubm_report();
        if (!observation || !observation->latest || observation->stale || observation->failed || observation->dropped ||
            observation->discontinuities || observation->reportedLostSamples) {
            exitCode = reporter.error("ubm", "Incomplete UBM observation. Check the original sample clock, allow eight seconds after training and inspect the UBM loss counters.", ScanExitFailure);
        }
    }
    session.close_control_channel();
    JSONObject result{{"files", files}, {"status", status}, {"interrupted", g_interrupted.load()}};
    std::string prediction;
    if (native) {
        if (const auto final = session.final_ubm_report()) {
            result["ubm_final"] = scan_ubm_status_json(*final);
            if (exitCode == ScanExitSuccess && !g_interrupted.load() && final->latest) {
                const auto& decision = *final->latest;
                prediction = std::format(", final UBM condition {} at sample {} (200 Hz)", decision.predicted, decision.window.sample);
            }
        }
    }
    reporter.line("result", result,
                  std::format("mne_scan: done, {} samples in {} blocks; {} result file(s){}", status["run"]["samples"].to_integer(0),
                              status["run"]["blocks"].to_integer(0), files.size(), prediction));
    return exitCode;
}
