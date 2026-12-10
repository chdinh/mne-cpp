//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_browse_headless.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    mne_browse --headless --control driven over its control channel as an agent would drive it: the MNE
 *           sample data opened, its events found, the four conditions averaged with MNE's standard epochs and the
 *           noise covariance computed - against MNE-Python (test_browse_core/data/browse_oracle.json) - an edit
 *           undone, the window state inspected and drawn, and app.quit.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/json.h>
#include <mne/base/process.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/engine/application_instance.h>
#include <mne/engine/command_registry.h>
#include <mne/engine/control_channel.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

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

int g_failures = 0; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables): counted by CHECK

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (false)

JSONDocument read_json(const std::filesystem::path& path)
{
    std::ifstream in(path);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return JSONDocument::from_json(text);
}

void set_environment(const char* name, const std::string& value)
{
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1); // NOLINT(concurrency-mt-unsafe): before the process starts
#endif
}

/** @return The instance of the application started as @p pid, waiting up to a minute for its file. */
std::optional<ApplicationInstance> instance_of(std::int64_t pid)
{
    for (int i = 0; i < 600 && process_running(pid); ++i) {
        for (const ApplicationInstance& instance : find_instances("mne_browse")) {
            if (instance.pid == pid) {
                return instance;
            }
        }
        std::this_thread::sleep_for(100ms);
    }
    return std::nullopt;
}

/** @return The result of @p method, or an empty value after printing the error. */
JSONValue call(ControlClient& client, const std::string& method, const JSONObject& params = {}, std::chrono::milliseconds timeout = 300s)
{
    const CommandOutcome outcome = client.call(method, params, timeout);
    if (!outcome) {
        std::fprintf(stderr, "%s: %s (%s)\n", method.c_str(), outcome.error().message.c_str(), outcome.error().hint.c_str());
        ++g_failures;
        return JSONValue();
    }
    return *outcome;
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main()
{
    const TemporaryDirectory dir("test_browse_headless");
    const JSONDocument oracleDocument = read_json(ORACLE_FILE);
    const JSONValue oracle(oracleDocument.object());
    const std::filesystem::path raw = resource_path("data") / "MNE-sample-data" / "MEG" / "sample" / "sample_audvis_raw.fif";
    // The application writes its instance file where this test looks for it
    set_environment("MNE_CPP_SETTINGS_DIR", utf8_from_path(dir.path() / "settings"));

    const std::vector<std::string> args{"--headless", "--control"};
    const Expected<std::int64_t> pid = start_detached_process(MNE_BROWSE_EXECUTABLE, args, dir.path() / "mne_browse.log");
    CHECK(pid.has_value());
    const std::optional<ApplicationInstance> instance = pid ? instance_of(*pid) : std::nullopt;
    CHECK(instance.has_value());
    if (!instance) {
        std::fprintf(stderr, "mne_browse --headless did not start\n");
        return 1;
    }
    EngineExpected<std::unique_ptr<ControlClient>> connected = ControlClient::connect(*instance, "test_browse_headless", ControlClientKind::Operator, 10s);
    CHECK(connected.has_value());
    if (!connected) {
        return 1;
    }
    ControlClient& client = **connected;

    // The commands of the palette and menus: the invocable browse.* commands
    int served = 0;
    for (const JSONValue& command : call(client, "ui.commands")["commands"].to_array(JSONArray())) {
        served += command["id"].to_std_string().starts_with("browse.") ? 1 : 0;
    }
    CHECK(served >= 30);

    // The sample data: its events as mne.find_events
    const JSONValue opened = call(client, "browse.open", JSONObject{{"file", utf8_from_path(raw)}});
    CHECK(opened["channels"].to_integer() == 376);
    call(client, "browse.events.find", JSONObject{{"stim_channel", "STI 014"}});
    const JSONValue info = call(client, "browse.info");
    std::printf("events: %lld (MNE-Python %lld)\n", static_cast<long long>(info["events"]["count"].to_integer()),
                static_cast<long long>(oracle["events"]["count"].to_integer()));
    CHECK(info["events"]["count"].to_integer() == oracle["events"]["count"].to_integer());
    for (const char* id : {"1", "2", "3", "4", "5", "32"}) {
        CHECK(info["events"]["by_id"][id].to_integer() == oracle["events"]["by_id"][id].to_integer());
    }

    // The four conditions with MNE's standard epochs: nave as mne.Epochs(...).average()
    call(client, "browse.average.parameters", JSONObject{{"tmin", -0.2}, {"tmax", 0.5}, {"baseline", true}, {"baseline_max", 0.0}, {"reject_grad", 4000.0}, {"reject_mag", 4000.0}, {"reject_eog", 150.0}, {"proj", true}});
    const JSONValue averaged = call(client, "browse.average", JSONObject{{"conditions", JSONArray{JSONObject{{"name", "auditory/left"}, {"id", 1}}, JSONObject{{"name", "auditory/right"}, {"id", 2}}, JSONObject{{"name", "visual/left"}, {"id", 3}}, JSONObject{{"name", "visual/right"}, {"id", 4}}}}});
    const JSONArray averages = averaged["averages"].to_array(JSONArray());
    CHECK(averages.size() == 4);
    for (const JSONValue& average : averages) {
        const std::string name = average["name"].to_std_string();
        std::printf("nave %s: %lld (MNE-Python %lld)\n", name.c_str(), static_cast<long long>(average["nave"].to_integer()),
                    static_cast<long long>(oracle["evoked"][name]["nave"].to_integer()));
        CHECK(average["nave"].to_integer() == oracle["evoked"][name]["nave"].to_integer());
    }

    // The noise covariance of the raw data: nfree as mne.compute_raw_covariance(tstep=0.2)
    const JSONValue covariance = call(client, "browse.covariance.raw", JSONObject{{"tstep", 0.2}});
    CHECK(covariance["nfree"].to_integer() == oracle["covariance_raw"]["nfree"].to_integer());

    // An edit and its undo, as the window's controls run them
    call(client, "browse.bads.set", JSONObject{{"channel", "MEG 0113"}, {"bad", true}});
    CHECK(call(client, "browse.info")["bads"].to_array(JSONArray()).size() == 3);
    call(client, "edit.undo");
    CHECK(call(client, "browse.info")["bads"].to_array(JSONArray()).size() == 2);

    // The window state behind the headless frame, and screenshots of it
    call(client, "browse.step", JSONObject{{"step", "average"}});
    const JSONValue inspected = call(client, "ui.inspect");
    CHECK(inspected["application"].to_std_string() == "mne_browse" && inspected["state"]["step"].to_std_string() == "average");
    const char* figures = std::getenv("MNE_CPP_FIGURE_DIR"); // NOLINT(concurrency-mt-unsafe): read-only
    const std::filesystem::path shots = figures != nullptr && *figures != '\0' ? path_from_utf8(figures) : dir.path();
    std::filesystem::create_directories(shots);
    std::this_thread::sleep_for(1s); // the side panel slides in
    for (const auto& [name, tile] : {std::pair{"mne_browse_headless_average", ""}, std::pair{"mne_browse_headless_averages_tile", "averages"}}) {
        const std::filesystem::path shot = shots / (std::string(name) + ".png");
        const JSONValue screenshot = call(client, "ui.screenshot", JSONObject{{"width", 1600}, {"height", 1000}, {"tile", tile}, {"file", utf8_from_path(shot)}});
        CHECK(screenshot["width"].to_integer() == 1600 && std::filesystem::exists(shot) && std::filesystem::file_size(shot) > 10000);
        std::printf("wrote %s\n", utf8_from_path(shot).c_str());
    }

    // app.quit ends the process
    CHECK(!call(client, "app.quit").is_null());
    client.close();
    bool ended = false;
    for (int i = 0; i < 300 && !ended; ++i) {
        ended = !process_running(*pid);
        std::this_thread::sleep_for(100ms);
    }
    CHECK(ended);
    if (g_failures > 0) {
        std::ifstream log(dir.path() / "mne_browse.log");
        std::fprintf(stderr, "%s\n%d check(s) failed\n", std::string((std::istreambuf_iterator<char>(log)), std::istreambuf_iterator<char>()).c_str(), g_failures);
        return 1;
    }
    std::printf("test_browse_headless: all checks passed\n");
    return 0;
}
