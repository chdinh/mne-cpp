//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_analyze_headless.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    mne_analyze --headless --control driven over the control channel as an agent drives it: the MNE sample
 *           data opened with analyze.sample.open, the dSPM of the 'Left Auditory' response with the MEG inverse
 *           operator and with the MEG and EEG inverse operator, each equal to mne.minimum_norm.apply_inverse (peak
 *           time, vertex, aparc label on the auditory cortex, position in MRI surface RAS, value), undo of a view
 *           command, ui.inspect, ui.screenshot (into MNE_CPP_FIGURE_DIR when it is set) and app.quit.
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
#include <cmath>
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

bool near(double a, double b, double tolerance)
{
    return std::abs(a - b) <= tolerance;
}

/** @return The instance of the application started as @p pid, waiting up to a minute for its file. */
std::optional<ApplicationInstance> instance_of(std::int64_t pid)
{
    for (int i = 0; i < 600 && process_running(pid); ++i) {
        for (const ApplicationInstance& instance : find_instances("mne_analyze")) {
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

/** Compares a peak of analyze.* with the estimate @p want of the oracle, whose values were generated with MNE-Python (mne.minimum_norm.apply_inverse); @p name says which in the output. */
void check_peak(const std::string& name, const JSONValue& got, const JSONValue& want)
{
    const JSONValue& peak = want["peak"];
    const JSONArray position = got["position_mm"].to_array(JSONArray());
    std::printf("%s: MNE-CPP %s vertex %lld '%s' %.1f ms dSPM %.4f at (%.2f, %.2f, %.2f) mm; MNE-Python %s vertex %lld '%s' %.1f ms dSPM %.4f\n", name.c_str(),
                got["hemisphere"].to_std_string().c_str(), static_cast<long long>(got["vertex"].to_integer()), got["label"].to_std_string().c_str(),
                got["time"].to_double() * 1000.0, got["value"].to_double(), position.size() == 3 ? position.at(0).to_double() : 0.0,
                position.size() == 3 ? position.at(1).to_double() : 0.0, position.size() == 3 ? position.at(2).to_double() : 0.0, peak["hemi"].to_integer() == 0 ? "lh" : "rh",
                static_cast<long long>(peak["vertex"].to_integer()), peak["label"].to_std_string().c_str(), want["peak_time"].to_double() * 1000.0, peak["value"].to_double());
    CHECK(got["sample"].to_integer() == want["peak_sample"].to_integer());
    CHECK(near(got["time"].to_double(), want["peak_time"].to_double(), 1e-6));
    CHECK(got["hemisphere"].to_std_string() == (peak["hemi"].to_integer() == 0 ? "lh" : "rh"));
    CHECK(got["vertex"].to_integer() == peak["vertex"].to_integer());
    CHECK(got["label"].to_std_string() == peak["label"].to_std_string());
    CHECK(near(got["value"].to_double(), peak["value"].to_double(), 1e-4 * std::abs(peak["value"].to_double())));
    CHECK(position.size() == 3);
    for (std::size_t k = 0; k < 3 && position.size() == 3; ++k) {
        CHECK(near(position.at(k).to_double(), peak["position_mm"].to_array().at(k).to_double(), 0.01));
    }
    CHECK(got["frame"].to_std_string() == "MRI (surface RAS)");
    // Where it lands: the auditory cortex of the left hemisphere about 100 ms after the tone
    CHECK(got["hemisphere"].to_std_string() == "lh");
    CHECK(got["label"].to_std_string() == "superiortemporal" || got["label"].to_std_string() == "transversetemporal");
    CHECK(got["time"].to_double() > 0.08 && got["time"].to_double() < 0.12);
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main()
{
    const TemporaryDirectory dir("test_analyze_headless");
    const JSONDocument oracle = read_json(ORACLE_FILE);
    const std::filesystem::path sample = resource_path("data") / "MNE-sample-data";
    // The application finds the sample data through the environment it inherits
#ifdef _WIN32
    _putenv_s("MNE_DATASETS_SAMPLE_PATH", utf8_from_path(sample.parent_path()).c_str());
#else
    setenv("MNE_DATASETS_SAMPLE_PATH", utf8_from_path(sample.parent_path()).c_str(), 1);
#endif

    const std::vector<std::string> args{"--headless", "--control"};
    const Expected<std::int64_t> pid = start_detached_process(MNE_ANALYZE_EXECUTABLE, args, dir.path() / "mne_analyze.log");
    CHECK(pid.has_value());
    const std::optional<ApplicationInstance> instance = pid ? instance_of(*pid) : std::nullopt;
    CHECK(instance.has_value());
    if (!instance) {
        std::fprintf(stderr, "mne_analyze --headless did not start\n");
        return 1;
    }
    EngineExpected<std::unique_ptr<ControlClient>> connected = ControlClient::connect(*instance, "test_analyze_headless", ControlClientKind::Operator, 10s);
    CHECK(connected.has_value());
    if (!connected) {
        return 1;
    }
    ControlClient& client = **connected;

    // The registry: the analyze.* commands are served
    const JSONValue commands = call(client, "ui.commands");
    bool served = false;
    for (const JSONValue& command : commands["commands"].to_array(JSONArray())) {
        served = served || command["id"].to_std_string() == "analyze.sample.open";
    }
    CHECK(served);

    // The sample data with the dSPM of the MEG inverse operator
    const JSONValue opened = call(client, "analyze.sample.open");
    check_peak("MEG inverse", opened["peak"], JSONValue(oracle.object()));
    const JSONValue status = call(client, "analyze.status");
    CHECK(status["head_to_mri"].to_std_string() == "sample_audvis_raw-trans.fif");

    // The MEG and EEG inverse operator, applied to the same response
    const std::filesystem::path megEeg = sample / "MEG" / "sample" / "sample_audvis-meg-eeg-oct-6-meg-eeg-inv.fif";
    const JSONValue file = call(client, "analyze.file.open", JSONObject{{"file", utf8_from_path(megEeg)}});
    CHECK(file["kind"].to_std_string() == "inverse");
    const JSONValue applied = call(client, "analyze.results.apply_inverse", JSONObject{{"method", "dSPM"}, {"snr", 3.0}, {"condition", 0}});
    CHECK(applied["method"].to_std_string() == "dSPM" && applied["condition"].to_std_string() == "Left Auditory");
    CHECK(applied["sources"].to_integer() == oracle["meg_eeg"]["nsource"].to_integer());
    check_peak("MEG and EEG inverse", applied["peak"], oracle["meg_eeg"]);

    // A view command and its undo, as the window's controls run them
    CHECK(!call(client, "analyze.view.surface", JSONObject{{"surface", "pial"}}).is_null());
    CHECK(call(client, "analyze.view.state")["surface"].to_std_string() == "pial");
    CHECK(!call(client, "edit.undo").is_null());
    CHECK(call(client, "analyze.view.state")["surface"].to_std_string() == "inflated");

    // The window state behind the headless frame, and a screenshot of it
    const JSONValue inspected = call(client, "ui.inspect");
    CHECK(inspected["application"].to_std_string() == "mne_analyze" && inspected["state"]["step"].to_std_string() == "results");
    CHECK(inspected["state"]["tiles_shown"].to_bool());
    const char* figures = std::getenv("MNE_CPP_FIGURE_DIR");
    const std::filesystem::path shots = figures != nullptr && *figures != '\0' ? path_from_utf8(figures) : dir.path();
    std::filesystem::create_directories(shots);
    const std::filesystem::path shot = shots / "mne_analyze_headless_meg_eeg.png";
    const JSONValue screenshot = call(client, "ui.screenshot", JSONObject{{"width", 1600}, {"height", 1000}, {"file", utf8_from_path(shot)}});
    CHECK(screenshot["width"].to_integer() == 1600 && std::filesystem::exists(shot) && std::filesystem::file_size(shot) > 10000);
    std::printf("wrote %s\n", utf8_from_path(shot).c_str());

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
        std::ifstream log(dir.path() / "mne_analyze.log");
        std::fprintf(stderr, "%s\n%d check(s) failed\n", std::string((std::istreambuf_iterator<char>(log)), std::istreambuf_iterator<char>()).c_str(), g_failures);
        return 1;
    }
    std::printf("test_analyze_headless: all checks passed\n");
    return 0;
}
