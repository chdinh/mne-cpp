//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_analyze_dipoles.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The Dipoles step of MNE Analyze (T16.1 A5) driven over the control channel of mne_analyze --headless,
 *           against MNE-Python and MNE-C.
 *
 * The expected dipoles were generated with MNE-Python 1.11 (test_analyze_core/data/make_dipole_oracle.py,
 * dipole_oracle.json): mne.fit_dipole of the 'Left Auditory' and 'Right Auditory' responses of the MNE sample data,
 * cropped to 70-80 ms, with sample_audvis-cov.fif, the one-layer sample-5120-bem-sol.fif and
 * sample_audvis_raw-trans.fif, as the tutorial "Source localization with equivalent current dipole (ECD) fit". Every
 * dipole's time, position in head and MRI coordinates, orientation, amplitude, goodness of fit, khi^2 and confidence
 * volume is compared, and where the best one lies: the hemisphere and aparc label of the nearest white matter vertex
 * and its distance to the inner skull. MNE-Python whitens with the noise of one trial, MNE-C and MNE-CPP with that of
 * the average: khi^2 is nave times MNE-Python's, the confidence volume nave^-3/2 times. The library reproduces MNE-C's
 * own fit of the left auditory response shipped with the sample data (sample_audvis_set1.dip) with MNE-C's settings.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"

#include <mne/base/json.h>
#include <mne/base/process.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/engine/application_instance.h>
#include <mne/engine/command_registry.h>
#include <mne/engine/control_channel.h>
#include <mne/inv/dipole_fit/dipole.h>
#include <mne/inv/dipole_fit/dipole_fit.h>
#include <mne/inv/dipole_fit/dipole_fit_settings.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <numbers>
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

JSONDocument read_json(const std::filesystem::path& path)
{
    std::ifstream in(path);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return JSONDocument::from_json(text);
}

Eigen::Vector3d vector_of(const JSONValue& value)
{
    const JSONArray a = value.to_array(JSONArray());
    return a.size() == 3 ? Eigen::Vector3d(a.at(0).to_double(), a.at(1).to_double(), a.at(2).to_double()) : Eigen::Vector3d::Constant(std::nan(""));
}

double angle_deg(const Eigen::Vector3d& a, const Eigen::Vector3d& b)
{
    return std::acos(std::clamp(a.normalized().dot(b.normalized()), -1.0, 1.0)) * 180.0 / std::numbers::pi;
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

} // namespace

//=============================================================================================================
/**
 * The Dipoles step of MNE Analyze against MNE-Python and MNE-C.
 */
class TestAnalyzeDipoles
{
public:
    void initTestCase()
    {
        m_sample = resource_path("data") / "MNE-sample-data";
        if (!std::filesystem::exists(m_sample / "MEG" / "sample" / "sample_audvis-ave.fif") ||
            !std::filesystem::exists(m_sample / "subjects" / "sample" / "bem" / "sample-5120-bem-sol.fif")) {
            MNE_SKIP("the MNE sample data is missing (resources/data/MNE-sample-data)");
        }
        m_oracle = read_json(DIPOLE_ORACLE_FILE);
        MNE_VERIFY(m_oracle.object().contains("conditions"));
        m_dir = std::make_unique<TemporaryDirectory>("test_analyze_dipoles");
#ifdef _WIN32
        _putenv_s("MNE_DATASETS_SAMPLE_PATH", utf8_from_path(m_sample.parent_path()).c_str());
#else
        setenv("MNE_DATASETS_SAMPLE_PATH", utf8_from_path(m_sample.parent_path()).c_str(), 1);
#endif
        const std::vector<std::string> args{"--headless", "--control"};
        const Expected<std::int64_t> pid = start_detached_process(MNE_ANALYZE_EXECUTABLE, args, m_dir->path() / "mne_analyze.log");
        MNE_VERIFY(pid.has_value());
        m_pid = *pid;
        const std::optional<ApplicationInstance> instance = instance_of(m_pid);
        MNE_VERIFY2(instance.has_value(), "mne_analyze --headless did not start");
        EngineExpected<std::unique_ptr<ControlClient>> connected = ControlClient::connect(*instance, "test_analyze_dipoles", ControlClientKind::Operator, 10s);
        MNE_VERIFY(connected.has_value());
        m_client = std::move(*connected);
        const char* figures = std::getenv("MNE_CPP_FIGURE_DIR");
        m_shots = figures != nullptr && *figures != '\0' ? path_from_utf8(figures) : m_dir->path();
        std::filesystem::create_directories(m_shots);
        // The subject, the evoked responses, the inverse operator and the head to MRI transform of the sample data
        MNE_VERIFY(call("analyze.sample.open").has_value());
    }

    void cleanupTestCase()
    {
        if (m_client) {
            static_cast<void>(call("app.quit"));
            m_client->close();
            for (int i = 0; i < 300 && process_running(m_pid); ++i) {
                std::this_thread::sleep_for(100ms);
            }
            MNE_CHECK(!process_running(m_pid));
        }
    }

    void fitMatchesMnePython_data()
    {
        mne::test::add_column<std::string>("condition");
        mne::test::add_column<int>("index");
        mne::test::add_column<std::string>("hemisphere");
        mne::test::new_row("left auditory") << std::string("left_auditory") << 0 << std::string("rh");
        mne::test::new_row("right auditory") << std::string("right_auditory") << 1 << std::string("lh");
    }

    void fitMatchesMnePython()
    {
        MNE_FETCH(std::string, condition);
        MNE_FETCH(int, index);
        MNE_FETCH(std::string, hemisphere);
        const JSONValue want = m_oracle["conditions"][condition];
        const std::optional<JSONValue> fit = run_job("analyze.dipoles.fit", JSONObject{{"condition", index}, {"tmin", 0.07}, {"tmax", 0.08}});
        MNE_VERIFY(fit.has_value());
        const JSONValue& got = *fit;
        MNE_COMPARE(got["condition"].to_std_string(), want["comment"].to_std_string());
        const JSONArray dipoles = got["dipoles"].to_array(JSONArray());
        const JSONArray times = want["times_ms"].to_array(JSONArray());
        MNE_COMPARE(dipoles.size(), times.size());
        const double nave = static_cast<double>(want["nave"].to_integer());
        MNE_COMPARE(got["nave"].to_integer(), want["nave"].to_integer());
        std::printf("%s (nave %.0f): MNE-CPP vs MNE-Python %s\n", condition.c_str(), nave, want["comment"].to_std_string().c_str());
        std::printf("   t/ms   |head| mm |MRI| mm  ori/deg  amp nAm (Py)     GOF %% (Py)      khi2/nave (Py)   vol mm3 x nave^1.5 (Py)\n");
        double worstPosition = 0.0;
        for (std::size_t i = 0; i < dipoles.size(); ++i) {
            const JSONValue& dip = dipoles.at(i);
            const Eigen::Vector3d head = vector_of(dip["head_mm"]);
            const Eigen::Vector3d mri = vector_of(dip["position_mm"]);
            const double headError = (head - vector_of(want["pos_head_mm"].to_array().at(i))).norm();
            const double mriError = (mri - vector_of(want["pos_mri_mm"].to_array().at(i))).norm();
            const double angle = angle_deg(vector_of(dip["orientation"]), vector_of(want["ori"].to_array().at(i)));
            const double amplitude = dip["amplitude_nam"].to_double();
            const double gof = dip["gof"].to_double();
            const double khi2 = dip["khi2"].to_double() / nave;
            const double volume = dip["conf_vol_mm3"].to_double() * std::pow(nave, 1.5);
            const double wantAmplitude = want["amplitude_nam"].to_array().at(i).to_double();
            const double wantGof = want["gof"].to_array().at(i).to_double();
            const double wantKhi2 = want["khi2"].to_array().at(i).to_double();
            const double wantVolume = want["conf_vol_mm3"].to_array().at(i).to_double();
            std::printf("  %6.2f  %8.3f  %8.3f  %6.2f  %7.2f (%7.2f)  %6.2f (%6.2f)  %7.3f (%7.3f)  %9.1f (%9.1f)\n", dip["time_ms"].to_double(), headError, mriError, angle,
                        amplitude, wantAmplitude, gof, wantGof, khi2, wantKhi2, volume, wantVolume);
            MNE_CHECK(std::abs(dip["time_ms"].to_double() - times.at(i).to_double()) < 1e-3);
            MNE_CHECK(headError < 0.5);
            MNE_CHECK(mriError < 0.5);
            MNE_CHECK(angle < 1.0);
            MNE_CHECK(std::abs(amplitude - wantAmplitude) < 0.01 * wantAmplitude);
            MNE_CHECK(std::abs(gof - wantGof) < 0.2);
            MNE_CHECK(std::abs(khi2 - wantKhi2) < 0.01 * wantKhi2);
            MNE_CHECK(std::abs(volume - wantVolume) < 0.01 * wantVolume);
            MNE_CHECK(dip["frame"].to_std_string() == "MRI (surface RAS)");
            worstPosition = std::max(worstPosition, mriError);
        }
        // Where the best dipole lies: the auditory cortex of the hemisphere opposite to the ear stimulated
        const JSONValue& best = got["best"];
        const JSONValue& wantBest = want["best"];
        MNE_COMPARE(best["index"].to_integer(), wantBest["index"].to_integer());
        MNE_COMPARE(best["hemisphere"].to_std_string(), hemisphere);
        MNE_COMPARE(best["hemisphere"].to_std_string(), std::string(wantBest["nearest_white"]["hemi"].to_integer() == 0 ? "lh" : "rh"));
        MNE_COMPARE(best["label"].to_std_string(), wantBest["nearest_white"]["label"].to_std_string());
        MNE_VERIFY(std::abs(best["inner_skull_mm"].to_double() - wantBest["inner_skull_mm"].to_double()) < 0.5);
        MNE_VERIFY(best["inner_skull_mm"].to_double() > 0.0);
        std::printf("best: %.2f ms, GOF %.2f %% (MNE-Python %.2f %%), MRI (%.2f, %.2f, %.2f) mm, %s %s vertex %lld %.2f mm from it (MNE-Python %s vertex %lld), %.1f mm inside the "
                    "inner skull (MNE-Python %.1f); largest position difference %.3f mm\n",
                    best["time_ms"].to_double(), best["gof"].to_double(), wantBest["gof"].to_double(), vector_of(best["position_mm"]).x(), vector_of(best["position_mm"]).y(),
                    vector_of(best["position_mm"]).z(), best["hemisphere"].to_std_string().c_str(), best["label"].to_std_string().c_str(), static_cast<long long>(best["vertex"].to_integer()),
                    best["white_distance_mm"].to_double(), wantBest["nearest_white"]["label"].to_std_string().c_str(), static_cast<long long>(wantBest["nearest_white"]["vertex"].to_integer()),
                    best["inner_skull_mm"].to_double(), wantBest["inner_skull_mm"].to_double(), worstPosition);
        // The views: the step's tiles, the dipoles in the brain and at the MRI crosshair
        const JSONValue inspected = *call("ui.inspect");
        MNE_COMPARE(inspected["state"]["step"].to_std_string(), std::string("dipoles"));
        MNE_COMPARE(inspected["state"]["dipoles"]["count"].to_integer(), static_cast<std::int64_t>(dipoles.size()));
        MNE_VERIFY(inspected["state"]["mri"]["dipoles"].to_integer() >= 3);
        bool placed = false;
        for (const JSONValue& layer : inspected["state"]["brain"]["placed"].to_array(JSONArray())) {
            placed = placed || layer.to_std_string() == "dipoles";
        }
        MNE_VERIFY(placed);
        // The crosshair of the view state is in metres
        const Eigen::Vector3d crosshair = vector_of((*call("analyze.view.state"))["crosshair"]) * 1000.0;
        MNE_VERIFY((crosshair - vector_of(best["position_mm"])).norm() < 1e-3);
        for (const char* tile : {"brain", "mri", "dipoles"}) {
            const std::filesystem::path shot = m_shots / std::format("mne_analyze_dipoles_{}_{}.png", condition, tile);
            const std::optional<JSONValue> drawn = call("ui.screenshot", JSONObject{{"tile", tile}, {"width", 900}, {"height", 700}, {"file", utf8_from_path(shot)}});
            MNE_VERIFY(drawn.has_value() && (*drawn)["width"].to_integer() == 900);
        }
    }

    void selectUndoRedo()
    {
        const JSONValue before = *call("analyze.status");
        const std::optional<JSONValue> selected = call("analyze.dipoles.select", JSONObject{{"index", 0}});
        MNE_VERIFY(selected.has_value());
        MNE_COMPARE((*selected)["index"].to_integer(), std::int64_t{0});
        const JSONValue view = *call("analyze.view.state");
        MNE_VERIFY((vector_of(view["crosshair"]) * 1000.0 - vector_of((*selected)["position_mm"])).norm() < 1e-3);
        MNE_VERIFY(std::abs(view["time"].to_double() * 1000.0 - (*selected)["time_ms"].to_double()) < 1e-3);
        const JSONValue after = *call("analyze.status");
        MNE_VERIFY(call("edit.undo").has_value());
        MNE_VERIFY(*call("analyze.status") == before);
        MNE_VERIFY(call("edit.redo").has_value());
        MNE_VERIFY(*call("analyze.status") == after);
        const std::optional<JSONValue> detail = call("analyze.dipoles.inspect");
        MNE_VERIFY(detail.has_value() && (*detail)["selected"].to_bool() && (*detail)["voxel"].to_array(JSONArray()).size() == 3);
    }

    void fitUndoRedo()
    {
        const JSONValue before = *call("analyze.status");
        const std::optional<JSONValue> fit = run_job("analyze.dipoles.fit", JSONObject{{"condition", 0}, {"tmin", 0.07}, {"tmax", 0.075}});
        MNE_VERIFY(fit.has_value());
        MNE_COMPARE((*fit)["count"].to_integer(), std::int64_t{4});
        const JSONValue after = *call("analyze.status");
        MNE_VERIFY(call("edit.undo").has_value());
        MNE_VERIFY(*call("analyze.status") == before);
        MNE_VERIFY(call("edit.redo").has_value());
        MNE_VERIFY(*call("analyze.status") == after);
    }

    void saveAndLoad()
    {
        const JSONValue shown = *call("analyze.dipoles.list");
        for (const char* extension : {"bdip", "dip"}) {
            const std::filesystem::path file = m_dir->path() / std::format("fit.{}", extension);
            const std::optional<JSONValue> saved = call("analyze.dipoles.save", JSONObject{{"file", utf8_from_path(file)}, {"overwrite", true}});
            MNE_VERIFY(saved.has_value() && (*saved)["format"].to_std_string() == extension);
            const std::optional<JSONValue> loaded = call("analyze.dipoles.load", JSONObject{{"file", utf8_from_path(file)}});
            MNE_VERIFY(loaded.has_value());
            MNE_COMPARE((*loaded)["count"].to_integer(), shown["count"].to_integer());
            const JSONArray a = shown["dipoles"].to_array(JSONArray());
            const JSONArray b = (*loaded)["dipoles"].to_array(JSONArray());
            for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
                // .dip keeps 0.01 mm, 0.001 nAm and 0.1 %; .bdip single precision with the confidence volume
                const bool binary = std::string(extension) == "bdip";
                MNE_CHECK((vector_of(a.at(i)["head_mm"]) - vector_of(b.at(i)["head_mm"])).norm() < (binary ? 1e-4 : 0.01));
                MNE_CHECK(std::abs(a.at(i)["gof"].to_double() - b.at(i)["gof"].to_double()) < (binary ? 1e-4 : 0.06));
                MNE_CHECK(!binary || std::abs(a.at(i)["conf_vol_mm3"].to_double() - b.at(i)["conf_vol_mm3"].to_double()) < 1e-3 * a.at(i)["conf_vol_mm3"].to_double());
            }
            MNE_COMPARE((*loaded)["method"].to_std_string(), std::string("file"));
            MNE_VERIFY(call("edit.undo").has_value());
        }
    }

    void sessionDocument()
    {
        // The dipoles go into the session document and come back with it, the selected one too
        const JSONValue listed = *call("analyze.dipoles.list");
        const std::filesystem::path document = m_dir->path() / "dipoles-session.json";
        MNE_VERIFY(call("app.save", JSONObject{{"file", utf8_from_path(document)}}).has_value());
        MNE_VERIFY(call("app.open", JSONObject{{"file", utf8_from_path(document)}}).has_value());
        const JSONValue restored = *call("analyze.dipoles.list");
        MNE_COMPARE(restored["count"].to_integer(), listed["count"].to_integer());
        MNE_COMPARE(restored["selected"].to_integer(), listed["selected"].to_integer());
        MNE_COMPARE(restored["condition"].to_std_string(), listed["condition"].to_std_string());
        MNE_VERIFY((vector_of(restored["best"]["position_mm"]) - vector_of(listed["best"]["position_mm"])).norm() < 1e-6);
        MNE_VERIFY(std::abs(restored["best"]["conf_vol_mm3"].to_double() - listed["best"]["conf_vol_mm3"].to_double()) < 1e-6);
    }

    void refusesBadInput()
    {
        expect_error("analyze.dipoles.fit", JSONObject{{"tmin", 0.08}, {"tmax", 0.07}}, "invalid_params", "tmin <= tmax");
        expect_error("analyze.dipoles.fit", JSONObject{{"condition", 9}}, "invalid_params", "Left Auditory");
        expect_error("analyze.dipoles.fit", JSONObject{{"tmin", 5.0}, {"tmax", 6.0}}, "invalid_params", "the responses run from");
        expect_error("analyze.dipoles.fit", JSONObject{{"meg", false}}, "invalid_params", "at least one");
        expect_error("analyze.dipoles.select", JSONObject{{"index", 99}}, "invalid_params", "analyze.dipoles.list");
        expect_error("analyze.dipoles.load", JSONObject{{"file", utf8_from_path(m_sample / "MEG" / "sample" / "sample_audvis-cov.fif")}}, "invalid_params", ".dip or .bdip");
        expect_error("analyze.dipoles.save", JSONObject{{"file", utf8_from_path(m_dir->path() / "fit.txt")}}, "invalid_params", ".dip or .bdip");
    }

    void reproducesMneC()
    {
        // MNE-C's sample_audvis_set1.dip: mne_dipole_fit --meas sample_audvis-ave.fif --set 1 --meg --tmin 40 --tmax 96
        // --bmin -200 --bmax 0 --noise sample_audvis-cov.fif --bem sample-5120-bem-sol.fif --mri sample_audvis_raw-trans.fif,
        // with MNE-C's defaults (regularisation 0.1, guess grid 10 mm, two simplex passes)
        const std::filesystem::path meg = m_sample / "MEG" / "sample";
        const Dipole reference = Dipole::read_dipoles_dip(meg / "sample_audvis_set1.dip");
        MNE_COMPARE(reference.size(), 34);
        DipoleFitSettings settings;
        settings.measname = utf8_from_path(meg / "sample_audvis-ave.fif");
        settings.setno = 1;
        settings.include_meg = true;
        settings.tmin = 0.040f;
        settings.tmax = 0.096f;
        settings.bmin = -0.2f;
        settings.bmax = 0.0f;
        settings.noisename = utf8_from_path(meg / "sample_audvis-cov.fif");
        settings.bemname = utf8_from_path(m_sample / "subjects" / "sample" / "bem" / "sample-5120-bem-sol.fif");
        settings.mriname = utf8_from_path(meg / "sample_audvis_raw-trans.fif");
        MNE_VERIFY(settings.checkIntegrity());
        int reports = 0;
        const Dipole fitted = DipoleFit(&settings).calculateFit([&reports](float fraction, const std::string&) {
            reports += fraction >= 0.0f && fraction <= 1.0f ? 1 : 0;
            return true;
        });
        MNE_COMPARE(fitted.size(), reference.size());
        MNE_VERIFY(reports >= fitted.size());
        int same = 0;
        double worst = 0.0;
        for (int i = 0; i < fitted.size() && i < reference.size(); ++i) {
            const double distance = static_cast<double>((fitted[i].rd - reference[i].rd).norm()) * 1000.0;
            worst = std::max(worst, distance);
            same += distance < 0.02 ? 1 : 0;
            MNE_CHECK(std::abs(fitted[i].time - reference[i].time) < 1e-4f);
            // The .dip file has 0.1 % of goodness of fit
            MNE_CHECK(std::abs(fitted[i].good - reference[i].good) < 0.0006f);
        }
        std::printf("MNE-C sample_audvis_set1.dip: %d of %d dipoles within 0.02 mm, the largest difference %.2f mm (a time where the two simplex passes stop on a flat "
                    "goodness of fit)\n",
                    same, fitted.size(), worst);
        MNE_VERIFY(same >= fitted.size() - 1);
        MNE_VERIFY(worst < 3.0);
        // A cancelled fit returns no dipoles
        DipoleFitSettings again = settings;
        MNE_VERIFY(DipoleFit(&again).calculateFit([](float, const std::string&) { return false; }).empty());
    }

private:
    std::optional<JSONValue> call(const std::string& method, const JSONObject& params = {}, std::chrono::milliseconds timeout = 300s)
    {
        const CommandOutcome outcome = m_client->call(method, params, timeout);
        if (!outcome) {
            std::fprintf(stderr, "%s: %s (%s)\n", method.c_str(), outcome.error().message.c_str(), outcome.error().hint.c_str());
            return std::nullopt;
        }
        return *outcome;
    }

    std::optional<JSONValue> run_job(const std::string& method, const JSONObject& params)
    {
        const std::optional<JSONValue> started = call(method, params);
        if (!started) {
            return std::nullopt;
        }
        const std::optional<JSONValue> status = call("app.job", JSONObject{{"job", (*started)["job"].to_std_string()}, {"wait_s", 600}}, 620s);
        if (!status || (*status)["state"].to_std_string() != "done") {
            std::fprintf(stderr, "%s did not finish: %s\n", method.c_str(), status ? (*status)["error"]["message"].to_std_string().c_str() : "no status");
            return std::nullopt;
        }
        return (*status)["result"];
    }

    void expect_error(const std::string& method, const JSONObject& params, const std::string& code, const std::string& hint)
    {
        const JSONValue before = *call("analyze.status");
        const CommandOutcome outcome = m_client->call(method, params, 60s);
        MNE_CHECK(!outcome.has_value());
        if (!outcome) {
            std::printf("%s refused: %s: %s (%s)\n", method.c_str(), outcome.error().code.c_str(), outcome.error().message.c_str(), outcome.error().hint.c_str());
            MNE_CHECK(outcome.error().code == code);
            MNE_CHECK(outcome.error().hint.find(hint) != std::string::npos);
        }
        MNE_CHECK(*call("analyze.status") == before);
    }

    std::filesystem::path m_sample;
    std::filesystem::path m_shots;
    JSONDocument m_oracle;
    std::unique_ptr<TemporaryDirectory> m_dir;
    std::unique_ptr<ControlClient> m_client;
    std::int64_t m_pid = 0;
};

MNE_TEST_MAIN(TestAnalyzeDipoles, MNE_TEST_DATA(fitMatchesMnePython), MNE_TEST(selectUndoRedo), MNE_TEST(fitUndoRedo), MNE_TEST(saveAndLoad), MNE_TEST(sessionDocument), MNE_TEST(refusesBadInput),
              MNE_TEST(reproducesMneC))
