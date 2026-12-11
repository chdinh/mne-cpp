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
 *           command, ui.inspect, ui.screenshot (into MNE_CPP_FIGURE_DIR when it is set) and app.quit; the Anatomy step
 *           against MNE-Python; the Alignment step (analyze.coreg.*) against mne.coreg.Coregistration (MNE-Python 1.11,
 *           test_fwd_head_to_mri_fit/data/coreg_oracle.json): the fits, omission, undo, the saved -trans.fif and the views.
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
#include <mne/base/sha256.h>
#include <mne/core/constants.h>
#include <mne/fwd/fwd.h>
#include <mne/fwd/surface/head_to_mri_fit.h>
#include <mne/io/fiff/fiff_trans_io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <format>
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

/** @return The SHA-256 of integers as little-endian int32, in hex, as make_anatomy_oracle.py computes it. */
std::string sha(const std::vector<std::int32_t>& values)
{
    SHA256 hash;
    for (const std::int32_t value : values) {
        const auto bits = static_cast<std::uint32_t>(value);
        const std::array<std::byte, 4> bytes = {std::byte(bits & 0xFFU), std::byte((bits >> 8U) & 0xFFU), std::byte((bits >> 16U) & 0xFFU),
                                                std::byte((bits >> 24U) & 0xFFU)};
        hash.update(bytes);
    }
    std::string hex;
    for (const std::byte b : hash.digest()) {
        hex += std::format("{:02x}", std::to_integer<unsigned>(b));
    }
    return hex;
}

/** Runs a job of analyze.anatomy.* and @return its status once it ended. */
JSONValue run_job(ControlClient& client, const std::string& method, const JSONObject& params)
{
    const JSONValue started = call(client, method, params);
    const std::string job = started["job"].to_std_string();
    CHECK(!job.empty());
    const JSONValue status = call(client, "app.job", JSONObject{{"job", job}, {"wait_s", 600}}, 620s);
    std::printf("%s: %s in %.1f s\n", method.c_str(), status["state"].to_std_string().c_str(), status["seconds"].to_double());
    if (status["state"].to_std_string() == "failed") {
        std::fprintf(stderr, "%s failed: %s\n", method.c_str(), status["error"]["message"].to_std_string().c_str());
    }
    return status;
}

/** The Anatomy step driven over the control channel; the files it writes against MNE-Python (anatomy_oracle.json). */
void check_anatomy(ControlClient& client, const std::filesystem::path& dir, const std::filesystem::path& shots)
{
    const JSONDocument anatomy = read_json(ANATOMY_ORACLE_FILE);
    CHECK(call(client, "analyze.step", JSONObject{{"step", "anatomy"}})["available"].to_bool());
    const JSONValue status = call(client, "analyze.anatomy.status");
    CHECK(status["inputs"]["surf/lh.sphere"].to_bool() && status["inputs"]["bem/inner_skull.surf"].to_bool());

    // The oct6 source space with its patches, as mne.setup_source_space(add_dist="patch")
    const std::filesystem::path srcFile = dir / "sample-oct-6-src.fif";
    const JSONValue src = run_job(client, "analyze.anatomy.source_space", JSONObject{{"spacing", "oct6"}, {"file", utf8_from_path(srcFile)}});
    CHECK(src["state"].to_std_string() == "done" && src["result"]["hemispheres"].to_array(JSONArray()).size() == 2);
    // A file that exists is replaced only when asked
    CHECK(client.call("analyze.anatomy.source_space", JSONObject{{"file", utf8_from_path(srcFile)}}).error().code == "exists");
    const Expected<SourceSpaces> read = SourceSpaces::read(srcFile, false);
    const JSONValue wantSrc = anatomy["source_spaces"].to_array().at(0);
    CHECK(read && read->size() == 2);
    for (std::int32_t h = 0; read && h < 2; ++h) {
        const SourceSpaceHemisphere* hemi = read->hemisphereAt(h);
        const JSONValue want = wantSrc["hemispheres"].to_array().at(static_cast<std::size_t>(h));
        std::vector<std::int32_t> vertno;
        for (const VertexIndex v : hemi->vertno) {
            vertno.push_back(v.value());
        }
        std::vector<std::int32_t> wantVertno;
        const JSONArray wanted = want["vertno"].to_array();
        for (std::size_t i = 0; i < wanted.size(); ++i) {
            wantVertno.push_back(static_cast<std::int32_t>(wanted.at(i).to_integer()));
        }
        const Eigen::VectorXi nearest = hemi->nearestVertIdx();
        const bool sameNearest = sha(std::vector<std::int32_t>(nearest.data(), nearest.data() + nearest.size())) == want["nearest_sha256"].to_std_string();
        std::printf("source space %s: %d sources, MNE-Python %lld; vertno %s, nearest %s\n", h == 0 ? "lh" : "rh", hemi->nuse, static_cast<long long>(want["nuse"].to_integer()),
                    vertno == wantVertno ? "equal" : "DIFFER", sameNearest ? "equal" : "DIFFER");
        CHECK(vertno == wantVertno && sameNearest && hemi->coord_frame == 5);
    }

    // The three-layer ico-4 BEM model and its solution, as mne.make_bem_model and mne.make_bem_solution
    const std::filesystem::path bemFile = dir / "sample-5120-5120-5120-bem.fif";
    const JSONValue model = run_job(client, "analyze.anatomy.bem_model", JSONObject{{"file", utf8_from_path(bemFile)}});
    CHECK(model["state"].to_std_string() == "done" && model["result"]["surfaces"].to_array(JSONArray()).size() == 3);
    const JSONValue solved = run_job(client, "analyze.anatomy.bem_solution", JSONObject{{"file", utf8_from_path(dir / "sample-5120-5120-5120-bem-sol.fif")}});
    CHECK(solved["state"].to_std_string() == "done" && solved["result"]["unknowns"].to_integer() == 7686);
    std::unique_ptr<ConductorModel> conductor = ConductorModel::fwd_bem_load_three_layer_surfaces(dir / "sample-5120-5120-5120-bem-sol.fif");
    CHECK(conductor && conductor->fwd_bem_load_solution(dir / "sample-5120-5120-5120-bem-sol.fif", FWD_BEM_UNKNOWN) == 1);
    const JSONValue wantSol = anatomy["bem"].to_array().at(1)["solution"];
    if (conductor && conductor->solution.rows() == wantSol["nsol"].to_integer()) {
        double worst = 0.0;
        const JSONArray entries = wantSol["entries"].to_array();
        for (std::size_t e = 0; e < entries.size(); ++e) {
            const JSONArray entry = entries.at(e).to_array();
            worst = std::max(worst, std::abs(conductor->solution(entry.at(0).to_integer(), entry.at(1).to_integer()) - entry.at(2).to_double()));
        }
        std::printf("BEM solution: Frobenius %.7g, MNE-Python %.7g; largest entry difference %.2g\n", conductor->solution.cast<double>().norm(),
                    wantSol["frobenius"].to_double(), worst);
        CHECK(near(conductor->solution.cast<double>().norm(), wantSol["frobenius"].to_double(), 1e-4 * wantSol["frobenius"].to_double()) && worst < 1e-4);
    } else {
        CHECK(false);
    }

    // The dense head surface, as mne make_scalp_surfaces
    const JSONValue head = run_job(client, "analyze.anatomy.head", JSONObject{{"file", utf8_from_path(dir / "sample-head-dense.fif")}});
    CHECK(head["state"].to_std_string() == "done" && head["result"]["vertices"].to_integer() == anatomy["head"]["np"].to_integer());

    // A job cancelled at once ends cancelled, and its result is not applied
    const JSONValue again = call(client, "analyze.anatomy.source_space", JSONObject{{"spacing", "ico5"}, {"file", utf8_from_path(dir / "ico5-src.fif")}});
    const CommandOutcome cancelled = client.call("app.cancel", JSONObject{{"job", again["job"].to_std_string()}});
    const JSONValue ended = call(client, "app.job", JSONObject{{"job", again["job"].to_std_string()}, {"wait_s", 120}}, 130s);
    CHECK(!cancelled || ended["state"].to_std_string() == "cancelled");

    // Without FreeSurfer the FreeSurfer steps say why they do not run
    const CommandOutcome watershed = client.call("analyze.anatomy.watershed", JSONObject{});
    CHECK(watershed || watershed.error().code == "unavailable");

    // The step as the window shows it: the sources on the white matter, the BEM on the MRI
    CHECK(!call(client, "analyze.view.crosshair", JSONObject{{"x", -42.7}, {"y", -20.7}, {"z", 29.9}}).is_null());
    const std::filesystem::path shot = shots / "mne_analyze_headless_anatomy.png";
    CHECK(call(client, "ui.screenshot", JSONObject{{"width", 1600}, {"height", 1000}, {"file", utf8_from_path(shot)}})["width"].to_integer() == 1600);
    const std::filesystem::path mri = shots / "mne_analyze_headless_anatomy_mri.png";
    CHECK(call(client, "ui.screenshot", JSONObject{{"tile", "mri"}, {"width", 900}, {"height", 360}, {"file", utf8_from_path(mri)}})["width"].to_integer() == 900);
    std::printf("wrote %s and %s\n", utf8_from_path(shot).c_str(), utf8_from_path(mri).c_str());
    const JSONValue inspected = call(client, "ui.inspect");
    CHECK(inspected["state"]["step"].to_std_string() == "anatomy");
}

/** @return The 4 x 4 matrix of rows of JSON numbers. */
Eigen::Matrix4d matrix_of(const JSONValue& value)
{
    Eigen::Matrix4d m = Eigen::Matrix4d::Zero();
    const JSONArray rows = value.to_array(JSONArray());
    for (std::size_t r = 0; r < 4 && r < rows.size(); ++r) {
        const JSONArray row = rows.at(r).to_array(JSONArray());
        for (std::size_t c = 0; c < 4 && c < row.size(); ++c) {
            m(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = row.at(c).to_double();
        }
    }
    return m;
}

/** Compares the coregistration's transform and distances with a stage of coreg_oracle.json. */
void check_coreg_stage(const JSONValue& status, const JSONValue& want, const char* name)
{
    const double transform = (matrix_of(status["head_to_mri"]) - matrix_of(want["head_mri_t"])).cwiseAbs().maxCoeff();
    const JSONValue got = status["distances_mm"];
    const JSONValue expected = want["distances_mm"];
    std::printf("%-14s |dT| %.1e, distances mean %.4f median %.4f max %.4f mm (MNE-Python %.4f %.4f %.4f)\n", name, transform, got["mean"].to_double(), got["median"].to_double(),
                got["max"].to_double(), expected["mean"].to_double(), expected["median"].to_double(), expected["max"].to_double());
    CHECK(transform < 1e-8);
    CHECK(got["n"].to_integer() == expected["n"].to_integer());
    for (const char* stat : {"mean", "median", "max"}) {
        CHECK(near(got[stat].to_double(), expected[stat].to_double(), 1e-6));
    }
}

/** The Alignment step driven over the control channel against MNE-Python's mne.coreg.Coregistration (coreg_oracle.json). */
void check_coreg(ControlClient& client, const std::filesystem::path& sample, const std::filesystem::path& dir, const std::filesystem::path& shots)
{
    const JSONDocument coreg = read_json(COREG_ORACLE_FILE);
    const JSONValue stages = coreg["stages"];
    const JSONValue loaded = call(client, "analyze.coreg.digitization", JSONObject{{"file", utf8_from_path(sample / "MEG" / "sample" / "sample_audvis_raw.fif")}});
    CHECK(loaded["points"]["hsp"].to_integer() == coreg["points"]["hsp"].to_integer());
    CHECK(loaded["points"]["eeg"].to_integer() == coreg["points"]["eeg"].to_integer() && loaded["points"]["hpi"].to_integer() == coreg["points"]["hpi"].to_integer());
    CHECK(loaded["scalp_vertices"].to_integer() == coreg["scalp_vertices"].to_integer() && loaded["fiducials_source"].to_std_string() == "estimated");
    JSONValue status = call(client, "analyze.coreg.status");
    for (const char* name : {"lpa", "nasion", "rpa"}) {
        for (std::size_t c = 0; c < 3; ++c) {
            CHECK(near(status["mri_fiducials_mm"][name].to_array(JSONArray()).at(c).to_double(), coreg["mri_fiducials_mm"][name].to_array(JSONArray()).at(c).to_double(), 1e-6));
        }
    }
    check_coreg_stage(status, stages["start"], "start");
    CHECK(call(client, "analyze.status")["head_to_mri"].to_std_string() == "coregistration");

    // fit_fiducials(), fit_icp(nasion_weight=2) as a job, omit_head_shape_points(5 mm), fit_icp again
    CHECK(!call(client, "analyze.coreg.fit_fiducials").is_null());
    check_coreg_stage(call(client, "analyze.coreg.status"), stages["fit_fiducials"], "fit_fiducials");
    JSONValue fitted = run_job(client, "analyze.coreg.fit_icp", JSONObject{{"nasion_weight", 2.0}});
    CHECK(fitted["state"].to_std_string() == "done" && fitted["result"]["iterations"].to_integer() == stages["fit_icp"]["iterations"].to_integer());
    check_coreg_stage(fitted["result"], stages["fit_icp"], "fit_icp");
    const JSONValue omitted = call(client, "analyze.coreg.omit", JSONObject{{"distance", 5.0}});
    CHECK(omitted["omitted"].to_integer() == coreg["omit"]["omitted"].to_integer());
    check_coreg_stage(call(client, "analyze.coreg.status"), stages["omit"], "omit");
    fitted = run_job(client, "analyze.coreg.fit_icp", JSONObject{{"nasion_weight", 2.0}});
    CHECK(fitted["state"].to_std_string() == "done" && fitted["result"]["iterations"].to_integer() == stages["refit_icp"]["iterations"].to_integer());
    check_coreg_stage(fitted["result"], stages["refit_icp"], "refit_icp");
    status = call(client, "analyze.coreg.status");
    for (const char* name : {"lpa", "nasion", "rpa"}) {
        for (std::size_t c = 0; c < 3; ++c) {
            CHECK(near(status["fiducials_in_mri_mm"][name].to_array(JSONArray()).at(c).to_double(),
                       stages["refit_icp"]["fiducials_in_mri_mm"][name].to_array(JSONArray()).at(c).to_double(), 1e-6));
        }
    }

    // Undo takes the second fit back, redo makes it again; a nudge moves the translation by its millimetres
    CHECK(!call(client, "edit.undo").is_null());
    check_coreg_stage(call(client, "analyze.coreg.status"), stages["omit"], "undo");
    CHECK(!call(client, "edit.redo").is_null());
    check_coreg_stage(call(client, "analyze.coreg.status"), stages["refit_icp"], "redo");
    const double z = status["parameters"]["translation_mm"].to_array(JSONArray()).at(2).to_double();
    const JSONValue nudged = call(client, "analyze.coreg.nudge", JSONObject{{"dz", 1.0}});
    CHECK(near(nudged["parameters"]["translation_mm"].to_array(JSONArray()).at(2).to_double(), z + 1.0, 1e-9));
    CHECK(!call(client, "edit.undo").is_null());

    // The shipped transform, as far from the fit as MNE-Python's is
    const JSONValue shipped = call(client, "analyze.coreg.trans", JSONObject{{"file", utf8_from_path(sample / "MEG" / "sample" / "sample_audvis_raw-trans.fif")}});
    for (const char* stat : {"mean", "median", "max"}) {
        CHECK(near(shipped["distances_mm"][stat].to_double(), coreg["shipped"]["distances_mm"][stat].to_double(), 1e-4));
    }
    CHECK(!call(client, "edit.undo").is_null());

    // The transform and the MRI fiducials written and read back
    const std::filesystem::path transFile = dir / "sample-trans.fif";
    const JSONValue saved = call(client, "analyze.coreg.save", JSONObject{{"file", utf8_from_path(transFile)}});
    CHECK(!saved["id"].to_std_string().empty());
    const Expected<Transform> written = read_trans(transFile, FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
    CHECK(written.has_value() && (written->trans.cast<double>() - matrix_of(stages["refit_icp"]["head_mri_t"])).cwiseAbs().maxCoeff() < 1e-6);
    CHECK(client.call("analyze.coreg.save", JSONObject{{"file", utf8_from_path(transFile)}}).error().code == "exists");
    const std::filesystem::path fiducialsFile = dir / "sample-fiducials.fif";
    CHECK(!call(client, "analyze.coreg.fiducials.save", JSONObject{{"file", utf8_from_path(fiducialsFile)}}).is_null());
    const Expected<Eigen::Matrix3d> fiducials = read_mri_fiducials(fiducialsFile);
    CHECK(fiducials.has_value() && near(fiducials->row(1).x() * 1000.0, coreg["mri_fiducials_mm"]["nasion"].to_array(JSONArray()).at(0).to_double(), 1e-3));
    // A picked fiducial, undone
    CHECK(call(client, "analyze.coreg.fiducial", JSONObject{{"fiducial", "nasion"}, {"x", -0.4}, {"y", 92.5}, {"z", 35.5}})["fiducial"].to_std_string() == "nasion");
    CHECK(call(client, "analyze.coreg.status")["fiducials_source"].to_std_string() == "picked");
    CHECK(!call(client, "edit.undo").is_null());

    // The views: every point and fiducial in the brain, points near the planes of the MRI
    CHECK(!call(client, "analyze.view.crosshair", JSONObject{{"x", 7.2}, {"y", 95.2}, {"z", 14.6}}).is_null());
    const JSONValue inspected = call(client, "ui.inspect");
    CHECK(inspected["state"]["step"].to_std_string() == "alignment" && inspected["state"]["side_panel"].to_std_string() == "alignment");
    const std::int64_t points = coreg["points"]["hsp"].to_integer() + 3 + coreg["points"]["eeg"].to_integer() + coreg["points"]["hpi"].to_integer();
    CHECK(inspected["state"]["brain"]["coreg_markers"].to_integer() == points + 3);
    CHECK(inspected["state"]["mri"]["points"].to_integer() > 0);
    const std::filesystem::path shot = shots / "mne_analyze_headless_alignment.png";
    CHECK(call(client, "ui.screenshot", JSONObject{{"width", 1600}, {"height", 1000}, {"file", utf8_from_path(shot)}})["width"].to_integer() == 1600);
    const std::filesystem::path brain = shots / "mne_analyze_headless_alignment_brain.png";
    CHECK(call(client, "ui.screenshot", JSONObject{{"tile", "brain"}, {"width", 900}, {"height", 700}, {"file", utf8_from_path(brain)}})["width"].to_integer() == 900);
    std::printf("wrote %s and %s\n", utf8_from_path(shot).c_str(), utf8_from_path(brain).c_str());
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

    check_anatomy(client, dir.path(), shots);
    check_coreg(client, sample, dir.path(), shots);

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
