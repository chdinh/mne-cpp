//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_scan_imagery.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Motor imagery replay against causal MNE-Python and SciPy reference values.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "../common/scan_bci_recording.h"
#include "scan_alpha_replay.h"
#include "scan_imagery_replay.h"
#include <mne/acq/fiff/fiff_replay_backend.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/engine/command_registry.h>
#include <mne/engine/command_schema.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <string_view>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

class TestScanImagery
{
public:
    void reference()
    {
        CommandRegistry registry;
        const auto command = scan_imagery_replay_command();
        MNE_VERIFY(command.effects == EffectObserve && registry.add(command));
        const auto result = registry.invoke(command.id, command.examples.front());
        MNE_VERIFY2(result, result.error().message);
        MNE_VERIFY(check_json_schema(*result, command.result).empty());
        const auto& report = *result;
        MNE_COMPARE(report["settle_samples"].to_int(), 50);
        MNE_COMPARE(report["calibration_end"].to_integer(), 1309);
        // MNE-Python 1.13.2 construct_iir_filter(order=4, ftype=butter, output=sos,
        // f_pass=[8,30], sfreq=100, btype=bandpass). scipy.signal.sosfilt from rest,
        // numpy.cov on samples 50:150. ||log(scipy.linalg.eigvalsh(C, M))|| and
        // M^(1/2) (M^(-1/2) C M^(-1/2))^0.75 M^(1/2) by symmetric eigenpowers.
        // Upper triangle in V^2, then distances to left/right and signed cursor per model.
        constexpr double expected[6][9] = {
            {1.7373772762399598e-11, -2.666946403568001e-16, 4.538386945919943e-12, 6.937677097031536e-05, 1.9605151169593988, -0.9999292284814124, 6.937677097031536e-05, 1.9605151169593988, -0.9999292284814124},
            {4.343450662307153e-12, 3.054942152889789e-17, 1.8153669079649216e-11, 1.9605189744289546, 8.95840043523925e-05, 0.9999086161243487, 1.9605195902537274, 8.95840043523925e-05, 0.9999086161530522},
            {1.5636445522162822e-10, 9.17992188229256e-16, 4.5384507329483675e-12, 2.1972314775555466, 3.842317991572678, -0.27238563446266306, 2.1972287035722413, 3.8423182502288213, -0.27238625003506645},
            {3.9091158361007715e-11, 1.5192694206810173e-15, 1.8153899514577206e-11, 1.6060802141984991, 2.197230769210704, -0.15543050715308865, 1.6193772363486576, 2.197228089714917, -0.15140440365162183},
            {1.5636474653014779e-10, 1.780297831003337e-15, 4.538480718931719e-12, 2.197233342950855, 3.842317346958368, -0.2723851638096342, 0.5493090417214197, 2.380830411762291, -0.6250628678656687},
            {3.9091196719581285e-11, 1.6523541059142192e-15, 1.8153864319216027e-11, 1.6060790366695834, 2.1972317507475383, -0.15543108284332832, 1.8659390194666503, 0.5493080038291354, 0.5451330662819214}};
        const auto& decisions = report["decisions"].to_array();
        const auto saved = JSONDocument::from_json(JSONDocument(report.to_object()).to_json()).object();
        const auto& models = saved["scoring_models"].to_array();
        MNE_COMPARE(models.size(), std::size_t{7});
        MNE_COMPARE(models[0]["reason"].to_string(), "calibration");
        MNE_COMPARE(models[0]["sample"].to_integer(), 1312); // Last label arrived three samples after the EEG.
        // Independent 2x2 closed form. Whiten trial C by a Cholesky factor
        // of the saved prototype M and solve the symmetric eigenproblem by hand.
        const auto distance = [](const JSONValue& c, const JSONValue& m) {
            const double scale = m[0][0].to_double();
            const double ratio = m[0][1].to_double() / scale;
            const double residual = m[1][1].to_double() - ratio * m[0][1].to_double();
            const double a = c[0][0].to_double() / scale;
            const double b = (c[0][1].to_double() - ratio * c[0][0].to_double()) / std::sqrt(scale * residual);
            const double d = (c[1][1].to_double() - 2 * ratio * c[0][1].to_double() + ratio * ratio * c[0][0].to_double()) / residual;
            const double mean = (a + d) / 2;
            const double radius = std::hypot((a - d) / 2, b);
            return std::hypot(std::log(mean + radius), std::log(mean - radius));
        };
        MNE_COMPARE(decisions.size(), std::size_t{6});
        for (std::size_t i = 0; i < decisions.size(); ++i) {
            const auto& row = decisions[i];
            const auto& c = row["covariance_v2"];
            const auto& fixed = row["frozen"];
            const auto& adaptive = row["adaptive"];
            const std::array values{c[0][0], c[0][1], c[1][1], fixed["left_distance"], fixed["right_distance"], fixed["cursor"],
                                    adaptive["left_distance"], adaptive["right_distance"], adaptive["cursor"]};
            for (std::size_t j = 0; j < values.size(); ++j) {
                MNE_VERIFY(std::abs(values[j].to_double() - expected[i][j]) < (j < 3 ? 1e-23 : 1e-11));
            }
            MNE_COMPARE(row["window_begin"].to_integer(), 1370 + 160 * static_cast<int>(i));
            MNE_COMPARE(row["decision_sample"].to_integer(), 1469 + 160 * static_cast<int>(i));
            MNE_COMPARE(row["update_sample"].to_integer(), 1472 + 160 * static_cast<int>(i));
            MNE_COMPARE(row["model_version"].to_int(), 1 + static_cast<int>(i));
            MNE_COMPARE(models[i + 1]["version"].to_int(), 2 + static_cast<int>(i));
            MNE_COMPARE(models[i + 1]["sample"].to_integer(), row["update_sample"].to_integer());
            MNE_COMPARE(models[i + 1]["reason"].to_string(), "confirmed");
            const auto other = row["target"].to_string() == "left" ? "right_mean_v2" : "left_mean_v2";
            MNE_VERIFY(models[i + 1][other] == models[i][other]);
            const auto& trial = saved["decisions"][i]["covariance_v2"];
            for (const auto* key : {"frozen", "adaptive"}) {
                const auto& snapshot = models[std::string_view(key) == "frozen" ? 0 : row["model_version"].to_int() - 1];
                MNE_VERIFY(std::abs(distance(trial, snapshot["left_mean_v2"]) - row[key]["left_distance"].to_double()) < 1e-11);
                MNE_VERIFY(std::abs(distance(trial, snapshot["right_mean_v2"]) - row[key]["right_distance"].to_double()) < 1e-11);
            }
            MNE_VERIFY(row["update_ns"].is_integer() && row["update_ns"].to_integer() >= 0);
        }
        MNE_COMPARE(decisions[3]["target"].to_string(), "right");
        MNE_COMPARE(decisions[3]["adaptive"]["prediction"].to_string(), "left");
        MNE_COMPARE(decisions[5]["adaptive"]["prediction"].to_string(), "right");
        MNE_COMPARE(report["frozen"]["before_drift"]["balanced_accuracy"].to_double(), 1.0);
        MNE_COMPARE(report["frozen"]["after_drift"]["balanced_accuracy"].to_double(), 0.5);
        MNE_COMPARE(report["adaptive"]["after_drift"]["balanced_accuracy"].to_double(), 0.75);
        MNE_COMPARE(report["adaptive"]["held_out"]["confusion"][1][0].to_int(), 1);
    }

    void recorded()
    {
        TemporaryDirectory directory;
        MNE_VERIFY(directory.is_valid());
        MNE_VERIFY(register_fiff_scheme().ok());
        const auto raw = scan_imagery_replay_command();
        const auto& example = raw.examples.front();
        const auto path = utf8_from_path(directory.file_path("imagery 100%_raw.fif"));
        MNE_VERIFY(mne::test::write_imagery_recording(path, example["trials"].to_array()));
        const auto replayFile = [&](std::string_view name) {
            return name == "imagery" ? path : std::string{};
        };
        CommandRegistry registry;
        const auto alpha = scan_alpha_fif_command(replayFile);
        MNE_VERIFY(alpha.effects == EffectObserve && registry.add(alpha));
        const auto series = registry.invoke(alpha.id, alpha.examples.front());
        MNE_VERIFY2(series, series.error().message);
        MNE_VERIFY(check_json_schema(*series, alpha.result).empty());
        MNE_COMPARE((*series)["channel"].to_string(), "C3");
        MNE_COMPARE((*series)["baseline"].to_string(), "frozen");
        auto sliding = alpha.examples.front();
        sliding["baseline"] = "sliding";
        const auto rolling = registry.invoke(alpha.id, sliding);
        MNE_VERIFY(rolling && check_json_schema(*rolling, alpha.result).empty());
        MNE_COMPARE((*rolling)["baseline"].to_string(), "sliding");
        sliding["baseline"] = "unknown";
        MNE_VERIFY(!registry.invoke(alpha.id, sliding));
        MNE_COMPARE((*series)["updates"][0]["sample"].to_integer(), 990);
        MNE_COMPARE((*series)["updates"][0]["status"].to_string(), "rejected");
        MNE_VERIFY(!registry.invoke(alpha.id, {{"device", "imagery"}, {"channel", "STI 014"}}));

        const auto command = scan_imagery_fif_command(replayFile);
        MNE_VERIFY(command.effects == EffectObserve && registry.add(command));
        auto params = command.examples.front();
        params["left_code"] = 769;
        params["right_code"] = 770;
        params["drift_trial"] = 4;
        params["adaptation_step"] = 0.75;
        const auto unconfirmed = registry.invoke(command.id, params);
        MNE_VERIFY2(unconfirmed, unconfirmed.error().message);
        for (const auto& decision : (*unconfirmed)["decisions"].to_array()) {
            MNE_VERIFY(decision["adaptive"] == decision["frozen"]);
            MNE_COMPARE(decision["model_version"].to_int(), 1);
            MNE_COMPARE(decision["update_reason"].to_string(), "unconfirmed");
        }
        JSONArray confirmations{nullptr, nullptr};
        for (int i = 2; i < 8; ++i) {
            confirmations.append(1152 + 160 * i);
        }
        params["confirmed_samples"] = confirmations;
        const auto result = registry.invoke(command.id, params);
        MNE_VERIFY2(result, result.error().message);
        MNE_VERIFY(check_json_schema(*result, command.result).empty());
        MNE_COMPARE((*result)["first_sample"].to_integer(), 990);
        MNE_COMPARE((*result)["calibration_end"].to_integer(), 1309);
        MNE_COMPARE((*result)["left_code"].to_integer(), 769);
        const auto expected = raw.handler(example);
        MNE_VERIFY(expected && (*result)["frozen"] == (*expected)["frozen"] && (*result)["adaptive"] == (*expected)["adaptive"]);
        // Bit-for-bit equality to the same trials checked against SciPy in reference().
        for (int i = 0; i < 6; ++i) {
            auto row = (*result)["decisions"][i].to_object();
            auto reference = (*expected)["decisions"][i].to_object();
            row.remove("update_ns");
            reference.remove("update_ns");
            MNE_VERIFY(row == reference);
        }
        for (const auto& change : {JSONObject{{"device", path}}, JSONObject{{"c4", "C3"}}, JSONObject{{"c4", "STI 014"}},
                                   JSONObject{{"left_code", 770}}, JSONObject{{"right_code", 2}}, JSONObject{{"trial_samples", 151}},
                                   JSONObject{{"confirmed_samples", JSONArray{nullptr, nullptr, nullptr, nullptr}}}}) {
            auto bad = params;
            for (const auto& key : change.keys()) {
                bad[key] = change[key];
            }
            MNE_VERIFY(!registry.invoke(command.id, bad));
        }
        confirmations[7] = 2280; // one sample past the recording
        params["confirmed_samples"] = confirmations;
        MNE_VERIFY(!registry.invoke(command.id, params));
    }

    void noLeakage()
    {
        const auto command = scan_imagery_replay_command();
        auto params = command.examples.front();
        auto trials = params["trials"].to_array();
        auto missed = trials[5].to_object();
        missed.remove("confirmed_sample");
        trials[5] = missed;
        params["trials"] = trials;
        const auto unconfirmed = command.handler(params);
        const auto complete = command.handler(command.examples.front());
        MNE_VERIFY(unconfirmed && complete);
        const auto& rows = (*unconfirmed)["decisions"];
        MNE_COMPARE(rows[3]["update_reason"].to_string(), "unconfirmed");
        MNE_COMPARE((*unconfirmed)["scoring_models"].to_array().size(), std::size_t{6});
        MNE_COMPARE((*unconfirmed)["scoring_models"][4]["sample"].to_integer(), rows[4]["update_sample"].to_integer());
        MNE_VERIFY(!rows[3].to_object().contains("update_sample"));
        MNE_COMPARE(rows[4]["model_version"].to_int(), 4);
        for (int i = 0; i < 6; ++i) {
            MNE_VERIFY(rows[i]["frozen"] == (*complete)["decisions"][i]["frozen"]);
            if (i <= 3) {
                MNE_VERIFY(rows[i]["adaptive"] == (*complete)["decisions"][i]["adaptive"]);
            }
        }
        MNE_VERIFY(rows[4]["adaptive"] != (*complete)["decisions"][4]["adaptive"]);
        params.remove("adaptation_step");
        params.remove("drift_trial");
        const auto fixed = command.handler(params);
        MNE_VERIFY(fixed && !fixed->to_object().contains("adaptive"));
        MNE_COMPARE((*fixed)["scoring_models"].to_array().size(), std::size_t{1});
        MNE_VERIFY((*fixed)["decisions"][5]["frozen"] == rows[5]["frozen"]);
        auto matching = trials[1].to_object();
        matching["c3_v"] = trials[0]["c3_v"];
        matching["c4_v"] = trials[0]["c4_v"];
        trials[1] = matching;
        params["trials"] = trials;
        const auto tied = command.handler(params);
        MNE_VERIFY(tied && check_json_schema(*tied, command.result).empty());
        MNE_VERIFY((*tied)["decisions"][0]["frozen"]["prediction"].is_null());
        MNE_COMPARE((*tied)["decisions"][0]["frozen"]["cursor"].to_double(), 0.0);
        MNE_COMPARE((*tied)["frozen"]["held_out"]["confusion"][0][2].to_int(), 3);
    }

    void invalidTrials()
    {
        CommandRegistry registry;
        const auto command = scan_imagery_replay_command();
        MNE_VERIFY(registry.add(command));
        const auto original = command.examples.front();
        const auto& first = original["trials"][2];
        auto outlier = first["c3_v"].to_array();
        outlier[0] = 101e-6; // Bad warm-up samples also invalidate a trial.
        for (const auto& change : {JSONObject{{"first_sample", 1309}}, JSONObject{{"first_sample", 1312}}, JSONObject{{"first_sample", std::numeric_limits<std::int64_t>::max()}},
                                   JSONObject{{"confirmed_sample", 1468}}, JSONObject{{"target", "right"}}, JSONObject{{"c3_v", outlier}},
                                   JSONObject{{"c3_v", first["c4_v"]}}, JSONObject{{"c4_v", JSONArray{0}}}}) {
            auto params = original;
            auto trials = params["trials"].to_array();
            auto trial = first.to_object();
            for (const auto& key : change.keys()) {
                trial[key] = change[key];
            }
            trials[2] = trial;
            params["trials"] = trials;
            MNE_VERIFY(!registry.invoke(command.id, params));
        }
    }
};

MNE_TEST_MAIN(TestScanImagery, MNE_TEST(reference), MNE_TEST(recorded), MNE_TEST(noLeakage), MNE_TEST(invalidTrials))
