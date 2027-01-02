//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Implements mne_compute_cmne application.
 *
 *           Computes Contextual Minimum-Norm Estimate (CMNE) source time
 *           courses from evoked data, or trains / fine-tunes the LSTM model.
 *
 *           Three modes of operation:
 *             compute   – Apply dSPM + LSTM correction → write STC files
 *             train     – Train CMNE LSTM from FIFF files → export ONNX
 *             finetune  – Continue training from an existing model
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/fwd/fwd.h>
#include <mne/inv/inv.h>
#include <mne/io/io.h>
#include <mne/ml/ml.h>
#include <mne/pybridge/pybridge.h>

#ifdef MNE_USE_ONNXRUNTIME
#include <mne/ml/backends/onnx/ml_onnx.h>
#endif

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <limits>
#include <print>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace Eigen;
using namespace mne;

//=============================================================================================================
// HELPERS
//=============================================================================================================

static int unique_sensor(const StringList& names, std::string_view name)
{
    const int row = channel_index(names, name);
    if (row < 0 || std::ranges::count_if(names, [&](const auto& candidate) { return same_channel(candidate, name); }) != 1)
        return -1;
    return row;
}

//=============================================================================================================

static JSONObject estimate_peak(const Forward& fwd, const SourceEstimate& stc)
{
    Eigen::Index row = 0, sample = 0;
    if (stc.data.cwiseAbs().maxCoeff(&row, &sample) == 0.0)
        return {}; // No location can be inferred for a silent response.
    const int space = row >= stc.nVerticesLh ? 1 : 0;
    const auto& src = fwd.src[space];
    const int vertex = stc.vertices[static_cast<std::size_t>(row)].value();
    return JSONObject{{"source", static_cast<int>(row)}, {"space", space}, {"vertex", vertex}, {"fiff_coord_frame", src.coord_frame}, {"position_m", JSONArray{src.rr(vertex, 0), src.rr(vertex, 1), src.rr(vertex, 2)}}, {"sample", static_cast<int>(sample)}, {"time_s", stc.tmin + static_cast<double>(sample) * stc.tstep}, {"value", stc.data(row, sample)}};
}

//=============================================================================================================

static bool overlaps_input(const CommandLineParser& parser, const std::string& output)
{
    std::error_code ec;
    for (const char* option : {"fwd", "cov", "evoked", "onnx", "epochs", "finetune"}) {
        const auto input = parser.value(option);
        if (!input.empty() && std::filesystem::equivalent(path_from_utf8(input), path_from_utf8(output), ec))
            return true;
    }
    return false;
}

//=============================================================================================================

static bool file_exists(const std::filesystem::path& path)
{
    std::error_code ec;
    return std::filesystem::exists(path, ec);
}

//=============================================================================================================

static std::string resolve_script_dir()
{
    const std::filesystem::path relPath = "scripts/ml/training/cmne";
    const std::filesystem::path marker = "pyproject.toml";

    // 1) Binary lives in <root>/out/<config>/bin/ → go up 4 levels to repo root
    std::filesystem::path dir = executable_dir();
    for (int i = 0; i < 5 && !dir.empty(); ++i) {
        const std::filesystem::path candidate = dir / relPath;
        if (file_exists(candidate / marker))
            return utf8_from_path(candidate);
        const std::filesystem::path parent = dir.parent_path();
        if (parent == dir)
            break;
        dir = parent;
    }

    // 2) Relative to working directory (works when cwd is repo root)
    if (file_exists(relPath / marker)) {
        std::error_code ec;
        return utf8_from_path(std::filesystem::absolute(relPath, ec));
    }

    return {};
}

//=============================================================================================================
// COMPUTE MODE
//=============================================================================================================

static int do_compute(const CommandLineParser& parser)
{
    // ── Validate required arguments ────────────────────────────────────
    const std::string fwdPath = parser.value("fwd");
    const std::string covPath = parser.value("cov");
    const std::string evokedPath = parser.value("evoked");
    const std::string outPrefix = parser.value("out");

    if (fwdPath.empty() || covPath.empty() || evokedPath.empty()) {
        return parser.fail("usage", "--fwd, --cov, and --evoked are required for compute mode.");
    }
    if (outPrefix.empty()) {
        return parser.fail("usage", "--out is required for compute mode.");
    }

    if (!iequals(parser.value("method"), "dSPM"))
        return parser.fail("usage", "Compute mode supports --method dSPM only. Select other inverse methods during training.");
    const int setno = to_int(parser.value("setno")).value_or(-1);
    if (setno < 0)
        return parser.fail("usage", "--setno must be a nonnegative, zero-based data set number.");

    auto fwdRead = Forward::read(path_from_utf8(fwdPath), {.force_fixed = true, .surf_ori = true});
    if (!fwdRead)
        return parser.fail(fwdRead.error());
    const Forward& fwd = *fwdRead;
    auto covRead = read_cov(path_from_utf8(covPath));
    if (!covRead)
        return parser.fail(covRead.error());
    const Covariance& noiseCov = *covRead;
    auto evokedRead = read_evoked(path_from_utf8(evokedPath), setno, {}, false);
    if (!evokedRead)
        return parser.fail(evokedRead.error());
    const Evoked& evoked = *evokedRead;
    const auto& names = fwd.sol.row_names;
    const bool diagonal = noiseCov.diag && static_cast<Eigen::Index>(noiseCov.data.extent(1)) == 1;
    if (std::ssize(names) != static_cast<Eigen::Index>(fwd.sol.data.extent(0)) || std::ssize(evoked.ch_names()) != static_cast<Eigen::Index>(evoked.data.extent(0)) ||
        std::ssize(noiseCov.names) != static_cast<Eigen::Index>(noiseCov.data.extent(0)) || (!diagonal && static_cast<Eigen::Index>(noiseCov.data.extent(0)) != static_cast<Eigen::Index>(noiseCov.data.extent(1))))
        return parser.fail("format", "Forward, covariance and evoked matrices must match their channel lists.");
    const int nSources = static_cast<int>(static_cast<Eigen::Index>(fwd.sol.data.extent(1)));
    const auto vertno = fwd.src.get_vertno();
    const auto vertices = fwd.src.all_vertices();
    if (nSources <= 0 || std::ssize(vertices) != nSources || vertno.empty() || vertno.size() > 2 ||
        (vertno.size() == 2 && (fwd.src.hemiOf(0) != 0 || fwd.src.hemiOf(1) != 1)) ||
        (vertno.size() == 1 && fwd.src[0].type == FIFFV_MNE_SPACE_SURFACE))
        return parser.fail("format", "Expected ordered cortical hemispheres or a single volume or discrete space.");
    for (std::size_t i = 0; i < vertno.size(); ++i) {
        const auto& src = fwd.src[static_cast<int>(i)];
        for (const auto vertex : vertno[i])
            if (vertex.value() < 0 || vertex.value() >= src.rr.rows() || !src.rr.row(vertex.value()).allFinite() || src.coord_frame != fwd.coord_frame)
                return parser.fail("format", "Invalid source vertex or coordinate frame in the forward solution.");
    }
    if (static_cast<Eigen::Index>(evoked.data.extent(1)) == 0 || std::ssize(evoked.times) != static_cast<Eigen::Index>(evoked.data.extent(1)) || !Eigen::Map<const Eigen::RowVectorXf>(evoked.times.data(), std::ssize(evoked.times)).allFinite() ||
        !(evoked.info.sfreq > 0) || !std::isfinite(evoked.info.sfreq))
        return parser.fail("format", "Expected evoked samples with a valid time axis and positive sampling rate.");
    const float tmin = evoked.times[0];
    const float tstep = 1.0f / evoked.info.sfreq;

    // Picking a set need not reorder rows. Explicitly match each good forward
    // sensor in both files and apply the same permutation to both covariance axes.
    std::vector<int> gainRows, evokedRows, covRows;
    for (int i = 0; i < std::ssize(names); ++i) {
        const auto& name = names[i];
        if (has_channel(fwd.info.bads, name) || has_channel(evoked.info.bads, name) || has_channel(noiseCov.bads, name))
            continue;
        const int e = unique_sensor(evoked.ch_names(), name), c = unique_sensor(noiseCov.names, name);
        if (name.empty() || e < 0 || c < 0 || unique_sensor(names, name) != i)
            return parser.fail("format", std::format("Expected one channel named '{}' in each input. Check missing or duplicate sensors.", name));
        gainRows.push_back(i);
        evokedRows.push_back(e);
        covRows.push_back(c);
    }
    const int nChannels = static_cast<int>(gainRows.size());
    if (nChannels == 0)
        return parser.fail("format", "No usable forward channels remain after excluding bad sensors.");
    MatrixXd matGain(nChannels, nSources), matEvoked(nChannels, static_cast<Eigen::Index>(evoked.data.extent(1))), matNoiseCovPicked(nChannels, nChannels);
    StringList sensors;
    for (int i = 0; i < nChannels; ++i) {
        sensors.push_back(evoked.ch_names()[evokedRows[i]]);
        matGain.row(i) = Eigen::Map<const Eigen::MatrixXd>(fwd.sol.data.data_handle(), static_cast<Eigen::Index>(fwd.sol.data.extent(0)), static_cast<Eigen::Index>(fwd.sol.data.extent(1))).row(gainRows[i]);
        matEvoked.row(i) = Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).row(evokedRows[i]);
        for (int j = 0; j < nChannels; ++j)
            matNoiseCovPicked(i, j) = diagonal ? (i == j ? noiseCov.data[covRows[i], 0] : 0.0) : noiseCov.data[covRows[i], covRows[j]];
    }
    if (!matGain.allFinite() || !matEvoked.allFinite() || !matNoiseCovPicked.allFinite() ||
        (matNoiseCovPicked.diagonal().array() <= 0).any())
        return parser.fail("format", "Check finite sensor data and gain, and positive noise variances for all good sensors.");
    // Apply the same SSP and EEG reference to all three operands after
    // excluding bad sensors. Projecting the evoked response alone biases dSPM.
    auto projections = evoked.info.projs;
    projections.insert(projections.end(), noiseCov.projs.begin(), noiseCov.projs.end());
    for (auto& projection : projections)
        projection.active = true;
    mne::Matrix<double> projector;
    if (Projection::make_projector(projections, sensors, projector, {}) > 0) {
        matGain = Eigen::Map<const Eigen::MatrixXd>(projector.data_handle(), static_cast<Eigen::Index>(projector.extent(0)), static_cast<Eigen::Index>(projector.extent(1))) * matGain;
        matEvoked = Eigen::Map<const Eigen::MatrixXd>(projector.data_handle(), static_cast<Eigen::Index>(projector.extent(0)), static_cast<Eigen::Index>(projector.extent(1))) * matEvoked;
        matNoiseCovPicked = Eigen::Map<const Eigen::MatrixXd>(projector.data_handle(), static_cast<Eigen::Index>(projector.extent(0)), static_cast<Eigen::Index>(projector.extent(1))) * matNoiseCovPicked * Eigen::Map<const Eigen::MatrixXd>(projector.data_handle(), static_cast<Eigen::Index>(projector.extent(0)), static_cast<Eigen::Index>(projector.extent(1))).transpose();
    }
    if (!parser.json_output())
        std::println("{} channels, {} sources, {} samples (tmin={:g} s, tstep={:g} ms)", nChannels, nSources, matEvoked.cols(), tmin, tstep * 1000.0f);

    // ── Configure CMNE settings ────────────────────────────────────────
    const double snr = to_double(parser.value("snr")).value_or(0.0);
    const std::string methodStr = parser.value("method");
    const int lookBack = to_int(parser.value("look-back")).value_or(0);
    const std::string onnxPath = parser.value("onnx");

    CMNESettings settings;
    settings.lambda2 = 1.0 / (snr * snr);
    settings.method = 1; // dSPM
    settings.lookBack = lookBack;
    settings.numSources = nSources;
    settings.onnxModelPath = onnxPath;

    if (!parser.json_output())
        std::print("Settings: method={}, SNR={:g}, lambda2={:g}, look-back={}\n", methodStr, snr, settings.lambda2, lookBack);

    if (!onnxPath.empty()) {
        if (!file_exists(path_from_utf8(onnxPath))) {
            return parser.fail("io", std::format("ONNX model not found: {}", onnxPath));
        }
#ifdef MNE_USE_ONNXRUNTIME
        mne::register_onnx_backend(); // CMNE runs the model through InferenceModel; this program provides the backend
        if (!parser.json_output())
            std::print("ONNX model: {}\n", onnxPath);
#else
        return parser.fail("usage", std::format("this build has no ONNX backend (mne_ml_onnx needs ONNX Runtime) to run {}", onnxPath));
#endif
    } else if (!parser.json_output()) {
        std::print("\n"
                   "NOTE: No ONNX model specified (--onnx).\n"
                   "  Writing the paper's control estimate (no LSTM) instead of CMNE.\n"
                   "  For CMNE, train a model first:\n"
                   "\n"
                   "    mne_compute_cmne --mode train --fwd <fwd.fif> --cov <cov.fif> \\\n"
                   "                     --epochs <epo.fif> --onnx-out cmne_lstm.onnx\n"
                   "\n"
                   "  Then re-run compute with:\n"
                   "\n"
                   "    mne_compute_cmne --mode compute --fwd <fwd.fif> --cov <cov.fif> \\\n"
                   "                     --evoked <ave.fif> --onnx cmne_lstm.onnx --out <prefix>\n"
                   "\n");
    }

    // ── Compute CMNE ───────────────────────────────────────────────────
    if (!parser.json_output())
        std::print("Computing CMNE inverse solution …\n");
    std::fflush(stdout);

    CMNE result = CMNE::compute(
        matEvoked, matGain, matNoiseCovPicked, {}, settings);
    if (result.stcCmne.empty())
        return parser.fail("computation", "CMNE failed. Check the covariance and the model source count and look-back.");

    JSONArray files;
    const bool cortical = vertno.size() == 2;
    for (SourceEstimate* stc : {&result.stcDspm, &result.stcCmne}) {
        if (stc->data.rows() != nSources || stc->data.cols() != matEvoked.cols() || !stc->data.allFinite() ||
            stc->data.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max())
            return parser.fail("computation", "Source estimates exceed the finite STC range or have inconsistent dimensions.");
        stc->vertices = vertices;
        stc->nVerticesLh = static_cast<int>(vertno[0].size());
        stc->tmin = tmin;
        stc->tstep = tstep;

        const auto base = outPrefix + (stc == &result.stcDspm ? "-dspm" : "-cmne");
        if (cortical) {
            files.append(base + "-lh.stc");
            files.append(base + "-rh.stc");
        } else {
            files.append(base + "-vl.stc");
        }
    }
    for (const auto& file : files)
        if (overlaps_input(parser, std::string(file.to_string())))
            return parser.fail("usage", "Choose a distinct output prefix to avoid overwriting input data.");
    for (const auto& label : {"dspm", "cmne"}) {
        const auto& stc = std::string_view(label) == "dspm" ? result.stcDspm : result.stcCmne;
        const auto base = outPrefix + "-" + label;
        const auto written = cortical ? stc.write_hemisphere_pair(path_from_utf8(base)) : stc.write(path_from_utf8(base + "-vl.stc"));
        if (!written)
            return parser.fail(written.error());
        if (!parser.json_output())
            std::println("Wrote {}{}", base, cortical ? "-{lh,rh}.stc" : "-vl.stc");
    }
    JSONObject report{{"files", files}, {"mode", "compute"}, {"method", "dSPM"}, {"snr", snr}, {"sources", nSources}, {"channels", nChannels}, {"samples", static_cast<int>(matEvoked.cols())}, {"unit", "1"}, {"tmin_s", tmin}, {"tstep_s", tstep}, {"context", onnxPath.empty() ? "control" : "lstm"}, {"dspm_peak", estimate_peak(fwd, result.stcDspm)}, {"cmne_peak", estimate_peak(fwd, result.stcCmne)}};
    if (onnxPath.empty())
        report["look_back_samples"] = lookBack;
    parser.print_result(report);
    return 0;
}

//=============================================================================================================
// TRAIN / FINETUNE MODE
//=============================================================================================================

static int do_train(const CommandLineParser& parser, bool finetune)
{
    // ── Validate required arguments ────────────────────────────────────
    const std::string fwdPath = parser.value("fwd");
    const std::string covPath = parser.value("cov");
    const std::string epochsPath = parser.value("epochs");
    const std::string onnxOutPath = parser.value("onnx-out");

    if (fwdPath.empty() || covPath.empty() || epochsPath.empty()) {
        return parser.fail("usage", std::format("--fwd, --cov, and --epochs are required for {} mode.", finetune ? "finetune" : "train"));
    }
    if (onnxOutPath.empty()) {
        return parser.fail("usage", std::format("--onnx-out is required for {} mode.", finetune ? "finetune" : "train"));
    }

    const std::string finetuneOnnxPath = finetune
        ? parser.value("finetune")
        : std::string();

    if (finetune && finetuneOnnxPath.empty()) {
        return parser.fail("usage", "--finetune <onnx_path> is required in finetune mode.");
    }

    if (finetune && !file_exists(path_from_utf8(finetuneOnnxPath))) {
        return parser.fail("io", std::format("Fine-tune model not found: {}", finetuneOnnxPath));
    }

    // ── Resolve training script ────────────────────────────────────────
    const std::string cmneDir = resolve_script_dir();
    if (cmneDir.empty()) {
        return parser.fail("io", "Cannot find CMNE training package (scripts/ml/training/cmne/).");
    }

    const std::filesystem::path scriptPath = path_from_utf8(cmneDir) / "train_cmne_lstm.py";
    if (!file_exists(scriptPath)) {
        return parser.fail("io", std::format("Training script not found: {}", utf8_from_path(scriptPath)));
    }

    // ── Read settings from CLI ─────────────────────────────────────────
    const double snr = to_double(parser.value("snr")).value_or(0.0);
    const std::string methodStr = parser.value("method");
    const int lookBack = to_int(parser.value("look-back")).value_or(0);
    const int hiddenSize = to_int(parser.value("hidden")).value_or(0);
    const int numLayers = to_int(parser.value("layers")).value_or(0);
    const int trainEpochs = to_int(parser.value("train-epochs")).value_or(0);
    const double lr = to_double(parser.value("lr")).value_or(0.0);
    const int batchSize = to_int(parser.value("batch")).value_or(0);
    const std::string gtStcPfx = parser.value("gt-stc");
    const std::string pythonExe = parser.value("python");

    if (hiddenSize <= 0 || numLayers <= 0 || trainEpochs <= 0 || batchSize <= 0 || !(lr > 0) || !std::isfinite(lr))
        return parser.fail("usage", "Use positive integer --hidden, --layers, --train-epochs, --batch and a positive finite --lr.");
    if (methodStr != "MNE" && methodStr != "dSPM" && methodStr != "sLORETA" && methodStr != "eLORETA")
        return parser.fail("usage", "Choose --method MNE, dSPM, sLORETA or eLORETA.");

    // ── Build Python script arguments ──────────────────────────────────
    mne::StringList args = {
        "--fwd", fwdPath,
        "--cov", covPath,
        "--epochs", epochsPath,
        "--out", onnxOutPath,
        "--look-back", std::to_string(lookBack),
        "--method", methodStr,
        "--snr", std::format("{}", snr),
        "--hidden", std::to_string(hiddenSize),
        "--layers", std::to_string(numLayers),
        "--train-epochs", std::to_string(trainEpochs),
        "--lr", std::format("{}", lr),
        "--batch", std::to_string(batchSize)};

    if (!gtStcPfx.empty()) {
        args.insert(args.end(), {"--gt-stc", gtStcPfx});
    }

    if (finetune) {
        args.insert(args.end(), {"--finetune", finetuneOnnxPath});
    }

    // ── Configure PythonRunner with venv ───────────────────────────────
    PythonRunnerConfig config;
    config.python_exe = pythonExe;
    config.venv_dir = path_from_utf8(cmneDir) / ".venv";
    config.package_dir = path_from_utf8(cmneDir);

    ModelTrainer trainer(config);

    // ── Set up live progress reporting ─────────────────────────────────
    if (!parser.json_output()) {
        trainer.runner().set_line_callback([](PythonChannel channel, std::string_view line) {
            if (channel == PythonChannel::StdOut) {
                std::print("{}\n", line);
                std::fflush(stdout);
            } else {
                std::print(stderr, "{}\n", line);
                std::fflush(stderr);
            }
        });

        trainer.runner().set_progress_callback([](float pct, std::string_view msg) {
            std::print("\r[{:.1f}%] {}", static_cast<double>(pct), msg);
            std::fflush(stdout);
        });

        // ── Print summary ──────────────────────────────────────────────────
        std::print("=== CMNE LSTM {} ===\n", finetune ? "Fine-tuning" : "Training");
        std::print("  Forward   : {}\n", fwdPath);
        std::print("  Covariance: {}\n", covPath);
        std::print("  Epochs    : {}\n", epochsPath);
        std::print("  Output    : {}\n", onnxOutPath);
        std::print("  Method    : {}  SNR={:g}\n", methodStr, snr);
        std::print("  LSTM      : hidden={}  layers={}  look-back={}\n", hiddenSize, numLayers, lookBack);
        std::print("  Training  : epochs={}  lr={:g}  batch={}\n", trainEpochs, lr, batchSize);
        if (finetune) {
            std::print("  Fine-tune : {}\n", finetuneOnnxPath);
        }
        if (!gtStcPfx.empty()) {
            std::print("  Ground truth: {}\n", gtStcPfx);
        }
        std::print("  Script    : {}\n", utf8_from_path(scriptPath));
        std::print("  Venv      : {}\n", utf8_from_path(config.venv_dir));
        std::print("\n");
        std::fflush(stdout);
    }
    const auto onnxOut = path_from_utf8(onnxOutPath);
    if (overlaps_input(parser, onnxOutPath))
        return parser.fail("usage", "Choose a distinct --onnx-out to preserve the input files.");
    std::error_code ec;
    const auto previous = std::filesystem::last_write_time(onnxOut, ec);
    const auto result = trainer.run(scriptPath, args);
    if (!result.success)
        return parser.fail("computation", std::format("CMNE training {} with exit code {}.", result.timed_out ? "timed out" : "failed", result.exit_code), result.std_err);
    const auto bytes = std::filesystem::file_size(onnxOut, ec);
    if (ec || !bytes || std::filesystem::last_write_time(onnxOut, ec) == previous || ec)
        return parser.fail("io", std::format("Training did not write a new model to {}.", onnxOutPath));
    if (!parser.json_output())
        std::println("\nTraining complete. Wrote {} ({} bytes).", onnxOutPath, bytes);
    parser.print_result(JSONObject{{"files", JSONArray{onnxOutPath}}, {"mode", finetune ? "finetune" : "train"}, {"method", methodStr}, {"snr", snr}, {"look_back_samples", lookBack}, {"bytes", static_cast<std::int64_t>(bytes)}});
    return 0;
}

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    // ── Command-line parser ────────────────────────────────────────────
    CommandLineParser parser("Contextual MNE (CMNE) — compute source estimates or train the LSTM model.\n\n"
                             "Modes:\n"
                             "  compute   Compute dSPM + CMNE source estimates from evoked data (default)\n"
                             "  train     Train the CMNE LSTM from FIFF files and export to ONNX\n"
                             "  finetune  Continue training from an existing model");
    parser.add_help_option();
    parser.add_version_option();

    // -- Mode --
    parser.add_option({{"mode"}, "Operation mode: compute, train, or finetune.", "mode", "compute", CommandLineValueInfo::one_of({"compute", "train", "finetune"})});

    // -- Common data inputs --
    parser.add_option({{"fwd"}, "Forward solution FIFF file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"cov"}, "Noise covariance FIFF file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"snr"}, "Signal-to-noise ratio (default: 3.0).", "value", "3.0", CommandLineValueInfo::number(0)});
    parser.add_option({{"method"}, "Compute mode uses dSPM. Training accepts MNE, dSPM (default), sLORETA or eLORETA.", "name", "dSPM", CommandLineValueInfo::one_of({"MNE", "dSPM", "sLORETA", "eLORETA"})});
    parser.add_option({{"look-back"},
                       "Number of past time steps k for training and for the control estimate without --onnx; "
                       "a model carries its own k (default: 80).",
                       "k",
                       "80",
                       CommandLineValueInfo::integer(1)});

    // -- Compute-mode options --
    parser.add_option({{"evoked"}, "Evoked data FIFF file (compute mode).", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"onnx"},
                       "ONNX model with cmne_config metadata (compute mode); without it the control estimate is written.",
                       "file",
                       {},
                       CommandLineValueInfo::input_file()});
    parser.add_option({{"out"},
                       "Write <prefix>-{dspm,cmne}-{lh,rh}.stc or -vl.stc for one volume or discrete space.",
                       "prefix",
                       {},
                       CommandLineValueInfo::output_file()});
    parser.add_option({{"setno"}, "Evoked data set number (default: 0).", "n", "0", CommandLineValueInfo::integer(0)});

    // -- Train / finetune options --
    parser.add_option({{"epochs"}, "MNE Epochs FIFF file (train/finetune mode).", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"gt-stc"}, "Ground-truth STC prefix (optional; omit for pseudo-GT mode).", "prefix", {}});
    parser.add_option({{"onnx-out"}, "Output ONNX model path (train/finetune mode).", "file", "cmne_lstm.onnx", CommandLineValueInfo::output_file()});
    parser.add_option({{"hidden"}, "LSTM hidden dimension (default: 256).", "n", "256", CommandLineValueInfo::integer(1)});
    parser.add_option({{"layers"}, "Number of LSTM layers (default: 1).", "n", "1", CommandLineValueInfo::integer(1)});
    parser.add_option({{"train-epochs"}, "Number of training epochs (default: 50).", "n", "50", CommandLineValueInfo::integer(1)});
    parser.add_option({{"lr"}, "Learning rate (default: 0.001).", "value", "0.001", CommandLineValueInfo::number(0)});
    parser.add_option({{"batch"}, "Batch size (default: 64).", "n", "64", CommandLineValueInfo::integer(1)});
    parser.add_option({{"finetune"}, "Existing ONNX model to fine-tune from.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"python"}, "Python interpreter (default: python3).", "exe", "python3"});

    const JSONObject integer{{"type", "integer"}}, number{{"type", "number"}}, seconds{{"type", "number"}, {"x-unit", "s"}};
    const JSONObject peak{{"type", "object"}, {"description", "Signed maximum-magnitude sample, or an empty object for a silent estimate."}, {"properties", JSONObject{{"source", integer}, {"space", integer}, {"vertex", integer}, {"fiff_coord_frame", integer}, {"position_m", JSONObject{{"type", "array"}, {"items", number}, {"minItems", 3}, {"maxItems", 3}, {"x-unit", "m"}}}, {"sample", integer}, {"time_s", seconds}, {"value", number}}}, {"oneOf", JSONArray{JSONObject{{"maxProperties", 0}}, JSONObject{{"required", JSONArray{"source", "space", "vertex", "fiff_coord_frame", "position_m", "sample", "time_s", "value"}}}}}};
    parser.add_json_option(JSONObject{{"type", "object"}, {"properties", JSONObject{{"files", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}, {"minItems", 1}}}, {"mode", JSONObject{{"enum", JSONArray{"compute", "train", "finetune"}}}}, {"method", JSONObject{{"type", "string"}}}, {"snr", number}, {"sources", integer}, {"channels", integer}, {"samples", integer}, {"unit", JSONObject{{"const", "1"}}}, {"context", JSONObject{{"enum", JSONArray{"lstm", "control"}}}}, {"look_back_samples", integer}, {"tmin_s", seconds}, {"tstep_s", seconds}, {"dspm_peak", peak}, {"cmne_peak", peak}, {"bytes", integer}}}, {"required", JSONArray{"files", "mode", "method", "snr"}}, {"if", JSONObject{{"properties", JSONObject{{"mode", JSONObject{{"const", "compute"}}}}}}}, {"then", JSONObject{{"required", JSONArray{"sources", "channels", "samples", "unit", "context", "tmin_s", "tstep_s", "dspm_peak", "cmne_peak"}}}}, {"else", JSONObject{{"required", JSONArray{"look_back_samples", "bytes"}}}}});
    parser.set_effects({"write_file", "network"});
    parser.process(argc, argv, "mne_compute_cmne", MNE_CPP_VERSION);

    // ── Dispatch ───────────────────────────────────────────────────────
    const std::string mode = to_lower(parser.value("mode"));

    const double snr = to_double(parser.value("snr")).value_or(0.0);
    if (!(snr > 0) || !std::isfinite(snr * snr) || !std::isfinite(1.0 / (snr * snr)))
        return parser.fail("usage", "Provide a positive finite --snr with representable regularization.");
    if (to_int(parser.value("look-back")).value_or(0) <= 0)
        return parser.fail("usage", "--look-back must be a positive number of samples.");
    if (mode == "compute") {
        return do_compute(parser);
    } else if (mode == "train") {
        return do_train(parser, false);
    } else if (mode == "finetune") {
        return do_train(parser, true);
    } else {
        return parser.fail("usage", std::format("Unknown mode '{}'. Use compute, train, or finetune.", mode));
    }
}
