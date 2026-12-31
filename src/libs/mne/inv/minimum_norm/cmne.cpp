//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     cmne.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April 2026
 * @brief    Implementation of the CMNE solver (dSPM kernel, z-score rectification, LSTM inference, optional training driver).
 *
 * Implements the dSPM kernel assembly, the per-source z-score
 * rectification, the sliding-window LSTM inference through the
 * @ref mne::InferenceModel interface (the backend, ONNX Runtime in
 * mne_ml_onnx, is registered by the program) and (outside WebAssembly builds) the @ref mne::PythonRunner-based
 * training driver that invokes the upstream
 * @c train_cmne_lstm.py script. The training driver is a thin process
 * wrapper — the actual PyTorch model + ONNX export lives in Python and
 * this C++ side only forwards arguments and captures progress.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "cmne.h"

#include <mne/base/log.h>
#include <mne/base/json.h>
#include <mne/base/string_utils.h>
#include <mne/ml/inference_backend_registry.h>
#include <mne/ml/inference_tensor.h>
#ifndef WASMBUILD
#include <mne/ml/model_trainer.h>
#endif

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Eigenvalues>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

CMNE CMNE::compute(
    const MatrixXd& matEvoked,
    const MatrixXd& matGain,
    const MatrixXd& matNoiseCov,
    const MatrixXd& matSrcCov,
    const CMNESettings& settings)
{
    CMNE result;
    if (matGain.rows() == 0 || matGain.cols() == 0 || matEvoked.rows() != matGain.rows() || matEvoked.cols() == 0 ||
        matNoiseCov.rows() != matGain.rows() || matNoiseCov.cols() != matGain.rows() ||
        (matSrcCov.size() != 0 && (matSrcCov.rows() != matGain.cols() || matSrcCov.cols() != matGain.cols())) ||
        !(settings.lambda2 > 0) || !std::isfinite(settings.lambda2) ||
        (settings.onnxModelPath.empty() && settings.lookBack <= 0)) {
        mne::Log::warning("[CMNE] Check sensor and source dimensions, regularization and look-back.");
        return result;
    }
    result.matKernelDspm = computeDspmKernel(matGain, matNoiseCov, matSrcCov, settings.lambda2, settings.normalizeSourceCovariance);
    if (result.matKernelDspm.size() == 0)
        return result;
    const MatrixXd matDspm = result.matKernelDspm * matEvoked;
    // The rows are the sources (columns of the gain); the caller knows their vertices
    result.stcDspm = SourceEstimate(matDspm, {}, 0.0f, 1.0f);

    MatrixXd sensing, prediction, cmne;
    if (settings.onnxModelPath.empty()) {
        mne::Log::info("[CMNE] No model: control estimate with look-back {}", settings.lookBack);
        result.contextSamples = settings.lookBack;
        cmne = controlEstimate(matDspm, settings.lookBack);
        sensing = zScoreRectify(matDspm);
        prediction = sensing;
    } else if (!applyModel(matDspm, settings.onnxModelPath, sensing, prediction, cmne, result.contextSamples, result.rectified)) {
        mne::Log::warning("[CMNE] CMNE could not be applied; returning the dSPM estimate only.");
        return result;
    }
    result.stcSensing = SourceEstimate(sensing, {}, 0.0f, 1.0f);
    result.stcLstmPredict = SourceEstimate(prediction, {}, 0.0f, 1.0f);
    result.stcCmne = SourceEstimate(cmne, {}, 0.0f, 1.0f);
    return result;
}

//=============================================================================================================

MatrixXd CMNE::computeDspmKernel(
    const MatrixXd& matGain,
    const MatrixXd& matNoiseCov,
    const MatrixXd& matSrcCov,
    double lambda2, bool normalizePrior)
{
    int nChannels = matGain.rows();
    int nSources = matGain.cols();

    // Step 1: Whiten noise covariance via eigendecomposition
    // C_n = V * D * V^T  ->  C_n^{-1/2} = V * D^{-1/2} * V^T
    mne::Log::info("  [dSPM kernel] Eigendecomposition of noise covariance ( {} x {} ) …", nChannels, nChannels);
    // Decompose the correlation matrix D^-1/2 C D^-1/2: MEG (T^2) and EEG (V^2) variances differ by 1e13,
    // so a cutoff relative to the largest eigenvalue of C would drop every MEG component.
    const VectorXd scale = matNoiseCov.diagonal().cwiseMax(std::numeric_limits<double>::min()).cwiseSqrt();
    const MatrixXd correlation = scale.cwiseInverse().asDiagonal() * matNoiseCov * scale.cwiseInverse().asDiagonal();
    SelfAdjointEigenSolver<MatrixXd> eigSolver(correlation);
    if (eigSolver.info() != Success || !eigSolver.eigenvalues().allFinite() || eigSolver.eigenvalues().maxCoeff() <= 0.0 ||
        eigSolver.eigenvalues().minCoeff() < -1e-10 * eigSolver.eigenvalues().maxCoeff()) {
        mne::Log::warning("[CMNE] Noise covariance must be positive semidefinite with at least one usable component.");
        return {};
    }
    // Keep only the retained eigenvectors. Re-expanding the whitener to a
    // square matrix introduces null directions into the regularized solve.
    // For projected SI data, lambda2 may be smaller than one ULP of G G^T.
    const auto& eigVals = eigSolver.eigenvalues();
    const double threshold = eigVals.maxCoeff() * 1e-10;
    const int rank = static_cast<int>((eigVals.array() > threshold).count());
    const MatrixXd matWhitener = eigVals.tail(rank).cwiseSqrt().cwiseInverse().asDiagonal() * eigSolver.eigenvectors().rightCols(rank).transpose() * scale.cwiseInverse().asDiagonal();

    // Step 2: Whiten gain matrix
    mne::Log::info("  [dSPM kernel] Whitening gain matrix …");
    MatrixXd matGainWhitened = matWhitener * matGain; // rank x n_sources

    // Step 3: MNE kernel
    mne::Log::info("  [dSPM kernel] Computing MNE kernel (LDLT solve, {} x {} ) …", rank, rank);
    // K = C_R * G_tilde^T * (G_tilde * C_R * G_tilde^T + lambda2 * I)^{-1}
    // The usual identity prior costs O(n_sources^2) to materialize. Keep it implicit
    // and reuse G R for the transpose since source covariances are symmetric.
    MatrixXd matGCR;
    if (matSrcCov.size() != 0)
        matGCR.noalias() = matGainWhitened * matSrcCov;
    const MatrixXd& weightedGain = matSrcCov.size() == 0 ? matGainWhitened : matGCR;
    MatrixXd matA = weightedGain * matGainWhitened.transpose(); // rank x rank
    // With an unscaled prior in physical units, adding 1/SNR^2 can round away
    // entirely. Match the MNE trace convention before adding the regularizer.
    double priorScale = 1.0;
    if (normalizePrior) {
        const double power = matA.trace();
        if (!(power > 0.0) || !std::isfinite(power)) {
            mne::Log::warning("[CMNE] Cannot normalize a forward solution without finite positive signal power.");
            return {};
        }
        priorScale = rank / power;
        if (!(priorScale > 0.0) || !std::isfinite(priorScale)) {
            return {};
        }
        matA *= priorScale;
    }
    matA.diagonal().array() += lambda2;

    // Solve once: A^{-1} via LDLT, then K = (C_R * G_tilde^T) * A^{-1}
    auto ldlt = matA.ldlt();
    if (ldlt.info() != Success || !ldlt.isPositive()) {
        mne::Log::warning("[CMNE] Cannot solve the regularized gain system.");
        return {};
    }
    MatrixXd matK = weightedGain.transpose() * ldlt.solve(matWhitener);
    if (normalizePrior) {
        matK *= priorScale;
    }

    // Step 4: dSPM normalization
    // noise_norm_i = sqrt((K * C_n * K^T)(i,i))
    // K_dSPM(i,:) = K(i,:) / noise_norm_i
    mne::Log::info("  [dSPM kernel] Normalizing {} source rows …", nSources);
    MatrixXd matKCn = matK * matNoiseCov; // n_sources x n_channels
    for (int i = 0; i < nSources; ++i) {
        double noiseNorm = std::sqrt(matKCn.row(i).dot(matK.row(i)));
        // The unnormalized kernel is in physical units. An absolute cutoff can
        // discard small yet full-rank rows when sensor noise is expressed in SI.
        if (noiseNorm > 0.0) {
            matK.row(i) /= noiseNorm;
        }
    }

    return matK; // n_sources x n_channels (dSPM kernel)
}

//=============================================================================================================

MatrixXd CMNE::standardize(const MatrixXd& matStcData)
{
    // Constant rows are centred but not scaled, as in cmne.standardize.
    const VectorXd mean = matStcData.rowwise().mean();
    MatrixXd result = matStcData.colwise() - mean;
    const VectorXd std = (result.array().square().rowwise().sum() / static_cast<double>(result.cols())).sqrt();
    for (int i = 0; i < result.rows(); ++i) {
        if (std(i) > 0.0)
            result.row(i) /= std(i);
    }
    return result;
}

//=============================================================================================================

MatrixXd CMNE::zScoreRectify(const MatrixXd& matStcData)
{
    return standardize(matStcData.cwiseAbs()); // Eq. 9
}

//=============================================================================================================

MatrixXd CMNE::controlEstimate(const MatrixXd& matDspmData, int lookBack)
{
    // Paper's control: q_t times the mean of the previous k sensing estimates (no LSTM, not recursive).
    const MatrixXd q = zScoreRectify(matDspmData);
    MatrixXd result = q;
    for (int t = lookBack; t < q.cols(); ++t)
        result.col(t) = q.col(t).cwiseProduct(q.middleCols(t - lookBack, lookBack).rowwise().mean());
    return result;
}

//=============================================================================================================

bool CMNE::applyCmne(const MatrixXd& matDspmData,
                     const std::string& onnxModelPath,
                     MatrixXd& sensing,
                     MatrixXd& prediction,
                     MatrixXd& cmne)
{
    int contextSamples = 0;
    bool rectified = true;
    return applyModel(matDspmData, onnxModelPath, sensing, prediction, cmne, contextSamples, rectified);
}

//=============================================================================================================

bool CMNE::applyModel(const MatrixXd& matDspmData, const std::string& onnxModelPath,
                      MatrixXd& sensing, MatrixXd& prediction, MatrixXd& cmne, int& contextSamples, bool& rectified)
{
    const mne::Expected<std::unique_ptr<mne::InferenceModel>> loaded = mne::InferenceBackendRegistry::instance().load(onnxModelPath);
    if (!loaded) {
        mne::Log::warning("[CMNE] Cannot load CMNE model {}: {}", onnxModelPath, loaded.error().what());
        return false;
    }
    const mne::InferenceModel& model = **loaded;
    const mne::JSONDocument metadata = mne::JSONDocument::from_json(model.metadata("cmne_config"));
    const mne::JSONObject& config = metadata.object();
    const int k = config.value("look_back").to_int();
    const int nSources = config.value("n_sources").to_int();
    if (k <= 0 || nSources != matDspmData.rows()) {
        mne::Log::warning("[CMNE] Model {} has no cmne_config for {} sources (look_back {} , n_sources {} ).", onnxModelPath, matDspmData.rows(), k, nSources);
        return false;
    }
    if (matDspmData.cols() <= k) {
        mne::Log::warning("[CMNE] Need more than look_back = {} samples, got {}", k, matDspmData.cols());
        return false;
    }
    contextSamples = k;
    rectified = config.value("rectify").to_bool(true);
    sensing = rectified ? zScoreRectify(matDspmData) : standardize(matDspmData);

    // The network sees float32 time-major windows of the contextual estimate b (Eq. 13).
    const MatrixXf q = sensing.cast<float>();
    MatrixXf b = q;
    MatrixXf pred = q;
    std::vector<float> window(static_cast<size_t>(k) * static_cast<size_t>(nSources));
    for (int t = k; t < q.cols(); ++t) {
        Map<MatrixXf>(window.data(), nSources, k) = b.middleCols(t - k, k);
        const mne::InferenceTensor out = model.predict(mne::InferenceTensor::view(window.data(), {1, k, nSources}));
        if (!out.data() || out.size() != nSources) {
            mne::Log::warning("[CMNE] Expected one prediction per source, received {} values for {} sources.", out.size(), nSources);
            return false;
        }
        const Map<const VectorXf> p(out.data(), nSources);
        if (!p.allFinite()) {
            mne::Log::warning("[CMNE] The model returned nonfinite source predictions.");
            return false;
        }
        pred.col(t) = p;
        const VectorXf w = p.cwiseAbs();
        const float maxW = std::max(w.maxCoeff(), std::numeric_limits<float>::min());
        b.col(t) = (w / maxW).cwiseProduct(q.col(t)); // Eqs. 10-11
    }
    prediction = pred.cast<double>();
    cmne = b.cast<double>();
    return true;
}

//=============================================================================================================

#ifndef WASMBUILD

mne::PythonRunnerResult CMNE::train_lstm(
    const std::filesystem::path& fwdPath,
    const std::filesystem::path& covPath,
    const std::filesystem::path& epochsPath,
    const std::filesystem::path& outOnnxPath,
    const CMNESettings& settings,
    const std::string& gtStcPrefix,
    int hiddenSize,
    int numLayers,
    int trainEpochs,
    double learningRate,
    int batchSize,
    const std::filesystem::path& finetuneOnnxPath,
    const std::string& pythonExe)
{
    namespace fs = std::filesystem;
    using mne::utf8_from_path;

    // Training package directory (pyproject.toml + script): <app_dir>/../scripts/ml/training/cmne/, with the source
    // tree relative to the working directory as fallback
    fs::path cmneDir = mne::executable_dir().parent_path() / "scripts" / "ml" / "training" / "cmne";
    std::error_code ec;
    if (!fs::exists(cmneDir / "pyproject.toml", ec)) {
        cmneDir = fs::path("scripts") / "ml" / "training" / "cmne";
    }
    cmneDir = fs::absolute(cmneDir, ec).lexically_normal();
    const fs::path scriptPath = cmneDir / "train_cmne_lstm.py";

    if (!fs::exists(scriptPath, ec)) {
        mne::PythonRunnerResult result;
        result.std_err = "Training script not found: " + utf8_from_path(scriptPath);
        mne::Log::warning("[CMNE::train_lstm] {}", result.std_err);
        return result;
    }

    mne::Log::debug("[CMNE::train_lstm] Script: {}", utf8_from_path(scriptPath));
    mne::Log::debug("[CMNE::train_lstm] Package dir: {}", utf8_from_path(cmneDir));

    const char* method = "dSPM";
    switch (settings.method) {
        case 0:
            method = "MNE";
            break;
        case 2:
            method = "sLORETA";
            break;
        case 3:
            method = "eLORETA";
            break;
        default:
            break;
    }

    const double snr = 1.0 / std::sqrt(settings.lambda2);

    // Argument list of the train_cmne_lstm.py command line
    mne::StringList args = {
        "--fwd", utf8_from_path(fwdPath),
        "--cov", utf8_from_path(covPath),
        "--epochs", utf8_from_path(epochsPath),
        "--out", utf8_from_path(outOnnxPath),
        "--look-back", std::to_string(settings.lookBack),
        "--method", method,
        "--snr", std::format("{:.6g}", snr),
        "--hidden", std::to_string(hiddenSize),
        "--layers", std::to_string(numLayers),
        "--train-epochs", std::to_string(trainEpochs),
        "--lr", std::format("{:.6g}", learningRate),
        "--batch", std::to_string(batchSize)};
    if (!gtStcPrefix.empty()) {
        args.insert(args.end(), {"--gt-stc", gtStcPrefix});
    }
    if (!finetuneOnnxPath.empty()) {
        args.insert(args.end(), {"--finetune", utf8_from_path(finetuneOnnxPath)});
    }

    // The venv lives inside the cmne package directory as .venv/
    mne::PythonRunnerConfig config;
    config.python_exe = pythonExe;
    config.venv_dir = cmneDir / ".venv";
    config.package_dir = cmneDir;

    mne::ModelTrainer trainer(config);
    return trainer.run(scriptPath, args);
}

#endif // !WASMBUILD
