//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     October 2026
 * @brief    Contextual minimum-norm estimate (CMNE) of the auditory evoked response in both auditory cortices.
 *
 * Computes the dSPM estimate of the "Left Auditory" response on the superior and transverse temporal sources
 * of the sample subject. It omits bad sensors, applies the sample's three signal-space projectors and
 * average EEG reference to the data, gain and covariance, and scales the source prior to give unit
 * signal-to-noise power before regularization. It standardizes the rectified dSPM estimate (or the
 * signed estimate for a model trained that way) and weights each sample by its temporal context
 * (Dinh et al., 2021). With --onnx an LSTM exported by cmne.export_onnx (or trained with mne_compute_cmne
 * --mode train) predicts the context; without it the paper's control estimate is used. The peaks of dSPM
 * and CMNE are compared, and --stcOut writes both estimates as .stc files. Exits non-zero when a check fails.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/fs/fs.h>
#include <mne/fwd/fwd.h>
#include <mne/inv/inv.h>
#include <mne/io/io.h>
#include <mne/viz/viz.h>
#ifdef MNE_USE_ONNXRUNTIME
#include <mne/ml/backends/onnx/ml_onnx.h>
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne::viz;
using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

namespace
{

bool expect(bool condition, std::string_view what)
{
    std::println("{} {}", condition ? "  ok  " : "  FAIL", what);
    return condition;
}

//=============================================================================================================

std::string describePeak(const SourceEstimate& stc, int from, int to)
{
    Index source = 0, sample = 0;
    stc.data.middleCols(from, to - from).cwiseAbs().maxCoeff(&source, &sample);
    return std::format("{} vertex {} at {} ms", source < stc.nVerticesLh ? "lh" : "rh", stc.vertices[static_cast<std::size_t>(source)], std::lround(1000.0 * (stc.tmin + (from + sample) * stc.tstep)));
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    const std::string appDir = utf8_from_path(executable_dir()); // the examples find the data relative to themselves
#ifdef MNE_USE_ONNXRUNTIME
    mne::register_onnx_backend(); // CMNE runs an --onnx model through InferenceModel; the program registers the backend
#endif
    CommandLineParser parser("Contextual minimum-norm estimate (CMNE) example");
    parser.add_help_option();
    parser.add_option({{"data"}, "MNE-CPP test data <dir>.", "dir", appDir + "/../resources/data/mne-cpp-test-data"});
    parser.add_option({{"onnx"}, "CMNE LSTM <model> exported by cmne.export_onnx for these sources.", "model", {}});
    parser.add_option({{"lookBack"}, "Past <samples> for the control estimate. ONNX models supply their own context.", "samples", "20"});
    parser.add_option({{"stcOut"}, "Write <prefix>-dspm-{lh,rh}.stc and <prefix>-cmne-{lh,rh}.stc.", "prefix", {}});
    parser.process(argc, argv, "ex_inverse_cmne", MNE_CPP_VERSION);
    const std::string data = parser.value("data");
    bool ok = true;

    // Fixed-orientation gain of the superior and transverse temporal sources of both hemispheres
    const std::filesystem::path subjects = path_from_utf8(data + "/subjects");
    const FreeSurferAnnotationSet aparc("sample", 2, "aparc", subjects);
    std::vector<Label> auditory;
    std::vector<RowVector4i> colors;
    aparc.toLabels(FreeSurferSurfaceSet("sample", 2, "white", subjects), auditory, colors,
                   {"superiortemporal-lh", "transversetemporal-lh", "superiortemporal-rh", "transversetemporal-rh"});
    const Forward auditoryForward = Forward(path_from_utf8(data + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif"), {.force_fixed = true, .surf_ori = true}).pick_regions({auditory.begin(), auditory.end()});
    auto covariance = read_cov(data + "/MEG/sample/sample_audvis-cov.fif");
    auto response = read_evoked(path_from_utf8(data + "/MEG/sample/sample_audvis-ave.fif"), 0, {{-0.2f, 0.0f}}); // Left Auditory
    if (!covariance || !response || auditoryForward.nsource == 0) {
        std::println(stderr, "Check the sample noise covariance, auditory evoked response and labeled forward solution.");
        return 1;
    }
    StringList bads = covariance->bads;
    bads.insert(bads.end(), response->info.bads.begin(), response->info.bads.end());
    bads.insert(bads.end(), auditoryForward.info.bads.begin(), auditoryForward.info.bads.end());
    const Forward fwd = auditoryForward.pick_channels({}, bads);
    const auto& channels = fwd.sol.row_names;
    const Covariance noiseCov = covariance->pick_channels(channels);
    const Evoked evoked = response->pick_channels(channels);
    if (channels.empty() || !std::equal(channels.begin(), channels.end(), noiseCov.names.begin(), noiseCov.names.end(), same_channel) ||
        !std::equal(channels.begin(), channels.end(), evoked.info.ch_names.begin(), evoked.info.ch_names.end(), same_channel)) {
        std::println(stderr, "The sample forward solution, covariance and evoked response must have the same sensors in the same order.");
        return 1;
    }
    // Restore the four recorded null directions after FIFF rounding. Project all three
    // operands in the same good-channel basis before the mixed-unit whitening step.
    mne::Matrix<double> projector;
    if (evoked.info.make_projector(projector) != 4) {
        std::println(stderr, "Expected three sample SSP components and the average EEG reference.");
        return 1;
    }
    const MatrixXd projectedNoise = Eigen::Map<const Eigen::MatrixXd>(projector.data_handle(), static_cast<Eigen::Index>(projector.extent(0)), static_cast<Eigen::Index>(projector.extent(1))) * Eigen::Map<const Eigen::MatrixXd>(noiseCov.data.data_handle(), static_cast<Eigen::Index>(noiseCov.data.extent(0)), static_cast<Eigen::Index>(noiseCov.data.extent(1))) * Eigen::Map<const Eigen::MatrixXd>(projector.data_handle(), static_cast<Eigen::Index>(projector.extent(0)), static_cast<Eigen::Index>(projector.extent(1))).transpose();
    const int nLh = static_cast<int>(fwd.src[0].vertno.size());
    const std::vector<VertexIndex> vertices = fwd.src.all_vertices();

    //! [inv_cmne_settings_usage]
    CMNESettings settings;
    settings.normalizeSourceCovariance = true;
    settings.lambda2 = 1.0 / 9.0; // SNR 3
    settings.lookBack = to_int(parser.value("lookBack")).value_or(0);
    settings.numSources = fwd.nsource;
    settings.onnxModelPath = parser.value("onnx"); // empty: the paper's control estimate
    //! [inv_cmne_settings_usage]

    if (settings.onnxModelPath.empty() && (settings.lookBack <= 0 || settings.lookBack >= static_cast<Eigen::Index>(evoked.data.extent(1)))) {
        std::println(stderr, "Choose --lookBack from 1 to {} samples so at least one estimate has context.", static_cast<Eigen::Index>(evoked.data.extent(1)) - 1);
        return 1;
    }
    if (!settings.onnxModelPath.empty() && parser.is_set("lookBack")) {
        std::println(stderr, "Omit --lookBack when using --onnx. The model defines its own context.");
        return 1;
    }

    //! [inv_cmne_usage]
    const MatrixXd sourceCov; // Implicit identity prior, scaled to the retained noise rank.
    CMNE cmne = CMNE::compute(Eigen::Map<const Eigen::MatrixXd>(projector.data_handle(), static_cast<Eigen::Index>(projector.extent(0)), static_cast<Eigen::Index>(projector.extent(1))) * Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))), Eigen::Map<const Eigen::MatrixXd>(projector.data_handle(), static_cast<Eigen::Index>(projector.extent(0)), static_cast<Eigen::Index>(projector.extent(1))) * Eigen::Map<const Eigen::MatrixXd>(fwd.sol.data.data_handle(), static_cast<Eigen::Index>(fwd.sol.data.extent(0)), static_cast<Eigen::Index>(fwd.sol.data.extent(1))), projectedNoise, sourceCov, settings);
    if (cmne.stcDspm.empty()) {
        std::println(stderr, "Cannot whiten the projected sample data. Check the noise covariance and sensor units.");
        return 1;
    }
    if (cmne.stcCmne.empty()) {
        std::println(stderr, "The CMNE model does not fit {} sources.", fwd.nsource);
        return EXIT_FAILURE;
    }
    for (SourceEstimate* stc : {&cmne.stcDspm, &cmne.stcSensing, &cmne.stcCmne}) {
        stc->vertices = vertices; // compute() knows neither the source space nor the sampling
        stc->nVerticesLh = nLh;
        stc->tmin = evoked.times[0];
        stc->tstep = 1.0f / evoked.info.sfreq;
    }
    //! [inv_cmne_usage]

    const int n = static_cast<int>(static_cast<Eigen::Index>(evoked.data.extent(1)));
    const int k = cmne.contextSamples;
    std::println("  Context: {} samples ({:.2f} ms)", k, 1000.0 * k / evoked.info.sfreq);
    const MatrixXd& kernel = cmne.matKernelDspm;
    const VectorXd unitNoise = (kernel * projectedNoise * kernel.transpose()).diagonal();
    ok &= expect(cmne.stcCmne.data.rows() == fwd.nsource && cmne.stcCmne.data.cols() == n && (unitNoise.array() - 1.0).abs().maxCoeff() < 1e-6,
                 std::format("{} auditory sources x {} samples; the dSPM kernel maps sensor noise to unit variance", fwd.nsource, n));
    bool sensingMatches = true;
    if (cmne.rectified) {
        sensingMatches = (cmne.stcSensing.data - CMNE::zScoreRectify(cmne.stcDspm.data)).norm() == 0.0;
    } else {
        for (Index row = 0; row < cmne.stcDspm.data.rows(); ++row) {
            const auto signedRow = cmne.stcDspm.data.row(row);
            RowVectorXd expected = signedRow.array() - signedRow.mean();
            const double deviation = std::sqrt(expected.squaredNorm() / n);
            if (deviation > 0) {
                expected /= deviation;
            }
            sensingMatches &= expected.isApprox(cmne.stcSensing.data.row(row), 1e-12);
        }
    }
    // The LSTM runs in float32, so compare to single precision.
    ok &= expect((cmne.stcCmne.data.leftCols(k) - cmne.stcSensing.data.leftCols(k)).cwiseAbs().maxCoeff() < 1e-5 && sensingMatches,
                 std::format("the first k = {} samples have no context: CMNE equals the sensing estimate", k));
    if (settings.onnxModelPath.empty()) {
        ok &= expect(cmne.stcCmne.data == CMNE::controlEstimate(cmne.stcDspm.data, k),
                     "without a model, CMNE is the control estimate");
    }

    // Peaks of the N100m window, 50-150 ms after the tone
    const int from = static_cast<int>(std::lround((0.05 - evoked.times[0]) * evoked.info.sfreq));
    const int to = static_cast<int>(std::lround((0.15 - evoked.times[0]) * evoked.info.sfreq));
    std::println("  dSPM peak: {}", describePeak(cmne.stcDspm, from, to));
    std::println("  CMNE peak: {}", describePeak(cmne.stcCmne, from, to));

    // Mean over the auditory sources of each hemisphere
    std::vector<double> ms(n);
    for (int s = 0; s < n; ++s) {
        ms[s] = 1000.0 * (evoked.times[0] + s / evoked.info.sfreq);
    }
    const auto meanOver = [](const MatrixXd& m, int first, int count) {
        const VectorXd mean = m.middleRows(first, count).colwise().mean().transpose();
        return std::vector<double>(mean.data(), mean.data() + mean.size());
    };
    const std::vector<std::tuple<std::string, int, int>> hemispheres = {{"left", 0, nLh}, {"right", nLh, fwd.nsource - nLh}};
    for (const auto& [hemi, first, count] : hemispheres) {
        LineChart courses;
        courses.set_title(std::format("Auditory cortex, {} hemisphere: mean of {} sources", hemi, count));
        courses.set_x_label("Time [ms]");
        courses.set_y_label("Mean estimate (dimensionless)");
        courses.add_series(ms, meanOver(cmne.stcSensing.data, first, count), cmne.rectified ? "dSPM, rectified and z-scored" : "dSPM, signed and z-scored", Color{150, 150, 150});
        courses.add_series(ms, meanOver(cmne.stcCmne.data, first, count), settings.onnxModelPath.empty() ? "CMNE, control estimate" : "CMNE, LSTM context");
        FigureWriter::save(courses.render(800, 450, FontTextMetrics(FontLibrary::shared()), Font{}), "cmne_" + hemi, std::format("'Left Auditory' response in the {} superior and transverse temporal regions. The first {} samples use the unweighted dSPM series while the context fills.", hemi, k));
    }

    if (parser.is_set("stcOut")) {
        const std::string prefix = parser.value("stcOut");
        ok &= expect(cmne.stcDspm.write_hemisphere_pair(path_from_utf8(prefix + "-dspm")) && cmne.stcCmne.write_hemisphere_pair(path_from_utf8(prefix + "-cmne")),
                     std::format("wrote {}-{{dspm,cmne}}-{{lh,rh}}.stc", prefix));
    }

    std::println("{}", ok ? "All CMNE checks passed." : "CMNE checks FAILED.");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
