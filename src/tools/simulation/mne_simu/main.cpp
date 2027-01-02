//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2001
 * @brief    Simulate MEG/EEG sensor data using a forward model and optional noise.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/fwd/fwd.h>
#include <mne/io/io.h>
#include <mne/math/math.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <random>
#include <map>
#include <vector>
#include <algorithm>
#include <limits>
#include <filesystem>
#include <utility>
#include <cmath>
#include <numbers>
#include <format>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Simulate sensor data from a forward model.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"fwd"}, "Forward solution FIFF file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"raw"}, "Raw FIFF file (for channel info & sampling rate).", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"cov"}, "Noise covariance FIFF file.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"source"}, "Zero-based source index to activate (one source per location).", "idx", "0", CommandLineValueInfo::integer(0)});
    parser.add_option({{"snr"}, "Signal-to-noise ratio in dB.", "value", "20", CommandLineValueInfo::number()});
    parser.add_option({{"duration"}, "Duration of simulation in seconds.", "sec", "1.0", CommandLineValueInfo::number(0)});
    parser.add_option({{"freq"}, "Signal frequency in Hz.", "Hz", "10.0", CommandLineValueInfo::number(0)});
    parser.add_option({{"out"}, "Output simulated raw FIFF file.", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_option({{"component"}, "Zero-based orientation component (0 for fixed, 0 to 2 for free orientation).", "idx", "0", CommandLineValueInfo::integer(0, 2)});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"sfreq_hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}, {"exclusiveMinimum", 0}}},
                                                  {"frequency_hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}, {"exclusiveMinimum", 0}}},
                                                  {"source", JSONObject{{"type", "integer"}}},
                                                  {"vertex", JSONObject{{"type", "integer"}}},
                                                  {"component", JSONObject{{"type", "integer"}}},
                                                  {"amplitude_nAm", JSONObject{{"type", "number"}, {"x-unit", "nAm"}}},
                                                  {"fiff_coord_frame", JSONObject{{"type", "integer"}}},
                                                  {"position_m", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 3}, {"maxItems", 3}, {"x-unit", "m"}}},
                                                  {"snr_db", JSONObject{{"type", "number"}, {"x-unit", "dB"}}},
                                                  {"noise", JSONObject{{"type", "string"}}}}},
                                      {"required", JSONArray{"file", "channels", "samples", "sfreq_hz", "frequency_hz", "source", "vertex", "component", "amplitude_nAm", "fiff_coord_frame", "position_m", "snr_db", "noise"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_simu", PROGRAM_VERSION);

    const std::string fwdFile = parser.value("fwd");
    const std::string rawFile = parser.value("raw");
    const std::string covFile = parser.value("cov");
    const std::string outFile = parser.value("out");
    const int sourceIdx = to_int(parser.value("source")).value_or(-1);
    const int component = to_int(parser.value("component")).value_or(-1);
    const double snrDb = to_double(parser.value("snr")).value_or(std::numeric_limits<double>::quiet_NaN());
    double duration = to_double(parser.value("duration")).value_or(0.0);
    double signalFreq = to_double(parser.value("freq")).value_or(0.0);

    if (fwdFile.empty()) {
        return parser.fail("usage", "--fwd is required.");
    }
    if (rawFile.empty()) {
        return parser.fail("usage", "--raw is required.");
    }
    if (outFile.empty()) {
        return parser.fail("usage", "--out is required.");
    }

    // Load forward solution
    auto fwdRead = Forward::read(path_from_utf8(fwdFile));
    if (!fwdRead) {
        return parser.fail(fwdRead.error());
    }
    const Forward& fwd = *fwdRead;
    const int nChan = static_cast<int>(static_cast<Eigen::Index>(fwd.sol.data.extent(0)));
    const int components = fwd.isFixedOrient() ? 1 : 3;
    const auto vertices = fwd.src.all_vertices();
    if (nChan <= 0 || std::ssize(fwd.sol.row_names) != nChan || fwd.nsource <= 0 ||
        static_cast<Eigen::Index>(fwd.sol.data.extent(1)) != static_cast<std::ptrdiff_t>(fwd.nsource) * components ||
        fwd.source_rr.rows() != fwd.nsource || !fwd.source_rr.allFinite() || std::ssize(vertices) != fwd.nsource)
        return parser.fail("format", "Forward model channels, gain and source locations disagree.");
    if (sourceIdx < 0 || sourceIdx >= fwd.nsource || component < 0 || component >= components)
        return parser.fail("usage", std::format("Invalid --source {} or --component {}. Choose --source in [0,{}) and --component in [0,{}).", parser.value("source"), parser.value("component"), fwd.nsource, components));
    const auto gain = Eigen::Map<const Eigen::MatrixXd>(fwd.sol.data.data_handle(), static_cast<Eigen::Index>(fwd.sol.data.extent(0)), static_cast<Eigen::Index>(fwd.sol.data.extent(1))).col(sourceIdx * components + component);
    if (!gain.allFinite() || gain.isZero(0))
        return parser.fail("format", "The selected source component has no finite, nonzero gain.");
    const auto raw = read_info(path_from_utf8(rawFile));
    if (!raw)
        return parser.fail(raw.error());
    const double sfreq = raw->sfreq;
    if (!std::isfinite(sfreq) || sfreq <= 0 || !std::isfinite(duration) || duration * sfreq < 2 || duration * sfreq > std::numeric_limits<int>::max())
        return parser.fail("usage", "--duration must select at least two samples within the FIFF sample range.");
    if (!std::isfinite(signalFreq) || signalFreq <= 0 || signalFreq >= sfreq / 2)
        return parser.fail("usage", std::format("Choose --freq above zero and below the Nyquist frequency of {} Hz.", sfreq / 2));
    const double snrLinear = std::pow(10.0, snrDb / 20);
    if (!std::isfinite(snrLinear) || snrLinear <= 0)
        return parser.fail("usage", "--snr must specify a finite, representable amplitude ratio in dB.");
    const int nSamples = static_cast<int>(duration * sfreq);

    // Keep only channels represented by the forward model, in lead-field row order.
    std::vector<int> selection(nChan);
    std::vector<bool> used(raw->ch_names.size());
    for (int i = 0; i < nChan; ++i) {
        const auto& name = fwd.sol.row_names[i];
        const int index = raw->channelIndex(name);
        if (index < 0 || used[index])
            return parser.fail("format", std::format("Expected one matching raw channel for {}.", name));
        used[index] = true;
        selection[i] = index;
    }
    Info info = raw->pick_info(selection);
    info.description = "Simulated 1 nAm sinusoid with Gaussian noise";
    info.meas_date[0] = 0;
    info.meas_date[1] = std::numeric_limits<fiff_int_t>::max();
    info.meas_id = {};
    info.projs.clear();
    info.highpass = 0;
    info.lowpass = info.sfreq / 2;
    std::map<std::string, std::vector<int>> groups;
    for (int i = 0; i < nChan; ++i) {
        auto& ch = info.chs[i];
        ch.cal = 1;
        ch.range = 1;
        ch.scanNo = i + 1;
        groups[info.channel_type(i)].push_back(i);
    }

    // One nAm is 10^-9 A m. Each free-orientation source occupies three consecutive gain columns.
    const std::size_t n = static_cast<std::size_t>(nChan);
    const std::size_t samples = static_cast<std::size_t>(nSamples);
    Matrix<double> noise(n, samples);
    std::mt19937 rng(42);
    std::normal_distribution<double> gaussian;
    for (std::size_t t = 0; t < samples; ++t)
        for (std::size_t i = 0; i < n; ++i)
            noise[i, t] = gaussian(rng);

    if (!covFile.empty()) {
        auto covariance = read_cov(path_from_utf8(covFile));
        if (!covariance)
            return parser.fail(covariance.error());
        const auto& cov = *covariance;
        if (cov.dim <= 0 || std::ssize(cov.names) != cov.dim || !Eigen::Map<const Eigen::MatrixXd>(cov.data.data_handle(), static_cast<Eigen::Index>(cov.data.extent(0)), static_cast<Eigen::Index>(cov.data.extent(1))).allFinite() ||
            (cov.diag ? std::ssize(cov.data) != cov.dim : static_cast<Eigen::Index>(cov.data.extent(0)) != cov.dim || static_cast<Eigen::Index>(cov.data.extent(1)) != cov.dim))
            return parser.fail("format", "Expected a finite covariance with one channel name per row.");
        std::vector<int> index(n);
        std::vector<double> sigma(n);
        std::vector<bool> selected(cov.dim);
        for (std::size_t i = 0; i < n; ++i) {
            const int row = channel_index(cov.names, info.ch_names[i]);
            if (row < 0 || selected[row])
                return parser.fail("format", std::format("Missing or repeated covariance channel {}.", info.ch_names[i]));
            index[i] = row;
            selected[row] = true;
            const double variance = cov.diag ? cov.data.data_handle()[row] : cov.data[row, row];
            if (variance < 0)
                return parser.fail("format", "Negative noise variance.");
            sigma[i] = std::sqrt(variance);
        }
        // Factor the correlation matrix so the EEG scale cannot mask MEG eigenvalues.
        Matrix<double> correlation(n, n), factor(n, n);
        Vector<double> eigenvalues(n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                const double value = cov.diag ? (i == j ? cov.data.data_handle()[index[i]] : 0) : cov.data[index[i], index[j]];
                const double denom = sigma[i] * sigma[j];
                if (denom == 0 && value != 0)
                    return parser.fail("format", "Nonzero covariance with a zero-variance channel.");
                correlation[i, j] = denom == 0 ? 0 : value / denom;
            }
        if (!linalg::eigh(correlation.view(), eigenvalues.view(), factor.view()) ||
            eigenvalues[0] < -std::numeric_limits<float>::epsilon() * std::max(1.0, eigenvalues[n - 1]))
            return parser.fail("format", "Noise covariance must be positive semidefinite.");
        // FIFF sensor samples have single precision. Project negative round-off modes to zero,
        // never a materially indefinite covariance, and report when this was necessary.
        if (eigenvalues[0] < 0)
            Log::warning("Noise correlation has a negative round-off eigenvalue ({}). Clipping it to zero.", eigenvalues[0]);
        for (std::size_t j = 0; j < n; ++j) {
            const double scale = std::sqrt(std::max(0.0, eigenvalues[j]));
            for (std::size_t i = 0; i < n; ++i)
                factor[i, j] *= sigma[i] * scale;
        }
        Matrix<double> correlated(n, samples);
        if (!linalg::matrix_product(factor.view(), noise.view(), correlated.view()))
            return parser.fail("computation", "Cannot apply the noise covariance.");
        noise = std::move(correlated);
    }

    std::vector<double> waveform(samples);
    double waveformPower = 0;
    for (int t = 0; t < nSamples; ++t) {
        waveform[t] = 1e-9 * std::sin(2 * std::numbers::pi * signalFreq * t / sfreq);
        waveformPower += waveform[t] * waveform[t];
    }
    // Normalize realized noise separately in each physical sensor type (T, T/m, V).
    for (const auto& [kind, rows] : groups) {
        double power = 0, noisePower = 0;
        for (int row : rows) {
            power += gain[row] * gain[row] * waveformPower;
            for (std::size_t t = 0; t < samples; ++t)
                noisePower += noise[row, t] * noise[row, t];
        }
        if (power > 0 && noisePower <= 0)
            return parser.fail("format", std::format("No noise power for {} channels.", kind));
        const double scale = power == 0 ? 0 : std::sqrt(power / noisePower) / snrLinear;
        for (int row : rows)
            for (std::size_t t = 0; t < samples; ++t) {
                const double value = gain[row] * waveform[t] + scale * noise[row, t];
                if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                    return parser.fail("computation", "Simulated samples exceed the FIFF floating-point range.");
                noise[row, t] = value;
            }
    }

    std::error_code fileError;
    const auto output = path_from_utf8(outFile);
    for (const auto& input : {rawFile, fwdFile, covFile})
        if (!input.empty() && std::filesystem::equivalent(output, path_from_utf8(input), fileError))
            return parser.fail("usage", "Choose a separate output file to preserve the inputs.");
    std::vector<double> cals;
    auto stream = FIFFStream::start_writing_raw(output, info, cals);
    if (!stream)
        return parser.fail("io", std::format("Cannot open output file: {}", outFile));
    for (int first = 0; first < nSamples;) {
        const int count = std::min(nSamples - first, 10000);
        Eigen::MatrixXd buffer(nChan, count);
        for (int t = 0; t < count; ++t)
            for (int row = 0; row < nChan; ++row)
                buffer(row, t) = noise[row, first + t];
        if (!stream->write_raw_buffer(mne::MatrixView<const double>(buffer.data(), static_cast<std::size_t>(buffer.rows()), static_cast<std::size_t>(buffer.cols())), cals))
            return parser.fail("io", std::format("Cannot write {} at sample {}.", outFile, first));
        first += count;
    }
    stream->finish_writing_raw();
    Log::info("Written simulated data to: {}", outFile);
    parser.print_result(JSONObject{{"file", outFile},
                                   {"channels", nChan},
                                   {"samples", nSamples},
                                   {"sfreq_hz", sfreq},
                                   {"frequency_hz", signalFreq},
                                   {"source", sourceIdx},
                                   {"vertex", vertices[sourceIdx].value()},
                                   {"component", component},
                                   {"amplitude_nAm", 1.0},
                                   {"fiff_coord_frame", fwd.coord_frame},
                                   {"position_m", JSONArray{fwd.source_rr(sourceIdx, 0), fwd.source_rr(sourceIdx, 1), fwd.source_rr(sourceIdx, 2)}},
                                   {"snr_db", snrDb},
                                   {"noise", covFile.empty() ? "white" : "covariance"}});
    return 0;
}
