//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Downstream consumer of an installed MNE-CPP SDK: acquire, filter, describe and store one second of data.
 *
 * Uses the components it is built with (MNE_CONSUMER_COMPONENTS in CMakeLists.txt), so that each SDK profile is
 * tested with its own: one second of the seeded synthetic source (acq) or of two sines, measurement info for it
 * (core), an event file written and read back (io), a 30 Hz zero-phase low-pass that keeps a 10 Hz sine and removes
 * a 60 Hz one as the closed form says (dsp), and the data as a source estimate written to an .stc file and
 * read back (inv). Exits non-zero when any step fails.
 */

#include <mne/core/core.h>
#include <mne/io/io.h>
#include <mne/math/math.h>
#ifdef MNE_CONSUMER_ACQ
#include <mne/acq/acq.h>
#endif
#ifdef MNE_CONSUMER_DSP
#include <mne/dsp/dsp.h>
#endif
#ifdef MNE_CONSUMER_INV
#include <mne/inv/inv.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <string>
#include <vector>

namespace
{

constexpr double kSfreq = 250.0;
constexpr int kSamples = 250;

[[maybe_unused]] std::string number(double value)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.3g", value);
    return text;
}

bool check(bool ok, const char* step, const std::string& detail)
{
    std::printf("%s %s: %s\n", ok ? "OK    " : "FAILED", step, detail.c_str());
    return ok;
}

// One second of five channels: a 10 Hz sine plus a 60 Hz sine of a third of its amplitude, each scaled by a gain
[[maybe_unused]] mne::Matrix<double> two_sines(double gain10, double gain60)
{
    mne::Matrix<double> data(5, kSamples);
    for (std::size_t c = 0; c < data.extent(0); ++c) {
        for (std::size_t s = 0; s < data.extent(1); ++s) {
            const double t = static_cast<double>(s) / kSfreq;
            data[c, s] = gain10 * std::sin(2.0 * std::numbers::pi * 10.0 * t + 0.3 * static_cast<double>(c)) +
                gain60 * std::sin(2.0 * std::numbers::pi * 60.0 * t) / 3.0;
        }
    }
    return data;
}

[[maybe_unused]] bool all_finite(const mne::Matrix<double>& data)
{
    return std::all_of(data.data_handle(), data.data_handle() + data.size(), [](double value) { return std::isfinite(value); });
}

#ifdef MNE_CONSUMER_DSP
// Gain of a zero-phase (forward and backward) digital Butterworth low-pass of the given order designed by the
// bilinear transform: the squared magnitude 1/(1 + (tan(pi f/fs)/tan(pi fc/fs))^(2 order))
double zero_phase_butterworth_gain(double f, double fc, int order, double fs)
{
    return 1.0 / (1.0 + std::pow(std::tan(std::numbers::pi * f / fs) / std::tan(std::numbers::pi * fc / fs), 2 * order));
}
#endif

} // namespace

int main()
{
    bool ok = true;

#ifdef MNE_CONSUMER_ACQ
    using namespace std::chrono_literals;
    auto device = mne::AcquisitionDevice::open("synthetic://?eeg=4&sfreq=250&duration=1&realtime=0&seed=3");
    if (!device) {
        std::fprintf(stderr, "open: %s\n", device.error().text().c_str());
        return EXIT_FAILURE;
    }
    auto reader = device->stream().reader(mne::StreamReader::ReadMode::Lossless);
    if (!reader || !device->start().ok()) {
        std::fprintf(stderr, "cannot start the source\n");
        return EXIT_FAILURE;
    }
    const auto info = reader->stream().info();
    const auto channels = reader->channelCount();
    mne::Matrix<double> data(static_cast<std::size_t>(channels), kSamples);
    const auto samples = mne::StridedMatrixRef<double>::columnMajor(data.data_handle(), channels, kSamples);
    const auto block = reader->read(samples, 5s);
    if (!block || block->samples != kSamples || block->lost != 0) {
        std::fprintf(stderr, "cannot read one second\n");
        return EXIT_FAILURE;
    }
    device->close();
    ok &= check(all_finite(data) && mne::row(data, 0)[kSamples / 2] != 0.0, "acq",
                std::to_string(data.extent(0)) + " channels from synthetic://");
    const double sfreq = info->sfreq;
#else
    const mne::Matrix<double> data = two_sines(1.0, 1.0);
    const double sfreq = kSfreq;
#endif

    mne::Info fiffInfo;
    fiffInfo.sfreq = static_cast<float>(sfreq);
    fiffInfo.nchan = static_cast<int>(data.extent(0));
    ok &= check(fiffInfo.nchan == 5 && fiffInfo.sfreq == 250.0f, "core", std::to_string(fiffInfo.nchan) + " channels at 250 Hz");

    const mne::Matrix<int> eventRows{{25, 0, 1}, {125, 0, 2}, {200, 0, 1}};
    const mne::Events events(eventRows);
    const auto written = mne::write_events_fif("sdk_consumer-eve.fif", events);
    const auto readBack = written ? mne::read_events_fif("sdk_consumer-eve.fif") : mne::Expected<mne::Events>(std::unexpected(written.error()));
    ok &= check(readBack && readBack->events == eventRows, "io", readBack ? "3 events written to and read from FIFF" : readBack.error().what());

#ifdef MNE_CONSUMER_DSP
    // Away from the edges a zero-phase filter scales each sine by its gain: 0.99989 at 10 Hz, 0.00100 at 60 Hz
    const auto sos = mne::IIRFilter::designButterworth(4, mne::IIRFilter::LowPass, 30.0, 0.0, sfreq);
    const mne::Matrix<double> sines = two_sines(1.0, 1.0);
    const mne::Matrix<double> filtered = mne::IIRFilter::applyZeroPhaseMatrix(sines, sos);
    const mne::Matrix<double> expected =
        two_sines(zero_phase_butterworth_gain(10.0, 30.0, 4, kSfreq), zero_phase_butterworth_gain(60.0, 30.0, 4, kSfreq));
    if (filtered.extent(0) != expected.extent(0) || filtered.extent(1) != kSamples) {
        std::fprintf(stderr, "Unexpected filtered signal dimensions\n");
        return EXIT_FAILURE;
    }
    double filterError = 0.0;
    for (std::size_t s = kSamples / 4; s < kSamples / 4 + kSamples / 2; ++s) {
        for (std::size_t c = 0; c < expected.extent(0); ++c) {
            const double error = std::abs(filtered[c, s] - expected[c, s]);
            if (!std::isfinite(error)) {
                return EXIT_FAILURE;
            }
            filterError = std::max(filterError, error);
        }
    }
    ok &= check(filterError < 1e-5, "dsp", "30 Hz low-pass of 10 and 60 Hz sines against the closed form, error " + number(filterError));
    const mne::Matrix<double> filteredData = mne::IIRFilter::applyZeroPhaseMatrix(data, sos);
    ok &= check(filteredData.extent(0) == data.extent(0) && filteredData.extent(1) == data.extent(1) && all_finite(filteredData), "dsp", "every channel filtered");
#endif

#ifdef MNE_CONSUMER_INV
    std::vector<mne::VertexIndex> vertices;
    for (int v = 0; v < static_cast<int>(data.extent(0)); ++v) {
        vertices.emplace_back(v * 10);
    }
    const Eigen::Map<const Eigen::MatrixXd> amplitudes(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1)));
    const mne::SourceEstimate stc(amplitudes, vertices, 0.0f, static_cast<float>(1.0 / sfreq));
    const auto stored = stc.write("sdk_consumer.stc");
    const auto loaded = stored ? mne::SourceEstimate::read("sdk_consumer.stc")
                               : mne::Expected<mne::SourceEstimate>(std::unexpected(stored.error()));
    // An .stc file holds single-precision amplitudes
    const double stcError = loaded && loaded->data.rows() == amplitudes.rows() && loaded->data.cols() == amplitudes.cols()
        ? (loaded->data - amplitudes).cwiseAbs().maxCoeff() / amplitudes.cwiseAbs().maxCoeff()
        : 1.0;
    ok &= check(loaded && stcError < 1e-6 && loaded->vertices == vertices, "inv",
                loaded ? "source estimate written to and read from .stc, relative error " + number(stcError) : loaded.error().what());
#endif

    std::printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
