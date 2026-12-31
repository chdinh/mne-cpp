//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Track alpha power on each EEG channel as a FIFF recording plays.
 *
 * With no arguments this program records twelve seconds from the seeded EEG simulator, replays the
 * temporary file in uneven blocks and checks every estimate against an offline Fourier transform.
 * Pass a URI such as `fiff:///data/subject_raw.fif?speed=2` to watch a recording at twice normal speed.
 * Use a continuous segment without bad intervals or recording skips. Marked bad channels are omitted.
 *
 * Each row gives the original sample range [first, stop), the time of its last sample relative to the
 * start of the file, and the power on every good EEG channel in squared microvolts. The estimate uses
 * about one second of past samples and advances by a quarter second, both rounded to whole samples.
 * It integrates the one-sided rectangular-window periodogram over the bins from 8 through 13 Hz.
 * The reported time is the last contributing sample, independent of replay speed and computer latency.
 *
 * For an independent check, run this directory's `check_alpha.py` with the executable path and optionally
 * `--raw subject_raw.fif`. It checks bin edges, excluded channels, a replay seek and the output of
 * MNE-Python's Welch estimator with a boxcar window, mean removal and no averaging across time.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/acq/acq.h>
#include <mne/acq/fiff/acq_fiff.h>
#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/io/io.h>
#include <mne/viz/viz.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <format>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace mne;
using namespace std::chrono_literals;

namespace
{

/** Produce a local example input, including a non-EEG channel and stimulus events. */
std::string demo_replay(const TemporaryDirectory& directory)
{
    if (!directory.is_valid()) {
        throw std::runtime_error("Cannot create the temporary recording directory");
    }
    const std::string path = utf8_from_path(directory.file_path("alpha_raw.fif"));
    auto device = AcquisitionDevice::open("synthetic://?eeg=3&meg=1&sfreq=256&duration=12&realtime=0&seed=7");
    if (!device) {
        throw std::runtime_error(device.error().text());
    }
    auto recorder = FIFFRecorder::start(device->stream(), path);
    if (!recorder) {
        throw std::runtime_error(recorder.error().text());
    }
    if (const auto error = device->start(); !error.ok()) {
        throw std::runtime_error(error.text());
    }
    const auto deadline = std::chrono::steady_clock::now() + 30s;
    while (recorder->isRecording()) {
        if (std::chrono::steady_clock::now() > deadline) {
            device->close();
            throw std::runtime_error("The simulator did not finish in 30 seconds");
        }
        std::this_thread::sleep_for(10ms);
    }
    device->close();
    if (const auto error = recorder->stop(); !error.ok()) {
        throw std::runtime_error(error.text());
    }
    if (recorder->stats().lost || recorder->stats().samples != 12 * 256) {
        throw std::runtime_error("The simulator recording was incomplete");
    }
    return DeviceURI{"fiff", path, {{"block", "37"}, {"speed", "20"}}}.toString();
}

//! [acq_alpha_periodogram]
/** Goertzel recurrence at each alpha bin. The ring cursor points at the oldest sample. */
double alpha_power(std::span<const double> ring, std::size_t cursor, std::span<const double> coefficients)
{
    const double n = static_cast<double>(ring.size());
    // Sum in sample order so a seek cannot change the rounding of an otherwise identical window.
    const auto tail = ring.subspan(cursor);
    const auto head = ring.first(cursor);
    const double total = std::accumulate(tail.begin(), tail.end(), 0.0);
    const double mean = std::accumulate(head.begin(), head.end(), total) / n;
    double sum = 0.0;
    for (double coefficient : coefficients) {
        double previous = 0.0;
        double older = 0.0;
        for (std::size_t t = 0, index = cursor; t < ring.size(); ++t) {
            const double current = (ring[index] - mean) + coefficient * previous - older;
            older = previous;
            previous = current;
            if (++index == ring.size()) {
                index = 0;
            }
        }
        const double real = previous - 0.5 * coefficient * older;
        sum += real * real + (1.0 - 0.25 * coefficient * coefficient) * older * older;
    }
    // Only positive frequencies below Nyquist contribute. Include their negative-frequency mirrors.
    return 2.0 * sum / (n * n);
}
//! [acq_alpha_periodogram]

/** Direct DFT of the stored simulator samples, independent of the recurrence, ring and hop logic. */
void check_demo(const std::vector<std::vector<double>>& samples, const std::vector<std::vector<double>>& estimates)
{
    constexpr std::size_t n = 256;
    if (samples.size() != 3 || estimates.size() != 3) {
        throw std::runtime_error("Expected three EEG channels");
    }
    for (std::size_t c = 0; c < samples.size(); ++c) {
        if (samples[c].size() != 12 * n || estimates[c].size() != 45) {
            throw std::runtime_error("Expected twelve seconds and 45 trailing windows");
        }
        for (std::size_t frame = 0; frame < estimates[c].size(); ++frame) {
            double power = 0.0;
            for (int bin = 8; bin <= 13; ++bin) {
                std::complex<double> amplitude{};
                for (std::size_t i = 0; i < n; ++i) {
                    const double phase = -2.0 * std::numbers::pi * bin * static_cast<double>(i) / n;
                    amplitude += samples[c][64 * frame + i] * std::polar(1.0, phase);
                }
                power += 2.0 * std::norm(amplitude) / (n * n);
            }
            if (!std::isfinite(power) || std::abs(estimates[c][frame] - power) > 1e-10 * power + 1e-12) {
                throw std::runtime_error(std::format("Offline DFT mismatch at channel {}, window {}", c, frame));
            }
        }
    }
}

/** Check the file metadata before replay. A skip in FIFF would otherwise replay as zeros. */
Raw open_continuous(const std::string& uri)
{
    const auto source = DeviceURI::parse(uri);
    if (!source || source->scheme != "fiff" || source->param("loop")) {
        throw std::runtime_error("Use a fiff:// recording without loop, e.g. fiff:///data/eeg_raw.fif?speed=2");
    }
    auto raw = read_raw_fif(path_from_utf8(source->target));
    if (!raw) {
        throw std::runtime_error("Cannot read the FIFF recording. Check its path and format");
    }
    const auto* file = dynamic_cast<const FIFFRawSource*>(raw->source.get());
    if (!file || std::ranges::any_of(file->rawdir, [](const auto& buffer) { return buffer.ent.kind == -1; })) {
        throw std::runtime_error("Select a continuous recording without missing FIFF buffers");
    }
    for (const auto& annotation : raw->annotations) {
        const auto label = to_lower(annotation.description);
        if (label.starts_with("bad") || label.starts_with("edge")) {
            throw std::runtime_error("Crop to a continuous interval without BAD or EDGE annotations before replay");
        }
    }
    return std::move(*raw);
}

void replay(const std::string& uri, bool demo)
{
    const auto raw = open_continuous(uri);
    auto device = AcquisitionDevice::open(uri);
    if (!device) {
        throw std::runtime_error(device.error().text());
    }
    const auto stream = device->stream();
    const auto info = stream.info();
    if (!info->replayFirstSample || *info->replayFirstSample < raw.first_samp || *info->replayFirstSample > raw.last_samp) {
        throw std::runtime_error("Missing or invalid FIFF sample origin");
    }
    const std::int64_t first = *info->replayFirstSample;
    const double rate = info->sfreq;
    if (!std::isfinite(rate) || rate <= 26 || rate > 1000000) {
        throw std::runtime_error("Choose EEG sampled above 26 Hz and at most 1 MHz");
    }
    std::vector<std::size_t> eeg;
    for (std::size_t c = 0; c < info->channelCount(); ++c) {
        const auto& channel = info->channels[c];
        if (channel.kind == StreamChannelKind::Eeg && !raw.info.isBad(channel.name)) {
            if (channel.unit != StreamUnit::Volt || channel.unitExponent != 0) {
                throw std::runtime_error("Expected FIFF EEG channels calibrated in volts");
            }
            eeg.push_back(c);
        }
    }
    if (eeg.empty()) {
        throw std::runtime_error("The recording needs at least one good EEG channel");
    }

    const auto window = static_cast<std::size_t>(std::llround(rate));
    const auto hop = static_cast<std::size_t>(std::llround(rate / 4));
    const double n = static_cast<double>(window);
    std::vector<double> coefficients;
    for (int bin = 1; bin * rate <= 13 * n; ++bin) {
        if (bin * rate >= 8 * n) {
            coefficients.push_back(2 * std::cos(2 * std::numbers::pi * bin / n));
        }
    }
    constexpr std::size_t maxBlock = 256;
    std::vector<double> decoded(maxBlock * info->channelCount());
    std::vector<std::vector<double>> history(eeg.size(), std::vector<double>(window));
    std::vector<std::vector<double>> stored(eeg.size());
    std::vector<std::vector<double>> traces(eeg.size());
    std::vector<double> times;
    times.reserve(240);
    for (auto& trace : traces) {
        trace.reserve(240);
    }
    if (demo) {
        for (auto& channel : stored) {
            channel.reserve(12 * 256);
        }
    }
    std::printf("first\tstop\tlast_s");
    for (const auto c : eeg) {
        std::printf("\t%s [uV^2]", info->channels[c].name.c_str());
    }
    std::printf("\n");

    //! [acq_alpha_replay]
    StreamReaderOptions options;
    options.gating = true; // Backpressure keeps a fast replay from overwriting unread samples.
    auto reader = stream.reader(StreamReader::ReadMode::Lossless, options);
    if (!reader) {
        throw std::runtime_error(reader.error().text());
    }
    if (const auto error = device->start(); !error.ok()) {
        throw std::runtime_error(error.text());
    }
    std::uint64_t received = 0;
    std::size_t cursor = 0;
    for (;;) {
        auto lease = reader->lease(1, 10s, maxBlock);
        if (!lease) {
            if (lease.error() == StreamErrorCode::EndOfStream) {
                break;
            }
            throw std::runtime_error(lease.error().text());
        }
        const SampleBlock& block = **lease;
        if (block.firstSample() != received) {
            throw std::runtime_error("Missing or repeated samples in the replay");
        }
        const auto data = StridedMatrixRef<double>::columnMajor(decoded.data(), info->channelCount(), block.sampleCount());
        if (const auto error = decode(block, data); !error.ok()) {
            throw std::runtime_error(error.text());
        }
        for (std::size_t s = 0; s < block.sampleCount(); ++s) {
            for (std::size_t c = 0; c < eeg.size(); ++c) {
                const double microvolts = decoded[s * info->channelCount() + eeg[c]] * 1e6;
                if (!std::isfinite(microvolts)) {
                    throw std::runtime_error("Nonfinite EEG sample. Check the recording before replay");
                }
                history[c][cursor] = microvolts;
                if (demo) {
                    stored[c].push_back(microvolts);
                }
            }
            cursor = (cursor + 1) % window;
            ++received;
            if (received < window || (received - window) % hop != 0) {
                continue;
            }

            const auto stop = first + static_cast<std::int64_t>(received);
            const double last = static_cast<double>(stop - 1 - raw.first_samp) / rate;
            std::printf("%lld\t%lld\t%.15g", static_cast<long long>(stop - static_cast<std::int64_t>(window)), static_cast<long long>(stop), last);
            const bool plot = times.size() < 240; // Keep about one minute for the figure.
            if (plot) {
                times.push_back(last);
            }
            for (std::size_t c = 0; c < eeg.size(); ++c) {
                const double power = alpha_power(history[c], cursor, coefficients);
                if (!std::isfinite(power) || power < 0) {
                    throw std::runtime_error("Invalid alpha power. Check the EEG values and calibration");
                }
                std::printf("\t%.15g", power);
                if (plot) {
                    traces[c].push_back(power);
                }
            }
            std::printf("\n");
            std::fflush(stdout);
        }
    }
    //! [acq_alpha_replay]
    device->close();
    if (received != static_cast<std::uint64_t>(raw.last_samp - first + 1) || times.empty()) {
        throw std::runtime_error("Expected a complete replay with at least one second of EEG");
    }
    if (demo) {
        check_demo(stored, traces);
    }

    if (!viz::FigureWriter::enabled()) {
        return;
    }
    viz::LineChart chart;
    chart.set_title("EEG alpha power (8–13 Hz)");
    chart.set_x_label("Time of last sample (s)");
    chart.set_y_label("Power (µV²)");
    for (std::size_t c = 0; c < std::min<std::size_t>(eeg.size(), 4); ++c) {
        chart.add_series(times, traces[c], info->channels[eeg[c]].name);
    }
    const auto figure = viz::FigureWriter::save(chart.render(920, 460, viz::FontTextMetrics(viz::FontLibrary::shared()), viz::Font{}),
                                                "acq_realtime_feature", "Alpha power in trailing one-second windows, shown for up to four good EEG channels and the first 240 estimates.");
    if (figure.empty()) {
        throw std::runtime_error("Cannot write the figure. Check MNE_CPP_FIGURE_DIR");
    }
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        std::printf("Usage: ex_acq_realtime_feature [fiff:///data/eeg_raw.fif?speed=2]\n"
                    "Stream EEG alpha power in uV^2. Omit the URI to replay and verify simulated EEG.\n");
        return argc > 2 ? 1 : 0;
    }
    Log::set_level(Log::Level::Warning); // Keep standard output tab-separated, including when piped.
    try {
        if (const auto error = register_fiff_scheme(); !error.ok()) {
            throw std::runtime_error(error.text());
        }
        if (argc == 1) {
            const TemporaryDirectory directory("ex_acq_realtime_feature");
            replay(demo_replay(directory), true);
        } else {
            replay(argv[1], false);
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
