//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_ubm_native_reference.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Replay SI contexts prepared by scripts/ml/check_ubm_native.py through Scan.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_ubm_stream.h"
#include <mne/acq/sample_stream.h>
#include <mne/ml/backends/onnx/onnx_backend.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using namespace mne;

namespace
{
using Stream = ScanUBMStream;

template<typename T>
T require_value(Expected<T> value)
{
    if (!value) {
        throw std::runtime_error(value.error().what());
    }
    return std::move(*value);
}

void continuous_replay(const StreamInfo& info, std::span<const double> samples, std::size_t trainingEnd,
                       Stream::Calibration calibration, Stream::Encoder encoder, std::string_view mode)
{
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;
    SampleStreamOptions options;
    options.capacitySamples = 2048;
    options.mirror = false;
    options.lockMemory = false;
    auto writer = StreamWriter::create(info, options);
    if (!writer) {
        throw std::runtime_error("Cannot open the native replay stream.");
    }
    auto worker = require_value(Stream::attach(writer->stream(), std::move(calibration.channels), 200, calibration.probeJson, std::move(encoder)));
    const auto rows = info.channels.size();
    const auto count = samples.size() / rows;
    auto next = trainingEnd + 1600;
    const bool streaming = mode == "--streaming";
    const bool paced = streaming || mode == "--paced";
    struct Arrival
    {
        std::size_t required;
        std::size_t end;
        Clock::time_point ready;
        Clock::time_point scheduled;
    };
    std::vector<Arrival> arrivals;
    if (streaming) {
        if (count >= next + 256 * 200) {
            throw std::runtime_error("Streaming fixture exceeds the 256-decision observation history.");
        }
        arrivals.reserve(256);
    }
    const auto emit_window = [paced](const Stream::Decision& d, Arrival arrival, Clock::time_point published) {
        if (d.window.end != static_cast<std::int64_t>(arrival.required) ||
            d.blockEnd != static_cast<std::int64_t>(arrival.end) || published < arrival.ready) {
            throw std::runtime_error("Inconsistent window or publication clock.");
        }
        const auto delay = std::chrono::duration<double, std::milli>(published - arrival.ready).count();
        std::cout << "window " << d.window.sample << ' ' << d.blockEnd << ' ' << d.predicted << ' ' << std::setprecision(17) << delay;
        for (const auto score : d.scores) {
            std::cout << ' ' << score;
        }
        std::cout << '\n';
        if (paced) {
            const auto scheduledDelay = std::chrono::duration<double, std::milli>(published - arrival.scheduled).count();
            std::cout << "scheduled " << arrival.end << ' ' << scheduledDelay << '\n';
        }
    };
    std::size_t decisions = 0;
    // Leave the training boundary inside a block. Feed every sample through the acquisition reader.
    Clock::time_point start{};
    Clock::duration worstLateness{};
    std::size_t overdueBlocks = 0;
    std::size_t heldOutBlocks = 0;
    for (std::size_t offset = 0; offset < count; offset += 73) {
        const auto length = std::min<std::size_t>(73, count - offset);
        const auto end = offset + length;
        auto view = writer->beginWrite(length);
        if (!view || !encode(StridedMatrixRef<const double>::columnMajor(samples.data() + offset * rows, rows, length), *view)) {
            throw std::runtime_error("Cannot encode native SI samples.");
        }
        Clock::time_point scheduled{};
        if (paced && end > trainingEnd) {
            if (offset <= trainingEnd) {
                start = Clock::now();
            }
            scheduled = start + 5ms * static_cast<std::int64_t>(end - trainingEnd);
            std::this_thread::sleep_until(scheduled);
        }
        const auto ready = Clock::now();
        writer->commit(length);
        if (paced && end > trainingEnd) {
            // Draining a previous result can delay the producer. Keep the
            // original acquisition clock even when replay falls behind.
            ++heldOutBlocks;
            worstLateness = std::max(worstLateness, ready - scheduled);
            if (end < count && ready >= scheduled + 5ms * static_cast<std::int64_t>(std::min<std::size_t>(73, count - end)))
                ++overdueBlocks;
        }
        std::size_t read = 0;
        while (read < length) {
            const auto part = worker->poll();
            if (!part || !*part || *part > length - read) {
                throw std::runtime_error("Missing or invalid native replay block.");
            }
            read += *part;
        }
        if (end < next) {
            continue;
        }
        const Arrival arrival{next, end, ready, scheduled};
        next += 200;
        if (streaming) {
            // No drain, report, I/O or allocation on the producer between arrivals.
            arrivals.push_back(arrival);
            continue;
        }
        worker->drain();
        const auto report = worker->report();
        const auto published = Clock::now();
        if (!report.latest || report.stale || report.issue != Stream::Report::Issue::None || report.failed ||
            report.dropped || report.reportedLostSamples || report.discontinuities || report.fromReady.count != ++decisions) {
            throw std::runtime_error("Missing, late or stale sliding-window decision.");
        }
        emit_window(*report.latest, arrival, published);
    }
    if (streaming) {
        worker->drain();
        const auto report = worker->report(true);
        if (!report.latest || report.stale || report.issue != Stream::Report::Issue::None || report.failed ||
            report.dropped || report.reportedLostSamples || report.discontinuities || report.omitted ||
            report.fromReady.count != arrivals.size() || report.decisions.size() != arrivals.size()) {
            throw std::runtime_error("Incomplete streaming replay: " + std::to_string(report.fromReady.count) +
                                     " of " + std::to_string(arrivals.size()) + " windows processed, " +
                                     std::to_string(report.dropped) + " dropped, " + std::to_string(report.failed) + " failed.");
        }
        for (std::size_t i = 0; i < arrivals.size(); ++i) {
            const auto& d = report.decisions[i];
            emit_window(d, arrivals[i], d.published);
        }
    }
    if (paced) {
        std::cout << "pacing " << heldOutBlocks << ' ' << overdueBlocks << ' '
                  << std::chrono::duration<double, std::milli>(worstLateness).count() << '\n';
    }
}

void replay(const char* model, std::istream& fixture, std::string_view mode)
{
    std::size_t rows{}, count{}, width{};
    fixture >> rows >> count >> width;
    if (!rows || rows > 306 || !count || count > 60000 || (width != 3 && width != 8)) {
        throw std::runtime_error("Expected a complete 200 Hz sample recording and EEG or MEG features.");
    }
    StreamInfo info;
    info.sfreq = 200;
    info.format = SampleFormat::Float64;
    info.replayFirstSample = 0;
    std::vector<Stream::ChannelFeatures> features(rows);
    for (auto& channel : features) {
        fixture >> std::quoted(channel.name);
        channel.position.resize(width);
        for (auto& v : channel.position) {
            fixture >> v;
        }
        auto& row = info.channels.emplace_back();
        row.name = channel.name;
        row.kind = width == 3 ? StreamChannelKind::Eeg : StreamChannelKind::Meg;
        row.unit = width == 3 ? StreamUnit::Volt : (channel.position[6] == 1 ? StreamUnit::Tesla : StreamUnit::TeslaPerMeter);
    }

    std::array<Stream::Stimulus, 16> events{};
    std::int64_t end = 0;
    for (auto& e : events) {
        fixture >> e.sample >> e.conditionId;
        if (e.sample < end + 400 || e.sample > static_cast<std::int64_t>(count) - 1200 || e.conditionId < 1 || e.conditionId > 4) {
            throw std::runtime_error("Invalid or overlapping context in sample fixture.");
        }
        end = e.sample + 1200;
    }
    std::vector<double> samples(rows * count);
    if (fixture.get() != '\n' || !fixture.read(reinterpret_cast<char*>(samples.data()), static_cast<std::streamsize>(samples.size() * sizeof(double))) ||
        fixture.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Unexpected sample fixture size.");
    }
    if (!register_onnx_backend()) {
        throw std::runtime_error("Could not register the ONNX Runtime backend.");
    }
    const ModelVariant variant{.file = model, .format = "onnx", .backend = "", .device = InferenceDevice::Cpu, .precision = ModelPrecision::Float32};
    auto encoder = require_value(Stream::bind(require_value(UniversalBrainEncoder::load(std::span(&variant, 1), {}, InferencePlacement{.threads = 2, .spinning = false}))));
    constexpr std::array ids{1, 2, 3, 4};
    auto calibration = require_value(Stream::fitProbe(info, features, samples, ids, std::span(events).first(12), encoder));
    if (mode == "--export") {
        std::cout << "calibration " << mne::JSONDocument(calibration.toJson()).to_json(mne::JSONDocument::Compact) << '\n';
    } else if (!mode.empty()) {
        continuous_replay(info, samples, static_cast<std::size_t>(events[11].sample + 1200), std::move(calibration), std::move(encoder), mode);
        return;
    }
    auto worker = require_value(Stream::prepare(info, std::move(calibration.channels), 200, calibration.probeJson, std::move(encoder)));
    for (const auto& event : std::span(events).last(4)) {
        // Preserve the 200 Hz clock across deliberately omitted inter-event intervals.
        const auto start = static_cast<std::size_t>(event.sample - 400);
        for (std::size_t offset = 0; offset < 1600; offset += 73) {
            const auto length = std::min<std::size_t>(73, 1600 - offset);
            if (!worker->push({start + offset, length}, std::span(samples).subspan((start + offset) * rows, length * rows))) {
                throw std::runtime_error("Scan rejected an input block.");
            }
        }
        worker->drain();
        const auto report = worker->report();
        if (!report.latest || report.failed || report.dropped || report.latest->window.sample != event.sample ||
            report.latest->blockEnd != event.sample + 1200) {
            throw std::runtime_error("Expected a fresh decision exactly six seconds after the stimulus.");
        }
        std::cout << "decision " << report.latest->window.sample << ' ' << report.latest->predicted;
        for (const double score : report.latest->scores) {
            std::cout << ' ' << std::setprecision(17) << score;
        }
        std::cout << '\n';
    }
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 3 && !(argc == 4 && (std::string_view(argv[3]) == "--continuous" || std::string_view(argv[3]) == "--paced" || std::string_view(argv[3]) == "--streaming" || std::string_view(argv[3]) == "--export"))) {
        std::cerr << "Use scripts/ml/check_ubm_native.py to prepare the local sample fixture.\n";
        return 2;
    }
    try {
        std::ifstream fixture(argv[2], std::ios::binary);
        replay(argv[1], fixture, argc == 4 ? argv[3] : "");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
