//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    mne_acq: list, inspect, record and re-publish acquisition sources from the command line.
 *
 *   mne_acq list [--timeout s] [--fiff-dir folder]                         schemes and reachable sources with ready-to-use URIs
 *   mne_acq info <uri>                                 device, streams and channels of a source
 *   mne_acq record <uri> <output> [--source-stream input] [--format type] [--duration s]     record one stream or a BIDS session
 *   mne_acq stream <uri> [--source-stream input] --lsl [--name n] [--duration s]   publish the first stream as an LSL outlet
 *   mne_acq stream <uri> [--source-stream input] --brainflow-multicast a:p [--master-board id]   publish it for BrainFlow's STREAMING_BOARD
 *   mne_acq view <uri> [--window s] [--duration s] [--screenshot file.png]   live traces in a sweep display
 *
 * record and stream run until the duration has passed, the source ends (e.g. a file replay without loop) or
 * Ctrl+C. view opens an SDL3 window (mne_viz_sdl) or, in builds without it, a Qt window (mne_viz_qt); a build
 * with neither reports view as unavailable. Exit codes: 0 success, 1 usage error, 2 the source or the output
 * failed or view is unavailable.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/acq/acq.h>
#include <mne/acq/devices/brainflow/brainflow_streamer.h>
#include <mne/acq/fiff/acq_fiff.h>
#include <mne/acq/fiff/recording_session.h>
#include <mne/acq/fiff/stream_recorder.h>
#include <mne/base/base.h>
#if defined(MNE_ACQ_VIEW)
#include "acq_view.h"
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

namespace
{

constexpr int kUsageError = 1;
constexpr int kRunError = 2;

std::atomic<bool> g_interrupted{false};

extern "C" void onInterrupt(int /*signal*/)
{
    g_interrupted.store(true);
}

const char* formatName(SampleFormat format)
{
    switch (format) {
        case SampleFormat::Int16:
            return "int16";
        case SampleFormat::Int24Packed:
            return "int24";
        case SampleFormat::Int32:
            return "int32";
        case SampleFormat::Float32:
            return "float32";
        case SampleFormat::Float64:
            return "float64";
        case SampleFormat::ComplexInt16:
            return "complex int16";
        case SampleFormat::ComplexFloat32:
            return "complex float32";
    }
    return "?";
}

const char* kindName(StreamChannelKind kind)
{
    static constexpr const char* kNames[] = {"unknown", "EEG", "MEG", "OPM", "ECG", "EOG", "ERG", "EMG",
                                             "sEEG", "ECoG", "DBS", "fNIRS", "respiration", "GSR", "stim",
                                             "accelerometer", "gyroscope", "temperature", "timestamp", "marker",
                                             "mr_receive", "stim_current", "stim_voltage", "magnetic_stim", "audio", "light",
                                             "trigger_out", "mr_transmit", "mr_gradient", "rf_switch", "clock_sync", "misc", "position", "orientation"};
    static_assert(std::size(kNames) == static_cast<std::size_t>(StreamChannelKind::Orientation) + 1);
    const auto index = static_cast<std::size_t>(kind);
    return index < std::size(kNames) ? kNames[index] : "other";
}

std::string unitName(const StreamChannelInfo& channel)
{
    static constexpr const char* kUnits[] = {"?", "", "V", "A", "T", "T/m", "Am", "m/s^2", "rad/s", "degC",
                                             "s", "Ohm", "W", "Pa", "M", "m"};
    static_assert(std::size(kUnits) == static_cast<std::size_t>(StreamUnit::Meter) + 1);
    const auto index = static_cast<std::size_t>(channel.unit);
    std::string unit = index < std::size(kUnits) ? kUnits[index] : "?";
    if (channel.unitExponent != 0 && !unit.empty()) {
        unit = "1e" + std::to_string(channel.unitExponent) + " " + unit;
    }
    return unit;
}

/** Registers the schemes of the bridge and device libraries; loading a library registers none. */
void registerSchemes()
{
    register_fiff_scheme();
    register_lsl_scheme();
    static_cast<void>(register_device_schemes());
}

/** Opens @p uri, printing the error; all schemes are registered first. */
StreamExpected<AcquisitionDevice> openSource(const std::string& uri)
{
    registerSchemes();
    auto device = AcquisitionDevice::open(uri);


    return device;
}

/** Waits until @p done(), the duration (0 = none) has passed or Ctrl+C. */
template<typename Done>
void waitUntil(double seconds, Done done)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (!done() && !g_interrupted.load() && (seconds <= 0.0 || std::chrono::steady_clock::now() < deadline)) {
        std::this_thread::sleep_for(20ms);
    }
}

//=============================================================================================================

int list(double timeout, const CommandLineParser& parser)
{
    if (parser.is_set("fiff-dir")) {
        const auto path = path_from_utf8(parser.value("fiff-dir"));
        if (path.empty()) {
            return parser.fail("usage", "Specify a directory after --fiff-dir.", {}, kUsageError);
        }
        if (const auto error = register_fiff_scheme(path); !error.ok()) {
            return parser.fail("directory", error.text(), "Select the folder containing raw .fif files.", kRunError);
        }
    }
    registerSchemes();
    DeviceRegistry& registry = DeviceRegistry::instance();
    const auto found = registry.discover(std::chrono::milliseconds(static_cast<long long>(timeout * 1000.0)));
    if (parser.json_output()) {
        JSONArray schemes, sources;
        for (const auto& entry : registry.schemes()) {
            schemes.append(JSONObject{{"scheme", entry.scheme}, {"description", entry.description}});
        }
        for (const auto& device : found) {
            sources.append(JSONObject{{"uri", device.uri}, {"label", device.label}, {"detail", device.detail}, {"available", device.available}});
        }
        parser.print_result(JSONObject{{"command", "list"}, {"schemes", schemes}, {"sources", sources}});
        return 0;
    }
    std::print("Schemes:\n");
    for (const DeviceSchemeInfo& scheme : registry.schemes()) {
        std::print("  {:<14} {}\n", scheme.scheme + "://", scheme.description);
    }
    std::print("Sources (searched for {:.1f} s):\n", timeout);

    if (found.empty()) {
        std::print("  none\n");
    }
    for (const DiscoveredDevice& device : found) {
        std::print("  {}  {} ({}){}\n", device.uri, device.label, device.detail, device.available ? "" : " [unavailable]");
    }
    return 0;
}

//=============================================================================================================

int info(const std::string& uri, const CommandLineParser& parser)
{
    auto device = openSource(uri);
    if (!device) {
        return parser.fail("device", device.error().text(), "Run mne_acq list to see available sources.", kRunError);
    }
    const DeviceDescription description = device->description();
    if (parser.json_output()) {
        JSONArray streams;
        for (const auto& stream : device->streams()) {
            const auto details = stream.info();
            if (!details) {
                return parser.fail("device", "Stream metadata is unavailable.", "Reconnect the source.", kRunError);
            }
            JSONArray channels;
            for (const auto& channel : details->channels) {
                channels.append(JSONObject{{"name", channel.name}, {"kind", kindName(channel.kind)}, {"unit", unitName(channel)}});
            }
            streams.append(JSONObject{{"name", details->name}, {"direction", stream.direction() == StreamDirection::Input ? "input" : "output"}, {"sfreq_hz", details->sfreq}, {"clock_domain", details->clockDomain}, {"format", formatName(details->format)}, {"channels", channels}});
        }
        device->close();
        parser.print_result(JSONObject{{"command", "info"}, {"backend", description.backend}, {"backend_version", description.backendVersion}, {"device", description.device}, {"streams", streams}});
        return 0;
    }
    std::print("{}\n  backend   {}{}\n  device    {}\n", description.uri, description.backend,
               description.backendVersion.empty() ? std::string() : " (" + description.backendVersion + ")", description.device);
    for (const SampleStream& stream : device->streams()) {
        const auto streamInfo = stream.info();
        std::print("Stream \"{}\": {} channels, {}, {:g} Hz{}{}\n", streamInfo->name, streamInfo->channels.size(),
                   formatName(streamInfo->format), streamInfo->sfreq, streamInfo->clockDomain.empty() ? "" : ", clock ",
                   streamInfo->clockDomain);
        for (const StreamChannelInfo& channel : streamInfo->channels) {
            std::print("  {:<16} {:<12} {}\n", channel.name, kindName(channel.kind), unitName(channel));
        }
    }
    // The bare built-in simulator is the first-data exercise. Inspecting hardware, a recording or a
    // configured simulator never starts it. Structured info remains a metadata query.
    if (uri == "synthetic://") {
        auto reader = device->stream().reader(StreamReader::ReadMode::Lossless);
        if (!reader) {
            return parser.fail("device", reader.error().text(), "Reopen the simulator.", kRunError);
        }
        if (const auto error = device->start(); !error.ok()) {
            return parser.fail("device", error.text(), "Restart the simulator.", kRunError);
        }
        const auto channels = reader->channelCount();
        std::vector<double> data(channels * 8);
        const auto samples = StridedMatrixRef<double>::columnMajor(data.data(), channels, 8);
        const auto block = reader->read(samples, 2s);
        if (!block) {
            return parser.fail("device", block.error().text(), "Retry the simulator when the system is less busy.", kRunError);
        }
        if (block->lost || block->firstSample != 0 || block->samples != 8) {
            return parser.fail("device", "The first simulator block was incomplete.", "Retry the simulator.", kRunError);
        }
        const auto details = device->stream().info();
        std::print("First block: {} channels x {} samples at {:g} Hz\n", channels, block->samples, details->sfreq);
        std::print("{} [{}]:", details->channels.front().name, unitName(details->channels.front()));
        for (std::size_t s = 0; s < block->samples; ++s) {
            std::print(" {:.9g}", data[s * channels]);
        }
        std::print("\n");
    }
    device->close();
    return 0;
}

//=============================================================================================================

/** Replay and synthetic producers can wait for a slow disk or socket without dropping samples. */
bool can_wait_for_reader(const DeviceDescription& device)
{
    return device.backend == "synthetic" || device.backend == "fiff" || device.backend == "brainflow_file";
}

int record(const std::string& uri, std::filesystem::path path, double duration, const CommandLineParser& parser)
{
    const std::string format = to_lower(parser.value("format"));
    const bool bids = format == "bids" || format == "bids-brainvision";
    const auto selected = parser.value("source-stream");
    if (bids) {
        if (!selected.empty()) {
            return parser.fail("usage", "BIDS sessions record all input streams.", "Remove --source-stream or choose a single-file format.", kUsageError);
        }
        std::error_code error;
        if (std::filesystem::exists(path, error) || error) {
            return parser.fail("usage", "Choose a new BIDS dataset folder.", {}, kUsageError);
        }
    } else if (!format.empty()) {
        const std::string extension = format == "fiff" ? ".fif" : format == "brainvision" ? ".vhdr"
                                                                                          : "." + format;
        if ((extension != ".fif" && extension != ".vhdr" && extension != ".edf" && extension != ".bdf" && extension != ".xdf" && extension != ".snirf") ||
            (path.has_extension() && to_lower(utf8_from_path(path.extension())) != extension)) {
            return parser.fail("usage", "Unknown format or conflicting file extension.", {}, kUsageError);
        }
        if (!path.has_extension()) {
            path.replace_extension(extension);
        }
    }
    if (!bids && !path.has_extension()) {
        path.replace_extension(".fif");
    }
    auto device = openSource(uri);
    if (!device) {
        return parser.fail("device", device.error().text(), "Run mne_acq list to see available sources.", kRunError);
    }
    std::vector<SampleStream> streams;
    const std::string extension = to_lower(utf8_from_path(path.extension()));
    for (const auto& stream : device->streams()) {
        const auto info = stream.info();
        if (!info || stream.direction() != StreamDirection::Input || (!selected.empty() && info->name != selected)) {
            continue;
        }
        if (!bids && extension == ".snirf" && std::ranges::none_of(info->channels, [](const auto& ch) { return ch.kind == StreamChannelKind::Fnirs; })) {
            continue;
        }
        streams.push_back(stream);
        if (!bids) {
            break;
        }
    }
    if (streams.empty()) {
        if (!selected.empty()) {
            return parser.fail("usage", std::format("No input stream named '{}' matches the recording format.", selected),
                               "Run mne_acq info <uri> to list input streams. SNIRF requires an fNIRS input.", kUsageError);
        }
        return parser.fail("acquisition", "No matching input stream.", {}, kRunError);
    }
    RecordingSession session;
    StreamRecorder single;
    const bool replay = can_wait_for_reader(device->description());
    if (bids) {
        RecordingSessionOptions options;
        options.eeg = format == "bids-brainvision" ? SessionEegFormat::BrainVision : SessionEegFormat::FIFF;
        options.devices.assign(streams.size(), device->description());
        options.gating = replay;
        auto started = RecordingSession::start(streams, BIDSPath(path, parser.value("subject"), parser.value("session"), parser.value("task")), options);
        if (!started) {
            return parser.fail("acquisition", started.error().text(), {}, kRunError);
        }
        session = std::move(*started);
    } else {
        StreamRecorderOptions options;
        options.device = device->description();
        options.gating = replay;
        options.stimChannel = extension == ".fif";
        auto started = StreamRecorder::start(streams.front(), path, options);
        if (!started) {
            return parser.fail("acquisition", started.error().text(), {}, kRunError);
        }
        single = std::move(*started);
    }
    if (const StreamError started = device->start(); !started.ok()) {
        return parser.fail("acquisition", started.text(), {}, kRunError);
    }
    const std::size_t count = bids ? streams.size() : 1;
    const auto recorder = [&](std::size_t i) -> const StreamRecorder& {
        return bids ? session.recorder(i) : single;
    };
    waitUntil(duration, [&] {
        bool ended = true;
        for (std::size_t i = 0; i < count; ++i) {
            if (!recorder(i).isRecording()) {
                return true;
            }
            ended = ended && recorder(i).inputEnded();
        }
        return ended;
    });
    device->close();
    const StreamError stopped = bids ? session.stop() : single.stop();
    JSONArray recordings;
    for (std::size_t i = 0; i < count; ++i) {
        const auto stats = recorder(i).stats();
        const auto files = recorder(i).files();
        if (parser.json_output()) {
            JSONArray paths;
            for (const auto& file : files) {
                paths.append(utf8_from_path(file));
            }
            recordings.append(JSONObject{{"files", paths}, {"samples", static_cast<std::int64_t>(stats.samples)}, {"lost", static_cast<std::int64_t>(stats.lost)}, {"events", static_cast<std::int64_t>(stats.events)}, {"sfreq_hz", streams[i].info()->sfreq}});
            continue;
        }
        std::print("Recorded {} samples ({} lost) and {} events to {} file(s):\n", stats.samples, stats.lost, stats.events, files.size());
        for (const auto& file : files) {
            std::print("  {}\n", utf8_from_path(file));
        }
    }
    if (!stopped.ok()) {
        return parser.fail("acquisition", stopped.text(), {}, kRunError);
    }
    if (replay) {
        for (std::size_t i = 0; i < count; ++i) {
            if (const auto lost = recorder(i).stats().lost; lost != 0) {
                return parser.fail("record", std::format("Recording incomplete. Stream '{}' lost {} samples.", streams[i].info()->name, lost),
                                   "Check the output disk and repeat the recording at a slower replay rate.", kRunError);
            }
        }
    }
    parser.print_result(JSONObject{{"command", "record"}, {"recordings", recordings}});
    return 0;
}

//=============================================================================================================

/** One decoded block: physical units, column-major channels x samples. */
struct Block
{
    std::vector<double> values;
    std::size_t samples = 0;
    std::uint64_t first = 0;
    ClockModel clock;
};

/** Hands every block of @p reader to @p sink until the duration (0: none), the end of the source or Ctrl+C. */
template<typename Sink>
int pump(AcquisitionDevice& device, StreamReader& reader, double duration, const CommandLineParser& parser, const BrainFlowStreamer* board, Sink sink)
{
    if (const StreamError started = device.start(); !started.ok()) {
        return parser.fail("acquisition", started.text(), {}, kRunError);
    }
    const std::size_t channels = reader.channelCount();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(duration);
    Block block;
    const auto source = reader.stream().info();
    const double sourceHz = source->sfreq;
    const auto mapped = board ? std::min(channels, board->eeg_rows().size()) : channels;
    const auto batch = board ? board->batch() : 1;
    const auto advertisedHz = board ? board->sampling_rate() : sourceHz;
    std::uint64_t accepted = 0;
    bool ended = false;
    while (!ended && !g_interrupted.load() && (duration <= 0.0 || std::chrono::steady_clock::now() < deadline)) {
        auto view = reader.acquire(1, 100ms);
        if (!view) {
            if (view.error().code() != StreamErrorCode::Timeout && view.error().code() != StreamErrorCode::EndOfStream) {
                return parser.fail("read", view.error().text(), "Check the stream connection.", kRunError);
            }
            ended = view.error().code() == StreamErrorCode::EndOfStream;
            continue;
        }
        block.samples = view->sampleCount();
        block.first = view->firstSample();
        block.clock = view->clock();
        const auto lost = view->lost();
        block.values.resize(block.samples * channels);
        const StreamError decoded = decode(*view, StridedMatrixRef<double>::columnMajor(block.values.data(), channels, block.samples));
        const StreamError released = reader.release(*view);
        if (!released.ok() || lost != 0) {
            // An overrun invalidates decoded samples even when decode() succeeded.
            const auto reason = !released.ok() ? released.text() : std::format("Lost {} samples before sample {}.", lost, block.first);
            return parser.fail("read", reason, "Reduce the acquisition rate or check the stream destination.", kRunError);
        }
        if (!decoded.ok()) {
            return parser.fail("acquisition", decoded.text(), {}, kRunError);
        }
        if (const auto sent = sink(block); !sent.ok()) {
            return parser.fail("publish", sent.text(), "Check the stream destination.", kRunError);
        }
        accepted += block.samples;
    }
    device.close();
    // STREAMING_BOARD only accepts complete fixed-size datagrams. Padding a short packet
    // would invent observations. Report the exact tail that stayed in the send buffer.
    const auto unsent = accepted % batch;
    const auto published = accepted - unsent;
    if (published == 0 && unsent != 0) {
        return parser.fail("publish", std::format("Only {} samples were available for a packet of {}. No packet was sent.", accepted, batch),
                           "Stream more samples or use a smaller BRAINFLOW_BATCH_SIZE on both endpoints.", kRunError);
    }
    if (parser.json_output()) {
        parser.print_result(JSONObject{{"command", "stream"}, {"source_stream", source->name}, {"protocol", board ? "brainflow" : "lsl"}, {"samples", static_cast<std::int64_t>(published)}, {"unsent_samples", static_cast<std::int64_t>(unsent)}, {"batch_samples", static_cast<std::int64_t>(batch)}, {"source_channels", static_cast<std::int64_t>(channels)}, {"mapped_channels", static_cast<std::int64_t>(mapped)}, {"source_sfreq_hz", sourceHz}, {"advertised_sfreq_hz", advertisedHz}});
    } else {
        std::print("Published {} samples\n", published);
        if (unsent != 0) {
            std::print(stderr, "The last {} samples did not fill a {}-sample BrainFlow packet and were not sent.\n", unsent, batch);
        }
    }
    return 0;
}

//=============================================================================================================

int streamLsl(AcquisitionDevice& device, StreamReader& reader, const std::string& name, double duration, const CommandLineParser& parser)
{
    const auto streamInfo = reader.stream().info();
    const std::size_t channels = streamInfo->channels.size();
    const std::string type = channels > 0 ? kindName(streamInfo->channels.front().kind) : "unknown";
    // Discovery replies are public to the local network. Never use a source URI (which may
    // contain a recording path or connection parameters) as the advertised source identifier.
    LSLStreamInfo info(name.empty() ? streamInfo->name : name, type, static_cast<int>(channels), streamInfo->sfreq, LSLChannelFormat::Float32);
    std::vector<LSLChannelDescription> descriptions;
    descriptions.reserve(channels);
    for (const auto& channel : streamInfo->channels) {
        auto unit = channel.unit == StreamUnit::Unknown ? std::string{} : unitName(channel);
        if (channel.unit == StreamUnit::None && channel.kind != StreamChannelKind::Stim) {
            unit = "1";
        } else if (channel.unit == StreamUnit::Volt && channel.unitExponent == -6) {
            unit = "microvolts";
        } else if (channel.unit == StreamUnit::Volt && channel.unitExponent == -3) {
            unit = "millivolts";
        } else if (channel.unit == StreamUnit::Tesla && channel.unitExponent == -15) {
            unit = "fT";
        }
        descriptions.push_back({channel.name, kindName(channel.kind), std::move(unit), channel.wavelength, channel.location});
    }
    info.set_channels(std::move(descriptions));
    LSLStreamOutlet outlet(info);
    if (!parser.json_output()) {
        std::print("Publishing {} as LSL stream \"{}\" ({} channels, {:g} Hz, float32)\n", device.description().uri,
                   outlet.info().name(), channels, streamInfo->sfreq);
        std::fflush(stdout);
    }
    // The outlet's local_clock() and physicalNs() both refer to the steady clock. An
    // explicit timestamp per frame preserves discontinuities and non-nominal sampling rates.
    ClockModel fallback;
    fallback.sfreq = streamInfo->sfreq;
    fallback.anchorHostNs = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    std::vector<double> timestamps;
    return pump(device, reader, duration, parser, nullptr, [&](const Block& block) {
        const auto& clock = block.clock.anchorHostNs != 0 || block.clock.utcOffsetNs != 0 ? block.clock : fallback;
        const double rate = clock.sfreq * clock.rateCorrection;
        if (!(rate > 0) || !std::isfinite(rate)) {
            return StreamError{StreamErrorCode::InvalidParameter, "LSL timestamps require a positive finite sampling rate."};
        }
        timestamps.resize(block.samples);
        for (std::size_t s = 0; s < block.samples; ++s) {
            timestamps[s] = static_cast<double>(clock.physicalNs(block.first + s)) * 1e-9;
        }
        if (!outlet.push_chunk(block.values, timestamps)) {
            return StreamError{StreamErrorCode::InvalidParameter, "Invalid LSL channel layout or acquisition timestamps."};
        }
        return StreamError{};
    });
}

//=============================================================================================================

int streamBrainFlow(AcquisitionDevice& device, StreamReader& reader, const std::string& target, int board, double duration, const CommandLineParser& parser)
{
    const std::size_t colon = target.find(':');
    const std::string address = target.substr(0, colon);
    // 0 for a missing or invalid number, which both checks reject.
    const int port = colon == std::string::npos ? 0 : to_int(std::string_view(target).substr(colon + 1)).value_or(0);
    const int first = to_int(address.substr(0, address.find('.'))).value_or(0);
    if (first < 224 || first > 239 || port <= 0 || port > 65535) {
        return parser.fail("usage", "Use a multicast address and port, e.g. 225.1.1.1:6677.", {}, kUsageError);
    }
    // STREAMING_BOARD reads packets of BRAINFLOW_BATCH_SIZE samples (default 3), so both sides must agree.
    const char* batchText = std::getenv("BRAINFLOW_BATCH_SIZE");
    const int batchEnv = batchText != nullptr ? to_int(batchText).value_or(0) : 0;
    const std::size_t batch = batchEnv > 1 && batchEnv < 100 ? static_cast<std::size_t>(batchEnv) : 3;
    auto streamer = BrainFlowStreamer::open(std::to_string(board), address, static_cast<std::uint16_t>(port), batch);
    if (!streamer) {
        return parser.fail("acquisition", streamer.error().text(), {}, kRunError);
    }

    const auto streamInfo = reader.stream().info();
    const std::size_t channels = streamInfo->channels.size();
    const std::size_t mapped = std::min(channels, streamer->eeg_rows().size());
    if (mapped == 0) {
        return parser.fail("usage", "No source channels fit the selected BrainFlow layout.", "Choose a master board with EEG rows.", kUsageError);
    }
    if (!parser.json_output()) {
        if (mapped < channels) {
            std::print(stderr, "The selected board has only {} EEG rows. {} trailing source channels will be omitted.\n", mapped, channels - mapped);
        }
        if (streamInfo->sfreq != streamer->sampling_rate()) {
            std::print(stderr, "The source runs at {:g} Hz. BrainFlow reports {:g} Hz for this board. Use the timestamp row for timing. No resampling is applied.\n", streamInfo->sfreq, streamer->sampling_rate());
        }
        std::print("Publishing {} in BrainFlow's format to {} as board {} ({}): channels 1-{} of {} on its EEG rows, volts "
                   "as microvolts, {} samples per packet\n",
                   device.description().uri, target, board, streamer->board_name(), mapped, channels, batch);
        std::fflush(stdout);
    }

    std::vector<double> scale(mapped, 1.0);
    for (std::size_t c = 0; c < mapped; ++c) {
        if (streamInfo->channels[c].unit == StreamUnit::Volt) {
            // Decoded values retain their declared SI prefix. BrainFlow EEG rows use microvolts.
            scale[c] = std::pow(10.0, 6.0 + streamInfo->channels[c].unitExponent);
            if (!(scale[c] > 0) || !std::isfinite(scale[c])) {
                return parser.fail("acquisition", "Cannot convert the source channel units to microvolts.", {}, kRunError);
            }
        }
    }
    std::vector<double> eeg(mapped);
    // Use the physical clock snapshot for this view. A block is published only after its last
    // sample arrives, so using the publication time for its first sample shifts every timestamp.
    ClockModel fallback;
    fallback.sfreq = streamInfo->sfreq;
    fallback.anchorHostNs = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    fallback.utcOffsetNs = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count() - fallback.anchorHostNs;
    return pump(device, reader, duration, parser, &*streamer, [&](const Block& block) {
        const auto& clock = block.clock.anchorHostNs != 0 || block.clock.utcOffsetNs != 0 ? block.clock : fallback;
        const double rate = clock.sfreq * clock.rateCorrection;
        if (!(rate > 0) || !std::isfinite(rate)) {
            return StreamError{StreamErrorCode::InvalidParameter, "BrainFlow timestamps require a positive finite sampling rate."};
        }
        const auto utcOffset = clock.utcOffsetNs != 0 ? clock.utcOffsetNs : fallback.utcOffsetNs;
        for (std::size_t s = 0; s < block.samples; ++s) {
            for (std::size_t c = 0; c < mapped; ++c) {
                eeg[c] = block.values[s * channels + c] * scale[c];
            }
            const auto physical = clock.physicalNs(block.first + s);
            const double timestamp = static_cast<double>((static_cast<long double>(physical) + utcOffset) * 1e-9L);
            if (auto sent = streamer->push(eeg, 0.0, timestamp); !sent.ok()) {
                return sent;
            }
        }
        return StreamError{};
    });
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser(
        "List, inspect, record and re-publish acquisition sources.\n\n"
        "  mne_acq list [--timeout s] [--fiff-dir folder]\n"
        "  mne_acq info <uri>\n"
        "  mne_acq record <uri> <output> [--source-stream input] [--format type] [--duration s]\n"
        "  mne_acq stream <uri> [--source-stream input] --lsl [--name n] [--duration s]\n"
        "  mne_acq stream <uri> [--source-stream input] --brainflow-multicast 225.1.1.1:6677 [--master-board id] [--duration s]\n"
        "  mne_acq view <uri> [--window s] [--duration s] [--screenshot file.png]\n\n"
        "URIs: synthetic://?eeg=32&sfreq=1000, fiff:///data/raw.fif?loop=1, lsl://NAME, ... (see mne_acq list).");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_positional_argument("command", "list, info, record, stream or view.");
    parser.add_positional_argument("[uri]", "Source URI.");
    parser.add_positional_argument("[file]", "Output file of record.");
    parser.add_option({{"format"}, "Record fiff, brainvision, edf, bdf, xdf or snirf (default: extension or FIFF); bids or bids-brainvision records all inputs to a dataset.", "type", ""});
    parser.add_option({{"subject"}, "BIDS subject label.", "label", "01"});
    parser.add_option({{"session"}, "BIDS session label.", "label", "01"});
    parser.add_option({{"task"}, "BIDS task label.", "label", "recording"});
    parser.add_option({{"fiff-dir"}, "Include replayable raw .fif files directly in this folder (list only). No folder is searched by default.", "folder", ""});
    parser.add_option({{"timeout"}, "Seconds to search for sources (list, default 1).", "s", "1"});
    parser.add_option({{"duration"}, "Seconds to run (record, stream); 0 until the source ends or Ctrl+C.", "s", "0"});
    parser.add_option({{"source-stream"}, "Input stream name from mne_acq info (stream or single-file record). Defaults to the first suitable input.", "input", ""});
    parser.add_option({{"lsl"}, "Publish as a Lab Streaming Layer outlet (stream).", "", ""});
    parser.add_option({{"name"}, "Name of the published stream (stream; default: the stream's name).", "n", ""});
    parser.add_option({{"brainflow-multicast"}, "Publish in BrainFlow's multicast format for its STREAMING_BOARD (stream).", "address:port", ""});
    parser.add_option({{"master-board"},
                       "BrainFlow board whose row layout is sent; consumers pass it as master_board "
                       "(default -1, the synthetic board).",
                       "id",
                       "-1"});
    parser.add_option({{"window"}, "Visible time window of view in seconds (default 10).", "s", "10"});
    parser.add_option({{"screenshot"}, "PNG of the view window when it closes (view).", "file", ""});
    // It acquires from devices and records: acquisition goes through MNE Scan, observe-only for agents (D23)
    const JSONObject text{{"type", "string"}};
    const JSONObject count{{"type", "integer"}, {"minimum", 0}};
    const JSONObject number{{"type", "number"}};
    const auto rows = [](const JSONObject& fields) {
        return JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "object"}, {"properties", fields}, {"required", JSONArray::from_string_list(fields.keys())}}}};
    };
    const auto channels = rows({{"name", text}, {"kind", text}, {"unit", text}});
    const auto streams = rows({{"name", text}, {"direction", text}, {"sfreq_hz", number}, {"clock_domain", text}, {"format", text}, {"channels", channels}});
    const auto recordings = rows({{"files", JSONObject{{"type", "array"}, {"items", text}}}, {"samples", count}, {"lost", count}, {"events", count}, {"sfreq_hz", number}});
    const auto sources = rows({{"uri", text}, {"label", text}, {"detail", text}, {"available", JSONObject{{"type", "boolean"}}}});
    const auto schemes = rows({{"scheme", text}, {"description", text}});
    const auto branch = [&](const char* command, JSONObject fields) {
        fields.insert("command", JSONObject{{"type", "string"}, {"const", command}});
        return JSONObject{{"type", "object"}, {"properties", fields}, {"required", JSONArray::from_string_list(fields.keys())}};
    };
    parser.add_json_option(JSONObject{{"type", "object"}, {"oneOf", JSONArray{branch("list", {{"schemes", schemes}, {"sources", sources}}), branch("info", {{"backend", text}, {"backend_version", text}, {"device", text}, {"streams", streams}}), branch("record", {{"recordings", recordings}}), branch("stream", {{"source_stream", text}, {"protocol", text}, {"samples", count}, {"unsent_samples", count}, {"batch_samples", count}, {"source_channels", count}, {"mapped_channels", count}, {"source_sfreq_hz", number}, {"advertised_sfreq_hz", number}}), branch("view", {{"window_s", number}})}}});
    parser.set_effects({"acquire", "record", "write_file"});
    parser.process(argc, argv, "mne_acq", MNE_CPP_VERSION);

    const std::vector<std::string>& args = parser.positional_arguments();
    const std::string command = args.empty() ? std::string() : args[0];
    const std::optional<double> timeout = to_double(parser.value("timeout"));
    const std::optional<double> duration = to_double(parser.value("duration"));
    if (!timeout || !std::isfinite(*timeout) || *timeout * 1000.0 >= static_cast<double>(std::numeric_limits<long long>::max()) || *timeout < 0.0 || !duration || !std::isfinite(*duration) || *duration < 0.0) {
        return parser.fail("usage", "Specify finite, non-negative timeout and duration in seconds.", {}, kUsageError);
    }
    std::signal(SIGINT, onInterrupt);
    std::signal(SIGTERM, onInterrupt);

    if (parser.is_set("source-stream") && (parser.value("source-stream").empty() || (command != "stream" && command != "record"))) {
        return parser.fail("usage", "Specify an input name with --source-stream for stream or single-file record.", "Run mne_acq info <uri> to list streams.", kUsageError);
    }
    if (parser.is_set("fiff-dir") && command != "list") {
        return parser.fail("usage", "--fiff-dir is only available with mne_acq list.", {}, kUsageError);
    }
    if (command == "list" && args.size() == 1) {
        return list(*timeout, parser);
    }
    if (command == "info" && args.size() == 2) {
        return info(args[1], parser);
    }
    if (command == "record" && args.size() == 3) {
        return record(args[1], path_from_utf8(args[2]), *duration, parser);
    }
    if (command == "stream" && args.size() == 2) {
        if (parser.is_set("lsl") == parser.is_set("brainflow-multicast")) {
            return parser.fail("usage", "Choose one output with --lsl or --brainflow-multicast.", {}, kUsageError);
        }
        const std::optional<int> board = to_int(parser.value("master-board"));
        if (!board) {
            return parser.fail("usage", "Specify a numeric BrainFlow board id.", {}, kUsageError);
        }
        auto device = openSource(args[1]);
        if (!device) {
            return parser.fail("device", device.error().text(), "Run mne_acq list to see available sources.", kRunError);
        }
        const auto selected = parser.value("source-stream");
        const auto inputs = device->streams();
        const auto input = std::ranges::find_if(inputs, [&](const SampleStream& stream) {
            return stream.direction() == StreamDirection::Input && (selected.empty() || (stream.info() && stream.info()->name == selected));
        });
        if (input == inputs.end()) {
            return parser.fail("usage", selected.empty() ? std::string("The device has no input stream.") : std::format("No input stream named '{}'.", selected),
                               "Run mne_acq info <uri> to list input streams.", kUsageError);
        }
        StreamReaderOptions options;
        options.gating = can_wait_for_reader(device->description());
        auto reader = input->reader(StreamReader::ReadMode::Lossless, options);
        if (!reader) {
            return parser.fail("acquisition", reader.error().text(), {}, kRunError);
        }
        return parser.is_set("lsl") ? streamLsl(*device, *reader, parser.value("name"), *duration, parser)
                                    : streamBrainFlow(*device, *reader, parser.value("brainflow-multicast"), *board, *duration, parser);
    }
    if (command == "view" && args.size() == 2) {
        const std::optional<double> window = to_double(parser.value("window"));
        if (!window || !std::isfinite(*window) || *window <= 0.0) {
            return parser.fail("usage", "Specify a positive finite view window in seconds.", {}, kUsageError);
        }
#if defined(MNE_ACQ_VIEW)
        auto device = openSource(args[1]);
        if (!device) {
            return parser.fail("device", device.error().text(), "Run mne_acq list to see available sources.", kRunError);
        }
        std::fflush(stderr);
        const int result = runAcqView(argc, argv, *device, *window, *duration, parser.value("screenshot"));
        if (result != 0) {
            return parser.fail("view", "The acquisition window failed.", "Check the display and source.", result);
        }
        parser.print_result(JSONObject{{"command", "view"}, {"window_s", *window}});
        return 0;
#else
        return parser.fail("view", "This mne_acq was built without a display library, so it cannot open a window.",
                           "Use a build with the SDL or Qt backend, or record the source with mne_acq record.", kRunError);
#endif
    }
    if (parser.json_output()) {
        return parser.fail("usage", "Choose list, info, record, stream or view. Run mne_acq --help for the arguments.");
    }
    std::print(stderr, "{}\n", parser.help_text("mne_acq"));
    return kUsageError;
}
