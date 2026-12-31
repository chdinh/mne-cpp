//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Convert a BrainFlow file streamer recording to FIFF without a live device.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/acq/acq.h>
#include <mne/acq/fiff/stream_recorder.h>
#include <mne/base/base.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <print>
#include <string>
#include <system_error>
#include <thread>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Convert tab-separated BrainFlow file streamer samples to FIFF. Keeps the original rows, "
                             "timestamps and markers. Nonzero int32 markers also appear as triggers on STI 101.\n\n"
                             "  mne_brainflow2fiff --board ganglion --fileIn session.csv --fileOut session_raw.fif");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"fileIn"}, "BrainFlow file with one sample per line.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"fileOut"}, "New .fif recording.", "file", {}, CommandLineValueInfo::output_file(true)});
    CommandLineValueInfo boardInfo;
    boardInfo.type = CommandLineType::String;
    boardInfo.required = true;
    parser.add_option({{"board"}, "Recording board name or numeric ID. Use synthetic, cyton, cytondaisy or ganglion offline.", "board", {}, boardInfo});
    const JSONObject count{{"type", "integer"}, {"minimum", 0}};
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties", JSONObject{{"files", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}, {"minItems", 1}}}, {"samples", count}, {"events", count}, {"sfreq_hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}, {"exclusiveMinimum", 0}}}}},
                                      {"required", JSONArray{"files", "samples", "events", "sfreq_hz"}}});
    parser.set_effects({"write_file"});
    parser.process(argc, argv, "mne_brainflow2fiff", MNE_CPP_VERSION);
    const auto input = parser.value("fileIn");
    const auto path = path_from_utf8(parser.value("fileOut"));
    const auto board = parser.value("board");
    if (input.empty() || board.empty() || path.empty() || !parser.positional_arguments().empty()) {
        return parser.fail("usage", "Specify --board, --fileIn and --fileOut.");
    }
    if (to_lower(utf8_from_path(path.extension())) != ".fif") {
        return parser.fail("usage", "Choose a .fif output file, e.g. session_raw.fif.");
    }
    std::error_code error;
    if (std::filesystem::exists(path, error) || error || std::filesystem::is_symlink(path, error)) {
        return parser.fail("output", "Choose a new, writable FIFF path.", {}, 2);
    }
    // Encode the target and board separately. Special characters in either must never become URI parameters.
    const DeviceURI uri{"brainflow_file", input, {{"board", board}, {"realtime", "0"}}};
    if (const auto registered = register_brainflow_file_scheme(); !registered.ok()) {
        return parser.fail("input", registered.text(), {}, 2);
    }
    auto device = AcquisitionDevice::open(uri.toString());
    if (!device) {
        return parser.fail("input", device.error().text(), "Check the board ID and the columns in the recording.", 2);
    }
    const auto stream = device->stream();
    const auto clock = stream.clock();
    const auto utc = static_cast<long double>(clock.anchorHostNs) + clock.utcOffsetNs;
    if (clock.source != ClockSource::Device || utc < -0x1p31L * 1e9L || utc >= 0x1p31L * 1e9L) {
        return parser.fail("timestamp", "The first sample needs a UTC timestamp representable in FIFF.", "Check the timestamp row and board ID.", 2);
    }

    // Attach before starting replay. A gated reader applies backpressure even if conversion runs
    // thousands of times faster than acquisition. Keep local input paths out of the exported metadata.
    StreamRecorderOptions options;
    options.gating = true;
    options.stimChannel = true;
    options.device.backend = "brainflow_file";
    options.device.device = board;
    auto recorder = StreamRecorder::start(stream, path, options);
    if (!recorder) {
        return parser.fail("output", recorder.error().text(), "Check the destination folder and available space.", 2);
    }
    if (const auto started = device->start(); !started.ok()) {
        return parser.fail("acquisition", started.text(), {}, 2);
    }
    while (recorder->isRecording() && !recorder->inputEnded() && device->state() != DeviceState::Failed) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const auto sourceError = device->lastError();
    device->close();
    const auto stopped = recorder->stop();
    if (!sourceError.ok() || !stopped.ok()) {
        return parser.fail("conversion", !sourceError.ok() ? sourceError.text() : stopped.text(), "The output may be incomplete.", 2);
    }
    const auto stats = recorder->stats();
    if (stats.lost != 0 || stats.samples == 0 || stats.samples != stream.stats().committed) {
        return parser.fail("conversion", "The FIFF recording is incomplete.", "Check disk space and retry with a new output file.", 2);
    }
    JSONArray files;
    for (const auto& file : recorder->files()) {
        files.append(utf8_from_path(file));
    }
    if (parser.json_output()) {
        parser.print_result(JSONObject{{"files", files}, {"samples", static_cast<std::int64_t>(stats.samples)}, {"events", static_cast<std::int64_t>(stats.events)}, {"sfreq_hz", clock.sfreq}});
    } else {
        std::print("Converted {} samples at {:g} Hz with {} events to {}\n", stats.samples, clock.sfreq, stats.events, utf8_from_path(path));
    }
    return 0;
}
