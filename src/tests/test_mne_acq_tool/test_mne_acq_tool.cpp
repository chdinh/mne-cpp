//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mne_acq_tool.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Command-line tests of every mne_acq subcommand, with the output checked against the source itself.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/child_process.h"
#include "../common/mne_test.h"
#include <mne/acq/acq.h>
#include <mne/base/string_utils.h>
#include <mne/network/udp_socket.h>
#include <mne/core/raw.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/acq/lsl/lsl_stream_discovery.h>
#include <mne/acq/lsl/lsl_stream_inlet.h>
#include <mne/acq/lsl/lsl_stream_outlet.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/byte_stream.h>
#include <mne/base/raster_image.h>
#include <mne/base/process.h>
#include <mne/base/json.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <memory>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <format>
#include <filesystem>
#include <utility>
#include <regex>
#include <sstream>
#include <string_view>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

namespace
{

struct ToolResult
{
    int exitCode = -1;
    std::string out;
    std::string err;
};

/** Process output as text, with Windows line ends (\r\n) as \n. */
std::string outputText(std::string text)
{
    for (std::size_t pos = text.find("\r\n"); pos != std::string::npos; pos = text.find("\r\n", pos)) {
        text.erase(pos, 1);
    }
    return text;
}

std::string toolPath()
{
    return mne::utf8_from_path(mne::executable_dir()) + std::string("/../bin/mne_acq");
}

ToolResult runTool(const mne::StringList& arguments, int timeoutMs = 60000, const std::vector<std::pair<std::string, std::string>>& environment = {})
{
    mne::ProcessOptions options;
    options.environment = environment;
    options.timeout = std::chrono::milliseconds(timeoutMs);
    const mne::ProcessResult process = mne::run_process(mne::path_from_utf8(toolPath()), arguments, options);
    ToolResult result;
    if (process.timed_out) {
        result.err = std::string("timed out");
        return result;
    }
    result.exitCode = process.started && !process.crashed ? process.exit_code : -1;
    result.out = outputText(process.std_out);
    result.err = outputText(process.std_err);
    return result;
}

/** A source read to its end: channel names and physical values, column-major channels x samples. */
struct Source
{
    StringList names;
    std::vector<double> values;
};

Source readSource(const std::string& uri)
{
    Source source;
    auto device = AcquisitionDevice::open(uri);
    if (!device) {
        return source;
    }
    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless, {.gating = true});
    if (!reader || !device->start().ok()) {
        return source;
    }
    for (const StreamChannelInfo& channel : reader->stream().info()->channels) {
        source.names.push_back(channel.name);
    }
    for (;;) {
        auto lease = reader->lease(1, 1s);
        if (!lease) {
            break;
        }
        const SampleBlock& view = **lease;
        std::vector<double> block(view.channelCount() * view.sampleCount());
        if (!decode(view, StridedMatrixRef<double>::columnMajor(block.data(), view.channelCount(), view.sampleCount())).ok()) {
            return {};
        }
        source.values.insert(source.values.end(), block.begin(), block.end());
    }
    device->close();
    return source;
}

/** Whether this host delivers a multicast datagram it sends on the interface BrainFlow joins groups on. */
bool multicastLoopsBack(const std::string& group, std::uint16_t port)
{
    // STREAMING_BOARD joins on the interface of the default route, as mne_acq sends on it; so does mne::UDPSocket.
    auto receiver = mne::UDPSocket::bind(group, port);
    auto sender = mne::UDPSocket::bind("0.0.0.0", 0);
    if (!receiver || !sender) {
        return false;
    }
    const std::array<std::byte, 5> probe{std::byte{'p'}, std::byte{'r'}, std::byte{'o'}, std::byte{'b'}, std::byte{'e'}};
    if (sender->send_to(probe, group, port)) {
        return false;
    }
    std::array<std::byte, 16> buffer{};
    return receiver->receive(buffer, std::chrono::milliseconds(1000)).has_value();
}

/** Environment of the view window: offscreen, so that it needs no display. */
std::vector<std::pair<std::string, std::string>> viewEnvironment()
{
    // The window is an SDL3 window where mne_viz_sdl is built, otherwise a Qt window; neither needs a display
    return {{"QT_QPA_PLATFORM", "offscreen"}, {"SDL_VIDEODRIVER", "dummy"}};
}

ToolResult runView(const mne::StringList& arguments)
{
    mne::StringList viewArguments{std::string("view")};
    viewArguments.insert(viewArguments.end(), arguments.begin(), arguments.end());
    return runTool(viewArguments, 60000, viewEnvironment());
}

/** The part of @p text after the first @p separator and before the second, as QString::section(separator, 1). */
std::string sectionAfter(const std::string& text, std::string_view separator)
{
    const std::size_t start = text.find(separator);
    if (start == std::string::npos) {
        return {};
    }
    const std::size_t from = start + separator.size();
    const std::size_t end = text.find(separator, from);
    return text.substr(from, end == std::string::npos ? std::string::npos : end - from);
}

/** Milliseconds since the epoch, as epochMilliseconds(), for names of their own per run. */
std::int64_t epochMilliseconds()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

/** Writes an empty file at @p path. */
bool touch(const std::filesystem::path& path)
{
    return mne::write_file_bytes(path, {}).has_value();
}

/** Why the @p eeg EEG channels of the recording at @p path are not the first @p samples samples of @p uri, if so. */
std::string compareRecording(const std::string& path, const std::string& uri, int samples, int eeg)
{
    const Source source = readSource(uri);
    const StringList& names = source.names;
    const std::vector<double>& expected = source.values;
    if (expected.size() < names.size() * static_cast<std::size_t>(samples)) {
        return std::format("the source has fewer than {} samples", samples);
    }
    auto read = read_raw_fif(path);
    if (!read) {
        return std::format("cannot open {}", path);
    }
    Raw raw = std::move(*read);
    if (raw.last_samp - raw.first_samp + 1 != samples) {
        return std::format("the file has {} samples, not {}", raw.last_samp - raw.first_samp + 1, samples);
    }
    mne::Matrix<double> data;
    std::vector<double> times;
    if (!raw.read_raw_segment(data, times)) {
        return std::format("cannot read {}", path);
    }
    int compared = 0;
    for (std::size_t c = 0; c < names.size(); ++c) {
        if (names[c].rfind("EEG", 0) != 0) {
            continue;
        }
        const auto row = static_cast<Eigen::Index>(mne::index_of(raw.info.ch_names, names[c]));
        if (row < 0) {
            return std::format("{} is not in the file", names[c].c_str());
        }
        for (std::size_t s = 0; s < static_cast<std::size_t>(samples); ++s) {
            const double want = expected[s * names.size() + c];
            const double got = data[row, static_cast<Eigen::Index>(s)];
            if (std::abs(got - want) > 1e-6 * std::max(1e-12, std::abs(want))) {
                return std::format("{} sample {}: {} != {}", names[c].c_str(), s, got, want);
            }
        }
        ++compared;
    }
    return compared == eeg ? std::string() : std::format("{} EEG channels compared, not {}", compared, eeg);
}

std::filesystem::path python()
{
    const auto configured = mne::test::environment_variable("MNE_CPP_TEST_PYTHON");
    if (!configured.empty())
        return mne::path_from_utf8(configured);
    const std::filesystem::path exe = mne::test::find_executable("python3");
    return exe.empty() ? mne::test::find_executable("python") : exe;
}

} // namespace

//=============================================================================================================
/**
 * Runs the built mne_acq next to the test binaries.
 */
class TestMneAcqTool
{
public:
    void initTestCase();
    void usageErrors();
    void listShowsSchemesAndSources();
    void infoShowsStreamsAndChannels();
    void infoFailsOnBadUri();
    void infoReadsTheFirstBlock();
    void reportsJson();
    void findsRecordingsInAFolder();
    void explainsRefusals();
    void recordWritesTheSource();
    void recordFormats();
    void recordStopsOnTerminate();
    void recordFailsOnUnwritablePath();
    void streamPublishesLsl();
    void streamEndsWithTheSource();
    void convertBrainFlowFile();
    void recordOpticalAmplitude();
    void selectsSourceStream();
    void streamPublishesBrainFlow_data();
    void streamPublishesBrainFlow();
    void viewShowsLiveTraces();
    void viewReportsUnwritableScreenshot();
};

//=============================================================================================================

void TestMneAcqTool::initTestCase()
{
    if (!std::filesystem::exists(mne::path_from_utf8(toolPath())) && !std::filesystem::exists(mne::path_from_utf8(toolPath() + std::string(".exe")))) {
        MNE_SKIP("mne_acq was not built");
    }
}

//=============================================================================================================

void TestMneAcqTool::usageErrors()
{
    MNE_COMPARE(runTool({}).exitCode, 1);
    MNE_COMPARE(runTool({std::string("frobnicate")}).exitCode, 1);
    MNE_COMPARE(runTool({std::string("info")}).exitCode, 1);
    MNE_COMPARE(runTool({std::string("record"), std::string("synthetic://")}).exitCode, 1);
    MNE_COMPARE(runTool({std::string("list"), std::string("--timeout"), std::string("-1")}).exitCode, 1);
    MNE_COMPARE(runTool({std::string("record"), std::string("synthetic://"), std::string("x.fif"),
                         std::string("--duration"), std::string("soon")})
                    .exitCode,
                1);
    const ToolResult noOutput = runTool({std::string("stream"), std::string("synthetic://")});
    MNE_COMPARE(noOutput.exitCode, 1);
    MNE_VERIFY(noOutput.err.contains(std::string("--lsl")));
    const std::string synthetic = std::string("synthetic://?duration=1&realtime=0");
    const std::string bf = std::string("--brainflow-multicast");
    MNE_COMPARE(runTool({std::string("stream"), synthetic, std::string("--lsl"), bf, std::string("225.1.1.1:6677")}).exitCode, 1);
    MNE_COMPARE(runTool({std::string("stream"), synthetic, bf, std::string("10.0.0.1:6677")}).exitCode, 1);
    MNE_COMPARE(runTool({std::string("stream"), synthetic, bf, std::string("225.1.1.1")}).exitCode, 1);
    MNE_COMPARE(runTool({std::string("stream"), synthetic, bf, std::string("225.1.1.1:6677"), std::string("--master-board"), std::string("x")}).exitCode, 1);
    MNE_COMPARE(runTool({std::string("stream"), synthetic, bf, std::string("225.1.1.1:6677"), std::string("--master-board"), std::string("99999")}).exitCode, 2);
    const ToolResult badSource = runTool({std::string("stream"), std::string("nope://x"), std::string("--lsl")});
    MNE_COMPARE(badSource.exitCode, 2);
    MNE_VERIFY(badSource.err.contains(std::string("nope://")));

    const ToolResult help = runTool({std::string("--help")});
    MNE_COMPARE(help.exitCode, 0);
    for (const char* command : {"list", "info", "record", "stream"}) {
        MNE_VERIFY2(help.out.contains(std::format("mne_acq {}", command)), command);
    }
}

//=============================================================================================================

void TestMneAcqTool::listShowsSchemesAndSources()
{
    const ToolResult list = runTool({std::string("list"), std::string("--timeout"), std::string("0.2")});
    MNE_COMPARE(list.exitCode, 0);
    for (const char* scheme : {"synthetic://", "fiff://", "lsl://", "brainflow://", "eego://", "natus://", "babymeg://", "rtserver://"}) {
        MNE_VERIFY2(list.out.contains(scheme), list.out);
    }
    // The synthetic source is always reachable.
    MNE_VERIFY2(sectionAfter(list.out, "Sources").contains(std::string("synthetic://")), list.out);
}

//=============================================================================================================

void TestMneAcqTool::infoShowsStreamsAndChannels()
{
    const ToolResult info = runTool({std::string("info"), std::string("synthetic://?eeg=3&sfreq=500")});
    MNE_COMPARE(info.exitCode, 0);
    MNE_VERIFY2(info.out.contains(std::string("backend   synthetic")), info.out);
    MNE_VERIFY2(info.out.contains(std::string("float32, 500 Hz")), info.out);
    for (const char* channel : {"EEG 001", "EEG 002", "EEG 003", "STI 014"}) {
        MNE_VERIFY2(info.out.contains(channel), info.out);
    }
    MNE_VERIFY(std::regex_search(info.out, std::regex("EEG 001\\s+EEG\\s+V")));
    MNE_VERIFY(std::regex_search(info.out, std::regex("STI 014\\s+stim")));
}

//=============================================================================================================

void TestMneAcqTool::infoFailsOnBadUri()
{
    const ToolResult unknown = runTool({std::string("info"), std::string("nope://x")});
    MNE_COMPARE(unknown.exitCode, 2);
    MNE_VERIFY(unknown.err.contains(std::string("nope://")));
    MNE_COMPARE(runTool({std::string("info"), std::string("fiff:///does/not/exist_raw.fif")}).exitCode, 2);
}


//=============================================================================================================

void TestMneAcqTool::infoReadsTheFirstBlock()
{
    // The bare simulator is the first exercise of the documentation: the values shown are those of the source, in volts
    const ToolResult info = runTool({"info", "synthetic://"});
    MNE_VERIFY2(info.exitCode == 0, info.err);
    const Source source = readSource("synthetic://?duration=1&realtime=0");
    MNE_VERIFY2(info.out.contains(std::format("First block: {} channels x 8 samples at ", source.names.size())), info.out);
    const std::string label = source.names.front() + " [V]:";
    const auto at = info.out.find(label);
    MNE_VERIFY2(at != std::string::npos, info.out);
    std::istringstream values(info.out.substr(at + label.size()));
    for (std::size_t s = 0; s < 8; ++s) {
        const double want = source.values[s * source.names.size()];
        double got = 0.0;
        MNE_VERIFY(values >> got);
        MNE_VERIFY2(std::abs(got - want) <= 1e-8 * std::abs(want), std::format("sample {}: {} != {}", s, got, want));
    }
    // A configured simulator is only described
    MNE_VERIFY(!runTool({"info", "synthetic://?eeg=3"}).out.contains("First block"));
}

//=============================================================================================================

void TestMneAcqTool::reportsJson()
{
    const mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const auto reply = [](mne::StringList arguments, int exitCode = 0) {
        arguments.emplace_back("--json");
        const ToolResult result = runTool(arguments);
        if (result.exitCode != exitCode) {
            return mne::JSONObject{{"command", std::format("exit code {}: {}", result.exitCode, result.err)}};
        }
        // Results go to standard output, errors to standard error
        return mne::JSONDocument::from_json(exitCode == 0 ? result.out : result.err).object();
    };

    const auto list = reply({"list", "--timeout", "0.2"});
    MNE_COMPARE(list["command"].to_std_string(), std::string("list"));
    const auto names = [](const mne::JSONArray& rows, std::string_view key) {
        mne::StringList values;
        for (const auto& row : rows) {
            values.push_back(row.to_object()[key].to_std_string());
        }
        return values;
    };
    MNE_VERIFY(mne::index_of(names(list["schemes"].to_array(), "scheme"), "fiff") >= 0);
    MNE_VERIFY(mne::index_of(names(list["sources"].to_array(), "uri"), "synthetic://") >= 0);

    const auto info = reply({"info", "synthetic://?eeg=3&sfreq=500"});
    MNE_COMPARE(info["command"].to_std_string(), std::string("info"));
    MNE_COMPARE(info["backend"].to_std_string(), std::string("synthetic"));
    const auto stream = info["streams"][0].to_object();
    MNE_COMPARE(stream["direction"].to_std_string(), std::string("input"));
    MNE_COMPARE(stream["format"].to_std_string(), std::string("float32"));
    MNE_COMPARE(stream["sfreq_hz"].to_double(), 500.0);
    const auto channel = stream["channels"][0].to_object();
    MNE_COMPARE(channel["name"].to_std_string(), std::string("EEG 001"));
    MNE_COMPARE(channel["kind"].to_std_string(), std::string("EEG"));
    MNE_COMPARE(channel["unit"].to_std_string(), std::string("V"));

    const auto path = dir.file_path("json_raw.fif");
    const auto record = reply({"record", "synthetic://?eeg=2&sfreq=500&duration=1&realtime=0", mne::utf8_from_path(path)});
    MNE_COMPARE(record["command"].to_std_string(), std::string("record"));
    const auto recording = record["recordings"][0].to_object();
    MNE_COMPARE(recording["samples"].to_integer(-1), 500);
    MNE_COMPARE(recording["lost"].to_integer(-1), 0);
    MNE_COMPARE(recording["sfreq_hz"].to_double(), 500.0);
    MNE_VERIFY(std::filesystem::equivalent(mne::path_from_utf8(recording["files"][0].to_std_string()), path));

    const auto code = [&](mne::StringList arguments, int exitCode) {
        return reply(std::move(arguments), exitCode)["code"].to_std_string();
    };
    MNE_COMPARE(code({"frobnicate"}, 1), std::string("usage"));
    MNE_COMPARE(code({"info", "nope://x"}, 2), std::string("device"));
}

//=============================================================================================================

void TestMneAcqTool::findsRecordingsInAFolder()
{
    const mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::string path = mne::utf8_from_path(dir.file_path("found_raw.fif"));
    const std::string uri = "synthetic://?eeg=2&sfreq=500&duration=1&realtime=0&seed=3";
    MNE_COMPARE(runTool({"record", uri, path}).exitCode, 0);

    // The recording is offered as a source, and that very source can be replayed
    const ToolResult list = runTool({"list", "--timeout", "0.5", "--fiff-dir", mne::utf8_from_path(dir.path()), "--json"});
    MNE_VERIFY2(list.exitCode == 0, list.err);
    std::string replay;
    for (const auto& row : mne::JSONDocument::from_json(list.out).object()["sources"].to_array()) {
        const std::string source = row.to_object()["uri"].to_std_string();
        if (source.contains("found_raw.fif")) {
            replay = source;
        }
    }
    MNE_VERIFY2(!replay.empty(), list.out);
    const std::string copy = mne::utf8_from_path(dir.file_path("copy_raw.fif"));
    const ToolResult again = runTool({"record", replay, copy});
    MNE_VERIFY2(again.exitCode == 0, again.err);
    const std::string mismatch = compareRecording(copy, uri, 500, 2);
    MNE_VERIFY2(mismatch.empty(), mismatch);

    MNE_COMPARE(runTool({"list", "--fiff-dir", mne::utf8_from_path(dir.file_path("none"))}).exitCode, 2);
    MNE_COMPARE(runTool({"list", "--fiff-dir", ""}).exitCode, 1);
    MNE_COMPARE(runTool({"info", "synthetic://", "--fiff-dir", mne::utf8_from_path(dir.path())}).exitCode, 1);
}

//=============================================================================================================

void TestMneAcqTool::explainsRefusals()
{
    const mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::string eeg = "synthetic://?eeg=2&sfreq=100&duration=1&realtime=0";
    const auto refuses = [&](const mne::StringList& arguments, int exitCode, std::string_view reason) {
        const ToolResult result = runTool(arguments, 60000, viewEnvironment());
        MNE_COMPARE(result.exitCode, exitCode);
        MNE_VERIFY2(result.err.contains(reason), result.err);
    };
    const std::string file = mne::utf8_from_path(dir.file_path("refused"));
    refuses({"record", eeg, file, "--format", "wav"}, 1, "Unknown format");
    refuses({"record", eeg, file, "--format", "snirf"}, 2, "No matching input stream");
    refuses({"record", "nope://x", file}, 2, "nope://");
    // An existing dataset is never added to
    refuses({"record", eeg, mne::utf8_from_path(dir.path()), "--format", "bids"}, 1, "new BIDS dataset folder");
    MNE_VERIFY(std::filesystem::is_empty(dir.path()));

    // Two samples do not fill BrainFlow's packet of three. None is invented and nothing counts as published.
    refuses({"stream", "synthetic://?eeg=2&sfreq=100&duration=0.02&realtime=0", "--brainflow-multicast", "225.1.1.1:6677"}, 2, "Only 2 samples");

    for (const char* window : {"0", "-1", "inf", "wide"}) {
        refuses({"view", eeg, "--window", window}, 1, "view window");
    }
}

//=============================================================================================================

void TestMneAcqTool::recordWritesTheSource()
{
    mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::string path = mne::utf8_from_path(dir.file_path("cli_raw.fif"));
    const std::string uri = "synthetic://?eeg=4&sfreq=1000&duration=2&realtime=0&seed=11";
    const ToolResult record = runTool({std::string("record"), uri, path});
    MNE_VERIFY2(record.exitCode == 0, (record.out + record.err));
    MNE_VERIFY2(record.out.contains(std::string("Recorded 2000 samples (0 lost)")), record.out);

    const std::string mismatch = compareRecording(path, uri, 2000, 4);
    MNE_VERIFY2(mismatch.empty(), mismatch);
}

//=============================================================================================================

void TestMneAcqTool::selectsSourceStream()
{
    TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::string uri = "synthetic://?profile=gnautilus-fnirs&eeg=8&sfreq=500&duration=4&realtime=0&seed=7";
    const auto optical = runTool({"stream", uri, "--source-stream", "fnirs", "--lsl", "--name", "optical", "--json"});
    MNE_VERIFY2(optical.exitCode == 0, optical.err);
    const auto stream = mne::JSONDocument::from_json(optical.out).object();
    MNE_COMPARE(stream.value("source_stream").to_std_string(), std::string("fnirs"));
    MNE_COMPARE(stream.value("source_channels").to_integer(-1), 16);
    MNE_COMPARE(stream.value("source_sfreq_hz").to_double(), 10.0);
    MNE_COMPARE(stream.value("samples").to_integer(-1), 40);
    const auto path = utf8_from_path(dir.file_path("optical.snirf"));
    const auto invalid = runTool({"record", uri, path, "--source-stream", "synthetic"});
    MNE_COMPARE(invalid.exitCode, 1);
    MNE_VERIFY(!std::filesystem::exists(dir.file_path("optical.snirf")));
    const auto recording = runTool({"record", uri, path, "--source-stream", "fnirs"});
    MNE_VERIFY2(recording.exitCode == 0, recording.err);
    MNE_VERIFY(recording.out.contains("Recorded 40 samples (0 lost)"));
    MNE_COMPARE(runTool({"record", uri, utf8_from_path(dir.file_path("bids")), "--format", "bids", "--source-stream", "fnirs"}).exitCode, 1);
    MNE_VERIFY(!std::filesystem::exists(dir.file_path("bids")));
    MNE_COMPARE(runTool({"stream", uri, "--source-stream", "misspelled", "--lsl"}).exitCode, 1);
    MNE_COMPARE(runTool({"stream", "synthetic://?trigger_out=1&duration=1", "--source-stream", "trigger_out", "--lsl"}).exitCode, 1);
    MNE_COMPARE(runTool({"info", uri, "--source-stream", "fnirs"}).exitCode, 1);
}

//=============================================================================================================

void TestMneAcqTool::recordFormats()
{
    TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::string uri = "synthetic://?eeg=4&fnirs=2&sfreq=1000&duration=2&realtime=0&seed=11";
    const std::string base = utf8_from_path(dir.file_path("signals"));
    MNE_COMPARE(runTool({"record", uri, base + ".edf", "--format", "fiff"}).exitCode, 1);
    const auto single = runTool({"record", uri, base, "--format", "brainvision"});
    MNE_VERIFY2(single.exitCode == 0, single.err);
    MNE_VERIFY(std::filesystem::exists(dir.file_path("signals.vhdr")));
    const auto dataset = runTool({"record", uri, base, "--format", "bids", "--subject", "42", "--task", "rest"});
    MNE_VERIFY2(dataset.exitCode == 0, dataset.err);
    MNE_VERIFY(dataset.out.contains("Recorded 2000 samples (0 lost)"));
    MNE_VERIFY(dataset.out.contains("Recorded 20 samples (0 lost)"));
    MNE_VERIFY(std::filesystem::exists(dir.file_path("signals/sub-42/ses-01/nirs/sub-42_ses-01_task-rest_nirs.snirf")));

    // More than six ring lengths at the EEG rate, delivered without pacing. Both
    // writers must finish before the corresponding samples may be overwritten.
    const std::string fast = "synthetic://?eeg=2&sfreq=20000&duration=20&block=8192&realtime=0&alpha=0&noise=0&fnirs=2";
    const auto replay = runTool({"record", fast, utf8_from_path(dir.file_path("fast")), "--format", "bids", "--json"});
    MNE_VERIFY2(replay.exitCode == 0, replay.err);
    const auto recordings = mne::JSONDocument::from_json(replay.out).object().value("recordings").to_array();
    MNE_COMPARE(recordings.size(), std::size_t(2));
    for (std::size_t i = 0; i < recordings.size(); ++i) {
        const auto report = recordings[i].to_object();
        MNE_COMPARE(report.value("samples").to_integer(-1), i == 0 ? 400000 : 200);
        MNE_COMPARE(report.value("lost").to_integer(-1), 0);
        MNE_COMPARE(report.value("events").to_integer(-1), 19);
    }
    const auto bidsFile = recordings[0].to_object().value("files").to_array()[0].to_std_string();
    const auto bidsMismatch = compareRecording(bidsFile, fast, 400000, 2);
    MNE_VERIFY2(bidsMismatch.empty(), bidsMismatch);
    const auto nativeFile = utf8_from_path(dir.file_path("fast_raw.fif"));
    const auto native = runTool({"record", fast, nativeFile});
    MNE_VERIFY2(native.exitCode == 0, native.err);
    MNE_VERIFY(native.out.contains("Recorded 400000 samples (0 lost)"));
    const auto nativeMismatch = compareRecording(nativeFile, fast, 400000, 2);
    MNE_VERIFY2(nativeMismatch.empty(), nativeMismatch);
}

//=============================================================================================================

void TestMneAcqTool::recordStopsOnTerminate()
{
#if defined(_WIN32)
    MNE_SKIP("no SIGTERM for a console program on Windows");
#else
    // Without --duration, record runs until the (endless, paced) source is stopped with SIGTERM or Ctrl+C
    mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::string path = mne::utf8_from_path(dir.file_path("term_raw.fif"));
    const std::string uri = "synthetic://?eeg=2&sfreq=1000&seed=4";
    // The shell prints its process id and becomes mne_acq (exec), so that the test can send it SIGTERM
    mne::test::ChildProcess tool("/bin/sh", {"-c", "echo $$; exec \"$0\" \"$@\"", toolPath(), "record", uri, path});
    MNE_VERIFY(tool.wait_for_started() && tool.wait_for_output("\n", 20s));
    const std::string pidLine = tool.std_out();
    const std::int64_t pid = std::stoll(pidLine.substr(0, pidLine.find('\n')));
    const auto deadline = std::chrono::steady_clock::now() + 20s;
    while (!std::filesystem::exists(mne::path_from_utf8(path)) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(20ms);
    }
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(path)));
    std::this_thread::sleep_for(500ms);
    static_cast<void>(mne::terminate_process(pid));
    MNE_VERIFY(tool.wait_for_finished(20000ms));
    const mne::ProcessResult finished = tool.result();
    const std::string out = outputText(finished.std_out);
    MNE_VERIFY2(finished.started && !finished.crashed && finished.exit_code == 0, (out + finished.std_err));
    std::smatch recorded;
    MNE_VERIFY2(std::regex_search(out, recorded, std::regex("Recorded (\\d+) samples \\(0 lost\\)")), out);
    const int samples = std::stoi(recorded[1].str());
    // Paced at 1000 Hz for at least the 0.5 s after the file appeared
    MNE_VERIFY2(samples >= 400, out);
    const std::string mismatch = compareRecording(path, uri + "&realtime=0&duration=" + std::to_string(samples / 1000 + 1), samples, 2);
    MNE_VERIFY2(mismatch.empty(), mismatch);
#endif
}


//=============================================================================================================

void TestMneAcqTool::recordFailsOnUnwritablePath()
{
    // The recorder creates missing directories, so the parent is a regular file instead.
    mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::filesystem::path blocker = dir.file_path("not_a_dir");
    MNE_VERIFY(touch(blocker));
    const ToolResult record = runTool({std::string("record"), std::string("synthetic://?duration=1&realtime=0"),
                                       mne::utf8_from_path(blocker) + std::string("/cli_raw.fif")});
    MNE_COMPARE(record.exitCode, 2);
    MNE_VERIFY(!record.err.empty());
}

//=============================================================================================================

void TestMneAcqTool::streamPublishesLsl()
{
    const std::string uri = "synthetic://?eeg=4&sfreq=1000&seed=5";
    const std::string name = std::format("mne_acq_cli_{}", epochMilliseconds());
    mne::test::ChildProcess tool(mne::path_from_utf8(toolPath()), {std::string("stream"), uri, std::string("--lsl"), std::string("--name"), name, std::string("--duration"), std::string("6")});
    MNE_VERIFY(tool.wait_for_started());

    const auto found = mne::resolve_stream("name", name, 10.0, 1);
    MNE_VERIFY2(!found.empty(), tool.std_err());
    MNE_COMPARE(found.front().channel_count(), 5);
    MNE_COMPARE(found.front().nominal_srate(), 1000.0);

    MNE_VERIFY(found.front().source_id().empty());
    mne::LSLStreamInlet inlet(found.front());
    const auto full = inlet.info();
    MNE_VERIFY(full);
    MNE_COMPARE(full->channels().size(), std::size_t(5));
    MNE_COMPARE(full->channels()[0].type, std::string("EEG"));
    MNE_COMPARE(full->channels()[0].unit, std::string("V"));
    MNE_COMPARE(full->channels()[4].type, std::string("stim"));
    MNE_VERIFY(full->channels()[4].unit.empty());
    MNE_VERIFY(inlet.open_stream().ok());
    std::vector<std::vector<float>> received;
    std::vector<double> times;
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (received.size() < 500 && std::chrono::steady_clock::now() < deadline) {
        std::vector<double> stamps;
        auto chunk = inlet.pull_chunk_float(stamps);
        received.insert(received.end(), chunk.begin(), chunk.end());
        times.insert(times.end(), stamps.begin(), stamps.end());
        std::this_thread::sleep_for(10ms);
    }
    inlet.close_stream();
    MNE_VERIFY2(received.size() >= 500, std::format("{}", received.size()));
    MNE_VERIFY(tool.wait_for_finished(20000ms));
    MNE_COMPARE(tool.result().exit_code, 0);
    MNE_VERIFY(tool.std_out().contains(std::string("Published")));

    // The inlet joins mid-stream: find its first sample in the seeded source, then compare all received samples.
    const Source source = readSource(uri + "&realtime=0&duration=10");
    for (std::size_t c = 0; c < source.names.size(); ++c) {
        MNE_COMPARE(full->channels()[c].label, source.names[c]);
    }
    MNE_COMPARE(times.size(), received.size());
    for (std::size_t i = 0; i < times.size(); ++i) {
        // The entire stream follows the synthetic acquisition clock, including across block boundaries.
        MNE_VERIFY(std::abs((times[i] - times.front()) - static_cast<double>(i) / 1000.0) < 1e-8);
    }
    std::vector<float> expected(source.values.begin(), source.values.end());
    const std::size_t channels = source.names.size();
    MNE_COMPARE(channels, std::size_t(5));
    const std::size_t total = expected.size() / channels;
    std::size_t offset = total;
    for (std::size_t s = 0; s + received.size() <= total; ++s) {
        if (std::equal(received.front().begin(), received.front().end(), expected.begin() + static_cast<std::ptrdiff_t>(s * channels))) {
            offset = s;
            break;
        }
    }
    MNE_VERIFY2(offset < total, "first received sample is not in the source");
    for (std::size_t s = 0; s < received.size(); ++s) {
        MNE_VERIFY(std::equal(received[s].begin(), received[s].end(),
                              expected.begin() + static_cast<std::ptrdiff_t>((offset + s) * channels)));
    }
}

//=============================================================================================================

void TestMneAcqTool::streamEndsWithTheSource()
{
    // Without --duration, stream publishes until the source ends: 1 s at 500 Hz, unpaced
    const std::string name = std::format("mne_acq_cli_end_{}", epochMilliseconds());
    const ToolResult stream = runTool({std::string("stream"), std::string("synthetic://?eeg=4&sfreq=500&duration=1&realtime=0"),
                                       std::string("--lsl"), std::string("--name"), name});
    MNE_VERIFY2(stream.exitCode == 0, (stream.out + stream.err));
    MNE_VERIFY2(stream.out.contains(std::format("LSL stream \"{}\" (5 channels, 500 Hz, float32)", name)), stream.out);
    MNE_VERIFY2(stream.out.contains(std::string("Published 500 samples")), stream.out);
    // This unpaced source exceeds the ring many times. LSL must see the whole recording.
    const auto unpaced = runTool({"stream", "synthetic://?eeg=4&sfreq=500&duration=180&realtime=0", "--lsl", "--name", name, "--json"});
    MNE_VERIFY2(unpaced.exitCode == 0, unpaced.err);
    const auto report = mne::JSONDocument::from_json(unpaced.out).object();
    MNE_COMPARE(report.value("samples").to_integer(-1), 90000);
    MNE_COMPARE(report.value("unsent_samples").to_integer(-1), 0);
    MNE_COMPARE(report.value("advertised_sfreq_hz").to_double(), 500.0);

    // Fewer than one complete packet never sends on the network and cannot report success.
    const auto tiny = runTool({"stream", "synthetic://?eeg=2&sfreq=250&duration=0.008&realtime=0", "--brainflow-multicast", "225.1.1.1:6677", "--json"},
                              60000, {{"BRAINFLOW_BATCH_SIZE", "3"}});
    MNE_COMPARE(tiny.exitCode, 2);
    MNE_COMPARE(mne::JSONDocument::from_json(tiny.err).object().value("code").to_std_string(), std::string("publish"));
}

//=============================================================================================================

static void check_python_oracle(const std::string& script, const std::string& tool)
{
    const auto exe = python();
    const bool required = mne::test::environment_variable("MNE_REQUIRE_PYTHON") == "true";
    if (exe.empty() && !required) {
        MNE_SKIP("Python unavailable");
    }
    MNE_VERIFY(!exe.empty());
    mne::ProcessOptions options;
    options.timeout = 60s;
    const std::array<std::string, 2> args{script, tool};
    const auto run = mne::run_process(exe, args, options);
    if (run.exit_code == 77 && !required) {
        MNE_SKIP(run.std_out);
    }
    MNE_VERIFY2(run.started && !run.crashed && !run.timed_out && run.exit_code == 0, (run.std_out + run.std_err));
}

//=============================================================================================================

void TestMneAcqTool::recordOpticalAmplitude()
{
    check_python_oracle(MNE_ACQ_OPTICAL_ORACLE, toolPath());
}

//=============================================================================================================

void TestMneAcqTool::convertBrainFlowFile()
{
#if defined(MNE_ACQ_BRAINFLOW_CONVERTER)
    check_python_oracle(MNE_ACQ_BRAINFLOW_ORACLE, MNE_ACQ_BRAINFLOW_CONVERTER);
#else
    MNE_SKIP("mne_brainflow2fiff was not built");
#endif
}

//=============================================================================================================

void TestMneAcqTool::streamPublishesBrainFlow_data()
{
    mne::test::add_column<std::string>("scheme");
    for (const auto* name : {"synthetic", "fiff", "lsl"}) {
        mne::test::new_row(name) << std::string(name);
    }
}

void TestMneAcqTool::streamPublishesBrainFlow()
{
    MNE_FETCH(std::string, scheme);
    const bool replay = scheme == "fiff";
    const std::filesystem::path exe = python();
    if (exe.empty()) {
        MNE_SKIP("no python");
    }
    mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::string received = mne::utf8_from_path(dir.file_path("brainflow.bin"));
    // Only multicast synthetic values. Derive the oracle independently from the seed, never from
    // the replay path under test. Recording the same source also exercises trigger preservation.
    const std::string live = "synthetic://?eeg=4&sfreq=250&seed=9";
    const std::string reference = live + "&realtime=0&duration=8";
    constexpr std::size_t replayBlock = 75;
    std::string uri = live;
    if (replay) {
        const auto path = mne::utf8_from_path(dir.file_path("simulated_raw.fif"));
        const auto recorded = runTool({"record", reference, path});
        MNE_VERIFY2(recorded.exitCode == 0, recorded.err);
        const auto mismatch = compareRecording(path, reference, 2000, 4);
        MNE_VERIFY2(mismatch.empty(), mismatch);
        uri = std::format("fiff://{}?block={}", path, replayBlock);
    }
    // A port of its own per run, so parallel runs on one host do not mix.
    const std::uint16_t portNumber = static_cast<std::uint16_t>(20000 + mne::current_process_id() % 20000);
    const std::string port = std::to_string(portNumber);
    if (!multicastLoopsBack("225.1.1.1", portNumber)) {
        MNE_SKIP("This host does not loop multicast back (BrainFlow's STREAMING_BOARD receives multicast only)");
    }
    mne::test::ChildProcess consumer(exe, {std::string(MNE_ACQ_BRAINFLOW_RECEIVE), std::string("225.1.1.1"), port, std::string("-1"), std::string("4"), received});
    MNE_VERIFY(consumer.wait_for_started());
    if (!consumer.wait_for_output("READY", 30s)) {
        MNE_VERIFY2(!consumer.running(), "Timed out waiting for BrainFlow to join the multicast group.");
        const auto result = consumer.result();
        if (result.exit_code == 2) {
            MNE_SKIP(std::string(mne::trimmed(result.std_out)));
        }
        MNE_FAIL(result.std_out + result.std_err);
    }

    std::unique_ptr<LSLStreamOutlet> outlet;
    std::jthread producer;
    if (scheme == "lsl") {
        const auto name = std::format("mixed-units-{}", mne::current_process_id());
        LSLStreamInfo info(name, "EEG", 3, 250, LSLChannelFormat::Float32, name);
        info.set_channels({{"Fz", "EEG", "microvolts"}, {"Cz", "EEG", "millivolts"}, {"Pz", "EEG", "volts"}});
        outlet = std::make_unique<LSLStreamOutlet>(info);
        uri = "lsl://" + name + "?timeout=5";
        producer = std::jthread([&](std::stop_token token) {
            const std::vector<std::vector<float>> chunk(5, {17.5F, -0.5F, 1.0F / 1024});
            while (!token.stop_requested()) {
                if (outlet->have_consumers()) {
                    outlet->push_chunk(chunk);
                }
                std::this_thread::sleep_for(20ms);
            }
        });
    }

    const auto started = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    const ToolResult tool = runTool({std::string("stream"), uri,
                                     std::string("--brainflow-multicast"), std::string("225.1.1.1:") + port,
                                     std::string("--duration"), std::string("4")});
    if (producer.joinable()) {
        producer.request_stop();
        producer.join();
    }
    MNE_VERIFY(consumer.wait_for_finished(60000ms));
    const mne::ProcessResult consumerRun = consumer.result();
    const std::string& consumerOut = consumerRun.std_out;
    MNE_VERIFY2(tool.exitCode == 0, (tool.out + tool.err));
    MNE_VERIFY2(tool.out.contains(std::string("as board -1 (Synthetic)")), tool.out);
    MNE_VERIFY2(consumerRun.exit_code == 0, (consumerOut + consumerRun.std_err));

    const auto read = mne::read_file_bytes(mne::path_from_utf8(received));
    MNE_VERIFY(read.has_value());
    const std::vector<std::byte>& bytes = *read;
    MNE_VERIFY(bytes.size() >= 16);
    std::int64_t shape[2] = {0, 0};
    std::memcpy(shape, bytes.data(), sizeof(shape));
    const auto rows = static_cast<std::size_t>(shape[0]);
    const auto count = static_cast<std::size_t>(shape[1]);
    MNE_COMPARE(rows, std::size_t(32));
    MNE_VERIFY2(count >= 250, std::format("{}", count));
    MNE_COMPARE(static_cast<std::size_t>(bytes.size()), 16 + (rows * count + 1) * sizeof(double));
    std::vector<double> data(rows * count);
    std::memcpy(data.data(), bytes.data() + 16, data.size() * sizeof(double));
    const auto at = [&](std::size_t row, std::size_t sample) {
        return data[row * count + sample];
    };

    if (scheme == "lsl") {
        // BrainFlow EEG rows are always in microvolts, independently of the LSL channel units.
        for (std::size_t i = 0; i < count; ++i) {
            MNE_COMPARE(at(1, i), 17.5);
            MNE_COMPARE(at(2, i), -500.0);
            MNE_COMPARE(at(3, i), 976.5625);
        }
        return;
    }

    // STREAMING_BOARD joins mid-stream: locate its first sample by the EEG rows (microvolts), then compare all.
    const Source source = readSource(reference);
    const std::size_t channels = source.names.size();
    MNE_COMPARE(channels, std::size_t(5));
    const std::size_t total = source.values.size() / channels;
    const auto expectedRow = [&](std::size_t sample, std::size_t c) {
        const double value = source.values[sample * channels + c];
        return c < 4 ? value * 1e6 : value; // EEG in volts, the stim channel without unit
    };
    std::size_t offset = total;
    for (std::size_t s = 0; s + count <= total && offset == total; ++s) {
        bool same = true;
        for (std::size_t c = 0; c < channels && same; ++c) {
            same = at(c + 1, 0) == expectedRow(s, c);
        }
        offset = same ? s : total;
    }
    MNE_VERIFY2(offset < total, "the first received sample is not in the source");
    MNE_VERIFY(at(30, 0) >= started);
    if (replay) {
        // A replay block cannot arrive until all of its samples have been acquired. Stamping
        // sample zero when publishing the block shifts its timestamps by the full 300 ms.
        double firstPacket = 0;
        std::memcpy(&firstPacket, bytes.data() + 16 + data.size() * sizeof(double), sizeof(double));
        const double lastInBlock = at(30, 0) + static_cast<double>(replayBlock - 1 - offset % replayBlock) / 250.0;
        MNE_VERIFY2(firstPacket >= lastInBlock, std::format("block ends {} s after reception", lastInBlock - firstPacket));
    }
    int markers = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t sample = offset + i;
        for (std::size_t c = 0; c < channels; ++c) {
            if (at(c + 1, i) != expectedRow(sample, c)) {
                MNE_FAIL(std::format("sample {} channel {}: {} != {}", sample, c, at(c + 1, i), expectedRow(sample, c)));
            }
        }
        MNE_COMPARE(at(0, i), static_cast<double>(sample % 256));
        // STREAMING_BOARD fills the marker row from its own insert_marker(); triggers travel in the stim row.
        markers += at(5, i) != 0.0 ? 1 : 0;
        if (i > 0) {
            MNE_VERIFY(std::abs(at(30, i) - at(30, i - 1) - 1.0 / 250.0) < 1e-6);
        }
    }
    MNE_VERIFY2(markers > 0, "no trigger reached the stim row");
    if (replay) {
        // One 3-sample packet and two unsent frames. Both omitted channels and the receiver's
        // different nominal rate must be discoverable without parsing human-facing messages.
        const auto shortRun = runTool({"stream", "synthetic://?eeg=17&sfreq=500&duration=0.01&realtime=0", "--brainflow-multicast",
                                       "225.1.1.1:" + port, "--json"},
                                      60000, {{"BRAINFLOW_BATCH_SIZE", "3"}});
        MNE_VERIFY2(shortRun.exitCode == 0, shortRun.err);
        const auto report = mne::JSONDocument::from_json(shortRun.out).object();
        MNE_COMPARE(report.value("samples").to_integer(-1), 3);
        MNE_COMPARE(report.value("unsent_samples").to_integer(-1), 2);
        MNE_COMPARE(report.value("batch_samples").to_integer(-1), 3);
        MNE_COMPARE(report.value("source_channels").to_integer(-1), 18);
        MNE_COMPARE(report.value("mapped_channels").to_integer(-1), 16);
        MNE_COMPARE(report.value("source_sfreq_hz").to_double(), 500.0);
        MNE_COMPARE(report.value("advertised_sfreq_hz").to_double(), 250.0);
    }
}

//=============================================================================================================

void TestMneAcqTool::viewShowsLiveTraces()
{
    MNE_COMPARE(runTool({std::string("view"), std::string("synthetic://"), std::string("--window"), std::string("0")}).exitCode, 1);
    mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::string shot = mne::utf8_from_path(dir.file_path("view.png"));
    // The window is an SDL3 window where mne_viz_sdl is built, otherwise a Qt window; neither needs a display
    mne::ProcessOptions options;
    options.environment = viewEnvironment();
    options.timeout = std::chrono::milliseconds(60000);
    const mne::ProcessResult tool = mne::run_process(mne::path_from_utf8(toolPath()), std::vector<std::string>{std::string("view"), std::string("synthetic://?eeg=4&sfreq=500&seed=2"), std::string("--window"), std::string("2"), std::string("--duration"), std::string("2"), std::string("--screenshot"), shot}, options);
    MNE_VERIFY(tool.started && !tool.timed_out);
    const std::string out = outputText(tool.std_out);
    const std::string err = outputText(tool.std_err);
    if (tool.exit_code == 2 && err.contains(std::string("display library"))) {
        MNE_SKIP("mne_acq was built without a display library");
    }
    MNE_VERIFY2(tool.exit_code == 0, (out + err));
    std::smatch shown;
    MNE_VERIFY2(std::regex_search(out, shown, std::regex("Showed (\\d+) samples")), out);
    // Paced at 500 Hz for 2 s.
    MNE_VERIFY2(std::stoi(shown[1].str()) >= 500, out);
    const auto image = mne::RasterImage::load_png(mne::path_from_utf8(shot));
    MNE_VERIFY(image.has_value());
    MNE_COMPARE(std::pair(image->width(), image->height()), std::pair(1200, 700));

    const mne::ProcessResult bad = mne::run_process(mne::path_from_utf8(toolPath()), std::vector<std::string>{std::string("view"), std::string("nope://x")}, options);
    MNE_VERIFY(bad.started && !bad.timed_out);
    MNE_VERIFY(bad.exit_code == 2 || bad.std_err.contains(std::string("display library")));
}


//=============================================================================================================

void TestMneAcqTool::viewReportsUnwritableScreenshot()
{
    mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::filesystem::path blocker = dir.file_path("not_a_dir");
    MNE_VERIFY(touch(blocker));
    const ToolResult view = runView({std::string("synthetic://?eeg=2&sfreq=500&duration=0.5&realtime=0"), std::string("--screenshot"),
                                     mne::utf8_from_path(blocker) + std::string("/view.png")});
    if (view.exitCode == 2 && view.err.contains(std::string("display library"))) {
        MNE_SKIP("mne_acq was built without a display library");
    }
    MNE_COMPARE(view.exitCode, 2);
    MNE_VERIFY2(view.err.contains(std::string("cannot write")), view.err);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestMneAcqTool, MNE_TEST(usageErrors), MNE_TEST(listShowsSchemesAndSources), MNE_TEST(infoShowsStreamsAndChannels), MNE_TEST(infoFailsOnBadUri), MNE_TEST(infoReadsTheFirstBlock), MNE_TEST(reportsJson), MNE_TEST(findsRecordingsInAFolder), MNE_TEST(explainsRefusals), MNE_TEST(recordWritesTheSource), MNE_TEST(recordFormats), MNE_TEST(recordStopsOnTerminate), MNE_TEST(recordFailsOnUnwritablePath), MNE_TEST(streamPublishesLsl), MNE_TEST(streamEndsWithTheSource), MNE_TEST(convertBrainFlowFile), MNE_TEST(recordOpticalAmplitude), MNE_TEST(selectsSourceStream), MNE_TEST_DATA(streamPublishesBrainFlow), MNE_TEST(viewShowsLiveTraces), MNE_TEST(viewReportsUnwritableScreenshot))
