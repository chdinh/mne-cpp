//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_acq_recording_session.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests for RecordingSession: synthetic EEG at 1 kHz and fNIRS at 10 Hz recorded as one BIDS session.
 *
 * synthetic:// plays EEG and fNIRS on one PhaseLocked clock domain (2000 ticks per second; 2 ticks per EEG sample,
 * 200 per fNIRS sample, both from tick 0), so an EEG event at sample s lies at fNIRS sample ceil(s / 100) in closed
 * form, and synthetic:// puts every trial event on the fNIRS stream at exactly that sample as well. The session
 * records the EEG to FIFF (D69's default) or BrainVision and the fNIRS to SNIRF, maps the EEG's events onto the
 * fNIRS samples, and writes the BIDS sidecars; the files must hold the streams' samples (FIFF and SNIRF exactly,
 * BrainVision within float32), the events must land on the closed-form samples of both modalities, and
 * check_session.py checks with mne-bids and the BIDS validator that MNE-Python reads the session the same way.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/child_process.h"
#include "../common/mne_test.h"
#include <mne/acq/acquisition_device.h>
#include <mne/acq/sample_convert.h>
#include <mne/acq/sample_stream.h>
#include <mne/acq/stream_reader.h>
#include <mne/acq/stream_timebase.h>
#include <mne/acq/fiff/recording_session.h>
#include <mne/base/byte_stream.h>
#include <mne/base/json.h>
#include <mne/base/log.h>
#include <mne/base/process.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/core/raw.h>
#include <mne/io/bids/bids_event.h>
#include <mne/io/bids/bids_path.h>
#include <mne/io/bids/bids_tsv_file.h>
#include <mne/io/brainvision/brainvision_reader.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/io/snirf/snirf_reader.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <limits>
#include <span>
#include <string>
#include <thread>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

namespace
{

/** What a stream carried: physical values in SI units (samples x channels) and its events. */
struct Carried
{
    std::vector<double> physical;
    std::vector<StreamEvent> events;
    std::size_t channels = 0;
};

Carried drain(StreamReader& reader, const StreamInfo& info)
{
    Carried out;
    out.channels = info.channelCount();
    for (;;) {
        auto lease = reader.lease(1, 10s);
        if (!lease) {
            break;
        }
        const SampleBlock& view = **lease;
        std::vector<double> block(view.channelCount() * view.sampleCount());
        if (!decode(view, StridedMatrixRef<double>::columnMajor(block.data(), view.channelCount(), view.sampleCount())).ok()) {
            break;
        }
        for (std::size_t i = 0; i < block.size(); ++i) {
            block[i] *= std::pow(10.0, info.channels[i % out.channels].unitExponent);
        }
        out.physical.insert(out.physical.end(), block.begin(), block.end());
        for (std::size_t e = 0; e < view.events().size(); ++e) {
            out.events.push_back(view.events()[e]);
        }
    }
    return out;
}

/** The rows of a BIDS TSV file. */
std::vector<BIDSTSVRow> rows(const std::filesystem::path& path)
{
    std::vector<std::string> headers;
    return BIDSTSVFile::read_tsv(path, headers);
}

/** MNE_CPP_TEST_PYTHON (an environment with MNE-Python, mne-bids and h5py), else python3 or python. */
std::filesystem::path python()
{
    if (const char* chosen = std::getenv("MNE_CPP_TEST_PYTHON"); chosen != nullptr && *chosen != '\0') { // NOLINT(concurrency-mt-unsafe): read-only
        return std::filesystem::path(chosen);
    }
    const std::filesystem::path exe = mne::test::find_executable("python3");
    return exe.empty() ? mne::test::find_executable("python") : exe;
}

/** Runs check_session.py on @p spec; returns "OK", "SKIP ..." or the failure. */
std::string check_with_mne(const TemporaryDirectory& dir, const JSONObject& spec)
{
    const std::filesystem::path exe = python();
    if (exe.empty()) {
        return "SKIP no python";
    }
    const std::filesystem::path specPath = dir.file_path("spec.json");
    if (!write_text_file(specPath, JSONDocument(spec).to_json()).has_value()) {
        return "FAIL cannot write spec";
    }
    ProcessOptions options;
    options.timeout = std::chrono::milliseconds(300000);
    const ProcessResult process = run_process(exe, std::vector<std::string>{SESSION_CHECK_SCRIPT, utf8_from_path(specPath)}, options);
    if (!process.started || process.timed_out) {
        return "FAIL check_session.py did not finish";
    }
    const std::string output(trimmed(process.std_out));
    const std::string text(trimmed(output + '\n' + process.std_err));
    if (process.exit_code == 2) {
        return "SKIP " + text;
    }
    return process.exit_code == 0 && output.ends_with("OK") ? std::string("OK") : text;
}

} // namespace

//=============================================================================================================
/**
 * Tests RecordingSession.
 */
class TestRecordingSession
{
public:
    void initTestCase();
    void recordsEegAndFnirs_data();
    void recordsEegAndFnirs();
    void preservesSourceLabels();
    void sharesReplayBackpressure();
    void refusesSessions();

private:
    TemporaryDirectory m_dir{"test_acq_recording_session"};
};

//=============================================================================================================

void TestRecordingSession::initTestCase()
{
    MNE_VERIFY(m_dir.is_valid());
}

//=============================================================================================================

void TestRecordingSession::recordsEegAndFnirs_data()
{
    mne::test::add_column<int>("eeg");
    mne::test::new_row("EEG to FIFF") << static_cast<int>(SessionEegFormat::FIFF);
    mne::test::new_row("EEG to BrainVision") << static_cast<int>(SessionEegFormat::BrainVision);
}

void TestRecordingSession::recordsEegAndFnirs()
{
    MNE_FETCH(int, eeg);
    const auto format = static_cast<SessionEegFormat>(eeg);
    const bool fiff = format == SessionEegFormat::FIFF;
    // 12 s of an oddball with a trial every ~1.5 s, ten times faster than real time.
    auto device = AcquisitionDevice::open("synthetic://?eeg=4&fnirs=3&realtime=1&speed=10&duration=12&seed=5&interval=1.5");
    MNE_VERIFY(device);
    MNE_COMPARE(device->streams().size(), std::size_t(2));
    const auto eegInfo = device->stream(0).info();
    const auto nirsInfo = device->stream(1).info();
    std::vector<StreamReader> references;
    for (const SampleStream& stream : device->streams()) {
        auto reader = stream.reader(StreamReader::ReadMode::Lossless);
        MNE_VERIFY(reader);
        references.push_back(std::move(*reader));
    }
    const std::filesystem::path root = m_dir.file_path(fiff ? "bids_fiff" : "bids_brainvision");
    const BIDSPath bids(root, "01", "1", "oddball");
    RecordingSessionOptions options;
    options.eeg = format;
    options.datasetName = "Recording session test";
    options.devices = {device->description(), device->description()};
    options.impedanceOhms = {{{0, 9999.0}, {2, 10001.0}, {3, 10000.0}}, {}};
    options.badChannels = {{{2, "flat signal"}}, {}};
    auto session = RecordingSession::start(device->streams(), bids, options);
    MNE_VERIFY2(static_cast<bool>(session), session ? std::string() : session.error().text());
    MNE_VERIFY(session->isRecording());
    Carried carried[2];
    std::thread eegThread([&] { carried[0] = drain(references[0], *eegInfo); });
    std::thread nirsThread([&] { carried[1] = drain(references[1], *nirsInfo); });
    MNE_VERIFY(device->start().ok());
    eegThread.join();
    nirsThread.join();
    MNE_VERIFY(session->stop().ok());
    MNE_VERIFY(!session->isRecording());

    const std::vector<SessionModality> modalities = session->modalities();
    MNE_COMPARE(modalities.size(), std::size_t(2));
    MNE_COMPARE(modalities[0].datatype, std::string(fiff ? "meg" : "eeg"));
    MNE_COMPARE(modalities[1].datatype, std::string("nirs"));
    MNE_COMPARE(modalities[0].stats.samples, std::uint64_t(12000));
    MNE_COMPARE(modalities[1].stats.samples, std::uint64_t(120));
    MNE_COMPARE(modalities[0].stats.lost + modalities[1].stats.lost, std::uint64_t(0));
    const std::filesystem::path session1 = root / "sub-01" / "ses-1";
    const std::filesystem::path eegFile = session1 / (fiff ? "meg/sub-01_ses-1_task-oddball_meg.fif" : "eeg/sub-01_ses-1_task-oddball_eeg.vhdr");
    const std::filesystem::path nirsFile = session1 / "nirs" / "sub-01_ses-1_task-oddball_nirs.snirf";
    MNE_COMPARE(modalities[0].file, eegFile);
    MNE_COMPARE(modalities[1].file, nirsFile);
    const auto contacts = rows(session1 / (fiff ? "meg" : "eeg") / "sub-01_ses-1_task-oddball_channels.tsv");
    MNE_VERIFY(contacts.size() >= 4);
    MNE_COMPARE(std::string(BIDSTSVFile::value(contacts[2], "status")), std::string("bad"));
    MNE_COMPARE(std::string(BIDSTSVFile::value(contacts[2], "status_description")), std::string("flat signal"));
    MNE_COMPARE(std::string(BIDSTSVFile::value(contacts[1], "status")), std::string("good"));
    MNE_COMPARE(std::string(BIDSTSVFile::value(contacts[1], "status_description")), std::string("n/a"));
    MNE_COMPARE(std::string(BIDSTSVFile::value(contacts[0], "impedance_kohm")), std::string("9.999"));
    MNE_COMPARE(std::string(BIDSTSVFile::value(contacts[1], "impedance_kohm")), std::string("n/a"));
    MNE_COMPARE(std::string(BIDSTSVFile::value(contacts[2], "impedance_kohm")), std::string("10.001"));
    MNE_COMPARE(std::string(BIDSTSVFile::value(contacts[3], "impedance_kohm")), std::string("10"));

    // The data: FIFF and SNIRF exactly, BrainVision within float32 in steps of 0.1 uV.
    const Raw eegRaw = (fiff ? read_raw_fif(eegFile) : read_raw_brainvision(eegFile)).value_or(Raw());
    const Raw nirsRaw = read_raw_snirf(nirsFile).value_or(Raw());
    // A session opened before the hardware starts has a shared estimate of
    // UTC. Opening separate files must not shift one stream relative to the other.
    MNE_COMPARE(eegRaw.info.meas_date[0], nirsRaw.info.meas_date[0]);
    MNE_COMPARE(eegRaw.info.meas_date[1], nirsRaw.info.meas_date[1]);
    mne::Matrix<double> eegData, nirsData;
    std::vector<double> times;
    MNE_VERIFY(eegRaw.read_raw_segment(eegData, times));
    MNE_VERIFY(nirsRaw.read_raw_segment(nirsData, times));
    MNE_COMPARE(static_cast<Eigen::Index>(eegData.extent(1)), Eigen::Index(12000));
    MNE_COMPARE(static_cast<Eigen::Index>(nirsData.extent(1)), Eigen::Index(120));
    for (Eigen::Index s = 0; s < static_cast<Eigen::Index>(eegData.extent(1)); ++s) {
        for (Eigen::Index c = 0; c < static_cast<Eigen::Index>(eegData.extent(0)); ++c) {
            const double want = carried[0].physical[static_cast<std::size_t>(s) * carried[0].channels + static_cast<std::size_t>(c)];
            const double tolerance = fiff ? 0.0 : std::abs(want) * 0x1p-23 + 1e-15;
            if (std::abs(eegData[c, s] - want) > tolerance) {
                MNE_FAIL(std::format("EEG sample {} channel {}: {} != {}", s, c, (eegData[c, s]), want));
            }
        }
    }
    for (Eigen::Index s = 0; s < static_cast<Eigen::Index>(nirsData.extent(1)); ++s) {
        for (Eigen::Index c = 0; c < static_cast<Eigen::Index>(nirsData.extent(0)); ++c) {
            MNE_COMPARE((nirsData[c, s]), carried[1].physical[static_cast<std::size_t>(s) * carried[1].channels + static_cast<std::size_t>(c)]);
        }
    }

    // The events on both modalities' samples: the EEG's own, and on the fNIRS samples ceil(s / 100) in closed form,
    // which are also where synthetic:// put the trials on the fNIRS stream.
    const std::vector<StreamEvent>& eegEvents = carried[0].events;
    const std::vector<StreamEvent>& nirsEvents = carried[1].events;
    MNE_VERIFY(eegEvents.size() >= 6);
    MNE_COMPARE(nirsEvents.size(), eegEvents.size());
    const std::vector<BIDSTSVRow> eegTsv = rows(session1 / (fiff ? "meg" : "eeg") / "sub-01_ses-1_task-oddball_events.tsv");
    const std::vector<BIDSTSVRow> nirsTsv = rows(session1 / "nirs" / "sub-01_ses-1_task-oddball_events.tsv");
    MNE_COMPARE(eegTsv.size(), eegEvents.size());
    MNE_COMPARE(nirsTsv.size(), eegEvents.size());
    JSONArray pairs;
    for (std::size_t i = 0; i < eegEvents.size(); ++i) {
        const std::uint64_t s = eegEvents[i].sample;
        const std::uint64_t mapped = (s + 99) / 100;
        MNE_COMPARE(nirsEvents[i].sample, mapped);
        MNE_COMPARE(std::string(BIDSTSVFile::value(eegTsv[i], "sample")), std::to_string(s));
        MNE_COMPARE(std::string(BIDSTSVFile::value(nirsTsv[i], "sample")), std::to_string(mapped));
        MNE_COMPARE(std::string(BIDSTSVFile::value(nirsTsv[i], "value")), std::to_string(eegEvents[i].code));
        MNE_COMPARE(std::string(BIDSTSVFile::value(nirsTsv[i], "trial_type")), std::string(BIDSTSVFile::value(eegTsv[i], "trial_type")));
        MNE_VERIFY(std::abs(std::stod(std::string(BIDSTSVFile::value(nirsTsv[i], "onset"))) - static_cast<double>(mapped) / 10.0) < 1e-6);
        pairs.append(JSONArray{static_cast<std::int64_t>(s), static_cast<std::int64_t>(mapped)});
    }
    const std::vector<BIDSTSVRow> scans = rows(session1 / "sub-01_ses-1_scans.tsv");
    MNE_COMPARE(scans.size(), std::size_t(2));
    MNE_COMPARE(std::string(BIDSTSVFile::value(scans[0], "acq_time")), std::string(BIDSTSVFile::value(scans[1], "acq_time")));
    MNE_VERIFY(std::filesystem::exists(session1 / "nirs" / "sub-01_ses-1_task-oddball_channels.tsv"));
    MNE_VERIFY(std::filesystem::exists(session1 / "nirs" / "sub-01_ses-1_optodes.tsv"));

    JSONObject spec;
    spec["root"] = utf8_from_path(root);
    spec["subject"] = "01";
    spec["session"] = "1";
    spec["task"] = "oddball";
    spec["eeg_datatype"] = fiff ? "meg" : "eeg";
    spec["eeg_extension"] = fiff ? ".fif" : ".vhdr";
    spec["events"] = pairs;
    MNE_VERIFY(write_file_bytes(m_dir.file_path("eeg.bin"), std::as_bytes(std::span(carried[0].physical))));
    MNE_VERIFY(write_file_bytes(m_dir.file_path("nirs.bin"), std::as_bytes(std::span(carried[1].physical))));
    JSONArray positions;
    for (const auto& channel : nirsInfo->channels) {
        MNE_VERIFY(channel.location.has_value());
        const auto& loc = *channel.location;
        positions.append(JSONArray{loc.source[0], loc.source[1], loc.source[2], loc.detector[0], loc.detector[1], loc.detector[2]});
    }
    spec["optodes"] = positions;
    const std::string result = check_with_mne(m_dir, spec);
    MNE_VERIFY2(result == "OK" || result.starts_with("SKIP"), result);
    if (result != "OK") {
        Log::warning("{}", result);
    }
}

//=============================================================================================================

void TestRecordingSession::preservesSourceLabels()
{
    // Independent EEG and optical devices disagree on their trigger labels.
    // The event stream is deliberately second in the session.
    auto device = AcquisitionDevice::open("synthetic://?eeg=2&fnirs=2&sfreq=1000&fnirs_sfreq=10");
    MNE_VERIFY(device);
    auto eeg = *device->stream(0).info();
    auto nirs = *device->stream(1).info();
    eeg.eventLabels = {"", "target"};
    nirs.eventLabels = {"", "optical calibration", "unrelated"};
    auto source = StreamWriter::create(eeg);
    auto receiver = StreamWriter::create(nirs);
    MNE_VERIFY(source && receiver);
    std::vector<SampleStream> streams{receiver->stream(), source->stream()};
    StreamTimebase tb;
    tb.domain = clock_domain_id("synchronized");
    tb.ticksPerSecond = 1000;
    tb.lock = ClockLockState::PhaseLocked;
    tb.ticksPerSample = 100;
    tb.sampleAlignment = 4; // only output pulses must be block-aligned
    constexpr std::int64_t origin = (std::int64_t{1} << 54);
    tb.originTick = origin - 1; // one millisecond before EEG, not distinguishable in double
    streams[0].setTimebase(tb);
    tb.originTick = origin;
    tb.ticksPerSample = 1;
    tb.sampleAlignment = 1;
    streams[1].setTimebase(tb);
    ClockModel clock;
    clock.anchorHostNs = 1'000'000'000;
    clock.utcOffsetNs = 1'699'999'999'123'456'000LL;
    clock.sfreq = eeg.sfreq;
    source->setClock(clock);
    // The optical device has no separate UTC anchor. It must inherit the
    // EEG date plus the exact tick difference, even though its file opens first.
    const BIDSPath bids(m_dir.file_path("source_labels"), "01", "1", "task");
    RecordingSessionOptions options;
    options.eventStream = 1;
    auto session = RecordingSession::start(streams, bids, options);
    MNE_VERIFY2(session, session ? std::string() : session.error().text());
    const auto fill = [](StreamWriter& writer, const StreamInfo& info, std::size_t count) {
        auto block = writer.beginWrite(count);
        if (!block || block->part(0).samples != count) {
            return false;
        }
        for (std::size_t c = 0; c < info.channelCount(); ++c) {
            for (std::size_t s = 0; s < count; ++s) {
                std::memset(block->part(0).at(c, s), 0, bytes_per_sample(info.format));
            }
        }
        return true;
    };
    MNE_VERIFY(fill(*source, eeg, 1000));
    MNE_VERIFY(fill(*receiver, nirs, 10));
    MNE_VERIFY(source->pushEvent({117, 189, 1}).ok());
    MNE_VERIFY(source->pushEvent({510, 0, 2}).ok());
    source->commit(1000);
    receiver->commit(10);
    const Annotation::Extras extras{{"client_id", std::string("operator")}, {"trace_id", std::string("trial-42")}};
    MNE_COMPARE(session->annotate(std::numeric_limits<std::uint64_t>::max() - 2, 3, "overflow").code(), StreamErrorCode::InvalidParameter);
    MNE_VERIFY(session->annotate(701, 161, "operator note", extras).ok());
    source->finish();
    receiver->finish();
    const auto status = session->stop();
    MNE_VERIFY2(status.ok(), status.text());

    const auto dir = bids.root() / "sub-01" / "ses-1" / "nirs";
    const auto raw = read_raw_snirf(dir / "sub-01_ses-1_task-task_nirs.snirf");
    MNE_VERIFY(raw);
    MNE_COMPARE(raw->info.meas_date[0], 1'700'000'000);
    MNE_COMPARE(raw->info.meas_date[1], 122456);
    MNE_COMPARE(raw->annotations.size(), 3u);
    // EEG samples [117,306) contain optical instants 199 and 299 ms.
    MNE_COMPARE(raw->annotations[0].onset, 0.2);
    MNE_COMPARE(raw->annotations[0].duration, 0.2);
    MNE_COMPARE(raw->annotations[0].description, std::string("target"));
    MNE_COMPARE(raw->annotations[1].onset, 0.6);
    MNE_COMPARE(raw->annotations[1].description, std::string("2"));
    MNE_COMPARE(raw->annotations[2].onset, 0.8);
    MNE_COMPARE(raw->annotations[2].duration, 0.1);
    MNE_COMPARE(raw->annotations[2].description, std::string("operator note"));
    for (const auto i : {0u, 1u}) {
        const auto recorded = session->recorder(i).events();
        const auto note = std::ranges::find_if(recorded, [](const auto& event) { return event.text; });
        MNE_VERIFY(note != recorded.end() && note->extras == extras);
    }
    const auto events = rows(dir / "sub-01_ses-1_task-task_events.tsv");
    MNE_COMPARE(events.size(), 3u);
    MNE_COMPARE(std::string(BIDSTSVFile::value(events[0], "sample")), std::string("2"));
    MNE_COMPARE(std::string(BIDSTSVFile::value(events[1], "sample")), std::string("6"));
    MNE_COMPARE(std::string(BIDSTSVFile::value(events[0], "trial_type")), std::string("target"));
    MNE_COMPARE(std::string(BIDSTSVFile::value(events[0], "value")), std::string("1"));
    MNE_COMPARE(std::string(BIDSTSVFile::value(events[1], "trial_type")), std::string("n/a"));
    MNE_COMPARE(std::string(BIDSTSVFile::value(events[1], "value")), std::string("2"));
}

//=============================================================================================================

void TestRecordingSession::sharesReplayBackpressure()
{
    auto device = AcquisitionDevice::open("synthetic://?eeg=2&sfreq=1000");
    MNE_VERIFY(device);
    auto info = *device->stream().info();
    info.format = SampleFormat::Float32;
    for (auto& channel : info.channels) {
        channel.scale = 1.0;
        channel.offset = 0.0;
        channel.unitExponent = 0;
    }
    SampleStreamOptions ring;
    ring.capacitySamples = 64;
    auto writer = StreamWriter::create(info, ring);
    MNE_VERIFY(writer);
    const std::vector<SampleStream> streams{writer->stream()};
    const auto& input = streams.front();
    StreamReaderOptions gate;
    gate.gating = true;
    auto graph = input.reader(StreamReader::ReadMode::Lossless, gate);
    MNE_VERIFY(graph);

    RecordingSessionOptions options;
    options.gating = true;
    options.bufferSamples = 17;
    const auto start = [&](const std::string& folder) {
        return RecordingSession::start(streams, BIDSPath(m_dir.file_path(folder), "01", "", "rest"), options);
    };
    // A header error after attaching the recorder must leave the graph's gate usable.
    MNE_VERIFY(write_text_file(m_dir.file_path("blocked"), "not a directory"));
    MNE_VERIFY(!start("blocked"));
    MNE_COMPARE(input.stats().activeReaders, 1u);
    auto first = start("first");
    MNE_VERIFY2(first, first ? std::string() : first.error().text());
    MNE_COMPARE(start("duplicate").error().code(), StreamErrorCode::InvalidState);
    const auto put = [&] {
        auto block = writer->beginWrite(64, 5s);
        if (!block) {
            return false;
        }
        for (std::size_t channel = 0; channel < info.channelCount(); ++channel) {
            for (std::size_t i = 0; i < 64; ++i) {
                const auto sample = static_cast<float>(block->firstSample() + i);
                std::memcpy(block->part(0).at(channel, i), &sample, sizeof(sample));
            }
        }
        writer->commit(64);
        return true;
    };
    MNE_VERIFY(put());
    MNE_VERIFY(first->stop().ok());
    // The session object remains alive for stats, but the graph alone holds the full ring.
    MNE_COMPARE(input.stats().activeReaders, 1u);
    MNE_COMPARE(writer->space(), std::size_t(0));
    MNE_COMPARE(writer->grant(1).code(), StreamErrorCode::Timeout);
    MNE_COMPARE(writer->waitForSpace(1, 0ns).code(), StreamErrorCode::Timeout);
    auto held = graph->acquire(64, 0ns, 64);
    MNE_VERIFY(held && graph->release(*held).ok());

    // Reverse the teardown order. With only the recorder left the producer
    // must still wait through every wrap, even with 17-sample disk buffers.
    auto second = start("second");
    MNE_VERIFY2(second, second ? std::string() : second.error().text());
    *graph = StreamReader();
    MNE_COMPARE(input.reader(StreamReader::ReadMode::Lossless, gate).error().code(), StreamErrorCode::InvalidState);
    for (int i = 0; i < 128; ++i) {
        MNE_VERIFY(put());
    }
    MNE_VERIFY(second->stop().ok());
    MNE_COMPARE(input.stats().activeReaders, 0u);
    MNE_COMPARE(writer->space(), std::size_t(64));
    MNE_VERIFY(input.reader(StreamReader::ReadMode::Lossless, gate));
    const auto recorded = second->modalities().front();
    MNE_COMPARE(recorded.stats.lost, std::uint64_t(0));
    MNE_COMPARE(recorded.stats.samples, std::uint64_t(8192));
    const auto raw = read_raw_fif(recorded.file);
    MNE_VERIFY(raw);
    mne::Matrix<double> data;
    std::vector<double> times;
    MNE_VERIFY(raw->read_raw_segment(data, times));
    MNE_COMPARE(static_cast<Eigen::Index>(data.extent(1)), Eigen::Index(8192));
    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(data.extent(1)); ++i) {
        MNE_COMPARE((data[0, i]), static_cast<double>(i + 64));
    }
}

//=============================================================================================================

void TestRecordingSession::refusesSessions()
{
    auto device = AcquisitionDevice::open("synthetic://?eeg=2&fnirs=1&realtime=0&duration=1");
    MNE_VERIFY(device);
    const BIDSPath bids(m_dir.file_path("refused"), "01", "", "x");
    MNE_COMPARE(RecordingSession::start({}, bids).error().code(), StreamErrorCode::InvalidParameter);
    // A shared domain name cannot make inconsistent hardware tick rates comparable.
    std::vector<SampleStream> invalid{device->stream(0), device->stream(1)};
    const auto original = invalid[1].timebase();
    auto mismatch = original;
    ++mismatch.ticksPerSecond;
    invalid[1].setTimebase(mismatch);
    MNE_COMPARE(RecordingSession::start(invalid, bids).error().code(), StreamErrorCode::InvalidParameter);
    invalid[1].setTimebase(original);
    RecordingSessionOptions options;
    options.eventStream = 5;
    MNE_COMPARE(RecordingSession::start(device->streams(), bids, options).error().code(), StreamErrorCode::InvalidParameter);
    // Two EEG streams would be one file.
    const std::vector<SampleStream> twice = {device->stream(0), device->stream(0)};
    MNE_COMPARE(RecordingSession::start(twice, bids).error().code(), StreamErrorCode::InvalidParameter);
    MNE_VERIFY(!std::filesystem::exists(bids.root()));
    MNE_COMPARE(RecordingSession::start(device->streams(), BIDSPath(m_dir.file_path("refused"), "0_1", "", "x")).error().code(), StreamErrorCode::InvalidParameter);
    RecordingSession empty;
    MNE_VERIFY(!empty.isRecording());
    MNE_VERIFY(empty.stop().ok());
    MNE_COMPARE(empty.annotate(0, 0, "x").code(), StreamErrorCode::InvalidState);
}

//=============================================================================================================

MNE_TEST_MAIN(TestRecordingSession, MNE_TEST_DATA(recordsEegAndFnirs), MNE_TEST(preservesSourceLabels), MNE_TEST(sharesReplayBackpressure), MNE_TEST(refusesSessions))
