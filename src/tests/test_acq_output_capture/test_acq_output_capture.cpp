//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_acq_output_capture.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests OutputCapture and the recorded-back trigger output of synthetic://.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/acq/acquisition_device.h>
#include <mne/acq/output_capture.h>
#include <mne/acq/sample_convert.h>
#include <mne/acq/sample_stream.h>
#include <mne/acq/stream_reader.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

namespace
{

/** An output stream of one float32 channel at 1 kHz. */
StreamInfo output_info(UnderrunFill fill = UnderrunFill::Zero)
{
    StreamInfo info;
    info.name = "stim";
    info.direction = StreamDirection::Output;
    info.format = SampleFormat::Float32;
    info.sfreq = 1000.0;
    info.underrunFill = fill;
    StreamChannelInfo line;
    line.name = "TRG";
    line.kind = StreamChannelKind::TriggerOut;
    info.channels.push_back(line);
    return info;
}

SampleStreamOptions small_rings()
{
    SampleStreamOptions options;
    options.capacitySamples = 256;
    options.lockMemory = false;
    return options;
}

/** Writes @p samples samples of @p value at sample @p at. */
void write_pulse(StreamWriter& writer, std::uint64_t at, std::size_t samples, float value)
{
    auto view = writer.beginWriteAt(at, samples, 0ns);
    MNE_VERIFY(view.hasValue());
    const std::vector<float> pulse(samples, value);
    MNE_VERIFY(encode(StridedMatrixRef<const float>::columnMajor(pulse.data(), 1, samples), *view).hasValue());
    writer.commit(samples);
}

/** The next @p samples samples of a one-channel stream. */
std::vector<float> read_samples(StreamReader& reader, std::size_t samples)
{
    std::vector<float> values(samples);
    const auto read = reader.read(StridedMatrixRef<float>::columnMajor(values.data(), 1, samples), 2s);
    if (!read || read->samples != samples) {
        return {};
    }
    return values;
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestAcqOutputCapture
 *
 * @brief Tests that an output stream's emitted samples are recorded back at their sample index.
 */
class TestAcqOutputCapture
{
public:
    void createsBothStreams();
    void rejectsAnInputStream();
    void recordsFillWithoutWriter();
    void recordsCommittedSamplesAtTheirIndex();
    void holdsTheLastSample();
    void lateCommitIsRecordedAsFill();
    void rejectsMoreThanTheCapacity();
    void syntheticTriggerOutIsRecordedBack();
};

//=============================================================================================================

void TestAcqOutputCapture::createsBothStreams()
{
    auto capture = OutputCapture::create(output_info(), small_rings());
    MNE_VERIFY(capture.hasValue());
    MNE_COMPARE(capture->output().direction(), StreamDirection::Output);
    MNE_COMPARE(capture->capture().direction(), StreamDirection::Input);
    MNE_COMPARE(capture->capture().info()->name, std::string("stim_capture"));
    MNE_COMPARE(capture->capture().info()->channels.size(), std::size_t{1});
    MNE_COMPARE(capture->position(), std::uint64_t{0});

    StreamTimebase timebase;
    timebase.domain = clock_domain_id("test-device");
    timebase.ticksPerSecond = 1000;
    timebase.ticksPerSample = 1;
    timebase.lock = ClockLockState::PhaseLocked;
    capture->setTimebase(timebase);
    MNE_COMPARE(capture->output().timebase().domain, timebase.domain);
    MNE_COMPARE(capture->capture().timebase().domain, timebase.domain);

    OutputCapture empty;
    MNE_COMPARE(empty.play(1).code(), StreamErrorCode::InvalidState);
    MNE_VERIFY(!empty.output().isValid());
}

//=============================================================================================================

void TestAcqOutputCapture::rejectsAnInputStream()
{
    StreamInfo info = output_info();
    info.direction = StreamDirection::Input;
    MNE_COMPARE(OutputCapture::create(info).error().code(), StreamErrorCode::WrongDirection);
}

//=============================================================================================================

void TestAcqOutputCapture::recordsFillWithoutWriter()
{
    auto capture = OutputCapture::create(output_info(), small_rings());
    auto reader = capture->capture().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(capture->play(16).ok());
    MNE_COMPARE(capture->position(), std::uint64_t{16});
    const std::vector<float> values = read_samples(*reader, 16);
    MNE_COMPARE(values, std::vector<float>(16, 0.0F));
    MNE_COMPARE(capture->stats().fill, std::uint64_t{16});
    MNE_COMPARE(capture->stats().played, std::uint64_t{0});
}

//=============================================================================================================

void TestAcqOutputCapture::recordsCommittedSamplesAtTheirIndex()
{
    auto capture = OutputCapture::create(output_info(), small_rings());
    auto reader = capture->capture().reader(StreamReader::ReadMode::Lossless);
    auto writer = capture->output().writer();
    MNE_VERIFY(writer.hasValue());

    MNE_VERIFY(capture->play(8).ok());
    MNE_COMPARE(writer->earliestWritableSample(), std::uint64_t{8});
    write_pulse(*writer, 10, 3, 1.0F);
    MNE_VERIFY(writer->pushEvent({10, 3, 7}).ok());
    MNE_VERIFY(capture->play(16).ok());

    // Samples 8 and 9 are scheduled silence, 10-12 the pulse, 13-23 fill
    auto view = reader->acquire(24, 2s, 24);
    MNE_VERIFY(view.hasValue());
    MNE_COMPARE(view->firstSample(), std::uint64_t{0});
    std::vector<float> values(24);
    MNE_VERIFY(decode(*view, StridedMatrixRef<float>::columnMajor(values.data(), 1, 24)).ok());
    for (std::size_t s = 0; s < values.size(); ++s) {
        MNE_COMPARE(values[s], s >= 10 && s < 13 ? 1.0F : 0.0F);
    }
    MNE_COMPARE(view->events().size(), std::size_t{1});
    MNE_COMPARE(view->events()[0].sample, std::uint64_t{10});
    MNE_COMPARE(view->events()[0].code, 7);
    MNE_VERIFY(reader->release(*view).ok());

    const OutputCaptureStats stats = capture->stats();
    MNE_COMPARE(stats.played, std::uint64_t{5});
    MNE_COMPARE(stats.fill, std::uint64_t{19});
    MNE_COMPARE(stats.events, std::uint64_t{1});
    MNE_COMPARE(stats.lost, std::uint64_t{0});
}

//=============================================================================================================

void TestAcqOutputCapture::holdsTheLastSample()
{
    auto capture = OutputCapture::create(output_info(UnderrunFill::HoldLast), small_rings());
    auto reader = capture->capture().reader(StreamReader::ReadMode::Lossless);
    auto writer = capture->output().writer();
    write_pulse(*writer, 0, 2, 2.5F);
    MNE_VERIFY(capture->play(5).ok());
    MNE_COMPARE(read_samples(*reader, 5), std::vector<float>(5, 2.5F));
}

//=============================================================================================================

void TestAcqOutputCapture::lateCommitIsRecordedAsFill()
{
    auto capture = OutputCapture::create(output_info(), small_rings());
    auto reader = capture->capture().reader(StreamReader::ReadMode::Lossless);
    auto writer = capture->output().writer();
    auto view = writer->beginWriteAt(4, 4, 0ns);
    MNE_VERIFY(view.hasValue());
    const std::vector<float> pulse(4, 1.0F);
    MNE_VERIFY(encode(StridedMatrixRef<const float>::columnMajor(pulse.data(), 1, 4), *view).hasValue());
    MNE_VERIFY(capture->play(8).ok()); // the device passes sample 4 before the commit
    writer->commit(4);
    MNE_VERIFY(capture->play(8).ok());
    MNE_COMPARE(read_samples(*reader, 16), std::vector<float>(16, 0.0F));
    MNE_COMPARE(capture->output().stats().lateCommits, std::uint64_t{1});
}

//=============================================================================================================

void TestAcqOutputCapture::rejectsMoreThanTheCapacity()
{
    auto capture = OutputCapture::create(output_info(), small_rings());
    MNE_COMPARE(capture->play(4096).code(), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(capture->position(), std::uint64_t{0});
}

//=============================================================================================================

void TestAcqOutputCapture::syntheticTriggerOutIsRecordedBack()
{
    auto device = AcquisitionDevice::open("synthetic://?eeg=2&sfreq=1000&block=10&interval=0&trigger_out=1");
    MNE_VERIFY(device.hasValue());
    const SampleStream input = device->stream(0);
    const SampleStream output = device->findStream("trigger_out");
    const SampleStream captured = device->findStream("trigger_out_capture");
    MNE_VERIFY(output.isValid() && captured.isValid());
    MNE_COMPARE(output.direction(), StreamDirection::Output);
    MNE_COMPARE(captured.direction(), StreamDirection::Input);
    MNE_COMPARE(captured.timebase().domain, input.timebase().domain);
    MNE_COMPARE(captured.timebase().ticksPerSample, input.timebase().ticksPerSample);
    MNE_COMPARE(captured.info()->sfreq, input.info()->sfreq);

    auto reader = captured.reader(StreamReader::ReadMode::Lossless);
    auto writer = output.writer();
    MNE_VERIFY(reader.hasValue() && writer.hasValue());
    MNE_VERIFY(device->start().ok());
    // Wait until the device runs, then schedule a pulse two blocks ahead of what it has taken
    while (writer->devicePosition() < 50) {
        std::this_thread::sleep_for(1ms);
    }
    const std::uint64_t at = writer->earliestWritableSample() + 20;
    write_pulse(*writer, at, 3, 1.0F);
    const std::vector<float> values = read_samples(*reader, static_cast<std::size_t>(at + 10));
    MNE_VERIFY(device->stop().ok());
    MNE_COMPARE(values.size(), static_cast<std::size_t>(at + 10));
    for (std::uint64_t s = 0; s < values.size(); ++s) {
        MNE_COMPARE(values[s], s >= at && s < at + 3 ? 1.0F : 0.0F);
    }
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestAcqOutputCapture, MNE_TEST(createsBothStreams), MNE_TEST(rejectsAnInputStream), MNE_TEST(recordsFillWithoutWriter), MNE_TEST(recordsCommittedSamplesAtTheirIndex), MNE_TEST(holdsTheLastSample), MNE_TEST(lateCommitIsRecordedAsFill), MNE_TEST(rejectsMoreThanTheCapacity), MNE_TEST(syntheticTriggerOutIsRecordedBack))
