//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_acq_acquisition_device.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Tests for device URIs, the scheme registry, the device life cycle and the synthetic:// source.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/acq/acquisition_device.h>
#include <mne/acq/device_registry.h>
#include <mne/acq/detail/control_queue.h>
#include <mne/base/log.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstring>
#include <memory>
#include <numbers>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <format>
#include <utility>
#include <cstdint>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

namespace
{

StreamInfo channelsInfo(std::string name, StreamDirection direction, std::size_t channels)
{
    StreamInfo info;
    info.name = std::move(name);
    info.direction = direction;
    info.format = SampleFormat::Float32;
    info.sfreq = 1000.0;
    info.channels.resize(channels);
    for (std::size_t c = 0; c < channels; ++c) {
        info.channels[c].name = "ch" + std::to_string(c);
    }
    return info;
}

/** @return Whether @p error has @p code and @p context and its text() starts with the catalogue message. */
bool isError(const StreamError& error, StreamErrorCode code, std::string_view context)
{
    const std::string text = error.text();
    return error.code() == code && error.context() == context && text.starts_with(stream_error_info(code).message) &&
        text.find(context) != std::string::npos;
}

/** A backend that offers controls but implements none of them, so AcquisitionDevice reaches the DeviceBackend defaults. */
class ControlsOnlyBackend : public DeviceBackend
{
public:
    DeviceDescription description() const override
    {
        return {"controls-only", "", "test device", "controls-only://"};
    }

    StreamError start() override
    {
        return {};
    }

    void stop() override
    {
    }

    std::vector<DeviceControlInfo> controls() const override
    {
        DeviceControlInfo level;
        level.id = "level";
        level.type = ControlValueType::Double;
        level.writable = true;
        DeviceControlInfo ping;
        ping.id = "ping";
        ping.kind = DeviceControlKind::Command;
        return {level, ping};
    }
};

/** What the device asked of a FakeBackend; outlives the backend, which close() destroys. */
struct Calls
{
    StreamError startResult;
    int starts = 0;
    int stops = 0;
    int closes = 0;
};

/** Backend whose behaviour the tests control. */
class FakeBackend : public DeviceBackend
{
public:
    explicit FakeBackend(Calls& record)
    : calls(record)
    {
        input = addInputStream(channelsInfo("in", StreamDirection::Input, 2)).value();
        deviceSide = addOutputStream(channelsInfo("out", StreamDirection::Output, 1), {}, WaitMode::Block).value();
    }

    DeviceDescription description() const override
    {
        return {"fake", "", "test device", "fake://"};
    }

    StreamError start() override
    {
        ++calls.starts;
        return calls.startResult;
    }

    void stop() override
    {
        ++calls.stops;
    }

    void close() override
    {
        ++calls.closes;
    }

    StreamExpected<StreamWriter*> addAfterOpen()
    {
        return addInputStream(channelsInfo("late", StreamDirection::Input, 1));
    }

    StreamExpected<StreamReader*> addOutputAfterOpen()
    {
        return addOutputStream(channelsInfo("late", StreamDirection::Output, 1));
    }

    /** Error codes of stream creation while still opening: wrong direction and rejected options, both ways. */
    std::vector<StreamErrorCode> creationErrors()
    {
        SampleStreamOptions noReaders;
        noReaders.maxReaders = 0;
        return {addInputStream(channelsInfo("x", StreamDirection::Output, 1)).error().code(),
                addOutputStream(channelsInfo("x", StreamDirection::Input, 1)).error().code(),
                addInputStream(channelsInfo("x", StreamDirection::Input, 1), noReaders).error().code(),
                addOutputStream(channelsInfo("x", StreamDirection::Output, 1), noReaders).error().code()};
    }

    void fail(StreamError error)
    {
        reportError(std::move(error));
    }

    Calls& calls;
    StreamWriter* input = nullptr;
    StreamReader* deviceSide = nullptr;
};

/** Everything a Lossless reader delivered until EndOfStream: interleaved float32 frames and events. */
struct Drained
{
    std::vector<float> samples;
    std::vector<StreamEvent> events;
    std::uint64_t lost = 0;
    std::uint64_t writerWaits = 0; /**< Times the producer waited for this reader's stream. */
};

Drained drain(StreamReader& reader, std::size_t maxView = 0)
{
    Drained out;
    while (true) {
        auto view = reader.acquire(1, 5s, maxView);
        if (!view) {
            if (view.error() != StreamErrorCode::EndOfStream) {
                mne::Log::warning("acquire failed: {}", view.error().text());
            }
            break;
        }
        for (std::size_t p = 0; p < view->partCount(); ++p) {
            const SampleBlockReadPart& part = view->part(p);
            for (std::size_t i = 0; i < part.samples; ++i) {
                for (std::size_t c = 0; c < reader.channelCount(); ++c) {
                    float v = 0.0F;
                    std::memcpy(&v, part.at(c, i), sizeof(v));
                    out.samples.push_back(v);
                }
            }
        }
        for (std::size_t e = 0; e < view->events().size(); ++e) {
            out.events.push_back(view->events()[e]);
        }
        static_cast<void>(reader.release(*view));
    }
    out.lost = reader.stats().lost;
    out.writerWaits = reader.stream().stats().writerWaits;
    return out;
}

/** Records every stream of @p uri until end of stream, one gating reader thread per stream (no loss). */
std::vector<Drained> recordAll(const std::string& uri)
{
    auto device = AcquisitionDevice::open(uri);
    if (!device) {
        mne::Log::warning("open({}): {}", uri, device.error().text());
        return {};
    }
    StreamReaderOptions gating;
    gating.gating = true;
    std::vector<StreamReader> readers;
    for (const SampleStream& stream : device->streams()) {
        auto reader = stream.reader(StreamReader::ReadMode::Lossless, gating);
        if (!reader) {
            return {};
        }
        readers.push_back(std::move(*reader));
    }
    std::vector<Drained> out(readers.size());
    std::vector<std::thread> threads;
    threads.reserve(readers.size());
    for (std::size_t i = 0; i < readers.size(); ++i) {
        threads.emplace_back([&out, &readers, i] { out[i] = drain(readers[i], 512); });
    }
    if (!device->start().ok()) {
        device->close();
    }
    for (auto& thread : threads) {
        thread.join();
    }
    return out;
}

Drained record(const std::string& uri)
{
    auto device = AcquisitionDevice::open(uri);
    if (!device) {
        mne::Log::warning("open({}): {}", uri, device.error().text());
        return {};
    }
    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless);
    if (!reader || !device->start().ok()) {
        return {};
    }
    return drain(*reader);
}

/** Trial-averaged value of channel ch over [from, to) seconds after every event of code. */
double windowMean(const Drained& d, std::size_t channels, std::size_t ch, double sfreq, std::int32_t code, double from,
                  double to)
{
    double sum = 0.0;
    std::size_t n = 0;
    const auto frames = static_cast<std::int64_t>(d.samples.size() / channels);
    for (const StreamEvent& e : d.events) {
        const auto a = static_cast<std::int64_t>(e.sample) + std::llround(from * sfreq);
        const auto b = static_cast<std::int64_t>(e.sample) + std::llround(to * sfreq);
        if (e.code != code || a < 0 || b > frames) {
            continue;
        }
        for (std::int64_t s = a; s < b; ++s) {
            sum += d.samples[static_cast<std::size_t>(s) * channels + ch];
            ++n;
        }
    }
    return n == 0 ? 0.0 : sum / static_cast<double>(n);
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestAcquisitionDevice
 *
 * @brief Device URIs, scheme registry, device life cycle and the synthetic:// source.
 */
class TestAcquisitionDevice
{
public:
    void testRegistryListsCompiledSchemes();
    void testUriParse();
    void testUriInvalid_data();
    void testUriInvalid();
    void testUriRoundTrip();
    void testRegistryErrors();
    void testRegistryCustomScheme();
    void testDiscover();
    void testBackendStreamCreationErrors();
    void testDeviceLifeCycle();
    void testDeviceStartFailure();
    void testDeviceReportedError();
    void testDeviceOutputStream();
    void testDeviceStreamsLookup();
    void testDeviceMove();
    void testSyntheticDefaults();
    void testSyntheticDeterministic();
    void testSyntheticDurationAndEvents();
    void testSyntheticNoiseAndRhythm();
    void testSyntheticOddballResponses();
    void testSyntheticMeg();
    void testSyntheticRealtimePacing();
    void testSyntheticStopRestart();
    void testSyntheticRestartClock();
    void testSyntheticInvalidParameters_data();
    void testSyntheticInvalidParameters();
    void testSyntheticMultiRateStreams();
    void testAmplifierProfiles();
    void testOpticalAmplitude();
    void testSyntheticMultiRateResponses();
    void testSyntheticCoprimeRates();
    void testSyntheticFnirsRealism();
    void testSyntheticTaskIntervals();
    void testSyntheticFunctionalUltrasound();
    void testRealtimeRecordingIsComplete();
    void testBackpressureReplayIsLossless();
    void testImpedances();
    void testControlQueueUnderContention();
    void testControlsAreChecked();
    void testBackendControlDefaults();
    void testCommandTimeout();
    void testSyntheticControls();
};

//=============================================================================================================

void TestAcquisitionDevice::testRegistryListsCompiledSchemes()
{
    // synthetic:// is built in; the device sources of devices/ register themselves when their objects are linked
    const auto schemes = DeviceRegistry::instance().schemes();
    const auto synthetic = std::find_if(schemes.begin(), schemes.end(), [](const DeviceSchemeInfo& info) { return info.scheme == "synthetic"; });
    MNE_VERIFY(synthetic != schemes.end());
    MNE_VERIFY(!synthetic->description.empty());
    MNE_COMPARE(synthetic->exampleUri, std::string("synthetic://"));
    MNE_VERIFY(synthetic->parameters.size() >= 10);
}

//=============================================================================================================

void TestAcquisitionDevice::testUriParse()
{
    auto uri = DeviceURI::parse("FIFF:///data/raw%20one.fif?realtime=1&loop=0&start");
    MNE_VERIFY(uri);
    MNE_COMPARE(uri->scheme, std::string("fiff"));
    MNE_COMPARE(uri->target, std::string("/data/raw one.fif"));
    MNE_COMPARE(uri->params.size(), std::size_t(3));
    MNE_COMPARE(uri->params[0].first, std::string("realtime"));
    MNE_COMPARE(uri->params[1].first, std::string("loop"));
    MNE_COMPARE(*uri->param("loop"), std::string_view("0"));
    MNE_COMPARE(*uri->param("start"), std::string_view(""));
    MNE_VERIFY(!uri->param("missing").has_value());

    auto lsl = DeviceURI::parse("lsl://EEG%3fstream?type=a%26b");
    MNE_VERIFY(lsl);
    MNE_COMPARE(lsl->target, std::string("EEG?stream"));
    MNE_COMPARE(*lsl->param("type"), std::string_view("a&b"));

    // BrainFlow's streamer strings have an underscore in the scheme
    auto streamer = DeviceURI::parse("streaming_board://225.1.1.1:6677");
    MNE_VERIFY(streamer);
    MNE_COMPARE(streamer->scheme, std::string("streaming_board"));
    MNE_COMPARE(streamer->target, std::string("225.1.1.1:6677"));

    auto bare = DeviceURI::parse("synthetic://");
    MNE_VERIFY(bare);
    MNE_VERIFY(bare->target.empty());
    MNE_VERIFY(bare->params.empty());
}

//=============================================================================================================

void TestAcquisitionDevice::testUriInvalid_data()
{
    mne::test::add_column<std::string>("uri");
    mne::test::new_row("empty") << "";
    mne::test::new_row("no separator") << "synthetic";
    mne::test::new_row("empty scheme") << "://x";
    mne::test::new_row("digit first") << "1abc://";
    mne::test::new_row("underscore first") << "_abc://";
    mne::test::new_row("space in scheme") << "syn thetic://";
    mne::test::new_row("empty key") << "a://x?=1";
    mne::test::new_row("empty segment") << "a://x?k=1&&j=2";
    mne::test::new_row("trailing ampersand") << "a://x?k=1&";
    mne::test::new_row("duplicate key") << "a://x?k=1&k=2";
    mne::test::new_row("short escape") << "a://x?k=%2";
    mne::test::new_row("bad escape") << "a://x%zz";
    mne::test::new_row("bad key escape") << "a://x?k%g=1";
}

void TestAcquisitionDevice::testUriInvalid()
{
    MNE_FETCH(std::string, uri);
    auto parsed = DeviceURI::parse(uri);
    MNE_VERIFY(!parsed);
    MNE_COMPARE(parsed.error().code(), StreamErrorCode::InvalidUri);
    MNE_VERIFY(!parsed.error().context().empty());
}

//=============================================================================================================

void TestAcquisitionDevice::testUriRoundTrip()
{
    DeviceURI uri;
    uri.scheme = "fiff";
    uri.target = "/data/raw one.fif";
    uri.params = {{"realtime", "1"}, {"label", "a&b=c?"}};
    const std::string text = uri.toString();
    MNE_COMPARE(text, std::string("fiff:///data/raw%20one.fif?realtime=1&label=a%26b%3Dc%3F"));
    auto back = DeviceURI::parse(text);
    MNE_VERIFY(back);
    MNE_COMPARE(back->target, uri.target);
    MNE_COMPARE(back->params, uri.params);
    MNE_COMPARE(DeviceURI::parse("C:/x").error().code(), StreamErrorCode::InvalidUri);
    MNE_COMPARE(DeviceURI::parse("fiff://C:/data/raw.fif")->target, std::string("C:/data/raw.fif"));
}

//=============================================================================================================

void TestAcquisitionDevice::testRegistryErrors()
{
    auto unknown = AcquisitionDevice::open("nosuch://x");
    MNE_COMPARE(unknown.error().code(), StreamErrorCode::UnknownScheme);
    MNE_VERIFY(unknown.error().context().find("nosuch") != std::string_view::npos);

    MNE_COMPARE(AcquisitionDevice::open("not a uri").error().code(), StreamErrorCode::InvalidUri);

    auto bogus = AcquisitionDevice::open("synthetic://?bogus=1");
    MNE_COMPARE(bogus.error().code(), StreamErrorCode::InvalidParameter);
    MNE_VERIFY(bogus.error().context().find("bogus") != std::string_view::npos);

    DeviceRegistry& registry = DeviceRegistry::instance();
    auto factory = [](const DeviceURI&) -> StreamExpected<std::unique_ptr<DeviceBackend>> {
        return StreamErrorCode::DeviceNotFound;
    };
    MNE_COMPARE(registry.registerScheme({"synthetic", "again", "", {}}, factory).code(), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(registry.registerScheme({"Bad Scheme", "", "", {}}, factory).code(), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(registry.registerScheme({"ab cd", "", "", {}}, factory).code(), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(registry.registerScheme({"_ab", "", "", {}}, factory).code(), StreamErrorCode::InvalidParameter);
    MNE_VERIFY(registry.registerScheme({"under_score", "", "", {}}, factory).ok());
    MNE_COMPARE(registry.registerScheme({"noop", "", "", {}}, {}).code(), StreamErrorCode::InvalidParameter);

    MNE_VERIFY(registry.registerScheme({"nullbackend", "", "", {}}, [](const DeviceURI&) -> StreamExpected<std::unique_ptr<DeviceBackend>> {
                           return std::unique_ptr<DeviceBackend>();
                       })
                   .ok());
    MNE_COMPARE(registry.open("nullbackend://").error().code(), StreamErrorCode::Internal);
    MNE_COMPARE(registry.open("nullbackend://x").error().code(), StreamErrorCode::Internal);
    registry.registerScheme({"failing", "", "", {}}, factory);
    MNE_COMPARE(registry.open("failing://").error().code(), StreamErrorCode::DeviceNotFound);
}

//=============================================================================================================

void TestAcquisitionDevice::testRegistryCustomScheme()
{
    DeviceRegistry& registry = DeviceRegistry::instance();
    static Calls registeredCalls;
    std::string seenTarget;
    const StreamError added = registry.registerScheme(
        {"fake", "Test backend.", "fake://", {{"mode", "string", "a", "Mode."}}},
        [&seenTarget](const DeviceURI& uri) -> StreamExpected<std::unique_ptr<DeviceBackend>> {
            seenTarget = uri.target;
            return std::unique_ptr<DeviceBackend>(new FakeBackend(registeredCalls));
        },
        [](std::chrono::milliseconds) { return std::vector<DiscoveredDevice>{{"fake://box", "Fake box", "fake", "", true}}; });
    MNE_VERIFY(added.ok());

    auto device = registry.open("fake://box?mode=b");
    MNE_VERIFY(device);
    MNE_COMPARE(seenTarget, std::string("box"));
    MNE_COMPARE(device->description().backend, std::string("fake"));
    MNE_COMPARE(device->state(), DeviceState::Opened);

    const auto names = registry.schemes();
    MNE_VERIFY(std::is_sorted(names.begin(), names.end(),
                              [](const DeviceSchemeInfo& a, const DeviceSchemeInfo& b) { return a.scheme < b.scheme; }));

    const auto found = registry.discover(2s);
    MNE_VERIFY(std::any_of(found.begin(), found.end(), [](const DiscoveredDevice& d) { return d.uri == "fake://box"; }));
}

//=============================================================================================================

void TestAcquisitionDevice::testDiscover()
{
    const auto found = DeviceRegistry::instance().discover(2s);
    auto it = std::find_if(found.begin(), found.end(), [](const DiscoveredDevice& d) { return d.scheme == "synthetic"; });
    MNE_VERIFY(it != found.end());
    MNE_VERIFY(it->available);
    MNE_VERIFY(!it->detail.empty());
    MNE_VERIFY(AcquisitionDevice::open(it->uri));
}

//=============================================================================================================

void TestAcquisitionDevice::testBackendStreamCreationErrors()
{
    Calls calls;
    FakeBackend fake(calls);
    const std::vector<StreamErrorCode> expected = {StreamErrorCode::WrongDirection, StreamErrorCode::WrongDirection,
                                                   StreamErrorCode::InvalidParameter, StreamErrorCode::InvalidParameter};
    MNE_COMPARE(fake.creationErrors(), expected);
    MNE_COMPARE(fake.streams().size(), std::size_t(2));
}

//=============================================================================================================

void TestAcquisitionDevice::testDeviceLifeCycle()
{
    Calls calls;
    auto* fake = new FakeBackend(calls);
    AcquisitionDevice device{std::unique_ptr<DeviceBackend>(fake)};
    MNE_COMPARE(device.state(), DeviceState::Opened);
    MNE_COMPARE(fake->addAfterOpen().error().code(), StreamErrorCode::InvalidState);
    MNE_COMPARE(fake->addOutputAfterOpen().error().code(), StreamErrorCode::InvalidState);

    MNE_VERIFY(device.stop().ok());
    MNE_COMPARE(calls.stops, 0);

    MNE_VERIFY(device.start().ok());
    MNE_COMPARE(device.state(), DeviceState::Running);
    MNE_COMPARE(device.start().code(), StreamErrorCode::InvalidState);

    auto reader = device.stream(0).reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(reader);
    auto view = fake->input->beginWrite(4);
    MNE_VERIFY(view);
    fake->input->commit(4);

    MNE_VERIFY(device.stop().ok());
    MNE_COMPARE(device.state(), DeviceState::Stopped);
    MNE_COMPARE(calls.stops, 1);
    MNE_VERIFY(device.start().ok());
    MNE_COMPARE(calls.starts, 2);

    const DeviceStats stats = device.stats();
    MNE_COMPARE(stats.state, DeviceState::Running);
    MNE_COMPARE(stats.streams.size(), std::size_t(2));
    MNE_COMPARE(stats.streams[0].committed, std::uint64_t(4));

    device.close();
    MNE_COMPARE(device.state(), DeviceState::Closed);
    MNE_COMPARE(calls.stops, 2);
    MNE_VERIFY(device.streams().empty());
    MNE_COMPARE(device.start().code(), StreamErrorCode::InvalidState);
    device.close();

    // Closing finished the streams: the reader drains the committed samples, then sees the end.
    auto data = reader->acquire(1, 1s);
    MNE_VERIFY(data);
    MNE_COMPARE(data->sampleCount(), std::size_t(4));
    MNE_VERIFY(reader->release(*data).ok());
    MNE_COMPARE(reader->acquire(1, 1s).error().code(), StreamErrorCode::EndOfStream);
}

//=============================================================================================================

void TestAcquisitionDevice::testDeviceStartFailure()
{
    Calls calls;
    auto* fake = new FakeBackend(calls);
    calls.startResult = StreamError(StreamErrorCode::DeviceNotFound, "serial 42");
    AcquisitionDevice device{std::unique_ptr<DeviceBackend>(fake)};
    MNE_COMPARE(device.start().code(), StreamErrorCode::DeviceNotFound);
    MNE_COMPARE(device.state(), DeviceState::Opened);
    MNE_COMPARE(device.lastError().code(), StreamErrorCode::DeviceNotFound);
    MNE_COMPARE(device.lastError().context(), std::string_view("serial 42"));
    MNE_VERIFY(device.stop().ok());
    MNE_COMPARE(calls.stops, 0);
}

//=============================================================================================================

void TestAcquisitionDevice::testDeviceReportedError()
{
    Calls calls;
    auto* fake = new FakeBackend(calls);
    AcquisitionDevice device{std::unique_ptr<DeviceBackend>(fake)};
    MNE_VERIFY(device.start().ok());
    std::thread worker([fake] {
        fake->fail(StreamError(StreamErrorCode::DeviceIo, "cable"));
        fake->fail(StreamError(StreamErrorCode::Internal));
    });
    worker.join();
    MNE_COMPARE(device.state(), DeviceState::Failed);
    MNE_COMPARE(device.lastError().code(), StreamErrorCode::DeviceIo);
    MNE_COMPARE(device.lastError().context(), std::string_view("cable"));
    MNE_COMPARE(device.start().code(), StreamErrorCode::InvalidState);
    MNE_COMPARE(device.stop().code(), StreamErrorCode::DeviceIo);
    MNE_COMPARE(calls.stops, 1);
    device.close();
    MNE_COMPARE(calls.closes, 1);
    MNE_COMPARE(device.state(), DeviceState::Closed);
}

//=============================================================================================================

void TestAcquisitionDevice::testDeviceOutputStream()
{
    Calls calls;
    auto* fake = new FakeBackend(calls);
    AcquisitionDevice device{std::unique_ptr<DeviceBackend>(fake)};
    SampleStream out = device.findStream("out");
    MNE_COMPARE(out.direction(), StreamDirection::Output);
    auto writer = out.writer();
    MNE_VERIFY(writer);
    MNE_COMPARE(out.writer().error().code(), StreamErrorCode::WriterInUse);

    auto view = writer->beginWrite(3, 1s);
    MNE_VERIFY(view);
    const float values[3] = {1.0F, 2.0F, 3.0F};
    for (std::size_t i = 0; i < 3; ++i) {
        std::memcpy(view->part(0).at(0, i), &values[i], sizeof(float));
    }
    writer->commit(3);

    auto played = fake->deviceSide->acquire(3, 1s);
    MNE_VERIFY(played);
    MNE_COMPARE(played->sampleCount(), std::size_t(3));
    std::vector<float> got;
    for (std::size_t p = 0; p < played->partCount(); ++p) {
        for (std::size_t i = 0; i < played->part(p).samples; ++i) {
            float v = 0.0F;
            std::memcpy(&v, played->part(p).at(0, i), sizeof(v));
            got.push_back(v);
        }
    }
    MNE_COMPARE(got, (std::vector<float>{1.0F, 2.0F, 3.0F}));
    MNE_VERIFY(fake->deviceSide->release(*played).ok());
}

//=============================================================================================================

void TestAcquisitionDevice::testDeviceStreamsLookup()
{
    Calls calls;
    AcquisitionDevice device{std::unique_ptr<DeviceBackend>(new FakeBackend(calls))};
    MNE_COMPARE(device.streams().size(), std::size_t(2));
    MNE_COMPARE(device.stream(0).info()->name, std::string("in"));
    MNE_COMPARE(device.stream(1).info()->name, std::string("out"));
    MNE_VERIFY(!device.stream(2).isValid());
    MNE_VERIFY(device.findStream("in").isValid());
    MNE_VERIFY(!device.findStream("none").isValid());
    MNE_VERIFY(device.measureImpedances().error() == StreamErrorCode::NotSupported); // the DeviceBackend default

    AcquisitionDevice empty;
    MNE_COMPARE(empty.state(), DeviceState::Closed);
    MNE_VERIFY(empty.streams().empty());
    MNE_COMPARE(empty.start().code(), StreamErrorCode::InvalidState);
    MNE_VERIFY(empty.stop().ok());
    MNE_VERIFY(empty.lastError().ok());
    empty.close();
    MNE_VERIFY(empty.description().backend.empty());
    MNE_VERIFY(empty.stats().streams.empty());
}

//=============================================================================================================

void TestAcquisitionDevice::testDeviceMove()
{
    Calls calls;
    auto* fake = new FakeBackend(calls);
    AcquisitionDevice a{std::unique_ptr<DeviceBackend>(fake)};
    MNE_VERIFY(a.start().ok());
    AcquisitionDevice b = std::move(a);
    MNE_COMPARE(b.state(), DeviceState::Running);
    AcquisitionDevice c{std::unique_ptr<DeviceBackend>(new FakeBackend(calls))};
    c = std::move(b);
    MNE_COMPARE(c.state(), DeviceState::Running);
    MNE_COMPARE(calls.stops, 0);
    c.close();
    MNE_COMPARE(calls.stops, 1);
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticDefaults()
{
    auto device = AcquisitionDevice::open("synthetic://");
    MNE_VERIFY(device);
    const DeviceDescription description = device->description();
    MNE_COMPARE(description.backend, std::string("synthetic"));
    MNE_VERIFY(DeviceURI::parse(description.uri));
    MNE_COMPARE(device->streams().size(), std::size_t(1));

    const auto info = device->stream().info();
    MNE_COMPARE(info->sfreq, 1000.0);
    MNE_COMPARE(info->format, SampleFormat::Float32);
    MNE_COMPARE(info->channelCount(), std::size_t(9));
    for (std::size_t c = 0; c < 8; ++c) {
        MNE_COMPARE(info->channels[c].kind, StreamChannelKind::Eeg);
        MNE_COMPARE(info->channels[c].unit, StreamUnit::Volt);
    }
    MNE_COMPARE(info->channels[8].kind, StreamChannelKind::Stim);
    MNE_COMPARE(info->channels[8].name, std::string("STI 014"));
    MNE_COMPARE(info->eventLabels.size(), std::size_t(3));
    MNE_COMPARE(info->eventLabels[1], std::string("standard"));
    MNE_COMPARE(info->eventLabels[2], std::string("target"));
    MNE_VERIFY(device->start().ok());
    device->close();
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticDeterministic()
{
    const Drained a = record("synthetic://?realtime=0&duration=3&seed=5&block=7");
    const Drained b = record("synthetic://?realtime=0&duration=3&seed=5&block=100");
    const Drained c = record("synthetic://?realtime=0&duration=3&seed=6");
    MNE_COMPARE(a.samples.size(), std::size_t(3000 * 9));
    MNE_VERIFY(a.samples == b.samples);
    MNE_COMPARE(a.events.size(), b.events.size());
    for (std::size_t i = 0; i < a.events.size(); ++i) {
        MNE_COMPARE(a.events[i].sample, b.events[i].sample);
        MNE_COMPARE(a.events[i].code, b.events[i].code);
    }
    MNE_VERIFY(a.samples != c.samples);
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticDurationAndEvents()
{
    const Drained d = record("synthetic://?realtime=0&duration=20&sfreq=500&interval=0.5");
    const std::size_t channels = 9;
    MNE_COMPARE(d.samples.size(), std::size_t(10000 * channels));
    MNE_COMPARE(d.lost, std::uint64_t(0));
    // Trial k starts at (k + 1) x interval plus a jitter below 10 % of the interval.
    MNE_COMPARE(d.events.size(), std::size_t(39));
    std::uint64_t previous = 0;
    for (const StreamEvent& e : d.events) {
        MNE_VERIFY(e.code == 1 || e.code == 2);
        MNE_VERIFY(e.sample > previous);
        MNE_COMPARE(e.duration, std::uint32_t(3)); // 5 ms at 500 Hz, rounded up
        previous = e.sample;
        for (std::uint64_t s = e.sample; s < e.sample + e.duration; ++s) {
            MNE_COMPARE(d.samples[s * channels + 8], static_cast<float>(e.code));
        }
        MNE_COMPARE(d.samples[(e.sample - 1) * channels + 8], 0.0F);
    }
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticNoiseAndRhythm()
{
    // Noise only: 10 uV rms, zero mean, uncorrelated between channels.
    const Drained n = record("synthetic://?realtime=no&duration=20&alpha=0&interval=0&stim=0&eeg=2");
    const std::size_t frames = n.samples.size() / 2;
    MNE_COMPARE(frames, std::size_t(20000));
    double sum = 0.0, sq = 0.0, cross = 0.0;
    for (std::size_t s = 0; s < frames; ++s) {
        sum += n.samples[2 * s];
        sq += n.samples[2 * s] * n.samples[2 * s];
        cross += n.samples[2 * s] * n.samples[2 * s + 1];
    }
    const double mean = sum / static_cast<double>(frames);
    const double rms = std::sqrt(sq / static_cast<double>(frames));
    MNE_VERIFY(std::abs(mean) < 0.3e-6);
    MNE_VERIFY(std::abs(rms - 10e-6) < 0.3e-6);
    MNE_VERIFY(std::abs(cross / static_cast<double>(frames)) < 0.03 * 1e-10);

    // Rhythm only: 8 uV at about the requested frequency; its phase drifts, so 10 Hz stays within the alpha band.
    const Drained r = record("synthetic://?realtime=0&duration=2&noise=0&interval=0&stim=0&eeg=1&alpha=10");
    const auto peak = std::max_element(r.samples.begin(), r.samples.end(),
                                       [](float a, float b) { return std::abs(a) < std::abs(b); });
    MNE_VERIFY(std::abs(std::abs(*peak) - 8e-6F) < 0.05e-6F);
    int crossings = 0;
    for (std::size_t s = 1; s < r.samples.size(); ++s) {
        crossings += (r.samples[s - 1] < 0.0F) != (r.samples[s] < 0.0F) ? 1 : 0;
    }
    MNE_VERIFY2(crossings >= 32 && crossings <= 48, std::format("{}", crossings));

    // The drift decorrelates the rhythm from the stimuli: averaging over trials removes it, even with an
    // interval of exactly six cycles.
    const Drained locked = record("synthetic://?realtime=0&duration=200&sfreq=100&noise=0&evoked=0&eeg=1&stim=0"
                                  "&interval=0.6&targets=0");
    double residual = 0.0;
    int lags = 0;
    for (int lag = 0; lag < 60; ++lag) {
        const double m = windowMean(locked, 1, 0, 100.0, 1, lag / 100.0, (lag + 1) / 100.0);
        residual += m * m;
        ++lags;
    }
    residual = std::sqrt(residual / lags);
    MNE_VERIFY2(residual < 1.5e-6, std::format("{}", residual));
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticOddballResponses()
{
    // 400 non-overlapping trials, sampled at 100 Hz so the session fits the ring and no sample is lost. Standards: N100 (-5 uV) and P200 (+4 uV); targets add a P300 (+8 uV at
    // 350 ms). Channel weights follow cos(pi c / n): +1 on the first channel, mirrored on the last.
    const double sfreq = 100.0;
    const Drained d = record("synthetic://?realtime=0&duration=401&sfreq=100&interval=1&seed=3");
    const std::size_t channels = 9;
    MNE_COMPARE(d.lost, std::uint64_t(0));
    std::size_t targets = 0;
    for (const StreamEvent& e : d.events) {
        targets += e.code == 2 ? 1U : 0U;
    }
    const double share = static_cast<double>(targets) / static_cast<double>(d.events.size());
    MNE_VERIFY(share > 0.14 && share < 0.26);

    const double n100 = windowMean(d, channels, 0, sfreq, 1, 0.090, 0.110);
    const double p200 = windowMean(d, channels, 0, sfreq, 1, 0.190, 0.210);
    const double baseline = windowMean(d, channels, 0, sfreq, 1, -0.2, 0.0);
    const double p300Standard = windowMean(d, channels, 0, sfreq, 1, 0.330, 0.370);
    const double p300Target = windowMean(d, channels, 0, sfreq, 2, 0.330, 0.370);
    MNE_VERIFY2(n100 < -3.5e-6, std::format("{}", n100));
    MNE_VERIFY2(p200 > 2.5e-6, std::format("{}", p200));
    MNE_VERIFY2(std::abs(baseline) < 1e-6, std::format("{}", baseline));
    MNE_VERIFY2(p300Target - p300Standard > 6e-6, std::format("{}", p300Target - p300Standard));
    // The last channel sees the mirrored response.
    MNE_VERIFY(windowMean(d, channels, 7, sfreq, 2, 0.330, 0.370) < -4e-6);
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticMeg()
{
    auto device = AcquisitionDevice::open("synthetic://?eeg=0&meg=4&stim=off&realtime=false&duration=1&interval=0&alpha=0");
    MNE_VERIFY(device);
    const auto info = device->stream().info();
    MNE_COMPARE(info->channelCount(), std::size_t(4));
    MNE_COMPARE(info->channels[0].kind, StreamChannelKind::Meg);
    MNE_COMPARE(info->channels[0].unit, StreamUnit::Tesla);
    MNE_COMPARE(info->channels[0].name, std::string("MEG 001"));
    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(device->start().ok());
    const Drained d = drain(*reader);
    double sq = 0.0;
    for (float v : d.samples) {
        sq += static_cast<double>(v) * v;
    }
    const double rms = std::sqrt(sq / static_cast<double>(d.samples.size()));
    MNE_VERIFY2(std::abs(rms - 200e-15) < 15e-15, std::format("{}", rms));
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticRealtimePacing()
{
    auto device = AcquisitionDevice::open("synthetic://?sfreq=1000&realtime=on&stim=yes");
    MNE_VERIFY(device);
    const auto start = std::chrono::steady_clock::now();
    MNE_VERIFY(device->start().ok());
    std::this_thread::sleep_for(300ms);
    const std::uint64_t committed = device->stats().streams[0].committed;
    const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    MNE_VERIFY(device->stop().ok());
    // Paced by the clock: never ahead of real time by more than one block, and not stalled.
    MNE_VERIFY2(committed <= static_cast<std::uint64_t>(elapsedMs + 10), std::format("{}", committed));
    MNE_VERIFY2(committed >= 100, std::format("{}", committed));
    MNE_COMPARE(committed % 10, std::uint64_t(0));

    // The clock model places sample 0 on the UTC axis, so a recording gets its measurement date.
    const ClockModel clock = device->stream().clock();
    const auto utcNow = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
    const std::int64_t sample0Utc = clock.physicalNs(0) + clock.utcOffsetNs;
    MNE_VERIFY2(std::llabs(utcNow - sample0Utc) < 60'000'000'000LL, std::format("{}", sample0Utc));

    // speed=20 replays twenty times faster than real time.
    auto fast = AcquisitionDevice::open("synthetic://?sfreq=1000&speed=20");
    MNE_VERIFY(fast);
    const auto fastStart = std::chrono::steady_clock::now();
    MNE_VERIFY(fast->start().ok());
    std::this_thread::sleep_for(200ms);
    const std::uint64_t fastCommitted = fast->stats().streams[0].committed;
    const auto fastMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - fastStart).count();
    MNE_VERIFY(fast->stop().ok());
    MNE_VERIFY2(fastCommitted <= static_cast<std::uint64_t>(20 * fastMs + 10), std::format("{}", fastCommitted));
    MNE_VERIFY2(fastCommitted >= 1000, std::format("{}", fastCommitted));
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticStopRestart()
{
    auto device = AcquisitionDevice::open("synthetic://?sfreq=2000&seed=9");
    MNE_VERIFY(device);
    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(device->start().ok());
    std::this_thread::sleep_for(50ms);
    MNE_VERIFY(device->stop().ok());
    const std::uint64_t first = device->stats().streams[0].committed;
    MNE_VERIFY(device->start().ok());
    // Wait for samples after the restart rather than a fixed time: a loaded CI runner may not schedule the backend.
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (device->stats().streams[0].committed < first + 100 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(5ms);
    }
    device->close();

    // The restarted device continues the same signal: identical to an uninterrupted run.
    const Drained resumed = drain(*reader);
    MNE_COMPARE(resumed.lost, std::uint64_t(0));
    const std::size_t frames = resumed.samples.size() / 9;
    MNE_VERIFY(frames > first);
    const Drained reference = record("synthetic://?sfreq=2000&seed=9&realtime=0&duration=" +
                                     std::to_string(static_cast<double>(frames) / 2000.0));
    MNE_VERIFY(reference.samples.size() >= resumed.samples.size());
    MNE_VERIFY(std::equal(resumed.samples.begin(), resumed.samples.end(), reference.samples.begin()));
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticRestartClock()
{
    // One gating reader holds the producer at a reproducible block boundary
    // between optical samples. No wall-clock sleep selects the restart sample.
    auto device = AcquisitionDevice::open("synthetic://?eeg=1&sfreq=1000&fnirs=1&fnirs_sfreq=7&block=127&realtime=0");
    MNE_VERIFY(device);
    StreamReaderOptions gating;
    gating.gating = true;
    const auto primary = device->stream(0);
    const auto optical = device->stream(1);
    auto hold = primary.reader(StreamReader::ReadMode::Lossless, gating);
    MNE_VERIFY(hold && device->start().ok());
    MNE_TRY_VERIFY_WITH_TIMEOUT(primary.stats().writerWaits > 0, 10000);
    MNE_VERIFY(device->stop().ok());
    const auto eegSample = primary.stats().committed;
    const auto opticalSample = optical.stats().committed;
    MNE_VERIFY(eegSample > 0 && eegSample % 1000 != 0);
    MNE_COMPARE(opticalSample, (7 * eegSample + 999) / 1000);
    MNE_VERIFY(device->start().ok());
    const auto a = primary.clock();
    const auto b = optical.clock();
    MNE_COMPARE(a.anchorSample, eegSample);
    MNE_COMPARE(b.anchorSample, opticalSample);
    MNE_COMPARE(a.physicalNs(0), b.physicalNs(0));
    MNE_COMPARE(a.utcOffsetNs, b.utcOffsetNs);
    // Closed form in integer nanoseconds, rounded to the nearest 1/7 second.
    const auto opticalNs = (opticalSample * 1'000'000'000ULL + 3) / 7;
    const auto shift = static_cast<std::int64_t>(opticalNs - eegSample * 1'000'000ULL);
    MNE_VERIFY(shift > 0 && shift <= 142'857'143);
    MNE_COMPARE(b.anchorHostNs - a.anchorHostNs, shift);
    MNE_VERIFY(device->stop().ok());
}

//=============================================================================================================

void TestAcquisitionDevice::testAmplifierProfiles()
{
    auto highDensity = AcquisitionDevice::open("synthetic://?profile=ghiamp");
    MNE_VERIFY(highDensity);
    MNE_COMPARE(highDensity->stream().info()->sfreq, 1200.0);
    MNE_COMPARE(highDensity->stream().info()->channelCount(), std::size_t(257));
    MNE_COMPARE(highDensity->stream().info()->channels[255].unit, StreamUnit::Volt);
    MNE_COMPARE(highDensity->stream().info()->channels[256].kind, StreamChannelKind::Stim);
    highDensity->close();

    for (int eeg : {8, 16, 32, 64}) {
        auto wireless = AcquisitionDevice::open(std::format("synthetic://?profile=gnautilus&eeg={}", eeg));
        MNE_VERIFY(wireless);
        MNE_COMPARE(wireless->streams().size(), std::size_t(1));
        MNE_COMPARE(wireless->stream().info()->sfreq, 250.0);
        MNE_COMPARE(wireless->stream().info()->channelCount(), static_cast<std::size_t>(eeg + 1));
    }

    const std::string uri = "synthetic://?profile=gnautilus-fnirs&eeg=32&sfreq=500&realtime=0&duration=4&seed=7&block=47";
    auto device = AcquisitionDevice::open(uri);
    MNE_VERIFY(device);
    MNE_COMPARE(device->description().backend, std::string("synthetic"));
    MNE_COMPARE(device->streams().size(), std::size_t(2));
    const auto optical = device->stream(1).info();
    MNE_COMPARE(optical->sfreq, 10.0);
    MNE_COMPARE(optical->channelCount(), std::size_t(16));
    MNE_COMPARE(device->stream(1).timebase().domain, device->stream(0).timebase().domain);
    MNE_COMPARE(device->stream(1).timebase().lock, ClockLockState::PhaseLocked);
    for (std::size_t i = 0; i < optical->channels.size(); ++i) {
        const auto& channel = optical->channels[i];
        MNE_COMPARE(channel.name, std::format("S{}_D{} {}", i / 2 + 1, i / 8 + 1, i % 2 == 0 ? "hbo" : "hbr"));
        MNE_COMPARE(channel.kind, StreamChannelKind::Fnirs);
        MNE_COMPARE(channel.unit, StreamUnit::Molar);
        MNE_VERIFY(channel.location.has_value());
        const auto& location = *channel.location;
        MNE_COMPARE(location.detector, optical->channels[(i / 8) * 8].location->detector);
        MNE_COMPARE(location.source, optical->channels[i - i % 2].location->source);
        MNE_VERIFY(i < 8 ? location.detector[0] < 0 : location.detector[0] > 0);
        double separation = 0.0;
        double radius = 0.0;
        for (std::size_t k = 0; k < 3; ++k) {
            const double delta = location.source[k] - location.detector[k];
            separation += delta * delta;
            radius += location.source[k] * location.source[k];
            MNE_COMPARE(location.position[k], (location.source[k] + location.detector[k]) / 2.0);
        }
        MNE_VERIFY(std::abs(std::sqrt(separation) - 0.030) < 1e-12);
        MNE_VERIFY(std::abs(std::sqrt(radius) - 0.090) < 1e-12);
    }
    device->close();
    const auto streams = recordAll(uri);
    MNE_COMPARE(streams.size(), std::size_t(2));
    MNE_COMPARE(streams[0].samples.size(), std::size_t(2000 * 33));
    MNE_COMPARE(streams[1].samples.size(), std::size_t(40 * 16));
    MNE_COMPARE(streams[0].lost + streams[1].lost, std::uint64_t(0));
    MNE_VERIFY(!streams[0].events.empty());
    MNE_COMPARE(streams[0].events.size(), streams[1].events.size());
    for (std::size_t e = 0; e < streams[0].events.size(); ++e) {
        const auto& trigger = streams[0].events[e];
        MNE_COMPARE(streams[1].events[e].sample, (trigger.sample + 49) / 50);
        MNE_COMPARE(streams[1].events[e].code, trigger.code);
        MNE_COMPARE(streams[0].samples[trigger.sample * 33 + 32], static_cast<float>(trigger.code));
    }
}

//=============================================================================================================

void TestAcquisitionDevice::testOpticalAmplitude()
{
    const std::string uri = "synthetic://?eeg=2&fnirs=2&fnirs_short=1&duration=20&seed=7&realtime=0&block=127";
    const auto amplitudes = uri + "&fnirs_output=amplitude";
    auto device = AcquisitionDevice::open(amplitudes);
    MNE_VERIFY(device);
    const auto info = device->stream(1).info();
    MNE_COMPARE(info->channelCount(), std::size_t(6));
    MNE_COMPARE(info->channels[0].name, std::string("S1_D1 760"));
    MNE_COMPARE(info->channels[5].name, std::string("S1_D3 850"));
    device->close();
    const auto volts = recordAll(amplitudes);
    const auto concentration = recordAll(uri);
    MNE_COMPARE(volts.size(), std::size_t(2));
    MNE_COMPARE(concentration.size(), std::size_t(2));
    MNE_COMPARE(volts[0].samples, concentration[0].samples);
    MNE_COMPARE(volts[1].samples.size(), std::size_t(1200));
    MNE_COMPARE(concentration[1].samples.size(), volts[1].samples.size());
    for (std::size_t c = 0; c < info->channelCount(); c += 2) {
        MNE_COMPARE(info->channels[c].unit, StreamUnit::Volt);
        MNE_COMPARE(info->channels[c].wavelength, 760.0);
        MNE_COMPARE(info->channels[c + 1].wavelength, 850.0);
        MNE_VERIFY(info->channels[c].location.has_value());
        const auto& loc = *info->channels[c].location;
        double squared = 0.0;
        for (std::size_t j = 0; j < 3; ++j) {
            const double delta = loc.source[j] - loc.detector[j];
            squared += delta * delta;
        }
        // Solve the two equations for HbO and HbR with the 2x2 determinant. Propagate
        // float detector rounding through the inverse instead of fitting a tolerance.
        constexpr double determinant = 586.0 * 691.32 - 1548.52 * 1058.0;
        const double divisor = determinant * 6.0 * std::sqrt(squared) * 0.2303 * 1000.0;
        const double bound = std::numeric_limits<float>::epsilon() / std::abs(divisor);
        for (std::size_t k = c; k < volts[1].samples.size(); k += 6) {
            const double a = -std::log(4.0 * volts[1].samples[k]);
            const double b = -std::log(4.0 * volts[1].samples[k + 1]);
            const double hbo = (691.32 * a - 1548.52 * b) / divisor;
            const double hbr = (586.0 * b - 1058.0 * a) / divisor;
            MNE_VERIFY(std::abs(hbo - concentration[1].samples[k]) <= bound * (691.32 + 1548.52));
            MNE_VERIFY(std::abs(hbr - concentration[1].samples[k + 1]) <= bound * (586.0 + 1058.0));
        }
    }
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticMultiRateStreams()
{
    // EEG at 1 kHz, fNIRS at 10 Hz, ECoG and ERG at 2 kHz: four streams on one clock domain.
    const std::string uri = "synthetic://?eeg=4&fnirs=3&ecog=6&erg=2&realtime=0&duration=4&seed=5&interval=0.7";
    auto device = AcquisitionDevice::open(uri);
    MNE_VERIFY(device);
    MNE_COMPARE(device->streams().size(), std::size_t(4));
    struct Expected
    {
        const char* name;
        double sfreq;
        std::size_t channels;
        StreamChannelKind kind;
        StreamUnit unit;
        std::uint64_t ticksPerSample;
        std::size_t samples;
    };
    const std::array<Expected, 4> expected = {{{"synthetic", 1000.0, 5, StreamChannelKind::Eeg, StreamUnit::Volt, 2, 4000},
                                               {"fnirs", 10.0, 6, StreamChannelKind::Fnirs, StreamUnit::Molar, 200, 40},
                                               {"ecog", 2000.0, 6, StreamChannelKind::Ecog, StreamUnit::Volt, 1, 8000},
                                               {"erg", 2000.0, 2, StreamChannelKind::Erg, StreamUnit::Volt, 1, 8000}}};
    const StreamTimebase eegClock = device->stream(0).timebase();
    MNE_VERIFY(eegClock.domain != 0);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto info = device->stream(i).info();
        MNE_COMPARE(info->name, std::string(expected[i].name));
        MNE_COMPARE(info->sfreq, expected[i].sfreq);
        MNE_COMPARE(info->channelCount(), expected[i].channels);
        MNE_COMPARE(info->channels[0].kind, expected[i].kind);
        MNE_COMPARE(info->channels[0].unit, expected[i].unit);
        const StreamTimebase clock = device->stream(i).timebase();
        MNE_COMPARE(clock.domain, eegClock.domain);
        MNE_COMPARE(clock.ticksPerSecond, std::uint64_t(2000));
        MNE_COMPARE(clock.ticksPerSample, expected[i].ticksPerSample);
        MNE_COMPARE(clock.lock, ClockLockState::PhaseLocked);
    }
    MNE_COMPARE(device->stream(1).info()->channels[0].name, std::string("S1_D1 hbo"));
    MNE_COMPARE(device->stream(1).info()->channels[5].name, std::string("S3_D3 hbr"));
    device->close();

    const std::vector<Drained> streams = recordAll(uri);
    MNE_COMPARE(streams.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        MNE_COMPARE(streams[i].lost, std::uint64_t(0));
        MNE_COMPARE(streams[i].samples.size(), expected[i].samples * expected[i].channels);
        MNE_COMPARE(streams[i].events.size(), streams[0].events.size());
    }
    MNE_VERIFY(streams[0].events.size() >= 4);

    // A trigger lands in every stream on the first sample at or after its instant on the shared clock.
    StreamTimebase from = eegClock;
    for (std::size_t i = 1; i < expected.size(); ++i) {
        StreamTimebase to = from;
        to.ticksPerSample = expected[i].ticksPerSample;
        for (std::size_t e = 0; e < streams[0].events.size(); ++e) {
            const StreamEvent& eeg = streams[0].events[e];
            const StreamEvent& other = streams[i].events[e];
            MNE_COMPARE(other.code, eeg.code);
            auto mapped = map_sample_exact(from, to, eeg.sample, 0, SampleRounding::Ceil);
            MNE_VERIFY(mapped);
            MNE_COMPARE(other.sample, *mapped);
            const auto window = map_range_exact(from, to, eeg.sample, eeg.sample + 1000); // a 1 s epoch
            MNE_VERIFY(window && window->first == other.sample);
            MNE_COMPARE(window->end - window->first, static_cast<std::uint64_t>(expected[i].sfreq));
        }
    }

    // The extra streams leave the EEG stream untouched.
    const Drained eegOnly = record("synthetic://?eeg=4&realtime=0&duration=4&seed=5&interval=0.7");
    MNE_VERIFY(eegOnly.samples == streams[0].samples);
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticCoprimeRates()
{
    // Five coprime rates give 13,175,351,239,909,455,277 ticks/s, so even
    // two seconds exceed UINT64_MAX ticks. Sample counts and relative phase
    // are independent of any other modality sharing this clock.
    const std::string base = "synthetic://?eeg=1&sfreq=65521&fnirs=1&fnirs_sfreq=997&seed=2&interval=0.25&duration=2&realtime=0&block=1024";
    const std::string others = "&ecog=1&ecog_sfreq=65519&erg=1&erg_sfreq=65497";
    const std::string all = base + others + "&fus=2&fus_depth=2&fus_sfreq=47";
    const auto recorded = recordAll(all);
    MNE_COMPARE(recorded.size(), 5u);
    constexpr std::array<std::uint64_t, 5> rates{65521, 997, 65519, 65497, 47};
    constexpr std::array<std::size_t, 5> channels{2, 2, 1, 1, 4};
    MNE_VERIFY(recorded.front().events.size() >= 5);
    for (std::size_t i = 0; i < rates.size(); ++i) {
        const auto& stream = recorded[i];
        MNE_COMPARE(stream.lost, 0ULL);
        MNE_COMPARE(stream.samples.size(), 2 * rates[i] * channels[i]);
        MNE_COMPARE(stream.events.size(), recorded.front().events.size());
        for (std::size_t k = 0; k < stream.events.size(); ++k) {
            const auto& eeg = recorded.front().events[k];
            MNE_COMPARE(stream.events[k].sample, (eeg.sample * rates[i] + rates[0] - 1) / rates[0]);
            MNE_COMPARE(stream.events[k].code, eeg.code);
        }
    }
    const auto reference = recordAll(base + others);
    MNE_COMPARE(reference.size(), 4u);
    for (std::size_t i = 0; i < reference.size(); ++i) {
        MNE_VERIFY(recorded[i].samples == reference[i].samples);
    }
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticMultiRateResponses()
{
    // Noise-free, one stimulus every 15 s, so each response stands alone and the values are exact.
    const std::vector<Drained> d = recordAll(
        "synthetic://?eeg=1&fnirs=2&ecog=10&erg=2&noise=0&alpha=0&realtime=0&duration=75&seed=3&interval=15&targets=0");
    MNE_COMPARE(d.size(), std::size_t(4));
    MNE_COMPARE(d[1].events.size(), std::size_t(4));
    for (const Drained& stream : d) {
        MNE_COMPARE(stream.lost, std::uint64_t(0));
    }

    // fNIRS, 10 Hz: HbO of pair 1 peaks about 5 s after each stimulus, the first at 0.4 uM (later ones sit on the
    // undershoot of the previous response); HbR is -0.3 x HbO.
    const auto at = [](const Drained& s, std::size_t channels, std::uint64_t sample, std::size_t ch) {
        return static_cast<double>(s.samples.at(sample * channels + ch));
    };
    for (const StreamEvent& e : d[1].events) {
        std::uint64_t peak = e.sample;
        for (std::uint64_t s = e.sample; s < e.sample + 120; ++s) {
            peak = at(d[1], 4, s, 0) > at(d[1], 4, peak, 0) ? s : peak;
        }
        MNE_VERIFY2(peak - e.sample >= 45 && peak - e.sample <= 55, std::format("{}", peak - e.sample));
        MNE_VERIFY(&e != &d[1].events.front() || std::abs(at(d[1], 4, peak, 0) - 0.4e-6) < 0.01e-6);
        MNE_VERIFY(at(d[1], 4, peak, 0) > 0.3e-6 && at(d[1], 4, peak, 0) < 0.41e-6);
        MNE_VERIFY(std::abs(at(d[1], 4, peak, 1) + 0.3 * at(d[1], 4, peak, 0)) < 1e-12);
        MNE_VERIFY(at(d[1], 4, peak, 2) < at(d[1], 4, peak, 0)); // the second pair lies off the activation
    }

    // ERG, 2 kHz: a-wave around 15 ms, b-wave around 40 ms after the flash.
    for (const StreamEvent& e : d[3].events) {
        std::uint64_t trough = e.sample;
        std::uint64_t peak = e.sample;
        for (std::uint64_t s = e.sample; s < e.sample + 200; ++s) {
            trough = at(d[3], 2, s, 0) < at(d[3], 2, trough, 0) ? s : trough;
            peak = at(d[3], 2, s, 0) > at(d[3], 2, peak, 0) ? s : peak;
        }
        MNE_VERIFY2(trough - e.sample >= 26 && trough - e.sample <= 34, std::format("{}", trough - e.sample));
        MNE_VERIFY2(peak - e.sample >= 72 && peak - e.sample <= 90, std::format("{}", peak - e.sample));
        MNE_VERIFY(at(d[3], 2, trough, 0) < -50e-6);
        MNE_VERIFY(at(d[3], 2, peak, 0) > 100e-6);
    }

    // ECoG, 2 kHz: high gamma around 150 ms on the focal contacts only; second differences remove the ERP.
    const auto highGamma = [&](std::size_t ch, std::int64_t from, std::int64_t to) {
        double energy = 0.0;
        for (const StreamEvent& e : d[2].events) {
            for (std::int64_t s = static_cast<std::int64_t>(e.sample) + from; s < static_cast<std::int64_t>(e.sample) + to; ++s) {
                const auto u = static_cast<std::uint64_t>(s);
                const double second = at(d[2], 10, u + 1, ch) - 2.0 * at(d[2], 10, u, ch) + at(d[2], 10, u - 1, ch);
                energy += second * second;
            }
        }
        return energy;
    };
    MNE_VERIFY(highGamma(3, 200, 400) > 100.0 * highGamma(3, -400, -200));
    MNE_VERIFY(highGamma(3, 200, 400) > 100.0 * highGamma(9, 200, 400));
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticTaskIntervals()
{
    // Alternating 17/16 second blocks. Count sample instants in each task
    // interval by cross multiplication, independently of the generator.
    const std::string uri = "synthetic://?eeg=1&fnirs=1&fnirs_sfreq=10&fus=2&fus_depth=2&fus_sfreq=5&design=blocks&task_block=1.0625&duration=17&realtime=0";
    for (const auto block : {37, 1000}) {
        const auto streams = recordAll(uri + "&block=" + std::to_string(block));
        MNE_COMPARE(streams.size(), 3u);
        for (const auto i : {1u, 2u}) {
            const auto rate = i == 1 ? 10u : 5u;
            const auto& events = streams[i].events;
            MNE_COMPARE(events.size(), 8u);
            for (std::size_t k = 0; k < events.size(); ++k) {
                const auto& event = events[k];
                MNE_COMPARE(event.code, 3);
                const auto left = (2 * k + 1) * 17 * rate;
                const auto right = (2 * k + 2) * 17 * rate;
                for (std::uint64_t sample = 0; sample < 17 * rate; ++sample) {
                    const bool inside = 16 * sample >= left && 16 * sample < right;
                    MNE_COMPARE(sample >= event.sample && sample < event.sample + event.duration, inside);
                }
            }
        }
    }
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticFnirsRealism()
{
    const auto at = [](const Drained& s, std::size_t channels, std::uint64_t sample, std::size_t ch) {
        return static_cast<double>(s.samples.at(sample * channels + ch));
    };
    const auto mean = [&](const Drained& s, std::size_t channels, std::size_t ch, double from, double to) {
        double sum = 0.0;
        for (auto i = static_cast<std::uint64_t>(from * 10.0); i < static_cast<std::uint64_t>(to * 10.0); ++i) {
            sum += at(s, channels, i, ch);
        }
        return sum / ((to - from) * 10.0);
    };

    // The montage: 4 long pairs at 30 mm, 2 short ones at 8 mm on detectors 5 and 6, every optode on the 9 cm head.
    const std::string blocks = "synthetic://?eeg=1&fnirs=4&fnirs_short=2&realtime=0&duration=120&seed=3&design=blocks&task_block=15";
    auto device = AcquisitionDevice::open(blocks + "&noise=0&alpha=0");
    MNE_VERIFY(device);
    const StreamInfo info = *device->streams()[1].info();
    MNE_COMPARE(info.channels.size(), std::size_t(12));
    MNE_COMPARE(info.channels[0].name, std::string("S1_D1 hbo"));
    MNE_COMPARE(info.channels[9].name, std::string("S1_D5 hbr"));
    MNE_COMPARE(info.channels[11].name, std::string("S2_D6 hbr"));
    const auto distance = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
    };
    for (std::size_t c = 0; c < info.channels.size(); ++c) {
        MNE_VERIFY(info.channels[c].location.has_value());
        const StreamChannelLocation& location = *info.channels[c].location;
        const double separation = distance(location.source, location.detector);
        MNE_VERIFY2(std::abs(separation - (c < 8 ? 0.030 : 0.008)) < 0.0005, std::format("{}", separation));
        MNE_VERIFY(std::abs(distance(location.position, {}) - 0.09) < 1e-9);
        MNE_VERIFY(std::abs(distance(location.source, {}) - 0.09) < 1e-9);
    }
    device->close();

    // Task blocks: events with code 3 at 15, 45, 75 and 105 s instead of trials; the long pairs answer the blocks, the
    // short ones carry no cortical response.
    const std::vector<Drained> quiet = recordAll(blocks + "&noise=0&alpha=0");
    MNE_COMPARE(quiet.size(), std::size_t(2));
    MNE_COMPARE(quiet[1].events.size(), std::size_t(4));
    for (std::size_t k = 0; k < quiet[1].events.size(); ++k) {
        MNE_COMPARE(quiet[1].events[k].code, std::uint32_t(3));
        MNE_COMPARE(quiet[1].events[k].sample, std::uint64_t(150 + 300 * k));
    }
    MNE_VERIFY(std::abs(mean(quiet[1], 12, 0, 0.0, 15.0)) < 1e-12);
    MNE_VERIFY(mean(quiet[1], 12, 0, 22.0, 30.0) > 0.3e-6);                                  // near the plateau late in the block
    MNE_VERIFY(mean(quiet[1], 12, 0, 40.0, 45.0) < 0.3 * mean(quiet[1], 12, 0, 22.0, 30.0)); // back after the rest
    MNE_VERIFY(mean(quiet[1], 12, 1, 22.0, 30.0) < 0.0);                                     // HbR falls
    for (std::uint64_t i = 0; i < 1200; ++i) {
        for (std::size_t c = 8; c < 12; ++c) {
            MNE_COMPARE(at(quiet[1], 12, i, c), 0.0);
        }
    }

    // Systemic physiology: the cardiac pulsation follows heart_rate, and the short channels see 1.3 x more of it.
    const std::vector<Drained> noisy = recordAll(blocks + "&noise=1&heart_rate=90");
    const auto power = [&](std::size_t ch, double hz) {
        double re = 0.0;
        double im = 0.0;
        for (std::uint64_t i = 0; i < 1200; ++i) {
            const double v = at(noisy[1], 12, i, ch) - at(quiet[1], 12, i, ch);
            re += v * std::cos(2.0 * std::numbers::pi * hz * static_cast<double>(i) / 10.0);
            im += v * std::sin(2.0 * std::numbers::pi * hz * static_cast<double>(i) / 10.0);
        }
        return re * re + im * im;
    };
    MNE_VERIFY(power(0, 1.5) > 100.0 * power(0, 1.0));
    MNE_VERIFY(std::abs(std::sqrt(power(8, 1.5) / power(0, 1.5)) - 1.3) < 0.05);

    // Motion artefacts: the same shapes on every channel with a gain per pair, HbR 0.6 x HbO.
    const std::vector<Drained> moved = recordAll(blocks + "&noise=0&alpha=0&fnirs_motion=6");
    double largest = 0.0;
    for (std::uint64_t i = 0; i < 1200; ++i) {
        const double hbo = at(moved[1], 12, i, 0) - at(quiet[1], 12, i, 0);
        const double hbr = at(moved[1], 12, i, 1) - at(quiet[1], 12, i, 1);
        const double scalp = at(moved[1], 12, i, 8);
        largest = std::max(largest, std::abs(hbo));
        MNE_VERIFY(std::abs(hbr - 0.6 * hbo) < 1e-12);
        MNE_VERIFY(std::abs(hbo) < 1e-12 || std::abs(scalp / hbo) > 0.1);
    }
    MNE_VERIFY2(largest > 1e-6, std::format("{}", largest));
    MNE_COMPARE(moved[1].events.size(), quiet[1].events.size());
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticFunctionalUltrasound()
{
    const std::string uri = "synthetic://?eeg=1&fus=24&fus_depth=16&realtime=0&duration=100&seed=3&design=blocks&task_block=10&noise=0&alpha=0";
    auto device = AcquisitionDevice::open(uri);
    MNE_VERIFY(device);
    MNE_COMPARE(device->streams().size(), std::size_t(2));
    const StreamInfo info = *device->streams()[1].info();
    MNE_COMPARE(info.name, std::string("fus"));
    MNE_COMPARE(info.sfreq, 5.0);
    MNE_COMPARE(info.geometry.kind, StreamGeometryKind::ImageFrame);
    MNE_COMPARE(info.geometry.shape[0], std::uint32_t(24));
    MNE_COMPARE(info.geometry.shape[1], std::uint32_t(16));
    MNE_COMPARE(info.channels.size(), std::size_t(24 * 16));
    device->close();

    const std::vector<Drained> d = recordAll(uri);
    MNE_COMPARE(d.size(), std::size_t(2));
    const std::size_t pixels = 24 * 16;
    MNE_COMPARE(d[1].samples.size(), std::size_t(500) * pixels);
    MNE_COMPARE(d[1].events.size(), std::size_t(5));
    MNE_COMPARE(d[1].events[0].sample, std::uint64_t(50));
    const auto frameMean = [&](std::size_t px, double from, double to) {
        double sum = 0.0;
        for (auto i = static_cast<std::size_t>(from * 5.0); i < static_cast<std::size_t>(to * 5.0); ++i) {
            sum += static_cast<double>(d[1].samples[i * pixels + px]);
        }
        return sum / ((to - from) * 5.0);
    };

    // Vessels stand out of the parenchyma; the task region (right of centre, mid depth) brightens during the blocks.
    double low = 1e9;
    double high = 0.0;
    for (std::size_t px = 0; px < pixels; ++px) {
        low = std::min(low, frameMean(px, 0.0, 10.0));
        high = std::max(high, frameMean(px, 0.0, 10.0));
    }
    MNE_VERIFY(low > 0.0);
    MNE_VERIFY2(high > 3.0 * low, std::format("{}", high / low));
    const std::size_t region = 7 * 24 + 16;
    const std::size_t corner = 0;
    const double change = frameMean(region, 15.0, 20.0) / frameMean(region, 5.0, 10.0) - 1.0;
    MNE_VERIFY2(change > 0.15, std::format("{}", change));
    MNE_VERIFY(std::abs(frameMean(corner, 15.0, 20.0) / frameMean(corner, 5.0, 10.0) - 1.0) < 0.01);
    MNE_VERIFY(frameMean(region, 26.0, 30.0) / frameMean(region, 5.0, 10.0) - 1.0 < 0.3 * change); // back at rest
}

//=============================================================================================================

/**
 * A live multi-rate session read at the real-time pace, with a stop and restart in the middle: every committed
 * sample of every stream reaches its lossless reader exactly once, and the recording is bit-identical to the same
 * session generated offline.
 */
void TestAcquisitionDevice::testRealtimeRecordingIsComplete()
{
    const std::string params = "eeg=16&fnirs=4&ecog=32&erg=2&seed=21&interval=0.5";
    auto device = AcquisitionDevice::open("synthetic://?" + params + "&speed=20");
    MNE_VERIFY(device);
    const std::size_t streamCount = device->streams().size();
    MNE_COMPARE(streamCount, std::size_t(4));

    struct Recorder
    {
        StreamReader reader;
        Drained data;
        std::uint64_t gaps = 0;
        std::uint64_t overruns = 0;
    };
    std::vector<Recorder> recorders;
    for (const SampleStream& stream : device->streams()) {
        auto reader = stream.reader(StreamReader::ReadMode::Lossless);
        MNE_VERIFY(reader);
        recorders.push_back({std::move(*reader), {}, 0, 0});
    }
    std::vector<std::thread> threads;
    threads.reserve(recorders.size());
    for (std::size_t i = 0; i < recorders.size(); ++i) {
        threads.emplace_back([&recorder = recorders[i], i] {
            std::uint64_t next = 0;
            std::uint64_t pick = i + 1;
            while (true) {
                pick = pick * 6364136223846793005ULL + 1442695040888963407ULL;
                auto view = recorder.reader.acquire(1, 5s, 1 + static_cast<std::size_t>((pick >> 33U) % 64));
                if (!view) {
                    break;
                }
                recorder.gaps += view->firstSample() != next || view->lost() != 0 ? 1U : 0U;
                for (std::size_t p = 0; p < view->partCount(); ++p) {
                    const SampleBlockReadPart& part = view->part(p);
                    for (std::size_t s = 0; s < part.samples; ++s) {
                        for (std::size_t c = 0; c < view->channelCount(); ++c) {
                            float v = 0.0F;
                            std::memcpy(&v, part.at(c, s), sizeof(v));
                            recorder.data.samples.push_back(v);
                        }
                    }
                }
                for (std::size_t e = 0; e < view->events().size(); ++e) {
                    recorder.data.events.push_back(view->events()[e]);
                }
                next = view->firstSample() + view->sampleCount();
                recorder.overruns += recorder.reader.release(*view).ok() ? 0U : 1U;
            }
        });
    }

    MNE_VERIFY(device->start().ok());
    std::this_thread::sleep_for(300ms);
    MNE_VERIFY(device->stop().ok());
    std::this_thread::sleep_for(50ms);
    MNE_VERIFY(device->start().ok());
    std::this_thread::sleep_for(500ms);
    const DeviceStats stats = device->stats();
    device->close();
    for (auto& thread : threads) {
        thread.join();
    }

    // Streams outlive the closed device through their readers.
    const std::uint64_t eegSamples = recorders[0].reader.stream().stats().committed;
    MNE_VERIFY2(eegSamples >= 10000, std::format("{}", eegSamples)); // about 16 s of session at speed 20
    const std::vector<Drained> offline =
        recordAll("synthetic://?" + params + "&realtime=0&duration=" + std::to_string(static_cast<double>(eegSamples) / 1000.0));
    MNE_COMPARE(offline.size(), streamCount);
    for (std::size_t i = 0; i < streamCount; ++i) {
        const Recorder& r = recorders[i];
        const StreamReaderStats readerStats = r.reader.stats();
        const SampleStream stream = r.reader.stream();
        const std::uint64_t committed = stream.stats().committed;
        MNE_COMPARE(r.gaps, std::uint64_t(0));
        MNE_COMPARE(r.overruns, std::uint64_t(0));
        MNE_COMPARE(readerStats.lost, std::uint64_t(0));
        MNE_COMPARE(readerStats.eventsLost, std::uint64_t(0));
        MNE_COMPARE(readerStats.delivered, committed);
        MNE_VERIFY(stats.streams[i].committed <= committed);
        MNE_COMPARE(r.data.samples.size(), committed * stream.info()->channelCount());
        MNE_VERIFY2(r.data.samples == offline[i].samples, stream.info()->name.c_str());
        MNE_COMPARE(r.data.events.size(), offline[i].events.size());
        for (std::size_t e = 0; e < r.data.events.size(); ++e) {
            MNE_COMPARE(r.data.events[e].sample, offline[i].events[e].sample);
            MNE_COMPARE(r.data.events[e].code, offline[i].events[e].code);
        }
    }
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticInvalidParameters_data()
{
    mne::test::add_column<std::string>("uri");
    mne::test::add_column<std::string>("key");
    mne::test::new_row("no channels") << "synthetic://?eeg=0&meg=0&stim=0" << "eeg";
    mne::test::new_row("negative count") << "synthetic://?eeg=-1" << "eeg";
    mne::test::new_row("not a number") << "synthetic://?sfreq=fast" << "sfreq";
    mne::test::new_row("zero rate") << "synthetic://?sfreq=0" << "sfreq";
    mne::test::new_row("trailing text") << "synthetic://?sfreq=1000Hz" << "sfreq";
    mne::test::new_row("bool") << "synthetic://?realtime=maybe" << "realtime";
    mne::test::new_row("speed") << "synthetic://?speed=0" << "speed";
    mne::test::new_row("negative interval") << "synthetic://?interval=-1" << "interval";
    mne::test::new_row("block zero") << "synthetic://?block=0" << "block";
    mne::test::new_row("target share") << "synthetic://?targets=1.5" << "targets";
    mne::test::new_row("target") << "synthetic://host" << "host";
    mne::test::new_row("alpha above Nyquist") << "synthetic://?sfreq=100&alpha=50" << "alpha";
    mne::test::new_row("interval below two pulses") << "synthetic://?interval=0.005" << "interval";
    mne::test::new_row("fNIRS below cardiac Nyquist") << "synthetic://?fnirs=2&fnirs_sfreq=2" << "fnirs_sfreq";
    mne::test::new_row("fractional fNIRS rate") << "synthetic://?fnirs=2&fnirs_sfreq=7.8125" << "fnirs_sfreq";
    mne::test::new_row("fNIRS below a fast pulse") << "synthetic://?fnirs=2&fnirs_sfreq=4&heart_rate=150" << "fnirs_sfreq";
    mne::test::new_row("unknown optical output") << "synthetic://?fnirs=1&fnirs_output=unknown" << "fnirs_output";
    mne::test::new_row("no optical pairs") << "synthetic://?fnirs_output=amplitude" << "fnirs_output";
    mne::test::new_row("unknown profile") << "synthetic://?profile=unsupported" << "profile";
    mne::test::new_row("too many EEG inputs") << "synthetic://?profile=ghiamp&eeg=257" << "256";
    mne::test::new_row("high density rate") << "synthetic://?profile=ghiamp&sfreq=38401" << "38400";
    mne::test::new_row("wireless count") << "synthetic://?profile=gnautilus&eeg=24" << "eeg=";
    mne::test::new_row("wireless rate") << "synthetic://?profile=gnautilus&eeg=64&sfreq=500" << "sfreq=";
    mne::test::new_row("wireless optical rate") << "synthetic://?profile=gnautilus-fnirs&fnirs_sfreq=20" << "fnirs_sfreq";
    mne::test::new_row("wireless optical probes") << "synthetic://?profile=gnautilus-fnirs&fnirs=6" << "fnirs=";
    mne::test::new_row("profile modality conflict") << "synthetic://?profile=gnautilus&fnirs=8" << "generic";
    mne::test::new_row("unknown design") << "synthetic://?fnirs=2&design=mixed" << "design";
    mne::test::new_row("short task block") << "synthetic://?fnirs=2&design=blocks&task_block=0.5" << "task_block";
    mne::test::new_row("clock rate overflow") << "synthetic://?sfreq=999983&fnirs=1&fnirs_sfreq=997&ecog=1&ecog_sfreq=999979&erg=1&erg_sfreq=999961" << "erg_sfreq";
    mne::test::new_row("fUS too deep") << "synthetic://?fus=8&fus_depth=1000" << "fus_depth";
    mne::test::new_row("fractional EEG rate with ECoG") << "synthetic://?sfreq=512.5&ecog=4" << "sfreq";
    mne::test::new_row("ECoG below high gamma") << "synthetic://?ecog=4&ecog_sfreq=200" << "ecog_sfreq";
    mne::test::new_row("ERG below oscillatory potentials") << "synthetic://?erg=2&erg_sfreq=250" << "erg_sfreq";
    mne::test::new_row("negative ERG count") << "synthetic://?erg=-2" << "erg";
}

void TestAcquisitionDevice::testSyntheticInvalidParameters()
{
    MNE_FETCH(std::string, uri);
    MNE_FETCH(std::string, key);
    auto device = AcquisitionDevice::open(uri);
    MNE_VERIFY(!device);
    MNE_COMPARE(device.error().code(), StreamErrorCode::InvalidParameter);
    MNE_VERIFY2(device.error().context().find(key) != std::string_view::npos,
                std::string(device.error().context()).c_str());
}

//=============================================================================================================


//=============================================================================================================

void TestAcquisitionDevice::testBackpressureReplayIsLossless()
{
    // Generated far faster than the slow readers consume; only the producer waiting keeps every sample.
    const std::string uri = "synthetic://?eeg=4&fnirs=2&ecog=6&erg=2&realtime=0&duration=150&seed=5&interval=0.5";
    auto device = AcquisitionDevice::open(uri);
    MNE_VERIFY(device);
    auto lossy = device->stream(0).reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(lossy && device->start().ok());
    MNE_TRY_COMPARE_WITH_TIMEOUT(lossy->stream().stats().committed, std::uint64_t(150000), 30000);
    const std::uint64_t capacity = lossy->stream().stats().capacitySamples;
    MNE_COMPARE(drain(*lossy).lost, std::uint64_t(150000) - capacity);
    device->close();

    // Readers that start only once the producer is held up by a full ring.
    auto device2 = AcquisitionDevice::open(uri);
    MNE_VERIFY(device2);
    StreamReaderOptions gating;
    gating.gating = true;
    std::vector<StreamReader> readers;
    for (const SampleStream& stream : device2->streams()) {
        auto reader = stream.reader(StreamReader::ReadMode::Lossless, gating);
        MNE_VERIFY(reader);
        readers.push_back(std::move(*reader));
    }
    MNE_VERIFY(device2->start().ok());
    auto waits = [&readers] {
        std::uint64_t n = 0;
        for (const StreamReader& r : readers) {
            n += r.stream().stats().writerWaits;
        }
        return n;
    };
    MNE_TRY_VERIFY_WITH_TIMEOUT(waits() > 0, 10000);
    std::vector<Drained> slow(readers.size());
    std::vector<std::thread> threads;
    threads.reserve(readers.size());
    for (std::size_t i = 0; i < readers.size(); ++i) {
        threads.emplace_back([&slow, &readers, i] { slow[i] = drain(readers[i], 512); });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    const std::vector<Drained> fast = recordAll(uri);
    MNE_COMPARE(slow.size(), std::size_t(4));
    MNE_COMPARE(fast.size(), std::size_t(4));
    MNE_COMPARE(slow[0].samples.size(), std::size_t(150000 * 5)); // 4 EEG + STI 014
    for (std::size_t i = 0; i < slow.size(); ++i) {
        MNE_COMPARE(slow[i].lost, std::uint64_t(0));
        MNE_COMPARE(fast[i].lost, std::uint64_t(0));
        MNE_VERIFY(!slow[i].samples.empty() && !slow[i].events.empty());
        MNE_VERIFY(slow[i].samples == fast[i].samples);
        MNE_COMPARE(slow[i].events.size(), fast[i].events.size());
    }

    // A gating reader that never reads holds the session, and stop() still ends the wait.
    auto held = AcquisitionDevice::open(uri);
    MNE_VERIFY(held);
    auto idle = held->stream(0).reader(StreamReader::ReadMode::Lossless, gating);
    MNE_VERIFY(idle && held->start().ok());
    const std::size_t filled = idle->stream().stats().capacitySamples / 10 * 10; // whole 10-sample blocks
    MNE_TRY_COMPARE_WITH_TIMEOUT(idle->available(), filled, 10000);
    std::this_thread::sleep_for(50ms);
    MNE_COMPARE(idle->available(), filled);
    MNE_VERIFY(held->stop().ok());
    MNE_COMPARE(idle->available(), filled);
    MNE_COMPARE(idle->stats().lost, std::uint64_t(0));
}

//=============================================================================================================

void TestAcquisitionDevice::testImpedances()
{
    const std::string uri = "synthetic://?eeg=6&meg=2&ecog=3&erg=2&fnirs=1&seed=4";
    auto device = AcquisitionDevice::open(uri);
    MNE_VERIFY(device);
    auto z = device->measureImpedances(1s);
    MNE_VERIFY(z);
    // Electrodes only (6 EEG, 3 ECoG, 2 ERG), in stream and channel order, each in the range of its kind.
    MNE_COMPARE(z->size(), std::size_t(11));
    std::size_t previous = 0;
    for (std::size_t i = 0; i < z->size(); ++i) {
        const ElectrodeImpedance& e = (*z)[i];
        const StreamChannelKind kind = device->stream(e.stream).info()->channels[e.channel].kind;
        const auto [lo, hi] = kind == StreamChannelKind::Eeg ? std::pair{2e3, 20e3}
            : kind == StreamChannelKind::Ecog                ? std::pair{1e3, 5e3}
                                                             : std::pair{5e3, 15e3};
        MNE_VERIFY(kind == StreamChannelKind::Eeg || kind == StreamChannelKind::Ecog || kind == StreamChannelKind::Erg);
        MNE_VERIFY(e.ohms >= lo && e.ohms < hi);
        const std::size_t key = e.stream * 1000 + e.channel;
        MNE_VERIFY(i == 0 || key > previous);
        previous = key;
    }
    // Seeded: the same electrodes give the same values, another seed others.
    auto same = AcquisitionDevice::open(uri)->measureImpedances();
    auto other = AcquisitionDevice::open("synthetic://?eeg=6&meg=2&ecog=3&erg=2&fnirs=1&seed=5")->measureImpedances();
    MNE_VERIFY(same && other);
    MNE_COMPARE((*same)[0].ohms, (*z)[0].ohms);
    MNE_VERIFY((*other)[0].ohms != (*z)[0].ohms);

    // Not while running; again once stopped; never after close.
    auto reader = device->stream().reader(StreamReader::ReadMode::Latest);
    MNE_VERIFY(device->start().ok());
    MNE_VERIFY(device->measureImpedances().error() == StreamErrorCode::InvalidState);
    MNE_VERIFY(device->stop().ok());
    MNE_VERIFY(device->measureImpedances());
    device->close();
    MNE_VERIFY(device->measureImpedances().error() == StreamErrorCode::InvalidState);
    MNE_VERIFY(AcquisitionDevice().measureImpedances().error() == StreamErrorCode::InvalidState);
}

//=============================================================================================================

//=============================================================================================================

void TestAcquisitionDevice::testControlQueueUnderContention()
{
    // Four producers race a consumer through a small queue: nothing is lost unaccounted, nothing duplicated, and
    // every producer's records arrive in the order it pushed them.
    struct Record
    {
        std::uint32_t producer = 0;
        std::uint32_t index = 0;
    };
    detail::ControlQueue<Record, 16> queue;
    constexpr std::uint32_t kProducers = 4;
    constexpr std::uint32_t kEach = 20000;
    std::atomic<std::uint32_t> pushed{0};
    std::vector<std::thread> producers;
    producers.reserve(kProducers);
    for (std::uint32_t p = 0; p < kProducers; ++p) {
        producers.emplace_back([&queue, &pushed, p] {
            for (std::uint32_t i = 0; i < kEach; ++i) {
                if (queue.push({p, i})) {
                    pushed.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    std::array<std::int64_t, kProducers> last{-1, -1, -1, -1};
    std::uint64_t popped = 0;
    bool ordered = true;
    const auto drainQueue = [&] {
        Record r;
        while (queue.pop(r)) {
            ordered = ordered && static_cast<std::int64_t>(r.index) > last[r.producer];
            last[r.producer] = r.index;
            ++popped;
        }
    };
    while (popped + queue.dropped() < std::uint64_t(kProducers) * kEach) {
        drainQueue();
        if (std::all_of(producers.begin(), producers.end(), [](const std::thread& t) { return !t.joinable(); })) {
            break;
        }
        if (pushed.load() + queue.dropped() == std::uint64_t(kProducers) * kEach) {
            break;
        }
    }
    for (std::thread& t : producers) {
        t.join();
    }
    drainQueue();
    MNE_VERIFY(ordered);
    MNE_COMPARE(popped, std::uint64_t(pushed.load()));
    MNE_COMPARE(popped + queue.dropped(), std::uint64_t(kProducers) * kEach);
}

//=============================================================================================================

void TestAcquisitionDevice::testControlsAreChecked()
{
    auto device = AcquisitionDevice::open("synthetic://?realtime=1&seed=1");
    MNE_VERIFY(device);
    MNE_VERIFY(isError(device->read("nothing").error(), StreamErrorCode::InvalidParameter, "no control nothing"));
    const std::string_view wrongValue = "gain: the value has the wrong type or is out of range";
    MNE_VERIFY(isError(device->write("gain", ControlValue(std::string("2"))), StreamErrorCode::InvalidParameter, wrongValue));
    MNE_VERIFY(isError(device->write("gain", ControlValue(-1.0)), StreamErrorCode::InvalidParameter, wrongValue));
    MNE_VERIFY(isError(device->write("gain", ControlValue(std::nan(""))), StreamErrorCode::InvalidParameter, wrongValue));
    MNE_VERIFY(isError(device->write("samples", ControlValue(std::int64_t(1))), StreamErrorCode::InvalidParameter,
                       "samples cannot be set")); // status
    MNE_VERIFY(isError(device->write("nothing", ControlValue(1.0)), StreamErrorCode::InvalidParameter, "no control nothing"));
    MNE_VERIFY(isError(device->read("inject_event").error(), StreamErrorCode::InvalidParameter,
                       "inject_event is a command; invoke it"));
    const std::array<ControlValue, 1> code{ControlValue(std::int64_t(7))};
    MNE_VERIFY(isError(device->invoke("inject_event", code).error(), StreamErrorCode::InvalidState,
                       "inject_event cannot run in this state")); // only while running
    MNE_VERIFY(isError(device->invoke("inject_event").error(), StreamErrorCode::InvalidParameter,
                       "inject_event takes 1 arguments"));
    const std::array<ControlValue, 1> zero{ControlValue(std::int64_t(0))};
    MNE_VERIFY(isError(device->invoke("inject_event", zero).error(), StreamErrorCode::InvalidParameter,
                       "inject_event: argument 1 has the wrong type or is out of range")); // codes start at 1
    MNE_VERIFY(isError(device->invoke("nothing").error(), StreamErrorCode::InvalidParameter, "no control nothing"));
    MNE_VERIFY(isError(device->invoke("gain").error(), StreamErrorCode::InvalidParameter, "gain is not a command"));
    MNE_VERIFY(device->write("gain", ControlValue(std::int64_t(3))).ok()); // an integer is a valid number
    MNE_COMPARE(std::get<double>(*device->read("gain")), 3.0);
    device->close();
    MNE_VERIFY(device->controls().size() == 4); // the description outlives the backend
    MNE_VERIFY(isError(device->write("gain", ControlValue(1.0)), StreamErrorCode::InvalidState, "gain cannot be set in this state"));
    MNE_COMPARE(device->read("gain").error().code(), StreamErrorCode::InvalidState);
    MNE_VERIFY(isError(device->invoke("inject_event", code).error(), StreamErrorCode::InvalidState,
                       "inject_event cannot run in this state"));
}

//=============================================================================================================

void TestAcquisitionDevice::testBackendControlDefaults()
{
    // A control that the backend lists but does not implement reaches the DeviceBackend defaults.
    AcquisitionDevice device{std::make_unique<ControlsOnlyBackend>()};
    MNE_COMPARE(device.controls().size(), std::size_t(2));
    MNE_COMPARE(device.read("level").error().code(), StreamErrorCode::NotSupported);
    MNE_COMPARE(device.write("level", ControlValue(1.0)).code(), StreamErrorCode::NotSupported);
    MNE_COMPARE(device.invoke("ping").error().code(), StreamErrorCode::NotSupported);
    MNE_VERIFY(device.measureImpedances().error() == StreamErrorCode::NotSupported);
    MNE_VERIFY(device.start().ok());
    MNE_COMPARE(device.invoke("ping").error().code(), StreamErrorCode::NotSupported);
    MNE_VERIFY(device.stop().ok());
}

//=============================================================================================================

void TestAcquisitionDevice::testCommandTimeout()
{
    // One block of 100 s: after the first block the producer serves the next command only 100 s later.
    auto device = AcquisitionDevice::open("synthetic://?realtime=1&block=100000&eeg=1&seed=1");
    MNE_VERIFY(device);
    MNE_VERIFY(device->start().ok());
    const std::array<ControlValue, 1> code{ControlValue(std::int64_t(3))};
    StreamExpected<ControlValue> result = ControlValue();
    for (int attempt = 0; attempt < 2 && result; ++attempt) {
        result = device->invoke("inject_event", code, 20ms); // the first may still meet the first block
    }
    MNE_VERIFY(!result);
    MNE_VERIFY(isError(result.error(), StreamErrorCode::Timeout, "the command did not run within the timeout"));
    MNE_VERIFY(device->stop().ok());
}

//=============================================================================================================

void TestAcquisitionDevice::testSyntheticControls()
{
    // The reference: the same seeded session without any control.
    const std::string session = "synthetic://?duration=2&seed=9&interval=0&eeg=4";
    const Drained reference = record(session + "&realtime=0");
    MNE_COMPARE(reference.samples.size(), std::size_t(2000 * 5));

    auto device = AcquisitionDevice::open(session + "&realtime=1&speed=4");
    MNE_VERIFY(device);
    std::vector<std::string> ids;
    for (const DeviceControlInfo& info : device->controls()) {
        ids.push_back(info.id);
    }
    MNE_COMPARE(ids, (std::vector<std::string>{"gain", "inject_event", "refresh_info", "samples"}));
    const auto versionBefore = device->stream().info()->version;

    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(reader);
    MNE_VERIFY(device->start().ok());
    std::this_thread::sleep_for(100ms); // a few blocks into the session
    MNE_VERIFY(device->write("gain", ControlValue(2.0)).ok());
    const std::array<ControlValue, 1> code{ControlValue(std::int64_t(7))};
    const auto injected = device->invoke("inject_event", code, 5s);
    MNE_VERIFY2(injected, injected ? "" : injected.error().text().c_str());
    const auto version = device->invoke("refresh_info", {}, 5s);
    MNE_VERIFY(version);
    const Drained d = drain(*reader);
    MNE_COMPARE(d.samples.size(), reference.samples.size());

    std::vector<DeviceControlEvent> events(64);
    events.resize(device->pollControlEvents(events));
    MNE_COMPARE(device->droppedControlEvents(), std::uint64_t(0));
    std::uint64_t gainFrom = DeviceControlEvent::kNoSample;
    bool injectDone = false;
    bool refreshed = false;
    std::int64_t lastStatus = -1;
    for (const DeviceControlEvent& e : events) {
        if (e.kind == DeviceControlEventKind::ValueChanged && e.control == 0) {
            MNE_COMPARE(std::get<double>(e.value), 2.0);
            gainFrom = e.sample;
        } else if (e.kind == DeviceControlEventKind::CommandDone && e.control == 1) {
            MNE_COMPARE(std::get<std::int64_t>(e.value), std::get<std::int64_t>(*injected));
            injectDone = true;
        } else if (e.kind == DeviceControlEventKind::Alert && e.control == 2) {
            MNE_VERIFY(e.message().starts_with("stream description refreshed"));
            refreshed = true;
        } else if (e.kind == DeviceControlEventKind::Status && e.control == 3) {
            MNE_VERIFY(std::get<std::int64_t>(e.value) > lastStatus);
            lastStatus = std::get<std::int64_t>(e.value);
        }
        MNE_VERIFY(e.hostNs > 0);
    }
    MNE_VERIFY(gainFrom > 0 && gainFrom < 2000);
    MNE_VERIFY(injectDone && refreshed);
    MNE_COMPARE(lastStatus, std::int64_t(2000));

    // Before the change the data are the reference's, from its first sample on twice as large; the trigger is not scaled.
    const std::size_t channels = 5;
    for (std::size_t s = 0; s < 2000; ++s) {
        for (std::size_t c = 0; c < channels; ++c) {
            const float expected = reference.samples[s * channels + c] * (s >= gainFrom && c < 4 ? 2.0f : 1.0f);
            if (d.samples[s * channels + c] != expected) {
                MNE_FAIL(std::format("sample {}, channel {}", s, c));
            }
        }
    }
    const auto at = static_cast<std::uint64_t>(std::get<std::int64_t>(*injected));
    MNE_VERIFY(std::any_of(d.events.begin(), d.events.end(), [at](const StreamEvent& e) { return e.sample == at && e.code == 7; }));
    MNE_COMPARE(static_cast<std::int64_t>(device->stream().info()->version), std::get<std::int64_t>(*version));
    MNE_VERIFY(device->stream().info()->version > versionBefore);
    MNE_COMPARE(std::get<std::int64_t>(*device->read("samples")), std::int64_t(2000));
}

//=============================================================================================================

MNE_TEST_MAIN(TestAcquisitionDevice, MNE_TEST(testRegistryListsCompiledSchemes), MNE_TEST(testUriParse), MNE_TEST_DATA(testUriInvalid), MNE_TEST(testUriRoundTrip), MNE_TEST(testRegistryErrors), MNE_TEST(testRegistryCustomScheme), MNE_TEST(testDiscover), MNE_TEST(testBackendStreamCreationErrors), MNE_TEST(testDeviceLifeCycle), MNE_TEST(testDeviceStartFailure), MNE_TEST(testDeviceReportedError), MNE_TEST(testDeviceOutputStream), MNE_TEST(testDeviceStreamsLookup), MNE_TEST(testDeviceMove), MNE_TEST(testSyntheticDefaults), MNE_TEST(testSyntheticDeterministic), MNE_TEST(testSyntheticDurationAndEvents), MNE_TEST(testSyntheticNoiseAndRhythm), MNE_TEST(testSyntheticOddballResponses), MNE_TEST(testSyntheticMeg), MNE_TEST(testSyntheticRealtimePacing), MNE_TEST(testSyntheticStopRestart), MNE_TEST(testSyntheticRestartClock), MNE_TEST_DATA(testSyntheticInvalidParameters), MNE_TEST(testSyntheticMultiRateStreams), MNE_TEST(testAmplifierProfiles), MNE_TEST(testOpticalAmplitude), MNE_TEST(testSyntheticCoprimeRates), MNE_TEST(testSyntheticMultiRateResponses), MNE_TEST(testSyntheticFnirsRealism), MNE_TEST(testSyntheticTaskIntervals), MNE_TEST(testSyntheticFunctionalUltrasound), MNE_TEST(testRealtimeRecordingIsComplete), MNE_TEST(testBackpressureReplayIsLossless), MNE_TEST(testImpedances), MNE_TEST(testControlQueueUnderContention), MNE_TEST(testControlsAreChecked), MNE_TEST(testBackendControlDefaults), MNE_TEST(testCommandTimeout), MNE_TEST(testSyntheticControls))
