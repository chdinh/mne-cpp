//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_acq_lsl.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Tests for the lsl:// source (in-tree LSL) against outlets of the in-tree LSL, liblsl and pylsl.
 *
 * liblsl and pylsl serve only as the external reference peer: their outlets must be read by the in-tree inlet
 * behind lsl://, and pylsl must read an in-tree outlet. Those cases need a liblsl: MNE_CPP_LIBLSL, or pylsl
 * installed for MNE_CPP_TEST_PYTHON or Python on the PATH; they skip otherwise. Every outlet gets a unique name, so concurrent runs and other LSL streams on the network do not
 * interfere.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/child_process.h"
#include "../common/mne_test.h"
#include <mne/base/log.h>
#include <mne/acq/acquisition_device.h>
#include <mne/acq/device_registry.h>
#include <mne/acq/stream_reader.h>
#include <mne/acq/sample_stream.h>
#include <mne/acq/detail/shared_library.h>
#include <mne/acq/lsl/lsl_backend.h>
#include <mne/acq/lsl/detail/lsl_protocol.h>
#include <mne/acq/lsl/lsl_stream_info.h>
#include <mne/acq/lsl/lsl_stream_outlet.h>
#include <mne/acq/lsl/lsl_stream_inlet.h>
#include <mne/acq/lsl/lsl_stream_discovery.h>
#include <mne/base/process.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#include <format>
#include <algorithm>
#include <utility>
#include <cstddef>
#include <filesystem>
#include <random>
#include <span>
#include <cstdio>
#include <string_view>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::detail;
using namespace std::chrono_literals;

namespace
{

constexpr int kChannels = 3;
constexpr double kSfreq = 500.0;

/** liblsl outlet functions the test needs to produce streams; the product code never loads liblsl. */
struct Outlets
{
    SharedLibrary library;
    void* (*createInfo)(const char*, const char*, int, double, int, const char*) = nullptr;
    void* (*desc)(void*) = nullptr;
    void* (*appendChild)(void*, const char*) = nullptr;
    void* (*appendChildValue)(void*, const char*, const char*) = nullptr;
    void* (*createOutlet)(void*, int, int) = nullptr;
    void (*destroyOutlet)(void*) = nullptr;
    void (*destroyInfo)(void*) = nullptr;
    int (*waitForConsumers)(void*, double) = nullptr;
    double (*localClock)() = nullptr;
    int (*pushF)(void*, const float*, unsigned long, const double*, int) = nullptr;
    int (*pushD)(void*, const double*, unsigned long, const double*, int) = nullptr;
    int (*pushI)(void*, const std::int32_t*, unsigned long, const double*, int) = nullptr;
    int (*pushS)(void*, const std::int16_t*, unsigned long, const double*, int) = nullptr;

    static std::unique_ptr<Outlets> load()
    {
        std::vector<std::string> candidates;
        candidates.push_back(acqEnvironment("MNE_CPP_LIBLSL"));
        const std::string pylsl = acqPythonPackageDir("pylsl", "lib");
        if (!pylsl.empty()) {
            candidates.push_back(pylsl + "/" + acqSharedLibraryName("lsl"));
        }
        auto library = SharedLibrary::load(candidates);
        if (!library) {
            return nullptr;
        }
        auto o = std::make_unique<Outlets>();
        o->library = std::move(*library);
        const auto bind = [&o](auto& function, const char* symbol) {
            function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(o->library.symbol(symbol));
        };
        bind(o->createInfo, "lsl_create_streaminfo");
        bind(o->desc, "lsl_get_desc");
        bind(o->appendChild, "lsl_append_child");
        bind(o->appendChildValue, "lsl_append_child_value");
        bind(o->createOutlet, "lsl_create_outlet");
        bind(o->destroyOutlet, "lsl_destroy_outlet");
        bind(o->destroyInfo, "lsl_destroy_streaminfo");
        bind(o->waitForConsumers, "lsl_wait_for_consumers");
        bind(o->localClock, "lsl_local_clock");
        bind(o->pushF, "lsl_push_chunk_ftnp");
        bind(o->pushD, "lsl_push_chunk_dtnp");
        bind(o->pushI, "lsl_push_chunk_itnp");
        bind(o->pushS, "lsl_push_chunk_stnp");
        return o;
    }
};

/** Value of channel @p c at sample @p s, exact in every LSL format. */
double value(std::size_t s, std::size_t c)
{
    return static_cast<double>(static_cast<int>((s * 7 + c * 1000) % 3000) - 1500);
}

/** Value of channel @p c at sample @p s for double64 streams: a fraction float cannot hold shows no float on the way. */
double preciseValue(std::size_t s, std::size_t c)
{
    return value(s, c) + 0.123456789012;
}

/** Checks the channels of @p info against the description the test outlets carry. */
void verifyDescription(const StreamInfo& info)
{
    MNE_COMPARE(info.channels.size(), std::size_t(kChannels));
    const char* labels[] = {"Fz", "Cz", "Pz"};
    for (std::size_t c = 0; c < info.channels.size(); ++c) {
        MNE_COMPARE(info.channels[c].name, std::string(labels[c]));
        MNE_COMPARE(info.channels[c].kind, StreamChannelKind::Eeg);
        MNE_COMPARE(info.channels[c].unit, StreamUnit::Volt);
        MNE_COMPARE(info.channels[c].unitExponent, -6);
    }
}

std::string uniqueName(const char* prefix)
{
    // Twelve random hex digits, as the start of a random UUID
    std::random_device device;
    const std::uint64_t random = (static_cast<std::uint64_t>(device()) << 32) | device();
    return std::format("{}{:012x}", prefix, random & 0xFFFFFFFFFFFFull);
}

/** Everything a gating reader delivered as doubles, frame-major, until @p frames arrived or 10 s passed. */
std::vector<double> drain(StreamReader& reader, std::size_t frames)
{
    std::vector<double> out;
    const auto info = reader.stream().info();
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (out.size() < frames * info->channels.size() && std::chrono::steady_clock::now() < deadline) {
        auto view = reader.acquire(1, 200ms);
        if (!view) {
            continue;
        }
        for (std::size_t p = 0; p < view->partCount(); ++p) {
            const SampleBlockReadPart& part = view->part(p);
            for (std::size_t i = 0; i < part.samples; ++i) {
                for (std::size_t c = 0; c < info->channels.size(); ++c) {
                    const std::byte* at = part.at(c, i);
                    double v = 0.0;
                    switch (info->format) {
                        case SampleFormat::Int16: {
                            std::int16_t x = 0;
                            std::memcpy(&x, at, sizeof(x));
                            v = x;
                            break;
                        }
                        case SampleFormat::Int32: {
                            std::int32_t x = 0;
                            std::memcpy(&x, at, sizeof(x));
                            v = x;
                            break;
                        }
                        case SampleFormat::Float32: {
                            float x = 0.0F;
                            std::memcpy(&x, at, sizeof(x));
                            v = x;
                            break;
                        }
                        default:
                            std::memcpy(&v, at, sizeof(v));
                            break;
                    }
                    out.push_back(v);
                }
            }
        }
        static_cast<void>(reader.release(*view));
    }
    return out;
}

/**
 * @return steady_clock minus @p localClock, in nanoseconds, from readings taken as one instant: the steady reading
 *         between two clock readings against their midpoint, the narrowest of a few tries, so that a preempted test
 *         thread does not shift the expected value.
 */
template<typename LocalClock>
double steadyMinusLocalNs(LocalClock localClock)
{
    double best = 0;
    double width = std::numeric_limits<double>::infinity();
    for (int attempt = 0; attempt < 5; ++attempt) {
        const double before = localClock();
        const auto steady = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count();
        const double after = localClock();
        if (after - before < width) {
            width = after - before;
            best = static_cast<double>(steady) - 0.5 * (before + after) * 1e9;
        }
    }
    return best;
}

std::filesystem::path lsl_python()
{
    const auto configured = mne::test::environment_variable("MNE_CPP_TEST_PYTHON");
    if (!configured.empty()) {
        return mne::path_from_utf8(configured);
    }
    const auto executable = mne::test::find_executable("python3");
    return executable.empty() ? mne::test::find_executable("python") : executable;
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestAcqLsl
 */
class TestAcqLsl
{
public:
    void initTestCase();
    void clockAnchors();
    void clockRestart();
    void readsLiblslOutlets_data();
    void readsLiblslOutlets();
    void readsPylslOutlet();
    void readsInTreeOutlet();
    void readsInTreeOutlet_data();
    void pylslReadsInTreeOutlet();
    void explicitTimestamps();
    void drainsClosedOutlet();
    void readsPhysicalUnits();
    void readsOptodeGeometry();
    void pylslEchoesMarkers();
    void simulatesAStream();
    void discoversOutlets();
    void rejectsBadUris();

private:
    std::unique_ptr<Outlets> m_lsl;
};

//=============================================================================================================

void TestAcqLsl::initTestCase()
{
    MNE_VERIFY(register_lsl_scheme().ok());
    m_lsl = Outlets::load();
    Log::info("liblsl reference peer: {}", m_lsl ? m_lsl->library.path().c_str() : "not found, its cases skip");
}

//=============================================================================================================

void TestAcqLsl::clockAnchors()
{
    constexpr auto high = std::numeric_limits<std::int64_t>::max();
    constexpr auto missing = std::numeric_limits<double>::quiet_NaN();
    // A real zero correction is distinct from an absent time probe.
    MNE_VERIFY(!lsl_anchor_ns(100, 8, 8, missing));
    MNE_VERIFY(lsl_anchor_ns(100, 8, 8, 0) == 100);
    MNE_VERIFY(!lsl_anchor_ns(100, 8, missing, 0));
    MNE_VERIFY(!lsl_anchor_ns(100, 8, std::numeric_limits<double>::infinity(), 0));
    MNE_VERIFY(!lsl_anchor_ns(100, 8, 1e100, 0));
    MNE_VERIFY(!lsl_anchor_ns(100, 8, 7, 0));
    MNE_VERIFY(!lsl_anchor_ns(high, 8, 8, 1e-9));
    MNE_VERIFY(lsl_anchor_ns(high - 1, 8, 8, 1e-9) == high);
    // Nanosecond correction smaller than one ULP of the LSL epoch.
    constexpr std::int64_t now = 9'007'199'254'740'993LL;
    MNE_VERIFY(lsl_anchor_ns(now, 0x1p30, 0x1p30, -37e-9) == now - 37);
    MNE_VERIFY(lsl_anchor_ns(now, 20, 20.25, -0.5) == now - 250'000'000);
}

//=============================================================================================================

void TestAcqLsl::clockRestart()
{
    const auto name = uniqueName("restart");
    LSLStreamInfo info(name, "EEG", kChannels, kSfreq, LSLChannelFormat::Float32, name);
    LSLStreamOutlet outlet(info);
    auto device = AcquisitionDevice::open("lsl://" + name + "?timeout=5");
    MNE_VERIFY2(device, device ? "" : device.error().text());
    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(reader);
    for (std::uint64_t i = 0; i < 3; ++i) {
        MNE_TRY_VERIFY_WITH_TIMEOUT(!outlet.have_consumers(), 5000);
        // No EEG published while configuring or stopped can reappear
        // in a later run under a fresh sample number.
        outlet.push_sample({-100.0F, -100.0F, -100.0F});
        MNE_VERIFY(device->start().ok());
        MNE_TRY_VERIFY_WITH_TIMEOUT(outlet.have_consumers(), 5000);
        const auto expected = static_cast<float>(i + 1);
        outlet.push_sample({expected, 2.0F, 3.0F});
        auto view = reader->acquire(1, 5s);
        MNE_VERIFY(view);
        MNE_COMPARE(view->firstSample(), i);
        MNE_COMPARE(view->sampleCount(), std::size_t{1});
        float received = 0;
        std::memcpy(&received, view->part(0).at(0, 0), sizeof(received));
        MNE_COMPARE(received, expected);
        MNE_COMPARE(view->clock().anchorSample, i);
        MNE_COMPARE(view->clock().source, ClockSource::Lsl);
        MNE_VERIFY(view->clock().anchorHostNs > 0);
        MNE_VERIFY(reader->release(*view).ok());
        MNE_VERIFY(device->stop().ok());
    }
}

//=============================================================================================================

void TestAcqLsl::readsLiblslOutlets_data()
{
    mne::test::add_column<int>("lslFormat");
    mne::test::add_column<int>("format");
    mne::test::new_row("float32") << 1 << int(SampleFormat::Float32);
    mne::test::new_row("double64") << 2 << int(SampleFormat::Float64);
    mne::test::new_row("int32") << 4 << int(SampleFormat::Int32);
    mne::test::new_row("int16") << 5 << int(SampleFormat::Int16);
}

void TestAcqLsl::readsLiblslOutlets()
{
    if (!m_lsl) {
        MNE_SKIP("liblsl not found (set MNE_CPP_LIBLSL or pip install pylsl)");
    }
    MNE_FETCH(int, lslFormat);
    MNE_FETCH(int, format);
    const std::string name = uniqueName("acqlsl");
    void* info = m_lsl->createInfo(name.c_str(), "EEG", kChannels, kSfreq, lslFormat, name.c_str());
    void* channels = m_lsl->appendChild(m_lsl->desc(info), "channels");
    for (const char* label : {"Fz", "Cz", "Pz"}) {
        void* channel = m_lsl->appendChild(channels, "channel");
        m_lsl->appendChildValue(channel, "label", label);
        m_lsl->appendChildValue(channel, "unit", "microvolts");
        m_lsl->appendChildValue(channel, "type", "EEG");
    }
    void* outlet = m_lsl->createOutlet(info, 0, 360);
    m_lsl->destroyInfo(info);

    std::string uri = "lsl://" + name + "?timeout=10";
    if (lslFormat == 1) {
        // Check the UID predicate and full metadata against an independent liblsl peer
        // through a complete discovery, open, data and clock cycle.
        const auto sources = DeviceRegistry::instance().discover(1500ms);
        const auto entry = std::find_if(sources.begin(), sources.end(), [&](const DiscoveredDevice& source) {
            return source.scheme == "lsl" && source.label == name;
        });
        MNE_VERIFY(entry != sources.end() && entry->available && entry->uri.starts_with("lsl://?uid="));
        uri = entry->uri;
    }
    auto device = AcquisitionDevice::open(uri);
    MNE_VERIFY2(device, device ? "" : device.error().text().c_str());
    MNE_COMPARE(device->description().backendVersion, std::string("in-tree"));
    const auto streamInfo = device->stream().info();
    MNE_COMPARE(int(streamInfo->format), format);
    MNE_COMPARE(streamInfo->sfreq, kSfreq);
    verifyDescription(*streamInfo);

    StreamReaderOptions gating;
    gating.gating = true;
    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless, gating);
    MNE_VERIFY(reader);
    MNE_VERIFY(device->start().ok());

    constexpr std::size_t kFrames = 2000;
    const double t0 = m_lsl->localClock() + 0.5;
    std::vector<double> stamps(kFrames);
    std::vector<double> d(kFrames * kChannels);
    for (std::size_t s = 0; s < kFrames; ++s) {
        stamps[s] = t0 + static_cast<double>(s) / kSfreq;
        for (std::size_t c = 0; c < kChannels; ++c) {
            d[s * kChannels + c] = lslFormat == 2 ? preciseValue(s, c) : value(s, c);
        }
    }
    const auto elements = static_cast<unsigned long>(d.size());
    if (lslFormat == 1) {
        const std::vector<float> f(d.begin(), d.end());
        m_lsl->pushF(outlet, f.data(), elements, stamps.data(), 1);
    } else if (lslFormat == 2) {
        m_lsl->pushD(outlet, d.data(), elements, stamps.data(), 1);
    } else if (lslFormat == 4) {
        const std::vector<std::int32_t> i(d.begin(), d.end());
        m_lsl->pushI(outlet, i.data(), elements, stamps.data(), 1);
    } else {
        const std::vector<std::int16_t> i(d.begin(), d.end());
        m_lsl->pushS(outlet, i.data(), elements, stamps.data(), 1);
    }
    const std::vector<double> got = drain(*reader, kFrames);
    MNE_COMPARE(got.size(), d.size());
    MNE_VERIFY(got == d);
    MNE_COMPARE(reader->stats().lost, std::uint64_t(0));

    // The clock maps stream samples to the LSL timestamps of the outlet (same host: correction ~0).
    const ClockModel clock = reader->stream().clock();
    MNE_COMPARE(clock.source, ClockSource::Lsl);
    const double expected = steadyMinusLocalNs([&] { return m_lsl->localClock(); }) + stamps[clock.anchorSample] * 1e9;
    MNE_VERIFY2(std::abs(static_cast<double>(clock.anchorHostNs) - expected) < 5e6,
                std::format("clock off by {} ms", (static_cast<double>(clock.anchorHostNs) - expected) / 1e6));

    device->close();
    m_lsl->destroyOutlet(outlet);
}

//=============================================================================================================

void TestAcqLsl::readsPylslOutlet()
{
    const auto python = lsl_python();
    if (python.empty() || !m_lsl) {
        MNE_SKIP("pylsl with its liblsl not installed for the Python on the PATH");
    }
    const std::string name = uniqueName("pylsl");
    // The outlet waits for our inlet, then pushes 1000 float32 samples of value(s, c) and lingers until read.
    const std::string script = std::format("import pylsl,time\ninfo=pylsl.StreamInfo('{0}','EEG',3,500.0,'float32','{0}')\nch=info.desc().append_child('channels')\n[ch.append_child('channel').append_child_value('label',n).append_child_value('unit','microvolts').append_child_value('type','EEG') for n in ('Fz','Cz','Pz')]\nout=pylsl.StreamOutlet(info)\nassert out.wait_for_consumers(20)\ntime.sleep(0.5)\nout.push_chunk([[float((s*7+c*1000)%3000-1500) for c in range(3)] for s in range(1000)])\ntime.sleep(5)\n", name);
    mne::ProcessOptions forwarded;
    forwarded.on_output = [](mne::ProcessChannel channel, std::string_view data) {
        std::fwrite(data.data(), 1, data.size(), channel == mne::ProcessChannel::StdOut ? stdout : stderr);
    };
    mne::test::ChildProcess outlet(python, {"-c", script}, forwarded);
    MNE_VERIFY(outlet.wait_for_started(std::chrono::milliseconds(10000)));

    auto device = AcquisitionDevice::open("lsl://" + name + "?timeout=20");
    MNE_VERIFY2(device, device ? "" : device.error().text().c_str());
    verifyDescription(*device->stream().info());
    StreamReaderOptions gating;
    gating.gating = true;
    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless, gating);
    MNE_VERIFY(reader);
    MNE_VERIFY(device->start().ok());
    const std::vector<double> got = drain(*reader, 1000);
    MNE_COMPARE(got.size(), std::size_t(1000 * kChannels));
    for (std::size_t i = 0; i < got.size(); ++i) {
        MNE_COMPARE(got[i], value(i / kChannels, i % kChannels));
    }
    device->close();
    outlet.kill();
}

//=============================================================================================================

void TestAcqLsl::readsInTreeOutlet_data()
{
    mne::test::add_column<int>("lslFormat");
    mne::test::add_column<int>("format");
    for (const auto& [lslFormat, format, label] :
         {std::tuple{1, SampleFormat::Float32, "float32"}, std::tuple{2, SampleFormat::Float64, "double64"},
          std::tuple{4, SampleFormat::Int32, "int32"}, std::tuple{5, SampleFormat::Int16, "int16"},
          std::tuple{6, SampleFormat::Int16, "int8"}, std::tuple{7, SampleFormat::Float64, "int64"}}) {
        mne::test::new_row(label) << lslFormat << int(format);
    }
}

void TestAcqLsl::readsInTreeOutlet()
{
    MNE_FETCH(int, lslFormat);
    MNE_FETCH(int, format);
    const std::string name = uniqueName("intree");
    mne::LSLStreamInfo outletInfo(name, "EEG", kChannels, kSfreq, static_cast<mne::LSLChannelFormat>(lslFormat), name);
    outletInfo.set_channels({{"Fz", "EEG", "microvolts"}, {"Cz", "EEG", "microvolts"}, {"Pz", "EEG", "microvolts"}});
    mne::LSLStreamOutlet outlet(outletInfo);
    auto device = AcquisitionDevice::open("lsl://" + name + "?timeout=5");
    MNE_VERIFY2(device, device ? "" : device.error().text().c_str());
    MNE_COMPARE(int(device->stream().info()->format), format);
    verifyDescription(*device->stream().info());
    StreamReaderOptions gating;
    gating.gating = true;
    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless, gating);
    MNE_VERIFY(reader);
    MNE_VERIFY(device->start().ok());
    MNE_TRY_VERIFY_WITH_TIMEOUT(outlet.have_consumers(), 5000);
    // Values within +-1500 are exact in every format, int8 excepted: the outlet wraps them to its range.
    const auto expected = [lslFormat](std::size_t s, std::size_t c) {
        if (lslFormat == 2) {
            return preciseValue(s, c);
        }
        const double v = value(s, c);
        return lslFormat == 6 ? static_cast<double>(static_cast<std::int8_t>(static_cast<int>(v))) : v;
    };
    std::vector<std::vector<double>> chunk(500, std::vector<double>(kChannels));
    for (std::size_t s = 0; s < chunk.size(); ++s) {
        for (std::size_t c = 0; c < kChannels; ++c) {
            chunk[s][c] = lslFormat == 2 ? preciseValue(s, c) : value(s, c);
        }
    }
    const double pushed = mne::local_clock();
    outlet.push_chunk(chunk);
    const std::vector<double> got = drain(*reader, chunk.size());
    MNE_COMPARE(got.size(), chunk.size() * kChannels);
    for (std::size_t i = 0; i < got.size(); ++i) {
        MNE_COMPARE(got[i], expected(i / kChannels, i % kChannels));
    }
    // The outlet stamps the last sample of a chunk with the push time and the others back by 1 / rate.
    const ClockModel clock = reader->stream().clock();
    MNE_COMPARE(clock.source, ClockSource::Lsl);
    const double stamp = pushed - static_cast<double>(chunk.size() - 1 - clock.anchorSample) / kSfreq;
    const double want = steadyMinusLocalNs([] { return mne::local_clock(); }) + stamp * 1e9;
    MNE_VERIFY2(std::abs(static_cast<double>(clock.anchorHostNs) - want) < 5e6,
                std::format("clock off by {} ms", (static_cast<double>(clock.anchorHostNs) - want) / 1e6));
    device->close();
}

//=============================================================================================================

void TestAcqLsl::readsPhysicalUnits()
{
    const auto name = uniqueName("units");
    const std::vector<mne::LSLChannelDescription> channels{
        {"S1_D1 hbo", "fNIRS", "M"}, {"S1_D1 hbr", "fNIRS", "uM"}, {"X", "position", "m"}, {"Y", "position", "mm"}, {"S2_D1 hbo", "fNIRS", "mM"}, {"MEG 0112", "MEG", "fT/cm"}, {"MEG 0113", "MEG", "1e-13 T/m"}, {"A", "ECoG", "1e-6 V"}, {"B", "sEEG", "nV"}, {"C", "ERG", "microvolts"}, {"D", "opm", "pT"}, {"E", "gyroscope", "rad/s"}, {"F", "temperature", "degC"}, {"G", "timestamp", "s"}, {"H", "orientation", "1"}, {"I", "misc", "1e-6x V"}, {"J", "EEG", "1e1000 V"}};
    mne::LSLStreamInfo info(name, "EEG", static_cast<int>(channels.size()), 250, mne::LSLChannelFormat::Float32, name);
    info.set_channels(channels);
    mne::LSLStreamOutlet outlet(info);
    auto device = AcquisitionDevice::open("lsl://" + name + "?timeout=5");
    MNE_VERIFY(device);
    const auto input = device->stream().info();
    MNE_COMPARE(input->channelCount(), channels.size());
    const auto check = [&](std::size_t index, StreamChannelKind kind, StreamUnit unit, int exponent) {
        const auto& channel = input->channels[index];
        MNE_COMPARE(channel.name, channels[index].label);
        MNE_COMPARE(channel.kind, kind);
        MNE_COMPARE(channel.unit, unit);
        MNE_COMPARE(channel.unitExponent, exponent);
        MNE_COMPARE(channel.scale, 1.0);
    };
    check(0, StreamChannelKind::Fnirs, StreamUnit::Molar, 0);
    check(1, StreamChannelKind::Fnirs, StreamUnit::Molar, -6);
    check(2, StreamChannelKind::Position, StreamUnit::Meter, 0);
    check(3, StreamChannelKind::Position, StreamUnit::Meter, -3);
    check(4, StreamChannelKind::Fnirs, StreamUnit::Molar, -3);
    check(5, StreamChannelKind::Meg, StreamUnit::TeslaPerMeter, -13);
    check(6, StreamChannelKind::Meg, StreamUnit::TeslaPerMeter, -13);
    check(7, StreamChannelKind::Ecog, StreamUnit::Volt, -6);
    check(8, StreamChannelKind::Seeg, StreamUnit::Volt, -9);
    check(9, StreamChannelKind::Erg, StreamUnit::Volt, -6);
    check(10, StreamChannelKind::Opm, StreamUnit::Tesla, -12);
    check(11, StreamChannelKind::Gyroscope, StreamUnit::RadianPerSecond, 0);
    check(12, StreamChannelKind::Temperature, StreamUnit::DegreeCelsius, 0);
    check(13, StreamChannelKind::Timestamp, StreamUnit::Second, 0);
    check(14, StreamChannelKind::Orientation, StreamUnit::None, 0);
    check(15, StreamChannelKind::Misc, StreamUnit::Unknown, 0);
    check(16, StreamChannelKind::Eeg, StreamUnit::Unknown, 0);
}

//=============================================================================================================

void TestAcqLsl::readsOptodeGeometry()
{
    const auto name = uniqueName("head");
    mne::LSLStreamInfo info(name, "fNIRS", 3, 10.0, mne::LSLChannelFormat::Float32, name);
    const StreamChannelLocation optodes{{0.015, -0.02, 0.075}, {0.0, -0.02, 0.075}, {0.030, -0.02, 0.075}};
    const StreamChannelLocation electrode{{0.001, 0.0, 0.090}, {}, {}};
    info.set_channels({{"S1_D1 760", "fNIRS", "V", 760.0, optodes}, {"S1_D1 850", "fNIRS", "V", 850.0, optodes}, {"Cz", "EEG", "V", 0.0, electrode}});
    MNE_VERIFY(!info.to_string().contains("mne_head_m"));
    const auto xml = info.as_xml();
    for (const auto& [text, replacement] : std::vector<std::pair<std::string, std::string>>{
             {"<wavelength_nm>760", "<wavelength_nm>-1"}, {"<position><x>", "<position><x>nan"}, {"<source>", "<invalid>"}, {"<source><x>0", "<source><x>0.030"}}) {
        auto malformed = xml;
        const auto pos = malformed.find(text);
        MNE_VERIFY(pos != std::string::npos);
        malformed.replace(pos, text.size(), replacement);
        MNE_VERIFY(mne::LSLStreamInfo::from_string(malformed).name().empty());
    }
    mne::LSLStreamOutlet outlet(info);
    auto device = AcquisitionDevice::open("lsl://" + name + "?timeout=5");
    MNE_VERIFY(device);
    const auto input = device->stream().info();
    MNE_COMPARE(input->channelCount(), std::size_t(3));
    for (std::size_t c = 0; c < 3; ++c) {
        const auto& channel = input->channels[c];
        MNE_COMPARE(channel.wavelength, info.channels()[c].wavelength);
        MNE_VERIFY(channel.location.has_value());
        MNE_VERIFY(*channel.location == (c == 2 ? electrode : optodes));
    }
}

//=============================================================================================================

void TestAcqLsl::explicitTimestamps()
{
    const auto name = uniqueName("explicit");
    mne::LSLStreamInfo info(name, "EEG", 2, 500.0, mne::LSLChannelFormat::Double64, name);
    auto outlet = std::make_unique<mne::LSLStreamOutlet>(info);
    const auto found = mne::resolve_stream("name", name, 5.0, 1);
    MNE_VERIFY(!found.empty());
    mne::LSLStreamInlet inlet(found.front());
    MNE_VERIFY(inlet.open_stream().ok());
    MNE_TRY_VERIFY_WITH_TIMEOUT(outlet->have_consumers(), 5000);
    MNE_COMPARE(inlet.wait_for_samples(-1ms).code(), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(inlet.wait_for_samples(2ms).code(), StreamErrorCode::Timeout);
    // Neither the clock drift nor this 21 ms gap can be recovered from the nominal frequency.
    const std::vector<double> timestamps{100.0, 100.002001, 100.023001};
    const std::vector<double> samples{0.25, 4.5, 0.125, -5, 0.0625, 8};
    MNE_VERIFY(!outlet->push_chunk(std::span<const double>{}, std::span<const double>{}));
    MNE_VERIFY(!outlet->push_chunk(std::span(samples).first(5), timestamps));
    MNE_VERIFY(!outlet->push_chunk(samples, std::span(timestamps).first(2)));
    auto malformed = timestamps;
    malformed.back() = std::numeric_limits<double>::quiet_NaN();
    MNE_VERIFY(!outlet->push_chunk(samples, malformed));
    MNE_VERIFY(outlet->push_chunk(samples, timestamps));
    outlet.reset(); // the final packet must reach already connected inlets on close
    MNE_VERIFY(inlet.wait_for_samples(5s).ok());
    MNE_VERIFY(inlet.samples_available()); // a second probe cannot consume the tail
    std::vector<double> received;
    std::vector<double> observed;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (observed.size() < timestamps.size() && std::chrono::steady_clock::now() < deadline) {
        std::vector<double> times;
        for (const auto& frame : inlet.pull_chunk_double(times)) {
            received.insert(received.end(), frame.begin(), frame.end());
        }
        observed.insert(observed.end(), times.begin(), times.end());
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    MNE_COMPARE(observed, timestamps);
    MNE_COMPARE(received, samples);
    MNE_COMPARE(inlet.wait_for_samples(5s).code(), StreamErrorCode::EndOfStream);
    MNE_VERIFY(!inlet.samples_available());
}

//=============================================================================================================

void TestAcqLsl::drainsClosedOutlet()
{
    const auto name = uniqueName("final");
    LSLStreamInfo info(name, "EEG", 2, 500.0, LSLChannelFormat::Double64, name);
    auto outlet = std::make_unique<LSLStreamOutlet>(info);
    auto device = AcquisitionDevice::open("lsl://" + name + "?timeout=5");
    MNE_VERIFY2(device, device ? "" : device.error().text());
    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(reader && device->start().ok());
    MNE_TRY_VERIFY_WITH_TIMEOUT(outlet->have_consumers(), 5000);
    // More than one acquisition block with a final incomplete block.
    std::vector<double> samples(2 * 83);
    for (std::size_t i = 0; i < samples.size(); ++i)
        samples[i] = static_cast<double>(i) / 8.0;
    std::vector<double> timestamps(83);
    for (std::size_t i = 0; i < timestamps.size(); ++i)
        timestamps[i] = 100.0 + static_cast<double>(i) / 500.0;
    MNE_VERIFY(outlet->push_chunk(samples, timestamps));
    outlet.reset();
    MNE_COMPARE(drain(*reader, 83), samples);
    MNE_COMPARE(reader->acquire(1, 5s).error().code(), StreamErrorCode::EndOfStream);
    MNE_COMPARE(reader->stats().lost, std::uint64_t{0});
    MNE_VERIFY(device->lastError().ok());
    MNE_VERIFY(device->stop().ok());
    MNE_COMPARE(device->start().code(), StreamErrorCode::InvalidState);
}

//=============================================================================================================

void TestAcqLsl::pylslReadsInTreeOutlet()
{
    const auto python = lsl_python();
    if (python.empty() || !m_lsl) {
        MNE_SKIP("pylsl with its liblsl not installed for the Python on the PATH");
    }
    const std::string name = uniqueName("topylsl");
    mne::LSLStreamInfo outletInfo(name, "EEG", kChannels, kSfreq, mne::LSLChannelFormat::Int16, name);
    outletInfo.set_channels({{"Fz", "EEG", "microvolts"}, {"Cz", "EEG", "microvolts"}, {"Pz", "EEG", "microvolts"}});
    mne::LSLStreamOutlet outlet(outletInfo);
    // pylsl resolves the outlet by name, checks its info and description, reads 300 samples and prints them.
    const std::string script = std::format("import pylsl,sys\ns=pylsl.resolve_byprop('name','{}',1,10)\nassert s and s[0].channel_format()==pylsl.cf_int16 and s[0].nominal_srate()==500.0\ni=pylsl.StreamInlet(s[0])\nc=i.info(10).desc().child('channels').child('channel').next_sibling()\nassert c.child_value('label')=='Cz' and c.child_value('unit')=='microvolts', 'description'\ni.open_stream(10)\nassert abs(i.time_correction(5))<0.01\nout=[]\nwhile len(out)<300:\n    d,t=i.pull_chunk(timeout=5)\n    assert d, 'timeout'\n    out+=d\nprint(' '.join(str(v) for row in out[:300] for v in row))\n", name);
    mne::test::ChildProcess inlet(python, {"-c", script});
    MNE_VERIFY(inlet.wait_for_started(std::chrono::milliseconds(10000)));
    MNE_TRY_VERIFY_WITH_TIMEOUT(outlet.have_consumers(), 20000);
    std::vector<std::vector<float>> chunk(300, std::vector<float>(kChannels));
    for (std::size_t s = 0; s < chunk.size(); ++s) {
        for (std::size_t c = 0; c < kChannels; ++c) {
            chunk[s][c] = static_cast<float>(value(s, c));
        }
    }
    outlet.push_chunk(chunk);
    MNE_VERIFY(inlet.wait_for_finished(std::chrono::milliseconds(30000)));
    const mne::ProcessResult result = inlet.result();
    MNE_VERIFY2(result.exit_code == 0, result.std_err);
    const mne::StringList values = mne::split(mne::trimmed(result.std_out), ' ');
    MNE_COMPARE(values.size(), chunk.size() * kChannels);
    for (std::size_t i = 0; i < values.size(); ++i) {
        MNE_COMPARE(mne::to_double(values[i]).value_or(0.0), value(i / kChannels, i % kChannels));
    }
}

//=============================================================================================================

void TestAcqLsl::pylslEchoesMarkers()
{
    const auto python = lsl_python();
    if (python.empty() || !m_lsl) {
        MNE_SKIP("pylsl with its liblsl not installed for the Python on the PATH");
    }
    const auto name = uniqueName("markers");
    const auto echo = name + "_echo";
    LSLStreamInfo info(name, "Markers", 2, 0.0, LSLChannelFormat::String, name);
    LSLStreamOutlet outlet(info);
    const auto script = std::format(R"(import pylsl,time
s=pylsl.resolve_byprop('name','{0}',1,10)
assert s and s[0].channel_format()==pylsl.cf_string and s[0].nominal_srate()==0.0
i=pylsl.StreamInlet(s[0])
i.open_stream(10)
o=pylsl.StreamOutlet(pylsl.StreamInfo('{1}','Markers',2,0.0,'string','{1}'))
assert o.wait_for_consumers(20)
expected=[(['9007199254740993','cue:left'],1024.125),(['00007','target:'+'x'*260],1024.125),(['00007','done'],1025.5)]
for marker,when in expected:
    values,t=i.pull_sample(timeout=10)
    assert (values,t)==(marker,when), (values,t)
    o.push_sample(values,timestamp=t)
time.sleep(1)
)",
                                    name, echo);
    mne::test::ChildProcess peer(python, {"-c", script});
    MNE_VERIFY(peer.wait_for_started(10s));
    const auto found = resolve_stream("name", echo, 20, 1);
    MNE_VERIFY(!found.empty());
    LSLStreamInlet inlet(found.front());
    const auto opened = inlet.open_stream();
    MNE_VERIFY2(opened.ok(), opened.text());
    const std::vector<std::vector<std::string>> markers{{"9007199254740993", "cue:left"},
                                                        {"00007", "target:" + std::string(260, 'x')},
                                                        {"00007", "done"}};
    const std::vector<double> times{1024.125, 1024.125, 1025.5};
    for (std::size_t i = 0; i < markers.size(); ++i) {
        MNE_VERIFY(outlet.push_sample_string(markers[i], times[i]));
    }
    std::vector<std::vector<std::string>> actual;
    std::vector<double> stamps;
    const auto collect = [&] {
        std::vector<double> batch;
        for (auto& sample : inlet.pull_chunk_string(batch)) {
            actual.push_back(std::move(sample));
        }
        stamps.insert(stamps.end(), batch.begin(), batch.end());
        return actual.size() >= markers.size();
    };
    MNE_TRY_VERIFY_WITH_TIMEOUT(collect(), 10000);
    MNE_VERIFY(peer.wait_for_finished(20s));
    MNE_VERIFY2(peer.result().exit_code == 0, peer.result().std_err);
    MNE_VERIFY(actual == markers);
    MNE_VERIFY(stamps == times);
}

//=============================================================================================================

void TestAcqLsl::simulatesAStream()
{
    // simulate=1 publishes a synthetic EEG session as an LSL outlet and reads it back, without a target.
    auto device = AcquisitionDevice::open("lsl://?simulate=1&channels=4&sfreq=250");
    MNE_VERIFY2(device, device ? "" : device.error().text().c_str());
    StreamReaderOptions gating;
    gating.gating = true;
    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless, gating);
    MNE_VERIFY(reader);
    const auto info = reader->stream().info();
    MNE_COMPARE(info->channels.size(), std::size_t{4});
    MNE_COMPARE(info->sfreq, 250.0);
    MNE_COMPARE(info->channels[0].kind, StreamChannelKind::Eeg);
    MNE_COMPARE(info->channels[0].unit, StreamUnit::Volt);
    MNE_VERIFY(device->start().ok());
    const std::vector<double> got = drain(*reader, 125);
    MNE_VERIFY(got.size() >= std::size_t{125 * 4});
    double peak = 0.0;
    for (const double v : got) {
        peak = std::max(peak, std::abs(v));
    }
    // Scalp EEG in volts: tens of microvolts
    MNE_VERIFY2(peak > 1e-6 && peak < 1e-3, std::format("{}", peak));
    device->close();
}

//=============================================================================================================

void TestAcqLsl::discoversOutlets()
{
    const std::string name = uniqueName("ambiguous") + " ?simulate=1";
    LSLStreamOutlet signals(LSLStreamInfo(name, "EEG", 2, 100.25, LSLChannelFormat::Float32));
    LSLStreamOutlet markers(LSLStreamInfo(name, "Markers", 2, 0.0, LSLChannelFormat::String));
    bool foundSignals = false;
    bool foundMarkers = false;
    for (const auto& entry : DeviceRegistry::instance().discover(1500ms)) {
        if (entry.scheme != "lsl" || entry.label != name) {
            continue;
        }
        if (entry.uri == "lsl://?uid=" + signals.info().uid()) {
            MNE_VERIFY(entry.available);
            MNE_COMPARE(entry.detail, std::string("2 ch, 100.25 Hz, EEG"));
            auto device = AcquisitionDevice::open(entry.uri);
            MNE_VERIFY(device);
            const auto info = device->stream().info();
            MNE_COMPARE(info->sfreq, 100.25);
            MNE_COMPARE(info->name, name);
            MNE_COMPARE(info->clockDomain, "lsl:" + signals.info().uid());
            foundSignals = true;
        } else if (entry.uri == "lsl://?uid=" + markers.info().uid()) {
            MNE_VERIFY(!entry.available);
            MNE_VERIFY(entry.detail.contains("pull_chunk_string"));
            MNE_COMPARE(AcquisitionDevice::open(entry.uri).error().code(), StreamErrorCode::UnsupportedFormat);
            foundMarkers = true;
        }
    }
    MNE_VERIFY(foundSignals && foundMarkers);

    // Independent simulated port reuse: keep the original short info, but connect to the other outlet.
    auto stale = signals.info();
    stale.set_data_host("127.0.0.1");
    stale.set_data_port(markers.info().data_port());
    LSLStreamInlet inlet(stale);
    const auto full = inlet.info(2.0);
    MNE_VERIFY(!full);
    MNE_COMPARE(full.error().code(), StreamErrorCode::DeviceIo);
    MNE_VERIFY(full.error().context().find("metadata changed") != std::string::npos);
}

//=============================================================================================================

void TestAcqLsl::rejectsBadUris()
{
    const auto code = [](const std::string& uri) {
        auto device = AcquisitionDevice::open(uri);
        return device ? StreamErrorCode::None : device.error().code();
    };
    MNE_COMPARE(code("lsl://"), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(code("lsl://x?uid=y"), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(code("lsl://?uid=x&simulate=1"), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(code("lsl://x?library=liblsl"), StreamErrorCode::InvalidParameter); // the parameter is gone
    MNE_COMPARE(code("lsl://x?library=intree"), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(code("lsl://x?timeout=-1"), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(code("lsl://x?colour=red"), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(code("lsl://?simulate=1&channels=0"), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(code("lsl://?simulate=1&sfreq=0"), StreamErrorCode::InvalidParameter);
    MNE_COMPARE(code("lsl://" + uniqueName("absent") + "?timeout=0.2"), StreamErrorCode::DeviceNotFound);
    {
        const std::string name = uniqueName("intreemarkers");
        mne::LSLStreamOutlet markers(mne::LSLStreamInfo(name, "Markers", 1, 0.0, mne::LSLChannelFormat::String, name));
        MNE_COMPARE(code("lsl://" + name + "?timeout=5"), StreamErrorCode::UnsupportedFormat);
    }
    if (m_lsl) {
        const std::string name = uniqueName("markers");
        void* info = m_lsl->createInfo(name.c_str(), "Markers", 1, 0.0, 3, name.c_str());
        void* outlet = m_lsl->createOutlet(info, 0, 360);
        m_lsl->destroyInfo(info);
        MNE_COMPARE(code("lsl://" + name + "?timeout=5"), StreamErrorCode::UnsupportedFormat);
        m_lsl->destroyOutlet(outlet);
    }
    bool listed = false;
    for (const DeviceSchemeInfo& scheme : DeviceRegistry::instance().schemes()) {
        listed = listed || scheme.scheme == "lsl";
    }
    MNE_VERIFY(listed);
}

MNE_TEST_MAIN(TestAcqLsl, MNE_TEST(clockAnchors), MNE_TEST(clockRestart), MNE_TEST_DATA(readsLiblslOutlets), MNE_TEST(readsPylslOutlet), MNE_TEST_DATA(readsInTreeOutlet), MNE_TEST(pylslReadsInTreeOutlet), MNE_TEST(explicitTimestamps), MNE_TEST(drainsClosedOutlet), MNE_TEST(readsPhysicalUnits), MNE_TEST(readsOptodeGeometry), MNE_TEST(pylslEchoesMarkers), MNE_TEST(simulatesAStream), MNE_TEST(discoversOutlets), MNE_TEST(rejectsBadUris))
