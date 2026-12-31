//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_acq_driver_protocols.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Windows acquisition driver protocols with scripted I/O instead of a physical device.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/acq/devices/brainamp/brainamp_driver_p.h>
#include <mne/acq/devices/gusbamp/gusbamp_driver_p.h>
#include <mne/acq/devices/tmsi/tmsi_driver_p.h>
#if defined(TMSI_SDK_STUB)
#include <mne/acq/detail/shared_library.h>
#include <mne/base/temporary_directory.h>
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace mne;
using namespace mne::detail;
using namespace std::chrono_literals;

namespace
{

struct FakeAdapter
{
    std::vector<std::string> calls;
    StreamError failure;
    StreamExpected<std::int32_t> state = 0;
    StreamExpected<std::size_t> bytes = std::size_t{0};
    int reads = 0;

    bool queryTypes(std::array<std::uint16_t, 4>& types)
    {
        types = {1, 3, 0, 0};
        return failure.ok();
    }

    StreamError configure(const BrainAmpSetup& setup)
    {
        calls.push_back("configure");
        MNE_CHECK(setup.points == 2 && setup.channels.size() == 2);
        return failure;
    }

    StreamError setActiveHigh()
    {
        calls.push_back("active high");
        return {};
    }

    StreamError start()
    {
        calls.push_back("start");
        return failure;
    }

    void stop()
    {
        calls.push_back("stop");
    }
    void close()
    {
        calls.push_back("close");
    }
    StreamExpected<std::int32_t> errorState()
    {
        return state;
    }

    StreamExpected<std::size_t> readBytes(std::span<std::byte> block)
    {
        ++reads;
        constexpr std::int16_t samples[] = {-32768, 42, 0, 32767, -8, 512};
        if (block.size() != sizeof(samples)) {
            return StreamErrorCode::ShapeMismatch;
        }
        if (bytes && *bytes <= sizeof(samples)) {
            std::memcpy(block.data(), samples, *bytes);
        }
        return bytes;
    }
};

class FakeTMSi final : public TMSiAcquisition
{
public:
    FakeTMSi()
    {
        m_channels = {{"aux", TMSiChannelType::Aux}, {"Cz", TMSiChannelType::Exg, TMSiUnit::Volt, 0.5, -2.0, -6}, {"word", TMSiChannelType::Dig}, {"Fz", TMSiChannelType::Exg}};
    }

    std::vector<std::string> calls;
    std::string failAt;
    std::size_t bytes = 32;
    std::uint32_t requestedRate = 0;
    std::uint32_t actualRate = 1024250U;

    std::string description() const override
    {
        return "fake";
    }
    StreamError start() override
    {
        return record("start");
    }
    void stop() override
    {
        record("stop");
    }

private:
    StreamError record(const std::string& operation)
    {
        calls.push_back(operation);
        return operation == failAt ? StreamError(StreamErrorCode::DeviceIo, operation) : StreamError();
    }

    StreamError setImpedanceMode(bool enabled) override
    {
        return record(enabled ? "impedance" : "normal");
    }
    StreamError setReference(bool commonAverage) override
    {
        return record(commonAverage ? "average" : "reference");
    }

    StreamExpected<std::uint32_t> setRateMilliHz(std::uint32_t requested) override
    {
        requestedRate = requested;
        if (auto error = record("rate"); !error.ok()) {
            return error;
        }
        return actualRate;
    }

    StreamExpected<std::size_t> readBytes(std::span<std::int32_t> frames) override
    {
        if (auto error = record("read"); !error.ok()) {
            return error;
        }
        constexpr std::int32_t samples[] = {-1, 5600, 255, 2300, 4, 8, 0, 15};
        if (bytes <= sizeof(samples) && bytes <= frames.size_bytes()) {
            std::memcpy(frames.data(), samples, bytes);
        }
        return bytes;
    }
};

struct UnitTrace
{
    std::vector<std::string> calls;
    std::string failAt;
    std::string late;
    std::string shortTransfer;
};

struct FakeUnit
{
    UnitTrace& trace;
    std::string serial;
    std::array<std::span<std::byte>, 4> pending{};

    StreamError record(const std::string& operation)
    {
        trace.calls.push_back(serial + operation);
        return trace.calls.back() == trace.failAt ? StreamError(StreamErrorCode::DeviceIo, trace.failAt) : StreamError();
    }

    StreamError configure(const GUSBampSetup&, bool master)
    {
        return record(master ? " master" : " slave");
    }
    StreamError prepare(std::size_t slot)
    {
        return record(" prepare" + std::to_string(slot));
    }
    StreamError start()
    {
        return record(" start");
    }
    void stop()
    {
        record(" stop");
    }
    void close()
    {
        record(" close");
    }
    void release(std::size_t slot)
    {
        record(" release" + std::to_string(slot));
    }

    StreamError queue(std::size_t slot, std::span<std::byte> buffer)
    {
        if (auto error = record(" queue" + std::to_string(slot)); !error.ok()) {
            return error;
        }
        MNE_CHECK(pending[slot].empty());
        pending[slot] = buffer;
        return {};
    }

    StreamExpected<std::size_t> wait(std::size_t slot, std::chrono::milliseconds timeout)
    {
        MNE_CHECK(timeout == 5ms);
        if (auto error = record(" wait" + std::to_string(slot)); !error.ok()) {
            return error;
        }
        if (serial == trace.late) {
            trace.late.clear();
            return StreamErrorCode::Timeout;
        }
        auto buffer = pending[slot];
        if (buffer.empty()) {
            return StreamErrorCode::InvalidState; // a successful wait consumes the event
        }
        pending[slot] = {};
        buffer.front() = static_cast<std::byte>(serial.front());
        buffer.back() = static_cast<std::byte>(slot);
        return buffer.size() - (serial == trace.shortTransfer ? 1 : 0);
    }

    void drain(std::size_t slot)
    {
        MNE_CHECK(!pending[slot].empty());
        pending[slot] = {};
        record(" drain" + std::to_string(slot));
    }

    StreamExpected<double> impedance(std::uint8_t input)
    {
        return (serial == "A" ? 1000.0 : 2000.0) + input;
    }
};

} // namespace

class TestAcqDriverProtocols
{
public:
    void brainAmpLifecycle()
    {
        FakeAdapter io;
        const BrainAmpSetup setup{{0, 32}, 2};
        {
            BrainAmpDriver<FakeAdapter&> driver(io, true, 1080001);
            MNE_COMPARE(driver.description(), std::string("USB adapter, driver 1.08.0001"));
            const auto slots = driver.amplifiers();
            MNE_COMPARE(slots[0], BrainAmpAmplifier::Standard);
            MNE_COMPARE(slots[1], BrainAmpAmplifier::DcMrPlus);
            MNE_COMPARE(slots[2], BrainAmpAmplifier::None);
            MNE_VERIFY(driver.setup(setup).ok());
            MNE_VERIFY(driver.start().ok());
            driver.stop();
            driver.stop();
            MNE_VERIFY(driver.start().ok());
        }
        MNE_COMPARE(io.calls, std::vector<std::string>({"configure", "active high", "start", "stop", "start", "stop", "close"}));
        io.calls.clear();
        io.failure = StreamErrorCode::DeviceIo;
        {
            BrainAmpDriver<FakeAdapter&> driver(io, false, 2000003);
            MNE_COMPARE(driver.description(), std::string("ISA/PCI adapter, driver 2.00.0003"));
            MNE_COMPARE(driver.amplifiers()[0], BrainAmpAmplifier::None);
            MNE_VERIFY(driver.setup(setup) == StreamErrorCode::DeviceIo);
            MNE_VERIFY(driver.start() == StreamErrorCode::DeviceIo);
        }
        MNE_COMPARE(io.calls, std::vector<std::string>({"configure", "start", "close"}));
    }

    void brainAmpBlockPolling()
    {
        FakeAdapter io;
        BrainAmpDriver<FakeAdapter&> driver(io, true, 0);
        MNE_VERIFY(driver.setup(BrainAmpSetup{{0, 32}, 2}).ok());
        MNE_VERIFY(driver.start().ok());
        std::array<std::int16_t, 6> block{};
        io.state = StreamErrorCode::DeviceIo;
        MNE_VERIFY(!driver.read(block));
        io.state = 13;
        const auto fault = driver.read(block);
        MNE_VERIFY(!fault && fault.error() == StreamErrorCode::DeviceIo);
        MNE_VERIFY(fault.error().context().find("13") != std::string_view::npos);
        MNE_COMPARE(io.reads, 0);
        io.state = 0;
        io.bytes = StreamErrorCode::DeviceIo;
        MNE_VERIFY(!driver.read(block));
        // Two points of two signed channels plus a marker word each: 12 bytes, not 6.
        for (std::size_t count : {0U, 6U, 11U, 12U}) {
            io.bytes = count;
            const auto read = driver.read(block);
            MNE_VERIFY(read);
            MNE_COMPARE(*read, count == 12);
        }
        const std::array<std::int16_t, 6> expected = {-32768, 42, 0, 32767, -8, 512};
        MNE_COMPARE(block, expected);
    }

    void tmsiSdkContract()
    {
        FakeTMSi fake;
        fake.actualRate = 0;
        MNE_VERIFY(fake.setup({1000.0, false}).error() == StreamErrorCode::DeviceIo);
#if defined(TMSI_SDK_STUB)
        auto control = SharedLibrary::load({TMSI_SDK_STUB});
        MNE_VERIFY(control);
        const auto state = reinterpret_cast<int(__stdcall*)(int)>(control->symbol("test_state"));
        MNE_VERIFY(state);
        for (int scenario = 0; scenario <= 5; ++scenario) {
            MNE_COMPARE(state(scenario), 0);
            auto sdk = SharedLibrary::load({TMSI_SDK_STUB});
            MNE_VERIFY(sdk);
            auto opened = open_tmsi_library(std::move(*sdk));
            if (scenario >= 1 && scenario <= 4) {
                MNE_VERIFY(!opened);
                MNE_COMPARE(opened.error().code(), scenario == 1 ? StreamErrorCode::DeviceNotFound : StreamErrorCode::DeviceIo);
                continue;
            }
            MNE_VERIFY2(opened, opened ? "" : opened.error().text());
            auto& device = **opened;
            MNE_COMPARE(device.description(), std::string("Refa 123"));
            const auto channels = device.channels();
            MNE_COMPARE(channels.size(), 3U);
            MNE_COMPARE(channels[0].name, std::string("Cz"));
            MNE_COMPARE(channels[0].unit, TMSiUnit::Volt);
            MNE_COMPARE(channels[1].type, TMSiChannelType::Dig);
            MNE_COMPARE(channels[2].type, TMSiChannelType::Aux);
            const auto rate = device.setup({1000.1256, true});
            MNE_VERIFY(rate);
            MNE_COMPARE(*rate, 1024.25);
            if (scenario == 5) {
                const auto failed = device.impedances(100ms);
                MNE_VERIFY(!failed && failed.error().text().contains("731"));
                continue;
            }
            const auto impedance = device.impedances(100ms);
            MNE_VERIFY(impedance);
            MNE_COMPARE(*impedance, std::vector<double>({4380.0}));
            MNE_VERIFY(device.start().ok());
            std::array<std::int32_t, 6> frames{};
            const auto read = device.read(frames);
            MNE_VERIFY(read && *read == 2);
            MNE_COMPARE(frames[1], 7);
            MNE_COMPARE(frames[5], -17);
            const auto& eeg = channels.front();
            const auto volts = (frames[0] * eeg.gain + eeg.offset) * std::pow(10.0, eeg.exponent);
            MNE_VERIFY(std::abs(volts + 5e-6) < 1e-18);
            device.stop();
        }
        // Includes freeing the list and the format, leaving impedance mode, closing the session.
        MNE_COMPARE(state(-1), 0);
#endif
    }

    void tmsiRateAndFrames()
    {
        FakeTMSi device;
        const auto rate = device.setup({1000.1256, true});
        MNE_VERIFY(rate);
        MNE_COMPARE(device.calls, std::vector<std::string>({"normal", "average", "rate"}));
        MNE_COMPARE(device.requestedRate, 1000126U);
        MNE_COMPARE(*rate, 1024.25);
        MNE_VERIFY(device.start().ok());
        std::array<std::int32_t, 8> frames{};
        const auto got = device.read(frames);
        MNE_VERIFY(got && *got == 2);
        MNE_COMPARE(frames[4], 4);
        device.bytes = 0;
        const auto empty = device.read(frames);
        MNE_VERIFY(empty && *empty == 0);
        // Four 32-bit channels: neither a partial frame nor a third frame fits this read.
        for (std::size_t count : {1U, 20U, 48U}) {
            device.bytes = count;
            MNE_VERIFY(device.read(frames).error() == StreamErrorCode::DeviceIo);
        }
        device.stop();
    }

    void tmsiImpedances()
    {
        FakeTMSi device;
        MNE_VERIFY(device.setup({512.5, false}));
        device.calls.clear();
        const auto result = device.impedances(0ms);
        MNE_VERIFY(result);
        // First frame only, ExG at indices 1 and 3 in device order. Signal calibration does not apply to ohms.
        MNE_COMPARE(*result, std::vector<double>({5600.0, 2300.0}));
        MNE_COMPARE(device.calls, std::vector<std::string>({"impedance", "rate", "start", "read", "stop", "normal"}));
        MNE_COMPARE(device.requestedRate, 512500U);
    }

    void tmsiRestoresModeOnFailure()
    {
        for (const char* operation : {"impedance", "rate", "start", "read", "normal", "timeout"}) {
            FakeTMSi device;
            MNE_VERIFY(device.setup({}));
            device.calls.clear();
            device.failAt = operation;
            if (device.failAt == "timeout") {
                device.bytes = 0;
            }
            const auto result = device.impedances(0ms);
            MNE_VERIFY(!result);
            if (device.failAt == "timeout") {
                MNE_VERIFY(result.error() == StreamErrorCode::Timeout);
            } else {
                MNE_VERIFY(result.error() == StreamErrorCode::DeviceIo);
                MNE_COMPARE(result.error().context(), std::string_view(operation));
            }
            if (device.failAt == "impedance") {
                MNE_COMPARE(device.calls, std::vector<std::string>({"impedance"}));
            } else {
                MNE_VERIFY(device.calls.size() >= 3);
                MNE_COMPARE(device.calls[device.calls.size() - 2], std::string("stop"));
                MNE_COMPARE(device.calls.back(), std::string("normal"));
            }
        }
    }

#if defined(GUSBAMP_SDK_STUB)
    void gusbampNativeTransfers()
    {
        TemporaryDirectory folder;
        MNE_VERIFY(folder.is_valid());
        const auto file = folder.file_path("transfers.bin");
        std::array<char, 136> bytes{};
        const std::array<float, 9> first{1, 2, 0, -3, 4, 17, 5, 6, 0};
        const std::array<float, 6> second{11, 12, 13, 14, 15, -16};
        std::memcpy(bytes.data() + 38, first.data(), sizeof(first));
        std::memcpy(bytes.data() + 74 + 38, second.data(), sizeof(second));
        {
            std::ofstream out(file, std::ios::binary);
            out.write(bytes.data(), bytes.size());
            MNE_VERIFY(out.good());
        }
        auto control = SharedLibrary::load({GUSBAMP_SDK_STUB});
        MNE_VERIFY(control);
        const auto configure = reinterpret_cast<int(__stdcall*)(const wchar_t*, int)>(control->symbol("test_config"));
        MNE_VERIFY(configure);
        for (int scenario = 0; scenario <= 4; ++scenario) {
            MNE_COMPARE(configure(file.c_str(), scenario), 0);
            auto sdk = SharedLibrary::load({GUSBAMP_SDK_STUB});
            MNE_VERIFY(sdk);
            const std::vector<std::string> units = scenario == 1 || scenario == 4 ? std::vector<std::string>{} : std::vector<std::string>{"UB-A", "UB-B"};
            auto opened = open_gusbamp_library(std::move(*sdk), units);
            if (scenario == 1) {
                MNE_VERIFY(!opened && opened.error() == StreamErrorCode::DeviceIo);
                continue;
            }
            MNE_VERIFY2(opened, opened ? "" : opened.error().text());
            auto& device = **opened;
            if (scenario == 4) {
                MNE_COMPARE(device.serials(), std::vector<std::string>({"UB-A"}));
                continue;
            }
            const GUSBampSetup setup{{2, 15}, 1200, 3, true};
            const auto ohms = device.impedances(setup.inputs);
            MNE_VERIFY(ohms);
            MNE_COMPARE(*ohms, std::vector<double>({5002, 5015, 6002, 6015}));
            const auto started = device.start(setup);
            if (scenario == 2) {
                MNE_VERIFY(!started.ok() && started.text().contains("817"));
                continue;
            }
            MNE_VERIFY2(started.ok(), started.text());
            if (scenario == 3) {
                const auto failed = device.read(1s);
                MNE_VERIFY(!failed && failed.error().text().contains("58 of 62 bytes"));
                continue;
            }
            // Cross two complete wraps of the real Windows OVERLAPPED queue.
            for (int i = 0; i < 10; ++i) {
                const auto transfer = device.read(1s);
                MNE_VERIFY(transfer && transfer->size() == 2);
                MNE_COMPARE((*transfer)[0].size(), 74U);
                MNE_COMPARE((*transfer)[1].size(), 62U);
                MNE_COMPARE(std::memcmp((*transfer)[0].data(), bytes.data(), 74), 0);
                MNE_COMPARE(std::memcmp((*transfer)[1].data(), bytes.data() + 74, 62), 0);
            }
            device.stop();
        }
        MNE_COMPARE(configure(file.c_str(), -1), 0);
    }
#endif

    void gusbampSynchronizedTransfers()
    {
#if defined(GUSBAMP_SDK_STUB)
        gusbampNativeTransfers();
#endif
        UnitTrace trace;
        GUSBampDriver<FakeUnit> driver;
        driver.addUnit({trace, "A"});
        driver.addUnit({trace, "B"});
        const GUSBampSetup setup{{2, 15}, 1200, 3, true};
        MNE_VERIFY(driver.start(setup).ok());
        const std::vector<std::string> startup = {"A master", "B slave", "B prepare0", "B prepare1", "B prepare2", "B prepare3",
                                                  "B start", "B queue0", "B queue1", "B queue2", "B queue3", "A prepare0",
                                                  "A prepare1", "A prepare2", "A prepare3", "A start", "A queue0", "A queue1", "A queue2", "A queue3"};
        MNE_COMPARE(trace.calls, startup);
        MNE_VERIFY(driver.impedances(setup.inputs).error() == StreamErrorCode::InvalidState);
        trace.calls.clear();
        trace.late = "B";
        MNE_VERIFY(driver.read(5ms).error() == StreamErrorCode::Timeout);
        const auto first = driver.read(5ms);
        MNE_VERIFY(first && first->size() == 2);
        MNE_COMPARE(trace.calls, std::vector<std::string>({"A wait0", "B wait0", "B wait0"}));
        // Header + 3 scans of 2 floats on both units, plus one trigger float per scan only on the master.
        MNE_COMPARE((*first)[0].size(), std::size_t{74});
        MNE_COMPARE((*first)[1].size(), std::size_t{62});
        MNE_COMPARE((*first)[0].front(), std::byte{'A'});
        MNE_COMPARE((*first)[1].front(), std::byte{'B'});
        const auto* initialBuffer = (*first)[0].data();
        for (std::size_t i = 1; i <= 4; ++i) {
            const auto next = driver.read(5ms);
            MNE_VERIFY(next && next->size() == 2);
            MNE_COMPARE((*next)[0].back(), static_cast<std::byte>(i % 4));
            MNE_COMPARE((*next)[1].back(), static_cast<std::byte>(i % 4));
            MNE_COMPARE((*next)[0].data() == initialBuffer, i == 4);
        }
        driver.stop();
        const auto ohms = driver.impedances(setup.inputs);
        MNE_VERIFY(ohms);
        MNE_COMPARE(*ohms, std::vector<double>({1002, 1015, 2002, 2015}));
    }

    void gusbampStartupRollback()
    {
        UnitTrace trace;
        const GUSBampSetup setup{{1}, 1200, 1, false};
        {
            GUSBampDriver<FakeUnit> driver;
            driver.addUnit({trace, "A"});
            GUSBampSetup invalid = setup;
            invalid.inputs.resize(17);
            MNE_VERIFY(driver.start(invalid) == StreamErrorCode::InvalidParameter);
            invalid = setup;
            invalid.scans = 0;
            MNE_VERIFY(driver.start(invalid) == StreamErrorCode::InvalidParameter);
            MNE_VERIFY(trace.calls.empty());
            trace.failAt = "A prepare2";
            MNE_VERIFY(driver.start(setup) == StreamErrorCode::DeviceIo);
            MNE_COMPARE(trace.calls, std::vector<std::string>({"A master", "A prepare0", "A prepare1", "A prepare2", "A release0", "A release1"}));
            trace.calls.clear();
            trace.failAt = "A queue1";
            MNE_VERIFY(driver.start(setup) == StreamErrorCode::DeviceIo);
            driver.stop();
            const std::vector<std::string> rollback = {"A master", "A prepare0", "A prepare1", "A prepare2", "A prepare3", "A start",
                                                       "A queue0", "A queue1", "A drain0", "A stop", "A release0", "A release1", "A release2", "A release3"};
            MNE_COMPARE(trace.calls, rollback);
            trace.failAt.clear();
            MNE_VERIFY(driver.start(setup).ok());
            trace.shortTransfer = "A";
            const auto result = driver.read(5ms);
            MNE_VERIFY(!result && result.error() == StreamErrorCode::DeviceIo);
            MNE_VERIFY(result.error().context().find("41 of 42 bytes") != std::string_view::npos);
            trace.calls.clear();
        }
        const std::vector<std::string> shutdown = {"A drain1", "A drain2", "A drain3", "A stop", "A release0", "A release1", "A release2", "A release3", "A close"};
        MNE_COMPARE(trace.calls, shutdown);
    }
};

MNE_TEST_MAIN(TestAcqDriverProtocols, MNE_TEST(brainAmpLifecycle), MNE_TEST(brainAmpBlockPolling), MNE_TEST(tmsiSdkContract), MNE_TEST(tmsiRateAndFrames),
              MNE_TEST(tmsiImpedances), MNE_TEST(tmsiRestoresModeOnFailure), MNE_TEST(gusbampSynchronizedTransfers), MNE_TEST(gusbampStartupRollback))
