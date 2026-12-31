//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     unicorn_backend.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    g.tec Unicorn Hybrid Black through the runtime C API, plus a hardware-free simulator.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/acq/devices/device_schemes.h>
#include <mne/acq/device_backend.h>
#include <mne/acq/device_registry.h>
#include <mne/acq/thread_policy.h>
#include <mne/acq/detail/shared_library.h>
#include <mne/acq/detail/device_uri_params.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::detail;

namespace
{

constexpr std::size_t kWidth = 17;
constexpr std::size_t kValidation = 16;
constexpr std::size_t kScans = 5;
constexpr unsigned kRate = 250;

// Local declarations of the Unicorn C API 4 ABI. Never include a vendor header in the SDK.
using Handle = std::uint64_t;
struct Channel
{
    char name[32]{};
    char unit[32]{};
    float range[2]{};
    std::int32_t enabled = 0;
};
struct Configuration
{
    Channel channels[kWidth];
};
static_assert(sizeof(Channel) == 76 && sizeof(Configuration) == 1292);

StreamError sdkError(std::string_view operation, int code)
{
    return {StreamErrorCode::DeviceIo, std::format("Unicorn {} failed (code {}). Check the serial number, pairing and Bluetooth connection.", operation, code)};
}

struct Api
{
    SharedLibrary library;
    float (*version)() = nullptr;
    int (*open)(const char*, Handle*) = nullptr;
    int (*close)(Handle*) = nullptr;
    int (*configuration)(Handle, Configuration*) = nullptr;
    int (*count)(Handle, std::uint32_t*) = nullptr;
    int (*index)(Handle, const char*, std::uint32_t*) = nullptr;
    int (*start)(Handle, std::int32_t) = nullptr;
    int (*read)(Handle, std::uint32_t, float*, std::uint32_t) = nullptr;
    int (*stop)(Handle) = nullptr;

    StreamError load(std::string_view path)
    {
        const auto candidates = path.empty()
            ? std::vector<std::string>{acqEnvironment("MNE_CPP_UNICORN_LIB"), acqSharedLibraryName("Unicorn"), acqSharedLibraryName("unicorn")}
            : std::vector<std::string>{std::string(path)};
        auto loaded = SharedLibrary::load(candidates);
        if (!loaded) {
            return {StreamErrorCode::BackendUnavailable, "Unicorn SDK not found. Set MNE_CPP_UNICORN_LIB or library= to Unicorn.dll or libunicorn.so, or try unicorn://?simulate=1."};
        }
        library = std::move(*loaded);
        const auto bind = [&](auto& function, const char* symbol) {
            function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(library.symbol(symbol));
            return function != nullptr;
        };
        if (!bind(version, "UNICORN_GetApiVersion") || !bind(open, "UNICORN_OpenDevice") ||
            !bind(close, "UNICORN_CloseDevice") || !bind(configuration, "UNICORN_GetConfiguration") ||
            !bind(count, "UNICORN_GetNumberOfAcquiredChannels") || !bind(index, "UNICORN_GetChannelIndex") ||
            !bind(start, "UNICORN_StartAcquisition") || !bind(read, "UNICORN_GetData") || !bind(stop, "UNICORN_StopAcquisition")) {
            return {StreamErrorCode::BackendUnavailable, "The library lacks required Unicorn C API functions. Specify a Unicorn 4.x library."};
        }
        const float v = version();
        if (!(v >= 4 && v < 5)) {
            return {StreamErrorCode::UnsupportedVersion, std::format("Unicorn API {} is unsupported. Use version 4.x.", v)};
        }
        return {};
    }
};

// Configuration entries are in physical sensor order. The API separately reports
// each enabled channel's index in the compact sample buffer.
bool describeChannel(StreamChannelInfo& channel, std::size_t sensor, std::string_view unit)
{
    if (sensor < 8) {
        channel.kind = StreamChannelKind::Eeg;
        channel.unit = StreamUnit::Volt;
        if (unit == "uV" || unit == "\xC2\xB5V" || unit == "\xCE\xBCV" || unit == "\xB5V") {
            channel.scale = 1e-6;
        } else if (unit == "mV") {
            channel.scale = 1e-3;
        } else if (unit != "V") {
            return false;
        }
    } else if (sensor < 11) {
        channel.kind = StreamChannelKind::Accelerometer;
        channel.unit = StreamUnit::MeterPerSecondSquared;
        if (unit == "g") {
            channel.scale = 9.80665;
        } else if (unit != "m/s^2" && unit != "m/s2") {
            return false;
        }
    } else if (sensor < 14) {
        channel.kind = StreamChannelKind::Gyroscope;
        channel.unit = StreamUnit::RadianPerSecond;
        if (unit == "deg/s" || unit == "\xC2\xB0/s" || unit == "\xB0/s") {
            channel.scale = std::numbers::pi / 180;
        } else if (unit != "rad/s") {
            return false;
        }
    } else {
        channel.kind = StreamChannelKind::Misc;
        channel.unit = StreamUnit::None;
        if (sensor == 14 && unit == "%") {
            channel.scale = 0.01;
        } else if (unit != "-" && !unit.empty() && unit != "1") {
            return false;
        }
    }
    return true;
}

class UnicornBackend final : public DeviceBackend
{
public:
    static StreamExpected<std::unique_ptr<DeviceBackend>> open(const DeviceURI& uri)
    {
        const auto simulate = paramBool(uri, "simulate", false);
        auto policy = paramThreadPolicy(uri);
        if (!simulate || !policy) {
            return !simulate ? simulate.error() : policy.error();
        }
        if (*simulate && (!uri.target.empty() || uri.param("library"))) {
            return StreamError(StreamErrorCode::InvalidParameter, "Use unicorn://?simulate=1 without a serial number or library.");
        }
        if (!*simulate && (uri.target.empty() || uri.target.size() >= 14 || uri.target.find('\0') != std::string::npos)) {
            return StreamError(StreamErrorCode::InvalidParameter, "Specify a paired Unicorn serial number of up to 13 characters, or use unicorn://?simulate=1.");
        }
        auto backend = std::make_unique<UnicornBackend>();
        backend->m_policy = std::move(*policy);
        backend->m_description = {"unicorn", "simulator", "g.tec Unicorn Hybrid Black simulator", uri.toString()};
        StreamInfo info;
        info.name = "eeg";
        info.sourceId = *simulate ? "unicorn:simulator" : "unicorn:" + uri.target;
        info.format = SampleFormat::Float32;
        info.layout = SampleLayout::Interleaved;
        info.sfreq = kRate;
        if (*simulate) {
            backend->simulateLayout(info);
        } else if (const auto error = backend->connect(uri, info); !error.ok()) {
            return error;
        }
        backend->m_width = info.channels.size();
        auto writer = backend->addInputStream(std::move(info));
        if (!writer) {
            return writer.error();
        }
        backend->m_writer = *writer;
        return std::unique_ptr<DeviceBackend>(std::move(backend));
    }

    ~UnicornBackend() override
    {
        stop();
        if (m_open) {
            m_api.close(&m_handle);
        }
    }

    DeviceDescription description() const override
    {
        return m_description;
    }

    std::vector<DeviceControlInfo> controls() const override
    {
        DeviceControlInfo missing;
        missing.id = "invalid_samples";
        missing.label = "Invalid samples";
        missing.group = "Signal quality";
        missing.description = "Scans rejected by the validation indicator since this device was opened.";
        missing.kind = DeviceControlKind::Status;
        missing.type = ControlValueType::Int;
        missing.minimum = 0;
        DeviceControlInfo simulated;
        simulated.id = "simulated";
        simulated.label = "Simulator active";
        simulated.group = "Signal quality";
        simulated.description = "True when no paired device is connected and the signal is simulated.";
        simulated.kind = DeviceControlKind::Status;
        simulated.type = ControlValueType::Bool;
        return {missing, simulated};
    }

    StreamExpected<ControlValue> readControl(std::size_t index) override
    {
        if (index == 0) {
            return ControlValue(m_invalid.load(std::memory_order_relaxed));
        }
        if (index == 1) {
            return ControlValue(!m_open);
        }
        return StreamErrorCode::NotSupported;
    }

    StreamError start() override
    {
        if (m_open) {
            if (const int code = m_api.start(m_handle, 0); code != 0) {
                return sdkError("start", code);
            }
        }
        m_stop.store(false, std::memory_order_relaxed);
        auto thread = start_thread(m_policy, [this] { run(); });
        if (!thread) {
            if (m_open) {
                m_api.stop(m_handle);
            }
            return thread.error();
        }
        m_thread = std::move(*thread);
        return {};
    }

    void stop() override
    {
        m_stop.store(true, std::memory_order_release);
        if (m_thread.joinable()) {
            m_thread.join();
            if (m_open) {
                if (const int code = m_api.stop(m_handle); code != 0) {
                    reportError(sdkError("stop", code));
                }
            }
        }
    }

private:
    StreamError connect(const DeviceURI& uri, StreamInfo& info)
    {
        if (const auto error = m_api.load(uri.param("library").value_or("")); !error.ok()) {
            return error;
        }
        if (const int code = m_api.open(uri.target.c_str(), &m_handle); code != 0) {
            return sdkError("open", code);
        }
        m_open = true;
        m_description.backendVersion = std::format("{}", m_api.version());
        m_description.device = "g.tec Unicorn Hybrid Black " + uri.target;
        Configuration config;
        std::uint32_t width = 0;
        if (const int code = m_api.configuration(m_handle, &config); code != 0) {
            return sdkError("read configuration", code);
        }
        if (const int code = m_api.count(m_handle, &width); code != 0) {
            return sdkError("read channel count", code);
        }
        if (width == 0 || width > kWidth || !config.channels[15].enabled || !config.channels[kValidation].enabled) {
            return {StreamErrorCode::UnsupportedFormat, "Enable the Unicorn counter and validation indicator to detect missing samples."};
        }
        info.channels.resize(width);
        std::size_t count = 0;
        bool eeg = false;
        for (std::size_t sensor = 0; sensor < kWidth; ++sensor) {
            const auto& c = config.channels[sensor];
            if (!c.enabled) {
                continue;
            }
            if (!c.name[0] || !std::memchr(c.name, 0, sizeof(c.name)) || !std::memchr(c.unit, 0, sizeof(c.unit))) {
                return {StreamErrorCode::UnsupportedFormat, "Invalid Unicorn channel description."};
            }
            std::uint32_t index = 0;
            if (const int code = m_api.index(m_handle, c.name, &index); code != 0) {
                return sdkError("read channel index", code);
            }
            if (index >= width || !info.channels[index].name.empty()) {
                return {StreamErrorCode::UnsupportedFormat, "Unicorn returned an invalid or repeated channel index."};
            }
            auto& channel = info.channels[index];
            channel.name = c.name;
            if (!describeChannel(channel, sensor, c.unit)) {
                return {StreamErrorCode::UnsupportedFormat, "Unrecognized unit for Unicorn channel " + channel.name};
            }
            if (std::isfinite(c.range[0]) && std::isfinite(c.range[1]) && c.range[0] < c.range[1]) {
                channel.rangeMin = c.range[0] * channel.scale;
                channel.rangeMax = c.range[1] * channel.scale;
            }
            if (sensor == kValidation) {
                m_validation = index;
            }
            m_signal[index] = sensor < 14;
            eeg |= sensor < 8;
            ++count;
        }
        if (!eeg || count != width) {
            return {StreamErrorCode::UnsupportedFormat, "Check the enabled Unicorn EEG channels and acquired channel count."};
        }
        return {};
    }

    void simulateLayout(StreamInfo& info)
    {
        constexpr std::array<const char*, kWidth> labels{"EEG 1", "EEG 2", "EEG 3", "EEG 4", "EEG 5", "EEG 6", "EEG 7", "EEG 8",
                                                         "Accelerometer X", "Accelerometer Y", "Accelerometer Z", "Gyroscope X", "Gyroscope Y", "Gyroscope Z", "Battery Level", "Counter", "Validation Indicator"};
        for (std::size_t i = 0; i < kWidth; ++i) {
            auto& channel = info.channels.emplace_back();
            channel.name = labels[i];
            const auto unit = i < 8 ? "uV" : i < 11 ? "g"
                : i < 14                            ? "deg/s"
                : i == 14                           ? "%"
                                                    : "-";
            describeChannel(channel, i, unit);
            m_signal[i] = i < 14;
        }
    }

    void run()
    {
        using Clock = std::chrono::steady_clock;
        using Ns = std::chrono::nanoseconds;
        auto next = Clock::now();
        std::array<float, kWidth * kScans> block{};
        for (std::uint64_t first = 0; !m_stop.load(std::memory_order_acquire); first += kScans) {
            if (m_open) {
                // Buffer length is the number of floats, not bytes.
                const auto size = static_cast<std::uint32_t>(kScans * m_width);
                if (const int code = m_api.read(m_handle, kScans, block.data(), size); code != 0) {
                    reportError(sdkError("read", code));
                    return;
                }
            } else {
                next += std::chrono::milliseconds(1000 * kScans / kRate);
                std::this_thread::sleep_until(next);
                for (std::size_t s = 0; s < kScans; ++s) {
                    const auto n = first + s;
                    auto* values = block.data() + kWidth * s;
                    for (std::size_t c = 0; c < 8; ++c) {
                        values[c] = static_cast<float>(25 * std::sin(2 * std::numbers::pi * (10.0 * static_cast<double>(n % kRate) / kRate + static_cast<double>(c) / 8)));
                    }
                    values[10] = 1;
                    values[14] = 95;
                    values[15] = static_cast<float>(n % 16777216);
                    values[kValidation] = 1;
                }
            }
            if (first == 0) {
                ClockModel clock;
                clock.sfreq = kRate;
                clock.anchorHostNs = std::chrono::duration_cast<Ns>(Clock::now().time_since_epoch()).count();
                clock.anchorSample = m_writer->writePosition() + kScans - 1;
                clock.utcOffsetNs = std::chrono::duration_cast<Ns>(std::chrono::system_clock::now().time_since_epoch()).count() - clock.anchorHostNs;
                clock.source = m_open ? ClockSource::Host : ClockSource::Nominal;
                m_writer->setClock(clock);
            }
            while (!m_stop.load(std::memory_order_acquire)) {
                auto view = m_writer->beginWrite(kScans, std::chrono::milliseconds(1));
                if (!view) {
                    if (view.error() == StreamErrorCode::Timeout) {
                        continue;
                    }
                    reportError(view.error());
                    return;
                }
                std::size_t scan = 0;
                for (std::size_t p = 0; p < view->partCount(); ++p) {
                    const auto& part = view->part(p);
                    for (std::size_t s = 0; s < part.samples; ++s, ++scan) {
                        auto* values = block.data() + scan * m_width;
                        // The SDK advances the counter even when it fabricates a scan during a dropout.
                        // Keep its auxiliary readings, but never present interpolated EEG or motion as measured.
                        if (values[m_validation] != 1) {
                            for (std::size_t c = 0; c < m_width; ++c) {
                                if (m_signal[c]) {
                                    values[c] = std::numeric_limits<float>::quiet_NaN();
                                }
                            }
                            DeviceControlEvent alert;
                            alert.kind = DeviceControlEventKind::Alert;
                            alert.severity = ControlSeverity::Warning;
                            alert.control = 0;
                            alert.value = m_invalid.fetch_add(1, std::memory_order_relaxed) + 1;
                            alert.sample = m_writer->writePosition() + scan;
                            alert.setMessage("Unicorn validation failed. EEG and motion samples marked missing.");
                            publishControlEvent(alert);
                        }
                        std::memcpy(part.at(0, s), values, m_width * sizeof(float));
                    }
                }
                m_writer->commit(kScans);
                break;
            }
        }
    }

    Api m_api;
    Handle m_handle = 0;
    bool m_open = false;
    DeviceDescription m_description;
    ThreadPolicy m_policy;
    StreamWriter* m_writer = nullptr;
    std::size_t m_width = 0;
    std::size_t m_validation = kValidation;
    std::array<bool, kWidth> m_signal{};
    std::thread m_thread;
    std::atomic<bool> m_stop{false};
    std::atomic<std::int64_t> m_invalid{0};
};

DeviceSchemeInfo schemeInfo()
{
    DeviceSchemeInfo info;
    info.scheme = "unicorn";
    info.description = "g.tec Unicorn Hybrid Black at 250 Hz. Use a paired serial number as the target or try the simulator.";
    info.exampleUri = "unicorn://?simulate=1";
    info.parameters = {
        {"simulate", "bool", "0", "Simulate eight EEG channels, motion, battery, counter and validation without hardware."},
        {"library", "string", "", "Path to Unicorn.dll or libunicorn.so. Defaults to MNE_CPP_UNICORN_LIB then the system loader."},
        {"cpus", "string", "", "Comma-separated CPUs for the reader thread."},
        {"priority", "string", "normal", "Reader thread priority: normal, high or realtime."},
    };
    return info;
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

StreamError mne::register_unicorn_scheme()
{
    static const StreamError result = DeviceRegistry::instance().registerScheme(schemeInfo(), &UnicornBackend::open);
    return result;
}
