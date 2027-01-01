//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     acq_soak.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Verify paced synthetic, FIFF, BrainFlow synthetic board and LSL streams sample by sample.
 *
 * Gap runs hold the producer exactly: the checked reader stops at sample P and the producer may commit up to
 * P + K + capacity only, so the oldest retained sample is then P + K and the reader must report exactly K lost
 * samples. A gate follows the checked reader and advances to P + K for the gap. The producer waits for space
 * there. synthetic:// and fiff:// round K up to whole blocks. brainflow://-1 can publish a prefix of a batch
 * up to the exact gate position. lsl:// is held by its outlet, which
 * pushes up to P + K + capacity and stops, while the ring overwrites what the stalled reader has not taken, as with
 * a live device. The checked reader then drains the ring before the producer goes on.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "acq_soak.h"
#include "acq_allocations.h"
#include "acq_backend_timing.h"
#include "acq_cpu.h"

#include <mne/acq/acq.h>
#if defined(MNE_ACQ_BENCH_RECORDING) // the FIFF bridge brings fiff://
#include <mne/acq/fiff/acq_fiff.h>
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

namespace acqbench
{
namespace
{
using Clock = std::chrono::steady_clock;

constexpr std::size_t kMaxView = 4096;            // samples per view of the checked reader
constexpr auto kHeld = 100ms;                     // a producer that commits nothing for this long while it may not is held
constexpr double kInjectAfterSeconds = 1.0;       // data read before the gap
constexpr std::chrono::seconds kGapPatience{120}; // a loaded machine may take this long to reach the hold point
constexpr std::uint64_t kNoLimit = std::numeric_limits<std::uint64_t>::max();

double secondsSince(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

/** Copies the samples of @p view frame by frame (all channels of a sample, then the next sample) to @p out. */
void gather(const SampleBlock& view, std::size_t sampleBytes, std::byte* out) noexcept
{
    const std::size_t frame = view.channelCount() * sampleBytes;
    for (std::size_t p = 0; p < view.partCount(); ++p) {
        const SampleBlockReadPart& part = view.part(p);
        if (part.channelStride == static_cast<std::ptrdiff_t>(sampleBytes) &&
            part.sampleStride == static_cast<std::ptrdiff_t>(frame)) {
            std::memcpy(out, part.data, part.samples * frame);
            out += part.samples * frame;
            continue;
        }
        for (std::size_t s = 0; s < part.samples; ++s) {
            for (std::size_t c = 0; c < view.channelCount(); ++c) {
                std::memcpy(out, part.at(c, s), sampleBytes);
                out += sampleBytes;
            }
        }
    }
}

/** What a source must have sent: checks delivered samples against it. */
class Oracle
{
public:
    Oracle() = default;
    virtual ~Oracle() = default;
    Oracle(const Oracle&) = delete;
    Oracle& operator=(const Oracle&) = delete;
    Oracle(Oracle&&) = delete;
    Oracle& operator=(Oracle&&) = delete;

    /**
     * Checks @p n delivered samples from stream sample @p first on.
     *
     * @param[in] first    Sample index of the first frame.
     * @param[in] n        Frames.
     * @param[in] frames   The frames, all channels of a sample next to each other.
     *
     * @return Samples whose data are wrong.
     */
    virtual std::uint64_t check(std::uint64_t first, std::size_t n, const std::byte* frames) = 0;

    /** @return Samples missing from the sequence by the payload, or nothing where the sample index is the payload. */
    [[nodiscard]] virtual std::optional<std::uint64_t> payloadLost() const
    {
        return std::nullopt;
    }
};

/** Opens @p uri and attaches a gating reader, so the source waits for it (an unpaced, lossless replay). */
StreamExpected<std::pair<AcquisitionDevice, StreamReader>> openGated(const std::string& uri, std::size_t frameBytes)
{
    auto device = AcquisitionDevice::open(uri);
    if (!device) {
        return device.error();
    }
    if (device->stream().info()->frameBytes() != frameBytes) {
        return StreamError(StreamErrorCode::ShapeMismatch, uri + " has other frames than the checked stream");
    }
    StreamReaderOptions gating;
    gating.gating = true;
    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless, gating);
    if (!reader) {
        return reader.error();
    }
    if (const StreamError started = device->start(); !started.ok()) {
        return started;
    }
    return std::pair<AcquisitionDevice, StreamReader>(std::move(*device), std::move(*reader));
}

/** Fixed software-only sessions. Never accept device URIs or library overrides from the command line. */
struct Amplifier
{
    std::string_view scheme;
    std::string_view uri;
    StreamError (*registerScheme)();
    SampleFormat format;
    std::size_t channels;
    std::size_t inputs;
    std::size_t block;
    double rate;
    std::size_t meg = 0;

    [[nodiscard]] std::size_t referenceChannels() const
    {
        return scheme == "natus" ? inputs : inputs + 1; // optional synthetic stimulus row
    }
};

const Amplifier* amplifier(std::string_view scheme)
{
    static const Amplifier sessions[]{
        {"brainamp", "brainamp://?simulate=1&channels=8&seed=3&block=50", register_brainamp_scheme, SampleFormat::Int16, 9, 8, 50, 5000.0},
        {"gusbamp", "gusbamp://UB-1,UB-2?simulate=1&inputs=1-4&trigger=1&rate=256&seed=3", register_gusbamp_scheme, SampleFormat::Float32, 9, 8, 16, 256.0},
        {"tmsi", "tmsi://?simulate=1&exg=8&rate=1024&seed=3&block=8", register_tmsi_scheme, SampleFormat::Int32, 18, 16, 8, 1024.0},
        {"eego", "eego://?simulate=1&reference=8&bipolar=2&rate=500&seed=3", register_eego_scheme, SampleFormat::Float64, 12, 10, 5, 500.0},
        {"unicorn", "unicorn://?simulate=1", register_unicorn_scheme, SampleFormat::Float32, 17, 8, 5, 250.0},
        {"natus", "natus://?simulate=1&channels=6&rate=512&block=32&seed=3", register_natus_scheme, SampleFormat::Float32, 6, 6, 32, 512.0},
        {"neuromag", "neuromag://?simulate=1&meg=4&eeg=2&rate=500&buffer=10&seed=3", register_neuromag_scheme, SampleFormat::Int32, 7, 6, 10, 500.0, 4},
        {"ftbuffer", "ftbuffer://?simulate=1&meg=4&eeg=2&rate=500&block=10&seed=3", register_ftbuffer_scheme, SampleFormat::Float32, 7, 6, 10, 500.0, 4},
        {"babymeg", "babymeg://?simulate=1&meg=3&ref=1&rate=500&samples=50&seed=3", register_babymeg_scheme, SampleFormat::Float32, 13, 4, 50, 500.0, 4}};
    for (const auto& session : sessions) {
        if (scheme == session.scheme)
            return &session;
    }
    return nullptr;
}

/** Verify the declared SI conversion independently of the payload and on both opens. */
bool matches_layout(const Amplifier& amp, const StreamInfo& info)
{
    if (info.sfreq != amp.rate || info.format != amp.format || info.channelCount() != amp.channels)
        return false;
    for (std::size_t c = 0; c < amp.channels; ++c) {
        auto kind = StreamChannelKind::Misc;
        auto unit = StreamUnit::None;
        double scale = 1.0;
        double offset = 0.0;
        const auto& channel = info.channels[c];
        if (c < amp.meg) {
            kind = StreamChannelKind::Meg;
            unit = StreamUnit::Tesla;
            if (!channel.fiff || channel.fiff->coordFrame != 1)
                return false;
            if (amp.scheme == "babymeg") {
                const bool ref = c == 3;
                const auto& loc = channel.fiff->loc;
                const auto radius = ref ? 0.095 : 0.075;
                if (channel.fiff->coilType != (ref ? 7003 : 7002) || channel.fiff->kind != (ref ? 301 : 1) ||
                    !(std::abs(std::hypot(loc[0], loc[1], loc[2]) - radius) < 1e-6))
                    return false;
                scale = 2.0 * static_cast<double>(1e-13F);
            } else {
                if (channel.fiff->coilType != 3024)
                    return false;
                scale = amp.scheme == "ftbuffer" ? 1.0 : static_cast<double>(1e-15F);
            }
        } else if (amp.scheme == "babymeg") {
            kind = StreamChannelKind::Stim;
            unit = c == 12 ? StreamUnit::None : StreamUnit::Volt;
        } else if (c < amp.inputs) {
            kind = c < 8 ? StreamChannelKind::Eeg : StreamChannelKind::Misc;
            unit = StreamUnit::Volt;
            if (amp.scheme == "tmsi") {
                scale = c < 12 ? 0.0715256e-6 : 1e-6;
                offset = c < 12 ? 0.0 : 100e-6;
            } else if (amp.scheme == "brainamp" || amp.scheme == "natus") {
                scale = 100e-9;
            } else if (amp.scheme == "neuromag" || amp.scheme == "ftbuffer") {
                if (!channel.fiff || channel.fiff->coordFrame != 4)
                    return false;
                scale = amp.scheme == "ftbuffer" ? 1.0 : static_cast<double>(1e-8F);
            } else if (amp.scheme != "eego") {
                scale = 1e-6;
            }
        } else if (amp.scheme == "unicorn") {
            if (c < 11) {
                kind = StreamChannelKind::Accelerometer;
                unit = StreamUnit::MeterPerSecondSquared;
                scale = 9.80665;
            } else if (c < 14) {
                kind = StreamChannelKind::Gyroscope;
                unit = StreamUnit::RadianPerSecond;
                scale = std::numbers::pi / 180;
            } else if (c == 14) {
                scale = 0.01;
            }
        } else if (c == amp.inputs) {
            kind = StreamChannelKind::Stim;
        } else if (amp.scheme == "tmsi") {
            unit = StreamUnit::Unknown;
        }
        const auto matches = [](double actual, double expected) {
            return std::abs(actual - expected) <= 4 * std::numeric_limits<double>::epsilon() * std::abs(expected);
        };
        if (channel.kind != kind || channel.unit != unit || !matches(channel.scale, scale) || !matches(channel.offset, offset))
            return false;
    }
    return true;
}

template<typename T>
double value_at(const std::byte* frame, std::size_t channel)
{
    T value;
    std::memcpy(&value, frame + channel * sizeof(T), sizeof(T));
    return static_cast<double>(value);
}

/** Compare each native wire frame with the same seeded synthetic session in SI units, including trigger and ramp. */
bool matches_frame(const Amplifier& amp, const std::byte* frame, const std::byte* reference, std::uint64_t sample)
{
    if (amp.scheme == "neuromag" || amp.scheme == "ftbuffer") {
        // The generator writes EEG before MEG. Neuromag publishes MEG before EEG.
        for (std::size_t c = 0; c < amp.inputs; ++c) {
            const bool meg = c < amp.meg;
            const auto row = meg ? c + amp.inputs - amp.meg : c - amp.meg;
            const double step = static_cast<double>(meg ? 1e-15F : 1e-8F);
            const double expected = value_at<float>(reference, row);
            if (amp.scheme == "ftbuffer") {
                // neuromag2ft relays SI floats after the ADC has quantized each channel.
                if (value_at<float>(frame, c) != static_cast<float>(std::nearbyint(expected / step) * step))
                    return false;
            } else if (!(std::abs(value_at<std::int32_t>(frame, c) * step - expected) <= 0.5 * step + 1e-30)) {
                return false;
            }
        }
        const auto trigger = amp.scheme == "ftbuffer" ? value_at<float>(frame, amp.inputs) : value_at<std::int32_t>(frame, amp.inputs);
        return trigger == value_at<float>(reference, amp.inputs);
    }
    if (amp.scheme == "babymeg") {
        for (std::size_t c = 0; c < amp.meg; ++c) {
            const auto tesla = value_at<float>(reference, c);
            const auto error = value_at<float>(frame, c) * (2.0 * static_cast<double>(1e-13F)) - tesla;
            if (!std::isfinite(tesla) || !(std::abs(error) <= 1e-6 * std::abs(tesla) + 1e-20))
                return false;
        }
        const auto trigger = value_at<float>(reference, amp.meg);
        if (!(trigger >= 0 && trigger <= 255) || value_at<float>(frame, 12) != trigger)
            return false;
        for (std::size_t bit = 0; bit < 8; ++bit) {
            const double volts = (static_cast<unsigned>(trigger) & (1U << bit)) ? 5.0 : 0.0;
            if (value_at<float>(frame, amp.meg + bit) != volts)
                return false;
        }
        return true;
    }
    for (std::size_t c = 0; c < amp.inputs; ++c) {
        const double volts = value_at<float>(reference, c);
        if (!std::isfinite(volts))
            return false;
        if (amp.format == SampleFormat::Int16) {
            if (std::abs(value_at<std::int16_t>(frame, c) * 100e-9 - volts) > 50e-9 + 1e-12)
                return false;
        } else if (amp.format == SampleFormat::Int32) {
            const double step = c < 12 ? 0.0715256e-6 : 1e-6;
            const double offset = c < 12 ? 0 : 100e-6;
            if (std::abs(value_at<std::int32_t>(frame, c) * step + offset - volts) > 0.5 * step + 1e-12)
                return false;
        } else if (amp.format == SampleFormat::Float32) {
            const auto raw = amp.scheme == "natus" ? volts / 1e-7 : volts * 1e6;
            if (value_at<float>(frame, c) != static_cast<float>(raw))
                return false;
        } else if (value_at<double>(frame, c) != volts) {
            return false;
        }
    }
    if (amp.scheme == "natus")
        return true;
    const double trigger = value_at<float>(reference, amp.inputs);
    switch (amp.format) {
        case SampleFormat::Int16:
            return value_at<std::int16_t>(frame, amp.inputs) == trigger;
        case SampleFormat::Int32:
            return value_at<std::int32_t>(frame, amp.inputs) == trigger && value_at<std::int32_t>(frame, amp.inputs + 1) == static_cast<double>(sample % 65536);
        case SampleFormat::Float32:
            return value_at<float>(frame, amp.inputs) == trigger;
        case SampleFormat::Float64:
            return value_at<double>(frame, amp.inputs) == trigger && value_at<double>(frame, amp.inputs + 1) == static_cast<double>(sample);
        default:
            return false;
    }
}

/** The Unicorn simulator emits eight 10 Hz phases in microvolts and a 24-bit sample count. */
class UnicornOracle final : public Oracle
{
public:
    std::uint64_t check(std::uint64_t first, std::size_t n, const std::byte* frames) override
    {
        std::uint64_t wrong = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto* frame = frames + i * 17 * sizeof(float);
            const auto sample = first + i;
            bool valid = true;
            for (std::size_t c = 0; c < 8; ++c) {
                const double phase = static_cast<double>(sample % 25) / 25 + static_cast<double>(c) / 8;
                const double expected = 25.0 * std::sin(2 * std::numbers::pi * phase);
                // One float ULP at the 25 microvolt peak.
                valid &= std::abs(value_at<float>(frame, c) - expected) <= 0x1p-19;
            }
            for (std::size_t c = 8; c < 14; ++c)
                valid &= value_at<float>(frame, c) == (c == 10 ? 1 : 0);
            valid &= value_at<float>(frame, 14) == 95 && value_at<float>(frame, 15) == static_cast<double>(sample % 16777216) &&
                value_at<float>(frame, 16) == 1;
            wrong += valid ? 0U : 1U;
        }
        return wrong;
    }
};

/** synthetic://: every sample is a function of seed, index and channel, so an unpaced session of the seed is the reference. */
class SessionOracle final : public Oracle
{
public:
    static StreamExpected<std::unique_ptr<Oracle>> open(const std::string& uri, std::size_t sampleBytes, std::size_t frameBytes, const Amplifier* amp = nullptr)
    {
        const auto referenceBytes = amp ? amp->referenceChannels() * sizeof(float) : frameBytes;
        auto opened = openGated(uri, referenceBytes);
        if (!opened) {
            return opened.error();
        }
        if (amp) {
            const auto info = opened->first.stream().info();
            if (info->format != SampleFormat::Float32 || info->channelCount() != amp->referenceChannels() || info->sfreq != amp->rate)
                return StreamErrorCode::ShapeMismatch;
        }
        return std::unique_ptr<Oracle>(new SessionOracle(std::move(*opened), amp ? sizeof(float) : sampleBytes, referenceBytes, frameBytes, amp));
    }

    ~SessionOracle() override
    {
        m_device.close();
    }

    SessionOracle(const SessionOracle&) = delete;
    SessionOracle& operator=(const SessionOracle&) = delete;
    SessionOracle(SessionOracle&&) = delete;
    SessionOracle& operator=(SessionOracle&&) = delete;

    std::uint64_t check(std::uint64_t first, std::size_t n, const std::byte* frames) override
    {
        while (m_position < first) { // samples the checked reader lost
            auto view = m_reader.acquire(1, 10s, static_cast<std::size_t>(std::min<std::uint64_t>(first - m_position, kMaxView)));
            if (!view) {
                return n;
            }
            m_position = view->firstSample() + view->sampleCount();
            static_cast<void>(m_reader.release(*view));
        }
        if (m_position != first) {
            return n;
        }
        std::uint64_t wrong = 0;
        std::size_t done = 0;
        while (done < n) {
            auto view = m_reader.acquire(1, 10s, n - done);
            if (!view) {
                return wrong + (n - done);
            }
            gather(*view, m_sampleBytes, m_frames.data());
            for (std::size_t i = 0; i < view->sampleCount(); ++i) {
                const auto* expected = m_frames.data() + i * m_referenceBytes;
                const auto* observed = frames + (done + i) * m_frameBytes;
                const bool valid = m_amp ? matches_frame(*m_amp, observed, expected, first + done + i) : std::memcmp(expected, observed, m_frameBytes) == 0;
                wrong += valid ? 0U : 1U;
            }
            done += view->sampleCount();
            m_position += view->sampleCount();
            static_cast<void>(m_reader.release(*view));
        }
        return wrong;
    }

private:
    SessionOracle(std::pair<AcquisitionDevice, StreamReader> opened, std::size_t sampleBytes, std::size_t referenceBytes, std::size_t frameBytes, const Amplifier* amp)
    : m_device(std::move(opened.first))
    , m_reader(std::move(opened.second))
    , m_sampleBytes(sampleBytes)
    , m_frameBytes(frameBytes)
    , m_referenceBytes(referenceBytes)
    , m_amp(amp)
    , m_frames(kMaxView * referenceBytes)
    {
    }

    AcquisitionDevice m_device;
    StreamReader m_reader;
    std::size_t m_sampleBytes;
    std::size_t m_frameBytes;
    std::size_t m_referenceBytes;
    const Amplifier* m_amp;
    std::vector<std::byte> m_frames;
    std::uint64_t m_position = 0;
};

/** fiff://: one unpaced pass over the file is the reference; the looped stream repeats it. */
class FileOracle final : public Oracle
{
public:
    static StreamExpected<std::unique_ptr<Oracle>> open(const std::string& uri, std::size_t sampleBytes, std::size_t frameBytes)
    {
        auto opened = openGated(uri, frameBytes);
        if (!opened) {
            return opened.error();
        }
        std::unique_ptr<FileOracle> oracle(new FileOracle(frameBytes));
        while (true) {
            auto view = opened->second.acquire(1, 30s, kMaxView);
            if (!view) {
                if (view.error().code() == StreamErrorCode::EndOfStream) {
                    break;
                }
                return StreamError(view.error().code(), "reading " + uri + ": " + view.error().text());
            }
            const std::size_t at = oracle->m_frames.size();
            oracle->m_frames.resize(at + view->sampleCount() * frameBytes);
            gather(*view, sampleBytes, oracle->m_frames.data() + at);
            static_cast<void>(opened->second.release(*view));
        }
        opened->first.close();
        oracle->m_length = oracle->m_frames.size() / frameBytes;
        if (oracle->m_length == 0) {
            return StreamError(StreamErrorCode::UnsupportedFormat, uri + " has no samples");
        }
        return std::unique_ptr<Oracle>(std::move(oracle));
    }

    std::uint64_t check(std::uint64_t first, std::size_t n, const std::byte* frames) override
    {
        std::uint64_t wrong = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t at = (first + i) % m_length;
            wrong += std::memcmp(m_frames.data() + at * m_frameBytes, frames + i * m_frameBytes, m_frameBytes) != 0 ? 1U : 0U;
        }
        return wrong;
    }

private:
    explicit FileOracle(std::size_t frameBytes)
    : m_frameBytes(frameBytes)
    {
    }

    std::size_t m_frameBytes;
    std::vector<std::byte> m_frames;
    std::uint64_t m_length = 0;
};

/**
 * lsl://: channel c of the sample with payload index i carries i * channels + c (float64, exact), so the payload
 * tells which samples are missing, whatever the sample index says.
 */
class PayloadOracle final : public Oracle
{
public:
    explicit PayloadOracle(std::size_t channels)
    : m_channels(channels)
    {
    }

    std::uint64_t check(std::uint64_t /*first*/, std::size_t n, const std::byte* frames) override
    {
        const std::span<const std::byte> bytes(frames, n * m_channels * sizeof(double));
        const auto sample = [&](std::size_t i, std::size_t c) {
            double value = 0.0;
            std::memcpy(&value, bytes.subspan((i * m_channels + c) * sizeof(double), sizeof(double)).data(), sizeof(double));
            return value;
        };
        std::uint64_t wrong = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double head = sample(i, 0);
            const double index = std::floor(head / static_cast<double>(m_channels));
            bool consistent = index >= 0.0 && index < static_cast<double>(std::numeric_limits<std::uint64_t>::max()) &&
                index * static_cast<double>(m_channels) == head;
            for (std::size_t c = 1; consistent && c < m_channels; ++c) {
                consistent = sample(i, c) == index * static_cast<double>(m_channels) + static_cast<double>(c);
            }
            const auto payload = consistent ? static_cast<std::uint64_t>(index) : 0;
            if (!consistent || payload < m_next) { // corrupted, repeated or out of order
                ++wrong;
                continue;
            }
            m_lost += payload - m_next;
            m_next = payload + 1;
        }
        return wrong;
    }

    /** Counts the samples after the last delivered one as missing, up to @p pushed. */
    void finish(std::uint64_t pushed)
    {
        if (pushed > m_next) {
            m_lost += pushed - m_next;
            m_next = pushed;
        }
    }

    [[nodiscard]] std::optional<std::uint64_t> payloadLost() const override
    {
        return m_lost;
    }

private:
    std::size_t m_channels;
    std::uint64_t m_next = 0;
    std::uint64_t m_lost = 0;
};

/** Holds the producer of a gap run: it may commit samples up to a given index only. */
class ProducerHold
{
public:
    ProducerHold() = default;
    virtual ~ProducerHold() = default;
    ProducerHold(const ProducerHold&) = delete;
    ProducerHold& operator=(const ProducerHold&) = delete;
    ProducerHold(ProducerHold&&) = delete;
    ProducerHold& operator=(ProducerHold&&) = delete;

    /**
     * Lets the producer commit up to (not including) sample @p end, and no further, whatever its timing.
     *
     * @param[in] end   First sample the producer may not commit.
     *
     * @return false if the producer cannot be held there (it is past it, or the hold failed).
     */
    virtual bool holdAt(std::uint64_t end) = 0;

    /** Lets the producer go on. */
    virtual void release() = 0;
};

/**
 * A gating reader that the checked reader's thread moves along with the checked reader: the producer never gets
 * more than one ring ahead of the checked reader, so nothing is lost by accident, and holdAt(end) moves it to
 * end - capacity, where the producer must wait for space before it commits past end. Being moved by the thread
 * that decides, it cannot run past the hold point, however the threads are scheduled.
 */
class Gate final : public ProducerHold
{
public:
    Gate(StreamReader reader, std::uint64_t capacity)
    : m_reader(std::move(reader))
    , m_capacity(capacity)
    {
    }

    /**
     * Consumes up to sample @p position, so the producer may commit up to @p position + capacity.
     *
     * @param[in] position   Sample the gate moves to; no further.
     *
     * @return false if the samples did not arrive in time or the stream failed.
     */
    bool follow(std::uint64_t position)
    {
        while (m_position < position) {
            auto view = m_reader.acquire(1, 30s, static_cast<std::size_t>(std::min<std::uint64_t>(position - m_position, kMaxView)));
            if (!view) {
                return false;
            }
            m_position = view->firstSample() + view->sampleCount();
            static_cast<void>(m_reader.release(*view));
        }
        return true;
    }

    bool holdAt(std::uint64_t end) override
    {
        return end >= m_capacity && m_position <= end - m_capacity && follow(end - m_capacity);
    }

    void release() override
    {
        // The gate follows the checked reader again as it reads on.
    }

private:
    StreamReader m_reader;
    std::uint64_t m_capacity;
    std::uint64_t m_position = 0;
};

/**
 * An in-tree LSL outlet that pushes the payload index at a fixed rate, from when an inlet streams from it. It never
 * has more than kInFlight samples in flight to lsl:// (pushed, not committed): the in-tree outlet drops an inlet that
 * does not take its data within a second, which a loaded machine must not provoke. As a hold it pushes up to the
 * hold point as fast as lsl:// takes the samples and stops there; lsl:// commits every sample that arrives, so it
 * commits up to exactly that sample, while the ring overwrites what a stalled reader has not taken, as with a live
 * device. After the hold it is paced again from where it is.
 */
class LslFeed final : public ProducerHold
{
public:
    LslFeed(const std::string& name, std::size_t channels, double rate)
    : m_outlet(LSLStreamInfo(name, "EEG", static_cast<int>(channels), rate, LSLChannelFormat::Double64, name))
    , m_channels(channels)
    , m_rate(rate)
    {
    }

    ~LslFeed() override
    {
        stop();
    }

    LslFeed(const LslFeed&) = delete;
    LslFeed& operator=(const LslFeed&) = delete;
    LslFeed(LslFeed&&) = delete;
    LslFeed& operator=(LslFeed&&) = delete;

    /** Starts pushing into @p stream's source, from when lsl:// streams from the outlet. */
    void start(const SampleStream& stream, bool measure = false)
    {
        m_stream = stream;
        if (measure) {
            // The producer can lead the ring by at most kInFlight samples. Preserve the push time
            // of every retained sample without changing its payload or allocating during streaming.
            m_history = stream.stats().capacitySamples + kInFlight;
            m_sent = std::make_unique<std::atomic<std::int64_t>[]>(m_history);
        }
        m_thread = std::thread([this] { run(); });
    }

    /** Timestamp immediately before the outlet push, for a measured sample still retained in the ring. */
    std::int64_t sentNs(std::uint64_t sample) const noexcept
    {
        return m_sent[sample % m_history].load(std::memory_order_acquire);
    }

    /** Stops pushing; pushed() and seconds() are final afterwards. */
    void stop()
    {
        m_stop.store(true, std::memory_order_release);
        if (m_thread.joinable()) {
            m_thread.join();
        }
    }

    bool holdAt(std::uint64_t end) override
    {
        m_hold.store(end, std::memory_order_release);
        return pushed() <= end;
    }

    void release() override
    {
        m_hold.store(kNoLimit, std::memory_order_release);
    }

    /** @return Samples pushed so far. */
    [[nodiscard]] std::uint64_t pushed() const noexcept
    {
        return m_pushed.load(std::memory_order_acquire);
    }

    /** @return Whether an inlet streamed from the outlet in time. */
    [[nodiscard]] bool connected() const noexcept
    {
        return m_connected.load(std::memory_order_acquire);
    }

    /** @return Whether an inlet still streams from the outlet. */
    [[nodiscard]] bool consumed() const
    {
        return m_outlet.have_consumers();
    }

    /** @return Seconds from the first push to stop(); valid after stop(). */
    [[nodiscard]] double seconds() const noexcept
    {
        return m_seconds;
    }

private:
    static constexpr std::uint64_t kInFlight = 1024; // well below any socket buffer at 4-8 float64 channels
    static constexpr std::size_t kBurst = 256;       // samples per push while running to a hold point

    void run()
    {
        const auto patience = Clock::now() + 10s;
        while (!m_outlet.have_consumers()) {
            if (m_stop.load(std::memory_order_acquire) || Clock::now() > patience) {
                return;
            }
            std::this_thread::sleep_for(1ms);
        }
        const std::size_t chunk = std::max<std::size_t>(1, static_cast<std::size_t>(m_rate / 500.0)); // 2 ms
        std::vector<std::vector<double>> samples;
        samples.reserve(std::max(chunk, kBurst));
        const Clock::time_point first = Clock::now();
        m_connected.store(true, std::memory_order_release);
        Clock::time_point start = first; // of the pacing: sample s is due at start + s / rate
        bool held = false;
        std::uint64_t next = 0;
        while (!m_stop.load(std::memory_order_acquire)) {
            const std::uint64_t hold = m_hold.load(std::memory_order_acquire);
            if (held && hold == kNoLimit) { // paced again from here
                held = false;
                start = Clock::now() - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(static_cast<double>(next) / m_rate));
            }
            held = held || hold != kNoLimit;
            if (next >= hold || next >= m_stream.stats().committed + kInFlight) {
                std::this_thread::sleep_for(1ms);
                continue;
            }
            std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(held ? kBurst : chunk, hold - next));
            if (!held) {
                const std::chrono::duration<double> due(static_cast<double>(next + n) / m_rate);
                std::this_thread::sleep_until(start + std::chrono::duration_cast<Clock::duration>(due));
            }
            n = static_cast<std::size_t>(std::min<std::uint64_t>(n, m_stream.stats().committed + kInFlight - next));
            if (samples.size() != n)
                samples.resize(n, std::vector<double>(m_channels));
            for (std::size_t s = 0; s < n; ++s) {
                for (std::size_t c = 0; c < m_channels; ++c) {
                    samples[s][c] = static_cast<double>((next + s) * m_channels + c);
                }
            }
            if (m_sent) {
                const auto stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
                for (std::size_t s = 0; s < n; ++s)
                    m_sent[(next + s) % m_history].store(stamp, std::memory_order_release);
            }
            m_outlet.push_chunk_double(samples);
            next += n;
            m_pushed.store(next, std::memory_order_release);
        }
        m_seconds = secondsSince(first);
    }

    LSLStreamOutlet m_outlet;
    std::size_t m_history = 0;
    std::unique_ptr<std::atomic<std::int64_t>[]> m_sent;
    std::size_t m_channels;
    double m_rate;
    SampleStream m_stream;
    std::thread m_thread;
    std::atomic<bool> m_stop{false};
    std::atomic<bool> m_connected{false};
    std::atomic<std::uint64_t> m_pushed{0};
    std::atomic<std::uint64_t> m_hold{kNoLimit};
    double m_seconds = 0.0;
};

/** How one source is opened and checked. */
struct SourcePlan
{
    std::string uri;          /**< The source under test, paced in real time. */
    std::string referenceUri; /**< synthetic and fiff: the unpaced reference. */
    double rate = 0.0;        /**< Nominal samples per second and channel. */
    std::size_t block = 1;    /**< Most samples the producer commits at once. */
    std::size_t holdStep = 1; /**< The producer can be held at multiples of this; gaps are rounded up to it. */
};

std::string uniqueName()
{
    std::random_device random;
    return std::format("mne_acq_bench_soak_{:08x}{:08x}", random(), random());
}

/** What a source does around the checked run: feed it (lsl://) and hold it (gap runs). */
struct SourceHooks
{
    /** After the start, with the stream; false: the source cannot run. */
    std::function<bool(const SampleStream&)> afterStart = [](const SampleStream&) {
        return true;
    };
    /** Before the stop; returns the samples that must arrive first (0: none). */
    std::function<std::uint64_t()> beforeStop = [] {
        return std::uint64_t(0);
    };
    /** Gap runs: the hold; nullptr = a gate on the stream. */
    ProducerHold* hold = nullptr;
};

/** Reads, checks and counts one soak or gap run. */
class SoakRun
{
public:
    SoakRun(SoakResult& result, const SourcePlan& plan, const SoakSettings& settings)
    : m_result(result)
    , m_plan(plan)
    , m_settings(settings)
    {
    }

    /** Opens the source, runs it for the settings' duration and fills the result. */
    void run(const SourceHooks& hooks, const std::function<std::unique_ptr<Oracle>(const StreamInfo&)>& makeOracle)
    {
        m_result.uri = m_plan.uri;
        m_result.nominalRate = m_plan.rate;
        auto device = AcquisitionDevice::open(m_plan.uri);
        if (!device) {
            violate("cannot open " + m_plan.uri + ": " + device.error().text());
            return;
        }
        m_result.backendVersion = device->description().backendVersion;
        const SampleStream stream = device->stream();
        const std::shared_ptr<const StreamInfo> info = stream.info();
        m_result.channels = info->channelCount();
        m_sampleBytes = bytes_per_sample(info->format);
        m_frames.resize(kMaxView * info->frameBytes());
        m_capacity = stream.stats().capacitySamples;
        auto reader = stream.reader(StreamReader::ReadMode::Lossless);
        if (!reader) {
            violate("cannot attach the reader: " + reader.error().text());
            return;
        }
        m_reader = std::move(*reader);
        std::optional<Gate> gate;
        m_hold = hooks.hold;
        if (m_result.gapRun && m_hold == nullptr) {
            StreamReaderOptions gating;
            gating.gating = true;
            auto gated = stream.reader(StreamReader::ReadMode::Lossless, gating);
            if (!gated) {
                violate("cannot attach the gate: " + gated.error().text());
                return;
            }
            m_gate = &gate.emplace(std::move(*gated), m_capacity);
            m_hold = m_gate;
        }
        m_oracle = makeOracle(*info);
        if (!m_oracle) {
            return; // makeOracle named the violation
        }

        if (const StreamError started = device->start(); !started.ok()) {
            violate("cannot start: " + started.text());
            return;
        }
        const bool fed = hooks.afterStart(stream);
        // Discovery and inlet connection are setup. Give the LSL outlet the full requested
        // interval of active pushes, which is also the denominator of its reported rate.
        const Clock::time_point start = Clock::now();
        bool injected = false;
        double until = m_settings.seconds;
        while (fed && m_result.violations.empty()) {
            // A gap run lasts until its gap is behind it, however short the duration
            const double elapsed = secondsSince(start);
            if (elapsed >= until && (!m_result.gapRun || injected)) {
                break;
            }
            if (elapsed >= until + kGapPatience.count()) {
                violate(std::format("no gap after {:.1f} s: {} samples read", elapsed, m_next));
                break;
            }
            if (!readOnce(200ms)) {
                break;
            }
            if (m_result.gapRun && !injected && m_next >= static_cast<std::uint64_t>(kInjectAfterSeconds * m_plan.rate)) {
                injected = true;
                inject(stream);
                until = std::max(until, secondsSince(start) + 1.0);
            }
        }
        if (m_hold != nullptr) {
            m_hold->release();
        }
        const std::uint64_t pushed = hooks.beforeStop();
        const double seconds = secondsSince(start);
        // lsl://: what was pushed must arrive before the source stops
        const auto patience = Clock::now() + 10s;
        while (pushed > 0 && stream.stats().committed < pushed && Clock::now() < patience && readOnce(10ms)) {
        }
        const StreamError stopped = device->stop();
        if (!stopped.ok()) {
            violate("stop: " + stopped.text());
        }
        while (readOnce(0ns)) { // drain what was committed before the stop
        }
        if (auto* payload = dynamic_cast<PayloadOracle*>(m_oracle.get())) {
            payload->finish(pushed);
        }
        m_gate = nullptr;
        m_hold = nullptr;
        gate.reset();
        const StreamReaderStats stats = m_reader.stats();
        m_result.committed = stream.stats().committed;
        m_result.reported = stats.lost;
        m_result.overruns = stats.overruns;
        m_result.seconds = m_result.seconds > 0.0 ? m_result.seconds : seconds;
        m_result.rate = static_cast<double>(m_result.committed) / m_result.seconds;
        m_result.lost = m_oracle->payloadLost().value_or(m_result.skippedByIndex);
        if (m_oracle->payloadLost()) {
            m_result.upstream = m_result.lost - std::min(m_result.lost, m_result.skippedByIndex);
        }
        if (const StreamError last = device->lastError(); !last.ok()) {
            violate("the source failed: " + last.text());
        }
        device->close();
        verify(stats);
    }

    /** Sets the duration of the run, where it is not the reader's (the LSL feed's pushing time). */
    void setSeconds(double seconds) noexcept
    {
        m_result.seconds = seconds;
    }

    /** Records a failed check. */
    void violate(std::string text)
    {
        m_result.violations.push_back(std::move(text));
    }

private:
    /** Takes one view, checks and counts it. @return false at the end of the data or on an error. */
    bool readOnce(std::chrono::nanoseconds timeout)
    {
        auto view = m_reader.acquire(1, timeout, kMaxView);
        if (!view) {
            if (view.error().code() == StreamErrorCode::Timeout) {
                return timeout > 0ns;
            }
            if (view.error().code() != StreamErrorCode::EndOfStream || timeout > 0ns) {
                violate("acquire: " + view.error().text());
            }
            return false;
        }
        const std::uint64_t first = view->firstSample();
        const std::size_t n = view->sampleCount();
        if (first < m_next) {
            violate(std::format("sample index went back from {} to {}", m_next, first));
        } else if (first > m_next) {
            ++m_result.gaps;
            m_result.skippedByIndex += first - m_next;
        }
        gather(*view, m_sampleBytes, m_frames.data());
        static_cast<void>(m_reader.release(*view)); // an overrun counts in the reader's stats
        m_result.mismatched += m_oracle->check(first, n, m_frames.data());
        m_result.samples += n;
        ++m_result.blocks;
        m_next = first + n;
        if (m_gate != nullptr && !m_gate->follow(m_next)) {
            violate(std::format("the gate could not follow the reader to sample {}", m_next));
            return false;
        }
        if (m_releaseAt != 0 && m_next >= m_releaseAt) {
            m_releaseAt = 0;
            m_hold->release();
        }
        return true;
    }

    /**
     * Stalls the checked reader at its position P while the producer may commit up to P + K + capacity only;
     * the reader then must report the samples before the oldest retained one as lost: exactly those the
     * producer overwrote, K where it commits whole steps of the hold.
     */
    void inject(const SampleStream& stream)
    {
        const std::uint64_t p = m_next;
        const std::uint64_t k = (m_settings.gap + m_plan.holdStep - 1) / m_plan.holdStep * m_plan.holdStep;
        const std::uint64_t end = p + k + m_capacity;
        if (!m_hold->holdAt(end)) {
            violate(std::format("cannot hold the producer at sample {} (the reader is at {})", end, p));
            return;
        }
        // The producer commits up to the hold point (the last whole step before it) and then waits.
        const Clock::time_point start = Clock::now();
        std::uint64_t committed = stream.stats().committed;
        Clock::time_point changed = start;
        while (committed > end || end - committed >= m_plan.holdStep || Clock::now() - changed < kHeld) {
            if (committed > end) {
                violate(std::format("the producer committed sample {}, past the hold point {}", committed - 1, end));
                return;
            }
            if (Clock::now() - start > kGapPatience) {
                violate(std::format("the producer did not reach the hold point {} (committed {})", end, committed));
                return;
            }
            std::this_thread::sleep_for(1ms);
            if (const std::uint64_t now = stream.stats().committed; now != committed) {
                committed = now;
                changed = Clock::now();
            }
        }
        m_result.injected = committed - m_capacity - p; // what the ring overwrote of what the reader had not taken
        m_releaseAt = committed;                        // held until the reader has drained the ring, which may not be overwritten meanwhile
    }

    void verify(const StreamReaderStats& stats)
    {
        SoakResult& r = m_result;
        if (r.upstream != 0) {
            violate(std::format("{} samples pushed to the LSL outlet never became stream samples (upstream of the ring; "
                                "lsl:// does not report such gaps)",
                                r.upstream));
        } else if (r.unreported() != 0) {
            violate(std::format("{} samples missing from the sequence, {} reported lost", r.lost, r.reported));
        }
        if (r.skippedByIndex != r.reported) {
            violate(std::format("the sample index skipped {} samples, {} reported lost", r.skippedByIndex, r.reported));
        }
        if (stats.delivered != r.samples) {
            violate(std::format("the reader counted {} delivered samples, the views held {}", stats.delivered, r.samples));
        }
        if (r.samples + r.reported != r.committed) {
            violate(std::format("{} delivered + {} lost != {} committed", r.samples, r.reported, r.committed));
        }
        if (r.samples == 0)
            violate("the reader did not receive any samples");
        if (r.mismatched != 0) {
            violate(std::format("{} samples differ from the reference", r.mismatched));
        }
        if (r.overruns != 0) {
            violate(std::format("{} views were overwritten while held", r.overruns));
        }
        if (r.gapRun) {
            // Gap runs are about the loss accounting: the hold delays the producer, so the rate is not checked.
            if (r.source == "brainflow" && r.injected != r.requestedGap)
                violate(std::format("BrainFlow gap requested {} samples but injected {}", r.requestedGap, r.injected));
            if (r.injected == 0 || r.reported != r.injected || r.lost != r.injected || r.gaps != 1) {
                violate(std::format("dropped {} samples on purpose; reported {} lost in {} discontinuities, {} missing", r.injected,
                                    r.reported, r.gaps, r.lost));
            }
            return;
        }
        if (r.reported != 0 || r.gaps != 0) {
            violate(std::format("lost {} samples in {} discontinuities at the nominal rate", r.reported, r.gaps));
        }
        // The producer is paced from the start; a few blocks of start-up and stop are allowed for.
        const double expected = m_settings.minRate * r.nominalRate * r.seconds - 2.0 * static_cast<double>(m_plan.block);
        if (m_settings.minRate > 0.0 && static_cast<double>(r.committed) < expected) {
            violate(std::format("committed {} samples in {:.2f} s, below {:.0f} % of the nominal {} Hz", r.committed,
                                r.seconds, 100.0 * m_settings.minRate, r.nominalRate));
        }
    }

    SoakResult& m_result;
    const SourcePlan& m_plan;
    const SoakSettings& m_settings;
    StreamReader m_reader;
    std::unique_ptr<Oracle> m_oracle;
    std::vector<std::byte> m_frames;
    std::size_t m_sampleBytes = 0;
    std::uint64_t m_capacity = 0;
    std::uint64_t m_next = 0; // the sample index the next view should start at
    Gate* m_gate = nullptr;
    ProducerHold* m_hold = nullptr;
    std::uint64_t m_releaseAt = 0;
};

/** The BrainFlow synthetic board emits random EEG and a deterministic 8-bit package counter. */
class BoardOracle final : public Oracle
{
public:
    static std::unique_ptr<BoardOracle> open(const StreamInfo& info, SoakResult& result)
    {
        const auto timestamp = std::ranges::find(info.channels, StreamChannelKind::Timestamp, &StreamChannelInfo::kind);
        const auto eeg = std::ranges::count_if(info.channels, [](const auto& ch) {
            return ch.kind == StreamChannelKind::Eeg && ch.unit == StreamUnit::Volt && ch.scale == 1e-6;
        });
        if (info.format != SampleFormat::Float64 || info.sfreq != 250.0 || eeg == 0 ||
            eeg != std::ranges::count(info.channels, StreamChannelKind::Eeg, &StreamChannelInfo::kind) ||
            info.channels.front().name != "PACKAGE" || timestamp == info.channels.end() ||
            timestamp->unit != StreamUnit::Second || timestamp->scale != 1.0) {
            result.violations.emplace_back("expected BrainFlow synthetic board at 250 Hz with package, microvolt EEG and UTC timestamp rows");
            return {};
        }
        auto oracle = std::make_unique<BoardOracle>();
        oracle->m_channels = info.channelCount();
        oracle->m_timestamp = static_cast<std::size_t>(timestamp - info.channels.begin());
        return oracle;
    }

    std::uint64_t check(std::uint64_t first, std::size_t n, const std::byte* frames) override
    {
        std::uint64_t wrong = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto frame = frames + i * m_channels * sizeof(double);
            bool valid = sample(frame, 0) == static_cast<double>((first + i) % 256);
            for (std::size_t c = 1; valid && c < m_channels; ++c)
                valid = std::isfinite(sample(frame, c));
            const double stamp = sample(frame, m_timestamp);
            if (!valid || !(stamp > 0) || stamp < m_last)
                ++wrong;
            m_last = stamp;
        }
        return wrong;
    }

    double timestamp(const std::byte* frame) const noexcept
    {
        return sample(frame, m_timestamp);
    }

private:
    static double sample(const std::byte* frame, std::size_t row) noexcept
    {
        double value;
        std::memcpy(&value, frame + row * sizeof(double), sizeof(double));
        return value;
    }

    std::size_t m_channels = 0;
    std::size_t m_timestamp = 0;
    double m_last = 0;
};

/** @return The oracle of @p source for @p info, or nothing after recording why in @p result. */
std::unique_ptr<Oracle> oracleOf(const std::string& source, const SourcePlan& plan, const StreamInfo& info, SoakResult& result)
{
    if (source == "brainflow")
        return BoardOracle::open(info, result);
    if (source == "lsl") {
        if (info.format != SampleFormat::Float64) {
            result.violations.emplace_back("the LSL stream is not float64");
            return nullptr;
        }
        return std::make_unique<PayloadOracle>(info.channelCount());
    }
    const std::size_t sampleBytes = bytes_per_sample(info.format);
    const auto* amp = amplifier(source);
    if (amp && !matches_layout(*amp, info)) {
        result.violations.emplace_back("amplifier simulator metadata disagrees with its rate, format, channel order or SI calibration");
        return nullptr;
    }
    if (source == "unicorn")
        return std::make_unique<UnicornOracle>();
    auto oracle = source == "synthetic" || amp ? SessionOracle::open(plan.referenceUri, sampleBytes, info.frameBytes(), amp)
                                               : FileOracle::open(plan.referenceUri, sampleBytes, info.frameBytes());
    if (!oracle) {
        result.violations.push_back("cannot open the reference " + plan.referenceUri + ": " + oracle.error().text());
        return nullptr;
    }
    return std::move(*oracle);
}

std::string fiffUri(const std::string& path, const std::string& query)
{
    return "fiff://" + path + "?" + query;
}

/**
 * Profile a new device without the oracle thread or its I/O. Use one blocking acquisition per paced
 * block, even in a backlog. BrainFlow and LSL batch variably, so time one reader sample per device
 * timestamp or outlet push. For LSL the whole process includes the loopback outlet.
 * Warm up a block before measuring, then drain separately after stop.
 */
void profile_backend(SoakResult& result, const SoakSettings& settings)
{
    auto& errors = result.violations;
    std::optional<LslFeed> feed;
    std::optional<PayloadOracle> payload;
    std::string uri = result.uri;
    if (result.source == "lsl") {
        const auto name = uniqueName();
        uri = "lsl://" + name + "?timeout=10";
        feed.emplace(name, result.channels, result.nominalRate);
        payload.emplace(result.channels);
    }
    const auto openAt = Clock::now();
    auto device = AcquisitionDevice::open(uri);
    if (!device) {
        errors.push_back("cannot reopen backend: " + device.error().text());
        return;
    }
    const SampleStream stream = device->stream();
    const auto info = stream.info();
    const auto* amp = amplifier(result.source);
    if ((amp && !matches_layout(*amp, *info)) || !(info->sfreq > 0) || info->sfreq != result.nominalRate || info->channelCount() != result.channels ||
        (feed && info->format != SampleFormat::Float64)) {
        errors.emplace_back("stream metadata changed after verification");
        return;
    }
    auto reader = stream.reader(StreamReader::ReadMode::Lossless);
    if (!reader) {
        errors.push_back("cannot attach benchmark reader: " + reader.error().text());
        return;
    }
    const bool isBoard = result.source == "brainflow";
    const auto board = isBoard ? BoardOracle::open(*info, result) : nullptr;
    if (isBoard && !board)
        return;
    const auto backendVersion = device->description().backendVersion;
    // Read one native transfer for an amplifier and a nominal 10 ms for synthetic and file replay.
    const bool perSample = isBoard || feed.has_value();
    const auto block = amp ? amp->block : perSample ? std::size_t{1}
                                                    : static_cast<std::size_t>(std::max(1.0, std::round(info->sfreq / 100.0)));
    const std::size_t frameBytes = info->frameBytes();
    const auto sampleBytes = bytes_per_sample(info->format);
    const double period = static_cast<double>(block) / info->sfreq;
    if (period > settings.seconds) {
        errors.emplace_back("increase --paced-seconds to cover at least one device block");
        return;
    }
    const auto patience = std::chrono::ceil<std::chrono::nanoseconds>(std::chrono::duration<double>(std::max(2.0, period * 2.0)));
    std::vector<std::byte> frames(block * frameBytes);
    std::vector<std::int64_t> delays(static_cast<std::size_t>(std::ceil(settings.seconds / period)) + stream.stats().capacitySamples);
    const auto utc_now = [] {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    };
    const auto startUtcNs = utc_now();
    const auto startAt = Clock::now();
    ClockModel simulatorSchedule;
    simulatorSchedule.sfreq = info->sfreq;
    simulatorSchedule.anchorHostNs = std::chrono::duration_cast<std::chrono::nanoseconds>(startAt.time_since_epoch()).count();
    Clock::time_point firstWake;
    if (const auto started = device->start(); !started.ok()) {
        errors.push_back("cannot start benchmark: " + started.text());
        return;
    }
    if (feed)
        feed->start(stream, true);
    std::uint64_t next = 0;
    std::size_t blocks = 0;
    const auto read = [&](std::chrono::nanoseconds timeout, bool timed) {
        auto view = reader->acquire(block, timeout, block);
        const auto wakeNs = isBoard ? utc_now() : std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
        if (!view) {
            errors.push_back("benchmark acquire: " + view.error().text());
            return false;
        }
        if (next == 0)
            firstWake = Clock::now();
        const bool contiguous = view->firstSample() == next && view->sampleCount() == block;
        // The driver publishes its nominal anchor after starting the nested generator, or after
        // the first complete transfer (Unicorn). Compare to a fixed schedule from start(), including
        // that setup, while independently checking that the published anchor belongs to this run.
        if (amp) {
            const auto clock = view->clock();
            const auto anchor = result.source == "unicorn" ? block - 1 : 0;
            if (clock.source != ClockSource::Nominal || clock.sfreq != amp->rate || clock.anchorSample != anchor ||
                clock.anchorHostNs < simulatorSchedule.anchorHostNs || clock.anchorHostNs > wakeNs) {
                static_cast<void>(reader->release(*view));
                errors.emplace_back("amplifier simulator reported an invalid sample clock or anchor");
                return false;
            }
        }
        if (timed && !perSample)
            delays[blocks] = schedule_delay_ns(amp ? simulatorSchedule : view->clock(), view->firstSample(), view->sampleCount(), wakeNs);
        if (timed && feed) {
            const auto sent = feed->sentNs(view->firstSample());
            delays[blocks] = sent == 0 ? -1 : wakeNs - sent;
        }
        gather(*view, sampleBytes, frames.data());
        const auto released = reader->release(*view);
        if (!released.ok() || !contiguous) {
            errors.emplace_back("lost or overwritten block in the measured backend");
            return false;
        }
        if (board) {
            const auto delay = board_delay_ns(board->timestamp(frames.data()), startUtcNs, wakeNs);
            if (!delay) {
                errors.emplace_back("BrainFlow UTC timestamp lies outside this acquisition. Check the host clock and board runtime.");
                return false;
            }
            if (board->check(next, block, frames.data()) != 0) {
                errors.emplace_back("invalid BrainFlow package counter, timestamp or sample value");
                return false;
            }
            if (timed)
                delays[blocks] = *delay;
        }
        if (payload && (payload->check(next, block, frames.data()) != 0 || payload->payloadLost().value_or(0) != 0)) {
            errors.emplace_back("LSL payload skipped, repeated or corrupted in measured run");
            return false;
        }
        if (timed && delays[blocks] < 0) {
            errors.emplace_back(feed ? "LSL push timestamp missing or after wake" : "block delivered before its nominal end on the stream clock");
            return false;
        }
        next += block;
        return true;
    };
    if (!read(feed ? 10s : patience, false)) {
        if (feed)
            feed->stop();
        static_cast<void>(device->stop());
        return;
    }
    const auto cpuStart = process_cpu_seconds();
    const auto start = Clock::now();
    AllocationScope scope;
    do {
        if (blocks == delays.size()) {
            errors.emplace_back("backend exceeded the nominal block count and timing buffer");
            break;
        }
        if (!read(patience, true))
            break;
        ++blocks;
    } while (secondsSince(start) < settings.seconds);
    const auto allocationCount = scope.stop();
    const double seconds = secondsSince(start);
    const auto cpuEnd = process_cpu_seconds();
    const auto beforeDrain = next;
    if (feed) {
        feed->stop();
        if (!feed->consumed())
            errors.emplace_back("LSL inlet disconnected before the last push");
        while (errors.empty() && next < feed->pushed() && read(patience, false)) {
        }
    }
    const auto stopped = device->stop();
    if (!stopped.ok())
        errors.push_back("benchmark stop: " + stopped.text());
    if (const auto last = device->lastError(); !last.ok())
        errors.push_back("backend failed during measurement: " + last.text());
    const auto stats = stream.stats();
    if (feed && feed->pushed() != stats.committed)
        errors.emplace_back("LSL push count differs from the measured device commit count");
    while (errors.empty() && next < stats.committed && read(0ns, false)) {
    }
    const auto received = reader->stats();
    device->close();
    // eego's simulator may drain up to four complete transfers in one SDK read.
    const bool wholeTransfers = result.source == "eego" ? stats.committed % block == 0 && stats.commits * block <= stats.committed &&
            stats.committed <= 4 * stats.commits * block
                                                        : stats.commits * block == stats.committed;
    if (received.overruns || received.lost || next != stats.committed || stats.commits == 0 || stats.commits > stats.committed || (!perSample && !wholeTransfers))
        errors.emplace_back("benchmark reader and device commit counts disagree or samples were lost");
    if (blocks == 0 || seconds <= 0.0) {
        errors.emplace_back("no timed backend blocks");
        return;
    }
    const std::uint64_t samples = static_cast<std::uint64_t>(blocks) * block;
    const std::uint64_t bytes = samples * frameBytes;
    if (static_cast<double>(samples) < settings.minRate * info->sfreq * seconds - 2.0 * static_cast<double>(block))
        errors.emplace_back("measured backend missed the minimum sample rate");
    delays.resize(blocks);
    const auto jitter = mean_jitter_us(delays);
    std::ranges::sort(delays);
    JSONObject timing{{"count", blocks},
                      {"min_us", static_cast<double>(delays.front()) / 1000.0},
                      {"p50_us", percentile_us(delays, 500)},
                      {"p95_us", percentile_us(delays, 950)},
                      {"p99_us", percentile_us(delays, 990)},
                      {"p999_us", percentile_us(delays, 999)},
                      {"max_us", static_cast<double>(delays.back()) / 1000.0}};
    if (jitter)
        timing.insert("mean_jitter_us", *jitter);
#if defined(STATICBUILD)
    constexpr auto allocationScope = "linked C++ new, including static backends";
#else
    constexpr auto allocationScope = "linked C++ new, shared-library coverage not guaranteed";
#endif
    result.backend = JSONObject{{"seconds", seconds},
                                {"open_to_first_block_us", std::chrono::duration<double, std::micro>(firstWake - openAt).count()},
                                {"start_to_first_block_us", std::chrono::duration<double, std::micro>(firstWake - startAt).count()},
                                {"block_samples", block},
                                {"blocks", blocks},
                                {"samples", samples},
                                {"committed", stats.committed},
                                {"producer_commits", stats.commits},
                                {"backend_version", backendVersion},
                                {"process_scope", amp ? "amplifier simulator and reader" : feed ? "device, reader and loopback outlet"
                                                                                                : "device and reader"},
                                {"warmup_samples", block},
                                {"drained_samples", next - beforeDrain},
                                {"lost", received.lost},
                                {"overruns", received.overruns},
                                {"rate", static_cast<double>(samples) / seconds},
                                {"frame_bytes", frameBytes},
                                {"processed_bytes", bytes},
                                {"bytes_per_second", static_cast<double>(bytes) / seconds},
                                {"allocation_scope", allocationScope},
                                {"allocations", allocationCount},
                                {"allocations_per_block", static_cast<double>(allocationCount) / static_cast<double>(blocks)},
                                {feed ? "push_to_wake" : isBoard ? "timestamp_to_wake"
                                                                 : "schedule_to_wake",
                                 std::move(timing)}};
    if (feed)
        result.backend.insert("pushed", feed->pushed());
    if (!cpuStart || !cpuEnd || *cpuEnd < *cpuStart) {
        errors.emplace_back("process CPU clock unavailable or went backwards");
    } else {
        const double cpu = *cpuEnd - *cpuStart;
        result.backend.insert("cpu_seconds", cpu);
        result.backend.insert("cpu_seconds_per_gb", cpu * 1e9 / static_cast<double>(bytes));
    }
}

SoakResult runSource(const std::string& source, const SoakSettings& settings)
{
    SoakResult result;
    result.source = source;
    result.gapRun = settings.gap > 0;
    result.requestedGap = settings.gap;
    const bool gap = result.gapRun;
    SourcePlan plan;
    const auto oracle = [&](const StreamInfo& info) {
        return oracleOf(source, plan, info, result);
    };

    // Gap runs need the producer to overrun a whole ring while the reader stalls. Rings hold max(65536 samples,
    // 2 s), so synthetic:// and fiff:// gap runs are paced at about 20-33 kS/s, where that takes 2-3.5 s; a gate
    // holds them at whole blocks of 64. The LSL outlet stays at 1 kHz and runs to the hold point as fast as lsl://
    // takes its samples.
    if (const auto* amp = amplifier(source)) {
        if (!settings.profile || gap) {
            result.violations.emplace_back("amplifier simulators require --backend");
            return result;
        }
        static_cast<void>(amp->registerScheme());
        plan.uri = amp->uri;
        plan.rate = amp->rate;
        plan.block = amp->block;
        if (source != "unicorn") {
            plan.referenceUri = std::format("synthetic://?eeg={}&meg={}&stim={}&sfreq={}&block={}&seed=3&realtime=0",
                                            amp->inputs - amp->meg, amp->meg, amp->referenceChannels() - amp->inputs, amp->rate, amp->block);
        }
        SoakRun(result, plan, settings).run({}, oracle);
    } else if (source == "brainflow") {
        // Board -1 is BrainFlow's software generator. Never probe or prepare a physical board.
        plan.uri = "brainflow://-1";
        plan.rate = 250.0;
        plan.block = 1;
        SoakRun(result, plan, settings).run({}, oracle);
    } else if (source == "synthetic") {
        const std::string params = gap ? "eeg=4&stim=0&sfreq=32768&block=64&seed=7" : "eeg=64&sfreq=1000&seed=7";
        plan.uri = "synthetic://?" + params;
        plan.referenceUri = plan.uri + "&realtime=0";
        plan.rate = gap ? 32768.0 : 1000.0;
        plan.block = gap ? 64 : 10;
        plan.holdStep = plan.block;
        SoakRun(result, plan, settings).run({}, oracle);
    } else if (source == "fiff") {
        plan.uri = fiffUri(settings.fiffPath, gap ? "loop=1&speed=64&block=64" : "loop=1");
        plan.referenceUri = fiffUri(settings.fiffPath, "realtime=0&block=1000");
        auto probe = AcquisitionDevice::open(plan.referenceUri);
        if (!probe) {
            result.uri = plan.uri;
            result.violations.push_back("cannot open " + plan.referenceUri + ": " + probe.error().text());
            return result;
        }
        const double sfreq = probe->stream().info()->sfreq;
        probe->close();
        plan.rate = gap ? 64.0 * sfreq : sfreq;
        plan.block = gap ? 64 : static_cast<std::size_t>(std::max(1.0, std::round(sfreq / 100.0)));
        plan.holdStep = plan.block;
        SoakRun(result, plan, settings).run({}, oracle);
    } else {
        const std::size_t channels = gap ? 4 : 8;
        plan.rate = 1000.0;
        plan.block = static_cast<std::size_t>(std::max(1.0, std::round(plan.rate / 100.0))); // the lsl:// pull size
        const std::string name = uniqueName();
        plan.uri = "lsl://" + name + "?timeout=10";
        LslFeed feed(name, channels, plan.rate);
        SoakRun run(result, plan, settings);
        SourceHooks hooks;
        hooks.afterStart = [&feed, &run](const SampleStream& stream) {
            feed.start(stream);
            const auto patience = Clock::now() + 10s;
            while (!feed.connected() && Clock::now() < patience) {
                std::this_thread::sleep_for(1ms);
            }
            if (!feed.connected()) {
                run.violate("lsl:// did not stream from the outlet within 10 s");
            }
            return feed.connected();
        };
        hooks.beforeStop = [&feed, &run] {
            if (feed.connected() && !feed.consumed()) {
                run.violate("the LSL outlet lost lsl:// as its consumer (it drops an inlet that does not take its data "
                            "within a second), and lsl:// did not report it");
            }
            feed.stop();
            run.setSeconds(feed.seconds());
            return feed.pushed();
        };
        hooks.hold = &feed;
        run.run(hooks, oracle);
    }
    return result;
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

std::string soakUnavailable(std::string_view source, bool profile)
{
    if (source == "synthetic" || source == "brainflow" || (profile && amplifier(source))) {
        return {};
    }
    if (source == "fiff") {
#if defined(MNE_ACQ_BENCH_RECORDING)
        return {};
#else
        return "fiff:// is not part of this build (no mne_acq_fiff)";
#endif
    }
    if (source == "lsl") {
        return {};
    }
    return "unknown source '" + std::string(source) + "'; known: synthetic, fiff, brainflow, lsl";
}

//=============================================================================================================

std::vector<SoakResult> runSoak(const SoakSettings& settings)
{
#if defined(MNE_ACQ_BENCH_RECORDING)
    static_cast<void>(register_fiff_scheme()); // the backends register only when a program asks
#endif
    static_cast<void>(register_lsl_scheme());
    if (std::ranges::find(settings.sources, "brainflow") != settings.sources.end())
        static_cast<void>(register_brainflow_scheme());
    std::vector<SoakResult> results;
    results.reserve(settings.sources.size());
    for (const std::string& source : settings.sources) {
        std::optional<LogCapture> diagnostics;
        if (settings.profile && source == "fiff") {
            diagnostics.emplace();
            Log::set_level(Log::Level::Warning);
        }
        auto& result = results.emplace_back(runSource(source, settings));
        if (settings.profile && result.violations.empty())
            profile_backend(result, settings);
        if (diagnostics) {
            // Diagnostics may name the recording even when replay fails before publishing a single sample.
            result.uri = "fiff://<input>?loop=1";
            for (const auto& entry : diagnostics->entries()) {
                auto& messages = entry.level == Log::Level::Critical ? result.violations : result.warnings;
                if (std::ranges::find(messages, entry.message) == messages.end())
                    messages.push_back(entry.message);
            }
            const auto redact = [&](std::string& message) {
                if (settings.fiffPath.empty())
                    return;
                std::size_t offset = 0;
                while ((offset = message.find(settings.fiffPath, offset)) != std::string::npos) {
                    message.replace(offset, settings.fiffPath.size(), "<input>");
                    offset += std::string_view("<input>").size();
                }
            };
            std::ranges::for_each(result.warnings, redact);
            std::ranges::for_each(result.violations, redact);
        }
    }
    return results;
}

//=============================================================================================================

JSONObject soakJson(const SoakResult& result)
{
    JSONArray violations;
    for (const std::string& violation : result.violations) {
        violations.append(violation);
    }
    JSONObject run{{"source", result.source},
                   {"uri", result.uri},
                   {"gap_run", result.gapRun},
                   {"channels", result.channels},
                   {"nominal_rate", result.nominalRate},
                   {"rate", result.rate},
                   {"seconds", result.seconds},
                   {"committed", result.committed},
                   {"samples", result.samples},
                   {"blocks", result.blocks},
                   {"lost", result.lost},
                   {"reported", result.reported},
                   {"unreported", result.unreported()},
                   {"upstream", result.upstream},
                   {"gaps", result.gaps},
                   {"index_skipped", result.skippedByIndex},
                   {"requested_gap", result.requestedGap},
                   {"injected", result.injected},
                   {"mismatched", result.mismatched},
                   {"overruns", result.overruns},
                   {"passed", result.violations.empty()},
                   {"violations", violations}};
    if (!result.backendVersion.empty())
        run.insert("backend_version", result.backendVersion);
    if (!result.backend.empty())
        run.insert("backend", result.backend);
    if (!result.warnings.empty()) {
        JSONArray warnings;
        for (const auto& message : result.warnings)
            warnings.append(message);
        run.insert("warnings", warnings);
    }
    return run;
}

} // namespace acqbench
