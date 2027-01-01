//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    mne_acq_bench: performance suite of the acquisition library.
 *
 * Measures the per-call cost of the stream protocol, commit-to-wake latency, sustained ring throughput over a
 * channel sweep and the converters, and writes a table and optionally a JSON report. The measured code is
 * standard C++ against the mne_acq API only, so the tool also builds against an older mne_acq for A/B runs.
 * With --soak it runs sources by URI at their nominal rate instead and checks every sample (acq_soak.h); with
 * --latency it measures the amplifier-to-output latency of an engine graph (acq_latency.h, builds with mne_engine).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/acq/acq.h>
#include <mne/base/base.h>
#if defined(MNE_ACQ_BENCH_RECORDING) // the standalone A/B build has no FIFF bridge
#include <mne/acq/fiff/acq_fiff.h>
#endif
#include "acq_soak.h"
#include "acq_pattern.h"
#include "acq_cpu.h"
#if defined(MNE_ACQ_BENCH_ENGINE) // the standalone A/B build has no engine
#include "acq_latency.h"
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <print>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <ratio>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifndef MNE_CPP_VERSION // set by the MNE-CPP build; absent in the standalone A/B build (scripts/ci/acq_bench)
#define MNE_CPP_VERSION "standalone"
#endif

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

namespace
{
using Clock = std::chrono::steady_clock;

/**
 * Pace blocks against the stream's original start time. A Windows system
 * tick can span several 0.5–1 ms blocks. A per-run waitable timer avoids
 * bursts without spinning or changing the machine's timer resolution.
 */
class BlockPacer
{
public:
    explicit BlockPacer([[maybe_unused]] bool paced)
    {
#if defined(_WIN32) && defined(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)
        if (paced)
            m_timer.reset(CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                                 TIMER_MODIFY_STATE | SYNCHRONIZE));
#endif
    }

    void waitUntil(Clock::time_point deadline) const
    {
#if defined(_WIN32) && defined(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)
        if (m_timer) {
            using Tick = std::chrono::duration<LONGLONG, std::ratio<1, 10000000>>;
            // Negative due times are relative intervals in units of 100 ns.
            // Recheck the monotonic deadline if the platform wakes us early.
            while (true) {
                const auto remaining = std::chrono::ceil<Tick>(deadline - Clock::now());
                if (remaining <= Tick::zero())
                    return;
                LARGE_INTEGER due{};
                due.QuadPart = -remaining.count();
                if (!SetWaitableTimer(m_timer.get(), &due, 0, nullptr, nullptr, FALSE) ||
                    WaitForSingleObject(m_timer.get(), INFINITE) != WAIT_OBJECT_0)
                    break;
            }
        }
#endif
        std::this_thread::sleep_until(deadline);
    }

private:
#if defined(_WIN32) && defined(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)
    std::unique_ptr<void, decltype(&CloseHandle)> m_timer{nullptr, &CloseHandle};
#endif
};

struct PacedTransfer
{
    std::uint64_t committed = 0;
    std::uint64_t overruns = 0;
    std::size_t capacity = 0;
    std::size_t block = 0;
    std::uint64_t lateBlocks = 0;
    Clock::duration worstDelay{};
};

/** What one stream run moved: the oracle of a paced run, whose sample count follows from its rate and duration. */
struct StreamCounts
{
    std::uint64_t samples = 0; /**< Samples per channel the consumer received (the recorder wrote). */
    std::uint64_t blocks = 0;  /**< Blocks the producer wrote. */
    std::uint64_t lost = 0;    /**< Samples the consumer's reader (the recorder) lost. */
    std::optional<PacedTransfer> paced = std::nullopt;
};

struct CpuMeasurement
{
    double seconds = 0.0;
    std::uint64_t bytes = 0;
    int trials = 0;
};

struct Metric
{
    std::string name;
    double value = 0.0;
    const char* unit = "";
    bool higherIsBetter = false;
    double target = 0.0;                               /**< Performance target, 0 if none; a minimum if higherIsBetter, else a maximum. */
    std::optional<StreamCounts> counts = std::nullopt; /**< What the run moved, for rows of a single stream run. */
    std::optional<CpuMeasurement> cpu = std::nullopt;
};

struct Settings
{
    bool quick = false;
    int repeats = 3;
    double pacedSeconds = 0.0;     /**< Duration of each paced run; 0 = 2 s with --quick, else 10 s. */
    std::vector<std::string> rows; /**< Name prefixes of the rows to measure; empty = all. */
};

/** @return Whether --rows selects one of the rows @p names, which one measurement yields. */
bool wanted(const Settings& s, std::initializer_list<std::string_view> names)
{
    return s.rows.empty() || std::ranges::any_of(names, [&s](std::string_view name) {
               return std::ranges::any_of(s.rows, [name](const std::string& prefix) { return name.starts_with(prefix); });
           });
}

double secondsSince(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::int64_t nowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

StreamInfo streamInfo(std::size_t channels, SampleFormat format, SampleLayout layout = SampleLayout::Interleaved,
                      StreamDirection direction = StreamDirection::Input)
{
    StreamInfo info;
    info.name = "bench";
    info.format = format;
    info.layout = layout;
    info.direction = direction;
    info.sfreq = 1000.0;
    for (std::size_t c = 0; c < channels; ++c) {
        StreamChannelInfo ch;
        ch.name = "ch" + std::to_string(c);
        ch.scale = 1e-6;
        ch.offset = 0.5;
        info.channels.push_back(ch);
    }
    return info;
}

SampleStreamOptions ringOptions(std::size_t capacity)
{
    SampleStreamOptions options;
    options.capacitySamples = capacity;
    options.lockMemory = false;
    return options;
}

/**
 * Shortest time of @p call over @p trials trials of @p calls calls each, in seconds per call. Interrupts and core
 * migrations only ever add time, so the minimum is the stable estimate of the cost itself.
 */
template<typename Call>
double minSecondsPerCall(int trials, int calls, Call call)
{
    double best = 1e300;
    for (int t = 0; t < trials; ++t) {
        const auto start = Clock::now();
        for (int i = 0; i < calls; ++i) {
            call();
        }
        best = std::min(best, secondsSince(start) / calls);
    }
    return best;
}

/** Best of the repeats: the least disturbed run, which is what a regression check compares. */
template<typename Measure>
double best(const Settings& settings, bool higherIsBetter, Measure measure)
{
    double result = measure();
    for (int r = 1; r < settings.repeats && result >= 0.0; ++r) {
        const double v = measure();
        result = v < 0.0 ? v : (higherIsBetter ? std::max(result, v) : std::min(result, v)); // a loss is never hidden
    }
    return result;
}

/** ns per beginWrite + commit + @p readers x (acquire + release), one thread, one-sample blocks. */
double opCost(int readers, int ops)
{
    auto writer = StreamWriter::create(streamInfo(1, SampleFormat::Float32), ringOptions(4096));
    std::vector<StreamReader> all;
    all.reserve(static_cast<std::size_t>(readers));
    for (int i = 0; i < readers; ++i) {
        all.push_back(std::move(writer->stream().reader(StreamReader::ReadMode::Lossless).value()));
    }
    return 1e9 * minSecondsPerCall(50, ops / 50, [&] {
               static_cast<void>(writer->beginWrite(1));
               writer->commit(1);
               for (StreamReader& reader : all) {
                   auto view = reader.acquire(1, 0ns);
                   static_cast<void>(reader.release(*view));
               }
           });
}

/** CPUs of a producer and its consumer thread; -1 = wherever the scheduler puts them. */
using CpuPair = std::array<int, 2>;
constexpr CpuPair kUnpinned{-1, -1};

/** Pins the calling thread to @p cpu, unless it is -1. */
void pinTo(int cpu)
{
    if (cpu >= 0) {
        const auto c = static_cast<unsigned>(cpu);
        static_cast<void>(pin_this_thread(std::span<const unsigned>(&c, 1)));
    }
}

/** @return Two CPUs of NUMA node 0, the ring's node, or nothing where threads cannot be pinned (macOS). */
std::optional<CpuPair> pinnablePair()
{
    const auto cpus = numa_node_cpus(0);
    if (!cpus || cpus->size() < 2) {
        return std::nullopt;
    }
    // The last two: CPU 0 takes most interrupts.
    const CpuPair pair{static_cast<int>((*cpus)[cpus->size() - 1]), static_cast<int>((*cpus)[cpus->size() - 2])};
    bool pinned = false;
    std::thread([&] {
        const auto c = static_cast<unsigned>(pair[0]);
        pinned = pin_this_thread(std::span<const unsigned>(&c, 1)).ok();
    }).join();
    return pinned ? std::optional<CpuPair>(pair) : std::nullopt;
}

/** Runs @p body on a fresh thread, so pinning it leaves the calling thread alone. */
template<typename Body>
auto onOwnThread(Body body)
{
    decltype(body()) result{};
    std::thread([&] { result = body(); }).join();
    return result;
}

/**
 * Commit-to-consume latency: the producer commits one sample carrying its commit time every 50 us; the consumer
 * subtracts it from the time it returned from acquire(). Input: a reader in @p mode; output: the device's gating
 * reader. The calling thread produces. @return p50, p99, p99.9 in ns.
 */
std::array<double, 3> wakeLatency(StreamReader::ReadMode mode, int commits, StreamDirection direction = StreamDirection::Input,
                                  CpuPair cpus = kUnpinned)
{
    pinTo(cpus[0]);
    auto writer = StreamWriter::create(streamInfo(2, SampleFormat::Int32, SampleLayout::Interleaved, direction),
                                       ringOptions(65536));
    StreamReaderOptions options;
    options.gating = direction == StreamDirection::Output;
    auto reader = writer->stream().reader(mode, options);
    std::vector<std::int64_t> latencies;
    latencies.reserve(static_cast<std::size_t>(commits));
    std::thread consumer([&] {
        pinTo(cpus[1]);
        for (int i = 0; i < commits; ++i) {
            auto view = reader->acquire(1, 5s, 1);
            const std::int64_t woke = nowNs();
            if (!view) {
                return;
            }
            std::int32_t words[2] = {};
            std::memcpy(&words[0], view->part(0).at(0, 0), sizeof(std::int32_t));
            std::memcpy(&words[1], view->part(0).at(1, 0), sizeof(std::int32_t));
            const std::int64_t stamp =
                (static_cast<std::int64_t>(words[0]) << 32) | static_cast<std::int64_t>(static_cast<std::uint32_t>(words[1]));
            latencies.push_back(woke - stamp);
            static_cast<void>(reader->release(*view));
        }
    });
    for (int i = 0; i < commits; ++i) {
        const auto due = Clock::now() + 50us;
        while (Clock::now() < due) {
        }
        auto view = writer->beginWrite(1, 5s);
        if (!view) {
            break;
        }
        const std::int64_t stamp = nowNs();
        const auto hi = static_cast<std::int32_t>(stamp >> 32);
        const auto lo = static_cast<std::int32_t>(static_cast<std::uint32_t>(stamp & 0xFFFFFFFF));
        std::memcpy(view->part(0).at(0, 0), &hi, sizeof(hi));
        std::memcpy(view->part(0).at(1, 0), &lo, sizeof(lo));
        writer->commit(1);
    }
    writer->finish();
    consumer.join();
    std::sort(latencies.begin(), latencies.end());
    const auto at = [&](double q) {
        return latencies.empty() ? 0.0 : static_cast<double>(latencies[static_cast<std::size_t>(q * static_cast<double>(latencies.size() - 1))]);
    };
    return {at(0.5), at(0.99), at(0.999)};
}

/** How a stream run fills the ring. */
enum class Feed : std::uint8_t
{
    Copy,  /**< The producer writes through beginWrite()/commit(), like a USB or network backend. */
    Dma,   /**< A card thread writes granted space of an adopted buffer; the driver commits what it reports. */
    Output /**< The application writes an output stream; the device's gating reader consumes it. */
};

struct StreamCase
{
    std::size_t channels = 1;
    SampleFormat format = SampleFormat::Int16;
    Feed feed = Feed::Copy;
    bool display = false;        /**< Also attach a Latest reader polling the newest second, as a display does. */
    double rate = 0.0;           /**< Samples per second and channel; 0 = as fast as the consumer takes them. */
    std::uint64_t bytes = 0;     /**< Data to move. */
    SampleStreamOptions options; /**< Ring knobs; capacitySamples 0 selects the block and time based default. */
    CpuPair cpus = kUnpinned;    /**< Producer (the calling thread) and consumer CPUs. */
};

/** One page of an adopted DMA buffer; a vector of them is page-aligned and contiguous. */
struct alignas(4096) Page
{
    std::array<std::byte, 4096> bytes;
};

struct StreamResult
{
    double gigabytesPerSecond = -1.0; /**< -1 if a sample was lost, corrupted or not delivered. */
    std::optional<double> cpuSeconds;
    StreamCounts counts;
};

/**
 * Moves @p c.bytes through one ring into a consumer that checks every byte. Unpaced runs gate the producer on the
 * consumer, so nothing may be lost and the number is the end-to-end rate; paced runs do not, as a live device
 * cannot wait, so the rate shows whether the consumer keeps up.
 */
StreamResult streamThroughput(const StreamCase& c)
{
    const std::size_t frame = c.channels * bytes_per_sample(c.format);
    const std::size_t block =
        c.rate > 0.0 ? std::bit_floor(std::max<std::size_t>(1, static_cast<std::size_t>(c.rate / 1000.0)))
                     : std::bit_floor(std::max<std::size_t>(1, 65536 / frame));
    SampleStreamOptions options = c.options;
    if (options.capacitySamples == 0) {
        options.capacitySamples = acqbench::ring_samples(block, c.rate);
    }
    const std::size_t capacity = std::bit_ceil(options.capacitySamples);
    std::vector<Page> dmaPages;
    std::byte* dmaBuffer = nullptr;
    if (c.feed == Feed::Dma) {
        dmaPages.resize((capacity * frame + sizeof(Page) - 1) / sizeof(Page));
        dmaBuffer = dmaPages.front().bytes.data();
        options.external.data = dmaBuffer;
        options.external.bytes = capacity * frame;
    }
    const StreamDirection direction = c.feed == Feed::Output ? StreamDirection::Output : StreamDirection::Input;
    auto writer = StreamWriter::create(streamInfo(c.channels, c.format, SampleLayout::Interleaved, direction), options);
    if (!writer) {
        return {};
    }
    StreamReaderOptions consumerOptions;
    consumerOptions.gating = c.rate <= 0.0 || c.feed == Feed::Output;
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless, consumerOptions);
    auto display = writer->stream().reader(StreamReader::ReadMode::Latest);
    const std::uint64_t total = std::max<std::uint64_t>(c.bytes / frame / block, 1) * block;
    // Every byte of sample s is fillByte(s), so the consumer can check what it reads without a reference copy.
    const auto fillByte = [block](std::uint64_t s) {
        return static_cast<std::uint8_t>((s / block) % 251 + 1);
    };
    bool corrupt = false;
    std::uint64_t blocks = 0;
    pinTo(c.cpus[0]);
    std::thread consumer([&] {
        pinTo(c.cpus[1]);
        // A non-gating reader can lose its entire outstanding view at
        // release. Retire each paced block as soon as it has been checked.
        const std::size_t limit = c.rate > 0.0 ? block : 0;
        while (true) {
            auto view = reader->acquire(1, 5s, limit);
            if (!view) {
                return;
            }
            std::uint64_t s = view->firstSample();
            for (std::size_t p = 0; p < view->partCount(); ++p) {
                const SampleBlockReadPart& part = view->part(p);
                const auto* bytes = reinterpret_cast<const std::byte*>(part.data);
                if (!acqbench::matches_pattern({bytes, part.samples * frame}, s, frame, block))
                    corrupt = true;
                s += part.samples;
            }
            static_cast<void>(reader->release(*view));
        }
    });
    std::atomic<bool> producing{true};
    std::thread viewer;
    if (c.display) {
        viewer = std::thread([&] {
            const auto window = static_cast<std::size_t>(c.rate > 0.0 ? c.rate : 1000.0);
            while (producing.load(std::memory_order_acquire)) {
                if (auto view = display->acquire(1, 20ms, window)) {
                    static_cast<void>(display->release(*view));
                }
                std::this_thread::sleep_for(16ms);
            }
        });
    }

    PacedTransfer timing;
    const auto period = c.rate > 0.0 ? std::chrono::ceil<Clock::duration>(std::chrono::duration<double>(static_cast<double>(block) / c.rate)) : Clock::duration::zero();
    const BlockPacer pacer(c.rate > 0.0);
    const auto start = Clock::now();
    const auto cpuStart = acqbench::process_cpu_seconds();
    if (c.feed == Feed::Dma) {
        constexpr std::uint64_t kInFlight = 8; // blocks the card may have granted at once, like its notify queue
        std::atomic<std::uint64_t> granted{0};
        std::atomic<std::uint64_t> written{0};
        std::thread card([&] {
            std::uint64_t w = 0;
            while (w < total) {
                const std::uint64_t g = granted.load(std::memory_order_acquire);
                if (g == w) {
                    std::this_thread::yield();
                    continue;
                }
                for (; w < g; w += block) {
                    std::memset(dmaBuffer + (w & (capacity - 1)) * frame, fillByte(w), block * frame);
                }
                written.store(w, std::memory_order_release);
            }
        });
        std::uint64_t g = 0;
        std::uint64_t committed = 0;
        while (committed < total) {
            while (g < total && g - committed < kInFlight * block && writer->grant(block).ok()) {
                g += block;
                ++blocks;
                granted.store(g, std::memory_order_release);
            }
            const std::uint64_t done = written.load(std::memory_order_acquire);
            if (done > committed) {
                writer->commit(static_cast<std::size_t>(done - committed));
                committed = done;
            } else {
                std::this_thread::yield();
            }
        }
        card.join();
    } else {
        for (std::uint64_t written = 0; written < total; written += block) {
            auto deadline = start;
            if (c.rate > 0.0) {
                deadline += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(static_cast<double>(written) / c.rate));
                pacer.waitUntil(deadline);
            }
            auto view = writer->beginWrite(block, 10s);
            if (!view) {
                break;
            }
            for (std::size_t p = 0; p < view->partCount(); ++p) {
                std::memset(view->part(p).data, fillByte(written), view->part(p).samples * frame);
            }
            writer->commit(block);
            ++blocks;
            if (c.rate > 0.0) {
                const auto delay = Clock::now() - deadline;
                timing.worstDelay = std::max(timing.worstDelay, delay);
                if (delay >= period) {
                    ++timing.lateBlocks;
                }
            }
        }
    }
    writer->finish();
    consumer.join();
    const double s = secondsSince(start);
    const auto cpuEnd = acqbench::process_cpu_seconds();
    producing.store(false, std::memory_order_release);
    if (viewer.joinable()) {
        viewer.join();
    }
    const SampleStreamStats producer = writer->stream().stats();
    StreamResult result;
    // On release an overwritten view is counted as lost. Its samples must
    // not also appear in the delivered count on a failed non-gating run.
    const auto consumed = reader->stats();
    result.counts = {consumed.delivered, blocks, consumed.lost};
    if (c.rate > 0.0) {
        timing.committed = producer.committed;
        timing.overruns = consumed.overruns;
        timing.capacity = capacity;
        timing.block = block;
        result.counts.paced = timing;
    }
    if (consumed.delivered != total || consumed.lost != 0 || corrupt || producer.underrun != 0) {
        return result;
    }
    const double gigabytes = static_cast<double>(total * frame) / 1e9;
    result.gigabytesPerSecond = gigabytes / s;
    if (cpuStart && cpuEnd && *cpuEnd >= *cpuStart)
        result.cpuSeconds = *cpuEnd - *cpuStart;
    return result;
}

#if defined(MNE_ACQ_BENCH_RECORDING)
struct RecordResult
{
    double ratePerChannel = -1.0; /**< Producer rate in kS/s per channel; -1 if the recorder lost a sample. */
    double producerGigabytesPerSecond = 0.0;
    double diskMegabytesPerSecond = 0.0; /**< Bytes the recorder wrote per second until everything was on disk. */
    StreamCounts counts;
};

/**
 * Records a stream to a temporary FIFF file while a producer fills it. Paced runs (@p rate > 0) must record every
 * sample at the full rate; unpaced runs push @p bytes as fast as the ring allows, so they show that the recorder's
 * reader never slows the producer and how fast the recorder writes.
 */
/** A new directory in the system's temporary directory, removed with everything in it at the end of the scope. */
class TemporaryDir
{
public:
    TemporaryDir()
    {
        std::random_device random;
        std::error_code error;
        const std::filesystem::path base = std::filesystem::temp_directory_path(error);
        for (int attempt = 0; !error && attempt < 16; ++attempt) {
            const std::filesystem::path candidate = base / ("mne_acq_bench_" + std::to_string(random()));
            if (std::filesystem::create_directory(candidate, error)) {
                m_path = candidate;
                return;
            }
        }
    }
    ~TemporaryDir()
    {
        std::error_code error;
        if (!m_path.empty())
            std::filesystem::remove_all(m_path, error);
    }
    TemporaryDir(const TemporaryDir&) = delete;
    TemporaryDir& operator=(const TemporaryDir&) = delete;

    bool isValid() const
    {
        return !m_path.empty();
    }
    std::filesystem::path filePath(const std::string& name) const
    {
        return m_path / name;
    }

private:
    std::filesystem::path m_path;
};

RecordResult recordRun(std::size_t channels, SampleFormat format, double rate, std::uint64_t bytes)
{
    TemporaryDir dir;
    StreamInfo info = streamInfo(channels, format);
    for (StreamChannelInfo& ch : info.channels) {
        ch.offset = 0.0; // native samples, no physical conversion
    }
    info.sfreq = rate > 0.0 ? rate : 1000.0;
    const std::size_t frame = channels * bytes_per_sample(format);
    const std::size_t block = rate > 0.0 ? std::bit_floor(std::max<std::size_t>(1, static_cast<std::size_t>(rate / 1000.0)))
                                         : std::bit_floor(std::max<std::size_t>(1, 65536 / frame));
    auto writer = StreamWriter::create(info, ringOptions(std::max<std::size_t>(65536, 2 * static_cast<std::size_t>(rate))));
    if (!writer || !dir.isValid()) {
        return {};
    }
    FIFFRecorderOptions options;
    options.bufferSamples = rate > 0.0 ? static_cast<std::size_t>(rate / 4.0) : 16 * block;
    auto recorder = FIFFRecorder::start(writer->stream(), utf8_from_path(dir.filePath("bench_raw.fif")), options);
    if (!recorder) {
        return {};
    }
    const std::uint64_t total = std::max<std::uint64_t>(bytes / frame / block, 1) * block;
    RecordResult result;
    const BlockPacer pacer(rate > 0.0);
    const auto start = Clock::now();
    for (std::uint64_t written = 0; written < total; written += block) {
        if (rate > 0.0) {
            pacer.waitUntil(start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(static_cast<double>(written) / rate)));
        }
        auto view = writer->beginWrite(block);
        if (!view) {
            return {};
        }
        for (std::size_t p = 0; p < view->partCount(); ++p) {
            std::memset(view->part(p).data, static_cast<int>(written % 251), view->part(p).samples * frame);
        }
        writer->commit(block);
        ++result.counts.blocks;
    }
    const double produced = secondsSince(start);
    writer->finish();
    if (!recorder->stop().ok()) {
        return {};
    }
    const double recorded = secondsSince(start);
    const FIFFRecorderStats stats = recorder->stats();
    result.counts.samples = stats.samples;
    result.counts.lost = stats.lost;
    result.producerGigabytesPerSecond = static_cast<double>(total * frame) / 1e9 / produced;
    result.diskMegabytesPerSecond = static_cast<double>(stats.bytes) / 1e6 / recorded;
    if (stats.samples == total && (rate <= 0.0 || stats.lost == 0)) {
        result.ratePerChannel = static_cast<double>(total) / produced / 1e3;
    }
    return result;
}
#endif

/** decode() of a 64 x 4096 interleaved block into a column-major T matrix. @return G output elements/s. */
template<typename T>
double decodeRate(SampleFormat format, int trials)
{
    constexpr std::size_t kChannels = 64;
    constexpr std::size_t kBlock = 4096;
    auto writer = StreamWriter::create(streamInfo(kChannels, format), ringOptions(8 * kBlock));
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    auto in = writer->beginWrite(kBlock);
    for (std::size_t p = 0; p < in->partCount(); ++p) {
        std::memset(in->part(p).data, 1, in->part(p).samples * kChannels * bytes_per_sample(format));
    }
    writer->commit(kBlock);
    auto view = reader->acquire(kBlock, 0ns);
    std::vector<T> out(kChannels * kBlock);
    const auto target = StridedMatrixRef<T>::columnMajor(out.data(), kChannels, kBlock);
    const double rate = static_cast<double>(kChannels * kBlock) / 1e9 /
        minSecondsPerCall(trials, 4, [&] { static_cast<void>(decode(*view, target)); });
    static_cast<void>(reader->release(*view));
    return rate;
}

/** encode() of a column-major float 64 x 4096 block into an output stream. @return G input elements/s. */
double encodeRate(SampleFormat format, int trials)
{
    constexpr std::size_t kChannels = 64;
    constexpr std::size_t kBlock = 4096;
    auto writer = StreamWriter::create(streamInfo(kChannels, format, SampleLayout::Interleaved, StreamDirection::Output),
                                       ringOptions(8 * kBlock));
    std::vector<float> in(kChannels * kBlock, 0.25F);
    const auto source = StridedMatrixRef<const float>::columnMajor(in.data(), kChannels, kBlock);
    auto view = writer->beginWrite(kBlock);
    return static_cast<double>(kChannels * kBlock) / 1e9 /
        minSecondsPerCall(trials, 4, [&] { static_cast<void>(encode(source, *view)); });
}

std::vector<Metric> run(const Settings& s)
{
    std::vector<Metric> metrics;
    const int ops = s.quick ? 200000 : 2000000;
    for (const int readers : {1, 2, 4, 8}) {
        const std::string name = "op_cost_" + std::to_string(readers) + "_readers";
        if (wanted(s, {name})) {
            metrics.push_back({name, best(s, false, [&] { return opCost(readers, ops); }), "ns", false});
        }
    }
    const int commits = s.quick ? 2000 : 20000;
    const struct
    {
        StreamReader::ReadMode mode;
        const char* name;
    } modes[] = {{StreamReader::ReadMode::LowLatency, "spin"}, {StreamReader::ReadMode::Lossless, "block"}};
    for (const auto& m : modes) {
        const std::string prefix = std::string("wake_") + m.name + "_";
        if (!wanted(s, {prefix + "p50", prefix + "p99", prefix + "p999"})) {
            continue;
        }
        std::array<double, 3> bestLatency{1e18, 1e18, 1e18};
        for (int r = 0; r < s.repeats; ++r) {
            const auto l = wakeLatency(m.mode, commits);
            for (std::size_t i = 0; i < 3; ++i) {
                bestLatency[i] = std::min(bestLatency[i], l[i]);
            }
        }
        metrics.push_back({prefix + "p50", bestLatency[0], "ns", false});
        metrics.push_back({prefix + "p99", bestLatency[1], "ns", false, m.mode == StreamReader::ReadMode::LowLatency ? 50000.0 : 0.0});
        metrics.push_back({prefix + "p999", bestLatency[2], "ns", false});
    }
    if (wanted(s, {"wake_output_p50", "wake_output_p99", "wake_output_p999"})) {
        std::array<double, 3> output{1e18, 1e18, 1e18};
        for (int r = 0; r < s.repeats; ++r) {
            const auto l = wakeLatency(StreamReader::ReadMode::LowLatency, commits, StreamDirection::Output);
            for (std::size_t i = 0; i < 3; ++i) {
                output[i] = std::min(output[i], l[i]);
            }
        }
        metrics.push_back({"wake_output_p50", output[0], "ns", false});
        metrics.push_back({"wake_output_p99", output[1], "ns", false});
        metrics.push_back({"wake_output_p999", output[2], "ns", false});
    }
    // Pinned producer and consumer on the ring's NUMA node: no migration, so no cold caches after a move.
    const std::optional<CpuPair> pair = pinnablePair();
    if (pair && wanted(s, {"wake_spin_pinned_p50", "wake_spin_pinned_p99", "wake_spin_pinned_p999"})) {
        std::array<double, 3> pinned{1e18, 1e18, 1e18};
        for (int r = 0; r < s.repeats; ++r) {
            const auto l = onOwnThread([&] {
                return wakeLatency(StreamReader::ReadMode::LowLatency, commits, StreamDirection::Input, *pair);
            });
            for (std::size_t i = 0; i < 3; ++i) {
                pinned[i] = std::min(pinned[i], l[i]);
            }
        }
        metrics.push_back({"wake_spin_pinned_p50", pinned[0], "ns", false});
        metrics.push_back({"wake_spin_pinned_p99", pinned[1], "ns", false, 50000.0});
        metrics.push_back({"wake_spin_pinned_p999", pinned[2], "ns", false});
    }
    const std::uint64_t bytes = s.quick ? (std::uint64_t(256) << 20) : (std::uint64_t(4) << 30);
    // Best of several shorter streams: a stream is two threads, and one slow placement must not set the value.
    Settings streams = s;
    streams.repeats = 8 * s.repeats;
    const auto gbps = [&](const StreamCase& c) {
        return best(streams, true, [&] { return streamThroughput(c).gigabytesPerSecond; });
    };
    const auto ring = [&](const std::string& name, const StreamCase& c) {
        if (wanted(s, {name})) {
            metrics.push_back({name, gbps(c), "GB/s", true});
        }
    };
    for (const std::size_t channels : {1U, 64U, 1024U, 4096U}) {
        ring("ring_int16_" + std::to_string(channels) + "_ch", {channels, SampleFormat::Int16, Feed::Copy, false, 0.0, bytes / 8, {}});
    }

    // Ring knobs on the 1,024-channel stream.
    SampleStreamOptions knob;
    knob.lockMemory = true;
    ring("ring_int16_1024_ch_locked", {1024, SampleFormat::Int16, Feed::Copy, false, 0.0, bytes / 8, knob});
    knob = {};
    knob.mirror = false;
    ring("ring_int16_1024_ch_unmirrored", {1024, SampleFormat::Int16, Feed::Copy, false, 0.0, bytes / 8, knob});
    knob.hugePages = true;
    ring("ring_int16_1024_ch_hugepages", {1024, SampleFormat::Int16, Feed::Copy, false, 0.0, bytes / 8, knob});

    // A digitizer card writing by DMA (4 channels, any rate up to its limit) and an output stream to a device.
    ring("dma_int16_4_ch", {4, SampleFormat::Int16, Feed::Dma, false, 0.0, bytes / 8, {}});
    ring("output_float32_64_ch", {64, SampleFormat::Float32, Feed::Output, false, 0.0, bytes / 8, {}});

    // 1,000 float32 channels: sustained with a recorder plus a display, and paced at 20 kHz without loss.
    SampleStreamOptions wide;
    wide.capacitySamples = 16384;
    const auto sustainedRun = [&](CpuPair cpus, CpuMeasurement* cpu) {
        const StreamCase sustained{1000, SampleFormat::Float32, Feed::Copy, true, 0.0, bytes / 8, wide, cpus};
        StreamResult bestRun{};
        // Windows charges CPU time in ticks of 15.6 ms. Add trials until ten ticks bound the error of the CPU cost to
        // about 10 %; they take no part in the best rate, though a loss in one of them still fails the row.
        constexpr double kCpuSeconds = 0.16;
        const auto cpuDeadline = Clock::now() + 5s;
        const auto moreCpu = [&] {
            return cpu && cpu->trials > 0 && cpu->seconds < kCpuSeconds && Clock::now() < cpuDeadline;
        };
        for (int r = 0; r < streams.repeats || moreCpu(); ++r) {
            const StreamResult run = onOwnThread([&] { return streamThroughput(sustained); });
            // Individual 32 MiB trials can be shorter than one CPU clock
            // tick. Accumulate transfer windows only, excluding setup and teardown.
            if (cpu && run.cpuSeconds && run.gigabytesPerSecond >= 0.0) {
                cpu->seconds += *run.cpuSeconds;
                cpu->bytes += run.counts.samples * sustained.channels * bytes_per_sample(sustained.format);
                ++cpu->trials;
            }
            if (r == 0 || run.gigabytesPerSecond < 0.0 || (r < streams.repeats && run.gigabytesPerSecond > bestRun.gigabytesPerSecond)) {
                bestRun = run;
            }
            if (bestRun.gigabytesPerSecond < 0.0) {
                break; // a loss is never hidden by a later good run
            }
        }
        return bestRun;
    };
    if (wanted(s, {"sustained_float32_1000_ch_2_readers", "cpu_sustained_float32_1000_ch"})) {
        CpuMeasurement cpu;
        const StreamResult bestSustained = sustainedRun(kUnpinned, &cpu);
        metrics.push_back({"sustained_float32_1000_ch_2_readers", bestSustained.gigabytesPerSecond, "GB/s", true, 2.0, bestSustained.counts});
        const bool valid = cpu.trials >= streams.repeats && cpu.bytes > 0 && cpu.seconds > 0.0;
        const double secondsPerGB = valid ? cpu.seconds * 1e9 / static_cast<double>(cpu.bytes) : -1.0;
        // Preserve the stream failure even if --rows selected only CPU cost.
        Metric cost{"cpu_sustained_float32_1000_ch", secondsPerGB, "s/GB", false};
        if (bestSustained.gigabytesPerSecond >= 0.0)
            cost.cpu = cpu;
        metrics.push_back(cost);
    }
    if (pair && wanted(s, {"sustained_float32_1000_ch_pinned"})) {
        const StreamResult pinned = sustainedRun(*pair, nullptr);
        metrics.push_back({"sustained_float32_1000_ch_pinned", pinned.gigabytesPerSecond, "GB/s", true, 2.0, pinned.counts});
    }

    // Paced rate sweep, all without loss: a 64-channel EEG at 1 kHz, 1,000 channels at 20 kHz, and a 4-channel
    // digitizer at 62.5 MHz (250 MS/s aggregate).
    const double pacedSeconds = s.pacedSeconds > 0.0 ? s.pacedSeconds : (s.quick ? 2.0 : 10.0);
    const auto paced = [&](const char* name, std::size_t channels, SampleFormat format, double rate, bool display,
                           const SampleStreamOptions& options) {
        if (!wanted(s, {name})) {
            return;
        }
        const double bytesPerSecond = rate * static_cast<double>(channels * bytes_per_sample(format));
        const StreamCase c{channels, format, Feed::Copy, display, rate,
                           static_cast<std::uint64_t>(pacedSeconds * bytesPerSecond), options};
        const StreamResult result = streamThroughput(c);
        const double measured = result.gigabytesPerSecond;
        metrics.push_back({name, measured < 0.0 ? -1.0 : measured * 1e9 / bytesPerSecond * rate / 1e3, "kS/s per ch", true,
                           rate / 1e3 * 0.99, result.counts});
    };
    paced("paced_float32_64_ch_1_khz", 64, SampleFormat::Float32, 1000.0, true, {});
    paced("paced_float32_1000_ch_20_khz", 1000, SampleFormat::Float32, 20000.0, true, wide);
    paced("paced_int16_4_ch_62500_khz", 4, SampleFormat::Int16, 62.5e6, false, {});

#if defined(MNE_ACQ_BENCH_RECORDING)
    // Recording to FIFF: 256 channels at 20 kHz must reach the disk without a lost sample; flat out, the
    // recorder's reader must not slow the producer below the ring rate (compare ring_int16_64_ch).
    if (wanted(s, {"record_float32_256_ch_20_khz"})) {
        const RecordResult paced256 = recordRun(256, SampleFormat::Float32, 20000.0,
                                                static_cast<std::uint64_t>(pacedSeconds * 20000.0 * 256 * 4));
        metrics.push_back({"record_float32_256_ch_20_khz", paced256.ratePerChannel, "kS/s per ch", true, 20.0 * 0.99, paced256.counts});
    }
    if (wanted(s, {"record_producer_int16_64_ch", "record_disk_int16_64_ch"})) {
        const RecordResult flatOut = recordRun(64, SampleFormat::Int16, 0.0, bytes / 8);
        metrics.push_back({"record_producer_int16_64_ch", flatOut.producerGigabytesPerSecond, "GB/s", true, 0.0, flatOut.counts});
        metrics.push_back({"record_disk_int16_64_ch", flatOut.diskMegabytesPerSecond, "MB/s", true});
    }
#endif

    const int trials = s.quick ? 50 : 200;
    for (const SampleFormat f : {SampleFormat::Int16, SampleFormat::Int24Packed, SampleFormat::Int32,
                                 SampleFormat::Float32}) {
        const std::string name = "decode_" + std::string(sample_format_name(f)) + "_to_float";
        if (wanted(s, {name})) {
            metrics.push_back({name, best(s, true, [&] { return decodeRate<float>(f, trials); }), "Gelem/s", true});
        }
    }
    if (wanted(s, {"decode_ComplexInt16_to_cfloat"})) {
        metrics.push_back({"decode_ComplexInt16_to_cfloat",
                           best(s, true, [&] { return decodeRate<std::complex<float>>(SampleFormat::ComplexInt16, trials); }),
                           "Gelem/s", true});
    }
    for (const SampleFormat f : {SampleFormat::Int16, SampleFormat::Float32}) {
        const std::string name = "encode_float_to_" + std::string(sample_format_name(f));
        if (wanted(s, {name})) {
            metrics.push_back({name, best(s, true, [&] { return encodeRate(f, trials); }), "Gelem/s", true});
        }
    }
    // A measurement yields all of its rows; only the selected ones are reported
    std::erase_if(metrics, [&s](const Metric& m) { return !wanted(s, {m.name}); });
    return metrics;
}

/** @return The non-empty items of the comma-separated @p text. */
std::vector<std::string> splitList(const std::string& text)
{
    std::vector<std::string> items;
    for (std::size_t begin = 0; begin <= text.size();) {
        const std::size_t end = std::min(text.find(',', begin), text.size());
        if (end > begin) {
            items.push_back(text.substr(begin, end - begin));
        }
        begin = end + 1;
    }
    return items;
}

// Keep --json FILE for earlier scripts and CI. A standalone --json
// requests the same stdout contract as the other tools.
void parse_arguments(CommandLineParser& parser, int argc, char* argv[])
{
    std::vector<std::string> arguments(argv, argv + argc);
    for (int i = 1; i < argc; ++i) {
        auto& arg = arguments[i];
        if ((arg == "--json" || arg == "-json") && i + 1 < argc && !arguments[i + 1].starts_with("-"))
            arg = "--report";
        else if (arg.starts_with("--json=") || arg.starts_with("-json="))
            arg = "--report" + arg.substr(arg.find('='));
    }
    std::vector<const char*> pointers;
    for (const auto& arg : arguments)
        pointers.push_back(arg.c_str());
    parser.process(argc, pointers.data(), "mne_acq_bench", MNE_CPP_VERSION);
}

//=============================================================================================================

JSONObject result_schema()
{
    const JSONObject text{{"type", "string"}}, flag{{"type", "boolean"}}, number{{"type", "number"}}, count{{"type", "integer"}, {"minimum", 0}};
    const JSONObject seconds{{"type", "number"}, {"x-unit", "s"}}, micros{{"type", "number"}, {"x-unit", "us"}}, hz{{"type", "number"}, {"x-unit", "Hz"}};
    const JSONObject violations{{"type", "array"}, {"items", text}};
    const JSONObject metric{{"type", "object"},
                            {"properties", JSONObject{{"name", text}, {"unit", text}, {"value", number}, {"better", JSONObject{{"enum", JSONArray{"higher", "lower"}}}}, {"target", number}, {"met_target", flag}, {"cpu_seconds", seconds}, {"processed_bytes", count}, {"trials", count}, {"committed", count}, {"overruns", count}, {"capacity_samples", count}, {"block_samples", count}, {"late_blocks", count}, {"max_commit_delay_us", micros}, {"samples", count}, {"blocks", count}, {"lost", count}}},
                            {"required", JSONArray{"name", "unit", "value", "better", "target"}}};
    const JSONObject wake{{"type", "object"},
                          {"properties", JSONObject{{"count", count}, {"min_us", micros}, {"p50_us", micros}, {"p95_us", micros}, {"mean_jitter_us", micros}, {"p99_us", micros}, {"p999_us", micros}, {"max_us", micros}}},
                          {"required", JSONArray{"count", "min_us", "p50_us", "p95_us", "p99_us", "p999_us", "max_us"}}};
    const JSONObject backend{{"type", "object"},
                             {"properties", JSONObject{{"seconds", seconds}, {"open_to_first_block_us", micros}, {"start_to_first_block_us", micros}, {"block_samples", count}, {"blocks", count}, {"samples", count}, {"committed", count}, {"warmup_samples", count}, {"drained_samples", count}, {"lost", count}, {"overruns", count}, {"rate", hz}, {"frame_bytes", count}, {"processed_bytes", count}, {"bytes_per_second", JSONObject{{"type", "number"}, {"x-unit", "B/s"}}}, {"allocation_scope", text}, {"allocations", count}, {"allocations_per_block", number}, {"schedule_to_wake", wake}, {"timestamp_to_wake", wake}, {"push_to_wake", wake}, {"pushed", count}, {"process_scope", text}, {"producer_commits", count}, {"backend_version", text}, {"cpu_seconds", seconds}, {"cpu_seconds_per_gb", JSONObject{{"type", "number"}, {"x-unit", "s/GB"}}}}},
                             {"required", JSONArray{"seconds", "open_to_first_block_us", "start_to_first_block_us", "block_samples", "blocks", "samples", "committed", "warmup_samples", "drained_samples", "lost", "overruns", "rate", "frame_bytes", "processed_bytes", "bytes_per_second", "allocation_scope", "allocations", "allocations_per_block", "producer_commits", "backend_version", "process_scope"}},
                             {"oneOf", JSONArray{JSONObject{{"required", JSONArray{"schedule_to_wake"}}}, JSONObject{{"required", JSONArray{"timestamp_to_wake"}}}, JSONObject{{"required", JSONArray{"push_to_wake", "pushed"}}}}}};
    const JSONObject run{{"type", "object"},
                         {"properties", JSONObject{{"source", text}, {"uri", text}, {"backend_version", text}, {"backend", backend}, {"warnings", violations}, {"gap_run", flag}, {"channels", count}, {"nominal_rate", hz}, {"rate", hz}, {"seconds", seconds}, {"committed", count}, {"samples", count}, {"blocks", count}, {"lost", count}, {"reported", count}, {"unreported", count}, {"upstream", count}, {"gaps", count}, {"index_skipped", count}, {"requested_gap", count}, {"injected", count}, {"mismatched", count}, {"overruns", count}, {"passed", flag}, {"violations", violations}}},
                         {"required", JSONArray{"source", "uri", "gap_run", "channels", "nominal_rate", "rate", "seconds", "committed", "samples", "blocks", "lost", "reported", "unreported", "upstream", "gaps", "index_skipped", "requested_gap", "injected", "mismatched", "overruns", "passed", "violations"}}};
    const JSONObject timing{{"type", "object"},
                            {"properties", JSONObject{{"count", count}, {"min_us", micros}, {"p50_us", micros}, {"p99_us", micros}, {"p999_us", micros}, {"max_us", micros}, {"mean_us", micros}, {"calls", count}, {"overruns", count}, {"budget_us", micros}}},
                            {"required", JSONArray{"count", "min_us", "p50_us", "p99_us", "p999_us", "max_us", "mean_us"}}};
    const JSONObject properties{{"tool", JSONObject{{"const", "mne_acq_bench"}}}, {"version", text}, {"build", text}, {"threads", count}, {"mode", JSONObject{{"enum", JSONArray{"benchmark", "soak", "backend", "latency"}}}}, {"machine_id", text}, {"run_id", text}, {"report", text}, {"quick", flag}, {"repeats", count}, {"paced_seconds", seconds}, {"integrity_passed", flag}, {"targets_met", flag}, {"metrics", JSONObject{{"type", "array"}, {"items", metric}, {"minItems", 1}}}, {"seconds", seconds}, {"gap", count}, {"min_rate", number}, {"passed", flag}, {"runs", JSONObject{{"type", "array"}, {"items", run}, {"minItems", 1}}}, {"source", text}, {"uri", text}, {"sfreq", hz}, {"block", count}, {"block_us", micros}, {"triggers", count}, {"pulses", count}, {"matched", count}, {"missed", count}, {"spurious", count}, {"missed_percent", number}, {"spurious_percent", number}, {"late_writes", count}, {"late_commits", count}, {"blocks", count}, {"overloads", count}, {"block_budget_us", micros}, {"lost_samples", count}, {"lost_timings", count}, {"cycle_counter", flag}, {"end_to_end", timing}, {"graph", timing}, {"nodes", JSONObject{{"type", "object"}, {"additionalProperties", timing}}}, {"violations", violations}};
    const auto mode = [](const char* name, const JSONArray& required) {
        return JSONObject{{"properties", JSONObject{{"mode", JSONObject{{"const", name}}}}}, {"required", required}};
    };
    return JSONObject{{"type", "object"}, {"properties", properties}, {"required", JSONArray{"tool", "version", "build", "threads", "mode"}}, {"oneOf", JSONArray{mode("benchmark", {"quick", "repeats", "paced_seconds", "metrics", "integrity_passed", "targets_met"}), mode("backend", {"machine_id", "run_id", "seconds", "min_rate", "passed", "runs"}), mode("soak", {"seconds", "gap", "min_rate", "passed", "runs"}), mode("latency", {"source", "uri", "seconds", "sfreq", "block", "block_us", "triggers", "pulses", "matched", "missed", "spurious", "missed_percent", "spurious_percent", "late_writes", "late_commits", "blocks", "overloads", "block_budget_us", "lost_samples", "lost_timings", "cycle_counter", "end_to_end", "graph", "nodes", "passed", "violations"})}}};
}

//=============================================================================================================

int publish_report(const CommandLineParser& parser, JSONObject report, std::string_view failure = {})
{
    report.insert("tool", "mne_acq_bench");
    report.insert("version", MNE_CPP_VERSION);
    report.insert("build", acq_build_hash());
    report.insert("threads", static_cast<int>(std::thread::hardware_concurrency()));
    if (parser.is_set("report")) {
        const auto path = parser.value("report");
        report.insert("report", path);
        std::ofstream file(path_from_utf8(path), std::ios::binary | std::ios::trunc);
        file << JSONDocument(report).to_json();
        file.close();
        if (!file)
            return parser.fail("io", std::format("Cannot write {}", path));
    }
    // Preserve the measurements and any loss counts even if integrity failed.
    parser.print_result(report);
    return failure.empty() ? 0 : parser.fail("computation", failure);
}

//=============================================================================================================

#if defined(MNE_ACQ_BENCH_ENGINE)
/** Prints a distribution of durations in microseconds. */
void printSummary(std::string_view name, const DurationSummary& s)
{
    const auto us = [](std::chrono::nanoseconds ns) {
        return static_cast<double>(ns.count()) / 1e3;
    };
    std::println("  {:<12} {:>8} x  p50 {:>9.2f}  p99 {:>9.2f}  p99.9 {:>9.2f}  max {:>9.2f} us", name, s.count, us(s.p50), us(s.p99),
                 us(s.p999), us(s.max));
}

int latency_mode(const acqbench::LatencySettings& latency, const CommandLineParser& parser)
{
    if (!parser.json_output()) {
        std::println("mne_acq_bench {} (mne_acq {}) engine latency, {} for {} s, block {} at {} Hz, cycle counter: {}", MNE_CPP_VERSION,
                     acq_build_hash(), latency.source, latency.seconds, latency.block, latency.sfreq, CycleClock::hardware() ? "yes" : "no");
        std::fflush(stdout);
    }
    const acqbench::LatencyResult r = acqbench::runLatency(latency);
    if (!parser.json_output()) {
        std::println("  {} triggers, {} pulses, {} paired, {} missed, {} spurious ({} not written in time, {} committed too late); "
                     "{} blocks, {} over the block budget",
                     r.triggers, r.pulses, r.matched, r.missed, r.spurious, r.lateWrites, r.lateCommits, r.blocks, r.overloads);
        printSummary("end to end", r.endToEnd);
        printSummary("graph", r.graph);
        for (const acqbench::LatencyNodeTiming& node : r.nodes) {
            printSummary(node.id, node.timing);
        }
        for (const std::string& violation : r.violations) {
            std::println("    {}", violation);
        }
        std::fflush(stdout);
    }
    JSONObject report = acqbench::latencyJson(r);
    report.insert("mode", "latency");
    return publish_report(parser, report, r.violations.empty() ? "" : "The latency run failed");
}
#endif

int soak_mode(const acqbench::SoakSettings& soak, const CommandLineParser& parser)
{
    if (!parser.json_output()) {
        std::println("mne_acq_bench {} (mne_acq {}) {}, {} s per pass{}", MNE_CPP_VERSION, acq_build_hash(),
                     soak.profile ? "backend verification and measurement" : "soak", soak.seconds,
                     soak.gap > 0 ? std::format(", dropping {} samples on purpose", soak.gap) : std::string());
        std::fflush(stdout);
    }
    const std::vector<acqbench::SoakResult> results = acqbench::runSoak(soak);
    JSONArray runs;
    bool passed = true;
    for (const acqbench::SoakResult& r : results) {
        if (!parser.json_output()) {
            std::println("  {:<10} {:>5} ch x {:>8.1f} Hz {:>7.1f} s  samples {:>10}  blocks {:>8}  lost {:>6}  reported {:>6}  "
                         "unreported {:>3}  gaps {:>2}{}  {}",
                         r.source, r.channels, r.nominalRate, r.seconds, r.samples, r.blocks, r.lost, r.reported, r.unreported(),
                         r.gaps, r.gapRun ? std::format("  injected {:>6}", r.injected) : std::string(),
                         r.violations.empty() ? "passed" : "FAILED");
            if (!r.backend.empty()) {
                const bool board = r.backend.contains("timestamp_to_wake");
                const bool lsl = r.backend.contains("push_to_wake");
                const auto timing = r.backend.value(lsl ? "push_to_wake" : board ? "timestamp_to_wake"
                                                                                 : "schedule_to_wake")
                                        .to_object();
                std::println("    {:.1f} samples/s per channel | {:.3f} MB/s | {:.3f} CPU s/GB | {:.4f} allocations/block ({})",
                             r.backend.value("rate").to_double(), r.backend.value("bytes_per_second").to_double() / 1e6,
                             r.backend.value("cpu_seconds_per_gb").to_double(), r.backend.value("allocations_per_block").to_double(),
                             r.backend.value("allocation_scope").to_std_string());
                std::println("    First block after open {:.2f} ms | after start {:.2f} ms",
                             r.backend.value("open_to_first_block_us").to_double() / 1000.0,
                             r.backend.value("start_to_first_block_us").to_double() / 1000.0);
                std::println("    {} to reader wake, {} blocks | p50 {:.2f} us | p95 {:.2f} us | p99 {:.2f} us | p99.9 {:.2f} us",
                             lsl ? "loopback outlet push" : board ? "board UTC timestamp"
                                                                  : "nominal block end",
                             timing.value("count").to_integer(), timing.value("p50_us").to_double(), timing.value("p95_us").to_double(),
                             timing.value("p99_us").to_double(), timing.value("p999_us").to_double());
                if (timing.contains("mean_jitter_us"))
                    std::println("    Mean absolute change between consecutive delays {:.2f} us", timing.value("mean_jitter_us").to_double());
            }
            for (const auto& warning : r.warnings)
                std::println("    Warning: {}", warning);
            for (const std::string& violation : r.violations) {
                std::println("    {}", violation);
            }
        }
        passed &= r.violations.empty();
        runs.append(acqbench::soakJson(r));
    }
    std::fflush(stdout);
    JSONObject report{{"mode", soak.profile ? "backend" : "soak"}, {"seconds", soak.seconds}, {"gap", soak.gap}, {"min_rate", soak.minRate}, {"passed", passed}, {"runs", runs}};
    if (soak.profile) {
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        report.insert("run_id", std::format("{}-{:08x}", std::chrono::duration_cast<std::chrono::microseconds>(now).count(), std::random_device{}()));
        report.insert("machine_id", parser.value("machine-id"));
        return publish_report(parser, report, passed ? "" : "Backend verification or measurement failed. See runs[].violations.");
    }
    return publish_report(parser, report, passed ? "" : "A soak run lost samples without reporting them, delivered wrong data or missed its rate");
}

bool met_target(const Metric& metric)
{
    return metric.value >= 0.0 && (metric.higherIsBetter ? metric.value >= metric.target : metric.value <= metric.target);
}

JSONObject benchmark_report(const std::vector<Metric>& metrics, const Settings& s, bool lost)
{
    bool targetsMet = true;
    JSONArray list;
    for (const Metric& m : metrics) {
        JSONObject metric{{"name", m.name},
                          {"value", m.value},
                          {"unit", m.unit},
                          {"better", m.higherIsBetter ? "higher" : "lower"},
                          {"target", m.target}};
        if (m.target > 0.0) {
            metric.insert("met_target", met_target(m));
            targetsMet &= met_target(m);
        }
        if (m.cpu) {
            metric.insert("cpu_seconds", m.cpu->seconds);
            metric.insert("processed_bytes", m.cpu->bytes);
            metric.insert("trials", m.cpu->trials);
        }
        if (m.counts) {
            metric.insert("samples", m.counts->samples);
            metric.insert("blocks", m.counts->blocks);
            metric.insert("lost", m.counts->lost);
            if (m.counts->paced) {
                const auto& timing = *m.counts->paced;
                metric.insert("committed", timing.committed);
                metric.insert("overruns", timing.overruns);
                metric.insert("capacity_samples", timing.capacity);
                metric.insert("block_samples", timing.block);
                metric.insert("late_blocks", timing.lateBlocks);
                metric.insert("max_commit_delay_us", std::chrono::duration<double, std::micro>(timing.worstDelay).count());
            }
        }
        list.append(metric);
    }
    return JSONObject{{"mode", "benchmark"}, {"quick", s.quick}, {"repeats", s.repeats}, {"paced_seconds", s.pacedSeconds}, {"metrics", list}, {"integrity_passed", !lost}, {"targets_met", targetsMet}};
}
} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser(
        "Performance suite of the MNE-CPP acquisition library: per-call cost of the stream protocol, commit-to-wake "
        "latency (spinning, blocking and output readers), verified throughput over a channel sweep, with ring knobs, "
        "a DMA card, an output stream and 1,000 channels with a recorder and a display, paced runs from 1 kHz to "
        "62.5 MHz that must not lose a sample, recording to FIFF (paced without loss, and flat out), and the "
        "decode/encode converters. Where threads can be pinned, the "
        "spinning wake-up and the 1,000-channel stream are repeated with producer and consumer pinned to two CPUs of "
        "the ring's NUMA node. Rates use the fastest run. CPU time per GB combines all trials. With --soak, sources run by URI at their "
        "nominal rate instead, and every sample is checked.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"quick"}, "Short runs (about 10 s), for CI regression checks.", {}, {}});
    parser.add_option({{"repeats"}, "Runs per measurement.", "n", "3", CommandLineValueInfo::integer(1, std::numeric_limits<int>::max() / 8)});
    parser.add_json_option(result_schema());
    parser.add_option({{"report"}, "Write the JSON report to a file (also accepts legacy --json FILE).", "file", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"paced-seconds"},
                       "Duration of each paced run and of each --soak run, e.g. 600 for a 10-minute soak (default 10, or 2 "
                       "with --quick).",
                       "s",
                       {},
                       CommandLineValueInfo::number(0)});
    parser.add_option({{"rows"},
                       "Measure only these rows: comma-separated name prefixes, e.g. paced_,decode_int16 (default all). "
                       "The JSON report gives the samples, blocks and lost samples of single stream runs.",
                       "prefixes",
                       {}});
    parser.add_option({{"backend"},
                       "Verify samples against a reference, then reopen each paced device for a separate --paced-seconds "
                       "run. Comma-separated sources: synthetic, fiff, lsl, brainflow (synthetic board -1 only, requires "
                       "BrainFlow 5), or amplifier simulators brainamp, gusbamp, tmsi, eego, unicorn, natus, neuromag, ftbuffer and babymeg. No physical "
                       "devices. Reports payload throughput, CPU, linked C++ allocations and time to reader wake "
                       "from the nominal block end, BrainFlow UTC timestamp or loopback LSL push. BrainFlow and LSL "
                       "read one sample per block. LSL process costs include the outlet. Simulator schedules start "
                       "at the start() call and use native transfers. "
                       "Use --machine-id for comparable reports. Each pass takes the requested duration.",
                       "sources",
                       {}});
    parser.add_option({{"machine-id"}, "Public machine label for --backend reports. Avoid hostnames or personal information.", "label", "unlabelled"});
    parser.add_option({{"soak"},
                       "Run each source at its nominal rate for --paced-seconds. Choose synthetic, fiff, lsl "
                       "(all runs these three), or brainflow (synthetic board -1 only, requires BrainFlow 5). "
                       "Separate multiple sources with commas. Check every sample, index continuity and loss "
                       "accounting through a lossless reader. Exit code 1 on any violation. --json writes the counts.",
                       "sources",
                       {}});
    parser.add_option({{"soak-gap"},
                       "With --soak: drop this many samples on purpose in every run (synthetic and fiff: rounded up to "
                       "whole blocks of 64) and check that exactly they are reported, as one discontinuity.",
                       "n",
                       {},
                       CommandLineValueInfo::integer(1)});
    parser.add_option({{"soak-min-rate"},
                       "With --soak: fail a run that commits fewer samples per second than this fraction of the nominal "
                       "rate (0 = no rate check, e.g. for short runs on a shared test runner; gap runs never check it).",
                       "fraction",
                       "0.98",
                       CommandLineValueInfo::number(0, 1)});
    parser.add_option({{"fiff"}, "Raw FIFF file replayed by --soak fiff or --backend fiff.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"latency"},
                       "Engine latency instead of the rows: runs the graph replay -> filter -> trigger on the source "
                       "(synthetic, whose trigger output is recorded back) for --paced-seconds and reports the "
                       "amplifier-to-output latency of every trial trigger (p50, p99, p99.9) and the time of every node "
                       "and block from the cycle counter, against their budgets. Missed and spurious pulses are "
                       "counted (scripts/quality/check_latency_budget.py gates them); exit code 1 when nothing was "
                       "paired or a sample was lost. --json writes the report. Needs a build with mne_engine.",
                       "source",
                       {},
                       CommandLineValueInfo::one_of({"synthetic"})});
    // It acquires from devices to measure them: acquisition goes through MNE Scan, observe-only for agents (D23)
    parser.set_effects({"acquire", "write_file"});
    parse_arguments(parser, argc, argv);
    if (parser.is_set("report")) {
        const auto output = path_from_utf8(parser.value("report"));
        std::error_code ec;
        if (output.empty())
            return parser.fail("usage", "--report needs an output filename.");
        if (parser.is_set("fiff") && std::filesystem::equivalent(output, path_from_utf8(parser.value("fiff")), ec))
            return parser.fail("usage", "Choose a report path distinct from the recording in --fiff.");
    }

    Settings settings;
    settings.quick = parser.is_set("quick");
    const std::optional<int> repeats = to_int(parser.value("repeats"));
    if (!repeats || *repeats < 1) {
        return parser.fail("usage", std::format("--repeats needs a positive integer, got '{}'", parser.value("repeats")));
    }
    // The stream throughput trials use eight runs per repeat.
    if (*repeats > std::numeric_limits<int>::max() / 8)
        return parser.fail("usage", "--repeats is too large for the stream measurement count.");
    settings.repeats = *repeats;
    settings.pacedSeconds = settings.quick ? 2.0 : 10.0;
    if (parser.is_set("paced-seconds")) {
        const std::optional<double> seconds = to_double(parser.value("paced-seconds"));
        if (!seconds || !std::isfinite(*seconds) || *seconds <= 0.0) {
            return parser.fail("usage", std::format("--paced-seconds needs a positive number, got '{}'", parser.value("paced-seconds")));
        }
        if (*seconds >= static_cast<double>(std::numeric_limits<std::int64_t>::max()) / 1e9)
            return parser.fail("usage", "--paced-seconds exceeds the nanosecond clock range.");
        settings.pacedSeconds = *seconds;
    }
    if (parser.is_set("rows")) {
        settings.rows = splitList(parser.value("rows"));
        if (settings.rows.empty()) {
            return parser.fail("usage", "--rows needs at least one row name prefix");
        }
    }

    const bool profile = parser.is_set("backend");
    if (profile) {
        if (parser.is_set("soak") || parser.is_set("rows") || parser.is_set("latency"))
            return parser.fail("usage", "--backend excludes --soak, --rows and --latency");
        if (settings.pacedSeconds < 0.01 || settings.pacedSeconds > 86400)
            return parser.fail("usage", "--backend needs --paced-seconds between 0.01 and 86400 for the timing buffer");
        if (parser.is_set("soak-gap") || parser.is_set("soak-min-rate"))
            return parser.fail("usage", "--backend verifies the nominal rate without injected gaps. Remove --soak-gap and --soak-min-rate.");
    } else if (parser.is_set("machine-id")) {
        return parser.fail("usage", "--machine-id needs --backend");
    }
    if (!parser.is_set("soak") && (parser.is_set("soak-gap") || parser.is_set("soak-min-rate") || (!profile && parser.is_set("fiff"))))
        return parser.fail("usage", "--soak-gap, --soak-min-rate and --fiff need --soak");
    if (parser.is_set("latency")) {
        if (parser.is_set("rows") || parser.is_set("soak")) {
            return parser.fail("usage", "--latency excludes --rows and --soak");
        }
#if defined(MNE_ACQ_BENCH_ENGINE)
        acqbench::LatencySettings latency;
        latency.source = parser.value("latency");
        latency.seconds = settings.pacedSeconds;
        if (const std::string why = acqbench::latencyUnavailable(latency.source); !why.empty()) {
            return parser.fail("usage", std::format("--latency: {}", why));
        }
        // The engine reserves max_blocks == 0 for an unbounded run.
        if (latency.seconds * latency.sfreq < static_cast<double>(latency.block))
            return parser.fail("usage", "--paced-seconds must cover at least one device block for --latency.");
        return latency_mode(latency, parser);
#else
        return parser.fail("usage", "--latency needs a build with mne_engine");
#endif
    }
    if (parser.is_set("soak") || profile) {
        if (parser.is_set("rows")) {
            return parser.fail("usage", "--soak and --rows exclude each other");
        }
        acqbench::SoakSettings soak;
        soak.seconds = settings.pacedSeconds;
        soak.profile = profile;
        soak.sources = splitList(parser.value(profile ? "backend" : "soak"));
        constexpr auto backendUsage = "--backend needs synthetic, fiff, brainflow or lsl, or an amplifier simulator: brainamp, gusbamp, tmsi, eego, unicorn, natus, neuromag, ftbuffer, babymeg";
        if (profile && (soak.sources.empty() || soak.sources == std::vector<std::string>{"all"}))
            return parser.fail("usage", backendUsage);
        if (soak.sources == std::vector<std::string>{"all"}) {
            soak.sources = {"synthetic", "fiff", "lsl"};
        }
        if (soak.sources.empty()) {
            return parser.fail("usage", "--soak needs at least one source: synthetic, fiff, lsl, brainflow or all");
        }
        for (const std::string& source : soak.sources) {
            if (const std::string why = acqbench::soakUnavailable(source, profile); !why.empty()) {
                if (profile && why.starts_with("unknown source"))
                    return parser.fail("usage", backendUsage);
                return parser.fail("usage", std::format("--{}: {}", profile ? "backend" : "soak", why));
            }
        }
        if (parser.is_set("soak-gap")) {
            const std::optional<int> gap = to_int(parser.value("soak-gap"));
            if (!gap || *gap < 1) {
                return parser.fail("usage", std::format("--soak-gap needs a positive integer, got '{}'", parser.value("soak-gap")));
            }
            soak.gap = static_cast<std::uint64_t>(*gap);
        }
        if (parser.is_set("soak-min-rate")) {
            const std::optional<double> minRate = to_double(parser.value("soak-min-rate"));
            if (!minRate || !std::isfinite(*minRate) || *minRate < 0.0 || *minRate > 1.0) {
                return parser.fail("usage", std::format("--soak-min-rate needs a fraction from 0 to 1, got '{}'", parser.value("soak-min-rate")));
            }
            soak.minRate = *minRate;
        }
        if (std::ranges::find(soak.sources, "fiff") != soak.sources.end()) {
            soak.fiffPath = parser.value("fiff");
            std::error_code error;
            if (soak.fiffPath.empty() || !std::filesystem::is_regular_file(path_from_utf8(soak.fiffPath), error)) {
                return parser.fail("usage", std::format("--{} fiff needs --fiff with a raw FIFF file, got '{}'", profile ? "backend" : "soak", soak.fiffPath));
            }
        }
        return soak_mode(soak, parser);
    }

    if (!parser.json_output())
        std::println("mne_acq_bench {} (mne_acq {}), {} hardware threads", MNE_CPP_VERSION, acq_build_hash(),
                     std::thread::hardware_concurrency());
    std::fflush(stdout);
    const std::vector<Metric> metrics = run(settings);
    if (metrics.empty()) {
        return parser.fail("usage", std::format("--rows '{}' selects no row", parser.value("rows")));
    }
    bool lost = false;
    bool cpuUnavailable = false;
    for (const Metric& m : metrics) {
        if (!parser.json_output()) {
            std::print("  {:<38} {:>12.4g} {:<12}", m.name, m.value, m.unit);
            if (m.target > 0.0) {
                const bool met = met_target(m);
                std::print("{}{}{}", m.higherIsBetter ? " target >= " : " target <= ", m.target, met ? "  met" : "  MISSED");
            }
            std::println("");
        }
        if (m.cpu && m.value < 0.0)
            cpuUnavailable = true;
        else
            lost |= m.value < 0.0;
    }
    std::fflush(stdout);
    if (cpuUnavailable && !lost)
        return publish_report(parser, benchmark_report(metrics, settings, lost),
                              "Could not measure process CPU time across the transfers. Increase --repeats or omit --quick.");
    return publish_report(parser, benchmark_report(metrics, settings, lost),
                          lost ? "A stream run lost, corrupted or did not deliver samples" : "");
}
