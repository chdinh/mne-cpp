//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_acq_sample_stream.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Tests for the lock-free stream ring: StreamWriter, SampleStream, StreamReader and the views, in both directions.
 *
 * Samples carry their own index (value(s, c)), so every read checks position and content. A replaced global
 * operator new counts heap allocations to prove the data path allocates nothing after set-up.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/acq/sample_stream.h>
#include <mne/acq/detail/diagnostics.h>
#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <malloc.h>
#include <windows.h>
#else
#include <sys/mman.h>
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <vector>
#include <format>
#include <algorithm>
#include <utility>
#include <cstdint>
#include <cstddef>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

//=============================================================================================================
// COUNTING ALLOCATOR
//=============================================================================================================

namespace
{
std::atomic<bool> g_countAllocations{false};
std::atomic<std::size_t> g_allocations{0};

void* countedAlloc(std::size_t size, std::size_t alignment)
{
    if (g_countAllocations.load(std::memory_order_relaxed)) {
        g_allocations.fetch_add(1, std::memory_order_relaxed);
    }
    size = size == 0 ? 1 : size;
#if defined(_WIN32)
    // Default-aligned blocks must come from malloc: the DLLs free what they did not allocate with free().
    void* p = alignment <= alignof(std::max_align_t) ? std::malloc(size) : _aligned_malloc(size, alignment);
#else
    void* p = nullptr;
    if (alignment <= alignof(std::max_align_t)) {
        p = std::malloc(size);
    } else {
        p = std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
    }
#endif
    return p;
}

void* countedAllocOrThrow(std::size_t size, std::size_t alignment)
{
    void* p = countedAlloc(size, alignment);
    if (p == nullptr) {
        throw std::bad_alloc();
    }
    return p;
}

void countedFree(void* p) noexcept
{
    std::free(p);
}

void countedAlignedFree(void* p) noexcept
{
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t size)
{
    return countedAllocOrThrow(size, alignof(std::max_align_t));
}
void* operator new[](std::size_t size)
{
    return countedAllocOrThrow(size, alignof(std::max_align_t));
}
void* operator new(std::size_t size, std::align_val_t al)
{
    return countedAllocOrThrow(size, static_cast<std::size_t>(al));
}
void* operator new[](std::size_t size, std::align_val_t al)
{
    return countedAllocOrThrow(size, static_cast<std::size_t>(al));
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept
{
    return countedAlloc(size, alignof(std::max_align_t));
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept
{
    return countedAlloc(size, alignof(std::max_align_t));
}
void* operator new(std::size_t size, std::align_val_t al, const std::nothrow_t&) noexcept
{
    return countedAlloc(size, static_cast<std::size_t>(al));
}
void* operator new[](std::size_t size, std::align_val_t al, const std::nothrow_t&) noexcept
{
    return countedAlloc(size, static_cast<std::size_t>(al));
}
void operator delete(void* p) noexcept
{
    countedFree(p);
}
void operator delete[](void* p) noexcept
{
    countedFree(p);
}
void operator delete(void* p, std::size_t) noexcept
{
    countedFree(p);
}
void operator delete[](void* p, std::size_t) noexcept
{
    countedFree(p);
}
void operator delete(void* p, std::align_val_t) noexcept
{
    countedAlignedFree(p);
}
void operator delete[](void* p, std::align_val_t) noexcept
{
    countedAlignedFree(p);
}
void operator delete(void* p, std::size_t, std::align_val_t) noexcept
{
    countedAlignedFree(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept
{
    countedAlignedFree(p);
}
void operator delete(void* p, const std::nothrow_t&) noexcept
{
    countedFree(p);
}
void operator delete[](void* p, const std::nothrow_t&) noexcept
{
    countedFree(p);
}
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept
{
    countedAlignedFree(p);
}
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept
{
    countedAlignedFree(p);
}

//=============================================================================================================
// HELPERS
//=============================================================================================================

namespace
{
std::int32_t value(std::uint64_t sample, std::size_t channel)
{
    return static_cast<std::int32_t>((sample * 16 + channel) & 0x7FFFFFFFULL);
}

StreamInfo makeInfo(std::size_t channels, SampleLayout layout = SampleLayout::Interleaved,
                    StreamDirection direction = StreamDirection::Input)
{
    StreamInfo info;
    info.name = "test";
    info.direction = direction;
    info.format = SampleFormat::Int32;
    info.layout = layout;
    info.sfreq = 1000.0;
    for (std::size_t c = 0; c < channels; ++c) {
        StreamChannelInfo ch;
        ch.name = "ch" + std::to_string(c);
        ch.kind = StreamChannelKind::Eeg;
        ch.unit = StreamUnit::Volt;
        info.channels.push_back(ch);
    }
    return info;
}

SampleStreamOptions options(std::size_t capacity, std::size_t maxReaders = 8)
{
    SampleStreamOptions o;
    o.capacitySamples = capacity;
    o.maxReaders = maxReaders;
    o.lockMemory = false;
    return o;
}

// Relaxed atomic element access: readers may check a view the producer is overwriting (release() then reports
// Overrun), and that check must not itself be a data race.
std::atomic_ref<std::int32_t> element(const std::byte* p)
{
    return std::atomic_ref<std::int32_t>(*reinterpret_cast<std::int32_t*>(const_cast<std::byte*>(p)));
}

void fill(const SampleBlockWriter& view)
{
    std::uint64_t sample = view.firstSample();
    for (std::size_t p = 0; p < view.partCount(); ++p) {
        const SampleBlockWritePart& part = view.part(p);
        for (std::size_t s = 0; s < part.samples; ++s, ++sample) {
            for (std::size_t c = 0; c < view.channelCount(); ++c) {
                element(part.at(c, s)).store(value(sample, c), std::memory_order_relaxed);
            }
        }
    }
}

bool matches(const SampleBlock& view)
{
    std::uint64_t sample = view.firstSample();
    for (std::size_t p = 0; p < view.partCount(); ++p) {
        const SampleBlockReadPart& part = view.part(p);
        for (std::size_t s = 0; s < part.samples; ++s, ++sample) {
            for (std::size_t c = 0; c < view.channelCount(); ++c) {
                const std::int32_t v = element(part.at(c, s)).load(std::memory_order_relaxed);
                if (v != value(sample, c)) {
                    return false;
                }
            }
        }
    }
    return true;
}

/** An address range any CPU access to faults, standing in for GPU memory the library must never touch. */
class NoAccessRegion
{
public:
    explicit NoAccessRegion(std::size_t bytes)
    : m_bytes(bytes)
    {
#if defined(_WIN32)
        m_data = static_cast<std::byte*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS));
#else
        void* p = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        m_data = p == MAP_FAILED ? nullptr : static_cast<std::byte*>(p);
#endif
    }

    ~NoAccessRegion()
    {
#if defined(_WIN32)
        VirtualFree(m_data, 0, MEM_RELEASE);
#else
        munmap(m_data, m_bytes);
#endif
    }

    NoAccessRegion(const NoAccessRegion&) = delete;
    NoAccessRegion& operator=(const NoAccessRegion&) = delete;

    [[nodiscard]] std::byte* data() const noexcept
    {
        return m_data;
    }

private:
    std::byte* m_data = nullptr;
    std::size_t m_bytes = 0;
};

/** Page-aligned host memory for adopted buffers, released by the ring. */
ExternalRingBuffer hostBuffer(std::size_t bytes, std::size_t alignment = 4096)
{
    ExternalRingBuffer buffer;
    buffer.data = static_cast<std::byte*>(::operator new(bytes, std::align_val_t(alignment)));
    buffer.bytes = bytes;
    buffer.release = [data = buffer.data, alignment] {
        ::operator delete(data, std::align_val_t(alignment));
    };
    return buffer;
}

/**
 * A PCIe card's DMA engine: writes every granted sample into the adopted ring on its own thread and reports
 * its progress, like a card's "bytes available" register. The host never touches the samples.
 */
class DmaEngineSimulator
{
public:
    DmaEngineSimulator(std::byte* ring, std::size_t capacity, std::size_t channels, std::size_t block)
    : m_ring(ring)
    , m_capacity(capacity)
    , m_channels(channels)
    , m_block(block)
    {
        m_thread = std::thread([this] { run(); });
    }

    ~DmaEngineSimulator()
    {
        m_stop.store(true, std::memory_order_release);
        m_thread.join();
    }

    DmaEngineSimulator(const DmaEngineSimulator&) = delete;
    DmaEngineSimulator& operator=(const DmaEngineSimulator&) = delete;

    /** Host side: the card may write up to @p end. */
    void setGrantedEnd(std::uint64_t end) noexcept
    {
        m_granted.store(end, std::memory_order_release);
    }

    /** @return Samples the card has written so far. */
    [[nodiscard]] std::uint64_t written() const noexcept
    {
        return m_written.load(std::memory_order_acquire);
    }

private:
    void run()
    {
        std::uint64_t s = 0;
        while (!m_stop.load(std::memory_order_acquire)) {
            const std::uint64_t granted = m_granted.load(std::memory_order_acquire);
            if (s == granted) {
                std::this_thread::yield();
                continue;
            }
            const std::uint64_t end = std::min<std::uint64_t>(granted, s + m_block);
            for (; s < end; ++s) {
                std::byte* frame = m_ring + (s % m_capacity) * m_channels * sizeof(std::int32_t);
                for (std::size_t c = 0; c < m_channels; ++c) {
                    const std::int32_t v = value(s, c);
                    std::memcpy(frame + c * sizeof(v), &v, sizeof(v));
                }
            }
            m_written.store(s, std::memory_order_release);
        }
    }

    std::byte* m_ring;
    std::size_t m_capacity;
    std::size_t m_channels;
    std::size_t m_block;
    std::atomic<std::uint64_t> m_granted{0};
    std::atomic<std::uint64_t> m_written{0};
    std::atomic<bool> m_stop{false};
    std::thread m_thread;
};

/** Deterministic generator for randomised schedules (block sizes, pacing). */
struct Lcg
{
    std::uint64_t state;

    std::uint64_t next() noexcept
    {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state >> 33U;
    }

    std::size_t below(std::size_t n) noexcept
    {
        return static_cast<std::size_t>(next() % n);
    }
};

constexpr std::uint64_t kEventEvery = 37;

std::int32_t eventCode(std::uint64_t sample)
{
    return static_cast<std::int32_t>((sample / kEventEvery) % 1000 + 1);
}

/** Whether every event of @p view is a pushed one of its sample range, in order and without duplicates. */
bool eventsValid(const SampleBlock& view)
{
    const std::uint64_t end = view.firstSample() + view.sampleCount();
    std::uint64_t previous = 0;
    for (std::size_t i = 0; i < view.events().size(); ++i) {
        // The producer may be overwriting the event while the view is held; it stores records as 8-byte atomics.
        std::array<std::uint64_t, 2> words{};
        auto* raw = reinterpret_cast<std::uint64_t*>(const_cast<StreamEvent*>(&view.events()[i]));
        for (std::size_t k = 0; k < words.size(); ++k) {
            words[k] = std::atomic_ref<std::uint64_t>(raw[k]).load(std::memory_order_relaxed);
        }
        const auto event = std::bit_cast<StreamEvent>(words);
        if (event.sample < view.firstSample() || event.sample >= end || event.sample % kEventEvery != 0 ||
            event.code != eventCode(event.sample) || (i > 0 && event.sample <= previous)) {
            return false;
        }
        previous = event.sample;
    }
    return true;
}

bool produce(StreamWriter& writer, std::size_t samples)
{
    auto view = writer.beginWrite(samples);
    if (!view || view->sampleCount() != samples) {
        return false;
    }
    fill(*view);
    writer.commit(samples);
    return true;
}
} // namespace

//=============================================================================================================

class TestSampleStream
{
public:
    void testCreateValidation();
    void testCheckedRingSizes();
    void testLosslessRoundTrip_data();
    void testLosslessRoundTrip();
    void testWrapAroundTwoParts_data();
    void testWrapAroundTwoParts();
    void testExactLossUnderStall();
    void testOverrunWhileHeld();
    void testInputBackpressure();
    void testLatestSkips();
    void testStartPositions();
    void testTimeoutAndEndOfStream();
    void testFinishWakesBlockedReader();
    void testLowLatencySpinWake();
    void testReaderSlotsAndMisuse();
    void testManyConcurrentReaders();
    void testSlowReaderLossAccounting();
    void testNoSilentLossOrCorruption_data();
    void testNoSilentLossOrCorruption();
    void testNoAllocationsOrLocksPerBlock();
    void testAdoptExternalBuffer();
    void testEvents();
    void testSegmentedComplexStream();
    void testClockAndTimebasePublished();
    void testInfoVersioning();
    void testOutputWriterWaitsForDevice();
    void testOutputUnderrun();
    void testOutputScheduledWrite();
    void testScheduledWriteAfterLongIdle();
    void testCommitOverPlayedFillIsDropped();
    void testOutputMonitorAndEvents();
    void testWriterHandles();
    void testInvalidHandles();
    void testExternalPlanarBuffer();
    void testDefaultCapacityLimitAndMemoryLock();
    void testHoldLastUnderrunFill();
    void testPersonOutputsUnderrunToZeroByDefault();
    void testOutputDeviceGoneAndLimits();
    void testRecordOrdering();
    void testInfoVersionLimit();
    void testViewHelpers();
    void testDeviceMemoryNeverTouched();
    void testGrantDeviceOwnedWrites();
    void testDmaEngineSimulation();
    void testRingPlacement();
    void testMirroredRingSinglePart();
};

//=============================================================================================================

void TestSampleStream::testCreateValidation()
{
    auto rounded = StreamWriter::create(makeInfo(4), options(100));
    MNE_VERIFY(rounded);
    MNE_COMPARE(rounded->stream().stats().capacitySamples, std::size_t(128));
    MNE_COMPARE(rounded->stream().direction(), StreamDirection::Input);
    MNE_COMPARE(makeInfo(4).frameBytes(), std::size_t(16));
    MNE_COMPARE(makeInfo(4).channelCount(), std::size_t(4));
    MNE_VERIFY(rounded->stream().isValid());
    MNE_VERIFY(!SampleStream().isValid());

    auto automatic = StreamWriter::create(makeInfo(4), options(0));
    MNE_VERIFY(automatic);
    const std::size_t cap = automatic->stream().stats().capacitySamples;
    MNE_VERIFY(cap >= 2000);
    MNE_COMPARE(cap & (cap - 1), std::size_t(0));

    MNE_VERIFY(StreamWriter::create(makeInfo(4), options(64, 0)).error() == StreamErrorCode::InvalidParameter);
    StreamInfo negative = makeInfo(4);
    negative.sfreq = -1.0;
    MNE_VERIFY(StreamWriter::create(negative, options(64)).error() == StreamErrorCode::InvalidParameter);
    StreamInfo badFormat = makeInfo(4);
    badFormat.format = static_cast<SampleFormat>(99);
    MNE_VERIFY(StreamWriter::create(badFormat, options(64)).error() == StreamErrorCode::UnsupportedFormat);
    // 2^56 samples of 16 bytes (2^60 bytes) exceed every address space, so the ring cannot be mapped.
    const StreamError huge = StreamWriter::create(makeInfo(4), options(std::size_t(1) << 56U)).error();
    MNE_VERIFY(huge == StreamErrorCode::OutOfMemory);
    MNE_VERIFY(huge.text().starts_with(stream_error_info(StreamErrorCode::OutOfMemory).message));

    auto eventsOnly = StreamWriter::create(makeInfo(0), options(64));
    MNE_VERIFY(eventsOnly);
}

//=============================================================================================================

void TestSampleStream::testCheckedRingSizes()
{
    constexpr auto maxSize = std::numeric_limits<std::size_t>::max();
    constexpr auto highBit = maxSize / 2 + 1;
    const auto planar = makeInfo(4, SampleLayout::Planar);
    const auto interleaved = makeInfo(4);
    for (const auto& info : {interleaved, planar}) {
        // Neither the power-of-two rounding nor the frame product may wrap to zero.
        for (const auto capacity : {maxSize, highBit / 8, highBit / 16 + 1}) {
            MNE_VERIFY(StreamWriter::create(info, options(capacity)).error() == StreamErrorCode::InvalidParameter);
        }
        auto minimum = StreamWriter::create(info, options(1));
        MNE_VERIFY(minimum);
        MNE_COMPARE(minimum->stream().stats().capacitySamples, std::size_t(2));
    }

    auto hugeRate = interleaved;
    hugeRate.sfreq = std::numeric_limits<double>::max();
    MNE_VERIFY(StreamWriter::create(hugeRate, options(0)).error() == StreamErrorCode::InvalidParameter);
    auto invalid = options(64);
    invalid.alignment = highBit;
    MNE_VERIFY(StreamWriter::create(interleaved, invalid).error() == StreamErrorCode::InvalidParameter);
    invalid = options(64);
    invalid.rowAlignment = highBit / 2;
    MNE_VERIFY(StreamWriter::create(planar, invalid).error() == StreamErrorCode::InvalidParameter);

    // Check both the base alignment and the padded row stride when it exceeds the base request.
    auto aligned = options(65);
    aligned.alignment = 64;
    aligned.rowAlignment = 8192;
    auto writer = StreamWriter::create(planar, aligned);
    MNE_VERIFY(writer);
    MNE_COMPARE(writer->stream().stats().capacitySamples, std::size_t(128));
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(reader && produce(*writer, 128));
    auto block = reader->acquire(128, 0ns);
    MNE_VERIFY(block && matches(*block));
    MNE_COMPARE(reinterpret_cast<std::uintptr_t>(block->part(0).data) % 8192, std::uintptr_t(0));
    MNE_COMPARE(block->part(0).channelStride, std::ptrdiff_t(8192));
    MNE_VERIFY(reader->release(*block).ok());

    // A caller retains its buffer on every failed create, including metadata sizing errors.
    alignas(4096) static std::byte buffer[4 * 256];
    int releases = 0;
    auto ext = options(64);
    ext.external.data = buffer;
    ext.external.bytes = sizeof(buffer);
    ext.external.release = [&] {
        ++releases;
    };
    for (const auto stride : {std::ptrdiff_t(-1), std::ptrdiff_t(255), std::ptrdiff_t(257), std::ptrdiff_t(highBit / 2)}) {
        ext.external.channelStride = stride;
        MNE_VERIFY(StreamWriter::create(planar, ext).error() == StreamErrorCode::InvalidBuffer);
    }
    ext.external.channelStride = 256;
    ext.capacitySamples = highBit / 2;
    MNE_VERIFY(StreamWriter::create(planar, ext).error() == StreamErrorCode::InvalidBuffer);
    ext.capacitySamples = 64;
    ext.eventCapacity = maxSize;
    MNE_VERIFY(StreamWriter::create(planar, ext).error() == StreamErrorCode::InvalidParameter);
    ext.eventCapacity = 1;
    auto triggered = planar;
    triggered.segmentation.mode = StreamSegmentation::Mode::Triggered;
    triggered.segmentation.headerBytes = 4096;
    ext.segmentCapacity = highBit / 1024;
    MNE_VERIFY(StreamWriter::create(triggered, ext).error() == StreamErrorCode::InvalidParameter);
    MNE_COMPARE(releases, 0);
    {
        ext.segmentCapacity = 1;
        auto exact = StreamWriter::create(triggered, ext);
        MNE_VERIFY(exact && produce(*exact, 64));
        std::int32_t last = 0;
        std::memcpy(&last, buffer + sizeof(buffer) - sizeof(last), sizeof(last));
        MNE_COMPARE(last, value(63, 3));
    }
    MNE_COMPARE(releases, 1);
}

//=============================================================================================================

void TestSampleStream::testLosslessRoundTrip_data()
{
    mne::test::add_column<int>("layout");
    mne::test::new_row("interleaved") << static_cast<int>(SampleLayout::Interleaved);
    mne::test::new_row("planar") << static_cast<int>(SampleLayout::Planar);
}

void TestSampleStream::testLosslessRoundTrip()
{
    MNE_FETCH(int, layout);
    auto writer = StreamWriter::create(makeInfo(5, static_cast<SampleLayout>(layout)), options(256));
    MNE_VERIFY(writer);
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(reader);

    std::uint64_t next = 0;
    for (int block = 0; block < 20; ++block) {
        MNE_VERIFY(produce(*writer, 37));
        auto view = reader->acquire(37, 0ns, 37);
        MNE_VERIFY(view);
        MNE_COMPARE(view->firstSample(), next);
        MNE_COMPARE(view->sampleCount(), std::size_t(37));
        MNE_COMPARE(view->lost(), std::uint64_t(0));
        MNE_VERIFY(matches(*view));
        MNE_VERIFY(reader->release(*view).ok());
        next += 37;
    }
    const StreamReaderStats stats = reader->stats();
    MNE_COMPARE(stats.delivered, next);
    MNE_COMPARE(stats.position, next);
    MNE_COMPARE(stats.views, std::uint64_t(20));
    MNE_COMPARE(writer->stream().stats().committed, next);
    MNE_COMPARE(writer->stream().stats().commits, std::uint64_t(20));

    if (static_cast<SampleLayout>(layout) == SampleLayout::Planar) {
        MNE_VERIFY(produce(*writer, 1));
        auto view = reader->acquire(1, 0ns);
        MNE_VERIFY(view);
        MNE_COMPARE(view->part(0).channelStride % 64, std::ptrdiff_t(0));
        MNE_COMPARE(view->part(0).sampleStride, std::ptrdiff_t(4));
        MNE_VERIFY(reader->release(*view).ok());
    }
}

//=============================================================================================================

void TestSampleStream::testWrapAroundTwoParts_data()
{
    testLosslessRoundTrip_data();
}

void TestSampleStream::testWrapAroundTwoParts()
{
    MNE_FETCH(int, layout);
    SampleStreamOptions o = options(16);
    o.mirror = false;
    auto writer = StreamWriter::create(makeInfo(3, static_cast<SampleLayout>(layout)), o);
    MNE_VERIFY(writer);
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(produce(*writer, 12));
    auto first = reader->acquire(12, 0ns);
    MNE_VERIFY(first);
    MNE_VERIFY(reader->release(*first).ok());

    auto wrapped = writer->beginWrite(8);
    MNE_VERIFY(wrapped);
    MNE_COMPARE(wrapped->partCount(), std::size_t(2));
    fill(*wrapped);
    writer->commit(8);

    auto view = reader->acquire(8, 0ns);
    MNE_VERIFY(view);
    MNE_COMPARE(view->firstSample(), std::uint64_t(12));
    MNE_COMPARE(view->partCount(), std::size_t(2));
    MNE_COMPARE(view->part(0).samples, std::size_t(4));
    MNE_COMPARE(view->part(1).samples, std::size_t(4));
    MNE_VERIFY(matches(*view));
    MNE_VERIFY(reader->release(*view).ok());
}

//=============================================================================================================

void TestSampleStream::testExactLossUnderStall()
{
    auto writer = StreamWriter::create(makeInfo(4), options(64));
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    for (int i = 0; i < 20; ++i) {
        MNE_VERIFY(produce(*writer, 10));
    }
    MNE_COMPARE(reader->available(), std::size_t(64));
    auto view = reader->acquire(0, 0ns);
    MNE_VERIFY(view);
    MNE_COMPARE(view->lost(), std::uint64_t(136));
    MNE_COMPARE(view->firstSample(), std::uint64_t(136));
    MNE_COMPARE(view->sampleCount(), std::size_t(64));
    MNE_VERIFY(matches(*view));
    MNE_VERIFY(reader->release(*view).ok());
    MNE_COMPARE(reader->stats().lost, std::uint64_t(136));
    MNE_COMPARE(reader->stats().delivered + reader->stats().lost, std::uint64_t(200));
}

//=============================================================================================================

void TestSampleStream::testOverrunWhileHeld()
{
    auto writer = StreamWriter::create(makeInfo(4), options(64));
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(produce(*writer, 64));
    auto view = reader->acquire(64, 0ns);
    MNE_VERIFY(view);
    MNE_VERIFY(produce(*writer, 10));
    MNE_VERIFY(reader->release(*view) == StreamErrorCode::Overrun);
    MNE_COMPARE(reader->stats().overruns, std::uint64_t(1));
    MNE_COMPARE(reader->stats().lost, std::uint64_t(64));
    MNE_COMPARE(reader->stats().delivered, std::uint64_t(0));

    auto next = reader->acquire(0, 0ns);
    MNE_VERIFY(next);
    MNE_COMPARE(next->firstSample(), std::uint64_t(64));
    MNE_COMPARE(next->lost(), std::uint64_t(0));
    MNE_VERIFY(reader->release(*next).ok());

    // The same through leases: explicit release reports the overrun, scope exit releases, moves transfer.
    auto lease = reader->lease(0, 0ns);
    MNE_VERIFY(lease && lease->isHeld() && (*lease)->sampleCount() == 0);
    MNE_VERIFY(lease->release().ok());
    MNE_VERIFY(!lease->isHeld() && lease->release() == StreamErrorCode::InvalidState);
    MNE_VERIFY(produce(*writer, 64));
    auto overrun = reader->lease(64, 0ns);
    MNE_VERIFY(overrun && (*overrun)->firstSample() == 74);
    MNE_VERIFY(reader->lease(0, 0ns).error() == StreamErrorCode::InvalidState); // one view at a time
    MNE_VERIFY(produce(*writer, 1));
    MNE_VERIFY(overrun->release() == StreamErrorCode::Overrun);
    MNE_COMPARE(reader->stats().overruns, std::uint64_t(2));
    MNE_COMPARE(reader->stats().lost, std::uint64_t(128));
    {
        auto scoped = reader->lease(1, 0ns);
        MNE_VERIFY(scoped && (*scoped)->sampleCount() == 1);
        SampleBlockLease moved(std::move(*scoped));
        MNE_VERIFY(!scoped->isHeld() && moved.isHeld());
        StreamReader movedReader = std::move(*reader);
        *reader = std::move(movedReader); // moving the reader keeps the lease valid
    }
    MNE_COMPARE(reader->stats().delivered, std::uint64_t(11));
    {
        MNE_VERIFY(produce(*writer, 64));
        auto overrunOnExit = reader->lease(1, 0ns, 1);
        MNE_VERIFY(overrunOnExit && (*overrunOnExit)->firstSample() == 139);
        SampleBlockLease target;
        target = std::move(*overrunOnExit);
        MNE_VERIFY(produce(*writer, 1));
    }
    MNE_COMPARE(reader->stats().delivered, std::uint64_t(11));
    MNE_COMPARE(reader->stats().overruns, std::uint64_t(3));
    MNE_COMPARE(reader->stats().lost, std::uint64_t(129));
    auto after = reader->acquire(0, 0ns);
    MNE_VERIFY(after && after->firstSample() == 140);
    MNE_VERIFY(reader->release(*after).ok());
}

//=============================================================================================================

void TestSampleStream::testInputBackpressure()
{
    auto writer = StreamWriter::create(makeInfo(3), options(64));
    StreamReaderOptions gating;
    gating.gating = true;
    auto gate = writer->stream().reader(StreamReader::ReadMode::Lossless, gating);
    MNE_VERIFY(gate);
    MNE_VERIFY(writer->stream().reader(StreamReader::ReadMode::Lossless, gating).error() == StreamErrorCode::InvalidState);
    MNE_VERIFY(gate->consumeIdle(1).code() == StreamErrorCode::WrongDirection);
    auto monitor = writer->stream().reader(StreamReader::ReadMode::Lossless);

    // The producer may fill the ring once, then waits for the gating reader instead of overwriting.
    MNE_VERIFY(produce(*writer, 60));
    MNE_COMPARE(writer->space(), std::size_t(4));
    MNE_VERIFY(writer->beginWrite(5, 0ns).error() == StreamErrorCode::Timeout);
    MNE_VERIFY(writer->waitForSpace(5, 1ms).code() == StreamErrorCode::Timeout);
    MNE_VERIFY(writer->grant(5).code() == StreamErrorCode::Timeout);
    MNE_VERIFY(writer->waitForSpace(4, 0ns).ok());
    MNE_VERIFY(produce(*writer, 4));
    auto view = gate->acquire(10, 0ns, 10);
    MNE_VERIFY(view && view->firstSample() == 0);
    MNE_VERIFY(writer->beginWrite(1, 0ns).error() == StreamErrorCode::Timeout); // held, not yet consumed
    MNE_VERIFY(gate->release(*view).ok());
    MNE_COMPARE(writer->space(), std::size_t(10));
    MNE_VERIFY(produce(*writer, 10));
    MNE_COMPARE(monitor->available(), std::size_t(64)); // a non-gating reader does not hold the producer back

    // Every sample arrives, in order and intact, however the producer and the consumer block.
    constexpr std::uint64_t kTotal = 200000;
    std::thread producer([&writer] {
        Lcg rng{7};
        while (writer->writePosition() < kTotal) {
            const auto n = std::min<std::size_t>(1 + rng.below(40), static_cast<std::size_t>(kTotal - writer->writePosition()));
            auto block = writer->beginWrite(n, 10s);
            if (!block) {
                return;
            }
            fill(*block);
            writer->commit(n);
        }
        writer->finish();
    });
    std::uint64_t next = 10;
    std::uint64_t corrupt = 0;
    Lcg rng{11};
    while (true) {
        auto lease = gate->lease(1, 10s, 1 + rng.below(50));
        if (!lease) {
            MNE_VERIFY(lease.error() == StreamErrorCode::EndOfStream);
            break;
        }
        corrupt += (*lease)->firstSample() != next || (*lease)->lost() != 0 ? 1U : 0U;
        corrupt += matches(**lease) ? 0U : 1U;
        next = (*lease)->firstSample() + (*lease)->sampleCount();
        MNE_VERIFY(lease->release().ok());
    }
    producer.join();
    MNE_COMPARE(corrupt, std::uint64_t(0));
    MNE_COMPARE(next, kTotal);
    MNE_COMPARE(gate->stats().lost, std::uint64_t(0));
    MNE_COMPARE(gate->stats().delivered, kTotal);
    auto late = monitor->acquire(1, 0ns); // the monitor never read, so it lost all but the last ring
    MNE_VERIFY(late && late->lost() == kTotal - 64);
    MNE_VERIFY(monitor->release(*late).ok());

    // A DMA grant respects the gating reader as well.
    auto dma = StreamWriter::create(makeInfo(1), options(64));
    auto dmaGate = dma->stream().reader(StreamReader::ReadMode::Lossless, gating);
    MNE_VERIFY(dma->grant(64).ok());
    dma->commit(64);
    MNE_VERIFY(dma->grant(1).code() == StreamErrorCode::Timeout);
    auto first = dmaGate->acquire(1, 0ns, 1);
    MNE_VERIFY(first && dmaGate->release(*first).ok());
    MNE_VERIFY(dma->grant(1).ok());
    MNE_VERIFY(dma->grant(1).code() == StreamErrorCode::Timeout);

    // Without its gating reader the producer no longer waits.
    auto free = StreamWriter::create(makeInfo(1), options(64));
    {
        auto onlyGate = free->stream().reader(StreamReader::ReadMode::Lossless, gating);
        MNE_VERIFY(produce(*free, 64));
        std::thread release([&onlyGate] {
            std::this_thread::sleep_for(20ms);
            onlyGate = StreamReader();
        });
        MNE_VERIFY(free->beginWrite(8, 10s));
        release.join();
    }
    free->commit(8);
    MNE_VERIFY(produce(*free, 64));
}

//=============================================================================================================

void TestSampleStream::testLatestSkips()
{
    auto writer = StreamWriter::create(makeInfo(2), options(64));
    auto latest = writer->stream().reader(StreamReader::ReadMode::Latest);
    MNE_VERIFY(produce(*writer, 50));
    auto view = latest->acquire(10, 0ns);
    MNE_VERIFY(view);
    MNE_COMPARE(view->firstSample(), std::uint64_t(40));
    MNE_COMPARE(view->sampleCount(), std::size_t(10));
    MNE_COMPARE(view->skipped(), std::uint64_t(40));
    MNE_COMPARE(view->lost(), std::uint64_t(0));
    MNE_VERIFY(matches(*view));
    MNE_VERIFY(latest->release(*view).ok());

    for (int i = 0; i < 10; ++i) {
        MNE_VERIFY(produce(*writer, 30));
    }
    auto again = latest->acquire(5, 0ns, 20);
    MNE_VERIFY(again);
    MNE_COMPARE(again->firstSample(), std::uint64_t(330));
    MNE_COMPARE(again->sampleCount(), std::size_t(20));
    MNE_COMPARE(again->lost(), std::uint64_t(0));
    MNE_VERIFY(latest->release(*again).ok());
    MNE_COMPARE(latest->stats().skipped, std::uint64_t(40 + 280));
    MNE_COMPARE(latest->stats().lost, std::uint64_t(0));
}

//=============================================================================================================

void TestSampleStream::testStartPositions()
{
    auto writer = StreamWriter::create(makeInfo(2), options(64));
    MNE_VERIFY(produce(*writer, 60));
    MNE_VERIFY(produce(*writer, 40));
    StreamReaderOptions oldest;
    oldest.startAtOldest = true;
    auto fromOldest = writer->stream().reader(StreamReader::ReadMode::Lossless, oldest);
    auto fromNewest = writer->stream().reader(StreamReader::ReadMode::Lossless);

    auto view = fromOldest->acquire(0, 0ns);
    MNE_VERIFY(view);
    MNE_COMPARE(view->firstSample(), std::uint64_t(36));
    MNE_COMPARE(view->lost(), std::uint64_t(0));
    MNE_VERIFY(fromOldest->release(*view).ok());

    MNE_VERIFY(fromNewest->acquire(1, 0ns).error() == StreamErrorCode::Timeout);
    MNE_VERIFY(produce(*writer, 1));
    auto fresh = fromNewest->acquire(1, 0ns);
    MNE_VERIFY(fresh);
    MNE_COMPARE(fresh->firstSample(), std::uint64_t(100));
    MNE_VERIFY(fromNewest->release(*fresh).ok());
}

//=============================================================================================================

void TestSampleStream::testTimeoutAndEndOfStream()
{
    auto writer = StreamWriter::create(makeInfo(2), options(64));
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    const auto start = std::chrono::steady_clock::now();
    MNE_VERIFY(reader->acquire(1, 5ms).error() == StreamErrorCode::Timeout);
    MNE_VERIFY(std::chrono::steady_clock::now() - start >= 5ms);
    MNE_VERIFY(reader->acquire(65, 0ns).error() == StreamErrorCode::InvalidParameter);

    MNE_VERIFY(produce(*writer, 3));
    writer->finish();
    writer->finish();
    auto rest = reader->acquire(10, 1s);
    MNE_VERIFY(rest);
    MNE_COMPARE(rest->sampleCount(), std::size_t(3));
    MNE_VERIFY(reader->release(*rest).ok());
    MNE_VERIFY(reader->acquire(1, 1s).error() == StreamErrorCode::EndOfStream);
}

//=============================================================================================================

void TestSampleStream::testFinishWakesBlockedReader()
{
    auto writer = StreamWriter::create(makeInfo(2), options(64));
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    StreamErrorCode result = StreamErrorCode::None;
    std::thread consumer([&] { result = reader->acquire(1, 10s).error().code(); });
    std::this_thread::sleep_for(20ms);
    const auto start = std::chrono::steady_clock::now();
    writer->finish();
    consumer.join();
    MNE_COMPARE(result, StreamErrorCode::EndOfStream);
    MNE_VERIFY(std::chrono::steady_clock::now() - start < 2s);
}

//=============================================================================================================

void TestSampleStream::testLowLatencySpinWake()
{
    auto writer = StreamWriter::create(makeInfo(2), options(64));
    auto reader = writer->stream().reader(StreamReader::ReadMode::LowLatency);
    MNE_COMPARE(reader->mode(), StreamReader::ReadMode::LowLatency);
    std::atomic<bool> ready{false};
    std::uint64_t first = 99;
    std::thread consumer([&] {
        ready = true;
        auto view = reader->acquire(1, 10s);
        if (view) {
            first = view->firstSample();
            reader->release(*view);
        }
    });
    while (!ready) {
        std::this_thread::yield();
    }
    std::this_thread::sleep_for(5ms);
    MNE_VERIFY(produce(*writer, 1));
    consumer.join();
    MNE_COMPARE(first, std::uint64_t(0));
}

//=============================================================================================================

void TestSampleStream::testReaderSlotsAndMisuse()
{
    auto writer = StreamWriter::create(makeInfo(2), options(64, 2));
    auto a = writer->stream().reader(StreamReader::ReadMode::Lossless);
    std::optional<StreamReader> b;
    {
        auto tmp = writer->stream().reader(StreamReader::ReadMode::Latest);
        MNE_VERIFY(tmp);
        b.emplace(std::move(*tmp));
    }
    MNE_VERIFY(writer->stream().reader(StreamReader::ReadMode::Lossless).error() == StreamErrorCode::TooManyReaders);
    MNE_COMPARE(writer->stream().stats().activeReaders, std::size_t(2));
    b.reset();
    MNE_COMPARE(writer->stream().stats().activeReaders, std::size_t(1));
    auto c = writer->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(c);
    MNE_COMPARE(c->channelCount(), std::size_t(2));
    MNE_VERIFY(c->stream().isValid());

    MNE_VERIFY(c->consumeIdle(1).code() == StreamErrorCode::WrongDirection);

    MNE_VERIFY(produce(*writer, 4));
    auto held = a->acquire(1, 0ns);
    MNE_VERIFY(held);
    MNE_VERIFY(a->acquire(1, 0ns).error() == StreamErrorCode::InvalidState);
    auto other = c->acquire(1, 0ns);
    MNE_VERIFY(other);
    MNE_VERIFY(a->release(*other).code() == StreamErrorCode::InvalidState);
    MNE_VERIFY(a->release(*held).ok());
    MNE_VERIFY(c->release(*other).ok());
    SampleBlock empty;
    MNE_VERIFY(a->release(empty).code() == StreamErrorCode::InvalidState);

    StreamReader moved = std::move(*a);
    MNE_VERIFY(moved.isValid());
    MNE_VERIFY(!a->isValid());
    MNE_VERIFY(a->acquire(0, 0ns).error() == StreamErrorCode::InvalidState);
}

//=============================================================================================================

void TestSampleStream::testManyConcurrentReaders()
{
    constexpr std::size_t kTotal = 1U << 18;
    constexpr std::size_t kBlock = 64;
    constexpr int kReaders = 8;
    auto writer = StreamWriter::create(makeInfo(4), options(kTotal, kReaders));
    MNE_VERIFY(writer);

    std::vector<StreamReader> readers;
    for (int i = 0; i < kReaders; ++i) {
        StreamReaderOptions o;
        o.wait = i % 3 == 0 ? WaitMode::Block : (i % 3 == 1 ? WaitMode::Spin : WaitMode::SpinThenBlock);
        auto r = writer->stream().reader(i == kReaders - 1 ? StreamReader::ReadMode::LowLatency
                                                           : StreamReader::ReadMode::Lossless,
                                         o);
        MNE_VERIFY(r);
        readers.push_back(std::move(*r));
    }

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(readers.size());
    for (auto& reader : readers) {
        threads.emplace_back([&reader, &failures] {
            std::uint64_t next = 0;
            while (true) {
                auto view = reader.acquire(1, 10s);
                if (!view) {
                    if (view.error() != StreamErrorCode::EndOfStream) {
                        ++failures;
                    }
                    break;
                }
                if (view->firstSample() != next || view->lost() != 0 || !matches(*view)) {
                    ++failures;
                }
                next = view->firstSample() + view->sampleCount();
                if (!reader.release(*view).ok()) {
                    ++failures;
                }
            }
            if (next != kTotal) {
                ++failures;
            }
        });
    }
    std::thread producer([&] {
        for (std::size_t written = 0; written < kTotal; written += kBlock) {
            if (!produce(*writer, kBlock)) {
                ++failures;
            }
        }
        writer->finish();
    });
    producer.join();
    for (auto& t : threads) {
        t.join();
    }
    MNE_COMPARE(failures.load(), 0);
    for (const auto& reader : readers) {
        MNE_COMPARE(reader.stats().delivered, std::uint64_t(kTotal));
    }
}

//=============================================================================================================

void TestSampleStream::testSlowReaderLossAccounting()
{
    constexpr std::size_t kTotal = 1U << 16;
    auto writer = StreamWriter::create(makeInfo(2), options(256));
    auto slow = writer->stream().reader(StreamReader::ReadMode::Lossless);
    std::thread producer([&] {
        for (std::size_t written = 0; written < kTotal; written += 16) {
            produce(*writer, 16);
            if (written % 4096 == 0) {
                std::this_thread::sleep_for(1ms);
            }
        }
        writer->finish();
    });
    std::uint64_t lostInViews = 0;
    std::uint64_t next = 0;
    while (true) {
        auto view = slow->acquire(1, 10s, 32);
        if (!view) {
            MNE_VERIFY(view.error() == StreamErrorCode::EndOfStream);
            break;
        }
        MNE_COMPARE(view->firstSample(), next + view->lost());
        lostInViews += view->lost();
        next = view->firstSample() + view->sampleCount();
        std::this_thread::sleep_for(50us); // stall: the producer laps this reader
        slow->release(*view);
    }
    producer.join();
    const StreamReaderStats stats = slow->stats();
    MNE_COMPARE(stats.delivered + stats.lost, std::uint64_t(kTotal));
    MNE_VERIFY(stats.lost >= lostInViews);
    MNE_VERIFY(stats.lost > 0);
}

//=============================================================================================================

void TestSampleStream::testNoSilentLossOrCorruption_data()
{
    mne::test::add_column<int>("layout");
    mne::test::add_column<bool>("mirror");
    mne::test::add_column<int>("capacity");
    for (const SampleLayout layout : {SampleLayout::Interleaved, SampleLayout::Planar}) {
        for (const bool mirror : {false, true}) {
            for (const int capacity : {64, 1024}) {
                const std::string name = std::string(layout == SampleLayout::Interleaved ? "interleaved" : "planar") +
                    (mirror ? " mirrored" : "") + " capacity " + std::to_string(capacity);
                mne::test::new_row(name.c_str()) << static_cast<int>(layout) << mirror << capacity;
            }
        }
    }
}

/**
 * The contract every reader relies on, under a producer that laps slow readers on a small ring: a sample either
 * reaches the reader intact, in order and exactly once, or is counted as lost; never silently dropped, duplicated
 * or delivered after being overwritten. Readers hold views for random times, so overwrites hit held views.
 */
void TestSampleStream::testNoSilentLossOrCorruption()
{
    MNE_FETCH(int, layout);
    MNE_FETCH(bool, mirror);
    MNE_FETCH(int, capacity);
    constexpr std::size_t kChannels = 4;
    constexpr std::uint64_t kTotal = 1U << 17;
    constexpr int kReaders = 3;
    SampleStreamOptions o = options(static_cast<std::size_t>(capacity), kReaders);
    o.mirror = mirror;
    o.eventCapacity = 16; // spans 592 samples: shorter than the 1024-sample ring, so delivered samples lose events
    auto writer = StreamWriter::create(makeInfo(kChannels, static_cast<SampleLayout>(layout)), o);
    MNE_VERIFY(writer);

    struct Tally
    {
        std::uint64_t delivered = 0;
        std::uint64_t lostInViews = 0;
        std::uint64_t overrunSamples = 0;
        std::uint64_t overruns = 0;
        std::uint64_t events = 0;
        std::uint64_t end = 0;
        std::string failure;
    };
    std::vector<StreamReader> readers;
    for (int i = 0; i < kReaders; ++i) {
        auto r = writer->stream().reader(i == 0 ? StreamReader::ReadMode::LowLatency : StreamReader::ReadMode::Lossless);
        MNE_VERIFY(r);
        readers.push_back(std::move(*r));
    }
    std::vector<Tally> tallies(kReaders);
    std::vector<std::thread> threads;
    threads.reserve(kReaders);
    for (int i = 0; i < kReaders; ++i) {
        threads.emplace_back([&, i] {
            StreamReader& reader = readers[static_cast<std::size_t>(i)];
            Tally& t = tallies[static_cast<std::size_t>(i)];
            Lcg rng{static_cast<std::uint64_t>(capacity * 7 + i)};
            auto fail = [&t](std::string what) {
                if (t.failure.empty()) {
                    t.failure = std::move(what);
                }
            };
            while (true) {
                auto view = reader.acquire(1, 10s, 1 + rng.below(static_cast<std::size_t>(capacity)));
                if (!view) {
                    if (view.error() != StreamErrorCode::EndOfStream) {
                        fail("acquire: " + view.error().text());
                    }
                    break;
                }
                const std::uint64_t first = view->firstSample();
                const std::size_t n = view->sampleCount();
                if (n == 0 || first != t.end + view->lost()) {
                    fail("gap not reported before sample " + std::to_string(first));
                }
                if (i == 1 && rng.below(4) == 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(rng.below(50)));
                } else if (i == 2) {
                    std::this_thread::sleep_for(std::chrono::microseconds(100 + rng.below(200)));
                }
                const bool intact = matches(*view);
                const bool eventsIntact = eventsValid(*view);
                const std::uint64_t lost = view->lost();
                const std::size_t events = view->events().size();
                const StreamError released = reader.release(*view);
                if (released.ok()) {
                    if (!intact) {
                        fail("overwritten samples released as valid at " + std::to_string(first));
                    }
                    if (!eventsIntact) {
                        fail("wrong events delivered with " + std::to_string(first));
                    }
                    t.delivered += n;
                    t.events += events;
                } else if (released == StreamErrorCode::Overrun) {
                    t.overrunSamples += n;
                    ++t.overruns;
                } else {
                    fail("release: " + released.text());
                }
                t.lostInViews += lost;
                t.end = first + n;
            }
        });
    }

    Lcg rng{static_cast<std::uint64_t>(layout * 131 + (mirror ? 17 : 0) + capacity)};
    for (std::uint64_t written = 0; written < kTotal;) {
        const auto n = std::min<std::uint64_t>(1 + rng.below(static_cast<std::size_t>(capacity) / 2), kTotal - written);
        auto view = writer->beginWrite(static_cast<std::size_t>(n));
        MNE_VERIFY(view);
        fill(*view);
        for (std::uint64_t s = (written + kEventEvery - 1) / kEventEvery * kEventEvery; s < written + n; s += kEventEvery) {
            MNE_VERIFY(writer->pushEvent({s, 1, eventCode(s)}).ok());
        }
        writer->commit(static_cast<std::size_t>(n));
        written += n;
        if (rng.below(8) == 0) {
            std::this_thread::sleep_for(20us);
        }
    }
    writer->finish();
    for (auto& thread : threads) {
        thread.join();
    }

    MNE_COMPARE(writer->stream().stats().committed, kTotal);
    for (int i = 0; i < kReaders; ++i) {
        const Tally& t = tallies[static_cast<std::size_t>(i)];
        const StreamReaderStats stats = readers[static_cast<std::size_t>(i)].stats();
        MNE_VERIFY2(t.failure.empty(), std::format("reader {}: {}", i, t.failure.c_str()));
        MNE_COMPARE(t.end, kTotal);
        MNE_COMPARE(stats.position, kTotal);
        MNE_COMPARE(stats.delivered, t.delivered);
        MNE_COMPARE(stats.lost, t.lostInViews + t.overrunSamples);
        MNE_COMPARE(stats.overruns, t.overruns);
        MNE_COMPARE(stats.delivered + stats.lost, kTotal);                        // every sample accounted for exactly once
        MNE_COMPARE(t.events + stats.eventsLost, (kTotal - 1) / kEventEvery + 1); // and every event, none twice
    }
    // The slow reader must have met every case the contract covers.
    MNE_VERIFY(tallies[2].lostInViews > 0);
    MNE_VERIFY(capacity < 1024 || readers[2].stats().eventsLost > 0);
}

//=============================================================================================================

void TestSampleStream::testNoAllocationsOrLocksPerBlock()
{
    auto writer = StreamWriter::create(makeInfo(64), options(4096));
    auto lossless = writer->stream().reader(StreamReader::ReadMode::Lossless);
    auto latest = writer->stream().reader(StreamReader::ReadMode::Latest);
    MNE_VERIFY(produce(*writer, 32));
    bool ok = true;

    const std::uint64_t locksBefore = detail::controlLockCount();
    g_allocations = 0;
    g_countAllocations = true;
    for (int i = 0; i < 10'000; ++i) {
        StreamEvent event;
        event.sample = writer->writePosition();
        event.code = i;
        writer->pushEvent(event);
        ok &= produce(*writer, 32);
        auto a = lossless->acquire(32, 0ns);
        ok &= a.hasValue() && lossless->release(*a).ok();
        auto b = latest->acquire(8, 0ns);
        ok &= b.hasValue() && latest->release(*b).ok();
    }
    g_countAllocations = false;
    MNE_VERIFY(ok);
    MNE_COMPARE(g_allocations.load(), std::size_t(0));
    MNE_COMPARE(detail::controlLockCount(), locksBefore);
}

//=============================================================================================================

void TestSampleStream::testAdoptExternalBuffer()
{
    constexpr std::size_t kCapacity = 64;
    constexpr std::size_t kBytes = kCapacity * 4 * sizeof(std::int32_t);
    auto* raw = static_cast<std::byte*>(::operator new(kBytes, std::align_val_t(4096)));
    int released = 0;
    {
        SampleStreamOptions o = options(0);
        o.external.data = raw;
        o.external.bytes = kBytes;
        o.external.release = [&released, raw] {
            ++released;
            ::operator delete(raw, std::align_val_t(4096));
        };
        auto writer = StreamWriter::create(makeInfo(4), o);
        MNE_VERIFY(writer);
        MNE_VERIFY(writer->stream().stats().adoptedBuffer);
        MNE_COMPARE(writer->stream().stats().capacitySamples, kCapacity);
        auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
        MNE_VERIFY(produce(*writer, 3));
        std::int32_t direct = 0;
        std::memcpy(&direct, raw + (2 * 4 + 1) * sizeof(std::int32_t), sizeof(direct));
        MNE_COMPARE(direct, value(2, 1));
        auto view = reader->acquire(3, 0ns);
        MNE_VERIFY(view);
        MNE_COMPARE(view->part(0).data, static_cast<const std::byte*>(raw));
        MNE_VERIFY(reader->release(*view).ok());
        MNE_COMPARE(released, 0);
    }
    MNE_COMPARE(released, 1);

    alignas(4096) static std::byte scratch[8192];
    SampleStreamOptions misaligned = options(0);
    misaligned.external.data = scratch + 64;
    misaligned.external.bytes = kBytes;
    MNE_VERIFY(StreamWriter::create(makeInfo(4), misaligned).error() == StreamErrorCode::InvalidBuffer);
    SampleStreamOptions notPow2 = options(0);
    notPow2.external.data = scratch;
    notPow2.external.bytes = 48 * 4 * sizeof(std::int32_t);
    MNE_VERIFY(StreamWriter::create(makeInfo(4), notPow2).error() == StreamErrorCode::InvalidBuffer);
}

//=============================================================================================================

void TestSampleStream::testEvents()
{
    SampleStreamOptions o = options(256);
    o.eventCapacity = 4;
    auto writer = StreamWriter::create(makeInfo(2), o);
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    for (const std::uint64_t s : {3ULL, 10ULL, 20ULL}) {
        StreamEvent e;
        e.sample = s;
        e.code = static_cast<std::int32_t>(s);
        MNE_VERIFY(writer->pushEvent(e).ok());
    }
    MNE_VERIFY(produce(*writer, 16));
    auto view = reader->acquire(16, 0ns);
    MNE_VERIFY(view);
    MNE_COMPARE(view->events().size(), std::size_t(2));
    MNE_COMPARE(view->events()[0].code, 3);
    MNE_COMPARE(view->events()[1].code, 10);
    MNE_VERIFY(reader->release(*view).ok());
    MNE_VERIFY(produce(*writer, 16));
    auto second = reader->acquire(16, 0ns);
    MNE_COMPARE(second->events().size(), std::size_t(1));
    MNE_COMPARE(second->events()[0].sample, std::uint64_t(20));
    MNE_VERIFY(reader->release(*second).ok());

    for (int i = 0; i < 10; ++i) {
        StreamEvent e;
        e.sample = 32 + static_cast<std::uint64_t>(i);
        e.code = 100 + i;
        writer->pushEvent(e);
    }
    MNE_VERIFY(produce(*writer, 16));
    auto third = reader->acquire(16, 0ns);
    MNE_COMPARE(third->events().size(), std::size_t(4));
    MNE_COMPARE(third->events()[0].code, 106);
    MNE_COMPARE(third->events()[3].code, 109);
    MNE_VERIFY(reader->release(*third).ok());
    MNE_COMPARE(reader->stats().eventsLost, std::uint64_t(6));
    MNE_COMPARE(writer->stream().stats().events, std::uint64_t(13));
}

//=============================================================================================================

void TestSampleStream::testSegmentedComplexStream()
{
    constexpr std::size_t kCoils = 32;
    constexpr std::uint32_t kReadout = 512;
    constexpr std::uint32_t kHeader = 340;
    StreamInfo rx;
    rx.name = "rx";
    rx.format = SampleFormat::ComplexInt16;
    rx.layout = SampleLayout::Planar;
    rx.sfreq = 1.0e6;
    for (std::size_t c = 0; c < kCoils; ++c) {
        StreamChannelInfo coil;
        coil.name = "coil" + std::to_string(c);
        coil.kind = StreamChannelKind::MrReceive;
        coil.unit = StreamUnit::Volt;
        coil.scale = 1.0 / 32768.0;
        rx.channels.push_back(coil);
    }
    rx.segmentation.mode = StreamSegmentation::Mode::Triggered;
    rx.segmentation.samplesPerSegment = kReadout;
    rx.segmentation.headerBytes = kHeader;
    rx.segmentation.headerSchema = "ismrmrd.AcquisitionHeader/1";

    auto writer = StreamWriter::create(rx, options(4096));
    MNE_VERIFY(writer);
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    for (std::uint64_t readout = 0; readout < 3; ++readout) {
        SegmentHeader header;
        header.firstSample = readout * kReadout;
        header.sampleCount = kReadout;
        header.counter = readout;
        std::vector<std::byte> payload(kHeader, static_cast<std::byte>(0xA0 + readout));
        MNE_VERIFY(writer->pushSegment(header, payload).ok());
        auto view = writer->beginWrite(kReadout);
        MNE_VERIFY(view);
        for (std::size_t c = 0; c < kCoils; ++c) {
            for (std::size_t s = 0; s < kReadout; ++s) {
                const ComplexInt16 iq{static_cast<std::int16_t>(s), static_cast<std::int16_t>(-static_cast<int>(c))};
                std::memcpy(view->part(0).at(c, s), &iq, sizeof(iq));
            }
        }
        writer->commit(kReadout);
    }

    auto view = reader->acquire(3 * kReadout, 0ns);
    MNE_VERIFY(view);
    MNE_COMPARE(view->format(), SampleFormat::ComplexInt16);
    MNE_COMPARE(view->segments().size(), std::size_t(3));
    for (std::size_t i = 0; i < 3; ++i) {
        MNE_COMPARE(view->segments()[i].counter, std::uint64_t(i));
        MNE_COMPARE(view->segments()[i].firstSample, std::uint64_t(i * kReadout));
        const auto payload = view->segmentPayload(i);
        MNE_COMPARE(payload.size(), std::size_t(kHeader));
        MNE_COMPARE(payload[kHeader - 1], static_cast<std::byte>(0xA0 + i));
    }
    ComplexInt16 iq{};
    std::memcpy(&iq, view->part(0).at(7, 1000 - kReadout), sizeof(iq));
    MNE_COMPARE(int(iq.re), int(1000 - kReadout));
    MNE_COMPARE(int(iq.im), -7);
    MNE_VERIFY(reader->release(*view).ok());
}

//=============================================================================================================

void TestSampleStream::testClockAndTimebasePublished()
{
    auto writer = StreamWriter::create(makeInfo(2), options(64));
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    ClockModel clock;
    clock.sfreq = 1000.0;
    clock.anchorSample = 7;
    clock.source = ClockSource::Device;
    writer->setClock(clock);
    StreamTimebase tb;
    tb.domain = clock_domain_id("spectrum:1");
    tb.ticksPerSample = 125;
    tb.lock = ClockLockState::PhaseLocked;
    writer->stream().setTimebase(tb);

    MNE_COMPARE(writer->stream().clock().anchorSample, std::uint64_t(7));
    MNE_COMPARE(writer->stream().timebase().ticksPerSample, std::uint64_t(125));
    MNE_VERIFY(produce(*writer, 4));
    auto view = reader->acquire(4, 0ns);
    MNE_VERIFY(view);
    MNE_COMPARE(view->clock().source, ClockSource::Device);
    MNE_COMPARE(view->timebase().domain, tb.domain);
    MNE_COMPARE(view->timebase().lock, ClockLockState::PhaseLocked);
    MNE_VERIFY(reader->release(*view).ok());

    // Every later view carries the values current at its acquire, unchanged or updated.
    for (std::uint64_t round = 0; round < 3; ++round) {
        if (round == 2) {
            clock.anchorSample = 99;
            writer->setClock(clock);
            tb.originTick = -5;
            writer->stream().setTimebase(tb);
        }
        MNE_VERIFY(produce(*writer, 4));
        view = reader->acquire(4, 0ns);
        MNE_VERIFY(view);
        MNE_COMPARE(view->clock().anchorSample, round == 2 ? std::uint64_t(99) : std::uint64_t(7));
        MNE_COMPARE(view->timebase().originTick, round == 2 ? std::int64_t(-5) : std::int64_t(0));
        MNE_VERIFY(reader->release(*view).ok());
    }
}

//=============================================================================================================

void TestSampleStream::testInfoVersioning()
{
    auto writer = StreamWriter::create(makeInfo(2), options(256));
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    StreamInfo gain = makeInfo(2);
    gain.channels[0].scale = 2.0;
    MNE_VERIFY(writer->updateInfo(gain, 32).ok());
    MNE_VERIFY(writer->updateInfo(makeInfo(3), 64).code() == StreamErrorCode::InvalidParameter);
    MNE_VERIFY(produce(*writer, 64));
    MNE_VERIFY(writer->updateInfo(gain, 10).code() == StreamErrorCode::InvalidParameter);

    MNE_COMPARE(writer->stream().info()->version, std::uint32_t(1));
    MNE_COMPARE(writer->stream().infoAt(10)->version, std::uint32_t(0));
    MNE_COMPARE(writer->stream().infoAt(40)->version, std::uint32_t(1));

    auto before = reader->acquire(1, 0ns);
    MNE_VERIFY(before);
    MNE_COMPARE(before->sampleCount(), std::size_t(32));
    MNE_COMPARE(before->infoVersion(), std::uint32_t(0));
    MNE_COMPARE(before->scales()[0], 1.0);
    MNE_VERIFY(reader->release(*before).ok());
    auto after = reader->acquire(1, 0ns);
    MNE_VERIFY(after);
    MNE_COMPARE(after->firstSample(), std::uint64_t(32));
    MNE_COMPARE(after->infoVersion(), std::uint32_t(1));
    MNE_COMPARE(after->scales()[0], 2.0);
    MNE_VERIFY(reader->release(*after).ok());
}

//=============================================================================================================

void TestSampleStream::testOutputWriterWaitsForDevice()
{
    auto writer = StreamWriter::create(makeInfo(2, SampleLayout::Interleaved, StreamDirection::Output), options(16));
    MNE_VERIFY(writer);
    StreamReaderOptions gating;
    gating.gating = true;
    auto device = writer->stream().reader(StreamReader::ReadMode::Lossless, gating);
    MNE_VERIFY(device);
    MNE_COMPARE(writer->space(), std::size_t(16));
    MNE_VERIFY(produce(*writer, 16));
    MNE_COMPARE(writer->space(), std::size_t(0));
    MNE_VERIFY(writer->beginWrite(1, 0ns).error() == StreamErrorCode::Timeout);

    std::thread deviceThread([&] {
        std::this_thread::sleep_for(20ms);
        auto view = device->acquire(4, 1s, 4);
        if (view) {
            device->release(*view);
        }
    });
    auto blocked = writer->beginWrite(4, 5s);
    deviceThread.join();
    MNE_VERIFY(blocked);
    MNE_COMPARE(blocked->firstSample(), std::uint64_t(16));
    MNE_COMPARE(blocked->underrun(), std::uint64_t(0));
    fill(*blocked);
    writer->commit(4);
    MNE_VERIFY(writer->stream().stats().writerWaits >= 1);
    MNE_COMPARE(writer->devicePosition(), std::uint64_t(4));

    auto rest = device->acquire(16, 0ns);
    MNE_VERIFY(rest);
    MNE_COMPARE(rest->firstSample(), std::uint64_t(4));
    MNE_VERIFY(matches(*rest));
    MNE_VERIFY(device->release(*rest).ok());
}

//=============================================================================================================

void TestSampleStream::testOutputUnderrun()
{
    auto writer = StreamWriter::create(makeInfo(2, SampleLayout::Interleaved, StreamDirection::Output), options(64));
    StreamReaderOptions gating;
    gating.gating = true;
    auto device = writer->stream().reader(StreamReader::ReadMode::Lossless, gating);
    MNE_VERIFY(device->acquire(4, 0ns).error() == StreamErrorCode::Timeout);
    MNE_VERIFY(device->consumeIdle(4).ok());
    MNE_COMPARE(device->stats().idle, std::uint64_t(4));

    auto view = writer->beginWrite(8);
    MNE_VERIFY(view);
    MNE_COMPARE(view->firstSample(), std::uint64_t(4));
    MNE_COMPARE(view->underrun(), std::uint64_t(4));
    fill(*view);
    writer->commit(8);
    MNE_COMPARE(writer->stream().stats().underrun, std::uint64_t(4));
    MNE_COMPARE(writer->stream().stats().underruns, std::uint64_t(1));

    auto played = device->acquire(8, 0ns);
    MNE_VERIFY(played);
    MNE_COMPARE(played->firstSample(), std::uint64_t(4));
    MNE_VERIFY(matches(*played));
    MNE_VERIFY(device->release(*played).ok());
    auto next = writer->beginWrite(1);
    MNE_COMPARE(next->underrun(), std::uint64_t(0));
}

//=============================================================================================================

void TestSampleStream::testOutputScheduledWrite()
{
    auto writer = StreamWriter::create(makeInfo(2, SampleLayout::Interleaved, StreamDirection::Output), options(128));
    StreamReaderOptions gating;
    gating.gating = true;
    auto device = writer->stream().reader(StreamReader::ReadMode::Lossless, gating);
    MNE_VERIFY(produce(*writer, 8));
    MNE_COMPARE(writer->earliestWritableSample(), std::uint64_t(8));

    auto scheduled = writer->beginWriteAt(64, 8, 0ns);
    MNE_VERIFY(scheduled);
    MNE_COMPARE(scheduled->firstSample(), std::uint64_t(64));
    fill(*scheduled);
    writer->commit(8);
    MNE_COMPARE(writer->writePosition(), std::uint64_t(72));
    MNE_VERIFY(writer->beginWriteAt(10, 4, 0ns).error() == StreamErrorCode::InvalidParameter); // written, not yet played

    auto view = device->acquire(72, 0ns);
    MNE_VERIFY(view);
    std::int32_t gap = -1;
    std::memcpy(&gap, view->part(0).at(1, 30), sizeof(gap));
    MNE_COMPARE(gap, 0);
    std::int32_t pulse = 0;
    std::memcpy(&pulse, view->part(0).at(1, 64), sizeof(pulse));
    MNE_COMPARE(pulse, value(64, 1));
    MNE_VERIFY(device->release(*view).ok());

    MNE_VERIFY(writer->beginWriteAt(10, 4, 0ns).error() == StreamErrorCode::Late); // already played
    MNE_VERIFY(device->consumeIdle(50).ok());
    MNE_VERIFY(writer->beginWriteAt(100, 4, 0ns).error() == StreamErrorCode::Late);
    StreamTimebase tb;
    tb.sampleAlignment = 32;
    writer->stream().setTimebase(tb);
    MNE_VERIFY(writer->beginWriteAt(130, 4, 0ns).error() == StreamErrorCode::NotOnGrid);
    MNE_VERIFY(writer->beginWriteAt(128, 4, 0ns));
}

//=============================================================================================================

void TestSampleStream::testScheduledWriteAfterLongIdle()
{
    // Sparse stimulation: the device plays fill far beyond the ring capacity between two pulses.
    auto writer = StreamWriter::create(makeInfo(1, SampleLayout::Interleaved, StreamDirection::Output), options(64));
    StreamReaderOptions gating;
    gating.gating = true;
    auto device = writer->stream().reader(StreamReader::ReadMode::Lossless, gating);
    MNE_VERIFY(device->consumeIdle(1000).ok());
    auto pulse = writer->beginWriteAt(1010, 8, 0ns);
    MNE_VERIFY2(pulse.hasValue(), pulse.error().text().c_str());
    MNE_COMPARE(pulse->firstSample(), std::uint64_t(1010));
    fill(*pulse);
    writer->commit(8);
    MNE_VERIFY(device->consumeIdle(0).ok());
    auto played = device->acquire(18, 0ns);
    MNE_VERIFY(played);
    MNE_COMPARE(played->firstSample(), std::uint64_t(1000));
    std::int32_t v = -1;
    std::memcpy(&v, played->part(0).at(0, 9), sizeof(v));
    MNE_COMPARE(v, 0);
    std::memcpy(&v, played->part(0).at(0, 10), sizeof(v));
    MNE_COMPARE(v, value(1010, 0));
    MNE_VERIFY(device->release(*played).ok());
    MNE_VERIFY(writer->beginWriteAt(500, 4, 0ns).error() == StreamErrorCode::Late);
}

//=============================================================================================================

void TestSampleStream::testCommitOverPlayedFillIsDropped()
{
    // The writer reserves a pulse in time, but the device plays fill over its start before the commit lands.
    auto writer = StreamWriter::create(makeInfo(1, SampleLayout::Interleaved, StreamDirection::Output), options(64));
    StreamReaderOptions gating;
    gating.gating = true;
    auto device = writer->stream().reader(StreamReader::ReadMode::Lossless, gating);
    auto pulse = writer->beginWriteAt(10, 8, 0ns);
    MNE_VERIFY(pulse);
    fill(*pulse);
    auto nothing = device->acquire(0, 0ns);
    MNE_VERIFY(nothing);
    MNE_COMPARE(nothing->sampleCount(), std::size_t(0));
    MNE_VERIFY(device->release(*nothing).ok());
    MNE_VERIFY(device->consumeIdle(12).ok());
    writer->commit(8);

    // Its tail would play 2 samples late and truncated; it is dropped whole and counted instead.
    auto tail = device->acquire(0, 0ns);
    MNE_VERIFY(tail);
    MNE_COMPARE(tail->sampleCount(), std::size_t(0));
    MNE_VERIFY(device->release(*tail).ok());
    MNE_COMPARE(device->acquire(1, 0ns).error().code(), StreamErrorCode::Timeout);
    MNE_COMPARE(writer->stream().stats().lateCommits, std::uint64_t(1));
    MNE_VERIFY(device->consumeIdle(6).ok());

    // The next pulse, committed before the device reaches it, plays on its exact sample.
    auto next = writer->beginWriteAt(20, 4, 0ns);
    MNE_VERIFY(next);
    fill(*next);
    writer->commit(4);
    auto played = device->acquire(6, 0ns);
    MNE_VERIFY(played);
    MNE_COMPARE(played->firstSample(), std::uint64_t(18));
    std::int32_t v = -1;
    std::memcpy(&v, played->part(0).at(0, 1), sizeof(v));
    MNE_COMPARE(v, 0);
    std::memcpy(&v, played->part(0).at(0, 2), sizeof(v));
    MNE_COMPARE(v, value(20, 0));
    MNE_VERIFY(device->release(*played).ok());
    MNE_COMPARE(writer->stream().stats().lateCommits, std::uint64_t(1));
}

//=============================================================================================================

void TestSampleStream::testOutputMonitorAndEvents()
{
    auto writer = StreamWriter::create(makeInfo(2, SampleLayout::Interleaved, StreamDirection::Output), options(64));
    StreamReaderOptions gating;
    gating.gating = true;
    auto device = writer->stream().reader(StreamReader::ReadMode::Lossless, gating);
    auto monitor = writer->stream().reader(StreamReader::ReadMode::Lossless);

    StreamEvent pulse;
    pulse.sample = 40;
    pulse.code = 1;
    MNE_VERIFY(writer->pushEvent(pulse).ok());
    MNE_VERIFY(produce(*writer, 32));
    auto early = device->acquire(32, 0ns);
    MNE_VERIFY(early);
    MNE_COMPARE(early->events().size(), std::size_t(0));
    MNE_VERIFY(device->release(*early).ok());

    StreamEvent late;
    late.sample = 20;
    MNE_VERIFY(writer->pushEvent(late).code() == StreamErrorCode::Late);
    MNE_COMPARE(writer->stream().stats().lateEvents, std::uint64_t(1));

    MNE_VERIFY(produce(*writer, 16));
    auto withEvent = device->acquire(16, 0ns);
    MNE_COMPARE(withEvent->events().size(), std::size_t(1));
    MNE_COMPARE(withEvent->events()[0].sample, std::uint64_t(40));
    MNE_VERIFY(device->release(*withEvent).ok());

    auto seen = monitor->acquire(48, 0ns);
    MNE_VERIFY(seen);
    MNE_COMPARE(seen->sampleCount(), std::size_t(48));
    MNE_VERIFY(matches(*seen));
    MNE_VERIFY(monitor->release(*seen).ok());
}

//=============================================================================================================

void TestSampleStream::testWriterHandles()
{
    auto input = StreamWriter::create(makeInfo(2), options(64));
    MNE_VERIFY(input->stream().writer().error() == StreamErrorCode::WrongDirection);
    MNE_COMPARE(input->devicePosition(), input->writePosition());
    MNE_COMPARE(input->earliestWritableSample(), input->writePosition());
    MNE_VERIFY(input->beginWriteAt(0, 1).error() == StreamErrorCode::WrongDirection);

    auto output = StreamWriter::create(makeInfo(2, SampleLayout::Interleaved, StreamDirection::Output), options(64));
    MNE_VERIFY(output->stream().writer().error() == StreamErrorCode::WriterInUse);

    StreamWriter moved = std::move(*output);
    MNE_COMPARE(moved.stream().direction(), StreamDirection::Output);
    StreamWriter empty;
    MNE_VERIFY(!empty.stream().isValid());
}

//=============================================================================================================

void TestSampleStream::testInvalidHandles()
{
    SampleStream stream;
    MNE_VERIFY(!stream.info());
    MNE_VERIFY(!stream.infoAt(0));
    MNE_COMPARE(stream.direction(), StreamDirection::Input);
    MNE_COMPARE(stream.stats().capacitySamples, std::size_t(0));
    MNE_COMPARE(stream.clock().sfreq, 0.0);
    MNE_COMPARE(stream.timebase().ticksPerSample, std::uint64_t(1));
    stream.setTimebase(StreamTimebase());
    MNE_VERIFY(stream.reader(StreamReader::ReadMode::Lossless).error() == StreamErrorCode::InvalidState);
    MNE_VERIFY(stream.writer().error() == StreamErrorCode::InvalidState);

    StreamWriter writer;
    MNE_COMPARE(writer.writePosition(), std::uint64_t(0));
    MNE_COMPARE(writer.devicePosition(), std::uint64_t(0));
    MNE_COMPARE(writer.space(), std::size_t(0));
    MNE_COMPARE(writer.earliestWritableSample(), std::uint64_t(0));
    MNE_VERIFY(writer.beginWrite(1).error() == StreamErrorCode::InvalidState);
    MNE_VERIFY(writer.waitForSpace(1, 0ns).code() == StreamErrorCode::InvalidState);
    MNE_VERIFY(writer.beginWriteAt(0, 1).error() == StreamErrorCode::InvalidState);
    MNE_VERIFY(writer.pushEvent(StreamEvent()).code() == StreamErrorCode::InvalidState);
    MNE_VERIFY(writer.pushSegment(SegmentHeader(), {}).code() == StreamErrorCode::InvalidState);
    MNE_VERIFY(writer.updateInfo(makeInfo(1), 0).code() == StreamErrorCode::InvalidState);
    writer.commit(1);
    writer.setClock(ClockModel());
    writer.finish();

    StreamReader reader;
    MNE_VERIFY(!reader.isValid());
    MNE_COMPARE(reader.mode(), StreamReader::ReadMode::Lossless);
    MNE_COMPARE(reader.channelCount(), std::size_t(0));
    MNE_COMPARE(reader.available(), std::size_t(0));
    MNE_COMPARE(reader.stats().views, std::uint64_t(0));
    MNE_VERIFY(!reader.stream().isValid());
    SampleBlock view;
    MNE_VERIFY(reader.release(view).code() == StreamErrorCode::InvalidState);
    MNE_VERIFY(reader.consumeIdle(1).code() == StreamErrorCode::InvalidState);

    auto real = StreamWriter::create(makeInfo(2), options(64));
    StreamWriter assigned;
    assigned = std::move(*real);
    MNE_VERIFY(assigned.stream().isValid());
    MNE_VERIFY(produce(assigned, 2));
    assigned.commit(0);
    MNE_COMPARE(assigned.writePosition(), std::uint64_t(2));

    auto r1 = assigned.stream().reader(StreamReader::ReadMode::Lossless);
    auto r2 = assigned.stream().reader(StreamReader::ReadMode::Latest);
    StreamReader target = std::move(*r1);
    target = std::move(*r2);
    MNE_COMPARE(target.mode(), StreamReader::ReadMode::Latest);
    MNE_COMPARE(assigned.stream().stats().activeReaders, std::size_t(1));
}

//=============================================================================================================

void TestSampleStream::testExternalPlanarBuffer()
{
    alignas(4096) static std::byte planar[4 * 512];
    SampleStreamOptions o = options(0);
    o.external.data = planar;
    o.external.bytes = sizeof(planar);
    o.external.channelStride = 512;
    o.capacitySamples = 64;
    auto writer = StreamWriter::create(makeInfo(4, SampleLayout::Planar), o);
    MNE_VERIFY(writer);
    MNE_COMPARE(writer->stream().stats().capacitySamples, std::size_t(64));
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(produce(*writer, 5));
    std::int32_t direct = 0;
    std::memcpy(&direct, planar + 2 * 512 + 3 * sizeof(std::int32_t), sizeof(direct));
    MNE_COMPARE(direct, value(3, 2));
    auto view = reader->acquire(5, 0ns);
    MNE_VERIFY(view && matches(*view));
    MNE_VERIFY(reader->release(*view).ok());

    SampleStreamOptions tooLong = o;
    tooLong.capacitySamples = 256;
    MNE_VERIFY(StreamWriter::create(makeInfo(4, SampleLayout::Planar), tooLong).error() == StreamErrorCode::InvalidBuffer);
    SampleStreamOptions mismatch = options(32);
    mismatch.external.data = planar;
    mismatch.external.bytes = sizeof(planar);
    MNE_VERIFY(StreamWriter::create(makeInfo(4), mismatch).error() == StreamErrorCode::InvalidParameter);
    SampleStreamOptions noChannels = options(0);
    noChannels.external.data = planar;
    noChannels.external.bytes = sizeof(planar);
    MNE_VERIFY(StreamWriter::create(makeInfo(0), noChannels).error() == StreamErrorCode::InvalidBuffer);
    SampleStreamOptions badAlignment = options(64);
    badAlignment.rowAlignment = 48;
    MNE_VERIFY(StreamWriter::create(makeInfo(4, SampleLayout::Planar), badAlignment).error() ==
               StreamErrorCode::InvalidParameter);
}

//=============================================================================================================

void TestSampleStream::testDefaultCapacityLimitAndMemoryLock()
{
    StreamInfo wide = makeInfo(0);
    wide.format = SampleFormat::Float64;
    wide.channels.resize(8192);
    SampleStreamOptions o = options(0);
    o.prefault = false;
    auto big = StreamWriter::create(wide, o);
    MNE_VERIFY(big);
    MNE_COMPARE(big->stream().stats().capacitySamples, std::size_t(4096));

    SampleStreamOptions locked = options(64);
    locked.lockMemory = true;
    auto lockedRing = StreamWriter::create(makeInfo(2), locked);
    MNE_VERIFY(lockedRing);
    MNE_VERIFY(produce(*lockedRing, 8));
}

//=============================================================================================================

void TestSampleStream::testHoldLastUnderrunFill()
{
    StreamInfo info = makeInfo(2, SampleLayout::Planar, StreamDirection::Output);
    info.underrunFill = UnderrunFill::HoldLast;
    auto writer = StreamWriter::create(info, options(16));
    StreamReaderOptions gating;
    gating.gating = true;
    auto device = writer->stream().reader(StreamReader::ReadMode::Lossless, gating);
    auto monitor = writer->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(produce(*writer, 4));
    auto played = device->acquire(4, 0ns);
    MNE_VERIFY(device->release(*played).ok());
    MNE_VERIFY(device->consumeIdle(3).ok());
    auto next = writer->beginWrite(1);
    MNE_VERIFY(next);
    MNE_COMPARE(next->firstSample(), std::uint64_t(7));
    MNE_COMPARE(next->underrun(), std::uint64_t(3));
    auto held = monitor->acquire(7, 0ns);
    MNE_VERIFY(held);
    for (std::size_t s = 4; s < 7; ++s) {
        std::int32_t v = 0;
        std::memcpy(&v, held->part(0).at(1, s), sizeof(v));
        MNE_COMPARE(v, value(3, 1));
    }
    MNE_VERIFY(monitor->release(*held).ok());

    MNE_VERIFY(device->consumeIdle(100).ok());
    auto ahead = writer->beginWrite(2);
    MNE_VERIFY(ahead);
    MNE_COMPARE(ahead->firstSample(), std::uint64_t(107));
    MNE_COMPARE(ahead->underrun(), std::uint64_t(100));
}

//=============================================================================================================

void TestSampleStream::testPersonOutputsUnderrunToZeroByDefault()
{
    // Every output kind that reaches a person refuses to hold its last value implicitly, and accepts it declared
    for (const StreamChannelKind kind : {StreamChannelKind::StimCurrent, StreamChannelKind::StimVoltage, StreamChannelKind::MagneticStim,
                                         StreamChannelKind::Audio, StreamChannelKind::Light, StreamChannelKind::MrTransmit, StreamChannelKind::MrGradient}) {
        StreamInfo info = makeInfo(2, SampleLayout::Planar, StreamDirection::Output);
        info.channels[1].kind = kind;
        MNE_VERIFY(reaches_person(kind));
        MNE_VERIFY(reaches_person(info));
        info.underrunFill = UnderrunFill::HoldLast;
        MNE_VERIFY(StreamWriter::create(info, options(16)).error() == StreamErrorCode::InvalidParameter);
        info.holdLastDeclared = true;
        MNE_VERIFY(StreamWriter::create(info, options(16)));
        info.direction = StreamDirection::Input;
        MNE_VERIFY(!reaches_person(info));
    }
    MNE_VERIFY(!reaches_person(StreamChannelKind::TriggerOut));
    MNE_VERIFY(!reaches_person(StreamChannelKind::Eeg));

    // A trigger line may hold its level, but is not described as reaching a person afterwards unless declared
    StreamInfo trigger = makeInfo(1, SampleLayout::Interleaved, StreamDirection::Output);
    trigger.channels[0].kind = StreamChannelKind::TriggerOut;
    trigger.underrunFill = UnderrunFill::HoldLast;
    auto lines = StreamWriter::create(trigger, options(16));
    MNE_VERIFY(lines);
    StreamInfo relabelled = trigger;
    relabelled.channels[0].kind = StreamChannelKind::Audio;
    relabelled.underrunFill = UnderrunFill::Zero;
    MNE_VERIFY(lines->updateInfo(relabelled, 0).code() == StreamErrorCode::InvalidParameter);
    relabelled.holdLastDeclared = true;
    MNE_VERIFY(lines->updateInfo(relabelled, 0).ok());

    // An output to a person plays zeros where the writer was late, never its last sample again
    StreamInfo info = makeInfo(2, SampleLayout::Planar, StreamDirection::Output);
    info.channels[0].kind = StreamChannelKind::Audio;
    info.channels[1].kind = StreamChannelKind::Audio;
    auto writer = StreamWriter::create(info, options(16));
    MNE_VERIFY(writer);
    StreamReaderOptions gating;
    gating.gating = true;
    auto device = writer->stream().reader(StreamReader::ReadMode::Lossless, gating);
    auto monitor = writer->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(produce(*writer, 4));
    auto played = device->acquire(4, 0ns);
    MNE_VERIFY(device->release(*played).ok());
    MNE_VERIFY(device->consumeIdle(3).ok());
    auto next = writer->beginWrite(1);
    MNE_VERIFY(next);
    MNE_COMPARE(next->underrun(), std::uint64_t(3));
    auto emitted = monitor->acquire(7, 0ns);
    MNE_VERIFY(emitted);
    for (std::size_t c = 0; c < 2; ++c) {
        std::int32_t last = 0;
        std::memcpy(&last, emitted->part(0).at(c, 3), sizeof(last));
        MNE_COMPARE(last, value(3, c));
        for (std::size_t s = 4; s < 7; ++s) {
            std::int32_t v = -1;
            std::memcpy(&v, emitted->part(0).at(c, s), sizeof(v));
            MNE_COMPARE(v, 0);
        }
    }
    MNE_VERIFY(monitor->release(*emitted).ok());
}

//=============================================================================================================

void TestSampleStream::testOutputDeviceGoneAndLimits()
{
    auto writer = StreamWriter::create(makeInfo(2, SampleLayout::Interleaved, StreamDirection::Output), options(16));
    MNE_VERIFY(writer->beginWrite(17).error() == StreamErrorCode::InvalidParameter);
    MNE_VERIFY(writer->waitForSpace(17, 0ns).code() == StreamErrorCode::InvalidParameter);
    MNE_VERIFY(writer->beginWriteAt(0, 17).error() == StreamErrorCode::InvalidParameter);
    {
        StreamReaderOptions gating;
        gating.gating = true;
        auto device = writer->stream().reader(StreamReader::ReadMode::Lossless, gating);
        MNE_VERIFY(writer->stream().reader(StreamReader::ReadMode::Lossless, gating).error() == StreamErrorCode::InvalidState);
        MNE_VERIFY(produce(*writer, 16));
        MNE_VERIFY(writer->beginWriteAt(16, 4, 1ms).error() == StreamErrorCode::Timeout);
        auto held = device->acquire(1, 0ns, 1);
        MNE_VERIFY(device->consumeIdle(1).code() == StreamErrorCode::InvalidState);
        MNE_VERIFY(device->release(*held).ok());
    }
    MNE_VERIFY(writer->beginWrite(16, 1s).error() == StreamErrorCode::EndOfStream);
}

//=============================================================================================================

void TestSampleStream::testRecordOrdering()
{
    auto input = StreamWriter::create(makeInfo(2), options(64));
    StreamEvent e;
    e.sample = 10;
    MNE_VERIFY(input->pushEvent(e).ok());
    e.sample = 9;
    MNE_VERIFY(input->pushEvent(e).code() == StreamErrorCode::InvalidParameter);

    StreamInfo info = makeInfo(2, SampleLayout::Interleaved, StreamDirection::Output);
    info.segmentation.mode = StreamSegmentation::Mode::Triggered;
    info.segmentation.headerBytes = 4;
    auto output = StreamWriter::create(info, options(64));
    StreamReaderOptions gating;
    gating.gating = true;
    auto device = output->stream().reader(StreamReader::ReadMode::Lossless, gating);
    SegmentHeader h;
    h.firstSample = 20;
    MNE_VERIFY(output->pushSegment(h, {}).ok());
    h.firstSample = 19;
    MNE_VERIFY(output->pushSegment(h, {}).code() == StreamErrorCode::InvalidParameter);
    MNE_VERIFY(device->consumeIdle(30).ok());
    h.firstSample = 25;
    MNE_VERIFY(output->pushSegment(h, {}).code() == StreamErrorCode::Late);
}

//=============================================================================================================

void TestSampleStream::testInfoVersionLimit()
{
    auto writer = StreamWriter::create(makeInfo(1), options(64));
    StreamError last;
    for (int i = 0; i < 1100 && last.ok(); ++i) {
        last = writer->updateInfo(makeInfo(1), 0);
    }
    MNE_VERIFY(last.code() == StreamErrorCode::InvalidState);
    MNE_COMPARE(writer->stream().info()->version, std::uint32_t(1023));
}

//=============================================================================================================

void TestSampleStream::testViewHelpers()
{
    SampleBlock view;
    MNE_VERIFY(view.empty());
    MNE_VERIFY(view.events().empty());
    for (const SampleFormat f : {SampleFormat::Int16, SampleFormat::Int24Packed, SampleFormat::Int32,
                                 SampleFormat::Float32, SampleFormat::Float64, SampleFormat::ComplexInt16,
                                 SampleFormat::ComplexFloat32}) {
        StreamInfo info = makeInfo(3);
        info.format = f;
        auto writer = StreamWriter::create(info, options(16));
        MNE_VERIFY(writer);
        auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
        auto w = writer->beginWrite(2);
        MNE_COMPARE(std::size_t(w->part(0).sampleStride), 3 * bytes_per_sample(f));
        writer->commit(2);
        auto r = reader->acquire(2, 0ns);
        MNE_VERIFY(!r->empty());
        MNE_COMPARE(r->format(), f);
        MNE_VERIFY(reader->release(*r).ok());
    }
}

//=============================================================================================================

void TestSampleStream::testDeviceMemoryNeverTouched()
{
    // GPU memory written by GPUDirect RDMA: every CPU access to this region faults.
    constexpr std::size_t kCapacity = 1024;
    NoAccessRegion gpuIn(kCapacity * 4 * sizeof(std::int32_t));
    MNE_VERIFY(gpuIn.data() != nullptr);
    SampleStreamOptions o = options(0);
    o.lockMemory = true;
    o.external.data = gpuIn.data();
    o.external.bytes = kCapacity * 4 * sizeof(std::int32_t);
    o.external.memory = {RingMemoryKind::Device, 0};
    auto in = StreamWriter::create(makeInfo(4), o);
    MNE_VERIFY(in);
    MNE_COMPARE(in->stream().memory(), (RingMemoryLocation{RingMemoryKind::Device, 0}));
    MNE_VERIFY(!in->stream().memory().hostAccessible());
    auto reader = in->stream().reader(StreamReader::ReadMode::Lossless);
    auto display = in->stream().reader(StreamReader::ReadMode::Latest);
    MNE_VERIFY(in->grant(512).ok());
    MNE_VERIFY(in->pushEvent({100, 0, 7}).ok());
    in->commit(300);
    auto block = reader->acquire(300, 0ns);
    MNE_VERIFY(block);
    MNE_COMPARE(block->memory().kind, RingMemoryKind::Device);
    MNE_COMPARE(block->part(0).data, static_cast<const std::byte*>(gpuIn.data()));
    MNE_COMPARE(block->events().size(), std::size_t(1));
    MNE_VERIFY(reader->release(*block).ok());
    auto latest = display->acquire(10, 0ns, 10);
    MNE_VERIFY(latest);
    MNE_COMPARE(latest->firstSample(), std::uint64_t(290));
    MNE_VERIFY(display->release(*latest).ok());

    // Output to the GPU: scheduled gaps, underrun catch-up and hold-last fill are the device's job.
    StreamInfo outInfo = makeInfo(2, SampleLayout::Interleaved, StreamDirection::Output);
    outInfo.underrunFill = UnderrunFill::HoldLast;
    NoAccessRegion gpuOut(kCapacity * 2 * sizeof(std::int32_t));
    MNE_VERIFY(gpuOut.data() != nullptr);
    SampleStreamOptions oo = options(0);
    oo.external.data = gpuOut.data();
    oo.external.bytes = kCapacity * 2 * sizeof(std::int32_t);
    oo.external.memory = {RingMemoryKind::Device, 1};
    auto out = StreamWriter::create(outInfo, oo);
    MNE_VERIFY(out);
    StreamReaderOptions gating;
    gating.gating = true;
    auto device = out->stream().reader(StreamReader::ReadMode::Lossless, gating);
    auto pulse = out->beginWriteAt(40, 8, 0ns);
    MNE_VERIFY(pulse);
    MNE_COMPARE(pulse->memory(), (RingMemoryLocation{RingMemoryKind::Device, 1}));
    out->commit(8);
    auto played = device->acquire(48, 0ns);
    MNE_VERIFY(played);
    MNE_VERIFY(device->release(*played).ok());
    MNE_VERIFY(device->consumeIdle(52).ok());
    auto later = out->beginWrite(16, 0ns);
    MNE_VERIFY(later);
    MNE_COMPARE(later->firstSample(), std::uint64_t(100));
    MNE_COMPARE(later->underrun(), std::uint64_t(52));
    out->commit(16);
    auto tail = device->acquire(16, 0ns);
    MNE_VERIFY(tail);
    MNE_COMPARE(tail->firstSample(), std::uint64_t(100));
    MNE_VERIFY(device->release(*tail).ok());

    SampleStreamOptions noOrdinal = o;
    noOrdinal.external.release = {};
    noOrdinal.external.memory = {RingMemoryKind::Device, -1};
    MNE_VERIFY(StreamWriter::create(makeInfo(4), noOrdinal).error() == StreamErrorCode::InvalidBuffer);

    SampleStreamOptions pinned = options(0);
    pinned.external = hostBuffer(kCapacity * 4 * sizeof(std::int32_t));
    pinned.external.memory = {RingMemoryKind::HostPinned, 0};
    auto host = StreamWriter::create(makeInfo(4), pinned);
    MNE_VERIFY(host);
    MNE_VERIFY(host->stream().memory().hostAccessible());
    MNE_COMPARE(StreamWriter::create(makeInfo(4), options(64))->stream().memory(), RingMemoryLocation{});
}

//=============================================================================================================

void TestSampleStream::testGrantDeviceOwnedWrites()
{
    // The card writes granted samples straight into the ring; the host only grants and commits.
    constexpr std::size_t kCapacity = 64;
    SampleStreamOptions o = options(0);
    o.external = hostBuffer(kCapacity * sizeof(std::int32_t));
    std::byte* ring = o.external.data;
    auto writer = StreamWriter::create(makeInfo(1), o);
    MNE_VERIFY(writer);
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    auto lagging = writer->stream().reader(StreamReader::ReadMode::Lossless);
    auto card = [ring](std::uint64_t from, std::uint64_t to) {
        for (std::uint64_t s = from; s < to; ++s) {
            const std::int32_t v = value(s, 0);
            std::memcpy(ring + (s % kCapacity) * sizeof(v), &v, sizeof(v));
        }
    };

    MNE_COMPARE(writer->grant(kCapacity + 1).code(), StreamErrorCode::InvalidParameter);
    MNE_VERIFY(writer->grant(40).ok());
    MNE_VERIFY(writer->grant(24).ok());
    MNE_COMPARE(writer->grant(1).code(), StreamErrorCode::InvalidParameter);
    MNE_VERIFY(writer->grant(0).ok());
    MNE_COMPARE(writer->writePosition(), std::uint64_t(0));

    card(0, 40);
    writer->commit(40);
    MNE_COMPARE(writer->writePosition(), std::uint64_t(40));
    auto first = reader->acquire(40, 0ns);
    MNE_VERIFY(first);
    MNE_VERIFY(matches(*first));
    MNE_VERIFY(reader->release(*first).ok());

    // A commit never passes the granted end.
    card(40, 64);
    writer->commit(100);
    MNE_COMPARE(writer->writePosition(), std::uint64_t(64));
    auto second = reader->acquire(24, 0ns);
    MNE_VERIFY(second);
    MNE_VERIFY(matches(*second));

    // Granting more lets the card overwrite the oldest samples at once: a reader still holding them gets
    // Overrun, and a lagging reader's loss is exact before any new sample is committed.
    MNE_VERIFY(writer->grant(48).ok());
    MNE_COMPARE(reader->release(*second).code(), StreamErrorCode::Overrun);
    auto lag = lagging->acquire(1, 0ns);
    MNE_VERIFY(lag);
    MNE_COMPARE(lag->firstSample(), std::uint64_t(48));
    MNE_COMPARE(lagging->stats().lost, std::uint64_t(48));
    MNE_VERIFY(lagging->release(*lag).ok());

    auto output = StreamWriter::create(makeInfo(1, SampleLayout::Interleaved, StreamDirection::Output), options(64));
    MNE_COMPARE(output->grant(8).code(), StreamErrorCode::WrongDirection);
    MNE_COMPARE(StreamWriter().grant(8).code(), StreamErrorCode::InvalidState);
}

//=============================================================================================================

void TestSampleStream::testDmaEngineSimulation()
{
    // Eight blocks in flight, like a card's notify size. As on a Spectrum card, the driver grants only space the
    // recorder has freed, so the card stalls rather than overwrites; every sample is checked.
    constexpr std::size_t kChannels = 8;
    constexpr std::size_t kCapacity = 8192;
    constexpr std::size_t kBlock = 256;
    constexpr std::size_t kInFlight = 8;
    constexpr std::uint64_t kTotal = 1U << 20;
    SampleStreamOptions o = options(0);
    o.external = hostBuffer(kCapacity * kChannels * sizeof(std::int32_t));
    auto writer = StreamWriter::create(makeInfo(kChannels), o);
    MNE_VERIFY(writer);
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    std::atomic<std::uint64_t> wrong{0};
    std::thread recorder([&] {
        while (true) {
            auto view = reader->acquire(kBlock, 1s);
            if (!view) {
                if (view.error() == StreamErrorCode::EndOfStream) {
                    return;
                }
                continue;
            }
            const bool ok = matches(*view);
            if (reader->release(*view).ok() && !ok) {
                wrong.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });

    DmaEngineSimulator card(o.external.data, kCapacity, kChannels, kBlock);
    g_allocations = 0;
    g_countAllocations = true;
    std::uint64_t granted = 0;
    std::uint64_t committed = 0;
    while (committed < kTotal) {
        const std::uint64_t freed = reader->stats().position + kCapacity;
        while (granted < kTotal && granted - committed < kInFlight * kBlock && granted + kBlock <= freed) {
            if (!writer->grant(kBlock).ok()) {
                break;
            }
            granted += kBlock;
            card.setGrantedEnd(granted);
        }
        const std::uint64_t done = card.written();
        if (done > committed) {
            writer->commit(static_cast<std::size_t>(done - committed));
            committed = done;
        } else {
            std::this_thread::yield();
        }
    }
    g_countAllocations = false;
    writer->finish();
    recorder.join();

    MNE_COMPARE(writer->writePosition(), kTotal);
    MNE_COMPARE(g_allocations.load(), std::size_t(0));
    MNE_COMPARE(wrong.load(), std::uint64_t(0));
    const StreamReaderStats stats = reader->stats();
    MNE_COMPARE(stats.lost, std::uint64_t(0));
    MNE_COMPARE(stats.delivered, kTotal);
}

//=============================================================================================================

void TestSampleStream::testRingPlacement()
{
    auto ringStart = [](StreamWriter& writer) -> std::byte* {
        auto view = writer.beginWrite(1);
        return view ? view->part(0).data : nullptr;
    };
    auto addressOf = [&ringStart](StreamWriter& writer) {
        std::byte* start = ringStart(writer);
        return start != nullptr ? reinterpret_cast<std::uintptr_t>(start) : std::uintptr_t(1);
    };

    SampleStreamOptions gpuPages = options(1024);
    gpuPages.alignment = 65536;
    auto aligned = StreamWriter::create(makeInfo(4), gpuPages);
    MNE_VERIFY(aligned);
    MNE_COMPARE(addressOf(*aligned) % 65536, std::uintptr_t(0));
    for (const std::size_t bad : {std::size_t(0), std::size_t(3), std::size_t(32)}) {
        SampleStreamOptions invalid = options(64);
        invalid.alignment = bad;
        MNE_VERIFY(StreamWriter::create(makeInfo(4), invalid).error() == StreamErrorCode::InvalidParameter);
    }
    SampleStreamOptions misaligned = options(0);
    misaligned.alignment = 65536;
    ExternalRingBuffer buffer = hostBuffer(65536 * 2, 65536);
    misaligned.external.data = buffer.data + 4096;
    misaligned.external.bytes = 4096;
    MNE_VERIFY(StreamWriter::create(makeInfo(4), misaligned).error() == StreamErrorCode::InvalidBuffer);
    buffer.release();

    SampleStreamOptions huge = options(1U << 18);
    huge.hugePages = true;
    auto large = StreamWriter::create(makeInfo(4), huge);
    MNE_VERIFY(large);
    MNE_COMPARE(addressOf(*large) % (std::uintptr_t(2) << 20), std::uintptr_t(0));
#if defined(__linux__)
    // Transparent huge pages can be disabled ("never"); then madvise fails and the ring says so.
    std::FILE* thp = std::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
    std::array<char, 128> mode{};
    const bool thpOff = thp != nullptr && std::fgets(mode.data(), mode.size(), thp) != nullptr &&
        std::strstr(mode.data(), "[never]") != nullptr;
    if (thp != nullptr) {
        std::fclose(thp);
    }
    MNE_COMPARE(large->stream().stats().hugePages, !thpOff);
#else
    MNE_VERIFY(!large->stream().stats().hugePages);
#endif

    SampleStreamOptions local = options(1024);
    local.numaNode = 0;
    auto bound = StreamWriter::create(makeInfo(4), local);
    MNE_VERIFY(bound);
#if defined(__linux__) || defined(_WIN32)
    MNE_COMPARE(bound->stream().stats().numaNode, 0);
#else
    MNE_COMPARE(bound->stream().stats().numaNode, -1);
#endif
#if defined(__linux__)
    int node = -1;
    void* address = ringStart(*bound);
    MNE_COMPARE(syscall(SYS_get_mempolicy, &node, nullptr, 0UL, address, 3UL), 0L); // MPOL_F_NODE | MPOL_F_ADDR
    MNE_COMPARE(node, 0);
#endif
    SampleStreamOptions missing = options(1024);
    missing.numaNode = 4000;
    auto unbound = StreamWriter::create(makeInfo(4), missing);
    MNE_VERIFY(unbound);
    MNE_COMPARE(unbound->stream().stats().numaNode, -1);
    MNE_VERIFY(produce(*unbound, 8));

    SampleStreamOptions locked = options(64);
    locked.lockMemory = true;
    auto pinned = StreamWriter::create(makeInfo(2), locked);
    MNE_VERIFY(pinned);
#if !defined(_WIN32)
    // One page fits every default RLIMIT_MEMLOCK; the ring reports what the kernel granted.
    void* probe = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    const bool lockable = probe != MAP_FAILED && mlock(probe, 4096) == 0;
    if (probe != MAP_FAILED) {
        munmap(probe, 4096);
    }
    MNE_COMPARE(pinned->stream().stats().memoryLocked, lockable);
#else
    MNE_VERIFY(pinned->stream().stats().memoryLocked);
#endif
}

//=============================================================================================================

void TestSampleStream::testMirroredRingSinglePart()
{
    // 4096 frames of 16 bytes = 64 KiB, a multiple of every page size and of the Windows mapping granularity.
    constexpr std::size_t kCapacity = 4096;
    auto writer = StreamWriter::create(makeInfo(4), options(kCapacity));
    MNE_VERIFY(writer);
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
    MNE_VERIFY(writer->stream().stats().mirrored);
#endif
    if (!writer->stream().stats().mirrored) {
        MNE_SKIP("no mirror mapping on this platform");
    }
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    auto start = writer->beginWrite(kCapacity - 100);
    MNE_VERIFY(start);
    std::byte* const ringStart = start->part(0).data;
    fill(*start);
    writer->commit(kCapacity - 100);
    auto head = reader->acquire(kCapacity - 100, 0ns);
    MNE_VERIFY(head);
    MNE_VERIFY(reader->release(*head).ok());

    // A block across the end of the ring is one contiguous part, written and read through the mirror.
    auto across = writer->beginWrite(300);
    MNE_VERIFY(across);
    MNE_COMPARE(across->partCount(), std::size_t(1));
    MNE_COMPARE(across->part(0).samples, std::size_t(300));
    fill(*across);
    writer->commit(300);
    auto view = reader->acquire(300, 0ns);
    MNE_VERIFY(view);
    MNE_COMPARE(view->partCount(), std::size_t(1));
    MNE_VERIFY(matches(*view));
    MNE_VERIFY(reader->release(*view).ok());

    // The mirror is the same memory: sample kCapacity, written past the end, sits at the start of the ring.
    std::int32_t wrapped = 0;
    std::memcpy(&wrapped, ringStart + 2 * sizeof(std::int32_t), sizeof(wrapped));
    MNE_COMPARE(wrapped, value(kCapacity, 2));

    SampleStreamOptions unmirrored = options(kCapacity);
    unmirrored.mirror = false;
    auto plain = StreamWriter::create(makeInfo(4), unmirrored);
    MNE_VERIFY(!plain->stream().stats().mirrored);
    SampleStreamOptions planar = options(kCapacity);
    auto rows = StreamWriter::create(makeInfo(4, SampleLayout::Planar), planar);
    MNE_VERIFY(!rows->stream().stats().mirrored);
    SampleStreamOptions huge = options(kCapacity);
    huge.hugePages = true;
    MNE_VERIFY(!StreamWriter::create(makeInfo(4), huge)->stream().stats().mirrored);
    MNE_VERIFY(!StreamWriter::create(makeInfo(4), options(64))->stream().stats().mirrored);
}

//=============================================================================================================

MNE_TEST_MAIN(TestSampleStream, MNE_TEST(testCreateValidation), MNE_TEST(testCheckedRingSizes), MNE_TEST_DATA(testLosslessRoundTrip), MNE_TEST_DATA(testWrapAroundTwoParts), MNE_TEST(testExactLossUnderStall), MNE_TEST(testOverrunWhileHeld), MNE_TEST(testInputBackpressure), MNE_TEST(testLatestSkips), MNE_TEST(testStartPositions), MNE_TEST(testTimeoutAndEndOfStream), MNE_TEST(testFinishWakesBlockedReader), MNE_TEST(testLowLatencySpinWake), MNE_TEST(testReaderSlotsAndMisuse), MNE_TEST(testManyConcurrentReaders), MNE_TEST(testSlowReaderLossAccounting), MNE_TEST_DATA(testNoSilentLossOrCorruption), MNE_TEST(testNoAllocationsOrLocksPerBlock), MNE_TEST(testAdoptExternalBuffer), MNE_TEST(testEvents), MNE_TEST(testSegmentedComplexStream), MNE_TEST(testClockAndTimebasePublished), MNE_TEST(testInfoVersioning), MNE_TEST(testOutputWriterWaitsForDevice), MNE_TEST(testOutputUnderrun), MNE_TEST(testOutputScheduledWrite), MNE_TEST(testScheduledWriteAfterLongIdle), MNE_TEST(testCommitOverPlayedFillIsDropped), MNE_TEST(testOutputMonitorAndEvents), MNE_TEST(testWriterHandles), MNE_TEST(testInvalidHandles), MNE_TEST(testExternalPlanarBuffer), MNE_TEST(testDefaultCapacityLimitAndMemoryLock), MNE_TEST(testHoldLastUnderrunFill), MNE_TEST(testPersonOutputsUnderrunToZeroByDefault), MNE_TEST(testOutputDeviceGoneAndLimits), MNE_TEST(testRecordOrdering), MNE_TEST(testInfoVersionLimit), MNE_TEST(testViewHelpers), MNE_TEST(testDeviceMemoryNeverTouched), MNE_TEST(testGrantDeviceOwnedWrites), MNE_TEST(testDmaEngineSimulation), MNE_TEST(testRingPlacement), MNE_TEST(testMirroredRingSinglePart))
