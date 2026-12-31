//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     acq_allocations.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Count replaceable C++ allocations across benchmark threads during a measured interval.
 *
 * Include in exactly one translation unit. This measures calls resolved to this executable's operator new,
 * including its statically linked backends. Shared libraries can bind to a different allocator. Calls to
 * malloc and custom allocators are outside the measurement.
 */

#ifndef MNE_ACQ_BENCH_ACQ_ALLOCATIONS_H
#define MNE_ACQ_BENCH_ACQ_ALLOCATIONS_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#if defined(_WIN32)
#include <malloc.h>
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

namespace acqbench
{

inline std::atomic<bool> counting{false};
inline std::atomic<std::uint64_t> allocations{0};

inline void note_allocation() noexcept
{
    if (counting.load(std::memory_order_relaxed))
        allocations.fetch_add(1, std::memory_order_relaxed);
}

/** Counts allocations by all threads from construction to stop(). @since 3.0.0 */
class AllocationScope
{
public:
    AllocationScope()
    {
        allocations.store(0);
        counting.store(true);
    }
    ~AllocationScope()
    {
        stop();
    }
    AllocationScope(const AllocationScope&) = delete;
    AllocationScope& operator=(const AllocationScope&) = delete;

    std::uint64_t stop() noexcept
    {
        counting.store(false);
        return allocations.load();
    }
};

inline void free_aligned(void* pointer) noexcept
{
#if defined(_WIN32)
    _aligned_free(pointer);
#else
    std::free(pointer);
#endif
}

} // namespace acqbench

void* operator new(std::size_t size)
{
    acqbench::note_allocation();
    if (void* pointer = std::malloc(size == 0 ? 1 : size))
        return pointer;
    throw std::bad_alloc();
}

void* operator new(std::size_t size, std::align_val_t align)
{
    acqbench::note_allocation();
    const auto alignment = static_cast<std::size_t>(align);
    size = size == 0 ? 1 : size;
#if defined(_WIN32)
    if (void* pointer = _aligned_malloc(size, alignment))
        return pointer;
#else
    void* pointer = nullptr;
    if (posix_memalign(&pointer, alignment < sizeof(void*) ? sizeof(void*) : alignment, size) == 0)
        return pointer;
#endif
    throw std::bad_alloc();
}

void* operator new[](std::size_t size)
{
    return ::operator new(size);
}

void* operator new[](std::size_t size, std::align_val_t align)
{
    return ::operator new(size, align);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void operator delete(void* pointer) noexcept
{
    std::free(pointer);
}
void operator delete[](void* pointer) noexcept
{
    std::free(pointer);
}
void operator delete(void* pointer, std::size_t) noexcept
{
    std::free(pointer);
}
void operator delete[](void* pointer, std::size_t) noexcept
{
    std::free(pointer);
}
void operator delete(void* pointer, std::align_val_t) noexcept
{
    acqbench::free_aligned(pointer);
}
void operator delete[](void* pointer, std::align_val_t) noexcept
{
    acqbench::free_aligned(pointer);
}
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept
{
    acqbench::free_aligned(pointer);
}
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept
{
    acqbench::free_aligned(pointer);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#endif // MNE_ACQ_BENCH_ACQ_ALLOCATIONS_H
