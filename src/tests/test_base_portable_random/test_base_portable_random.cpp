//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_base_portable_random.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests that the portable random functions give the same values on every platform for a seed.
 *
 * The expected values are those of the definitions in portable_random.h; they were computed with libc++ (clang,
 * macOS) and libstdc++ (GCC 15) alike, whose std::uniform_int_distribution and std::shuffle differ for the same
 * engine. The CI runs the test with libstdc++ (Linux), libc++ (macOS) and the MSVC library (Windows).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/portable_random.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace
{


void test_index()
{
    std::mt19937 engine(12345u);
    for (const std::uint64_t expected : {90, 81, 85, 53, 84, 37, 10, 58}) {
        MNE_CHECK(mne::random_index(engine, 100) == expected);
    }
    // Counts beyond 32 bits take 64-bit words of the 32-bit engine
    std::mt19937 wide(9u);
    for (const std::uint64_t expected : {1453956513ull, 5344845759ull, 3299006710ull}) {
        MNE_CHECK(mne::random_index(wide, (std::uint64_t{1} << 33) + 5) == expected);
    }
    std::mt19937_64 engine64(5u);
    for (const std::uint64_t expected : {645836755ull, 815608132ull, 661633939ull, 580809262ull}) {
        MNE_CHECK(mne::random_index(engine64, 1000000007ull) == expected);
    }
    // Every index of a small range comes up about equally often
    std::array<int, 3> counts{};
    std::mt19937 even(1u);
    for (int i = 0; i < 30000; ++i) {
        ++counts[static_cast<std::size_t>(mne::random_index(even, 3))];
    }
    for (const int count : counts) {
        MNE_CHECK(std::abs(count - 10000) < 300);
    }
    MNE_CHECK(mne::random_index(even, 1) == 0);
}

void test_uniform_and_normal()
{
    std::mt19937 engine(1u);
    for (const double expected : {0x1.ab07d097fd1ep-2, 0x1.70ce5f19dd782p-1, 0x1.dfbfc8333p-14}) {
        MNE_CHECK(mne::random_uniform(engine) == expected);
    }
    std::mt19937 range(1u);
    MNE_CHECK(mne::random_uniform(range, -2.0, 2.0) == -2.0 + 4.0 * 0x1.ab07d097fd1ep-2);
    // Box-Muller with the C library's log and cos: equal up to their last bits
    std::mt19937 normal(3u);
    for (const double expected : {-0.32886502017558072, -0.82725667363021205, 1.6808342875010374}) {
        MNE_CHECK(std::abs(mne::random_normal(normal) - expected) < 1e-14);
    }
}

void test_shuffle()
{
    std::mt19937 engine(7u);
    std::vector<int> values(10);
    std::iota(values.begin(), values.end(), 0);
    mne::portable_shuffle(values.begin(), values.end(), engine);
    MNE_CHECK((values == std::vector<int>{9, 0, 8, 3, 2, 6, 7, 1, 4, 5}));
}

} // namespace

/** The checks above as the functions of a suite of the test framework (TASK 26). */
class TestBasePortableRandom
{
public:
    void index()
    {
        test_index();
    }

    void uniformAndNormal()
    {
        test_uniform_and_normal();
    }

    void shuffle()
    {
        test_shuffle();
    }
};

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestBasePortableRandom, MNE_TEST(index), MNE_TEST(uniformAndNormal), MNE_TEST(shuffle))
