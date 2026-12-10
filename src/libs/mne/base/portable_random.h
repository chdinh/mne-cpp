//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     portable_random.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Random indices, uniform and normal values and shuffles that are the same on every platform for a
 *           seeded engine.
 *
 * The engines of the standard header random (std::mt19937, std::mt19937_64) produce the same numbers everywhere, but the
 * distributions (std::uniform_int_distribution, std::normal_distribution, ...) and std::shuffle are
 * implementation-defined: libc++ (macOS), libstdc++ (Linux) and the MSVC library turn the same engine output into
 * different values. A seeded computation that uses them, e.g. the starting centroids of k-means, gives another
 * result on each platform. These functions define the mapping themselves.
 */

#ifndef BASE_PORTABLE_RANDOM_H
#define BASE_PORTABLE_RANDOM_H

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numbers>
#include <utility>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

namespace detail
{

/** Whether an engine returns every value of 32 or of 64 bits, as std::mt19937 and std::mt19937_64 do. */
template<typename Engine>
constexpr bool full_width_engine = Engine::min() == 0 &&
    (static_cast<std::uint64_t>(Engine::max()) == 0xFFFFFFFFull || static_cast<std::uint64_t>(Engine::max()) == std::numeric_limits<std::uint64_t>::max());

/**
 * @param[in, out] engine   A std::mt19937 or std::mt19937_64.
 *
 * @return 64 random bits: one draw of a 64-bit engine, or two of a 32-bit one, the first in the high bits.
 */
template<typename Engine>
std::uint64_t random_word(Engine& engine)
{
    static_assert(full_width_engine<Engine>, "the engine must return full 32- or 64-bit words, as std::mt19937 and std::mt19937_64");
    if constexpr (static_cast<std::uint64_t>(Engine::max()) == 0xFFFFFFFFull) {
        const std::uint64_t high = static_cast<std::uint64_t>(engine());
        return (high << 32) | static_cast<std::uint64_t>(engine());
    } else {
        return static_cast<std::uint64_t>(engine());
    }
}

} // namespace detail

//=============================================================================================================
/**
 * A uniformly distributed index in [0, count), the same on every platform for the same engine state: rejection of
 * the draws beyond the largest multiple of count, then the remainder. A 32-bit engine draws one word per try when
 * count fits into 32 bits.
 *
 * @param[in, out] engine   A seeded std::mt19937 or std::mt19937_64.
 * @param[in] count         Number of indices, at least 1.
 *
 * @return The index.
 *
 * @since 3.0.0
 */
template<typename Engine>
std::uint64_t random_index(Engine& engine, std::uint64_t count)
{
    static_assert(detail::full_width_engine<Engine>, "the engine must return full 32- or 64-bit words, as std::mt19937 and std::mt19937_64");
    if (count <= 1) {
        return 0;
    }
    if constexpr (static_cast<std::uint64_t>(Engine::max()) == 0xFFFFFFFFull) {
        if (count <= 0xFFFFFFFFull) {
            // The values from limit on would make the low indices more likely
            const std::uint64_t limit = (std::uint64_t{1} << 32) - ((std::uint64_t{1} << 32) % count);
            std::uint64_t value = 0;
            do {
                value = static_cast<std::uint64_t>(engine());
            } while (value >= limit);
            return value % count;
        }
    }
    const std::uint64_t limit = std::numeric_limits<std::uint64_t>::max() - (std::numeric_limits<std::uint64_t>::max() % count + 1) % count;
    std::uint64_t value = 0;
    do {
        value = detail::random_word(engine);
    } while (value > limit);
    return value % count;
}

//=============================================================================================================
/**
 * A uniformly distributed value in [low, high): 53 random bits of a 64-bit word scaled to [0, 1).
 *
 * @param[in, out] engine   A seeded std::mt19937 or std::mt19937_64.
 * @param[in] low           Lower bound.
 * @param[in] high          Upper bound.
 *
 * @return The value.
 *
 * @since 3.0.0
 */
template<typename Engine>
double random_uniform(Engine& engine, double low = 0.0, double high = 1.0)
{
    const double unit = static_cast<double>(detail::random_word(engine) >> 11) * 0x1.0p-53;
    return low + (high - low) * unit;
}

//=============================================================================================================
/**
 * A normally distributed value (Box-Muller, one value per call). Equal on every platform up to the last bit of
 * the C library's log and cos.
 *
 * @param[in, out] engine   A seeded std::mt19937 or std::mt19937_64.
 * @param[in] mean          Mean.
 * @param[in] sd            Standard deviation.
 *
 * @return The value.
 *
 * @since 3.0.0
 */
template<typename Engine>
double random_normal(Engine& engine, double mean = 0.0, double sd = 1.0)
{
    // In (0, 1], so that the logarithm is finite
    const double u1 = 1.0 - random_uniform(engine);
    const double u2 = random_uniform(engine);
    return mean + sd * std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2);
}

//=============================================================================================================
/**
 * Shuffles a range (Fisher-Yates from the back, with random_index()), the same on every platform.
 *
 * @param[in] first         Begin of the range.
 * @param[in] last          End of the range.
 * @param[in, out] engine   A seeded std::mt19937 or std::mt19937_64.
 *
 * @since 3.0.0
 */
template<typename RandomIt, typename Engine>
void portable_shuffle(RandomIt first, RandomIt last, Engine& engine)
{
    using std::swap;
    const auto count = static_cast<std::uint64_t>(std::distance(first, last));
    for (std::uint64_t i = count; i > 1; --i) {
        const std::uint64_t j = random_index(engine, i);
        swap(first[static_cast<std::ptrdiff_t>(i - 1)], first[static_cast<std::ptrdiff_t>(j)]);
    }
}

} // namespace mne

#endif // BASE_PORTABLE_RANDOM_H
