//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2022-2026 MNE-CPP Authors
 *
 * @file     test_base_circular_buffer.cpp
 * @author   Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    0.1.9
 * @date     August, 2022
 * @brief    Tests the bounded blocking queue mne::CircularBuffer.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/circular_buffer.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <chrono>
#include <thread>
#include <type_traits>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

//=============================================================================================================
/**
 * @brief Tests mne::CircularBuffer.
 */
class TestCircularBuffer
{
public:
    void testIsNotCopyable();
    void testPushPopInFifoOrder();
    void testCapacityAndSize();
    void testFullAndEmptyTimeOut();
    void testClear();
    void testMovesMatrices();
    void testBlocksUntilTheOtherThreadMoves();
};

//=============================================================================================================

void TestCircularBuffer::testIsNotCopyable()
{
    static_assert(!std::is_copy_constructible_v<CircularBuffer<int>>);
    static_assert(!std::is_copy_assignable_v<CircularBuffer<int>>);
}

//=============================================================================================================

void TestCircularBuffer::testPushPopInFifoOrder()
{
    CircularBuffer<int> buffer(10);
    const std::array<int, 3> block{1, 2, 3};

    MNE_VERIFY(buffer.push(5));
    MNE_VERIFY(buffer.push(block));

    int value = 0;
    for (const int expected : {5, 1, 2, 3}) {
        MNE_VERIFY(buffer.pop(value));
        MNE_COMPARE(value, expected);
    }
}

//=============================================================================================================

void TestCircularBuffer::testCapacityAndSize()
{
    CircularBuffer<int> buffer(5);
    MNE_COMPARE(buffer.capacity(), std::size_t(5));
    MNE_COMPARE(buffer.size(), std::size_t(0));

    buffer.push(1);
    buffer.push(2);
    MNE_COMPARE(buffer.size(), std::size_t(2));

    int value = 0;
    buffer.pop(value);
    MNE_COMPARE(buffer.size(), std::size_t(1));
}

//=============================================================================================================

void TestCircularBuffer::testFullAndEmptyTimeOut()
{
    CircularBuffer<int> buffer(2, 10ms);
    int value = 0;
    MNE_VERIFY(!buffer.pop(value));

    MNE_VERIFY(buffer.push(5));
    MNE_VERIFY(buffer.push(10));
    MNE_VERIFY(!buffer.push(15));
    MNE_VERIFY(!buffer.push(std::array<int, 1>{15}));
    MNE_COMPARE(buffer.size(), std::size_t(2));
}

//=============================================================================================================

void TestCircularBuffer::testClear()
{
    CircularBuffer<int> buffer(2, 10ms);
    buffer.push(5);
    buffer.push(10);
    buffer.clear();

    int value = 0;
    MNE_VERIFY(!buffer.pop(value));
    MNE_VERIFY(buffer.push(20));
    MNE_VERIFY(buffer.pop(value));
    MNE_COMPARE(value, 20);
}

//=============================================================================================================

void TestCircularBuffer::testMovesMatrices()
{
    CircularBuffer<Eigen::MatrixXd> buffer(3);
    Eigen::MatrixXd a(2, 2);
    a << 1, 2, 3, 4;

    MNE_VERIFY(buffer.push(Eigen::MatrixXd(a)));
    Eigen::MatrixXd b;
    MNE_VERIFY(buffer.pop(b));
    MNE_VERIFY(b.isApprox(a));

    // A push that times out leaves the element it was given, so the caller can retry it
    CircularBuffer<Eigen::MatrixXd> full(1, 10ms);
    MNE_VERIFY(full.push(Eigen::MatrixXd(a)));
    Eigen::MatrixXd retry = a;
    MNE_VERIFY(!full.push(std::move(retry)));
    MNE_VERIFY(retry.isApprox(a)); // NOLINT(bugprone-use-after-move,clang-analyzer-cplusplus.Move): a timed-out push does not move
}

//=============================================================================================================

void TestCircularBuffer::testBlocksUntilTheOtherThreadMoves()
{
    CircularBuffer<int> buffer(1, 5s);
    MNE_VERIFY(buffer.push(1));

    std::thread consumer([&buffer] {
        std::this_thread::sleep_for(20ms);
        int value = 0;
        buffer.pop(value);
    });
    // Waits for the consumer to free the only slot rather than failing.
    MNE_VERIFY(buffer.push(2));
    consumer.join();

    int value = 0;
    MNE_VERIFY(buffer.pop(value));
    MNE_COMPARE(value, 2);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestCircularBuffer, MNE_TEST(testIsNotCopyable), MNE_TEST(testPushPopInFifoOrder), MNE_TEST(testCapacityAndSize), MNE_TEST(testFullAndEmptyTimeOut), MNE_TEST(testClear), MNE_TEST(testMovesMatrices), MNE_TEST(testBlocksUntilTheOtherThreadMoves))
