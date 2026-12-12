//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_fiff_byte_swap.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     March, 2026
 * @brief    Tests for FIFF byte-swap utility functions.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/log.h>
#include <mne/io/fiff/fiff_byte_swap.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
/**
 * @brief Tests for byte-swap functions in fiff_byte_swap.h.
 */
class TestFiffByteSwap
{
public:
    TestFiffByteSwap();

public:
    void initTestCase();

    // swap_short
    void testSwapShortIdentity();
    void testSwapShortKnown();
    void testSwapShortNeg();

    // swap_int
    void testSwapIntIdentity();
    void testSwapIntKnown();
    void testSwapIntNeg();

    // swap_intp
    void testSwapIntpIdentity();
    void testSwapIntpKnown();

    // swap_long
    void testSwapLongIdentity();
    void testSwapLongKnown();

    // swap_longp
    void testSwapLongpIdentity();
    void testSwapLongpKnown();

    // swap_float
    void testSwapFloatIdentity();
    void testSwapFloatKnown();

    // swap_floatp
    void testSwapFloatpIdentity();
    void testSwapFloatpKnown();

    // swap_doublep
    void testSwapDoublepIdentity();
    void testSwapDoublepKnown();

    void cleanupTestCase();
};

//=============================================================================================================

TestFiffByteSwap::TestFiffByteSwap()
{
}

//=============================================================================================================

void TestFiffByteSwap::initTestCase()
{
}

//=============================================================================================================
// swap_short tests
//=============================================================================================================

void TestFiffByteSwap::testSwapShortIdentity()
{
    std::int16_t val = 0x0102;
    MNE_COMPARE(swap_short(swap_short(val)), val);
}

void TestFiffByteSwap::testSwapShortKnown()
{
    std::int16_t val = 0x0102;
    std::int16_t swapped = swap_short(val);
    MNE_COMPARE(swapped, static_cast<std::int16_t>(0x0201));
}

void TestFiffByteSwap::testSwapShortNeg()
{
    std::int16_t val = -1;
    MNE_COMPARE(swap_short(val), static_cast<std::int16_t>(-1));
}

//=============================================================================================================
// swap_int tests
//=============================================================================================================

void TestFiffByteSwap::testSwapIntIdentity()
{
    std::int32_t val = 0x01020304;
    MNE_COMPARE(swap_int(swap_int(val)), val);
}

void TestFiffByteSwap::testSwapIntKnown()
{
    std::int32_t val = 0x01020304;
    std::int32_t swapped = swap_int(val);
    MNE_COMPARE(swapped, static_cast<std::int32_t>(0x04030201));
}

void TestFiffByteSwap::testSwapIntNeg()
{
    std::int32_t val = -1;
    MNE_COMPARE(swap_int(val), static_cast<std::int32_t>(-1));
}

//=============================================================================================================
// swap_intp tests
//=============================================================================================================

void TestFiffByteSwap::testSwapIntpIdentity()
{
    std::int32_t val = 0x01020304;
    std::int32_t copy = val;
    swap_intp(&copy);
    swap_intp(&copy);
    MNE_COMPARE(copy, val);
}

void TestFiffByteSwap::testSwapIntpKnown()
{
    std::int32_t val = 0x01020304;
    swap_intp(&val);
    MNE_COMPARE(val, static_cast<std::int32_t>(0x04030201));
}

//=============================================================================================================
// swap_long tests
//=============================================================================================================

void TestFiffByteSwap::testSwapLongIdentity()
{
    std::int64_t val = INT64_C(0x0102030405060708);
    MNE_COMPARE(swap_long(swap_long(val)), val);
}

void TestFiffByteSwap::testSwapLongKnown()
{
    std::int64_t val = INT64_C(0x0102030405060708);
    std::int64_t swapped = swap_long(val);
    MNE_COMPARE(swapped, INT64_C(0x0807060504030201));
}

//=============================================================================================================
// swap_longp tests
//=============================================================================================================

void TestFiffByteSwap::testSwapLongpIdentity()
{
    std::int64_t val = INT64_C(0x0102030405060708);
    std::int64_t copy = val;
    swap_longp(&copy);
    swap_longp(&copy);
    MNE_COMPARE(copy, val);
}

void TestFiffByteSwap::testSwapLongpKnown()
{
    std::int64_t val = INT64_C(0x0102030405060708);
    swap_longp(&val);
    MNE_COMPARE(val, INT64_C(0x0807060504030201));
}

//=============================================================================================================
// swap_float tests
//=============================================================================================================

void TestFiffByteSwap::testSwapFloatIdentity()
{
    float val = 3.14f;
    MNE_COMPARE(swap_float(swap_float(val)), val);
}

void TestFiffByteSwap::testSwapFloatKnown()
{
    float val = 1.0f;
    float swapped = swap_float(val);
    // swap_float(swap_float(x)) == x, and swapped != val for non-palindrome byte patterns
    MNE_VERIFY(swapped != val);
    MNE_COMPARE(swap_float(swapped), val);
}

//=============================================================================================================
// swap_floatp tests
//=============================================================================================================

void TestFiffByteSwap::testSwapFloatpIdentity()
{
    float val = 2.71828f;
    float copy = val;
    swap_floatp(&copy);
    swap_floatp(&copy);
    MNE_COMPARE(copy, val);
}

void TestFiffByteSwap::testSwapFloatpKnown()
{
    float val = 1.0f;
    float copy = val;
    swap_floatp(&copy);
    MNE_VERIFY(copy != val);
    swap_floatp(&copy);
    MNE_COMPARE(copy, val);
}

//=============================================================================================================
// swap_doublep tests
//=============================================================================================================

void TestFiffByteSwap::testSwapDoublepIdentity()
{
    double val = 3.141592653589793;
    double copy = val;
    swap_doublep(&copy);
    swap_doublep(&copy);
    MNE_COMPARE(copy, val);
}

void TestFiffByteSwap::testSwapDoublepKnown()
{
    double val = 1.0;
    double copy = val;
    swap_doublep(&copy);
    MNE_VERIFY(copy != val);
    swap_doublep(&copy);
    MNE_COMPARE(copy, val);
}

//=============================================================================================================

void TestFiffByteSwap::cleanupTestCase()
{
    Log::info("TestFiffByteSwap: All tests completed");
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestFiffByteSwap, MNE_TEST(testSwapShortIdentity), MNE_TEST(testSwapShortKnown), MNE_TEST(testSwapShortNeg), MNE_TEST(testSwapIntIdentity), MNE_TEST(testSwapIntKnown), MNE_TEST(testSwapIntNeg), MNE_TEST(testSwapIntpIdentity), MNE_TEST(testSwapIntpKnown), MNE_TEST(testSwapLongIdentity), MNE_TEST(testSwapLongKnown), MNE_TEST(testSwapLongpIdentity), MNE_TEST(testSwapLongpKnown), MNE_TEST(testSwapFloatIdentity), MNE_TEST(testSwapFloatKnown), MNE_TEST(testSwapFloatpIdentity), MNE_TEST(testSwapFloatpKnown), MNE_TEST(testSwapDoublepIdentity), MNE_TEST(testSwapDoublepKnown))
