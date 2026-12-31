//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     tmsi_sdk_stub.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Scripted Windows TMSi SDK exports for the native driver test, with no device I/O.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <windows.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace
{
int scenario = 0;
bool session = false;
bool opened = false;
bool streaming = false;
bool impedance = false;
bool listHeld = false;
bool formatHeld = false;
bool failed = false;
char usb[] = "usb:test-only";
char* list[] = {usb};
constexpr std::size_t stride = 208;
alignas(ULONG) std::array<std::byte, stride * 3> format{};

template<typename T>
void field(std::size_t channel, std::size_t offset, const T& value)
{
    std::memcpy(format.data() + channel * stride + offset, &value, sizeof(value));
}
} // namespace

#define SDK extern "C" __declspec(dllexport)

SDK int __stdcall test_state(int next)
{
    if (next >= 0)
        scenario = next;
    return session || opened || streaming || impedance || listHeld || formatHeld || failed;
}

SDK HANDLE __stdcall LibraryInit(int connection, int* error)
{
    failed |= session || connection != 3;
    session = true;
    *error = 0;
    return &session;
}

SDK int __stdcall LibraryExit(HANDLE handle)
{
    failed |= handle != &session || !session || opened || listHeld || formatHeld;
    session = false;
    return 0;
}

SDK char** __stdcall GetDeviceList(HANDLE, int* count)
{
    listHeld = true;
    *count = scenario == 1 ? 0 : 1;
    return list;
}

SDK void __stdcall FreeDeviceList(HANDLE handle, int count, char** names)
{
    failed |= handle != &session || !listHeld || names != list || count != (scenario == 1 ? 0 : 1);
    listHeld = false;
}

SDK BOOLEAN __stdcall Open(HANDLE, const char* locator)
{
    opened = listHeld && locator == usb && scenario != 2;
    return opened;
}

SDK BOOL __stdcall Close(HANDLE)
{
    failed |= !opened || streaming || formatHeld;
    opened = false;
    return TRUE;
}

SDK BOOLEAN __stdcall GetFrontEndInfo(HANDLE, void*)
{
    return FALSE;
}

SDK void* __stdcall GetSignalFormat(HANDLE, char*)
{
    // Construct the SDK's binary layout independently of the driver's C declarations.
    format.fill(std::byte{});
    for (std::size_t i = 0; i < 3; ++i) {
        field(i, 0, static_cast<ULONG>(scenario == 3 && i == 0 ? 1 : stride));
        field(i, 4, 3UL);
        field(i, 8, i == 0 ? 1UL : i == 1 ? 4UL
                                          : 3UL);
        field(i, 16, 1UL);
        field(i, 20, 2UL); // The original ADC width does not change the 32-bit transfer words.
        field(i, 24, scenario == 4 && i == 2 ? std::numeric_limits<float>::quiet_NaN() : 0.25f);
        field(i, 28, -0.5f);
        field(i, 32, i == 1 ? 8UL : 1UL);
        field(i, 36, -6L);
    }
    field(0, 40, L"Cz");
    field(0, 124, L"Refa");
    field(0, 204, 123UL);
    formatHeld = true;
    return format.data();
}

SDK BOOL __stdcall Free(void* memory)
{
    failed |= !formatHeld || memory != format.data();
    formatHeld = false;
    return TRUE;
}

SDK BOOLEAN __stdcall SetSignalBuffer(HANDLE, PULONG rate, PULONG capacity)
{
    failed |= *rate != 1000126 || *capacity != 0xFFFFFFFFUL;
    *rate = 1024250;
    return TRUE;
}

SDK BOOLEAN __stdcall SetMeasuringMode(HANDLE, ULONG mode, int limit)
{
    failed |= streaming || (mode != 0 && mode != 3) || limit != (mode == 3 ? 1 : 0);
    impedance = mode == 3;
    return TRUE;
}

SDK BOOLEAN __stdcall SetRefCalculation(HANDLE, int average)
{
    return average == 1;
}

SDK BOOLEAN __stdcall Start(HANDLE)
{
    streaming = opened;
    return streaming;
}

SDK BOOLEAN __stdcall Stop(HANDLE)
{
    streaming = false;
    return TRUE;
}

SDK LONG __stdcall GetSamples(HANDLE, PULONG data, ULONG bytes)
{
    const std::int32_t values[] = {impedance ? 4380 : -18, 7, 42, 30, 0, -17};
    if (!streaming || bytes < sizeof(values) || scenario == 5)
        return -1;
    std::memcpy(data, values, sizeof(values));
    return sizeof(values);
}

SDK int __stdcall GetErrorCode(HANDLE)
{
    return 731;
}
