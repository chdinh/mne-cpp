//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     gusbamp_sdk_stub.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Exercise Windows g.USBamp transfers with overlapped file reads, without hardware.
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
#include <string>

namespace
{
std::wstring path;
HANDLE master = nullptr;
HANDLE slave = nullptr;
bool runningA = false;
bool runningB = false;
int scenario = 0;

HANDLE open_file(HANDLE& slot)
{
    if (slot)
        return nullptr;
    auto handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        return nullptr;
    slot = handle;
    return handle;
}

struct ChannelFlags
{
    BYTE flags[16];
};
} // namespace

#define SDK extern "C" __declspec(dllexport)

SDK int __stdcall test_config(const wchar_t* file, int mode)
{
    if (master || slave || runningA || runningB)
        return -1;
    path = file;
    scenario = mode;
    return 0;
}

SDK HANDLE __stdcall GT_OpenDevice(int port)
{
    return port == 3 ? open_file(master) : nullptr;
}

SDK HANDLE __stdcall GT_OpenDeviceEx(char* serial)
{
    if (std::strcmp(serial, "UB-A") == 0)
        return open_file(master);
    if (std::strcmp(serial, "UB-B") == 0)
        return open_file(slave);
    return nullptr;
}

SDK BOOL __stdcall GT_GetSerial(HANDLE, char* serial, UINT size)
{
    if (size < 5)
        return FALSE;
    if (scenario == 1)
        std::memset(serial, 'X', size);
    else
        std::memcpy(serial, "UB-A", 5);
    return TRUE;
}

SDK BOOL __stdcall GT_CloseDevice(HANDLE* handle)
{
    auto& slot = *handle == master ? master : slave;
    if (!slot || slot != *handle || !CloseHandle(slot))
        return FALSE;
    slot = nullptr;
    *handle = nullptr;
    return TRUE;
}

SDK BOOL __stdcall GT_SetSampleRate(HANDLE, WORD hz)
{
    return hz == 1200;
}

SDK BOOL __stdcall GT_SetBufferSize(HANDLE, WORD scans)
{
    return scans == 3;
}

SDK BOOL __stdcall GT_SetChannels(HANDLE, UCHAR* inputs, UCHAR count)
{
    return count == 2 && inputs[0] == 2 && inputs[1] == 15;
}

SDK BOOL __stdcall GT_SetSlave(HANDLE device, BOOL enabled)
{
    return (enabled != FALSE) == (device == slave);
}

SDK BOOL __stdcall GT_EnableTriggerLine(HANDLE device, BOOL enabled)
{
    return (enabled != FALSE) == (device == master);
}

SDK BOOL __stdcall GT_Start(HANDLE device)
{
    if (device == master) {
        if (slave && !runningB)
            return FALSE;
        runningA = true;
    } else {
        runningB = true;
    }
    return TRUE;
}

SDK BOOL __stdcall GT_Stop(HANDLE device)
{
    (device == master ? runningA : runningB) = false;
    return TRUE;
}

SDK BOOL __stdcall GT_ResetTransfer(HANDLE)
{
    return TRUE;
}

SDK BOOL __stdcall GT_GetData(HANDLE device, BYTE* data, DWORD size, OVERLAPPED* request)
{
    // One 38-byte header then 3 scans of EEG pairs, with a trigger column on the master.
    const bool isMaster = device == master;
    if (!(isMaster ? runningA : runningB) || size != (isMaster ? 74U : 62U) || !request || !request->hEvent)
        return FALSE;
    if (scenario == 2 && isMaster)
        return FALSE;
    request->Offset = isMaster ? 0 : 74;
    if (scenario == 3 && !isMaster)
        size -= 4;
    return ReadFile(device, data, size, nullptr, request) || GetLastError() == ERROR_IO_PENDING;
}

SDK BOOL __stdcall GT_GetLastError(WORD* code, char* message)
{
    *code = 817;
    std::memcpy(message, "queue", 6);
    return TRUE;
}

SDK BOOL __stdcall GT_GetImpedance(HANDLE device, UCHAR input, double* value)
{
    *value = (device == master ? 5000.0 : 6000.0) + input;
    return TRUE;
}

SDK BOOL __stdcall GT_SetBandPass(HANDLE, UCHAR input, int index)
{
    return (input == 2 || input == 15) && index == -1;
}

SDK BOOL __stdcall GT_SetNotch(HANDLE device, UCHAR input, int index)
{
    return GT_SetBandPass(device, input, index);
}

SDK BOOL __stdcall GT_SetMode(HANDLE, UCHAR mode)
{
    return mode == 0;
}
SDK BOOL __stdcall GT_EnableSC(HANDLE, BOOL enabled)
{
    return !enabled;
}
SDK BOOL __stdcall GT_SetBipolar(HANDLE, ChannelFlags flags)
{
    for (BYTE flag : flags.flags)
        if (flag)
            return FALSE;
    return TRUE;
}
SDK BOOL __stdcall GT_SetGround(HANDLE device, ChannelFlags flags)
{
    return GT_SetBipolar(device, flags);
}
SDK BOOL __stdcall GT_SetReference(HANDLE device, ChannelFlags flags)
{
    return GT_SetBipolar(device, flags);
}
