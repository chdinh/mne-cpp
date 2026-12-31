//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     unicorn_stub.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Synthetic Unicorn C API peer with a sparse configuration, shuffled indices and loss.
 */

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>

#if defined(_WIN32)
#define STUB_EXPORT extern "C" __declspec(dllexport)
#else
#define STUB_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace
{
struct Channel
{
    char name[32];
    char unit[32];
    float range[2];
    std::int32_t enabled;
};

constexpr std::uint64_t kHandle = 0x1234'5678'89ab'cdefULL;
std::string g_serial;
bool g_started = false;
std::uint64_t g_first = 0;
} // namespace

STUB_EXPORT float UNICORN_GetApiVersion()
{
    return 4.0F;
}

STUB_EXPORT int UNICORN_OpenDevice(const char* serial, std::uint64_t* handle)
{
    if (!serial || !*serial || !g_serial.empty()) {
        return 1;
    }
    g_serial = serial;
    *handle = kHandle;
    return 0;
}

STUB_EXPORT int UNICORN_CloseDevice(std::uint64_t* handle)
{
    if (*handle != kHandle || g_started) {
        return 1;
    }
    *handle = 0;
    g_serial.clear();
    return 0;
}

STUB_EXPORT int UNICORN_GetConfiguration(std::uint64_t handle, Channel* config)
{
    if (handle != kHandle) {
        return 1;
    }
    std::memset(config, 0, 17 * sizeof(Channel));
    config[0] = {"Fz", "uV", {-100, 100}, 1};
    config[4] = {"Pz", "\xC2\xB5V", {-100, 100}, 1};
    config[10] = {"Accelerometer Z", "g", {-4, 4}, 1};
    config[12] = {"Gyroscope Y", "deg/s", {-250, 250}, 1};
    config[14] = {"Battery Level", "%", {0, 100}, 1};
    config[15] = {"Counter", "-", {0, 255}, 1};
    config[16] = {"Validation Indicator", "-", {0, 1}, g_serial == "NO-QUALITY" ? 0 : 1};
    if (g_serial == "BAD-UNIT") {
        config[0].unit[0] = 'k';
    }
    return 0;
}

STUB_EXPORT int UNICORN_GetNumberOfAcquiredChannels(std::uint64_t handle, std::uint32_t* width)
{
    *width = 7;
    return handle == kHandle ? 0 : 1;
}

STUB_EXPORT int UNICORN_GetChannelIndex(std::uint64_t handle, const char* name, std::uint32_t* index)
{
    constexpr const char* names[] = {"Counter", "Pz", "Validation Indicator", "Battery Level", "Fz", "Accelerometer Z", "Gyroscope Y"};
    for (std::uint32_t i = 0; i < 7; ++i) {
        if (handle == kHandle && std::strcmp(name, names[i]) == 0) {
            *index = g_serial == "BAD-MAPPING" ? 0 : i;
            return 0;
        }
    }
    return 1;
}

STUB_EXPORT int UNICORN_StartAcquisition(std::uint64_t handle, std::int32_t test)
{
    if (handle != kHandle || test || g_started) {
        return 1;
    }
    g_started = true;
    g_first = 0;
    return 0;
}

STUB_EXPORT int UNICORN_GetData(std::uint64_t handle, std::uint32_t scans, float* buffer, std::uint32_t length)
{
    if (handle != kHandle || !g_started || !scans || length != scans * 7) {
        return 1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(4 * scans));
    if (g_serial == "DISCONNECT" && g_first > 0) {
        return 29;
    }
    for (std::uint32_t i = 0; i < scans; ++i, ++g_first) {
        *buffer++ = static_cast<float>((g_first + 254) % 256);
        *buffer++ = -12.5F;
        *buffer++ = g_first == 3 ? 0.0F : 1.0F;
        *buffer++ = 75.0F;
        *buffer++ = 20.0F + static_cast<float>(g_first);
        *buffer++ = -1;
        *buffer++ = 180;
    }
    return 0;
}

STUB_EXPORT int UNICORN_StopAcquisition(std::uint64_t handle)
{
    if (handle != kHandle || !g_started) {
        return 1;
    }
    g_started = false;
    return 0;
}
