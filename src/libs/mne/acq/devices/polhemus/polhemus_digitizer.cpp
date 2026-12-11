//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     polhemus_digitizer.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November, 2026
 * @brief    Definition of PolhemusDigitizer: polhemus:// polled by its owner.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "polhemus_digitizer.h"
#include <mne/acq/device_registry.h>
#include <mne/acq/devices/device_schemes.h>
#include <mne/acq/sample_block.h>
#include <mne/acq/sample_convert.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <string_view>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{

constexpr std::size_t kStations = 2;
constexpr std::size_t kWidth = 7 * kStations; // per station X Y Z, QW QX QY QZ

template<class Callback, class... Args>
void notify(const Callback& callback, const Args&... args)
{
    if (callback) {
        callback(args...);
    }
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

PolhemusDigitizer::~PolhemusDigitizer() = default;

//=============================================================================================================

void PolhemusDigitizer::set_listener(Listener listener)
{
    m_listener = std::move(listener);
}

//=============================================================================================================

bool PolhemusDigitizer::open(const std::string& port)
{
    if (is_connected()) {
        return true;
    }
    register_polhemus_scheme();
    const DeviceURI uri{.scheme = "polhemus", .target = port, .params = {{"stations", "1,2"}, {"simulate", port.empty() ? "1" : "0"}}};
    auto device = AcquisitionDevice::open(uri.toString());
    if (!device) {
        notify(m_listener.error_occurred, device.error().text());
        return false;
    }
    auto reader = device->stream().reader(StreamReader::ReadMode::Lossless);
    if (!reader) {
        notify(m_listener.error_occurred, reader.error().text());
        return false;
    }
    if (StreamError e = device->start(); !e.ok()) {
        notify(m_listener.error_occurred, e.text());
        return false;
    }
    m_description = device->description().device;
    m_device = std::move(*device);
    m_reader = std::move(*reader);
    m_connected = true;
    notify(m_listener.connected_changed, true);
    return true;
}

//=============================================================================================================

void PolhemusDigitizer::close()
{
    if (!is_connected()) {
        return;
    }
    m_connected = false;
    m_reader = StreamReader();
    m_device.close();
    m_description.clear();
    notify(m_listener.connected_changed, false);
}

//=============================================================================================================

bool PolhemusDigitizer::is_connected() const
{
    return m_connected;
}

//=============================================================================================================

std::string PolhemusDigitizer::description() const
{
    return m_description;
}

//=============================================================================================================

std::vector<std::string> PolhemusDigitizer::available_ports()
{
    register_polhemus_scheme();
    std::vector<std::string> ports;
    for (const DiscoveredDevice& found : DeviceRegistry::instance().discover(std::chrono::milliseconds(200))) {
        if (found.scheme == "polhemus") {
            ports.push_back(found.uri.substr(std::string_view("polhemus://").size()));
        }
    }
    return ports;
}

//=============================================================================================================

void PolhemusDigitizer::poll()
{
    if (!is_connected()) {
        return;
    }
    auto view = m_reader.lease(0, std::chrono::nanoseconds(0));
    if (!view) {
        if (view.error() != StreamErrorCode::Timeout) {
            notify(m_listener.error_occurred, view.error().text());
            close();
        }
        return;
    }
    const SampleBlock& block = **view;
    const std::size_t frames = block.sampleCount();
    m_frames.resize(kWidth * frames);
    if (StreamError e = decode(block, StridedMatrixRef<float>::columnMajor(m_frames.data(), kWidth, frames)); !e.ok()) {
        notify(m_listener.error_occurred, e.text());
        return;
    }
    const auto pose = [&](std::size_t frame, std::size_t station) {
        const float* p = &m_frames[frame * kWidth + station * 7];
        return std::pair(std::array<float, 3>{p[0], p[1], p[2]}, std::array<float, 4>{p[3], p[4], p[5], p[6]});
    };
    const auto finite = [](const std::array<float, 3>& position) {
        return std::ranges::all_of(position, [](float v) { return std::isfinite(v); });
    };
    for (std::size_t i = 0; i < frames; ++i) {
        for (std::size_t s = 0; s < kStations; ++s) {
            const auto [position, orientation] = pose(i, s);
            if (finite(position)) {
                notify(m_listener.point_received, static_cast<int>(s + 1), position, orientation);
            }
        }
    }
    for (std::size_t e = 0; e < block.events().size(); ++e) {
        const std::size_t frame = static_cast<std::size_t>(block.events()[e].sample - block.firstSample());
        for (std::size_t s = 0; s < kStations && frame < frames; ++s) {
            const auto [position, orientation] = pose(frame, s);
            if (finite(position)) {
                notify(m_listener.pen_button_pressed, static_cast<int>(s + 1), position, orientation);
            }
        }
    }
}
