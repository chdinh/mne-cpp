//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     polhemus_digitizer.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November, 2026
 * @brief    PolhemusDigitizer: a Polhemus Fastrak (or its simulator) read through polhemus:// and delivered to callbacks.
 */

#ifndef ACQ_POLHEMUS_DIGITIZER_H
#define ACQ_POLHEMUS_DIGITIZER_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/acq/acq_global.h>
#include <mne/acq/acquisition_device.h>
#include <mne/acq/stream_reader.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <chrono>
#include <functional>
#include <string>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

ACQ_STD_MEMBERS_BEGIN

//=============================================================================================================
/**
 * Reads a Polhemus Fastrak or its simulator through polhemus://, in standard C++: the owner calls poll()
 * regularly (every poll_interval on its event loop) and receives the poses of the stylus (station 1) and the head
 * tracker (station 2) through a Listener, e.g. to feed a PolhemusCoregistration.
 *
 * @brief Reads a Polhemus Fastrak through polhemus:// and delivers its poses and button presses to callbacks.
 *
 * @snippet ex_acq_polhemus/main.cpp polhemus_digitizer_usage
 *
 * @since 3.0.0
 */
class ACQSHARED_EXPORT PolhemusDigitizer
{
public:
    /**
     * The events of the digitizer; empty callbacks are skipped. Positions are x, y, z in metres in the
     * transmitter frame, orientations unit quaternions w, x, y, z.
     */
    struct Listener
    {
        std::function<void(int station, const std::array<float, 3>& position, const std::array<float, 4>& orientation)> point_received;     /**< The pose of a station. */
        std::function<void(int station, const std::array<float, 3>& position, const std::array<float, 4>& orientation)> pen_button_pressed; /**< The stylus button was pressed while the station was at this pose (sent for every station). */
        std::function<void(bool is_connected)> connected_changed;                                                                           /**< Opened or closed. */
        std::function<void(const std::string& message)> error_occurred;                                                                     /**< An error, e.g. why open() failed. */
    };

    /** How often the owner calls poll(). */
    static constexpr std::chrono::milliseconds poll_interval{15};

    PolhemusDigitizer() = default;
    ~PolhemusDigitizer();

    PolhemusDigitizer(const PolhemusDigitizer&) = delete;
    PolhemusDigitizer& operator=(const PolhemusDigitizer&) = delete;

    /**
     * @param[in] listener   The callbacks for the events of the digitizer.
     */
    void set_listener(Listener listener);

    //=========================================================================================================
    /**
     * Opens the digitizer with stylus (1) and tracker (2) and starts its output.
     *
     * @param[in] port   Serial port of a Fastrak; empty for the simulator.
     *
     * @return Whether the digitizer is streaming; the error_occurred callback tells why not.
     */
    bool open(const std::string& port);

    /** Stops and closes the digitizer. */
    void close();

    /** @return Whether the digitizer is open. */
    bool is_connected() const;

    /** @return The digitizer, e.g. "Polhemus Fastrak on /dev/cu.usbserial-1". */
    std::string description() const;

    /** @return The serial ports of this machine, USB-serial adapters first. */
    static std::vector<std::string> available_ports();

    /** Delivers the poses and button presses received since the last call; closes the digitizer on an error. */
    void poll();

private:
    mne::AcquisitionDevice m_device;
    mne::StreamReader m_reader;
    std::vector<float> m_frames; // decoded frames, one column per update
    std::string m_description;
    Listener m_listener;
    bool m_connected = false;
};

ACQ_STD_MEMBERS_END

} // namespace mne

#endif // ACQ_POLHEMUS_DIGITIZER_H
