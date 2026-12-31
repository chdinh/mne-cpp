//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     windows_block_timer.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Interruptible high-resolution acquisition waits on Windows.
 */

#ifndef ACQ_WINDOWS_BLOCK_TIMER_H
#define ACQ_WINDOWS_BLOCK_TIMER_H

#if defined(_WIN32)

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <memory>
#include <ratio>

#if defined(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)
namespace mne::detail
{

/** Pace short acquisition waits without changing the system timer resolution or spinning between blocks. */
class WindowsBlockTimer
{
    using Clock = std::chrono::steady_clock;

public:
    void start()
    {
        m_stop.reset(CreateEventW(nullptr, TRUE, FALSE, nullptr));
        m_timer.reset(CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_MODIFY_STATE | SYNCHRONIZE));
    }

    void stop() const
    {
        if (m_stop) {
            SetEvent(m_stop.get());
        }
    }

    /** @return True on deadline or stop. On failure the caller waits on its condition variable. */
    bool waitUntil(Clock::time_point deadline) const
    {
        if (!m_timer || !m_stop) {
            return false;
        }
        const HANDLE handles[]{m_stop.get(), m_timer.get()};
        using Tick = std::chrono::duration<LONGLONG, std::ratio<1, 10000000>>;
        const auto remaining = std::chrono::ceil<Tick>(deadline - Clock::now());
        if (remaining <= Tick::zero()) {
            return true;
        }
        LARGE_INTEGER due{};
        due.QuadPart = -remaining.count(); // negative for a relative interval in 100 ns units
        if (!SetWaitableTimer(m_timer.get(), &due, 0, nullptr, nullptr, FALSE)) {
            return false;
        }
        const DWORD result = WaitForMultipleObjects(2, handles, FALSE, INFINITE);
        return result == WAIT_OBJECT_0 || result == WAIT_OBJECT_0 + 1;
    }

private:
    struct Close
    {
        void operator()(HANDLE handle) const noexcept
        {
            CloseHandle(handle);
        }
    };
    std::unique_ptr<void, Close> m_timer;
    std::unique_ptr<void, Close> m_stop;
};

} // namespace mne::detail
#endif

#endif // _WIN32

#endif // ACQ_WINDOWS_BLOCK_TIMER_H
