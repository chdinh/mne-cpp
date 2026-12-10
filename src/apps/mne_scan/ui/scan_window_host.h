//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_window_host.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The MNE Scan window on the shared application frame of mne_viz (D43, D49): its description, its own
 *           options (--service, --attach) and the start of its acquisition service; the frame reads the rest of the
 *           command line, chooses the backend and runs the window.
 */

#ifndef MNE_SCAN_WINDOW_HOST_H
#define MNE_SCAN_WINDOW_HOST_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_window.h"

#include <mne/viz/viz.h>
#include <scan_exit_code.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <span>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief The command line of the MNE Scan window: `mne_scan` without --headless.
 *
 * @since 3.0.0
 */
struct ScanWindowArguments
{
    viz::WindowArguments window{}; /**< The frame's options: project, backend, theme, control endpoint, size, frames, stats. */
    ScanWindow::Options options{}; /**< The window's options; service: --service and --attach. */
};

//=============================================================================================================
/**
 * @return MNE Scan for the frame: program, title, icon and the usage of its own options.
 *
 * @since 3.0.0
 */
viz::ApplicationDescription scan_application_description();

//=============================================================================================================
/**
 * Reads the window's command line:
 *     [<project.mna>] [--backend qt|sdl] [--dark] [--service PATH] [--attach] [--no-control] [--size WxH]
 *     [--frames N] [--stats] [--help]
 *
 * @param[in] argc  Argument count.
 * @param[in] argv  Arguments.
 *
 * @return The arguments; ScanWindowArguments::window.error says what is wrong.
 *
 * @since 3.0.0
 */
ScanWindowArguments parse_scan_window_arguments(int argc, char* argv[]);

//=============================================================================================================
/**
 * Runs the MNE Scan window in @p host until it closes (viz::run_application_window()): starts the service if none
 * runs (this executable with --headless --control, unless --service names another); closing the window while the
 * service records asks first.
 *
 * @param[in] host          The host; ScanWindowArguments::window.backend, else options.host, names it.
 * @param[in] arguments     The command line.
 *
 * @return ScanExitSuccess.
 *
 * @since 3.0.0
 */
int run_scan_window(viz::WorkbenchHost& host, ScanWindowArguments arguments);

//=============================================================================================================
/**
 * Runs `mne_scan` without --headless on the frame: the usage for --help, a wrong command line or a backend that is
 * not built reported, the window in the host of the chosen backend (the first one built without --backend).
 *
 * @param[in] arguments     The command line (parse_scan_window_arguments()).
 * @param[in] backends      The backends the executable is built with (viz::application_backends()).
 *
 * @return ScanExitSuccess, ScanExitUsage for a wrong command line or ScanExitFailure if the window does not open.
 *
 * @since 3.0.0
 */
int run_scan_window(const ScanWindowArguments& arguments, std::span<const viz::ApplicationBackend> backends);

} // namespace mne

#endif // MNE_SCAN_WINDOW_HOST_H
