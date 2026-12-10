//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_window_host.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The MNE Scan window on the shared application frame: its options and its service.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_window_host.h"

#include <mne/base/base.h>
#include <scan_client.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <memory>
#include <string>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::viz;

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

ApplicationDescription mne::scan_application_description()
{
    ApplicationDescription description;
    description.program = "mne_scan";
    description.title = "MNE Scan";
    description.icon = resource_path("mne_scan/images/mne_scan_logo_128.png");
    description.summary = "  The window of MNE Scan 3.0. It attaches to the running acquisition service or starts one\n"
                          "  (mne_scan --headless --control); closing the window never stops a recording.\n";
    description.project_argument = "project.mna";
    description.project_help = "load this project's first setup once connected";
    description.options_synopsis = "[--service PATH] [--attach]";
    description.options_help = "  --service PATH  the mne_scan executable that runs the service\n"
                               "  --attach        attach to a running service only, start none\n";
    description.without_window = "run the acquisition service with mne_scan --headless";
    description.control_by_default = true;
    return description;
}

//=============================================================================================================

ScanWindowArguments mne::parse_scan_window_arguments(int argc, char* argv[])
{
    ScanWindowArguments arguments;
    arguments.window = parse_window_arguments(argc, argv, scan_application_description(), [&arguments](std::string_view option, std::span<char* const> following) -> std::size_t {
        if (option == "--attach") {
            arguments.options.service.start_service = false;
            return 1;
        }
        if (option == "--service" && !following.empty()) {
            arguments.options.service.executable = following.front();
            return 2;
        }
        return 0;
    });
    return arguments;
}

//=============================================================================================================

int mne::run_scan_window(WorkbenchHost& host, ScanWindowArguments arguments)
{
    ScanWindow::Options& options = arguments.options;
    if (options.service.executable.empty()) {
        // This executable is the service too: mne_scan --headless --control
        options.service.executable = scan_service_executable();
    }
    options.drawn_menus = !host.native_menus();
    options.dark = options.dark || arguments.window.dark;
    options.control = options.control || arguments.window.control;
    if (!arguments.window.project.empty()) {
        options.project = arguments.window.project;
    }
    if (!arguments.window.backend.empty()) {
        options.host = arguments.window.backend;
    }
    arguments.window.backend = options.host;
    ScanWindow window(options);
    return run_application_window(host, window, arguments.window);
}

//=============================================================================================================

int mne::run_scan_window(const ScanWindowArguments& arguments, std::span<const ApplicationBackend> backends)
{
    return run_application_window(scan_application_description(), arguments.window, backends,
                                  [&arguments](WorkbenchHost& host, const WindowArguments& chosen) -> std::unique_ptr<ApplicationWindow> {
                                      ScanWindow::Options options = arguments.options;
                                      if (options.service.executable.empty()) {
                                          options.service.executable = scan_service_executable();
                                      }
                                      options.drawn_menus = !host.native_menus();
                                      options.dark = chosen.dark;
                                      options.control = chosen.control;
                                      options.project = chosen.project;
                                      options.host = chosen.backend;
                                      return std::make_unique<ScanWindow>(options);
                                  });
}
