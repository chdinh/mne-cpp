//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    mne_browse: MNE-C's mne_browse_raw on the shared application frame of mne_viz - the window in Qt or SDL,
 *           headless with the control channel (--headless --control), or the registry as JSON (--registry-json).
 *           A raw data file given on the command line is opened before the window shows.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <browse_commands.h>
#include <browse_session.h>
#include <browse_window.h>

#include <mne/base/base.h>
#include <mne/viz/viz.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <memory>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    mne::viz::Application application(mne::browse_application_description());
    mne::BrowseSession session;
    mne::BrowseCommands commands(application, session);

    // A raw data file is opened here; a session (.json) is left to the frame (app.open)
    std::vector<char*> arguments;
    for (int i = 0; i < argc; ++i) {
        const std::string_view argument(argv[i]);
        const bool raw = i > 0 && !argument.starts_with("-") &&
            (argument.ends_with(".fif") || argument.ends_with(".edf") || argument.ends_with(".bdf") || argument.ends_with(".vhdr"));
        if (!raw) {
            arguments.push_back(argv[i]);
            continue;
        }
        if (const mne::Expected<void> opened = session.open(mne::path_from_utf8(argument)); !opened) {
            mne::Log::critical("mne_browse: {}", opened.error().what());
            return 1;
        }
    }

    // The window lives as long as the session it follows; each frame (window, headless, --registry-json) gets one
    std::unique_ptr<mne::BrowseWindow> window;
    const int code = application.run(static_cast<int>(arguments.size()), arguments.data(), mne::viz::application_backends(), [&](mne::viz::ApplicationFrame& frame) {
        window.reset();
        window = std::make_unique<mne::BrowseWindow>(frame, application, session, commands);
    });
    window.reset();
    return code;
}
