//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    mne_anonymize_gui, the window of MNE Anonymize, on the shared application frame in the backend chosen
 *           with --backend (qt or sdl), headless with --headless --control, its registry with --registry-json (D49,
 *           D50); FIFF files given on the command line are opened.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "anonymize_window.h"

#include <anonymize_session.h>

#include <mne/base/base.h>
#include <mne/viz/viz.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cstdio>
#include <print>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

/** @return Whether an argument names a FIFF file rather than an option or a session. */
bool is_fiff(std::string_view argument)
{
    std::string lower(argument);
    std::ranges::transform(lower, lower.begin(), [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); });
    return !lower.starts_with("-") && (lower.ends_with(".fif") || lower.ends_with(".fiff") || lower.ends_with(".fif.gz"));
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    // FIFF files are opened in the window; the frame reads the rest of the command line
    std::vector<char*> arguments;
    std::vector<std::string> files;
    bool registryOnly = false;
    for (int i = 0; i < argc; ++i) {
        const std::string_view argument(argv[i]);
        registryOnly = registryOnly || argument == "--registry-json";
        if (i > 0 && is_fiff(argument)) {
            files.emplace_back(argument);
        } else {
            arguments.push_back(argv[i]);
        }
    }
    const int count = static_cast<int>(arguments.size());
    arguments.push_back(nullptr);

    mne::viz::Application application(mne::anonymize_application_description());
    mne::AnonymizeSession session;
    if (const mne::EngineExpected<void> registered = mne::register_anonymize_commands(application, session); !registered) {
        std::println(stderr, "mne_anonymize_gui: the commands cannot be registered: {}", registered.error().message);
        return 1;
    }
    // The window lives as long as the session it follows; each frame (window, headless, --registry-json) gets one
    std::unique_ptr<mne::AnonymizeWindow> window;
    const int code = application.run(count, arguments.data(), mne::viz::application_backends(), [&](mne::viz::ApplicationFrame& frame) {
        window.reset();
        window = std::make_unique<mne::AnonymizeWindow>(frame, application, session);
        if (!files.empty() && !registryOnly) {
            mne::JSONObject params{{"file", files.front()}};
            params.insert("files", mne::JSONArray::from_string_list(std::vector<std::string>(files.begin() + 1, files.end())));
            files.clear();
            if (const mne::CommandOutcome opened = application.run("anonymize.open", params); !opened) {
                frame.notify("The files do not open", opened.error().message, mne::viz::StatusSeverity::Negative);
            }
        }
    });
    window.reset();
    return code;
}
