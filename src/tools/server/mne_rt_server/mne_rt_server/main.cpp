//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Matti Hamalainen <msh@nmr.mgh.harvard.edu>
 * @since    0.1.0
 * @date     July, 2012
 * @brief    Implements the main() application function.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "mne_rt_server.h"

#include <mne/base/base.h>
#include <mne/io/io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <system_error>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace RTSERVER;

//=============================================================================================================
// MAIN
//=============================================================================================================

/**
 * The function main marks the entry point of the program.
 * By default, main has the storage class extern.
 *
 * @param[in] argc (argument count) is an integer that indicates how many arguments were entered on the command line when the program was started.
 * @param[in] argv (argument vector) is an array of pointers to arrays of character objects. The array objects are null-terminated strings, representing the arguments that were entered on the command line when the program was started.
 * @return 0 once a client has closed the server, 1 if the arguments are invalid or the ports are taken.
 */
int main(int argc, char* argv[])
{
    // Command Line Parser
    mne::CommandLineParser parser("MNE Rt Server");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"f", "file"}, "File to stream.", "filePath", {}, mne::CommandLineValueInfo::input_file()});
    parser.add_option({{"p", "port"}, "Command port; the fiff data port is the next one. 0 picks a free pair.", "port", "4217"});
    // It serves recordings to clients over the network: never a tool the MCP gateway runs for agents
    parser.add_option({{"check"}, "Check the FIFF recording and print its sampling information without opening any ports.", "", ""});
    using mne::JSONArray;
    using mne::JSONObject;
    const JSONObject integer{{"type", "integer"}};
    const JSONObject port{{"type", "integer"}, {"minimum", 1}, {"maximum", 65535}};
    const JSONObject ready{{"listening", JSONObject{{"const", true}}}, {"command_port", port}, {"data_port", port}};
    const JSONObject checked{{"listening", JSONObject{{"const", false}}}, {"channels", integer}, {"sfreq_hz", JSONObject{{"type", "number"}, {"exclusiveMinimum", 0}}}, {"first_sample", integer}, {"last_sample", integer}, {"samples", integer}};
    const auto schema = [](const JSONObject& fields) {
        return JSONObject{{"type", "object"}, {"properties", fields}, {"required", JSONArray::from_string_list(fields.keys())}};
    };
    parser.add_json_option(JSONObject{{"type", "object"}, {"oneOf", JSONArray{schema(ready), schema(checked)}}});
    parser.set_effects({"network"});
    parser.process(argc, argv, "mne_rt_server", MNE_CPP_VERSION);

    const std::optional<int> t_iPort = mne::to_int(parser.value("port"));
    if (!t_iPort || *t_iPort < 0 || *t_iPort > 65534) {
        return parser.fail("usage", "--port needs a port 0..65534. Use 0 for automatic allocation.");
    }

    const bool check = parser.is_set("check");
    std::string t_sFile = parser.value("file");
    if (check && t_sFile.empty()) {
        return parser.fail("usage", "Supply --file with --check.");
    }
    // A machine client cannot see the interactive fallback warning. Never stream a
    // different recording when it supplied an explicit path.
    if (check || (parser.json_output() && parser.is_set("file"))) {
        const auto raw = mne::read_raw_fif(mne::path_from_utf8(t_sFile));
        if (!raw || raw->info.nchan <= 0 || !std::isfinite(raw->info.sfreq) || raw->info.sfreq <= 0 || raw->last_samp < raw->first_samp) {
            return parser.fail("format", "Cannot read the requested FIFF recording.", "Choose a raw FIFF file with channels and a positive sampling rate.");
        }
        if (check) {
            const auto samples = static_cast<std::int64_t>(raw->last_samp) - raw->first_samp + 1;
            if (parser.json_output()) {
                parser.print_result(JSONObject{{"listening", false}, {"channels", raw->info.nchan}, {"sfreq_hz", raw->info.sfreq}, {"first_sample", raw->first_samp}, {"last_sample", raw->last_samp}, {"samples", samples}});
            } else {
                mne::Log::info("{} channels, {} Hz, {} samples ({} through {}). No ports opened.", raw->info.nchan, raw->info.sfreq, samples, raw->first_samp, raw->last_samp);
            }
            return 0;
        }
    } else if (parser.is_set("file")) {
        std::error_code error;
        if (!t_sFile.empty() && std::filesystem::exists(mne::path_from_utf8(t_sFile), error)) {
            mne::Log::info("[MNERtServer::main] Streaming file {}", t_sFile);
        } else {
            mne::Log::warning("[MNERtServer::main] Provided file does not exist. Falling back to default one.");
            t_sFile.clear();
        }
    }

    MNERTServer t_MneRtServer(t_sFile);
    if (!t_MneRtServer.listen(static_cast<std::uint16_t>(*t_iPort))) {
        return parser.fail("listen", "Could not open both server ports.", "Use --port 0 or choose two adjacent free ports.");
    }
    parser.print_result(JSONObject{{"listening", true}, {"command_port", t_MneRtServer.commandPort()}, {"data_port", t_MneRtServer.dataPort()}});
    t_MneRtServer.waitForClose();

    return 0;
}
