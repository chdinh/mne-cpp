//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     mcp_fake_tool.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    A command-line tool for the tests of mne_mcp: it describes itself, reports progress as JSON lines, writes a
 *           file and its result as JSON, or fails with a structured error, as every tool of MNE-CPP may (T15.1).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <thread>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Counts steps, reports each as progress and writes their number into a file (a tool for the tests of mne_mcp).");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"steps"}, "Number of steps.", "n", "3", CommandLineValueInfo::integer(1, 1000)});
    parser.add_option({{"delay"}, "Milliseconds per step.", "ms", "50", CommandLineValueInfo::integer(0, 60000)});
    parser.add_option({{"in"}, "A file to read; its size is reported.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"out"}, "The file to write the number of steps into.", "file", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"mode"}, "How to end.", "mode", "succeed", CommandLineValueInfo::one_of({"succeed", "fail", "empty", "mixed", "multiple", "incomplete", "wrong_type", "difference", "crash", "verbose"})});
    parser.add_option({{"weight"}, "Weights to add up; may be repeated.", "w", {}, CommandLineValueInfo{.type = CommandLineType::Number, .repeatable = true}});
    parser.add_positional_argument("label", "A text the result repeats.");
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"steps", JSONObject{{"type", "integer"}}},
                                                  {"label", JSONObject{{"type", "string"}}},
                                                  {"input_bytes", JSONObject{{"type", "integer"}}},
                                                  {"out", JSONObject{{"type", "string"}}},
                                                  {"weights", JSONObject{{"type", "number"}}}}},
                                      {"required", JSONArray{"steps"}}});
    parser.add_progress_option();
    parser.set_effects({"write_file"});
    parser.process(argc, argv, "mne_mcp_fake_tool", MNE_CPP_VERSION);

    const int steps = to_int(parser.value("steps")).value_or(3);
    const int delay = to_int(parser.value("delay")).value_or(50);
    if (parser.value("mode") == "fail") {
        return parser.fail("io", "the fake tool fails as asked", "Run it with --mode succeed.", 2);
    }
    // Exercise the gateway's result validation independently of the parser's usual success path.
    const std::string mode = parser.value("mode");
    if (mode == "empty") {
        return 0;
    }
    if (mode == "mixed" || mode == "multiple") {
        std::fputs(mode == "mixed" ? "starting\n" : "{\"steps\":42}\n", stdout);
    }
    if (mode == "incomplete" || mode == "wrong_type") {
        std::fputs(mode == "incomplete" ? "{}\n" : "{\"steps\":\"three\"}\n", stdout);
        return 0;
    }
    if (mode == "crash") {
        // Ended as by a crash, but without the report of the system
#ifdef _WIN32
        TerminateProcess(GetCurrentProcess(), 0xC0000005U); // STATUS_ACCESS_VIOLATION
#else
        std::raise(SIGKILL);
#endif
    }
    if (mode == "verbose") {
        // 30003 bytes of two-byte letters behind one of a single byte, so that an even limit falls inside a letter
        std::fputs("a", stderr);
        for (int i = 0; i < 15001; ++i) {
            std::fputs("\xC3\xA4", stderr);
        }
    }
    if (mode == "difference") {
        std::fputs("{\"steps\":3}\n", stdout);
        return 1;
    }
    for (int step = 1; step <= steps; ++step) {
        std::this_thread::sleep_for(std::chrono::milliseconds(delay));
        parser.progress(static_cast<double>(step) / steps, std::format("step {} of {}", step, steps));
    }
    JSONObject result{{"steps", steps}};
    if (parser.is_set("weight")) {
        double sum = 0.0;
        for (const std::string& weight : parser.values("weight")) {
            sum += to_double(weight).value_or(0.0);
        }
        result.insert("weights", sum);
    }
    if (!parser.positional_arguments().empty()) {
        result.insert("label", parser.positional_arguments().front());
    }
    if (const std::string in = parser.value("in"); !in.empty()) {
        std::error_code error;
        const auto size = std::filesystem::file_size(path_from_utf8(in), error);
        if (error) {
            return parser.fail("not_found", std::format("cannot read {}", in));
        }
        result.insert("input_bytes", static_cast<std::int64_t>(size));
    }
    if (const std::string out = parser.value("out"); !out.empty()) {
        std::ofstream file(path_from_utf8(out));
        file << std::format("steps {}\n", steps);
        if (!file.good()) {
            return parser.fail("io", std::format("cannot write {}", out));
        }
        result.insert("out", out);
    }
    if (!parser.json_output()) {
        std::fputs(std::format("{} steps\n", steps).c_str(), stdout);
    }
    parser.print_result(result);
    return 0;
}
