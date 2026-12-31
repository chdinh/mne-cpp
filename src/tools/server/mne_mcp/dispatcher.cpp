//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     dispatcher.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Lists and dispatches installed MNE-CPP commands and serves the MCP gateway.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "mcp_server.h"
#include <mne/base/base.h>
#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{

/** The build supplies the same allowlist as the gateway manifest. Neither PATH nor the current directory is searched. */
struct Command
{
    std::string_view group;
    std::string_view tool;

    std::string_view name() const
    {
        return tool.starts_with("mne_") ? tool.substr(4) : tool;
    }

    std::filesystem::path path() const
    {
        auto executable = executable_dir() / tool;
#if defined(_WIN32)
        executable += ".exe";
#endif
        return executable;
    }
};

constexpr Command commands[] = {
    {"gateway", "mne_mcp"},
#include "dispatch_commands.inc"
};

JSONObject list_schema()
{
    const JSONObject text{{"type", "string"}};
    const JSONObject command{{"type", "object"}, {"required", JSONArray{"group", "command", "tool"}}, {"properties", JSONObject{{"group", text}, {"command", text}, {"tool", text}}}};
    return JSONObject{{"type", "object"}, {"required", JSONArray{"commands"}}, {"properties", JSONObject{{"commands", JSONObject{{"type", "array"}, {"items", command}}}}}};
}

int list_commands(const CommandLineParser& parser)
{
    std::string_view group;
    JSONArray results;
    for (const Command& command : commands) {
        std::error_code error;
        if (command.name() != "mcp" && (!command.path().is_absolute() || !std::filesystem::is_regular_file(command.path(), error))) {
            continue;
        }
        if (parser.json_output()) {
            results.append(JSONObject{{"group", std::string(command.group)}, {"command", std::string(command.name())}, {"tool", std::string(command.tool)}});
        } else {
            if (group != command.group) {
                group = command.group;
                std::println("{}", group);
            }
            std::println("  mne {}", command.name());
        }
    }
    if (parser.json_output()) {
        parser.print_result(JSONObject{{"commands", results}});
    }
    return 0;
}

/** A command that cannot be started must still honour the caller's requested error format. */
int dispatch_error(int argc, char* argv[], std::string_view code, std::string_view message, int exitCode)
{
    CommandLineParser parser;
    parser.add_json_option();
    if (std::any_of(argv, argv + argc, [](std::string_view arg) { return arg == "--json" || arg == "-json"; })) {
        const char* json[] = {"mne", "--json"};
        parser.parse(2, json);
    }
    return parser.fail(code, message, "Run mne list to see installed commands.", exitCode);
}

/** Pass each argument verbatim, without a shell. Stream long jobs and JSON progress on their original channels. */
int run_tool(const Command& command, int argc, char* argv[])
{
    const auto path = command.path();
    if (!path.is_absolute()) {
        return dispatch_error(argc, argv, "not_found", "Cannot locate the MNE-CPP installation.", 1);
    }
    const std::vector<std::string> arguments(argv, argv + argc);
#if defined(_WIN32)
    // The child's stdout and stderr already include the Windows line endings.
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stderr), _O_BINARY);
#endif
    ProcessOptions options;
    options.on_output = [](ProcessChannel channel, std::string_view bytes) {
        FILE* file = channel == ProcessChannel::StdOut ? stdout : stderr;
        std::fwrite(bytes.data(), 1, bytes.size(), file);
        std::fflush(file);
    };
    const ProcessResult run = run_process(path, arguments, options);
    if (!run.started || run.crashed) {
        return dispatch_error(argc, argv, run.started ? "io" : "not_found",
                              std::format("{}: {}", command.tool, run.started ? "the command stopped unexpectedly" : run.error), 1);
    }
    return run.exit_code;
}
} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    const std::string_view name = argc > 1 ? argv[1] : "";
    for (const Command& command : commands) {
        if (name == command.name() || name == command.tool) {
            if (command.name() == "mcp") {
                return mcpgateway::gateway_main(argc - 1, argv + 1);
            }
            return run_tool(command, argc - 2, argv + 2);
        }
    }

    if (argc > 1 && name != "list" && !name.starts_with("-")) {
        return dispatch_error(argc, argv, "usage", std::format("Unknown MNE-CPP command '{}'.", name), 2);
    }
    CommandLineParser parser(
        "Run an installed MNE-CPP command. Use mne list to see the available commands by group, "
        "mne <command> --help for its options or mne mcp to start the MCP gateway on standard input and output.\n\n"
        "Examples:\n  mne list --json\n  mne show_fiff --help\n  mne mcp --clients");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_positional_argument("command", "list for discovery. Use mne <command> --describe-json for each tool's own schema.",
                                   CommandLineValueInfo{.choices = {"list"}, .required = true});
    parser.set_effects({"observe"});
    parser.add_json_option(list_schema());
    parser.process(argc, argv, "mne", MNE_CPP_VERSION);
    if (argc == 1) {
        std::print("{}", parser.help_text("mne"));
        return 0;
    }
    if (name != "list" || parser.positional_arguments().size() != 1) {
        return parser.fail("usage", "Use mne list without additional arguments.", "Run mne list to see installed commands.", 2);
    }
    return list_commands(parser);
}
