//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     standalone.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    CommandRegistry entries as standalone command-line tools.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "command_registry.h"
#include "command_schema.h"
#include <mne/base/command_line.h>
#include <mne/base/error.h>
#include <mne/base/json.h>
#include <mne/base/log.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cstdio>
#include <exception>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{

struct Argument
{
    std::string key;
    std::string name;
    std::string type;
    int position = -1;
    bool repeated = false;
};

/** Keep string values verbatim. Other types use JSON syntax, preserving integer precision. */
std::optional<JSONValue> argument_value(std::string_view value, std::string_view type)
{
    if (type == "string")
        return JSONValue(value);
    const auto parsed = JSONDocument::from_json(std::format("[{}]", value));
    if (!parsed.is_array() || parsed.array().size() != 1)
        return std::nullopt;
    return parsed.array().at(0);
}

std::string option_name(std::string_view spelled)
{
    if (spelled.starts_with("--"))
        spelled.remove_prefix(2);
    else if (spelled.starts_with('-'))
        spelled.remove_prefix(1);
    return std::string(spelled);
}

/** Restore logging even if a command handler throws during a structured invocation. */
struct LogScope
{
    Log::Level previous = Log::level();
    ~LogScope()
    {
        Log::set_level(previous);
    }
};

} // namespace

//=============================================================================================================

int mne::run_standalone(const CommandRegistry& registry, std::string_view id, int argc, const char* const* argv,
                        std::string_view name, std::string_view version, std::function<void(const JSONObject&)> printText)
{
    const auto entry = registry.find(id);
    CommandLineParser parser(entry ? (entry->description.empty() ? entry->label : entry->description) : std::string(id));
    parser.add_help_option();
    parser.add_version_option();
    const bool wrapped = entry && !entry->result.empty() && entry->result["type"].to_string() != "object";
    const JSONObject resultSchema = wrapped ? JSONObject{{"type", "object"}, {"properties", JSONObject{{"value", entry->result}}}, {"required", JSONArray{"value"}}}
        : entry                             ? entry->result
                                            : JSONObject{};
    parser.add_progress_option();
    parser.add_json_option(resultSchema);
    // Option setup can itself fail before the full argument list is parsed.
    const auto error = [&](std::string_view code, std::string_view message) {
        for (int i = 1; i < argc; ++i)
            if (std::string_view(argv[i]) == "--json") {
                const char* json[] = {"tool", "--json"};
                parser.parse(2, json);
                break;
            }
        return parser.fail(code, message);
    };
    if (!entry)
        return error("unknown_command", std::format("No command '{}' in this registry.", id));
    parser.set_effects(effect_names(entry->effects));
    auto schema = entry->params;
    const auto properties = entry->params["properties"].to_object();
    auto described = properties;
    std::vector<Argument> args;
    std::map<int, std::string> positions;
    for (const auto& key : properties.keys()) {
        const auto& spec = properties[key];
        const bool array = spec["type"].to_string() == "array";
        const auto& item = array ? spec["items"] : spec;
        const auto type = item["type"].to_std_string();
        const int position = spec["x-positional"].to_int(-1);
        const auto option = option_name(spec["x-option"].to_string(key));
        if (option.empty() || type.empty() || option == "describe-json")
            return error("invalid_schema", std::format("Invalid command parameter '{}'.", key));
        args.push_back({key, option, type, position, array});
        CommandLineValueInfo info;
        const auto path = spec["x-path"].to_string(item["x-path"].to_string());
        if (path == "input")
            info = CommandLineValueInfo::input_file();
        else if (path == "output")
            info = CommandLineValueInfo::output_file();
        info.repeatable = array;
        if (spec.is_object() && spec.to_object().contains("x-positional")) {
            if (position < 0 || (!array && type == "boolean") || spec.to_object().contains("x-option") || !positions.emplace(position, key).second)
                return error("invalid_schema", std::format("Invalid position for '{}'.", key));
            continue;
        }
        auto property = spec.to_object();
        property.insert("x-option", (option.size() == 1 ? "-" : "--") + option);
        described.insert(key, property);
        std::vector<std::string> names{option};
        for (const auto& alias : spec["x-aliases"].to_array())
            names.push_back(option_name(alias.to_string()));
        const bool flag = !array && type == "boolean";
        const auto placeholder = flag ? std::string() : path.empty() ? type
                                                                     : std::string("file");
        if (!parser.add_option({std::move(names), spec["description"].to_std_string(), placeholder, {}, info}))
            return error("invalid_schema", std::format("Conflicting option for '{}'.", key));
        if (flag && !parser.add_option({{"no-" + option}, "Disable " + option + ".", {}, {}}))
            return error("invalid_schema", std::format("Conflicting negative flag for '{}'.", key));
    }
    int expected = 0;
    for (const auto& [position, key] : positions) {
        if (position != expected++ || (properties[key]["type"].to_string() == "array" && position != positions.rbegin()->first))
            return error("invalid_schema", "Number positional arguments from zero. Only the last may repeat.");
        parser.add_positional_argument(key, properties[key]["description"].to_std_string());
    }
    if (!parser.parse(argc, argv)) {
        const auto message = parser.error_text();
        return error("usage", message);
    }
    if (parser.describe_requested()) {
        auto description = parser.describe_json(name, version);
        schema.insert("$schema", "https://json-schema.org/draft/2020-12/schema");
        schema.insert("type", "object");
        schema.insert("properties", described);
        schema.insert("additionalProperties", false);
        description.insert("input_schema", schema);
        description.insert("command", id);
        std::println("{}", JSONDocument(description).to_json(JSONDocument::Indented));
        return 0;
    }
    if (parser.is_set("help")) {
        std::print("{}", parser.help_text(name));
        return 0;
    }
    if (parser.is_set("version")) {
        std::println("{} {}", name, version);
        return 0;
    }

    JSONObject params;
    const auto& positional = parser.positional_arguments();
    std::size_t consumed = 0;
    for (const auto& arg : args) {
        std::vector<std::string> values;
        if (arg.position >= 0) {
            if (static_cast<std::size_t>(arg.position) >= positional.size())
                continue;
            const auto first = positional.begin() + arg.position;
            values.assign(first, arg.repeated ? positional.end() : first + 1);
            consumed += values.size();
        } else if (arg.type == "boolean" && !arg.repeated) {
            const bool yes = parser.is_set(arg.name), no = parser.is_set("no-" + arg.name);
            if (yes && no)
                return parser.fail("usage", std::format("Choose either --{} or --no-{}.", arg.name, arg.name));
            if (yes || no)
                params.insert(arg.key, yes);
            continue;
        } else if (parser.is_set(arg.name)) {
            values = parser.values(arg.name);
        } else {
            continue;
        }
        if (!arg.repeated && values.size() > 1)
            return parser.fail("usage", std::format("Give '{}' once.", arg.name));
        JSONArray items;
        for (const auto& text : values) {
            const auto value = argument_value(text, arg.type);
            if (!value)
                return parser.fail("usage", std::format("Expected a {} for '{}'.", arg.type, arg.name));
            if (arg.repeated)
                items.append(*value);
            else
                params.insert(arg.key, *value);
        }
        if (arg.repeated)
            params.insert(arg.key, items);
    }
    if (consumed != positional.size())
        return parser.fail("usage", "Unexpected positional argument.", std::format("See {} --help.", name));
    if (parser.value("progress") != parser.progress_mode())
        return parser.fail("usage", "Choose --progress text, json or none.");

    const LogScope logging;
    if (parser.json_output())
        Log::set_level(Log::Level::Warning);
    if (parser.is_set("progress"))
        parser.progress(0.0, std::format("Starting {}", name));
    try {
        const auto outcome = registry.invoke(id, params);
        if (!outcome)
            return parser.fail(outcome.error().code, outcome.error().message, outcome.error().hint);
        if (const auto problems = check_json_schema(*outcome, entry->result); !problems.empty())
            return parser.fail("invalid_result", problems.front());
        if (!wrapped && !outcome->is_object())
            return parser.fail("invalid_result", "Expected an object result from the command.");
        const auto result = wrapped ? JSONObject{{"value", *outcome}} : outcome->to_object();
        if (parser.json_output())
            parser.print_result(result);
        else if (printText)
            printText(result);
        else
            std::println("{}", JSONDocument(result).to_json(JSONDocument::Indented));
        if (parser.is_set("progress"))
            parser.progress(1.0, "Result ready");
        return 0;
    } catch (const Error& e) {
        return parser.fail(e);
    } catch (const std::exception& e) {
        return parser.fail("failed", e.what());
    }
}
