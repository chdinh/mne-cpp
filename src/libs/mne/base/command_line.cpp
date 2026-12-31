//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     command_line.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Definition of the CommandLineParser class.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "command_line.h"
#include "log.h"
#include "string_utils.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <print>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

constexpr std::string_view kDescribe = "describe-json";


/** @return The name of an ErrorCode in structured errors. */
std::string_view error_code_name(ErrorCode code)
{
    switch (code) {
        case ErrorCode::Io:
            return "io";
        case ErrorCode::Format:
            return "format";
        case ErrorCode::NotFound:
            return "not_found";
        case ErrorCode::Unsupported:
            return "unsupported";
        case ErrorCode::Cancelled:
            return "cancelled";
        case ErrorCode::InvalidArgument:
            break;
    }
    return "invalid_argument";
}

/** @return The name of an option in the input schema: its first long name, else its first name. */
std::string property_name(const CommandLineOption& option)
{
    const auto it = std::ranges::find_if(option.names, [](const std::string& name) { return name.size() > 1; });
    return it != option.names.end() ? *it : option.names.front();
}

/** @return A placeholder such as "<fiff file>" or "files..." as a property name: "fiff_file", "files". */
std::string positional_property(std::string_view placeholder)
{
    std::string name;
    for (const char c : placeholder) {
        if (std::isalnum(static_cast<unsigned char>(c)) != 0) {
            name += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        } else if (!name.empty() && name.back() != '_') {
            name += '_';
        }
    }
    while (!name.empty() && name.back() == '_') {
        name.pop_back();
    }
    return name.empty() ? std::string("argument") : name;
}

/** @return A default value in the type of its schema: a number for numbers, else the text. */
JSONValue typed_default(const std::string& text, CommandLineType type)
{
    if (type == CommandLineType::Integer) {
        if (const std::optional<int> value = to_int(text)) {
            return JSONValue(static_cast<std::int64_t>(*value));
        }
    } else if (type == CommandLineType::Number) {
        if (const std::optional<double> value = to_double(text)) {
            return JSONValue(*value);
        }
    }
    return JSONValue(text);
}

/** @return The JSON Schema of one value. */
JSONObject value_schema(const CommandLineValueInfo& info, std::string_view description, const std::string& defaultValue, bool flag)
{
    JSONObject schema;
    const CommandLineType type = info.path != CommandLinePathRole::None ? CommandLineType::Path : info.type;
    if (flag) {
        schema.insert("type", "boolean");
    } else {
        switch (type) {
            case CommandLineType::Integer:
                schema.insert("type", "integer");
                break;
            case CommandLineType::Number:
                schema.insert("type", "number");
                break;
            case CommandLineType::Unspecified:
            case CommandLineType::String:
            case CommandLineType::Path:
                schema.insert("type", "string");
                break;
        }
    }
    if (!description.empty()) {
        schema.insert("description", description);
    }
    if (!flag) {
        if (!info.choices.empty()) {
            schema.insert("enum", JSONArray::from_string_list(info.choices));
        }
        if (info.minimum) {
            schema.insert("minimum", *info.minimum);
        }
        if (info.maximum) {
            schema.insert("maximum", *info.maximum);
        }
        if (!defaultValue.empty()) {
            schema.insert("default", typed_default(defaultValue, type));
        }
        if (info.path != CommandLinePathRole::None) {
            schema.insert("x-path", info.path == CommandLinePathRole::Input ? "input" : "output");
        } else if (type == CommandLineType::Path) {
            schema.insert("x-path", "unknown");
        }
    } else {
        schema.insert("default", false);
    }
    if (info.repeatable && !flag) {
        JSONObject items = schema.without({"description", "default"});
        JSONObject array{{"type", "array"}, {"items", items}};
        if (!description.empty()) {
            array.insert("description", description);
        }
        if (info.path != CommandLinePathRole::None) {
            array.insert("x-path", schema["x-path"]);
        }
        return array;
    }
    return schema;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

CommandLineValueInfo CommandLineValueInfo::input_file(bool needed)
{
    return CommandLineValueInfo{.type = CommandLineType::Path, .path = CommandLinePathRole::Input, .required = needed};
}

//=============================================================================================================

CommandLineValueInfo CommandLineValueInfo::output_file(bool needed)
{
    return CommandLineValueInfo{.type = CommandLineType::Path, .path = CommandLinePathRole::Output, .required = needed};
}

//=============================================================================================================

CommandLineValueInfo CommandLineValueInfo::integer(std::optional<double> low, std::optional<double> high)
{
    return CommandLineValueInfo{.type = CommandLineType::Integer, .minimum = low, .maximum = high};
}

//=============================================================================================================

CommandLineValueInfo CommandLineValueInfo::number(std::optional<double> low, std::optional<double> high)
{
    return CommandLineValueInfo{.type = CommandLineType::Number, .minimum = low, .maximum = high};
}

//=============================================================================================================

CommandLineValueInfo CommandLineValueInfo::one_of(std::vector<std::string> values)
{
    return CommandLineValueInfo{.type = CommandLineType::String, .choices = std::move(values)};
}

//=============================================================================================================

//=============================================================================================================
/**
 * @brief The state of a CommandLineParser: its options and arguments, and what the last parse() found.
 */
struct CommandLineParser::Data
{
    /** @brief A positional argument, for the help text and --describe-json. */
    struct Positional
    {
        std::string name;
        std::string description;
        CommandLineValueInfo info;
    };

    /** @return The index into m_options of the option named @p name, or npos. */
    std::size_t find(std::string_view name) const
    {
        for (std::size_t i = 0; i < m_options.size(); ++i) {
            if (std::ranges::find(m_options[i].names, name) != m_options[i].names.end())
                return i;
        }
        return std::string::npos;
    }

    std::string m_description;
    std::vector<std::string> m_effects;
    JSONObject m_resultSchema;
    bool m_json = false;
    bool m_progress = false;
    bool m_automaticProgress = false;
    bool m_describe = false;
    std::vector<CommandLineOption> m_options;
    std::vector<Positional> m_positionalHelp;
    std::vector<std::vector<std::string>> m_values; // per option, the values given; a flag gets one empty value
    std::vector<std::string> m_positional;
    std::string m_error;
};

//=============================================================================================================

CommandLineParser::CommandLineParser(std::string description)
: m_data(std::make_unique<Data>())
{
    m_data->m_description = std::move(description);
}

//=============================================================================================================

CommandLineParser::~CommandLineParser() = default;

CommandLineParser::CommandLineParser(CommandLineParser&& other) noexcept = default;

CommandLineParser& CommandLineParser::operator=(CommandLineParser&& other) noexcept = default;

//=============================================================================================================

const std::vector<std::string>& CommandLineParser::positional_arguments() const
{
    return m_data->m_positional;
}

//=============================================================================================================

const std::string& CommandLineParser::error_text() const
{
    return m_data->m_error;
}

//=============================================================================================================

bool CommandLineParser::describe_requested() const noexcept
{
    return m_data->m_describe;
}

//=============================================================================================================

void CommandLineParser::add_help_option()
{
    add_option({{"h", "help"}, "Displays help on commandline options.", {}, {}});
}

//=============================================================================================================

void CommandLineParser::add_version_option()
{
    add_option({{"v", "version"}, "Displays version information.", {}, {}});
}

//=============================================================================================================

bool CommandLineParser::add_option(CommandLineOption option)
{
    if (option.names.empty())
        return false;
    for (const std::string& name : option.names) {
        if (name.empty() || name.front() == '-' || m_data->find(name) != std::string::npos)
            return false;
    }
    m_data->m_options.push_back(std::move(option));
    m_data->m_values.emplace_back();
    return true;
}

//=============================================================================================================

void CommandLineParser::add_positional_argument(std::string name, std::string description, CommandLineValueInfo info)
{
    m_data->m_positionalHelp.push_back({std::move(name), std::move(description), std::move(info)});
}

//=============================================================================================================

void CommandLineParser::add_json_option(JSONObject result_schema)
{
    if (add_option({{"json"}, "Writes the result as JSON to standard output, errors as JSON to standard error.", {}, {}})) {
        m_data->m_json = true;
        m_data->m_resultSchema = std::move(result_schema);
        if (!m_data->m_progress) {
            add_progress_option();
            m_data->m_automaticProgress = m_data->m_progress;
        }
    }
}

//=============================================================================================================

void CommandLineParser::add_progress_option()
{
    // Tools reporting their own stages own the full sequence, in either registration order.
    m_data->m_automaticProgress = false;
    if (m_data->m_progress) {
        return;
    }
    if (add_option({{"progress"}, "How progress is reported: text, json (JSON lines on standard error) or none.", "mode", "text", CommandLineValueInfo::one_of({"text", "json", "none"})})) {
        m_data->m_progress = true;
    }
}

//=============================================================================================================

void CommandLineParser::set_effects(std::vector<std::string> effects)
{
    m_data->m_effects = std::move(effects);
}

//=============================================================================================================

bool CommandLineParser::parse(std::span<const std::string> args)
{
    for (auto& given : m_data->m_values)
        given.clear();
    m_data->m_positional.clear();
    m_data->m_error.clear();
    m_data->m_describe = false;

    bool optionsEnded = false;
    for (std::size_t i = 1; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (optionsEnded || arg.size() < 2 || arg.front() != '-') {
            m_data->m_positional.push_back(arg);
            continue;
        }
        if (arg == "--") {
            optionsEnded = true;
            continue;
        }
        const std::string_view body = std::string_view(arg).substr(arg.starts_with("--") ? 2 : 1);
        if (body == kDescribe) {
            m_data->m_describe = true;
            continue;
        }
        const std::size_t equals = body.find('=');
        const std::string_view name = body.substr(0, equals);
        const std::size_t index = m_data->find(name);
        if (index == std::string::npos) {
            m_data->m_error = "Unknown option '" + std::string(name) + "'.";
            return false;
        }
        const CommandLineOption& option = m_data->m_options[index];
        if (option.valueName.empty()) {
            if (equals != std::string_view::npos) {
                m_data->m_error = "Unexpected value after '" + std::string(name) + "'.";
                return false;
            }
            m_data->m_values[index].emplace_back();
        } else if (equals != std::string_view::npos) {
            m_data->m_values[index].emplace_back(body.substr(equals + 1));
        } else if (i + 1 < args.size()) {
            m_data->m_values[index].push_back(args[++i]);
        } else {
            m_data->m_error = "Missing value after '" + arg + "'.";
            return false;
        }
    }
    return true;
}

//=============================================================================================================

bool CommandLineParser::parse(int argc, const char* const* argv)
{
    std::vector<std::string> args(argv, argv + std::max(argc, 0));
    return parse(args);
}

//=============================================================================================================

void CommandLineParser::process(int argc, const char* const* argv, std::string_view name, std::string_view version)
{
    bool parsed = parse(argc, argv);
    if (parsed && m_data->m_progress && is_set("progress")) {
        const auto mode = value("progress");
        if (mode != "json" && mode != "text" && mode != "none") {
            m_data->m_error = "Choose --progress text, json or none.";
            parsed = false;
        }
    }
    // The description is asked for whatever else the command line holds
    const std::span<const char* const> given(argv, static_cast<std::size_t>(std::max(argc, 0)));
    if (m_data->m_describe || std::ranges::any_of(given.subspan(given.empty() ? 0 : 1), [](const char* arg) {
            const std::string_view text(arg);
            return text == "--describe-json" || text == "-describe-json";
        })) {
        std::println("{}", JSONDocument(describe_json(name, version)).to_json(JSONDocument::Indented));
        std::exit(0);
    }
    if (!parsed) {
        if (m_data->m_json && std::ranges::any_of(given, [](const char* arg) { return std::string_view(arg) == "--json"; })) {
            const JSONObject error{{"type", "error"}, {"code", "usage"}, {"message", m_data->m_error}, {"hint", std::format("{} --help lists the options.", name)}, {"exit_code", 1}};
            std::println(stderr, "{}", JSONDocument(error).to_json(JSONDocument::Compact));
            std::exit(1);
        }
        std::println(stderr, "{}", m_data->m_error);
        std::exit(1);
    }
    if (m_data->find("help") != std::string::npos && is_set("help")) {
        std::print("{}", help_text(name));
        std::exit(0);
    }
    if (m_data->find("version") != std::string::npos && is_set("version")) {
        std::println("{} {}", name, version);
        std::exit(0);
    }
    if (json_output()) {
        // Results that Log prints would interleave with the JSON on standard output
        Log::set_level(Log::Level::Warning);
    }
    if (m_data->m_automaticProgress && is_set("progress")) {
        progress(0.0, std::format("Starting {}", name));
    }
}

//=============================================================================================================

bool CommandLineParser::is_set(std::string_view name) const
{
    const std::size_t index = m_data->find(name);
    return index != std::string::npos && !m_data->m_values[index].empty();
}

//=============================================================================================================

std::string CommandLineParser::value(std::string_view name) const
{
    const std::size_t index = m_data->find(name);
    if (index == std::string::npos)
        return {};
    return m_data->m_values[index].empty() ? m_data->m_options[index].defaultValue : m_data->m_values[index].back();
}

//=============================================================================================================

std::vector<std::string> CommandLineParser::values(std::string_view name) const
{
    const std::size_t index = m_data->find(name);
    if (index == std::string::npos)
        return {};
    if (m_data->m_values[index].empty()) {
        if (m_data->m_options[index].defaultValue.empty())
            return {};
        return {m_data->m_options[index].defaultValue};
    }
    return m_data->m_values[index];
}

//=============================================================================================================

std::string CommandLineParser::help_text(std::string_view name) const
{
    std::string usage = "Usage: " + std::string(name);
    if (!m_data->m_options.empty())
        usage += " [options]";
    for (const Data::Positional& positional : m_data->m_positionalHelp)
        usage += " " + positional.name;
    std::string text = usage + "\n";
    if (!m_data->m_description.empty())
        text += m_data->m_description + "\n";

    std::vector<std::pair<std::string, std::string>> rows;
    for (const CommandLineOption& option : m_data->m_options) {
        std::string spelled;
        for (const std::string& optionName : option.names) {
            if (!spelled.empty())
                spelled += ", ";
            spelled += (optionName.size() == 1 ? "-" : "--") + optionName;
        }
        if (!option.valueName.empty())
            spelled += " <" + option.valueName + ">";
        std::string description = option.description;
        // A description that already names its default keeps its own wording
        if (!option.defaultValue.empty() && description.find("default") == std::string::npos) {
            const bool sentence = description.ends_with('.');
            if (sentence)
                description.pop_back();
            description += " (default: " + option.defaultValue + ")" + (sentence ? "." : "");
        }
        rows.emplace_back(std::move(spelled), std::move(description));
    }
    std::size_t width = 0;
    for (const auto& row : rows)
        width = std::max(width, row.first.size());
    for (const Data::Positional& positional : m_data->m_positionalHelp)
        width = std::max(width, positional.name.size());

    const auto table = [&](std::string_view heading, const std::vector<std::pair<std::string, std::string>>& entries) {
        if (entries.empty())
            return;
        text.append("\n").append(heading).append(":\n");
        for (const auto& [left, right] : entries)
            text.append("  ").append(left).append(width - left.size() + 2, ' ').append(right).append("\n");
    };
    rows.emplace_back("--describe-json", "Describes the tool as JSON (options, arguments, effects) and exits.");
    width = std::max(width, rows.back().first.size());
    table("Options", rows);
    std::vector<std::pair<std::string, std::string>> arguments;
    arguments.reserve(m_data->m_positionalHelp.size());
    for (const Data::Positional& positional : m_data->m_positionalHelp)
        arguments.emplace_back(positional.name, positional.description);
    table("Arguments", arguments);
    return text;
}

//=============================================================================================================

JSONObject CommandLineParser::describe_json(std::string_view name, std::string_view version) const
{
    JSONObject properties;
    JSONArray required;
    JSONArray options;
    bool writes = false;
    for (const CommandLineOption& option : m_data->m_options) {
        const std::string key = property_name(option);
        const bool flag = option.valueName.empty();
        JSONArray spelled;
        for (const std::string& optionName : option.names) {
            spelled.append((optionName.size() == 1 ? "-" : "--") + optionName);
        }
        options.append(JSONObject{{"name", key},
                                  {"flags", spelled},
                                  {"value_name", option.valueName},
                                  {"default", option.defaultValue},
                                  {"description", option.description}});
        // What a client of the description sets itself is no property of the input
        if (key == "help" || key == "version" || (m_data->m_json && key == "json") || (m_data->m_progress && key == "progress")) {
            continue;
        }
        JSONObject schema = value_schema(option.info, option.description, option.defaultValue, flag);
        schema.insert("x-option", (key.size() == 1 ? "-" : "--") + key);
        properties.insert(key, schema);
        if (option.info.required) {
            required.append(key);
        }
        writes = writes || option.info.path == CommandLinePathRole::Output;
    }
    JSONArray arguments;
    for (std::size_t i = 0; i < m_data->m_positionalHelp.size(); ++i) {
        const Data::Positional& positional = m_data->m_positionalHelp[i];
        std::string key = positional_property(positional.name);
        if (properties.contains(key)) {
            key += "_argument";
        }
        arguments.append(JSONObject{{"name", key}, {"placeholder", positional.name}, {"description", positional.description}});
        JSONObject schema = value_schema(positional.info, positional.description, {}, false);
        schema.insert("x-positional", static_cast<std::int64_t>(i));
        properties.insert(key, schema);
        if (positional.info.required) {
            required.append(key);
        }
        writes = writes || positional.info.path == CommandLinePathRole::Output;
    }
    JSONObject input{{"$schema", "https://json-schema.org/draft/2020-12/schema"},
                     {"type", "object"},
                     {"properties", properties},
                     {"additionalProperties", false}};
    if (!required.empty()) {
        input.insert("required", required);
    }
    std::vector<std::string> effects = m_data->m_effects;
    if (effects.empty()) {
        // Undeclared: what the paths say, else the tool may write
        effects = {"write_file"};
    }
    JSONObject description{{"schema", "mne-cpp.tool-description/1"},
                           {"name", name},
                           {"version", version},
                           {"description", m_data->m_description},
                           {"effects", JSONArray::from_string_list(effects)},
                           {"effects_declared", !m_data->m_effects.empty()},
                           {"writes_files", writes || std::ranges::find(effects, "write_file") != effects.end()},
                           {"json_result", m_data->m_json},
                           {"progress", m_data->m_progress},
                           {"input_schema", input}};
    if (m_data->m_json) {
        JSONObject result = m_data->m_resultSchema.empty() ? JSONObject{{"type", "object"}} : m_data->m_resultSchema;
        if (!result.contains("$schema")) {
            result.insert("$schema", "https://json-schema.org/draft/2020-12/schema");
        }
        description.insert("result_schema", result);
    }
    description.insert("options", options);
    description.insert("arguments", arguments);
    return description;
}

//=============================================================================================================

bool CommandLineParser::json_output() const
{
    return m_data->m_json && is_set("json");
}

//=============================================================================================================

std::string CommandLineParser::progress_mode() const
{
    if (!m_data->m_progress) {
        return "text";
    }
    const std::string mode = value("progress");
    return mode == "json" || mode == "none" ? mode : std::string("text");
}

//=============================================================================================================

void CommandLineParser::print_result(const JSONObject& result) const
{
    if (m_data->m_automaticProgress && is_set("progress")) {
        progress(1.0, "Result ready");
    }
    if (!json_output()) {
        return;
    }
    std::println("{}", JSONDocument(result).to_json(JSONDocument::Compact));
    std::fflush(stdout);
}

//=============================================================================================================

int CommandLineParser::fail(std::string_view code, std::string_view message, std::string_view hint, int exit_code) const
{
    if (json_output()) {
        JSONObject error{{"type", "error"}, {"code", code}, {"message", message}, {"exit_code", exit_code}};
        if (!hint.empty()) {
            error.insert("hint", hint);
        }
        std::println(stderr, "{}", JSONDocument(error).to_json(JSONDocument::Compact));
        std::fflush(stderr);
    } else {
        Log::critical("{}", message);
        if (!hint.empty()) {
            Log::critical("{}", hint);
        }
    }
    return exit_code;
}

//=============================================================================================================

int CommandLineParser::fail(const Error& error, int exit_code) const
{
    return fail(error_code_name(error.code), error.what(), {}, exit_code);
}

//=============================================================================================================

void CommandLineParser::progress(double fraction, std::string_view message) const
{
    const std::string mode = progress_mode();
    if (mode == "none") {
        return;
    }
    const double clamped = std::clamp(fraction, 0.0, 1.0);
    if (mode == "json") {
        std::println(stderr, "{}",
                     JSONDocument(JSONObject{{"type", "progress"}, {"progress", clamped}, {"total", 1.0}, {"message", message}}).to_json(JSONDocument::Compact));
    } else {
        std::println(stderr, "[{:3.0f}%] {}", clamped * 100.0, message);
    }
    std::fflush(stderr);
}
