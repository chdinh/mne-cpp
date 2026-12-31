//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     cli_tools.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    MCPToolDirectory: discovery through --describe-json, the MCP tools, consent and runs of the tools.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "cli_tools.h"

#include <mne/engine/engine.h>
#include <mne/io/io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <format>
#include <fstream>
#include <optional>
#include <thread>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mcpgateway;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

constexpr std::string_view kDescriptionSchema = "mne-cpp.tool-description/1";
constexpr std::string_view kToolPrefix = "mne_tool_";
constexpr std::string_view kBatchName = "mne_batch";
constexpr int kMaxItems = 16;

/** Effects agents may use through a tool: reading, and writing files within the write roots. */
constexpr std::array<std::string_view, 2> kAllowedEffects{"observe", "write_file"};

/** Options a licence is accepted with: only the user accepts a licence, never an agent (D53). */
constexpr std::array<std::string_view, 2> kLicenceOptions{"accept-license", "accept_license"};

#if defined(_WIN32)
constexpr std::string_view kExecutableSuffix = ".exe";
#else
constexpr std::string_view kExecutableSuffix = "";
#endif

/** @return The text of a file, or empty. */
std::string read_text(const std::filesystem::path& file)
{
    std::ifstream in(file, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

/** @return Compact JSON of a value. */
std::string json_text(const JSONValue& value)
{
    if (value.is_object()) {
        return JSONDocument(value.to_object()).to_json(JSONDocument::Compact);
    }
    if (value.is_array()) {
        return JSONDocument(value.to_array()).to_json(JSONDocument::Compact);
    }
    const std::string wrapped = JSONDocument(JSONArray{value}).to_json(JSONDocument::Compact);
    return wrapped.substr(1, wrapped.size() - 2);
}

/** @return The modification time of a file as a number, or 0. */
std::int64_t modified(const std::filesystem::path& file)
{
    std::error_code error;
    const auto time = std::filesystem::last_write_time(file, error);
    return error ? 0 : static_cast<std::int64_t>(time.time_since_epoch().count());
}

/** @return Whether @p path lies in @p root (both absolute and normal). */
bool inside(const std::filesystem::path& path, const std::filesystem::path& root)
{
    if (path.empty() || root.empty()) {
        return false;
    }
    const std::filesystem::path relative = path.lexically_relative(root);
    return !relative.empty() && *relative.begin() != "..";
}

/** @return @p path made absolute against @p base and normal, symbolic links resolved where it exists. */
std::filesystem::path resolved(const std::filesystem::path& path, const std::filesystem::path& base)
{
    namespace fs = std::filesystem;
    if (path.empty() || (path.has_root_name() && !path.is_absolute())) {
        return {};
    }
    std::error_code error;
    const auto absolute = path.is_absolute() ? path : base / path;
    const auto canonical = fs::weakly_canonical(absolute, error);
    if (error || !canonical.is_absolute()) {
        return {};
    }
    // A dangling link is treated as a missing path by weakly_canonical. Opening it for output
    // would instead create its target, potentially outside the operator's granted folder.
    for (fs::path part = absolute; !part.empty() && part != part.root_path(); part = part.parent_path()) {
        const auto status = fs::symlink_status(part, error);
        if (status.type() == fs::file_type::not_found) {
            continue;
        }
        if (error || (fs::is_symlink(status) && !fs::exists(part, error))) {
            return {};
        }
        break;
    }
    return canonical;
}

/** @return @p text cut to @p limit bytes, without splitting a UTF-8 sequence. */
std::string limited(const std::string& text, std::size_t limit, bool& truncated)
{
    if (text.size() <= limit) {
        return text;
    }
    truncated = true;
    std::size_t end = limit;
    while (end > 0 && (static_cast<unsigned char>(text[end]) & 0xC0U) == 0x80U) {
        --end;
    }
    return text.substr(0, end) + "\n…";
}

/** @return The effects of a description. */
std::vector<std::string> effects_of(const JSONObject& description)
{
    return description["effects"].to_array().to_string_list();
}

/** @return Whether a tool only reads. */
bool read_only(const JSONObject& description)
{
    const std::vector<std::string> effects = effects_of(description);
    return !effects.empty() && std::ranges::all_of(effects, [](const std::string& effect) { return effect == "observe"; });
}

/** @return Whether a description is one the gateway can use. */
bool valid_description(const JSONObject& description, std::string_view executable, std::string& why)
{
    if (description["schema"].to_string() != kDescriptionSchema) {
        why = std::format("its --describe-json is not {}", kDescriptionSchema);
        return false;
    }
    if (description["name"].to_string() != executable) {
        why = std::format("it describes itself as '{}'", description["name"].to_string());
        return false;
    }
    const JSONObject& input = description["input_schema"].to_object();
    if (input["type"].to_string() != "object" || !input["properties"].is_object()) {
        why = "its input schema is no object schema";
        return false;
    }
    if (description["json_result"].to_bool(false) && !description["result_schema"].is_object()) {
        why = "it advertises --json without a result schema";
        return false;
    }
    return true;
}

/** @return The input schema an agent sees: without the licence options of D53. */
JSONObject agent_input_schema(const JSONObject& description)
{
    JSONObject input = description["input_schema"].to_object();
    JSONObject properties = input["properties"].to_object();
    for (const std::string_view option : kLicenceOptions) {
        properties.remove(option);
    }
    input.insert("properties", properties);
    JSONArray required;
    for (const std::string& name : input["required"].to_array().to_string_list()) {
        if (std::ranges::find(kLicenceOptions, name) == kLicenceOptions.end()) {
            required.append(name);
        }
    }
    // A gateway must know the selected subject tree before dispatch. Direct CLI callers
    // may still use their SUBJECT and SUBJECTS_DIR defaults.
    if (properties.contains("subjects-dir") && properties.contains("subject")) {
        for (const char* key : {"subjects-dir", "subject"}) {
            if (!required.contains(JSONValue(key))) {
                required.append(key);
            }
        }
    }
    if (!required.empty() || input.contains("required")) {
        input.insert("required", required);
    }
    return input;
}

/** @return A number as the command line spells it. */
std::string number_text(const JSONValue& value)
{
    if (value.is_integer()) {
        return std::to_string(value.to_integer());
    }
    return std::format("{}", value.to_double());
}

/** @return A scalar argument as text. */
std::string argument_text(const JSONValue& value)
{
    if (value.is_string()) {
        return value.to_std_string();
    }
    if (value.is_number()) {
        return number_text(value);
    }
    if (value.is_bool()) {
        return value.to_bool() ? "true" : "false";
    }
    return json_text(value);
}

/** Expose the installed names only. The argument schema remains that of each individual tool. */
JSONObject batch_tool(const JSONArray& names, bool canWrite)
{
    const JSONObject call{
        {"type", "object"},
        {"properties", JSONObject{{"name", JSONObject{{"type", "string"}, {"enum", names}}}, {"arguments", JSONObject{{"type", "object"}, {"description", "Arguments matching the selected tool's inputSchema."}}}}},
        {"required", JSONArray{"name", "arguments"}},
        {"additionalProperties", false}};
    const JSONObject items{{"type", "array"}, {"items", call}, {"minItems", 1}, {"maxItems", kMaxItems}};
    const JSONObject input{{"type", "object"}, {"properties", JSONObject{{"items", items}}}, {"required", JSONArray{"items"}}, {"additionalProperties", false}};
    const JSONObject itemResult{{"type", "object"}, {"required", JSONArray{"tool", "exit_code"}}, {"description", "The selected tool's structuredContent, in request order."}};
    const JSONObject result{
        {"type", "object"},
        {"properties", JSONObject{{"total", JSONObject{{"type", "integer"}}}, {"completed", JSONObject{{"type", "integer"}}}, {"items", JSONObject{{"type", "array"}, {"items", itemResult}}}}},
        {"required", JSONArray{"total", "completed", "items"}}};
    const JSONObject output{
        {"type", "object"},
        {"properties", JSONObject{{"result", result}, {"error", JSONObject{{"type", "object"}, {"description", "The failing index (zero based), phase, code, message and hint."}}}}},
        {"required", JSONArray{"result"}}};
    return JSONObject{{"name", kBatchName}, {"title", "Run a sequence of command-line tools"}, {"description", "Checks every item's arguments and access to files before starting. Runs in order with the same permissions as individual calls. "
                                                                                                               "Stops at the first failure or cancellation. Files already written remain. Use explicit input and output paths."},
                      {"inputSchema", input},
                      {"outputSchema", output},
                      {"annotations", JSONObject{{"readOnlyHint", !canWrite}, {"destructiveHint", canWrite}, {"idempotentHint", !canWrite}, {"openWorldHint", false}}}};
}

/** @brief A structured error of a call, before it becomes a CallToolResult. */
struct CallError
{
    std::string code;
    std::string message;
    std::string hint;
};

/** @return The CallToolResult of an error that kept the tool from running. */
JSONObject refused(std::string_view tool, const CallError& error)
{
    JSONObject structured{{"tool", tool},
                          {"exit_code", nullptr},
                          {"error", JSONObject{{"code", error.code}, {"message", error.message}, {"hint", error.hint}}}};
    std::string text = std::format("{} did not run ({}): {}", tool, error.code, error.message);
    if (!error.hint.empty()) {
        text += ". " + error.hint;
    }
    return JSONObject{{"content", JSONArray{JSONObject{{"type", "text"}, {"text", text}}}}, {"structuredContent", structured}, {"isError", true}};
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

MCPToolDirectory::MCPToolDirectory(Options options)
: m_options(std::move(options))
{
    for (const auto& roots : {&m_options.read_roots, &m_options.write_roots}) {
        for (const auto& root : *roots) {
            std::error_code error;
            const auto target = std::filesystem::canonical(root, error);
            m_rootTargets.emplace(root, !error && std::filesystem::is_directory(target, error) ? target : std::filesystem::path{});
        }
    }
}

//=============================================================================================================

std::string MCPToolDirectory::tool_name(std::string_view executable)
{
    std::string_view stem = executable;
    if (stem.starts_with("mne_")) {
        stem.remove_prefix(4);
    }
    return std::string(kToolPrefix) + std::string(stem);
}

//=============================================================================================================

std::vector<std::filesystem::path> MCPToolDirectory::candidates() const
{
    std::vector<std::filesystem::path> found;
    std::error_code error;
    for (const std::filesystem::path& file : m_options.files) {
        if (std::filesystem::is_regular_file(file, error)) {
            found.push_back(file);
        }
    }
    if (m_options.dir.empty() || !std::filesystem::is_directory(m_options.dir, error)) {
        return found;
    }
    const auto skipped = [&](const std::string& name) {
        return std::ranges::find(m_options.skip, name) != m_options.skip.end();
    };
    if (!m_options.names.empty()) {
        for (const std::string& name : m_options.names) {
            const std::filesystem::path file = m_options.dir / (name + std::string(kExecutableSuffix));
            if (!skipped(name) && std::filesystem::is_regular_file(file, error)) {
                found.push_back(file);
            }
        }
        return found;
    }
    for (const auto& entry : std::filesystem::directory_iterator(m_options.dir, error)) {
        const std::filesystem::path& file = entry.path();
        const std::string filename = file.filename().string();
        if (!filename.starts_with("mne_") || !filename.ends_with(kExecutableSuffix) || !entry.is_regular_file(error)) {
            continue;
        }
#if !defined(_WIN32)
        if ((entry.status(error).permissions() & std::filesystem::perms::owner_exec) == std::filesystem::perms::none) {
            continue;
        }
#endif
        if (!skipped(file.stem().string())) {
            found.push_back(file);
        }
    }
    return found;
}

//=============================================================================================================

JSONObject MCPToolDirectory::describe(const std::filesystem::path& path, std::string& why) const
{
    const std::string executable = path.stem().string();
    const std::int64_t mtime = modified(path);
    std::error_code error;
    const std::int64_t size = static_cast<std::int64_t>(std::filesystem::file_size(path, error));
    const std::filesystem::path cached = m_options.cache_dir.empty() ? std::filesystem::path() : m_options.cache_dir / (executable + ".describe.json");
    if (!cached.empty()) {
        const JSONDocument document = JSONDocument::from_json(read_text(cached));
        if (document.is_object()) {
            const JSONObject& entry = document.object();
            if (entry["path"].to_string() == path.generic_string() && entry["mtime"].to_integer() == mtime && entry["size"].to_integer() == size &&
                valid_description(entry["description"].to_object(), executable, why)) {
                return entry["description"].to_object();
            }
        }
    }
    const std::vector<std::string> args{"--describe-json"};
    ProcessOptions options;
    options.timeout = m_options.describe_timeout;
    const ProcessResult run = run_process(path, args, options);
    if (!run.ok()) {
        why = run.timed_out ? "--describe-json timed out" : std::format("--describe-json failed (exit code {})", run.exit_code);
        return {};
    }
    JSONParseError parseError;
    const JSONDocument document = JSONDocument::from_json(run.std_out, &parseError);
    if (parseError.error != JSONParseError::NoError || !document.is_object()) {
        why = "--describe-json wrote no JSON object";
        return {};
    }
    if (!valid_description(document.object(), executable, why)) {
        return {};
    }
    if (!cached.empty()) {
        std::filesystem::create_directories(cached.parent_path(), error);
        const std::filesystem::path temporary = cached.string() + ".tmp";
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            out << JSONDocument(JSONObject{{"path", path.generic_string()}, {"mtime", mtime}, {"size", size}, {"description", document.object()}}).to_json();
        }
        std::filesystem::rename(temporary, cached, error);
    }
    return document.object();
}

//=============================================================================================================

void MCPToolDirectory::discover()
{
    const std::vector<std::filesystem::path> files = candidates();
    std::vector<JSONObject> descriptions(files.size());
    std::vector<std::string> reasons(files.size());
    std::atomic<std::size_t> next{0};
    const std::size_t workers = std::min<std::size_t>(files.size(), std::max(1U, std::thread::hardware_concurrency()));
    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (std::size_t w = 0; w < workers; ++w) {
        threads.emplace_back([&] {
            for (std::size_t i = next++; i < files.size(); i = next++) {
                descriptions[i] = describe(files[i], reasons[i]);
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    std::map<std::string, Tool, std::less<>> tools;
    std::vector<std::string> skipped;
    for (std::size_t i = 0; i < files.size(); ++i) {
        const std::string executable = files[i].stem().string();
        if (descriptions[i].empty()) {
            skipped.push_back(std::format("{}: {}", executable, reasons[i]));
            continue;
        }
        const std::vector<std::string> effects = effects_of(descriptions[i]);
        if (const auto other = std::ranges::find_if(effects, [](const std::string& effect) { return std::ranges::find(kAllowedEffects, effect) == kAllowedEffects.end(); });
            other != effects.end()) {
            skipped.push_back(std::format("{}: effect '{}' is not offered to agents (acquisition goes through MNE Scan)", executable, *other));
            continue;
        }
        tools.emplace(tool_name(executable), Tool{executable, files[i], descriptions[i]});
    }
    const std::lock_guard lock(m_mutex);
    m_tools = std::move(tools);
    m_skipped = std::move(skipped);
}

//=============================================================================================================

std::vector<std::string> MCPToolDirectory::skipped() const
{
    const std::lock_guard lock(m_mutex);
    return m_skipped;
}

//=============================================================================================================

bool MCPToolDirectory::has(std::string_view name) const
{
    const std::lock_guard lock(m_mutex);
    return name == kBatchName ? !m_tools.empty() : m_tools.contains(name);
}

//=============================================================================================================

JSONArray MCPToolDirectory::tools() const
{
    const std::lock_guard lock(m_mutex);
    JSONArray list;
    if (!m_tools.empty()) {
        JSONArray names;
        bool writes = false;
        for (const auto& [name, tool] : m_tools) {
            names.append(name);
            writes |= tool.description["writes_files"].to_bool(!read_only(tool.description));
        }
        list.append(batch_tool(names, writes && !m_options.write_roots.empty()));
    }
    for (const auto& [name, tool] : m_tools) {
        const JSONObject& description = tool.description;
        const bool readOnly = read_only(description);
        const bool writes = description["writes_files"].to_bool(!readOnly);
        std::string text = description["description"].to_std_string();
        text += std::format("\n\nThe command-line tool {} of MNE-CPP {}, run as a process; ", tool.executable, description["version"].to_string());
        text += readOnly ? "it only reads. " : "it may write files. ";
        text += "Paths are files on this computer: inputs within the read roots of the gateway";
        text += writes ? ", outputs within its write roots; it runs only when the user gave the gateway a write root (--write-root)." : ".";
        if (description["json_result"].to_bool(false)) {
            text += " Its result is structured (structuredContent.result).";
        }
        if (description["progress"].to_bool(false)) {
            text += " It reports progress.";
        }
        JSONObject result = description["result_schema"].to_object(
            JSONObject{{"type", "object"}, {"additionalProperties", true}, {"description", "The tool writes no structured result; see stdout."}});
        result.remove("$schema");
        const JSONObject outputSchema{
            {"type", "object"},
            {"properties",
             JSONObject{{"tool", JSONObject{{"type", "string"}, {"description", "The executable that ran."}}},
                        {"exit_code",
                         JSONObject{{"anyOf", JSONArray{JSONObject{{"type", "integer"}}, JSONObject{{"type", "null"}}}}, {"description", "Its exit code; null if it did not run or was stopped."}}},
                        {"result", result},
                        {"stdout", JSONObject{{"type", "string"}, {"description", "Its standard output, unless it is the result."}}},
                        {"stderr", JSONObject{{"type", "string"}, {"description", "Its standard error without progress lines."}}},
                        {"error", JSONObject{{"type", "object"}, {"description", "Why it failed or did not run: code, message, hint."}}},
                        {"truncated", JSONObject{{"type", "boolean"}, {"description", "Whether stdout or stderr were shortened."}}}}},
            {"required", JSONArray{"tool", "exit_code"}}};
        list.append(JSONObject{{"name", name},
                               {"title", tool.executable},
                               {"description", text},
                               {"inputSchema", agent_input_schema(description)},
                               {"outputSchema", outputSchema},
                               {"annotations", JSONObject{{"title", tool.executable}, {"readOnlyHint", readOnly}, {"destructiveHint", writes}, {"idempotentHint", readOnly}, {"openWorldHint", false}}}});
    }
    return list;
}

//=============================================================================================================

JSONObject MCPToolDirectory::call(std::string_view name, const JSONObject& arguments, const MCPCallContext& context) const
{
    return name == kBatchName ? runBatch(arguments, context) : runOne(name, arguments, context, Phase::Execute);
}

//=============================================================================================================

JSONObject MCPToolDirectory::runBatch(const JSONObject& arguments, const MCPCallContext& context) const
{
    const auto& items = arguments["items"].to_array();
    const auto total = static_cast<std::int64_t>(items.size());
    JSONArray results;
    std::int64_t completed = 0;
    const auto finish = [&](JSONObject error = {}) {
        std::string text = std::format("Completed {} of {} tools.", completed, total);
        JSONObject summary{{"result", JSONObject{{"total", total}, {"completed", completed}, {"items", results}}}};
        if (!error.empty()) {
            text += std::format(" {}", error["message"].to_string());
            if (!error["hint"].to_string().empty()) {
                text += " " + error["hint"].to_std_string();
            }
            summary.insert("error", error);
        }
        return JSONObject{{"content", JSONArray{JSONObject{{"type", "text"}, {"text", text}}}}, {"structuredContent", summary}, {"isError", !error.empty()}};
    };
    if (arguments.size() != 1 || items.empty() || total > kMaxItems) {
        return finish(JSONObject{{"code", "invalid_params"}, {"phase", "validate"}, {"message", std::format("Provide only items, an array of 1 to {} command-line calls.", kMaxItems)}});
    }
    // Check *all* permissions before the first side effect. Recheck each path at execution:
    // a previous tool, or a concurrent change, may have altered the filesystem.
    for (const Phase phase : {Phase::Validate, Phase::Execute}) {
        for (std::size_t i = 0; i < items.size(); ++i) {
            const auto& item = items[i].to_object();
            const auto name = item["name"].to_string();
            const auto index = static_cast<std::int64_t>(i);
            const auto failItem = [&](JSONObject error) {
                error.insert("index", index);
                error.insert("phase", phase == Phase::Validate ? "validate" : "execute");
                error.insert("message", std::format("Item {} ({}): {}", i + 1, name, error["message"].to_string()));
                return finish(error);
            };
            if (context.is_cancelled()) {
                return failItem(JSONObject{{"code", "cancelled"}, {"message", "The client cancelled the batch."}});
            }
            if (item.size() != 2 || name.empty() || !item["arguments"].is_object()) {
                return failItem(JSONObject{{"code", "invalid_params"}, {"message", "Each item needs a tool name and an arguments object."}});
            }
            const auto label = std::format("Item {} of {} ({})", i + 1, total, name);
            MCPCallContext child = context;
            double previous = static_cast<double>(i);
            child.progress = [&](double done, double count, std::string_view message) {
                // Reserve the next integer for a validated result. A subprocess can
                // report 100% and still fail to produce the result it promised.
                if (done > 0 && done < count) {
                    const double progress = static_cast<double>(i) + done / count;
                    if (progress > previous && progress < static_cast<double>(i + 1)) {
                        previous = progress;
                        context.report(progress, static_cast<double>(total), std::format("{}: {}", label, message));
                    }
                }
            };
            if (phase == Phase::Execute) {
                context.report(static_cast<double>(i), static_cast<double>(total), label);
            }
            // runOne only looks in the registry of CLI executables. No application, control,
            // recursive batch, shell or agent-supplied executable path is accepted here.
            const auto called = runOne(name, item["arguments"].to_object(), child, phase);
            const auto& result = called["structuredContent"].to_object();
            if (phase == Phase::Execute) {
                results.append(result);
            }
            if (called["isError"].to_bool(false)) {
                return failItem(result["error"].to_object());
            }
            if (phase == Phase::Execute) {
                ++completed;
            }
        }
    }
    context.report(static_cast<double>(total), static_cast<double>(total), "All tools completed");
    return finish();
}

//=============================================================================================================

JSONObject MCPToolDirectory::runOne(std::string_view name, const JSONObject& arguments, const MCPCallContext& context, Phase phase) const
{
    Tool tool;
    {
        const std::lock_guard lock(m_mutex);
        const auto it = m_tools.find(name);
        if (it == m_tools.end()) {
            return refused(name, CallError{"unknown_tool", std::format("no command-line tool '{}'", name), "tools/list lists them."});
        }
        tool = it->second;
    }
    const JSONObject& description = tool.description;
    for (const std::string_view option : kLicenceOptions) {
        if (arguments.contains(option)) {
            return refused(tool.executable, CallError{"forbidden", "an agent cannot accept a licence for the user", "The user accepts it once in the Models panel or with --accept-license on the command line (D53)."});
        }
    }
    const JSONObject input = agent_input_schema(description);
    if (const std::vector<std::string> problems = check_json_schema(JSONValue(arguments), input); !problems.empty()) {
        std::string message;
        for (const std::string& problem : problems) {
            message += (message.empty() ? "" : "; ") + problem;
        }
        return refused(tool.executable, CallError{"invalid_params", message, "The input schema of the tool says what it takes."});
    }
    const bool writes = description["writes_files"].to_bool(!read_only(description));
    if (writes && m_options.write_roots.empty()) {
        return refused(tool.executable,
                       CallError{"forbidden", std::format("{} may write files, and the user has not let agents write anywhere", tool.executable),
                                 "Agents run tools that write only when the user starts the gateway with a write root: add --write-root <folder> to "
                                 "the command of mne_mcp in the MCP client. Tools that only read keep working."});
    }
    std::error_code error;
    const std::filesystem::path base = !m_options.write_roots.empty() ? m_options.write_roots.front()
        : !m_options.read_roots.empty()                               ? m_options.read_roots.front()
                                                                      : std::filesystem::current_path(error);
    // A configured folder may itself be a link or junction. Retargeting it cannot
    // grant a different location to a later call or a later item in this batch.
    for (const auto& [root, target] : m_rootTargets) {
        if (target.empty() || std::filesystem::canonical(root, error) != target || error || !std::filesystem::is_directory(target, error)) {
            return refused(tool.executable, CallError{"forbidden", std::format("The granted folder '{}' is unavailable or points to a different location.", utf8_from_path(root)), "Restore the original folder or restart the gateway with the intended read and write roots."});
        }
    }
    std::vector<std::filesystem::path> readable;
    std::vector<std::filesystem::path> writable;
    for (const auto& root : m_options.write_roots) {
        writable.push_back(m_rootTargets.at(root));
        readable.push_back(writable.back());
    }
    for (const auto& root : m_options.read_roots) {
        readable.push_back(m_rootTargets.at(root));
    }
    const auto check_path = [&](const std::string& key, const std::filesystem::path& requested, std::string_view role) -> std::optional<CallError> {
        const std::filesystem::path path = resolved(requested, base);
        if (path.empty()) {
            return CallError{"forbidden", std::format("Cannot resolve '{}' for {}.", utf8_from_path(requested), key),
                             "Use a nonempty path inside a configured root. Check for broken links and inaccessible folders."};
        }
        const std::vector<std::filesystem::path>& roots = role == "output" ? writable : readable;
        if (std::ranges::any_of(roots, [&](const std::filesystem::path& root) { return inside(path, root); })) {
            return std::nullopt;
        }
        return CallError{"forbidden", std::format("'{}' ({}) lies outside the {} roots", utf8_from_path(path), key, role == "output" ? "write" : "read"),
                         role == "output" ? "Write within a --write-root of mne_mcp." : "Read within a --read-root or --write-root of mne_mcp."};
    };

    const auto subject = arguments["subject"].to_std_string();
    const auto subjectsDir = arguments["subjects-dir"].to_std_string();
    const JSONObject& properties = input["properties"].to_object();
    const bool usesSubject = properties.contains("subjects-dir") && properties.contains("subject");
    if (usesSubject && (subjectsDir.empty() || subject.empty() || subject == "." || subject == ".." || subject.find_first_of("/\\:") != std::string::npos)) {
        return refused(tool.executable, CallError{"invalid_params", "Choose a subjects directory and one subject name.", "Put the folder in subjects-dir and use a single name such as sample in subject."});
    }

    // The command line, in the order of the input schema
    std::vector<std::string> args;
    std::map<std::int64_t, std::vector<std::string>> positionals;
    for (const auto& [key, schemaValue] : properties) {
        if (!arguments.contains(key)) {
            continue;
        }
        const JSONObject& schema = schemaValue.to_object();
        const JSONValue& value = arguments[key];
        std::vector<JSONValue> values;
        if (value.is_array()) {
            for (const JSONValue& item : value.to_array()) {
                values.push_back(item);
            }
        } else {
            values.push_back(value);
        }
        for (const JSONValue& item : values) {
            if (item.is_string() && item.to_string().contains('\0')) {
                return refused(tool.executable, CallError{"invalid_params", std::format("{} includes a null character.", key), "Remove the null character before retrying."});
            }
            const auto role = schema["x-path"].to_string();
            if (role.empty()) {
                continue;
            }
            auto requested = path_from_utf8(item.to_std_string());
            if (usesSubject && key == "subjects-dir") {
                // Check the actual subject, so a grant can be limited to a single subject's folder.
                requested /= path_from_utf8(subject);
            }
            if (usesSubject && key == "mri" && !requested.has_parent_path()) {
                requested = path_from_utf8(subjectsDir) / path_from_utf8(subject) / "mri" / requested;
            }
            if (const auto outside = check_path(key, requested, role == "unknown" && writes ? "output" : role)) {
                return refused(tool.executable, *outside);
            }
            // The input of a BrainVision conversion also includes files named by
            // the header. Check each path before the format reader opens it.
            const auto extension = utf8_from_path(requested.extension());
            if (role == "input" && (key == "vhdr" || iequals(extension, ".vhdr") || iequals(extension, ".ahdr"))) {
                const auto header = requested.is_absolute() ? requested : base / requested;
                if (phase != Phase::Validate || std::filesystem::exists(header, error)) {
                    BrainVisionReader reader;
                    std::optional<CallError> denied;
                    if (!reader.open_checked(header, [&](const std::filesystem::path& inputFile) {
                            denied = check_path(key, inputFile, "input");
                            return denied ? std::filesystem::path{} : inputFile;
                        })) {
                        if (denied) {
                            return refused(tool.executable, *denied);
                        }
                        return refused(tool.executable, CallError{"invalid_params", "Cannot read the BrainVision recording.", "Check the header, binary data and any declared markers."});
                    }
                }
            }
            if (usesSubject && key == "subjects-dir" && role == "output") {
                // Refuse a linked output folder leading out of the selected tree.
                if (properties.contains("mri") || properties.contains("flash-dir")) {
                    if (const auto outside = check_path(key, requested / "mri", role)) {
                        return refused(tool.executable, *outside);
                    }
                }
                if (!properties.contains("mri")) {
                    if (const auto outside = check_path(key, requested / "bem", role)) {
                        return refused(tool.executable, *outside);
                    }
                }
            }
            if (usesSubject && key == "mri" && role == "output") {
                if (requested.extension() == ".mgz" || requested.extension() == ".mgh") {
                    requested.replace_extension();
                }
                requested += "-neuromag";
                if (const auto outside = check_path(key, requested, role)) {
                    return refused(tool.executable, *outside);
                }
            }
        }
        if (schema.contains("x-positional")) {
            for (const JSONValue& item : values) {
                positionals[schema["x-positional"].to_integer()].push_back(argument_text(item));
            }
            continue;
        }
        const std::string option = schema["x-option"].to_std_string();
        if (schema["type"].to_string() == "boolean") {
            if (value.to_bool(false)) {
                args.push_back(option);
            }
            continue;
        }
        for (const JSONValue& item : values) {
            args.push_back(option);
            args.push_back(argument_text(item));
        }
    }
    const bool structured = description["json_result"].to_bool(false);
    if (structured) {
        args.emplace_back("--json");
    }
    if (description["progress"].to_bool(false)) {
        args.insert(args.end(), {"--progress", "json"});
    }
    if (!positionals.empty()) {
        // "--" only where a value could be taken for an option: not every tool reads it
        if (std::ranges::any_of(positionals, [](const auto& entry) { return std::ranges::any_of(entry.second, [](const std::string& text) { return text.starts_with('-'); }); })) {
            args.emplace_back("--");
        }
        for (const auto& [index, texts] : positionals) {
            args.insert(args.end(), texts.begin(), texts.end());
        }
    }

    if (phase == Phase::Validate) {
        return {};
    }
    if (context.is_cancelled()) {
        return refused(tool.executable, CallError{"cancelled", "The call was cancelled before launch.", "Check agent access before retrying."});
    }
    std::string out;
    std::string err;
    std::string pending;
    JSONObject reported;
    ProcessOptions options;
    options.working_dir = base;
    options.timeout = m_options.run_timeout;
    options.cancelled = [&context]() {
        return context.is_cancelled();
    };
    options.on_output = [&](ProcessChannel channel, std::string_view data) {
        if (channel == ProcessChannel::StdOut) {
            out += data;
            return;
        }
        pending += data;
        for (std::size_t end = pending.find('\n'); end != std::string::npos; end = pending.find('\n')) {
            const std::string line = pending.substr(0, end);
            pending.erase(0, end + 1);
            JSONParseError parseError;
            const JSONDocument document = line.starts_with('{') ? JSONDocument::from_json(line, &parseError) : JSONDocument();
            if (line.starts_with('{') && parseError.error == JSONParseError::NoError && document.is_object()) {
                const JSONObject& message = document.object();
                if (message["type"].to_string() == "progress") {
                    context.report(message["progress"].to_double(), message["total"].to_double(1.0), message["message"].to_string());
                    continue;
                }
                if (message["type"].to_string() == "error") {
                    reported = message.without({"type"});
                    continue;
                }
            }
            err += line + "\n";
        }
    };
    context.report(0.0, 1.0, std::format("{} started", tool.executable));
    const ProcessResult run = run_process(tool.path, args, options);
    err += pending;

    bool truncated = false;
    const bool exited = run.started && !run.timed_out && !run.cancelled && !run.crashed;
    JSONObject structuredContent{{"tool", tool.executable}, {"exit_code", exited ? JSONValue(run.exit_code) : JSONValue(nullptr)}};
    // --json promises one document. Never turn a stray log line or an incomplete scientific result into success.
    // A tool may still return a valid result on exit 1, for example when it found two files differ.
    std::optional<JSONObject> result;
    if (structured && exited) {
        JSONParseError parseError;
        const auto document = JSONDocument::from_json(out, &parseError);
        std::string issue;
        if (parseError.error != JSONParseError::NoError || !document.is_object()) {
            issue = "expected a single JSON object on standard output";
        } else if (const auto problems = check_json_schema(JSONValue(document.object()), description["result_schema"].to_object()); !problems.empty()) {
            issue = problems.front();
        } else {
            result = document.object();
        }
        if (run.ok() && reported.empty() && !issue.empty()) {
            reported = JSONObject{{"code", "invalid_result"}, {"message", std::format("{} returned an invalid --json result: {}", tool.executable, issue)}, {"hint", "Check the executable and its --describe-json result schema. Inspect any files it wrote before retrying."}};
        }
    }
    const bool success = run.ok() && reported.empty();
    if (result) {
        structuredContent.insert("result", *result);
    } else {
        structuredContent.insert("stdout", limited(out, m_options.output_limit, truncated));
    }
    structuredContent.insert("stderr", limited(err, m_options.output_limit, truncated));
    if (!success) {
        JSONObject failure = reported;
        if (!run.started) {
            failure = JSONObject{{"code", "not_started"}, {"message", run.error}};
        } else if (run.cancelled) {
            failure = JSONObject{{"code", "cancelled"}, {"message", "the client cancelled the run"}};
        } else if (run.timed_out) {
            failure = JSONObject{{"code", "timeout"}, {"message", std::format("it ran longer than {} s and was stopped", m_options.run_timeout.count() / 1000)}};
        } else if (run.crashed) {
            failure = JSONObject{{"code", "crashed"}, {"message", "it ended abnormally"}};
        } else if (failure.empty()) {
            failure = JSONObject{{"code", "failed"}, {"message", std::format("it exited with code {}", run.exit_code)}};
        }
        structuredContent.insert("error", failure);
    } else {
        context.report(1.0, 1.0, std::format("{} finished", tool.executable));
    }
    if (truncated) {
        structuredContent.insert("truncated", true);
    }
    std::string text;
    if (result) {
        text = json_text(*result);
    } else if (success) {
        text = structuredContent["stdout"].to_std_string();
        if (text.empty()) {
            text = std::format("{} finished.", tool.executable);
        }
    } else {
        const JSONObject& failure = structuredContent["error"].to_object();
        text = std::format("{} failed ({}): {}", tool.executable, failure["code"].to_string(), failure["message"].to_string());
        if (!failure["hint"].to_string().empty()) {
            text += ". " + failure["hint"].to_std_string();
        }
        if (const std::string tail = limited(err, 2000, truncated); !tail.empty()) {
            text += "\n" + tail;
        }
    }
    return JSONObject{{"content", JSONArray{JSONObject{{"type", "text"}, {"text", text}}}}, {"structuredContent", structuredContent}, {"isError", !success}};
}
