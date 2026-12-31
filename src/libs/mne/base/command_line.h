//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     command_line.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Command-line parsing in standard C++, the counterpart of QCommandLineParser for the tools.
 *
 * Options are written --name value, --name=value or, for one-letter names, -n value. A single dash before a longer
 * name is accepted too (-fwd file), as MNE-C's tools spell their options. "--" ends the options; everything after it
 * and every argument that is not an option is positional.
 *
 * Every parser also answers --describe-json (T15.1): process() prints a description of the tool (its options and
 * arguments as JSON Schema 2020-12 with types, defaults, enums and path roles, its effects and whether it writes a
 * --json result or --progress json lines) and exits 0, so the MCP gateway can offer every tool to agents. A tool
 * that declares add_json_option() writes its result as JSON on standard output (print_result()) and its errors as
 * JSON on standard error (fail()); add_progress_option() lets it report progress as JSON lines (progress()).
 */

#ifndef BASE_COMMAND_LINE_H
#define BASE_COMMAND_LINE_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "base_global.h"
#include "error.h"
#include "json.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief The type of an option's value or of a positional argument, as --describe-json reports it.
 *
 * @since 3.0.0
 */
enum class CommandLineType : std::uint8_t
{
    Unspecified, /**< A string, for a flag a boolean. */
    String,      /**< Text. */
    Integer,     /**< A whole number. */
    Number,      /**< A number. */
    Path         /**< A file or folder; CommandLinePathRole says whether it is read or written. */
};

//=============================================================================================================
/**
 * @brief Whether a path the tool takes is read or written, so a client can check it against its read and write
 * roots.
 *
 * @since 3.0.0
 */
enum class CommandLinePathRole : std::uint8_t
{
    None,  /**< Not a path, or unknown. */
    Input, /**< The tool reads it. */
    Output /**< The tool writes it. */
};

//=============================================================================================================
/**
 * What --describe-json says about a value beyond its name: its type, choices, range, path role and whether it is
 * required or may be repeated. Only describes; the tool still checks its arguments itself.
 *
 * @snippet ex_base/main.cpp command_line_usage
 *
 * @brief The type information of an option's value or of a positional argument.
 *
 * @since 3.0.0
 */
struct BASESHARED_EXPORT CommandLineValueInfo
{
    CommandLineType type = CommandLineType::Unspecified;  /**< The type of the value. */
    CommandLinePathRole path = CommandLinePathRole::None; /**< Whether a path is read or written; implies type Path. */
    std::vector<std::string> choices{};                   /**< The values allowed; empty for any. */
    std::optional<double> minimum{};                      /**< The smallest number allowed. */
    std::optional<double> maximum{};                      /**< The largest number allowed. */
    bool required = false;                                /**< Whether the tool needs it. */
    bool repeatable = false;                              /**< Whether it may be given several times. */

    /** @return A file the tool reads. @param[in] needed Whether it is required. @since 3.0.0 */
    [[nodiscard]] static CommandLineValueInfo input_file(bool needed = false);

    /** @return A file the tool writes. @param[in] needed Whether it is required. @since 3.0.0 */
    [[nodiscard]] static CommandLineValueInfo output_file(bool needed = false);

    /** @param[in] low Smallest value, if any. @param[in] high Largest value, if any. @return A whole number in [@p low, @p high]. @since 3.0.0 */
    [[nodiscard]] static CommandLineValueInfo integer(std::optional<double> low = std::nullopt, std::optional<double> high = std::nullopt);

    /** @param[in] low Smallest value, if any. @param[in] high Largest value, if any. @return A number in [@p low, @p high]. @since 3.0.0 */
    [[nodiscard]] static CommandLineValueInfo number(std::optional<double> low = std::nullopt, std::optional<double> high = std::nullopt);

    /** @param[in] values The allowed values. @return One of @p values. @since 3.0.0 */
    [[nodiscard]] static CommandLineValueInfo one_of(std::vector<std::string> values);
};

//=============================================================================================================
/**
 * One option: a flag if it has no value name, otherwise an option that takes a value.
 *
 * @snippet ex_base/main.cpp command_line_usage
 *
 * @brief An option of a CommandLineParser.
 *
 * @since 3.0.0
 */
struct CommandLineOption
{
    std::vector<std::string> names; /**< Names without dashes, e.g. {"r", "repeats"}. */
    std::string description;        /**< One line for the help text. */
    std::string valueName;          /**< Placeholder of the value in the help text; empty for a flag. */
    std::string defaultValue;       /**< Value when the option is not given. */
    CommandLineValueInfo info{};    /**< Type, range and path role for --describe-json (since 3.0.0). */
};

//=============================================================================================================
/**
 * Parses a tool's command line against the options it declares and writes its help and version texts.
 *
 * @snippet ex_base/main.cpp command_line_usage
 *
 * @brief Command-line parser for the tools, without Qt.
 *
 * @since 3.0.0
 */
class BASESHARED_EXPORT CommandLineParser
{
public:
    //=========================================================================================================
    /**
     * @param[in] description   What the tool does, printed by --help.
     */
    explicit CommandLineParser(std::string description = {});

    ~CommandLineParser();
    /** Moves. @param[in] other The parser moved from; it may only be destroyed or assigned to. @since 3.0.0 */
    CommandLineParser(CommandLineParser&& other) noexcept;

    /** Moves. @param[in] other The parser moved from; it may only be destroyed or assigned to. @return This parser. @since 3.0.0 */
    CommandLineParser& operator=(CommandLineParser&& other) noexcept;

    /** Adds -h and --help, which print the help text. */
    void add_help_option();

    /** Adds -v and --version, which print the tool's name and version. */
    void add_version_option();

    //=========================================================================================================
    /**
     * Declares an option.
     *
     * @param[in] option   The option; none of its names may be declared already.
     *
     * @return false if the option has no name or a name is taken.
     */
    bool add_option(CommandLineOption option);

    //=========================================================================================================
    /**
     * Names a positional argument in the help text.
     *
     * @param[in] name          Placeholder, e.g. "file".
     * @param[in] description   One line for the help text.
     * @param[in] info          Its type, path role and whether it is required or repeated, for --describe-json.
     */
    void add_positional_argument(std::string name, std::string description, CommandLineValueInfo info = {});

    //=========================================================================================================
    /**
     * Adds --json: the tool writes its result as one JSON object on standard output (print_result()) instead of
     * text, and its errors as JSON on standard error (fail()). process() keeps Log's results off standard output
     * while --json is given. With an explicit --progress mode, process() reports the start and print_result()
     * reports readiness. Call add_progress_option() for tools that report their own stages instead.
     *
     * @param[in] result_schema     The JSON Schema of the result; empty for an object without one.
     *
     * @since 3.0.0
     */
    void add_json_option(JSONObject result_schema = {});

    /** Adds --progress <text|json|none>: how progress() reports, json as JSON lines on standard error. @since 3.0.0 */
    void add_progress_option();

    //=========================================================================================================
    /**
     * Declares what running the tool may do, for --describe-json and the MCP gateway's consent: the effect names of
     * the command registry ("observe" for a tool that only reads and prints, "write_file", "network", ...). A tool
     * that declares none is described by its output paths, or as "write_file" when it has none: it may write.
     *
     * @param[in] effects   The effect names.
     *
     * @since 3.0.0
     */
    void set_effects(std::vector<std::string> effects);

    //=========================================================================================================
    /**
     * Parses @p args; args[0] is the program and is skipped. Parsing again starts afresh.
     *
     * @param[in] args   The arguments.
     *
     * @return false on an unknown option or a missing value; error_text() says which.
     */
    bool parse(std::span<const std::string> args);

    //=========================================================================================================
    /**
     * Parses main()'s arguments; see parse(std::span<const std::string>).
     *
     * @param[in] argc   Argument count.
     * @param[in] argv   Arguments; argv[0] is the program.
     *
     * @return false on an unknown option or a missing value.
     */
    bool parse(int argc, const char* const* argv);

    //=========================================================================================================
    /**
     * Parses main()'s arguments like QCommandLineParser::process(): prints the help or version text and exits
     * with 0 when asked for, prints the error and exits with 1 when parsing fails, and returns otherwise.
     *
     * @param[in] argc      Argument count.
     * @param[in] argv      Arguments.
     * @param[in] name      The tool's name.
     * @param[in] version   The tool's version.
     */
    void process(int argc, const char* const* argv, std::string_view name, std::string_view version);

    /**
     * @param[in] name   Any of the option's names.
     *
     * @return Whether the option was given.
     */
    bool is_set(std::string_view name) const;

    /**
     * @param[in] name   Any of the option's names.
     *
     * @return The option's last value, or its default value if it was not given.
     */
    std::string value(std::string_view name) const;

    /**
     * @param[in] name   Any of the option's names.
     *
     * @return Every value of the option in order, or its default value if it was not given.
     */
    std::vector<std::string> values(std::string_view name) const;

    /** @return The arguments that are not options, in order. */
    const std::vector<std::string>& positional_arguments() const;

    /** @return Why the last parse() failed; empty if it did not. */
    const std::string& error_text() const;

    /**
     * @param[in] name   The tool's name, for the usage line.
     *
     * @return The help text.
     */
    std::string help_text(std::string_view name) const;

    /** @return Whether the last parse() saw --describe-json; a tool that calls parse() itself prints describe_json() then. @since 3.0.0 */
    [[nodiscard]] bool describe_requested() const noexcept;

    //=========================================================================================================
    /**
     * The description --describe-json prints: {"schema": "mne-cpp.tool-description/1", "name", "version",
     * "description", "effects", "effects_declared", "json_result", "progress", "input_schema" (the options and
     * positional arguments as a JSON Schema 2020-12 object; each property names its option in "x-option" or its
     * position in "x-positional", a path its role in "x-path"), "result_schema" (with --json), "options",
     * "arguments"}. --help, --version and --describe-json, --json and --progress are not properties: a client sets
     * them itself.
     *
     * @param[in] name      The tool's name.
     * @param[in] version   The tool's version.
     *
     * @return The description.
     *
     * @since 3.0.0
     */
    [[nodiscard]] JSONObject describe_json(std::string_view name, std::string_view version) const;

    /** @return Whether --json was given (and declared with add_json_option()). @since 3.0.0 */
    [[nodiscard]] bool json_output() const;

    /** @return The --progress mode: "json", "none" or "text" (also when the tool has no --progress). @since 3.0.0 */
    [[nodiscard]] std::string progress_mode() const;

    //=========================================================================================================
    /**
     * Writes the tool's result as one line of compact JSON on standard output; does nothing without --json.
     *
     * @param[in] result    The result, matching the schema given to add_json_option().
     *
     * @since 3.0.0
     */
    void print_result(const JSONObject& result) const;

    //=========================================================================================================
    /**
     * Reports an error and returns the exit code: with --json one line {"type": "error", "code", "message", "hint",
     * "exit_code"} on standard error, otherwise the message (and hint) as Log::critical.
     *
     * @param[in] code          A short code: "usage", or the name of an ErrorCode ("io", "format", "not_found",
     *                          "unsupported", "invalid_argument").
     * @param[in] message       What went wrong.
     * @param[in] hint          How to fix it; empty for none.
     * @param[in] exit_code     The exit code to return.
     *
     * @return @p exit_code.
     *
     * @since 3.0.0
     */
    int fail(std::string_view code, std::string_view message, std::string_view hint = {}, int exit_code = 1) const;

    //=========================================================================================================
    /**
     * Reports an Error of a reader or writer, with the name of its ErrorCode as code; see fail().
     *
     * @param[in] error         The error.
     * @param[in] exit_code     The exit code to return.
     *
     * @return @p exit_code.
     *
     * @since 3.0.0
     */
    int fail(const Error& error, int exit_code = 1) const;

    //=========================================================================================================
    /**
     * Reports progress: with --progress json one line {"type": "progress", "progress", "total": 1, "message"} on
     * standard error, with text (the default) "[ 42%] message" on standard error, with none nothing.
     *
     * @param[in] fraction  Done so far, 0 to 1.
     * @param[in] message   What the tool does now.
     *
     * @since 3.0.0
     */
    void progress(double fraction, std::string_view message = {}) const;

private:
    struct Data;
    std::unique_ptr<Data> m_data; /**< The options, arguments and what parse() found. */
};

} // namespace mne

#endif // BASE_COMMAND_LINE_H
