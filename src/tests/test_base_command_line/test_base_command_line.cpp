//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_base_command_line.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Tests CommandLineParser, also against the results of the QCommandLineParser it replaces in the tools
 *           (those of Qt 6.12, frozen when the test left Qt Test, TASK 26).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/command_line.h>
#include <mne/base/json.h>
#include <mne/base/log.h>
#include <mne/base/temporary_directory.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cstdio>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
/**
 * DECLARE CLASS TestBaseCommandLine
 *
 * @brief Tests the helpers in base/command_line.h.
 */
class TestBaseCommandLine
{
public:
    void optionsAndPositionals();
    void defaultsAndRepeatedValues();
    void errors();
    void declaringATakenNameFails();
    void helpTextListsEverything();
    void helpTextNamesADefaultOnce();
    void agreesWithQCommandLineParser_data();
    void agreesWithQCommandLineParser();
    void describesTheToolAsJson();
    void describesUndeclaredEffectsAsWriting();
    void recognisesDescribeJsonAnywhere();
    void reportsJsonResultsErrorsAndProgress();
    void namesEveryErrorCode();
    void movesWithItsOptions();

private:
    static CommandLineParser makeParser();
    static std::string standardError(const std::function<void()>& write);
};

//=============================================================================================================

CommandLineParser TestBaseCommandLine::makeParser()
{
    CommandLineParser parser("Test tool.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"quick"}, "Short runs.", {}, {}});
    parser.add_option({{"r", "repeats"}, "Runs per measurement.", "n", "3"});
    parser.add_option({{"fwd"}, "Forward solution.", "file", {}});
    return parser;
}

//=============================================================================================================

void TestBaseCommandLine::optionsAndPositionals()
{
    CommandLineParser parser = makeParser();
    const std::vector<std::string> args{"tool", "--quick", "-r", "5", "-fwd", "a.fif", "in.fif", "--", "--quick"};
    MNE_VERIFY(parser.parse(args));
    MNE_VERIFY(parser.is_set("quick"));
    MNE_VERIFY(parser.is_set("repeats"));
    MNE_COMPARE(parser.value("repeats"), std::string("5"));
    MNE_COMPARE(parser.value("r"), std::string("5"));
    MNE_COMPARE(parser.value("fwd"), std::string("a.fif"));
    MNE_COMPARE(parser.positional_arguments(), (std::vector<std::string>{"in.fif", "--quick"}));

    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool", "--repeats=7", "-"}));
    MNE_VERIFY(!parser.is_set("quick"));
    MNE_COMPARE(parser.value("repeats"), std::string("7"));
    MNE_COMPARE(parser.positional_arguments(), (std::vector<std::string>{"-"}));
}

//=============================================================================================================

void TestBaseCommandLine::defaultsAndRepeatedValues()
{
    CommandLineParser parser = makeParser();
    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool"}));
    MNE_VERIFY(!parser.is_set("repeats"));
    MNE_COMPARE(parser.value("repeats"), std::string("3"));
    MNE_COMPARE(parser.values("repeats"), (std::vector<std::string>{"3"}));
    MNE_VERIFY(parser.values("fwd").empty());
    MNE_VERIFY(parser.value("unknown").empty());

    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool", "--fwd", "a.fif", "--fwd", "-b.fif"}));
    MNE_COMPARE(parser.value("fwd"), std::string("-b.fif"));
    MNE_COMPARE(parser.values("fwd"), (std::vector<std::string>{"a.fif", "-b.fif"}));
}

//=============================================================================================================

void TestBaseCommandLine::errors()
{
    CommandLineParser parser = makeParser();
    MNE_VERIFY(!parser.parse(std::vector<std::string>{"tool", "--nope"}));
    MNE_COMPARE(parser.error_text(), std::string("Unknown option 'nope'."));
    MNE_VERIFY(!parser.parse(std::vector<std::string>{"tool", "--repeats"}));
    MNE_COMPARE(parser.error_text(), std::string("Missing value after '--repeats'."));
    MNE_VERIFY(!parser.parse(std::vector<std::string>{"tool", "--quick=1"}));
    MNE_COMPARE(parser.error_text(), std::string("Unexpected value after 'quick'."));
    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool"}));
    MNE_VERIFY(parser.error_text().empty());
}

//=============================================================================================================

void TestBaseCommandLine::declaringATakenNameFails()
{
    CommandLineParser parser = makeParser();
    MNE_VERIFY(!parser.add_option({{"repeats"}, "Again.", {}, {}}));
    MNE_VERIFY(!parser.add_option({{"x", "r"}, "Short name taken.", {}, {}}));
    MNE_VERIFY(!parser.add_option({{}, "No name.", {}, {}}));
    MNE_VERIFY(!parser.add_option({{"--dashes"}, "Dashes are not part of a name.", {}, {}}));
    MNE_VERIFY(parser.add_option({{"x"}, "Free.", {}, {}}));
}

//=============================================================================================================

void TestBaseCommandLine::helpTextListsEverything()
{
    CommandLineParser parser = makeParser();
    parser.add_positional_argument("input", "Raw data file.");
    const std::string help = parser.help_text("tool");
    MNE_VERIFY(help.starts_with("Usage: tool [options] input\nTest tool.\n"));
    for (const char* expected : {"-h, --help", "-v, --version", "--quick", "-r, --repeats <n>", "Runs per measurement (default: 3).",
                                 "--fwd <file>", "Arguments:", "input"}) {
        MNE_VERIFY2(help.find(expected) != std::string::npos, expected);
    }
}

//=============================================================================================================

void TestBaseCommandLine::helpTextNamesADefaultOnce()
{
    CommandLineParser parser;
    parser.add_option({{"snr"}, "Signal-to-noise ratio (default: 3.0).", "value", "3.0"});
    parser.add_option({{"frame"}, "\"head\" (default) or \"device\".", "frame", "head"});
    const std::string help = parser.help_text("tool");
    MNE_VERIFY(help.find("Signal-to-noise ratio (default: 3.0).\n") != std::string::npos);
    MNE_VERIFY(help.find("\"head\" (default) or \"device\".\n") != std::string::npos);
}

//=============================================================================================================

void TestBaseCommandLine::agreesWithQCommandLineParser_data()
{
    // What QCommandLineParser reports for quick, repeats and fwd (set, value) and the positional arguments
    using Strings = std::vector<std::string>;
    using Flags = std::vector<bool>;
    mne::test::add_column<Strings>("args");
    mne::test::add_column<Flags>("isSet");
    mne::test::add_column<Strings>("values");
    mne::test::add_column<Strings>("positional");
    mne::test::new_row("long with space") << Strings{"tool", "--repeats", "5", "x"} << Flags{false, true, false} << Strings{"", "5", ""}
                                          << Strings{"x"};
    mne::test::new_row("long with equals") << Strings{"tool", "--repeats=5", "--quick"} << Flags{true, true, false} << Strings{"", "5", ""}
                                           << Strings{};
    mne::test::new_row("short") << Strings{"tool", "-r", "9", "a", "b"} << Flags{false, true, false} << Strings{"", "9", ""} << Strings{"a", "b"};
    mne::test::new_row("value starting with a dash") << Strings{"tool", "--fwd", "-a.fif"} << Flags{false, false, true}
                                                     << Strings{"", "3", "-a.fif"} << Strings{};
    mne::test::new_row("end of options") << Strings{"tool", "--", "--quick", "-r"} << Flags{false, false, false} << Strings{"", "3", ""}
                                         << Strings{"--quick", "-r"};
    mne::test::new_row("repeated") << Strings{"tool", "-r", "1", "--repeats", "2"} << Flags{false, true, false} << Strings{"", "2", ""}
                                   << Strings{};
}

void TestBaseCommandLine::agreesWithQCommandLineParser()
{
    MNE_FETCH(std::vector<std::string>, args);
    MNE_FETCH(std::vector<bool>, isSet);
    MNE_FETCH(std::vector<std::string>, values);
    MNE_FETCH(std::vector<std::string>, positional);

    CommandLineParser parser = makeParser();
    MNE_VERIFY(parser.parse(args));

    const std::array<const char*, 3> names = {"quick", "repeats", "fwd"};
    for (std::size_t i = 0; i < names.size(); ++i) {
        MNE_COMPARE(parser.is_set(names[i]), static_cast<bool>(isSet[i]));
        MNE_COMPARE(parser.value(names[i]), values[i]);
    }
    MNE_COMPARE(parser.positional_arguments(), positional);
}

//=============================================================================================================

void TestBaseCommandLine::describesTheToolAsJson()
{
    CommandLineParser parser("Counts things.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"q", "quick"}, "Short runs.", {}, {}});
    parser.add_option({{"r", "repeats"}, "Runs per measurement.", "n", "3", CommandLineValueInfo::integer(1, 10)});
    parser.add_option({{"snr"}, "Signal-to-noise ratio.", "value", "3.5", CommandLineValueInfo::number(0)});
    parser.add_option({{"frame"}, "Coordinate frame.", "frame", "head", CommandLineValueInfo::one_of({"head", "device"})});
    parser.add_option({{"in"}, "Inputs.", "file", {}, CommandLineValueInfo{.type = CommandLineType::Path, .path = CommandLinePathRole::Input, .required = true, .repeatable = true}});
    parser.add_option({{"out"}, "Output.", "file", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"dir"}, "Some folder.", "dir", {}, CommandLineValueInfo{.type = CommandLineType::Path}});
    parser.add_positional_argument("<fiff file>", "The recording.", CommandLineValueInfo::input_file(true));
    parser.add_positional_argument("out", "A positional named like an option.");
    parser.add_json_option(JSONObject{{"type", "object"}, {"properties", JSONObject{{"count", JSONObject{{"type", "integer"}}}}}});
    parser.add_progress_option();
    parser.set_effects({"observe"});

    const JSONObject description = parser.describe_json("tool", "3.0.0");
    MNE_COMPARE(description["schema"].to_std_string(), std::string("mne-cpp.tool-description/1"));
    MNE_COMPARE(description["name"].to_std_string(), std::string("tool"));
    MNE_COMPARE(description["version"].to_std_string(), std::string("3.0.0"));
    MNE_COMPARE(description["description"].to_std_string(), std::string("Counts things."));
    MNE_COMPARE(description["effects"].to_array(), JSONArray{"observe"});
    MNE_COMPARE(description["effects_declared"].to_bool(false), true);
    MNE_COMPARE(description["writes_files"].to_bool(false), true);
    MNE_COMPARE(description["json_result"].to_bool(false), true);
    MNE_COMPARE(description["progress"].to_bool(false), true);
    MNE_COMPARE(description["result_schema"]["properties"]["count"]["type"].to_std_string(), std::string("integer"));
    MNE_COMPARE(description["result_schema"]["$schema"].to_std_string(), std::string("https://json-schema.org/draft/2020-12/schema"));

    const JSONObject& input = description["input_schema"].to_object();
    MNE_COMPARE(input["$schema"].to_std_string(), std::string("https://json-schema.org/draft/2020-12/schema"));
    MNE_COMPARE(input["additionalProperties"].to_bool(true), false);
    const JSONObject& properties = input["properties"].to_object();
    // What a client sets itself is no property
    for (const char* name : {"help", "version", "json", "progress"}) {
        MNE_VERIFY2(!properties.contains(name), name);
    }
    MNE_COMPARE(properties["quick"]["type"].to_std_string(), std::string("boolean"));
    MNE_COMPARE(properties["quick"]["x-option"].to_std_string(), std::string("--quick"));
    MNE_COMPARE(properties["quick"]["default"].to_bool(true), false);
    MNE_COMPARE(properties["repeats"]["type"].to_std_string(), std::string("integer"));
    MNE_COMPARE(properties["repeats"]["default"].to_integer(), std::int64_t{3});
    MNE_COMPARE(properties["repeats"]["minimum"].to_double(), 1.0);
    MNE_COMPARE(properties["repeats"]["maximum"].to_double(), 10.0);
    MNE_COMPARE(properties["snr"]["type"].to_std_string(), std::string("number"));
    MNE_COMPARE(properties["snr"]["default"].to_double(), 3.5);
    MNE_COMPARE(properties["frame"]["enum"].to_array(), (JSONArray{"head", "device"}));
    MNE_COMPARE(properties["frame"]["default"].to_std_string(), std::string("head"));
    MNE_COMPARE(properties["in"]["type"].to_std_string(), std::string("array"));
    MNE_COMPARE(properties["in"]["items"]["type"].to_std_string(), std::string("string"));
    MNE_COMPARE(properties["in"]["x-path"].to_std_string(), std::string("input"));
    MNE_COMPARE(properties["out"]["x-path"].to_std_string(), std::string("output"));
    MNE_COMPARE(properties["dir"]["x-path"].to_std_string(), std::string("unknown"));
    MNE_COMPARE(properties["fiff_file"]["x-positional"].to_integer(-1), std::int64_t{0});
    MNE_COMPARE(properties["fiff_file"]["x-path"].to_std_string(), std::string("input"));
    MNE_COMPARE(properties["out_argument"]["x-positional"].to_integer(-1), std::int64_t{1});
    MNE_COMPARE(input["required"].to_array(), (JSONArray{"in", "fiff_file"}));
    MNE_COMPARE(description["options"].to_array().size(), std::size_t{11});
    MNE_COMPARE(description["options"][2]["flags"].to_array(), (JSONArray{"-q", "--quick"}));
    MNE_COMPARE(description["arguments"][0]["placeholder"].to_std_string(), std::string("<fiff file>"));
}

//=============================================================================================================

void TestBaseCommandLine::describesUndeclaredEffectsAsWriting()
{
    CommandLineParser parser;
    parser.add_option({{"meas"}, "Measurement.", "file", {}});
    const JSONObject description = parser.describe_json("tool", "1");
    MNE_COMPARE(description["effects"].to_array(), JSONArray{"write_file"});
    MNE_COMPARE(description["effects_declared"].to_bool(true), false);
    MNE_COMPARE(description["writes_files"].to_bool(false), true);
    MNE_COMPARE(description["json_result"].to_bool(true), false);
    MNE_VERIFY(!description.contains("result_schema"));
    MNE_VERIFY(!description["input_schema"].to_object().contains("required"));
    MNE_COMPARE(description["input_schema"]["properties"]["meas"]["type"].to_std_string(), std::string("string"));
    // An option named json that takes a file is the tool's own
    CommandLineParser own;
    own.add_option({{"json"}, "Also write the results as JSON.", "file", {}});
    MNE_VERIFY(own.describe_json("tool", "1")["input_schema"]["properties"].to_object().contains("json"));
}

//=============================================================================================================

void TestBaseCommandLine::recognisesDescribeJsonAnywhere()
{
    CommandLineParser parser = makeParser();
    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool", "-r", "2", "--describe-json"}));
    MNE_VERIFY(parser.describe_requested());
    MNE_COMPARE(parser.value("repeats"), std::string("2"));
    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool", "-describe-json"}));
    MNE_VERIFY(parser.describe_requested());
    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool", "--", "--describe-json"}));
    MNE_VERIFY(!parser.describe_requested());
    MNE_VERIFY(parser.help_text("tool").find("--describe-json") != std::string::npos);
}

//=============================================================================================================

void TestBaseCommandLine::reportsJsonResultsErrorsAndProgress()
{
    CommandLineParser parser = makeParser();
    parser.add_json_option();
    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool", "--json", "--progress", "json"}));
    MNE_COMPARE(parser.progress_mode(), std::string("json"));
    MNE_VERIFY(parser.describe_json("tool", "3.0.0")["progress"].to_bool());
    parser.add_progress_option();
    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool"}));
    MNE_VERIFY(!parser.json_output());
    MNE_COMPARE(parser.progress_mode(), std::string("text"));
    MNE_COMPARE(parser.fail("io", "cannot read x", "Check the path.", 3), 3);
    MNE_COMPARE(parser.fail(Error(ErrorCode::Format, "not a FIFF file"), 4), 4);
    parser.print_result(JSONObject{{"ignored", true}});
    parser.progress(0.5, "half");

    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool", "--json", "--progress", "json"}));
    MNE_VERIFY(parser.json_output());
    MNE_COMPARE(parser.progress_mode(), std::string("json"));
    MNE_COMPARE(parser.fail(Error(ErrorCode::NotFound, "no evoked data"), 2), 2);
    MNE_COMPARE(parser.fail("usage", "--meas is required"), 1);
    parser.print_result(JSONObject{{"count", 3}});
    parser.progress(1.5, "clamped");
    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool", "--progress", "none"}));
    MNE_COMPARE(parser.progress_mode(), std::string("none"));
    parser.progress(0.1, "silent");
    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool", "--progress", "loud"}));
    MNE_COMPARE(parser.progress_mode(), std::string("text"));

    // Without add_json_option() and add_progress_option() --json is no option and progress is text
    CommandLineParser plain = makeParser();
    MNE_VERIFY(!plain.parse(std::vector<std::string>{"tool", "--json"}));
    MNE_VERIFY(plain.parse(std::vector<std::string>{"tool"}));
    MNE_VERIFY(!plain.json_output());
    MNE_COMPARE(plain.progress_mode(), std::string("text"));
}

//=============================================================================================================

std::string TestBaseCommandLine::standardError(const std::function<void()>& write)
{
    // Standard error goes to a file while write() runs
    TemporaryDirectory dir;
    const std::filesystem::path file = dir.file_path("stderr.txt");
    std::fflush(stderr);
#ifdef _WIN32
    const int saved = _dup(_fileno(stderr));
    std::FILE* redirected = std::freopen(file.string().c_str(), "w", stderr);
#else
    const int saved = dup(fileno(stderr));
    std::FILE* redirected = std::freopen(file.c_str(), "w", stderr);
#endif
    if (redirected != nullptr) {
        write();
    }
    std::fflush(stderr);
#ifdef _WIN32
    _dup2(saved, _fileno(stderr));
    _close(saved);
#else
    dup2(saved, fileno(stderr));
    close(saved);
#endif
    std::ifstream in(file);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

//=============================================================================================================

void TestBaseCommandLine::namesEveryErrorCode()
{
    CommandLineParser parser = makeParser();
    parser.add_json_option();

    // Without --json the message and the hint go to the log
    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool"}));
    {
        LogCapture capture;
        MNE_COMPARE(parser.fail("io", "cannot read x", "Check the path.", 3), 3);
        MNE_COMPARE(capture.count(Log::Level::Critical, "cannot read x"), 1);
        MNE_COMPARE(capture.count(Log::Level::Critical, "Check the path."), 1);
    }

    // With --json one line per error on standard error, named after its ErrorCode
    MNE_VERIFY(parser.parse(std::vector<std::string>{"tool", "--json"}));
    const std::vector<std::pair<ErrorCode, std::string>> codes{{ErrorCode::Io, "io"},
                                                               {ErrorCode::Format, "format"},
                                                               {ErrorCode::NotFound, "not_found"},
                                                               {ErrorCode::Unsupported, "unsupported"},
                                                               {ErrorCode::InvalidArgument, "invalid_argument"}};
    for (const auto& [code, name] : codes) {
        const std::string line = standardError([&] { MNE_COMPARE(parser.fail(Error(code, "went wrong"), 5), 5); });
        const JSONDocument error = JSONDocument::from_json(line);
        MNE_VERIFY2(error.is_object(), line.c_str());
        MNE_COMPARE(error["type"].to_std_string(), std::string("error"));
        MNE_COMPARE(error["code"].to_std_string(), name);
        MNE_COMPARE(error["message"].to_std_string(), std::string("went wrong"));
        MNE_COMPARE(error["exit_code"].to_integer(), std::int64_t{5});
        MNE_VERIFY(!error.object().contains("hint"));
    }
    const JSONDocument usage = JSONDocument::from_json(standardError([&] { parser.fail("usage", "--meas is required", "Give --meas <file>."); }));
    MNE_COMPARE(usage["code"].to_std_string(), std::string("usage"));
    MNE_COMPARE(usage["hint"].to_std_string(), std::string("Give --meas <file>."));
    MNE_COMPARE(usage["exit_code"].to_integer(), std::int64_t{1});
}

//=============================================================================================================

void TestBaseCommandLine::movesWithItsOptions()
{
    CommandLineParser parser = makeParser();
    parser.add_option({{"scale"}, "Scale factor.", "x", "2.5", CommandLineValueInfo::number(0.0)});
    CommandLineParser moved(std::move(parser));
    MNE_VERIFY(moved.parse(std::vector<std::string>{"tool", "--quick"}));
    MNE_VERIFY(moved.is_set("quick"));
    CommandLineParser assigned("Another tool.");
    assigned = std::move(moved);
    MNE_VERIFY(assigned.parse(std::vector<std::string>{"tool", "-r", "4"}));
    MNE_COMPARE(assigned.value("repeats"), std::string("4"));
    MNE_COMPARE(assigned.value("scale"), std::string("2.5"));
    // A number keeps its type in the description, with its default
    const JSONObject scale = assigned.describe_json("tool", "1.0")["input_schema"]["properties"]["scale"].to_object();
    MNE_COMPARE(scale["type"].to_std_string(), std::string("number"));
    MNE_COMPARE(scale["default"].to_double(), 2.5);
    MNE_COMPARE(scale["minimum"].to_double(), 0.0);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestBaseCommandLine, MNE_TEST(optionsAndPositionals), MNE_TEST(defaultsAndRepeatedValues), MNE_TEST(errors), MNE_TEST(declaringATakenNameFails), MNE_TEST(helpTextListsEverything), MNE_TEST(helpTextNamesADefaultOnce), MNE_TEST_DATA(agreesWithQCommandLineParser), MNE_TEST(describesTheToolAsJson), MNE_TEST(describesUndeclaredEffectsAsWriting), MNE_TEST(recognisesDescribeJsonAnywhere), MNE_TEST(reportsJsonResultsErrorsAndProgress), MNE_TEST(namesEveryErrorCode), MNE_TEST(movesWithItsOptions))
