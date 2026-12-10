//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_base_command_line.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Tests CommandLineParser, also against the QCommandLineParser it replaces in the tools.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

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
// QT INCLUDES
//=============================================================================================================

#include <QCommandLineParser>
#include <QtTest>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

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
class TestBaseCommandLine : public QObject
{
    Q_OBJECT

private slots:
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
    QVERIFY(parser.parse(args));
    QVERIFY(parser.is_set("quick"));
    QVERIFY(parser.is_set("repeats"));
    QCOMPARE(parser.value("repeats"), std::string("5"));
    QCOMPARE(parser.value("r"), std::string("5"));
    QCOMPARE(parser.value("fwd"), std::string("a.fif"));
    QCOMPARE(parser.positional_arguments(), (std::vector<std::string>{"in.fif", "--quick"}));

    QVERIFY(parser.parse(std::vector<std::string>{"tool", "--repeats=7", "-"}));
    QVERIFY(!parser.is_set("quick"));
    QCOMPARE(parser.value("repeats"), std::string("7"));
    QCOMPARE(parser.positional_arguments(), (std::vector<std::string>{"-"}));
}

//=============================================================================================================

void TestBaseCommandLine::defaultsAndRepeatedValues()
{
    CommandLineParser parser = makeParser();
    QVERIFY(parser.parse(std::vector<std::string>{"tool"}));
    QVERIFY(!parser.is_set("repeats"));
    QCOMPARE(parser.value("repeats"), std::string("3"));
    QCOMPARE(parser.values("repeats"), (std::vector<std::string>{"3"}));
    QVERIFY(parser.values("fwd").empty());
    QVERIFY(parser.value("unknown").empty());

    QVERIFY(parser.parse(std::vector<std::string>{"tool", "--fwd", "a.fif", "--fwd", "-b.fif"}));
    QCOMPARE(parser.value("fwd"), std::string("-b.fif"));
    QCOMPARE(parser.values("fwd"), (std::vector<std::string>{"a.fif", "-b.fif"}));
}

//=============================================================================================================

void TestBaseCommandLine::errors()
{
    CommandLineParser parser = makeParser();
    QVERIFY(!parser.parse(std::vector<std::string>{"tool", "--nope"}));
    QCOMPARE(parser.error_text(), std::string("Unknown option 'nope'."));
    QVERIFY(!parser.parse(std::vector<std::string>{"tool", "--repeats"}));
    QCOMPARE(parser.error_text(), std::string("Missing value after '--repeats'."));
    QVERIFY(!parser.parse(std::vector<std::string>{"tool", "--quick=1"}));
    QCOMPARE(parser.error_text(), std::string("Unexpected value after 'quick'."));
    QVERIFY(parser.parse(std::vector<std::string>{"tool"}));
    QVERIFY(parser.error_text().empty());
}

//=============================================================================================================

void TestBaseCommandLine::declaringATakenNameFails()
{
    CommandLineParser parser = makeParser();
    QVERIFY(!parser.add_option({{"repeats"}, "Again.", {}, {}}));
    QVERIFY(!parser.add_option({{"x", "r"}, "Short name taken.", {}, {}}));
    QVERIFY(!parser.add_option({{}, "No name.", {}, {}}));
    QVERIFY(!parser.add_option({{"--dashes"}, "Dashes are not part of a name.", {}, {}}));
    QVERIFY(parser.add_option({{"x"}, "Free.", {}, {}}));
}

//=============================================================================================================

void TestBaseCommandLine::helpTextListsEverything()
{
    CommandLineParser parser = makeParser();
    parser.add_positional_argument("input", "Raw data file.");
    const std::string help = parser.help_text("tool");
    QVERIFY(help.starts_with("Usage: tool [options] input\nTest tool.\n"));
    for (const char* expected : {"-h, --help", "-v, --version", "--quick", "-r, --repeats <n>", "Runs per measurement (default: 3).",
                                 "--fwd <file>", "Arguments:", "input"}) {
        QVERIFY2(help.find(expected) != std::string::npos, expected);
    }
}

//=============================================================================================================

void TestBaseCommandLine::helpTextNamesADefaultOnce()
{
    CommandLineParser parser;
    parser.add_option({{"snr"}, "Signal-to-noise ratio (default: 3.0).", "value", "3.0"});
    parser.add_option({{"frame"}, "\"head\" (default) or \"device\".", "frame", "head"});
    const std::string help = parser.help_text("tool");
    QVERIFY(help.find("Signal-to-noise ratio (default: 3.0).\n") != std::string::npos);
    QVERIFY(help.find("\"head\" (default) or \"device\".\n") != std::string::npos);
}

//=============================================================================================================

void TestBaseCommandLine::agreesWithQCommandLineParser_data()
{
    QTest::addColumn<QStringList>("args");
    QTest::newRow("long with space") << QStringList{"tool", "--repeats", "5", "x"};
    QTest::newRow("long with equals") << QStringList{"tool", "--repeats=5", "--quick"};
    QTest::newRow("short") << QStringList{"tool", "-r", "9", "a", "b"};
    QTest::newRow("value starting with a dash") << QStringList{"tool", "--fwd", "-a.fif"};
    QTest::newRow("end of options") << QStringList{"tool", "--", "--quick", "-r"};
    QTest::newRow("repeated") << QStringList{"tool", "-r", "1", "--repeats", "2"};
}

void TestBaseCommandLine::agreesWithQCommandLineParser()
{
    QFETCH(QStringList, args);

    QCommandLineParser qt;
    qt.addOptions({QCommandLineOption("quick", "Short runs."),
                   QCommandLineOption({"r", "repeats"}, "Runs per measurement.", "n", "3"),
                   QCommandLineOption("fwd", "Forward solution.", "file")});
    QVERIFY(qt.parse(args));

    std::vector<std::string> stdArgs;
    for (const QString& arg : args)
        stdArgs.push_back(arg.toStdString());
    CommandLineParser parser = makeParser();
    QVERIFY(parser.parse(stdArgs));

    for (const char* name : {"quick", "repeats", "fwd"}) {
        QCOMPARE(parser.is_set(name), qt.isSet(name));
        QCOMPARE(QString::fromStdString(parser.value(name)), qt.value(name));
    }
    QStringList positional;
    for (const std::string& arg : parser.positional_arguments())
        positional << QString::fromStdString(arg);
    QCOMPARE(positional, qt.positionalArguments());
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
    QCOMPARE(description["schema"].to_std_string(), std::string("mne-cpp.tool-description/1"));
    QCOMPARE(description["name"].to_std_string(), std::string("tool"));
    QCOMPARE(description["version"].to_std_string(), std::string("3.0.0"));
    QCOMPARE(description["description"].to_std_string(), std::string("Counts things."));
    QCOMPARE(description["effects"].to_array(), JSONArray{"observe"});
    QCOMPARE(description["effects_declared"].to_bool(false), true);
    QCOMPARE(description["writes_files"].to_bool(false), true);
    QCOMPARE(description["json_result"].to_bool(false), true);
    QCOMPARE(description["progress"].to_bool(false), true);
    QCOMPARE(description["result_schema"]["properties"]["count"]["type"].to_std_string(), std::string("integer"));
    QCOMPARE(description["result_schema"]["$schema"].to_std_string(), std::string("https://json-schema.org/draft/2020-12/schema"));

    const JSONObject& input = description["input_schema"].to_object();
    QCOMPARE(input["$schema"].to_std_string(), std::string("https://json-schema.org/draft/2020-12/schema"));
    QCOMPARE(input["additionalProperties"].to_bool(true), false);
    const JSONObject& properties = input["properties"].to_object();
    // What a client sets itself is no property
    for (const char* name : {"help", "version", "json", "progress"}) {
        QVERIFY2(!properties.contains(name), name);
    }
    QCOMPARE(properties["quick"]["type"].to_std_string(), std::string("boolean"));
    QCOMPARE(properties["quick"]["x-option"].to_std_string(), std::string("--quick"));
    QCOMPARE(properties["quick"]["default"].to_bool(true), false);
    QCOMPARE(properties["repeats"]["type"].to_std_string(), std::string("integer"));
    QCOMPARE(properties["repeats"]["default"].to_integer(), std::int64_t{3});
    QCOMPARE(properties["repeats"]["minimum"].to_double(), 1.0);
    QCOMPARE(properties["repeats"]["maximum"].to_double(), 10.0);
    QCOMPARE(properties["snr"]["type"].to_std_string(), std::string("number"));
    QCOMPARE(properties["snr"]["default"].to_double(), 3.5);
    QCOMPARE(properties["frame"]["enum"].to_array(), (JSONArray{"head", "device"}));
    QCOMPARE(properties["frame"]["default"].to_std_string(), std::string("head"));
    QCOMPARE(properties["in"]["type"].to_std_string(), std::string("array"));
    QCOMPARE(properties["in"]["items"]["type"].to_std_string(), std::string("string"));
    QCOMPARE(properties["in"]["x-path"].to_std_string(), std::string("input"));
    QCOMPARE(properties["out"]["x-path"].to_std_string(), std::string("output"));
    QCOMPARE(properties["dir"]["x-path"].to_std_string(), std::string("unknown"));
    QCOMPARE(properties["fiff_file"]["x-positional"].to_integer(-1), std::int64_t{0});
    QCOMPARE(properties["fiff_file"]["x-path"].to_std_string(), std::string("input"));
    QCOMPARE(properties["out_argument"]["x-positional"].to_integer(-1), std::int64_t{1});
    QCOMPARE(input["required"].to_array(), (JSONArray{"in", "fiff_file"}));
    QCOMPARE(description["options"].to_array().size(), std::size_t{11});
    QCOMPARE(description["options"][2]["flags"].to_array(), (JSONArray{"-q", "--quick"}));
    QCOMPARE(description["arguments"][0]["placeholder"].to_std_string(), std::string("<fiff file>"));
}

//=============================================================================================================

void TestBaseCommandLine::describesUndeclaredEffectsAsWriting()
{
    CommandLineParser parser;
    parser.add_option({{"meas"}, "Measurement.", "file", {}});
    const JSONObject description = parser.describe_json("tool", "1");
    QCOMPARE(description["effects"].to_array(), JSONArray{"write_file"});
    QCOMPARE(description["effects_declared"].to_bool(true), false);
    QCOMPARE(description["writes_files"].to_bool(false), true);
    QCOMPARE(description["json_result"].to_bool(true), false);
    QVERIFY(!description.contains("result_schema"));
    QVERIFY(!description["input_schema"].to_object().contains("required"));
    QCOMPARE(description["input_schema"]["properties"]["meas"]["type"].to_std_string(), std::string("string"));
    // An option named json that takes a file is the tool's own
    CommandLineParser own;
    own.add_option({{"json"}, "Also write the results as JSON.", "file", {}});
    QVERIFY(own.describe_json("tool", "1")["input_schema"]["properties"].to_object().contains("json"));
}

//=============================================================================================================

void TestBaseCommandLine::recognisesDescribeJsonAnywhere()
{
    CommandLineParser parser = makeParser();
    QVERIFY(parser.parse(std::vector<std::string>{"tool", "-r", "2", "--describe-json"}));
    QVERIFY(parser.describe_requested());
    QCOMPARE(parser.value("repeats"), std::string("2"));
    QVERIFY(parser.parse(std::vector<std::string>{"tool", "-describe-json"}));
    QVERIFY(parser.describe_requested());
    QVERIFY(parser.parse(std::vector<std::string>{"tool", "--", "--describe-json"}));
    QVERIFY(!parser.describe_requested());
    QVERIFY(parser.help_text("tool").find("--describe-json") != std::string::npos);
}

//=============================================================================================================

void TestBaseCommandLine::reportsJsonResultsErrorsAndProgress()
{
    CommandLineParser parser = makeParser();
    parser.add_json_option();
    parser.add_progress_option();
    QVERIFY(parser.parse(std::vector<std::string>{"tool"}));
    QVERIFY(!parser.json_output());
    QCOMPARE(parser.progress_mode(), std::string("text"));
    QCOMPARE(parser.fail("io", "cannot read x", "Check the path.", 3), 3);
    QCOMPARE(parser.fail(Error(ErrorCode::Format, "not a FIFF file"), 4), 4);
    parser.print_result(JSONObject{{"ignored", true}});
    parser.progress(0.5, "half");

    QVERIFY(parser.parse(std::vector<std::string>{"tool", "--json", "--progress", "json"}));
    QVERIFY(parser.json_output());
    QCOMPARE(parser.progress_mode(), std::string("json"));
    QCOMPARE(parser.fail(Error(ErrorCode::NotFound, "no evoked data"), 2), 2);
    QCOMPARE(parser.fail("usage", "--meas is required"), 1);
    parser.print_result(JSONObject{{"count", 3}});
    parser.progress(1.5, "clamped");
    QVERIFY(parser.parse(std::vector<std::string>{"tool", "--progress", "none"}));
    QCOMPARE(parser.progress_mode(), std::string("none"));
    parser.progress(0.1, "silent");
    QVERIFY(parser.parse(std::vector<std::string>{"tool", "--progress", "loud"}));
    QCOMPARE(parser.progress_mode(), std::string("text"));

    // Without add_json_option() and add_progress_option() --json is no option and progress is text
    CommandLineParser plain = makeParser();
    QVERIFY(!plain.parse(std::vector<std::string>{"tool", "--json"}));
    QVERIFY(plain.parse(std::vector<std::string>{"tool"}));
    QVERIFY(!plain.json_output());
    QCOMPARE(plain.progress_mode(), std::string("text"));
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
    QVERIFY(parser.parse(std::vector<std::string>{"tool"}));
    {
        LogCapture capture;
        QCOMPARE(parser.fail("io", "cannot read x", "Check the path.", 3), 3);
        QCOMPARE(capture.count(Log::Level::Critical, "cannot read x"), 1);
        QCOMPARE(capture.count(Log::Level::Critical, "Check the path."), 1);
    }

    // With --json one line per error on standard error, named after its ErrorCode
    QVERIFY(parser.parse(std::vector<std::string>{"tool", "--json"}));
    const std::vector<std::pair<ErrorCode, std::string>> codes{{ErrorCode::Io, "io"},
                                                               {ErrorCode::Format, "format"},
                                                               {ErrorCode::NotFound, "not_found"},
                                                               {ErrorCode::Unsupported, "unsupported"},
                                                               {ErrorCode::InvalidArgument, "invalid_argument"}};
    for (const auto& [code, name] : codes) {
        const std::string line = standardError([&] { QCOMPARE(parser.fail(Error(code, "went wrong"), 5), 5); });
        const JSONDocument error = JSONDocument::from_json(line);
        QVERIFY2(error.is_object(), line.c_str());
        QCOMPARE(error["type"].to_std_string(), std::string("error"));
        QCOMPARE(error["code"].to_std_string(), name);
        QCOMPARE(error["message"].to_std_string(), std::string("went wrong"));
        QCOMPARE(error["exit_code"].to_integer(), std::int64_t{5});
        QVERIFY(!error.object().contains("hint"));
    }
    const JSONDocument usage = JSONDocument::from_json(standardError([&] { parser.fail("usage", "--meas is required", "Give --meas <file>."); }));
    QCOMPARE(usage["code"].to_std_string(), std::string("usage"));
    QCOMPARE(usage["hint"].to_std_string(), std::string("Give --meas <file>."));
    QCOMPARE(usage["exit_code"].to_integer(), std::int64_t{1});
}

//=============================================================================================================

void TestBaseCommandLine::movesWithItsOptions()
{
    CommandLineParser parser = makeParser();
    parser.add_option({{"scale"}, "Scale factor.", "x", "2.5", CommandLineValueInfo::number(0.0)});
    CommandLineParser moved(std::move(parser));
    QVERIFY(moved.parse(std::vector<std::string>{"tool", "--quick"}));
    QVERIFY(moved.is_set("quick"));
    CommandLineParser assigned("Another tool.");
    assigned = std::move(moved);
    QVERIFY(assigned.parse(std::vector<std::string>{"tool", "-r", "4"}));
    QCOMPARE(assigned.value("repeats"), std::string("4"));
    QCOMPARE(assigned.value("scale"), std::string("2.5"));
    // A number keeps its type in the description, with its default
    const JSONObject scale = assigned.describe_json("tool", "1.0")["input_schema"]["properties"]["scale"].to_object();
    QCOMPARE(scale["type"].to_std_string(), std::string("number"));
    QCOMPARE(scale["default"].to_double(), 2.5);
    QCOMPARE(scale["minimum"].to_double(), 0.0);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

QTEST_GUILESS_MAIN(TestBaseCommandLine)
#include "test_base_command_line.moc"
