//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_base_logger.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    0.1.0
 * @date     July, 2026
 * @brief    Tests the console and file writer of Log and its facade with the capture sink.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/error.h>
#include <mne/base/log.h>
#include <mne/base/process.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================

namespace
{

std::filesystem::path g_self;

constexpr const char* kLogAtExit = "--log-at-exit";

/** What this executable does when started with --log-at-exit: log from an exit handler, after the statics are gone. */
int logAtExit()
{
    // Registered before Log's statics are built, so it runs after they were destroyed, like Qt tearing down a
    // QApplication that the program left behind when QCommandLineParser called exit()
    std::atexit([] { Log::warning("late message from an exit handler"); });
    Log::info("logging works");
    return 0;
}

constexpr const char* kAbortOnError = "--abort-on-error";
constexpr int kAbortExitCode = 42;

/** What this executable does when started with --abort-on-error: what Expected::value() does without exceptions. */
int abortOnError()
{
    // The handler ends the program with a code of its own once abort() raised the signal: no crash report
    static_cast<void>(std::signal(SIGABRT, [](int) { std::_Exit(kAbortExitCode); }));
    Error(ErrorCode::Io, "cannot read missing_raw.fif").log_and_abort();
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestUtilsLogger
 *
 * @brief The TestUtilsLogger class provides tests for Log.
 *
 */
class TestUtilsLogger
{
public:
    TestUtilsLogger();

public:
    void initTestCase();
    void testWritesMessagesToFile();
    void testDisablingStopsFileOutput();
    void testRoutesDiagnosticsToStderr();
    void testLogCaptureSwallowsAndRecords();
    void testLogCaptureNestsAndRestores();
    void testLogCustomSink();
    void testLogCaptureFromManyThreads();
    void testLogLevelSkipsFormatting();
    void testLogsAfterStaticDestruction();
    void testErrorLogsAndAborts();
    void cleanupTestCase();

private:
    TemporaryDirectory m_scratch{"test_base_logger"};
    std::filesystem::path m_logFile;
    std::string readLog() const;
};

//=============================================================================================================

TestUtilsLogger::TestUtilsLogger()
: m_logFile(m_scratch.file_path("mne_test_utils_logger.log"))
{
}

//=============================================================================================================

std::string TestUtilsLogger::readLog() const
{
    std::ifstream file(m_logFile);
    if (!file) {
        return {};
    }
    std::ostringstream stream;
    stream << file.rdbuf();
    return stream.str();
}

//=============================================================================================================

void TestUtilsLogger::initTestCase()
{
    std::error_code error;
    std::filesystem::remove(m_logFile, error);
    // The default follows the MNE_LOG_LEVEL build option; these tests need every level.
    Log::set_level(Log::Level::Debug);
}

//=============================================================================================================

void TestUtilsLogger::testWritesMessagesToFile()
{
    MNE_VERIFY(Log::set_file(m_logFile));
    MNE_COMPARE(Log::file(), m_logFile);

    Log::warning("test-logger-warning");
    Log::critical("test-logger-critical");

    const std::string sContent = readLog();

    MNE_VERIFY(sContent.contains("test-logger-warning"));
    MNE_VERIFY(sContent.contains("test-logger-critical"));

    // The level has to be recoverable from the file, without terminal colours.
    MNE_VERIFY(sContent.contains("[WARN]"));
    MNE_VERIFY(sContent.contains("[CRIT]"));
    MNE_VERIFY(!sContent.contains("\033"));
}

//=============================================================================================================

void TestUtilsLogger::testDisablingStopsFileOutput()
{
    MNE_VERIFY(Log::set_file({}));
    MNE_VERIFY(Log::file().empty());

    Log::warning("test-logger-must-not-appear");

    MNE_VERIFY(!readLog().contains("test-logger-must-not-appear"));
}

//=============================================================================================================

void TestUtilsLogger::testRoutesDiagnosticsToStderr()
{
    // Tools are piped: results on stdout must not be interleaved with warnings and errors.
    std::ostringstream out;
    std::ostringstream err;
    std::streambuf* oldOut = std::cout.rdbuf(out.rdbuf());
    std::streambuf* oldErr = std::cerr.rdbuf(err.rdbuf());

    Log::info("test-logger-info");
    Log::warning("test-logger-warn-stream");
    Log::critical("test-logger-crit-stream");

    std::cout.rdbuf(oldOut);
    std::cerr.rdbuf(oldErr);

    MNE_VERIFY(out.str().find("test-logger-info") != std::string::npos);
    MNE_VERIFY(out.str().find("test-logger-warn-stream") == std::string::npos);
    MNE_VERIFY(out.str().find("test-logger-crit-stream") == std::string::npos);
    MNE_VERIFY(err.str().find("test-logger-warn-stream") != std::string::npos);
    MNE_VERIFY(err.str().find("test-logger-crit-stream") != std::string::npos);
    MNE_VERIFY(err.str().find("test-logger-info") == std::string::npos);
}

//=============================================================================================================

void TestUtilsLogger::testLogCaptureSwallowsAndRecords()
{
    StringList passedOn;
    const Log::Sink previousSink = Log::set_sink([&passedOn](Log::Level, std::string_view message) {
        passedOn.emplace_back(message);
    });
    {
        LogCapture capture;
        Log::warning("disk almost full");
        Log::warning("disk full");
        Log::info("disk checked");

        MNE_COMPARE(capture.entries().size(), std::size_t(3));
        MNE_COMPARE(capture.entries()[1].level, Log::Level::Warning);
        MNE_COMPARE(capture.entries()[1].message, std::string("disk full"));
        MNE_COMPARE(capture.count(Log::Level::Warning), 2);
        MNE_COMPARE(capture.count(Log::Level::Warning, "almost"), 1);
        MNE_COMPARE(capture.count(Log::Level::Critical), 0);

        capture.clear();
        MNE_VERIFY(capture.entries().empty());
    }
    Log::warning("after capture");
    Log::set_sink(previousSink);

    // Captured messages never reach the sink before; once the capture is gone, that sink gets them again.
    MNE_COMPARE(passedOn.size(), std::size_t(1));
    MNE_COMPARE(passedOn[0], std::string("after capture"));
}

//=============================================================================================================

void TestUtilsLogger::testLogCaptureNestsAndRestores()
{
    LogCapture outer;
    Log::info("to outer");
    {
        LogCapture inner;
        Log::info("to inner");
        MNE_COMPARE(inner.count(Log::Level::Info), 1);
    }
    Log::info("to outer again");
    MNE_COMPARE(outer.count(Log::Level::Info), 2);
    MNE_COMPARE(outer.count(Log::Level::Info, "inner"), 0);
}

//=============================================================================================================

void TestUtilsLogger::testLogCustomSink()
{
    StringList seen;
    Log::Sink previous = Log::set_sink([&seen](Log::Level level, std::string_view message) {
        seen.emplace_back(std::to_string(static_cast<int>(level)) + ":" + std::string(message));
    });
    Log::critical("boom {} of {:.1f}", 3, 4.0);
    Log::write(Log::Level::Debug, "trace");
    Log::Sink mine = Log::set_sink(std::move(previous));

    MNE_VERIFY(mine);
    MNE_COMPARE(seen.size(), std::size_t(2));
    MNE_COMPARE(seen[0], std::string("3:boom 3 of 4.0"));
    MNE_COMPARE(seen[1], std::string("0:trace"));

    // An empty sink restores printing.
    std::ostringstream out;
    std::streambuf* oldOut = std::cout.rdbuf(out.rdbuf());
    Log::set_sink([](Log::Level, std::string_view) {});
    Log::set_sink({});
    Log::info("printed");
    std::cout.rdbuf(oldOut);
    MNE_VERIFY(out.str().find("printed") != std::string::npos);
}

//=============================================================================================================

void TestUtilsLogger::testLogCaptureFromManyThreads()
{
    constexpr int kThreads = 8;
    constexpr int kMessages = 500;
    LogCapture capture;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([t] {
            for (int i = 0; i < kMessages; ++i) {
                Log::warning("thread {}", t);
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    MNE_COMPARE(capture.count(Log::Level::Warning), kThreads * kMessages);
    MNE_COMPARE(capture.count(Log::Level::Warning, "thread 3"), kMessages);
}

//=============================================================================================================

namespace
{
// Counts how often it is formatted
struct Probe
{
    int* formatted;
};
} // namespace

template<>
struct std::formatter<Probe> : std::formatter<int>
{
    auto format(const Probe& probe, std::format_context& ctx) const
    {
        return std::formatter<int>::format(++*probe.formatted, ctx);
    }
};

void TestUtilsLogger::testLogLevelSkipsFormatting()
{
    LogCapture capture;
    MNE_COMPARE(Log::level(), Log::Level::Debug);
    int formatted = 0;

    const Log::Level previous = Log::set_level(Log::Level::Warning);
    MNE_COMPARE(previous, Log::Level::Debug);
    MNE_VERIFY(!Log::enabled(Log::Level::Info));
    MNE_VERIFY(Log::enabled(Log::Level::Critical));
    Log::debug("{}", Probe{&formatted});
    Log::info("{}", Probe{&formatted});
    Log::write(Log::Level::Info, "dropped too");
    Log::warning("{}", Probe{&formatted});
    MNE_COMPARE(formatted, 1);
    MNE_COMPARE(static_cast<int>(capture.entries().size()), 1);
    MNE_COMPARE(capture.count(Log::Level::Warning, "1"), 1);

    Log::set_level(previous);
    Log::debug("{}", Probe{&formatted});
    MNE_COMPARE(formatted, 2);
    MNE_COMPARE(static_cast<int>(capture.entries().size()), 2);
}

//=============================================================================================================

void TestUtilsLogger::testLogsAfterStaticDestruction()
{
    const ProcessResult result = run_process(g_self, std::vector<std::string>{kLogAtExit});
    MNE_VERIFY2(result.started, result.error.c_str());
    MNE_VERIFY2(!result.crashed && result.exit_code == 0, result.std_err.c_str());
    MNE_VERIFY(result.std_err.find("late message from an exit handler") != std::string::npos);
}

//=============================================================================================================

void TestUtilsLogger::testErrorLogsAndAborts()
{
    const ProcessResult result = run_process(g_self, std::vector<std::string>{kAbortOnError});
    MNE_VERIFY2(result.started, result.error.c_str());
    MNE_VERIFY2(!result.crashed && result.exit_code == kAbortExitCode, result.std_err.c_str());
    MNE_VERIFY(result.std_err.find("cannot read missing_raw.fif") != std::string::npos);
}

//=============================================================================================================

void TestUtilsLogger::cleanupTestCase()
{
    Log::set_file({});
    std::error_code error;
    std::filesystem::remove(m_logFile, error);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    g_self = std::filesystem::absolute(path_from_utf8(argv[0]));
    if (argc > 1 && std::string_view(argv[1]) == kLogAtExit) {
        return logAtExit();
    }
    if (argc > 1 && std::string_view(argv[1]) == kAbortOnError) {
        return abortOnError();
    }
    using MneTestSuite = TestUtilsLogger;
    return mne::test::run<TestUtilsLogger>("TestUtilsLogger", {MNE_TEST(testWritesMessagesToFile), MNE_TEST(testDisablingStopsFileOutput), MNE_TEST(testRoutesDiagnosticsToStderr), MNE_TEST(testLogCaptureSwallowsAndRecords), MNE_TEST(testLogCaptureNestsAndRestores), MNE_TEST(testLogCustomSink), MNE_TEST(testLogCaptureFromManyThreads), MNE_TEST(testLogLevelSkipsFormatting), MNE_TEST(testLogsAfterStaticDestruction), MNE_TEST(testErrorLogsAndAborts)}, argc, argv);
}
