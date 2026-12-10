//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_anonymize_paths.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The acceptance of T22.1: the window of MNE Anonymize, the command line mne_anonymize and an agent's MCP
 *           session through mne_mcp write byte-identical files, for the test files of test_mne_anonymize and the
 *           sample data with the default options and with brute mode, shifted dates, a hospital ID and the MNE
 *           environment. The window is driven as a user drives it (its generated options and output, its Write
 *           button), the command line as a script runs it, the agent's session as an MCP client calls
 *           mne_app_anonymize_gui, which mne_mcp starts headless.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <anonymize_session.h>
#include <anonymize_window.h>

#include <mne/base/json.h>
#include <mne/base/sha256.h>
#include <mne/base/string_utils.h>
#include <mne/viz/app/application.h>
#include <mne/viz/app/application_frame.h>

//=============================================================================================================
// QT INCLUDES
//=============================================================================================================

#include <QCoreApplication>
#include <QProcess>
#include <QTemporaryDir>
#include <QtTest>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

/** @return The folder of the executables next to the tests. */
std::filesystem::path bin_dir()
{
#if defined(_WIN32)
    return path_from_utf8(QCoreApplication::applicationDirPath().toStdString());
#else
    return path_from_utf8(QCoreApplication::applicationDirPath().toStdString()) / ".." / "bin";
#endif
}

/** @return An executable of MNE-CPP. */
std::filesystem::path executable(std::string_view name)
{
#if defined(_WIN32)
    return bin_dir() / (std::string(name) + ".exe");
#else
    return bin_dir() / std::string(name);
#endif
}

std::string bytes_of(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

/** One anonymization: a file and the options, on the command line and as anonymize.options takes them. */
struct Case
{
    std::string name;
    std::filesystem::path file;
    QStringList arguments;
    JSONObject options;
};

std::vector<Case> cases()
{
    const std::filesystem::path phi = std::filesystem::path(ANONYMIZE_DATA_DIR) / "phi_raw.fif";
    const std::filesystem::path sample = resource_path("data") / "mne-cpp-test-data" / "MEG" / "sample" / "sample_audvis_trunc_raw.fif";
    const QStringList many{"--brute", "--mdo", "35", "--sbo", "10", "--his", "SUBJ-01", "--mne_environment"};
    const JSONObject manyOptions{{"brute", true},
                                 {"shift_measurement_date", true},
                                 {"measurement_date_offset", 35},
                                 {"shift_subject_birthday", true},
                                 {"subject_birthday_offset", 10},
                                 {"his_id", "SUBJ-01"},
                                 {"mne_environment", true}};
    const QStringList dates{"--md", "05042001", "--sb", "03021980", "--brute"};
    const JSONObject dateOptions{{"measurement_date", "2001-04-05"}, {"subject_birthday", "1980-02-03"}, {"brute", true}};
    return {Case{"phi_default", phi, {}, {}}, Case{"phi_options", phi, many, manyOptions}, Case{"sample_default", sample, {}, {}}, Case{"sample_dates", sample, dates, dateOptions}};
}

/** An MCP client of mne_mcp over standard input and output, with the stateless requests of MCP 2026-07-28. */
class Gateway
{
public:
    Gateway() = default;

    ~Gateway()
    {
        if (m_process.state() != QProcess::NotRunning) {
            m_process.closeWriteChannel();
            if (!m_process.waitForFinished(30000)) {
                m_process.kill();
                m_process.waitForFinished(5000);
            }
        }
    }

    Gateway(const Gateway&) = delete;
    Gateway& operator=(const Gateway&) = delete;

    [[nodiscard]] bool start()
    {
        m_process.start(QString::fromStdString(executable("mne_mcp").string()),
                        {"--no-tools", "--apps-dir", QString::fromStdString(bin_dir().string()), "--idle", "60"});
        return m_process.waitForStarted(10000);
    }

    /** @return The result of tools/call. */
    JSONObject call(std::string_view tool, const JSONObject& arguments, std::chrono::milliseconds timeout = 240s)
    {
        return request("tools/call", JSONObject{{"name", tool}, {"arguments", arguments}}, timeout)["result"].to_object();
    }

    /** @return The response to a request. */
    JSONObject request(std::string_view method, const JSONObject& params, std::chrono::milliseconds timeout = 60s)
    {
        JSONObject withMeta = params;
        withMeta.insert("_meta", JSONObject{{"io.modelcontextprotocol/protocolVersion", "2026-07-28"}, {"io.modelcontextprotocol/clientCapabilities", JSONObject()}, {"io.modelcontextprotocol/clientInfo", JSONObject{{"name", "test_anonymize_paths"}, {"version", "1"}}}});
        const std::int64_t id = m_nextId++;
        const std::string line = JSONDocument(JSONObject{{"jsonrpc", "2.0"}, {"id", id}, {"method", method}, {"params", withMeta}}).to_json(JSONDocument::Compact) + "\n";
        m_process.write(QByteArray::fromStdString(line));
        m_process.waitForBytesWritten(5000);
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline && m_process.state() != QProcess::NotRunning) {
            m_buffer += m_process.readAllStandardOutput().toStdString();
            for (std::size_t end = m_buffer.find('\n'); end != std::string::npos; end = m_buffer.find('\n')) {
                const JSONDocument document = JSONDocument::from_json(std::string_view(m_buffer).substr(0, end));
                m_buffer.erase(0, end + 1);
                if (document.is_object() && document.object()["id"].to_integer(-1) == id && !document.object().contains("method")) {
                    return document.object();
                }
            }
            m_process.waitForReadyRead(50);
        }
        return {};
    }

private:
    QProcess m_process;
    std::string m_buffer;
    std::int64_t m_nextId = 1;
};

} // namespace

//=============================================================================================================
/**
 * @brief The window, the command line and an agent write the same bytes.
 */
class TestAnonymizePaths : public QObject
{
    Q_OBJECT

private slots:
    void initTestCase();
    void commandLineWindowAndAgentWriteTheSameBytes();

private:
    QTemporaryDir m_dir;
};

//=============================================================================================================

void TestAnonymizePaths::initTestCase()
{
    QVERIFY(m_dir.isValid());
    for (const char* name : {"mne_anonymize", "mne_mcp"}) {
        if (!std::filesystem::exists(executable(name))) {
            QSKIP(qPrintable(QString("%1 is not built").arg(name)));
        }
    }
    if (!std::filesystem::exists(executable("mne_anonymize_gui"))) {
        QSKIP("mne_anonymize_gui is not built");
    }
}

//=============================================================================================================

void TestAnonymizePaths::commandLineWindowAndAgentWriteTheSameBytes()
{
    const std::filesystem::path root = path_from_utf8(m_dir.path().toStdString());
    Gateway gateway;
    QVERIFY(gateway.start());
    const JSONArray tools = gateway.request("tools/list", JSONObject())["result"]["tools"].to_array(JSONArray());
    const bool listed = std::ranges::any_of(tools, [](const JSONValue& tool) { return tool["name"].to_std_string() == "mne_app_anonymize_gui"; });
    QVERIFY2(listed, "mne_mcp offers mne_anonymize_gui as mne_app_anonymize_gui");

    for (const Case& c : cases()) {
        if (!std::filesystem::exists(c.file)) {
            QSKIP("the test data are missing");
        }
        const std::filesystem::path dir = root / c.name;
        std::filesystem::create_directories(dir / "window");

        // The command line
        const std::filesystem::path cli = dir / "cli.fif";
        QProcess tool;
        QStringList arguments{"--in", QString::fromStdString(utf8_from_path(c.file)), "--out", QString::fromStdString(utf8_from_path(cli)), "--silent"};
        arguments << c.arguments;
        tool.start(QString::fromStdString(executable("mne_anonymize").string()), arguments);
        QVERIFY(tool.waitForFinished(120000));
        QCOMPARE(tool.exitCode(), 0);

        // The window, as a user drives it: the file opened, the options set in the inspector, the output a folder,
        // the Write button pressed
        std::filesystem::path window;
        {
            viz::Application application(anonymize_application_description(), root / "settings");
            AnonymizeSession session;
            QVERIFY(register_anonymize_commands(application, session).has_value());
            // The window outlives its frame, as in mne_anonymize_gui
            std::unique_ptr<AnonymizeWindow> owned;
            viz::ApplicationFrame frame(application, viz::ApplicationFrame::Options{});
            owned = std::make_unique<AnonymizeWindow>(frame, application, session);
            AnonymizeWindow& gui = *owned;
            frame.start();
            const auto settle = [&frame]() {
                for (int i = 0; i < 3; ++i) {
                    frame.update(i);
                }
            };
            QVERIFY(application.run("anonymize.open", JSONObject{{"file", utf8_from_path(c.file)}}).has_value());
            settle();
            for (const auto& [key, value] : c.options) {
                if (value.is_bool()) {
                    gui.options_form().set_value(key, value.to_bool());
                } else if (value.is_number()) {
                    gui.options_form().set_value(key, static_cast<int>(value.to_integer()));
                } else {
                    gui.options_form().set_value(key, value.to_std_string());
                }
                settle();
            }
            AnonymizeOptions expected;
            expected.apply(c.options);
            QVERIFY2(session.options() == expected, JSONDocument(session.options().to_json()).to_json(JSONDocument::Compact).c_str());
            gui.output_form().set_value("folder", utf8_from_path(dir / "window"));
            settle();
            gui.output_form().set_value("mode", std::string("folder"));
            settle();
            gui.write_form().trigger("write");
            settle();
            window = path_from_utf8(anonymize_output_name(utf8_from_path(dir / "window" / c.file.filename()), "_anonymized"));
            QVERIFY2(std::filesystem::exists(window), utf8_from_path(window).c_str());
        }

        // An agent's MCP session: open, options, run
        const std::filesystem::path agent = dir / "agent.fif";
        const JSONObject opened = gateway.call("mne_app_anonymize_gui", JSONObject{{"command", "anonymize.open"}, {"params", JSONObject{{"file", utf8_from_path(c.file)}}}});
        QVERIFY2(!opened["isError"].to_bool(true), JSONDocument(opened).to_json(JSONDocument::Compact).c_str());
        JSONObject options = AnonymizeOptions{}.to_json();
        for (const auto& [key, value] : c.options) {
            options.insert(key, value);
        }
        const JSONObject set = gateway.call("mne_app_anonymize_gui", JSONObject{{"command", "anonymize.options"}, {"params", options}});
        QVERIFY2(!set["isError"].to_bool(true), JSONDocument(set).to_json(JSONDocument::Compact).c_str());
        const JSONObject run = gateway.call("mne_app_anonymize_gui",
                                            JSONObject{{"command", "anonymize.run"}, {"params", JSONObject{{"file", utf8_from_path(c.file)}, {"output", utf8_from_path(agent)}}}});
        QVERIFY2(!run["isError"].to_bool(true), JSONDocument(run).to_json(JSONDocument::Compact).c_str());
        QVERIFY(gateway.call("mne_app_anonymize_gui", JSONObject{{"command", "anonymize.close"}}).contains("structuredContent"));

        const std::string cliBytes = bytes_of(cli);
        const std::string windowBytes = bytes_of(window);
        const std::string agentBytes = bytes_of(agent);
        qInfo("%s: command line %zu bytes, window %zu bytes, agent %zu bytes, SHA-256 %s", c.name.c_str(), cliBytes.size(), windowBytes.size(), agentBytes.size(),
              to_hex(SHA256::hash(cliBytes)).c_str());
        QVERIFY(cliBytes.size() > 1000);
        QVERIFY2(windowBytes == cliBytes, c.name.c_str());
        QVERIFY2(agentBytes == cliBytes, c.name.c_str());
        QCOMPARE(run["structuredContent"]["result"]["written"][0]["sha256"].to_std_string(), to_hex(SHA256::hash(cliBytes)));
        // Something was anonymized
        QVERIFY(cliBytes != bytes_of(c.file));
    }
}

//=============================================================================================================
// MAIN
//=============================================================================================================

QTEST_GUILESS_MAIN(TestAnonymizePaths)
#include "test_anonymize_paths.moc"
