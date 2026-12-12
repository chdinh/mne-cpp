//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2010-2026 MNE-CPP Authors
 *

 * @file     test_rtserver_commands.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    0.1.0
 *
 * @brief    Tests for the command vocabulary of mne_rt_server: Command, RawCommand, CommandParser, CommandManager
 */
//=============================================================================================================

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <rtserver_connector/command.h>
#include <rtserver_connector/raw_command.h>
#include <rtserver_connector/command_parser.h>
#include <rtserver_connector/command_manager.h>
#include <mne/base/json.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <utility>

using namespace RTSERVER;

namespace
{

/** @return Whether @p text contains @p part. */
bool contains(const std::string& text, const std::string& part)
{
    return text.find(part) != std::string::npos;
}

/** @return A "commands" document with one command and one parameter of @p type. */
mne::JSONDocument oneCommandDocument(const std::string& name, const std::string& description, const std::string& param, const std::string& type)
{
    mne::JSONObject params;
    if (!param.empty()) {
        params.insert(param, mne::JSONObject{{"type", type}, {"description", "Client ID"}});
    }
    mne::JSONObject commands;
    commands.insert(name, mne::JSONObject{{"description", description}, {"parameters", params}});
    return mne::JSONDocument(mne::JSONObject{{"commands", commands}});
}

} // namespace

//=============================================================================================================

class TestRtServerCommands
{
public:
    // ---- CommandValue tests ----
    void testCommandValueTypes();
    void testCommandValueConvertFrom();

    // ---- Command tests ----
    void testCommandDefaultConstruction();
    void testCommandNameDescription();
    void testCommandWithParams();
    void testCommandWithParamsAndDescriptions();
    void testCommandFromJson();
    void testCommandCopy();
    void testCommandAssignment();
    void testCommandToJsonObject();
    void testCommandToStringList();
    void testCommandToStringReadySend();
    void testCommandSubscriptByName();
    void testCommandSubscriptByIndex();
    void testCommandConstSubscript();
    void testCommandExecuteCallback();
    void testCommandIsJson();

    // ---- RawCommand tests ----
    void testRawCommandDefault();
    void testRawCommandFromString_CLI();
    void testRawCommandFromString_JSON();
    void testRawCommandCopy();
    void testRawCommandAssignment();
    void testRawCommandExecuteCallback();

    // ---- CommandParser tests ----
    void testCommandParserCLI();
    void testCommandParserJSON();
    void testCommandParserEmpty();
    void testCommandParserUnknown();
    void testCommandParserExists();

    // ---- CommandManager tests ----
    void testCommandManagerDefault();
    void testCommandManagerInsertKeyDesc();
    void testCommandManagerInsertCommand();
    void testCommandManagerInsertJsonDoc();
    void testCommandManagerHasCommand();
    void testCommandManagerClear();
    void testCommandManagerSubscript();
    void testCommandManagerActiveToggle();
    void testCommandManagerCommandMapChanged();
    void testCommandManagerUpdate();
    void testCommandManagerUpdateRejectsBadParameter();

    // ---- Reply channels ----
    void testCommandReply();
    void testCommandSend();
    void testCommandParserGetRawCommand();
    void testCommandManagerFromJsonText();
    void testCommandParserResponse();

    // ---- Integration: Parser + Manager ----
    void testParserManagerIntegration_CLI();
    void testParserManagerIntegration_JSON();

    // ---- Edge cases ----
    void testCommandReserializeRoundTrip();
    void testCommandEmptyParamsToJson();
    void testCommandMultipleParamTypes();
    void testRawCommandCopyIndependence();
    void testCommandManagerOverwriteCommand();
    void testCommandManagerInsertMultipleFromJson();
    void testCommandManagerInactiveSkipsParsing();
    void testCommandParserMultipleSequentialParses();
    void testCommandParserCLIWithMultipleParams();
    void testCommandParserJsonWithMultipleCommands();
};

//=============================================================================================================
// CommandValue tests
//=============================================================================================================

void TestRtServerCommands::testCommandValueTypes()
{
    // The type names are those of the command port's help
    for (const char* name : {"int", "uint", "float", "double", "bool", "QString"}) {
        MNE_COMPARE(CommandValue::fromTypeName(name).typeName(), std::string(name));
    }
    MNE_VERIFY(!CommandValue::fromTypeName("QStringList").isValid());
    MNE_COMPARE(CommandValue(42).toString(), std::string("42"));
    MNE_COMPARE(CommandValue(3.14).toString(), std::string("3.14"));
    MNE_COMPARE(CommandValue(true).toString(), std::string("true"));
    MNE_COMPARE(CommandValue("7").toInt(), 7);
    bool ok = true;
    MNE_COMPARE(CommandValue("x").toInt(&ok), 0);
    MNE_VERIFY(!ok);
}

void TestRtServerCommands::testCommandValueConvertFrom()
{
    CommandValue value = CommandValue::fromTypeName("int");
    MNE_VERIFY(value.convertFrom("12"));
    MNE_COMPARE(value.toInt(), 12);
    MNE_VERIFY(!value.convertFrom("abc"));
    MNE_COMPARE(value.toInt(), 12); // unchanged

    CommandValue unsignedValue = CommandValue::fromTypeName("uint");
    MNE_VERIFY(!unsignedValue.convertFrom("-1"));
    MNE_VERIFY(unsignedValue.convertFrom("200"));
    MNE_COMPARE(unsignedValue.toUInt(), 200U);

    CommandValue floatValue = CommandValue::fromTypeName("float");
    MNE_VERIFY(floatValue.convertFrom("2.5"));
    MNE_COMPARE(floatValue.toFloat(), 2.5F);
    MNE_VERIFY(!floatValue.convertFrom("1e300"));

    CommandValue boolValue = CommandValue::fromTypeName("bool");
    MNE_VERIFY(boolValue.convertFrom("yes"));
    MNE_VERIFY(boolValue.toBool());
    MNE_VERIFY(boolValue.convertFrom("False"));
    MNE_VERIFY(!boolValue.toBool());

    CommandValue text = CommandValue::fromTypeName("QString");
    MNE_VERIFY(text.convertFrom("a b"));
    MNE_COMPARE(text.toString(), std::string("a b"));

    CommandValue invalid;
    MNE_VERIFY(!invalid.convertFrom("1"));
}

//=============================================================================================================
// Command tests
//=============================================================================================================

void TestRtServerCommands::testCommandDefaultConstruction()
{
    Command cmd;
    MNE_COMPARE(cmd.command(), std::string(""));
    MNE_COMPARE(cmd.description(), std::string(""));
    MNE_COMPARE(cmd.count(), std::uint32_t(0));
    MNE_VERIFY(cmd.isJson());
}

void TestRtServerCommands::testCommandNameDescription()
{
    Command cmd("help", "Show help text", false);
    MNE_COMPARE(cmd.command(), std::string("help"));
    MNE_COMPARE(cmd.description(), std::string("Show help text"));
    MNE_COMPARE(cmd.count(), std::uint32_t(0));
    MNE_VERIFY(!cmd.isJson());
}

void TestRtServerCommands::testCommandWithParams()
{
    Command cmd("set", "Set a value", {"id", "value"}, {CommandValue(42), CommandValue("test")}, true);
    MNE_COMPARE(cmd.count(), std::uint32_t(2));
    MNE_COMPARE(cmd.pNames(), (mne::StringList{"id", "value"}));
    MNE_COMPARE(cmd.pValues().at(0).toInt(), 42);
    MNE_COMPARE(cmd.pValues().at(1).toString(), std::string("test"));
    // Auto-generated descriptions are empty
    MNE_COMPARE(cmd.pDescriptions(), (mne::StringList{"", ""}));
}

void TestRtServerCommands::testCommandWithParamsAndDescriptions()
{
    Command cmd("get", "Get info", {"id"}, {CommandValue(0)}, {"Client ID"}, true);
    MNE_COMPARE(cmd.count(), std::uint32_t(1));
    MNE_COMPARE(cmd.pDescriptions().at(0), std::string("Client ID"));
}

void TestRtServerCommands::testCommandFromJson()
{
    const mne::JSONDocument doc = oneCommandDocument("measinfo", "Get measurement info", "id", "int");
    Command cmd("measinfo", doc.object().value("commands").to_object().value("measinfo").to_object(), true);
    MNE_COMPARE(cmd.command(), std::string("measinfo"));
    MNE_COMPARE(cmd.description(), std::string("Get measurement info"));
    MNE_COMPARE(cmd.count(), std::uint32_t(1));
    MNE_COMPARE(cmd.pNames().at(0), std::string("id"));
    MNE_COMPARE(cmd.pDescriptions().at(0), std::string("Client ID"));
    MNE_COMPARE(cmd.pValues().at(0).typeName(), std::string("int"));
}

void TestRtServerCommands::testCommandCopy()
{
    Command original("test", "A test", {"x"}, {CommandValue(3.14)}, true);
    int executed = 0;
    original.connectExecuted([&executed](const Command&) { ++executed; });
    Command copy(original);
    MNE_COMPARE(copy.command(), original.command());
    MNE_COMPARE(copy.description(), original.description());
    MNE_COMPARE(copy.count(), original.count());
    MNE_COMPARE(copy.pValues().at(0).toDouble(), 3.14);
    copy.execute(); // callbacks belong to the original, as connections belong to a QObject
    MNE_COMPARE(executed, 0);
}

void TestRtServerCommands::testCommandAssignment()
{
    Command a("alpha", "First");
    Command b("beta", "Second");
    b = a;
    MNE_COMPARE(b.command(), std::string("alpha"));
    MNE_COMPARE(b.description(), std::string("First"));
}

void TestRtServerCommands::testCommandToJsonObject()
{
    Command cmd("measinfo", "Get info", {"id"}, {CommandValue("0")}, {"Client ID"}, true);
    const mne::JSONObject json = cmd.toJsonObject();
    MNE_COMPARE(json.value("description").to_std_string(), std::string("Get info"));
    const mne::JSONObject& params = json.value("parameters").to_object();
    MNE_VERIFY(params.contains("id"));
    MNE_COMPARE(params.value("id").to_object().value("description").to_std_string(), std::string("Client ID"));
    MNE_COMPARE(params.value("id").to_object().value("type").to_std_string(), std::string("QString"));
}

void TestRtServerCommands::testCommandToStringList()
{
    Command cmd("measinfo", "Get info", {"id"}, {CommandValue(0)}, {"Client ID"}, true);
    MNE_COMPARE(cmd.toStringList(), (mne::StringList{"measinfo", "[Client ID]", "Get info"}));
}

void TestRtServerCommands::testCommandToStringReadySend()
{
    Command cmd("measinfo", "Get info", {"id", "alias"}, {CommandValue(42), CommandValue("x")}, true);
    MNE_COMPARE(cmd.toStringReadySend(), std::string(R"("measinfo":{"id":"42","alias":"x"})"));
}

void TestRtServerCommands::testCommandSubscriptByName()
{
    Command cmd("set", "Set", {"id", "value"}, {CommandValue(1), CommandValue("abc")}, true);
    MNE_COMPARE(cmd["id"].toInt(), 1);
    MNE_COMPARE(cmd["value"].toString(), std::string("abc"));
    cmd["id"].setValue(99);
    MNE_COMPARE(cmd["id"].toInt(), 99);
    MNE_VERIFY(!cmd["missing"].isValid());
}

void TestRtServerCommands::testCommandSubscriptByIndex()
{
    Command cmd("get", "Get", {"x"}, {CommandValue(5)}, true);
    MNE_COMPARE(cmd[std::int32_t(0)].toInt(), 5);
    cmd[std::int32_t(0)].setValue(10);
    MNE_COMPARE(cmd[std::int32_t(0)].toInt(), 10);
    MNE_VERIFY(!cmd[std::int32_t(3)].isValid());
}

void TestRtServerCommands::testCommandConstSubscript()
{
    Command cmd("get", "Get", {"id"}, {CommandValue(7)}, true);
    const Command& cref = cmd;
    MNE_COMPARE(cref["id"].toInt(), 7);
}

void TestRtServerCommands::testCommandExecuteCallback()
{
    Command cmd("test", "Test");
    std::vector<std::string> received;
    cmd.connectExecuted([&received](const Command& command) { received.push_back(command.command()); });
    cmd.connectExecuted([&received](const Command&) { received.emplace_back("second"); });
    cmd.execute();
    MNE_COMPARE(received, (std::vector<std::string>{"test", "second"}));
}

void TestRtServerCommands::testCommandIsJson()
{
    Command cmd1(true);
    MNE_VERIFY(cmd1.isJson());
    Command cmd2(false);
    MNE_VERIFY(!cmd2.isJson());
    cmd2.isJson() = true;
    MNE_VERIFY(cmd2.isJson());
}

//=============================================================================================================
// RawCommand tests
//=============================================================================================================

void TestRtServerCommands::testRawCommandDefault()
{
    RawCommand raw;
    MNE_COMPARE(raw.command(), std::string(""));
    MNE_COMPARE(raw.count(), std::uint32_t(0));
    MNE_VERIFY(!raw.isJson());
}

void TestRtServerCommands::testRawCommandFromString_CLI()
{
    RawCommand raw("help", false);
    MNE_COMPARE(raw.command(), std::string("help"));
    MNE_VERIFY(!raw.isJson());
    raw.pValues().emplace_back("param1");
    raw.pValues().emplace_back("param2");
    MNE_COMPARE(raw.count(), std::uint32_t(2));
    MNE_COMPARE(raw.pValues().at(0), std::string("param1"));
}

void TestRtServerCommands::testRawCommandFromString_JSON()
{
    RawCommand raw("measinfo", true);
    MNE_COMPARE(raw.command(), std::string("measinfo"));
    MNE_VERIFY(raw.isJson());
}

void TestRtServerCommands::testRawCommandCopy()
{
    RawCommand original("test", true);
    original.pValues().emplace_back("val1");
    RawCommand copy(original);
    MNE_COMPARE(copy.command(), std::string("test"));
    MNE_VERIFY(copy.isJson());
    MNE_COMPARE(copy.count(), std::uint32_t(1));
    MNE_COMPARE(copy.pValues().at(0), std::string("val1"));
}

void TestRtServerCommands::testRawCommandAssignment()
{
    RawCommand a("alpha", true);
    a.pValues().emplace_back("x");
    RawCommand b;
    b = a;
    MNE_COMPARE(b.command(), std::string("alpha"));
    MNE_COMPARE(b.count(), std::uint32_t(1));
    MNE_COMPARE(b.pValues().at(0), std::string("x"));
}

void TestRtServerCommands::testRawCommandExecuteCallback()
{
    RawCommand raw("test", false);
    raw.pValues().emplace_back("param1");
    raw.pValues().emplace_back("param2");
    std::vector<std::string> received;
    raw.connectExecuted([&received](const std::vector<std::string>& params) { received = params; });
    raw.execute();
    MNE_COMPARE(received, (std::vector<std::string>{"param1", "param2"}));
}

//=============================================================================================================
// CommandParser tests
//=============================================================================================================

void TestRtServerCommands::testCommandParserCLI()
{
    CommandManager manager;
    manager.insert("help", "Show help");
    CommandParser parser;
    parser.attach(&manager);
    mne::StringList parsed;
    MNE_VERIFY(parser.parse("help", parsed));
    MNE_COMPARE(parsed, mne::StringList{"help"});
}

void TestRtServerCommands::testCommandParserJSON()
{
    CommandManager manager;
    manager.insert("stop", "Stop");
    CommandParser parser;
    parser.attach(&manager);
    mne::StringList parsed;
    MNE_VERIFY(parser.parse(R"({"commands":{"stop":{}}})", parsed));
    MNE_COMPARE(parsed, mne::StringList{"stop"});
}

void TestRtServerCommands::testCommandParserEmpty()
{
    CommandParser parser;
    mne::StringList parsed;
    MNE_VERIFY(!parser.parse("", parsed));
    MNE_VERIFY(!parser.parse("{not json", parsed));
}

void TestRtServerCommands::testCommandParserUnknown()
{
    CommandManager manager;
    manager.insert("help", "Show help");
    CommandParser parser;
    parser.attach(&manager);
    mne::StringList parsed;
    MNE_VERIFY(!parser.parse("unknown_command", parsed));
    MNE_VERIFY(parsed.empty());
}

void TestRtServerCommands::testCommandParserExists()
{
    CommandManager manager;
    manager.insert("help", "Show help");
    CommandParser parser;
    parser.attach(&manager);
    MNE_VERIFY(parser.exists("help"));
    MNE_VERIFY(!parser.exists("nonexistent"));
}

//=============================================================================================================
// CommandManager tests
//=============================================================================================================

void TestRtServerCommands::testCommandManagerDefault()
{
    CommandManager mgr;
    MNE_VERIFY(mgr.isActive());
    MNE_VERIFY(mgr.commandMap().empty());
}

void TestRtServerCommands::testCommandManagerInsertKeyDesc()
{
    CommandManager mgr;
    mgr.insert("help", "Show help");
    MNE_VERIFY(mgr.hasCommand("help"));
    MNE_COMPARE(mgr["help"].command(), std::string("help"));
    MNE_COMPARE(mgr["help"].description(), std::string("Show help"));
    MNE_VERIFY(!mgr["help"].isJson());
}

void TestRtServerCommands::testCommandManagerInsertCommand()
{
    CommandManager mgr;
    mgr.insert("stop", Command("stop", "Stop acquisition"));
    MNE_VERIFY(mgr.hasCommand("stop"));
    MNE_COMPARE(mgr["stop"].description(), std::string("Stop acquisition"));
}

void TestRtServerCommands::testCommandManagerInsertJsonDoc()
{
    CommandManager mgr(oneCommandDocument("measinfo", "Get measurement info", "id", "int"));
    MNE_VERIFY(mgr.hasCommand("measinfo"));
    MNE_COMPARE(mgr["measinfo"].description(), std::string("Get measurement info"));
    MNE_COMPARE(mgr["measinfo"].count(), std::uint32_t(1));
    MNE_VERIFY(mgr["measinfo"].isJson());

    // Commands already known are kept
    mgr.insert(oneCommandDocument("measinfo", "Other", "", ""));
    MNE_COMPARE(mgr["measinfo"].description(), std::string("Get measurement info"));
}

void TestRtServerCommands::testCommandManagerHasCommand()
{
    CommandManager mgr;
    MNE_VERIFY(!mgr.hasCommand("help"));
    mgr.insert("help", "Show help");
    MNE_VERIFY(mgr.hasCommand("help"));
    MNE_VERIFY(!mgr.hasCommand("stop"));
}

void TestRtServerCommands::testCommandManagerClear()
{
    CommandManager mgr;
    mgr.insert("help", "Show help");
    mgr.insert("stop", "Stop");
    MNE_COMPARE(mgr.commandMap().size(), std::size_t(2));
    mgr.clear();
    MNE_VERIFY(mgr.commandMap().empty());
}

void TestRtServerCommands::testCommandManagerSubscript()
{
    CommandManager mgr;
    mgr.insert("help", "Show help");
    MNE_COMPARE(mgr["help"].command(), std::string("help"));
    const CommandManager& constMgr = mgr;
    MNE_COMPARE(constMgr["help"].command(), std::string("help"));
    MNE_COMPARE(constMgr["none"].command(), std::string(""));
    MNE_VERIFY(!mgr.hasCommand("none"));
}

void TestRtServerCommands::testCommandManagerActiveToggle()
{
    CommandManager mgr;
    MNE_VERIFY(mgr.isActive());
    mgr.setStatus(false);
    MNE_VERIFY(!mgr.isActive());
    mgr.setStatus(true);
    MNE_VERIFY(mgr.isActive());
}

void TestRtServerCommands::testCommandManagerCommandMapChanged()
{
    CommandManager mgr;
    int changes = 0;
    mgr.connectCommandMapChanged([&changes] { ++changes; });
    mgr.insert("help", "Show help");
    MNE_COMPARE(changes, 1);
    mgr.insert("stop", "Stop");
    MNE_COMPARE(changes, 2);
}

void TestRtServerCommands::testCommandManagerUpdate()
{
    CommandManager mgr;
    mgr.insert("measinfo", Command("measinfo", "Get info", {"id"}, {CommandValue(0)}, true));
    CommandParser parser;
    parser.attach(&mgr);
    int executed = 0;
    mgr["measinfo"].connectExecuted([&executed](const Command&) { ++executed; });

    mne::StringList parsed;
    parser.parse("measinfo 42", parsed);

    MNE_COMPARE(executed, 1);
    MNE_COMPARE(mgr["measinfo"][std::int32_t(0)].toInt(), 42);
    MNE_VERIFY(!mgr["measinfo"].isJson()); // the dialect of the request
}

void TestRtServerCommands::testCommandManagerUpdateRejectsBadParameter()
{
    CommandManager mgr;
    mgr.insert("selcon", Command("selcon", "Select", {"ConID"}, {CommandValue(0)}, {"Connector ID"}, true));
    CommandParser parser;
    parser.attach(&mgr);
    int executed = 0;
    mgr["selcon"].connectExecuted([&executed](const Command&) { ++executed; });
    std::vector<std::string> replies;
    mgr.connectResponse([&replies](const std::string& reply, const Command&) { replies.push_back(reply); });

    mne::StringList parsed;
    MNE_VERIFY(parser.parse("selcon abc", parsed)); // known command ...
    MNE_VERIFY(parser.parse("selcon", parsed));     // ... and too few parameters
    MNE_COMPARE(executed, 0);
    // A client waits for the reply to every command, so a rejected one is answered too
    const std::vector<std::string> expected(2, "\tselcon needs [Connector ID]\r\n\n");
    MNE_COMPARE(replies, expected);
}

//=============================================================================================================
// Reply channels
//=============================================================================================================

void TestRtServerCommands::testCommandReply()
{
    CommandManager mgr;
    mgr.insert("info", Command("info", "Get info"));
    std::vector<std::pair<std::string, std::string>> replies;
    mgr.connectResponse([&replies](const std::string& reply, const Command& command) { replies.emplace_back(reply, command.command()); });
    mgr["info"].reply("result data");
    MNE_COMPARE(replies.size(), std::size_t(1));
    MNE_COMPARE(replies[0].first, std::string("result data"));
    MNE_COMPARE(replies[0].second, std::string("info"));

    Command loose("loose", "Not in a manager");
    loose.reply("nobody listens"); // no manager, no effect
    MNE_COMPARE(replies.size(), std::size_t(1));
}

void TestRtServerCommands::testCommandSend()
{
    CommandManager mgr;
    mgr.insert("go", Command("go", "Go"));
    std::vector<std::string> sent;
    mgr.connectTriggered([&sent](const Command& command) { sent.push_back(command.command()); });
    mgr["go"].send();
    MNE_COMPARE(sent, std::vector<std::string>{"go"});
}

void TestRtServerCommands::testCommandParserGetRawCommand()
{
    CommandManager mgr;
    mgr.insert("help", "Show help");
    CommandParser parser;
    parser.attach(&mgr);
    mne::StringList parsed;
    parser.parse("help", parsed);
    MNE_COMPARE(parser.getRawCommand().command(), std::string("help"));
}

void TestRtServerCommands::testCommandManagerFromJsonText()
{
    const std::string json = oneCommandDocument("stop", "Stop acquisition", "", "").to_json(mne::JSONDocument::Compact);
    CommandManager mgr(json);
    MNE_VERIFY(mgr.hasCommand("stop"));
    MNE_COMPARE(mgr["stop"].description(), std::string("Stop acquisition"));
}

void TestRtServerCommands::testCommandParserResponse()
{
    CommandParser parser;
    std::vector<std::string> replies;
    parser.connectResponse([&replies](const std::string& reply, const Command&) { replies.push_back(reply); });
    parser.response("ok", Command("x", "y"));
    MNE_COMPARE(replies, std::vector<std::string>{"ok"});
}

//=============================================================================================================
// Integration: Parser + Manager
//=============================================================================================================

void TestRtServerCommands::testParserManagerIntegration_CLI()
{
    CommandManager mgr;
    mgr.insert("help", "Show help");
    mgr.insert("set", Command("set", "Set value", {"value"}, {CommandValue(0)}, false));
    CommandParser parser;
    parser.attach(&mgr);

    mne::StringList parsed;
    MNE_VERIFY(parser.parse("help", parsed));
    MNE_COMPARE(parsed.at(0), std::string("help"));

    MNE_VERIFY(parser.parse("set 100", parsed));
    MNE_COMPARE(parsed, mne::StringList{"set"});
    MNE_COMPARE(mgr["set"][std::int32_t(0)].toInt(), 100);
}

void TestRtServerCommands::testParserManagerIntegration_JSON()
{
    CommandManager mgr;
    mgr.insert("measinfo", Command("measinfo", "Get info", {"id"}, {CommandValue(0)}, false));
    CommandParser parser;
    parser.attach(&mgr);
    int executed = 0;
    mgr["measinfo"].connectExecuted([&executed](const Command&) { ++executed; });

    mne::StringList parsed;
    MNE_VERIFY(parser.parse(R"({"commands":{"measinfo":{"id":"7"}}})", parsed));
    MNE_COMPARE(parsed, mne::StringList{"measinfo"});
    MNE_COMPARE(executed, 1);
    MNE_COMPARE(mgr["measinfo"]["id"].toInt(), 7);
    MNE_VERIFY(mgr["measinfo"].isJson());
}

//=============================================================================================================
// Edge cases
//=============================================================================================================

void TestRtServerCommands::testCommandReserializeRoundTrip()
{
    Command original("set", "Set a value", {"id", "value"}, {CommandValue(42), CommandValue("hello")}, {"Client ID", "Setting value"}, true);
    Command reconstructed("set", original.toJsonObject(), true);
    MNE_COMPARE(reconstructed.command(), original.command());
    MNE_COMPARE(reconstructed.description(), original.description());
    MNE_COMPARE(reconstructed.count(), original.count());
    MNE_COMPARE(reconstructed.pNames(), original.pNames());
    MNE_COMPARE(reconstructed.pDescriptions().at(0), std::string("Client ID"));
    MNE_COMPARE(reconstructed.pValues().at(0).typeName(), std::string("int"));
    MNE_COMPARE(reconstructed.pValues().at(1).typeName(), std::string("QString"));
}

void TestRtServerCommands::testCommandEmptyParamsToJson()
{
    Command cmd("help", "Show help", true);
    const mne::JSONObject json = cmd.toJsonObject();
    MNE_COMPARE(json.value("description").to_std_string(), std::string("Show help"));
    MNE_VERIFY(json.value("parameters").is_object());
    MNE_VERIFY(json.value("parameters").to_object().empty());
}

void TestRtServerCommands::testCommandMultipleParamTypes()
{
    Command cmd("multi", "Multi-type params", {"intParam", "floatParam", "stringParam", "boolParam"},
                {CommandValue(100), CommandValue(3.14), CommandValue("text"), CommandValue(true)}, true);
    MNE_COMPARE(cmd.count(), std::uint32_t(4));
    MNE_COMPARE(cmd["intParam"].toInt(), 100);
    MNE_VERIFY(std::abs(cmd["floatParam"].toDouble() - 3.14) < 0.001);
    MNE_COMPARE(cmd["stringParam"].toString(), std::string("text"));
    MNE_COMPARE(cmd["boolParam"].toBool(), true);
    const std::string ready = cmd.toStringReadySend();
    MNE_VERIFY(contains(ready, "\"intParam\":\"100\""));
    MNE_VERIFY(contains(ready, "\"boolParam\":\"true\""));
}

void TestRtServerCommands::testRawCommandCopyIndependence()
{
    RawCommand original("test", true);
    original.pValues().emplace_back("val");
    RawCommand copy(original);
    copy.pValues().emplace_back("extra");
    MNE_COMPARE(original.count(), std::uint32_t(1));
    MNE_COMPARE(copy.count(), std::uint32_t(2));
}

void TestRtServerCommands::testCommandManagerOverwriteCommand()
{
    CommandManager mgr;
    mgr.insert("test", "First description");
    int executed = 0;
    mgr["test"].connectExecuted([&executed](const Command&) { ++executed; });
    mgr.insert("test", "Second description");
    MNE_COMPARE(mgr["test"].description(), std::string("Second description"));
    MNE_COMPARE(mgr.commandMap().size(), std::size_t(1));
    mgr["test"].execute(); // the callbacks stay with the stored command
    MNE_COMPARE(executed, 1);
}

void TestRtServerCommands::testCommandManagerInsertMultipleFromJson()
{
    mne::JSONObject commands;
    commands.insert("start", mne::JSONObject{{"description", "Start acquisition"}, {"parameters", mne::JSONObject()}});
    commands.insert("stop", mne::JSONObject{{"description", "Stop acquisition"}, {"parameters", mne::JSONObject()}});
    commands.insert("help", mne::JSONObject{{"description", "Show help"}, {"parameters", mne::JSONObject()}});
    CommandManager mgr(mne::JSONDocument(mne::JSONObject{{"commands", commands}}));
    MNE_COMPARE(mgr.commandMap().size(), std::size_t(3));
    MNE_VERIFY(mgr.hasCommand("start"));
    MNE_VERIFY(mgr.hasCommand("stop"));
    MNE_VERIFY(mgr.hasCommand("help"));
    MNE_COMPARE(mgr["start"].description(), std::string("Start acquisition"));
}

void TestRtServerCommands::testCommandManagerInactiveSkipsParsing()
{
    CommandManager mgr;
    mgr.insert("help", "Show help");
    CommandParser parser;
    parser.attach(&mgr);
    mgr.setStatus(false);
    int executed = 0;
    mgr["help"].connectExecuted([&executed](const Command&) { ++executed; });
    mne::StringList parsed;
    MNE_VERIFY(parser.parse("help", parsed));
    MNE_COMPARE(executed, 0);
}

void TestRtServerCommands::testCommandParserMultipleSequentialParses()
{
    CommandManager mgr;
    mgr.insert("help", "Show help");
    mgr.insert("stop", "Stop");
    CommandParser parser;
    parser.attach(&mgr);
    mne::StringList parsed;
    MNE_VERIFY(parser.parse("help", parsed));
    MNE_COMPARE(parsed, mne::StringList{"help"});
    MNE_VERIFY(parser.parse("stop", parsed));
    MNE_COMPARE(parsed, mne::StringList{"stop"});
    MNE_VERIFY(parser.parse("help", parsed));
    MNE_COMPARE(parsed, mne::StringList{"help"});
}

void TestRtServerCommands::testCommandParserCLIWithMultipleParams()
{
    CommandManager mgr;
    mgr.insert("move", Command("move", "Move to position", {"x", "y", "z"}, {CommandValue(0), CommandValue(0), CommandValue(0)}, false));
    CommandParser parser;
    parser.attach(&mgr);
    mne::StringList parsed;
    MNE_VERIFY(parser.parse("move 10 20 30", parsed));
    MNE_COMPARE(mgr["move"][std::int32_t(0)].toInt(), 10);
    MNE_COMPARE(mgr["move"][std::int32_t(1)].toInt(), 20);
    MNE_COMPARE(mgr["move"][std::int32_t(2)].toInt(), 30);
}

void TestRtServerCommands::testCommandParserJsonWithMultipleCommands()
{
    CommandManager mgr;
    mgr.insert("start", "Start");
    mgr.insert("stop", "Stop");
    CommandParser parser;
    parser.attach(&mgr);
    mne::StringList parsed;
    MNE_VERIFY(parser.parse(R"({"commands":{"stop":{},"start":{}}})", parsed));
    MNE_COMPARE(parsed, (mne::StringList{"start", "stop"})); // in key order, as QJsonObject iterates
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestRtServerCommands, MNE_TEST(testCommandValueTypes), MNE_TEST(testCommandValueConvertFrom), MNE_TEST(testCommandDefaultConstruction), MNE_TEST(testCommandNameDescription), MNE_TEST(testCommandWithParams), MNE_TEST(testCommandWithParamsAndDescriptions), MNE_TEST(testCommandFromJson), MNE_TEST(testCommandCopy), MNE_TEST(testCommandAssignment), MNE_TEST(testCommandToJsonObject), MNE_TEST(testCommandToStringList), MNE_TEST(testCommandToStringReadySend), MNE_TEST(testCommandSubscriptByName), MNE_TEST(testCommandSubscriptByIndex), MNE_TEST(testCommandConstSubscript), MNE_TEST(testCommandExecuteCallback), MNE_TEST(testCommandIsJson), MNE_TEST(testRawCommandDefault), MNE_TEST(testRawCommandFromString_CLI), MNE_TEST(testRawCommandFromString_JSON), MNE_TEST(testRawCommandCopy), MNE_TEST(testRawCommandAssignment), MNE_TEST(testRawCommandExecuteCallback), MNE_TEST(testCommandParserCLI), MNE_TEST(testCommandParserJSON), MNE_TEST(testCommandParserEmpty), MNE_TEST(testCommandParserUnknown), MNE_TEST(testCommandParserExists), MNE_TEST(testCommandManagerDefault), MNE_TEST(testCommandManagerInsertKeyDesc), MNE_TEST(testCommandManagerInsertCommand), MNE_TEST(testCommandManagerInsertJsonDoc), MNE_TEST(testCommandManagerHasCommand), MNE_TEST(testCommandManagerClear), MNE_TEST(testCommandManagerSubscript), MNE_TEST(testCommandManagerActiveToggle), MNE_TEST(testCommandManagerCommandMapChanged), MNE_TEST(testCommandManagerUpdate), MNE_TEST(testCommandManagerUpdateRejectsBadParameter), MNE_TEST(testCommandReply), MNE_TEST(testCommandSend), MNE_TEST(testCommandParserGetRawCommand), MNE_TEST(testCommandManagerFromJsonText), MNE_TEST(testCommandParserResponse), MNE_TEST(testParserManagerIntegration_CLI), MNE_TEST(testParserManagerIntegration_JSON), MNE_TEST(testCommandReserializeRoundTrip), MNE_TEST(testCommandEmptyParamsToJson), MNE_TEST(testCommandMultipleParamTypes), MNE_TEST(testRawCommandCopyIndependence), MNE_TEST(testCommandManagerOverwriteCommand), MNE_TEST(testCommandManagerInsertMultipleFromJson), MNE_TEST(testCommandManagerInactiveSkipsParsing), MNE_TEST(testCommandParserMultipleSequentialParses), MNE_TEST(testCommandParserCLIWithMultipleParams), MNE_TEST(testCommandParserJsonWithMultipleCommands))
