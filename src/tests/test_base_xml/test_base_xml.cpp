//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_base_xml.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Tests parse_xml() and read_xml_file() against the element trees Qt's QXmlStreamReader (Qt 6.12) read from
 *           the same documents, frozen when the test left Qt Test (TASK 26).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/byte_stream.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/xml.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <optional>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

/** The tree of @p element as text: <name a=[value]>text children</>, attributes in their order. */
std::string describe(const XMLElement& element)
{
    std::string out = "<" + element.name;
    for (const auto& [name, value] : element.attributes) {
        out += " " + name + "=[" + value + "]";
    }
    out += ">" + element.text;
    for (const XMLElement& child : element.children) {
        out += describe(child);
    }
    return out + "</>";
}

} // namespace

//=============================================================================================================
/**
 * @brief Tests the XML reader.
 */
class TestBaseXml
{
public:
    void readsWellFormedDocumentsLikeQt_data();
    void readsWellFormedDocumentsLikeQt();
    void rejectsMalformedDocumentsLikeQt_data();
    void rejectsMalformedDocumentsLikeQt();
    void findsAttributesAndChildrenByName();
    void readsDeeplyNestedDocuments();
    void readsFilesAndNamesThemInErrors();
};

//=============================================================================================================

void TestBaseXml::readsWellFormedDocumentsLikeQt_data()
{
    // The trees QXmlStreamReader read; Qt reports namespace declarations apart, the documents declare them first
    mne::test::add_column<std::string>("document");
    mne::test::add_column<std::string>("expected");
    mne::test::new_row("captrak") << std::string(
                                         "<?xml version=\"1.0\" encoding=\"utf-8\"?>\r\n<BrainVisionCapTrak>\r\n  <CapTrakElectrodeList>\r\n"
                                         "    <CapTrakElectrode><Name>Fp1</Name><X>-27.5</X><Y>88.1</Y><Z>-3.2</Z><Channel>1</Channel></CapTrakElectrode>\r\n"
                                         "    <CapTrakElectrode><Name>Nasion</Name><X>0</X><Y>95</Y><Z>-30</Z><Channel></Channel></CapTrakElectrode>\r\n"
                                         "  </CapTrakElectrodeList>\r\n</BrainVisionCapTrak>\r\n")
                                  << std::string("<BrainVisionCapTrak>\n  \n<CapTrakElectrodeList>\n    \n    \n  <CapTrakElectrode><Name>Fp1</><X>-27.5</>"
                                                 "<Y>88.1</><Z>-3.2</><Channel>1</></><CapTrakElectrode><Name>Nasion</><X>0</><Y>95</><Z>-30</>"
                                                 "<Channel></></></></>");
    mne::test::new_row("egi namespaces") << std::string(
                                                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<coordinates xmlns=\"http://www.egi.com/coordinates_mff\" "
                                                "xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\n<sensorLayout><sensors>\n"
                                                "<sensor><name></name><number>1</number><type>0</type><x>6.96</x><y>5.38</y><z>-2.22</z></sensor>\n"
                                                "<xsi:sensor xsi:kind='ref'><number>2</number></xsi:sensor>\n</sensors></sensorLayout></coordinates>")
                                         << std::string("<coordinates xmlns=[http://www.egi.com/coordinates_mff] "
                                                        "xmlns:xsi=[http://www.w3.org/2001/XMLSchema-instance]>\n<sensorLayout><sensors>\n\n\n<sensor>"
                                                        "<name></><number>1</><type>0</><x>6.96</><y>5.38</><z>-2.22</></><xsi:sensor xsi:kind=[ref]>"
                                                        "<number>2</></></></></>");
    mne::test::new_row("references and cdata") << std::string(
                                                      "<a t='&lt;&gt;&amp;&apos;&quot;&#65;&#x263A;&#x1F600;'>x &amp; y<![CDATA[ <raw> & ]]>z&#10;<b/>tail</a>")
                                               << std::string("<a t=[<>&'\"A\xE2\x98\xBA\xF0\x9F\x98\x80]>x & y <raw> & z\ntail<b></></>");
    mne::test::new_row("comments pi doctype") << std::string(
                                                     "\xEF\xBB\xBF<?xml version='1.0'?><!-- head --><!DOCTYPE a [<!ELEMENT a ANY>]><?style x?>"
                                                     "<a><!-- inside -->1<?pi data?>2</a><!-- tail -->\n")
                                              << std::string("<a>12</>");
    mne::test::new_row("attribute white space") << std::string("<a v=\"one\ttwo\nthree\r\nfour\" w = 'x' />")
                                                << std::string("<a v=[one two three four] w=[x]></>");
    mne::test::new_row("latin1") << std::string("<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?><a n=\"M\xFCller\">Gr\xF6\xDF"
                                                "e</a>")
                                 << std::string("<a n=[M\xC3\xBCller]>Gr\xC3\xB6\xC3\x9F"
                                                "e</>");
    mne::test::new_row("utf8 names") << std::string("<\xC3\xA9l\xC3\xA9"
                                                    "ment attr\xC3\xAF=\"\xE2\x82\xAC\">\xE2\x82\xAC</\xC3\xA9l\xC3\xA9"
                                                    "ment>")
                                     << std::string("<\xC3\xA9l\xC3\xA9"
                                                    "ment attr\xC3\xAF=[\xE2\x82\xAC]>\xE2\x82\xAC</>");
}

void TestBaseXml::readsWellFormedDocumentsLikeQt()
{
    MNE_FETCH(std::string, document);
    MNE_FETCH(std::string, expected);
    const Expected<XMLElement> ours = parse_xml(document);
    MNE_VERIFY2(ours.has_value(), ours ? "" : ours.error().what());
    MNE_COMPARE(describe(*ours), expected);
}

//=============================================================================================================

void TestBaseXml::rejectsMalformedDocumentsLikeQt_data()
{
    // Every one of them QXmlStreamReader found malformed
    mne::test::add_column<std::string>("document");
    mne::test::new_row("empty") << std::string("");
    mne::test::new_row("only a comment") << std::string("<!-- x -->");
    mne::test::new_row("mismatched tags") << std::string("<a><b></a></b>");
    mne::test::new_row("unclosed") << std::string("<a><b></b>");
    mne::test::new_row("two roots") << std::string("<a/><b/>");
    mne::test::new_row("text after root") << std::string("<a/>x");
    mne::test::new_row("undeclared entity") << std::string("<a>&nbsp;</a>");
    mne::test::new_row("bare ampersand") << std::string("<a>a & b</a>");
    mne::test::new_row("lt in attribute") << std::string("<a v='<'/>");
    mne::test::new_row("unquoted attribute") << std::string("<a v=1/>");
    mne::test::new_row("duplicate attribute") << std::string("<a v='1' v='2'/>");
    mne::test::new_row("attributes not separated") << std::string("<a v='1'w='2'/>");
    mne::test::new_row("unterminated comment") << std::string("<a><!-- x </a>");
    mne::test::new_row("cdata end in text") << std::string("<a>]]></a>");
    mne::test::new_row("character reference to nul") << std::string("<a>&#0;</a>");
    mne::test::new_row("invalid utf8") << std::string("<a>\xFF</a>");
}

void TestBaseXml::rejectsMalformedDocumentsLikeQt()
{
    MNE_FETCH(std::string, document);
    const Expected<XMLElement> ours = parse_xml(document);
    MNE_VERIFY(!ours.has_value());
    MNE_COMPARE(ours.error().code, ErrorCode::Format);
}

//=============================================================================================================

void TestBaseXml::findsAttributesAndChildrenByName()
{
    const Expected<XMLElement> root = parse_xml("<egi:sensors xmlns:egi='u'><egi:sensor id='7'><x>1</x><x>2</x></egi:sensor></egi:sensors>");
    MNE_VERIFY(root.has_value());
    MNE_COMPARE(root->local_name(), std::string_view("sensors"));
    const XMLElement* sensor = root->child("sensor");
    MNE_VERIFY(sensor != nullptr);
    MNE_COMPARE(sensor->name, std::string("egi:sensor"));
    MNE_COMPARE(*sensor->attribute("id"), std::string("7"));
    MNE_VERIFY(sensor->attribute("missing") == nullptr);
    MNE_COMPARE(sensor->child("x")->text, std::string("1"));
    MNE_VERIFY(sensor->child("y") == nullptr);
}

//=============================================================================================================

void TestBaseXml::readsDeeplyNestedDocuments()
{
    // The parser keeps its own stack, so the depth of a document is not bounded by the call stack
    const int depth = 5000;
    std::string document;
    for (int i = 0; i < depth; ++i)
        document += "<a>";
    document += "leaf";
    for (int i = 0; i < depth; ++i)
        document += "</a>";
    const Expected<XMLElement> root = parse_xml(document);
    MNE_VERIFY(root.has_value());
    const XMLElement* element = &*root;
    for (int i = 1; i < depth; ++i)
        element = &element->children.front();
    MNE_COMPARE(element->text, std::string("leaf"));
}

//=============================================================================================================

void TestBaseXml::readsFilesAndNamesThemInErrors()
{
    const TemporaryDirectory dir("test_base_xml");
    MNE_VERIFY(dir.is_valid());
    const std::filesystem::path good = dir.file_path("good.xml");
    const std::filesystem::path bad = dir.file_path("bad.xml");
    MNE_VERIFY(write_text_file(good, "<a><b>1</b></a>").has_value());
    MNE_VERIFY(write_text_file(bad, "<a>\n<b></a>").has_value());

    const Expected<XMLElement> read = read_xml_file(good);
    MNE_VERIFY(read.has_value());
    MNE_COMPARE(read->child("b")->text, std::string("1"));

    const Expected<XMLElement> malformed = read_xml_file(bad);
    MNE_VERIFY(!malformed.has_value());
    MNE_COMPARE(malformed.error().code, ErrorCode::Format);
    const std::string message = malformed.error().what();
    MNE_VERIFY2(message.find("bad.xml") != std::string::npos && message.find("line 2") != std::string::npos, message.c_str());

    const Expected<XMLElement> missing = read_xml_file(dir.file_path("missing.xml"));
    MNE_VERIFY(!missing.has_value());
    MNE_COMPARE(missing.error().code, ErrorCode::Io);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestBaseXml, MNE_TEST_DATA(readsWellFormedDocumentsLikeQt), MNE_TEST_DATA(rejectsMalformedDocumentsLikeQt), MNE_TEST(findsAttributesAndChildrenByName), MNE_TEST(readsDeeplyNestedDocuments), MNE_TEST(readsFilesAndNamesThemInErrors))
