//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_core_annotations.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Tests for Annotations class.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/core/annotations.h>
#include <mne/io/fiff/fiff_annotations_io.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
/**
 * DECLARE CLASS TestCoreAnnotations
 *
 * @brief The TestCoreAnnotations class provides tests for Annotations.
 */
class TestCoreAnnotations
{
public:
    void initTestCase();

    // Construction and basic operations
    void testDefaultConstruction();
    void testAppendAndSize();
    void testAppendConvenience();
    void testOperatorIndex();
    void testRemove();
    void testClear();
    void testIsEmpty();

    // Time-sample conversion
    void testOnsetToSample();
    void testEndToSample();

    // Filtering and selection
    void testSelectByDescription();
    void testSelectByChannel();
    void testCrop();

    // JSON I/O
    void testWriteReadJson();
    void testWriteReadJsonMultiple();

    // CSV I/O
    void testWriteReadCsv();

    // Generic read/write (format auto-detection)
    void testWriteReadAutoJson();

    // Edge cases
    void testEmptyAnnotations();
    void testSelectNoMatch();
    void testCropEmpty();
    void testReadersReportWhyTheyFail();

    void cleanupTestCase();

private:
    std::filesystem::path file(const char* name) const
    {
        return m_tempDir.file_path(name);
    }

    mne::TemporaryDirectory m_tempDir;
};

//=============================================================================================================

void TestCoreAnnotations::initTestCase()
{
    MNE_VERIFY(m_tempDir.is_valid());
}

//=============================================================================================================

void TestCoreAnnotations::testDefaultConstruction()
{
    Annotations annot;
    MNE_COMPARE(annot.size(), std::size_t{0});
    MNE_VERIFY(annot.empty());
}

//=============================================================================================================

void TestCoreAnnotations::testAppendAndSize()
{
    Annotations annot;
    Annotation entry;
    entry.onset = 1.0;
    entry.duration = 0.5;
    entry.description = "stimulus/1";

    annot.push_back(entry);
    MNE_COMPARE(annot.size(), std::size_t{1});
    MNE_COMPARE(annot[0].onset, 1.0);
    MNE_COMPARE(annot[0].duration, 0.5);
    MNE_COMPARE(annot[0].description, std::string("stimulus/1"));
}

//=============================================================================================================

void TestCoreAnnotations::testAppendConvenience()
{
    Annotations annot;
    annot.append(2.5, 1.0, "response/1", {"MEG 0111"});
    annot[0].comment = "good response";

    MNE_COMPARE(annot.size(), std::size_t{1});
    MNE_COMPARE(annot[0].onset, 2.5);
    MNE_COMPARE(annot[0].duration, 1.0);
    MNE_COMPARE(annot[0].description, std::string("response/1"));
    MNE_COMPARE(annot[0].ch_names, std::vector<std::string>{"MEG 0111"});
    MNE_COMPARE(annot[0].comment, std::string("good response"));
}

//=============================================================================================================

void TestCoreAnnotations::testOperatorIndex()
{
    Annotations annot;
    annot.append(0.0, 0.1, "event/1");
    annot.append(1.0, 0.2, "event/2");

    const Annotation& first = annot[0];
    MNE_COMPARE(first.description, std::string("event/1"));

    // Mutable access
    annot[1].description = "event/2_modified";
    MNE_COMPARE(annot[1].description, std::string("event/2_modified"));
}

//=============================================================================================================

void TestCoreAnnotations::testRemove()
{
    Annotations annot;
    annot.append(0.0, 0.1, "a");
    annot.append(1.0, 0.2, "b");
    annot.append(2.0, 0.3, "c");

    annot.erase(annot.begin() + 1); // Remove "b"
    MNE_COMPARE(annot.size(), std::size_t{2});
    MNE_COMPARE(annot[0].description, std::string("a"));
    MNE_COMPARE(annot[1].description, std::string("c"));
}

//=============================================================================================================

void TestCoreAnnotations::testClear()
{
    Annotations annot;
    annot.append(0.0, 0.1, "a");
    annot.append(1.0, 0.2, "b");
    annot.clear();

    MNE_COMPARE(annot.size(), std::size_t{0});
    MNE_VERIFY(annot.empty());
}

//=============================================================================================================

void TestCoreAnnotations::testIsEmpty()
{
    Annotations annot;
    MNE_VERIFY(annot.empty());
    annot.append(0.0, 0.1, "x");
    MNE_VERIFY(!annot.empty());
}

//=============================================================================================================

void TestCoreAnnotations::testOnsetToSample()
{
    Annotations annot;
    annot.append(1.5, 0.5, "test");

    double sfreq = 1000.0;
    int firstSample = 0;
    int sample = annot.onset_to_sample(0, sfreq, firstSample);
    MNE_COMPARE(sample, 1500);
}

//=============================================================================================================

void TestCoreAnnotations::testEndToSample()
{
    Annotations annot;
    annot.append(1.5, 0.5, "test");

    double sfreq = 1000.0;
    int firstSample = 0;
    int sample = annot.end_to_sample(0, sfreq, firstSample);
    MNE_COMPARE(sample, 2000);
}

//=============================================================================================================

void TestCoreAnnotations::testSelectByDescription()
{
    Annotations annot;
    annot.append(0.0, 0.1, "stimulus/1");
    annot.append(1.0, 0.1, "response/1");
    annot.append(2.0, 0.1, "stimulus/2");
    annot.append(3.0, 0.1, "response/2");

    Annotations stimuli = annot.select("stimulus");
    MNE_COMPARE(stimuli.size(), std::size_t{2});
    MNE_COMPARE(stimuli[0].description, std::string("stimulus/1"));
    MNE_COMPARE(stimuli[1].description, std::string("stimulus/2"));
}

//=============================================================================================================

void TestCoreAnnotations::testSelectByChannel()
{
    Annotations annot;
    annot.append(0.0, 0.1, "bad", {"MEG 0111", "MEG 0112"});
    annot.append(1.0, 0.1, "bad", {"MEG 0211"});
    annot.append(2.0, 0.1, "bad", {"MEG 0111"});

    Annotations ch0111 = annot.select_by_channel("MEG 0111");
    MNE_COMPARE(ch0111.size(), std::size_t{2});
}

//=============================================================================================================

void TestCoreAnnotations::testCrop()
{
    Annotations annot;
    annot.append(0.5, 0.1, "a");
    annot.append(1.5, 0.1, "b");
    annot.append(2.5, 0.1, "c");
    annot.append(3.5, 0.1, "d");

    Annotations cropped = annot.crop(1.0, 3.0);
    MNE_COMPARE(cropped.size(), std::size_t{2});
    MNE_COMPARE(cropped[0].description, std::string("b"));
    MNE_COMPARE(cropped[1].description, std::string("c"));
}

//=============================================================================================================

void TestCoreAnnotations::testWriteReadJson()
{
    Annotations original;
    original.append(0.0, 0.5, "event/1", {"MEG 0111"});
    original[0].comment = "comment1";
    original[0].extras = {{"hed", std::string("Sensory-event")}, {"trial", std::int64_t{3}}, {"sample", std::int64_t{9007199254740993}}, {"score", 0.25}, {"valid", true}, {"note", std::monostate{}}};
    original.append(1.0, 0.3, "event/2");

    const std::filesystem::path path = file("annot_test.json");
    MNE_VERIFY(write_annotations_json(path, original).has_value());

    const Annotations restored = read_annotations_json(path).value();
    MNE_COMPARE(restored.size(), std::size_t{2});
    MNE_COMPARE(restored[0].onset, 0.0);
    MNE_COMPARE(restored[0].description, std::string("event/1"));
    MNE_COMPARE(restored[1].onset, 1.0);
    MNE_COMPARE(restored[0], original[0]); // channels, comment and every extras type survive
    MNE_COMPARE(restored[1], original[1]);
}

//=============================================================================================================

void TestCoreAnnotations::testWriteReadJsonMultiple()
{
    Annotations original;
    for (int i = 0; i < 100; ++i) {
        original.append(i * 0.5, 0.1, "event/" + std::to_string(i));
    }

    const std::filesystem::path path = file("annot_many.json");
    MNE_VERIFY(write_annotations_json(path, original).has_value());

    const Annotations restored = read_annotations_json(path).value();
    MNE_COMPARE(restored.size(), std::size_t{100});
    MNE_COMPARE(restored[99].description, std::string("event/99"));
}

//=============================================================================================================

void TestCoreAnnotations::testWriteReadCsv()
{
    Annotations original;
    original.append(0.0, 0.5, "stim");
    original.append(3600.123456, 0.3, "resp");

    const std::filesystem::path path = file("annot_test.csv");
    MNE_VERIFY(write_annotations_csv(path, original).has_value());

    const Annotations restored = read_annotations_csv(path).value();
    MNE_COMPARE(restored.size(), std::size_t{2});
    MNE_COMPARE(restored[0].onset, 0.0);
    MNE_COMPARE(restored[1].onset, 3600.123456);
    MNE_COMPARE(restored[0].description, std::string("stim"));
}

//=============================================================================================================

void TestCoreAnnotations::testWriteReadAutoJson()
{
    Annotations original;
    original.append(0.0, 0.5, "auto_test");

    const std::filesystem::path path = file("annot_auto.json");
    MNE_VERIFY(write_annotations(path, original).has_value());

    const Annotations restored = read_annotations(path).value();
    MNE_COMPARE(restored.size(), std::size_t{1});
    MNE_COMPARE(restored[0].description, std::string("auto_test"));
}

//=============================================================================================================

void TestCoreAnnotations::testEmptyAnnotations()
{
    Annotations empty;
    const std::filesystem::path path = file("annot_empty.json");
    MNE_VERIFY(write_annotations_json(path, empty).has_value());

    const Annotations restored = read_annotations_json(path).value();
    MNE_COMPARE(restored.size(), std::size_t{0});
}

//=============================================================================================================

void TestCoreAnnotations::testSelectNoMatch()
{
    Annotations annot;
    annot.append(0.0, 0.1, "stimulus/1");
    Annotations result = annot.select("nonexistent");
    MNE_COMPARE(result.size(), std::size_t{0});
}

//=============================================================================================================

void TestCoreAnnotations::testCropEmpty()
{
    Annotations annot;
    Annotations cropped = annot.crop(0.0, 10.0);
    MNE_COMPARE(cropped.size(), std::size_t{0});
}

//=============================================================================================================

void TestCoreAnnotations::testReadersReportWhyTheyFail()
{
    MNE_COMPARE(read_annotations(file("missing.json")).error().code, mne::ErrorCode::Io);
    MNE_COMPARE(read_annotations_csv(file("missing.csv")).error().code, mne::ErrorCode::Io);

    const std::filesystem::path broken = file("broken.json");
    std::ofstream(broken) << "{\"annotations\": [";
    MNE_COMPARE(read_annotations_json(broken).error().code, mne::ErrorCode::Format);

    Annotations annot;
    annot.append(0.0, 1.0, "x");
    MNE_COMPARE(write_annotations(file("no/such/dir/annot.json"), annot).error().code, mne::ErrorCode::Io);

    // An unknown extension is read as JSON when it is JSON, otherwise as CSV
    const std::filesystem::path text = file("annot.txt");
    std::ofstream(text) << "onset,duration,description\n1.5,0.5,BAD_x, with comma\n";
    const Annotations csv = read_annotations(text).value();
    MNE_COMPARE(csv.size(), std::size_t{1});
    MNE_COMPARE(csv[0].description, std::string("BAD_x, with comma"));
}

//=============================================================================================================

void TestCoreAnnotations::cleanupTestCase()
{
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestCoreAnnotations, MNE_TEST(testDefaultConstruction), MNE_TEST(testAppendAndSize), MNE_TEST(testAppendConvenience), MNE_TEST(testOperatorIndex), MNE_TEST(testRemove), MNE_TEST(testClear), MNE_TEST(testIsEmpty), MNE_TEST(testOnsetToSample), MNE_TEST(testEndToSample), MNE_TEST(testSelectByDescription), MNE_TEST(testSelectByChannel), MNE_TEST(testCrop), MNE_TEST(testWriteReadJson), MNE_TEST(testWriteReadJsonMultiple), MNE_TEST(testWriteReadCsv), MNE_TEST(testWriteReadAutoJson), MNE_TEST(testEmptyAnnotations), MNE_TEST(testSelectNoMatch), MNE_TEST(testCropEmpty), MNE_TEST(testReadersReportWhyTheyFail))
