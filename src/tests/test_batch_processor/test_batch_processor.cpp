//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_batch_processor.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.1.0
 * @date     June, 2026
 * @brief    Unit tests for BatchProcessor (mne_process_raw processing pipeline).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "../../tools/preprocessing/mne_process_raw/batchprocessor.h"
#include <mne/core/events.h>
#include <mne/io/fiff/fiff_events_io.h>
#include <mne/core/evoked_set.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/core/raw.h>
#include <mne/core/info.h>
#include <mne/core/channel_info.h>
#include <mne/core/constants.h>
#include <mne/base/json.h>
#include <mne/io/fiff/fiff_raw_writer.h>
#include <mne/io/raw_writer.h>
#include <mne/math/matrix.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/base/string_utils.h>
#include <mne/base/byte_stream.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>
#include <string>
#include <filesystem>
#include <cstdint>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace MNEPROCESSRAWAPP;
using namespace mne;

//=============================================================================================================
/**
 * @brief Tests for BatchProcessor: composeSaveNames, writeLog, and run pipeline.
 */
class TestBatchProcessor
{
public:
    void initTestCase();

    // composeSaveNames tests
    void testComposeSaveNamesBasic();
    void testComposeSaveNamesStripRawSuffix();
    void testComposeSaveNamesStripFifSuffix();
    void testComposeSaveNamesStripSssSuffix();
    void testComposeSaveNamesStripDir();
    void testComposeSaveNamesEmptyTag();
    void testComposeSaveNamesEmptyRawName();

    // writeLog tests
    void testWriteLogBasic();
    void testWriteLogEmptyParams();
    void testWriteLogOpenFailure();

    // run pipeline tests
    void testRunNoRawFiles();
    void testRunInvalidRawFile();
    void testRunWithSampleData();
    void testRunSaveFilteredData();
    void testRunWideTriggers();
    void testRunInvalidAverageDescription();
    void testRunInvalidCovarianceDescription();
    void testRunDetectsEventsWithoutMask();
    void testRunGrandAverageWeightsByNave();

    void cleanupTestCase();

private:
    std::string m_sResourcePath;
    mne::TemporaryDirectory m_tempDir;
};

//=============================================================================================================

void TestBatchProcessor::initTestCase()
{
    std::string binDir = mne::utf8_from_path(mne::executable_dir());
    m_sResourcePath = binDir + "/../resources/data/mne-cpp-test-data/";
    MNE_VERIFY(m_tempDir.is_valid());
}

//=============================================================================================================
// composeSaveNames tests
//=============================================================================================================

void TestBatchProcessor::testComposeSaveNamesBasic()
{
    std::string saveName, logName;
    bool ok = BatchProcessor::composeSaveNames(
        "/path/to/data.fif", "_processed", false, saveName, logName);

    MNE_VERIFY(ok);
    MNE_VERIFY(saveName.ends_with("_processed.fif"));
    MNE_VERIFY(logName.ends_with("_processed.log"));
}

void TestBatchProcessor::testComposeSaveNamesStripRawSuffix()
{
    std::string saveName, logName;
    bool ok = BatchProcessor::composeSaveNames(
        "/path/to/data_raw.fif", "_ave", false, saveName, logName);

    MNE_VERIFY(ok);
    MNE_COMPARE(saveName, std::string("/path/to/data_ave.fif"));
    MNE_COMPARE(logName, std::string("/path/to/data_ave.log"));
}

void TestBatchProcessor::testComposeSaveNamesStripFifSuffix()
{
    std::string saveName, logName;
    bool ok = BatchProcessor::composeSaveNames(
        "/path/to/sample.fif", "_cov", false, saveName, logName);

    MNE_VERIFY(ok);
    MNE_COMPARE(saveName, std::string("/path/to/sample_cov.fif"));
    MNE_COMPARE(logName, std::string("/path/to/sample_cov.log"));
}

void TestBatchProcessor::testComposeSaveNamesStripSssSuffix()
{
    std::string saveName, logName;
    bool ok = BatchProcessor::composeSaveNames(
        "/path/to/data_sss_raw.fif", "_ave", false, saveName, logName);

    MNE_VERIFY(ok);
    // Both _sss and _raw.fif should be stripped
    MNE_COMPARE(saveName, std::string("/path/to/data_ave.fif"));
    MNE_COMPARE(logName, std::string("/path/to/data_ave.log"));
}

void TestBatchProcessor::testComposeSaveNamesStripDir()
{
    std::string saveName, logName;
    bool ok = BatchProcessor::composeSaveNames(
        "/long/path/to/data_raw.fif", "_processed", true, saveName, logName);

    MNE_VERIFY(ok);
    // Directory should be stripped
    MNE_VERIFY(!saveName.contains("/long/path/"));
    MNE_COMPARE(saveName, std::string("data_processed.fif"));
}

void TestBatchProcessor::testComposeSaveNamesEmptyTag()
{
    std::string saveName, logName;
    bool ok = BatchProcessor::composeSaveNames(
        "/path/to/data.fif", "", false, saveName, logName);

    MNE_VERIFY(!ok);
}

void TestBatchProcessor::testComposeSaveNamesEmptyRawName()
{
    std::string saveName, logName;
    bool ok = BatchProcessor::composeSaveNames(
        "", "_tag", false, saveName, logName);

    MNE_VERIFY(!ok);
}

//=============================================================================================================
// writeLog tests
//=============================================================================================================

void TestBatchProcessor::testWriteLogBasic()
{
    const std::string logPath = mne::utf8_from_path(m_tempDir.file_path("test_log.log"));
    const std::string logContent = "Test log content\nLine 2\n";

    bool ok = BatchProcessor::writeLog(logPath, logContent);
    MNE_VERIFY(ok);

    const mne::Expected<std::string> read = mne::read_text_file(mne::path_from_utf8(logPath));
    MNE_VERIFY(read.has_value());
    std::string readBack = *read;
    std::erase(readBack, '\r'); // read as text

    MNE_COMPARE(readBack, logContent);
}

void TestBatchProcessor::testWriteLogEmptyParams()
{
    // Empty log file path or content should return true (no-op)
    MNE_VERIFY(BatchProcessor::writeLog("", "content"));
    MNE_VERIFY(BatchProcessor::writeLog("/some/path.log", ""));
}

void TestBatchProcessor::testWriteLogOpenFailure()
{
    MNE_VERIFY(!BatchProcessor::writeLog(mne::utf8_from_path(m_tempDir.path()), "content"));
}

//=============================================================================================================
// run pipeline tests
//=============================================================================================================

void TestBatchProcessor::testRunNoRawFiles()
{
    ProcessingSettings settings;
    // No raw files specified — should fail
    int result = BatchProcessor::run(settings);
    MNE_VERIFY(result != 0);
}

void TestBatchProcessor::testRunInvalidRawFile()
{
    std::string rawPath = mne::utf8_from_path(m_tempDir.file_path("not_raw.fif"));
    MNE_VERIFY(mne::write_text_file(mne::path_from_utf8(rawPath), "not a FIFF file").has_value());

    ProcessingSettings settings;
    settings.rawFiles.push_back(rawPath);
    MNE_VERIFY(BatchProcessor::run(settings) != 0);
}

void TestBatchProcessor::testRunWithSampleData()
{
    std::string rawPath = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
    if (!std::filesystem::exists(mne::path_from_utf8(rawPath)))
        MNE_SKIP("Sample raw data not available");

    ProcessingSettings settings;
    settings.rawFiles.push_back(rawPath);
    // Default settings: no averaging, no covariance, just open and process
    int result = BatchProcessor::run(settings);
    MNE_COMPARE(result, 0);
}

void TestBatchProcessor::testRunSaveFilteredData()
{
    std::string rawPath = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
    if (!std::filesystem::exists(mne::path_from_utf8(rawPath)))
        MNE_SKIP("Sample raw data not available");

    std::string outPath = mne::utf8_from_path(m_tempDir.file_path("processed_raw.fif"));

    ProcessingSettings settings;
    settings.rawFiles.push_back(rawPath);
    settings.saveFiles.push_back(outPath);
    settings.decimation = 1;

    int result = BatchProcessor::run(settings);
    MNE_COMPARE(result, 0);

    // Verify output file was created
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(outPath)));
    MNE_VERIFY(std::filesystem::file_size(mne::path_from_utf8(outPath)) > 0);
}

void TestBatchProcessor::testRunWideTriggers()
{
    const auto source = m_tempDir.file_path("input_raw.fif");
    const auto output = m_tempDir.file_path("wide_raw.fif");
    Info info;
    info.nchan = 2;
    info.sfreq = 200.0f;
    info.lowpass = 100.0f;
    info.highpass = 0.0f;
    for (const bool stim : {false, true}) {
        ChannelInfo channel;
        channel.kind = stim ? FIFFV_STIM_CH : FIFFV_EEG_CH;
        channel.unit = stim ? FIFF_UNIT_NONE : FIFF_UNIT_V;
        channel.unit_mul = FIFF_UNITM_NONE;
        channel.cal = stim ? 1.0f : 1e-6f;
        channel.range = 1.0f;
        channel.ch_name = stim ? "STI 014" : "EEG 001";
        channel.scanNo = channel.logNo = stim ? 2 : 1;
        info.ch_names.push_back(channel.ch_name);
        info.chs.push_back(channel);
    }
    RawWriterOptions options;
    options.sampleType = RawSampleType::Int32;
    options.firstSample = 51;
    options.bufferSamples = 2000;
    FIFFRawWriter writer;
    MNE_VERIFY(writer.begin(source, info, options));
    std::vector<std::int32_t> samples(4000);
    samples[100 * 2 + 1] = 16777217;
    samples[100 * 2] = 100;
    for (int i = 0; i < 8; ++i) {
        MNE_VERIFY(writer.append(0, RawBlockView(samples.data(), 2, 2000, 1, 2)));
    }
    MNE_VERIFY(writer.finish());

    ProcessingSettings settings;
    settings.rawFiles = {utf8_from_path(source)};
    settings.saveFiles = {utf8_from_path(output)};
    settings.lowpass = 35.0;
    settings.lowpassWidth = 5.0;
    settings.decimation = 2;
    settings.splitSize = 1152 * 1024;
    JSONObject result;
    MNE_COMPARE(BatchProcessor::run(settings, &result), 0);
    const auto run = result["runs"][0].to_object();
    const auto saved = run["saved"].to_object();
    MNE_COMPARE(run["events"].to_int(), 8);
    MNE_COMPARE(run["first_sample"].to_int(), 51);
    MNE_COMPARE(saved["first_sample"].to_int(), 25);
    MNE_COMPARE(saved["last_sample"].to_int(), 8024);
    MNE_COMPARE(saved["last_source_sample"].to_int(), 16049);
    MNE_COMPARE(saved["sfreq_hz"].to_double(), 100.0);
    MNE_COMPARE(saved["samples"].to_int(), 8000);
    MNE_COMPARE(saved["sample_type"].to_std_string(), std::string("float64"));
    const auto files = saved["files"].to_array();
    MNE_COMPARE(files.size(), std::size_t{2});
    const auto first = read_raw_fif(output);
    MNE_VERIFY(first);
    Matrix<double> trigger(2, 2);
    MNE_VERIFY(first->read_samples(trigger.view(), 49));
    MNE_COMPARE((trigger[1, 0]), 0.0);
    MNE_COMPARE((trigger[1, 1]), 16777217.0);
    // A linked part by itself must not be reported as a complete recording.
    settings.rawFiles = {files[1].to_std_string()};
    settings.saveFiles.clear();
    settings.splitSize = 0;
    MNE_VERIFY(BatchProcessor::run(settings) != 0);
}

void TestBatchProcessor::testRunInvalidAverageDescription()
{
    std::string rawPath = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
    if (!std::filesystem::exists(mne::path_from_utf8(rawPath)))
        MNE_SKIP("Sample raw data not available");

    ProcessingSettings settings;
    settings.rawFiles.push_back(rawPath);
    settings.aveFiles.push_back((mne::utf8_from_path(m_tempDir.file_path("missing-average-description.txt"))));

    MNE_VERIFY(BatchProcessor::run(settings) != 0);
}

void TestBatchProcessor::testRunInvalidCovarianceDescription()
{
    std::string rawPath = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
    if (!std::filesystem::exists(mne::path_from_utf8(rawPath)))
        MNE_SKIP("Sample raw data not available");

    ProcessingSettings settings;
    settings.rawFiles.push_back(rawPath);
    settings.covFiles.push_back((mne::utf8_from_path(m_tempDir.file_path("missing-covariance-description.txt"))));

    MNE_VERIFY(BatchProcessor::run(settings) != 0);
}

void TestBatchProcessor::testRunDetectsEventsWithoutMask()
{
    // As in MNE-C (mne_raw_scan_triggers), a trigger mask of 0 means "no masking".
    std::string rawPath = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
    if (!std::filesystem::exists(mne::path_from_utf8(rawPath)))
        MNE_SKIP("Sample raw data not available");

    ProcessingSettings settings;
    settings.rawFiles.push_back(rawPath);
    settings.eventsOutFiles.push_back((mne::utf8_from_path(m_tempDir.file_path("detected-eve.fif"))));
    MNE_COMPARE(BatchProcessor::run(settings), 0);

    const mne::Events events = mne::read_events_fif(settings.eventsOutFiles.front()).value();
    MNE_VERIFY2(events.num_events() > 0, "No events detected on STI 014");
}

void TestBatchProcessor::testRunGrandAverageWeightsByNave()
{
    // MNE-C mne_process_raw (mne_browse_raw/grand_average.c) weights every run by its
    // nave, sums the naves, keeps all channels and the category comments.
    std::string rawPath = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
    if (!std::filesystem::exists(mne::path_from_utf8(rawPath)))
        MNE_SKIP("Sample raw data not available");

    const std::string aveDesc = mne::utf8_from_path(m_tempDir.file_path("grand.ave"));
    {
        MNE_VERIFY(mne::write_text_file(mne::path_from_utf8(aveDesc), "average {\n    category {\n        name \"Auditory Left\"\n        event 1\n"
                                                                      "        tmin -0.1\n        tmax 0.3\n    }\n}\n")
                       .has_value());
    }

    ProcessingSettings settings;
    settings.rawFiles = {rawPath, rawPath};
    settings.aveFiles.push_back(aveDesc);
    settings.grandAveFile = (mne::utf8_from_path(m_tempDir.file_path("grand-ave.fif")));
    MNE_COMPARE(BatchProcessor::run(settings), 0);

    const mne::Raw raw = read_raw_fif(rawPath).value();
    const mne::EvokedSet grand = mne::read_evokeds(mne::path_from_utf8(settings.grandAveFile)).value();
    MNE_COMPARE(grand.evoked.size(), 1);
    const mne::Evoked& g = grand.evoked.front();
    MNE_COMPARE(g.comment, std::string("Auditory Left"));
    MNE_COMPARE(g.info.nchan, raw.info.nchan);
    MNE_VERIFY2(g.nave > 2 && g.nave % 2 == 0, std::format("nave {}", g.nave));
}

//=============================================================================================================

void TestBatchProcessor::cleanupTestCase()
{
}

//=============================================================================================================

MNE_TEST_MAIN(TestBatchProcessor, MNE_TEST(testComposeSaveNamesBasic), MNE_TEST(testComposeSaveNamesStripRawSuffix), MNE_TEST(testComposeSaveNamesStripFifSuffix), MNE_TEST(testComposeSaveNamesStripSssSuffix), MNE_TEST(testComposeSaveNamesStripDir), MNE_TEST(testComposeSaveNamesEmptyTag), MNE_TEST(testComposeSaveNamesEmptyRawName), MNE_TEST(testWriteLogBasic), MNE_TEST(testWriteLogEmptyParams), MNE_TEST(testWriteLogOpenFailure), MNE_TEST(testRunNoRawFiles), MNE_TEST(testRunInvalidRawFile), MNE_TEST(testRunWithSampleData), MNE_TEST(testRunSaveFilteredData), MNE_TEST(testRunWideTriggers), MNE_TEST(testRunInvalidAverageDescription), MNE_TEST(testRunInvalidCovarianceDescription), MNE_TEST(testRunDetectsEventsWithoutMask), MNE_TEST(testRunGrandAverageWeightsByNave))
