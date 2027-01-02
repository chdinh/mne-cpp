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
#include <mne/core/covariance.h>
#include <mne/core/evoked_set.h>
#include <mne/io/fiff/fiff_cov_io.h>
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

#include <cmath>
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
    void testRunCombinesRecordings();
    void testRunRefusesMixedRecordings();

    void cleanupTestCase();

private:
    std::string recording(const char* name, int epochs, double mean, double deviation, const mne::StringList& channels = {"EEG 001", "EEG 002"});
    std::string description(const char* name, const std::string& text);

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

// Two EEG channels at 100 Hz, the second twice the first, constant in every second. Epoch k is mean + deviation or
// mean - deviation in turn, in units of 2^-20 V (about 1 uV), with a trigger 0.5 s into it.
std::string TestBatchProcessor::recording(const char* name, int epochs, double mean, double deviation, const mne::StringList& channels)
{
    Info info;
    info.nchan = 3;
    info.sfreq = 100.0f;
    info.lowpass = 50.0f;
    info.highpass = 0.0f;
    for (const std::string& label : {channels[0], channels[1], std::string("STI 014")}) {
        const bool stim = label == "STI 014";
        ChannelInfo channel;
        channel.kind = stim ? FIFFV_STIM_CH : FIFFV_EEG_CH;
        channel.unit = stim ? FIFF_UNIT_NONE : FIFF_UNIT_V;
        channel.unit_mul = FIFF_UNITM_NONE;
        channel.cal = channel.range = 1.0f;
        channel.ch_name = label;
        channel.scanNo = channel.logNo = static_cast<int>(info.chs.size()) + 1;
        info.ch_names.push_back(label);
        info.chs.push_back(channel);
    }
    std::vector<float> samples(static_cast<std::size_t>(epochs) * 100 * 3);
    for (std::size_t i = 0; i < samples.size() / 3; ++i) {
        const double value = (mean + ((i / 100) % 2 == 0 ? deviation : -deviation)) * 0x1p-20;
        samples[3 * i] = static_cast<float>(value);
        samples[3 * i + 1] = static_cast<float>(2 * value);
        samples[3 * i + 2] = i % 100 >= 50 && i % 100 < 55 ? 1.0f : 0.0f;
    }
    const auto path = m_tempDir.file_path(name);
    FIFFRawWriter writer;
    const bool written = writer.begin(path, info, {}) && writer.append(0, RawBlockView(samples.data(), 3, epochs * 100, 1, 3)) && writer.finish();
    return written ? utf8_from_path(path) : std::string();
}

std::string TestBatchProcessor::description(const char* name, const std::string& text)
{
    const auto path = m_tempDir.file_path(name);
    return write_text_file(path, text) ? utf8_from_path(path) : std::string();
}

//=============================================================================================================

void TestBatchProcessor::testRunCombinesRecordings()
{
    // 4 epochs of 8 +- 1 and 6 epochs of 18 +- 3, 11 samples each
    ProcessingSettings settings;
    settings.rawFiles = {recording("first_raw.fif", 4, 8, 1), recording("second_raw.fif", 6, 18, 3)};
    settings.aveFiles = {description("both.ave", "average {\n category {\n name \"Tone\"\n event 1\n tmin 0\n tmax 0.1\n }\n}\n")};
    settings.covFiles = {description("both.cov", "cov {\n def {\n event 1\n tmin 0\n tmax 0.1\n }\n}\n")};
    settings.saveCovTag = "-cov";
    settings.grandAveFile = utf8_from_path(m_tempDir.file_path("both-ave.fif"));
    settings.grandCovFile = utf8_from_path(m_tempDir.file_path("both-cov.fif"));
    JSONObject result;
    MNE_COMPARE(BatchProcessor::run(settings, &result), 0);
    MNE_COMPARE(result["runs"][0]["nave"][0].to_int(), 4);
    MNE_COMPARE(result["runs"][1]["nave"][0].to_int(), 6);

    // (4 * 8 + 6 * 18) / 10 = 14, not the 13 of equal weights
    const auto grand = read_evokeds(path_from_utf8(settings.grandAveFile));
    MNE_VERIFY(grand && grand->evoked.size() == 1);
    const Evoked& average = grand->evoked.front();
    MNE_COMPARE(average.nave, 10);
    MNE_COMPARE(average.comment, std::string("Tone"));
    MNE_COMPARE(static_cast<Eigen::Index>(average.data.extent(1)), 11);
    for (int t = 0; t < 11; ++t) {
        MNE_VERIFY(std::abs((average.data[0, t]) - 14 * 0x1p-20) <= 1e-6 * 14 * 0x1p-20);
        MNE_VERIFY(std::abs((average.data[1, t]) - 28 * 0x1p-20) <= 1e-6 * 28 * 0x1p-20);
    }

    // Removing the mean leaves 11 * (n - 1) of the 11 * n samples: 44 / 33 = 4 / 3 and 594 / 55 = 10.8
    const auto check = [](const std::string& file, double variance, int nfree) {
        const auto cov = read_cov(path_from_utf8(file));
        MNE_VERIFY(cov);
        MNE_COMPARE(cov->names, (mne::StringList{"EEG 001", "EEG 002"}));
        MNE_COMPARE(cov->nfree, nfree);
        const double unit = variance * 0x1p-40;
        MNE_VERIFY(std::abs((cov->data[0, 0]) - unit) <= 1e-9 * unit);
        MNE_VERIFY(std::abs((cov->data[0, 1]) - 2 * unit) <= 1e-9 * unit);
        MNE_VERIFY(std::abs((cov->data[1, 1]) - 4 * unit) <= 1e-9 * unit);
    };
    check(utf8_from_path(m_tempDir.file_path("first-cov.fif")), 4.0 / 3.0, 43);
    check(utf8_from_path(m_tempDir.file_path("second-cov.fif")), 10.8, 65);
    check(settings.grandCovFile, (43 * 4.0 / 3.0 + 65 * 10.8) / 108, 108);
}

//=============================================================================================================

void TestBatchProcessor::testRunRefusesMixedRecordings()
{
    const std::string first = recording("a_raw.fif", 4, 8, 1);
    const std::string swapped = recording("b_raw.fif", 4, 8, 1, {"EEG 002", "EEG 001"});
    const std::string ave = description("mixed.ave", "average {\n category {\n name \"Tone\"\n event 1\n tmin 0\n tmax 0.1\n }\n}\n");
    const std::string cov = description("mixed.cov", "cov {\n def {\n event 1\n tmin 0\n tmax 0.1\n }\n}\n");
    const auto target = m_tempDir.file_path("mixed.fif");

    // The same number of channels in another order must not be averaged into each other
    ProcessingSettings averages;
    averages.rawFiles = {first, swapped};
    averages.aveFiles = {ave};
    averages.grandAveFile = utf8_from_path(target);
    MNE_COMPARE(BatchProcessor::run(averages), 1);
    MNE_VERIFY(!std::filesystem::exists(target));
    ProcessingSettings covariances;
    covariances.rawFiles = {first, swapped};
    covariances.covFiles = {cov};
    covariances.grandCovFile = utf8_from_path(target);
    MNE_COMPARE(BatchProcessor::run(covariances), 1);
    MNE_VERIFY(!std::filesystem::exists(target));

    // Nor may two runs write one file, or a result replace a recording
    covariances.rawFiles = {first, first};
    covariances.grandCovFile.clear();
    covariances.saveCovTag = "-cov";
    MNE_COMPARE(BatchProcessor::run(covariances), 1);
    averages.rawFiles = {first, first};
    averages.grandAveFile = first;
    const auto size = std::filesystem::file_size(path_from_utf8(first));
    MNE_COMPARE(BatchProcessor::run(averages), 1);
    MNE_COMPARE(std::filesystem::file_size(path_from_utf8(first)), size);
    MNE_VERIFY(read_raw_fif(path_from_utf8(first)));

    // A definition without epochs is not left out silently
    ProcessingSettings missing;
    missing.rawFiles = {first};
    missing.covFiles = {description("missing.cov", "cov {\n def {\n event 1\n tmin 0\n tmax 0.1\n }\n def {\n event 2\n tmin 0\n tmax 0.1\n }\n}\n")};
    missing.saveCovTag = "-missing-cov";
    MNE_COMPARE(BatchProcessor::run(missing), 1);
    MNE_VERIFY(!std::filesystem::exists(m_tempDir.file_path("a-missing-cov.fif")));
}

//=============================================================================================================

void TestBatchProcessor::cleanupTestCase()
{
}

//=============================================================================================================

MNE_TEST_MAIN(TestBatchProcessor, MNE_TEST(testComposeSaveNamesBasic), MNE_TEST(testComposeSaveNamesStripRawSuffix), MNE_TEST(testComposeSaveNamesStripFifSuffix), MNE_TEST(testComposeSaveNamesStripSssSuffix), MNE_TEST(testComposeSaveNamesStripDir), MNE_TEST(testComposeSaveNamesEmptyTag), MNE_TEST(testComposeSaveNamesEmptyRawName), MNE_TEST(testWriteLogBasic), MNE_TEST(testWriteLogEmptyParams), MNE_TEST(testWriteLogOpenFailure), MNE_TEST(testRunNoRawFiles), MNE_TEST(testRunInvalidRawFile), MNE_TEST(testRunWithSampleData), MNE_TEST(testRunSaveFilteredData), MNE_TEST(testRunWideTriggers), MNE_TEST(testRunInvalidAverageDescription), MNE_TEST(testRunInvalidCovarianceDescription), MNE_TEST(testRunDetectsEventsWithoutMask), MNE_TEST(testRunGrandAverageWeightsByNave), MNE_TEST(testRunCombinesRecordings), MNE_TEST(testRunRefusesMixedRecordings))
