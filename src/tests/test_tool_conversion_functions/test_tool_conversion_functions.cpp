//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_tool_conversion_functions.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.1.0
 * @date     June, 2026
 * @brief    Data-driven tests for conversion tool static functions
 *           (mne_brain_vision2fiff, mne_convert_dig_data, mne_convert_surface).
 */

//=============================================================================================================
// Include tool sources via #define main trick
//=============================================================================================================

// --- mne_brain_vision2fiff ---
#define main _bv2fiff_main_unused
#include "../../tools/conversion/mne_brain_vision2fiff/main.cpp"
#undef main

// --- mne_convert_dig_data ---
#define main _dig_data_main_unused
#include "../../tools/conversion/mne_convert_dig_data/main.cpp"
#undef main

// --- mne_convert_surface ---
#define main _surface_main_unused
#include "../../tools/conversion/mne_convert_surface/main.cpp"
#undef main

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "../common/test_files.h"
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <vector>
#include <bit>
#include <format>
#include <fstream>
#include <string>
#include <cmath>
#include <filesystem>
#include <cstdint>
#include <sstream>

//=============================================================================================================
/**
 * @brief Data-driven tests for conversion tool functions.
 */
class TestToolConversionFunctions
{
public:
    void initTestCase();

    // --- BrainVision conversion tests ---
    void testConvertBrainVisionInt16Multiplexed();
    void testConvertBrainVisionFloat32Vectorized();
    void testConvertBrainVisionUint16();
    void testBrainVisionHeaderFields();
    void testBrainVisionHeaderDefaults();
    void testBrainVisionMarkers();
    void testConvertBrainVisionRejects();
    void testConvertBrainVisionRealFile();

    // --- Digitizer conversion tests ---
    void testReadWriteHptsRoundTrip();
    void testReadHptsCategories();
    void testReadHptsCoordinateConversion();
    void testWriteHptsFormat();
    void testReadWriteFifDigRoundTrip();
    void testReadHptsEmpty();
    void testReadHptsComments();

    // --- Surface conversion tests ---
    void testDetectFormatFif();
    void testDetectFormatTri();
    void testDetectFormatSmf();
    void testDetectFormatFreeSurfer();
    void testDetectFormatUnknown();
    void testTriFileRoundTrip();
    void testTriFileIndexing();
    void testSmfFileRoundTrip();
    void testFifSurfaceRoundTrip();
    void testFifSurfaceWithRealBem();
    void testConvertTriToSmf();
    void testSurfaceWithLargeMesh();

    void cleanupTestCase();

private:
    std::string m_sResourcePath;
    mne::TemporaryDirectory m_tempDir;
};

//=============================================================================================================

void TestToolConversionFunctions::initTestCase()
{
    std::string binDir = mne::utf8_from_path(mne::executable_dir());
    m_sResourcePath = binDir + "/../resources/data/mne-cpp-test-data/";
    MNE_VERIFY(m_tempDir.is_valid());
}

//=============================================================================================================
// BrainVision conversion tests
//=============================================================================================================

namespace
{

/** Write <base>.vhdr, .vmrk (if any markers are given) and .eeg. @return The header's path. */
template<typename Sample>
std::filesystem::path write_brain_vision(const mne::TemporaryDirectory& dir, const std::string& base, const std::string& common, const std::string& format,
                                         const std::string& channels, const std::string& markers, const std::vector<Sample>& samples)
{
    const auto header = dir.file_path(base + ".vhdr");
    std::ofstream vhdr(header, std::ios::binary);
    vhdr << "Brain Vision Data Exchange Header File Version 1.0\n; Test comment\n\n[Common Infos]\nDataFile=" << base << ".eeg\n";
    if (!markers.empty()) {
        vhdr << "MarkerFile=" << base << ".vmrk\n";
        std::ofstream vmrk(dir.file_path(base + ".vmrk"), std::ios::binary);
        vmrk << "Brain Vision Data Exchange Marker File, Version 1.0\n\n[Common Infos]\nDataFile=" << base << ".eeg\n\n[Marker Infos]\n"
             << markers;
    }
    vhdr << common << "\n[Binary Infos]\nBinaryFormat=" << format << "\n";
    if (!channels.empty()) {
        vhdr << "\n[Channel Infos]\n"
             << channels;
    }
    mne::test::BinaryFileWriter eeg(mne::utf8_from_path(dir.file_path(base + ".eeg")), std::endian::little, mne::test::BinaryFileWriter::Precision::Single);
    for (const Sample value : samples) {
        eeg << value;
    }
    eeg.close();
    return header;
}

/** Run mne_brain_vision2fiff in this process. @return Its exit code. */
int convert_brain_vision(const std::filesystem::path& header, const std::filesystem::path& output)
{
    std::vector<std::string> arguments{"mne_brain_vision2fiff", "--vhdr", mne::utf8_from_path(header), "--out", mne::utf8_from_path(output)};
    std::vector<char*> argv;
    for (std::string& argument : arguments) {
        argv.push_back(argument.data());
    }
    argv.push_back(nullptr);
    return _bv2fiff_main_unused(static_cast<int>(arguments.size()), argv.data());
}

/** @return The samples of a raw FIFF file in SI units, empty if it cannot be read. */
Eigen::MatrixXd read_si(const mne::Raw& raw)
{
    mne::Matrix<double> data;
    std::vector<double> times;
    return raw.read_raw_segment(data, times, raw.first_samp, raw.last_samp) ? Eigen::MatrixXd(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1)))) : Eigen::MatrixXd();
}

} // namespace

//=============================================================================================================

void TestToolConversionFunctions::testConvertBrainVisionInt16Multiplexed()
{
    // Counts times resolution times unit: 0.5 uV, 1 mV and 2 uV per count, channels interleaved
    const std::vector<std::int16_t> counts{100, 200, -300, 300, 400, 500, 500, -600, 700, 700, 800, 32767};
    const auto header = write_brain_vision(m_tempDir, "int16", "DataFormat=BINARY\nDataOrientation=MULTIPLEXED\nNumberOfChannels=3\nSamplingInterval=2000\n", "INT_16",
                                           "Ch1=Fp1,,0.5,\xC2\xB5V\nCh2=Cz,,1.0,mV\nCh3=EMG,,2.0,\xC2\xB5V\n",
                                           "Mk1=New Segment,,1,1,0,20260102030405000000\nMk2=Stimulus,S  1,2,1,0\nMk3=Stimulus,S  2,3,2,3\n", counts);
    const auto output = m_tempDir.file_path("int16_raw.fif");
    MNE_COMPARE(convert_brain_vision(header, output), 0);

    const auto raw = mne::read_raw_fif(output);
    MNE_VERIFY(raw.has_value());
    MNE_COMPARE(raw->info.ch_names, (mne::StringList{"Fp1", "Cz", "EMG"}));
    MNE_COMPARE(raw->info.sfreq, 500.0f);
    MNE_COMPARE(raw->info.chs[0].kind, FIFFV_EEG_CH);
    MNE_COMPARE(raw->info.chs[2].kind, FIFFV_EMG_CH);
    const Eigen::MatrixXd data = read_si(*raw);
    MNE_VERIFY(data.rows() == 3 && data.cols() == 4);
    const std::vector<double> volts{0.5e-6, 1e-3, 2e-6};
    for (Eigen::Index t = 0; t < 4; ++t) {
        for (Eigen::Index c = 0; c < 3; ++c) {
            const double expected = counts[static_cast<std::size_t>(3 * t + c)] * volts[static_cast<std::size_t>(c)];
            MNE_VERIFY2(std::abs(data(c, t) - expected) <= 2e-7 * std::abs(expected), std::format("channel {} sample {}: {} V, not {} V", c, t, data(c, t), expected));
        }
    }
    // 1-based marker positions become seconds from the first sample; the initial New Segment is the measurement date
    MNE_COMPARE(std::ssize(raw->annotations), 2);
    MNE_COMPARE(raw->annotations[0].description, std::string("Stimulus/S  1"));
    MNE_VERIFY(std::abs(raw->annotations[0].onset - raw->first_samp / 500.0 - 0.002) < 1e-6);
    MNE_VERIFY(std::abs(raw->annotations[1].onset - raw->first_samp / 500.0 - 0.004) < 1e-6);
    MNE_VERIFY(std::abs(raw->annotations[1].duration - 0.004) < 1e-6);
    MNE_COMPARE(raw->info.meas_date[0], 1767323045); // 2026-01-02 03:04:05 UTC
}

void TestToolConversionFunctions::testConvertBrainVisionFloat32Vectorized()
{
    // All samples of one channel, then all of the next
    const auto header = write_brain_vision(m_tempDir, "float32", "DataOrientation=VECTORIZED\nNumberOfChannels=2\nSamplingInterval=500\n", "IEEE_FLOAT_32",
                                           "Ch1=A,,2.0,V\nCh2=B,,1.0,V\n", {}, std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    const auto output = m_tempDir.file_path("float32_raw.fif");
    MNE_COMPARE(convert_brain_vision(header, output), 0);
    const auto raw = mne::read_raw_fif(output);
    MNE_VERIFY(raw.has_value());
    MNE_COMPARE(raw->info.sfreq, 2000.0f);
    Eigen::MatrixXd expected(2, 3);
    expected << 2, 4, 6, 4, 5, 6;
    MNE_COMPARE(read_si(*raw), expected);
}

void TestToolConversionFunctions::testConvertBrainVisionUint16()
{
    // Counts above 32767 stay positive
    const auto header = write_brain_vision(m_tempDir, "uint16", "NumberOfChannels=1\nSamplingInterval=1000\n", "UINT_16", "Ch1=A,,0.1,V\n", {},
                                           std::vector<std::uint16_t>{1000, 2000, 65535});
    const auto output = m_tempDir.file_path("uint16_raw.fif");
    MNE_COMPARE(convert_brain_vision(header, output), 0);
    const auto raw = mne::read_raw_fif(output);
    MNE_VERIFY(raw.has_value());
    const Eigen::MatrixXd data = read_si(*raw);
    MNE_VERIFY(data.rows() == 1 && data.cols() == 3);
    MNE_VERIFY(std::abs(data(0, 0) - 100.0) < 1e-4);
    MNE_VERIFY(std::abs(data(0, 1) - 200.0) < 1e-4);
    MNE_VERIFY(std::abs(data(0, 2) - 6553.5) < 1e-2);
}

void TestToolConversionFunctions::testBrainVisionHeaderFields()
{
    const auto header = write_brain_vision(m_tempDir, "fields", "DataFormat=BINARY\nDataOrientation=VECTORIZED\nNumberOfChannels=4\nSamplingInterval=500\n", "IEEE_FLOAT_32",
                                           "Ch1=EEG1,Ref,0.5,\xC2\xB5V\nCh2=EEG2,Ref,1.0,mV\nCh3=EOG,,2.0,\xC2\xB5V\nCh4=STI,,1.0,V\n", {}, std::vector<float>(8, 0.0f));
    mne::BrainVisionReader reader;
    MNE_VERIFY(reader.open(header));
    MNE_COMPARE(reader.sfreq(), 2000.0f);
    MNE_COMPARE(reader.sample_count(), 2L);
    const auto& channels = reader.channel_infos();
    MNE_COMPARE(std::ssize(channels), 4);
    MNE_COMPARE(channels[0].name, std::string("EEG1"));
    MNE_COMPARE(channels[0].reference, std::string("Ref"));
    MNE_COMPARE(channels[0].resolution, 0.5f);
    MNE_COMPARE(channels[0].unit, std::string("\xC2\xB5V"));
    MNE_COMPARE(channels[1].unit, std::string("mV"));
    MNE_COMPARE(channels[2].resolution, 2.0f);
    MNE_COMPARE(channels[3].unit, std::string("V"));
}

void TestToolConversionFunctions::testBrainVisionHeaderDefaults()
{
    // Without an orientation the samples are interleaved; channels without an entry are Ch<N> in microvolts
    const auto header = write_brain_vision(m_tempDir, "defaults", "NumberOfChannels=3\nSamplingInterval=1000\n", "INT_16", "Ch1=EEG1,,1.0,\xC2\xB5V\n", {},
                                           std::vector<std::int16_t>{1, 2, 3, 4, 5, 6});
    mne::BrainVisionReader reader;
    MNE_VERIFY(reader.open(header));
    MNE_COMPARE(std::ssize(reader.channel_infos()), 3);
    MNE_COMPARE(reader.channel_infos()[0].name, std::string("EEG1"));
    MNE_COMPARE(reader.channel_infos()[2].name, std::string("Ch3"));
    MNE_COMPARE(reader.channel_infos()[2].resolution, 1.0);
    const mne::Matrix<double> expected{{1, 4}, {2, 5}, {3, 6}};
    MNE_VERIFY(is_approx(reader.read_raw_segment(0, 2), expected * 1e-6, 1e-15));
}

void TestToolConversionFunctions::testBrainVisionMarkers()
{
    const auto header = write_brain_vision(m_tempDir, "markers", "NumberOfChannels=3\nSamplingInterval=1000\n", "INT_16", {},
                                           "Mk1=Stimulus,S  1,100,1,0\nMk2=Response,R  1,250,1,0\nMk3=Stimulus,S  2,499,2,3\n", std::vector<std::int16_t>(1500, 0));
    mne::BrainVisionReader reader;
    MNE_VERIFY(reader.open(header));
    const auto& markers = reader.markers();
    MNE_COMPARE(std::ssize(markers), 3);
    MNE_COMPARE(markers[0].type, std::string("Stimulus"));
    MNE_COMPARE(markers[0].description, std::string("S  1"));
    MNE_COMPARE(markers[0].position, 99L); // 1-based in the file
    MNE_COMPARE(markers[0].duration, 1L);
    MNE_COMPARE(markers[0].channel, 0);
    MNE_COMPARE(markers[1].type, std::string("Response"));
    MNE_COMPARE(markers[2].position, 498L);
    MNE_COMPARE(markers[2].channel, 3);
}

void TestToolConversionFunctions::testConvertBrainVisionRejects()
{
    const auto output = m_tempDir.file_path("rejected_raw.fif");
    MNE_VERIFY(convert_brain_vision(m_tempDir.file_path("nonexistent.vhdr"), output) != 0);
    // A header that names a marker file which is missing, and a data file that ends inside a frame
    const std::string common = "NumberOfChannels=2\nSamplingInterval=1000\n";
    const auto noMarkers = write_brain_vision(m_tempDir, "nomarkers", common + "MarkerFile=absent.vmrk\n", "INT_16", {}, {}, std::vector<std::int16_t>{1, 2});
    MNE_VERIFY(convert_brain_vision(noMarkers, output) != 0);
    const auto partial = write_brain_vision(m_tempDir, "partial", common, "INT_16", {}, {}, std::vector<std::int16_t>{1, 2, 3});
    MNE_VERIFY(convert_brain_vision(partial, output) != 0);
    const auto noRate = write_brain_vision(m_tempDir, "norate", "NumberOfChannels=2\n", "INT_16", {}, {}, std::vector<std::int16_t>{1, 2});
    MNE_VERIFY(convert_brain_vision(noRate, output) != 0);
    MNE_VERIFY(!std::filesystem::exists(output));
}

void TestToolConversionFunctions::testConvertBrainVisionRealFile()
{
    const auto header = mne::path_from_utf8(m_sResourcePath + "BIDS/sub-01/ses-01/ieeg/sub-01_ses-01_task-rest_ieeg.vhdr");
    if (!std::filesystem::exists(header)) {
        MNE_SKIP("BIDS BrainVision test data not available");
    }
    mne::BrainVisionReader reader;
    MNE_VERIFY(reader.open(header));
    MNE_COMPARE(reader.channel_count(), 32);
    MNE_VERIFY(!reader.markers().empty());

    const auto output = m_tempDir.file_path("ieeg_raw.fif");
    MNE_COMPARE(convert_brain_vision(header, output), 0);
    const auto raw = mne::read_raw_fif(output);
    MNE_VERIFY(raw.has_value());
    const Eigen::MatrixXd data = read_si(*raw);
    const mne::Matrix<double> expectedRead = reader.read_raw_segment(0, reader.sample_count());
    const Eigen::Map<const Eigen::MatrixXd> expected(expectedRead.data_handle(), static_cast<Eigen::Index>(expectedRead.extent(0)), static_cast<Eigen::Index>(expectedRead.extent(1)));
    MNE_VERIFY(data.rows() == 32 && data.cols() == expected.cols());
    MNE_VERIFY((data - expected).cwiseAbs().maxCoeff() <= 1e-7 * expected.cwiseAbs().maxCoeff());
}

//=============================================================================================================
// Digitizer conversion tests
//=============================================================================================================

void TestToolConversionFunctions::testReadWriteHptsRoundTrip()
{
    // Create hpts file
    std::string inputPath = mne::utf8_from_path(m_tempDir.file_path("test.hpts"));
    {
        std::ofstream out(mne::path_from_utf8(inputPath));
        MNE_VERIFY(out.is_open());
        out << "cardinal 1 0.0 80.0 0.0\n"  // Nasion (mm)
            << "cardinal 2 -70.0 0.0 0.0\n" // LPA
            << "cardinal 3 70.0 0.0 0.0\n"  // RPA
            << "hpi 1 0.0 60.0 50.0\n"
            << "eeg 1 -30.0 50.0 80.0\n"
            << "extra 1 10.0 10.0 90.0\n";
        out.close();
    }

    mne::DigPointSet points = readHpts(inputPath);
    MNE_COMPARE(std::ssize(points), 6);

    // Write back
    std::string outputPath = mne::utf8_from_path(m_tempDir.file_path("test_out.hpts"));
    MNE_VERIFY(writeHpts(outputPath, points));

    // Read again and verify
    mne::DigPointSet points2 = readHpts(outputPath);
    MNE_COMPARE(std::ssize(points2), 6);

    for (int i = 0; i < std::ssize(points); i++) {
        MNE_COMPARE(points2[i].kind, points[i].kind);
        MNE_COMPARE(points2[i].ident, points[i].ident);
        for (int j = 0; j < 3; j++) {
            MNE_VERIFY(std::abs(points2[i].r[j] - points[i].r[j]) < 1e-3f);
        }
    }
}

void TestToolConversionFunctions::testReadHptsCategories()
{
    std::string path = mne::utf8_from_path(m_tempDir.file_path("categories.hpts"));
    {
        std::ofstream out(mne::path_from_utf8(path));
        MNE_VERIFY(out.is_open());
        out << "cardinal 1 10.0 20.0 30.0\n"
            << "fiducial 2 40.0 50.0 60.0\n"
            << "hpi 1 70.0 80.0 90.0\n"
            << "eeg 1 100.0 110.0 120.0\n"
            << "extra 1 130.0 140.0 150.0\n"
            << "other 1 0.0 0.0 0.0\n";
        out.close();
    }

    mne::DigPointSet points = readHpts(path);
    MNE_COMPARE(std::ssize(points), 6);
    MNE_COMPARE(points[0].kind, FIFFV_POINT_CARDINAL);
    MNE_COMPARE(points[1].kind, FIFFV_POINT_CARDINAL); // fiducial = cardinal
    MNE_COMPARE(points[2].kind, FIFFV_POINT_HPI);
    MNE_COMPARE(points[3].kind, FIFFV_POINT_EEG);
    MNE_COMPARE(points[4].kind, FIFFV_POINT_EXTRA);
    MNE_COMPARE(points[5].kind, FIFFV_POINT_EXTRA); // unknown → extra
}

void TestToolConversionFunctions::testReadHptsCoordinateConversion()
{
    // hpts coordinates are in mm, internal storage is in meters
    std::string path = mne::utf8_from_path(m_tempDir.file_path("coords.hpts"));
    {
        std::ofstream out(mne::path_from_utf8(path));
        MNE_VERIFY(out.is_open());
        out << "cardinal 1 100.0 200.0 300.0\n";
        out.close();
    }

    mne::DigPointSet points = readHpts(path);
    MNE_COMPARE(std::ssize(points), 1);
    MNE_VERIFY(std::abs(points[0].r[0] - 0.100f) < 1e-5f); // 100 mm → 0.1 m
    MNE_VERIFY(std::abs(points[0].r[1] - 0.200f) < 1e-5f);
    MNE_VERIFY(std::abs(points[0].r[2] - 0.300f) < 1e-5f);
}

void TestToolConversionFunctions::testWriteHptsFormat()
{
    mne::DigPointSet points;
    mne::DigPoint p;
    p.kind = FIFFV_POINT_CARDINAL;
    p.ident = 1;
    p.r[0] = 0.1f;
    p.r[1] = 0.2f;
    p.r[2] = 0.3f;
    points.push_back(p);

    std::string outPath = mne::utf8_from_path(m_tempDir.file_path("format_test.hpts"));
    MNE_VERIFY(writeHpts(outPath, points));

    // Verify output format
    std::ifstream file(mne::path_from_utf8(outPath));
    MNE_VERIFY(file.is_open());
    std::string first;
    std::getline(file, first);
    std::string line = std::string(mne::trimmed(first));
    file.close();
    // Should be: "cardinal 1 100.0 200.0 300.0" (back to mm)
    MNE_VERIFY(line.starts_with("cardinal"));
    MNE_VERIFY(line.contains("100.0"));
}

void TestToolConversionFunctions::testReadWriteFifDigRoundTrip()
{
    // Create digitization points
    mne::DigPointSet original;
    for (int i = 0; i < 5; i++) {
        mne::DigPoint p;
        p.coord_frame = FIFFV_COORD_HEAD;
        p.kind = (i < 3) ? FIFFV_POINT_CARDINAL : FIFFV_POINT_EEG;
        p.ident = i + 1;
        p.r[0] = 0.01f * (i + 1);
        p.r[1] = 0.02f * (i + 1);
        p.r[2] = 0.03f * (i + 1);
        original.push_back(p);
    }

    // Write FIFF
    std::string fifPath = mne::utf8_from_path(m_tempDir.file_path("dig.fif"));
    MNE_VERIFY(mne::write_dig(mne::path_from_utf8(fifPath), original).has_value());

    // Read back
    const auto result = mne::read_dig_fif(mne::path_from_utf8(fifPath));
    MNE_VERIFY(result.has_value());
    const auto& loaded = *result;
    MNE_COMPARE(std::ssize(loaded), std::ssize(original));
    for (int i = 0; i < std::ssize(original); i++) {
        MNE_COMPARE(loaded[i].coord_frame, FIFFV_COORD_HEAD);
        MNE_COMPARE(loaded[i].kind, original[i].kind);
        MNE_COMPARE(loaded[i].ident, original[i].ident);
        for (int j = 0; j < 3; j++) {
            MNE_VERIFY(std::abs(loaded[i].r[j] - original[i].r[j]) < 1e-6f);
        }
    }
}

void TestToolConversionFunctions::testReadHptsEmpty()
{
    std::string path = mne::utf8_from_path(m_tempDir.file_path("empty.hpts"));
    {
        std::ofstream out(mne::path_from_utf8(path));
        MNE_VERIFY(out.is_open());
        out << "# This file contains only comments\n"
            << "# No actual data\n";
        out.close();
    }

    mne::DigPointSet points = readHpts(path);
    MNE_COMPARE(std::ssize(points), 0);
}

void TestToolConversionFunctions::testReadHptsComments()
{
    std::string path = mne::utf8_from_path(m_tempDir.file_path("comments.hpts"));
    {
        std::ofstream out(mne::path_from_utf8(path));
        MNE_VERIFY(out.is_open());
        out << "# Header comment\n"
            << "cardinal 1 10.0 20.0 30.0\n"
            << "# Middle comment\n"
            << "eeg 1 40.0 50.0 60.0\n"
            << "\n" // Empty line
            << "extra 1 70.0 80.0 90.0\n";
        out.close();
    }

    mne::DigPointSet points = readHpts(path);
    MNE_COMPARE(std::ssize(points), 3);
}

//=============================================================================================================
// Surface conversion tests
//=============================================================================================================

void TestToolConversionFunctions::testDetectFormatFif()
{
    MNE_COMPARE(detectFormat("test.fif"), FORMAT_FIF);
    MNE_COMPARE(detectFormat("/path/to/surface.fif"), FORMAT_FIF);
}

void TestToolConversionFunctions::testDetectFormatTri()
{
    MNE_COMPARE(detectFormat("test.tri"), FORMAT_TRI);
}

void TestToolConversionFunctions::testDetectFormatSmf()
{
    MNE_COMPARE(detectFormat("model.smf"), FORMAT_SMF);
}

void TestToolConversionFunctions::testDetectFormatFreeSurfer()
{
    MNE_COMPARE(detectFormat("lh.white"), FORMAT_FREESURFER);
    MNE_COMPARE(detectFormat("rh.pial"), FORMAT_FREESURFER);
    MNE_COMPARE(detectFormat("/path/to/lh.inflated"), FORMAT_FREESURFER);
}

void TestToolConversionFunctions::testDetectFormatUnknown()
{
    MNE_COMPARE(detectFormat("unknown.xyz"), FORMAT_UNKNOWN);
    MNE_COMPARE(detectFormat("noextension"), FORMAT_UNKNOWN);
}

void TestToolConversionFunctions::testTriFileRoundTrip()
{
    // Create a simple tetrahedron
    MatrixX3f rr(4, 3);
    rr << 0, 0, 0,
        1, 0, 0,
        0, 1, 0,
        0, 0, 1;

    MatrixX3i tris(4, 3);
    tris << 0, 1, 2,
        0, 1, 3,
        0, 2, 3,
        1, 2, 3;

    std::string triPath = mne::utf8_from_path(m_tempDir.file_path("test.tri"));
    MNE_VERIFY(writeTriFile(triPath, rr, tris));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(triPath)));

    MatrixX3f rr2;
    MatrixX3i tris2;
    MNE_VERIFY(readTriFile(triPath, rr2, tris2));

    MNE_COMPARE(rr2.rows(), rr.rows());
    MNE_COMPARE(tris2.rows(), tris.rows());

    // Verify vertices
    for (int i = 0; i < rr.rows(); i++) {
        for (int j = 0; j < 3; j++) {
            MNE_VERIFY(std::abs(rr2(i, j) - rr(i, j)) < 1e-4f);
        }
    }

    // Verify triangles
    for (int i = 0; i < tris.rows(); i++) {
        for (int j = 0; j < 3; j++) {
            MNE_COMPARE(tris2(i, j), tris(i, j));
        }
    }
}

void TestToolConversionFunctions::testTriFileIndexing()
{
    // Verify tri files use 1-based indexing externally, 0-based internally
    std::string triPath = mne::utf8_from_path(m_tempDir.file_path("index_test.tri"));
    {
        std::ofstream out(mne::path_from_utf8(triPath));
        MNE_VERIFY(out.is_open());
        out << "3\n"
            << "1 0.0 0.0 0.0\n"
            << "2 1.0 0.0 0.0\n"
            << "3 0.0 1.0 0.0\n"
            << "1\n"
            << "1 1 2 3\n"; // 1-based: vertices 1,2,3
        out.close();
    }

    MatrixX3f rr;
    MatrixX3i tris;
    MNE_VERIFY(readTriFile(triPath, rr, tris));
    MNE_COMPARE(rr.rows(), (Eigen::Index)3);
    MNE_COMPARE(tris.rows(), (Eigen::Index)1);
    // Internal: 0-based
    MNE_COMPARE(tris(0, 0), 0);
    MNE_COMPARE(tris(0, 1), 1);
    MNE_COMPARE(tris(0, 2), 2);
}

void TestToolConversionFunctions::testSmfFileRoundTrip()
{
    MatrixX3f rr(3, 3);
    rr << 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f;

    MatrixX3i tris(1, 3);
    tris << 0, 1, 2;

    std::string smfPath = mne::utf8_from_path(m_tempDir.file_path("test.smf"));
    MNE_VERIFY(writeSmfFile(smfPath, rr, tris));

    MatrixX3f rr2;
    MatrixX3i tris2;
    MNE_VERIFY(readSmfFile(smfPath, rr2, tris2));

    MNE_COMPARE(rr2.rows(), rr.rows());
    MNE_COMPARE(tris2.rows(), tris.rows());
    for (int i = 0; i < rr.rows(); i++) {
        for (int j = 0; j < 3; j++) {
            MNE_VERIFY(std::abs(rr2(i, j) - rr(i, j)) < 1e-4f);
        }
    }
}

void TestToolConversionFunctions::testFifSurfaceRoundTrip()
{
    // Create a tetrahedron - a closed surface required by BEMSurfaceSet reader
    MatrixX3f rr(4, 3);
    rr << 0.01f, 0.01f, 0.01f,
        0.05f, 0.01f, 0.01f,
        0.03f, 0.05f, 0.01f,
        0.03f, 0.03f, 0.05f;

    MatrixX3i tris(4, 3);
    tris << 0, 1, 2,
        0, 1, 3,
        0, 2, 3,
        1, 2, 3;

    std::string fifPath = mne::utf8_from_path(m_tempDir.file_path("surf.fif"));
    MNE_VERIFY(writeFifSurface(fifPath, rr, tris, FIFFV_BEM_SURF_ID_BRAIN));

    MatrixX3f rr2;
    MatrixX3i tris2;
    MNE_VERIFY(readFifSurface(fifPath, rr2, tris2));

    MNE_COMPARE(rr2.rows(), rr.rows());
    MNE_COMPARE(tris2.rows(), tris.rows());
}

void TestToolConversionFunctions::testFifSurfaceWithRealBem()
{
    std::string bemPath = m_sResourcePath + "subjects/sample/bem/sample-5120-bem.fif";
    if (!std::filesystem::exists(mne::path_from_utf8(bemPath)))
        MNE_SKIP("BEM test data not available");

    MatrixX3f rr;
    MatrixX3i tris;
    MNE_VERIFY(readFifSurface(bemPath, rr, tris));
    MNE_VERIFY(rr.rows() > 0);
    MNE_VERIFY(tris.rows() > 0);
    // BEM surface with 2562 nodes (sample BEM file)
    MNE_COMPARE(rr.rows(), (Eigen::Index)2562);
}

void TestToolConversionFunctions::testConvertTriToSmf()
{
    // Write as tri, read, write as smf, read, verify
    MatrixX3f rr(4, 3);
    rr << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
    MatrixX3i tris(4, 3);
    tris << 0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3;

    std::string triPath = mne::utf8_from_path(m_tempDir.file_path("convert.tri"));
    MNE_VERIFY(writeTriFile(triPath, rr, tris));

    MatrixX3f rr_tri;
    MatrixX3i tris_tri;
    MNE_VERIFY(readTriFile(triPath, rr_tri, tris_tri));

    std::string smfPath = mne::utf8_from_path(m_tempDir.file_path("convert.smf"));
    MNE_VERIFY(writeSmfFile(smfPath, rr_tri, tris_tri));

    MatrixX3f rr_smf;
    MatrixX3i tris_smf;
    MNE_VERIFY(readSmfFile(smfPath, rr_smf, tris_smf));

    MNE_COMPARE(rr_smf.rows(), rr.rows());
    MNE_COMPARE(tris_smf.rows(), tris.rows());
}

void TestToolConversionFunctions::testSurfaceWithLargeMesh()
{
    // Create an icosahedron-like mesh (12 vertices, 20 faces)
    const float phi = (1.0f + std::sqrt(5.0f)) / 2.0f;
    MatrixX3f rr(12, 3);
    rr.row(0) = Vector3f(-1, phi, 0).normalized() * 0.1f;
    rr.row(1) = Vector3f(1, phi, 0).normalized() * 0.1f;
    rr.row(2) = Vector3f(-1, -phi, 0).normalized() * 0.1f;
    rr.row(3) = Vector3f(1, -phi, 0).normalized() * 0.1f;
    rr.row(4) = Vector3f(0, -1, phi).normalized() * 0.1f;
    rr.row(5) = Vector3f(0, 1, phi).normalized() * 0.1f;
    rr.row(6) = Vector3f(0, -1, -phi).normalized() * 0.1f;
    rr.row(7) = Vector3f(0, 1, -phi).normalized() * 0.1f;
    rr.row(8) = Vector3f(phi, 0, -1).normalized() * 0.1f;
    rr.row(9) = Vector3f(phi, 0, 1).normalized() * 0.1f;
    rr.row(10) = Vector3f(-phi, 0, -1).normalized() * 0.1f;
    rr.row(11) = Vector3f(-phi, 0, 1).normalized() * 0.1f;

    MatrixX3i tris(20, 3);
    tris << 0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11,
        1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
        3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9,
        4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1;

    // Round-trip through all formats
    // TRI
    std::string triPath = mne::utf8_from_path(m_tempDir.file_path("ico.tri"));
    MNE_VERIFY(writeTriFile(triPath, rr, tris));
    MatrixX3f rrT;
    MatrixX3i trisT;
    MNE_VERIFY(readTriFile(triPath, rrT, trisT));
    MNE_COMPARE(rrT.rows(), (Eigen::Index)12);
    MNE_COMPARE(trisT.rows(), (Eigen::Index)20);

    // SMF
    std::string smfPath = mne::utf8_from_path(m_tempDir.file_path("ico.smf"));
    MNE_VERIFY(writeSmfFile(smfPath, rr, tris));
    MatrixX3f rrS;
    MatrixX3i trisS;
    MNE_VERIFY(readSmfFile(smfPath, rrS, trisS));
    MNE_COMPARE(rrS.rows(), (Eigen::Index)12);

    // FIF
    std::string fifPath = mne::utf8_from_path(m_tempDir.file_path("ico.fif"));
    MNE_VERIFY(writeFifSurface(fifPath, rr, tris, FIFFV_BEM_SURF_ID_HEAD));
    MatrixX3f rrF;
    MatrixX3i trisF;
    MNE_VERIFY(readFifSurface(fifPath, rrF, trisF));
    MNE_COMPARE(rrF.rows(), (Eigen::Index)12);
}

//=============================================================================================================

void TestToolConversionFunctions::cleanupTestCase()
{
}

//=============================================================================================================

MNE_TEST_MAIN(TestToolConversionFunctions, MNE_TEST(testConvertBrainVisionInt16Multiplexed), MNE_TEST(testConvertBrainVisionFloat32Vectorized), MNE_TEST(testConvertBrainVisionUint16), MNE_TEST(testBrainVisionHeaderFields), MNE_TEST(testBrainVisionHeaderDefaults), MNE_TEST(testBrainVisionMarkers), MNE_TEST(testConvertBrainVisionRejects), MNE_TEST(testConvertBrainVisionRealFile), MNE_TEST(testReadWriteHptsRoundTrip), MNE_TEST(testReadHptsCategories), MNE_TEST(testReadHptsCoordinateConversion), MNE_TEST(testWriteHptsFormat), MNE_TEST(testReadWriteFifDigRoundTrip), MNE_TEST(testReadHptsEmpty), MNE_TEST(testReadHptsComments), MNE_TEST(testDetectFormatFif), MNE_TEST(testDetectFormatTri), MNE_TEST(testDetectFormatSmf), MNE_TEST(testDetectFormatFreeSurfer), MNE_TEST(testDetectFormatUnknown), MNE_TEST(testTriFileRoundTrip), MNE_TEST(testTriFileIndexing), MNE_TEST(testSmfFileRoundTrip), MNE_TEST(testFifSurfaceRoundTrip), MNE_TEST(testFifSurfaceWithRealBem), MNE_TEST(testConvertTriToSmf), MNE_TEST(testSurfaceWithLargeMesh))
