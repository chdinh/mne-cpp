//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_io_raw_writer.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    RawWriter, write_raw() and the writers of mne_io, read back by MNE-CPP's readers.
 *
 * A recording made in memory (EEG, EOG, a stim channel, annotations, a measurement date, first_samp 500) is
 * written in every format and read back; the data must equal the recording within the resolution the writer
 * states. What MNE-Python reads from the same files is checked by test_io_raw_writer_python.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "raw_writer_fixture.h"
#include <mne/base/byte_stream.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/core/raw.h>
#include <mne/io/brainvision/brainvision_reader.h>
#include <mne/io/brainvision/brainvision_writer.h>
#include <mne/io/edf/edf_reader.h>
#include <mne/io/edf/edf_writer.h>
#include <mne/io/fiff/fiff_file.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/io/fiff/fiff_raw_writer.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/io/raw_reader.h>
#include <mne/io/snirf/snirf_reader.h>
#include <mne/io/snirf/snirf_writer.h>
#include <mne/io/xdf/xdf_reader.h>
#include <mne/io/xdf/xdf_writer.h>
#include <mne/io/raw_writer.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <limits>
#include <memory>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <span>
#include <string>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * Tests the raw-data writers.
 */
class TestIoRawWriter
{
public:
    void initTestCase();
    void viewsBlocks();
    void choosesWriters();
    void writesFiff();
    void appendsStoredValues();
    void writesBrainVision_data();
    void writesBrainVision();
    void writesEdf_data();
    void writesEdf();
    void writesEdfWhileRecording();
    void writesXdf_data();
    void writesXdf();
    void writesXdfStreams();
    void writesSnirf();
    void readsTimeWindows();
    void writesTheLastSample();

private:
    TemporaryDirectory m_dir{"test_io_raw_writer"};
};

//=============================================================================================================

void TestIoRawWriter::initTestCase()
{
    MNE_VERIFY(m_dir.is_valid());
}

//=============================================================================================================

void TestIoRawWriter::viewsBlocks()
{
    MatrixXd columnMajor(3, 5);
    Eigen::Matrix<float, Dynamic, Dynamic, RowMajor> rowMajor(3, 5);
    for (Index c = 0; c < 3; ++c) {
        for (Index s = 0; s < 5; ++s) {
            columnMajor(c, s) = static_cast<double>(10 * c + s);
            rowMajor(c, s) = static_cast<float>(10 * c + s);
        }
    }
    const RawBlockView a = RawBlockView::of(columnMajor, RawBlockUnits::Physical);
    MNE_COMPARE(a.type(), RawSampleType::Float64);
    MNE_COMPARE(a.units(), RawBlockUnits::Physical);
    MNE_COMPARE(a.channel_stride(), Index(1));
    MNE_COMPARE(a.sample_stride(), Index(3));
    MNE_VERIFY(std::isnan(a.time()));
    const RawBlockView b = RawBlockView::of(rowMajor);
    MNE_COMPARE(b.type(), RawSampleType::Float32);
    MNE_COMPARE(b.channel_stride(), Index(5));
    MNE_COMPARE(b.sample_stride(), Index(1));
    // Both describe the same matrix; columns() moves along the samples.
    MNE_VERIFY(a.map<double>().cast<float>() == b.map<float>());
    const RawBlockView tail = b.columns(2, 3).with_time(1.5);
    MNE_COMPARE(tail.samples(), Index(3));
    MNE_COMPARE(tail.time(), 1.5);
    MNE_COMPARE(tail.map<float>()(1, 0), 12.0f);
    MNE_COMPARE(tail.visit([](const auto& m) { return static_cast<double>(m(2, 2)); }), 24.0);
    const std::int16_t multiplexed[6] = {1, 2, 3, 4, 5, 6}; // 2 channels x 3 samples, frame after frame
    const RawBlockView frames(multiplexed, 2, 3, 1, 2);
    MNE_COMPARE(frames.type(), RawSampleType::Int16);
    MNE_COMPARE(frames.map<std::int16_t>()(1, 2), std::int16_t(6));
}

//=============================================================================================================

void TestIoRawWriter::choosesWriters()
{
    const std::pair<const char*, const char*> formats[] = {{"a.fif", "FIFF"}, {"A.FIF", "FIFF"}, {"a.vhdr", "BrainVision"}, {"a.edf", "EDF"}, {"a.BDF", "BDF"}, {"a.xdf", "XDF"}, {"a.snirf", "SNIRF"}};
    for (const auto& [name, format] : formats) {
        auto writer = make_raw_writer(name);
        MNE_VERIFY2(writer.has_value(), name);
        MNE_COMPARE(std::string((*writer)->format_name()), std::string(format));
        MNE_VERIFY((*writer)->supports_extension(mne::utf8_from_path(std::filesystem::path(name).extension())));
    }
    const auto unknown = make_raw_writer("a.xyz");
    MNE_VERIFY(!unknown && unknown.error().code == ErrorCode::Unsupported);
    // One stream per FIFF file; XDF holds several.
    MNE_VERIFY(XDFWriter().capabilities().multiRate && XDFWriter().capabilities().timeStamps);
    FIFFRawWriter fiff;
    MNE_VERIFY(!fiff.add_stream(test::make_recording().info));
    MNE_VERIFY(fiff.capabilities().lossless && fiff.capabilities().crashSafe && !fiff.capabilities().multiRate);
}

//=============================================================================================================

void TestIoRawWriter::writesFiff()
{
    const Raw source = test::make_recording();
    const std::filesystem::path path = m_dir.file_path("written_raw.fif");
    MNE_VERIFY(write_raw(path, source).has_value());
    const Raw back = read_raw_fif(path).value();
    MNE_COMPARE(back.first_samp, source.first_samp);
    MNE_COMPARE(back.last_samp, source.last_samp);
    MNE_VERIFY(back.info.ch_names == source.info.ch_names);
    MNE_COMPARE(back.info.meas_date[0], source.info.meas_date[0]);
    MNE_COMPARE(back.info.meas_date[1], source.info.meas_date[1]);
    mne::Matrix<double> expected, data;
    std::vector<double> times;
    MNE_VERIFY(source.read_raw_segment(expected, times));
    MNE_VERIFY(back.read_raw_segment(data, times));
    // As raw.save(fmt="single"): float32(value / cal) * cal.
    for (Index c = 0; c < static_cast<Eigen::Index>(data.extent(0)); ++c) {
        const double cal = static_cast<double>(source.info.chs[static_cast<std::size_t>(c)].cal);
        for (Index s = 0; s < static_cast<Eigen::Index>(data.extent(1)); ++s) {
            const double stored = static_cast<double>(static_cast<float>(expected[c, s] / cal)) * cal;
            if (std::abs(data[c, s] - stored) > 1e-12 * std::abs(stored)) {
                MNE_FAIL(std::format("channel {} sample {}: {} != {}", c, s, (data[c, s]), stored));
            }
        }
    }
    MNE_COMPARE(back.annotations.size(), source.annotations.size());
    for (std::size_t i = 0; i < back.annotations.size(); ++i) {
        MNE_COMPARE(back.annotations[i].description, source.annotations[i].description);
        MNE_VERIFY(std::abs(back.annotations[i].onset - source.annotations[i].onset) < 1e-6);
        MNE_VERIFY(std::abs(back.annotations[i].duration - source.annotations[i].duration) < 1e-6);
    }
}

//=============================================================================================================

void TestIoRawWriter::appendsStoredValues()
{
    // MNE-Python rejects a recording without a measurement date if its annotations
    // have an absolute origin. Check both MNE-CPP and FIFF missing-date encodings.
    for (const int seconds : {-1, 0}) {
        Raw undated = test::make_recording();
        undated.info.meas_date[0] = seconds;
        undated.info.meas_date[1] = seconds == 0 ? 2147483647 : 0;
        const auto output = m_dir.file_path(std::format("undated{}-raw.fif", seconds));
        MNE_VERIFY(write_raw(output, undated).has_value());
        auto stream = FIFFStream::open(output);
        MNE_VERIFY(stream);
        Annotations read;
        std::int32_t origin[2] = {};
        MNE_VERIFY(stream->read_annotations(stream->dirtree(), read, origin));
        MNE_COMPARE(origin[0], -1);
        MNE_COMPARE(origin[1], 0);
        MNE_COMPARE(read.size(), undated.annotations.size());
        MNE_COMPARE(read[0].onset, undated.annotations[0].onset);
    }

    // Stored int16 values keep their bits; the file is split into linked parts at splitBytes.
    Raw source = test::make_recording();
    for (ChannelInfo& ch : source.info.chs) {
        ch.cal = 1e-7f;
    }
    Eigen::Matrix<std::int16_t, Dynamic, Dynamic> stored(source.info.nchan, 20000);
    for (Index c = 0; c < stored.rows(); ++c) {
        for (Index s = 0; s < stored.cols(); ++s) {
            stored(c, s) = static_cast<std::int16_t>((s * 37 + c * 1009) % 65536 - 32768);
        }
    }
    FIFFRawWriter writer;
    RawWriterOptions options;
    options.sampleType = RawSampleType::Int16;
    // A size product wrapping to zero must fail before output allocation or publication.
    const auto tooLarge = m_dir.file_path("oversize_raw.fif");
    options.bufferSamples = std::numeric_limits<std::size_t>::max() / 2 + 1;
    FIFFRawWriter oversized;
    MNE_VERIFY(!oversized.begin(tooLarge, source.info, options));
    MNE_VERIFY(!std::filesystem::exists(tooLarge));
    options.bufferSamples = 1000;
    options.splitBytes = 1048576 + 3 * 4096 + 65536;
    options.durable = true;
    options.firstSample = 7;
    const std::filesystem::path path = m_dir.file_path("stored_raw.fif");
    MNE_VERIFY(writer.begin(path, source.info, options).has_value());
    for (Index s = 0; s < stored.cols(); s += 1000) {
        MNE_VERIFY(writer.append(0, RawBlockView::of(stored.middleCols(s, 1000))).has_value());
    }
    MNE_VERIFY(!writer.append(1, RawBlockView::of(stored.middleCols(0, 10))));
    MNE_VERIFY(writer.finish().has_value());
    MNE_VERIFY(writer.finish().has_value());
    MNE_VERIFY(writer.files().size() >= 2);
    MNE_COMPARE(writer.status().files, writer.files().size());
    MNE_COMPARE(writer.status().samples, std::uint64_t(20000));
    MNE_COMPARE(mne::utf8_from_path(writer.files()[1].filename()), std::string("stored_raw-1.fif"));
    // MNE-CPP reads each part on its own; together they hold every sample, linked by first_samp.
    Index next = 0;
    for (const std::filesystem::path& part : writer.files()) {
        const Raw back = read_raw_fif(part).value();
        MNE_COMPARE(back.first_samp, static_cast<std::int32_t>(7 + next));
        mne::Matrix<double> data;
        std::vector<double> times;
        MNE_VERIFY(back.read_raw_segment(data, times));
        for (Index c = 0; c < static_cast<Eigen::Index>(data.extent(0)); ++c) {
            for (Index s = 0; s < static_cast<Eigen::Index>(data.extent(1)); ++s) {
                if (data[c, s] != static_cast<double>(stored(c, next + s)) * static_cast<double>(1e-7f)) {
                    MNE_FAIL(std::format("channel {} sample {}", c, next + s));
                }
            }
        }
        next += static_cast<Eigen::Index>(data.extent(1));
    }
    MNE_COMPARE(next, stored.cols());
}

//=============================================================================================================

void TestIoRawWriter::writesBrainVision_data()
{
    mne::test::add_column<int>("type");
    mne::test::new_row("float32") << static_cast<int>(RawSampleType::Float32);
    mne::test::new_row("int16") << static_cast<int>(RawSampleType::Int16);
}

void TestIoRawWriter::writesBrainVision()
{
    MNE_FETCH(int, type);
    const Raw source = test::make_recording();
    RawWriterOptions options;
    options.sampleType = static_cast<RawSampleType>(type);
    const bool int16 = options.sampleType == RawSampleType::Int16;
    const std::filesystem::path path = m_dir.file_path(int16 ? "written_int16.vhdr" : "written_float32.vhdr");
    MNE_VERIFY(write_raw(path, source, options).has_value());
    for (const char* sibling : {".eeg", ".vmrk"}) {
        MNE_VERIFY(std::filesystem::exists(std::filesystem::path(path).replace_extension(sibling)));
    }
    const Raw back = read_raw_brainvision(path).value();
    MNE_COMPARE(back.first_samp, 0);
    MNE_COMPARE(back.last_samp, source.last_samp - source.first_samp);
    MNE_VERIFY(back.info.ch_names == source.info.ch_names);
    MNE_COMPARE(back.info.sfreq, source.info.sfreq);
    // The file starts at the first sample, 0.5 s after meas_date.
    MNE_COMPARE(back.info.meas_date[0], source.info.meas_date[0]);
    MNE_COMPARE(back.info.meas_date[1], source.info.meas_date[1] + 500000);
    mne::Matrix<double> expected, data;
    std::vector<double> times;
    MNE_VERIFY(source.read_raw_segment(expected, times));
    MNE_VERIFY(back.read_raw_segment(data, times));
    MNE_COMPARE(static_cast<Eigen::Index>(data.extent(1)), static_cast<Eigen::Index>(expected.extent(1)));
    // Stored in steps of 0.1 uV: float32 keeps 24 bits of each value, int16 rounds to a step (the stim channel,
    // 1 V and 2 V, saturates at 32767 steps); the reader scales in single precision.
    for (Index c = 0; c < 5; ++c) {
        for (Index s = 0; s < static_cast<Eigen::Index>(data.extent(1)); ++s) {
            const double tolerance = (int16 ? 0.5e-7 : 0.0) + 2.0 * std::abs(expected[c, s]) * 0x1p-24 + 1e-12;
            if (std::abs(data[c, s] - expected[c, s]) > tolerance) {
                MNE_FAIL(std::format("channel {} sample {}: {} != {}", c, s, (data[c, s]), (expected[c, s])));
            }
        }
    }
    // Markers at 1-based positions from the first sample of the file, after the New Segment with the date.
    BrainVisionReader reader;
    MNE_VERIFY(reader.open(path));
    const auto& markers = reader.markers();
    MNE_COMPARE(markers.size(), std::size_t(4));
    MNE_COMPARE(markers[0].type, std::string("New Segment"));
    for (std::size_t i = 0; i < 3; ++i) {
        const Annotation& a = source.annotations[i];
        MNE_COMPARE(markers[i + 1].type, std::string("Comment"));
        MNE_COMPARE(markers[i + 1].description, a.description);
        MNE_COMPARE(markers[i + 1].position, static_cast<long>(std::llround(a.onset * 1000.0)) - source.first_samp);
        MNE_COMPARE(markers[i + 1].duration, static_cast<long>(std::llround(a.duration * 1000.0)));
    }
    // The marker file may name another data file, as after renaming. MNE-Python reads it; the reader says so.
    const auto markerFile = std::filesystem::path(path).replace_extension(".vmrk");
    const auto dataName = utf8_from_path(std::filesystem::path(path).replace_extension(".eeg").filename());
    const auto setMarker = [&](const std::string& reference) {
        return write_text_file(markerFile, "[Common Infos]\nDataFile=" + reference + "\n[Marker Infos]\nMk1=Comment,target,251,3,0\n");
    };
    MNE_VERIFY(setMarker("./" + dataName));
    MNE_VERIFY(reader.open(path));
    MNE_VERIFY(reader.markers().size() == 1 && reader.markers().front().position == 250);
    MNE_VERIFY(reader.marker_data_file().empty());
    MNE_VERIFY(setMarker("other.eeg"));
    MNE_VERIFY(reader.open(path));
    MNE_VERIFY(reader.markers().size() == 1 && reader.markers().front().position == 250);
    MNE_COMPARE(reader.marker_data_file(), std::string("other.eeg"));
    MNE_VERIFY(setMarker(dataName));
    MNE_VERIFY(reader.open(path));
    MNE_VERIFY(reader.marker_data_file().empty());
}

//=============================================================================================================

void TestIoRawWriter::writesEdf_data()
{
    mne::test::add_column<bool>("bdf");
    mne::test::new_row("edf") << false;
    mne::test::new_row("bdf") << true;
}

void TestIoRawWriter::writesEdf()
{
    MNE_FETCH(bool, bdf);
    const Raw source = test::make_recording();
    const std::filesystem::path path = m_dir.file_path(bdf ? "written.bdf" : "written.edf");
    MNE_VERIFY(write_raw(path, source).has_value());
    const Raw back = (bdf ? read_raw_bdf(path) : read_raw_edf(path)).value();
    // Whole records of 1 s: 3.5 s become 4 s, the last 0.5 s the edge values under BAD_ACQ_SKIP.
    MNE_COMPARE(back.last_samp + 1, 4000);
    MNE_VERIFY(back.info.ch_names == source.info.ch_names);
    MNE_COMPARE(back.info.sfreq, 1000.0f);
    MNE_COMPARE(back.info.meas_date[0], source.info.meas_date[0]);
    mne::Matrix<double> expected, data;
    std::vector<double> times;
    MNE_VERIFY(source.read_raw_segment(expected, times));
    MNE_VERIFY(back.read_raw_segment(data, times));
    // Integers over each channel's range: an error of at most half a step (pmax - pmin) / (2 dmax).
    const double steps = bdf ? 2.0 * 8388607.0 : 2.0 * 32767.0;
    for (Index c = 0; c < static_cast<Eigen::Index>(expected.extent(0)); ++c) {
        const double range = Eigen::Map<const Eigen::MatrixXd>(expected.data_handle(), static_cast<Eigen::Index>(expected.extent(0)), static_cast<Eigen::Index>(expected.extent(1))).row(c).maxCoeff() - Eigen::Map<const Eigen::MatrixXd>(expected.data_handle(), static_cast<Eigen::Index>(expected.extent(0)), static_cast<Eigen::Index>(expected.extent(1))).row(c).minCoeff();
        const double tolerance = 0.5 * range / steps * 1.001 + 1e-15 + 1e-6 * range / steps;
        for (Index s = 0; s < static_cast<Eigen::Index>(expected.extent(1)); ++s) {
            if (std::abs(data[c, s] - expected[c, s]) > tolerance) {
                MNE_FAIL(std::format("channel {} sample {}: {} != {} (step {})", c, s, (data[c, s]), (expected[c, s]), range / steps));
            }
        }
        MNE_COMPARE((data[c, 3999]), (data[c, 3499]));
    }
    // Annotations from the first sample: the recording's three and the padding.
    MNE_COMPARE(back.annotations.size(), std::size_t(4));
    for (std::size_t i = 0; i < 3; ++i) {
        MNE_COMPARE(back.annotations[i].description, source.annotations[i].description);
        MNE_VERIFY(std::abs(back.annotations[i].onset - (source.annotations[i].onset - 0.5)) < 1e-9);
        MNE_VERIFY(std::abs(back.annotations[i].duration - source.annotations[i].duration) < 1e-9);
    }
    MNE_COMPARE(back.annotations[3].description, std::string("BAD_ACQ_SKIP"));
    MNE_VERIFY(std::abs(back.annotations[3].onset - 3.5) < 1e-9 && std::abs(back.annotations[3].duration - 0.5) < 1e-9);
}

//=============================================================================================================

void TestIoRawWriter::writesEdfWhileRecording()
{
    // A recording in progress: -1 data records in the header, whole records on disk; annotations that do not fit
    // into one record's annotation signal go into the next ones, those left at the end into earlier records.
    const Raw source = test::make_recording(10000);
    mne::Matrix<double> data;
    std::vector<double> times;
    MNE_VERIFY(source.read_raw_segment(data, times));
    EDFWriter writer;
    RawWriterOptions options;
    options.firstSample = source.first_samp;
    options.physicalRange.assign(6, {-500e-6, 500e-6});
    options.physicalRange[5] = {0.0, 2.0};
    const std::filesystem::path path = m_dir.file_path("recording.edf");
    MNE_VERIFY(writer.begin(path, source.info, options).has_value());
    MNE_VERIFY(writer.append(0, RawBlockView::of(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))).leftCols(2500), RawBlockUnits::Physical)).has_value());
    std::vector<Annotation> many;
    for (int i = 0; i < 12; ++i) {
        Annotation a;
        a.onset = 0.5 + 0.1 * i;
        a.description = std::format("marker {}", i);
        many.push_back(a);
    }
    MNE_VERIFY(writer.annotate(many).has_value());
    MNE_VERIFY(writer.append(0, RawBlockView::of(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))).middleCols(2500, 2500), RawBlockUnits::Physical)).has_value());
    {
        // Before finish(): the header says -1 records, two whole records are on disk.
        const std::vector<std::byte> bytes = read_file_bytes(path).value();
        MNE_COMPARE(std::string(reinterpret_cast<const char*>(bytes.data()) + 236, 8), std::string("-1      "));
    }
    MNE_VERIFY(writer.append(0, RawBlockView::of(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))).middleCols(5000, 5000), RawBlockUnits::Physical)).has_value());
    MNE_VERIFY(writer.annotate(many).has_value()); // after the last record: into the free space of earlier ones
    MNE_VERIFY(writer.finish().has_value());
    const Raw back = read_raw_edf(path).value();
    MNE_COMPARE(back.last_samp + 1, 10000);
    MNE_COMPARE(back.annotations.size(), std::size_t(24));
    for (std::size_t i = 0; i < back.annotations.size(); ++i) {
        MNE_COMPARE(back.annotations[i].description, std::format("marker {}", i / 2));
        MNE_VERIFY(std::abs(back.annotations[i].onset - (0.1 * static_cast<double>(i / 2))) < 1e-9);
    }
}

//=============================================================================================================

void TestIoRawWriter::writesXdf_data()
{
    mne::test::add_column<int>("type");
    mne::test::new_row("float32") << static_cast<int>(RawSampleType::Float32);
    mne::test::new_row("double64") << static_cast<int>(RawSampleType::Float64);
}

void TestIoRawWriter::writesXdf()
{
    MNE_FETCH(int, type);
    const Raw source = test::make_recording();
    RawWriterOptions options;
    options.sampleType = static_cast<RawSampleType>(type);
    const bool doubles = options.sampleType == RawSampleType::Float64;
    const std::filesystem::path path = m_dir.file_path(doubles ? "written64.xdf" : "written32.xdf");
    MNE_VERIFY(write_raw(path, source, options).has_value());
    const Raw back = read_raw(path).value();
    MNE_COMPARE(back.last_samp + 1, 3500);
    MNE_VERIFY(back.info.ch_names == source.info.ch_names);
    MNE_COMPARE(back.info.sfreq, 1000.0f);
    // The file header dates the first sample.
    MNE_COMPARE(back.info.meas_date[0], source.info.meas_date[0]);
    MNE_COMPARE(back.info.meas_date[1], source.info.meas_date[1] + 500000);
    for (std::size_t c = 0; c < 6; ++c) {
        MNE_COMPARE(back.info.chs[c].kind, source.info.chs[c].kind);
    }
    mne::Matrix<double> expected, data;
    std::vector<double> times;
    MNE_VERIFY(source.read_raw_segment(expected, times));
    MNE_VERIFY(back.read_raw_segment(data, times));
    // Voltages stored in microvolts: float32 keeps 24 bits; double64 every value but the rounding of the scaling.
    for (Index c = 0; c < static_cast<Eigen::Index>(data.extent(0)); ++c) {
        for (Index s = 0; s < static_cast<Eigen::Index>(data.extent(1)); ++s) {
            const double tolerance = std::abs(expected[c, s]) * (doubles ? 4e-16 : 0x1p-24) * 1.01;
            if (std::abs(data[c, s] - expected[c, s]) > tolerance) {
                MNE_FAIL(std::format("channel {} sample {}: {} != {}", c, s, (data[c, s]), (expected[c, s])));
            }
        }
    }
    MNE_COMPARE(back.annotations.size(), source.annotations.size());
    for (std::size_t i = 0; i < back.annotations.size(); ++i) {
        MNE_COMPARE(back.annotations[i].description, source.annotations[i].description);
        MNE_VERIFY(std::abs(back.annotations[i].onset - (source.annotations[i].onset - 0.5)) < 1e-9);
        MNE_VERIFY(std::abs(back.annotations[i].duration - source.annotations[i].duration) < 1e-12);
    }
}

//=============================================================================================================

void TestIoRawWriter::writesXdfStreams()
{
    // Two streams at their own rates, as LabRecorder records an EEG amplifier and an fNIRS device: time stamps
    // of their own clocks, clock offsets, markers; a copy cut off in the middle of a chunk reads up to the chunk before.
    const Raw eeg = test::make_recording(5000);
    mne::Matrix<double> data;
    std::vector<double> times;
    MNE_VERIFY(eeg.read_raw_segment(data, times));
    Info nirs;
    nirs.sfreq = 10.0f;
    for (int c = 0; c < 4; ++c) {
        const std::string name = std::format("S1_D{} {}", c / 2 + 1, c % 2 == 0 ? "hbo" : "hbr");
        nirs.chs.push_back(mne::detail::make_channel(name, c % 2 == 0 ? "hbo" : "hbr", c));
        nirs.ch_names.push_back(name);
    }
    nirs.nchan = 4;
    MatrixXd hb(4, 50);
    for (Index s = 0; s < 50; ++s) {
        for (Index c = 0; c < 4; ++c) {
            hb(c, s) = 1e-6 * (static_cast<double>(c) + std::sin(0.1 * static_cast<double>(s)));
        }
    }
    XDFWriter writer;
    RawWriterOptions options;
    options.sampleType = RawSampleType::Float64;
    options.firstSample = eeg.first_samp;
    const std::filesystem::path path = m_dir.file_path("streams.xdf");
    MNE_VERIFY(writer.begin(path, eeg.info, options).has_value());
    const auto second = writer.add_stream(nirs);
    MNE_VERIFY(second.has_value());
    MNE_COMPARE(*second, std::size_t(1));
    // The fNIRS device's clock runs 0.25 s behind the EEG's: its clock offsets say so.
    for (Index block = 0; block < 5; ++block) {
        const double t = 100.0 + static_cast<double>(block);
        MNE_VERIFY(writer.append(0, RawBlockView::of(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))).middleCols(block * 1000, 1000), RawBlockUnits::Physical).with_time(t)).has_value());
        MNE_VERIFY(writer.append(1, RawBlockView::of(hb.middleCols(block * 10, 10), RawBlockUnits::Physical).with_time(t - 0.25)).has_value());
        MNE_VERIFY(writer.clock_offset(1, t, 0.25).has_value());
    }
    Annotation marker;
    marker.onset = 0.5 + 2.0;
    marker.duration = 0.1;
    marker.description = "stimulus";
    MNE_VERIFY(writer.annotate(std::span(&marker, 1)).has_value());
    MNE_VERIFY(writer.finish().has_value());

    XDFReader reader;
    MNE_VERIFY(reader.open(path));
    MNE_COMPARE(reader.streams().size(), std::size_t(3));
    MNE_COMPARE(reader.streams()[0].type, std::string("EEG"));
    MNE_COMPARE(reader.streams()[1].type, std::string("NIRS"));
    MNE_COMPARE(reader.streams()[2].type, std::string("Markers"));
    MNE_COMPARE(reader.streams()[1].samples, std::uint64_t(50));
    MNE_COMPARE(reader.streams()[1].clockOffsets, std::size_t(5));
    // Time stamps of every sample, the left-out ones from the nominal rate, the fNIRS ones moved onto the EEG clock.
    const std::vector<double> eegStamps = reader.time_stamps(0);
    const std::vector<double> nirsStamps = reader.time_stamps(1);
    MNE_COMPARE(eegStamps.size(), std::size_t(5000));
    MNE_VERIFY(std::abs(eegStamps[1234] - (100.0 + 1.234)) < 1e-9);
    MNE_VERIFY(std::abs(nirsStamps[37] - (100.0 + 3.7)) < 1e-9);
    MNE_VERIFY(reader.select_stream("NIRS"));
    MNE_COMPARE(reader.sfreq(), 10.0f);
    MNE_VERIFY(reader.read_raw_segment_double(0, 50) == hb);
    MNE_COMPARE(reader.info().chs[0].chpos.coil_type, FIFFV_COIL_FNIRS_HBO);
    // The marker, 2 s after the first EEG sample, from the first fNIRS sample (the same instant).
    const Annotations annotations = reader.annotations();
    MNE_COMPARE(annotations.size(), std::size_t(1));
    MNE_VERIFY(std::abs(annotations[0].onset - 2.0) < 1e-9 && std::abs(annotations[0].duration - 0.1) < 1e-12);
    MNE_VERIFY(reader.select_stream(std::size_t(0)));
    // in microvolts and back: the rounding of the two scalings
    MNE_VERIFY(reader.read_raw_segment_double(0, 5000).isApprox(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))), 1e-15));
    MNE_VERIFY(!reader.select_stream(std::size_t(2))); // markers are no raw data

    // Cut off in the middle of its last chunks: every complete chunk is read.
    const std::vector<std::byte> bytes = read_file_bytes(path).value();
    const std::filesystem::path cut = m_dir.file_path("cut.xdf");
    MNE_VERIFY(write_file_bytes(cut, std::span(bytes).first(bytes.size() * 3 / 5)).has_value());
    XDFReader partial;
    MNE_VERIFY(partial.open(cut));
    MNE_VERIFY(partial.sample_count() >= 2000 && partial.sample_count() < 5000);
    MNE_COMPARE(partial.sample_count() % 1000, 0L);
    MNE_VERIFY(partial.read_raw_segment_double(0, partial.sample_count()).isApprox(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))).leftCols(partial.sample_count()), 1e-15));
}

//=============================================================================================================

void TestIoRawWriter::writesSnirf()
{
    // Recorded into a float64 FIFF spool, converted by write_raw_snirf() in finish(): exact data, the file starting
    // at the first sample.
    const Raw source = test::make_nirs_recording();
    mne::Matrix<double> expected, data;
    std::vector<double> times;
    MNE_VERIFY(source.read_raw_segment(expected, times));
    const std::filesystem::path path = m_dir.file_path("written.snirf");
    SNIRFWriter writer;
    RawWriterOptions options;
    options.firstSample = source.first_samp;
    options.durable = true;
    MNE_VERIFY(writer.begin(path, source.info, options).has_value());
    MNE_VERIFY(writer.append(0, RawBlockView::of(Eigen::Map<const Eigen::MatrixXd>(expected.data_handle(), static_cast<Eigen::Index>(expected.extent(0)), static_cast<Eigen::Index>(expected.extent(1))).leftCols(70), RawBlockUnits::Physical)).has_value());
    const std::vector<Annotation> annotations(source.annotations.begin(), source.annotations.end());
    MNE_VERIFY(writer.annotate(annotations).has_value());
    // While recording: the spool, which a crash would leave, holds every block so far.
    const std::filesystem::path spool = SNIRFWriter::spool_path(path);
    MNE_COMPARE(mne::utf8_from_path(spool.filename()), std::string("written_snirf-spool_raw.fif"));
    MNE_COMPARE(read_raw_fif(spool).value().last_samp, 69);
    MNE_VERIFY(!std::filesystem::exists(path));
    MNE_VERIFY(writer.append(0, RawBlockView::of(Eigen::Map<const Eigen::MatrixXd>(expected.data_handle(), static_cast<Eigen::Index>(expected.extent(0)), static_cast<Eigen::Index>(expected.extent(1))).rightCols(50), RawBlockUnits::Physical)).has_value());
    MNE_VERIFY(writer.finish().has_value());
    MNE_VERIFY(!std::filesystem::exists(spool));

    const Raw back = read_raw_snirf(path).value();
    MNE_COMPARE(back.first_samp, 0);
    MNE_COMPARE(back.last_samp, 119);
    MNE_VERIFY(back.info.ch_names == source.info.ch_names);
    MNE_COMPARE(back.info.meas_date[0], source.info.meas_date[0] + 2);
    MNE_COMPARE(back.info.meas_date[1], source.info.meas_date[1]);
    // Direct export of the original nonzero first_samp must use the same timeline as recording.
    const auto directPath = m_dir.file_path("direct.snirf");
    MNE_VERIFY(write_raw_snirf(directPath, source));
    const auto direct = read_raw_snirf(directPath);
    MNE_VERIFY(direct);
    MNE_COMPARE(direct->info.meas_date[0], back.info.meas_date[0]);
    MNE_COMPARE(direct->info.meas_date[1], back.info.meas_date[1]);
    MNE_COMPARE(direct->annotations.size(), back.annotations.size());
    MNE_COMPARE(direct->annotations[0].onset, 2.0);
    MNE_COMPARE(direct->annotations[1].onset, 8.5);
    MNE_VERIFY(!write_raw_snirf(directPath, source, std::numeric_limits<double>::infinity()));

    // A short capture may stop after one sample. Preserve the rate and roll
    // the UTC date across midnight even though no second timestamp exists.
    auto single = test::make_nirs_recording();
    single.last_samp = single.first_samp;
    single.info.meas_date[0] = 86'399;
    single.info.meas_date[1] = 999'999;
    const auto singlePath = m_dir.file_path("single.snirf");
    MNE_VERIFY(write_raw_snirf(singlePath, single));
    const auto one = read_raw_snirf(singlePath);
    MNE_VERIFY(one);
    MNE_COMPARE(one->last_samp, 0);
    MNE_COMPARE(one->info.sfreq, 10.0F);
    MNE_COMPARE(one->info.meas_date[0], 86'401);
    MNE_COMPARE(one->info.meas_date[1], 999'999);
    MNE_VERIFY(back.read_raw_segment(data, times));
    MNE_VERIFY(data == expected);
    MNE_COMPARE(back.annotations.size(), std::size_t(2));
    // The stimuli from the first sample.
    MNE_COMPARE(back.annotations[0].description, std::string("task"));
    MNE_VERIFY(std::abs(back.annotations[0].onset - 2.0) < 1e-12 && std::abs(back.annotations[0].duration - 5.0) < 1e-12);
    MNE_COMPARE(back.annotations[1].description, std::string("rest"));
    MNE_VERIFY(std::abs(back.annotations[1].onset - 8.5) < 1e-12);

    // Only the channels SNIRF stores.
    SNIRFWriter eeg;
    const auto refused = eeg.begin(m_dir.file_path("eeg.snirf"), test::make_recording().info, RawWriterOptions());
    MNE_VERIFY(!refused && refused.error().code == ErrorCode::Unsupported);
    MNE_VERIFY(write_raw(m_dir.file_path("via_write_raw.snirf"), source).has_value());
    MNE_VERIFY(read_raw(m_dir.file_path("via_write_raw.snirf")).value().info.ch_names == source.info.ch_names);
}

//=============================================================================================================

void TestIoRawWriter::readsTimeWindows()
{
    mne::Matrix<double> data;
    std::vector<double> times;
    const auto window = [&](const Raw& raw, double from, double to) {
        return raw.read_raw_segment_times(data, times, from, to) ? std::pair(std::lround(times[0] * raw.info.sfreq), std::lround(times[std::ssize(times) - 1] * raw.info.sfreq)) : std::pair(-1L, -1L);
    };

    // Sample numbers above 2^24 are not exact as float: the window began and ended one sample off
    Raw late = mne::test::make_recording(1000);
    late.first_samp = 20'000'000;
    late.last_samp = late.first_samp + 999;
    MNE_VERIFY(window(late, 20000.001, 20000.011) == std::pair(20'000'001L, 20'000'011L));
    MNE_COMPARE(static_cast<Eigen::Index>(data.extent(1)), Eigen::Index{11});
    MNE_VERIFY(window(late, 20000.0014, 20000.0106) == std::pair(20'000'001L, 20'000'011L)); // every sample touched

    // Times computed in float, as info.sfreq is, still mean the sample they were computed from
    Raw early = mne::test::make_recording(3500);
    early.info.sfreq = 600.614990234375f;
    for (const int sample : {500, 601, 1777, 3999}) {
        const float time = static_cast<float>(sample) / early.info.sfreq;
        MNE_VERIFY(window(early, time, time) == std::pair(static_cast<long>(sample), static_cast<long>(sample)));
    }

    // Windows are cut at the ends of the recording; one that misses it is refused, not replaced by all of it
    const Raw raw = mne::test::make_recording(1000); // 0.5 s to 1.499 s
    MNE_VERIFY(window(raw, 0.0, 0.51) == std::pair(500L, 510L));
    MNE_VERIFY(window(raw, 1.49, 60.0) == std::pair(1490L, 1499L));
    MNE_VERIFY(window(raw, -1.0, 1e12) == std::pair(500L, 1499L));
    for (const auto& [from, to] : {std::pair(-5.0, -0.001), std::pair(2.0, 3.0), std::pair(1.0, 0.9), std::pair(std::numeric_limits<double>::quiet_NaN(), 1.0), std::pair(1.0, std::numeric_limits<double>::quiet_NaN())}) {
        MNE_VERIFY(!raw.read_raw_segment_times(data, times, from, to));
    }
}

//=============================================================================================================

void TestIoRawWriter::writesTheLastSample()
{
    // The recording is written in blocks of 30 s; one sample more than that was lost
    for (const Eigen::Index samples : {1, 29'999, 30'000, 30'001}) {
        mne::TemporaryDirectory directory;
        const auto path = directory.file_path("blocks_raw.fif");
        FIFFFile file;
        file.raw.push_back(std::make_shared<Raw>(mne::test::make_recording(samples)));
        const Raw& raw = *file.raw.front();
        MNE_VERIFY(file.write_raw(path, 0));
        const auto copy = read_raw_fif(path);
        MNE_VERIFY(copy);
        MNE_COMPARE(copy->first_samp, raw.first_samp);
        MNE_COMPARE(copy->last_samp, raw.last_samp);
        mne::Matrix<double> written, read;
        std::vector<double> times;
        MNE_VERIFY(raw.read_raw_segment(written, times));
        MNE_VERIFY(copy->read_raw_segment(read, times));
        MNE_COMPARE(static_cast<Eigen::Index>(read.extent(1)), samples);
        MNE_VERIFY(Eigen::Map<const Eigen::MatrixXd>((read - written).data_handle(), static_cast<Eigen::Index>((read - written).extent(0)), static_cast<Eigen::Index>((read - written).extent(1))).cwiseAbs().maxCoeff() <= 1e-7 * Eigen::Map<const Eigen::MatrixXd>(written.data_handle(), static_cast<Eigen::Index>(written.extent(0)), static_cast<Eigen::Index>(written.extent(1))).cwiseAbs().maxCoeff()); // stored as float
    }
}

//=============================================================================================================

MNE_TEST_MAIN(TestIoRawWriter, MNE_TEST(viewsBlocks), MNE_TEST(readsTimeWindows), MNE_TEST(writesTheLastSample), MNE_TEST(choosesWriters), MNE_TEST(writesFiff), MNE_TEST(appendsStoredValues), MNE_TEST_DATA(writesBrainVision), MNE_TEST_DATA(writesEdf), MNE_TEST(writesEdfWhileRecording), MNE_TEST_DATA(writesXdf), MNE_TEST(writesXdfStreams), MNE_TEST(writesSnirf))
