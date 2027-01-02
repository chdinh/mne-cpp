//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2015-2026 MNE-CPP Authors
 *
 * @file     test_fiff_rwr.cpp
 * @author   Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>
 * @since    0.1.0
 * @date     December, 2015
 * @brief    Test for reading writing reading a fiff raw file
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/log.h>
#include <mne/io/io.h>
#include <mne/core/transform_set.h>
#include <mne/core/transform.h>
#include <mne/core/dig_point_set.h>
#include <mne/fwd/forward.h>
#include <mne/base/byte_stream.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/io/fiff/fiff_trans_io.h>
#include <mne/io/fiff/fiff_dig_io.h>
#include <mne/io/fiff/fiff_info_io.h>
#include <mne/io/fiff/fiff_annotations_io.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/io/fiff/fiff_events_io.h>
#include <mne/io/fiff/fiff_cov_io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <iostream>
#include <stdexcept>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINE LOCAL FUNCTIONS
//=============================================================================================================

namespace
{

std::string testDataDir()
{
    return mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";
}

/** The bytes of the file at @p path, empty if it cannot be read. */
std::string readFile(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::uint64_t fnv1a(const std::string& bytes)
{
    std::uint64_t hash = 1469598103934665603ULL;
    for (const char c : bytes)
        hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
    return hash;
}

std::unique_ptr<mne::MemoryByteStream> memoryOf(const std::string& bytes)
{
    const auto* begin = reinterpret_cast<const std::byte*>(bytes.data());
    return std::make_unique<mne::MemoryByteStream>(std::vector<std::byte>(begin, begin + bytes.size()));
}

std::string bytesOf(const mne::MemoryByteStream& stream)
{
    return std::string(reinterpret_cast<const char*>(stream.data().data()), static_cast<std::size_t>(stream.size()));
}

// File bytes with the file and block IDs zeroed, since they carry the time of writing
std::string stableBytes(std::string bytes)
{
    FIFFStream stream(memoryOf(bytes));
    if (!stream.open())
        return {};
    const std::vector<FIFFDirEntry> dir = stream.dir();
    stream.close();
    for (const FIFFDirEntry& entry : dir) {
        if (entry.pos >= 0 && (entry.kind == FIFF_FILE_ID || entry.kind == FIFF_BLOCK_ID || entry.kind == FIFF_PARENT_FILE_ID || entry.kind == FIFF_PARENT_BLOCK_ID))
            bytes.replace(static_cast<std::size_t>(entry.pos) + 16, static_cast<std::size_t>(entry.size), static_cast<std::size_t>(entry.size), '\0');
    }
    return bytes;
}

// Kind, type and size of every tag in order: computed float data may round differently per compiler
std::string tagLayout(const std::string& bytes)
{
    FIFFStream stream(memoryOf(bytes));
    if (!stream.open())
        return {};
    std::string layout;
    for (const FIFFDirEntry& entry : stream.dir())
        layout += std::to_string(entry.kind) + ':' + std::to_string(entry.type) + ':' + std::to_string(entry.size) + ';';
    stream.close();
    return layout;
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestFiffRWR
 *
 * @brief The TestFiffRWR class provides read write read fiff verification tests
 *
 */
class TestFiffRWR
{
public:
    TestFiffRWR();

public:
    void initTestCase();
    void compareData();
    void compareTimes();
    void compareInfo();
    void readsDeviceFrames();
    void tagsRewriteByteIdentical_data();
    void tagsRewriteByteIdentical();
    void readsFromAByteStream();
    void opensAndStartsFilesByPath();
    void readsRawByPathAndStream();
    void replacesBadChannelsInPlace();
    void readsASegmentStartingOnTheLastSampleOfABuffer();
    void writersStable_data();
    void writersStable();
    void textWritersStable_data();
    void textWritersStable();
    void cleanupTestCase();

private:
    double dEpsilon;
    const mne::TemporaryDirectory m_tempDir{"test_fiff_rwr"};

    Raw rawFirstInRaw;

    mne::Matrix<double> mFirstInData;
    std::vector<double> mFirstInTimes;

    Raw rawSecondInRaw;

    mne::Matrix<double> mSecondInData;
    std::vector<double> mSecondInTimes;
};

//=============================================================================================================

TestFiffRWR::TestFiffRWR()
: dEpsilon(0.000001)
{
}

//=============================================================================================================

void TestFiffRWR::initTestCase()
{
    Log::debug("dEpsilon {}", dEpsilon);

    MNE_VERIFY(m_tempDir.is_valid());

    //*********************************************************************************************************
    // First Read & Write
    //*********************************************************************************************************

    printf(">>>>>>>>>>>>>>>>>>>>>>>>> Read & Write >>>>>>>>>>>>>>>>>>>>>>>>>\n");

    //
    //   Setup for reading the raw data
    //
    rawFirstInRaw = read_raw_fif((mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif")).value();

    //
    //   Set up pick list: MEG + STI 014 - bad channels
    //
    //
    bool bWantMeg = true;
    bool bWantEeg = false;
    bool bWantStim = false;
    StringList include{"STI 014"};

    std::vector<int> vPicks = rawFirstInRaw.info.pick_types(bWantMeg, bWantEeg, bWantStim, include, rawFirstInRaw.info.bads); // prefer member function
    if (std::ssize(vPicks) == 0) {
        include = {"STI 101", "STI 201", "STI 301"};
        vPicks = rawFirstInRaw.info.pick_types(bWantMeg, bWantEeg, bWantStim, include, rawFirstInRaw.info.bads); // prefer member function
        if (std::ssize(vPicks) == 0) {
            printf("channel list may need modification\n");
        }
    }
    //
    std::vector<double> vCals;

    auto outfid = FIFFStream::start_writing_raw(m_tempDir.file_path("sample_audvis_trunc_raw_test_rwr_out.fif"), rawFirstInRaw.info, vCals /*, vPicks*/);

    //
    //   Set up the reading parameters
    //
    float fQuantumSec = 1.0f; //read and write in 1 sec junks
    fiff_int_t from = rawFirstInRaw.first_samp;
    fiff_int_t to = rawFirstInRaw.last_samp;
    fiff_int_t quantum = ceil(fQuantumSec * rawFirstInRaw.info.sfreq);

    //
    //   To read the whole file at once set
    //
    //quantum     = to - from + 1;
    //
    //
    //   Read and write all the data
    //
    bool bFirstBuffer = true;

    fiff_int_t first, last;

    for (first = from; first <= to; first += quantum) {
        last = first + quantum - 1;
        if (last > to) {
            last = to;
        }

        if (!rawFirstInRaw.read_raw_segment(mFirstInData, mFirstInTimes, first, last /*,vPicks*/)) {
            printf("error during read_raw_segment\n");
        }
        //
        //   You can add your own miracle here
        //
        printf("Writing...");
        if (bFirstBuffer) {
            if (first > 0)
                outfid->write_int(FIFF_FIRST_SAMPLE, &first);
            bFirstBuffer = false;
        }
        outfid->write_raw_buffer(mFirstInData, vCals);
        printf("[done]\n");
    }

    outfid->finish_writing_raw();

    printf("<<<<<<<<<<<<<<<<<<<<<<<<< Read & Write Finished <<<<<<<<<<<<<<<<<<<<<<<<<\n");

    //*********************************************************************************************************
    // Second Read
    //*********************************************************************************************************

    printf(">>>>>>>>>>>>>>>>>>>>>>>>> Read Again >>>>>>>>>>>>>>>>>>>>>>>>>\n");

    //
    //   Setup for reading the raw data from out file
    //
    rawSecondInRaw = read_raw_fif(m_tempDir.file_path("sample_audvis_trunc_raw_test_rwr_out.fif")).value();

    //
    //   Set up pick list: MEG + STI 014 - bad channels
    //
    //

    vPicks = rawSecondInRaw.info.pick_types(bWantMeg, bWantEeg, bWantStim, include, rawSecondInRaw.info.bads); // prefer member function
    if (std::ssize(vPicks) == 0) {
        include = {"STI 101", "STI 201", "STI 301"};
        vPicks = rawSecondInRaw.info.pick_types(bWantMeg, bWantEeg, bWantStim, include, rawSecondInRaw.info.bads); // prefer member function
        if (std::ssize(vPicks) == 0) {
            printf("channel list may need modification\n");
        }
    }

    //
    //   Read all the data
    //

    for (first = from; first <= to; first += quantum) {
        last = first + quantum - 1;
        if (last > to) {
            last = to;
        }

        if (!rawSecondInRaw.read_raw_segment(mSecondInData, mSecondInTimes, first, last /*,vPicks*/)) {
            printf("error during read_raw_segment\n");
        }
    }

    printf("<<<<<<<<<<<<<<<<<<<<<<<<< Read Again Finished <<<<<<<<<<<<<<<<<<<<<<<<<\n");
}

//=============================================================================================================

void TestFiffRWR::compareData()
{
    // Per channel, since MEG, EEG and trigger values differ by many orders of magnitude; stored as float
    MNE_COMPARE(static_cast<Eigen::Index>(mSecondInData.extent(0)), static_cast<Eigen::Index>(mFirstInData.extent(0)));
    MNE_COMPARE(static_cast<Eigen::Index>(mSecondInData.extent(1)), static_cast<Eigen::Index>(mFirstInData.extent(1)));
    for (Index channel = 0; channel < static_cast<Eigen::Index>(mFirstInData.extent(0)); ++channel) {
        const double largest = Eigen::Map<const Eigen::MatrixXd>(mFirstInData.data_handle(), static_cast<Eigen::Index>(mFirstInData.extent(0)), static_cast<Eigen::Index>(mFirstInData.extent(1))).row(channel).cwiseAbs().maxCoeff();
        MNE_VERIFY((Eigen::Map<const Eigen::MatrixXd>(mFirstInData.data_handle(), static_cast<Eigen::Index>(mFirstInData.extent(0)), static_cast<Eigen::Index>(mFirstInData.extent(1))).row(channel) - Eigen::Map<const Eigen::MatrixXd>(mSecondInData.data_handle(), static_cast<Eigen::Index>(mSecondInData.extent(0)), static_cast<Eigen::Index>(mSecondInData.extent(1))).row(channel)).cwiseAbs().maxCoeff() <= 1e-6 * largest);
    }
}

//=============================================================================================================

void TestFiffRWR::compareTimes()
{
    MNE_COMPARE(std::ssize(mSecondInTimes), std::ssize(mFirstInTimes));
    MNE_VERIFY((Map<const VectorXd>(mFirstInTimes.data(), std::ssize(mFirstInTimes)) - Map<const VectorXd>(mSecondInTimes.data(), std::ssize(mSecondInTimes))).cwiseAbs().maxCoeff() < dEpsilon);
}

//=============================================================================================================

void TestFiffRWR::compareInfo()
{
    //Sampling frequency
    std::cout << "[1] Sampling Frequency Check\n";
    MNE_VERIFY(rawFirstInRaw.info.sfreq == rawSecondInRaw.info.sfreq);

    //Projection
    std::cout << "[2] Projection Check\n";
    MNE_VERIFY(rawFirstInRaw.info.projs.size() == rawSecondInRaw.info.projs.size());

    for (std::int32_t i = 0; i < std::ssize(rawFirstInRaw.info.projs); ++i) {
        std::cout << "Projector " << i << std::endl;
        MatrixXd mTmp = Eigen::Map<const Eigen::MatrixXd>(rawFirstInRaw.info.projs[i].data.data.data_handle(), static_cast<Eigen::Index>(rawFirstInRaw.info.projs[i].data.data.extent(0)), static_cast<Eigen::Index>(rawFirstInRaw.info.projs[i].data.data.extent(1))) - Eigen::Map<const Eigen::MatrixXd>(rawSecondInRaw.info.projs[i].data.data.data_handle(), static_cast<Eigen::Index>(rawSecondInRaw.info.projs[i].data.data.extent(0)), static_cast<Eigen::Index>(rawSecondInRaw.info.projs[i].data.data.extent(1)));
        MNE_VERIFY(mTmp.cwiseAbs().maxCoeff() < dEpsilon);
    }

    //Compensators
    std::cout << "[3] Compensator Check\n";
    MNE_VERIFY(rawFirstInRaw.info.comps.size() == rawSecondInRaw.info.comps.size());

    for (std::int32_t i = 0; i < std::ssize(rawFirstInRaw.info.comps); ++i) {
        std::cout << "Compensator " << i << std::endl;
        MatrixXd mTmp = Eigen::Map<const Eigen::MatrixXd>(rawFirstInRaw.info.comps[i].data.data.data_handle(), static_cast<Eigen::Index>(rawFirstInRaw.info.comps[i].data.data.extent(0)), static_cast<Eigen::Index>(rawFirstInRaw.info.comps[i].data.data.extent(1))) - Eigen::Map<const Eigen::MatrixXd>(rawSecondInRaw.info.comps[i].data.data.data_handle(), static_cast<Eigen::Index>(rawSecondInRaw.info.comps[i].data.data.extent(0)), static_cast<Eigen::Index>(rawSecondInRaw.info.comps[i].data.data.extent(1)));
        MNE_VERIFY(mTmp.cwiseAbs().maxCoeff() < dEpsilon);
    }
}

//=============================================================================================================

void TestFiffRWR::tagsRewriteByteIdentical_data()
{
    mne::test::add_column<std::string>("path");
    // Every *.fif file under the test data, hidden files and directories left out
    const std::filesystem::path base = mne::path_from_utf8(testDataDir());
    std::vector<std::string> paths;
    for (auto it = std::filesystem::recursive_directory_iterator(base); it != std::filesystem::recursive_directory_iterator(); ++it) {
        if (mne::utf8_from_path(it->path().filename()).starts_with('.')) {
            it.disable_recursion_pending();
            continue;
        }
        if (it->is_regular_file() && it->path().extension() == ".fif")
            paths.push_back(mne::utf8_from_path(it->path()));
    }
    std::ranges::sort(paths);
    for (const std::string& path : paths)
        mne::test::new_row(std::filesystem::relative(mne::path_from_utf8(path), base).generic_string()) << path;
}

//=============================================================================================================

void TestFiffRWR::tagsRewriteByteIdentical()
{
    MNE_FETCH(std::string, path);

    const std::string original = readFile(mne::path_from_utf8(path));
    MNE_VERIFY(!original.empty());

    FIFFStream stream(mne::path_from_utf8(path));
    MNE_VERIFY(stream.open());
    MNE_VERIFY(!stream.dir().empty());

    // Every tag read and written again must reproduce the bytes in the file, header and payload
    for (const FIFFDirEntry& entry : stream.dir()) {
        // The stored directory ends with a sentinel entry
        if (entry.pos < 0)
            continue;
        const std::optional<FIFFTag> tag = stream.read_tag(entry.pos);
        MNE_VERIFY(tag);
        MNE_COMPARE(tag->kind, entry.kind);
        auto memory = std::make_unique<mne::MemoryByteStream>();
        const mne::MemoryByteStream& written = *memory;
        FIFFStream out(std::move(memory));
        out.write_tag(*tag, 0);
        const std::string expected = original.substr(static_cast<std::size_t>(entry.pos), 16 + static_cast<std::size_t>(entry.size));
        if (bytesOf(written) != expected)
            MNE_FAIL(std::format("tag kind {} type {} at {} differs", entry.kind, entry.type, entry.pos));
    }
    const FIFFDirEntry& first = stream.dirtree()->dir.front();
    const auto found = stream.dirtree()->find_tag(stream, first.kind);
    MNE_VERIFY(found);
    MNE_COMPARE(found->kind, first.kind);
    MNE_VERIFY(!stream.dirtree()->find_tag(stream, FIFF_MNE_ENV_COMMAND_LINE));
    stream.close();
}

//=============================================================================================================

void TestFiffRWR::readsASegmentStartingOnTheLastSampleOfABuffer()
{
    const std::string path = testDataDir() + "/MEG/sample/sample_audvis_trunc_raw.fif";
    const Raw raw = read_raw_fif(path).value();
    const std::vector<FIFFRawDir>& rawdir = fiff_raw_source(raw)->rawdir;
    MNE_VERIFY(rawdir.size() >= 2);
    const FIFFRawDir& buffer = rawdir[0];
    const fiff_int_t from = buffer.last;
    const fiff_int_t to = from + 3;

    mne::Matrix<double> wide, data;
    std::vector<double> times;
    MNE_VERIFY(raw.read_raw_segment(wide, times, buffer.first, to));
    const MatrixXd expected = Eigen::Map<const Eigen::MatrixXd>(wide.data_handle(), static_cast<Eigen::Index>(wide.extent(0)), static_cast<Eigen::Index>(wide.extent(1))).rightCols(to - from + 1);

    MNE_VERIFY(raw.read_raw_segment(data, times, from, to));
    MNE_VERIFY(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))) == expected);
}

//=============================================================================================================

void TestFiffRWR::readsRawByPathAndStream()
{
    // A path and a stream on bytes in memory give the same raw data
    const std::string path = testDataDir() + "/MEG/sample/sample_audvis_trunc_raw.fif";
    const Raw byPath = read_raw_fif(path).value();
    Expected<std::vector<std::byte>> fileBytes = mne::read_file_bytes(mne::path_from_utf8(path));
    MNE_VERIFY(fileBytes.has_value());
    MNE_VERIFY(fileBytes->size() == std::filesystem::file_size(mne::path_from_utf8(path)));
    const Raw inMemory = read_raw_fif(std::make_unique<mne::MemoryByteStream>(std::move(*fileBytes))).value();
    const fiff_int_t from = byPath.first_samp + 1000;
    const fiff_int_t to = from + 2 * static_cast<fiff_int_t>(byPath.info.sfreq);
    mne::Matrix<double> expected, data;
    std::vector<double> times;
    MNE_VERIFY(byPath.read_raw_segment(expected, times, from, to));
    MNE_VERIFY(byPath.read_raw_segment(data, times, from, to));
    MNE_VERIFY(data == expected);
    MNE_VERIFY(inMemory.read_raw_segment(data, times, from, to));
    MNE_VERIFY(data == expected);
    MNE_COMPARE(byPath.info.nchan, inMemory.info.nchan);

    MNE_VERIFY_THROWS_EXCEPTION(mne::Error, read_raw_fif(m_tempDir.file_path("missing_raw.fif")).value());
    MNE_COMPARE(read_raw_fif(m_tempDir.file_path("missing_raw.fif")).error().code, mne::ErrorCode::Io);
    MNE_COMPARE(read_raw_fif(path).value().last_samp, byPath.last_samp);
    MNE_COMPARE(read_raw_fif(std::unique_ptr<mne::ByteStream>()).error().code, mne::ErrorCode::Io);

    // Writing to a file and to bytes in memory gives the same bytes
    const std::string outPath = mne::utf8_from_path(m_tempDir.file_path("written_raw.fif"));
    std::vector<double> cals;
    auto toFile = FIFFStream::start_writing_raw(outPath, byPath.info, cals);
    MNE_VERIFY(toFile);
    toFile->write_raw_buffer(expected.view(), cals);
    toFile->finish_writing_raw();
    auto memory = std::make_unique<mne::MemoryByteStream>();
    const mne::MemoryByteStream& written = *memory;
    auto toMemory = FIFFStream::start_writing_raw(std::move(memory), byPath.info, cals);
    MNE_VERIFY(toMemory);
    toMemory->write_raw_buffer(expected.view(), cals);
    toMemory->finish_writing_raw();
    const std::string fileOut = readFile(mne::path_from_utf8(outPath));
    MNE_VERIFY(!fileOut.empty());
    MNE_COMPARE(stableBytes(fileOut), stableBytes(bytesOf(written)));
    MNE_VERIFY(!FIFFStream::start_writing_raw(std::unique_ptr<mne::ByteStream>(), byPath.info, cals));
    MNE_VERIFY(!FIFFStream::start_writing_raw(m_tempDir.file_path("no/dir/raw.fif"), byPath.info, cals));

    const std::string savedPath = mne::utf8_from_path(m_tempDir.file_path("saved_raw.fif"));
    MNE_VERIFY(write_raw_fif(savedPath, byPath, std::vector<int>(), 1, from, to));
    const Raw back = read_raw_fif(savedPath).value();
    MNE_VERIFY(back.read_raw_segment(data, times, from, to));
    MNE_VERIFY(mne::is_approx(data, expected, 1e-6));
}

//=============================================================================================================

void TestFiffRWR::readsFromAByteStream()
{
    // A stream on a file byte stream sees the same directory and tags as one on its path
    const std::string path = testDataDir() + "/MEG/sample/sample_audvis-cov.fif";
    FIFFStream byPath(mne::path_from_utf8(path));
    MNE_VERIFY(byPath.open());
    MNE_VERIFY(byPath.is_open());

    auto bytes = mne::FileByteStream::open(path, mne::FileByteStream::Mode::Read);
    MNE_VERIFY(bytes);
    FIFFStream stream(std::move(bytes));
    MNE_VERIFY(stream.open());
    MNE_COMPARE(stream.nent(), byPath.nent());
    MNE_COMPARE(stream.id().machid[0], byPath.id().machid[0]);

    for (int i = 0; i < stream.nent(); ++i) {
        const FIFFDirEntry& entry = stream.dir()[i];
        if (entry.pos < 0)
            continue;
        const std::optional<FIFFTag> tag = stream.read_tag(entry.pos);
        MNE_VERIFY(tag);
        const std::optional<FIFFTag> pathTag = byPath.read_tag(entry.pos);
        MNE_VERIFY(pathTag);
        MNE_COMPARE(tag->kind, pathTag->kind);
        MNE_VERIFY(std::ranges::equal(tag->bytes(), pathTag->bytes()));
    }

    Covariance cov;
    MNE_VERIFY(stream.read_cov(stream.dirtree(), FIFFV_MNE_NOISE_COV, cov));
    MNE_COMPARE(cov.dim, 366);
    byPath.close();
}

//=============================================================================================================

void TestFiffRWR::opensAndStartsFilesByPath()
{
    const std::string path = (testDataDir() + "/MEG/sample/all-trans.fif");
    auto in = FIFFStream::open(path);
    MNE_VERIFY(in);
    MNE_VERIFY(in->is_open());
    MNE_COMPARE(in->stream_name(), path);
    MNE_VERIFY(in->nent() > 0);
    const auto missing = FIFFStream::open(m_tempDir.file_path("missing.fif"));
    MNE_VERIFY(!missing);
    MNE_COMPARE(missing.error().code, mne::ErrorCode::Io);
    const std::filesystem::path text = m_tempDir.file_path("text.fif");
    {
        std::ofstream out(text);
        MNE_VERIFY(out.is_open());
        out << "not a FIFF file";
    }
    const auto notFiff = FIFFStream::open(text);
    MNE_VERIFY(!notFiff);
    MNE_COMPARE(notFiff.error().code, mne::ErrorCode::Format);
    MNE_VERIFY(std::string_view(notFiff.error().what()).contains("text.fif"));

    // The stream is a value: it moves out of the result and keeps reading.
    FIFFStream moved = std::move(*FIFFStream::open(path));
    MNE_COMPARE(moved.nent(), in->nent());

    // A closed stream reopens its file and still reads by the directory it read before
    const std::optional<FIFFTag> firstTag = in->read_tag(in->dir()[1].pos);
    MNE_VERIFY(firstTag);
    in->close();
    MNE_VERIFY(!in->is_open());
    MNE_VERIFY(in->reopen());
    MNE_VERIFY(in->is_open());
    const std::optional<FIFFTag> again = in->read_tag(in->dir()[1].pos);
    MNE_VERIFY(again);
    MNE_COMPARE(again->kind, firstTag->kind);
    MNE_VERIFY(std::ranges::equal(again->bytes(), firstTag->bytes()));
    MNE_VERIFY(in->reopen());

    // A file started by path is complete on disk once the stream is closed, before the stream goes away
    const std::string outPath = mne::utf8_from_path(m_tempDir.file_path("by-path.fif"));
    auto out = FIFFStream::start_file(outPath);
    MNE_VERIFY(out);
    for (const FIFFDirEntry& entry : in->dir()) {
        if (entry.kind != FIFF_COORD_TRANS)
            continue;
        if (const auto tag = in->read_tag(entry.pos))
            out->write_tag(*tag);
    }
    out->end_file();
    out->close();
    MNE_VERIFY(!out->is_open());
    auto back = FIFFStream::open(outPath);
    MNE_VERIFY(back);
    int transforms = 0;
    for (const FIFFDirEntry& entry : back->dir())
        transforms += entry.kind == FIFF_COORD_TRANS ? 1 : 0;
    MNE_VERIFY(transforms > 0);
    MNE_VERIFY(!FIFFStream::start_file(m_tempDir.file_path("no/dir/out.fif")));
}

//=============================================================================================================

void TestFiffRWR::readsDeviceFrames()
{
    // BabyMEG can carry the reverse transform. In head-to-device coordinates
    // this is a 90 degree rotation about Z followed by [20, -10, 30] mm.
    mne::Transform reverse;
    reverse.from = FIFFV_COORD_HEAD;
    reverse.to = FIFFV_COORD_DEVICE;
    reverse.trans = make_transform<float>({0, 1, 0}, {-1, 0, 0}, {0, 0, 1}, {0.02f, -0.01f, 0.03f});
    // Leave the cached inverse stale to ensure we invert the actual measurement transform.
    mne::Transform fit;
    fit.from = FIFFV_COORD_DEVICE;
    fit.to = FIFFV_COORD_HEAD;
    mne::matrix_view(fit.trans)[0, 3] = 0.3f;
    mne::matrix_view(fit.invtrans)[0, 3] = -0.3f;
    auto ctf = fit;
    ctf.from = FIFFV_MNE_COORD_CTF_HEAD;
    const auto writeExample = [&](const std::filesystem::path& path, const mne::Transform& measurement) {
        auto file = FIFFStream::start_file(path);
        if (!file) {
            return false;
        }
        file->start_block(FIFFB_MEAS);
        file->start_block(FIFFB_MEAS_INFO);
        file->start_block(FIFFB_HPI_RESULT);
        file->write_coord_trans(fit);
        file->write_coord_trans(ctf);
        auto later = fit;
        mne::matrix_view(later.trans)[0, 3] = 0.6f;
        mne::matrix_view(later.invtrans)[0, 3] = -0.6f;
        file->write_coord_trans(later);
        file->end_block(FIFFB_HPI_RESULT);
        file->write_coord_trans(measurement);
        const fiff_int_t count = 1;
        const float rate = 1000;
        file->write_int(FIFF_NCHAN, &count);
        file->write_float(FIFF_SFREQ, &rate);
        file->write_ch_info(rawFirstInRaw.info.chs.front());
        file->end_block(FIFFB_MEAS_INFO);
        file->start_block(FIFFB_RAW_DATA);
        const float samples[] = {1, 2, 3, 4};
        file->write_float(FIFF_DATA_BUFFER, samples, 4);
        file->end_block(FIFFB_RAW_DATA);
        file->end_block(FIFFB_MEAS);
        file->end_file();
        file->close();
        return true;
    };
    const auto path = m_tempDir.file_path("reversed_raw.fif");
    MNE_VERIFY(writeExample(path, reverse));
    auto raw = read_raw_fif(path);
    MNE_VERIFY(raw);
    const auto& device = raw->info.dev_head_t;
    MNE_COMPARE(device.from, FIFFV_COORD_DEVICE);
    MNE_COMPARE(device.to, FIFFV_COORD_HEAD);
    MNE_COMPARE((mne::matrix_view(device.trans)[0, 1]), 1.0f);
    MNE_COMPARE((mne::matrix_view(device.trans)[1, 0]), -1.0f);
    MNE_COMPARE((mne::matrix_view(device.trans)[0, 3]), 0.01f);
    MNE_COMPARE((mne::matrix_view(device.trans)[1, 3]), 0.02f);
    MNE_COMPARE((mne::matrix_view(device.trans)[2, 3]), -0.03f);
    MNE_VERIFY(device.invtrans == reverse.trans);
    MNE_VERIFY(raw->info.ctf_head_t.trans == ctf.trans);

    // Rewriting the original HPI block must not undo the current head placement.
    const auto copy = m_tempDir.file_path("reversed_copy_raw.fif");
    MNE_VERIFY(write_raw_fif(copy, *raw));
    const auto saved = read_raw_fif(copy);
    MNE_VERIFY(saved);
    MNE_VERIFY(saved->info.dev_head_t.trans == device.trans);
    MNE_VERIFY(saved->info.ctf_head_t.trans == ctf.trans);

    auto explicitCtf = ctf;
    mne::matrix_view(explicitCtf.trans)[0, 3] = 0.02f;
    mne::matrix_view(explicitCtf.invtrans)[0, 3] = -0.02f;
    const auto fallback = m_tempDir.file_path("fallback_raw.fif");
    MNE_VERIFY(writeExample(fallback, explicitCtf));
    const auto first = read_raw_fif(fallback);
    MNE_VERIFY(first);
    MNE_VERIFY(first->info.dev_head_t.trans == fit.trans);
    MNE_VERIFY(first->info.ctf_head_t.trans == explicitCtf.trans);

    for (const std::size_t column : {0, 1, 2, 3}) {
        mne::matrix_view(reverse.trans)[0, column] = 0.0f;
    }
    const auto invalid = m_tempDir.file_path("singular_raw.fif");
    MNE_VERIFY(writeExample(invalid, reverse));
    MNE_VERIFY(!read_raw_fif(invalid));
}

//=============================================================================================================

void TestFiffRWR::writersStable_data()
{
    mne::test::add_column<std::string>("writer");
    mne::test::add_column<std::uint64_t>("hash");
    mne::test::add_column<std::int64_t>("size");
    mne::test::add_column<bool>("layoutOnly");
    mne::test::new_row("raw") << "raw" << std::uint64_t(0x538acd11962edeacULL) << std::int64_t(12036856) << false;
    mne::test::new_row("evoked") << "evoked" << std::uint64_t(0x17b42ea6c0b36aa3ULL) << std::int64_t(2587427) << true;
    mne::test::new_row("covariance") << "cov" << std::uint64_t(0x698353a3817538d8ULL) << std::int64_t(546446) << false;
    mne::test::new_row("transform") << "trans" << std::uint64_t(0x9199331869f76d3eULL) << std::int64_t(212) << false;
    mne::test::new_row("digitizer") << "dig" << std::uint64_t(0xc59bdb7c1024cdc8ULL) << std::int64_t(5468) << false;
    mne::test::new_row("forward") << "fwd" << std::uint64_t(0x176c6bb765acd4afULL) << std::int64_t(55425088) << true;
    mne::test::new_row("measurement info") << "info" << std::uint64_t(0xdfdc70f0a813ad7cULL) << std::int64_t(53605) << false;
    mne::test::new_row("measurement info base") << "info-base" << std::uint64_t(0xd6aedd0c99f7f953ULL) << std::int64_t(42535) << false;
    mne::test::new_row("projectors") << "proj" << std::uint64_t(0xbc9768556b2fef88ULL) << std::int64_t(5645) << false;
    mne::test::new_row("ctf compensation") << "ctf-comp" << std::uint64_t(0x16fc963a65138333ULL) << std::int64_t(416) << false;
    mne::test::new_row("transform set") << "trans-set" << std::uint64_t(0x449b0ff7e89ecc01ULL) << std::int64_t(212) << false;
    mne::test::new_row("events") << "events" << std::uint64_t(0xa367ccc3bd1ccabcULL) << std::int64_t(448) << false;
    mne::test::new_row("annotations") << "annotations" << std::uint64_t(0xc43f4d2532e40900ULL) << std::int64_t(299) << false;
}

//=============================================================================================================

void TestFiffRWR::writersStable()
{
    MNE_FETCH(std::string, writer);
    MNE_FETCH(std::uint64_t, hash);
    MNE_FETCH(std::int64_t, size);
    MNE_FETCH(bool, layoutOnly);

    // Pins the bytes each writer produces for a fixture, so moving the stream layer cannot change the files
    std::string bytes;
    const std::string meg = testDataDir() + "/MEG/sample/";
    if (writer == "raw") {
        const Raw raw = read_raw_fif((meg + "sample_audvis_trunc_raw.fif")).value();
        const std::string path = mne::utf8_from_path(m_tempDir.file_path("stable-raw.fif"));
        MNE_VERIFY(write_raw_fif(path, raw));
        bytes = readFile(mne::path_from_utf8(path));
        MNE_VERIFY(!bytes.empty());
    } else if (writer == "evoked") {
        const EvokedSet evoked = read_evokeds(mne::path_from_utf8((meg + "sample_audvis-ave.fif"))).value();
        const std::string path = mne::utf8_from_path(m_tempDir.file_path("stable-ave.fif"));
        MNE_VERIFY(write_evokeds(mne::path_from_utf8(path), evoked));
        bytes = readFile(mne::path_from_utf8(path));
        MNE_VERIFY(!bytes.empty());
    } else if (writer == "cov") {
        const Covariance cov = read_cov((meg + "sample_audvis-cov.fif")).value();
        const std::string path = mne::utf8_from_path(m_tempDir.file_path("stable-cov.fif"));
        MNE_VERIFY(write_cov(path, cov));
        bytes = readFile(mne::path_from_utf8(path));
        MNE_VERIFY(!bytes.empty());
    } else if (writer == "trans") {
        const mne::Transform trans = read_trans((meg + "all-trans.fif")).value();
        const std::string path = mne::utf8_from_path(m_tempDir.file_path("stable-trans.fif"));
        MNE_VERIFY(write_trans(path, trans));
        bytes = readFile(mne::path_from_utf8(path));
        MNE_VERIFY(!bytes.empty());
    } else if (writer == "dig") {
        DigPointSet dig = read_dig_fif((meg + "sample_audvis_trunc_raw.fif")).value();
        MNE_VERIFY(dig.size() > 0);
        const std::string path = mne::utf8_from_path(m_tempDir.file_path("stable-dig.fif"));
        MNE_VERIFY(write_dig(path, dig));
        bytes = readFile(mne::path_from_utf8(path));
        MNE_VERIFY(!bytes.empty());
    } else if (writer == "info" || writer == "info-base" || writer == "proj" || writer == "ctf-comp" || writer == "trans-set" || writer == "annotations") {
        const Raw raw = read_raw_fif((meg + "sample_audvis_trunc_raw.fif")).value();
        auto memory = std::make_unique<mne::MemoryByteStream>();
        const mne::MemoryByteStream& written = *memory;
        auto stream = FIFFStream::start_file(std::move(memory));
        MNE_VERIFY(stream);
        if (writer == "info") {
            write_meas_info(*stream, raw.info);
        } else if (writer == "info-base") {
            // The file name is written as read, so the pinned bytes must not depend on where the checkout is
            Info info = raw.info;
            info.filename = "sample_audvis_trunc_raw.fif";
            stream->write_info_base(info);
        } else if (writer == "proj") {
            MNE_VERIFY(!raw.info.projs.empty());
            stream->write_proj(raw.info.projs);
        } else if (writer == "ctf-comp") {
            Compensation comp;
            comp.ctfkind = 3;
            comp.kind = 3;
            comp.save_calibrated = true;
            MatrixXd data(2, 3);
            data << 0.5, -1.25, 2.0, 1e-3, 3.5, -0.75;
            comp.data = NamedMatrix(2, 3, {"MEG 0111", "MEG 0112"}, {"REF 001", "REF 002", "REF 003"}, mne::to_matrix(mne::MatrixView<const double>(data.data(), static_cast<std::size_t>(data.rows()), static_cast<std::size_t>(data.cols()))));
            stream->write_ctf_comp({comp});
        } else if (writer == "trans-set") {
            TransformSet transforms;
            MNE_VERIFY(read_trans_chain((meg + "all-trans.fif"), transforms) > 0);
            write_trans_chain(*stream, transforms);
        } else {
            Annotations annotations;
            annotations.append(1.5, 0.25, "BAD_blink");
            annotations.append(3.0, 0.0, "stim", {"STI 014"});
            const fiff_int_t origTime[2] = {1038942070, 720100};
            stream->write_annotations(annotations, origTime);
        }
        stream->end_file();
        stream->close();
        bytes = bytesOf(written);
    } else if (writer == "events") {
        const Raw raw = read_raw_fif((meg + "sample_audvis_trunc_raw.fif")).value();
        const auto events = Events::find_events(raw);
        MNE_VERIFY(events && !events->empty());
        const std::string path = mne::utf8_from_path(m_tempDir.file_path("stable-eve.fif"));
        MNE_VERIFY(write_events_fif(path, *events));
        bytes = readFile(mne::path_from_utf8(path));
        MNE_VERIFY(!bytes.empty());
    } else if (writer == "fwd") {
        const mne::Forward fwd(mne::path_from_utf8((testDataDir() + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif")));
        const std::string path = mne::utf8_from_path(m_tempDir.file_path("stable-fwd.fif"));
        MNE_VERIFY(fwd.write(mne::path_from_utf8(path)));
        bytes = readFile(mne::path_from_utf8(path));
        MNE_VERIFY(!bytes.empty());
    }

    const std::string stable = stableBytes(bytes);
    MNE_VERIFY(!stable.empty());
    MNE_COMPARE(std::int64_t(stable.size()), size);
    MNE_COMPARE(std::uint64_t(fnv1a(layoutOnly ? tagLayout(stable) : stable)), hash);
}

//=============================================================================================================

void TestFiffRWR::textWritersStable_data()
{
    mne::test::add_column<std::string>("writer");
    mne::test::add_column<std::uint64_t>("hash");
    mne::test::add_column<std::int64_t>("size");
    mne::test::new_row("events ascii") << "events-ascii" << std::uint64_t(0x196810c87269c8c6ULL) << std::int64_t(650);
    mne::test::new_row("annotations json") << "annotations-json" << std::uint64_t(0x7f5e65282821e745ULL) << std::int64_t(502);
    mne::test::new_row("annotations csv") << "annotations-csv" << std::uint64_t(0xc0221950ea719975ULL) << std::int64_t(123);
    mne::test::new_row("annotations txt") << "annotations-txt" << std::uint64_t(0x49fb252ff4c2f259ULL) << std::int64_t(141);
}

//=============================================================================================================

void TestFiffRWR::textWritersStable()
{
    MNE_FETCH(std::string, writer);
    MNE_FETCH(std::uint64_t, hash);
    MNE_FETCH(std::int64_t, size);

    // Pins the text files the event and annotation writers produce, so moving them cannot change the files
    const std::string extension = writer == "annotations-json" ? ".json" : writer == "annotations-csv" ? ".csv"
                                                                                                       : ".txt";
    const std::string path = mne::utf8_from_path(m_tempDir.file_path("stable-" + writer + extension));
    if (writer == "events-ascii") {
        const Raw raw = read_raw_fif((testDataDir() + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();
        const auto events = Events::find_events(raw);
        MNE_VERIFY(events && !events->empty());
        MNE_VERIFY(write_events_ascii(path, *events, static_cast<float>(raw.info.sfreq)));
    } else {
        Annotations annotations;
        annotations.append(1.5, 0.25, "BAD_blink");
        annotations.append(3.0, 0.0, "stim", {"STI 014"});
        // The CSV needs a time origin: the measurement date of the MNE sample data
        const std::chrono::sys_time<std::chrono::microseconds> origin{std::chrono::seconds(1038942070) + std::chrono::microseconds(720100)};
        MNE_VERIFY(write_annotations(mne::path_from_utf8(path), TimedAnnotations{annotations, writer == "annotations-json" ? std::nullopt : std::optional(origin)}));
    }
    const std::string bytes = readFile(mne::path_from_utf8(path));
    MNE_VERIFY(!bytes.empty());
    MNE_COMPARE(std::int64_t(bytes.size()), size);
    MNE_COMPARE(std::uint64_t(fnv1a(bytes)), hash);
}

//=============================================================================================================

void TestFiffRWR::replacesBadChannelsInPlace()
{
    // A raw file with annotations after the data and no bad channels, as MNE Browse saves it
    const Raw source = read_raw_fif(testDataDir() + "/MEG/sample/sample_audvis_trunc_raw.fif").value();
    mne::Matrix<double> data;
    std::vector<double> times;
    MNE_VERIFY(source.read_raw_segment(data, times, source.first_samp, source.first_samp + 999));
    Info info = source.info;
    info.bads.clear();
    Annotations annotations;
    annotations.append(source.first_samp / static_cast<double>(info.sfreq) + 1.0, 0.5, "BAD_blink"); // from the measurement date, as raw.annotations
    const std::filesystem::path path = m_tempDir.file_path("bads_raw.fif");
    {
        std::vector<double> cals;
        auto stream = FIFFStream::start_writing_raw(path, info, cals);
        MNE_VERIFY(stream);
        stream->write_int(FIFF_FIRST_SAMPLE, &source.first_samp);
        stream->write_raw_buffer(data, cals);
        stream->end_block(FIFFB_RAW_DATA);
        stream->write_annotations(annotations, info.meas_date);
        stream->end_block(FIFFB_MEAS);
        stream->end_file();
        stream->close();
    }
    const std::string before = readFile(path);
    // The number of tags of the original that keep their bytes at their position (only links between tags may change),
    // or -1 if one does not
    const auto unchanged = [&](const std::string& after) -> int {
        FIFFStream original(m_tempDir.file_path("bads_original.fif"));
        if (!original.open()) {
            return -1;
        }
        int same = 0;
        for (const FIFFDirEntry& entry : original.dir()) {
            if (entry.kind < 0 || entry.kind == FIFF_DIR) {
                continue;
            }
            const auto at = static_cast<std::size_t>(entry.pos);
            const auto size = static_cast<std::size_t>(entry.size);
            if (at + 16 + size > after.size() || before.compare(at, 12, after, at, 12) != 0 || before.compare(at + 16, size, after, at + 16, size) != 0) {
                std::printf("tag %d at %d changed\n", entry.kind, entry.pos);
                return -1;
            }
            ++same;
        }
        return same;
    };
    {
        std::ofstream copy(m_tempDir.file_path("bads_original.fif"), std::ios::binary);
        copy << before;
    }

    // No bad-channel block yet: one is linked in before the end of the measurement info
    MNE_VERIFY(replace_bad_channels(path, {"MEG 0113"}).has_value());
    MNE_COMPARE(read_info(path).value().bads, (StringList{"MEG 0113"}));
    std::string after = readFile(path);
    MNE_VERIFY(after.size() < before.size() + 128);
    MNE_VERIFY(unchanged(after) > 300);
    // The annotations and the data are read as before
    TimedAnnotations kept = read_annotations(path).value();
    MNE_COMPARE(kept.size(), std::size_t{1});
    MNE_COMPARE(kept[0].description, std::string("BAD_blink"));
    const Raw reread = read_raw_fif(mne::utf8_from_path(path)).value();
    mne::Matrix<double> again;
    MNE_VERIFY(reread.read_raw_segment(again, times, reread.first_samp, reread.first_samp + 999));
    MNE_VERIFY(Eigen::Map<const Eigen::MatrixXd>((again - data).data_handle(), static_cast<Eigen::Index>((again - data).extent(0)), static_cast<Eigen::Index>((again - data).extent(1))).cwiseAbs().maxCoeff() <= 1e-6 * Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))).cwiseAbs().maxCoeff());
    MNE_COMPARE(reread.annotations.size(), std::size_t{1});

    // A block: its old list becomes free space, the new list is linked in after the block start
    MNE_VERIFY(replace_bad_channels(path, {"MEG 0113", "EEG 001"}).has_value());
    MNE_COMPARE(read_info(path).value().bads, (StringList{"MEG 0113", "EEG 001"}));
    MNE_VERIFY(replace_bad_channels(path, {}).has_value());
    MNE_VERIFY(read_info(path).value().bads.empty());
    after = readFile(path);
    MNE_VERIFY(unchanged(after) > 300);

    // An unknown channel leaves the file as it is
    MNE_COMPARE(replace_bad_channels(path, {"MEG 9999"}).error().code, mne::ErrorCode::InvalidArgument);
    MNE_COMPARE(readFile(path), after);
}

//=============================================================================================================

void TestFiffRWR::cleanupTestCase()
{
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestFiffRWR, MNE_TEST(compareData), MNE_TEST(compareTimes), MNE_TEST(compareInfo), MNE_TEST(readsDeviceFrames), MNE_TEST_DATA(tagsRewriteByteIdentical), MNE_TEST(readsFromAByteStream), MNE_TEST(opensAndStartsFilesByPath), MNE_TEST(readsRawByPathAndStream), MNE_TEST(replacesBadChannelsInPlace), MNE_TEST(readsASegmentStartingOnTheLastSampleOfABuffer), MNE_TEST_DATA(writersStable), MNE_TEST_DATA(textWritersStable))
