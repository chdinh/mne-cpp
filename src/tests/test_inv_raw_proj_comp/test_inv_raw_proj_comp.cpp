// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

//=============================================================================================================
// test_inv_raw_proj_comp.cpp — Tests for MNE raw data I/O, projections, and compensation
//
// Covers: FilteredRawReader (and its buffers), the projection items of the dipole fit, SSSInfo,
//         DipoleFitFilterSettings,
//         the measured values of the dipole fit (detail::EvokedValues)
//
// These tests exercise the complete raw-data pipeline from file opening through
// buffer loading, projection, compensation, filtering, and data extraction.
//=============================================================================================================

#include "../common/mne_test.h"

#include <functional>

#include <Eigen/Dense>

#include <mne/base/log.h>

#include <mne/io/io.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/core/raw.h>
#include <mne/core/evoked.h>
#include <mne/core/evoked_set.h>
#include <mne/core/covariance.h>
#include <mne/core/info.h>
#include <mne/core/channel_info.h>

#include <mne/channels/channel_selection.h>
#include <mne/inv/dipole_fit/detail/filtered_raw_reader.h>
#include <mne/inv/dipole_fit/detail/fit_projections.h>
#include <mne/core/projection.h>
#include <mne/inv/sss_info.h>
#include <mne/inv/dipole_fit/dipole_fit_filter_settings.h>
#include <mne/io/fiff/fiff_sparse_matrix.h>
#include <mne/inv/dipole_fit/detail/evoked_values.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/core/named_matrix.h>
#include <mne/inv/inverse_operator.h>
#include <mne/io/fiff/fiff_raw_io.h>

#include "../common/fiff_edit.h"
#include "../common/scoped_log_capture.h"
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>

#include <filesystem>
#include <format>
#include <string>
#include <cmath>
#include <algorithm>
#include <memory>

using namespace mne;
using namespace Eigen;

namespace
{

// The layout of a hand-made raw file for detail::FilteredRawReader::open_file
struct RawLayout
{
    bool measBlock = true;         // the raw block sits in a FIFFB_MEAS block
    bool measInfo = true;          // the FIFFB_MEAS block has a FIFFB_MEAS_INFO block
    bool sfreq = true;             // the measurement info lists the sampling frequency
    bool filters = false;          // the measurement info lists the high- and lowpass
    int scanNo = 2;                // scan number of the second channel
    int rawBlock = FIFFB_RAW_DATA; // block of the buffers; -1 for none
    int bufferType = FIFFT_FLOAT;  // FIFFT_FLOAT, FIFFT_INT or FIFFT_STRING; -1 for no buffer
};

constexpr int kRawNchan = 2;
constexpr int kRawNsamp = 10;
constexpr float kRawSfreq = 600.0f;

// Writes a two-channel raw file with one buffer of 10 samples
std::filesystem::path writeRaw(const mne::TemporaryDirectory& dir, const std::string& name, const RawLayout& layout)
{
    std::filesystem::path path = dir.file_path(name);
    auto stream = FIFFStream::start_file(path);
    if (!stream) {
        return {};
    }
    if (layout.measBlock) {
        stream->start_block(FIFFB_MEAS);
    }
    if (layout.measInfo) {
        stream->start_block(FIFFB_MEAS_INFO);
        stream->write_int(FIFF_NCHAN, &kRawNchan);
        if (layout.sfreq) {
            stream->write_float(FIFF_SFREQ, &kRawSfreq);
        }
        if (layout.filters) {
            const float highpass = 0.1f;
            const float lowpass = 172.0f;
            stream->write_float(FIFF_HIGHPASS, &highpass);
            stream->write_float(FIFF_LOWPASS, &lowpass);
        }
        for (int k = 0; k < kRawNchan; ++k) {
            ChannelInfo ch;
            ch.scanNo = k == 0 ? 1 : layout.scanNo;
            ch.logNo = k + 1;
            ch.kind = FIFFV_EEG_CH;
            ch.range = 1.0f;
            ch.cal = 1.0f;
            ch.unit = FIFF_UNIT_V;
            ch.ch_name = k == 0 ? "EEG 001" : "EEG 002";
            stream->write_ch_info(ch);
        }
        stream->end_block(FIFFB_MEAS_INFO);
    }
    if (layout.rawBlock >= 0) {
        stream->start_block(layout.rawBlock);
        if (layout.bufferType == FIFFT_FLOAT) {
            const VectorXf samples = VectorXf::LinSpaced(kRawNchan * kRawNsamp, 0.0f, 1.0f);
            stream->write_float(FIFF_DATA_BUFFER, samples.data(), static_cast<fiff_int_t>(samples.size()));
        } else if (layout.bufferType == FIFFT_INT) {
            const VectorXi samples = VectorXi::LinSpaced(kRawNchan * kRawNsamp, 0, kRawNchan * kRawNsamp - 1);
            stream->write_int(FIFF_DATA_BUFFER, samples.data(), static_cast<fiff_int_t>(samples.size()));
        } else if (layout.bufferType == FIFFT_STRING) {
            stream->write_string(FIFF_DATA_BUFFER, "not samples");
        }
        stream->end_block(layout.rawBlock);
    }
    if (layout.measBlock) {
        stream->end_block(FIFFB_MEAS);
    }
    stream->end_file();
    return path;
}

// The default layout with one change
RawLayout rawLayout(const std::function<void(RawLayout&)>& edit)
{
    RawLayout layout;
    edit(layout);
    return layout;
}

// Opens a raw file without filtering
std::unique_ptr<detail::FilteredRawReader> openRaw(const std::filesystem::path& path, int allowMaxshield)
{
    return std::unique_ptr<detail::FilteredRawReader>(detail::FilteredRawReader::open_file(path, 0, allowMaxshield, DipoleFitFilterSettings()));
}

// Writes a FIFFB_SSS_INFO block for an inside expansion of order 2 and an outside one of order 1
std::filesystem::path writeSss(const mne::TemporaryDirectory& dir, const std::string& name, int ncomp)
{
    std::filesystem::path path = dir.file_path(name);
    auto stream = FIFFStream::start_file(path);
    if (!stream) {
        return {};
    }
    const int job = 1;
    const int frame = FIFFV_COORD_HEAD;
    const float origin[3] = {0.0f, 0.0f, 0.04f};
    const int inOrder = 2;
    const int outOrder = 1;
    const int nmag = 306;
    // Inside: 3 + 5 components, three of them off; outside: 3 components
    const VectorXi comps = (VectorXi(11) << 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1).finished();
    stream->start_block(FIFFB_SSS_INFO);
    stream->write_int(FIFF_SSS_JOB, &job);
    stream->write_int(FIFF_SSS_FRAME, &frame);
    stream->write_float(FIFF_SSS_ORIGIN, origin, 3);
    stream->write_int(FIFF_SSS_ORD_IN, &inOrder);
    stream->write_int(FIFF_SSS_ORD_OUT, &outOrder);
    stream->write_int(FIFF_SSS_NMAG, &nmag);
    stream->write_int(FIFF_SSS_COMPONENTS, comps.data(), ncomp);
    stream->end_block(FIFFB_SSS_INFO);
    stream->end_file();
    return path;
}

} // namespace

//=============================================================================================================

class TestMneRawProjComp
{
private:
    std::string m_sTestDataPath;

    std::string rawPath() const
    {
        return m_sTestDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
    }
    std::string avePath() const
    {
        return m_sTestDataPath + "/MEG/sample/sample_audvis-ave.fif";
    }
    std::string covPath() const
    {
        return m_sTestDataPath + "/MEG/sample/sample_audvis-cov.fif";
    }

public:
    void initTestCase();
    void cleanupTestCase();

    // ── DipoleFitFilterSettings ──
    void filterDef_defaultConstruction();
    void filterDef_setAndReadFields();

    // ── detail::FilteredRawReader::Buffer ──
    void rawBufDef_defaultConstruction();

    // ── SSSInfo ──
    void sssData_defaultConstruction();
    void sssData_copyConstruction();
    void sssData_readFromRawFile();
    void sssData_printOutput();


    // ── Projection items of the dipole fit ──
    void fitProjections_readFromFile();
    void fitProjections_averageReference();

    // ── detail::FilteredRawReader on hand-made files ──
    void rawData_openWrittenFiles();
    void rawData_openRejects();

    // ── SSSInfo from written files ──
    void sssData_readWritten();

    // ── FilteredRawReader ──
    void rawData_defaultConstruction();
    void rawData_openFile();
    void rawData_members();
    void rawData_loadBuffer();
    void rawData_pickData();
    void rawData_setupFilterBufs();

    // ── detail::EvokedValues ──
    void evokedValues_valuesAtTime();
    void evokedValues_valuesFromChannelData();
    void evokedValues_pick();
    void evokedValues_adjustBaseline();
};

//=============================================================================================================

void TestMneRawProjComp::initTestCase()
{
    m_sTestDataPath = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(rawPath())),
                std::format("Test data not found: {}", rawPath()));
}

void TestMneRawProjComp::cleanupTestCase()
{
}

//=============================================================================================================
// DipoleFitFilterSettings tests
//=============================================================================================================

void TestMneRawProjComp::filterDef_defaultConstruction()
{
    DipoleFitFilterSettings def;
    MNE_COMPARE(def.filter_on, false);
    MNE_COMPARE(def.size, 0);
    MNE_COMPARE(def.taper_size, 0);
    MNE_VERIFY(mne::test::fuzzy_is_null(def.highpass));
    MNE_VERIFY(mne::test::fuzzy_is_null(def.lowpass));
    MNE_VERIFY(mne::test::fuzzy_is_null(def.highpass_width));
    MNE_VERIFY(mne::test::fuzzy_is_null(def.lowpass_width));
    MNE_VERIFY(mne::test::fuzzy_is_null(def.eog_highpass));
    MNE_VERIFY(mne::test::fuzzy_is_null(def.eog_lowpass));
}

void TestMneRawProjComp::filterDef_setAndReadFields()
{
    DipoleFitFilterSettings def;
    def.filter_on = true;
    def.size = 4096;
    def.taper_size = 256;
    def.highpass = 0.1f;
    def.highpass_width = 0.05f;
    def.lowpass = 40.0f;
    def.lowpass_width = 5.0f;
    def.eog_highpass = 1.0f;
    def.eog_lowpass = 10.0f;
    MNE_COMPARE(def.filter_on, true);
    MNE_COMPARE(def.size, 4096);
    MNE_COMPARE(def.taper_size, 256);
    MNE_VERIFY(std::abs(def.highpass - 0.1f) < 1e-6);
    MNE_VERIFY(std::abs(def.lowpass - 40.0f) < 1e-6);
    MNE_VERIFY(std::abs(def.eog_highpass - 1.0f) < 1e-6);
    MNE_VERIFY(std::abs(def.eog_lowpass - 10.0f) < 1e-6);
}

//=============================================================================================================
// detail::FilteredRawReader::Buffer tests
//=============================================================================================================

void TestMneRawProjComp::rawBufDef_defaultConstruction()
{
    detail::FilteredRawReader::Buffer buf;
    MNE_COMPARE(buf.ns, 0);
    MNE_COMPARE(buf.nchan, 0);
    MNE_COMPARE(buf.is_skip, 0);
    MNE_VERIFY(buf.vals.size() == 0); // not loaded yet
}

//=============================================================================================================
// SSSInfo tests
//=============================================================================================================

void TestMneRawProjComp::sssData_defaultConstruction()
{
    SSSInfo sss;
    MNE_COMPARE(sss.job, 0);
    MNE_COMPARE(sss.coord_frame, 0);
    MNE_COMPARE(sss.nchan, 0);
    MNE_COMPARE(sss.in_order, 0);
    MNE_COMPARE(sss.out_order, 0);
}

void TestMneRawProjComp::sssData_copyConstruction()
{
    SSSInfo orig;
    orig.job = 42;
    orig.coord_frame = FIFFV_COORD_HEAD;
    orig.nchan = 306;
    orig.in_order = 8;
    orig.out_order = 3;
    orig.in_nuse = 80;
    orig.out_nuse = 15;
    orig.comp_info.resize(3);
    orig.comp_info << 1, 2, 3;

    SSSInfo copy(orig);
    MNE_COMPARE(copy.job, 42);
    MNE_COMPARE(copy.coord_frame, (int)FIFFV_COORD_HEAD);
    MNE_COMPARE(copy.nchan, 306);
    MNE_COMPARE(copy.in_order, 8);
    MNE_COMPARE(copy.out_order, 3);
    MNE_COMPARE(copy.in_nuse, 80);
    MNE_COMPARE(copy.out_nuse, 15);
    MNE_COMPARE(copy.comp_info.size(), (Index)3);
}

void TestMneRawProjComp::sssData_readFromRawFile()
{
    // SSS data may or may not be present in the test file
    auto sss = SSSInfo::read(rawPath());
    // The test file is from Elekta Neuromag, should have SSS info
    // If NULL, that's also a valid result (no SSS data)
    if (sss) {
        MNE_VERIFY(sss->nchan >= 0);
        MNE_VERIFY(sss->coord_frame >= 0);
    }
}

void TestMneRawProjComp::sssData_printOutput()
{
    SSSInfo sss;
    sss.job = 1;
    sss.coord_frame = FIFFV_COORD_HEAD;
    sss.nchan = 306;
    sss.in_order = 2;
    sss.out_order = 1;
    // comp_info must match total expansion components: in_order=2 → 3+5=8, out_order=1 → 3
    sss.comp_info = VectorXi::Ones(11);
    sss.origin[0] = 0.0123f;
    sss.origin[1] = -0.0045f;
    sss.origin[2] = 0.04f;
    sss.in_nuse = 8;
    sss.out_nuse = 3;

    std::ostringstream out;
    sss.print(out);
    // MNE-C mne_print_sss_data
    MNE_COMPARE(out.str(), std::string("job         : 1\ncoord frame : head\norigin      :   12.3   -4.5   40.0 mm\nin order    : 2\nout order   : 1\nnchan       : 306\nncomp       : 11\nin nuse     : 8\nout nuse    : 3\ncomps       : 111;11111//111\n"));
}

//=============================================================================================================
// Projection items of the dipole fit
//=============================================================================================================

void TestMneRawProjComp::fitProjections_readFromFile()
{
    Raw rawData = read_raw_fif(rawPath()).value();

    // The Neuromag recording holds SSP projectors; the dipole fit switches them on
    auto projs = detail::read_fit_projections({rawPath()}, rawData.info.chs);
    MNE_VERIFY(projs);
    MNE_VERIFY(!projs->empty());
    MNE_VERIFY(std::ranges::all_of(*projs, [](const Projection& p) { return p.active; }));
    MNE_VERIFY(detail::report_projections(*projs, "Test").starts_with("Test# 1 : "));

    mne::Matrix<double> proj;
    MNE_VERIFY(Projection::make_projector(*projs, rawData.info.ch_names, proj) > 0);
}

void TestMneRawProjComp::fitProjections_averageReference()
{
    std::vector<ChannelInfo> chs(3);
    for (int k = 0; k < 3; ++k) {
        chs[k].ch_name = "EEG 00" + std::to_string(k + 1);
        chs[k].kind = FIFFV_EEG_CH;
    }
    const auto avref = detail::average_eeg_reference(chs);
    MNE_VERIFY(avref);

    mne::Matrix<double> proj;
    MNE_COMPARE(Projection::make_projector({*avref}, {"EEG 001", "EEG 002", "EEG 003"}, proj), 1);

    // After average reference projection the mean should be ~0
    const VectorXd projected = Eigen::Map<const Eigen::MatrixXd>(proj.data_handle(), static_cast<Eigen::Index>(proj.extent(0)), static_cast<Eigen::Index>(proj.extent(1))) * Eigen::Vector3d(3.0, 6.0, 9.0);
    MNE_VERIFY2(std::abs(projected.mean()) < 1e-5, std::format("Mean after projection: {}", projected.mean()));
}

void TestMneRawProjComp::rawData_openWrittenFiles()
{
    mne::TemporaryDirectory dir;

    // The measurement info is the data model's; the buffer size comes from the first buffer
    const auto plain = openRaw(writeRaw(dir, "plain_raw.fif", {}), 0);
    MNE_VERIFY(plain);
    MNE_COMPARE(plain->info.nchan, kRawNchan);
    MNE_COMPARE(plain->info.sfreq, kRawSfreq);
    MNE_COMPARE(plain->buf_size, kRawNsamp);
    MNE_COMPARE(plain->nsamp, kRawNsamp);
    MNE_COMPARE(plain->info.chs[1].ch_name, std::string("EEG 002"));
    MNE_COMPARE(plain->ch_names, (StringList{"EEG 001", "EEG 002"}));
    MNE_VERIFY(!plain->maxshield_data);

    // The filter tags are taken when present
    const auto filtered = openRaw(writeRaw(dir, "filtered_raw.fif", rawLayout([](RawLayout& l) { l.filters = true; })), 0);
    MNE_VERIFY(filtered);
    MNE_COMPARE(filtered->info.highpass, 0.1f);
    MNE_COMPARE(filtered->info.lowpass, 172.0f);

    // Continuous-data blocks and integer buffers
    const auto continuous = openRaw(writeRaw(dir, "continuous_raw.fif", rawLayout([](RawLayout& l) { l.rawBlock = FIFFB_CONTINUOUS_DATA; l.bufferType = FIFFT_INT; })), 0);
    MNE_VERIFY(continuous);
    MNE_COMPARE(continuous->buf_size, kRawNsamp);

    // MaxShield data only when allowed
    const auto maxshield = openRaw(writeRaw(dir, "maxshield_raw.fif", rawLayout([](RawLayout& l) { l.rawBlock = FIFFB_SMSH_RAW_DATA; })), 1);
    MNE_VERIFY(maxshield);
    MNE_VERIFY(maxshield->maxshield_data);
    MNE_COMPARE(maxshield->buf_size, kRawNsamp);
}

//=============================================================================================================

void TestMneRawProjComp::rawData_openRejects()
{
    mne::TemporaryDirectory dir;
    ScopedLogCapture capture;
    int count = 0;
    const auto rejected = [&](const std::function<void(RawLayout&)>& edit, int allowMaxshield, const char* message) {
        const auto path = writeRaw(dir, std::format("broken{}_raw.fif", count++), rawLayout(edit));
        return !openRaw(path, allowMaxshield) && capture.contains(Log::Level::Critical, message);
    };

    // No raw data: none at all, or only MaxShield data that is not allowed
    MNE_VERIFY2(rejected([](RawLayout& l) { l.rawBlock = -1; }, 0, "No raw data in this file."), capture.dump().c_str());
    MNE_VERIFY2(rejected([](RawLayout& l) { l.rawBlock = -1; }, 1, "No raw data in this file."), capture.dump().c_str());
    MNE_COMPARE(capture.count(Log::Level::Critical, "No raw data in this file."), 2);
    MNE_VERIFY(rejected([](RawLayout& l) { l.rawBlock = FIFFB_SMSH_RAW_DATA; }, 0, "No raw data in this file."));
    MNE_COMPARE(capture.count(Log::Level::Critical, "No raw data in this file."), 3);

    // Raw data without the measurement information around it
    MNE_VERIFY2(rejected([](RawLayout& l) { l.measBlock = false; l.measInfo = false; }, 0, "Meas. info not found!"), capture.dump().c_str());
    MNE_VERIFY2(rejected([](RawLayout& l) { l.measInfo = false; }, 0, "Meas. info not found!"), capture.dump().c_str());

    // Buffers MNE-C cannot read, or none
    MNE_VERIFY2(rejected([](RawLayout& l) { l.bufferType = FIFFT_STRING; }, 0, "We are not prepared to handle raw data type: 10"), capture.dump().c_str());
    MNE_VERIFY2(rejected([](RawLayout& l) { l.bufferType = -1; }, 0, "No raw data buffers available."), capture.dump().c_str());
}

//=============================================================================================================

void TestMneRawProjComp::sssData_readWritten()
{
    mne::TemporaryDirectory dir;
    const auto valid = writeSss(dir, "sss.fif", 11);
    const auto sss = SSSInfo::read(valid);
    MNE_VERIFY(sss);
    MNE_COMPARE(sss->job, 1);
    MNE_COMPARE(sss->coord_frame, FIFFV_COORD_HEAD);
    MNE_COMPARE(sss->origin[2], 0.04f);
    MNE_COMPARE(sss->nchan, 306);
    // Five of the eight inside components are on; the outside ones count regardless
    MNE_COMPARE(sss->in_nuse, 5);
    MNE_COMPARE(sss->out_nuse, 3);

    // Every tag is required
    for (const int kind : {FIFF_SSS_JOB, FIFF_SSS_FRAME, FIFF_SSS_ORIGIN, FIFF_SSS_ORD_IN, FIFF_SSS_ORD_OUT, FIFF_SSS_NMAG, FIFF_SSS_COMPONENTS}) {
        const std::filesystem::path broken = dir.file_path(std::format("sss-{}.fif", kind));
        MNE_VERIFY(copyFiffWithout(valid, broken, [kind](int block, int tag) { return block == FIFFB_SSS_INFO && tag == kind; }));
        MNE_VERIFY(!SSSInfo::read(broken));
    }

    // The component list must fit the expansion orders: 2 * (2 + 2) + 1 * (2 + 1) = 11
    ScopedLogCapture capture;
    MNE_VERIFY(!SSSInfo::read(writeSss(dir, "short.fif", 10)));
    MNE_VERIFY(capture.contains(Log::Level::Critical, "Number of SSS components does not match the expansion orders"));

    // An unknown coordinate frame is reported as such
    SSSInfo odd(*sss);
    odd.coord_frame = 4711;
    std::ostringstream out;
    odd.print(out);
    MNE_VERIFY2(out.str().find("unknown") != std::string::npos, out.str().c_str());
}

//=============================================================================================================
// detail::FilteredRawReader tests
//=============================================================================================================

void TestMneRawProjComp::rawData_defaultConstruction()
{
    detail::FilteredRawReader raw;
    MNE_COMPARE(raw.nsamp, 0);
    MNE_VERIFY(raw.badlist.empty());
    MNE_VERIFY(raw.filename.empty());
    MNE_VERIFY(raw.info.chs.empty());
    MNE_COMPARE(raw.proj.size(), Eigen::Index{0});
    MNE_VERIFY(!raw.filter);
    MNE_VERIFY(raw.bufs.empty());
}

void TestMneRawProjComp::rawData_openFile()
{
    DipoleFitFilterSettings filter;
    std::unique_ptr<detail::FilteredRawReader> raw(
        detail::FilteredRawReader::open_file(rawPath(), 0, 0, filter));
    MNE_VERIFY(raw != nullptr);
    MNE_VERIFY(raw->nsamp > 0);
    MNE_VERIFY(!raw->info.chs.empty());
    MNE_VERIFY(raw->info.nchan > 0);
    MNE_VERIFY(!raw->bufs.empty());
    MNE_VERIFY(!raw->ch_names.empty());
}

void TestMneRawProjComp::rawData_members()
{
    DipoleFitFilterSettings filter;
    std::unique_ptr<detail::FilteredRawReader> raw(
        detail::FilteredRawReader::open_file(rawPath(), 0, 0, filter));
    MNE_VERIFY(raw != nullptr);

    // Verify file-level metadata
    MNE_VERIFY(!raw->filename.empty());
    MNE_VERIFY(raw->stream != nullptr);
    MNE_VERIFY(raw->first_samp >= 0);
    MNE_VERIFY(raw->nsamp > 0);

    // Channel info should be populated
    MNE_VERIFY(static_cast<int>(raw->ch_names.size()) == raw->info.nchan);

    // SSS and projection may or may not be present
    if (raw->sss) {
        MNE_VERIFY(raw->sss->nchan >= 0);
    }
}

void TestMneRawProjComp::rawData_loadBuffer()
{
    DipoleFitFilterSettings filter;
    std::unique_ptr<detail::FilteredRawReader> raw(
        detail::FilteredRawReader::open_file(rawPath(), 0, 0, filter));
    MNE_VERIFY(raw != nullptr);
    MNE_VERIFY(!raw->bufs.empty());

    // Load first buffer
    int result = raw->load_one_buffer(&raw->bufs[0]);
    MNE_COMPARE(result, 0); // OK = 0
    // After loading, the buffer should have data
    MNE_VERIFY(raw->bufs[0].vals.size() > 0);
}

void TestMneRawProjComp::rawData_pickData()
{
    DipoleFitFilterSettings filter;
    std::unique_ptr<detail::FilteredRawReader> raw(
        detail::FilteredRawReader::open_file(rawPath(), 0, 0, filter));
    MNE_VERIFY(raw != nullptr);

    // The first 3 channels
    const Eigen::VectorXi sel = detail::FilteredRawReader::match_channels(ChannelSelection{"first", {raw->ch_names[0], raw->ch_names[1], raw->ch_names[2]}}, raw->info.chs);
    MNE_COMPARE(sel, Eigen::Vector3i(0, 1, 2));

    detail::FilteredRawReader::RowMajorMatrixXf picked(sel.size(), 100);
    MNE_COMPARE(raw->pick_data(&sel, raw->first_samp, picked), 0);
    // Real data, not all zeros
    MNE_VERIFY((picked.array() != 0.0f).any());
}

void TestMneRawProjComp::rawData_setupFilterBufs()
{
    DipoleFitFilterSettings filter;
    filter.filter_on = true;
    filter.size = 2048;
    filter.taper_size = 128;
    filter.highpass = 1.0f;
    filter.lowpass = 40.0f;
    filter.highpass_width = 0.5f;
    filter.lowpass_width = 5.0f;

    std::unique_ptr<detail::FilteredRawReader> raw(
        detail::FilteredRawReader::open_file(rawPath(), 0, 0, filter));
    MNE_VERIFY(raw != nullptr);

    // setup_filter_bufs should have been called during open
    if (raw->filter && raw->filter->filter_on) {
        MNE_VERIFY(!raw->filt_bufs.empty());
    }
}

//=============================================================================================================
// detail::EvokedValues tests
//=============================================================================================================

void TestMneRawProjComp::evokedValues_valuesAtTime()
{
    detail::EvokedValues ds;
    ds.np = 100;
    ds.nave = 1;
    ds.tmin = 0.0f;
    ds.tstep = 0.01f; // 100 Hz

    int nch = 3;
    ds.data.resize(ds.np, nch);
    // Fill with known pattern: channel i at time t has value = i * t
    for (int t = 0; t < ds.np; t++) {
        for (int c = 0; c < nch; c++) {
            ds.data(t, c) = static_cast<float>(c) * (ds.tmin + t * ds.tstep);
        }
    }

    Eigen::VectorXf values(nch);
    // Get values at time = 0.5s (sample index 50)
    int result = ds.values_at_time(0.5f, 0.0f, false, values);
    MNE_COMPARE(result, 0);

    // At t=0.5: ch0=0, ch1=0.5, ch2=1.0
    MNE_VERIFY(std::abs(values[0] - 0.0f) < 0.01f);
    MNE_VERIFY(std::abs(values[1] - 0.5f) < 0.01f);
    MNE_VERIFY(std::abs(values[2] - 1.0f) < 0.01f);
}

void TestMneRawProjComp::evokedValues_valuesFromChannelData()
{
    int nch = 2;
    int nsamp = 200;
    float tmin = -0.1f;
    float sfreq = 1000.0f;

    // Constant per channel
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> data(nch, nsamp);
    data.row(0).setConstant(100.0f);
    data.row(1).setConstant(200.0f);

    Eigen::VectorXf values(nch);
    MNE_COMPARE(detail::EvokedValues::values_from_channel_data(0.0f, 0.0f, data, tmin, sfreq, false, values), 0);
    MNE_VERIFY(std::abs(values[0] - 100.0f) < 1.0f);
    MNE_VERIFY(std::abs(values[1] - 200.0f) < 1.0f);
}

void TestMneRawProjComp::evokedValues_pick()
{
    const Evoked evoked = read_evoked(avePath(), 0, {}, false).value();

    // Without names, all MEG and EEG channels in file order, as floats
    const auto all = detail::EvokedValues::pick(evoked, {});
    MNE_VERIFY(all);
    MNE_COMPARE(all->np, evoked.last - evoked.first + 1);
    MNE_COMPARE(all->nave, evoked.nave);
    MNE_COMPARE(all->tmin, static_cast<float>(evoked.first) / static_cast<float>(evoked.info.sfreq));
    MNE_COMPARE(all->data.col(0), Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).row(0).transpose().cast<float>());

    // Named channels in the order asked for; a missing one is refused
    const StringList names{evoked.info.ch_names[2], evoked.info.ch_names[0]};
    const auto two = detail::EvokedValues::pick(evoked, names);
    MNE_VERIFY(two);
    MNE_COMPARE(two->data.cols(), Index(2));
    MNE_COMPARE(two->data.col(0), Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).row(2).transpose().cast<float>());
    ScopedLogCapture capture;
    MNE_VERIFY(!detail::EvokedValues::pick(evoked, StringList{"MISSING"}));
    MNE_VERIFY(capture.contains(Log::Level::Critical, "first missing: MISSING"));
}

void TestMneRawProjComp::evokedValues_adjustBaseline()
{
    Evoked evoked = read_evoked(avePath(), 0, {}, false).value();
    const MatrixXd before = Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1)));
    detail::adjust_baseline(evoked, -0.2f, 0.0f);

    // The pre-stimulus mean is gone; each channel moved by a constant; the data are floats
    const int b2 = -evoked.first; // the samples before 0 s
    MNE_VERIFY(b2 > 1);
    for (const Index c : {Index(0), Index(100), static_cast<Eigen::Index>(evoked.data.extent(0)) - 1}) {
        MNE_VERIFY(std::abs(Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).row(c).head(b2).mean()) <= 1e-5 * before.row(c).cwiseAbs().maxCoeff());
        const ArrayXd shift = (before.row(c) - Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).row(c)).array();
        MNE_VERIFY((shift - shift(0)).abs().maxCoeff() <= 1e-6 * before.row(c).cwiseAbs().maxCoeff());
        MNE_VERIFY((Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).row(c).cast<float>().cast<double>().array() == Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).row(c).array()).all());
    }
}

//=============================================================================================================

MNE_TEST_MAIN(TestMneRawProjComp, MNE_TEST(filterDef_defaultConstruction), MNE_TEST(filterDef_setAndReadFields), MNE_TEST(rawBufDef_defaultConstruction), MNE_TEST(sssData_defaultConstruction), MNE_TEST(sssData_copyConstruction), MNE_TEST(sssData_readFromRawFile), MNE_TEST(sssData_printOutput), MNE_TEST(fitProjections_readFromFile), MNE_TEST(fitProjections_averageReference), MNE_TEST(rawData_openWrittenFiles), MNE_TEST(rawData_openRejects), MNE_TEST(sssData_readWritten), MNE_TEST(rawData_defaultConstruction), MNE_TEST(rawData_openFile), MNE_TEST(rawData_members), MNE_TEST(rawData_loadBuffer), MNE_TEST(rawData_pickData), MNE_TEST(rawData_setupFilterBufs), MNE_TEST(evokedValues_valuesAtTime), MNE_TEST(evokedValues_valuesFromChannelData), MNE_TEST(evokedValues_pick), MNE_TEST(evokedValues_adjustBaseline))


#include <vector>
#include <utility>
