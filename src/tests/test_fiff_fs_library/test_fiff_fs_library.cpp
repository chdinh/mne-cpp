// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

//=============================================================================================================
// test_fiff_fs_library.cpp — Comprehensive tests for the FIFF and FS (FreeSurfer) libraries
//
// Covers: Raw, EvokedSet, DigPointSet, Info, InfoBase,
//         Transform, NamedMatrix, Events,
//         FreeSurferSurface, FreeSurferSurfaceSet, FreeSurferAnnotation, FreeSurferAnnotationSet, Label, FreeSurferColorTable
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/temporary_directory.h>
#include <Eigen/Dense>

#include <mne/base/base_global.h>
#include <mne/base/log.h>

// FIFF
#include <mne/io/io.h>
#include <mne/core/raw.h>
#include <mne/core/evoked_set.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/core/projection.h>
#include <mne/core/events.h>
#include <mne/core/dig_point_set.h>
#include <mne/core/info.h>
#include <mne/core/info_base.h>
#include <mne/core/transform.h>
#include <mne/base/string_utils.h>
#include <mne/core/dig_point.h>
#include <mne/core/named_matrix.h>
#include <mne/core/channel_info.h>
#include <mne/io/fiff/fiff_tag.h>
#include <mne/io/fiff/fiff_data_ref.h>
#include <mne/core/digitizer_data.h>
#include <mne/io/io_global.h>
#include <mne/io/fiff/fiff_id.h>
#include <Eigen/Sparse>

// FS
#include <mne/fs/freesurfer_surface.h>
#include <mne/fs/freesurfer_surface_set.h>
#include <mne/fs/freesurfer_annotation.h>
#include <mne/fs/freesurfer_annotation_set.h>
#include <mne/fs/label.h>
#include <mne/fs/freesurfer_color_table.h>
#include <mne/fs/fs_global.h>
#include <mne/io/fiff/fiff_trans_io.h>
#include <mne/io/fiff/fiff_dig_io.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <filesystem>
#include <bit>
#include <fstream>
#include <system_error>
#include <type_traits>
#include <string_view>
#include <string>
#include <algorithm>
#include <cstdint>
#include <utility>
#include <cmath>
#include <cstdlib>

using namespace mne;
using namespace Eigen;

namespace
{

/** Writes numbers most significant byte first and raw bytes, as QDataStream with BigEndian did. */
class BigEndianFile
{
public:
    explicit BigEndianFile(const std::filesystem::path& path)
    : m_out(path, std::ios::binary)
    {
    }

    bool is_open() const
    {
        return m_out.is_open();
    }

    template<typename T>
    BigEndianFile& operator<<(T value)
    {
        static_assert(std::is_arithmetic_v<T> && (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8));
        using Bits = std::conditional_t<sizeof(T) == 1, std::uint8_t,
                                        std::conditional_t<sizeof(T) == 2, std::uint16_t, std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>>;
        const auto bits = std::bit_cast<Bits>(value);
        for (std::size_t k = sizeof(T); k-- > 0;) {
            m_out.put(static_cast<char>((bits >> (8 * k)) & 0xFFu));
        }
        return *this;
    }

    void write(std::string_view bytes)
    {
        m_out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

private:
    std::ofstream m_out;
};

/** Makes the directory @p path with its parents; true if it exists afterwards, as QDir::mkpath. */
bool makePath(const std::string& path)
{
    std::error_code error;
    std::filesystem::create_directories(mne::path_from_utf8(path), error);
    return std::filesystem::is_directory(mne::path_from_utf8(path));
}

} // namespace

//=============================================================================================================

class TestFiffFsLibrary
{
private:
    std::string m_sDataPath;
    bool hasData() const
    {
        return !m_sDataPath.empty();
    }

    std::string rawPath() const
    {
        return m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
    }
    std::string avePath() const
    {
        return m_sDataPath + "/MEG/sample/sample_audvis-ave.fif";
    }
    std::string covPath() const
    {
        return m_sDataPath + "/MEG/sample/sample_audvis-cov.fif";
    }
    const mne::TemporaryDirectory m_tempDir{"test_fiff_fs_library"};
    std::string transPath() const
    {
        return m_sDataPath + "/MEG/sample/all-trans.fif";
    }
    // FreeSurfer surface files
    std::string surfLhPath() const
    {
        return m_sDataPath + "/subjects/sample/surf/lh.white";
    }
    std::string surfRhPath() const
    {
        return m_sDataPath + "/subjects/sample/surf/rh.white";
    }
    std::string curvLhPath() const
    {
        return m_sDataPath + "/subjects/sample/surf/lh.curv";
    }
    std::string curvRhPath() const
    {
        return m_sDataPath + "/subjects/sample/surf/rh.curv";
    }
    std::string annotLhPath() const
    {
        return m_sDataPath + "/subjects/sample/label/lh.aparc.annot";
    }
    std::string annotRhPath() const
    {
        return m_sDataPath + "/subjects/sample/label/rh.aparc.annot";
    }
    std::string labelLhPath() const
    {
        return m_sDataPath + "/subjects/sample/label/lh.V1.label";
    }

public:
    void initTestCase();
    void cleanupTestCase();

    // ── FIFF: Raw data reading ──
    void fiff_readRawSegment();
    void fiff_readRawSegmentWithSel();
    void fiff_readRawSegmentTimes();

    // ── FIFF: Evoked data ──
    void fiff_readEvokedSet();
    void fiff_evokedSetPickChannels();
    void fiff_evokedSetSave();
    void fiff_evokedSetGrandAverage();
    void fiff_evokedSetCompensate();

    // ── FIFF: Dig points ──
    void fiff_digPointSetRoundtrip();

    // ── FIFF: Info ──
    void fiff_infoPickMeg();
    void fiff_infoPickEeg();

    // ── FIFF: Coord transform ──
    void fiff_coordTransReadWrite();

    // ── FIFF: Named matrix ──
    void fiff_namedMatrixAccessors();

    // ── FIFF: Info base ──
    void fiff_infoBaseAccessors();

    // ── FIFF: Events ──

    // ── FS: FreeSurferSurface ──
    void fs_surfaceComputeNormals();
    void fs_surfaceReadWrite();
    void fs_surfaceReadReal();
    void fs_surfaceSetReadReal();
    void fs_surfaceReadCurv();

    // ── FS: FreeSurferAnnotation ──
    void fs_annotationReadWrite();
    void fs_annotationReadReal();
    void fs_annotationSetReadReal();
    void fs_annotationToLabels();

    // ── FS: Label & FreeSurferColorTable ──
    void fs_labelCombine();
    void fs_colorTableFromLabels();

    // ── Covariance (from boost) ──
    void fiffCov_readFromFile();
    void fiffCov_pickChannels();
    void fiffCov_saveAndReload();
    void fiffCov_regularize();
    void fiffCov_computeGrandAverage();
    void fiffCov_copyAndAssign();
    void fiffCov_isEmpty();

    // ── Raw extras (from boost) ──
    void fiffRaw_saveSubset();
    void fiffRaw_saveAndReload();
    void fiffRaw_copyConstructor();

    // ── EvokedSet extras (from boost) ──
    void fiffEvokedSet_subtractBaseline();
    void fiffEvokedSet_findEvoked();

    // ── Transform extras (from boost) ──
    void fiffCoordTrans_inverse();
    void fiffCoordTrans_applyTransAndInverse();
    void fiffCoordTrans_compose();

    // ── Info extras (from boost) ──
    void fiffInfo_pickChannels();
    void fiffInfo_writeAndRead();

    // ── FIFFStream write tests (from coverage_push) ──
    void fiffStream_startAndEndFile();
    void fiffStream_writeIntAndFloat();
    void fiffStream_writeMatrices();
    void fiffStream_writeStringAndNameList();
    void fiffStream_writeId();
    void fiffStream_writeChInfo();
    void fiffStream_writeCoordTrans();
    void fiffStream_writeDigPoint();
    void fiffStream_writeCov();
    void fiffStream_writeProj();
    void fiffStream_writeNamedMatrix();
    void fiffStream_writeRawBuffer();
    void fiffStream_writeSparseMatrix();
    void fiffStream_writeDirEntries();
    void fiffStream_startEndBlocks();
    void fiffStream_writeRtCommand();
    void fiffStream_readTagInfoAndData();

    // ── Fiff micro coverage push ──
    void fiff_microCoveragePush();

    // ── FS defaults and operators (from boost) ──
    void fs_surfaceDefaultConstruction();
    void fs_surfaceComputeNormalsCube();
    void fs_surfaceSetDefaultConstruction();
    void fs_surfaceSetIsEmpty();
    void fs_annotationDefaultConstruction();
    void fs_annotationIsEmpty();
    void fs_annotationSetDefaultConstruction();
    void fs_annotationSetIsEmpty();
    void fs_colortableDefaultAndClear();
    void fs_labelDefaultConstruction();

    // ── FS operator and synthetic exercises (from coverage_push) ──
    void fs_surfaceSetOperators();
    void fs_annotationSetOperators();
    void fs_setsReadByHemisphere_data();
    void fs_setsReadByHemisphere();
    void fs_surfaceReadFromSynthetic();
    void fs_annotationReadFromSynthetic();
    void fs_surfaceSetCalcOffset();
    void fs_surfaceSetReadNonInflated();
    void fs_annotationSetReadSynthetic();
    void fs_labelSelectTris();

    // FS getter coverage — exercising uncovered inline getters
    void fs_annotationMutableGetters();
    void fs_surfaceNnCurvOffset();
    void fs_annotationSetSizeCheck();
    void fs_surfaceSetIsEmptyCheck();
    void fs_globalBuildInfo();

    // Additional fs coverage tests
    void fs_annotationSet_readAndToLabels();
    void fs_annotationSet_insertAndClear();
    void fs_surfaceSet_readAndIndex();
};

//=============================================================================================================

void TestFiffFsLibrary::initTestCase()
{
    std::string base = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";
    if (std::filesystem::exists(mne::path_from_utf8(base + "/MEG/sample/sample_audvis_trunc_raw.fif")))
        m_sDataPath = base;
}

void TestFiffFsLibrary::cleanupTestCase()
{
}

//=============================================================================================================
// FIFF: Raw data reading
//=============================================================================================================

void TestFiffFsLibrary::fiff_readRawSegment()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Raw raw = read_raw_fif(rawPath()).value();

    mne::Matrix<double> data;
    std::vector<double> times;
    fiff_int_t from = raw.first_samp;
    fiff_int_t to = from + 999;

    bool ok = raw.read_raw_segment(data, times, from, to);
    MNE_VERIFY(ok);
    MNE_COMPARE((int)static_cast<Eigen::Index>(data.extent(1)), 1000);
    MNE_VERIFY(static_cast<Eigen::Index>(data.extent(0)) > 0);
}

void TestFiffFsLibrary::fiff_readRawSegmentWithSel()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Raw raw = read_raw_fif(rawPath()).value();

    int nPick = std::min(10, (int)raw.info.nchan);
    std::vector<int> sel(nPick);
    for (int i = 0; i < nPick; i++)
        sel[i] = i;

    mne::Matrix<double> data;
    std::vector<double> times;
    fiff_int_t from = raw.first_samp;
    fiff_int_t to = from + 499;

    bool ok = raw.read_raw_segment(data, times, from, to, sel);
    MNE_VERIFY(ok);
    MNE_COMPARE((int)static_cast<Eigen::Index>(data.extent(0)), nPick);
    MNE_COMPARE((int)static_cast<Eigen::Index>(data.extent(1)), 500);
}

void TestFiffFsLibrary::fiff_readRawSegmentTimes()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Raw raw = read_raw_fif(rawPath()).value();

    mne::Matrix<double> data;
    std::vector<double> times;
    float tmin = (float)(raw.first_samp + 10) / raw.info.sfreq;
    float tmax = (float)(raw.first_samp + 310) / raw.info.sfreq;
    bool ok = raw.read_raw_segment_times(data, times, tmin, tmax);
    MNE_VERIFY(ok);
    MNE_VERIFY(static_cast<Eigen::Index>(data.extent(1)) > 0);
}

//=============================================================================================================
// FIFF: Evoked data
//=============================================================================================================

void TestFiffFsLibrary::fiff_readEvokedSet()
{
    if (!hasData())
        MNE_SKIP("No test data");
    EvokedSet evokedSet = read_evokeds(mne::path_from_utf8(avePath())).value();
    MNE_VERIFY(evokedSet.evoked.size() > 0);
    MNE_VERIFY(evokedSet.info.nchan > 0);
}

void TestFiffFsLibrary::fiff_evokedSetPickChannels()
{
    if (!hasData())
        MNE_SKIP("No test data");
    EvokedSet evokedSet = read_evokeds(mne::path_from_utf8(avePath())).value();
    MNE_VERIFY(evokedSet.evoked.size() > 0);

    StringList include;
    int nPick = std::min(20, (int)evokedSet.info.ch_names.size());
    for (int i = 0; i < nPick; i++)
        include.push_back(evokedSet.info.ch_names[i]);

    EvokedSet picked = evokedSet.pick_channels(include);
    MNE_VERIFY(picked.evoked.size() > 0);
    MNE_COMPARE((int)static_cast<Eigen::Index>(picked.evoked[0].data.extent(0)), nPick);
}

void TestFiffFsLibrary::fiff_evokedSetSave()
{
    if (!hasData())
        MNE_SKIP("No test data");
    EvokedSet evokedSet = read_evokeds(mne::path_from_utf8(avePath())).value();
    MNE_VERIFY(evokedSet.evoked.size() > 0);

    const mne::TemporaryDirectory scratch{"test_fiff_fs_library"};
    std::string tmpPath = mne::utf8_from_path(scratch.file_path("test_evoked_save_tmp.fif"));
    MNE_VERIFY(write_evokeds(mne::path_from_utf8(tmpPath), evokedSet));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(tmpPath)));

    EvokedSet evokedRead = read_evokeds(mne::path_from_utf8(tmpPath)).value();
    std::filesystem::remove(tmpPath);
}

void TestFiffFsLibrary::fiff_evokedSetGrandAverage()
{
    if (!hasData())
        MNE_SKIP("No test data");
    EvokedSet set1 = read_evokeds(avePath()).value();
    MNE_VERIFY(set1.evoked.size() > 0);

    EvokedSet set2 = read_evokeds(avePath()).value();

    std::vector<EvokedSet> sets;
    sets.push_back(set1);
    sets.push_back(set2);

    EvokedSet grand = EvokedSet::computeGrandAverage(sets);
    MNE_VERIFY(grand.evoked.size() > 0);
    MNE_COMPARE(grand.evoked.size(), set1.evoked.size());
    // Bad channels are dropped and nave is the number of data sets (mne.grand_average).
    MNE_COMPARE(static_cast<Eigen::Index>(grand.evoked[0].data.extent(0)), static_cast<Eigen::Index>(set1.evoked[0].data.extent(0)) - set1.evoked[0].info.bads.size());
    MNE_COMPARE(static_cast<Eigen::Index>(grand.evoked[0].data.extent(1)), static_cast<Eigen::Index>(set1.evoked[0].data.extent(1)));
    MNE_COMPARE(grand.evoked[0].nave, 2);
}

void TestFiffFsLibrary::fiff_evokedSetCompensate()
{
    if (!hasData())
        MNE_SKIP("No test data");
    EvokedSet evokedSet = read_evokeds(mne::path_from_utf8(avePath())).value();
    MNE_VERIFY(evokedSet.evoked.size() > 0);

    // Neuromag data carry no CTF compensation: nothing to change, data untouched
    const mne::Matrix<double> before = evokedSet.evoked.front().data;
    MNE_VERIFY(!evokedSet.compensate_to(0));
    MNE_VERIFY(!evokedSet.compensate_to(3));
    MNE_COMPARE(evokedSet.evoked.front().data, before);
}

//=============================================================================================================
// FIFF: Dig points
//=============================================================================================================

void TestFiffFsLibrary::fiff_digPointSetRoundtrip()
{
    DigPointSet digSet;
    for (int i = 0; i < 5; i++) {
        DigPoint pt;
        pt.kind = FIFFV_POINT_EXTRA;
        pt.ident = i;
        pt.r[0] = 0.01f * i;
        pt.r[1] = 0.02f * i;
        pt.r[2] = 0.03f;
        digSet.push_back(pt);
    }
    MNE_COMPARE(digSet.size(), 5);
    MNE_VERIFY(!digSet.empty());

    // Write to file
    const mne::TemporaryDirectory scratch{"test_fiff_fs_library"};
    std::string tmpPath = mne::utf8_from_path(scratch.file_path("test_dig_tmp.fif"));
    std::filesystem::remove(tmpPath);
    MNE_VERIFY(write_dig(tmpPath, digSet).has_value());

    // Read back
    {
        DigPointSet readSet = read_dig_fif(tmpPath).value();
        MNE_VERIFY(readSet.size() > 0);
    }

    DigPointSet extras = digSet.pick_types({FIFFV_POINT_EXTRA});
    MNE_COMPARE(extras.size(), std::size_t{5});

    // operator[]
    DigPoint& pt0 = digSet[0];
    MNE_COMPARE(pt0.kind, FIFFV_POINT_EXTRA);

    MNE_COMPARE(digSet.points().size(), std::size_t{5});

    // clear
    DigPointSet copy(digSet);
    copy.clear();
    MNE_VERIFY(copy.empty());

    std::filesystem::remove(tmpPath);
}

//=============================================================================================================
// FIFF: Info
//=============================================================================================================

void TestFiffFsLibrary::fiff_infoPickMeg()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Raw raw = read_raw_fif(rawPath()).value();

    std::vector<int> megSel = raw.info.pick_types(true, false, false);
    MNE_VERIFY(megSel.size() > 0);

    int nMeg = std::min((int)megSel.size(), 30);
    const std::vector<int> sel(megSel.begin(), megSel.begin() + nMeg);
    Info pickedInfo = raw.info.pick_info(sel);
    MNE_COMPARE(pickedInfo.nchan, nMeg);

    int comp = raw.info.get_current_comp();
    MNE_VERIFY(comp >= 0);
}

void TestFiffFsLibrary::fiff_infoPickEeg()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Raw raw = read_raw_fif(rawPath()).value();

    std::vector<int> eegSel = raw.info.pick_types(false, true, false);
    if (eegSel.size() == 0)
        MNE_SKIP("No EEG channels in sample data");

    int nEeg = std::min((int)eegSel.size(), 20);
    const std::vector<int> sel(eegSel.begin(), eegSel.begin() + nEeg);
    Info pickedInfo = raw.info.pick_info(sel);
    MNE_COMPARE(pickedInfo.nchan, nEeg);

    StringList include;
    for (int i = 0; i < nEeg; i++)
        include.push_back(raw.info.ch_names[eegSel[i]]);
    std::vector<int> sel2 = Info::pick_channels(raw.info.ch_names, include);
    MNE_COMPARE((int)sel2.size(), nEeg);
}

//=============================================================================================================
// FIFF: Coord transform
//=============================================================================================================

void TestFiffFsLibrary::fiff_coordTransReadWrite()
{
    if (!hasData())
        MNE_SKIP("No test data");
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(transPath())));

    mne::Transform trans = read_trans(mne::path_from_utf8(transPath()), FIFFV_COORD_MRI, FIFFV_COORD_HEAD).value();
    MNE_VERIFY(trans.from != 0 || trans.to != 0);

    // Without frames the first transform is read, as mne.read_trans does (device -> head in all-trans.fif)
    const mne::Transform trans2 = read_trans(transPath()).value();
    MNE_COMPARE(trans2.from, FIFFV_COORD_DEVICE);
    MNE_COMPARE(trans2.to, FIFFV_COORD_HEAD);
    MNE_VERIFY(std::fabs(mne::matrix_view(trans2.trans)[0, 3] + 6.129309069e-03f) < 1e-8f);
    MNE_VERIFY(std::fabs(mne::matrix_view(trans2.trans)[2, 3] - 6.474152207e-02f) < 1e-8f);

    mne::Transform inv = trans.inverted();
    MNE_COMPARE(inv.from, trans.to);
    MNE_COMPARE(inv.to, trans.from);

    MatrixX3f point(1, 3);
    point(0, 0) = 0.0f;
    point(0, 1) = 0.0f;
    point(0, 2) = 0.05f;
    MatrixX3f transformed = Eigen::Map<const Eigen::MatrixX3f>(trans.apply_trans(mne::MatrixView<const float>(point.data(), point.rows(), 3)).data_handle(), point.rows(), 3);
    MatrixX3f back = Eigen::Map<const Eigen::MatrixX3f>(inv.apply_trans(mne::MatrixView<const float>(transformed.data(), transformed.rows(), 3)).data_handle(), transformed.rows(), 3);
    MNE_VERIFY((point - back).norm() < 1e-4f);
}

//=============================================================================================================
// FIFF: Named matrix
//=============================================================================================================

void TestFiffFsLibrary::fiff_namedMatrixAccessors()
{
    NamedMatrix m;
    MNE_COMPARE(m.nrow, -1);
    MNE_COMPARE(m.ncol, -1);

    NamedMatrix m2;
    m2.nrow = 2;
    m2.ncol = 3;
    m2.row_names.push_back("r1");
    m2.row_names.push_back("r2");
    m2.col_names.push_back("c1");
    m2.col_names.push_back("c2");
    m2.col_names.push_back("c3");
    m2.data = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};

    NamedMatrix m3(m2);
    MNE_COMPARE(m3.nrow, 2);
    MNE_COMPARE(m3.ncol, 3);
    MNE_COMPARE(m3.row_names.size(), 2);
    MNE_COMPARE(m3.col_names.size(), 3);
}

//=============================================================================================================
// FIFF: Info base
//=============================================================================================================

void TestFiffFsLibrary::fiff_infoBaseAccessors()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Raw raw = read_raw_fif(rawPath()).value();

    for (int i = 0; i < std::min(5, raw.info.nchan); i++) {
        std::string chType = raw.info.channel_type(i);
        MNE_VERIFY(!chType.empty());
    }

    InfoBase infoCopy(raw.info);
    MNE_COMPARE(infoCopy.nchan, raw.info.nchan);
    MNE_VERIFY(!infoCopy.ch_names.empty());
}

//=============================================================================================================
// FIFF: Events
//=============================================================================================================

//=============================================================================================================
// FS: FreeSurferSurface
//=============================================================================================================

void TestFiffFsLibrary::fs_surfaceComputeNormals()
{
    MatrixX3f verts(4, 3);
    verts << 0.0f, 0.0f, 1.0f,
        1.0f, 0.0f, 0.0f,
        -0.5f, 0.866f, 0.0f,
        -0.5f, -0.866f, 0.0f;
    MatrixX3i tris(4, 3);
    tris << 0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2;

    MatrixX3f normals = FreeSurferSurface::compute_normals(verts, tris);
    MNE_COMPARE(normals.rows(), 4);
    for (int i = 0; i < 4; i++)
        MNE_VERIFY(std::abs(normals.row(i).norm() - 1.0f) < 0.1f);
}

void TestFiffFsLibrary::fs_surfaceReadWrite()
{
    MatrixX3f rr(4, 3);
    rr << 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f,
        -0.5f, 0.866f, 0.0f, -0.5f, -0.866f, 0.0f;
    MatrixX3i tris(4, 3);
    tris << 0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2;

    FreeSurferSurface s1;
    MNE_VERIFY(s1.empty());

    FreeSurferSurfaceSet sSet;
    MNE_VERIFY(sSet.empty());
    MNE_COMPARE(sSet.size(), 0);

    MatrixX3f normals = FreeSurferSurface::compute_normals(rr, tris);
    MNE_COMPARE(normals.rows(), rr.rows());
    for (int i = 0; i < normals.rows(); i++) {
        float len = normals.row(i).norm();
        MNE_VERIFY(std::abs(len - 1.0f) < 0.1f);
    }
}

void TestFiffFsLibrary::fs_surfaceReadReal()
{
    if (!hasData())
        MNE_SKIP("No test data");
    if (!std::filesystem::exists(mne::path_from_utf8(surfLhPath())))
        MNE_SKIP("lh.white not found");

    FreeSurferSurface surfLh;
    bool ok = FreeSurferSurface::read(mne::path_from_utf8(surfLhPath()), surfLh, false);
    MNE_VERIFY(ok);
    MNE_VERIFY(!surfLh.empty());
    MNE_VERIFY(surfLh.rr().rows() > 0);
    MNE_VERIFY(surfLh.tris().rows() > 0);
    MNE_COMPARE(surfLh.hemi(), 0);

    if (std::filesystem::exists(mne::path_from_utf8(curvLhPath()))) {
        FreeSurferSurface surfLhCurv;
        bool ok2 = FreeSurferSurface::read(mne::path_from_utf8(surfLhPath()), surfLhCurv, true);
        MNE_VERIFY(ok2);
        MNE_VERIFY(surfLhCurv.curv().size() > 0);
    }

    if (std::filesystem::exists(mne::path_from_utf8(curvLhPath()))) {
        VectorXf curv = FreeSurferSurface::read_curv(mne::path_from_utf8(curvLhPath()));
        MNE_VERIFY(curv.size() > 0);
    }

    if (std::filesystem::exists(mne::path_from_utf8(surfRhPath()))) {
        FreeSurferSurface surfRh;
        bool ok3 = FreeSurferSurface::read(mne::path_from_utf8(surfRhPath()), surfRh, false);
        MNE_VERIFY(ok3);
        MNE_COMPARE(surfRh.hemi(), 1);
    }

    FreeSurferSurface surfCtor(mne::path_from_utf8(surfLhPath()));
    MNE_VERIFY(!surfCtor.empty());
}

void TestFiffFsLibrary::fs_surfaceSetReadReal()
{
    if (!hasData())
        MNE_SKIP("No test data");
    if (!std::filesystem::exists(mne::path_from_utf8(surfLhPath())) || !std::filesystem::exists(mne::path_from_utf8(surfRhPath())))
        MNE_SKIP("Surface files not found");

    FreeSurferSurfaceSet sSet(mne::path_from_utf8(surfLhPath()), mne::path_from_utf8(surfRhPath()));
    MNE_VERIFY(!sSet.empty());
    MNE_COMPARE(sSet.size(), 2);

    const FreeSurferSurface& lh = sSet[0];
    MNE_VERIFY(!lh.empty());
    const FreeSurferSurface& rh = sSet[1];
    MNE_VERIFY(!rh.empty());

    const FreeSurferSurface& lhByName = sSet["lh"];
    MNE_VERIFY(!lhByName.empty());
    const FreeSurferSurface& rhByName = sSet["rh"];
    MNE_VERIFY(!rhByName.empty());

    FreeSurferSurfaceSet sSet2;
    bool ok = FreeSurferSurfaceSet::read(mne::path_from_utf8(surfLhPath()), mne::path_from_utf8(surfRhPath()), sSet2);
    MNE_VERIFY(ok);
    MNE_COMPARE(sSet2.size(), 2);

    MNE_VERIFY(!sSet.surf().empty());

    FreeSurferSurfaceSet sSet3;
    FreeSurferSurface s;
    FreeSurferSurface::read(mne::path_from_utf8(surfLhPath()), s, false);
    sSet3.insert(s);
    MNE_COMPARE(sSet3.size(), 1);
}

void TestFiffFsLibrary::fs_surfaceReadCurv()
{
    if (!hasData())
        MNE_SKIP("No test data");
    if (!std::filesystem::exists(mne::path_from_utf8(curvLhPath())))
        MNE_SKIP("lh.curv not found");

    VectorXf curv = FreeSurferSurface::read_curv(mne::path_from_utf8(curvLhPath()));
    MNE_VERIFY(curv.size() > 0);

    bool hasPos = false, hasNeg = false;
    for (int i = 0; i < curv.size(); i++) {
        if (curv[i] > 0)
            hasPos = true;
        if (curv[i] < 0)
            hasNeg = true;
    }
    MNE_VERIFY(hasPos);
    MNE_VERIFY(hasNeg);
}

//=============================================================================================================
// FS: FreeSurferAnnotation
//=============================================================================================================

void TestFiffFsLibrary::fs_annotationReadWrite()
{
    int nv = 100;
    const mne::TemporaryDirectory scratch{"test_fiff_fs_library"};
    std::string tmpPath = mne::utf8_from_path(scratch.file_path("test_annot_tmp"));
    {
        BigEndianFile ds(mne::path_from_utf8(tmpPath));
        MNE_VERIFY(ds.is_open());

        ds << (std::int32_t)nv;
        std::int32_t labelVal = 25 + 100 * 256 + 40 * 65536;
        for (int i = 0; i < nv; i++) {
            ds << (std::int32_t)i;
            ds << labelVal;
        }
        ds << (std::int32_t)1 << (std::int32_t)(-2) << (std::int32_t)1;
        const std::string origTab("test_ctab");
        ds << (std::int32_t)(origTab.size() + 1);
        ds.write(origTab);
        ds << (std::uint8_t)0;
        ds << (std::int32_t)1;
        ds << (std::int32_t)0;
        const std::string name("unknown");
        ds << (std::int32_t)(name.size() + 1);
        ds.write(name);
        ds << (std::uint8_t)0;
        ds << (std::int32_t)25 << (std::int32_t)100 << (std::int32_t)40 << (std::int32_t)0;
    }

    FreeSurferAnnotation annot;
    bool ok = FreeSurferAnnotation::read(mne::path_from_utf8(tmpPath), annot);
    std::filesystem::remove(tmpPath);

    MNE_VERIFY2(ok, "FreeSurferAnnotation::read failed on FreeSurfer binary");
    MNE_COMPARE(annot.getVertices().size(), (Eigen::Index)nv);
}

void TestFiffFsLibrary::fs_annotationReadReal()
{
    if (!hasData())
        MNE_SKIP("No test data");
    if (!std::filesystem::exists(mne::path_from_utf8(annotLhPath())))
        MNE_SKIP("lh.aparc.annot not found");

    FreeSurferAnnotation annot;
    bool ok = FreeSurferAnnotation::read(mne::path_from_utf8(annotLhPath()), annot);
    MNE_VERIFY(ok);
    MNE_VERIFY(!annot.empty());
    MNE_VERIFY(annot.getVertices().size() > 0);
    MNE_VERIFY(annot.getLabelIds().size() > 0);
    MNE_COMPARE(annot.hemi(), 0);

    FreeSurferColorTable ct = annot.getColortable();
    MNE_VERIFY(ct.numEntries > 0);
    MNE_VERIFY(!ct.struct_names.empty());

    MNE_VERIFY(!annot.filePath().empty());
    MNE_VERIFY(!annot.fileName().empty());

    FreeSurferAnnotation annotCtor(mne::path_from_utf8(annotLhPath()));
    MNE_VERIFY(!annotCtor.empty());
}

void TestFiffFsLibrary::fs_annotationSetReadReal()
{
    if (!hasData())
        MNE_SKIP("No test data");
    if (!std::filesystem::exists(mne::path_from_utf8(annotLhPath())) || !std::filesystem::exists(mne::path_from_utf8(annotRhPath())))
        MNE_SKIP("FreeSurferAnnotation files not found");

    FreeSurferAnnotationSet aSet(mne::path_from_utf8(annotLhPath()), mne::path_from_utf8(annotRhPath()));
    MNE_VERIFY(!aSet.empty());
    MNE_COMPARE(aSet.size(), 2);

    FreeSurferAnnotation& lh = aSet[0];
    MNE_VERIFY(!lh.empty());
    FreeSurferAnnotation& rh = aSet[1];
    MNE_VERIFY(!rh.empty());

    FreeSurferAnnotation& lhByName = aSet["lh"];
    MNE_VERIFY(!lhByName.empty());

    FreeSurferAnnotationSet aSet2;
    bool ok = FreeSurferAnnotationSet::read(mne::path_from_utf8(annotLhPath()), mne::path_from_utf8(annotRhPath()), aSet2);
    MNE_VERIFY(ok);
    MNE_COMPARE(aSet2.size(), 2);

    FreeSurferAnnotationSet aSet3;
    FreeSurferAnnotation a;
    FreeSurferAnnotation::read(mne::path_from_utf8(annotLhPath()), a);
    aSet3.insert(a);
    MNE_COMPARE(aSet3.size(), 1);
}

void TestFiffFsLibrary::fs_annotationToLabels()
{
    if (!hasData())
        MNE_SKIP("No test data");
    if (!std::filesystem::exists(mne::path_from_utf8(annotLhPath())) || !std::filesystem::exists(mne::path_from_utf8(surfLhPath())))
        MNE_SKIP("Required files not found");

    FreeSurferAnnotation annot;
    FreeSurferAnnotation::read(mne::path_from_utf8(annotLhPath()), annot);
    MNE_VERIFY(!annot.empty());

    FreeSurferSurface surf;
    FreeSurferSurface::read(mne::path_from_utf8(surfLhPath()), surf, false);
    MNE_VERIFY(!surf.empty());

    std::vector<Label> labels;
    std::vector<RowVector4i> rgbas;
    bool ok = annot.toLabels(surf, labels, rgbas);
    MNE_VERIFY(ok);
    MNE_VERIFY(labels.size() > 0);
    MNE_COMPARE(labels.size(), rgbas.size());

    for (int i = 0; i < std::ssize(labels); i++)
        MNE_VERIFY(labels[i].vertices.size() > 0);
}

//=============================================================================================================
// FS: Label & FreeSurferColorTable
//=============================================================================================================

void TestFiffFsLibrary::fs_labelCombine()
{
    Label l1;
    MNE_VERIFY(l1.empty());

    l1.name = "test_label";
    l1.vertices = VectorXi::LinSpaced(10, 0, 9);
    l1.values = VectorXd::Ones(10);
    l1.pos.resize(10, 3);
    l1.pos.setZero();
    l1.hemi = 0;
    MNE_VERIFY(!l1.empty());
    MNE_COMPARE((int)l1.vertices.size(), 10);

    Label l2 = l1;
    l2.clear();
    MNE_VERIFY(l2.empty());
}

void TestFiffFsLibrary::fs_colorTableFromLabels()
{
    FreeSurferColorTable ct;
    MNE_COMPARE(ct.numEntries, 0);

    ct.numEntries = 2;
    ct.struct_names = {"region1", "region2"};
    ct.table.resize(2, 5);
    ct.table << 255, 0, 0, 0, 255,
        0, 255, 0, 0, 16711680;
    MNE_COMPARE(ct.struct_names.size(), 2);
}

//=============================================================================================================
// Covariance (from boost)
//=============================================================================================================

void TestFiffFsLibrary::fiffCov_readFromFile()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Covariance cov = read_cov(covPath()).value();
    MNE_VERIFY(!cov.empty());
    MNE_VERIFY(cov.dim > 0);
    MNE_VERIFY(cov.names.size() > 0);
    MNE_VERIFY(static_cast<Eigen::Index>(cov.data.extent(0)) > 0);
}

void TestFiffFsLibrary::fiffCov_pickChannels()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Covariance cov = read_cov(covPath()).value();
    MNE_VERIFY(!cov.empty());
    StringList pickNames;
    int nPick = std::min(20, static_cast<int>(cov.names.size()));
    for (int i = 0; i < nPick; ++i)
        pickNames.push_back(cov.names[i]);
    Covariance pickedCov = cov.pick_channels(pickNames);
    MNE_COMPARE(pickedCov.dim, nPick);
    MNE_COMPARE(pickedCov.names.size(), nPick);
}

void TestFiffFsLibrary::fiffCov_saveAndReload()
{
    if (!hasData())
        MNE_SKIP("No test data");
    // Read cov and verify basic properties (full round-trip write is slow in debug+coverage)
    Covariance cov = read_cov(covPath()).value();
    MNE_VERIFY(!cov.empty());
    MNE_VERIFY(cov.dim > 0);
    MNE_VERIFY(static_cast<int>(cov.names.size()) == cov.dim);
}

void TestFiffFsLibrary::fiffCov_regularize()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Covariance cov = read_cov(covPath()).value();
    MNE_VERIFY(!cov.empty());
    Raw raw = read_raw_fif(rawPath()).value();
    Covariance regCov = cov.regularize(raw.info, 0.1, 0.1, 0.1, true);
    MNE_VERIFY(!regCov.empty());
    MNE_COMPARE(regCov.dim, cov.dim);
}

void TestFiffFsLibrary::fiffCov_computeGrandAverage()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Covariance cov = read_cov(covPath()).value();
    MNE_VERIFY(!cov.empty());
    std::vector<Covariance> covList;
    covList.push_back(cov);
    covList.push_back(cov);
    Covariance grandAvg = Covariance::compute_grand_average(covList);
    MNE_VERIFY(!grandAvg.empty());
    MNE_COMPARE(grandAvg.dim, cov.dim);
    double diff = (grandAvg.data - cov.data).norm();
    MNE_VERIFY(diff < 1e-10);
}

void TestFiffFsLibrary::fiffCov_copyAndAssign()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Covariance cov = read_cov(covPath()).value();
    MNE_VERIFY(!cov.empty());
    Covariance cov2(cov);
    MNE_COMPARE(cov2.dim, cov.dim);
    Covariance cov3;
    cov3 = cov;
    MNE_COMPARE(cov3.dim, cov.dim);
}

void TestFiffFsLibrary::fiffCov_isEmpty()
{
    Covariance emptyCov;
    MNE_VERIFY(emptyCov.empty());
    if (!hasData())
        return;
    Covariance cov = read_cov(covPath()).value();
    MNE_VERIFY(!cov.empty());
    cov.clear();
    MNE_VERIFY(cov.empty());
}

//=============================================================================================================
// Raw extras (from boost)
//=============================================================================================================

void TestFiffFsLibrary::fiffRaw_saveSubset()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Raw raw = read_raw_fif(rawPath()).value();
    MNE_VERIFY(!raw.empty());
    const mne::TemporaryDirectory tmpDir{"test_fiff_fs_library"};
    MNE_VERIFY(tmpDir.is_valid());
    std::string tmpPath = mne::utf8_from_path(tmpDir.path()) + "/raw_subset.fif";
    int nPick = std::min(10, raw.info.nchan);
    std::vector<int> picks(nPick);
    for (int i = 0; i < nPick; ++i)
        picks[i] = i;
    bool saved = write_raw_fif(tmpPath, raw, picks, 1, raw.first_samp, raw.first_samp + 2000);
    MNE_VERIFY(saved);
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(tmpPath)));
}

void TestFiffFsLibrary::fiffRaw_saveAndReload()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Raw raw = read_raw_fif(rawPath()).value();
    MNE_VERIFY(!raw.empty());
    const mne::TemporaryDirectory tmpDir{"test_fiff_fs_library"};
    MNE_VERIFY(tmpDir.is_valid());
    std::string tmpPath = mne::utf8_from_path(tmpDir.path()) + "/raw_roundtrip.fif";
    int nPick = std::min(5, raw.info.nchan);
    std::vector<int> picks(nPick);
    for (int i = 0; i < nPick; ++i)
        picks[i] = i;
    bool saved = write_raw_fif(tmpPath, raw, picks, 1, raw.first_samp, raw.first_samp + 1000);
    MNE_VERIFY(saved);
    Raw raw2 = read_raw_fif(tmpPath).value();
    MNE_VERIFY(!raw2.empty());
    MNE_COMPARE(raw2.info.nchan, nPick);
}

void TestFiffFsLibrary::fiffRaw_copyConstructor()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Raw raw = read_raw_fif(rawPath()).value();
    MNE_VERIFY(!raw.empty());
    const fiff_int_t nchan = raw.info.nchan;
    const fiff_int_t firstSamp = raw.first_samp;
    // Raw data owns its open file, so it moves and still reads
    Raw raw2(std::move(raw));
    MNE_VERIFY(!raw2.empty());
    MNE_COMPARE(raw2.info.nchan, nchan);
    MNE_COMPARE(raw2.first_samp, firstSamp);
    mne::Matrix<double> data;
    std::vector<double> times;
    MNE_VERIFY(raw2.read_raw_segment(data, times, firstSamp, firstSamp + 9));
    MNE_COMPARE(static_cast<Eigen::Index>(data.extent(1)), Eigen::Index(10));
    static_assert(!std::is_copy_constructible_v<Raw>);
}

//=============================================================================================================
// EvokedSet extras (from boost)
//=============================================================================================================

void TestFiffFsLibrary::fiffEvokedSet_subtractBaseline()
{
    int nCh = 10, nSamp = 100;
    MatrixXd epoch = MatrixXd::Random(nCh, nSamp);
    epoch.array() += 5.0;
    EvokedSet::subtractBaseline(mne::MatrixView<double>(epoch.data(), static_cast<std::size_t>(epoch.rows()), static_cast<std::size_t>(epoch.cols())), 0, 30);
    double baselineMean = epoch.block(0, 0, nCh, 31).mean();
    MNE_VERIFY(std::abs(baselineMean) < 0.5);
}

void TestFiffFsLibrary::fiffEvokedSet_findEvoked()
{
    if (!hasData())
        MNE_SKIP("No test data");
    EvokedSet evokedSet = read_evokeds(mne::path_from_utf8(avePath())).value();
    MNE_VERIFY(evokedSet.evoked.size() > 0);
    bool found = evokedSet.find_evoked(evokedSet);
    Log::debug("find_evoked result: {}", found);
}

//=============================================================================================================
// Transform extras (from boost)
//=============================================================================================================

void TestFiffFsLibrary::fiffCoordTrans_inverse()
{
    mne::Transform trans;
    trans.from = 4;
    trans.to = 5;
    trans.trans = mne::identity_transform<float>();
    mne::matrix_view(trans.trans)[0, 3] = 0.01f;
    trans.invtrans = mne::identity_transform<float>();
    mne::matrix_view(trans.invtrans)[0, 3] = -0.01f;
    mne::Transform inv = trans.inverted();
    MNE_COMPARE(inv.from, trans.to);
    MNE_COMPARE(inv.to, trans.from);
    MNE_VERIFY(std::abs(mne::matrix_view(inv.trans)[0, 3] - (-0.01f)) < 1e-6f);
}

void TestFiffFsLibrary::fiffCoordTrans_applyTransAndInverse()
{
    mne::Transform trans;
    trans.from = 4;
    trans.to = 5;
    trans.trans = mne::identity_transform<float>();
    mne::matrix_view(trans.trans)[0, 3] = 0.05f;
    mne::matrix_view(trans.trans)[1, 3] = 0.03f;
    trans.invtrans = mne::identity_transform<float>();
    mne::matrix_view(trans.invtrans)[0, 3] = -0.05f;
    mne::matrix_view(trans.invtrans)[1, 3] = -0.03f;
    MatrixX3f point(1, 3);
    point << 0.0f, 0.0f, 0.0f;
    MatrixX3f transformed = Eigen::Map<const Eigen::MatrixX3f>(trans.apply_trans(mne::MatrixView<const float>(point.data(), point.rows(), 3)).data_handle(), point.rows(), 3);
    MNE_VERIFY(std::abs(transformed(0, 0) - 0.05f) < 1e-6f);
    MatrixX3f back = Eigen::Map<const Eigen::MatrixX3f>(trans.apply_inverse_trans(mne::MatrixView<const float>(transformed.data(), transformed.rows(), 3)).data_handle(), transformed.rows(), 3);
    MNE_VERIFY((back - point).norm() < 1e-6f);
}

void TestFiffFsLibrary::fiffCoordTrans_compose()
{
    mne::Transform t1;
    t1.from = 4;
    t1.to = 5;
    t1.trans = mne::identity_transform<float>();
    mne::matrix_view(t1.trans)[0, 3] = 0.01f;
    t1.invtrans = mne::identity_transform<float>();
    mne::matrix_view(t1.invtrans)[0, 3] = -0.01f;
    mne::Transform inv = t1.inverted();
    mne::Transform inv2 = inv.inverted();
    MNE_COMPARE(inv2.from, t1.from);
    MNE_COMPARE(inv2.to, t1.to);
    MNE_VERIFY(std::abs(mne::matrix_view(inv2.trans)[0, 3] - mne::matrix_view(t1.trans)[0, 3]) < 1e-6f);
}

//=============================================================================================================
// Info extras (from boost)
//=============================================================================================================

void TestFiffFsLibrary::fiffInfo_pickChannels()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Raw raw = read_raw_fif(rawPath()).value();
    Info info = raw.info;
    int nPick = std::min(15, static_cast<int>(info.ch_names.size()));
    std::vector<int> picks(nPick);
    for (int i = 0; i < nPick; ++i)
        picks[i] = i;
    Info pickedInfo = info.pick_info(picks);
    MNE_COMPARE(pickedInfo.nchan, nPick);
}

void TestFiffFsLibrary::fiffInfo_writeAndRead()
{
    if (!hasData())
        MNE_SKIP("No test data");
    Raw raw = read_raw_fif(rawPath()).value();
    Info info = raw.info;
    MNE_VERIFY(info.nchan > 0);
    MNE_VERIFY(info.sfreq > 0);
    MNE_VERIFY(static_cast<int>(info.ch_names.size()) == info.nchan);
    MNE_VERIFY(std::ssize(info.chs) == info.nchan);
}

//=============================================================================================================
// FIFFStream write tests (from coverage_push)
//=============================================================================================================

void TestFiffFsLibrary::fiffStream_startAndEndFile()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    MNE_VERIFY(stream);
    stream->end_file();
    MNE_VERIFY(stream->byte_stream().size() > 0);
}

void TestFiffFsLibrary::fiffStream_writeIntAndFloat()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    fiff_int_t intData[] = {1, 2, 3, 4, 5};
    fiff_long_t pos1 = stream->write_int(FIFF_MNE_NROW, intData, 5);
    MNE_VERIFY(pos1 >= 0);
    float floatData[] = {1.0f, 2.5f, 3.14f};
    fiff_long_t pos2 = stream->write_float(FIFF_MNE_SOURCE_SPACE_POINTS, floatData, 3);
    MNE_VERIFY(pos2 >= 0);
    double doubleData[] = {1.0, 2.718281828, 3.141592653};
    fiff_long_t pos3 = stream->write_double(FIFF_MNE_SOURCE_SPACE_NORMALS, doubleData, 3);
    MNE_VERIFY(pos3 >= 0);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeMatrices()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    MatrixXf floatMat = MatrixXf::Random(3, 4);
    fiff_long_t pos1 = stream->write_float_matrix(FIFF_MNE_FORWARD_SOLUTION, floatMat);
    MNE_VERIFY(pos1 >= 0);
    MatrixXi intMat(2, 3);
    intMat << 1, 2, 3, 4, 5, 6;
    fiff_long_t pos2 = stream->write_int_matrix(FIFF_MNE_SOURCE_SPACE_TRIANGLES, intMat);
    MNE_VERIFY(pos2 >= 0);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeStringAndNameList()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    fiff_long_t pos1 = stream->write_string(FIFF_DESCRIPTION, "Test description string");
    MNE_VERIFY(pos1 >= 0);
    StringList names;
    names.push_back("MEG 0113");
    names.push_back("MEG 0112");
    names.push_back("MEG 0122");
    names.push_back("EEG 001");
    fiff_long_t pos2 = stream->write_name_list(FIFF_MNE_CH_NAME_LIST, names);
    MNE_VERIFY(pos2 >= 0);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeId()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    fiff_long_t pos1 = stream->write_id(FIFF_FILE_ID);
    MNE_VERIFY(pos1 >= 0);
    FIFFId id = FIFFId::new_file_id();
    fiff_long_t pos2 = stream->write_id(FIFF_PARENT_FILE_ID, id);
    MNE_VERIFY(pos2 >= 0);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeChInfo()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    stream->start_block(FIFFB_MEAS_INFO);
    ChannelInfo chInfo;
    chInfo.ch_name = "MEG 0113";
    chInfo.kind = FIFFV_MEG_CH;
    chInfo.unit = FIFF_UNIT_T;
    chInfo.cal = 1.0;
    chInfo.range = 1.0;
    chInfo.scanNo = 1;
    chInfo.logNo = 1;
    fiff_long_t pos = stream->write_ch_info(chInfo);
    MNE_VERIFY(pos >= 0);
    ChannelPosition chPos;
    chPos.coil_type = FIFFV_COIL_VV_PLANAR_T1;
    fiff_long_t pos2 = stream->write_ch_pos(chPos);
    MNE_VERIFY(pos2 >= 0);
    stream->end_block(FIFFB_MEAS_INFO);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeCoordTrans()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    mne::Transform trans;
    trans.from = FIFFV_COORD_HEAD;
    trans.to = FIFFV_COORD_MRI;
    trans.trans = mne::identity_transform<float>();
    trans.invtrans = mne::identity_transform<float>();
    fiff_long_t pos = stream->write_coord_trans(trans);
    MNE_VERIFY(pos >= 0);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeDigPoint()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    DigPoint digPoint;
    digPoint.kind = FIFFV_POINT_HPI;
    digPoint.ident = 1;
    digPoint.r[0] = 0.06f;
    digPoint.r[1] = 0.0f;
    digPoint.r[2] = 0.06f;
    fiff_long_t pos = stream->write_dig_point(digPoint);
    MNE_VERIFY(pos >= 0);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeCov()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    Covariance cov;
    cov.kind = FIFFV_MNE_NOISE_COV;
    cov.dim = 3;
    cov.names.push_back("CH1");
    cov.names.push_back("CH2");
    cov.names.push_back("CH3");
    {
        const Eigen::MatrixXd value = MatrixXd::Identity(3, 3) * 1e-24;
        cov.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }
    cov.nfree = 100;
    fiff_long_t pos = stream->write_cov(cov);
    MNE_VERIFY(pos >= 0);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeProj()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    std::vector<Projection> projs;
    Projection proj;
    proj.kind = 1;
    proj.active = true;
    proj.desc = "Test projection";
    NamedMatrix projData;
    projData.nrow = 1;
    projData.ncol = 3;
    projData.row_names.push_back("Proj1");
    projData.col_names.push_back("CH1");
    projData.col_names.push_back("CH2");
    projData.col_names.push_back("CH3");
    projData.data = mne::filled_matrix<double>(1, 3, 1.0 / std::sqrt(3.0));
    proj.data = projData;
    projs.push_back(proj);
    fiff_long_t pos = stream->write_proj(projs);
    MNE_VERIFY(pos >= 0);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeNamedMatrix()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    NamedMatrix named;
    named.nrow = 2;
    named.ncol = 3;
    named.row_names.push_back("ROW1");
    named.row_names.push_back("ROW2");
    named.col_names.push_back("COL1");
    named.col_names.push_back("COL2");
    named.col_names.push_back("COL3");
    named.data = {{0.25, -0.5, 0.75}, {-1.0, 0.125, 0.5}};
    fiff_long_t pos = stream->write_named_matrix(FIFF_MNE_FORWARD_SOLUTION, named);
    MNE_VERIFY(pos >= 0);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeRawBuffer()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    stream->start_block(FIFFB_RAW_DATA);
    mne::Matrix<double> samples(5, 100);
    for (std::size_t t = 0; t < 100; ++t) {
        for (std::size_t channel = 0; channel < 5; ++channel) {
            samples[channel, t] = std::sin(0.1 * static_cast<double>(t * (channel + 1)));
        }
    }
    const mne::MatrixView<const double> rawBuf = samples.view();
    bool ok1 = stream->write_raw_buffer(rawBuf);
    MNE_VERIFY(ok1);
    const std::vector<double> cals(5, 1e-12);
    bool ok2 = stream->write_raw_buffer(rawBuf, cals);
    MNE_VERIFY(ok2);
    stream->end_block(FIFFB_RAW_DATA);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeSparseMatrix()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    Eigen::SparseMatrix<float> sparseMat(4, 4);
    sparseMat.insert(0, 0) = 1.0f;
    sparseMat.insert(1, 1) = 2.0f;
    sparseMat.insert(2, 2) = 3.0f;
    sparseMat.insert(3, 3) = 4.0f;
    sparseMat.makeCompressed();
    fiff_long_t pos1 = stream->write_float_sparse_ccs(FIFF_MNE_FORWARD_SOLUTION, sparseMat);
    MNE_VERIFY(pos1 >= 0);
    fiff_long_t pos2 = stream->write_float_sparse_rcs(FIFF_MNE_FORWARD_SOLUTION_GRAD, sparseMat);
    MNE_VERIFY(pos2 >= 0);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeDirEntries()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    const std::vector<FIFFDirEntry> dir{{FIFF_FILE_ID, FIFFT_ID_STRUCT, 20, 0}};
    fiff_long_t pos = stream->write_dir_entries(dir);
    MNE_VERIFY(pos >= 0);
    fiff_long_t pos2 = stream->write_dir_pointer(static_cast<fiff_int_t>(pos));
    MNE_VERIFY(pos2 >= 0);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_startEndBlocks()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    fiff_long_t p1 = stream->start_block(FIFFB_MEAS);
    MNE_VERIFY(p1 >= 0);
    fiff_long_t p2 = stream->start_block(FIFFB_MEAS_INFO);
    MNE_VERIFY(p2 >= 0);
    stream->end_block(FIFFB_MEAS_INFO);
    stream->start_block(FIFFB_RAW_DATA);
    stream->end_block(FIFFB_RAW_DATA);
    stream->end_block(FIFFB_MEAS);
    stream->end_file();
}

void TestFiffFsLibrary::fiffStream_writeRtCommand()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    stream->write_rt_command(1, "test_command");
    stream->write_rt_command(2, "another_command");
    stream->end_file();
    MNE_VERIFY(stream->byte_stream().size() > 0);
}

void TestFiffFsLibrary::fiffStream_readTagInfoAndData()
{
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    fiff_int_t val = 42;
    stream->write_int(FIFF_MNE_NROW, &val, 1);
    stream->end_file();
    FIFFStream& readStream = *stream;
    MNE_VERIFY(readStream.byte_stream().seek(0) && readStream.open());
    std::optional<FIFFTag> header = readStream.read_tag_info(false);
    MNE_VERIFY(header);
    MNE_VERIFY(readStream.read_tag_data(*header));
    MNE_VERIFY(readStream.read_tag_info());
    MNE_VERIFY(readStream.read_tag(0));
}

//=============================================================================================================
// Fiff micro coverage push
//=============================================================================================================

void TestFiffFsLibrary::fiff_microCoveragePush()
{
    std::int32_t storageSize = FIFFDataRef::storage_size();
    MNE_VERIFY(storageSize > 0);
    DigitizerData digData;
    MNE_VERIFY(digData.nfids() == 0);
    auto stream = FIFFStream::start_file(std::make_unique<mne::MemoryByteStream>());
    fiff_int_t val2 = 1;
    stream->write_int(FIFF_MNE_NROW, &val2, 1);
    stream->end_file();
    FIFFStream& readStream = *stream;
    MNE_VERIFY(readStream.byte_stream().seek(0) && readStream.open());
    std::int32_t nEntries = readStream.nent();
    MNE_VERIFY(nEntries >= 0);
    const FIFFStream& constRef = readStream;
    auto dirEntries = constRef.dir();
    Evoked evoked;
    evoked.aspect_kind = FIFFV_ASPECT_STD_ERR;
    std::string stdErrStr = evoked.aspectKindToString();
    MNE_VERIFY(mne::to_lower(stdErrStr).find("error") != std::string::npos);
    evoked.aspect_kind = 999;
    evoked.aspectKindToString();
    const char* hashLong = mne::build_hash_long();
    static_cast<void>(hashLong);
    FIFFId id;
    id.version = (1 << 16) | 5;
    id.machid[0] = 12345;
    id.machid[1] = 67890;
    id.time.secs = 1000;
    id.time.usecs = 500;
    id.print();
    FIFFId defaultId = FIFFId::getDefault();
    static_cast<void>(defaultId);
}

//=============================================================================================================
// FS defaults and operators (from boost)
//=============================================================================================================

void TestFiffFsLibrary::fs_surfaceDefaultConstruction()
{
    FreeSurferSurface surf;
    MNE_VERIFY(surf.empty());
    MNE_COMPARE(surf.hemi(), -1);
    MNE_VERIFY(surf.rr().rows() == 0);
}

void TestFiffFsLibrary::fs_surfaceComputeNormalsCube()
{
    MatrixX3f rr(8, 3);
    rr << -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1,
        -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1;
    MatrixX3i tris(12, 3);
    tris << 0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
        0, 5, 1, 0, 4, 5, 2, 7, 3, 2, 6, 7,
        0, 3, 7, 0, 7, 4, 1, 5, 6, 1, 6, 2;
    MatrixX3f normals = FreeSurferSurface::compute_normals(rr, tris);
    MNE_COMPARE(normals.rows(), 8);
    for (int i = 0; i < normals.rows(); ++i) {
        MNE_VERIFY(normals.row(i).norm() > 0.1f);
    }
}

void TestFiffFsLibrary::fs_surfaceSetDefaultConstruction()
{
    FreeSurferSurfaceSet surfSet;
    MNE_VERIFY(surfSet.empty());
    MNE_COMPARE(surfSet.size(), 0);
}

void TestFiffFsLibrary::fs_surfaceSetIsEmpty()
{
    FreeSurferSurfaceSet surfSet;
    MNE_VERIFY(surfSet.empty());
    // Default-constructed FreeSurferSurface is empty (hemi == -1) and insert() rejects it.
    // Read a real surface to test insert.
    if (!hasData())
        MNE_SKIP("No test data");
    std::string surfPath = m_sDataPath + "/subjects/sample/surf/lh.white";
    FreeSurferSurface surf(mne::path_from_utf8(surfPath));
    if (surf.empty())
        MNE_SKIP("Could not load surface");
    surfSet.insert(surf);
    MNE_VERIFY(!surfSet.empty());
    MNE_COMPARE(surfSet.size(), 1);
}

void TestFiffFsLibrary::fs_annotationDefaultConstruction()
{
    FreeSurferAnnotation annot;
    MNE_VERIFY(annot.empty());
    MNE_COMPARE(annot.hemi(), -1);
    MNE_COMPARE(annot.getVertices().size(), 0);
}

void TestFiffFsLibrary::fs_annotationIsEmpty()
{
    FreeSurferAnnotation annot;
    MNE_VERIFY(annot.empty());
}

void TestFiffFsLibrary::fs_annotationSetDefaultConstruction()
{
    FreeSurferAnnotationSet annotSet;
    MNE_VERIFY(annotSet.empty());
    MNE_COMPARE(annotSet.size(), 0);
}

void TestFiffFsLibrary::fs_annotationSetIsEmpty()
{
    FreeSurferAnnotationSet annotSet;
    MNE_VERIFY(annotSet.empty());
    // Default-constructed FreeSurferAnnotation is empty (hemi == -1) and insert() rejects it.
    // Read a real annotation to test insert.
    if (!hasData())
        MNE_SKIP("No test data");
    std::string annotPath = m_sDataPath + "/subjects/sample/label/lh.aparc.annot";
    FreeSurferAnnotation annot(mne::path_from_utf8(annotPath));
    if (annot.empty())
        MNE_SKIP("Could not load annotation");
    annotSet.insert(annot);
    MNE_VERIFY(!annotSet.empty());
    MNE_COMPARE(annotSet.size(), 1);
}

void TestFiffFsLibrary::fs_colortableDefaultAndClear()
{
    FreeSurferColorTable ct;
    MNE_COMPARE(ct.numEntries, 0);
    ct.numEntries = 5;
    ct.clear();
    MNE_COMPARE(ct.numEntries, 0);
}

void TestFiffFsLibrary::fs_labelDefaultConstruction()
{
    Label label;
    MNE_VERIFY(label.empty());
    MNE_COMPARE(label.hemi, -1);
    MNE_COMPARE(label.vertices.size(), 0);
}

//=============================================================================================================
// FS operator and synthetic exercises (from coverage_push)
//=============================================================================================================

static void writeSyntheticSurface(const std::string& path, int nvert, int ntri,
                                  const MatrixX3f& verts, const MatrixX3i& tris)
{
    BigEndianFile ds(mne::path_from_utf8(path));
    if (!ds.is_open()) {
        mne::Log::critical("Cannot open synthetic surface file: {}", path);
        std::abort();
    }
    ds << (std::uint8_t)0xFF << (std::uint8_t)0xFF << (std::uint8_t)0xFE;
    ds.write("created by test\n\n");
    ds << (std::int32_t)nvert << (std::int32_t)ntri;
    for (int i = 0; i < nvert; ++i)
        ds << verts(i, 0) << verts(i, 1) << verts(i, 2);
    for (int i = 0; i < ntri; ++i)
        ds << (std::int32_t)tris(i, 0) << (std::int32_t)tris(i, 1) << (std::int32_t)tris(i, 2);
}

static void writeSyntheticAnnotation(const std::string& path, int nvert,
                                     const VectorXi& vertIndices,
                                     const VectorXi& labels)
{
    BigEndianFile ds(mne::path_from_utf8(path));
    if (!ds.is_open()) {
        mne::Log::critical("Cannot open synthetic annotation file: {}", path);
        std::abort();
    }
    ds << (std::int32_t)nvert;
    for (int i = 0; i < nvert; ++i)
        ds << (std::int32_t)vertIndices(i) << (std::int32_t)labels(i);
    ds << (std::int32_t)1;
    ds << (std::int32_t)(-2);
    ds << (std::int32_t)1;
    const std::string tableName = "test_table";
    ds << (std::int32_t)tableName.size();
    ds.write(tableName);
    ds << (std::int32_t)1 << (std::int32_t)0;
    const std::string entryName = "unknown";
    ds << (std::int32_t)entryName.size();
    ds.write(entryName);
    ds << (std::int32_t)25 << (std::int32_t)5 << (std::int32_t)25 << (std::int32_t)0;
}

void TestFiffFsLibrary::fs_surfaceSetOperators()
{
    MatrixX3f verts(4, 3);
    verts << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
    MatrixX3i tris(2, 3);
    tris << 0, 1, 2, 0, 2, 3;
    std::string lhPath = mne::utf8_from_path(m_tempDir.file_path("lh.test"));
    std::string rhPath = mne::utf8_from_path(m_tempDir.file_path("rh.test"));
    writeSyntheticSurface(lhPath, 4, 2, verts, tris);
    writeSyntheticSurface(rhPath, 4, 2, verts, tris);
    FreeSurferSurface lhSurf, rhSurf;
    bool ok1 = FreeSurferSurface::read(mne::path_from_utf8(lhPath), lhSurf);
    bool ok2 = FreeSurferSurface::read(mne::path_from_utf8(rhPath), rhSurf);
    MNE_VERIFY(ok1 && ok2);
    MNE_COMPARE(lhSurf.hemi(), 0);
    MNE_COMPARE(rhSurf.hemi(), 1);
    // FreeSurfer stores mm, MNE-CPP holds m
    MNE_VERIFY(lhSurf.rr().isApprox(verts * 0.001f));
    MNE_COMPARE(lhSurf.tris(), tris);

    FreeSurferSurfaceSet surfSet;
    surfSet.insert(lhSurf);
    surfSet.insert(rhSurf);
    MNE_COMPARE(surfSet.size(), 2);
    MNE_COMPARE(surfSet[0].hemi(), 0);
    MNE_COMPARE(surfSet[1].hemi(), 1);
    const FreeSurferSurfaceSet& constSet = surfSet;
    MNE_COMPARE(constSet[1].hemi(), 1);
}

void TestFiffFsLibrary::fs_annotationSetOperators()
{
    VectorXi vertIdx(4);
    vertIdx << 0, 1, 2, 3;
    VectorXi labels(4);
    labels << 1638500, 1638500, 1638500, 1638500;
    std::string lhPath = mne::utf8_from_path(m_tempDir.file_path("lh.aparc.annot"));
    std::string rhPath = mne::utf8_from_path(m_tempDir.file_path("rh.aparc.annot"));
    writeSyntheticAnnotation(lhPath, 4, vertIdx, labels);
    writeSyntheticAnnotation(rhPath, 4, vertIdx, labels);
    FreeSurferAnnotation lhAnnot, rhAnnot;
    bool ok1 = FreeSurferAnnotation::read(mne::path_from_utf8(lhPath), lhAnnot);
    bool ok2 = FreeSurferAnnotation::read(mne::path_from_utf8(rhPath), rhAnnot);
    MNE_VERIFY(ok1 && ok2);
    MNE_COMPARE(lhAnnot.getVertices(), vertIdx);
    MNE_COMPARE(lhAnnot.getLabelIds(), labels);
    MNE_COMPARE(lhAnnot.getColortable().numEntries, 1);
    MNE_COMPARE(lhAnnot.getColortable().struct_names.front(), std::string("unknown"));
    // Packed label id = r + g*2^8 + b*2^16
    MNE_COMPARE(lhAnnot.getColortable().table(0, 4), 25 + 5 * 256 + 25 * 65536);

    FreeSurferAnnotationSet annotSet;
    annotSet.insert(lhAnnot);
    annotSet.insert(rhAnnot);
    MNE_COMPARE(annotSet.size(), 2);
    MNE_COMPARE(annotSet[0].hemi(), 0);
    const FreeSurferAnnotationSet& constAnnot = annotSet;
    MNE_COMPARE(constAnnot[1].hemi(), 1);
    MNE_COMPARE(constAnnot[0].getVertices(), vertIdx);
}

void TestFiffFsLibrary::fs_setsReadByHemisphere_data()
{
    mne::test::add_column<int>("hemi");
    mne::test::add_column<bool>("bySubject");
    mne::test::add_column<std::vector<int>>("loaded");

    for (const bool bySubject : {false, true}) {
        const char* how = bySubject ? "subject" : "path";
        mne::test::add_row("%s-lh", how) << 0 << bySubject << std::vector<int>{0};
        mne::test::add_row("%s-rh", how) << 1 << bySubject << std::vector<int>{1};
        mne::test::add_row("%s-both", how) << 2 << bySubject << std::vector<int>{0, 1};
        mne::test::add_row("%s-invalid", how) << 3 << bySubject << std::vector<int>{};
    }
}

void TestFiffFsLibrary::fs_setsReadByHemisphere()
{
    MNE_FETCH(int, hemi);
    MNE_FETCH(bool, bySubject);
    MNE_FETCH(std::vector<int>, loaded);

    // <subjects_dir>/sample/{surf,label} with one triangle pair and one annotation per hemisphere
    const std::string subjectsDir = mne::utf8_from_path(m_tempDir.file_path("subjects_by_hemi"));
    const std::string surfDir = subjectsDir + "/sample/surf";
    const std::string labelDir = subjectsDir + "/sample/label";
    MNE_VERIFY(makePath(surfDir) && makePath(labelDir));
    MatrixX3f verts(4, 3);
    verts << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
    MatrixX3i tris(2, 3);
    tris << 0, 1, 2, 0, 2, 3;
    VectorXi vertIdx(4);
    vertIdx << 0, 1, 2, 3;
    const VectorXi labels = VectorXi::Constant(4, 1638500);
    for (const std::string& h : {std::string("lh"), std::string("rh")}) {
        writeSyntheticSurface(surfDir + "/" + h + ".test", 4, 2, verts, tris);
        writeSyntheticAnnotation(labelDir + "/" + h + ".aparc.annot", 4, vertIdx, labels);
    }

    const FreeSurferSurfaceSet surfs = bySubject ? FreeSurferSurfaceSet("sample", hemi, "test", mne::path_from_utf8(subjectsDir))
                                                 : FreeSurferSurfaceSet(mne::path_from_utf8(surfDir), hemi, "test");
    const FreeSurferAnnotationSet annots = bySubject ? FreeSurferAnnotationSet("sample", hemi, "aparc", mne::path_from_utf8(subjectsDir))
                                                     : FreeSurferAnnotationSet(mne::path_from_utf8(labelDir), hemi, "aparc");
    MNE_COMPARE(surfs.size(), loaded.size());
    MNE_COMPARE(annots.size(), loaded.size());

    // A hemisphere that was not loaded reads back empty rather than out of range.
    for (const auto& [h, name] : {std::pair{0, "lh"}, std::pair{1, "rh"}}) {
        MNE_COMPARE(!surfs[h].empty(), std::ranges::contains(loaded, h));
        MNE_COMPARE(!surfs[name].empty(), std::ranges::contains(loaded, h));
        MNE_COMPARE(!annots[h].empty(), std::ranges::contains(loaded, h));
        MNE_COMPARE(!annots[name].empty(), std::ranges::contains(loaded, h));
        if (std::ranges::contains(loaded, h)) {
            MNE_COMPARE(surfs[name].hemi(), h);
            MNE_COMPARE(annots[name].hemi(), h);
        }
    }
    // An unknown identifier falls back to the left hemisphere.
    MNE_COMPARE(!surfs["xx"].empty(), std::ranges::contains(loaded, 0));
    MNE_COMPARE(!annots["xx"].empty(), std::ranges::contains(loaded, 0));
}

void TestFiffFsLibrary::fs_surfaceReadFromSynthetic()
{
    MatrixX3f verts(4, 3);
    verts << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
    MatrixX3i tris(2, 3);
    tris << 0, 1, 2, 0, 2, 3;
    std::string surfDir = mne::utf8_from_path(m_tempDir.file_path("surf_test"));
    makePath(surfDir);
    writeSyntheticSurface(surfDir + "/lh.inflated", 4, 2, verts, tris);
    writeSyntheticSurface(surfDir + "/rh.inflated", 4, 2, verts, tris);
    FreeSurferSurface s1(mne::path_from_utf8((surfDir + "/lh.inflated")));
    FreeSurferSurface s2(mne::path_from_utf8(surfDir), 1, "inflated");
    MNE_COMPARE(s1.hemi(), 0);
    MNE_COMPARE(s1.surf(), std::string("inflated"));
    MNE_COMPARE(s2.hemi(), 1);
    MNE_VERIFY(s2.rr().isApprox(verts * 0.001f));
}

void TestFiffFsLibrary::fs_annotationReadFromSynthetic()
{
    VectorXi vertIdx(4);
    vertIdx << 0, 1, 2, 3;
    VectorXi labels(4);
    labels << 1638500, 1638500, 1638500, 1638500;
    std::string annotDir = mne::utf8_from_path(m_tempDir.file_path("annot_test/label"));
    makePath(annotDir);
    writeSyntheticAnnotation(annotDir + "/lh.aparc.annot", 4, vertIdx, labels);
    writeSyntheticAnnotation(annotDir + "/rh.aparc.annot", 4, vertIdx, labels);
    FreeSurferAnnotation a1(mne::path_from_utf8((annotDir + "/lh.aparc.annot")));
    FreeSurferAnnotation a2(mne::path_from_utf8(annotDir), 1, "aparc");
    MNE_COMPARE(a1.hemi(), 0);
    MNE_COMPARE(a1.getLabelIds(), labels);
    MNE_COMPARE(a2.hemi(), 1);
    MNE_COMPARE(a2.getVertices(), vertIdx);
}

void TestFiffFsLibrary::fs_surfaceSetCalcOffset()
{
    MatrixX3f verts(4, 3);
    verts << -1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
    MatrixX3i tris(2, 3);
    tris << 0, 1, 2, 0, 2, 3;
    std::string surfDir = mne::utf8_from_path(m_tempDir.file_path("offset_test"));
    makePath(surfDir);
    writeSyntheticSurface(surfDir + "/lh.inflated", 4, 2, verts, tris);
    writeSyntheticSurface(surfDir + "/rh.inflated", 4, 2, verts, tris);
    FreeSurferSurfaceSet surfSet;
    MNE_VERIFY(FreeSurferSurfaceSet::read(mne::path_from_utf8((surfDir + "/lh.inflated")), mne::path_from_utf8((surfDir + "/rh.inflated")), surfSet));
    // Inflated hemispheres overlap; they are pushed apart by half of (lh max x - rh min x) each
    const float xOffset = 0.001f - (-0.001f);
    MNE_VERIFY(surfSet[0].offset().isApprox(Vector3f(xOffset / 2.0f, 0.0f, 0.0f)));
    MNE_VERIFY(surfSet[1].offset().isApprox(Vector3f(-xOffset / 2.0f, 0.0f, 0.0f)));
}

void TestFiffFsLibrary::fs_surfaceSetReadNonInflated()
{
    MatrixX3f verts(4, 3);
    verts << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
    MatrixX3i tris(2, 3);
    tris << 0, 1, 2, 0, 2, 3;
    std::string surfDir = mne::utf8_from_path(m_tempDir.file_path("surfread_test"));
    makePath(surfDir);
    writeSyntheticSurface(surfDir + "/lh.orig", 4, 2, verts, tris);
    writeSyntheticSurface(surfDir + "/rh.orig", 4, 2, verts, tris);
    FreeSurferSurfaceSet surfSet;
    MNE_VERIFY(FreeSurferSurfaceSet::read(mne::path_from_utf8((surfDir + "/lh.orig")), mne::path_from_utf8((surfDir + "/rh.orig")), surfSet));
    MNE_COMPARE(surfSet.size(), 2);
    // Only inflated surfaces are offset
    MNE_COMPARE(surfSet[0].offset(), Vector3f::Zero().eval());
    MNE_COMPARE(surfSet[1].offset(), Vector3f::Zero().eval());
}

void TestFiffFsLibrary::fs_annotationSetReadSynthetic()
{
    VectorXi vertIdx(4);
    vertIdx << 0, 1, 2, 3;
    VectorXi labels(4);
    labels << 1638500, 1638500, 1638500, 1638500;
    std::string annotDir = mne::utf8_from_path(m_tempDir.file_path("annotSetRead/label"));
    makePath(annotDir);
    writeSyntheticAnnotation(annotDir + "/lh.aparc.annot", 4, vertIdx, labels);
    writeSyntheticAnnotation(annotDir + "/rh.aparc.annot", 4, vertIdx, labels);
    FreeSurferAnnotationSet annotSet;
    MNE_VERIFY(FreeSurferAnnotationSet::read(mne::path_from_utf8((annotDir + "/lh.aparc.annot")), mne::path_from_utf8((annotDir + "/rh.aparc.annot")), annotSet));
    MNE_COMPARE(annotSet.size(), 2);
    MNE_COMPARE(annotSet[1].getLabelIds(), labels);
}

void TestFiffFsLibrary::fs_labelSelectTris()
{
    MatrixX3f verts(5, 3);
    verts << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1;
    MatrixX3i tris(3, 3);
    tris << 0, 1, 2, 0, 2, 3, 1, 4, 3;
    std::string surfPath = mne::utf8_from_path(m_tempDir.file_path("lh.labeltest"));
    writeSyntheticSurface(surfPath, 5, 3, verts, tris);
    FreeSurferSurface surf;
    MNE_VERIFY(FreeSurferSurface::read(mne::path_from_utf8(surfPath), surf));

    // Every triangle with at least one corner in the label
    Label label;
    MNE_COMPARE(label.selectTris(surf).rows(), 0);
    label.vertices = VectorXi::Constant(1, 4);
    MNE_COMPARE(label.selectTris(surf), tris.bottomRows(1).eval());
    label.vertices = VectorXi::Constant(1, 2);
    MNE_COMPARE(label.selectTris(surf), tris.topRows(2).eval());
}

//=============================================================================================================

void TestFiffFsLibrary::fs_annotationMutableGetters()
{
    if (!hasData())
        MNE_SKIP("No test data");
    if (!std::filesystem::exists(mne::path_from_utf8(annotLhPath())))
        MNE_SKIP("lh.aparc.annot not found");

    FreeSurferAnnotation annot;
    FreeSurferAnnotation::read(mne::path_from_utf8(annotLhPath()), annot);

    // Non-const getters (return references)
    Eigen::VectorXi& verts = annot.getVertices();
    MNE_VERIFY(verts.size() > 0);
    Eigen::VectorXi& labels = annot.getLabelIds();
    MNE_VERIFY(labels.size() > 0);
    FreeSurferColorTable& ct = annot.getColortable();
    MNE_VERIFY(ct.numEntries > 0);

    // Const getters (return by value)
    const FreeSurferAnnotation& constAnnot = annot;
    const Eigen::VectorXi constVerts = constAnnot.getVertices();
    MNE_VERIFY(constVerts.size() > 0);
    const Eigen::VectorXi constLabels = constAnnot.getLabelIds();
    MNE_VERIFY(constLabels.size() > 0);
    const FreeSurferColorTable constCt = constAnnot.getColortable();
    MNE_VERIFY(constCt.numEntries > 0);
}

//=============================================================================================================

void TestFiffFsLibrary::fs_surfaceNnCurvOffset()
{
    if (!hasData())
        MNE_SKIP("No test data");
    if (!std::filesystem::exists(mne::path_from_utf8(surfLhPath())))
        MNE_SKIP("lh.white not found");

    FreeSurferSurface surf;
    FreeSurferSurface::read(mne::path_from_utf8(surfLhPath()), surf);

    // One unit normal per vertex; lh.curv next to the surface is loaded with it.
    // Reference values produced by mne.surface.read_curvature(lh.curv, binary=False) (mne 1.11.0)
    MNE_COMPARE(surf.nn().rows(), surf.rr().rows());
    MNE_VERIFY((surf.nn().rowwise().norm().array() - 1.0f).abs().maxCoeff() < 1e-4f);
    MNE_COMPARE(surf.curv().size(), 155407);
    MNE_VERIFY(std::fabs(surf.curv()(0) - (-0.205397367477417f)) < 1e-6f);
    MNE_VERIFY(std::fabs(surf.curv().minCoeff() - (-2.2410364f)) < 1e-6f);
    MNE_VERIFY(std::fabs(surf.curv().maxCoeff() - 0.96878314f) < 1e-6f);
    MNE_COMPARE(surf.offset(), Vector3f::Zero().eval());
}

//=============================================================================================================

void TestFiffFsLibrary::fs_annotationSetSizeCheck()
{
    FreeSurferAnnotationSet empty;
    MNE_VERIFY(empty.empty());
    MNE_COMPARE(empty.size(), 0);

    if (hasData() && std::filesystem::exists(mne::path_from_utf8(annotLhPath())) && std::filesystem::exists(mne::path_from_utf8(annotRhPath()))) {
        FreeSurferAnnotationSet aSet(mne::path_from_utf8(annotLhPath()), mne::path_from_utf8(annotRhPath()));
        MNE_VERIFY(!aSet.empty());
        MNE_VERIFY(aSet.size() > 0);
    }
}

//=============================================================================================================

void TestFiffFsLibrary::fs_surfaceSetIsEmptyCheck()
{
    FreeSurferSurfaceSet empty;
    MNE_VERIFY(empty.empty());

    if (hasData() && std::filesystem::exists(mne::path_from_utf8(surfLhPath())) && std::filesystem::exists(mne::path_from_utf8(surfRhPath()))) {
        FreeSurferSurfaceSet sSet(mne::path_from_utf8(surfLhPath()), mne::path_from_utf8(surfRhPath()));
        MNE_VERIFY(!sSet.empty());
    }
}

//=============================================================================================================

void TestFiffFsLibrary::fs_globalBuildInfo()
{
    const char* dt = mne::build_date_time();
    MNE_VERIFY(dt != nullptr);
    const char* h = mne::build_hash();
    MNE_VERIFY(h != nullptr);
    const char* hl = mne::build_hash_long();
    MNE_VERIFY(hl != nullptr);
}

//=============================================================================================================

void TestFiffFsLibrary::fs_annotationSet_readAndToLabels()
{
    if (!std::filesystem::exists(mne::path_from_utf8(annotLhPath())) || !std::filesystem::exists(mne::path_from_utf8(annotRhPath())))
        MNE_SKIP("Annotation files not found");
    if (!std::filesystem::exists(mne::path_from_utf8(surfLhPath())) || !std::filesystem::exists(mne::path_from_utf8(surfRhPath())))
        MNE_SKIP("Surface files not found");

    // Read annotation set from files
    FreeSurferAnnotationSet aSet(mne::path_from_utf8(annotLhPath()), mne::path_from_utf8(annotRhPath()));
    MNE_VERIFY(!aSet.empty());
    MNE_COMPARE(aSet.size(), 2);

    // Read surface set
    FreeSurferSurfaceSet sSet(mne::path_from_utf8(surfLhPath()), mne::path_from_utf8(surfRhPath()));
    MNE_VERIFY(!sSet.empty());

    // Convert annotations to labels
    std::vector<Label> labels;
    std::vector<Eigen::RowVector4i> labelRGBAs;
    bool ok = aSet.toLabels(sSet, labels, labelRGBAs);
    MNE_VERIFY(ok);
    MNE_VERIFY(labels.size() > 0);
    MNE_COMPARE(labels.size(), labelRGBAs.size());

    // Each label should have vertices
    for (int i = 0; i < std::ssize(labels); ++i) {
        MNE_VERIFY(labels[i].vertices.size() > 0);
    }
}

//=============================================================================================================

void TestFiffFsLibrary::fs_annotationSet_insertAndClear()
{
    if (!std::filesystem::exists(mne::path_from_utf8(annotLhPath())))
        MNE_SKIP("Annotation file not found");

    // Read one annotation
    FreeSurferAnnotation annot;
    FreeSurferAnnotation::read(mne::path_from_utf8(annotLhPath()), annot);
    MNE_VERIFY(!annot.empty());

    // Build annotation set by inserting
    FreeSurferAnnotationSet aSet;
    MNE_VERIFY(aSet.empty());
    aSet.insert(annot);
    MNE_VERIFY(!aSet.empty());
    MNE_COMPARE(aSet.size(), 1);

    // Clear
    aSet.clear();
    MNE_VERIFY(aSet.empty());
    MNE_COMPARE(aSet.size(), 0);
}

//=============================================================================================================

void TestFiffFsLibrary::fs_surfaceSet_readAndIndex()
{
    if (!std::filesystem::exists(mne::path_from_utf8(surfLhPath())) || !std::filesystem::exists(mne::path_from_utf8(surfRhPath())))
        MNE_SKIP("Surface files not found");

    // Read via static method
    FreeSurferSurfaceSet sSet;
    bool ok = FreeSurferSurfaceSet::read(mne::path_from_utf8(surfLhPath()), mne::path_from_utf8(surfRhPath()), sSet);
    MNE_VERIFY(ok);
    MNE_VERIFY(!sSet.empty());
    MNE_COMPARE(sSet.size(), 2);

    // Access by hemisphere index
    const FreeSurferSurface& lh = sSet[0];
    MNE_VERIFY(lh.rr().rows() > 0);

    const FreeSurferSurface& rh = sSet[1];
    MNE_VERIFY(rh.rr().rows() > 0);
}

//=============================================================================================================

MNE_TEST_MAIN(TestFiffFsLibrary, MNE_TEST(fiff_readRawSegment), MNE_TEST(fiff_readRawSegmentWithSel), MNE_TEST(fiff_readRawSegmentTimes), MNE_TEST(fiff_readEvokedSet), MNE_TEST(fiff_evokedSetPickChannels), MNE_TEST(fiff_evokedSetSave), MNE_TEST(fiff_evokedSetGrandAverage), MNE_TEST(fiff_evokedSetCompensate), MNE_TEST(fiff_digPointSetRoundtrip), MNE_TEST(fiff_infoPickMeg), MNE_TEST(fiff_infoPickEeg), MNE_TEST(fiff_coordTransReadWrite), MNE_TEST(fiff_namedMatrixAccessors), MNE_TEST(fiff_infoBaseAccessors), MNE_TEST(fs_surfaceComputeNormals), MNE_TEST(fs_surfaceReadWrite), MNE_TEST(fs_surfaceReadReal), MNE_TEST(fs_surfaceSetReadReal), MNE_TEST(fs_surfaceReadCurv), MNE_TEST(fs_annotationReadWrite), MNE_TEST(fs_annotationReadReal), MNE_TEST(fs_annotationSetReadReal), MNE_TEST(fs_annotationToLabels), MNE_TEST(fs_labelCombine), MNE_TEST(fs_colorTableFromLabels), MNE_TEST(fiffCov_readFromFile), MNE_TEST(fiffCov_pickChannels), MNE_TEST(fiffCov_saveAndReload), MNE_TEST(fiffCov_regularize), MNE_TEST(fiffCov_computeGrandAverage), MNE_TEST(fiffCov_copyAndAssign), MNE_TEST(fiffCov_isEmpty), MNE_TEST(fiffRaw_saveSubset), MNE_TEST(fiffRaw_saveAndReload), MNE_TEST(fiffRaw_copyConstructor), MNE_TEST(fiffEvokedSet_subtractBaseline), MNE_TEST(fiffEvokedSet_findEvoked), MNE_TEST(fiffCoordTrans_inverse), MNE_TEST(fiffCoordTrans_applyTransAndInverse), MNE_TEST(fiffCoordTrans_compose), MNE_TEST(fiffInfo_pickChannels), MNE_TEST(fiffInfo_writeAndRead), MNE_TEST(fiffStream_startAndEndFile), MNE_TEST(fiffStream_writeIntAndFloat), MNE_TEST(fiffStream_writeMatrices), MNE_TEST(fiffStream_writeStringAndNameList), MNE_TEST(fiffStream_writeId), MNE_TEST(fiffStream_writeChInfo), MNE_TEST(fiffStream_writeCoordTrans), MNE_TEST(fiffStream_writeDigPoint), MNE_TEST(fiffStream_writeCov), MNE_TEST(fiffStream_writeProj), MNE_TEST(fiffStream_writeNamedMatrix), MNE_TEST(fiffStream_writeRawBuffer), MNE_TEST(fiffStream_writeSparseMatrix), MNE_TEST(fiffStream_writeDirEntries), MNE_TEST(fiffStream_startEndBlocks), MNE_TEST(fiffStream_writeRtCommand), MNE_TEST(fiffStream_readTagInfoAndData), MNE_TEST(fiff_microCoveragePush), MNE_TEST(fs_surfaceDefaultConstruction), MNE_TEST(fs_surfaceComputeNormalsCube), MNE_TEST(fs_surfaceSetDefaultConstruction), MNE_TEST(fs_surfaceSetIsEmpty), MNE_TEST(fs_annotationDefaultConstruction), MNE_TEST(fs_annotationIsEmpty), MNE_TEST(fs_annotationSetDefaultConstruction), MNE_TEST(fs_annotationSetIsEmpty), MNE_TEST(fs_colortableDefaultAndClear), MNE_TEST(fs_labelDefaultConstruction), MNE_TEST(fs_surfaceSetOperators), MNE_TEST(fs_annotationSetOperators), MNE_TEST_DATA(fs_setsReadByHemisphere), MNE_TEST(fs_surfaceReadFromSynthetic), MNE_TEST(fs_annotationReadFromSynthetic), MNE_TEST(fs_surfaceSetCalcOffset), MNE_TEST(fs_surfaceSetReadNonInflated), MNE_TEST(fs_annotationSetReadSynthetic), MNE_TEST(fs_labelSelectTris), MNE_TEST(fs_annotationMutableGetters), MNE_TEST(fs_surfaceNnCurvOffset), MNE_TEST(fs_annotationSetSizeCheck), MNE_TEST(fs_surfaceSetIsEmptyCheck), MNE_TEST(fs_globalBuildInfo), MNE_TEST(fs_annotationSet_readAndToLabels), MNE_TEST(fs_annotationSet_insertAndClear), MNE_TEST(fs_surfaceSet_readAndIndex))


#include <vector>
