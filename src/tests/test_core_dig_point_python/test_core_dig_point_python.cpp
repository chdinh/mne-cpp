//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_core_dig_point_python.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     July, 2026
 * @brief    Cross validates the digitizer point reader against mne-python.
 *
 * Digitizer points are what tie the head to the sensor array. If they are read
 * wrong the coregistration is wrong, and every source estimate downstream is
 * placed in the wrong spot while looking entirely plausible. The cardinal
 * points matter most: nasion, LPA and RPA define the head coordinate frame
 * itself, so swapping two of them mirrors the head without any obvious symptom.
 *
 * Reference values below come from mne.io.read_raw_fif on the same file:
 *
 *   n points     146
 *   by kind      cardinal 3, HPI 4, EEG 61, extra 78
 *   coord frame  4 (FIFFV_COORD_HEAD) for every point
 *   sum of r     13.621201586968
 *   sum of ident 4927
 *   nasion  (ident 1) (-0.07137660682201385,   0.0,                  5.122274160385132e-09)
 *   LPA     (ident 2) ( 3.725290298461914e-09, 0.10260561108589172,  4.190951585769653e-09)
 *   RPA     (ident 3) ( 0.07526767998933792,   0.0,                  5.587935447692871e-09)
 *
 * The cardinal coordinates are quoted at full precision on purpose. Two of them
 * are around 1e-9, so reference values rounded for readability are not merely
 * imprecise, they are indistinguishable from zero under any tolerance loose
 * enough to accept them.
 *
 * Note that mne-python numbers EEG points as kind 3 and extra points as kind 4,
 * matching FIFFV_POINT_EEG and FIFFV_POINT_EXTRA.
 *
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/channels/dig_montage.h>
#include <mne/core/dig_point_set.h>
#include <mne/core/dig_point.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/core/transform.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/io/fiff/fiff_dig_io.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/byte_stream.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include <format>
#include <cstdint>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
/**
 * DECLARE CLASS TestCoreDigPointPython
 *
 * @brief The TestCoreDigPointPython class checks the digitizer reader against mne-python.
 */
class TestCoreDigPointPython
{
public:
    TestCoreDigPointPython() = default;

private:
    static std::string rawPath();

    DigPointSet m_dig;

public:
    void initTestCase();
    void countByKind_matchesPython_data();
    void countByKind_matchesPython();
    void cardinals_matchPython_data();
    void cardinals_matchPython();
    void allPoints_matchPython();
    void coordFrame_isHeadEverywhere();
    void writeRoundTrip();
    void polhemusIsotrak_matchesPython_data();
    void polhemusIsotrak_matchesPython();
    void polhemusFastscan_matchesPython_data();
    void polhemusFastscan_matchesPython();
    void polhemusReaders_rejectBadInput();
    void montageReaders_matchPython_data();
    void montageReaders_matchPython();
    void montageReaders_rejectBadInput();
};

//=============================================================================================================
// DEFINE METHODS
//=============================================================================================================

std::string TestCoreDigPointPython::rawPath()
{
    return mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif";
}

//=============================================================================================================

void TestCoreDigPointPython::initTestCase()
{
    if (!std::filesystem::exists(mne::path_from_utf8(rawPath()))) {
        MNE_SKIP("Raw test data not found");
    }

    m_dig = read_dig_fif(rawPath()).value();

    MNE_COMPARE(m_dig.size(), 146);
}

//=============================================================================================================

void TestCoreDigPointPython::countByKind_matchesPython_data()
{
    mne::test::add_column<int>("kind");
    mne::test::add_column<int>("count");

    // A reader that silently dropped one class of point still returns a
    // plausible looking set, so the counts are checked per kind rather than
    // only in total.
    mne::test::new_row("cardinal") << static_cast<int>(FIFFV_POINT_CARDINAL) << 3;
    mne::test::new_row("hpi") << static_cast<int>(FIFFV_POINT_HPI) << 4;
    mne::test::new_row("eeg") << static_cast<int>(FIFFV_POINT_EEG) << 61;
    mne::test::new_row("extra") << static_cast<int>(FIFFV_POINT_EXTRA) << 78;
}

//=============================================================================================================

void TestCoreDigPointPython::countByKind_matchesPython()
{
    MNE_FETCH(int, kind);
    MNE_FETCH(int, count);

    int found = 0;
    for (std::int32_t i = 0; i < std::ssize(m_dig); ++i) {
        if (m_dig[i].kind == kind) {
            ++found;
        }
    }

    MNE_COMPARE(found, count);
}

//=============================================================================================================

void TestCoreDigPointPython::cardinals_matchPython_data()
{
    mne::test::add_column<int>("ident");
    mne::test::add_column<std::string>("name");
    mne::test::add_column<double>("x");
    mne::test::add_column<double>("y");
    mne::test::add_column<double>("z");

    // These three define the head coordinate frame. Checking them individually
    // rather than through a sum is deliberate: swapping two cardinals leaves
    // any aggregate unchanged while mirroring the head.
    mne::test::new_row("nasion") << 1 << "nasion"
                                 << -0.07137660682201385 << 0.0 << 5.122274160385132e-09;
    mne::test::new_row("lpa") << 2 << "LPA"
                              << 3.725290298461914e-09 << 0.10260561108589172 << 4.190951585769653e-09;
    mne::test::new_row("rpa") << 3 << "RPA"
                              << 0.07526767998933792 << 0.0 << 5.587935447692871e-09;
}

//=============================================================================================================

void TestCoreDigPointPython::cardinals_matchPython()
{
    MNE_FETCH(int, ident);
    MNE_FETCH(std::string, name);
    MNE_FETCH(double, x);
    MNE_FETCH(double, y);
    MNE_FETCH(double, z);

    bool found = false;
    for (std::int32_t i = 0; i < std::ssize(m_dig); ++i) {
        const DigPoint& p = m_dig[i];
        if (p.kind != FIFFV_POINT_CARDINAL || p.ident != ident) {
            continue;
        }

        found = true;

        // The file stores these as 32 bit floats and the expected values above
        // are the exact doubles those floats widen to, so the comparison is for
        // equality. Anything looser would tolerate a genuinely different point:
        // the cardinals are only about 10 cm apart, and two of the coordinates
        // here are around 1e-9, so a tolerance of 1e-9 would call them equal to
        // zero. That is what an earlier version of this test did, which is why
        // the values are written out in full rather than rounded.
        const double dx = std::fabs(static_cast<double>(p.r[0]) - x);
        const double dy = std::fabs(static_cast<double>(p.r[1]) - y);
        const double dz = std::fabs(static_cast<double>(p.r[2]) - z);

        MNE_VERIFY2(dx == 0.0 && dy == 0.0 && dz == 0.0,
                    std::format("{} is at ({:.17e}, {:.17e}, {:.17e}), mne-python says ({:.17e}, {:.17e}, {:.17e})", name, static_cast<double>(p.r[0]), static_cast<double>(p.r[1]), static_cast<double>(p.r[2]), x, y, z));
        break;
    }

    MNE_VERIFY2(found, std::format("cardinal point {} is missing", name));
}

//=============================================================================================================

void TestCoreDigPointPython::allPoints_matchPython()
{
    // Summing every coordinate pins all 146 points rather than the handful
    // checked individually above, so a point read at the wrong offset shows up.
    double rSum = 0.0;
    int identSum = 0;
    for (std::int32_t i = 0; i < std::ssize(m_dig); ++i) {
        const DigPoint& p = m_dig[i];
        rSum += static_cast<double>(p.r[0]) + static_cast<double>(p.r[1]) + static_cast<double>(p.r[2]);
        identSum += static_cast<int>(p.ident);
    }

    const double expRSum = 13.621201586968;
    MNE_VERIFY2(std::fabs(rSum - expRSum) < 1.0e-6,
                std::format("coordinates sum to {:.12f}, mne-python says {:.12f}", rSum, expRSum));

    // The idents distinguish points of the same kind. If they were lost or
    // renumbered the coordinates could still be right while the points became
    // unidentifiable.
    MNE_COMPARE(identSum, 4927);
}

//=============================================================================================================

void TestCoreDigPointPython::writeRoundTrip()
{
    // The written isotrak file reads back with every point; mne.channels.read_dig_fif reads it too (146 points).
    mne::TemporaryDirectory dir;
    const std::string path = mne::utf8_from_path(dir.file_path("dig.fif"));
    MNE_VERIFY(write_dig(path, m_dig).has_value());
    const DigPointSet back = read_dig_fif(path).value();
    MNE_COMPARE(back.size(), m_dig.size());
    for (std::int32_t i = 0; i < std::ssize(m_dig); ++i) {
        MNE_COMPARE(back[i].kind, m_dig[i].kind);
        MNE_COMPARE(back[i].ident, m_dig[i].ident);
        for (int c = 0; c < 3; ++c)
            MNE_COMPARE(back[i].r[c], m_dig[i].r[c]);
    }

    MNE_COMPARE(write_dig(std::filesystem::path(), m_dig).error().code, mne::ErrorCode::Io);
    MNE_COMPARE(write_dig(dir.file_path("missing/dig.fif"), m_dig).error().code, mne::ErrorCode::NotFound);
    MNE_COMPARE(write_dig(dir.path(), m_dig).error().code, mne::ErrorCode::Io);
    MNE_VERIFY_THROWS_EXCEPTION(mne::Error, std::ignore = read_dig_fif(dir.file_path("absent.fif")).value());

    // FIFF_MNE_COORD_FRAME in the isotrak block puts every point into that frame, as mne's _read_dig_fif
    const std::string framed = mne::utf8_from_path(dir.file_path("framed.fif"));
    auto stream = FIFFStream::start_file(framed);
    stream->start_block(FIFFB_MEAS);
    stream->start_block(FIFFB_MEAS_INFO);
    stream->start_block(FIFFB_ISOTRAK);
    stream->write_dig_point(m_dig[0]);
    const fiff_int_t mri = FIFFV_COORD_MRI;
    stream->write_int(FIFF_MNE_COORD_FRAME, &mri);
    stream->write_dig_point(m_dig[1]);
    stream->end_block(FIFFB_ISOTRAK);
    stream->end_block(FIFFB_MEAS_INFO);
    stream->end_block(FIFFB_MEAS);
    stream->end_file();
    stream.reset();
    const DigPointSet inMri = read_dig_fif(framed).value();
    MNE_COMPARE(inMri.size(), 2);
    MNE_COMPARE(inMri[0].coord_frame, FIFFV_COORD_MRI);
    MNE_COMPARE(inMri[1].coord_frame, FIFFV_COORD_MRI);

    // A transform and its inverse cancel
    DigPointSet moved = inMri;
    mne::Transform shift;
    shift.trans = mne::identity_transform<float>();
    mne::matrix_view(shift.trans)[0, 3] = 0.5f;
    shift.invtrans = mne::identity_transform<float>();
    mne::matrix_view(shift.invtrans)[0, 3] = -0.5f;
    moved.apply_transform(shift);
    MNE_COMPARE(moved[0].r[0], inMri[0].r[0] + 0.5f);
    moved.apply_transform(shift, true);
    MNE_VERIFY(std::abs(moved[0].r[0] - inMri[0].r[0]) < 1e-6f);
}

//=============================================================================================================

void TestCoreDigPointPython::coordFrame_isHeadEverywhere()
{
    // Every point in this file is in head coordinates. A point left in device
    // or unknown coordinates would be silently combined with the rest and
    // shift the coregistration.
    for (std::int32_t i = 0; i < std::ssize(m_dig); ++i) {
        const DigPoint& p = m_dig[i];
        MNE_VERIFY2(p.coord_frame == FIFFV_COORD_HEAD,
                    std::format("point {} is in coordinate frame {}, expected {} (head)", i, p.coord_frame, FIFFV_COORD_HEAD));
    }
}

//=============================================================================================================

namespace
{

// Digitizer files in data/: the Polhemus ones are mne-python's own (mne/io/kit/tests/data, BSD-3-Clause).
std::filesystem::path digFile(const std::string& name)
{
    return (std::string(DIG_DATA_DIR "/") + name);
}

std::vector<std::string> stdNames(const mne::StringList& names)
{
    std::vector<std::string> result;
    for (const std::string& name : names)
        result.push_back(name);
    return result;
}

using Point = std::vector<double>;

void compareRows(const Point& actual, const Point& expected, const char* what)
{
    for (int c = 0; c < 3; ++c) {
        MNE_VERIFY2(std::fabs(actual[c] - expected[c]) <= 1e-6 * std::fabs(expected[c]) + 1e-12,
                    std::format("{}[{}] is {:.10g}, mne-python says {:.10g}", what, c, actual[c], expected[c]));
    }
}

} // namespace

//=============================================================================================================

void TestCoreDigPointPython::polhemusIsotrak_matchesPython_data()
{
    // Reference values produced by mne.channels.read_dig_polhemus_isotrak:
    // cardinals (LPA, nasion, RPA) first, then the points as HPI coils (.elp),
    // head shape (.hsp) or, with channel names, EEG electrodes numbered by the
    // last three characters of the names when all of them are numbers.
    mne::test::add_column<std::string>("file");
    mne::test::add_column<mne::StringList>("chNames");
    mne::test::add_column<std::string>("unit");
    mne::test::add_column<int>("count");
    mne::test::add_column<std::vector<int>>("kindIdents");
    mne::test::add_column<Point>("first");
    mne::test::add_column<Point>("last");
    mne::test::add_column<Point>("sum");

    const Point lpa{-2.1075e-04, 8.0793e-02, -7.5894e-19};
    const Point elpLast{0.10746, -0.034116, 0.031846};
    const Point elpSum{0.4516462, 0.01879889999999999, 0.07785065};
    mne::test::new_row("elp as HPI") << "test.elp" << mne::StringList() << "m" << 8
                                     << std::vector<int>{1, 1, 1, 2, 1, 3, 2, 1, 2, 2, 2, 3, 2, 4, 2, 5} << lpa << elpLast << elpSum;
    mne::test::new_row("elp as named EEG") << "test.elp" << mne::StringList{"Fp1", "Fp2", "Cz", "O1", "O2"} << "m" << 8
                                           << std::vector<int>{1, 1, 1, 2, 1, 3, 3, 1, 3, 2, 3, 3, 3, 4, 3, 5} << lpa << elpLast << elpSum;
    mne::test::new_row("elp as numbered EEG in mm")
        << "test.elp" << mne::StringList{"EEG 003", "EEG 007", "EEG 011", "EEG 012", "EEG 020"} << "mm" << 8
        << std::vector<int>{1, 1, 1, 2, 1, 3, 3, 3, 3, 7, 3, 11, 3, 12, 3, 20}
        << Point{-2.1075e-07, 8.0793e-05, -7.5894e-22} << Point{1.0746e-04, -3.4116e-05, 3.1846e-05}
        << Point{4.516462e-04, 1.8798899999999994e-05, 7.785065e-05};
    mne::test::new_row("hsp as head shape") << "test.hsp" << mne::StringList() << "m" << 503
                                            << std::vector<int>{1, 1, 1, 2, 1, 3, 4, 1, 4, 2, 4, 3, 4, 4} << lpa << Point{0.014196, -0.078057, 0.074778}
                                            << Point{-6.573226000000002, -37.38123799999998, 37.735278999999984};
}

//=============================================================================================================

void TestCoreDigPointPython::polhemusIsotrak_matchesPython()
{
    MNE_FETCH(std::string, file);
    MNE_FETCH(mne::StringList, chNames);
    MNE_FETCH(std::string, unit);
    MNE_FETCH(int, count);
    MNE_FETCH(std::vector<int>, kindIdents);
    MNE_FETCH(Point, first);
    MNE_FETCH(Point, last);
    MNE_FETCH(Point, sum);

    const auto montage = read_dig_polhemus_isotrak(digFile(file), stdNames(chNames), unit);
    MNE_VERIFY(montage.has_value());
    MNE_COMPARE(montage->ch_names, stdNames(chNames));
    const DigPointSet& dig = montage->dig;
    MNE_COMPARE(dig.size(), std::size_t(count));
    for (std::size_t i = 0; i < kindIdents.size() / 2; ++i) {
        MNE_COMPARE(dig[i].kind, kindIdents[2 * i]);
        MNE_COMPARE(dig[i].ident, kindIdents[2 * i + 1]);
    }
    Point total{0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < dig.size(); ++i) {
        MNE_COMPARE(dig[i].coord_frame, FIFFV_COORD_UNKNOWN);
        for (int c = 0; c < 3; ++c)
            total[c] += dig[i].r[c];
    }
    if (kindIdents.size() / 2 < dig.size()) // head shape points are numbered 1..n after the cardinals
        MNE_COMPARE(dig.back().ident, static_cast<int>(dig.size()) - 3);
    compareRows({dig[0].r[0], dig[0].r[1], dig[0].r[2]}, first, "first point");
    const DigPoint& end = dig[dig.size() - 1];
    compareRows({end.r[0], end.r[1], end.r[2]}, last, "last point");
    compareRows(total, sum, "sum");
}

//=============================================================================================================

void TestCoreDigPointPython::polhemusFastscan_matchesPython_data()
{
    // Reference values produced by mne.channels.read_polhemus_fastscan (millimetres -> metres).
    mne::test::add_column<std::string>("file");
    mne::test::add_column<int>("count");
    mne::test::add_column<Point>("first");
    mne::test::add_column<Point>("last");
    mne::test::add_column<Point>("sum");

    mne::test::new_row("electrodes") << "test_elp.txt" << 8 << Point{0.001393, 0.0131613, -0.0046967}
                                     << Point{-0.0277519, 0.0452628, -0.0222407}
                                     << Point{-0.32169220000000004, 0.05751710000000002, 0.24655119999999997};
    mne::test::new_row("head shape") << "test_hsp.txt" << 500 << Point{-0.10693, 0.0998, 0.06881} << Point{-0.12335, 0.08139, 0.02279}
                                     << Point{-70.54912999999995, 38.24442999999999, 21.787739999999992};
}

//=============================================================================================================

void TestCoreDigPointPython::polhemusFastscan_matchesPython()
{
    MNE_FETCH(std::string, file);
    MNE_FETCH(int, count);
    MNE_FETCH(Point, first);
    MNE_FETCH(Point, last);
    MNE_FETCH(Point, sum);

    const auto read = read_polhemus_fastscan(digFile(file));
    MNE_VERIFY(read.has_value());
    const Eigen::MatrixX3d& points = *read;
    MNE_COMPARE(points.rows(), count);
    compareRows({points(0, 0), points(0, 1), points(0, 2)}, first, "first point");
    compareRows({points(count - 1, 0), points(count - 1, 1), points(count - 1, 2)}, last, "last point");
    const Eigen::RowVector3d total = points.colwise().sum();
    compareRows({total(0), total(1), total(2)}, sum, "sum");

    // In metres the same file is a thousand times larger
    const auto metres = read_polhemus_fastscan(digFile(file), "m");
    MNE_VERIFY(metres.has_value());
    MNE_VERIFY(metres->isApprox(1000.0 * points));
}

//=============================================================================================================

void TestCoreDigPointPython::polhemusReaders_rejectBadInput()
{
    // Each of these raises in mne-python.
    const std::vector<std::string> oneName{"Fp1"};
    MNE_COMPARE(read_dig_polhemus_isotrak(digFile("test.elp"), oneName).error().code, mne::ErrorCode::Format);
    MNE_COMPARE(read_dig_polhemus_isotrak(digFile("test.elp"), {}, "inch").error().code, mne::ErrorCode::Format);
    MNE_COMPARE(read_dig_polhemus_isotrak(digFile("test_elp.txt")).error().code, mne::ErrorCode::Format);
    MNE_COMPARE(read_dig_polhemus_isotrak(digFile("missing.hsp")).error().code, mne::ErrorCode::Io);

    // A FastSCAN file whose header does not name FastSCAN is rejected unless asked not to
    mne::TemporaryDirectory dir;
    const auto elp = mne::read_text_file(digFile("test_elp.txt"));
    MNE_VERIFY(elp.has_value());
    std::string renamed = *elp;
    for (std::size_t pos = renamed.find("FastSCAN"); pos != std::string::npos; pos = renamed.find("FastSCAN", pos))
        renamed.replace(pos, 8, "XxxxXXXX");
    const std::filesystem::path other = dir.file_path("other.txt");
    MNE_VERIFY(mne::write_text_file(other, renamed).has_value());
    MNE_VERIFY(!read_polhemus_fastscan(other).has_value());
    const auto points = read_polhemus_fastscan(other, "mm", false);
    MNE_VERIFY(points.has_value());
    MNE_COMPARE(points->rows(), 8);
    MNE_VERIFY(!read_polhemus_fastscan(digFile("test.elp")).has_value());
}

//=============================================================================================================

void TestCoreDigPointPython::montageReaders_matchPython_data()
{
    // Reference values produced by mne.channels.read_dig_captrak, read_dig_egi (whose
    // centimetres are scaled to metres here, as mne.io.read_raw_egi does),
    // read_dig_localite(nasion="Nasion", lpa="LPA", rpa="RPA") and read_dig_dat on the
    // fixtures: the cardinals, then one EEG point per name with the ident mne gives it.
    // captrak_coords.bvct and coordinates.xml are from the MNE testing dataset; the
    // Localite and Neuroscan files are the ones mne-python's own tests write.
    mne::test::add_column<std::string>("file");
    mne::test::add_column<int>("count");
    mne::test::add_column<mne::StringList>("firstLastNames");
    mne::test::add_column<std::vector<int>>("lastIdents");
    mne::test::add_column<Point>("first");
    mne::test::add_column<Point>("last");
    mne::test::add_column<Point>("sum");

    mne::test::new_row("CapTrak") << "captrak_coords.bvct" << 66 << mne::StringList{"T7", "FT8"} << std::vector<int>{65, 66}
                                  << Point{-9.189697162389295e-02, 7.105427357601002e-18, 7.815970093361102e-17}
                                  << Point{0.0911920055367091, 0.0354346303180068, 0.04959908404797406}
                                  << Point{-0.12517363475026916, 0.02491909370084076, 5.843050150410273};
    mne::test::new_row("EGI") << "coordinates.xml" << 257 << mne::StringList{"EEG 001", "EEG 257"} << std::vector<int>{256, 257}
                              << Point{-0.08592, 0.00498, -0.04128} << Point{0.0, 0.0, 0.09683}
                              << Point{-7.4940054162198066e-16, -1.4278399999999958, 0.77265999999999957};
    mne::test::new_row("Localite") << "localite.csv" << 15 << mne::StringList{"ch01", "ch15"} << std::vector<int>{14, 15}
                                   << Point{0.07196698724, -0.02988835576, 0.1136703679}
                                   << Point{-0.05582855386, -0.03477319103, 0.0258083942}
                                   << Point{-0.071353608824, -0.950737338145, 0.492984028449};
    // The repeated O2 keeps its first place and its last position; the centroid is dropped
    mne::test::new_row("Neuroscan") << "neuroscan.dat" << 1 << mne::StringList{"O2", "O2"} << std::vector<int>{3, 1}
                                    << Point{-1.0, 0.0, 0.0} << Point{0.0, 0.01, 0.02} << Point{0.0, 1.01, 0.02};
}

//=============================================================================================================

void TestCoreDigPointPython::montageReaders_matchPython()
{
    MNE_FETCH(std::string, file);
    MNE_FETCH(int, count);
    MNE_FETCH(mne::StringList, firstLastNames);
    MNE_FETCH(std::vector<int>, lastIdents);
    MNE_FETCH(Point, first);
    MNE_FETCH(Point, last);
    MNE_FETCH(Point, sum);

    const std::filesystem::path path = digFile(file);
    const auto montage = file.ends_with(".bvct") ? read_dig_captrak(path)
        : file.ends_with(".xml")                 ? read_dig_egi(path)
        : file.ends_with(".csv")                 ? read_dig_localite(path, "Nasion", "LPA", "RPA")
                                                 : read_dig_dat(path);
    MNE_VERIFY(montage.has_value());
    const std::vector<std::string>& names = montage->ch_names;
    const DigPointSet& dig = montage->dig;

    MNE_COMPARE(names.size(), std::size_t(count));
    MNE_COMPARE(names.front(), firstLastNames.front());
    MNE_COMPARE(names.back(), firstLastNames.back());
    MNE_COMPARE(dig.size(), std::size_t(count) + 3);
    const std::vector<int> cardinals{FIFFV_POINT_LPA, FIFFV_POINT_NASION, FIFFV_POINT_RPA};
    Point total{0.0, 0.0, 0.0};
    for (int i = 0; i < std::ssize(dig); ++i) {
        MNE_COMPARE(dig[i].kind, i < 3 ? FIFFV_POINT_CARDINAL : FIFFV_POINT_EEG);
        if (i < 3)
            MNE_COMPARE(dig[i].ident, cardinals[i]);
        MNE_COMPARE(dig[i].coord_frame, FIFFV_COORD_UNKNOWN);
        for (int c = 0; c < 3; ++c)
            total[c] += dig[i].r[c];
    }
    MNE_COMPARE(dig[dig.size() - 2].ident, lastIdents[0]);
    MNE_COMPARE(dig[dig.size() - 1].ident, lastIdents[1]);
    compareRows({dig[0].r[0], dig[0].r[1], dig[0].r[2]}, first, "first point");
    const DigPoint& end = dig[dig.size() - 1];
    compareRows({end.r[0], end.r[1], end.r[2]}, last, "last point");
    compareRows(total, sum, "sum");
}

//=============================================================================================================

void TestCoreDigPointPython::montageReaders_rejectBadInput()
{
    mne::TemporaryDirectory dir;
    const auto file = [&dir](const std::string& name, const std::string& content) {
        const std::filesystem::path path = dir.file_path(name);
        static_cast<void>(mne::write_text_file(path, content));
        return path;
    };
    const auto missing = [&dir](const std::string& name) {
        return dir.file_path(name);
    };

    // Isotrak .hsp: the three fiducials, then "<count> 3" and the points (in cm here)
    const std::string fiducials = "% position of fiducials\n%F 1 0 0\n%F 0 1 0\n%F 0 -1 0\n% points\n";
    const auto hsp = read_dig_polhemus_isotrak(file("a.hsp", fiducials + "2 3\n1 2 3\n4 5 6\n"), {}, "cm");
    MNE_VERIFY(hsp.has_value());
    MNE_COMPARE(hsp->dig.size(), std::size_t{5});
    MNE_COMPARE(hsp->dig[4].r[2], 0.06f);
    const auto fiducialsOnly = read_dig_polhemus_isotrak(file("b.hsp", fiducials.substr(0, fiducials.size() - 9)));
    MNE_VERIFY(fiducialsOnly.has_value());
    MNE_COMPARE(fiducialsOnly->dig.size(), std::size_t{3});
    MNE_VERIFY(!read_dig_polhemus_isotrak(file("c.hsp", fiducials + "2 4\n1 2 3 4\n")).has_value());
    MNE_VERIFY(!read_dig_polhemus_isotrak(file("d.hsp", fiducials + "2 3\n1 2 3\n")).has_value());
    MNE_VERIFY(!read_dig_polhemus_isotrak(file("e.hsp", fiducials + "x 3\n")).has_value());
    MNE_VERIFY(!read_dig_polhemus_isotrak(file("f.hsp", "% position of fiducials\n%F 1 0\n")).has_value());
    MNE_VERIFY(!read_dig_polhemus_isotrak(file("g.hsp", "no fiducials\n")).has_value());

    // FastSCAN: a known unit, a .txt that exists, three numbers per row
    MNE_VERIFY(!read_polhemus_fastscan(file("a.txt", "% FastSCAN\n1 2 3\n"), "inch").has_value());
    MNE_COMPARE(read_polhemus_fastscan(missing("missing.txt")).error().code, mne::ErrorCode::Io);
    MNE_VERIFY(!read_polhemus_fastscan(file("b.txt", "% FastSCAN\n1 2\n")).has_value());
    MNE_VERIFY(!read_polhemus_fastscan(file("c.txt", "% FastSCAN\n1 2 x\n")).has_value());

    // CapTrak: every electrode has a position, and the three fiducials are there
    const auto captrak = [](const std::string& electrodes) {
        return "<?xml version=\"1.0\"?><CapTrak><CapTrakElectrodeList>" + electrodes + "</CapTrakElectrodeList></CapTrak>";
    };
    const std::string nasion = "<CapTrakElectrode><Name>Nasion</Name><X>0</X><Y>90</Y><Z>0</Z></CapTrakElectrode>"
                               "<CapTrakElectrode><Name>LPA</Name><X>-80</X><Y>0</Y><Z>0</Z></CapTrakElectrode>";
    MNE_VERIFY(!read_dig_captrak(file("a.bvct", captrak(nasion))).has_value());
    MNE_VERIFY(!read_dig_captrak(file("b.bvct", captrak(nasion + "<CapTrakElectrode><Name>RPA</Name><X>80</X></CapTrakElectrode>"))).has_value());
    MNE_VERIFY(!read_dig_captrak(file("c.bvct", captrak(nasion).substr(0, captrak(nasion).size() - 4))).has_value());
    MNE_VERIFY(!read_dig_captrak(missing("missing.bvct")).has_value());

    // EGI: sensors of an unknown type are skipped, a sensor needs a number, all fiducials must be present
    const auto egi = [](const std::string& sensors) {
        return "<?xml version=\"1.0\"?><coordinates><sensorLayout><sensors>" + sensors + "</sensors></sensorLayout></coordinates>";
    };
    const auto sensor = [](const std::string& name, const std::string& number, int type) {
        return "<sensor><name>" + name + "</name><number>" + number + "</number><type>" + std::to_string(type) + "</type><x>1</x><y>2</y><z>3</z></sensor>";
    };
    const std::string egiFiducials = sensor("Nasion", "1", 2) + sensor("Left periauricular point", "2", 2) + sensor("Right periauricular point", "3", 2);
    const auto egiMontage = read_dig_egi(file("a.xml", egi(egiFiducials + sensor("", "4", 0) + sensor("", "5", 7) + sensor("", "6", 1))));
    MNE_VERIFY(egiMontage.has_value());
    MNE_COMPARE(egiMontage->ch_names, std::vector<std::string>({"EEG 004", "EEG 002"}));
    MNE_VERIFY(!read_dig_egi(file("b.xml", egi(egiFiducials + sensor("", "x", 0)))).has_value());
    MNE_VERIFY(!read_dig_egi(file("c.xml", egi(sensor("Nasion", "1", 2) + sensor("", "4", 0)))).has_value());

    // Localite: five comma-separated fields per row, fiducials that exist (or none asked for)
    const std::string localite = "#,name,x,y,z\n0,Nasion,0,90,0\n1,ch01,10,20,30\n\n";
    const auto csv = read_dig_localite(file("a.csv", localite), "Nasion");
    MNE_VERIFY(csv.has_value());
    MNE_COMPARE(csv->dig.size(), std::size_t{2});
    MNE_COMPARE(csv->dig[0].ident, FIFFV_POINT_NASION);
    MNE_COMPARE(read_dig_localite(file("b.csv", localite), "Nasion", "LPA", "RPA").error().code, mne::ErrorCode::NotFound);
    MNE_COMPARE(read_dig_localite(file("c.csv", localite + "2,ch02,1,2\n"), "Nasion").error().code, mne::ErrorCode::Format);
    MNE_COMPARE(read_dig_localite(missing("missing.csv"), "Nasion", "LPA", "RPA").error().code, mne::ErrorCode::Io);

    // Neuroscan .dat: "name number x y z" rows; without fiducials only the electrodes remain
    const auto dat = read_dig_dat(file("a.dat", "Fz 1 0 1 2\n"));
    MNE_VERIFY(dat.has_value());
    MNE_COMPARE(dat->dig.size(), std::size_t{1});
    MNE_COMPARE(dat->dig[0].kind, FIFFV_POINT_EEG);
    MNE_COMPARE(dat->ch_names, std::vector<std::string>{"Fz"});
    MNE_VERIFY(!read_dig_dat(file("b.dat", "Fz 1 0 1\n")).has_value());
    MNE_VERIFY(!read_dig_dat(file("c.dat", "Fz 1 0 x 2\n")).has_value());
    MNE_COMPARE(read_dig_dat(missing("missing.dat")).error().code, mne::ErrorCode::Io);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestCoreDigPointPython, MNE_TEST_DATA(countByKind_matchesPython), MNE_TEST_DATA(cardinals_matchPython), MNE_TEST(allPoints_matchPython), MNE_TEST(coordFrame_isHeadEverywhere), MNE_TEST(writeRoundTrip), MNE_TEST_DATA(polhemusIsotrak_matchesPython), MNE_TEST_DATA(polhemusFastscan_matchesPython), MNE_TEST(polhemusReaders_rejectBadInput), MNE_TEST_DATA(montageReaders_matchPython), MNE_TEST(montageReaders_rejectBadInput))
