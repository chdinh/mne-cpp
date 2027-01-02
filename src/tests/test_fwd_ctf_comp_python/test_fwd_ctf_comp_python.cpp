//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_fwd_ctf_comp_python.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     October 2026
 * @brief    CTF gradient compensation cross-validated against mne-python.
 *
 * data/ctf_grade{0,1,3}_raw.fif hold the same 36 channels x 21 samples of
 * mne-python's test_ctf_comp_raw.fif (7 MEG + 29 reference channels).
 * make_ctf_comp_fixtures.py wrote the grade-3 original and mne-python's
 * apply_gradient_compensation(0 | 1) results. Each test opens one file,
 * switches it to another grade in MNE-CPP and compares the data with the
 * file mne-python wrote at that grade (Raw::apply_gradient_compensation,
 * mne-python's make_compensator). detail::FilteredRawReader reads the data at the grade of
 * the file and must give the stored data.
 *
 * Errors are relative to the larger channel peak of input and output: going
 * to grade 3 cancels ~99% of the signal, so float32 rounding of the input
 * sets the floor.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/core/evoked_set.h>
#include <mne/core/raw.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/inv/dipole_fit/detail/filtered_raw_reader.h>
#include <mne/inv/dipole_fit/dipole_fit_filter_settings.h>
#include <mne/io/fiff/fiff_raw_io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/SparseCore>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <memory>
#include <vector>
#include <format>
#include <string>
#include <algorithm>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

namespace
{

constexpr int kNChan = 36;
constexpr int kNMeg = 7;
constexpr int kNSamp = 21;

std::string fixture(int grade)
{
    return std::format(MNE_CTF_COMP_DATA_DIR "/ctf_grade{}_raw.fif", grade);
}

//=============================================================================================================
/**
 * Largest per-channel error relative to the larger peak of expected and source.
 */
double relError(const MatrixXd& actual, const MatrixXd& expected, const MatrixXd& source)
{
    double worst = 0.0;
    for (int c = 0; c < expected.rows(); ++c) {
        const double peak = std::max(expected.row(c).cwiseAbs().maxCoeff(), source.row(c).cwiseAbs().maxCoeff());
        worst = std::max(worst, (actual.row(c) - expected.row(c)).cwiseAbs().maxCoeff() / peak);
    }
    return worst;
}

//=============================================================================================================
/**
 * Reads a whole fixture with Raw, optionally switching its grade.
 */
MatrixXd readFiff(int fileGrade, int destGrade = -1)
{
    Raw raw = read_raw_fif(fixture(fileGrade)).value();
    if (destGrade >= 0) {
        raw.activate_projections();
        raw.apply_gradient_compensation(destGrade).value();
    }
    mne::Matrix<double> data;
    std::vector<double> times;
    if (!raw.read_raw_segment(data, times))
        return MatrixXd();
    return Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1)));
}

//=============================================================================================================
/**
 * Reads a whole fixture with FilteredRawReader, at the grade of the file.
 */
MatrixXd readMne(int fileGrade)
{
    std::unique_ptr<detail::FilteredRawReader> raw(detail::FilteredRawReader::open_file(fixture(fileGrade), false, false, DipoleFitFilterSettings()));
    if (!raw)
        return MatrixXd();
    detail::FilteredRawReader::RowMajorMatrixXf values(raw->info.nchan, kNSamp);
    if (raw->pick_data(nullptr, raw->first_samp, values) != 0)
        return MatrixXd();
    return values.cast<double>();
}

} // namespace

//=============================================================================================================
/**
 * Cross-validates CTF gradient compensation against mne-python.
 */
class TestMneCtfCompPython
{
public:
    void initTestCase();
    void readsCompensationData();
    void fiffRawDataChangesGrade_data();
    void fiffRawDataChangesGrade();
    void fiffRawDataPicksCompensated_data();
    void fiffRawDataPicksCompensated();
    void mneRawDataReadsStoredGrade_data();
    void mneRawDataReadsStoredGrade();
    void evokedSetChangesGrade_data();
    void evokedSetChangesGrade();

private:
    MatrixXd m_reference[4];
};

//=============================================================================================================

void TestMneCtfCompPython::initTestCase()
{
    for (int grade : {0, 1, 3}) {
        m_reference[grade] = readFiff(grade);
        MNE_COMPARE(m_reference[grade].rows(), kNChan);
        MNE_COMPARE(m_reference[grade].cols(), kNSamp);
    }
    // The grade must matter, otherwise every comparison below is vacuous.
    MNE_VERIFY(relError(m_reference[0].topRows(kNMeg), m_reference[3].topRows(kNMeg), m_reference[3].topRows(kNMeg)) > 0.5);
    MNE_VERIFY(relError(m_reference[0].topRows(kNMeg), m_reference[1].topRows(kNMeg), m_reference[1].topRows(kNMeg)) > 1e-3);
    // Reference channels are never compensated.
    MNE_COMPARE(m_reference[0].bottomRows(kNChan - kNMeg), m_reference[3].bottomRows(kNChan - kNMeg));
}

//=============================================================================================================

void TestMneCtfCompPython::readsCompensationData()
{
    Raw raw = read_raw_fif(fixture(3)).value();
    MNE_COMPARE(raw.info.get_current_comp(), 3);
    MNE_COMPARE(raw.info.comps.size(), 5);
    MNE_COMPARE(raw.info.comps[0].kind, 1);
    MNE_COMPARE(raw.info.comps[3].kind, 3);

    // mne-python: info["ctf_head_t"] and info["dev_ctf_t"] of the fixture.
    MNE_COMPARE(raw.info.ctf_head_t.from, FIFFV_MNE_COORD_CTF_HEAD);
    MNE_COMPARE(raw.info.ctf_head_t.to, FIFFV_COORD_HEAD);
    MNE_COMPARE(raw.info.dev_ctf_t.from, FIFFV_COORD_DEVICE);
    MNE_COMPARE(raw.info.dev_ctf_t.to, FIFFV_MNE_COORD_CTF_HEAD);
    Matrix4f devCtf;
    devCtf << 6.720469243e-02f, 9.886326147e-01f, 1.344953576e-01f, -4.123601733e-04f,
        -9.971782317e-01f, 6.203418125e-02f, 4.227717525e-02f, 1.184050301e-04f,
        3.345328769e-02f, -1.369570575e-01f, 9.900119895e-01f, 6.580017899e-02f,
        0.0f, 0.0f, 0.0f, 1.0f;
    MNE_VERIFY((Eigen::Map<const Eigen::Matrix4f>(raw.info.dev_ctf_t.trans.data()) - devCtf).cwiseAbs().maxCoeff() < 1e-6f);
    MNE_VERIFY((Eigen::Map<const Eigen::Matrix4f>(raw.info.dev_ctf_t.trans.data()) * Eigen::Map<const Eigen::Matrix4f>(raw.info.dev_ctf_t.invtrans.data()) - Matrix4f::Identity()).cwiseAbs().maxCoeff() < 1e-5f);
}

//=============================================================================================================

void TestMneCtfCompPython::fiffRawDataChangesGrade_data()
{
    mne::test::add_column<int>("from");
    mne::test::add_column<int>("to");
    mne::test::new_row("3 -> 0") << 3 << 0;
    mne::test::new_row("3 -> 1") << 3 << 1;
    mne::test::new_row("0 -> 3") << 0 << 3;
    mne::test::new_row("1 -> 3") << 1 << 3;
    mne::test::new_row("0 -> 1") << 0 << 1;
}

void TestMneCtfCompPython::fiffRawDataChangesGrade()
{
    MNE_FETCH(int, from);
    MNE_FETCH(int, to);
    const MatrixXd data = readFiff(from, to);
    MNE_COMPARE(data.rows(), kNChan);
    const double err = relError(data, m_reference[to], m_reference[from]);
    // Float32 file storage limits this to ~5e-7; the old (I + C1) inverse gave 1.3e-6.
    MNE_VERIFY2(err < 1e-6, std::format("{}", err));
}

//=============================================================================================================

void TestMneCtfCompPython::fiffRawDataPicksCompensated_data()
{
    mne::test::add_column<bool>("withProj");
    mne::test::new_row("compensation") << false;
    mne::test::new_row("compensation and projection") << true;
}

void TestMneCtfCompPython::fiffRawDataPicksCompensated()
{
    MNE_FETCH(bool, withProj);

    Raw raw = read_raw_fif(fixture(3)).value();
    raw.activate_projections();
    raw.apply_gradient_compensation(0).value();
    // Expected: mne-python's grade-0 data, projected away from the mean MEG signal if asked.
    MatrixXd expected = m_reference[0];
    if (withProj) {
        VectorXd u = VectorXd::Zero(kNChan);
        u.head(kNMeg).setOnes();
        u.normalize();
        {
            const Eigen::MatrixXd value = MatrixXd::Identity(kNChan, kNChan) - u * u.transpose();
            raw.proj = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
        }
        expected = Eigen::Map<const Eigen::MatrixXd>(raw.proj.data_handle(), static_cast<Eigen::Index>(raw.proj.extent(0)), static_cast<Eigen::Index>(raw.proj.extent(1))) * expected;
    }

    std::vector<int> sel(5);
    sel = {0, 3, 6, 10, 20};
    mne::Matrix<double> data;
    std::vector<double> times;
    MNE_VERIFY(raw.read_raw_segment(data, times, -1, -1, sel));
    MNE_COMPARE(static_cast<Eigen::Index>(data.extent(0)), sel.size());
    MNE_COMPARE(static_cast<Eigen::Index>(data.extent(1)), kNSamp);
    MatrixXd picked(sel.size(), kNSamp);
    for (int i = 0; i < std::ssize(sel); ++i)
        picked.row(i) = expected.row(sel[i]);
    const double err = relError(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))), picked, picked);
    MNE_VERIFY2(err < 1e-6, std::format("{}", err));
    // The operator is what reading applied to the samples in the grade they are stored in
    mne::Matrix<double> stored;
    Raw asStored = read_raw_fif(fixture(3)).value();
    MNE_VERIFY(asStored.read_raw_segment(stored, times));
    MNE_VERIFY(mne::is_approx(raw.read_operator(sel) * stored, data, 1e-12));
}

//=============================================================================================================

void TestMneCtfCompPython::mneRawDataReadsStoredGrade_data()
{
    mne::test::add_column<int>("grade");
    mne::test::new_row("0") << 0;
    mne::test::new_row("1") << 1;
    mne::test::new_row("3") << 3;
}

void TestMneCtfCompPython::mneRawDataReadsStoredGrade()
{
    MNE_FETCH(int, grade);
    const MatrixXd data = readMne(grade);
    MNE_COMPARE(data.rows(), kNChan);
    const double err = relError(data, m_reference[grade], m_reference[grade]);
    MNE_VERIFY2(err < 1e-6, std::format("{}", err));
}

//=============================================================================================================

void TestMneCtfCompPython::evokedSetChangesGrade_data()
{
    mne::test::add_column<int>("from");
    mne::test::add_column<int>("to");
    mne::test::new_row("3->0") << 3 << 0;
    mne::test::new_row("0->3") << 0 << 3;
    mne::test::new_row("1->3") << 1 << 3;
}

void TestMneCtfCompPython::evokedSetChangesGrade()
{
    MNE_FETCH(int, from);
    MNE_FETCH(int, to);

    // An evoked set holding the stored fixture data at grade 'from'
    Raw raw = read_raw_fif(fixture(from)).value();
    EvokedSet set;
    set.info = raw.info;
    Evoked evoked;
    evoked.setInfo(raw.info);
    {
        const Eigen::MatrixXd value = m_reference[from];
        evoked.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }
    set.evoked.push_back(evoked);

    MNE_VERIFY(set.compensate_to(to));
    MNE_COMPARE(set.info.get_current_comp(), to);
    MNE_COMPARE(set.evoked.front().info.get_current_comp(), to);
    const MatrixXd changed = Eigen::Map<const Eigen::MatrixXd>(set.evoked.front().data.data_handle(), static_cast<Eigen::Index>(set.evoked.front().data.extent(0)), static_cast<Eigen::Index>(set.evoked.front().data.extent(1)));
    MNE_VERIFY2(relError(changed, m_reference[to], m_reference[from]) < 1e-4,
                std::format("{}", relError(changed, m_reference[to], m_reference[from])));

    // Already at the requested grade: nothing to do
    MNE_VERIFY(!set.compensate_to(to));
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestMneCtfCompPython, MNE_TEST(readsCompensationData), MNE_TEST_DATA(fiffRawDataChangesGrade), MNE_TEST_DATA(fiffRawDataPicksCompensated), MNE_TEST_DATA(mneRawDataReadsStoredGrade), MNE_TEST_DATA(evokedSetChangesGrade))
