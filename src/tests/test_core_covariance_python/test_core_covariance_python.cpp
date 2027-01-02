//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_core_covariance_python.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     July, 2026
 * @brief    Cross validates the noise covariance reader against mne-python.
 *
 * A noise covariance that is read slightly wrong does not announce itself. It
 * produces an inverse operator that still runs and still returns a source
 * estimate, only a wrong one. That makes the reader worth checking against an
 * independent implementation rather than against MNE-CPP's own output.
 *
 * Reference values below come from mne.read_cov on the same file:
 *
 *   kind      1 (FIFFV_MNE_NOISE_COV)
 *   dim       366
 *   nfree     15972
 *   diag      False
 *   names     366, first "MEG 0113", last "EEG 060"
 *   bads      2, "MEG 2443" and "EEG 053"
 *   projs     4
 *   trace     1.155697251997e-09
 *   sum       2.229105787152e-13
 *   data[0,0] 2.272355891907e-23
 *   symmetry  exact, max |C - C^T| = 0
 *
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/base/string_utils.h>
#include <mne/core/info.h>
#include <mne/core/raw.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/io/fiff/fiff_dir_node.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/io/fiff/fiff_raw_io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <format>
#include <utility>
#include <string>
#include <filesystem>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * DECLARE CLASS TestCoreCovariancePython
 *
 * @brief The TestCoreCovariancePython class checks the covariance reader against mne-python.
 */
class TestCoreCovariancePython
{
public:
    TestCoreCovariancePython() = default;

private:
    static std::string covPath();

    Covariance m_cov;

public:
    void initTestCase();
    void scalars_matchPython_data();
    void scalars_matchPython();
    void channelNames_matchPython();
    void data_matchesPython();
    void data_isSymmetric();
    void missingKind_isReported();
    void regularize_matchesPython_data();
    void regularize_matchesPython();
};

//=============================================================================================================
// DEFINE METHODS
//=============================================================================================================

std::string TestCoreCovariancePython::covPath()
{
    return mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis-cov.fif";
}

//=============================================================================================================

void TestCoreCovariancePython::initTestCase()
{
    if (!std::filesystem::exists(mne::path_from_utf8(covPath()))) {
        MNE_SKIP("Covariance test data not found");
    }

    m_cov = read_cov(covPath()).value();

    MNE_VERIFY2(m_cov.dim > 0, "covariance did not load");
}

//=============================================================================================================

void TestCoreCovariancePython::scalars_matchPython_data()
{
    mne::test::add_column<std::string>("field");
    mne::test::add_column<int>("expected");

    mne::test::new_row("kind") << "kind" << 1; // FIFFV_MNE_NOISE_COV
    mne::test::new_row("dim") << "dim" << 366;
    mne::test::new_row("nfree") << "nfree" << 15972;
    mne::test::new_row("diag") << "diag" << int{0}; // stored full, not diagonal
    mne::test::new_row("n_names") << "n_names" << 366;
    mne::test::new_row("n_bads") << "n_bads" << 2;
    mne::test::new_row("n_projs") << "n_projs" << 4;
    mne::test::new_row("rows") << "rows" << 366;
    mne::test::new_row("cols") << "cols" << 366;
}

//=============================================================================================================

void TestCoreCovariancePython::scalars_matchPython()
{
    MNE_FETCH(std::string, field);
    MNE_FETCH(int, expected);

    int actual = -1;
    if (field == "kind")
        actual = static_cast<int>(m_cov.kind);
    else if (field == "dim")
        actual = static_cast<int>(m_cov.dim);
    else if (field == "nfree")
        actual = static_cast<int>(m_cov.nfree);
    else if (field == "diag")
        actual = m_cov.diag ? 1 : 0;
    else if (field == "n_names")
        actual = static_cast<int>(m_cov.names.size());
    else if (field == "n_bads")
        actual = static_cast<int>(m_cov.bads.size());
    else if (field == "n_projs")
        actual = static_cast<int>(m_cov.projs.size());
    else if (field == "rows")
        actual = static_cast<int>(static_cast<Eigen::Index>(m_cov.data.extent(0)));
    else if (field == "cols")
        actual = static_cast<int>(static_cast<Eigen::Index>(m_cov.data.extent(1)));
    else
        MNE_FAIL("unknown field");

    MNE_COMPARE(actual, expected);
}

//=============================================================================================================

void TestCoreCovariancePython::channelNames_matchPython()
{
    // The names order is what maps a covariance entry onto a channel. If it
    // slips, every row and column refers to the wrong sensor while the matrix
    // still looks perfectly well formed.
    MNE_COMPARE(m_cov.names.size(), 366);

    // Names as stored in the file, as mne-python reads them.
    MNE_COMPARE(m_cov.names.front(), std::string("MEG 0113"));
    MNE_COMPARE(m_cov.names.back(), std::string("EEG 060"));
    MNE_COMPARE(m_cov.bads.size(), 2);
    MNE_VERIFY(std::ranges::contains(m_cov.bads, "MEG 2443"));
    MNE_VERIFY(std::ranges::contains(m_cov.bads, "EEG 053"));

    // The name list has to line up with the matrix it describes.
    MNE_COMPARE(m_cov.names.size(), static_cast<int>(static_cast<Eigen::Index>(m_cov.data.extent(0))));
}

//=============================================================================================================

void TestCoreCovariancePython::data_matchesPython()
{
    const Eigen::Map<const Eigen::MatrixXd> d(m_cov.data.data_handle(), static_cast<Eigen::Index>(m_cov.data.extent(0)), static_cast<Eigen::Index>(m_cov.data.extent(1)));

    // Covariance entries here are of order 1e-23, so comparisons are relative.
    // An absolute tolerance would pass on an all zero matrix.
    const double trace = d.trace();
    const double sum = d.sum();
    const double d00 = d(0, 0);

    const double expTrace = 1.155697251997e-09;
    const double expSum = 2.229105787152e-13;
    const double expD00 = 2.272355891907e-23;

    MNE_VERIFY2(std::fabs(trace - expTrace) / std::fabs(expTrace) < 1.0e-9,
                std::format("trace is {:.12e}, mne-python says {:.12e}", trace, expTrace));

    // Summing every entry pins all 366x366 values rather than a chosen few.
    MNE_VERIFY2(std::fabs(sum - expSum) / std::fabs(expSum) < 1.0e-9,
                std::format("sum is {:.12e}, mne-python says {:.12e}", sum, expSum));

    MNE_VERIFY2(std::fabs(d00 - expD00) / std::fabs(expD00) < 1.0e-9,
                std::format("data(0,0) is {:.12e}, mne-python says {:.12e}", d00, expD00));
}

//=============================================================================================================

void TestCoreCovariancePython::data_isSymmetric()
{
    // A covariance matrix is symmetric by definition. The file stores only the
    // lower triangle, so this checks that the reader mirrored it correctly
    // rather than leaving half the matrix at zero.
    const Eigen::Map<const Eigen::MatrixXd> d(m_cov.data.data_handle(), static_cast<Eigen::Index>(m_cov.data.extent(0)), static_cast<Eigen::Index>(m_cov.data.extent(1)));
    MNE_COMPARE(d.rows(), d.cols());

    const double asym = (d - d.transpose()).cwiseAbs().maxCoeff();
    MNE_VERIFY2(asym == 0.0,
                std::format("covariance is not symmetric, max |C - C^T| = {:.3e}", asym));

    // The diagonal holds variances, which cannot be negative.
    MNE_VERIFY2(d.diagonal().minCoeff() > 0.0, "covariance has a non positive variance on its diagonal");

    // The grand average weights each covariance by its degrees of freedom; mismatched sizes give none
    Covariance twice = m_cov;
    twice.data *= 2.0;
    twice.nfree = 3 * m_cov.nfree;
    const Covariance grand = Covariance::compute_grand_average({m_cov, twice});
    MNE_COMPARE(grand.nfree, 4 * m_cov.nfree);
    MNE_VERIFY(Eigen::Map<const Eigen::MatrixXd>(grand.data.data_handle(), static_cast<Eigen::Index>(grand.data.extent(0)), static_cast<Eigen::Index>(grand.data.extent(1))).isApprox(1.75 * d));
    MNE_COMPARE(Covariance::compute_grand_average({}).dim, -1);
    Covariance smaller = m_cov.pick_channels(StringList(m_cov.names.begin() + 0, m_cov.names.begin() + 0 + 3));
    MNE_COMPARE(Covariance::compute_grand_average({m_cov, smaller}).dim, -1);

    // The same size is not enough. Other channels, or the same ones in another order, would be mixed with each other.
    Covariance swapped = m_cov;
    std::swap(swapped.names[0], swapped.names[1]);
    MNE_COMPARE(Covariance::compute_grand_average({m_cov, swapped}).dim, -1);
    Covariance renamed = m_cov;
    renamed.names.back() = "EEG 999";
    MNE_COMPARE(Covariance::compute_grand_average({m_cov, renamed}).dim, -1);
    // MNE-Python 1.13.2 means to refuse other projectors as well, but compares those of the first with themselves
    MNE_VERIFY(!m_cov.projs.empty());
    Covariance unprojected = m_cov;
    unprojected.projs.pop_back();
    MNE_COMPARE(Covariance::compute_grand_average({m_cov, unprojected}).dim, -1);
    // Bad in one of them is bad in the result, as in MNE-Python's cov1 + cov2
    Covariance first = m_cov;
    Covariance second = m_cov;
    first.bads = {m_cov.names[2]};
    second.bads = {m_cov.names[5], m_cov.names[2]};
    MNE_COMPARE(Covariance::compute_grand_average({first, second}).bads, (StringList{m_cov.names[2], m_cov.names[5]}));
    // Without degrees of freedom there is no weight, rather than a division by zero
    first.nfree = second.nfree = 0;
    MNE_COMPARE(Covariance::compute_grand_average({first, second}).dim, -1);
    MNE_COMPARE(write_cov({}, m_cov).error().code, mne::ErrorCode::Io);
}

//=============================================================================================================

void TestCoreCovariancePython::missingKind_isReported()
{
    // Asking for a kind the file does not contain has to fail rather than
    // return whatever covariance happens to be there first.
    FIFFStream stream(covPath());
    MNE_VERIFY(stream.open());

    Covariance cov;
    const bool ok = stream.read_cov(stream.dirtree(), FIFFV_MNE_FMRI_PRIOR_COV, cov);
    MNE_VERIFY2(!ok, "reading an absent covariance kind reported success");

    stream.close();
}

//=============================================================================================================

void TestCoreCovariancePython::regularize_matchesPython_data()
{
    // mne.cov.regularize(cov, read_info(sample_audvis_trunc_raw.fif), mag=0.1, grad=0.05, eeg=0.2,
    // proj=..., rank="full"): trace, sum |C|, C[MEG0111,MEG0111], C[EEG001,EEG001], C[MEG0112,MEG0112].
    mne::test::add_column<bool>("proj");
    mne::test::add_column<double>("trace");
    mne::test::add_column<double>("absSum");
    mne::test::add_column<double>("grad11");
    mne::test::add_column<double>("eeg1");
    mne::test::add_column<double>("mag12");
    mne::test::new_row("with SSP") << true << 1.386792121597564e-09 << 2.0671792043092587e-08 << 6.036611780302426e-26 << 4.648008748962221e-11 << 6.1608397326172324e-24;
    mne::test::new_row("without SSP") << false << 1.3867921217721483e-09 << 2.0640104718027955e-08 << 6.03548239156651e-26 << 4.648008832222862e-11 << 6.1608397326172324e-24;
}

void TestCoreCovariancePython::regularize_matchesPython()
{
    MNE_FETCH(bool, proj);
    MNE_FETCH(double, trace);
    MNE_FETCH(double, absSum);
    MNE_FETCH(double, grad11);
    MNE_FETCH(double, eeg1);
    MNE_FETCH(double, mag12);

    const Raw raw = read_raw_fif(mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif").value();
    // The covariance names channels as stored ("MEG 0111"); MNE-CPP's info strips the space.
    Info info = raw.info;
    const Covariance& cov = m_cov;

    const Covariance reg = cov.regularize(info, 0.1, 0.05, 0.2, proj);
    auto at = [&](const char* a, const char* b) {
        return reg.data[mne::index_of(reg.names, a), mne::index_of(reg.names, b)];
    };
    auto close = [](double got, double want) {
        return std::abs(got - want) <= 1e-9 * std::abs(want);
    };
    MNE_VERIFY2(close(Eigen::Map<const Eigen::MatrixXd>(reg.data.data_handle(), static_cast<Eigen::Index>(reg.data.extent(0)), static_cast<Eigen::Index>(reg.data.extent(1))).trace(), trace), std::format("trace {:.17g}", Eigen::Map<const Eigen::MatrixXd>(reg.data.data_handle(), static_cast<Eigen::Index>(reg.data.extent(0)), static_cast<Eigen::Index>(reg.data.extent(1))).trace()));
    MNE_VERIFY2(close(Eigen::Map<const Eigen::MatrixXd>(reg.data.data_handle(), static_cast<Eigen::Index>(reg.data.extent(0)), static_cast<Eigen::Index>(reg.data.extent(1))).cwiseAbs().sum(), absSum), std::format("sum {:.17g}", Eigen::Map<const Eigen::MatrixXd>(reg.data.data_handle(), static_cast<Eigen::Index>(reg.data.extent(0)), static_cast<Eigen::Index>(reg.data.extent(1))).cwiseAbs().sum()));
    MNE_VERIFY2(close(at("MEG 0111", "MEG 0111"), grad11), std::format("grad {:.17g}", at("MEG 0111", "MEG 0111")));
    MNE_VERIFY2(close(at("EEG 001", "EEG 001"), eeg1), std::format("eeg {:.17g}", at("EEG 001", "EEG 001")));
    MNE_VERIFY2(close(at("MEG 0112", "MEG 0112"), mag12), std::format("mag {:.17g}", at("MEG 0112", "MEG 0112")));

    // A zero amount leaves that channel type alone; excluding every EEG channel leaves EEG untouched too
    const Covariance noEeg = cov.regularize(info, 0.1, 0.05, 0.0, proj);
    MNE_COMPARE((noEeg.data[mne::index_of(noEeg.names, "EEG 001"), mne::index_of(noEeg.names, "EEG 001")]), (cov.data[mne::index_of(cov.names, "EEG 001"), mne::index_of(cov.names, "EEG 001")]));
    StringList eegNames;
    for (const ChannelInfo& ch : info.chs) {
        if (ch.kind == FIFFV_EEG_CH)
            eegNames.push_back(ch.ch_name);
    }
    const Covariance excluded = cov.regularize(info, 0.1, 0.05, 0.2, proj, eegNames);
    MNE_COMPARE((excluded.data[mne::index_of(excluded.names, "EEG 001"), mne::index_of(excluded.names, "EEG 001")]), (cov.data[mne::index_of(cov.names, "EEG 001"), mne::index_of(cov.names, "EEG 001")]));
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestCoreCovariancePython, MNE_TEST_DATA(scalars_matchPython), MNE_TEST(channelNames_matchPython), MNE_TEST(data_matchesPython), MNE_TEST(data_isSymmetric), MNE_TEST(missingKind_isReported), MNE_TEST_DATA(regularize_matchesPython))
