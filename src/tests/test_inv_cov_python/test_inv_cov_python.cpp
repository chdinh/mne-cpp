//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_inv_cov_python.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     October 2026
 * @brief    Cross validates the noise covariance of the dipole fit (projection, regularisation and whitening) against mne-python.
 *
 * The noise covariance is the noise model of the dipole fit; whatever its
 * preparation gets wrong shows up in the whitened data. The
 * expected values are squared norms of whitened data, x^T C^+ x, from
 * mne-python / numpy on the same files:
 *
 *   ev = read_evokeds('sample_audvis-ave.fif', 0, proj=False).pick('meg', exclude='bads')
 *   P  = make_projector(ev.info['projs'], ev.ch_names)[0]
 *   x  = P @ ev.data[:, 200]
 *   C  = P @ cov[ev.ch_names] @ P.T
 *   x @ pinv(C, rcond=1e-10) @ x                                    # rank 302
 *   C[t, t] += reg * mean(diag(C)[t]) for t in (mag, grad); x @ solve(C, x)
 *   sum(x ** 2 / diag(C))                                           # diagonal only
 *   sum(y ** 2 / diag(adhoc)), y = ev.data[:, 200]                  # grad 5e-13, mag 20e-15
 *
 * The precomputed-eigen and diagonal files are written by write_cov and read
 * back through read_cov, so a decomposition read with the covariance and
 * FIFF_MNE_COV_DIAG are exercised too.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/inv/dipole_fit/detail/noise_covariance.h>
#include <mne/base/string_utils.h>
#include <mne/inv/dipole_fit/detail/fit_projections.h>
#include <mne/core/projection.h>
#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/core/evoked.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <vector>
#include <format>
#include <string>
#include <cmath>
#include <filesystem>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

namespace
{

constexpr double kMahalanobisPinv = 1462.0502702959539;
constexpr double kMahalanobisReg010 = 756.3966212888006;
constexpr double kMahalanobisReg005 = 930.9044770727442;
constexpr double kMahalanobisDiagonalOnly = 639.001463278667;
constexpr double kMahalanobisAdHoc = 36555.704660402494;

} // namespace

//=============================================================================================================
/**
 * Cross validates the noise covariance of the dipole fit against mne-python.
 */
class TestMneCovPython
{
public:
    void initTestCase();
    void readsHeader();
    void whitensProjected_data();
    void whitensProjected();
    void readsPrecomputedEigen();
    void readsDiagonal();
    void rejectsBadInput();

private:
    std::optional<Covariance> projectedNoise() const;
    static double whitenedNorm2(const Covariance& cov, const VectorXf& data);
    static int leadingZeros(const Covariance& cov);

    std::string m_covPath;
    mne::TemporaryDirectory m_dir;
    Evoked m_evoked;
    StringList m_names;
    VectorXf m_raw;
    VectorXf m_projected;
    mne::Matrix<double> m_projector;
};

//=============================================================================================================

void TestMneCovPython::initTestCase()
{
    const std::string base = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample";
    m_covPath = base + "/sample_audvis-cov.fif";
    const std::filesystem::path aveFile = mne::path_from_utf8(base + "/sample_audvis-ave.fif");
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(m_covPath)) && std::filesystem::exists(aveFile), "test data missing");
    MNE_VERIFY(m_dir.is_valid());

    Evoked evoked = read_evoked((base + "/sample_audvis-ave.fif"), 0, {}, false).value();
    for (const std::string& name : evoked.info.ch_names) {
        if (name.starts_with("MEG") && !std::ranges::contains(evoked.info.bads, name))
            m_names.push_back(name);
    }
    MNE_COMPARE(m_names.size(), 305);
    m_evoked = evoked.pick_channels(m_names);
    MNE_VERIFY(std::abs(m_evoked.times[200] - 0.1331968087722586) < 1e-6);
    m_raw = Eigen::Map<const Eigen::MatrixXd>(m_evoked.data.data_handle(), static_cast<Eigen::Index>(m_evoked.data.extent(0)), static_cast<Eigen::Index>(m_evoked.data.extent(1))).col(200).cast<float>();

    auto projs = detail::read_fit_projections({mne::utf8_from_path(aveFile)}, std::span(m_evoked.info.chs).first(m_names.size()));
    MNE_VERIFY(projs && !projs->empty());
    MNE_COMPARE(Projection::make_projector(*projs, m_names, m_projector), 3);
    m_projected = (Eigen::Map<const Eigen::MatrixXd>(m_projector.data_handle(), static_cast<Eigen::Index>(m_projector.extent(0)), static_cast<Eigen::Index>(m_projector.extent(1))) * m_raw.cast<double>()).cast<float>();
    MNE_VERIFY(std::abs(m_projected.cast<double>().norm() - 8.34902414341237e-11) < 1e-6 * 8.34902414341237e-11);
}

//=============================================================================================================

std::optional<Covariance> TestMneCovPython::projectedNoise() const
{
    auto cov = read_cov(m_covPath);
    if (!cov)
        return std::nullopt;
    auto picked = detail::pick_noise_cov(*cov, m_names, false, m_evoked.info.chs);
    if (!picked || !detail::project_noise_cov(*picked, Eigen::Map<const Eigen::MatrixXd>(m_projector.data_handle(), static_cast<Eigen::Index>(m_projector.extent(0)), static_cast<Eigen::Index>(m_projector.extent(1)))) || !detail::classify_noise_channels(*picked, std::span(m_evoked.info.chs).first(m_names.size())))
        return std::nullopt;
    return picked;
}

double TestMneCovPython::whitenedNorm2(const Covariance& cov, const VectorXf& data)
{
    const MatrixXd whitener = detail::noise_whitener(cov);
    if (whitener.cols() != data.size())
        return -1.0;
    return (whitener * data.cast<double>()).squaredNorm();
}

int TestMneCovPython::leadingZeros(const Covariance& cov)
{
    int nzero = 0;
    while (nzero < std::ssize(cov.eig) && cov.eig[nzero] <= 0.0)
        ++nzero;
    return nzero;
}

//=============================================================================================================

void TestMneCovPython::readsHeader()
{
    auto cov = read_cov(m_covPath);
    MNE_VERIFY(cov);
    MNE_COMPARE(cov->dim, 366);
    MNE_COMPARE(cov->nfree, 15972);
    // Name lists are read without spaces (see test_core_covariance_python).
    MNE_COMPARE(cov->bads, StringList({"MEG 2443", "EEG 053"}));
    MNE_VERIFY(!cov->diag);
    MNE_COMPARE(cov->projs.size(), std::size_t{4});

    // np.tril(cov.data).sum(): the lower triangle, which the file stores.
    const double lower = MatrixXd(Eigen::Map<const Eigen::MatrixXd>(cov->data.data_handle(), static_cast<Eigen::Index>(cov->data.extent(0)), static_cast<Eigen::Index>(cov->data.extent(1))).triangularView<Lower>()).sum();
    MNE_VERIFY(std::abs(lower - 5.77960081287843e-10) < 1e-9 * 5.77960081287843e-10);
    MNE_VERIFY(std::abs(Eigen::Map<const Eigen::MatrixXd>(cov->data.data_handle(), static_cast<Eigen::Index>(cov->data.extent(0)), static_cast<Eigen::Index>(cov->data.extent(1))).trace() - 1.1556972519969712e-09) < 1e-9 * 1.1556972519969712e-09);
}

//=============================================================================================================

void TestMneCovPython::whitensProjected_data()
{
    mne::test::add_column<std::string>("mode");
    mne::test::add_column<double>("reg");
    mne::test::add_column<double>("expected");

    mne::test::new_row("full rank 302") << "eigen" << 0.0 << kMahalanobisPinv;
    mne::test::new_row("regularised 0.1") << "eigen" << 0.1 << kMahalanobisReg010;
    mne::test::new_row("regularised 0.05") << "eigen" << 0.05 << kMahalanobisReg005;
    mne::test::new_row("diagonal only") << "diag" << 0.0 << kMahalanobisDiagonalOnly;
}

void TestMneCovPython::whitensProjected()
{
    MNE_FETCH(std::string, mode);
    MNE_FETCH(double, reg);
    MNE_FETCH(double, expected);

    auto cov = projectedNoise();
    MNE_VERIFY(cov);
    if (reg > 0.0)
        detail::regularize_noise_cov(*cov, Vector3f(static_cast<float>(reg), static_cast<float>(reg), 0.0f));
    if (mode == "diag")
        detail::revert_noise_cov_to_diag(*cov);
    MNE_VERIFY(detail::decompose_noise_cov(*cov));
    if (mode == "eigen" && reg == 0.0)
        MNE_COMPARE(leadingZeros(*cov), 3);

    const double norm2 = whitenedNorm2(*cov, m_projected);
    MNE_VERIFY2(std::abs(norm2 - expected) < 1e-4 * expected,
                std::format("x^T C^+ x = {:.12g}, mne-python {:.12g}", norm2, expected));
}

//=============================================================================================================

void TestMneCovPython::readsPrecomputedEigen()
{
    Covariance cov = read_cov(m_covPath).value();
    Covariance prepared = cov.pick_channels(m_names).prepare_noise_cov(m_evoked.info, m_names);
    MNE_COMPARE(static_cast<int>(prepared.eig.size()), 305);
    prepared.projs.clear();
    prepared.bads.clear();
    const std::string path = mne::utf8_from_path(m_dir.file_path("eig-cov.fif"));
    MNE_VERIFY(write_cov(path, prepared));

    auto read = read_cov(path);
    MNE_VERIFY(read);
    MNE_COMPARE(static_cast<int>(read->eig.size()), 305);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(read->eigvec.extent(0))), 305);
    MNE_COMPARE(leadingZeros(*read), 3);
    MNE_VERIFY(detail::decompose_noise_cov(*read)); // the decomposition read with the matrix is kept

    const double norm2 = whitenedNorm2(*read, m_projected);
    MNE_VERIFY2(std::abs(norm2 - kMahalanobisPinv) < 1e-4 * kMahalanobisPinv,
                std::format("x^T C^+ x = {:.12g}", norm2));

    // The three null-space components drop out, so unprojected data whitens the same.
    const double rawNorm2 = whitenedNorm2(*read, m_raw);
    MNE_VERIFY2(std::abs(rawNorm2 - 1462.0502794767388) < 1e-4 * 1462.0502794767388,
                std::format("unprojected x^T C^+ x = {:.12g}", rawNorm2));
}

//=============================================================================================================

void TestMneCovPython::readsDiagonal()
{
    Covariance adHoc;
    adHoc.kind = FIFFV_MNE_NOISE_COV;
    adHoc.diag = true;
    adHoc.dim = static_cast<int>(m_names.size());
    adHoc.names = m_names;
    adHoc.nfree = 1;
    adHoc.data = mne::Matrix<double>(adHoc.dim, 1);
    for (int k = 0; k < adHoc.dim; ++k) {
        const double sd = m_evoked.info.chs[k].unit == FIFF_UNIT_T ? 20e-15 : 5e-13;
        adHoc.data[k, 0] = sd * sd;
    }
    const std::string path = mne::utf8_from_path(m_dir.file_path("diag-cov.fif"));
    MNE_VERIFY(write_cov(path, adHoc));

    auto read = read_cov(path);
    MNE_VERIFY(read);
    MNE_VERIFY(read->diag);
    MNE_COMPARE(read->dim, 305);
    MNE_VERIFY(detail::decompose_noise_cov(*read));

    const double norm2 = whitenedNorm2(*read, m_raw);
    MNE_VERIFY2(std::abs(norm2 - kMahalanobisAdHoc) < 1e-4 * kMahalanobisAdHoc,
                std::format("x^T C^-1 x = {:.12g}", norm2));

    // Picking all channels keeps the diagonal form
    const auto picked = detail::pick_noise_cov(*read, m_names, true);
    MNE_VERIFY(picked && picked->diag);
    MNE_VERIFY(std::abs(whitenedNorm2(*picked, m_raw) - norm2) < 1e-9 * norm2);
}

//=============================================================================================================

void TestMneCovPython::rejectsBadInput()
{
    auto cov = read_cov(m_covPath);
    MNE_VERIFY(cov);
    MNE_VERIFY(!detail::pick_noise_cov(*cov, StringList{"NOT A CHANNEL"}, false));
    MNE_VERIFY(!detail::pick_noise_cov(*cov, StringList{}, false));
    // The channel infos describe the picked names one by one; fewer of them are refused, not overrun
    const StringList two{m_names[0], m_names[1]};
    MNE_VERIFY(!detail::pick_noise_cov(*cov, two, true, std::span(m_evoked.info.chs).first(1)));
    const auto picked = detail::pick_noise_cov(*cov, two, true, std::span(m_evoked.info.chs).first(2));
    MNE_VERIFY(picked);
    MNE_COMPARE(picked->names, two);

    // A full covariance whitens only when decomposed, and decomposes only when classified
    MNE_COMPARE(detail::noise_whitener(*cov).size(), Index{0});
    MNE_VERIFY(!detail::decompose_noise_cov(*cov));
    MNE_VERIFY(!read_cov(m_dir.file_path("missing-cov.fif")));

    // Hand-written covariance blocks: float data is accepted
    const auto covFile = [this](const std::string& name, const std::function<void(FIFFStream&)>& body) -> std::filesystem::path {
        auto stream = FIFFStream::start_file(m_dir.file_path(name));
        stream->start_block(FIFFB_MNE_COV);
        const fiff_int_t kind = FIFFV_MNE_NOISE_COV;
        stream->write_int(FIFF_MNE_COV_KIND, &kind);
        body(*stream);
        stream->end_block(FIFFB_MNE_COV);
        stream->end_file();
        return m_dir.file_path(name);
    };
    const fiff_int_t three = 3;
    const float floats[6] = {1.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.0f};
    const auto dim = [&](FIFFStream& s) {
        s.write_int(FIFF_MNE_COV_DIM, &three);
    };
    // An EEG, a magnetometer and an unclassified channel; a user-selected rank of one keeps the largest component
    auto named = read_cov(covFile("named.fif", [&](FIFFStream& s) {
        dim(s);
        s.write_name_list(FIFF_MNE_ROW_NAMES, {"E", "M", "X"});
        s.write_float(FIFF_MNE_COV, floats, 6);
    }));
    MNE_VERIFY(named);
    MNE_VERIFY(!named->diag);
    MNE_COMPARE(named->dim, 3);
    MNE_VERIFY(!detail::classify_noise_channels(*named, {}));
    std::vector<ChannelInfo> chs(3);
    chs[0].ch_name = "E";
    chs[0].kind = FIFFV_EEG_CH;
    chs[1].ch_name = "M";
    chs[1].kind = FIFFV_MEG_CH;
    chs[1].unit = FIFF_UNIT_T;
    chs[2].ch_name = "X";
    chs[2].kind = FIFFV_MISC_CH;
    MNE_VERIFY(detail::classify_noise_channels(*named, chs));
    MNE_VERIFY(detail::decompose_noise_cov(*named, 1));
    MNE_COMPARE(leadingZeros(*named), 2);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestMneCovPython, MNE_TEST(readsHeader), MNE_TEST_DATA(whitensProjected), MNE_TEST(readsPrecomputedEigen), MNE_TEST(readsDiagonal), MNE_TEST(rejectsBadInput))
