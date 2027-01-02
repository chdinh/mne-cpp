//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2010-2026 MNE-CPP Authors
 *
 * @file     test_mne_projections.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @brief       Unit tests for the SSP projection items of the dipole fit and their projector.
 */
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/log.h>

#include <Eigen/Core>

#include <cmath>
#include <vector>

#include <mne/io/io.h>
#include <mne/core/channel_info.h>
#include <mne/core/raw.h>
#include <mne/io/fiff/fiff_types.h>

#include <mne/core/projection.h>
#include <mne/core/named_matrix.h>
#include <mne/inv/dipole_fit/detail/fit_projections.h>
#include <mne/inv/dipole_fit/detail/noise_covariance.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/base/string_utils.h>
#include <format>
#include <string>
#include <algorithm>
#include <filesystem>

using namespace mne;

namespace
{

/** An active projection item over named channels. */
Projection projectionItem(const StringList& cols, const Eigen::MatrixXd& data, int kind = FIFFV_PROJ_ITEM_FIELD, bool active = true)
{
    NamedMatrix vectors(static_cast<int>(data.rows()), static_cast<int>(data.cols()), StringList(), cols, mne::to_matrix(mne::MatrixView<const double>(data.data(), static_cast<std::size_t>(data.rows()), static_cast<std::size_t>(data.cols()))));
    return Projection(kind, active, "SSP", vectors);
}

/** A channel of a kind. */
ChannelInfo channel(const std::string& name, int kind)
{
    ChannelInfo ch;
    ch.ch_name = name;
    ch.kind = kind;
    return ch;
}

} // namespace

//=============================================================================================================

class TestMneProjections
{
private:
    std::string m_sDataPath;
    std::string m_sRawFile;

public:
    void initTestCase()
    {
        m_sDataPath = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";
        m_sRawFile = m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
    }

    // ── Report of the projection items ──────────────────────────────────────

    void testReportNamesChannelGroups()
    {
        // Like MNE-C, only names starting with MEG / EEG select a channel group; anything else counts as MEG
        const std::vector<Projection> projs = {projectionItem({"MEG 0111", "REF_EEG"}, Eigen::MatrixXd::Ones(1, 2)),
                                               projectionItem({"REF_EEG 1", "REF_EEG 2"}, Eigen::MatrixXd::Ones(1, 2)),
                                               projectionItem({"EEG 001", "EEG 002"}, Eigen::MatrixXd::Ones(1, 2), FIFFV_PROJ_ITEM_FIELD, false)};
        const std::string report = detail::report_projections(projs, "\t");
        MNE_COMPARE(report, std::string("\t# 1 : SSP : 1 vecs : 2 chs MEG active\n\t# 2 : SSP : 1 vecs : 2 chs MEG active\n\t# 3 : SSP : 1 vecs : 2 chs EEG idle\n"));
        MNE_COMPARE(detail::report_projections({}, ""), std::string("Empty operator\n"));

        // With the vectors, excluded channels show as zero
        const std::string listed = detail::report_projections({projs[0]}, "", true, {"REF_EEG"});
        MNE_VERIFY(listed.find("MEG 0111") != std::string::npos);
        MNE_VERIFY(listed.find("         1") != std::string::npos);
        MNE_VERIFY(listed.find("         0") != std::string::npos);
    }

    // ── Average EEG reference ───────────────────────────────────────────────

    void testAverageEegReference()
    {
        std::vector<ChannelInfo> chs = {channel("MEG 0111", FIFFV_MEG_CH)};
        MNE_VERIFY(!detail::average_eeg_reference(chs));
        for (int i = 0; i < 5; ++i)
            chs.push_back(channel(std::format("EEG{:03}", i + 1), FIFFV_EEG_CH));

        const auto avref = detail::average_eeg_reference(chs);
        MNE_VERIFY(avref);
        MNE_COMPARE(avref->kind, FIFFV_MNE_PROJ_ITEM_EEG_AVREF);
        MNE_VERIFY(avref->active);
        MNE_COMPARE(static_cast<Eigen::Index>(avref->data.data.extent(0)), Eigen::Index{1});
        MNE_COMPARE(avref->data.col_names.size(), std::size_t{5});
        // MNE-C's single-precision weight
        MNE_COMPARE((avref->data.data[0, 4]), static_cast<double>(static_cast<float>(1.0 / std::sqrt(5.0))));
        MNE_VERIFY(detail::report_projections({*avref}, "").find(" chs EEG active") != std::string::npos);
    }

    // ── Projection items of a dipole fit ────────────────────────────────────

    void testReadFitProjections()
    {
        const std::vector<ChannelInfo> meg = {channel("MEG 0113", FIFFV_MEG_CH)};
        const std::vector<ChannelInfo> eeg = {channel("EEG 001", FIFFV_EEG_CH), channel("EEG 002", FIFFV_EEG_CH)};

        // Without files: nothing for MEG, the average reference for EEG
        auto none = detail::read_fit_projections({}, meg);
        MNE_VERIFY(none && none->empty());
        auto avref = detail::read_fit_projections({}, eeg);
        MNE_VERIFY(avref);
        MNE_COMPARE(avref->size(), std::size_t{1});
        MNE_COMPARE((*avref)[0].kind, FIFFV_MNE_PROJ_ITEM_EEG_AVREF);

        MNE_VERIFY(!detail::read_fit_projections({std::filesystem::path(m_sDataPath) / "missing-proj.fif"}, meg));

        if (!std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Raw file not found");
        const std::filesystem::path rawPath = m_sRawFile;
        Raw raw = read_raw_fif(m_sRawFile).value();

        // The file's 3 MEG vectors and its average reference, switched on; no second average reference
        auto projs = detail::read_fit_projections({rawPath}, raw.info.chs);
        MNE_VERIFY(projs);
        MNE_COMPARE(projs->size(), raw.info.projs.size());
        MNE_VERIFY(std::ranges::all_of(*projs, [](const Projection& p) { return p.active; }));
        mne::Matrix<double> proj;
        MNE_COMPARE(Projection::make_projector(*projs, raw.info.ch_names, proj), 4);
        MNE_VERIFY(Eigen::Map<const Eigen::MatrixXd>((proj * proj - proj).data_handle(), static_cast<Eigen::Index>((proj * proj - proj).extent(0)), static_cast<Eigen::Index>((proj * proj - proj).extent(1))).cwiseAbs().maxCoeff() < 1e-12);

        // Projections that do not affect the channels are omitted
        auto unaffected = detail::read_fit_projections({rawPath}, std::vector<ChannelInfo>{channel("STI 014", FIFFV_STIM_CH)});
        MNE_VERIFY(unaffected && unaffected->empty());
    }

    void testProjOpApplyCov()
    {
        const float invSqrt3 = 1.0f / std::sqrt(3.0f);
        const StringList colNames = {"ch1", "ch2", "ch3"};
        const std::vector<Projection> projs = {projectionItem(colNames, Eigen::MatrixXd::Constant(1, 3, invSqrt3))};
        mne::Matrix<double> proj;
        MNE_COMPARE(Projection::make_projector(projs, colNames, proj), 1);

        // A unit diagonal covariance over the same channels
        Covariance cov;
        cov.kind = FIFFV_MNE_NOISE_COV;
        cov.diag = true;
        cov.dim = 3;
        cov.names = colNames;
        {
            const Eigen::MatrixXd value = Eigen::VectorXd::Ones(3);
            cov.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
        }

        // (I - u u^T) I (I - u u^T) with u = (1, 1, 1) / sqrt(3) keeps 2/3 on the diagonal
        MNE_VERIFY(detail::project_noise_cov(cov, Eigen::Map<const Eigen::MatrixXd>(proj.data_handle(), static_cast<Eigen::Index>(proj.extent(0)), static_cast<Eigen::Index>(proj.extent(1)))));
        MNE_VERIFY(cov.diag);
        MNE_VERIFY((Eigen::Map<const Eigen::MatrixXd>(cov.data.data_handle(), static_cast<Eigen::Index>(cov.data.extent(0)), static_cast<Eigen::Index>(cov.data.extent(1))).array() - 2.0 / 3.0).abs().maxCoeff() < 1e-6);

        Covariance other = cov;
        other.dim = 4;
        {
            const Eigen::MatrixXd value = Eigen::VectorXd::Ones(4);
            other.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
        }
        MNE_VERIFY(!detail::project_noise_cov(other, Eigen::Map<const Eigen::MatrixXd>(proj.data_handle(), static_cast<Eigen::Index>(proj.extent(0)), static_cast<Eigen::Index>(proj.extent(1)))));
    }

    void cleanupTestCase()
    {
    }
};

MNE_TEST_MAIN(TestMneProjections, MNE_TEST(testReportNamesChannelGroups), MNE_TEST(testAverageEegReference), MNE_TEST(testReadFitProjections), MNE_TEST(testProjOpApplyCov))
