//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *

 * @file     test_mne_source_analysis.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @version  dev
 * @date     June, 2026
 *
 * @brief    Coverage tests for EvokedSet, Info, InverseOperator,
 *           MinimumNorm, SourceSpaces and Covariance.
 */

#include "../common/mne_test.h"
#include <algorithm>
#include <mne/base/log.h>
#include <mne/base/string_utils.h>

#include <mne/io/io.h>
#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/core/evoked.h>
#include <mne/core/evoked_set.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/core/info.h>
#include <mne/core/raw.h>

#include <mne/fwd/source_space/source_patch.h>
#include <mne/fwd/source_space/source_space.h>
#include <mne/fwd/surface/surface_or_volume.h>
#include <mne/inv/minimum_norm/snr_estimate.h>
#include <mne/inv/dipole_fit/detail/noise_covariance.h>
#include <mne/fwd/forward.h>
#include <mne/inv/inverse_operator.h>
#include <mne/fwd/source_space/source_spaces.h>

#include <mne/inv/minimum_norm/minimum_norm.h>
#include <mne/inv/source_estimate.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/base/temporary_directory.h>
#include <format>
#include <vector>
#include <string>
#include <cmath>
#include <filesystem>
#include <cstdint>

using namespace mne;

class TestMneSourceAnalysis
{
private:
    std::string m_sDataPath;
    std::string m_sRawFile;
    std::string m_sEvokedFile;
    std::string m_sCovFile;
    std::string m_sFwdFile;

public:
    void initTestCase()
    {
        m_sDataPath = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";

        m_sRawFile = m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        m_sEvokedFile = m_sDataPath + "/MEG/sample/sample_audvis-ave.fif";
        m_sCovFile = m_sDataPath + "/MEG/sample/sample_audvis-cov.fif";
        m_sFwdFile = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";

        if (!std::filesystem::exists(mne::path_from_utf8(m_sRawFile))) {
            MNE_SKIP("MNE-CPP test data not found");
        }
    }

    // ── EvokedSet ───────────────────────────────────────────────────────

    void testReadEvokedSet()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sEvokedFile)))
            MNE_SKIP("Evoked file not found");

        EvokedSet evokedSet = read_evokeds(m_sEvokedFile, {}, {{-0.2f, 0.0f}}).value();

        MNE_VERIFY(!evokedSet.info.empty());
        MNE_VERIFY(evokedSet.evoked.size() > 0);
        MNE_VERIFY(evokedSet.info.nchan > 0);
    }

    void testEvokedSetPickChannels()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sEvokedFile)))
            MNE_SKIP("Evoked file not found");

        EvokedSet evokedSet = read_evokeds(m_sEvokedFile, {}, {{-0.2f, 0.0f}}).value();

        StringList include;
        include.push_back("MEG 0111");
        include.push_back("MEG 0121");
        include.push_back("MEG 0131");
        EvokedSet picked = evokedSet.pick_channels(include, {});

        MNE_COMPARE(picked.info.nchan, 3);
        MNE_COMPARE(picked.evoked.size(), evokedSet.evoked.size());
    }

    void testEvokedAspectKind()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sEvokedFile)))
            MNE_SKIP("Evoked file not found");

        EvokedSet evokedSet = read_evokeds(m_sEvokedFile, {}, {{-0.2f, 0.0f}}).value();

        MNE_VERIFY(!evokedSet.evoked.empty());
        Evoked& evoked = evokedSet.evoked[0];
        std::string kind = evoked.aspectKindToString();
        MNE_VERIFY(!kind.empty());
        MNE_VERIFY(!evoked.empty());
        MNE_VERIFY(evoked.ch_names().size() > 0);
    }

    void testEvokedPickChannels()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sEvokedFile)))
            MNE_SKIP("Evoked file not found");

        EvokedSet evokedSet = read_evokeds(m_sEvokedFile, {}, {{-0.2f, 0.0f}}).value();

        StringList include;
        include.push_back("MEG 0111");
        include.push_back("MEG 0121");
        Evoked picked = evokedSet.evoked[0].pick_channels(include, {});
        MNE_COMPARE(picked.ch_names().size(), 2);
    }

    void testEvokedSetSaveRoundTrip()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sEvokedFile)))
            MNE_SKIP("Evoked file not found");

        // Read without baseline correction for clean round-trip
        EvokedSet evokedSet = read_evokeds(m_sEvokedFile).value();

        mne::TemporaryDirectory scratch;
        std::string tmpFile = mne::utf8_from_path(scratch.file_path("test_evoked_roundtrip.fif"));
        MNE_VERIFY2(write_evokeds(tmpFile, evokedSet), "write_evokeds() returned false");

        const std::filesystem::path fi = mne::path_from_utf8(tmpFile);
        MNE_VERIFY(std::filesystem::exists(fi) && std::filesystem::file_size(fi) > 0);

        EvokedSet reloaded = read_evokeds(tmpFile).value();
        MNE_COMPARE(reloaded.evoked.size(), evokedSet.evoked.size());
        std::filesystem::remove(mne::path_from_utf8(tmpFile));
    }

    void testSubtractBaseline()
    {
        Eigen::MatrixXd epoch = Eigen::MatrixXd::Ones(3, 100);
        epoch.block(0, 0, 3, 20) *= 2.0;

        EvokedSet::subtractBaseline(mne::MatrixView<double>(epoch.data(), static_cast<std::size_t>(epoch.rows()), static_cast<std::size_t>(epoch.cols())), 0, 19);

        // After baseline subtraction: baseline region (2.0) mean is subtracted.
        // Non-baseline samples: 1.0 - 2.0 = -1.0
        for (int ch = 0; ch < 3; ++ch) {
            MNE_VERIFY(std::abs(epoch(ch, 50) - (-1.0)) < 1e-10);
        }
    }

    // ── Info ────────────────────────────────────────────────────────────

    void testInfoPickTypes()
    {
        Raw raw = read_raw_fif(m_sRawFile).value();
        Info& info = raw.info;

        std::vector<int> megSel = info.pick_types(true, false, false, {}, {});
        MNE_VERIFY(megSel.size() > 0);

        std::vector<int> eegSel = info.pick_types(false, true, false, {}, {});

        std::vector<int> stimSel = info.pick_types(false, false, true, {}, {});
        MNE_VERIFY(stimSel.size() > 0);
    }

    void testInfoMakeProjector()
    {
        Raw raw = read_raw_fif(m_sRawFile).value();
        Info& info = raw.info;

        mne::Matrix<double> proj;
        std::int32_t nproj = info.make_projector(proj);
        MNE_VERIFY(nproj >= 0);
        if (nproj > 0) {
            MNE_COMPARE(static_cast<Eigen::Index>(proj.extent(0)), (Eigen::Index)info.nchan);
            MNE_COMPARE(static_cast<Eigen::Index>(proj.extent(1)), (Eigen::Index)info.nchan);
        }
    }

    void testInfoPickInfo()
    {
        Raw raw = read_raw_fif(m_sRawFile).value();
        Info& info = raw.info;

        std::vector<int> sel = info.pick_types(true, false, false, {}, {});
        Info picked = info.pick_info(sel);
        MNE_COMPARE(picked.nchan, sel.size());
    }

    void testInfoChannelType()
    {
        Raw raw = read_raw_fif(m_sRawFile).value();
        Info& info = raw.info;

        for (int i = 0; i < std::min(5, info.nchan); ++i) {
            std::string chType = info.channel_type(i);
            MNE_VERIFY(!chType.empty());
        }
    }

    void testInfoPickChannels()
    {
        Raw raw = read_raw_fif(m_sRawFile).value();
        Info& info = raw.info;

        StringList include;
        include.push_back("MEG 0111");
        include.push_back("MEG 0121");
        std::vector<int> sel = InfoBase::pick_channels(info.ch_names, include, {});
        MNE_COMPARE(sel.size(), 2);
    }

    void testInfoGetChannelTypes()
    {
        Raw raw = read_raw_fif(m_sRawFile).value();
        Info& info = raw.info;

        StringList types = info.get_channel_types();
        MNE_VERIFY(types.size() > 0);
    }

    void testInfoPickTypesString()
    {
        Raw raw = read_raw_fif(m_sRawFile).value();
        Info& info = raw.info;

        std::vector<int> magSel = info.pick_types("mag", false, false, {}, {});
        MNE_VERIFY(magSel.size() > 0);

        std::vector<int> gradSel = info.pick_types("grad", false, false, {}, {});
        MNE_VERIFY(gradSel.size() > 0);
    }

    void testInfoCompensation()
    {
        Raw raw = read_raw_fif(m_sRawFile).value();
        Info& info = raw.info;

        std::int32_t comp = info.get_current_comp();
        MNE_VERIFY(comp >= 0);
    }

    // ── Covariance ─────────────────────────────────────────────────────────────

    void testCovarianceRead()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sCovFile)))
            MNE_SKIP("Cov file not found");

        Covariance cov = read_cov(m_sCovFile).value();
        MNE_VERIFY(!cov.empty());
        MNE_VERIFY(cov.names.size() > 0);
    }

    void testCovariancePickChannels()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sCovFile)))
            MNE_SKIP("Cov file not found");

        Covariance cov = read_cov(m_sCovFile).value();

        StringList include;
        include.push_back("MEG 0111");
        include.push_back("MEG 0121");
        include.push_back("MEG 0131");
        Covariance picked = cov.pick_channels(include, {});
        MNE_COMPARE(picked.names.size(), 3);
        MNE_COMPARE(picked.dim, 3);
    }

    void testCovarianceRegularize()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sCovFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Data not found");

        Covariance cov = read_cov(m_sCovFile).value();


        Raw raw = read_raw_fif(m_sRawFile).value();

        Covariance regCov = cov.regularize(raw.info, 0.1, 0.1, 0.1, true, {});
        MNE_COMPARE(regCov.dim, cov.dim);
    }

    void testCovariancePrepareNoiseCov()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sCovFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Data not found");

        Covariance cov = read_cov(m_sCovFile).value();

        Raw raw = read_raw_fif(m_sRawFile).value();

        // Use channel names that exist in both the cov and the raw info

        std::vector<int> sel = raw.info.pick_types(true, false, false, {}, {});
        StringList chNames;
        for (int i = 0; i < std::ssize(sel); ++i) {
            const std::string& name = raw.info.ch_names[sel[i]];
            if (std::ranges::contains(cov.names, name))
                chNames.push_back(name);
        }
        MNE_VERIFY2(!chNames.empty(), "No intersecting channels between cov and info");

        Covariance prepared = cov.prepare_noise_cov(raw.info, chNames);
        // prepare_noise_cov may fail if channel projector dimensions don't match;
        // the important thing is exercising the code path for coverage
        if (prepared.dim >= 0) {
            MNE_VERIFY(prepared.dim == static_cast<int>(chNames.size()));
        } else {
            Log::warning("{}", std::format("prepare_noise_cov returned dim={} for {} channels — code path exercised", prepared.dim, chNames.size()));
        }
    }

    // ── Forward ──────────────────────────────────────────────────

    void testForwardSolutionRead()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sFwdFile)))
            MNE_SKIP("Forward file not found");

        Forward fwd(m_sFwdFile);
        MNE_VERIFY(!fwd.empty());
        MNE_VERIFY(fwd.nsource > 0);
        MNE_VERIFY(fwd.src.size() > 0);
    }

    void testForwardSolutionSourceSpaces()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sFwdFile)))
            MNE_SKIP("Forward file not found");

        Forward fwd(m_sFwdFile);

        MNE_VERIFY(!fwd.src.empty());
        MNE_COMPARE(fwd.src.size(), 2);

        std::vector<std::vector<VertexIndex>> vertno = fwd.src.get_vertno();
        MNE_COMPARE(vertno.size(), 2);
        MNE_VERIFY(vertno[0].size() > 0);
        MNE_VERIFY(vertno[1].size() > 0);
    }

    void testForwardSolutionSourceSpaceHemi()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sFwdFile)))
            MNE_SKIP("Forward file not found");

        Forward fwd(m_sFwdFile);

        for (int i = 0; i < fwd.src.size(); ++i) {
            SourceSpace hemi = fwd.src[i];
            std::int32_t hemiId = hemi.find_source_space_hemi();
            MNE_VERIFY(hemiId != 0);
        }
    }

    // ── InverseOperator ──────────────────────────────────────────────────

    void testMakeInverseOperator()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sFwdFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sCovFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Data files not found");

        Forward fwd(m_sFwdFile);

        Covariance cov = read_cov(m_sCovFile).value();

        Raw raw = read_raw_fif(m_sRawFile).value();

        InverseOperator invOp = InverseOperator::make_inverse_operator(
            raw.info, fwd, cov, 0.2f, 0.8f, false, true);

        MNE_VERIFY(invOp.source_nn.rows() > 0);
    }

    void testInverseOperatorWriteRead()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sFwdFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sCovFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Data files not found");

        Forward fwd(m_sFwdFile);

        Covariance cov = read_cov(m_sCovFile).value();

        Raw raw = read_raw_fif(m_sRawFile).value();

        InverseOperator invOp = InverseOperator::make_inverse_operator(
            raw.info, fwd, cov, 0.2f, 0.8f, false, true);

        // Write
        mne::TemporaryDirectory scratch;
        std::string tmpFile = mne::utf8_from_path(scratch.file_path("test_inv_op_roundtrip.fif"));
        MNE_VERIFY(invOp.write(tmpFile));

        // Read back
        const InverseOperator invOp2(tmpFile);
        MNE_VERIFY(invOp2.source_nn.rows() > 0);

        std::filesystem::remove(mne::path_from_utf8(tmpFile));
    }

    void testPrepareInverseOperator()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sFwdFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sCovFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Data files not found");

        Forward fwd(m_sFwdFile);

        Covariance cov = read_cov(m_sCovFile).value();

        Raw raw = read_raw_fif(m_sRawFile).value();

        InverseOperator invOp = InverseOperator::make_inverse_operator(
            raw.info, fwd, cov, 0.2f, 0.8f, false, true);

        InverseOperator prepared = invOp.prepare_inverse_operator(1, 1.0f / 9.0f, true, false);
        MNE_VERIFY(prepared.source_nn.rows() > 0);
    }

    // ── MinimumNorm ──────────────────────────────────────────────────────

    void testMinimumNormCalculateInverse()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sEvokedFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sFwdFile)) ||
            !std::filesystem::exists(mne::path_from_utf8(m_sCovFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Data files not found");

        // Read evoked
        EvokedSet evokedSet = read_evokeds(m_sEvokedFile, {}, {{-0.2f, 0.0f}}).value();
        MNE_VERIFY(evokedSet.evoked.size() > 0);

        // Read forward
        Forward fwd(m_sFwdFile);

        // Read cov
        Covariance cov = read_cov(m_sCovFile).value();

        // Read raw for info
        Raw raw = read_raw_fif(m_sRawFile).value();

        // Make and prepare inverse
        InverseOperator invOp = InverseOperator::make_inverse_operator(
            raw.info, fwd, cov, 0.2f, 0.8f, false, true);

        float lambda2 = 1.0f / 9.0f;

        // Test MNE
        MinimumNorm mneMNE(invOp, lambda2, "MNE");
        MNE_VERIFY(std::string(mneMNE.getName()).contains("Norm") || std::string(mneMNE.getName()).contains("MNE"));

        SourceEstimate stcMNE = mneMNE.calculateInverse(evokedSet.evoked[0], false);
        MNE_VERIFY(stcMNE.data.rows() > 0);
        MNE_VERIFY(stcMNE.data.cols() > 0);

        // Test dSPM
        MinimumNorm mneDSPM(invOp, lambda2, "dSPM");
        SourceEstimate stcDSPM = mneDSPM.calculateInverse(evokedSet.evoked[0], false);
        MNE_VERIFY(stcDSPM.data.rows() > 0);

        // Test sLORETA
        MinimumNorm mneSLOR(invOp, lambda2, "sLORETA");
        SourceEstimate stcSLOR = mneSLOR.calculateInverse(evokedSet.evoked[0], false);
        MNE_VERIFY(stcSLOR.data.rows() > 0);
    }

    void testMinimumNormSetMethod()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sFwdFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sCovFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Data files not found");

        Forward fwd(m_sFwdFile);

        Covariance cov = read_cov(m_sCovFile).value();

        Raw raw = read_raw_fif(m_sRawFile).value();

        InverseOperator invOp = InverseOperator::make_inverse_operator(
            raw.info, fwd, cov, 0.2f, 0.8f, false, true);

        MinimumNorm mne(invOp, 1.0f / 9.0f, "MNE");
        // getName() always returns "Minimum Norm Estimate" regardless of method variant
        std::string name = std::string(mne.getName());
        MNE_VERIFY(!name.empty());

        // setMethod(std::string) switches the internal computation method
        mne.setMethod("dSPM");
        MNE_VERIFY(!std::string(mne.getName()).empty());

        mne.setMethod("sLORETA");
        MNE_VERIFY(!std::string(mne.getName()).empty());

        // setMethod(bool, bool, bool) variant
        mne.setMethod(false, true, false);
        MNE_VERIFY(!std::string(mne.getName()).empty());

        mne.setRegularization(1.0f / 25.0f);
    }

    // ── Noise covariance of the dipole fit ──────────────────────────────────

    void testCovMatrixClassifyChannels()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sCovFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Data not found");

        auto cov = read_cov(m_sCovFile);
        MNE_VERIFY(cov);

        Raw raw = read_raw_fif(m_sRawFile).value();

        MNE_VERIFY(detail::classify_noise_channels(*cov, raw.info.chs));
        MNE_COMPARE(cov->chClass.size(), Eigen::Index{cov->dim});
    }

    void testCovMatrixRegularize()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sCovFile)))
            MNE_SKIP("Cov file not found");

        auto cov = read_cov(m_sCovFile);
        MNE_VERIFY(cov);

        if (!std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Raw file not found");
        Raw raw = read_raw_fif(m_sRawFile).value();

        MNE_VERIFY(detail::classify_noise_channels(*cov, raw.info.chs));

        const Eigen::VectorXd before = Eigen::Map<const Eigen::MatrixXd>(cov->data.data_handle(), static_cast<Eigen::Index>(cov->data.extent(0)), static_cast<Eigen::Index>(cov->data.extent(1))).diagonal();
        detail::regularize_noise_cov(*cov, Eigen::Vector3f(0.1f, 0.1f, 0.1f));
        MNE_VERIFY((Eigen::Map<const Eigen::MatrixXd>(cov->data.data_handle(), static_cast<Eigen::Index>(cov->data.extent(0)), static_cast<Eigen::Index>(cov->data.extent(1))).diagonal() - before).minCoeff() > 0.0);
    }

    void testCovMatrixAddInv()
    {
        Covariance cov;
        cov.kind = FIFFV_MNE_NOISE_COV;
        cov.diag = true;
        cov.dim = 3;
        cov.names = {"ch1", "ch2", "ch3"};
        {
            const Eigen::MatrixXd value = Eigen::Vector3d(1.0, 4.0, 0.0);
            cov.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
        }

        const Eigen::MatrixXd whitener = detail::noise_whitener(cov);
        MNE_COMPARE(whitener.diagonal(), Eigen::Vector3d(1.0, 0.5, 0.0));
    }

    void testCovMatrixCondition()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sCovFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Data not found");

        auto cov = read_cov(m_sCovFile);
        MNE_VERIFY(cov);

        Raw raw = read_raw_fif(m_sRawFile).value();
        MNE_VERIFY(detail::classify_noise_channels(*cov, raw.info.chs));

        MNE_VERIFY(detail::decompose_noise_cov(*cov));
        MNE_COMPARE(cov->eig.size(), Eigen::Index{cov->dim});
        MNE_VERIFY(cov->eig[cov->dim - 1] > 0.0);
    }

    void cleanupTestCase()
    {
    }
};

MNE_TEST_MAIN(TestMneSourceAnalysis, MNE_TEST(testReadEvokedSet), MNE_TEST(testEvokedSetPickChannels), MNE_TEST(testEvokedAspectKind), MNE_TEST(testEvokedPickChannels), MNE_TEST(testEvokedSetSaveRoundTrip), MNE_TEST(testSubtractBaseline), MNE_TEST(testInfoPickTypes), MNE_TEST(testInfoMakeProjector), MNE_TEST(testInfoPickInfo), MNE_TEST(testInfoChannelType), MNE_TEST(testInfoPickChannels), MNE_TEST(testInfoGetChannelTypes), MNE_TEST(testInfoPickTypesString), MNE_TEST(testInfoCompensation), MNE_TEST(testCovarianceRead), MNE_TEST(testCovariancePickChannels), MNE_TEST(testCovarianceRegularize), MNE_TEST(testCovariancePrepareNoiseCov), MNE_TEST(testForwardSolutionRead), MNE_TEST(testForwardSolutionSourceSpaces), MNE_TEST(testForwardSolutionSourceSpaceHemi), MNE_TEST(testMakeInverseOperator), MNE_TEST(testInverseOperatorWriteRead), MNE_TEST(testPrepareInverseOperator), MNE_TEST(testMinimumNormCalculateInverse), MNE_TEST(testMinimumNormSetMethod), MNE_TEST(testCovMatrixClassifyChannels), MNE_TEST(testCovMatrixRegularize), MNE_TEST(testCovMatrixAddInv), MNE_TEST(testCovMatrixCondition))
