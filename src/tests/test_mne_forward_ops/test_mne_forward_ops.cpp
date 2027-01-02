//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2010-2026 MNE-CPP Authors
 *
 * @file     test_mne_forward_ops.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @brief       Tests for Forward operations: pick, prepare, orient prior, depth prior.
 */
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/core/channel_name.h>

#include <mne/base/string_utils.h>
#include <mne/base/log.h>
#include "../common/scoped_log_capture.h"

#include <Eigen/Core>

#include <cmath>

#include <mne/io/io.h>
#include <mne/core/info.h>
#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/core/raw.h>

#include <mne/fwd/forward.h>
#include <mne/inv/inverse_operator.h>
#include <mne/fwd/source_space/source_spaces.h>
#include <mne/core/evoked.h>
#include <mne/inv/inv_convenience.h>
#include <mne/inv/source_estimate.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/base/temporary_directory.h>
#include <format>
#include <vector>
#include <string>
#include <algorithm>
#include <filesystem>
#include <utility>
#include <cstdint>

using namespace mne;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Eigen::VectorXi;
using mne::SourceEstimate;

//=============================================================================================================

class TestMneForwardOps
{
private:
    std::string m_sDataPath;
    std::string m_sFwdFile;
    std::string m_sRawFile;
    std::string m_sCovFile;
    Forward m_fwd;
    bool m_bFwdLoaded;

public:
    void initTestCase()
    {
        m_sDataPath = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";
        m_sFwdFile = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        m_sRawFile = m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        m_sCovFile = m_sDataPath + "/MEG/sample/sample_audvis-cov.fif";

        m_bFwdLoaded = false;
        if (std::filesystem::exists(mne::path_from_utf8(m_sFwdFile))) {
            Forward fwd(m_sFwdFile);
            if (!fwd.empty()) {
                m_fwd = fwd;
                m_bFwdLoaded = true;
            }
        }
    }

    // ── pick_channels ───────────────────────────────────────────────────────

    void testPickChannelsByInclude()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        // Pick a subset of channels
        StringList include;
        for (int i = 0; i < std::min(10, static_cast<int>(m_fwd.info.ch_names.size())); ++i) {
            include.push_back(m_fwd.info.ch_names[i]);
        }

        Forward picked = m_fwd.pick_channels(include);
        MNE_VERIFY(!picked.empty());
        // pick_channels should reduce channel count
        MNE_VERIFY(picked.nchan > 0);
        MNE_VERIFY(picked.nchan <= m_fwd.nchan);
        MNE_VERIFY(picked.info.ch_names == include);
        MNE_COMPARE(std::ssize(picked.info.chs), std::ssize(include));
    }

    void testPickChannelsByExclude()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        // Exclude some channels
        StringList exclude;
        for (int i = 0; i < std::min(5, static_cast<int>(m_fwd.info.ch_names.size())); ++i) {
            exclude.push_back(m_fwd.info.ch_names[i]);
        }

        StringList emptyInclude;
        Forward picked = m_fwd.pick_channels(emptyInclude, exclude);
        MNE_VERIFY(!picked.empty());
        MNE_VERIFY(picked.nchan < m_fwd.nchan);
    }

    // ── pick_types ──────────────────────────────────────────────────────────

    void testPickTypesMeg()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        Forward megFwd = m_fwd.pick_types(true, false);
        MNE_VERIFY(!megFwd.empty());
        MNE_VERIFY(megFwd.nchan > 0);
        MNE_VERIFY(megFwd.nchan <= m_fwd.nchan);
        // The measurement info names exactly the picked rows
        MNE_VERIFY(megFwd.info.ch_names == megFwd.sol.row_names);
        MNE_COMPARE(std::ssize(megFwd.info.ch_names), static_cast<std::ptrdiff_t>(megFwd.nchan));
    }

    void testPickTypesEeg()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        Forward eegFwd = m_fwd.pick_types(false, true);
        // EEG channels may or may not be present
        if (!eegFwd.empty()) {
            MNE_VERIFY(eegFwd.nchan > 0);
        }
    }

    void testSingleModalityFilesReadBack_data()
    {
        // Sum |G| of mne.pick_types_forward(fwd, meg=..., eeg=...) (mne 1.11)
        mne::test::add_column<bool>("meg");
        mne::test::add_column<int>("nchan");
        mne::test::add_column<double>("absSum");
        mne::test::new_row("MEG") << true << 306 << 117.14173126220703;
        mne::test::new_row("EEG") << false << 60 << 66901760.0;
    }

    void testSingleModalityFilesReadBack()
    {
        MNE_FETCH(bool, meg);
        MNE_FETCH(int, nchan);
        MNE_FETCH(double, absSum);
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        // A file with only an MEG or only an EEG solution, as mne.write_forward_solution writes it
        mne::TemporaryDirectory dir;
        const std::filesystem::path path = dir.file_path("single-fwd.fif");
        MNE_VERIFY(m_fwd.pick_types(meg, !meg).write(path));
        Forward read(path);
        MNE_VERIFY(!read.empty());
        MNE_COMPARE(read.nchan, nchan);
        MNE_COMPARE(read.nsource, 7928);
        MNE_COMPARE(static_cast<Eigen::Index>(read.sol.data.extent(1)), 3 * 7928);
        MNE_VERIFY(std::abs(Eigen::Map<const Eigen::MatrixXd>(read.sol.data.data_handle(), static_cast<Eigen::Index>(read.sol.data.extent(0)), static_cast<Eigen::Index>(read.sol.data.extent(1))).cwiseAbs().sum() - absSum) < 1e-5 * absSum);

        // Read with fixed orientation it keeps one column per source
        Forward fixed(path, {.force_fixed = true});
        MNE_COMPARE(fixed.nchan, nchan);
        MNE_COMPARE(static_cast<Eigen::Index>(fixed.sol.data.extent(1)), 7928);
    }

    // ── to_fixed_ori ────────────────────────────────────────────────────────

    void testToFixedOri()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        Forward fwdCopy = m_fwd;

        fwdCopy.to_fixed_ori();

        // After fixed orientation: sols should still be valid
        MNE_VERIFY(static_cast<Eigen::Index>(fwdCopy.sol.data.extent(1)) > 0);
        MNE_VERIFY(static_cast<Eigen::Index>(fwdCopy.sol.data.extent(0)) > 0);
    }

    // ── read_forward_solution ───────────────────────────────────────────────

    void testReadMatchesMnePython()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        // Reference values produced by mne.read_forward_solution(fwd file) (mne 1.11): gain shape (366, 23784),
        // G[0, 0], G[200, 1000], G[365, 23783], sum |G|; nuse 3956 / 3972; mne.forward.is_fixed_orient(fwd) False
        const Eigen::Map<const Eigen::MatrixXd> g(m_fwd.sol.data.data_handle(), static_cast<Eigen::Index>(m_fwd.sol.data.extent(0)), static_cast<Eigen::Index>(m_fwd.sol.data.extent(1)));
        MNE_COMPARE(g.rows(), Eigen::Index(366));
        MNE_COMPARE(g.cols(), Eigen::Index(23784));
        MNE_VERIFY(std::abs(g(0, 0) + 1.788588e-06) < 1e-12);
        MNE_VERIFY(std::abs(g(200, 1000) - 5.1578004e-06) < 1e-12);
        MNE_VERIFY(std::abs(g(365, 23783) - 33.151615) < 1e-5);
        MNE_VERIFY(std::abs(g.cwiseAbs().sum() - 6.6901876e+07) < 1e-6 * 6.6901876e+07);
        MNE_COMPARE(m_fwd.src.hemisphereAt(0)->nuse, 3956);
        MNE_COMPARE(m_fwd.src.hemisphereAt(1)->nuse, 3972);
        MNE_VERIFY(!m_fwd.isFixedOrient());
    }

    // ── apply_forward ───────────────────────────────────────────────────────

    void testApplyForwardMatchesMnePython()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        // Reference values produced by mne.apply_forward(fwd, stc, info) (mne 1.11) on this free-orientation forward
        // (converted to fixed with cortical patch statistics), info of sample_audvis-ave.fif with space-free names:
        //   stc vertices lh [841, 3046], rh [713], data = vstack([sin(t + 1), cos(0.5 t), 0.3 t - 0.4]) * 1e-8,
        //   t = 0..4, tmin 0.1, tstep 0.002. Rows: channel, samples 0, 2, 4.
        const Evoked ave = read_evoked((m_sDataPath + "/MEG/sample/sample_audvis-ave.fif"), 0).value();
        MatrixXd data(3, 5);
        for (int t = 0; t < 5; ++t) {
            data(0, t) = std::sin(t + 1.0) * 1e-8;
            data(1, t) = std::cos(0.5 * t) * 1e-8;
            data(2, t) = (0.3 * t - 0.4) * 1e-8;
        }
        SourceEstimate stc(data, make_indices<VertexIndex>(std::vector<int>{841, 3046, 713}), 0.1f, 0.002f);
        stc.nVerticesLh = 2;

        const Evoked evoked = mne::apply_forward(m_fwd, stc, ave.info);
        MNE_COMPARE(evoked.info.ch_names.size(), 366);
        MNE_COMPARE(evoked.info.ch_names.front(), std::string("MEG 0113"));
        MNE_VERIFY(std::abs(evoked.times[0] - 0.1f) < 1e-7f);
        const std::vector<std::pair<std::string, std::vector<double>>> expected = {
            {"MEG 0113", {2.29908704899e-13, 5.78211973512e-14, -2.13557499523e-13}},
            {"MEG 2443", {-1.04706535856e-12, -1.61720466574e-13, 1.11124408652e-12}},
            {"EEG 001", {-3.50052778352e-07, 1.34513634827e-08, 4.92685045566e-07}},
            {"EEG 060", {5.92750625114e-09, -2.18851835027e-07, -4.00659174832e-07}}};
        for (const auto& [name, values] : expected) {
            const int row = static_cast<int>(mne::index_of(evoked.info.ch_names, name));
            MNE_VERIFY2(row >= 0, name);
            for (int k = 0; k < 3; ++k) {
                const double got = evoked.data[row, 2 * k];
                MNE_VERIFY2(std::abs(got - values[k]) <= 1e-5 * std::abs(values[k]),
                            std::format("{} sample {}: {:.12g} vs mne {:.12g}", name, 2 * k, got, values[k]));
            }
        }
        MNE_VERIFY(std::abs(Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).cwiseAbs().sum() - 0.000162240427669) <= 1e-5 * 0.000162240427669);

        // Without the split between the hemispheres the right hemisphere starts where the vertex numbers restart
        // (713 after 3046), not every row is taken for the left hemisphere
        SourceEstimate unsplit(data, make_indices<VertexIndex>(std::vector<int>{841, 3046, 713}), 0.1f, 0.002f);
        MNE_COMPARE(unsplit.nVerticesLh, -1);
        MNE_VERIFY(mne::apply_forward(m_fwd, unsplit, ave.info).data == evoked.data);

        // A vertex the forward does not have is refused, as with mne's on_missing="raise"
        SourceEstimate missing(data.topRows(1), std::vector<VertexIndex>{VertexIndex(842)}, 0.1f, 0.002f);
        missing.nVerticesLh = 1;
        ScopedLogCapture capture;
        MNE_COMPARE(mne::apply_forward(m_fwd, missing, ave.info).data.size(), Eigen::Index(0));
        MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, std::regex("apply_forward.*842")), capture.dump().c_str());
    }

    // ── compute_orient_prior ────────────────────────────────────────────────

    void testComputeOrientPrior()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        // mne.forward.compute_orient_prior on convert_forward_solution(surf_ori=True): tangential components get loose
        Forward surfOri(m_sFwdFile, {.surf_ori = true});
        MNE_VERIFY(surfOri.surf_ori);
        Covariance prior = surfOri.compute_orient_prior(0.2f);
        MNE_COMPARE(prior.dim, 23784);
        MNE_COMPARE(prior.kind, FIFFV_MNE_ORIENT_PRIOR_COV);
        MNE_VERIFY(prior.diag);
        MNE_VERIFY(std::abs(Eigen::Map<const Eigen::MatrixXd>(prior.data.data_handle(), static_cast<Eigen::Index>(prior.data.extent(0)), static_cast<Eigen::Index>(prior.data.extent(1))).sum() - 11099.2) < 1e-3);
        for (int i = 0; i < 6; ++i) {
            MNE_COMPARE(static_cast<float>((prior.data[i, 0])), i % 3 == 2 ? 1.0f : 0.2f);
        }
        const mne::Matrix<double> looseOne = surfOri.compute_orient_prior(1.0f).data;
        MNE_COMPARE(Eigen::Map<const Eigen::MatrixXd>(looseOne.data_handle(), static_cast<Eigen::Index>(looseOne.extent(0)), static_cast<Eigen::Index>(looseOne.extent(1))).sum(), 23784.0);

        // mne raises for a Cartesian forward with loose < 1 and for loose != 0 with fixed orientation; MNE-CPP
        // falls back to free (loose 1) and to ones
        const mne::Matrix<double> cartesian = m_fwd.compute_orient_prior(0.2f).data;
        MNE_COMPARE(Eigen::Map<const Eigen::MatrixXd>(cartesian.data_handle(), static_cast<Eigen::Index>(cartesian.extent(0)), static_cast<Eigen::Index>(cartesian.extent(1))).sum(), 23784.0);
        Forward fixedOri(m_sFwdFile, {.force_fixed = true});
        prior = fixedOri.compute_orient_prior(0.2f);
        MNE_COMPARE(prior.data.size(), Eigen::Index(7928));
        MNE_COMPARE(Eigen::Map<const Eigen::MatrixXd>(prior.data.data_handle(), static_cast<Eigen::Index>(prior.data.extent(0)), static_cast<Eigen::Index>(prior.data.extent(1))).sum(), 7928.0);
    }

    // ── compute_depth_prior ─────────────────────────────────────────────────

    void testComputeDepthPrior_data()
    {
        mne::test::add_column<bool>("fixed");
        mne::test::add_column<bool>("limitDepthChs");
        mne::test::add_column<bool>("patches");
        mne::test::add_column<bool>("zeroSource");
        mne::test::add_column<double>("sum");
        mne::test::add_column<double>("first");
        mne::test::add_column<double>("at300");
        // mne.forward.compute_depth_prior(exp=0.8, limit=10) on the reference forward (float64), fixed via
        // convert_forward_solution(surf_ori=True, force_fixed=True); patch areas 1e-4 (1 + 0.5 sin(i)),
        // "zero": the first source's gain columns set to 0
        mne::test::new_row("free all nopatch") << false << false << false << false << 1184.0195577632926 << 0.07107741995621498 << 0.05195537546353134;
        mne::test::new_row("free all nopatch zero") << false << false << false << true << 1186.806325503424 << 1.0 << 0.05195537546353134;
        mne::test::new_row("free all patch") << false << false << true << false << 3301.162314698329 << 0.18673095543082796 << 0.08555748929128305;
        mne::test::new_row("free all patch zero") << false << false << true << true << 3303.602121832036 << 1.0 << 0.08555748929128305;
        mne::test::new_row("free limited nopatch") << false << true << false << false << 4943.62086633969 << 0.03942008089353401 << 0.05692038612759248;
        mne::test::new_row("free limited nopatch zero") << false << true << false << true << 4946.5026060970085 << 1.0 << 0.05692038612759248;
        mne::test::new_row("free limited patch") << false << true << true << false << 9792.431995152121 << 0.10245099653188249 << 0.092727679766952;
        mne::test::new_row("free limited patch zero") << false << true << true << true << 9795.124642162526 << 1.0 << 0.092727679766952;
        mne::test::new_row("fixed all nopatch") << true << false << false << false << 569.6915446311631 << 0.2221870817099831 << 0.04754109384838697;
        mne::test::new_row("fixed all nopatch zero") << true << false << false << true << 569.9928884859207 << 0.5235309364677159 << 0.04754109384838697;
        mne::test::new_row("fixed all patch") << true << false << true << false << 1514.81271061057 << 0.5578230861724156 << 0.039388414116389533;
        mne::test::new_row("fixed all patch zero") << true << false << true << true << 1515.2548875243979 << 1.0 << 0.03938841411638953;
        mne::test::new_row("fixed limited nopatch") << true << true << false << false << 2425.6244900339702 << 0.05772284507793688 << 0.053175981276141246;
        mne::test::new_row("fixed limited nopatch zero") << true << true << false << true << 2426.5667671888923 << 1.0 << 0.053175981276141246;
        mne::test::new_row("fixed limited patch") << true << true << true << false << 3754.105468584854 << 0.13276900194030072 << 0.04036324933994017;
        mne::test::new_row("fixed limited patch zero") << true << true << true << true << 3754.9726995829133 << 1.0 << 0.04036324933994017;
    }

    void testComputeDepthPrior()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");
        MNE_FETCH(bool, fixed);
        MNE_FETCH(bool, limitDepthChs);
        MNE_FETCH(bool, patches);
        MNE_FETCH(bool, zeroSource);
        MNE_FETCH(double, sum);
        MNE_FETCH(double, first);
        MNE_FETCH(double, at300);

        const Forward fwd = fixed ? Forward(m_sFwdFile, {.force_fixed = true}) : m_fwd;
        MatrixXd gain = Eigen::Map<const Eigen::MatrixXd>(fwd.sol.data.data_handle(), static_cast<Eigen::Index>(fwd.sol.data.extent(0)), static_cast<Eigen::Index>(fwd.sol.data.extent(1)));
        if (zeroSource) {
            gain.leftCols(fixed ? 1 : 3).setZero();
        }
        MatrixXd patchAreas;
        if (patches) {
            patchAreas = 1e-4 * (1.0 + 0.5 * VectorXd::LinSpaced(fwd.nsource, 0, fwd.nsource - 1).array().sin()).matrix();
        }
        // The measurement info restricted to the forward's channels, in its order
        const Raw raw = read_raw_fif(m_sRawFile).value();
        std::vector<int> sel(fwd.info.ch_names.size());
        for (int i = 0; i < std::ssize(sel); ++i) {
            sel[i] = static_cast<int>(mne::channel_index(raw.info.ch_names, fwd.info.ch_names[i]));
            MNE_VERIFY(sel[i] >= 0);
        }
        const Info info = raw.info.pick_info(sel);
        const Covariance prior = Forward::compute_depth_prior(gain, info, fixed, 0.8, 10.0, patchAreas, limitDepthChs);
        MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(prior.data.extent(0))), static_cast<int>(gain.cols()));
        MNE_VERIFY2(std::abs(Eigen::Map<const Eigen::MatrixXd>(prior.data.data_handle(), static_cast<Eigen::Index>(prior.data.extent(0)), static_cast<Eigen::Index>(prior.data.extent(1))).sum() - sum) < 1e-5 * sum, std::format("{:.17g}", Eigen::Map<const Eigen::MatrixXd>(prior.data.data_handle(), static_cast<Eigen::Index>(prior.data.extent(0)), static_cast<Eigen::Index>(prior.data.extent(1))).sum()));
        MNE_VERIFY2(std::abs((prior.data[0, 0]) - first) < 1e-5 * first, std::format("{:.17g}", (prior.data[0, 0])));
        MNE_VERIFY2(std::abs((prior.data[300, 0]) - at300) < 1e-5 * at300, std::format("{:.17g}", (prior.data[300, 0])));
    }

    // ── prepare_forward ─────────────────────────────────────────────────────

    void testPrepareForward()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");
        if (!std::filesystem::exists(mne::path_from_utf8(m_sCovFile)) || !std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Data files not found");

        Covariance noiseCov = read_cov(m_sCovFile).value();

        Raw raw = read_raw_fif(m_sRawFile).value();

        Info outFwdInfo;
        Eigen::MatrixXd gain;
        Covariance outNoiseCov;
        Eigen::MatrixXd whitener;
        std::int32_t numNonZero;

        m_fwd.prepare_forward(raw.info, noiseCov, false,
                              outFwdInfo, gain, outNoiseCov, whitener, numNonZero);

        MNE_VERIFY(gain.rows() > 0);
        MNE_VERIFY(gain.cols() > 0);
        MNE_VERIFY(numNonZero > 0);
        MNE_VERIFY(whitener.rows() > 0);

        // Both whiteners invert the noise covariance on its non-zero subspace (mne _get_whitener):
        // the PCA one (n_nzero x n_chan) whitens it to the identity and has the same W^T W
        Eigen::MatrixXd pcaWhitener;
        std::int32_t pcaNumNonZero = 0;
        m_fwd.prepare_forward(raw.info, noiseCov, true,
                              outFwdInfo, gain, outNoiseCov, pcaWhitener, pcaNumNonZero);
        const Eigen::Index nChan = whitener.cols();
        MNE_COMPARE(pcaNumNonZero, numNonZero);
        MNE_COMPARE(pcaWhitener.rows(), Eigen::Index(numNonZero));
        MNE_COMPARE(pcaWhitener.cols(), nChan);
        // Its rows are the eigenvectors of the non-zero eigenvalues, each scaled by 1/sqrt(eigenvalue)
        Eigen::VectorXd scale(numNonZero);
        for (Eigen::Index i = 0, k = 0; i < std::ssize(outNoiseCov.eig); ++i) {
            if (outNoiseCov.eig[i] > 0)
                scale(k++) = std::sqrt(outNoiseCov.eig[i]);
        }
        const Eigen::MatrixXd orthonormal = scale.asDiagonal() * pcaWhitener * pcaWhitener.transpose() * scale.asDiagonal();
        MNE_VERIFY((orthonormal - Eigen::MatrixXd::Identity(numNonZero, numNonZero)).cwiseAbs().maxCoeff() < 1e-9);
        const Eigen::MatrixXd full = whitener.transpose() * whitener;
        MNE_VERIFY((pcaWhitener.transpose() * pcaWhitener - full).cwiseAbs().maxCoeff() < 1e-6 * full.cwiseAbs().maxCoeff());
    }

    // ── Forward solution write/read round-trip ──────────────────────────────

    void testForwardSolutionWriteRead()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        mne::TemporaryDirectory scratch;
        std::string tmpFile = mne::utf8_from_path(scratch.file_path("test_fwd_roundtrip.fif"));
        const bool written = m_fwd.write(tmpFile).has_value();
        MNE_VERIFY(written);
        if (written) {
            Forward reloaded(tmpFile);
            MNE_VERIFY(!reloaded.empty());
            MNE_COMPARE(reloaded.nsource, m_fwd.nsource);
            MNE_COMPARE(reloaded.nchan, m_fwd.nchan);
            std::filesystem::remove(mne::path_from_utf8(tmpFile));
        } else {
            Log::warning("Forward solution write failed — code path exercised");
        }
    }

    // ── Source space hemisphere access ───────────────────────────────────────

    void testSourceSpaceProperties()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        MNE_COMPARE(m_fwd.src.size(), 2); // Left and right hemisphere

        for (int h = 0; h < 2; ++h) {
            MNE_VERIFY(m_fwd.src[h].nuse > 0);
            MNE_VERIFY(m_fwd.src[h].np > 0);
            MNE_VERIFY(m_fwd.src[h].rr.rows() > 0);
        }
    }

    // ── Source orientations ─────────────────────────────────────────────────

    void testSourceOrientations()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        MNE_VERIFY(m_fwd.source_rr.rows() == m_fwd.nsource);
        MNE_VERIFY(m_fwd.source_nn.rows() > 0);
        MNE_VERIFY(m_fwd.source_rr.cols() == 3);
        MNE_VERIFY(m_fwd.source_nn.cols() == 3);
    }

    // ── Gain matrix properties ──────────────────────────────────────────────

    void testGainMatrixProperties()
    {
        if (!m_bFwdLoaded)
            MNE_SKIP("Forward solution not loaded");

        MNE_VERIFY(!m_fwd.sol.empty());
        MNE_VERIFY(static_cast<Eigen::Index>(m_fwd.sol.data.extent(0)) == m_fwd.nchan);
        MNE_VERIFY(static_cast<Eigen::Index>(m_fwd.sol.data.extent(1)) > 0);
    }

    void cleanupTestCase()
    {
    }
};

MNE_TEST_MAIN(TestMneForwardOps, MNE_TEST(testPickChannelsByInclude), MNE_TEST(testPickChannelsByExclude), MNE_TEST(testPickTypesMeg), MNE_TEST(testPickTypesEeg), MNE_TEST_DATA(testSingleModalityFilesReadBack), MNE_TEST(testToFixedOri), MNE_TEST(testReadMatchesMnePython), MNE_TEST(testApplyForwardMatchesMnePython), MNE_TEST(testComputeOrientPrior), MNE_TEST_DATA(testComputeDepthPrior), MNE_TEST(testPrepareForward), MNE_TEST(testForwardSolutionWriteRead), MNE_TEST(testSourceSpaceProperties), MNE_TEST(testSourceOrientations), MNE_TEST(testGainMatrixProperties))
