//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_simulate.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for simulation utilities.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "../common/scoped_log_capture.h"
#include <mne/dsp/simulate.h>
#include <mne/inv/source_estimate.h>
#include <mne/core/evoked.h>
#include <mne/core/info.h>
#include <mne/core/covariance.h>
#include <mne/core/named_matrix.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/fwd/forward.h>
#include <mne/base/log.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <regex>
#include <vector>
#include <format>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================

class TestDspSimulate
{
public:
    void initTestCase()
    {
    }

    //--- simulate_stc tests ---

    void testSimulateStcDimensions()
    {
        VectorXi allVerts(20);
        for (int i = 0; i < 20; ++i)
            allVerts(i) = i * 100;

        VectorXi activeVerts(3);
        activeVerts << 0, 500, 1000; // vertices 0, 5, 10

        SimulateSTCParams params;
        params.sfreq = 1000.0f;
        params.tmin = 0.0f;
        params.duration = 0.5f;

        SourceEstimate stc = simulate_stc({make_indices<VertexIndex>(activeVerts)}, {make_indices<VertexIndex>(allVerts)}, params);

        MNE_VERIFY(!stc.empty());
        MNE_COMPARE(stc.data.rows(), static_cast<Eigen::Index>(20));
        MNE_COMPARE(stc.data.cols(), static_cast<Eigen::Index>(500));
        MNE_COMPARE(stc.vertices.size(), static_cast<Eigen::Index>(20));
    }

    void testSimulateStcActiveVerticesNonZero()
    {
        VectorXi allVerts(10);
        for (int i = 0; i < 10; ++i)
            allVerts(i) = i;

        VectorXi activeVerts(2);
        activeVerts << 3, 7;

        SimulateSTCParams params;
        params.sfreq = 100.0f;
        params.duration = 1.0f;

        SourceEstimate stc = simulate_stc({make_indices<VertexIndex>(activeVerts)}, {make_indices<VertexIndex>(allVerts)}, params);

        MNE_VERIFY(!stc.empty());

        // Active vertices should have non-zero data
        MNE_VERIFY(stc.data.row(3).norm() > 0.0);
        MNE_VERIFY(stc.data.row(7).norm() > 0.0);

        // Inactive vertices should be zero
        MNE_VERIFY(stc.data.row(0).norm() < 1e-15);
        MNE_VERIFY(stc.data.row(1).norm() < 1e-15);
        MNE_VERIFY(stc.data.row(5).norm() < 1e-15);
    }

    void testSimulateStcReproducibility()
    {
        VectorXi allVerts(5);
        for (int i = 0; i < 5; ++i)
            allVerts(i) = i;
        VectorXi activeVerts(1);
        activeVerts << 2;

        SimulateSTCParams params;
        params.seed = 123;
        params.sfreq = 100.0f;
        params.duration = 0.1f;

        SourceEstimate stc1 = simulate_stc({make_indices<VertexIndex>(activeVerts)}, {make_indices<VertexIndex>(allVerts)}, params);
        SourceEstimate stc2 = simulate_stc({make_indices<VertexIndex>(activeVerts)}, {make_indices<VertexIndex>(allVerts)}, params);

        MNE_VERIFY((stc1.data - stc2.data).norm() < 1e-15);
    }

    void testSimulateStcInvalidVertex()
    {
        VectorXi allVerts(3);
        allVerts << 0, 1, 2;
        VectorXi activeVerts(1);
        activeVerts << 999; // not in allVerts

        SourceEstimate stc = simulate_stc({make_indices<VertexIndex>(activeVerts)}, {make_indices<VertexIndex>(allVerts)});
        MNE_VERIFY(stc.empty());
    }

    //--- simulate_stc_from_waveforms tests ---

    void testSimulateFromWaveforms()
    {
        VectorXi allVerts(5);
        for (int i = 0; i < 5; ++i)
            allVerts(i) = i;
        VectorXi activeVerts(2);
        activeVerts << 1, 3;

        MatrixXd waveforms(2, 100);
        waveforms.row(0) = VectorXd::Ones(100).transpose();
        waveforms.row(1) = VectorXd::Ones(100).transpose() * 2.0;

        SourceEstimate stc = simulate_stc_from_waveforms(waveforms, {make_indices<VertexIndex>(activeVerts)}, {make_indices<VertexIndex>(allVerts)}, 0.0f, 0.001f);

        MNE_VERIFY(!stc.empty());
        MNE_COMPARE(stc.data.rows(), static_cast<Eigen::Index>(5));
        MNE_COMPARE(stc.data.cols(), static_cast<Eigen::Index>(100));

        // Check waveforms placed correctly
        MNE_VERIFY(std::abs(stc.data(1, 50) - 1.0) < 1e-10);
        MNE_VERIFY(std::abs(stc.data(3, 50) - 2.0) < 1e-10);
        MNE_VERIFY(std::abs(stc.data(0, 50)) < 1e-15);
    }

    void testSimulateFromWaveformsMismatch()
    {
        VectorXi allVerts(3);
        allVerts << 0, 1, 2;
        VectorXi activeVerts(2);
        activeVerts << 0, 1;

        MatrixXd waveforms(3, 10); // 3 rows but only 2 active verts

        SourceEstimate stc = simulate_stc_from_waveforms(waveforms, {make_indices<VertexIndex>(activeVerts)}, {make_indices<VertexIndex>(allVerts)});
        MNE_VERIFY(stc.empty());
    }

    void testSimulateFromWaveformsKeepsHemispheres()
    {
        // Vertex 5 is in both hemispheres: the right-hemisphere source must land on the right hemisphere's vertex 5
        const std::vector<std::vector<VertexIndex>> all{make_indices<VertexIndex>(std::vector<int>{1, 5, 9}), make_indices<VertexIndex>(std::vector<int>{2, 5})};
        MatrixXd waveforms(2, 3);
        waveforms << 1.0, 2.0, 3.0,
            -1.0, -2.0, -3.0;

        const SourceEstimate stc = simulate_stc_from_waveforms(waveforms, {{VertexIndex(9)}, {VertexIndex(5)}}, all, 0.0f, 0.001f);

        MNE_COMPARE(stc.data.rows(), Eigen::Index(5));
        MNE_COMPARE(stc.nVerticesLh, 3);
        MNE_VERIFY(stc.data.row(2) == waveforms.row(0));
        MNE_VERIFY(stc.data.row(4) == waveforms.row(1));
        MNE_VERIFY(stc.data.row(1).isZero());
        MNE_COMPARE(stc.row_hemispheres(), (std::vector<int>{0, 0, 0, 1, 1}));
    }

    void testSimulateFromWaveformsVertexNotInItsHemisphere()
    {
        // Vertex 9 is a vertex of the left hemisphere only; asked for on the right it is refused, not placed elsewhere
        const std::vector<std::vector<VertexIndex>> all{make_indices<VertexIndex>(std::vector<int>{1, 5, 9}), make_indices<VertexIndex>(std::vector<int>{2, 5})};
        ScopedLogCapture capture;
        const SourceEstimate stc = simulate_stc_from_waveforms(MatrixXd::Ones(1, 3), {{}, {VertexIndex(9)}}, all, 0.0f, 0.001f);
        MNE_VERIFY(stc.empty());
        MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, std::regex("placement/vertex-not-in-source-space.*9")), capture.dump().c_str());
    }

    //--- simulate_evoked tests ---

    void testSimulateEvokedNoiselessDimensions()
    {
        // Create a minimal forward solution
        const int nChan = 10;
        const int nSrc = 5;
        const int nTimes = 50;

        Forward fwd;
        const MatrixXd gain = MatrixXd::Random(nChan, nSrc);
        fwd.sol.data = mne::to_matrix(mne::MatrixView<const double>(gain.data(), nChan, nSrc));

        // Create source estimate
        VectorXi verts(nSrc);
        for (int i = 0; i < nSrc; ++i)
            verts(i) = i;
        MatrixXd srcData = MatrixXd::Ones(nSrc, nTimes);
        SourceEstimate stc(srcData, make_indices<VertexIndex>(verts), 0.0f, 0.001f);

        // Create info
        Info info;
        info.sfreq = 1000.0;
        info.nchan = nChan;
        for (int i = 0; i < nChan; ++i) {
            ChannelInfo ch;
            ch.ch_name = std::format("CH{}", i);
            info.chs.push_back(ch);
            info.ch_names.push_back(ch.ch_name);
        }

        Evoked evoked = simulate_evoked_noiseless(fwd, stc, info);

        MNE_COMPARE(static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(nChan));
        MNE_COMPARE(static_cast<Eigen::Index>(evoked.data.extent(1)), static_cast<Eigen::Index>(nTimes));
        MNE_COMPARE(evoked.times.size(), static_cast<Eigen::Index>(nTimes));
    }

    void testSimulateEvokedForwardProjection()
    {
        // Verify data = G * stc
        const int nChan = 3;
        const int nSrc = 2;
        const int nTimes = 4;

        Forward fwd;
        const MatrixXd gain = MatrixXd::Identity(nChan, nSrc);
        fwd.sol.data = mne::to_matrix(mne::MatrixView<const double>(gain.data(), nChan, nSrc));
        // G = [[1,0],[0,1],[0,0]]

        VectorXi verts(nSrc);
        verts << 0, 1;
        MatrixXd srcData(nSrc, nTimes);
        srcData << 1, 2, 3, 4,
            5, 6, 7, 8;
        SourceEstimate stc(srcData, make_indices<VertexIndex>(verts), 0.0f, 0.001f);

        Info info;
        info.sfreq = 1000.0;
        info.nchan = nChan;
        for (int i = 0; i < nChan; ++i) {
            ChannelInfo ch;
            ch.ch_name = std::format("CH{}", i);
            info.chs.push_back(ch);
            info.ch_names.push_back(ch.ch_name);
        }

        Evoked evoked = simulate_evoked_noiseless(fwd, stc, info);

        // Row 0 should equal source 0 data
        MNE_VERIFY(std::abs((evoked.data[0, 0]) - 1.0) < 1e-10);
        MNE_VERIFY(std::abs((evoked.data[0, 3]) - 4.0) < 1e-10);
        // Row 1 should equal source 1 data
        MNE_VERIFY(std::abs((evoked.data[1, 0]) - 5.0) < 1e-10);
        // Row 2 should be zero (no gain)
        MNE_VERIFY(std::abs((evoked.data[2, 0])) < 1e-10);
    }

    void testSimulateEvokedWithNoise()
    {
        const int nChan = 5;
        const int nSrc = 3;
        const int nTimes = 100;

        Forward fwd;
        const MatrixXd gain = MatrixXd::Random(nChan, nSrc) * 0.1;
        fwd.sol.data = mne::to_matrix(mne::MatrixView<const double>(gain.data(), nChan, nSrc));

        VectorXi verts(nSrc);
        for (int i = 0; i < nSrc; ++i)
            verts(i) = i;
        MatrixXd srcData = MatrixXd::Zero(nSrc, nTimes);
        SourceEstimate stc(srcData, make_indices<VertexIndex>(verts), 0.0f, 0.001f);

        Info info;
        info.sfreq = 1000.0;
        info.nchan = nChan;
        for (int i = 0; i < nChan; ++i) {
            ChannelInfo ch;
            ch.ch_name = std::format("CH{}", i);
            ch.kind = FIFFV_EEG_CH;
            info.chs.push_back(ch);
            info.ch_names.push_back(ch.ch_name);
        }

        // Identity noise covariance
        Covariance noiseCov;
        noiseCov.dim = nChan;
        noiseCov.names = info.ch_names;
        {
            const Eigen::MatrixXd value = MatrixXd::Identity(nChan, nChan) * 1e-24;
            noiseCov.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
        }
        noiseCov.kind = 1;

        Evoked evoked = simulate_evoked(fwd, stc, info, noiseCov, 1, 42);

        // Source is zero, so evoked should be purely noise
        MNE_VERIFY(evoked.data.norm() > 0.0); // noise should be non-zero
        MNE_COMPARE(evoked.nave, 1);
    }

    /**
     * Reference values produced by mne.cov.compute_whitener(cov, info, pca=True, return_colorer=True) (mne 1.11),
     * the colourer mne.simulation.simulate_evoked draws its noise with: colorer @ colorer.T / outer(scale, scale)
     * for channels M1-M3 (mag) and E1-E2 (eeg), C = (A^T A) * outer(scale, scale), scale 1e-13 / 1e-6.
     * MEG and EEG noise are independent; the noise is divided by sqrt(nave).
     */
    void testSimulateEvokedNoiseMatchesMnePython()
    {
        const int nChan = 5;
        const int nTimes = 40000;
        const int nave = 4;
        MatrixXd a(5, 5);
        a << 1.0, 0.3, 0.1, 0.5, 0.2, 0.0, 1.0, 0.2, 0.1, 0.4, 0.0, 0.0, 1.0, 0.3, 0.1, 0.0, 0.0, 0.0, 1.0, 0.6, 0.0, 0.0, 0.0, 0.0, 1.0;
        MatrixXd expected(5, 5);
        expected << 1.0, 0.3, 0.1, 0.0, 0.0, 0.3, 1.09, 0.23, 0.0, 0.0, 0.1, 0.23, 1.05, 0.0, 0.0, 0.0, 0.0, 0.0, 1.35, 0.77, 0.0, 0.0, 0.0, 0.77, 1.57;
        const VectorXd scale = (VectorXd(5) << 1e-13, 1e-13, 1e-13, 1e-6, 1e-6).finished();

        Info info;
        info.sfreq = 1000.0;
        const StringList names{"M1", "M2", "M3", "E1", "E2"};
        for (int i = 0; i < nChan; ++i) {
            ChannelInfo ch;
            ch.ch_name = names[i];
            ch.kind = i < 3 ? FIFFV_MEG_CH : FIFFV_EEG_CH;
            ch.unit = i < 3 ? FIFF_UNIT_T : FIFF_UNIT_V;
            info.chs.push_back(ch);
            info.ch_names.push_back(names[i]);
        }
        info.nchan = nChan;

        Covariance cov;
        cov.kind = FIFFV_MNE_NOISE_COV;
        cov.dim = nChan;
        cov.names = names;
        {
            const Eigen::MatrixXd value = (a.transpose() * a).cwiseProduct(scale * scale.transpose());
            cov.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
        }

        Forward fwd;
        fwd.sol.data = mne::Matrix<double>(static_cast<std::size_t>(nChan), static_cast<std::size_t>(1));
        const SourceEstimate stc(MatrixXd::Zero(1, nTimes), {VertexIndex(0)}, 0.0f, 0.001f);

        const Evoked evoked = simulate_evoked(fwd, stc, info, cov, nave, 7);
        MNE_COMPARE(static_cast<Eigen::Index>(evoked.data.extent(0)), Eigen::Index(nChan));
        const MatrixXd empirical = Eigen::Map<const Eigen::MatrixXd>((evoked.data * evoked.data.transpose() / nTimes * nave).data_handle(), static_cast<Eigen::Index>((evoked.data * evoked.data.transpose() / nTimes * nave).extent(0)), static_cast<Eigen::Index>((evoked.data * evoked.data.transpose() / nTimes * nave).extent(1))).cwiseQuotient(scale * scale.transpose());
        MNE_VERIFY2((empirical - expected).cwiseAbs().maxCoeff() < 0.05,
                    std::format("max deviation {}, M1-E1 {}", (empirical - expected).cwiseAbs().maxCoeff(), empirical(0, 3)));
    }

    void testSimulateEvokedEmptyForward()
    {
        Forward fwd;
        SourceEstimate stc;
        Info info;
        Covariance cov;

        Evoked evoked = simulate_evoked(fwd, stc, info, cov);
        MNE_COMPARE(evoked.data.size(), static_cast<Eigen::Index>(0));
    }

    void cleanupTestCase()
    {
    }
};

//=============================================================================================================

MNE_TEST_MAIN(TestDspSimulate, MNE_TEST(testSimulateStcDimensions), MNE_TEST(testSimulateStcActiveVerticesNonZero), MNE_TEST(testSimulateStcReproducibility), MNE_TEST(testSimulateStcInvalidVertex), MNE_TEST(testSimulateFromWaveforms), MNE_TEST(testSimulateFromWaveformsMismatch), MNE_TEST(testSimulateFromWaveformsKeepsHemispheres), MNE_TEST(testSimulateFromWaveformsVertexNotInItsHemisphere), MNE_TEST(testSimulateEvokedNoiselessDimensions), MNE_TEST(testSimulateEvokedForwardProjection), MNE_TEST(testSimulateEvokedWithNoise), MNE_TEST(testSimulateEvokedNoiseMatchesMnePython), MNE_TEST(testSimulateEvokedEmptyForward))
