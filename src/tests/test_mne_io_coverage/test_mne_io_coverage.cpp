//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2010-2026 MNE-CPP Authors
 *
 * @file     test_mne_io_coverage.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @brief       Coverage tests for FIFFFile and SourceEstimate tokenization.
 */
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/log.h>
#include <memory>

#include <Eigen/Core>

#include <mne/io/fiff/fiff_file.h>
#include <mne/core/raw.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/io/fiff/fiff_dir_node.h>
#include <mne/core/evoked_set.h>


#include <mne/inv/source_estimate.h>
#include <mne/inv/source_token.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <string>
#include <filesystem>

using namespace mne;

//=============================================================================================================

class TestMneIoCoverage
{
private:
    std::string m_sDataPath;
    std::string m_sRawFile;
    std::string m_sEvokedFile;

public:
    void initTestCase()
    {
        m_sDataPath = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";
        m_sRawFile = m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        m_sEvokedFile = m_sDataPath + "/MEG/sample/sample_audvis-ave.fif";
    }

    // ── FIFFFile ──────────────────────────────────────────────────────────────

    void testFiffIODefault()
    {
        FIFFFile io;
        MNE_COMPARE(io.raw.size(), 0);
        MNE_COMPARE(io.evoked.size(), 0);
    }

    void testFiffIOReadRaw()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Raw file not found");

        FIFFFile io(m_sRawFile);

        MNE_VERIFY(io.raw.size() > 0);
    }

    void testFiffIOReadEvoked()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sEvokedFile)))
            MNE_SKIP("Evoked file not found");

        FIFFFile io(m_sEvokedFile);

        MNE_VERIFY(io.evoked.size() > 0);
    }

    void testFiffIOSetupRead()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Raw file not found");

        Info info;
        std::shared_ptr<FIFFDirNode> dirTree;
        bool ok = FIFFFile::setup_read(m_sRawFile, info, dirTree);
        MNE_VERIFY(ok);
        MNE_VERIFY(info.ch_names.size() > 0);
    }

    void testFiffIOWriteRaw()
    {
        if (!std::filesystem::exists(mne::path_from_utf8(m_sRawFile)))
            MNE_SKIP("Raw file not found");

        FIFFFile io(m_sRawFile);
        MNE_COMPARE(io.raw.size(), std::size_t(1));
        mne::TemporaryDirectory tmpDir;
        MNE_VERIFY(tmpDir.is_valid());
        const std::string outFile = mne::utf8_from_path(tmpDir.file_path("test_raw_write.fif"));
        MNE_VERIFY(io.write_raw(outFile, 0));
        MNE_VERIFY(std::filesystem::file_size(mne::path_from_utf8(outFile)) > 0);
    }

    // ── SourceEstimate tokenization ──────────────────────────────────────

    void testSourceEstimateDefault()
    {
        SourceEstimate stc;
        MNE_VERIFY(stc.empty());
    }

    void testSourceEstimateFromData()
    {
        int nSources = 100;
        int nTimes = 50;
        Eigen::MatrixXd sol = Eigen::MatrixXd::Random(nSources, nTimes);
        Eigen::VectorXi vertices = Eigen::VectorXi::LinSpaced(nSources, 0, nSources - 1);

        SourceEstimate stc(sol, make_indices<VertexIndex>(vertices), 0.0f, 0.001f);
        MNE_VERIFY(!stc.empty());
        MNE_COMPARE(stc.data.rows(), nSources);
        MNE_COMPARE(stc.data.cols(), nTimes);
    }

    void testSourceEstimateReduce()
    {
        int nSources = 100;
        int nTimes = 50;
        Eigen::MatrixXd sol = Eigen::MatrixXd::Random(nSources, nTimes);
        Eigen::VectorXi vertices = Eigen::VectorXi::LinSpaced(nSources, 0, nSources - 1);

        SourceEstimate stc(sol, make_indices<VertexIndex>(vertices), 0.0f, 0.001f);

        SourceEstimate reduced = stc.reduce(10, 20);
        MNE_COMPARE(reduced.data.cols(), 20);
        MNE_COMPARE(reduced.data.rows(), nSources);
    }

    void testSourceEstimateWriteRead()
    {
        int nSources = 50;
        int nTimes = 10;
        Eigen::MatrixXd sol = Eigen::MatrixXd::Random(nSources, nTimes);
        Eigen::VectorXi vertices = Eigen::VectorXi::LinSpaced(nSources, 0, nSources - 1);

        SourceEstimate stc(sol, make_indices<VertexIndex>(vertices), 0.0f, 0.001f);

        mne::TemporaryDirectory tmpDir;
        MNE_VERIFY(tmpDir.is_valid());
        std::string stcFile = mne::utf8_from_path(tmpDir.file_path("test.stc"));

        MNE_VERIFY(stc.write(stcFile));
        const SourceEstimate stcRead = SourceEstimate::read(stcFile).value();
        MNE_COMPARE(stcRead.data.rows(), nSources);
        MNE_COMPARE(stcRead.data.cols(), nTimes);
    }

    void testTokenize()
    {
        int nSources = 20;
        int nTimes = 5;
        Eigen::MatrixXd sol = Eigen::MatrixXd::Random(nSources, nTimes);
        Eigen::VectorXi vertices = Eigen::VectorXi::LinSpaced(nSources, 0, nSources - 1);

        SourceEstimate stc(sol, make_indices<VertexIndex>(vertices), 0.0f, 0.001f);

        // Tokenize with default options
        std::vector<SourceToken> tokens = mne::tokenize(stc);
        MNE_VERIFY(!tokens.empty());

        // Extract IDs
        std::vector<int32_t> ids = mne::token_ids(tokens);
        MNE_COMPARE(ids.size(), tokens.size());

        // Extract values
        std::vector<float> vals = mne::token_values(tokens);
        MNE_COMPARE(vals.size(), tokens.size());
    }

    void testTokenizeOptions()
    {
        int nSources = 20;
        int nTimes = 5;
        Eigen::MatrixXd sol = Eigen::MatrixXd::Random(nSources, nTimes);
        Eigen::VectorXi vertices = Eigen::VectorXi::LinSpaced(nSources, 0, nSources - 1);

        SourceEstimate stc(sol, make_indices<VertexIndex>(vertices), 0.0f, 0.001f);

        // Tokenize with minimal options
        SourceTokenizeOptions opts;
        opts.includeGridData = false;
        opts.includeCouplings = false;
        opts.includeFocalDipoles = false;
        opts.includeConnectivity = false;
        opts.includePositions = false;

        std::vector<SourceToken> minTokens = mne::tokenize(stc, opts);
        MNE_VERIFY(!minTokens.empty());

        // Full tokenization should be larger
        SourceTokenizeOptions fullOpts;
        std::vector<SourceToken> fullTokens = mne::tokenize(stc, fullOpts);
        MNE_VERIFY(fullTokens.size() >= minTokens.size());
    }

    void testTokenizeSubsample()
    {
        int nSources = 100;
        int nTimes = 20;
        Eigen::MatrixXd sol = Eigen::MatrixXd::Random(nSources, nTimes);
        Eigen::VectorXi vertices = Eigen::VectorXi::LinSpaced(nSources, 0, nSources - 1);

        SourceEstimate stc(sol, make_indices<VertexIndex>(vertices), 0.0f, 0.001f);

        SourceTokenizeOptions opts;
        opts.maxSources = 10;
        opts.maxTimePoints = 5;

        std::vector<SourceToken> tokens = mne::tokenize(stc, opts);
        MNE_VERIFY(!tokens.empty());
    }

    void testFromTokensRoundTrip()
    {
        int nSources = 20;
        int nTimes = 5;
        Eigen::MatrixXd sol = Eigen::MatrixXd::Random(nSources, nTimes);
        Eigen::VectorXi vertices = Eigen::VectorXi::LinSpaced(nSources, 0, nSources - 1);

        SourceEstimate stc(sol, make_indices<VertexIndex>(vertices), 0.0f, 0.001f);

        // Tokenize and reconstruct
        std::vector<SourceToken> tokens = mne::tokenize(stc);
        SourceEstimate reconstructed = mne::from_tokens(tokens);

        // Verify basic properties match
        MNE_VERIFY(!reconstructed.empty());
        MNE_COMPARE(reconstructed.data.rows(), stc.data.rows());
        MNE_COMPARE(reconstructed.data.cols(), stc.data.cols());
    }

    void testSourceEstimateCopy()
    {
        int nSources = 10;
        int nTimes = 5;
        Eigen::MatrixXd sol = Eigen::MatrixXd::Random(nSources, nTimes);
        Eigen::VectorXi vertices = Eigen::VectorXi::LinSpaced(nSources, 0, nSources - 1);

        SourceEstimate stc(sol, make_indices<VertexIndex>(vertices), 0.0f, 0.001f);
        SourceEstimate copy(stc);
        MNE_VERIFY(!copy.empty());
        MNE_COMPARE(copy.data.rows(), nSources);
        MNE_COMPARE(copy.data.cols(), nTimes);
    }

    void testSourceEstimateClear()
    {
        int nSources = 10;
        int nTimes = 5;
        Eigen::MatrixXd sol = Eigen::MatrixXd::Random(nSources, nTimes);
        Eigen::VectorXi vertices = Eigen::VectorXi::LinSpaced(nSources, 0, nSources - 1);

        SourceEstimate stc(sol, make_indices<VertexIndex>(vertices), 0.0f, 0.001f);
        MNE_VERIFY(!stc.empty());

        stc.clear();
        // clear() sets tstep=0, but isEmpty() checks tstep==-1
        // Verify data is actually cleared
        MNE_COMPARE(stc.data.size(), 0);
        MNE_COMPARE(stc.vertices.size(), 0);
    }

    void cleanupTestCase()
    {
    }
};

MNE_TEST_MAIN(TestMneIoCoverage, MNE_TEST(testFiffIODefault), MNE_TEST(testFiffIOReadRaw), MNE_TEST(testFiffIOReadEvoked), MNE_TEST(testFiffIOSetupRead), MNE_TEST(testFiffIOWriteRaw), MNE_TEST(testSourceEstimateDefault), MNE_TEST(testSourceEstimateFromData), MNE_TEST(testSourceEstimateReduce), MNE_TEST(testSourceEstimateWriteRead), MNE_TEST(testTokenize), MNE_TEST(testTokenizeOptions), MNE_TEST(testTokenizeSubsample), MNE_TEST(testFromTokensRoundTrip), MNE_TEST(testSourceEstimateCopy), MNE_TEST(testSourceEstimateClear))

#include <vector>
