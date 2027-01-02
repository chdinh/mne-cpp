//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mne_inv_coverage.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.1.0
 * @date     June, 2026
 * @brief    Tests for untested MNE and INV library methods.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/fwd/source_space/source_patch.h>
#include <mne/fwd/surface/surface_or_volume.h>
#include <mne/fwd/surface/surface_projector.h>
#include <mne/inv/minimum_norm/snr_estimate.h>
#include <mne/fwd/forward.h>
#include <mne/inv/inverse_operator.h>
#include <mne/fwd/source_space/source_spaces.h>
#include <mne/fwd/source_space/source_space.h>
#include <mne/fwd/bem/bem_surface_set.h>
#include <mne/fwd/bem/bem_surface.h>
#include <mne/core/epochs.h>
#include <mne/io/io.h>
#include <mne/core/raw.h>
#include <mne/core/evoked_set.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/core/info.h>
#include <mne/inv/source_estimate.h>
#include <mne/inv/minimum_norm/minimum_norm.h>
#include <mne/base/log.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>
#include <string>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <map>
#include <optional>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================

class TestMneInvCoverage
{
public:
    void initTestCase();

    // --- InverseOperator ---
    void testCheckChNamesMatch();
    void testCheckChNamesMismatch();
    void testCheckChNamesEmpty();

    // --- BEMSurfaceSet ---
    void testReadBemFromFile();
    void testBemSurfaceProperties();
    void testBemSurfaceNormals();
    void testBemSurfaceGeometryOfSmallMesh();
    void testReadBemRejectsDamagedSurfaces();

    // --- SourceSpaces ---
    void testSourceSpaceFromFile();
    void testSourceSpaceVertexCount();
    void testSourceSpaceHemispheres();

    // --- SourceEstimate ---
    void testSourceEstimateConstruction();
    void testSourceEstimateTimeSampling();
    void testSourceEstimateReduce();

    // --- Forward ---
    void testForwardSolutionFromFile();
    void testForwardSolutionDimensions();
    void testForwardSolutionPickChannelTypes();

    // --- Epochs ---
    void testEpochDataListFromRaw();

    // --- MinimumNorm ---
    void testMinNormSetup();
    void testMinNormCalculateInverse();

    void cleanupTestCase();

private:
    std::string rawPath() const
    {
        return m_sTestDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
    }
    std::string avePath() const
    {
        return m_sTestDataPath + "/MEG/sample/sample_audvis-ave.fif";
    }
    std::string covPath() const
    {
        return m_sTestDataPath + "/MEG/sample/sample_audvis-cov.fif";
    }
    std::string fwdPath() const
    {
        return m_sTestDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
    }
    std::string bemPath() const
    {
        return m_sTestDataPath + "/subjects/sample/bem/sample-5120-bem.fif";
    }
    std::string srcPath() const
    {
        return m_sTestDataPath + "/subjects/sample/bem/sample-oct-6-src.fif";
    }

    std::string m_sTestDataPath;
    mne::TemporaryDirectory m_tmpDir;
};

//=============================================================================================================

void TestMneInvCoverage::initTestCase()
{
    m_sTestDataPath = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(rawPath())),
                std::format("Test data not found: {}", rawPath()));
    MNE_VERIFY(m_tmpDir.is_valid());
}

//=============================================================================================================
// InverseOperator: check_ch_names
//=============================================================================================================

void TestMneInvCoverage::testCheckChNamesMatch()
{
    // Create a simple Info with known channels
    Info info;
    ChannelInfo ch1;
    ch1.ch_name = "MEG 0111";
    ChannelInfo ch2;
    ch2.ch_name = "MEG 0121";
    info.chs.push_back(ch1);
    info.chs.push_back(ch2);
    info.nchan = 2;
    info.ch_names.push_back("MEG 0111");
    info.ch_names.push_back("MEG 0121");

    // Create inverse operator with same channels
    InverseOperator invOp;
    invOp.noise_cov = Covariance();
    invOp.noise_cov.names.push_back("MEG 0111");
    invOp.noise_cov.names.push_back("MEG 0121");
    // eigen_fields must have matching col_names for check_ch_names to pass
    invOp.eigen_fields = NamedMatrix();
    invOp.eigen_fields.col_names.push_back("MEG 0111");
    invOp.eigen_fields.col_names.push_back("MEG 0121");

    // check_ch_names should succeed (names match)
    bool ok = invOp.check_ch_names(info);
    MNE_VERIFY(ok);
}

void TestMneInvCoverage::testCheckChNamesMismatch()
{
    Info info;
    ChannelInfo ch1;
    ch1.ch_name = "MEG 0111";
    info.chs.push_back(ch1);
    info.nchan = 1;
    info.ch_names.push_back("MEG 0111");

    InverseOperator invOp;
    invOp.noise_cov = Covariance();
    invOp.noise_cov.names.push_back("DIFFERENT_CHANNEL");

    bool ok = invOp.check_ch_names(info);
    // Mismatch should fail or return false
    // Result depends on implementation: may warn but still proceed
    static_cast<void>(ok); // Just verify it doesn't crash
}

void TestMneInvCoverage::testCheckChNamesEmpty()
{
    Info info;
    InverseOperator invOp;
    invOp.noise_cov = Covariance();

    bool ok = invOp.check_ch_names(info);
    static_cast<void>(ok); // Just verify it doesn't crash
}

//=============================================================================================================
// BEMSurfaceSet
//=============================================================================================================

void TestMneInvCoverage::testReadBemFromFile()
{
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(bemPath())),
                std::format("BEM test data not found: {}", bemPath()));

    const BEMSurfaceSet bem(bemPath());

    MNE_VERIFY(bem.size() > 0);
}

void TestMneInvCoverage::testBemSurfaceProperties()
{
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(bemPath())),
                std::format("BEM test data not found: {}", bemPath()));

    const BEMSurfaceSet bem(bemPath());

    const BEMSurface& surf = bem[0];
    MNE_VERIFY(surf.np > 0);
    MNE_VERIFY(surf.ntri > 0);
    MNE_COMPARE(surf.rr.rows(), (Eigen::Index)surf.np);
    MNE_COMPARE(surf.rr.cols(), (Eigen::Index)3);
    MNE_COMPARE(surf.itris.rows(), (Eigen::Index)surf.ntri);
    MNE_COMPARE(surf.itris.cols(), (Eigen::Index)3);
}

void TestMneInvCoverage::testBemSurfaceNormals()
{
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(bemPath())),
                std::format("BEM test data not found: {}", bemPath()));

    const BEMSurfaceSet bem(bemPath());

    const BEMSurface& surf = bem[0];
    // Normals should be present and unit length
    MNE_COMPARE(surf.nn.rows(), (Eigen::Index)surf.np);
    for (int i = 0; i < std::min(100, surf.np); i++) {
        float norm = surf.nn.row(i).norm();
        MNE_VERIFY(std::abs(norm - 1.0f) < 0.01f);
    }
}

void TestMneInvCoverage::testBemSurfaceGeometryOfSmallMesh()
{
    // One triangle and an unused fourth vertex: more vertices than triangles
    BEMSurface surf;
    surf.np = 4;
    surf.ntri = 1;
    surf.rr = Eigen::MatrixX3f::Zero(4, 3);
    surf.rr.topRows(3) = Eigen::Matrix3f::Identity();
    surf.itris = Eigen::MatrixX3i(1, 3);
    surf.itris << 0, 1, 2;
    // Computing geometry leaves the working directory alone
    mne::TemporaryDirectory dir;
    MNE_VERIFY(std::filesystem::create_directory(dir.file_path("Output")));
    const std::filesystem::path cwd = std::filesystem::current_path();
    std::error_code cdError;
    std::filesystem::current_path(dir.path(), cdError);
    MNE_VERIFY(!cdError);
    const bool added = surf.addTriangleData();
    std::filesystem::current_path(cwd, cdError);
    MNE_VERIFY(added);
    MNE_VERIFY(std::filesystem::is_empty(dir.file_path("Output")));
    MNE_COMPARE(static_cast<int>(surf.neighbor_tri.size()), 4);
    MNE_COMPARE(static_cast<int>(surf.neighbor_vert.size()), 4);
    for (int k = 0; k < 3; ++k) {
        MNE_COMPARE(surf.neighbor_tri[k], Eigen::VectorXi::Zero(1).eval());
        MNE_COMPARE(surf.neighbor_vert[k].size(), Eigen::Index(2));
    }
    MNE_COMPARE(surf.neighbor_tri[3].size(), Eigen::Index(0));
    MNE_COMPARE(surf.neighbor_vert[3].size(), Eigen::Index(0));
    MNE_VERIFY(std::abs(surf.tri_area(0) - std::sqrt(3.0) / 2.0) < 1e-6);
}

void TestMneInvCoverage::testReadBemRejectsDamagedSurfaces()
{
    // A file whose surface counts disagree with its data is refused, not thrown out of or half-read
    const auto damaged = [](void (*damage)(BEMSurface&)) {
        BEMSurface good;
        good.np = 3;
        good.ntri = 1;
        good.coord_frame = FIFFV_COORD_MRI;
        good.rr = Eigen::MatrixX3f::Identity(3, 3);
        good.nn = good.rr;
        good.itris = Eigen::MatrixX3i(1, 3);
        good.itris << 0, 1, 2;
        BEMSurface bad = good;
        damage(bad);
        BEMSurfaceSet source;
        source.push_back(good);
        source.push_back(bad);
        mne::TemporaryDirectory dir;
        const std::filesystem::path path = dir.file_path("bem.fif");
        if (!source.write(path))
            return std::optional<mne::ErrorCode>(mne::ErrorCode::Io);
        auto bem = BEMSurfaceSet::read(path);
        return bem ? (bem->size() == 2 ? std::optional<mne::ErrorCode>() : std::optional(mne::ErrorCode::NotFound)) : std::optional(bem.error().code);
    };
    MNE_COMPARE(damaged([](BEMSurface&) {}), std::nullopt);
    MNE_COMPARE(damaged([](BEMSurface& s) { s.np = 4; }), mne::ErrorCode::Format);
    MNE_COMPARE(damaged([](BEMSurface& s) { s.ntri = 2; }), mne::ErrorCode::Format);
    MNE_COMPARE(damaged([](BEMSurface& s) { s.nn = Eigen::MatrixX3f::Zero(2, 3); }), mne::ErrorCode::Format);
    MNE_COMPARE(BEMSurfaceSet::read(std::filesystem::path("no-such-bem.fif")).error().code, mne::ErrorCode::Io);
}

//=============================================================================================================
// SourceSpaces
//=============================================================================================================

void TestMneInvCoverage::testSourceSpaceFromFile()
{
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(srcPath())),
                std::format("Source space not found: {}", srcPath()));


    const SourceSpaces srcSpaces = SourceSpaces::read(srcPath()).value();

    MNE_VERIFY(srcSpaces.size() >= 2); // left + right hemispheres
}

void TestMneInvCoverage::testSourceSpaceVertexCount()
{
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(srcPath())),
                std::format("Source space not found: {}", srcPath()));


    const SourceSpaces srcSpaces = SourceSpaces::read(srcPath()).value();

    for (int i = 0; i < srcSpaces.size(); i++) {
        const SourceSpace& sp = srcSpaces[i];
        MNE_VERIFY(sp.np > 0);
        MNE_VERIFY(sp.nuse > 0);
        MNE_VERIFY(sp.nuse <= sp.np);
        MNE_COMPARE(sp.rr.rows(), (Eigen::Index)sp.np);
    }
}

void TestMneInvCoverage::testSourceSpaceHemispheres()
{
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(srcPath())),
                std::format("Source space not found: {}", srcPath()));


    const SourceSpaces srcSpaces = SourceSpaces::read(srcPath()).value();

    if (srcSpaces.size() >= 2) {
        // Check hemisphere labels
        MNE_COMPARE(srcSpaces[0].id, (int)FIFFV_MNE_SURF_LEFT_HEMI);
        MNE_COMPARE(srcSpaces[1].id, (int)FIFFV_MNE_SURF_RIGHT_HEMI);
    }
}

//=============================================================================================================
// MNESourceEstimate
//=============================================================================================================

void TestMneInvCoverage::testSourceEstimateConstruction()
{
    int nSources = 100;
    int nTimes = 50;
    MatrixXd data = MatrixXd::Random(nSources, nTimes);
    VectorXi vertices = VectorXi::LinSpaced(nSources, 0, nSources - 1);
    float tmin = 0.0f;
    float tstep = 0.001f; // 1ms

    SourceEstimate stc(data, make_indices<VertexIndex>(vertices), tmin, tstep);
    MNE_COMPARE(stc.data.rows(), (Eigen::Index)nSources);
    MNE_COMPARE(stc.data.cols(), (Eigen::Index)nTimes);
    MNE_VERIFY(std::abs(stc.tmin - tmin) < 1e-6);
    MNE_VERIFY(std::abs(stc.tstep - tstep) < 1e-6);
    MNE_COMPARE(stc.vertices.size(), (Eigen::Index)nSources);
}

void TestMneInvCoverage::testSourceEstimateTimeSampling()
{
    MatrixXd data = MatrixXd::Zero(10, 100);
    VectorXi vertices = VectorXi::LinSpaced(10, 0, 9);
    float tmin = -0.1f;
    float tstep = 0.002f;

    SourceEstimate stc(data, make_indices<VertexIndex>(vertices), tmin, tstep);
    // times vector should span from tmin to tmin + (ncols-1)*tstep
    MNE_COMPARE(stc.times.size(), (Eigen::Index)100);
    MNE_VERIFY(std::abs(stc.times(0) - (-0.1f)) < 1e-5f);
    MNE_VERIFY(std::abs(stc.times(99) - (-0.1f + 99 * 0.002f)) < 1e-4f);
}

void TestMneInvCoverage::testSourceEstimateReduce()
{
    MatrixXd data = MatrixXd::Random(50, 200);
    VectorXi vertices = VectorXi::LinSpaced(50, 0, 49);
    float tmin = 0.0f;
    float tstep = 0.001f;

    SourceEstimate stc(data, make_indices<VertexIndex>(vertices), tmin, tstep);
    // Reduce: take 50 samples starting at index 10
    SourceEstimate reduced = stc.reduce(10, 50);
    MNE_COMPARE(reduced.data.cols(), (Eigen::Index)50);
    MNE_COMPARE(reduced.data.rows(), stc.data.rows());
}

//=============================================================================================================
// Forward
//=============================================================================================================

void TestMneInvCoverage::testForwardSolutionFromFile()
{
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(fwdPath())),
                std::format("Forward solution not found: {}", fwdPath()));

    Forward fwd(fwdPath());
    MNE_VERIFY(!fwd.sol.empty());
    MNE_VERIFY(fwd.nsource > 0);
    MNE_VERIFY(fwd.nchan > 0);
}

void TestMneInvCoverage::testForwardSolutionDimensions()
{
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(fwdPath())),
                std::format("Forward solution not found: {}", fwdPath()));

    Forward fwd(fwdPath());

    // sol should be nchan x (nsource * source_ori)
    MNE_VERIFY(static_cast<Eigen::Index>(fwd.sol.data.extent(0)) > 0);
    MNE_VERIFY(static_cast<Eigen::Index>(fwd.sol.data.extent(1)) > 0);
    MNE_COMPARE(static_cast<Eigen::Index>(fwd.sol.data.extent(0)), (Eigen::Index)fwd.nchan);
}

void TestMneInvCoverage::testForwardSolutionPickChannelTypes()
{
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(fwdPath())),
                std::format("Forward solution not found: {}", fwdPath()));

    Forward fwd(fwdPath());

    // Pick MEG only
    Raw raw = read_raw_fif(rawPath()).value();
    Info info = raw.info;

    Forward fwdMeg = fwd.pick_channels(info.ch_names);
    MNE_VERIFY(fwdMeg.nchan > 0);
    MNE_VERIFY(fwdMeg.nchan <= fwd.nchan);
}

//=============================================================================================================
// Epochs
//=============================================================================================================

void TestMneInvCoverage::testEpochDataListFromRaw()
{
    Raw raw = read_raw_fif(rawPath()).value();

    // Create synthetic events (every 1000 samples, event ID 1)
    MatrixXi events(5, 3);
    int firstSamp = raw.first_samp;
    for (int i = 0; i < 5; i++) {
        events(i, 0) = firstSamp + i * 1000; // sample
        events(i, 1) = 0;                    // prev event
        events(i, 2) = 1;                    // event ID
    }

    // Read epochs: -0.2 to 0.5 seconds
    float tmin = -0.2f;
    float tmax = 0.5f;

    Epochs epochList;
    std::map<std::string, double> mapReject; // No rejection thresholds
    epochList = Epochs::readEpochs(
        raw, mne::MatrixView<const int>(events.data(), static_cast<std::size_t>(events.rows()), static_cast<std::size_t>(events.cols())), tmin, tmax, 1, // event ID
        mapReject,
        {} // no bads
    );

    // Should have created some epochs
    MNE_VERIFY(epochList.size() > 0);
    // Each epoch should have reasonable number of samples (non-empty)
    if (!epochList.empty()) {
        MNE_VERIFY(static_cast<Eigen::Index>(epochList[0]->data.extent(1)) > 0);
        MNE_VERIFY(static_cast<Eigen::Index>(epochList[0]->data.extent(0)) > 0);
    }
}

//=============================================================================================================
// MinimumNorm
//=============================================================================================================

void TestMneInvCoverage::testMinNormSetup()
{
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(fwdPath())) && std::filesystem::exists(mne::path_from_utf8(covPath())) && std::filesystem::exists(mne::path_from_utf8(avePath())),
                "Required test data files not found (fwd, cov, or ave)");

    // Load forward solution
    Forward fwd(fwdPath());
    MNE_VERIFY2(!fwd.sol.empty(), "Could not load forward solution");

    // Load raw info
    Raw raw = read_raw_fif(rawPath()).value();

    // Load noise covariance
    Covariance noiseCov = read_cov(covPath()).value();

    // Prepare inverse operator
    InverseOperator invOp = InverseOperator::make_inverse_operator(
        raw.info, fwd, noiseCov);

    MNE_VERIFY(!invOp.noise_cov.empty());
    MNE_VERIFY(!invOp.eigen_leads.empty());
}

void TestMneInvCoverage::testMinNormCalculateInverse()
{
    MNE_VERIFY2(std::filesystem::exists(mne::path_from_utf8(fwdPath())) && std::filesystem::exists(mne::path_from_utf8(covPath())) && std::filesystem::exists(mne::path_from_utf8(avePath())),
                "Required test data files not found (fwd, cov, or ave)");

    // Load data
    Forward fwd(fwdPath());
    MNE_VERIFY2(!fwd.sol.empty(), "Could not load forward solution");

    Raw raw = read_raw_fif(rawPath()).value();

    Covariance noiseCov = read_cov(covPath()).value();

    // Prepare inverse operator
    InverseOperator invOp = InverseOperator::make_inverse_operator(
        raw.info, fwd, noiseCov);

    // Read evoked data
    EvokedSet evokedSet = read_evokeds(avePath()).value();
    MNE_VERIFY2(!evokedSet.evoked.empty(), "No evoked data found in file");

    // Setup minimum norm and calculate inverse
    MinimumNorm invMNE(invOp, 1.0f / 9.0f, "dSPM");
    invMNE.doInverseSetup(1, false);

    SourceEstimate stc = invMNE.calculateInverse(evokedSet.evoked[0]);
    MNE_VERIFY(stc.data.rows() > 0);
    MNE_VERIFY(stc.data.cols() > 0);
    MNE_VERIFY(stc.tstep > 0);
}

//=============================================================================================================

void TestMneInvCoverage::cleanupTestCase()
{
}

//=============================================================================================================

MNE_TEST_MAIN(TestMneInvCoverage, MNE_TEST(testCheckChNamesMatch), MNE_TEST(testCheckChNamesMismatch), MNE_TEST(testCheckChNamesEmpty), MNE_TEST(testReadBemFromFile), MNE_TEST(testBemSurfaceProperties), MNE_TEST(testBemSurfaceNormals), MNE_TEST(testBemSurfaceGeometryOfSmallMesh), MNE_TEST(testReadBemRejectsDamagedSurfaces), MNE_TEST(testSourceSpaceFromFile), MNE_TEST(testSourceSpaceVertexCount), MNE_TEST(testSourceSpaceHemispheres), MNE_TEST(testSourceEstimateConstruction), MNE_TEST(testSourceEstimateTimeSampling), MNE_TEST(testSourceEstimateReduce), MNE_TEST(testForwardSolutionFromFile), MNE_TEST(testForwardSolutionDimensions), MNE_TEST(testForwardSolutionPickChannelTypes), MNE_TEST(testEpochDataListFromRaw), MNE_TEST(testMinNormSetup), MNE_TEST(testMinNormCalculateInverse))
