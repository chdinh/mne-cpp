//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_inv_loreta.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     March, 2026
 * @brief    Tests for eLORETA and sLORETA inverse methods.
 *           Covers: method switching, eLORETA options, full pipeline from evoked data,
 *           forceEqual weight convergence, cross-method comparison against dSPM and the eLORETA
 *           weights of one number of averages reused for another.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "../common/scoped_log_capture.h"
#include <mne/base/log.h>
#include <mne/base/string_utils.h>
#include <mne/io/io.h>
#include <mne/core/raw.h>
#include <mne/core/evoked.h>
#include <mne/core/evoked_set.h>
#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/core/info.h>
#include <mne/fwd/source_space/source_spaces.h>
#include <mne/inv/minimum_norm/snr_estimate.h>
#include <mne/inv/inverse_operator.h>
#include <mne/fwd/forward.h>
#include <mne/inv/minimum_norm/minimum_norm.h>
#include <mne/inv/source_estimate.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/io/fiff/fiff_raw_io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Dense>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <memory>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * DECLARE CLASS TestInvLoreta
 *
 * @brief The TestInvLoreta class provides unit tests for the eLORETA and sLORETA inverse method implementations.
 *
 */
class TestInvLoreta
{
private:
    std::filesystem::path m_dataPath; /**< Path to the test data directory. */
    Forward m_fwd;                    /**< Forward solution loaded for data-driven tests. */
    Covariance m_noiseCov;            /**< Noise covariance matrix loaded for data-driven tests. */
    Info m_info;                      /**< Measurement info loaded from the raw file. */
    InverseOperator m_invOp;          /**< Inverse operator pre-computed in initTestCase. */
    bool m_bDataLoaded;               /**< True if all required test data was successfully loaded. */

    //=========================================================================================================
    /**
     * Returns true if all required test data was loaded successfully.
     *
     * @return true if test data is available, false otherwise.
     */
    bool hasData() const
    {
        return m_bDataLoaded;
    }

public:
    //=========================================================================================================
    /**
     * Loads forward solution, noise covariance, and measurement info from the mne-cpp test data set,
     * then pre-computes the inverse operator. Sets m_bDataLoaded to true only if all are available.
     */
    void initTestCase();

    //=========================================================================================================
    /**
     * Performs cleanup after all tests have run (no-op).
     */
    void cleanupTestCase();

    //=========================================================================================================
    /**
     * Verifies that MinimumNorm accepts method switching between eLORETA and dSPM,
     * that setELoretaOptions can be called without error, and that the source space is non-empty.
     */
    void eloreta_setMethod();

    //=========================================================================================================
    /**
     * Verifies the full eLORETA inverse pipeline: reads evoked data, picks channels matching
     * the inverse operator, runs doInverseSetup and calculateInverse, and checks that the
     * resulting STC has the expected number of sources and contains only finite values.
     */
    void eloreta_fromEvoked();

    //=========================================================================================================
    /**
     * Verifies that the eLORETA forceEqual weight option produces a valid and finite STC,
     * exercising the equal-weight convergence path of the eLORETA algorithm.
     */
    void eloreta_forceEqual();

    //=========================================================================================================
    /**
     * Verifies that eLORETA and dSPM produce results with the same shape but numerically
     * different values, confirming that the two methods apply distinct spatial filters.
     */
    void eloreta_vs_dSPM();

    //=========================================================================================================
    /**
     * Verifies that the eLORETA weights of one number of averages serve another (the weight iteration is invariant
     * to the scale it gives the operator): the kernel with reused weights equals the kernel fitted anew, for free
     * orientations and for force_equal; weights of another lambda2 are not reused.
     */
    void eloreta_reusedWeights();
};

//=============================================================================================================

void TestInvLoreta::initTestCase()
{
    m_bDataLoaded = false;

    const std::filesystem::path base = executable_dir().parent_path() / "resources" / "data" / "mne-cpp-test-data";
    if (!std::filesystem::exists(base / "MEG" / "sample" / "sample_audvis_trunc_raw.fif")) {
        Log::warning("Test data not found at {}", utf8_from_path(base));
        return;
    }
    m_dataPath = base;

    const std::filesystem::path fwdPath = m_dataPath / "Result" / "ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
    if (std::filesystem::exists(fwdPath))
        m_fwd = Forward(fwdPath);

    const std::filesystem::path covPath = m_dataPath / "MEG" / "sample" / "sample_audvis-cov.fif";
    if (std::filesystem::exists(covPath))
        m_noiseCov = read_cov(covPath).value();

    const std::filesystem::path rawPath = m_dataPath / "MEG" / "sample" / "sample_audvis_trunc_raw.fif";
    if (std::filesystem::exists(rawPath)) {
        Raw raw = read_raw_fif(rawPath).value();
        m_info = raw.info;
    }

    m_bDataLoaded = !m_fwd.empty() && !m_noiseCov.empty() && m_info.nchan > 0;

    if (m_bDataLoaded) {
        m_invOp = InverseOperator::make_inverse_operator(
            m_info, m_fwd, m_noiseCov, 0.2f, 0.8f, false, true);
    }
}

//=============================================================================================================

void TestInvLoreta::cleanupTestCase()
{
}

//=============================================================================================================

void TestInvLoreta::eloreta_setMethod()
{
    if (!hasData())
        MNE_SKIP("Required data not loaded");
    if (m_invOp.nchan == 0)
        MNE_SKIP("Failed to build inverse operator");

    float lambda2 = 1.0f / 9.0f;
    MinimumNorm mn(m_invOp, lambda2, "eLORETA");

    mn.setELoretaOptions(10, 1e-4, true);

    mn.setMethod("dSPM");
    mn.setMethod("eLORETA");
    mn.setMethod(false, false, true);

    const SourceSpaces& src = mn.getSourceSpace();
    MNE_VERIFY(src.size() > 0);
}

//=============================================================================================================

void TestInvLoreta::eloreta_fromEvoked()
{
    if (!hasData())
        MNE_SKIP("Required data not loaded");
    if (m_invOp.nchan == 0)
        MNE_SKIP("Failed to build inverse operator");

    const std::filesystem::path evkPath = m_dataPath / "MEG" / "sample" / "sample_audvis-ave.fif";
    if (!std::filesystem::exists(evkPath))
        MNE_SKIP("Evoked file not found");

    Evoked evoked = read_evoked(evkPath, 0).value();
    MNE_VERIFY(static_cast<Eigen::Index>(evoked.data.extent(0)) > 0);

    Evoked pickedEvoked = evoked.pick_channels(m_invOp.noise_cov.names);
    MNE_VERIFY(static_cast<Eigen::Index>(pickedEvoked.data.extent(0)) > 0);

    float tmin = pickedEvoked.times[0];
    float tstep = 1.0f / pickedEvoked.info.sfreq;
    float lambda2 = 1.0f / 9.0f;

    MinimumNorm mn(m_invOp, lambda2, "eLORETA");
    mn.setELoretaOptions(5, 1e-3, false);

    mn.doInverseSetup(evoked.nave, false);

    SourceEstimate stc = mn.calculateInverse(
        pickedEvoked.data, tmin, tstep, false);

    MNE_VERIFY(!stc.empty());
    MNE_COMPARE((int)stc.data.rows(), m_invOp.nsource);
    MNE_VERIFY(stc.data.allFinite());

    Log::debug("eLORETA STC: sources= {} times= {} min= {} max= {}", stc.data.rows(), stc.data.cols(), stc.data.minCoeff(), stc.data.maxCoeff());
}

//=============================================================================================================

void TestInvLoreta::eloreta_forceEqual()
{
    if (!hasData())
        MNE_SKIP("Required data not loaded");
    if (m_invOp.nchan == 0)
        MNE_SKIP("Failed to build inverse operator");

    const std::filesystem::path evkPath = m_dataPath / "MEG" / "sample" / "sample_audvis-ave.fif";
    if (!std::filesystem::exists(evkPath))
        MNE_SKIP("Evoked file not found");

    Evoked evoked = read_evoked(evkPath, 0).value();
    Evoked pickedEvoked = evoked.pick_channels(m_invOp.noise_cov.names);

    float tmin = pickedEvoked.times[0];
    float tstep = 1.0f / pickedEvoked.info.sfreq;
    float lambda2 = 1.0f / 9.0f;

    MinimumNorm mn(m_invOp, lambda2, "eLORETA");
    mn.setELoretaOptions(3, 1e-2, true);

    mn.doInverseSetup(evoked.nave, false);

    SourceEstimate stc = mn.calculateInverse(
        pickedEvoked.data, tmin, tstep, false);

    MNE_VERIFY(!stc.empty());
    MNE_VERIFY(stc.data.allFinite());
}

//=============================================================================================================

void TestInvLoreta::eloreta_vs_dSPM()
{
    if (!hasData())
        MNE_SKIP("Required data not loaded");
    if (m_invOp.nchan == 0)
        MNE_SKIP("Failed to build inverse operator");

    const std::filesystem::path evkPath = m_dataPath / "MEG" / "sample" / "sample_audvis-ave.fif";
    if (!std::filesystem::exists(evkPath))
        MNE_SKIP("Evoked file not found");

    Evoked evoked = read_evoked(evkPath, 0).value();
    Evoked pickedEvoked = evoked.pick_channels(m_invOp.noise_cov.names);

    float tmin = pickedEvoked.times[0];
    float tstep = 1.0f / pickedEvoked.info.sfreq;
    float lambda2 = 1.0f / 9.0f;

    MinimumNorm mnDspm(m_invOp, lambda2, "dSPM");
    mnDspm.doInverseSetup(evoked.nave, false);
    SourceEstimate stcDspm = mnDspm.calculateInverse(
        pickedEvoked.data, tmin, tstep, false);

    MinimumNorm mnEloreta(m_invOp, lambda2, "eLORETA");
    mnEloreta.setELoretaOptions(5, 1e-3, false);
    mnEloreta.doInverseSetup(evoked.nave, false);
    SourceEstimate stcEloreta = mnEloreta.calculateInverse(
        pickedEvoked.data, tmin, tstep, false);

    if (stcDspm.empty() || stcEloreta.empty())
        MNE_SKIP("Could not compute both STCs");

    MNE_COMPARE(stcDspm.data.rows(), stcEloreta.data.rows());
    MNE_COMPARE(stcDspm.data.cols(), stcEloreta.data.cols());

    double diff = (stcDspm.data - stcEloreta.data).norm();
    MNE_VERIFY2(diff > 1e-10, "eLORETA and dSPM should produce different results");

    Log::debug("dSPM vs eLORETA norm difference: {}", diff);
}

//=============================================================================================================

void TestInvLoreta::eloreta_reusedWeights()
{
    if (!hasData())
        MNE_SKIP("Required data not loaded");
    if (m_invOp.nchan == 0)
        MNE_SKIP("Failed to build inverse operator");

    const float lambda2 = 1.0f / 9.0f;
    MinimumNorm dspm(m_invOp, lambda2, "dSPM");
    dspm.doInverseSetup(55, false);
    MNE_VERIFY(dspm.eLoretaWeights() == nullptr);

    for (const bool forceEqual : {false, true}) {
        MinimumNorm first(m_invOp, lambda2, "eLORETA");
        first.setELoretaOptions(5, 1e-3, forceEqual);
        first.doInverseSetup(55, false);
        const std::shared_ptr<const ELoretaWeights> weights = first.eLoretaWeights();
        MNE_VERIFY(weights != nullptr && weights->force_equal == forceEqual && weights->lambda2 == lambda2);
        MNE_VERIFY(forceEqual ? weights->diagonal.size() == m_invOp.nsource * 3 : std::ssize(weights->blocks) == m_invOp.nsource);

        MinimumNorm fitted(m_invOp, lambda2, "eLORETA");
        fitted.setELoretaOptions(5, 1e-3, forceEqual);
        fitted.doInverseSetup(61, false);
        MinimumNorm reused(m_invOp, lambda2, "eLORETA");
        reused.setELoretaOptions(5, 1e-3, forceEqual);
        reused.setELoretaWeights(weights);
        ScopedLogCapture capture;
        reused.doInverseSetup(61, false);
        MNE_VERIFY(capture.contains(mne::Log::Level::Info, "Reusing the eLORETA weights"));
        MNE_VERIFY(reused.eLoretaWeights() == weights);
        const double scale = fitted.getKernel().cwiseAbs().maxCoeff();
        const double worst = (reused.getKernel() - fitted.getKernel()).cwiseAbs().maxCoeff();
        Log::info("eLORETA (force_equal {}) kernel for nave 61 with the weights of nave 55: largest difference {:.1e} of {:.3e}", forceEqual, worst, scale);
        MNE_VERIFY(worst < 1e-8 * scale);

        // Weights of another lambda2 are fitted anew
        MinimumNorm other(m_invOp, 1.0f / 4.0f, "eLORETA");
        other.setELoretaOptions(5, 1e-3, forceEqual);
        other.setELoretaWeights(weights);
        other.doInverseSetup(61, false);
        MNE_VERIFY(other.eLoretaWeights() != weights && other.eLoretaWeights()->lambda2 == 1.0f / 4.0f);
    }
}

MNE_TEST_MAIN(TestInvLoreta, MNE_TEST(eloreta_setMethod), MNE_TEST(eloreta_fromEvoked), MNE_TEST(eloreta_forceEqual), MNE_TEST(eloreta_vs_dSPM), MNE_TEST(eloreta_reusedWeights))
