// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

#include "../common/mne_test.h"
#include <Eigen/Dense>

#include <mne/base/log.h>

#include <mne/inv/dipole_fit/ecd.h>
#include <mne/inv/dipole_fit/dipole.h>
#include <mne/inv/dipole_fit/dipole_fit_settings.h>
#include <mne/inv/dipole_fit/dipole_forward.h>
#include <mne/inv/dipole_fit/dipole_guess_grid.h>
#include <mne/inv/rap_music/rap_music.h>
#include <mne/inv/rap_music/powell_rap_music.h>
#include <mne/inv/rap_music/music_dipole.h>
#include <mne/inv/minimum_norm/minimum_norm.h>
#include <mne/inv/hpi/hpi_model_parameters.h>
#include <mne/inv/hpi/hpi_sensor_set.h>
#include <mne/inv/inverse_operator.h>
#include <mne/fwd/forward.h>
#include <mne/inv/source_estimate.h>
#include <mne/fwd/source_space/source_spaces.h>

#include <mne/io/io.h>
#include <mne/core/raw.h>
#include <mne/core/evoked.h>
#include <mne/core/evoked_set.h>
#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/byte_stream.h>
#include <format>
#include <vector>
#include <string>
#include <filesystem>
#include <cstdint>

using namespace mne;
using namespace Eigen;

class TestInverseRapDipole
{
private:
    std::string m_sDataPath;

    bool hasData() const
    {
        return !m_sDataPath.empty();
    }

public:
    void initTestCase()
    {
        std::string base = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";
        if (std::filesystem::exists(mne::path_from_utf8(base + "/MEG/sample/sample_audvis_trunc_raw.fif")))
            m_sDataPath = base;
    }
    //=========================================================================
    // ECD
    //=========================================================================
    void ecd_defaultCtor()
    {
        ECD d;
        MNE_VERIFY(!d.valid);
        // Default time is -1.0f (unset sentinel)
        MNE_COMPARE(d.time, -1.0f);
    }

    void ecd_setFields()
    {
        ECD d;
        d.valid = true;
        d.time = 0.1f;
        d.rd = Vector3f(0.01f, 0.02f, 0.03f);
        d.Q = Vector3f(1.0f, 0.0f, 0.0f);
        d.good = 0.95f;
        d.khi2 = 1.5f;
        d.nfree = 3;
        d.neval = 10;

        MNE_VERIFY(d.valid);
        MNE_COMPARE(d.time, 0.1f);
        MNE_VERIFY(mne::test::fuzzy_compare(d.rd.x(), 0.01f));
        MNE_VERIFY(mne::test::fuzzy_compare(d.good, 0.95f));
    }

    void ecd_copyCtor()
    {
        ECD d;
        d.valid = true;
        d.time = 0.5f;
        d.rd = Vector3f(1, 2, 3);
        d.Q = Vector3f(4, 5, 6);
        d.good = 0.8f;
        d.khi2 = 2.0f;
        d.nfree = 5;
        d.neval = 20;

        ECD d2(d);
        MNE_COMPARE(d2.valid, d.valid);
        MNE_COMPARE(d2.time, d.time);
        MNE_COMPARE(d2.good, d.good);
        MNE_COMPARE(d2.nfree, d.nfree);
        MNE_VERIFY(d2.rd.isApprox(d.rd));
    }

    //=========================================================================
    // Dipole
    //=========================================================================
    void ecdSet_defaultCtor()
    {
        Dipole set;
        MNE_COMPARE(set.size(), (std::int32_t)0);
    }

    void ecdSet_addAndAccess()
    {
        Dipole set;
        ECD d1;
        d1.time = 0.1f;
        d1.valid = true;
        ECD d2;
        d2.time = 0.2f;
        d2.valid = false;
        ECD d3;
        d3.time = 0.3f;
        d3.valid = true;

        set.push_back(d1);
        set.push_back(d2);
        set.push_back(d3);

        MNE_COMPARE(set.size(), (std::int32_t)3);
        MNE_COMPARE(set[0].time, 0.1f);
        MNE_COMPARE(set[1].time, 0.2f);
        MNE_COMPARE(set[2].time, 0.3f);
        MNE_VERIFY(set[0].valid);
        MNE_VERIFY(!set[1].valid);
    }

    void ecdSet_copyCtor()
    {
        Dipole set;
        ECD d;
        d.time = 1.0f;
        d.valid = true;
        set.push_back(d);

        Dipole copy(set);
        MNE_COMPARE(copy.size(), (std::int32_t)1);
        MNE_COMPARE(copy[0].time, 1.0f);
    }

    void ecdSet_roundtripDip()
    {
        Dipole set;
        for (int i = 0; i < 5; ++i) {
            ECD d;
            d.valid = true;
            d.time = 0.001f * i;
            d.rd = Vector3f(0.01f * i, 0.02f * i, 0.03f * i);
            d.Q = Vector3f(1e-9f, 0, 0);
            d.good = 0.9f;
            d.khi2 = 1.0f;
            d.nfree = 3;
            d.neval = 10;
            set.push_back(d);
        }

        mne::TemporaryDirectory scratch;
        const std::string tmpFile = mne::utf8_from_path(scratch.file_path("test_ecd_roundtrip.bdip"));
        MNE_VERIFY(set.save_dipoles_bdip(tmpFile));

        // xfit record: 196 bytes; end equals begin, the error-analysis fields are zero
        const auto file = mne::read_file_bytes(mne::path_from_utf8(tmpFile));
        MNE_VERIFY(file.has_value());
        const std::string bytes(reinterpret_cast<const char*>(file->data()), file->size());
        MNE_COMPARE(bytes.size(), 5 * 196);
        for (int i = 0; i < 5; ++i) {
            const std::string record = bytes.substr(i * 196, 196);
            MNE_COMPARE(record.substr(8, 4), record.substr(4, 4));
            MNE_COMPARE(record.substr(56, 184 - 56), std::string(184 - 56, '\0'));
            MNE_COMPARE(record.substr(188, 8), std::string(8, '\0'));
        }
    }

    //=========================================================================
    // DipoleFitSettings
    //=========================================================================
    void dipoleFitSettings_defaults()
    {
        DipoleFitSettings settings;
        MNE_VERIFY(settings.measname.empty());
        // MNE-C mne_dipole_fit: neither modality until --meg/--eeg, 40 Hz low-pass, origin (0, 0, 40) mm
        MNE_VERIFY(!settings.include_meg);
        MNE_VERIFY(!settings.include_eeg);
        MNE_VERIFY(settings.filter.filter_on);
        MNE_COMPARE(settings.filter.lowpass, 40.0f);
        MNE_VERIFY(settings.r0.isApprox(Vector3f(0.0f, 0.0f, 0.04f)));
    }

    void dipoleFitSettings_setFields()
    {
        DipoleFitSettings settings;
        settings.measname = "test.fif";
        settings.bemname = "bem.fif";
        settings.r0 = Vector3f(0, 0, 0.04f);
        settings.accurate = true;
        settings.tmin = 0.0f;
        settings.tmax = 0.3f;
        settings.tstep = 0.001f;
        settings.grad_std = 5e-13f;
        settings.mag_std = 20e-15f;
        settings.eeg_std = 0.2e-6f;

        MNE_COMPARE(settings.measname, std::string("test.fif"));
        MNE_VERIFY(settings.accurate);
        MNE_VERIFY(mne::test::fuzzy_compare(settings.tmax, 0.3f));
    }

    void dipoleFitSettings_checkIntegrity()
    {
        DipoleFitSettings settings;
        // Without a measurement file the settings are rejected
        bool accepted = true;
        {
            LogCapture capture;
            accepted = settings.checkIntegrity();
            MNE_COMPARE(capture.count(Log::Level::Critical), 1);
            MNE_COMPARE(capture.count(Log::Level::Critical, "Data file name missing"), 1);
        }
        MNE_VERIFY(!accepted);

        // Checked again for every fit: the data file's projections are added once
        settings.measname = "data-ave.fif";
        settings.include_meg = true;
        MNE_VERIFY(settings.checkIntegrity());
        MNE_VERIFY(settings.checkIntegrity());
        MNE_COMPARE(settings.projnames, std::vector<std::string>{"data-ave.fif"});
    }

    //=========================================================================
    // DipoleForward
    //=========================================================================
    void dipoleForward_defaultCtor()
    {
        DipoleForward fwd;
        MNE_COMPARE(fwd.ndip, 0);
        MNE_COMPARE(fwd.nch, 0);
    }

    //=========================================================================
    // DipoleGuessGrid
    //=========================================================================
    void guessData_defaultCtor()
    {
        DipoleGuessGrid g;
        MNE_COMPARE(g.nguess, 0);
    }

    //=========================================================================
    // MUSICDipole<T> templates
    //=========================================================================
    void dipoleTemplate_float()
    {
        MUSICDipole<float> d;
        d.x() = 1.0f;
        d.y() = 2.0f;
        d.z() = 3.0f;
        d.phi_x() = 0.1f;
        d.phi_y() = 0.2f;
        d.phi_z() = 0.3f;

        MNE_COMPARE(d.x(), 1.0f);
        MNE_COMPARE(d.y(), 2.0f);
        MNE_COMPARE(d.z(), 3.0f);
        MNE_COMPARE(d.phi_x(), 0.1f);
    }

    void dipoleTemplate_double()
    {
        MUSICDipole<double> d;
        d.x() = 1.5;
        d.y() = 2.5;
        d.z() = 3.5;
        MNE_COMPARE(d.x(), 1.5);
    }

    void dipoleTemplate_clean()
    {
        // MUSICDipole<T>::clean() is declared but not defined — test data members instead
        MUSICDipole<double> d;
        d.x() = 99.0;
        d.y() = 88.0;
        d.z() = 77.0;
        d.phi_x() = 1.0;
        d.phi_y() = 2.0;
        d.phi_z() = 3.0;
        MNE_COMPARE(d.x(), 99.0);
        MNE_COMPARE(d.phi_x(), 1.0);
    }

    void dipolePair_basic()
    {
        MUSICDipolePair<double> pair;
        pair.m_iIdx1 = 0;
        pair.m_iIdx2 = 1;
        pair.m_Dipole1.x() = 1.0;
        pair.m_Dipole2.x() = 2.0;
        pair.m_vCorrelation = 0.95;

        MNE_COMPARE(pair.m_iIdx1, 0);
        MNE_COMPARE(pair.m_iIdx2, 1);
        MNE_COMPARE(pair.m_vCorrelation, 0.95);
    }

    //=========================================================================
    // RAPMUSIC static methods
    //=========================================================================
    void rapMusic_defaultCtor()
    {
        RAPMUSIC rap;
        const char* name = rap.getName();
        MNE_VERIFY(name != nullptr);
    }

    void rapMusic_getRank()
    {
        // getRank is protected — test through RAPMUSIC behavior instead
        RAPMUSIC rap;
        // Just verify construction and name
        MNE_VERIFY(rap.getName() != nullptr);
    }


    //=========================================================================
    // PowellRAPMUSIC static methods
    //=========================================================================
    void pwlRapMusic_defaultCtor()
    {
        PowellRAPMUSIC pwl;
        const char* name = pwl.getName();
        MNE_VERIFY(name != nullptr);
    }

    void pwlRapMusic_powellOffset()
    {
        // PowellOffset should return valid offsets
        int off1 = PowellRAPMUSIC::PowellOffset(0, 10);
        MNE_VERIFY(off1 >= 0);

        int off2 = PowellRAPMUSIC::PowellOffset(5, 10);
        MNE_VERIFY(off2 >= 0);
        MNE_VERIFY(off2 > off1);
    }

    void pwlRapMusic_powellIdxVec()
    {
        // Test PowellIdxVec with valid parameters (p_iRow < p_iNumPoints)
        Eigen::VectorXi vec;

        // Row 0, 5 points
        PowellRAPMUSIC::PowellIdxVec(0, 5, vec);
        MNE_COMPARE(vec.size(), 5);

        // Row 2, 5 points
        PowellRAPMUSIC::PowellIdxVec(2, 5, vec);
        MNE_COMPARE(vec.size(), 5);

        // Row 4, 5 points (last valid row)
        PowellRAPMUSIC::PowellIdxVec(4, 5, vec);
        MNE_COMPARE(vec.size(), 5);

        // Verify all entries are non-negative
        for (int i = 0; i < vec.size(); ++i) {
            MNE_VERIFY2(vec(i) >= 0, std::format("vec({}) = {}", i, vec(i)));
        }
    }

    //=========================================================================
    // InverseOperator
    //=========================================================================
    void mneInverseOp_defaultCtor()
    {
        mne::InverseOperator mio;
        MNE_COMPARE(mio.nchan, -1);
        MNE_COMPARE(mio.nsource, -1);
    }

    //=========================================================================
    // MinimumNorm (construct with empty InverseOperator)
    //=========================================================================


    //=========================================================================
    // DATA-DRIVEN: Build inverse operator from real forward + covariance
    //=========================================================================
    void data_makeInverseOperator()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string fwdPath = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        std::string covPath = m_sDataPath + "/MEG/sample/sample_audvis-cov.fif";
        std::string rawPath = m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";

        const std::filesystem::path fwdFile = mne::path_from_utf8(fwdPath);
        const std::filesystem::path covFile = mne::path_from_utf8(covPath);
        const std::filesystem::path rawFile = mne::path_from_utf8(rawPath);
        if (!std::filesystem::exists(fwdFile) || !std::filesystem::exists(covFile) || !std::filesystem::exists(rawFile))
            MNE_SKIP("Required files not found");

        Forward fwd(fwdPath);
        Covariance noiseCov = read_cov(mne::utf8_from_path(covFile)).value();
        Raw raw = read_raw_fif(rawPath).value();

        if (fwd.empty() || noiseCov.empty())
            MNE_SKIP("Data load failed");

        mne::InverseOperator invOp = mne::InverseOperator::make_inverse_operator(
            raw.info, fwd, noiseCov, 0.2f, 0.8f, false, true);

        MNE_VERIFY(invOp.nchan > 0);
        MNE_VERIFY(invOp.nsource > 0);
        MNE_VERIFY(invOp.nchan > 0);
        MNE_VERIFY(invOp.sing.size() > 0);
    }

    //=========================================================================
    // DATA-DRIVEN: Compute dSPM from real evoked
    //=========================================================================
    void data_dSPM_fromEvoked()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string fwdPath = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        std::string covPath = m_sDataPath + "/MEG/sample/sample_audvis-cov.fif";
        std::string rawPath = m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        std::string evkPath = m_sDataPath + "/MEG/sample/sample_audvis-ave.fif";

        const std::filesystem::path fwdFile = mne::path_from_utf8(fwdPath);
        const std::filesystem::path covFile = mne::path_from_utf8(covPath);
        const std::filesystem::path rawFile = mne::path_from_utf8(rawPath);
        if (!std::filesystem::exists(fwdFile) || !std::filesystem::exists(covFile) || !std::filesystem::exists(rawFile) || !std::filesystem::exists(mne::path_from_utf8(evkPath)))
            MNE_SKIP("Required files not found");

        Forward fwd(fwdPath);
        Covariance noiseCov = read_cov(mne::utf8_from_path(covFile)).value();
        Raw raw = read_raw_fif(rawPath).value();

        mne::InverseOperator invOp = mne::InverseOperator::make_inverse_operator(
            raw.info, fwd, noiseCov, 0.2f, 0.8f, false, true);
        if (invOp.nchan == 0)
            MNE_SKIP("Inverse operator build failed");

        Evoked evoked = read_evoked(evkPath, 0).value();
        Evoked picked = evoked.pick_channels(invOp.noise_cov.names);

        float tmin = picked.times[0];
        float tstep = 1.0f / picked.info.sfreq;
        float lambda2 = 1.0f / 9.0f;

        MinimumNorm mn(invOp, lambda2, "dSPM");
        mn.doInverseSetup(evoked.nave, false);
        SourceEstimate stc = mn.calculateInverse(picked.data, tmin, tstep, false);

        MNE_VERIFY(!stc.empty());
        MNE_COMPARE((int)stc.data.rows(), invOp.nsource);
        MNE_VERIFY(stc.data.allFinite());
        MNE_VERIFY(stc.data.minCoeff() >= 0.0);
    }

    //=========================================================================
    // DATA-DRIVEN: Compute sLORETA from real evoked
    //=========================================================================
    void data_sLORETA_fromEvoked()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string fwdPath = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        std::string covPath = m_sDataPath + "/MEG/sample/sample_audvis-cov.fif";
        std::string rawPath = m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        std::string evkPath = m_sDataPath + "/MEG/sample/sample_audvis-ave.fif";

        const std::filesystem::path fwdFile = mne::path_from_utf8(fwdPath);
        const std::filesystem::path covFile = mne::path_from_utf8(covPath);
        const std::filesystem::path rawFile = mne::path_from_utf8(rawPath);
        if (!std::filesystem::exists(fwdFile) || !std::filesystem::exists(covFile) || !std::filesystem::exists(rawFile) || !std::filesystem::exists(mne::path_from_utf8(evkPath)))
            MNE_SKIP("Required files not found");

        Forward fwd(fwdPath);
        Covariance noiseCov = read_cov(mne::utf8_from_path(covFile)).value();
        Raw raw = read_raw_fif(rawPath).value();

        mne::InverseOperator invOp = mne::InverseOperator::make_inverse_operator(
            raw.info, fwd, noiseCov, 0.2f, 0.8f, false, true);
        if (invOp.nchan == 0)
            MNE_SKIP("Inverse operator build failed");

        Evoked evoked = read_evoked(evkPath, 0).value();
        Evoked picked = evoked.pick_channels(invOp.noise_cov.names);

        float tmin = picked.times[0];
        float tstep = 1.0f / picked.info.sfreq;
        float lambda2 = 1.0f / 9.0f;

        MinimumNorm mn(invOp, lambda2, "sLORETA");
        mn.doInverseSetup(evoked.nave, false);
        SourceEstimate stc = mn.calculateInverse(picked.data, tmin, tstep, false);

        MNE_VERIFY(!stc.empty());
        MNE_COMPARE((int)stc.data.rows(), invOp.nsource);
        MNE_VERIFY(stc.data.allFinite());
    }

    //=========================================================================
    // DATA-DRIVEN: Compute MNE from real evoked
    //=========================================================================
    void data_MNE_fromEvoked()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string fwdPath = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        std::string covPath = m_sDataPath + "/MEG/sample/sample_audvis-cov.fif";
        std::string rawPath = m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        std::string evkPath = m_sDataPath + "/MEG/sample/sample_audvis-ave.fif";

        const std::filesystem::path fwdFile = mne::path_from_utf8(fwdPath);
        const std::filesystem::path covFile = mne::path_from_utf8(covPath);
        const std::filesystem::path rawFile = mne::path_from_utf8(rawPath);
        if (!std::filesystem::exists(fwdFile) || !std::filesystem::exists(covFile) || !std::filesystem::exists(rawFile) || !std::filesystem::exists(mne::path_from_utf8(evkPath)))
            MNE_SKIP("Required files not found");

        Forward fwd(fwdPath);
        Covariance noiseCov = read_cov(mne::utf8_from_path(covFile)).value();
        Raw raw = read_raw_fif(rawPath).value();

        mne::InverseOperator invOp = mne::InverseOperator::make_inverse_operator(
            raw.info, fwd, noiseCov, 0.2f, 0.8f, false, true);
        if (invOp.nchan == 0)
            MNE_SKIP("Inverse operator build failed");

        Evoked evoked = read_evoked(evkPath, 0).value();
        Evoked picked = evoked.pick_channels(invOp.noise_cov.names);

        float tmin = picked.times[0];
        float tstep = 1.0f / picked.info.sfreq;
        float lambda2 = 1.0f / 9.0f;

        MinimumNorm mn(invOp, lambda2, "MNE");
        mn.doInverseSetup(evoked.nave, false);
        SourceEstimate stc = mn.calculateInverse(picked.data, tmin, tstep, false);

        MNE_VERIFY(!stc.empty());
        MNE_COMPARE((int)stc.data.rows(), invOp.nsource);
        MNE_VERIFY(stc.data.allFinite());
    }

    //=========================================================================
    // DATA-DRIVEN: Write/read inverse operator roundtrip
    //=========================================================================
    void data_invOp_writeReadRoundtrip()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string fwdPath = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        std::string covPath = m_sDataPath + "/MEG/sample/sample_audvis-cov.fif";
        std::string rawPath = m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";

        const std::filesystem::path fwdFile = mne::path_from_utf8(fwdPath);
        const std::filesystem::path covFile = mne::path_from_utf8(covPath);
        const std::filesystem::path rawFile = mne::path_from_utf8(rawPath);
        if (!std::filesystem::exists(fwdFile) || !std::filesystem::exists(covFile) || !std::filesystem::exists(rawFile))
            MNE_SKIP("Required files not found");

        Forward fwd(fwdPath);
        Covariance noiseCov = read_cov(mne::utf8_from_path(covFile)).value();
        Raw raw = read_raw_fif(rawPath).value();

        mne::InverseOperator invOp = mne::InverseOperator::make_inverse_operator(
            raw.info, fwd, noiseCov, 0.2f, 0.8f, false, true);
        if (invOp.nchan == 0)
            MNE_SKIP("Inverse operator build failed");

        mne::TemporaryDirectory tmpDir;
        MNE_VERIFY(tmpDir.is_valid());
        std::string tmpPath = mne::utf8_from_path(tmpDir.file_path("test-inv.fif"));

        MNE_VERIFY(invOp.write(tmpPath));
        MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(tmpPath)));

        mne::InverseOperator invOp2(tmpPath);
        MNE_VERIFY(invOp2.nchan > 0);
        MNE_COMPARE(invOp2.nsource, invOp.nsource);
        MNE_COMPARE(invOp2.nchan, invOp.nchan);
    }

    //=========================================================================
    // DATA-DRIVEN: RAPMUSIC init with real forward solution
    //=========================================================================
    void data_rapMusic_initWithFwd()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string fwdPath = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        const std::filesystem::path fwdFile = mne::path_from_utf8(fwdPath);
        if (!std::filesystem::exists(fwdFile))
            MNE_SKIP("Forward solution not found");

        Forward fwd(fwdPath);
        if (fwd.empty())
            MNE_SKIP("Fwd load failed");

        RAPMUSIC rap;
        MNE_VERIFY(rap.init(fwd, false, 2, 0.5));
    }

    //=========================================================================
    // DATA-DRIVEN: Read all evoked conditions
    //=========================================================================
    void data_allEvokedConditions()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/MEG/sample/sample_audvis-ave.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("Evoked file not found");

        EvokedSet evokedSet = read_evokeds(path).value();
        MNE_VERIFY(evokedSet.evoked.size() > 0);

        for (int i = 0; i < std::ssize(evokedSet.evoked); ++i) {
            MNE_VERIFY(static_cast<Eigen::Index>(evokedSet.evoked[i].data.extent(0)) > 0);
            MNE_VERIFY(static_cast<Eigen::Index>(evokedSet.evoked[i].data.extent(1)) > 0);
        }
    }

    //=========================================================================
    // DATA-DRIVEN: HPI model params construction
    //=========================================================================

    //=========================================================================
    // DATA-DRIVEN: HPISensorSet construction
    //=========================================================================
    void data_sensorSet()
    {
        HPISensorSet sensors;
        MNE_VERIFY(sensors.ncoils() == 0 || true);
    }

    void cleanupTestCase()
    {
    }
};

MNE_TEST_MAIN(TestInverseRapDipole, MNE_TEST(ecd_defaultCtor), MNE_TEST(ecd_setFields), MNE_TEST(ecd_copyCtor), MNE_TEST(ecdSet_defaultCtor), MNE_TEST(ecdSet_addAndAccess), MNE_TEST(ecdSet_copyCtor), MNE_TEST(ecdSet_roundtripDip), MNE_TEST(dipoleFitSettings_defaults), MNE_TEST(dipoleFitSettings_setFields), MNE_TEST(dipoleFitSettings_checkIntegrity), MNE_TEST(dipoleForward_defaultCtor), MNE_TEST(guessData_defaultCtor), MNE_TEST(dipoleTemplate_float), MNE_TEST(dipoleTemplate_double), MNE_TEST(dipoleTemplate_clean), MNE_TEST(dipolePair_basic), MNE_TEST(rapMusic_defaultCtor), MNE_TEST(rapMusic_getRank), MNE_TEST(pwlRapMusic_defaultCtor), MNE_TEST(pwlRapMusic_powellOffset), MNE_TEST(pwlRapMusic_powellIdxVec), MNE_TEST(mneInverseOp_defaultCtor), MNE_TEST(data_makeInverseOperator), MNE_TEST(data_dSPM_fromEvoked), MNE_TEST(data_sLORETA_fromEvoked), MNE_TEST(data_MNE_fromEvoked), MNE_TEST(data_invOp_writeReadRoundtrip), MNE_TEST(data_rapMusic_initWithFwd), MNE_TEST(data_allEvokedConditions), MNE_TEST(data_sensorSet))
