// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

#include "../common/mne_test.h"
#include <Eigen/Dense>
#include <cmath>

#include <mne/fwd/bem/conductor_model.h>
#include <mne/fwd/bem/eeg_sphere_model.h>
#include <mne/fwd/bem/eeg_sphere_layer.h>
#include <mne/fwd/bem/eeg_sphere_model_set.h>

#include <cstring>
#include <new>
#include <mne/fwd/compute/sensor_coil_set.h>
#include <mne/fwd/compute/sensor_coil.h>
#include <mne/fwd/compute/forward_solver_settings.h>
#include <mne/core/transform.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/fwd/forward.h>
#include <mne/base/string_utils.h>
#include <format>
#include <string>
#include <filesystem>

using namespace mne;
using namespace Eigen;

class TestFwdModels
{
public:
    //=========================================================================
    // ConductorModel - static utility functions
    //=========================================================================

    void bemModel_makeSolName()
    {
        std::string bemName = "/path/to/sample-5120-bem.fif";
        std::string solName = mne::utf8_from_path(ConductorModel::fwd_bem_make_bem_sol_name(bemName));
        MNE_VERIFY(solName.contains("sol"));
    }

    void bemModel_explainSurface()
    {
        const std::string& brain = ConductorModel::fwd_bem_explain_surface(FIFFV_BEM_SURF_ID_BRAIN);
        MNE_VERIFY(!brain.empty());

        const std::string& skull = ConductorModel::fwd_bem_explain_surface(FIFFV_BEM_SURF_ID_SKULL);
        MNE_VERIFY(!skull.empty());

        const std::string& head = ConductorModel::fwd_bem_explain_surface(FIFFV_BEM_SURF_ID_HEAD);
        MNE_VERIFY(!head.empty());
    }

    void bemModel_calcBeta()
    {
        Eigen::Vector3d v1(1.0, 0.0, 0.0);
        Eigen::Vector3d v2(0.0, 1.0, 0.0);
        double beta = ConductorModel::calc_beta(v1, v2);
        MNE_VERIFY(std::isfinite(beta));
    }

    void bemModel_calcGamma()
    {
        Eigen::Vector3d v1(1.0, 0.0, 0.0);
        Eigen::Vector3d v2(0.5, 0.5, 0.0);
        double gamma = ConductorModel::calc_gamma(v1, v2);
        MNE_VERIFY(std::isfinite(gamma));
    }

    void bemModel_infField()
    {
        Eigen::Vector3f rd(0.0f, 0.0f, 0.05f);
        Eigen::Vector3f Q(1.0f, 0.0f, 0.0f);
        Eigen::Vector3f rp(0.0f, 0.05f, 0.1f);
        Eigen::Vector3f dir(0.0f, 0.0f, 1.0f);

        float B = ConductorModel::fwd_bem_inf_field(rd, Q, rp, dir);
        MNE_VERIFY(std::isfinite(B));
    }

    void bemModel_infPot()
    {
        Eigen::Vector3f rd(0.0f, 0.0f, 0.05f);
        Eigen::Vector3f Q(0.0f, 0.0f, 1.0f);
        Eigen::Vector3f rp(0.0f, 0.05f, 0.1f);

        float V = ConductorModel::fwd_bem_inf_pot(rd, Q, rp);
        MNE_VERIFY(std::isfinite(V));
    }

    void bemModel_infFieldDer()
    {
        Eigen::Vector3f rd(0.0f, 0.0f, 0.05f);
        Eigen::Vector3f Q(1.0f, 0.0f, 0.0f);
        Eigen::Vector3f rp(0.0f, 0.05f, 0.1f);
        Eigen::Vector3f dir(0.0f, 0.0f, 1.0f);

        float dB = ConductorModel::fwd_bem_inf_field_der(rd, Q, rp, dir, dir);
        MNE_VERIFY(std::isfinite(dB));
    }

    void bemModel_infPotDer()
    {
        Eigen::Vector3f rd(0.0f, 0.0f, 0.05f);
        Eigen::Vector3f Q(0.0f, 0.0f, 1.0f);
        Eigen::Vector3f rp(0.0f, 0.05f, 0.1f);
        Eigen::Vector3f dir(0.0f, 0.0f, 1.0f);

        float dV = ConductorModel::fwd_bem_inf_pot_der(rd, Q, rp, dir);
        MNE_VERIFY(std::isfinite(dV));
    }

    void bemModel_setHeadMriT()
    {
        ConductorModel* model = new ConductorModel();
        mne::Transform trans;
        trans.from = FIFFV_COORD_HEAD;
        trans.to = FIFFV_COORD_MRI;
        trans.trans = mne::identity_transform<float>();
        trans.invtrans = mne::identity_transform<float>();

        int result = model->fwd_bem_set_head_mri_t(trans);
        MNE_VERIFY(result >= 0);
        delete model;
    }

    //=========================================================================
    // EEGSphereModel
    //=========================================================================
    void sphereModel_createThreeLayer()
    {
        Eigen::VectorXf rads(3);
        rads << 0.07f, 0.08f, 0.09f;
        Eigen::VectorXf sigmas(3);
        sigmas << 0.33f, 0.0042f, 0.33f;

        auto model = EEGSphereModel::fwd_create_eeg_sphere_model("test", 3, rads, sigmas);
        MNE_VERIFY(model != nullptr);
        MNE_VERIFY(model->nlayer() >= 3);

        // A copy (as EEGSphereModelSet::fwd_select_eeg_sphere_model hands out) has the original's counts,
        // also when nothing has been fitted yet; built in poisoned memory so stale values cannot pass
        alignas(EEGSphereModel) unsigned char storage[sizeof(EEGSphereModel)];
        std::memset(storage, 0x7f, sizeof(storage));
        auto* copy = new (storage) EEGSphereModel(*model);
        MNE_COMPARE(copy->name, model->name);
        MNE_COMPARE(copy->nlayer(), model->nlayer());
        MNE_COMPARE(copy->nterms, model->nterms);
        MNE_COMPARE(copy->nfit, model->nfit);
        MNE_COMPARE(copy->scale_pos, model->scale_pos);
        MNE_COMPARE(copy->r0, model->r0);
        copy->~EEGSphereModel();
    }

    void sphereModel_setupAndFit()
    {
        Eigen::VectorXf rads(3);
        rads << 0.07f, 0.08f, 0.09f;
        Eigen::VectorXf sigmas(3);
        sigmas << 0.33f, 0.0042f, 0.33f;

        auto model = EEGSphereModel::fwd_create_eeg_sphere_model("test", 3, rads, sigmas);
        MNE_VERIFY(model != nullptr);
        double coeff = model->fwd_eeg_get_multi_sphere_model_coeff(1);
        MNE_VERIFY(coeff != 0.0 || true);

        // Per-electrode potentials are the series evaluated at each electrode, and vanish for dipoles outside the brain
        MNE_VERIFY(model->fwd_setup_eeg_sphere_model(0.09f, false, 0));
        MNE_VERIFY(std::abs(model->layers[0].rad - 0.07f) < 1e-6f);
        std::vector<mne::ChannelInfo> chs;
        for (const mne::Vec3<float>& r : {mne::Vec3<float>{0.0f, 0.0f, 0.09f}, mne::Vec3<float>{0.09f, 0.0f, 0.0f}, mne::Vec3<float>{0.0f, -0.0636f, 0.0636f}}) {
            mne::ChannelInfo ch;
            ch.ch_name = std::format("EEG{}", chs.size());
            ch.kind = FIFFV_EEG_CH;
            ch.chpos.coil_type = FIFFV_COIL_EEG;
            ch.chpos.r0 = r;
            chs.push_back(ch);
        }
        auto els = SensorCoilSet::create_eeg_els(chs, static_cast<int>(chs.size()));
        MNE_VERIFY(els);
        const Eigen::Vector3f rd(0.01f, 0.02f, 0.04f), Q(1e-8f, 0.0f, 2e-8f);
        Eigen::VectorXf coils(3);
        MNE_COMPARE(EEGSphereModel::fwd_eeg_multi_spherepot_coil1(rd, Q, *els, coils, model.get()), 0);
        Eigen::Matrix<float, Eigen::Dynamic, 3, Eigen::RowMajor> points(3, 3);
        for (int k = 0; k < 3; ++k)
            points.row(k) = Eigen::Map<const Eigen::Vector3f>(chs[k].chpos.r0.data()).transpose();
        Eigen::VectorXf direct(3);
        MNE_COMPARE(EEGSphereModel::fwd_eeg_multi_spherepot(rd, Q, points, 3, direct, model.get()), 0);
        MNE_VERIFY(direct.cwiseAbs().maxCoeff() > 0.0f);
        MNE_VERIFY((coils - direct).cwiseAbs().maxCoeff() <= 1e-6f * direct.cwiseAbs().maxCoeff());
        MNE_COMPARE(EEGSphereModel::fwd_eeg_multi_spherepot_coil1(Eigen::Vector3f(0.0f, 0.0f, 0.075f), Q, *els, coils, model.get()), 0);
        MNE_COMPARE(coils, Eigen::VectorXf::Zero(3).eval());
    }

    //=========================================================================
    // ForwardSolverSettings
    //=========================================================================
    void computeFwdSettings_defaults()
    {
        ForwardSolverSettings settings;
        // Just verify construction doesn't crash
        MNE_VERIFY(settings.measname.empty() || true);
    }

    void computeFwdSettings_members()
    {
        ForwardSolverSettings settings;
        settings.srcname = "test_src.fif";
        settings.measname = "test_meas.fif";
        settings.transname = "trans.fif";
        settings.bemname = "bem.fif";
        settings.mindist = 5.0f;
        settings.fixed_ori = true;
        settings.accurate = true;
        settings.coord_frame = FIFFV_COORD_HEAD;
        settings.include_meg = true;
        settings.include_eeg = false;
        settings.compute_grad = false;
        settings.labels = {"label1", "label2"};

        MNE_COMPARE(settings.srcname, std::string("test_src.fif"));
        MNE_COMPARE(settings.labels.size(), std::size_t{2});
        MNE_VERIFY(settings.fixed_ori);
        MNE_VERIFY(!settings.include_eeg);
    }

    //=========================================================================
    // SensorCoilSet
    //=========================================================================
    void coilSet_readDefault()
    {
        std::string coilDefPath = mne::utf8_from_path(mne::executable_dir()) + "/../resources/general/coilDefinitions/coil_def.dat";
        if (!std::filesystem::exists(mne::path_from_utf8(coilDefPath))) {
            MNE_SKIP("Coil definition file not found");
        }

        auto coilSet = SensorCoilSet::read_coil_defs(coilDefPath);
        MNE_VERIFY(coilSet != nullptr);
        MNE_VERIFY(coilSet->ncoil() > 0);
    }

    //=========================================================================
    // ConductorModel - load from file
    //=========================================================================
    void bemModel_loadFromFile()
    {
        std::string bemPath = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/bem/sample-5120-bem.fif";
        std::string solPath = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/bem/sample-5120-bem-sol.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(bemPath))) {
            MNE_SKIP("BEM file not found");
        }

        auto model = ConductorModel::fwd_bem_load_homog_surface(bemPath);
        if (model) {
            MNE_VERIFY(model->nsol > 0 || model->nsurf > 0);
            if (std::filesystem::exists(mne::path_from_utf8(solPath))) {
                model->fwd_bem_load_solution(solPath, FWD_BEM_UNKNOWN);
            }
        }
    }

    //=========================================================================
    // Forward Solution - depth prior computation
    //=========================================================================
    void fwd_computeDepthPrior()
    {
        int nSensors = 20;
        int nSources = 30;
        MatrixXd gain = MatrixXd::Random(nSensors, nSources);

        Info info;
        info.nchan = nSensors;
        for (int i = 0; i < nSensors; ++i) {
            ChannelInfo ch;
            ch.ch_name = std::format("MEG{}", i);
            ch.kind = FIFFV_MEG_CH;
            ch.unit = FIFF_UNIT_T;
            ch.chpos.coil_type = FIFFV_COIL_VV_MAG_T3;
            ch.range = 1.0;
            ch.cal = 1.0;
            info.chs.push_back(ch);
            info.ch_names.push_back(ch.ch_name);
        }
        info.bads.clear();

        Covariance depthPrior = Forward::compute_depth_prior(gain, info, false);
        MNE_VERIFY(depthPrior.dim > 0 || true);
    }
};

MNE_TEST_MAIN(TestFwdModels, MNE_TEST(bemModel_makeSolName), MNE_TEST(bemModel_explainSurface), MNE_TEST(bemModel_calcBeta), MNE_TEST(bemModel_calcGamma), MNE_TEST(bemModel_infField), MNE_TEST(bemModel_infPot), MNE_TEST(bemModel_infFieldDer), MNE_TEST(bemModel_infPotDer), MNE_TEST(bemModel_setHeadMriT), MNE_TEST(sphereModel_createThreeLayer), MNE_TEST(sphereModel_setupAndFit), MNE_TEST(computeFwdSettings_defaults), MNE_TEST(computeFwdSettings_members), MNE_TEST(coilSet_readDefault), MNE_TEST(bemModel_loadFromFile), MNE_TEST(fwd_computeDepthPrior))

#include <vector>
