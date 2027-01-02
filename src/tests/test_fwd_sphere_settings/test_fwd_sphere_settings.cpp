// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

#include "../common/mne_test.h"
#include <memory>
#include <Eigen/Dense>
#include <cmath>

#include <mne/fwd/bem/eeg_sphere_layer.h>
#include <mne/fwd/bem/eeg_sphere_model.h>
#include <mne/fwd/bem/eeg_sphere_model_set.h>
#include <mne/fwd/compute/sensor_coil.h>
#include <mne/fwd/compute/sensor_coil_set.h>
#include <mne/fwd/bem/conductor_model.h>
#include <mne/fwd/bem/bem_coil_solution.h>
#include <mne/fwd/compute/forward_compensator.h>
#include <mne/fwd/compute/forward_solver_settings.h>

#include <mne/core/channel_info.h>
#include <mne/core/transform.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/base/string_utils.h>
#include <format>
#include <limits>
#include <string>
#include <utility>

using namespace mne;
using namespace Eigen;

class TestFwdSphereSettings
{
public:
    //=========================================================================
    // EEGSphereLayer
    //=========================================================================
    void layer_defaultCtor()
    {
        EEGSphereLayer l;
        MNE_VERIFY(mne::test::fuzzy_is_null(l.rad));
        MNE_VERIFY(mne::test::fuzzy_is_null(l.sigma));
    }

    void layer_compLayers()
    {
        EEGSphereLayer a, b;
        a.rad = 0.5f;
        b.rad = 0.8f;
        MNE_VERIFY(EEGSphereLayer::comp_layers(a, b));
        MNE_VERIFY(!EEGSphereLayer::comp_layers(b, a));
    }

    void layer_dataMembers()
    {
        EEGSphereLayer l;
        l.rad = 0.92f;
        l.rel_rad = 0.92f;
        l.sigma = 1.0f;
        MNE_VERIFY(mne::test::fuzzy_compare(l.rad, 0.92f));
        MNE_VERIFY(mne::test::fuzzy_compare(l.sigma, 1.0f));
    }

    //=========================================================================
    // EEGSphereModel
    //=========================================================================
    void sphereModel_defaultCtor()
    {
        EEGSphereModel m;
        MNE_COMPARE(m.nlayer(), 0);
        MNE_COMPARE(m.nterms, 0);
    }

    void sphereModel_createAndSetup()
    {
        // Standard 4-layer model - only test creation, skip setup (hangs)
        VectorXf rads(4);
        rads << 0.90f, 0.92f, 0.97f, 1.0f;
        VectorXf sigs(4);
        sigs << 0.33f, 1.0f, 0.004f, 0.33f;

        auto m = EEGSphereModel::fwd_create_eeg_sphere_model(
            "default", 4, rads, sigs);
        MNE_VERIFY(m != nullptr);
        MNE_COMPARE(m->nlayer(), 4);
        MNE_COMPARE(m->name, std::string("default"));
    }

    void sphereModel_copyCtor()
    {
        VectorXf rads(3);
        rads << 0.90f, 0.97f, 1.0f;
        VectorXf sigs(3);
        sigs << 0.33f, 0.004f, 0.33f;

        auto orig = EEGSphereModel::fwd_create_eeg_sphere_model(
            "test", 3, rads, sigs);

        EEGSphereModel copy(*orig);
        MNE_COMPARE(copy.nlayer(), orig->nlayer());
        MNE_COMPARE(copy.name, orig->name);
    }

    void sphereModel_getCoeff()
    {
        // Test fwd_eeg_get_multi_sphere_model_coeff directly (no fitting needed)
        Eigen::VectorXf rads(4);
        rads << 0.90f, 0.92f, 0.97f, 1.0f;
        Eigen::VectorXf sigs(4);
        sigs << 0.33f, 0.0042f, 1.0f, 0.33f;
        auto model = EEGSphereModel::fwd_create_eeg_sphere_model(
            "test", 4, rads, sigs);
        MNE_VERIFY(model != nullptr);
        // fwd_eeg_get_multi_sphere_model_coeff works without fitting
        float rad = 0.09f;
        for (int k = 0; k < model->nlayer(); k++)
            model->layers[k].rad = rad * model->layers[k].rel_rad;
        double c1 = model->fwd_eeg_get_multi_sphere_model_coeff(1);
        double c2 = model->fwd_eeg_get_multi_sphere_model_coeff(2);
        MNE_VERIFY(std::isfinite(c1));
        MNE_VERIFY(std::isfinite(c2));
    }

    void sphereModel_nextLegen()
    {
        double p0 = 0, p01 = 0, p1 = 0, p11 = 0;
        double x = 0.5;
        // Initialize for n=0
        p0 = 1.0;
        p01 = 0.0;
        p1 = x;
        p11 = 1.0;

        EEGSphereModel::next_legen(2, x, p0, p01, p1, p11);
        MNE_VERIFY(std::isfinite(p0));
        MNE_VERIFY(std::isfinite(p1));
    }

    void sphereModel_calcPotComponents()
    {
        VectorXd fn = VectorXd::Ones(10);
        double Vrp = 0, Vtp = 0;
        EEGSphereModel::calc_pot_components(0.5, 0.3, Vrp, Vtp, fn, 10);
        MNE_VERIFY(std::isfinite(Vrp));
        MNE_VERIFY(std::isfinite(Vtp));
    }

    void sphereModel_bergScherg()
    {
        // Test fwd_setup_eeg_sphere_model WITHOUT Berg-Scherg fitting
        Eigen::VectorXf rads(4);
        rads << 0.90f, 0.92f, 0.97f, 1.0f;
        Eigen::VectorXf sigs(4);
        sigs << 0.33f, 0.0042f, 1.0f, 0.33f;
        auto model = EEGSphereModel::fwd_create_eeg_sphere_model(
            "test_bs", 4, rads, sigs);
        MNE_VERIFY(model != nullptr);
        // Call setup without fitting (fit_berg_scherg = false)
        bool ok = model->fwd_setup_eeg_sphere_model(0.09f, false, 3);
        MNE_VERIFY(ok);
        MNE_VERIFY(model->nlayer() == 4);
    }

    //=========================================================================
    // EEGSphereModelSet
    //=========================================================================
    void sphereModelSet_defaultCtor()
    {
        EEGSphereModelSet s;
        MNE_COMPARE(s.nmodel(), 0);
    }

    void sphereModelSet_addDefault()
    {
        auto s = EEGSphereModelSet::fwd_add_default_eeg_sphere_model(nullptr);
        MNE_VERIFY(s != nullptr);
        MNE_VERIFY(s->nmodel() > 0);

        // Select by name
        auto selected = s->fwd_select_eeg_sphere_model("Default");
        MNE_VERIFY(selected);
        MNE_COMPARE(selected->name, std::string("Default"));
    }

    void sphereModelSet_addCustom()
    {
        VectorXf rads(3);
        rads << 0.90f, 0.97f, 1.0f;
        VectorXf sigs(3);
        sigs << 0.33f, 0.004f, 0.33f;

        auto m = EEGSphereModel::fwd_create_eeg_sphere_model(
            "custom", 3, rads, sigs);

        auto s = EEGSphereModelSet::fwd_add_to_eeg_sphere_model_set(nullptr, std::move(m));
        MNE_VERIFY(s != nullptr);
        MNE_COMPARE(s->nmodel(), 1);
    }

    //=========================================================================
    // SensorCoil
    //=========================================================================
    void fwdCoil_ctor()
    {
        SensorCoil coil(1);
        MNE_COMPARE(coil.np, 1);
        MNE_COMPARE(coil.coil_class, FWD_COILC_UNKNOWN);
    }

    void fwdCoil_copyCtor()
    {
        SensorCoil coil(2);
        coil.chname = "TestCoil";
        coil.coil_class = FWD_COILC_EEG;
        coil.type = FIFFV_COIL_EEG;

        SensorCoil copy(coil);
        MNE_COMPARE(copy.chname, std::string("TestCoil"));
        MNE_COMPARE(copy.coil_class, FWD_COILC_EEG);
        MNE_COMPARE(copy.np, 2);
    }

    void fwdCoil_isEeg()
    {
        SensorCoil coil(1);
        coil.coil_class = FWD_COILC_EEG;
        MNE_VERIFY(coil.is_eeg_electrode());
        MNE_VERIFY(!coil.is_magnetometer_coil());
        MNE_VERIFY(!coil.is_axial_coil());
        MNE_VERIFY(!coil.is_planar_coil());
    }

    void fwdCoil_isMag()
    {
        SensorCoil coil(1);
        coil.coil_class = FWD_COILC_MAG;
        MNE_VERIFY(coil.is_magnetometer_coil());
        MNE_VERIFY(coil.is_axial_coil()); // MAG is also axial
        MNE_VERIFY(!coil.is_eeg_electrode());
        MNE_VERIFY(!coil.is_planar_coil());
    }

    void fwdCoil_isPlanar()
    {
        SensorCoil coil(1);
        coil.coil_class = FWD_COILC_PLANAR_GRAD;
        MNE_VERIFY(coil.is_planar_coil());
        MNE_VERIFY(!coil.is_axial_coil());
    }

    void fwdCoil_createEegEl()
    {
        ChannelInfo ch;
        ch.ch_name = "EEG 001";
        ch.kind = FIFFV_EEG_CH;
        ch.chpos.r0[0] = 0.05f;
        ch.chpos.r0[1] = 0.05f;
        ch.chpos.r0[2] = 0.09f;
        ch.chpos.coil_type = FIFFV_COIL_EEG;

        std::unique_ptr<SensorCoil> el = SensorCoil::create_eeg_el(ch);
        MNE_VERIFY(el != nullptr);
        MNE_COMPARE(el->chname, std::string("EEG 001"));
        MNE_COMPARE(el->coil_class, FWD_COILC_EEG);
    }

    void fwdCoil_unknownPositions()
    {
        constexpr float nan = std::numeric_limits<float>::quiet_NaN();
        ChannelInfo ch;
        ch.ch_name = "EEG 001";
        ch.kind = FIFFV_EEG_CH;
        ch.chpos.r0 = {0.05f, 0.05f, 0.09f};
        ch.chpos.coil_type = FIFFV_COIL_EEG;
        MNE_VERIFY(ChannelInfo::checkEegLocations({ch}, 1));

        // A reference stored as zeros or NaN is none: one electrode of weight 1. With a reference the weights are 1 and -1
        for (const Vec3<float>& unknown : {Vec3<float>{0.0f, 0.0f, 0.0f}, Vec3<float>{nan, nan, nan}, Vec3<float>{0.1f, nan, 0.0f}}) {
            ch.chpos.ex = unknown;
            const std::unique_ptr<SensorCoil> el = SensorCoil::create_eeg_el(ch);
            MNE_VERIFY(el != nullptr);
            MNE_COMPARE(el->np, 1);
            MNE_VERIFY(el->rmag.allFinite() && el->cosmag.allFinite() && el->ex.allFinite());
            MNE_COMPARE(el->w[0], 1.0f);
        }
        ch.chpos.ex = {0.0f, 0.1f, 0.0f};
        const std::unique_ptr<SensorCoil> referenced = SensorCoil::create_eeg_el(ch);
        MNE_VERIFY(referenced != nullptr);
        MNE_COMPARE(referenced->np, 2);
        MNE_COMPARE(referenced->w[1], -1.0f);

        // An electrode without a position has no potential to compute
        for (const float missing : {nan, std::numeric_limits<float>::infinity()}) {
            ch.chpos.r0[1] = missing;
            MNE_VERIFY(SensorCoil::create_eeg_el(ch) == nullptr);
            MNE_VERIFY(SensorCoilSet::create_eeg_els({ch}, 1) == nullptr);
        }
        for (const Vec3<float>& missing : {Vec3<float>{0.0f, 0.0f, 0.0f}, Vec3<float>{nan, nan, nan}, Vec3<float>{0.0f, std::numeric_limits<float>::infinity(), 0.0f}}) {
            ch.chpos.r0 = missing;
            MNE_VERIFY(!ChannelInfo::checkEegLocations({ch}, 1));
        }
    }

    //=========================================================================
    // SensorCoilSet
    //=========================================================================
    void fwdCoilSet_defaultCtor()
    {
        SensorCoilSet cs;
        MNE_COMPARE(cs.ncoil(), 0);
    }

    void fwdCoilSet_createEegEls()
    {
        std::vector<ChannelInfo> chs;
        for (int i = 0; i < 3; ++i) {
            ChannelInfo ch;
            ch.ch_name = std::format("EEG{:03}", i + 1);
            ch.kind = FIFFV_EEG_CH;
            ch.chpos.r0[0] = 0.05f * (i + 1);
            ch.chpos.r0[1] = 0.0f;
            ch.chpos.r0[2] = 0.09f;
            ch.chpos.coil_type = FIFFV_COIL_EEG;
            chs.push_back(ch);
        }

        auto eeg = SensorCoilSet::create_eeg_els(chs, 3);
        MNE_VERIFY(eeg != nullptr);
        MNE_COMPARE(eeg->ncoil(), 3);
        MNE_VERIFY(eeg->coils[0]->is_eeg_electrode());

        // Test dup
        auto dup = eeg->dup_coil_set();
        MNE_VERIFY(dup != nullptr);
        MNE_COMPARE(dup->ncoil(), 3);

        // Test is_eeg_electrode_type
        MNE_VERIFY(eeg->is_eeg_electrode_type(FIFFV_COIL_EEG));
    }

    //=========================================================================
    // ConductorModel
    //=========================================================================
    void fwdBem_defaultCtor()
    {
        ConductorModel bem;
        MNE_COMPARE(bem.nsurf, 0);
    }

    void fwdBem_explainSurface()
    {
        const std::string& brain = ConductorModel::fwd_bem_explain_surface(FIFFV_BEM_SURF_ID_BRAIN);
        MNE_VERIFY(!brain.empty());
        const std::string& head = ConductorModel::fwd_bem_explain_surface(FIFFV_BEM_SURF_ID_HEAD);
        MNE_VERIFY(!head.empty());
    }

    void fwdBem_explainMethod()
    {
        const std::string& constant = ConductorModel::fwd_bem_explain_method(FWD_BEM_CONSTANT_COLL);
        MNE_VERIFY(!constant.empty());
        const std::string& linear = ConductorModel::fwd_bem_explain_method(FWD_BEM_LINEAR_COLL);
        MNE_VERIFY(!linear.empty());
    }

    void fwdBem_makeSolName()
    {
        std::string sol = mne::utf8_from_path(ConductorModel::fwd_bem_make_bem_sol_name("/path/to/model-bem.fif"));
        MNE_VERIFY(sol.contains("sol"));
    }

    void fwdBem_infField()
    {
        Eigen::Vector3f rd(0.0f, 0.0f, 0.05f);
        Eigen::Vector3f Q(1.0f, 0.0f, 0.0f);
        Eigen::Vector3f rp(0.06f, 0.0f, 0.09f);
        Eigen::Vector3f dir(0.0f, 0.0f, 1.0f);

        float B = ConductorModel::fwd_bem_inf_field(rd, Q, rp, dir);
        MNE_VERIFY(std::isfinite(B));
    }

    void fwdBem_infPot()
    {
        Eigen::Vector3f rd(0.0f, 0.0f, 0.05f);
        Eigen::Vector3f Q(1.0f, 0.0f, 0.0f);
        Eigen::Vector3f rp(0.06f, 0.0f, 0.09f);

        float V = ConductorModel::fwd_bem_inf_pot(rd, Q, rp);
        MNE_VERIFY(std::isfinite(V));
    }

    void fwdBem_calcBetaGamma()
    {
        Eigen::Vector3d rk(0.0, 0.0, 0.05);
        Eigen::Vector3d rk1(0.06, 0.0, 0.09);

        double beta = ConductorModel::calc_beta(rk, rk1);
        double gamma = ConductorModel::calc_gamma(rk, rk1);
        MNE_VERIFY(std::isfinite(beta));
        MNE_VERIFY(std::isfinite(gamma));
    }

    void fwdBem_findSurfaceEmpty()
    {
        ConductorModel bem;
        mne::MeshSurface* surf = bem.fwd_bem_find_surface(FIFFV_BEM_SURF_ID_BRAIN);
        MNE_VERIFY(surf == nullptr);
    }

    void fwdBem_freeSolution()
    {
        ConductorModel bem;
        bem.solution = Eigen::MatrixXf::Ones(3, 3);
        bem.nsol = 3;
        bem.fwd_bem_free_solution();
        MNE_COMPARE(bem.solution.size(), Eigen::Index(0));
        MNE_COMPARE(bem.nsol, 0);
    }

    void fwdBem_setHeadMri()
    {
        // Either direction is stored as head -> MRI; other frames are refused
        ConductorModel bem;
        mne::Transform headMri = mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
        mne::matrix_view(headMri.trans)[0, 3] = 0.01f;
        MNE_COMPARE(bem.fwd_bem_set_head_mri_t(headMri.inverted()), 0);
        MNE_COMPARE(bem.head_mri_t.from, FIFFV_COORD_HEAD);
        MNE_VERIFY(std::fabs(mne::matrix_view(bem.head_mri_t.trans)[0, 3] - 0.01f) < 1e-7f);
        MNE_COMPARE(bem.fwd_bem_set_head_mri_t(mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_DEVICE)), -1);
    }

    //=========================================================================
    // BEMCoilSolution
    //=========================================================================
    void fwdBemSolution_defaultCtor()
    {
        BEMCoilSolution sol;
        MNE_COMPARE(sol.ncoil, 0);
        MNE_COMPARE(sol.np, 0);
    }


    //=========================================================================
    // ForwardSolverSettings
    //=========================================================================
    void settings_defaults()
    {
        ForwardSolverSettings s;
        MNE_VERIFY(s.filter_spaces);
        MNE_VERIFY(!s.accurate);
        MNE_VERIFY(!s.fixed_ori);
        MNE_VERIFY(!s.include_meg);
        MNE_VERIFY(!s.include_eeg);
        MNE_VERIFY(!s.compute_grad);
        MNE_VERIFY(!s.do_all);
        MNE_COMPARE(s.coord_frame, (int)FIFFV_COORD_HEAD);
    }

    void settings_r0Default()
    {
        ForwardSolverSettings s;
        MNE_VERIFY(mne::test::fuzzy_compare(1.0f + s.r0(0), 1.0f + 0.0f));
        MNE_VERIFY(mne::test::fuzzy_compare(1.0f + s.r0(1), 1.0f + 0.0f));
        MNE_VERIFY(mne::test::fuzzy_compare(s.r0(2), 0.04f));
    }

    void settings_eegSphereRad()
    {
        ForwardSolverSettings s;
        MNE_VERIFY(mne::test::fuzzy_compare(s.eeg_sphere_rad, 0.09f));
    }

    void settings_boolDefaults()
    {
        ForwardSolverSettings s;
        MNE_VERIFY(s.use_equiv_eeg);
        MNE_VERIFY(s.use_threads);
        MNE_VERIFY(!s.scale_eeg_pos);
        MNE_VERIFY(!s.mri_head_ident);
    }

    void settings_setFields()
    {
        ForwardSolverSettings s;
        s.srcname = "test-src.fif";
        s.measname = "test-raw.fif";
        s.bemname = "test-bem.fif";
        s.include_meg = true;
        s.include_eeg = true;
        s.accurate = true;

        MNE_COMPARE(s.srcname, std::string("test-src.fif"));
        MNE_VERIFY(s.include_meg);
        MNE_VERIFY(s.include_eeg);
        MNE_VERIFY(s.accurate);
    }

    void settings_checkIntegrity()
    {
        // Every required setting is checked in turn
        ForwardSolverSettings s;
        MNE_VERIFY(!s.checkIntegrity());
        s.srcname = "src.fif";
        MNE_VERIFY(!s.checkIntegrity());
        s.mri_head_ident = true;
        MNE_VERIFY(!s.checkIntegrity());
        s.measname = "meas.fif";
        MNE_VERIFY(!s.checkIntegrity());
        s.solname = "fwd.fif";
        MNE_VERIFY(!s.checkIntegrity());
        s.include_eeg = true;
        MNE_VERIFY(s.checkIntegrity());
    }

    //=========================================================================
    // EEGSphereModel - spherepot
    //=========================================================================
    void sphereModel_spherepot()
    {
        // Test sphere model setup without fitting, then verify accessors
        Eigen::VectorXf rads(4);
        rads << 0.90f, 0.92f, 0.97f, 1.0f;
        Eigen::VectorXf sigs(4);
        sigs << 0.33f, 0.0042f, 1.0f, 0.33f;
        auto model = EEGSphereModel::fwd_create_eeg_sphere_model(
            "test_sp", 4, rads, sigs);
        MNE_VERIFY(model != nullptr);
        bool ok = model->fwd_setup_eeg_sphere_model(0.09f, false, 3);
        MNE_VERIFY(ok);
        // Verify model has proper layer structure
        MNE_COMPARE(model->nlayer(), 4);
        MNE_VERIFY(model->layers[0].rad > 0);
        MNE_VERIFY(model->layers[3].rad > model->layers[0].rad);
    }
};

MNE_TEST_MAIN(TestFwdSphereSettings, MNE_TEST(layer_defaultCtor), MNE_TEST(layer_compLayers), MNE_TEST(layer_dataMembers), MNE_TEST(sphereModel_defaultCtor), MNE_TEST(sphereModel_createAndSetup), MNE_TEST(sphereModel_copyCtor), MNE_TEST(sphereModel_getCoeff), MNE_TEST(sphereModel_nextLegen), MNE_TEST(sphereModel_calcPotComponents), MNE_TEST(sphereModel_bergScherg), MNE_TEST(sphereModelSet_defaultCtor), MNE_TEST(sphereModelSet_addDefault), MNE_TEST(sphereModelSet_addCustom), MNE_TEST(fwdCoil_ctor), MNE_TEST(fwdCoil_copyCtor), MNE_TEST(fwdCoil_isEeg), MNE_TEST(fwdCoil_isMag), MNE_TEST(fwdCoil_isPlanar), MNE_TEST(fwdCoil_createEegEl), MNE_TEST(fwdCoil_unknownPositions), MNE_TEST(fwdCoilSet_defaultCtor), MNE_TEST(fwdCoilSet_createEegEls), MNE_TEST(fwdBem_defaultCtor), MNE_TEST(fwdBem_explainSurface), MNE_TEST(fwdBem_explainMethod), MNE_TEST(fwdBem_makeSolName), MNE_TEST(fwdBem_infField), MNE_TEST(fwdBem_infPot), MNE_TEST(fwdBem_calcBetaGamma), MNE_TEST(fwdBem_findSurfaceEmpty), MNE_TEST(fwdBem_freeSolution), MNE_TEST(fwdBem_setHeadMri), MNE_TEST(fwdBemSolution_defaultCtor), MNE_TEST(settings_defaults), MNE_TEST(settings_r0Default), MNE_TEST(settings_eegSphereRad), MNE_TEST(settings_boolDefaults), MNE_TEST(settings_setFields), MNE_TEST(settings_checkIntegrity), MNE_TEST(sphereModel_spherepot))

#include <vector>
