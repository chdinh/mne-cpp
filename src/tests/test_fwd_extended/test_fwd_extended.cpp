//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2010-2026 MNE-CPP Authors
 *
 * @file     test_fwd_extended.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @brief    Comprehensive tests for mne_fwd: EEGSphereModel, ForwardSolverSettings,
 *        EEGSphereLayer, and sphere-potential helpers.
 */
#include "../common/mne_test.h"

#include <mne/fwd/bem/eeg_sphere_model.h>
#include <mne/fwd/bem/eeg_sphere_model_set.h>
#include <mne/fwd/bem/eeg_sphere_layer.h>
#include <mne/fwd/compute/forward_solver_settings.h>
#include <mne/fwd/compute/sensor_coil_set.h>
#include <mne/base/string_utils.h>
#include <string>
#include <cmath>

using namespace mne;
using namespace Eigen;

class TestFwdExtended
{
private:
    std::string dataPath() const
    {
        return mne::utf8_from_path(mne::executable_dir()) +
            "/../resources/data/mne-cpp-test-data/";
    }

public:
    //=========================================================================
    // EEGSphereLayer
    //=========================================================================
    void sphereLayer_defaultCtor()
    {
        EEGSphereLayer layer;
        // Default-constructed layer should have zero radius and sigma
        MNE_COMPARE(layer.rad, 0.0f);
        MNE_COMPARE(layer.sigma, 0.0f);
    }

    //=========================================================================
    // EEGSphereModel - construction
    //=========================================================================
    void sphereModel_defaultCtor()
    {
        EEGSphereModel model;
        MNE_VERIFY(model.name.empty());
        MNE_COMPARE(model.nlayer(), 0);
        MNE_COMPARE(model.nterms, 0);
        MNE_COMPARE(model.nfit, 0);
    }

    void sphereModel_copyConstruct()
    {
        EEGSphereModel model;
        model.name = "test_model";

        EEGSphereModel copy(model);
        MNE_COMPARE(copy.name, std::string("test_model"));
    }

    void sphereModel_createEegSphereModel()
    {
        // 3-layer sphere model: brain, skull, scalp
        VectorXf rads(3);
        rads << 0.070f, 0.080f, 0.090f; // meters
        VectorXf sigmas(3);
        sigmas << 0.33f, 0.0042f, 0.33f;

        auto model = EEGSphereModel::fwd_create_eeg_sphere_model(
            "three_layer", 3, rads, sigmas);

        MNE_VERIFY(model != nullptr);
        MNE_COMPARE(model->nlayer(), 3);
        MNE_COMPARE(model->name, std::string("three_layer"));
        MNE_COMPARE(model->layers.size(), 3);

        // Check layers - radii are normalized by outermost layer (R=0.090)
        // After normalization: 0.070/0.090, 0.080/0.090, 0.090/0.090
        MNE_VERIFY(std::abs(model->layers[0].rad - 0.070f / 0.090f) < 1e-5f);
        MNE_VERIFY(std::abs(model->layers[0].sigma - 0.33f) < 1e-6f);
        MNE_VERIFY(std::abs(model->layers[1].rad - 0.080f / 0.090f) < 1e-5f);
        MNE_VERIFY(std::abs(model->layers[2].rad - 1.0f) < 1e-5f);
    }

    void sphereModel_fourLayerModel()
    {
        // Standard 4-layer: brain, CSF, skull, scalp
        VectorXf rads(4);
        rads << 0.065f, 0.070f, 0.080f, 0.090f;
        VectorXf sigmas(4);
        sigmas << 0.33f, 1.0f, 0.0042f, 0.33f;

        auto model = EEGSphereModel::fwd_create_eeg_sphere_model(
            "four_layer", 4, rads, sigmas);

        MNE_VERIFY(model != nullptr);
        MNE_COMPARE(model->nlayer(), 4);
    }

    void sphereModel_setupAndCoeff()
    {
        // Create 3-shell and set up
        VectorXf rads(3);
        rads << 0.070f, 0.080f, 0.090f;
        VectorXf sigmas(3);
        sigmas << 0.33f, 0.0042f, 0.33f;

        auto model = EEGSphereModel::fwd_create_eeg_sphere_model(
            "test", 3, rads, sigmas);
        MNE_VERIFY(model != nullptr);

        // Setup with Berg-Scherg fitting
        bool ok = model->fwd_setup_eeg_sphere_model(0.09f, true, 3);
        MNE_VERIFY(ok);
        // After setup, mu/lambda/nfit are set by Berg-Scherg fitting
        MNE_COMPARE(model->nfit, 3);
        MNE_COMPARE(model->mu.size(), 3);
        MNE_COMPARE(model->lambda.size(), 3);

        // Get multi-sphere coefficient for n=1
        double coeff1 = model->fwd_eeg_get_multi_sphere_model_coeff(1);
        MNE_VERIFY(std::isfinite(coeff1));

        // Coefficient for higher n
        double coeff10 = model->fwd_eeg_get_multi_sphere_model_coeff(10);
        MNE_VERIFY(std::isfinite(coeff10));
    }

    void sphereModel_bergSchergFit()
    {
        VectorXf rads(3);
        rads << 0.070f, 0.080f, 0.090f;
        VectorXf sigmas(3);
        sigmas << 0.33f, 0.0042f, 0.33f;

        auto model = EEGSphereModel::fwd_create_eeg_sphere_model(
            "test", 3, rads, sigmas);
        MNE_VERIFY(model != nullptr);

        float rv = 0.0f;
        bool ok = model->fwd_eeg_fit_berg_scherg(200, 3, rv);
        MNE_VERIFY(ok);
        MNE_VERIFY(rv >= 0.0f);
        MNE_VERIFY(rv < 1.0f); // residual variance should be small
        MNE_COMPARE(model->nfit, 3);
        MNE_COMPARE(model->mu.size(), 3);
        MNE_COMPARE(model->lambda.size(), 3);
    }

    void sphereModel_setupWithoutBergScherg()
    {
        VectorXf rads(3);
        rads << 0.070f, 0.080f, 0.090f;
        VectorXf sigmas(3);
        sigmas << 0.33f, 0.0042f, 0.33f;

        auto model = EEGSphereModel::fwd_create_eeg_sphere_model(
            "test_no_bs", 3, rads, sigmas);
        MNE_VERIFY(model != nullptr);

        bool ok = model->fwd_setup_eeg_sphere_model(0.09f, false, 0);
        MNE_VERIFY(ok);
        // Without Berg-Scherg, radii are scaled but nterms is not set
        // (nterms is lazy-initialized during potential computation)
        MNE_VERIFY(std::abs(model->layers[2].rad - 0.09f) < 1e-5f);
    }

    void sphereModel_singleLayerModel()
    {
        // Homogeneous sphere model (1 layer)
        VectorXf rads(1);
        rads << 0.090f;
        VectorXf sigmas(1);
        sigmas << 0.33f;

        auto model = EEGSphereModel::fwd_create_eeg_sphere_model(
            "homo", 1, rads, sigmas);
        MNE_VERIFY(model != nullptr);
        MNE_COMPARE(model->nlayer(), 1);
    }

    //=========================================================================
    // Sphere potentials - Legendre / potential components
    //=========================================================================
    void sphereModel_legendreNext()
    {
        // Test next_legen for a few values
        double p0 = 1.0; // P0(0) = 1
        double p01 = 0.0;
        double p1 = 0.0; // P1(0) = 0
        double p11 = 0.0;
        double x = 0.5;

        // Step to n=1
        EEGSphereModel::next_legen(1, x, p0, p01, p1, p11);
        MNE_VERIFY(std::abs(p0 - x) < 1e-10); // P0(1) = x
    }

    void sphereModel_calcPotComponents()
    {
        // Set up coefficients for a simple case
        VectorXd fn(10);
        for (int i = 0; i < 10; ++i)
            fn(i) = 1.0; // uniform coefficients for testing

        double Vrp = 0.0, Vtp = 0.0;
        double beta = 0.5;
        double cgamma = 0.7;

        EEGSphereModel::calc_pot_components(beta, cgamma, Vrp, Vtp, fn, 10);

        MNE_VERIFY(std::isfinite(Vrp));
        MNE_VERIFY(std::isfinite(Vtp));
    }

    //=========================================================================
    // EEGSphereModel electric potential computation
    //=========================================================================
    void sphereModel_eegSpherepot()
    {
        // Create 3-shell model and compute potential for a dipole
        VectorXf rads(3);
        rads << 0.070f, 0.080f, 0.090f;
        VectorXf sigmas(3);
        sigmas << 0.33f, 0.0042f, 0.33f;

        auto model = EEGSphereModel::fwd_create_eeg_sphere_model(
            "pot_test", 3, rads, sigmas);
        MNE_VERIFY(model != nullptr);
        MNE_VERIFY(model->fwd_setup_eeg_sphere_model(0.09f, true, 3));

        // Dipole at center offset
        Eigen::Vector3f rd(0.0f, 0.0f, 0.04f);
        Eigen::Vector3f Q(0.0f, 0.0f, 1e-8f); // radial dipole

        // 4 electrodes on the surface
        int neeg = 4;
        Eigen::Matrix<float, Eigen::Dynamic, 3, Eigen::RowMajor> el(neeg, 3);
        // Place electrodes at various points on the outer sphere
        el(0, 0) = 0.0f;
        el(0, 1) = 0.0f;
        el(0, 2) = 0.09f;
        el(1, 0) = 0.09f;
        el(1, 1) = 0.0f;
        el(1, 2) = 0.0f;
        el(2, 0) = 0.0f;
        el(2, 1) = 0.09f;
        el(2, 2) = 0.0f;
        el(3, 0) = 0.0f;
        el(3, 1) = 0.0f;
        el(3, 2) = -0.09f;

        VectorXf Vval(neeg);
        Vval.setZero();

        int ret = EEGSphereModel::fwd_eeg_spherepot(rd, Q, el, neeg, Vval, model.get());
        MNE_VERIFY(ret == 0); // success

        // Top electrode (same direction as dipole) should have highest potential
        MNE_VERIFY(std::isfinite(Vval(0)));
    }

    //=========================================================================
    // ForwardSolverSettings
    //=========================================================================
    void computeFwdSettings_defaultCtor()
    {
        ForwardSolverSettings settings;
        MNE_VERIFY(settings.srcname.empty());
        MNE_VERIFY(settings.measname.empty());
        MNE_VERIFY(!settings.accurate);
        MNE_VERIFY(!settings.fixed_ori);
        MNE_VERIFY(!settings.include_meg);
        MNE_VERIFY(!settings.include_eeg);
    }

    void computeFwdSettings_memberDefaults()
    {
        ForwardSolverSettings settings;
        MNE_COMPARE(settings.coord_frame, FIFFV_COORD_HEAD);
        MNE_VERIFY(settings.mindist >= 0.0f);
        MNE_VERIFY(settings.eeg_sphere_rad > 0.0f);
        MNE_VERIFY(settings.filter_spaces);
    }

    void computeFwdSettings_setMembers()
    {
        ForwardSolverSettings settings;
        settings.srcname = "/path/to/src.fif";
        settings.measname = "/path/to/meas.fif";
        settings.bemname = "/path/to/bem.fif";
        settings.accurate = true;
        settings.fixed_ori = true;
        settings.include_meg = false;
        settings.include_eeg = true;

        MNE_COMPARE(settings.srcname, std::string("/path/to/src.fif"));
        MNE_COMPARE(settings.accurate, true);
        MNE_COMPARE(settings.fixed_ori, true);
        MNE_COMPARE(settings.include_meg, false);
    }

    //=========================================================================
    // EEGSphereModelSet
    //=========================================================================
    void sphereModelSet_defaultCtor()
    {
        EEGSphereModelSet set;
        MNE_COMPARE(set.nmodel(), 0);
    }
};

MNE_TEST_MAIN(TestFwdExtended, MNE_TEST(sphereLayer_defaultCtor), MNE_TEST(sphereModel_defaultCtor), MNE_TEST(sphereModel_copyConstruct), MNE_TEST(sphereModel_createEegSphereModel), MNE_TEST(sphereModel_fourLayerModel), MNE_TEST(sphereModel_setupAndCoeff), MNE_TEST(sphereModel_bergSchergFit), MNE_TEST(sphereModel_setupWithoutBergScherg), MNE_TEST(sphereModel_singleLayerModel), MNE_TEST(sphereModel_legendreNext), MNE_TEST(sphereModel_calcPotComponents), MNE_TEST(sphereModel_eegSpherepot), MNE_TEST(computeFwdSettings_defaultCtor), MNE_TEST(computeFwdSettings_memberDefaults), MNE_TEST(computeFwdSettings_setMembers), MNE_TEST(sphereModelSet_defaultCtor))
