//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_maxwell_filter.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>
 * @since    0.1.10
 * @date     March, 2026
 * @brief    Unit tests for the SSS (Signal Space Separation) class.
 */

#include "../common/mne_test.h"
#include <Eigen/Dense>
#include <cmath>

#include <mne/dsp/sss/maxwell_filter.h>
#include <mne/core/info.h>
#include <mne/core/channel_info.h>
#include <mne/io/fiff/fiff_constants.h>
#include <numbers>
#include <format>

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// Helper: build a synthetic Info with MEG magnetometers arranged on a sphere
static Info makeSyntheticMegInfo(int nSensors, double radius = 0.12)
{
    Info info;
    info.nchan = nSensors;
    info.chs.resize(nSensors);

    // Distribute sensors roughly uniformly on a sphere of given radius using
    // the Fibonacci lattice (golden-angle spiral).
    const double golden = std::numbers::pi * (3.0 - std::sqrt(5.0)); // golden angle

    for (int i = 0; i < nSensors; ++i) {
        double y = 1.0 - (static_cast<double>(i) / (nSensors - 1)) * 2.0;
        double r2d = std::sqrt(1.0 - y * y);
        double phi = golden * i;

        // Sensor position on sphere
        double x = std::cos(phi) * r2d * radius;
        double z = std::sin(phi) * r2d * radius + 0.04; // 4 cm superior
        double yy = y * radius;

        // Every third coil is radial, the others tangential: a radial-only array cannot tell
        // internal from external fields, a Neuromag-like triplet layout can
        Vector3f pos(static_cast<float>(x), static_cast<float>(yy), static_cast<float>(z));
        const Vector3f radial = (pos - Vector3f(0.0f, 0.0f, 0.04f)).normalized();
        Vector3f tangent = radial.cross(std::abs(radial.x()) < 0.9f ? Vector3f::UnitX() : Vector3f::UnitY()).normalized();
        if (i % 3 == 2)
            tangent = radial.cross(tangent).normalized();

        Vector3f ez = (i % 3 == 0) ? radial : tangent;
        Vector3f ex = (i % 3 == 0) ? tangent : radial;
        Vector3f ey = ez.cross(ex).normalized();

        ChannelInfo ch;
        ch.kind = FIFFV_MEG_CH;
        ch.unit = 112; // Tesla
        ch.chpos.r0 = pos;
        ch.chpos.ex = ex;
        ch.chpos.ey = ey;
        ch.chpos.ez = ez;
        ch.ch_name = std::format("MEG{:04}", i + 1);
        info.chs[i] = ch;
    }

    info.sfreq = 1000.0;
    return info;
}

//=============================================================================================================

class TestDspMaxwellFilter
{
public:
    //=========================================================================
    // Basis dimensions
    //=========================================================================
    void basisDimensions_standard()
    {
        Info info = makeSyntheticMegInfo(102);
        MaxwellFilter::Params p;
        p.iOrderIn = 8;
        p.iOrderOut = 3;
        MaxwellFilter::Basis basis = MaxwellFilter::computeBasis(info, p);

        const int nMeg = 102;
        const int Nin = 8 * (8 + 2);  // 80
        const int Nout = 3 * (3 + 2); // 15

        MNE_COMPARE(basis.megChannelIdx.size(), nMeg);
        MNE_COMPARE(basis.matSin.rows(), nMeg);
        MNE_COMPARE(basis.matSin.cols(), Nin);
        MNE_COMPARE(basis.matSout.rows(), nMeg);
        MNE_COMPARE(basis.matSout.cols(), Nout);
        MNE_COMPARE(basis.matProjIn.rows(), nMeg);
        MNE_COMPARE(basis.matProjIn.cols(), nMeg);
        MNE_COMPARE(basis.matPinvAll.rows(), Nin + Nout);
        MNE_COMPARE(basis.matPinvAll.cols(), nMeg);
    }

    void basisDimensions_reducedOrder()
    {
        Info info = makeSyntheticMegInfo(60);
        MaxwellFilter::Params p;
        p.iOrderIn = 4;
        p.iOrderOut = 2;
        MaxwellFilter::Basis basis = MaxwellFilter::computeBasis(info, p);

        const int Nin = 4 * 6;  // 24
        const int Nout = 2 * 4; // 8

        MNE_COMPARE(basis.iNin, Nin);
        MNE_COMPARE(basis.iNout, Nout);
        MNE_COMPARE(basis.matProjIn.rows(), 60);
        MNE_COMPARE(basis.matProjIn.cols(), 60);
    }

    void basisEmpty_noMegChannels()
    {
        Info info;
        info.nchan = 3;
        info.chs.resize(3);
        for (auto& ch : info.chs)
            ch.kind = FIFFV_EEG_CH;

        MaxwellFilter::Basis basis = MaxwellFilter::computeBasis(info, MaxwellFilter::Params());
        MNE_VERIFY(basis.megChannelIdx.empty());
        MNE_VERIFY(basis.matProjIn.size() == 0);
    }

    //=========================================================================
    // Projector is an idempotent projection: P^2 = P (rank ≤ N_in)
    //=========================================================================
    void projectorIdempotent()
    {
        Info info = makeSyntheticMegInfo(102);
        MaxwellFilter::Params p;
        p.iOrderIn = 8;
        p.iOrderOut = 3;
        MaxwellFilter::Basis basis = MaxwellFilter::computeBasis(info, p);

        MatrixXd P = basis.matProjIn;
        MatrixXd P2 = P * P;
        double maxErr = (P2 - P).cwiseAbs().maxCoeff();

        MNE_VERIFY2(maxErr < 1e-6,
                    std::format("P^2 != P: max error {}", maxErr));
    }

    //=========================================================================
    // SSS apply: output has correct dimensions, non-MEG channels unchanged
    //=========================================================================
    void apply_dimensionsAndNonMegPassthrough()
    {
        Info info = makeSyntheticMegInfo(102);
        // Add one EEG channel
        ChannelInfo eeg;
        eeg.kind = FIFFV_EEG_CH;
        eeg.unit = 107;
        info.chs.push_back(eeg);
        info.nchan = 103;

        MaxwellFilter::Basis basis = MaxwellFilter::computeBasis(info, MaxwellFilter::Params());

        MatrixXd data = MatrixXd::Random(103, 500);
        MatrixXd out = MaxwellFilter::apply(data, basis);

        MNE_COMPARE(out.rows(), data.rows());
        MNE_COMPARE(out.cols(), data.cols());

        // EEG channel (row 102) must be unchanged
        double diff = (out.row(102) - data.row(102)).cwiseAbs().maxCoeff();
        MNE_VERIFY2(diff == 0.0, "Non-MEG channel was modified by MaxwellFilter::apply");
    }

    //=========================================================================
    // SSS suppresses a simulated external dipole field
    //=========================================================================
    void apply_suppressesExternalField()
    {
        // Build 102-sensor array
        Info info = makeSyntheticMegInfo(102);
        MaxwellFilter::Params p;
        p.iOrderIn = 8;
        p.iOrderOut = 3;
        MaxwellFilter::Basis basis = MaxwellFilter::computeBasis(info, p);

        const int nSamp = 200;
        MatrixXd data(102, nSamp);

        // Simulate a simple external interference field: project a random
        // signal through the first column of S_out.
        VectorXd externalPattern = basis.matSout.col(0);
        RowVectorXd externalSignal = RowVectorXd::Random(nSamp);
        for (int i = 0; i < 102; ++i) {
            data.row(i) = externalPattern(i) * externalSignal;
        }

        MatrixXd cleaned = MaxwellFilter::apply(data, basis);

        // External interference should be strongly suppressed.
        double normIn = data.norm();
        double normOut = cleaned.norm();
        MNE_VERIFY2(normIn > 1e-30, "Input signal is zero");
        MNE_VERIFY2(normOut < normIn * 0.1,
                    std::format("SSS did not sufficiently suppress the external field: ratio = {}", normOut / normIn));

        // The closed-form field of a dipole inside the array must pass unchanged
        const Vector3d dipolePos(0.01, -0.01, 0.06);
        const Vector3d moment(1e-9, 2e-9, 0.0);
        VectorXd brain(102);
        for (int i = 0; i < 102; ++i) {
            const Vector3d r = info.chs[i].chpos.r0.cast<double>() - dipolePos;
            const double d = r.norm();
            brain(i) = info.chs[i].chpos.ez.cast<double>().dot((3.0 * r * r.dot(moment) / (d * d) - moment) / (d * d * d));
        }
        const double brainError = (MaxwellFilter::apply(brain, basis) - brain).norm() / brain.norm();
        MNE_VERIFY2(brainError < 0.01, std::format("SSS distorted an internal dipole field: relative error {}", brainError));
    }

    //=========================================================================
    // applyTemporal: returns same dimensions
    //=========================================================================
    void applyTemporal_dimensions()
    {
        Info info = makeSyntheticMegInfo(102);
        MaxwellFilter::Basis basis = MaxwellFilter::computeBasis(info, MaxwellFilter::Params());

        MatrixXd data = MatrixXd::Random(102, 2000);
        MatrixXd out = MaxwellFilter::applyTemporal(data, basis, 500, 0.98);

        MNE_COMPARE(out.rows(), data.rows());
        MNE_COMPARE(out.cols(), data.cols());
    }
};

MNE_TEST_MAIN(TestDspMaxwellFilter, MNE_TEST(basisDimensions_standard), MNE_TEST(basisDimensions_reducedOrder), MNE_TEST(basisEmpty_noMegChannels), MNE_TEST(projectorIdempotent), MNE_TEST(apply_dimensionsAndNonMegPassthrough), MNE_TEST(apply_suppressesExternalField), MNE_TEST(applyTemporal_dimensions))
