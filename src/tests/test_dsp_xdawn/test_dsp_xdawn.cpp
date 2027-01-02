//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_xdawn.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.1.0
 * @date     March, 2026
 * @brief    Unit tests for xDAWN spatial filtering.
 */


#include "../common/mne_test.h"
#include <mne/core/epochs.h>
#include <mne/dsp/xdawn.h>

#include <array>
#include <algorithm>
#include <limits>
#include <span>

#include <random>
#include <format>
#include <vector>
#include <cmath>

using namespace mne;

namespace
{

struct SyntheticXdawnData
{
    std::vector<EpochData> epochs;
};

SyntheticXdawnData make_synthetic_epochs()
{
    const int nEpochs = 40;
    const int nCh = 6;
    const int nSamp = 160;
    const int targetEvent = 1;

    std::mt19937 rng(42);
    std::normal_distribution<double> noiseDist(0.0, 0.8);

    constexpr std::array spatialPattern{2.2, -1.3, 0.8, 0.0, 0.4, -0.2};
    SyntheticXdawnData out;
    out.epochs.reserve(nEpochs);

    for (int i = 0; i < nEpochs; ++i) {
        EpochData ep;
        ep.event = (i < nEpochs / 2) ? targetEvent : 2;
        ep.tmin = -0.1f;
        ep.tmax = 0.5f;
        ep.bReject = false;
        ep.data = mne::Matrix<double>(nCh, nSamp);

        for (int ch = 0; ch < nCh; ++ch) {
            for (int t = 0; t < nSamp; ++t) {
                const double x = (static_cast<double>(t) - 70.) / 10.;
                ep.data[ch, t] = noiseDist(rng) + (ep.event == targetEvent ? spatialPattern[ch] * std::exp(-0.5 * x * x) : 0.0);
            }
        }

        out.epochs.push_back(ep);
    }

    return out;
}

MatrixView<const double> samples_of(const EpochData& epoch)
{
    return MatrixView<const double>{epoch.data.data_handle(), static_cast<std::size_t>(static_cast<Eigen::Index>(epoch.data.extent(0))), static_cast<std::size_t>(static_cast<Eigen::Index>(epoch.data.extent(1)))};
}

double rayleigh_quotient(const Xdawn& model, std::size_t component)
{
    double signal = 0.0, noise = 0.0;
    for (std::size_t i = 0; i < model.matFilters.extent(0); ++i) {
        for (std::size_t j = 0; j < model.matFilters.extent(0); ++j) {
            const double weights = model.matFilters[i, component] * model.matFilters[j, component];
            signal += weights * model.matSignalCov[i, j];
            noise += weights * model.matNoiseCov[i, j];
        }
    }
    return signal / noise;
}

} // anonymous namespace

class TestDspXdawn
{
public:
    void fit_resultDimensions()
    {
        SyntheticXdawnData synth = make_synthetic_epochs();
        Xdawn res = Xdawn::fit(synth.epochs, 1, 3);

        MNE_VERIFY(res.bValid);
        MNE_COMPARE(res.matFilters.extent(0), 6);
        MNE_COMPARE(res.matFilters.extent(1), 3);
        MNE_COMPARE(res.matPatterns.extent(0), 6);
        MNE_COMPARE(res.matPatterns.extent(1), 3);
        MNE_COMPARE(res.matTargetEvoked.extent(0), 6);
        MNE_COMPARE(res.matTargetEvoked.extent(1), 160);
    }

    void apply_componentDimensions()
    {
        SyntheticXdawnData synth = make_synthetic_epochs();
        Xdawn res = Xdawn::fit(synth.epochs, 1, 4);
        const auto comp = res.apply(samples_of(synth.epochs.front()));

        MNE_COMPARE(comp.extent(0), 4);
        MNE_COMPARE(comp.extent(1), 160);
    }

    void firstComponent_maximizesGeneralizedSnr()
    {
        SyntheticXdawnData synth = make_synthetic_epochs();
        Xdawn res = Xdawn::fit(synth.epochs, 1, 4);
        MNE_VERIFY(res.bValid);

        const double firstScore = rayleigh_quotient(res, 0);
        const double secondScore = rayleigh_quotient(res, 1);
        double meanRawScore = 0.0;
        for (std::size_t ch = 0; ch < res.matFilters.extent(0); ++ch) {
            meanRawScore += res.matSignalCov[ch, ch] / res.matNoiseCov[ch, ch];
        }
        meanRawScore /= static_cast<double>(res.matFilters.extent(0));
        MNE_VERIFY2(firstScore >= secondScore,
                    std::format("First xDAWN filter score ({}) should be >= second filter score ({}).", firstScore, secondScore));
        MNE_VERIFY2(firstScore > meanRawScore,
                    std::format("First xDAWN filter score ({}) did not exceed mean raw-channel score ({}).", firstScore, meanRawScore));
    }

    void fit_missingTarget_returnsInvalid()
    {
        SyntheticXdawnData synth = make_synthetic_epochs();
        Xdawn res = Xdawn::fit(synth.epochs, 99, 2);

        MNE_VERIFY(!res.bValid);
        MNE_VERIFY(res.matFilters.size() == 0);

        // No epochs, only rejected ones, empty or mismatched epochs are refused too
        MNE_VERIFY(!Xdawn::fit({}, 1, 2).bValid);
        std::vector<EpochData> rejected = synth.epochs;
        for (EpochData& ep : rejected)
            ep.bReject = true;
        MNE_VERIFY(!Xdawn::fit(rejected, 1, 2).bValid);
        std::vector<EpochData> empty(1);
        MNE_VERIFY(!Xdawn::fit(empty, 0, 2).bValid);
        std::vector<EpochData> mismatched = synth.epochs;
        mismatched.back().data = mne::Matrix<double>(5, 160);
        MNE_VERIFY(!Xdawn::fit(mismatched, 1, 2).bValid);
        mismatched = synth.epochs;
        mismatched.back().tmin += 0.01;
        MNE_VERIFY(!Xdawn::fit(mismatched, 1, 2).bValid);
        mismatched.back().bUserReject = true;
        mismatched.back().data[0, 0] = std::numeric_limits<double>::quiet_NaN();
        const auto manuallyRejected = Xdawn::fit(mismatched, 1, 2);
        MNE_VERIFY(manuallyRejected.bValid);
        mismatched.pop_back();
        const auto reference = Xdawn::fit(mismatched, 1, 2);
        MNE_VERIFY((manuallyRejected.matNoiseCov - reference.matNoiseCov).norm() == 0.0);
        mismatched.back().data[0, 0] = std::numeric_limits<double>::quiet_NaN();
        MNE_VERIFY(!Xdawn::fit(mismatched, 1, 2).bValid);
        MNE_VERIFY(!Xdawn::fit(synth.epochs, 1, 2, -1.0).bValid);
        MNE_VERIFY(!Xdawn::fit(synth.epochs, 1, 2, std::numeric_limits<double>::infinity()).bValid);

        const auto epoch = samples_of(synth.epochs.front());
        const auto unchanged = res.denoise(epoch);
        MNE_COMPARE(unchanged.size(), epoch.size());
        MNE_VERIFY(std::equal(unchanged.data_handle(), unchanged.data_handle() + unchanged.size(), epoch.data_handle()));
        MNE_COMPARE(res.apply(epoch).size(), std::size_t{0});
        const auto fitted = Xdawn::fit(synth.epochs, 1, 2);
        MNE_VERIFY(fitted.bValid);
        const Matrix<double> fewer(epoch.extent(0) - 1, epoch.extent(1));
        MNE_COMPARE(fitted.apply(fewer).size(), std::size_t{0});
        MNE_COMPARE(fitted.denoise(fewer).size(), std::size_t{0});
        MNE_VERIFY((fitted.denoise(epoch, 0) - fitted.denoise(epoch, 99)).norm() == 0.0);
        const auto clean = fitted.denoiseEpochs(synth.epochs, 1);
        MNE_COMPARE(clean.size(), synth.epochs.size());
        const auto expected = fitted.denoise(epoch, 1);
        MNE_VERIFY(std::equal(expected.data_handle(), expected.data_handle() + expected.size(), clean.front().data.data_handle()));
        MNE_COMPARE(clean.front().tmin, synth.epochs.front().tmin);
        MNE_COMPARE(clean.front().event, synth.epochs.front().event);
    }

    void fitPhysicalUnits()
    {
        // Target a=(1,2), residual covariance B=diag(4,1), hence the leading eigenpair
        // is (a^T B^-1 a, B^-1 a / sqrt(a^T B^-1 a)). No sign convention is required.
        constexpr std::array events{5, 5};
        for (const double scale : {1., 1e-6, 1e-12, 1e-15}) {
            Matrix<double> first(2, 4), second(2, 4);
            for (std::size_t t = 0; t < 4; ++t) {
                const double signal = t % 2 ? 1. : -1.;
                const double noise0 = t < 2 ? 2. : -2.;
                const double noise1 = signal * noise0 / 2;
                first[0, t] = scale * (signal + noise0);
                first[1, t] = scale * (2 * signal + noise1);
                second[0, t] = scale * (signal - noise0);
                second[1, t] = scale * (2 * signal - noise1);
            }
            const std::array<MatrixView<const double>, 2> views{first, second};
            const auto model = Xdawn::fit(views, events, 5, 1, 0.);
            MNE_VERIFY(model.bValid);
            const double sign = std::copysign(1., model.matFilters[0, 0]);
            const double root = std::sqrt(17.);
            MNE_VERIFY(std::abs(model.vecEigenvalues[0] - 17. / 4.) < 1e-12);
            MNE_VERIFY(std::abs(model.matFilters[0, 0] * scale - sign / (2 * root)) < 1e-12);
            MNE_VERIFY(std::abs(model.matFilters[1, 0] * scale - 4 * sign / root) < 1e-12);
            MNE_VERIFY(std::abs(model.matPatterns[0, 0] / scale - 2 * sign / root) < 1e-12);
            MNE_VERIFY(std::abs(model.matPatterns[1, 0] / scale - 4 * sign / root) < 1e-12);
            const auto clean = model.denoise(model.matTargetEvoked);
            MNE_VERIFY((clean - model.matTargetEvoked).norm() < 1e-12 * model.matTargetEvoked.norm());
            MNE_VERIFY(!Xdawn::fit(views, std::span(events).first(1), 5).bValid);
            MNE_VERIFY(!Xdawn::fit(std::span(views).first(1), std::span(events).first(1), 5).bValid);
        }
    }
};

MNE_TEST_MAIN(TestDspXdawn, MNE_TEST(fitPhysicalUnits), MNE_TEST(fit_resultDimensions), MNE_TEST(apply_componentDimensions), MNE_TEST(firstComponent_maximizesGeneralizedSnr), MNE_TEST(fit_missingTarget_returnsInvalid))
