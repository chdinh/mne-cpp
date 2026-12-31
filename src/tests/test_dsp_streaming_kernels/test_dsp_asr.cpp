//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_asr.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Frozen EEG ASR: independent NumPy oracle, raw preservation and stream boundaries (T32.2).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/dsp/artifacts/asr_p.h>
#include <mne/math/matrix.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace
{
using mne::detail::ASR;
using mne::Matrix;
using mne::MatrixView;
using Status = ASR::Status;

MatrixView<const double> columns(const Matrix<double>& matrix, std::size_t first, std::size_t count)
{
    return MatrixView<const double>(matrix.data_handle() + first * matrix.extent(0), matrix.extent(0), count);
}

bool same(MatrixView<const double> a, MatrixView<const double> b)
{
    return a.extent(0) == b.extent(0) && a.extent(1) == b.extent(1) &&
        std::equal(a.data_handle(), a.data_handle() + a.size(), b.data_handle());
}

bool close_to(const Matrix<double>& a, const Matrix<double>& b)
{
    return (a - b).norm() <= 1e-12 * std::min(a.norm(), b.norm());
}

// 256 Hz, integer cycles per 64 samples. In microvolts the three clean channels have covariance
// [[1.25, 2, 0], [2, 4, 0], [0, 0, .5625]] regardless of the phase of each source.
double tone(int i, int hz, double phase)
{
    return std::numbers::sqrt2 * std::sin(2.0 * std::numbers::pi * hz * i / 256.0 + phase);
}

Matrix<double> eeg(int samples, double phase)
{
    Matrix<double> data(3, samples);
    for (int i = 0; i < samples; ++i) {
        const double shared = tone(i, 8, phase);
        data[0, i] = shared + 0.5 * tone(i, 12, phase);
        data[1, i] = 2.0 * shared;
        data[2, i] = 0.75 * tone(i, 20, phase);
    }
    return 1e-6 * data;
}

Matrix<double> identity_calibration(std::size_t samples = 4)
{
    Matrix<double> clean(3, samples);
    for (std::size_t j = 0; j < samples; ++j) {
        clean[0, j] = j % 2 ? -1 : 1;
        clean[1, j] = j % 4 >= 2 ? -1 : 1;
        clean[2, j] = clean[0, j] * clean[1, j];
    }
    return clean;
}
} // namespace

class TestASR
{
public:
    void injectedBurst()
    {
        const Matrix<double> calibration = eeg(256, 0.0);
        const Matrix<double> clean = eeg(192, 0.7);
        Matrix<double> burst(3, 64), carrier(1, 64), reference(3, 64);
        Matrix<double> input = clean;
        for (int j = 0; j < 64; ++j) {
            carrier[0, j] = burst[0, j] = 20e-6 * tone(j, 36, 0.3);
            input[0, j + 64] += burst[0, j];
            for (int row = 0; row < 3; ++row) {
                reference[row, j] = clean[row, j + 64];
            }
        }
        const Matrix<double> original = input;
        ASR asr(calibration, 64, 4.0);
        const auto windows = asr.process(256, input);
        MNE_VERIFY(same(input, original));
        MNE_COMPARE(windows.size(), 3u);
        for (int i = 0; i < 3; ++i) {
            MNE_COMPARE(windows[i].first, 256 + 64 * i);
            MNE_VERIFY(same(windows[i].raw, columns(original, 64 * i, 64)));
            if (i != 1) {
                MNE_COMPARE(windows[i].status, Status::WithinThreshold);
                MNE_VERIFY(!windows[i].reconstruction);
                MNE_VERIFY(same(windows[i].raw, columns(clean, 64 * i, 64)));
            }
        }
        const auto& affected = windows[1];
        MNE_COMPARE(affected.status, Status::Reconstructed);
        MNE_COMPARE(affected.rejected, 1);
        MNE_VERIFY(affected.reconstruction);
        // Independent mixing-matrix oracle (NumPy 2.5.5, C given above, in microvolts squared):
        // d,U = np.linalg.eigh(C); M = (U*np.sqrt(d)) @ U.T
        // s,V = np.linalg.eigh(C + np.diag([400.,0.,0.]))
        // V = V[:,s <= 16*np.diag(V.T @ C @ V)]
        // R = M @ np.linalg.pinv(V.T @ M) @ V.T
        Matrix<double> oracle(3, 3);
        oracle[0, 0] = -0.00252199903127954;
        oracle[0, 1] = 0.5009447545550906;
        oracle[1, 0] = -0.00504718232380505;
        oracle[1, 1] = 1.00252199903128;
        oracle[2, 2] = 1;
        const auto& estimate = *affected.reconstruction;
        MNE_VERIFY(close_to(estimate, oracle * affected.raw));
        // Separate the injected waveform by temporal orthogonality, including leakage into other channels.
        carrier /= carrier.norm();
        const auto residual = (estimate * carrier.T()) * carrier;
        const double distortion = (estimate - residual - reference).norm() / reference.norm();
        MNE_VERIFY(std::abs(residual.norm() / burst.norm() - 0.005642209542679631) < 1e-12);
        MNE_VERIFY(std::abs(distortion - 0.20791617756890948) < 1e-12);
        MNE_VERIFY(std::abs((estimate - reference).norm() / reference.norm() - 0.21311945042181574) < 1e-12);

        // No estimate before the 64th sample (63 samples = 246.09375 ms worst-case). Replay a checkpoint
        // mid-burst, first sample-by-sample and then in one block crossing the window boundary.
        MNE_VERIFY(!asr.reset());
        MNE_VERIFY(asr.process(320, columns(affected.raw, 0, 17)).empty());
        auto replay = asr;
        for (int i = 17; i < 63; ++i) {
            MNE_VERIFY(asr.process(320 + i, columns(affected.raw, i, 1)).empty());
        }
        const auto last = asr.process(383, columns(affected.raw, 63, 1));
        const auto split = replay.process(337, columns(input, 81, 111));
        MNE_COMPARE(last.size(), 1u);
        MNE_COMPARE(split.size(), 2u);
        MNE_COMPARE(last[0].first, 320);
        MNE_COMPARE(split[1].first, 384);
        MNE_VERIFY(last[0].reconstruction && split[0].reconstruction);
        MNE_VERIFY(same(*last[0].reconstruction, estimate));
        MNE_VERIFY(same(*split[0].reconstruction, estimate));
        MNE_VERIFY(same(split[1].raw, windows[2].raw));
    }

    void correlatedBursts()
    {
        // Rows 1..7 of a Sylvester-Hadamard matrix are zero-mean and mutually orthogonal.
        // Generate five correlated channels plus two independent, non-axis-aligned artifacts.
        constexpr double mixing[5][5]{{4, 1, 0, 1, -1}, {1, 3, 1, 0, 1}, {0, 2, 4, 0, 1}, {1, -1, 0, 3, -1}, {-1, 0, 1, 2, 4}};
        constexpr double artifacts[5][2]{{55, -5}, {30, -15}, {5, -40}, {0, 10}, {-5, 15}};
        constexpr std::array offset{0.25, -5.0, 0.5, 1.0, 3.0};
        Matrix<double> clean(5, 32), burst(5, 32), dc(5, 32), carriers(2, 32);
        for (unsigned j = 0; j < 32; ++j) {
            const auto wave = [j](unsigned k) {
                return std::popcount(j & k) % 2 ? -1.0 : 1.0;
            };
            carriers[0, j] = wave(6);
            carriers[1, j] = wave(7);
            for (int row = 0; row < 5; ++row) {
                for (unsigned k = 0; k < 5; ++k) {
                    clean[row, j] += 1e-6 * mixing[row][k] * wave(k + 1);
                }
                burst[row, j] = 1e-6 * (artifacts[row][0] * wave(6) + artifacts[row][1] * wave(7));
                dc[row, j] = 1e-6 * offset[row];
            }
        }
        // NumPy 2.5.5 oracle, A = mixing, B = artifacts.
        // C = A @ A.T; d, U = np.linalg.eigh(C); M = (U * np.sqrt(d)) @ U.T
        // s, V = np.linalg.eigh(C + B @ B.T); V = V[:, s <= 16 * np.diag(V.T @ C @ V)]
        // R = M @ np.linalg.pinv(V.T @ M) @ V.T
        constexpr double oracle[5][5]{{-0.13562550957986436, 0.1900293011977883, 0.030020130830158972, 0.7829807429121477, -0.3030382265236728},
                                      {-0.6365722376206966, 1.2085074713690334, -0.2695723119418947, 0.45966650671453163, -0.021909885452351622},
                                      {-0.160979823959718, 0.35235889246291324, 0.09040653169155861, 0.17725921864318062, 0.4291477086055551},
                                      {0.012502568539866496, -0.08500826421485788, 0.23251477221725295, 0.974494925504482, -0.11695422626037677},
                                      {0.12542657213606512, -0.13903284094656507, 0.3281775428354485, -0.11051640190708464, 0.8622165810147908}};
        Matrix<double> reconstruction(5, 5);
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                reconstruction[i, j] = oracle[i][j];
            }
        }
        const auto calibration = clean + dc;
        const auto input = calibration + burst;
        const auto expected = dc + reconstruction * (clean + burst);
        constexpr auto first = std::numeric_limits<std::int64_t>::max() - 31;
        for (std::size_t split = 1; split < 32; ++split) {
            ASR model(calibration, 32, 4);
            MNE_VERIFY(model.process(first, columns(input, 0, split)).empty());
            const auto results = model.process(first + static_cast<std::int64_t>(split), columns(input, split, 32 - split));
            MNE_COMPARE(results.size(), 1u);
            const auto& window = results[0];
            MNE_COMPARE(window.first, first);
            MNE_COMPARE(window.rejected, 2);
            MNE_VERIFY(window.reconstruction && same(window.raw, input));
            MNE_VERIFY(close_to(*window.reconstruction, expected));
            const auto estimate = *window.reconstruction - dc;
            const auto residual = (estimate * carriers.T()) * carriers / 32.0;
            MNE_VERIFY(std::abs(residual.norm() / burst.norm() - 0.0038812434996840697) < 1e-12);
            MNE_VERIFY(std::abs((estimate - residual - clean).norm() / clean.norm() - 0.6282589639135875) < 1e-12);
            MNE_VERIFY(!model.reset());
        }
    }

    void spanningStep()
    {
        // A unipolar step across a window boundary is orthogonal in time to each four-sample cycle.
        // Each second moment is I + (25/2) a a^T. Centering per window would miss it at cutoff 3.
        const auto clean = identity_calibration(16);
        Matrix<double> axis(3, 1);
        axis[0, 0] = axis[2, 0] = 2.0 / 3.0;
        axis[1, 0] = -1.0 / 3.0;
        auto input = clean;
        for (int j = 4; j < 12; ++j) {
            for (int row = 0; row < 3; ++row) {
                input[row, j] += 5.0 * axis[row, 0];
            }
        }
        ASR asr(clean, 8, 3.0);
        const auto windows = asr.process(16, input);
        MNE_COMPARE(windows.size(), 2u);
        const auto cycle = identity_calibration(8);
        const auto expected = cycle - axis * (axis.T() * cycle);
        for (const auto& window : windows) {
            MNE_COMPARE(window.rejected, 1);
            MNE_VERIFY(window.reconstruction);
            MNE_VERIFY(close_to(*window.reconstruction, expected));
        }
    }

    void thresholdAndRank()
    {
        const auto clean = identity_calibration();
        constexpr std::array offset{7.0, 3.0, -2.0};
        Matrix<double> calibration(3, 4), input(3, 4), expected(3, 4), saturated(3, 4);
        for (int row = 0; row < 3; ++row) {
            for (int j = 0; j < 4; ++j) {
                calibration[row, j] = clean[row, j] + offset[row];
                input[row, j] = clean[row, j] * (4 << row) + offset[row];
                expected[row, j] = row == 0 ? input[row, j] : offset[row];
                saturated[row, j] = 10.0 * clean[row, j] + offset[row];
            }
        }
        ASR asr(calibration, 4, 4.0);
        const auto partial = asr.process(0, input);
        MNE_COMPARE(partial.size(), 1u);
        MNE_COMPARE(partial[0].rejected, 2);
        MNE_VERIFY(partial[0].reconstruction);
        MNE_VERIFY(same(*partial[0].reconstruction, expected));
        const auto all = asr.process(4, saturated);
        MNE_COMPARE(all.size(), 1u);
        MNE_COMPARE(all[0].status, Status::NoRetainedDirection);
        MNE_VERIFY(!all[0].reconstruction);
        MNE_VERIFY(same(all[0].raw, saturated));
    }

    void discontinuities()
    {
        const Matrix<double> clean = identity_calibration();
        ASR asr(clean, 4, 3.0);
        MNE_VERIFY(asr.process(10, columns(clean, 0, 2)).empty());
        const auto gap = asr.process(20, columns(clean, 0, 3));
        MNE_COMPARE(gap.size(), 2u);
        MNE_COMPARE(gap[0].first, 10);
        MNE_COMPARE(gap[0].status, Status::Incomplete);
        MNE_VERIFY(same(gap[0].raw, columns(clean, 0, 2)));
        MNE_COMPARE(gap[1].status, Status::Gap);
        MNE_COMPARE(gap[1].first, 20);
        MNE_COMPARE(gap[1].raw.extent(1), 0);
        Matrix<double> block(3, 6);
        std::copy_n(clean.data_handle(), 3, block.data_handle());
        std::copy_n(clean.data_handle(), clean.size(), block.data_handle() + 3);
        std::copy_n(clean.data_handle() + 3, 3, block.data_handle() + 15);
        block[1, 0] = std::numeric_limits<double>::quiet_NaN();
        const auto restart = asr.process(23, block);
        MNE_COMPARE(restart.size(), 3u);
        MNE_COMPARE(restart[0].status, Status::Incomplete);
        MNE_VERIFY(same(restart[0].raw, columns(clean, 0, 3)));
        MNE_COMPARE(restart[1].status, Status::InvalidSample);
        MNE_COMPARE(restart[1].first, 23);
        MNE_VERIFY(std::isnan(restart[1].raw[1, 0]));
        MNE_COMPARE(restart[2].first, 24);
        MNE_COMPARE(restart[2].status, Status::WithinThreshold);
        MNE_VERIFY(same(restart[2].raw, clean));
        const auto tail = asr.reset();
        MNE_VERIFY(tail && tail->first == 28 && same(tail->raw, columns(clean, 1, 1)));
        MNE_VERIFY(!asr.reset());
    }

    void invalidInputs()
    {
        const Matrix<double> clean = identity_calibration();
        const double inf = std::numeric_limits<double>::infinity();
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, ASR(clean, 4, inf));
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, ASR(clean, 4, 1.0));
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, ASR(clean, 1, 4.0));
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, ASR(columns(clean, 0, 3), 4, 4.0));
        Matrix<double> bad = clean;
        for (int j = 0; j < 4; ++j) {
            bad[1, j] = bad[0, j];
        }
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, ASR(bad, 4, 4.0));
        bad[1, 0] = inf;
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, ASR(bad, 4, 4.0));
        ASR asr(clean, 4, 4.0);
        MNE_VERIFY(asr.process(0, columns(clean, 0, 1)).empty());
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, (void)asr.process(0, clean));
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, (void)asr.process(1, MatrixView<const double>(clean.data_handle(), 2, 4)));
        constexpr auto end = std::numeric_limits<std::int64_t>::max();
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, (void)asr.process(end - 2, clean));
        const auto intact = asr.process(1, columns(clean, 1, 3));
        MNE_COMPARE(intact.size(), 1u);
        MNE_VERIFY(same(intact[0].raw, clean));
        const auto huge = 1e200 * clean;
        const auto overflow = asr.process(end - 3, huge);
        MNE_COMPARE(overflow.size(), 2u);
        MNE_COMPARE(overflow[0].status, Status::Gap);
        MNE_COMPARE(overflow[1].status, Status::NumericalFailure);
        MNE_VERIFY(!overflow[1].reconstruction);
        MNE_VERIFY(same(overflow[1].raw, huge));
    }
};

MNE_TEST_MAIN(TestASR, MNE_TEST(injectedBurst), MNE_TEST(correlatedBursts), MNE_TEST(spanningStep), MNE_TEST(thresholdAndRank), MNE_TEST(discontinuities), MNE_TEST(invalidInputs))
