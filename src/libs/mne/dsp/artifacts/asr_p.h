//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     asr_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Private, opt-in windowed artifact subspace reconstruction for EEG (T32.2).
 */

#ifndef DSP_ASR_P_H
#define DSP_ASR_P_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/math/linalg_kernels.h>
#include <mne/math/matrix.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mne::detail
{

/**
 * Frozen, rectangular-window ASR. Construct explicitly on a worker, never on the acquisition callback:
 * processing allocates and diagonalizes a channel matrix per window. Archive the original input directly;
 * a reconstruction is a separate, optional estimate, not a replacement for the recording. Copy the instance
 * to checkpoint the calibration, sample clock and pending samples for deterministic replay.
 *
 * In each non-overlapping window, take the principal axes of the second moment about the calibration
 * mean. Reject an axis v only if its RMS exceeds cutoff times sqrt(v^T C v), then predict the complete
 * signal from the retained projections using calibration covariance C. If no axis survives, return raw
 * only with NoRetainedDirection. WithinThreshold likewise returns raw only, not a quality guarantee.
 *
 * This variant uses a reviewed clean run rather than robust automatic calibration, an RMS ratio rather
 * than a fitted burst distribution, and no spectral weighting or cross-fade. Short bursts can be
 * diluted, boundaries can introduce steps and genuine activity in rejected directions can be lost. It is
 * not a reproduction of any specific ASR toolbox. Record the clean run, settings and version with results.
 * @since 3.0.0
 */
class ASR
{
public:
    static constexpr int version = 1;

    enum class Status
    {
        WithinThreshold,
        Reconstructed,
        NoRetainedDirection,
        NumericalFailure,
        Incomplete,
        Gap,
        InvalidSample
    };

    /** A Gap marks the first sample after a jump and carries no data. @since 3.0.0 */
    struct Result
    {
        std::int64_t first;
        Status status;
        Matrix<double> raw;
        std::size_t rejected = 0;
        std::optional<Matrix<double>> reconstruction = {}; /**< Present only for Reconstructed. */
    };

    /**
     * Fit the channel mean and population covariance C once on finite, contiguous, artifact-free EEG
     * (2–64 independent channels x samples). Use identical channel order, reference, units, filtering and
     * sample rate throughout. Reduce rank before fitting, e.g. for average-referenced EEG. Require at least
     * one window and more observations than channels; use a much longer representative baseline in practice.
     *
     * Choose the window (2–4096 samples) for the latency budget and cutoff > 1 on calibration data only.
     * For example, 64 at 256 Hz with cutoff 4 tests a quarter-second RMS against four times baseline RMS
     * in the same spatial direction; this is not a universal EEG threshold. Larger cutoffs reject less.
     * @since 3.0.0
     */
    ASR(MatrixView<const double> clean, int window, double cutoff)
    : m_dCutoff(cutoff)
    {
        const auto channels = clean.extent(0);
        const auto samples = clean.extent(1);
        if (channels < 2 || channels > 64 || window < 2 || window > 4096 || samples < static_cast<std::size_t>(window) ||
            samples <= channels || !std::isfinite(cutoff) || cutoff <= 1.0) {
            throw std::invalid_argument("Invalid ASR calibration or settings");
        }
        m_vecMean = Vector<double>(channels);
        for (std::size_t i = 0; i < samples; ++i) {
            for (std::size_t row = 0; row < channels; ++row) {
                m_vecMean[row] += clean[row, i];
            }
        }
        for (double& value : m_vecMean.view()) {
            value /= static_cast<double>(samples);
        }
        m_matCov = calibrationCovariance(centered(clean));
        if (!finite(m_matCov)) {
            throw std::invalid_argument("Non-finite ASR covariance");
        }
        Vector<double> values(channels);
        Matrix<double> vectors(channels, channels);
        if (!linalg::eigh(m_matCov.view(), values.view(), vectors.view()) || values[0] <= 1e-8 * values[channels - 1]) {
            throw std::invalid_argument("ASR needs full-rank calibration with condition number below 1e8");
        }
        m_matWindow = Matrix<double>(channels, static_cast<std::size_t>(window));
    }

    /**
     * Consume chronological blocks with nonnegative absolute sample numbers. A full W-sample window is
     * available at first + W - 1 (delay W - 1 down to 0 samples, excluding transport and computation).
     * Gaps and non-finite samples flush partial data raw and restart accumulation, never the frozen model.
     * Overlapping blocks or malformed input throw without advancing the stream. Call reset() at end of run.
     * @since 3.0.0
     */
    [[nodiscard]] std::vector<Result> process(std::int64_t first, MatrixView<const double> block)
    {
        const auto channels = block.extent(0);
        const auto samples = block.extent(1);
        if (channels != m_matWindow.extent(0) || first < 0 ||
            (samples > 0 && (first <= m_iLast || samples - 1 > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max() - first)))) {
            throw std::invalid_argument("Invalid ASR block or sample number");
        }
        std::vector<Result> results;
        if (samples > 0 && m_iLast >= 0 && first - 1 != m_iLast) {
            if (auto tail = reset()) {
                results.push_back(std::move(*tail));
            }
            results.push_back({first, Status::Gap, Matrix<double>(channels, 0)});
        }
        for (std::size_t i = 0; i < samples; ++i) {
            const auto sample = first + static_cast<std::int64_t>(i);
            const auto* column = block.data_handle() + i * channels;
            if (!finite(MatrixView<const double>(column, channels, 1))) {
                if (auto tail = reset()) {
                    results.push_back(std::move(*tail));
                }
                Matrix<double> raw(channels, 1);
                std::copy_n(column, channels, raw.data_handle());
                results.push_back({sample, Status::InvalidSample, std::move(raw)});
            } else {
                std::copy_n(column, channels, m_matWindow.data_handle() + m_iUsed * channels);
                if (++m_iUsed == m_matWindow.extent(1)) {
                    results.push_back(evaluate(sample - static_cast<std::int64_t>(m_iUsed - 1)));
                    m_iUsed = 0;
                }
            }
            m_iLast = sample;
        }
        return results;
    }

    /** Return any incomplete window unchanged and clear the clock; retain calibration. @since 3.0.0 */
    [[nodiscard]] std::optional<Result> reset()
    {
        std::optional<Result> tail;
        if (m_iUsed > 0) {
            Matrix<double> raw(m_matWindow.extent(0), m_iUsed);
            std::copy_n(m_matWindow.data_handle(), raw.size(), raw.data_handle());
            tail = Result{m_iLast - static_cast<std::int64_t>(m_iUsed - 1), Status::Incomplete, std::move(raw)};
        }
        m_iLast = -1;
        m_iUsed = 0;
        return tail;
    }

private:
    static bool finite(MatrixView<const double> input)
    {
        return std::ranges::all_of(std::span(input.data_handle(), input.size()), [](double value) { return std::isfinite(value); });
    }

    Matrix<double> centered(MatrixView<const double> data) const
    {
        Matrix<double> signal(data.extent(0), data.extent(1));
        for (std::size_t i = 0; i < data.extent(1); ++i) {
            for (std::size_t row = 0; row < data.extent(0); ++row) {
                signal[row, i] = data[row, i] - m_vecMean[row];
            }
        }
        return signal;
    }

    static Matrix<double> calibrationCovariance(const Matrix<double>& signal)
    {
        // Exploit symmetry without making a second copy of the complete calibration.
        const auto channels = signal.extent(0);
        Matrix<double> moment(channels, channels);
        if (!linalg::symmetric_matrix_rank_k_update(1.0 / static_cast<double>(signal.extent(1)), signal.view(), moment.view(), linalg::lower_triangle)) {
            throw std::logic_error("Invalid ASR second moment shape");
        }
        for (std::size_t j = 0; j < channels; ++j) {
            for (std::size_t i = j + 1; i < channels; ++i) {
                moment[j, i] = moment[i, j];
            }
        }
        return moment;
    }

    Result evaluate(std::int64_t first) const
    {
        Result result{first, Status::NumericalFailure, m_matWindow};
        // Keep offsets relative to calibration: subtracting each window's mean would hide sustained steps.
        const auto signal = centered(m_matWindow);
        // The worker window is bounded, so use the dense product here.
        const auto moment = signal * signal.T() / static_cast<double>(signal.extent(1));
        if (!finite(moment)) {
            return result;
        }
        const auto channels = signal.extent(0);
        Vector<double> values(channels);
        Matrix<double> vectors(channels, channels);
        if (!linalg::eigh(moment.view(), values.view(), vectors.view())) {
            return result;
        }
        const auto projectedCov = m_matCov * vectors;
        std::array<std::size_t, 64> kept{};
        std::size_t count = 0;
        for (std::size_t i = 0; i < channels; ++i) {
            const VectorView<const double> direction(vectors.data_handle() + i * channels, channels);
            const VectorView<const double> projected(projectedCov.data_handle() + i * channels, channels);
            const double baseline = linalg::dot(direction, projected);
            if (!std::isfinite(baseline) || baseline <= 0.0) {
                return result;
            }
            if (std::sqrt(std::max(0.0, values[i])) <= m_dCutoff * std::sqrt(baseline)) {
                kept[count++] = i;
            }
        }
        result.rejected = channels - count;
        if (count == channels || count == 0) {
            result.status = count == 0 ? Status::NoRetainedDirection : Status::WithinThreshold;
            return result;
        }
        // For calibration mixing M M^T = C and retained axes V, ASR's M (V^T M)^+ V^T equals
        // C V (V^T C V)^-1 V^T. Solve the positive definite system, not an orthogonal zeroing of bad PCs.
        Matrix<double> axesT(count, channels), cross(channels, count);
        for (std::size_t j = 0; j < count; ++j) {
            for (std::size_t i = 0; i < channels; ++i) {
                axesT[j, i] = vectors[i, kept[j]];
                cross[i, j] = projectedCov[i, kept[j]];
            }
        }
        const auto gram = axesT * cross;
        Matrix<double> lower(count, count);
        if (!linalg::cholesky(gram.view(), lower.view())) {
            return result;
        }
        // For Gram = L L^T, whiten each side separately with L, then multiply.
        const auto solve = [&lower](const Matrix<double>& rhs, Matrix<double>& solution) {
            return linalg::triangular_matrix_matrix_left_solve(lower.view(), linalg::lower_triangle, linalg::explicit_diagonal,
                                                               rhs.view(), solution.view());
        };
        Matrix<double> mixing(count, channels), projected(count, signal.extent(1));
        if (!solve(cross.T(), mixing) || !solve(axesT * signal, projected)) {
            return result;
        }
        auto estimate = mixing.T() * projected;
        for (std::size_t j = 0; j < estimate.extent(1); ++j) {
            for (std::size_t i = 0; i < channels; ++i) {
                estimate[i, j] += m_vecMean[i];
            }
        }
        if (finite(estimate)) {
            result.status = Status::Reconstructed;
            result.reconstruction = std::move(estimate);
        }
        return result;
    }

    double m_dCutoff;
    Vector<double> m_vecMean;
    Matrix<double> m_matCov;
    Matrix<double> m_matWindow;
    std::size_t m_iUsed = 0;
    std::int64_t m_iLast = -1;
};

} // namespace mne::detail

#endif // DSP_ASR_P_H
