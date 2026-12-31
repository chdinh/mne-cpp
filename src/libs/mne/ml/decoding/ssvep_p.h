//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     ssvep_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Offline canonical correlations for one SSVEP analysis window.
 */

#ifndef ML_DECODING_SSVEP_P_H
#define ML_DECODING_SSVEP_P_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/error.h>
#include <mne/math/linalg_kernels.h>
#include <mne/math/matrix.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <set>
#include <span>
#include <vector>

namespace mne::detail
{
/** One non-overlapping trial on the original sensor clock. A missing target means no control. @since 3.0.0 */
struct SSVEPTrial
{
    std::uint32_t id;
    std::int64_t begin;
    std::int64_t end;
    std::optional<std::size_t> target;
    bool heldOut;
};

/** Check the entire support, including latency, before looking at any scores. @since 3.0.0 */
[[nodiscard]] inline Expected<void> validate_ssvep_trials(std::span<const SSVEPTrial> trials, std::size_t classes,
                                                          std::size_t latency, std::span<const std::size_t> durations)
{
    if (classes < 2 || classes > 64 || durations.empty() || durations.size() > 32 || durations.front() < 2 || durations.back() > 16384 ||
        !std::ranges::is_sorted(durations) || std::ranges::adjacent_find(durations) != durations.end() || latency > 16384 - durations.back()) {
        return fail(ErrorCode::InvalidArgument, "Use 2–64 targets and 1–32 increasing sample lengths of at least two samples, fitting within 16384 samples after latency.");
    }
    std::vector<std::size_t> counts(2 * (classes + 1));
    std::set<std::uint32_t> ids;
    std::int64_t end = 0;
    for (const auto& trial : trials) {
        if (trial.begin < end || trial.end <= trial.begin || trial.end - trial.begin < static_cast<std::int64_t>(latency + durations.back()) ||
            !ids.insert(trial.id).second || (trial.target && *trial.target >= classes)) {
            return fail(ErrorCode::InvalidArgument, "Check trial {}. Use unique IDs, ordered nonoverlapping blocks covering latency and all windows, and known target frequencies.", trial.id);
        }
        end = trial.end;
        ++counts[(trial.heldOut ? classes + 1 : 0) + trial.target.value_or(classes)];
    }
    if (std::ranges::contains(counts, 0U)) {
        return fail(ErrorCode::InvalidArgument, "Include every target and at least one no-control trial in both calibration and held-out data.");
    }
    return {};
}

/** Confusion in row-major truth/prediction order. Final row is no control, final column is abstention. @since 3.0.0 */
struct SSVEPMetrics
{
    std::vector<std::size_t> confusion;
    std::size_t targets = 0, controls = 0;
    double accuracy = 0, balancedAccuracy = 0, targetAbstention = 0, controlAbstention = 0;
};

/** Score one partition and duration. Missed targets, including abstentions, count against accuracy. @since 3.0.0 */
[[nodiscard]] inline Expected<SSVEPMetrics> summarize_ssvep(std::span<const SSVEPTrial> trials, std::span<const std::optional<std::size_t>> predictions, std::size_t classes, bool heldOut)
{
    if (classes < 2 || classes > 64 || trials.size() != predictions.size()) {
        return fail(ErrorCode::InvalidArgument, "Expected one SSVEP decision per trial and 2–64 target classes.");
    }
    SSVEPMetrics result;
    const auto stride = classes + 1;
    result.confusion.resize(stride * stride);
    std::vector<std::size_t> counts(stride);
    for (std::size_t i = 0; i < trials.size(); ++i) {
        if ((trials[i].target && *trials[i].target >= classes) || (predictions[i] && *predictions[i] >= classes)) {
            return fail(ErrorCode::InvalidArgument, "Invalid SSVEP target or prediction.");
        }
        if (trials[i].heldOut != heldOut)
            continue;
        const auto row = trials[i].target.value_or(classes);
        ++counts[row];
        ++result.confusion[row * stride + predictions[i].value_or(classes)];
    }
    if (std::ranges::contains(counts, 0U)) {
        return fail(ErrorCode::InvalidArgument, "Cannot score an absent target or no-control condition.");
    }
    std::size_t correct = 0, abstained = 0;
    for (std::size_t row = 0; row < classes; ++row) {
        result.targets += counts[row];
        const auto hits = result.confusion[row * stride + row];
        correct += hits;
        abstained += result.confusion[row * stride + classes];
        result.balancedAccuracy += static_cast<double>(hits) / static_cast<double>(counts[row]);
    }
    result.controls = counts.back();
    result.accuracy = static_cast<double>(correct) / static_cast<double>(result.targets);
    result.balancedAccuracy /= static_cast<double>(classes);
    result.targetAbstention = static_cast<double>(abstained) / static_cast<double>(result.targets);
    result.controlAbstention = static_cast<double>(result.confusion.back()) / static_cast<double>(result.controls);
    return result;
}

/** First-channel, unfiltered target harmonics in order, or empty for a rank-deficient design. @since 3.0.0 */
struct SSVEPPhase
{
    double offset = 0;
    double residualRms = 0;
    std::vector<double> amplitudes;
    std::vector<std::optional<double>> phases;
};

/**
 * Fit an offset and all sine/cosine pairs together, including for non-integral cycles.
 * Return amplitudes in volts and sine phases in radians at the stimulus trigger (trial column
 * zero), even though the fit starts at latency. No score or decision depends on this diagnostic.
 * @since 3.0.0
 */
[[nodiscard]] inline Expected<SSVEPPhase> ssvep_target_phase(MatrixView<const double> trial, std::size_t latency, std::size_t samples,
                                                             double sfreq, double frequency, std::size_t harmonics)
{
    if (!trial.extent(0) || trial.extent(1) > 16384 || latency > trial.extent(1) || samples > trial.extent(1) - latency ||
        !harmonics || harmonics > 8 || samples <= 2 * harmonics || !std::isfinite(sfreq) ||
        !(frequency > 0 && frequency * static_cast<double>(harmonics) < sfreq / 2)) {
        return fail(ErrorCode::InvalidArgument, "Check the SSVEP phase window, latency, frequency and harmonic count");
    }
    const auto columns = 1 + 2 * harmonics;
    Matrix<double> x(samples, columns);
    Vector<double> y(samples);
    const double omega = 2 * std::numbers::pi * (frequency / sfreq);
    const double anchor = trial[0, latency];
    double peak = 0;
    for (std::size_t t = 0; t < samples; ++t) {
        y[t] = trial[0, latency + t] - anchor;
        if (!std::isfinite(y[t])) {
            return fail(ErrorCode::InvalidArgument, "Nonfinite EEG excursion in the SSVEP phase window");
        }
        peak = std::max(peak, std::abs(y[t]));
        x[t, 0] = 1;
        for (std::size_t h = 1; h <= harmonics; ++h) {
            const double angle = omega * static_cast<double>(t * h);
            x[t, 2 * h - 1] = std::sin(angle);
            x[t, 2 * h] = std::cos(angle);
        }
    }

    Matrix<double> u(samples, columns), vt(columns, columns);
    Vector<double> s(columns), projected(columns);
    if (!linalg::svd(x.view(), u.view(), s.view(), vt.view())) {
        return fail(ErrorCode::InvalidArgument, "Cannot decompose the SSVEP phase design");
    }
    const auto cutoff = std::numeric_limits<double>::epsilon() * static_cast<double>(samples) * s[0];
    if (s[columns - 1] <= cutoff) {
        return SSVEPPhase{};
    }
    for (std::size_t j = 0; j < columns; ++j) {
        projected[j] = linalg::dot(VectorView<const double>(&u[0, j], samples), y.view()) / s[j];
    }
    const auto coefficients = vt.T() * projected;
    const auto residual = y - x * coefficients;
    SSVEPPhase fit;
    fit.offset = anchor + coefficients[0];
    for (const double value : residual.view()) {
        fit.residualRms = std::hypot(fit.residualRms, value);
    }
    fit.residualRms /= std::sqrt(static_cast<double>(samples));
    if (!std::isfinite(fit.offset) || !std::isfinite(fit.residualRms)) {
        return fail(ErrorCode::InvalidArgument, "Check EEG scale in the SSVEP phase window");
    }
    // A roundoff-scale coefficient pair has no meaningful numerical phase. This is not a significance test.
    const double floor = peak * (cutoff / s[columns - 1]);
    for (std::size_t h = 1; h <= harmonics; ++h) {
        const double a = coefficients[2 * h - 1], b = coefficients[2 * h];
        const auto amplitude = std::hypot(a, b);
        fit.amplitudes.push_back(amplitude);
        std::optional<double> phase;
        if (amplitude > floor) {
            phase = std::remainder(std::atan2(b, a) - omega * static_cast<double>(h * latency), 2 * std::numbers::pi);
        }
        fit.phases.push_back(phase);
    }
    return fit;
}

/** One decision with exact half-open support [begin, end) on the original sample clock. @since 3.0.0 */
struct SSVEPDecision
{
    std::int64_t begin = 0;
    std::int64_t end = 0;
    double sfreq = 0.0;                   /**< Original sampling rate in Hz. */
    std::size_t rank = 0;                 /**< Numerical rank after centring each channel. */
    std::vector<double> scores;           /**< Largest canonical correlations in candidate order, not probabilities. */
    std::optional<std::size_t> predicted; /**< Candidate index, absent for no control or an ambiguous maximum. */
};

/** Require a unique maximum above the fixed decision threshold, including for combined bands. @since 3.0.0 */
[[nodiscard]] inline std::optional<std::size_t> ssvep_choice(std::span<const double> scores, double threshold, std::size_t samples)
{
    const auto best = std::ranges::max_element(scores);
    const double tolerance = std::numeric_limits<double>::epsilon() * static_cast<double>(samples);
    if (best == scores.end() || *best < threshold || std::ranges::count_if(scores, [best, tolerance](double score) { return *best - score <= tolerance; }) != 1) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(best - scores.begin());
}

/** Orthonormal temporal basis of the centred rows, using the usual dimension-scaled SVD cutoff. @since 3.0.0 */
[[nodiscard]] inline std::optional<Matrix<double>> ssvep_basis(MatrixView<const double> rows)
{
    const auto samples = rows.extent(1);
    const auto channels = rows.extent(0);
    Matrix<double> centered(samples, channels);
    for (std::size_t c = 0; c < channels; ++c) {
        // Subtract an anchor first so even a non-binary constant offset leaves exactly zero variance.
        double sum = 0.0;
        for (std::size_t t = 0; t < samples; ++t) {
            centered[t, c] = rows[c, t] - rows[c, 0];
            sum += centered[t, c];
        }
        const double mean = sum / static_cast<double>(samples);
        for (std::size_t t = 0; t < samples; ++t) {
            centered[t, c] -= mean;
        }
    }
    const auto k = std::min(samples, channels);
    Matrix<double> u(samples, k), vt(k, channels);
    Vector<double> s(k);
    if (!linalg::svd(centered, u.view(), s.view(), vt.view())) {
        return std::nullopt;
    }
    const double cutoff = std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(samples, channels)) * s[0];
    std::size_t rank = 0;
    while (rank < k && s[rank] > cutoff) {
        ++rank;
    }
    if (rank == k) {
        return u;
    }
    if (rank == 0) {
        return Matrix<double>(samples, 0);
    }
    Matrix<double> basis(samples, rank);
    std::copy_n(u.data_handle(), basis.size(), basis.data_handle());
    return basis;
}

/**
 * Score one contiguous offline window by CCA against paired sine and cosine references. The caller selects
 * the latency-adjusted window and fixes the threshold independently of the test data. A flat window yields
 * zero scores. Abstain below threshold or on a numerical tie (e.g. candidates sharing a harmonic).
 *
 * @param[in] data          Finite channels by samples, at most 128 by 16384.
 * @param[in] firstSample   Nonnegative original sample index of column zero.
 * @param[in] sfreq         Original sampling rate in Hz.
 * @param[in] frequencies   1–64 distinct positive fundamentals in Hz, all harmonics strictly below Nyquist.
 * @param[in] harmonics     Number of harmonics including the fundamental (1–8).
 * @param[in] threshold     Minimum accepted canonical correlation in (0, 1].
 * @return Scores and decision, or InvalidArgument for invalid inputs, degenerate references or a window
 *         too short to avoid forced intersection of the two centred subspaces.
 * @since 3.0.0
 */
[[nodiscard]] inline Expected<SSVEPDecision> score_ssvep(MatrixView<const double> data, std::int64_t firstSample, double sfreq,
                                                         std::span<const double> frequencies, std::size_t harmonics, double threshold)
{
    const auto samples = data.extent(1);
    if (!data.extent(0) || data.extent(0) > 128 || !samples || samples > 16384 || firstSample < 0 ||
        firstSample > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(samples)) {
        return fail(ErrorCode::InvalidArgument, "Invalid SSVEP window or sample range");
    }
    if (!(sfreq > 0.0 && std::isfinite(sfreq)) || frequencies.empty() || frequencies.size() > 64 || !harmonics || harmonics > 8 || !(threshold > 0.0 && threshold <= 1.0)) {
        return fail(ErrorCode::InvalidArgument, "Invalid SSVEP sampling rate, candidate count, harmonic count or threshold");
    }
    for (double f : frequencies) {
        if (!(f > 0.0 && f * static_cast<double>(harmonics) < sfreq / 2.0) || std::ranges::count(frequencies, f) != 1) {
            return fail(ErrorCode::InvalidArgument, "SSVEP frequencies must be distinct and all harmonics strictly between DC and Nyquist");
        }
    }

    const auto signal = ssvep_basis(data);
    if (!signal) {
        return fail(ErrorCode::InvalidArgument, "Cannot decompose SSVEP data; check for nonfinite samples");
    }
    const auto rank = signal->extent(1);
    const auto components = 2 * harmonics;
    if (rank + components >= samples) {
        return fail(ErrorCode::InvalidArgument, "Too few SSVEP samples for the signal rank and harmonic count");
    }
    SSVEPDecision result{firstSample, firstSample + static_cast<std::int64_t>(samples), sfreq, rank, std::vector<double>(frequencies.size()), std::nullopt};
    const double tolerance = std::numeric_limits<double>::epsilon() * static_cast<double>(samples);
    const auto signalT = signal->T();
    Matrix<double> reference(components, samples);
    const auto k = std::min(rank, components);
    Matrix<double> u(rank, k), vt(k, components);
    Vector<double> s(k);
    for (std::size_t i = 0; i < frequencies.size(); ++i) {
        // An absolute time shift only rotates each sine/cosine pair. Local phase preserves large sample IDs.
        const double omega = 2.0 * std::numbers::pi * (frequencies[i] / sfreq);
        for (std::size_t t = 0; t < samples; ++t) {
            for (std::size_t h = 0; h < harmonics; ++h) {
                const double phase = omega * static_cast<double>(t * (h + 1));
                reference[2 * h, t] = std::sin(phase);
                reference[2 * h + 1, t] = std::cos(phase);
            }
        }
        const auto basis = ssvep_basis(reference);
        if (!basis || basis->extent(1) != components) {
            return fail(ErrorCode::InvalidArgument, "Rank-deficient SSVEP reference at {} Hz", frequencies[i]);
        }
        if (rank == 0) {
            continue;
        }
        // Principal angles give the canonical correlations without forming or inverting a covariance.
        const auto overlap = signalT * *basis;
        if (!linalg::svd(overlap, u.view(), s.view(), vt.view())) {
            return fail(ErrorCode::InvalidArgument, "Cannot compute SSVEP correlations at {} Hz", frequencies[i]);
        }
        // Preserve orthogonality and perfect matches at the endpoints of the threshold range.
        if (s[0] > tolerance) {
            result.scores[i] = s[0] >= 1.0 - tolerance ? 1.0 : s[0];
        }
    }
    result.predicted = ssvep_choice(result.scores, threshold, samples);
    return result;
}
} // namespace mne::detail

#endif // ML_DECODING_SSVEP_P_H
