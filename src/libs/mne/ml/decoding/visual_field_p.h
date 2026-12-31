//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     visual_field_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Chronological left/right visual-field decoding with pre-stimulus and order controls.
 */

#ifndef ML_DECODING_VISUAL_FIELD_P_H
#define ML_DECODING_VISUAL_FIELD_P_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/error.h>
#include <mne/math/matrix.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace mne::detail
{
/** Sample offset from recording start, and original FIFF event code (3 left, 4 right). @since 3.0.0 */
struct VisualTrial
{
    std::size_t onset;
    int code;
};

/** Half-open BAD or EDGE exclusion relative to the recording start, in samples. @since 3.0.0 */
struct VisualExclusion
{
    std::size_t begin;
    std::size_t end;
};

/** Confusion in actual-major order (LL, LR, RL, RR), predictions in original event codes. @since 3.0.0 */
struct VisualClassification
{
    std::array<std::size_t, 4> confusion{};
    std::vector<int> predictions;
    double balancedAccuracy = 0.0;
    std::array<std::size_t, 4> correctByTransition{}; /**< Previous/current visual labels LL, LR, RL, RR. */
    std::optional<double> transitionBalancedAccuracy; /**< Mean recall across all four transitions, if represented. */
};

/** Balanced accuracy or paired difference on the frozen holdout and its block jackknife. @since 3.0.0 */
struct VisualEstimate
{
    double estimate = 0.0;
    double standardError = 0.0;
    std::vector<double> leaveBlockOut; /**< Replicate i omits held-out trials [i*b, (i+1)*b). */
};

/** Within-run sensitivity to omitting contiguous blocks of equal size. @since 3.0.0 */
struct VisualUncertainty
{
    std::size_t blockTrials = 0;
    VisualEstimate response;
    VisualEstimate before;
    VisualEstimate oppositePrevious;
    VisualEstimate responseMinusBefore;
    VisualEstimate responseMinusOrder;
    std::optional<VisualEstimate> reweightedResponse;
    std::optional<VisualEstimate> reweightedBefore;
};

/** Frozen centroid results and control predictions on the same chronological holdout. @since 3.0.0 */
struct VisualFieldResult
{
    std::size_t training;
    std::size_t baseline;
    std::size_t firstLag;
    std::size_t lastLag;
    std::size_t controlShift;
    std::vector<double> firstPattern;
    VisualClassification response;
    VisualClassification before;
    VisualClassification oppositePrevious;
    std::array<std::size_t, 4> trainingTransitions{}; /**< First training event has no predecessor and is excluded here. */
    std::array<std::size_t, 4> testTransitions{};
    std::optional<VisualClassification> reweightedResponse;
    std::optional<VisualClassification> reweightedBefore;
    std::vector<VisualUncertainty> uncertainty;
};

/**
 * Delete a contiguous block of held-out trials at a time, keeping predictions and original
 * predecessors fixed. Recompute the left and right denominators separately after each deletion.
 * The same block is removed from every score before differencing, retaining their covariance.
 * No tail trimming, incomplete classes or two-block variance estimates.
 * @since 3.0.0
 */
[[nodiscard]] inline std::optional<VisualUncertainty> visual_block_jackknife(const VisualFieldResult& scores, std::span<const VisualTrial> heldOut, std::size_t block)
{
    if (!block || heldOut.size() % block != 0 || heldOut.size() / block < 4) {
        return std::nullopt;
    }
    const auto blocks = heldOut.size() / block;
    const auto standardError = [blocks](VisualEstimate& score) {
        const double count = static_cast<double>(blocks);
        const double mean = std::accumulate(score.leaveBlockOut.begin(), score.leaveBlockOut.end(), 0.0) / count;
        double sum = 0.0;
        for (const double value : score.leaveBlockOut) {
            sum += (value - mean) * (value - mean);
        }
        score.standardError = std::sqrt((count - 1.0) * sum / count);
    };
    const auto evaluate = [&](const VisualClassification& group, VisualEstimate& score) {
        if (group.predictions.size() != heldOut.size()) {
            return false;
        }
        score.estimate = group.balancedAccuracy;
        score.leaveBlockOut.reserve(blocks);
        for (std::size_t first = 0; first < heldOut.size(); first += block) {
            auto counts = group.confusion;
            for (std::size_t i = first; i < first + block; ++i) {
                const int actual = heldOut[i].code;
                const int predicted = group.predictions[i];
                if ((actual != 3 && actual != 4) || (predicted != 3 && predicted != 4)) {
                    return false;
                }
                auto& cell = counts[static_cast<std::size_t>(2 * (actual - 3) + predicted - 3)];
                if (!cell) {
                    return false;
                }
                --cell;
            }
            const auto left = counts[0] + counts[1];
            const auto right = counts[2] + counts[3];
            if (!left || !right) {
                return false;
            }
            score.leaveBlockOut.push_back(0.5 * (static_cast<double>(counts[0]) / static_cast<double>(left) + static_cast<double>(counts[3]) / static_cast<double>(right)));
        }
        standardError(score);
        return true;
    };
    VisualUncertainty result;
    result.blockTrials = block;
    if (!evaluate(scores.response, result.response) || !evaluate(scores.before, result.before) || !evaluate(scores.oppositePrevious, result.oppositePrevious) ||
        (scores.reweightedResponse && !evaluate(*scores.reweightedResponse, result.reweightedResponse.emplace())) ||
        (scores.reweightedBefore && !evaluate(*scores.reweightedBefore, result.reweightedBefore.emplace()))) {
        return std::nullopt;
    }
    const auto compare = [&](const VisualEstimate& control, VisualEstimate& difference) {
        difference.estimate = result.response.estimate - control.estimate;
        difference.leaveBlockOut.reserve(blocks);
        for (std::size_t i = 0; i < blocks; ++i) {
            difference.leaveBlockOut.push_back(result.response.leaveBlockOut[i] - control.leaveBlockOut[i]);
        }
        standardError(difference);
    };
    compare(result.before, result.responseMinusBefore);
    compare(result.oppositePrevious, result.responseMinusOrder);
    return result;
}

/**
 * Classify occipital gradiometer patterns (channels by samples in T/m). Train on the first two
 * thirds. Subtract the preceding 100 ms mean from the 80–180 ms mean, both response endpoints
 * included. Shift both windows back 200 ms and train fresh centroids for the pre-stimulus control.
 * The order control uses the previous true label only. Reject overlapping supports, annotated gaps and exact ties.
 * Secondary centroids give equal training weight to previous-left and previous-right strata within
 * each current class. They use no preceding test labels and require all four training transitions.
 * @since 3.0.0
 */
[[nodiscard]] inline Expected<VisualFieldResult> decode_visual_trials(MatrixView<const double> meg, double rate, std::span<const VisualTrial> trials, std::span<const VisualExclusion> exclusions = {})
{
    if (!meg.extent(0) || !(rate >= 100.0 && rate <= 100000.0) || trials.size() < 4) {
        return fail(ErrorCode::InvalidArgument, "Expected MEG at 100–100000 Hz and both visual classes in each chronological split");
    }
    const auto offset = [rate](double seconds) {
        return static_cast<std::size_t>(std::llround(seconds * rate));
    };
    VisualFieldResult result{};
    result.training = trials.size() * 2 / 3;
    result.baseline = offset(0.1);
    result.firstLag = offset(0.08);
    result.lastLag = offset(0.18);
    result.controlShift = offset(0.2);
    std::array<std::size_t, 2> train{}, test{};
    const auto transition = [&](std::size_t i) {
        return static_cast<std::size_t>(2 * (trials[i - 1].code - 3) + trials[i].code - 3);
    };
    std::size_t end = 0;
    for (std::size_t i = 0; i < trials.size(); ++i) {
        const auto [sample, code] = trials[i];
        if ((code != 3 && code != 4) || sample < result.controlShift + result.baseline || sample - result.controlShift - result.baseline < end ||
            sample >= meg.extent(1) || result.lastLag >= meg.extent(1) - sample) {
            return fail(ErrorCode::InvalidArgument, "Visual events need codes 3 and 4 and complete disjoint baseline, control and response windows");
        }
        end = sample + result.lastLag + 1;
        ++(i < result.training ? train : test)[code - 3];
        if (i > 0) {
            ++(i < result.training ? result.trainingTransitions : result.testTransitions)[transition(i)];
        }
    }
    for (const auto& gap : exclusions) {
        if (gap.begin >= gap.end || gap.end > meg.extent(1)) {
            return fail(ErrorCode::InvalidArgument, "Invalid visual exclusion interval");
        }
        // Trial supports are ordered and disjoint. Find the first whose inclusive last sample is not before the gap.
        const auto trial = std::ranges::lower_bound(trials, gap.begin, {}, [&](const VisualTrial& item) {
            return item.onset + result.lastLag;
        });
        if (trial != trials.end() && trial->onset - result.controlShift - result.baseline < gap.end) {
            return fail(ErrorCode::InvalidArgument, "BAD or EDGE annotation intersects visual trial at recording offset {} samples", trial->onset);
        }
    }
    if (!train[0] || !train[1] || !test[0] || !test[1]) {
        return fail(ErrorCode::InvalidArgument, "Both visual classes are required in training and testing");
    }
    const auto record = [&](VisualClassification& group, std::size_t i, int prediction) {
        const int truth = trials[i].code;
        group.predictions.push_back(prediction);
        ++group.confusion[2 * (truth - 3) + prediction - 3];
        group.correctByTransition[transition(i)] += prediction == truth;
    };
    const bool complete = !std::ranges::contains(result.trainingTransitions, 0u);
    for (const auto shift : {std::size_t{0}, result.controlShift}) {
        auto& group = shift ? result.before : result.response;
        auto& control = shift ? result.reweightedBefore : result.reweightedResponse;
        if (complete) {
            control.emplace();
        }
        Matrix<double> centers(meg.extent(0), 2), weighted(meg.extent(0), 2);
        std::vector<double> pattern(meg.extent(0));
        for (std::size_t i = 0; i < trials.size(); ++i) {
            const auto time = trials[i].onset - shift;
            for (std::size_t row = 0; row < meg.extent(0); ++row) {
                double baseline = 0.0, response = 0.0;
                for (auto t = time - result.baseline; t < time; ++t) {
                    baseline += meg[row, t];
                }
                for (auto t = time + result.firstLag; t <= time + result.lastLag; ++t) {
                    response += meg[row, t];
                }
                pattern[row] = response / static_cast<double>(result.lastLag - result.firstLag + 1) - baseline / static_cast<double>(result.baseline);
                if (!std::isfinite(pattern[row])) {
                    return fail(ErrorCode::InvalidArgument, "Nonfinite visual response or baseline");
                }
            }
            if (i < result.training) {
                const auto label = static_cast<std::size_t>(trials[i].code - 3);
                for (std::size_t row = 0; row < pattern.size(); ++row) {
                    centers[row, label] += pattern[row] / static_cast<double>(train[label]);
                    if (complete && i > 0) {
                        weighted[row, label] += 0.5 * pattern[row] / static_cast<double>(result.trainingTransitions[transition(i)]);
                    }
                }
                continue;
            }
            const auto predict = [&](const Matrix<double>& model, VisualClassification& evaluation) {
                std::array<double, 2> squared{};
                for (std::size_t label = 0; label < 2; ++label) {
                    for (std::size_t row = 0; row < pattern.size(); ++row) {
                        const double residual = pattern[row] - model[row, label];
                        squared[label] += residual * residual;
                    }
                }
                if (squared[0] == squared[1] || !std::isfinite(squared[0]) || !std::isfinite(squared[1])) {
                    return false;
                }
                record(evaluation, i, squared[0] < squared[1] ? 3 : 4);
                return true;
            };
            if (!predict(centers, group)) {
                return fail(ErrorCode::InvalidArgument, "Undefined or tied visual decision. Check sensor calibration and signal variation");
            }
            if (control && !predict(weighted, *control)) {
                // A tied control is not a result on the full holdout. Keep the primary analysis.
                control.reset();
            }
            if (!shift) {
                if (i == result.training) {
                    result.firstPattern = pattern;
                }
                record(result.oppositePrevious, i, 7 - trials[i - 1].code);
            }
        }
    }
    const auto summarize = [&](VisualClassification& group) {
        group.balancedAccuracy = 0.5 * (static_cast<double>(group.confusion[0]) / static_cast<double>(test[0]) + static_cast<double>(group.confusion[3]) / static_cast<double>(test[1]));
        if (!std::ranges::contains(result.testTransitions, 0u)) {
            double total = 0;
            for (std::size_t cell = 0; cell < 4; ++cell) {
                total += static_cast<double>(group.correctByTransition[cell]) / static_cast<double>(result.testTransitions[cell]);
            }
            group.transitionBalancedAccuracy = total / 4;
        }
    };
    summarize(result.response);
    summarize(result.before);
    summarize(result.oppositePrevious);
    if (result.reweightedResponse) {
        summarize(*result.reweightedResponse);
    }
    if (result.reweightedBefore) {
        summarize(*result.reweightedBefore);
    }
    // Both block widths are fixed before inspecting the holdout. The shorter width is a sensitivity check.
    for (const std::size_t block : {4u, 8u}) {
        if (auto uncertainty = visual_block_jackknife(result, trials.subspan(result.training), block)) {
            result.uncertainty.push_back(std::move(*uncertainty));
        }
    }
    return result;
}
} // namespace mne::detail

#endif // ML_DECODING_VISUAL_FIELD_P_H
