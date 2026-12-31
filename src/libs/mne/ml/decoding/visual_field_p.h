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

#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <span>
#include <vector>

namespace mne::detail
{
/** Sample offset from recording start, and original FIFF event code (3 left, 4 right). @since 3.0.0 */
struct VisualTrial
{
    std::size_t onset;
    int code;
};

/** Confusion in actual-major order (LL, LR, RL, RR), predictions in original event codes. @since 3.0.0 */
struct VisualClassification
{
    std::array<std::size_t, 4> confusion{};
    std::vector<int> predictions;
    double balancedAccuracy = 0.0;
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
};

/**
 * Classify occipital gradiometer patterns (channels by samples in T/m). Train on the first two
 * thirds. Subtract the preceding 100 ms mean from the 80–180 ms mean, both response endpoints
 * included. Shift both windows back 200 ms and train fresh centroids for the pre-stimulus control.
 * The order control uses the previous true label only. Reject overlapping supports and exact ties.
 * @since 3.0.0
 */
[[nodiscard]] inline Expected<VisualFieldResult> decode_visual_trials(MatrixView<const double> meg, double rate, std::span<const VisualTrial> trials)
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
    std::size_t end = 0;
    for (std::size_t i = 0; i < trials.size(); ++i) {
        const auto [sample, code] = trials[i];
        if ((code != 3 && code != 4) || sample < result.controlShift + result.baseline || sample - result.controlShift - result.baseline < end ||
            sample >= meg.extent(1) || result.lastLag >= meg.extent(1) - sample) {
            return fail(ErrorCode::InvalidArgument, "Visual events need codes 3 and 4 and complete disjoint baseline, control and response windows");
        }
        end = sample + result.lastLag + 1;
        ++(i < result.training ? train : test)[code - 3];
    }
    if (!train[0] || !train[1] || !test[0] || !test[1]) {
        return fail(ErrorCode::InvalidArgument, "Both visual classes are required in training and testing");
    }
    const auto record = [](VisualClassification& group, int truth, int prediction) {
        group.predictions.push_back(prediction);
        ++group.confusion[2 * (truth - 3) + prediction - 3];
    };
    for (const auto shift : {std::size_t{0}, result.controlShift}) {
        auto& group = shift ? result.before : result.response;
        Matrix<double> centers(meg.extent(0), 2);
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
                }
                continue;
            }
            std::array<double, 2> squared{};
            for (std::size_t label = 0; label < 2; ++label) {
                for (std::size_t row = 0; row < pattern.size(); ++row) {
                    const double residual = pattern[row] - centers[row, label];
                    squared[label] += residual * residual;
                }
            }
            if (squared[0] == squared[1] || !std::isfinite(squared[0]) || !std::isfinite(squared[1])) {
                return fail(ErrorCode::InvalidArgument, "Undefined or tied visual decision. Check sensor calibration and signal variation");
            }
            record(group, trials[i].code, squared[0] < squared[1] ? 3 : 4);
            if (!shift) {
                if (i == result.training) {
                    result.firstPattern = pattern;
                }
                record(result.oppositePrevious, trials[i].code, 7 - trials[i - 1].code);
            }
        }
    }
    for (auto* group : {&result.response, &result.before, &result.oppositePrevious}) {
        group->balancedAccuracy = 0.5 * (static_cast<double>(group->confusion[0]) / static_cast<double>(test[0]) + static_cast<double>(group->confusion[3]) / static_cast<double>(test[1]));
    }
    return result;
}
} // namespace mne::detail

#endif // ML_DECODING_VISUAL_FIELD_P_H
