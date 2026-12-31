//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     eeg_image_reconstruction_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Offline reconstruction of viewed luminance images from held-out EEG.
 */

#ifndef ML_DECODING_EEG_IMAGE_RECONSTRUCTION_P_H
#define ML_DECODING_EEG_IMAGE_RECONSTRUCTION_P_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "eeg_image_retrieval_p.h"
#include <mne/base/error.h>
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
#include <random>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mne::detail
{
/** Low-frequency orthonormal DCT-II on row-major luminance samples. @since 3.0.0 */
struct ImageDCT
{
    std::size_t width;
    std::size_t height;
    std::size_t bins;

    /** DCT basis in frequency-by-position order. @since 3.0.0 */
    std::vector<double> basis(std::size_t length) const
    {
        std::vector<double> values(bins * length);
        for (std::size_t k = 0; k < bins; ++k) {
            const double scale = std::sqrt((k ? 2.0 : 1.0) / length);
            for (std::size_t i = 0; i < length; ++i) {
                values[k * length + i] = scale * std::cos(std::numbers::pi * k * (i + 0.5) / length);
            }
        }
        return values;
    }

    /** Project onto the fixed spatial basis or synthesize the bounded luminance image. @since 3.0.0 */
    std::vector<double> transform(std::span<const double> input, bool inverse) const
    {
        if (width < 2 || height < 2 || width > 64 || height > 64 || !bins || bins > std::min({width, height, std::size_t{16}}) ||
            input.size() != (inverse ? bins * bins : width * height)) {
            return {};
        }
        const auto bx = basis(width), by = basis(height);
        const auto inRows = inverse ? bins : height;
        const auto inCols = inverse ? bins : width;
        const auto outRows = inverse ? height : bins;
        const auto outCols = inverse ? width : bins;
        std::vector<double> horizontal(inRows * outCols), result(outRows * outCols);
        for (std::size_t r = 0; r < inRows; ++r) {
            for (std::size_t c = 0; c < outCols; ++c) {
                for (std::size_t u = 0; u < inCols; ++u) {
                    horizontal[r * outCols + c] += input[r * inCols + u] * bx[inverse ? u * width + c : c * width + u];
                }
            }
        }
        for (std::size_t r = 0; r < outRows; ++r) {
            for (std::size_t c = 0; c < outCols; ++c) {
                double value = 0;
                for (std::size_t v = 0; v < inRows; ++v) {
                    value += horizontal[v * outCols + c] * by[inverse ? v * height + r : r * height + v];
                }
                if (!std::isfinite(value)) {
                    return {};
                }
                result[r * outCols + c] = inverse ? std::clamp(value, 0.0, 1.0) : value;
            }
        }
        return result;
    }
};

/** Fixed shuffle for the post-decoding label control. @since 3.0.0 */
inline constexpr std::uint32_t image_shuffle_seed = 20261231;

/**
 * Pair each target with another image's prediction without replacement.
 * Randomize group and trial order with an explicit bounded integer draw so that
 * all standard libraries reproduce the same pairs. A shift by the largest group
 * keeps all labels disjoint, including across wraparound, if no majority exists.
 * @since 3.0.0
 */
inline std::vector<std::size_t> shuffled_image_trials(std::span<const std::uint32_t> ids)
{
    std::unordered_map<std::uint32_t, std::size_t> index;
    std::vector<std::vector<std::size_t>> groups;
    std::size_t largest = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto [it, fresh] = index.emplace(ids[i], groups.size());
        if (fresh) {
            groups.emplace_back();
        }
        auto& group = groups[it->second];
        group.push_back(i);
        largest = std::max(largest, group.size());
    }
    if (!largest || largest > ids.size() / 2 || ids.size() > std::numeric_limits<std::uint32_t>::max()) {
        return {};
    }
    std::mt19937 rng(image_shuffle_seed);
    const auto shuffle = [&](auto& values) {
        for (std::size_t n = values.size(); n > 1; --n) {
            const auto limit = (std::uint64_t{1} << 32) / n * n;
            std::uint32_t draw;
            do {
                draw = rng();
            } while (draw >= limit);
            std::swap(values[n - 1], values[draw % n]);
        }
    };
    shuffle(groups);
    std::vector<std::size_t> order, donors(ids.size());
    for (auto& group : groups) {
        shuffle(group);
        order.insert(order.end(), group.begin(), group.end());
    }
    for (std::size_t i = 0; i < ids.size(); ++i) {
        donors[order[i]] = order[(i + largest) % ids.size()];
    }
    return donors;
}

/** Every held-out presentation in original order and two paired controls. @since 3.0.0 */
struct EEGImageReconstruction
{
    std::vector<std::size_t> trials;
    std::vector<std::size_t> shuffled;
    std::vector<std::vector<double>> neural;
    std::vector<double> prior;
};

/**
 * Decode spatial coefficients from EEG before generating a luminance image.
 * Pixels are required exclusively for training identities. No candidate images,
 * target pixels or test labels enter regression or synthesis.
 * @since 3.0.0
 */
inline Expected<EEGImageReconstruction> reconstruct_eeg_images(std::span<const ImageIdentity> images,
                                                               std::span<const std::vector<double>> pixels, std::span<const ImageTrial> trials, MatrixView<const double> eeg,
                                                               std::size_t samples, bool conceptDisjoint, double ridge, ImageDCT plan)
{
    if (!samples || !std::in_range<std::int64_t>(samples) || !eeg.extent(0) || eeg.extent(0) % samples ||
        eeg.extent(1) != trials.size() || pixels.size() != images.size() || images.size() > 8192 || trials.size() > 8192 ||
        plan.width < 2 || plan.width > 64 || plan.height < 2 || plan.height > 64 || !plan.bins || plan.bins > std::min({plan.width, plan.height, std::size_t{16}})) {
        return fail(ErrorCode::InvalidArgument, "Check the EEG epoch shape, image geometry (2–64 per side) and DCT bins (1–16 within both sides)");
    }
    std::unordered_map<std::uint32_t, std::size_t> columns;
    std::unordered_set<std::uint32_t> concepts, used;
    for (std::size_t i = 0; i < images.size(); ++i) {
        if (!columns.emplace(images[i].image, i).second) {
            return fail(ErrorCode::InvalidArgument, "Duplicate image ID {}", images[i].image);
        }
        if (!pixels[i].empty()) {
            if (pixels[i].size() != plan.width * plan.height ||
                !std::ranges::all_of(pixels[i], [](double v) { return v >= 0 && v <= 1; })) {
                return fail(ErrorCode::InvalidArgument, "Provide row-major training luminance values from 0 to 1");
            }
            concepts.insert(images[i].conceptId);
        }
    }
    EEGImageReconstruction result;
    std::vector<std::size_t> train;
    std::vector<std::uint32_t> ids;
    std::int64_t end = 0;
    for (std::size_t i = 0; i < trials.size(); ++i) {
        const auto& trial = trials[i];
        if (!columns.contains(trial.image) || trial.begin < end || trial.begin > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(samples)) {
            return fail(ErrorCode::InvalidArgument, "Use known images and non-overlapping EEG trials in time order");
        }
        end = trial.begin + static_cast<std::int64_t>(samples);
        const auto col = columns.at(trial.image);
        used.insert(trial.image);
        if (trial.heldOut != pixels[col].empty()) {
            return fail(ErrorCode::InvalidArgument, "Keep image {} in one split. Supply pixels only for training images", trial.image);
        }
        if (trial.heldOut) {
            if (conceptDisjoint && concepts.contains(images[col].conceptId)) {
                return fail(ErrorCode::InvalidArgument, "Test image {} shares a training concept", trial.image);
            }
            result.trials.push_back(i);
            ids.push_back(trial.image);
        } else {
            train.push_back(i);
        }
    }
    if (used.size() != images.size() || std::ranges::count_if(pixels, [](const auto& row) { return !row.empty(); }) < 2 ||
        result.trials.size() * plan.width * plan.height > 65536) {
        return fail(ErrorCode::InvalidArgument, "Present every image, train on two or more distinct IDs and limit reconstruction to 65536 held-out pixels");
    }
    result.shuffled = shuffled_image_trials(ids);
    if (result.shuffled.empty()) {
        return fail(ErrorCode::InvalidArgument, "Use at least two held-out images with no ID accounting for more than half of the trials, so the shuffled control never pairs the same image");
    }
    std::vector<std::vector<double>> encoded(images.size());
    Matrix<double> targets(train.size(), plan.bins * plan.bins);
    for (std::size_t i = 0; i < train.size(); ++i) {
        const auto col = columns.at(trials[train[i]].image);
        if (encoded[col].empty()) {
            encoded[col] = plan.transform(pixels[col], false);
        }
        for (std::size_t j = 0; j < targets.extent(1); ++j) {
            targets[i, j] = encoded[col][j];
        }
    }
    const auto decoded = predict_eeg_features(eeg, train, result.trials, std::move(targets), ridge);
    if (!decoded) {
        return std::unexpected(decoded.error());
    }
    result.prior = plan.transform(decoded->intercept.view(), true);
    std::vector<double> coefficients(plan.bins * plan.bins);
    for (std::size_t i = 0; i < result.trials.size(); ++i) {
        for (std::size_t j = 0; j < coefficients.size(); ++j) {
            coefficients[j] = decoded->predictions[i, j];
        }
        auto image = plan.transform(coefficients, true);
        if (image.empty()) {
            return fail(ErrorCode::InvalidArgument, "Nonfinite image reconstruction. Check the sensor scale and ridge penalty");
        }
        result.neural.push_back(std::move(image));
    }
    return result;
}
} // namespace mne::detail

#endif // ML_DECODING_EEG_IMAGE_RECONSTRUCTION_P_H
