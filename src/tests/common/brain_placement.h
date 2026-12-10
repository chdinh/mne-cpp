//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     brain_placement.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The oracle of the brain placement tests: where the vertices of a label project, rasterised independently
 *           of every renderer, and how the pixels a renderer coloured match them.
 *
 * A label of an aparc annotation is coloured on a surface; this header rasterises the label from the camera matrices
 * of the image (per pixel the nearest triangle and in it the interpolated fraction of label vertices, as a renderer
 * interpolates vertex colours) and compares the coloured pixels of an image with it by their intersection over union
 * and the distance of their centroids. Shared by test_viz_brain_placement (software renderer) and
 * test_viz_brain_placement_renderers (every GPUFrame renderer of the build).
 */

#ifndef TESTS_COMMON_BRAIN_PLACEMENT_H
#define TESTS_COMMON_BRAIN_PLACEMENT_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/fs/freesurfer_annotation.h>
#include <mne/fs/freesurfer_color_table.h>
#include <mne/fs/freesurfer_surface.h>
#include <mne/viz/figures/display_list.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/Geometry>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace brain_placement
{

/** Whether each vertex of the surface lies in the label of the annotation. */
inline std::vector<bool> label_mask(const mne::FreeSurferAnnotation& annotation, const std::string& name)
{
    const mne::FreeSurferColorTable table = annotation.getColortable();
    const Eigen::VectorXi ids = table.getLabelIds();
    int id = -1;
    for (std::size_t i = 0; i < table.getNames().size(); ++i) {
        if (table.getNames()[i] == name) {
            id = ids(static_cast<Eigen::Index>(i));
        }
    }
    const Eigen::VectorXi labels = annotation.getLabelIds();
    std::vector<bool> mask(static_cast<std::size_t>(labels.size()), false);
    for (Eigen::Index v = 0; v < labels.size(); ++v) {
        mask[static_cast<std::size_t>(v)] = labels(v) == id;
    }
    return mask;
}

/** A point projected into the image: column, row from the top, and depth. */
inline Eigen::Vector3f to_pixel(const Eigen::Matrix4f& pvm, const Eigen::Vector3f& position, int width, int height)
{
    const Eigen::Vector4f clip = pvm * position.homogeneous();
    const Eigen::Vector3f ndc = clip.head<3>() / clip.w();
    return {(ndc.x() * 0.5f + 0.5f) * static_cast<float>(width), (0.5f - ndc.y() * 0.5f) * static_cast<float>(height), ndc.z()};
}

/**
 * The pixels of the label as a z-buffer rasteriser draws the surface: per pixel centre the nearest triangle and in
 * it the interpolated fraction of label vertices, counted from one half up.
 */
inline std::vector<bool> rasterise_label(const Eigen::MatrixX3f& positions, const Eigen::MatrixXi& tris, const std::vector<bool>& inLabel,
                                         const Eigen::Matrix4f& pvm, int width, int height)
{
    std::vector<Eigen::Vector3f> projected(static_cast<std::size_t>(positions.rows()));
    for (Eigen::Index v = 0; v < positions.rows(); ++v) {
        projected[static_cast<std::size_t>(v)] = to_pixel(pvm, positions.row(v).transpose(), width, height);
    }
    std::vector<float> depth(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), std::numeric_limits<float>::max());
    std::vector<float> weight(depth.size(), 0.f);
    for (Eigen::Index t = 0; t < tris.rows(); ++t) {
        const std::array<std::size_t, 3> idx = {static_cast<std::size_t>(tris(t, 0)), static_cast<std::size_t>(tris(t, 1)), static_cast<std::size_t>(tris(t, 2))};
        const Eigen::Vector3f& a = projected[idx[0]];
        const Eigen::Vector3f& b = projected[idx[1]];
        const Eigen::Vector3f& c = projected[idx[2]];
        const float area = (b.x() - a.x()) * (c.y() - a.y()) - (c.x() - a.x()) * (b.y() - a.y());
        if (std::abs(area) < 1e-12f) {
            continue;
        }
        const int x0 = std::max(0, static_cast<int>(std::floor(std::min({a.x(), b.x(), c.x()}))));
        const int x1 = std::min(width - 1, static_cast<int>(std::ceil(std::max({a.x(), b.x(), c.x()}))));
        const int y0 = std::max(0, static_cast<int>(std::floor(std::min({a.y(), b.y(), c.y()}))));
        const int y1 = std::min(height - 1, static_cast<int>(std::ceil(std::max({a.y(), b.y(), c.y()}))));
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const float px = static_cast<float>(x) + 0.5f;
                const float py = static_cast<float>(y) + 0.5f;
                const float wa = ((b.x() - px) * (c.y() - py) - (c.x() - px) * (b.y() - py)) / area;
                const float wb = ((c.x() - px) * (a.y() - py) - (a.x() - px) * (c.y() - py)) / area;
                const float wc = 1.f - wa - wb;
                if (wa < 0.f || wb < 0.f || wc < 0.f) {
                    continue;
                }
                const float z = wa * a.z() + wb * b.z() + wc * c.z();
                const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
                if (z < depth[i]) {
                    depth[i] = z;
                    weight[i] = (inLabel[idx[0]] ? wa : 0.f) + (inLabel[idx[1]] ? wb : 0.f) + (inLabel[idx[2]] ? wc : 0.f);
                }
            }
        }
    }
    std::vector<bool> mask(weight.size(), false);
    for (std::size_t i = 0; i < weight.size(); ++i) {
        mask[i] = weight[i] >= 0.5f;
    }
    return mask;
}

/**
 * The pixels drawn in a pure label colour, darkened by the light, on a grey surface and a white background: the
 * channel (0 red, 1 green, 2 blue) well above both others.
 */
inline std::vector<bool> tinted_pixels(const mne::viz::Image& image, int channel)
{
    std::vector<bool> mask(static_cast<std::size_t>(image.width) * static_cast<std::size_t>(image.height), false);
    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            const mne::viz::Color c = image.pixel(x, y);
            const std::array<int, 3> rgb = {c.r, c.g, c.b};
            const int others = std::max(rgb[static_cast<std::size_t>((channel + 1) % 3)], rgb[static_cast<std::size_t>((channel + 2) % 3)]);
            mask[static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width) + static_cast<std::size_t>(x)] =
                rgb[static_cast<std::size_t>(channel)] > 2 * others + 20;
        }
    }
    return mask;
}

/** The pixels drawn in the red of a label. */
inline std::vector<bool> red_pixels(const mne::viz::Image& image)
{
    return tinted_pixels(image, 0);
}

/** How a rendered mask matches the expected one. */
struct MaskComparison
{
    double iou = 0.0;
    double centroidPx = std::numeric_limits<double>::infinity();
    int rendered = 0;
    int expected = 0;
};

/** The centroid of a mask in pixels (column, row); NaN for an empty mask. */
inline Eigen::Vector2d centroid(const std::vector<bool>& mask, int width)
{
    Eigen::Vector2d sum = Eigen::Vector2d::Zero();
    int n = 0;
    for (std::size_t i = 0; i < mask.size(); ++i) {
        if (mask[i]) {
            const std::size_t row = i / static_cast<std::size_t>(width);
            sum += Eigen::Vector2d(static_cast<double>(i - row * static_cast<std::size_t>(width)), static_cast<double>(row));
            ++n;
        }
    }
    return n > 0 ? Eigen::Vector2d(sum / n) : Eigen::Vector2d::Constant(std::nan(""));
}

inline MaskComparison compare(const std::vector<bool>& rendered, const std::vector<bool>& expected, int width)
{
    MaskComparison result;
    int both = 0;
    int any = 0;
    for (std::size_t i = 0; i < rendered.size(); ++i) {
        both += rendered[i] && expected[i] ? 1 : 0;
        any += rendered[i] || expected[i] ? 1 : 0;
        result.rendered += rendered[i] ? 1 : 0;
        result.expected += expected[i] ? 1 : 0;
    }
    result.iou = any > 0 ? static_cast<double>(both) / static_cast<double>(any) : 0.0;
    if (result.rendered > 0 && result.expected > 0) {
        result.centroidPx = (centroid(rendered, width) - centroid(expected, width)).norm();
    }
    return result;
}

/** One hemisphere: a surface and its aparc annotation. */
struct Hemisphere
{
    mne::FreeSurferSurface surface;
    mne::FreeSurferAnnotation annotation;
};

inline std::optional<Hemisphere> load_hemisphere(const std::filesystem::path& surfaceFile, const std::filesystem::path& annotationFile)
{
    Hemisphere hemisphere;
    if (!mne::FreeSurferSurface::read(surfaceFile, hemisphere.surface, false)) {
        return std::nullopt;
    }
    hemisphere.annotation = mne::FreeSurferAnnotation(annotationFile);
    if (hemisphere.annotation.getLabelIds().size() != hemisphere.surface.rr().rows()) {
        return std::nullopt;
    }
    return hemisphere;
}

/** A colour as the per-vertex colours of BrainSurface hold it (RGBA in the bytes from low to high). */
inline std::uint32_t pack(mne::viz::Color c)
{
    return std::uint32_t{c.r} | (std::uint32_t{c.g} << 8) | (std::uint32_t{c.b} << 16) | (std::uint32_t{c.a} << 24);
}

} // namespace brain_placement

#endif // TESTS_COMMON_BRAIN_PLACEMENT_H
