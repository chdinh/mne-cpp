//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     label_time_course.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Implementation of the label-aggregation modes and sign-flip computation declared in @c label_time_course.h.
 *
 * Implements the sources of a label among those of the source space, the
 * four aggregation kernels (mean, sign-flipped mean, PCA-flip and the
 * largest absolute value) and the sign flips of mne.label_sign_flip from
 * the source normals, as mne.extract_label_time_course computes them.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "label_time_course.h"

#include <mne/fwd/source_space/source_space_hemisphere.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/SVD>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

/** The source space of a hemisphere (0 left, 1 right) and the row of its first source in an estimate. */
struct HemisphereRows
{
    const SourceSpaceHemisphere* hemisphere = nullptr;
    Index first_row = 0;
};

/** @return The sources of @p label among the sources of its hemisphere: their indices into vertno, ascending. */
std::vector<Index> label_sources(const Label& label, const SourceSpaceHemisphere& hemisphere)
{
    std::vector<int> wanted(label.vertices.data(), label.vertices.data() + label.vertices.size());
    std::ranges::sort(wanted);
    std::vector<Index> sources;
    for (Index k = 0; k < std::ssize(hemisphere.vertno); ++k) {
        if (std::ranges::binary_search(wanted, hemisphere.vertno[static_cast<std::size_t>(k)].value())) {
            sources.push_back(k);
        }
    }
    return sources;
}

/** @return The flips of sources with these normals, as mne.label_sign_flip computes them. */
VectorXd flips_of(const MatrixX3d& normals)
{
    if (normals.rows() == 0) {
        return VectorXd();
    }
    const JacobiSVD<MatrixX3d, ComputeThinV> svd(normals);
    VectorXd dots = normals * svd.matrixV().col(0);
    // The sign of the singular vector is arbitrary: it points to the side of the mean normal (outward)
    if (dots.mean() < 0.0) {
        dots = -dots;
    }
    return dots.unaryExpr([](double d) { return d > 0.0 ? 1.0 : (d < 0.0 ? -1.0 : 0.0); });
}

/** @return The normals of the given sources of a hemisphere. */
MatrixX3d normals_of(const SourceSpaceHemisphere& hemisphere, const std::vector<Index>& sources)
{
    MatrixX3d normals(std::ssize(sources), 3);
    for (Index i = 0; i < std::ssize(sources); ++i) {
        const Index vertex = hemisphere.vertno[static_cast<std::size_t>(sources[static_cast<std::size_t>(i)])].value();
        normals.row(i) = hemisphere.nn.row(vertex).cast<double>();
    }
    return normals;
}

double sign_of(double value)
{
    return value > 0.0 ? 1.0 : (value < 0.0 ? -1.0 : 0.0);
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

VectorXd LabelTimeCourse::signFlip(const Label& label, const SourceSpaces& src)
{
    for (std::int32_t s = 0; s < src.size(); ++s) {
        const SourceSpaceHemisphere* hemisphere = src.hemisphereAt(s);
        if (hemisphere != nullptr && src.hemiOf(s) == label.hemi) {
            return flips_of(normals_of(*hemisphere, label_sources(label, *hemisphere)));
        }
    }
    return VectorXd();
}

//=============================================================================================================

Expected<MatrixXd> LabelTimeCourse::extract(const SourceEstimate& stc, const std::vector<Label>& labels, const SourceSpaces& src, std::string_view sMode, bool bAllowEmpty)
{
    const std::string_view mode = sMode == "auto" ? std::string_view("mean_flip") : sMode;
    if (mode != "mean" && mode != "mean_flip" && mode != "pca_flip" && mode != "max") {
        return fail(ErrorCode::InvalidArgument, "unknown mode '{}': mean, mean_flip, pca_flip, max or auto", sMode);
    }

    // The rows of the estimate are the sources of the source spaces, one hemisphere after the other
    std::array<HemisphereRows, 2> rows;
    Index nSources = 0;
    std::vector<VertexIndex> vertices;
    for (std::int32_t s = 0; s < src.size(); ++s) {
        const SourceSpaceHemisphere* hemisphere = src.hemisphereAt(s);
        const int hemi = src.hemiOf(s);
        if (hemisphere == nullptr || hemi < 0) {
            return fail(ErrorCode::InvalidArgument, "source space {} is no cortical hemisphere", s);
        }
        rows[static_cast<std::size_t>(hemi)] = HemisphereRows{hemisphere, nSources};
        nSources += std::ssize(hemisphere->vertno);
        vertices.insert(vertices.end(), hemisphere->vertno.begin(), hemisphere->vertno.end());
    }
    if (stc.data.rows() != nSources || (!stc.vertices.empty() && stc.vertices != vertices)) {
        return fail(ErrorCode::InvalidArgument, "the estimate's {} sources are not the {} sources of the source space", stc.data.rows(), nSources);
    }

    MatrixXd result = MatrixXd::Zero(std::ssize(labels), stc.data.cols());
    for (Index li = 0; li < std::ssize(labels); ++li) {
        const Label& label = labels[static_cast<std::size_t>(li)];
        const HemisphereRows& hemiRows = rows[label.hemi == 1 ? 1 : 0];
        const std::vector<Index> sources = hemiRows.hemisphere != nullptr ? label_sources(label, *hemiRows.hemisphere) : std::vector<Index>();
        if (sources.empty()) {
            if (!bAllowEmpty) {
                return fail(ErrorCode::InvalidArgument, "the source space holds no source of label '{}'", label.name);
            }
            continue;
        }
        MatrixXd labelData(std::ssize(sources), stc.data.cols());
        for (Index i = 0; i < std::ssize(sources); ++i) {
            labelData.row(i) = stc.data.row(hemiRows.first_row + sources[static_cast<std::size_t>(i)]);
        }
        if (mode == "mean") {
            result.row(li) = labelData.colwise().mean();
        } else if (mode == "max") {
            result.row(li) = labelData.cwiseAbs().colwise().maxCoeff();
        } else {
            const VectorXd flip = flips_of(normals_of(*hemiRows.hemisphere, sources));
            if (mode == "mean_flip") {
                result.row(li) = (labelData.array().colwise() * flip.array()).colwise().mean();
            } else {
                // pca_flip: the first right singular vector, signed by the flips, scaled by the mean power
                const BDCSVD<MatrixXd, ComputeThinU | ComputeThinV> svd(labelData);
                const double sign = sign_of(svd.matrixU().col(0).dot(flip));
                const double scale = svd.singularValues().norm() / std::sqrt(static_cast<double>(sources.size()));
                result.row(li) = sign * scale * svd.matrixV().col(0).transpose();
            }
        }
    }
    return result;
}
