//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     transform.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Jana Kiesel <jana.kiesel@tu-ilmenau.de>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Ruben Doerfel <doerfelruben@aol.com>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>
 * @since    0.1.0
 * @date     October 2012
 * @brief    Implementation of @ref Transform: 4x4 FIFF affine I/O, composition, inversion and (from, to) frame lookup.
 *
 * Backs the @c FIFFV_COORD_DEVICE / @c FIFFV_COORD_HEAD /
 * @c FIFFV_COORD_MRI / @c FIFFV_COORD_HPI transforms threaded through
 * @ref Info and through ``-trans.fif'' files.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "transform.h"
#include "position_set.h"
#include <mne/base/error.h>
#include <mne/base/placement_issue.h>

#include "constants.h"

#include <mne/base/log.h>
#include <mne/base/string_utils.h>
#include <mne/math/linalg_kernels.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <numbers>
#include <span>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{

/** A FIFF transform is affine: the file stores only the first three rows, and the last one is 0 0 0 1. */
void set_last_row(Transform3D<float>& matrix)
{
    matrix[3] = matrix[7] = matrix[11] = 0.0f;
    matrix[15] = 1.0f;
}

template<typename T>
void assign(mne::Transform& transform, int from, int to, MatrixView<const T> matrix)
{
    if (matrix.extent(0) != 4 || matrix.extent(1) != 4) {
        Log::warning("A coordinate transform needs a 4 x 4 matrix, not {} x {}.", matrix.extent(0), matrix.extent(1));
        return;
    }
    transform.from = from;
    transform.to = to;
    std::ranges::transform(std::span(matrix.data_handle(), transform.trans.size()), transform.trans.begin(), [](T value) { return static_cast<float>(value); });
    set_last_row(transform.trans);
    Transform::add_inverse(transform);
}

Matrix<float> map_points(const Transform3D<float>& transform, MatrixView<const float> points, bool do_move)
{
    if (points.extent(1) != 3) {
        Log::warning("Points to transform need three columns, not {}.", points.extent(1));
        return Matrix<float>(0, 3);
    }
    Matrix<float> mapped(points.extent(0), 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const float shift = do_move ? transform[12 + axis] : 0.0f;
        for (std::size_t p = 0; p < points.extent(0); ++p) {
            mapped[p, axis] = transform[axis] * points[p, 0] + transform[4 + axis] * points[p, 1] + transform[8 + axis] * points[p, 2] + shift;
        }
    }
    return mapped;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

mne::Transform::Transform()
: from(-1)
, to(-1)
, trans(identity_transform<float>())
, invtrans(identity_transform<float>())
{
}

//=============================================================================================================

mne::Transform::Transform(const mne::Transform& p_Transform)
: from(p_Transform.from)
, to(p_Transform.to)
, trans(p_Transform.trans)
, invtrans(p_Transform.invtrans)
{
}

//=============================================================================================================

mne::Transform::~Transform()
{
}

//=============================================================================================================

void mne::Transform::clear()
{
    from = -1;
    to = -1;
    trans = identity_transform<float>();
    invtrans = identity_transform<float>();
}

//=============================================================================================================

bool mne::Transform::invert_transform()
{
    std::swap(from, to);
    std::swap(trans, invtrans);
    return true;
}

//=============================================================================================================

Matrix<float> mne::Transform::apply_trans(MatrixView<const float> rr, bool do_move) const
{
    return map_points(trans, rr, do_move);
}

//=============================================================================================================

Matrix<float> mne::Transform::apply_inverse_trans(MatrixView<const float> rr, bool do_move) const
{
    return map_points(invtrans, rr, do_move);
}

//=============================================================================================================

Expected<PositionSet> mne::Transform::apply(const PositionSet& positions, bool do_move) const
{
    if (positions.frame() != from) {
        return frame_mismatch("Transform::apply", positions.frame(), from);
    }
    auto moved = positions.rr();
    const Matrix<float> mapped = apply_trans(MatrixView<const float>(moved.data(), static_cast<std::size_t>(moved.rows()), 3), do_move);
    std::copy_n(mapped.data_handle(), mapped.size(), moved.data());
    return PositionSet(std::move(moved), to);
}

//=============================================================================================================

Expected<Position> mne::Transform::apply(const Position& position, bool do_move) const
{
    if (position.frame() != from) {
        return frame_mismatch("Transform::apply", position.frame(), from);
    }
    const Vec3<float> r{position.r().x(), position.r().y(), position.r().z()};
    const Vec3<float> moved = do_move ? transform_point(trans, r) : transform_direction(trans, r);
    return Position({moved[0], moved[1], moved[2]}, to);
}

//=============================================================================================================

std::string_view mne::Transform::frame_name(int frame)
{
    switch (frame) {
        case FIFFV_COORD_UNKNOWN:
            return "unknown";
        case FIFFV_COORD_DEVICE:
            return "MEG device";
        case FIFFV_COORD_ISOTRAK:
            return "isotrak";
        case FIFFV_COORD_HPI:
            return "hpi";
        case FIFFV_COORD_HEAD:
            return "head";
        case FIFFV_COORD_MRI:
            return "MRI (surface RAS)";
        case FIFFV_MNE_COORD_MRI_VOXEL:
            return "MRI voxel";
        case FIFFV_COORD_MRI_SLICE:
            return "MRI slice";
        case FIFFV_COORD_MRI_DISPLAY:
            return "MRI display";
        case FIFFV_MNE_COORD_CTF_DEVICE:
            return "CTF MEG device";
        case FIFFV_MNE_COORD_CTF_HEAD:
            return "CTF/4D/KIT head";
        case FIFFV_MNE_COORD_RAS:
            return "RAS (non-zero origin)";
        case FIFFV_MNE_COORD_MNI_TAL:
            return "MNI Talairach";
        case FIFFV_MNE_COORD_FS_TAL_GTZ:
            return "Talairach (MNI z > 0)";
        case FIFFV_MNE_COORD_FS_TAL_LTZ:
            return "Talairach (MNI z < 0)";
        default:
            return "unknown";
    }
}

//=============================================================================================================

mne::Transform::Transform(int from, int to, const Transform3D<float>& matrix)
: from(from)
, to(to)
, trans(matrix)
{
    set_last_row(trans);
    add_inverse(*this);
}

//=============================================================================================================

mne::Transform::Transform(int from, int to, MatrixView<const float> matrix)
: Transform()
{
    assign(*this, from, to, matrix);
}

//=============================================================================================================

mne::Transform::Transform(int from, int to, MatrixView<const double> matrix)
: Transform()
{
    assign(*this, from, to, matrix);
}

//=============================================================================================================

bool mne::Transform::add_inverse(mne::Transform& t)
{
    if (const auto inverted = inverse(t.trans)) {
        t.invtrans = *inverted;
        return true;
    }
    // Every result of a transform without an inverse shows that there is none
    t.invtrans.fill(std::numeric_limits<float>::quiet_NaN());
    return false;
}

//=============================================================================================================

void mne::Transform::print() const
{
    const auto m = matrix_view(trans);
    Log::info("Coordinate transformation: {} -> {}", frame_name(from), frame_name(to));
    for (std::size_t p = 0; p < 3; ++p)
        Log::info("\t{: 8.6f} {: 8.6f} {: 8.6f}\t{: 7.2f} mm", m[p, 0], m[p, 1], m[p, 2], 1000 * m[p, 3]);
    Log::info("\t{: 8.6f} {: 8.6f} {: 8.6f}   {: 7.2f}", m[3, 0], m[3, 1], m[3, 2], m[3, 3]);
}

//=============================================================================================================

float mne::Transform::angle_to(const Transform3D<float>& mTransDest) const
{
    // The rotation from one to the other, A' B: its trace gives the cosine and its antisymmetric part the sine of the
    // angle. Together they are accurate for every angle, also near 0 and 180 degrees.
    std::array<std::array<double, 3>, 3> between{};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            for (std::size_t k = 0; k < 3; ++k) {
                between[row][column] += static_cast<double>(trans[4 * row + k]) * static_cast<double>(mTransDest[4 * column + k]);
            }
        }
    }
    const double cosine = between[0][0] + between[1][1] + between[2][2] - 1.0;
    const double sine = std::hypot(between[2][1] - between[1][2], between[0][2] - between[2][0], between[1][0] - between[0][1]);
    return static_cast<float>(std::atan2(sine, cosine) * 180.0 / std::numbers::pi);
}

//=============================================================================================================

float mne::Transform::translation_to(const Transform3D<float>& mTransDest) const
{
    return std::hypot(trans[12] - mTransDest[12], trans[13] - mTransDest[13], trans[14] - mTransDest[14]);
}

//=============================================================================================================

void mne::Transform::apply_trans(float r[3], const mne::Transform& t, bool do_move)
{
    const Vec3<float> point{r[0], r[1], r[2]};
    const Vec3<float> mapped = do_move ? transform_point(t.trans, point) : transform_direction(t.trans, point);
    std::ranges::copy(mapped, r);
}

//=============================================================================================================

void mne::Transform::apply_inverse_trans(float r[3], const mne::Transform& t, bool do_move)
{
    const Vec3<float> point{r[0], r[1], r[2]};
    const Vec3<float> mapped = do_move ? transform_point(t.invtrans, point) : transform_direction(t.invtrans, point);
    std::ranges::copy(mapped, r);
}

//=============================================================================================================

mne::Transform mne::Transform::identity(int from, int to)
{
    mne::Transform t;
    t.from = from;
    t.to = to;
    // trans and invtrans are already identity from default constructor
    return t;
}

//=============================================================================================================

mne::Transform mne::Transform::inverted() const
{
    mne::Transform t;
    t.from = this->to;
    t.to = this->from;
    t.trans = this->invtrans;
    t.invtrans = this->trans;
    return t;
}

//=============================================================================================================

mne::Transform mne::Transform::combine(int from, int to, const mne::Transform& t1, const mne::Transform& t2)
{
    mne::Transform a, b;
    bool found = false;

    for (int swapped = 0; swapped < 2 && !found; swapped++) {
        const mne::Transform& s1 = (swapped == 0) ? t1 : t2;
        const mne::Transform& s2 = (swapped == 0) ? t2 : t1;

        if (s1.to == to && s2.from == from) {
            a = s1;
            b = s2;
            found = true;
        } else if (s1.from == to && s2.from == from) {
            a = s1.inverted();
            b = s2;
            found = true;
        } else if (s1.to == to && s2.to == from) {
            a = s1;
            b = s2.inverted();
            found = true;
        } else if (s1.from == to && s2.to == from) {
            a = s1.inverted();
            b = s2.inverted();
            found = true;
        }
    }

    if (!found || a.from != b.to) {
        mne::Log::critical("{} Cannot combine coordinate transforms", mne::placement_issue_tag(mne::PlacementIssue::FrameMismatch));
        return mne::Transform();
    }

    // Catenate: result = a * b (apply b first, then a)
    mne::Transform result;
    result.from = b.from;
    result.to = a.to;
    result.trans = matmul(a.trans, b.trans);
    set_last_row(result.trans);
    add_inverse(result);
    return result;
}

//=============================================================================================================

mne::Transform mne::Transform::from_cardinal_points(int from, int to,
                                                    const float* rL,
                                                    const float* rN,
                                                    const float* rR)
{
    const Vec3<float> left{rL[0], rL[1], rL[2]};
    const Vec3<float> nasion{rN[0], rN[1], rN[2]};
    const Vec3<float> right{rR[0], rR[1], rR[2]};
    const auto minus = [](const Vec3<float>& a, const Vec3<float>& b) {
        return Vec3<float>{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    };
    const auto unit = [](const Vec3<float>& v) {
        const float length = norm(v);
        return Vec3<float>{v[0] / length, v[1] / length, v[2] / length};
    };

    // The origin is the point between the ears that is next to the nasion; x points to the right ear, y to the nasion
    const Vec3<float> ears = minus(right, left);
    const float alpha = dot(minus(nasion, left), ears) / dot(ears, ears);
    Vec3<float> origin{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        origin[axis] = (1.0f - alpha) * left[axis] + alpha * right[axis];
    }
    const Vec3<float> x = unit(ears);
    const Vec3<float> y = unit(minus(nasion, origin));

    mne::Transform result;
    result.from = from;
    result.to = to;
    result.trans = make_transform(x, y, cross(x, y), origin);
    add_inverse(result);
    return result;
}

//=============================================================================================================

mne::Transform mne::Transform::procrustes_align(int from_frame,
                                                int to_frame,
                                                MatrixView<const float> fromPts,
                                                MatrixView<const float> toPts,
                                                VectorView<const float> w,
                                                float max_diff)
{
    const std::size_t count = fromPts.extent(0);
    if (count < 3 || fromPts.extent(1) != 3 || toPts.extent(0) != count || toPts.extent(1) != 3 || (!w.empty() && w.size() != count)) {
        Log::warning("Matching needs at least three pairs of points, and one weight for each pair if any.");
        return {};
    }
    const auto weight = [&w](std::size_t p) {
        return w.empty() ? 1.0 : static_cast<double>(w[p]);
    };
    double total = 0.0;
    bool valid = true;
    for (std::size_t p = 0; p < count; ++p) {
        valid = valid && std::isfinite(weight(p)) && weight(p) >= 0.0;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            valid = valid && std::isfinite(fromPts[p, axis]) && std::isfinite(toPts[p, axis]);
        }
        total += weight(p);
    }
    if (!valid || !(total > 0.0)) {
        Log::warning("Matching needs finite points and weights that are not negative.");
        return {};
    }

    // The pairs count by their weights everywhere, in the centroids too: only then is the weighted error the smallest
    Vec3<double> from0{}, to0{};
    for (std::size_t p = 0; p < count; ++p) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            from0[axis] += weight(p) / total * static_cast<double>(fromPts[p, axis]);
            to0[axis] += weight(p) / total * static_cast<double>(toPts[p, axis]);
        }
    }
    Mat3<double> covariance{}, u{}, vt{};
    Vec3<double> singular{};
    const auto S = matrix_view(covariance);
    for (std::size_t p = 0; p < count; ++p) {
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t i = 0; i < 3; ++i) {
                S[i, j] += weight(p) / total * (static_cast<double>(fromPts[p, i]) - from0[i]) * (static_cast<double>(toPts[p, j]) - to0[j]);
            }
        }
    }

    // The orthogonal Procrustes problem: R = V U' for S = U D V'
    if (!linalg::svd(matrix_view(std::as_const(covariance)), matrix_view(u), VectorView<double>(singular), matrix_view(vt)) || !(singular[1] > 1e-9 * singular[0])) {
        Log::warning("Points on a line do not determine a rotation.");
        return {};
    }
    // V U' is a mirror image in half the cases if the points are in a plane, as the three fiducials always are: the
    // direction of the smallest singular value is then arbitrary. Turning it makes the determinant +1.
    const double turn = determinant(u) * determinant(vt) < 0.0 ? -1.0 : 1.0;
    std::array<Vec3<double>, 3> columns{};
    Vec3<double> shift = to0;
    for (std::size_t column = 0; column < 3; ++column) {
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t k = 0; k < 3; ++k) {
                columns[column][row] += (k == 2 ? turn : 1.0) * vt[3 * row + k] * u[3 * k + column];
            }
            shift[row] -= columns[column][row] * from0[column];
        }
    }
    const Transform3D<double> fit = make_transform(columns[0], columns[1], columns[2], shift);

    // Every pair has to match
    for (std::size_t p = 0; p < count; ++p) {
        const Vec3<double> mapped = transform_point(fit, {static_cast<double>(fromPts[p, 0]), static_cast<double>(fromPts[p, 1]), static_cast<double>(fromPts[p, 2])});
        const double distance = std::hypot(static_cast<double>(toPts[p, 0]) - mapped[0], static_cast<double>(toPts[p, 1]) - mapped[1], static_cast<double>(toPts[p, 2]) - mapped[2]);
        if (distance > static_cast<double>(max_diff)) {
            Log::warning("Too large difference in matching : {:7.1f} > {:7.1f} mm", 1000.0 * distance, 1000.0f * max_diff);
            return {};
        }
    }
    return {from_frame, to_frame, matrix_cast<float>(fit)};
}

//=============================================================================================================

bool mne::operator==(const Transform& a, const Transform& b)
{
    const auto close = [](const Transform3D<float>& x, const Transform3D<float>& y) {
        double difference = 0.0, normX = 0.0, normY = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double p = static_cast<double>(x[i]);
            const double q = static_cast<double>(y[i]);
            difference += (p - q) * (p - q);
            normX += p * p;
            normY += q * q;
        }
        return difference <= 1e-8 * std::min(normX, normY);
    };
    return a.from == b.from && a.to == b.to && close(a.trans, b.trans) && close(a.invtrans, b.invtrans);
}
