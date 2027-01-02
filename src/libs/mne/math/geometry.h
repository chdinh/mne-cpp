//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     geometry.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    Functions of the fixed geometry types: points, directions and homogeneous transforms.
 *
 * Coordinate transforms read as they are written on paper. A transform maps column vectors, so the one applied first
 * stands on the right:
 *
 * @code
 * const Transform3D<float> voxelToRas = volume.computeVox2Ras();
 * const Vec3<float> ras = transform_point(voxelToRas, {128.0f, 90.0f, 110.0f});
 * if (const auto rasToVoxel = inverse(voxelToRas)) {
 *     const Transform3D<float> headToVoxel = matmul(*rasToVoxel, headToRas);
 * }
 * @endcode
 */

#ifndef MATH_GEOMETRY_H
#define MATH_GEOMETRY_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "matrix.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <optional>
#include <utility>

namespace mne
{

/**
 * Borrows a fixed matrix as a view, for access by row and column: matrix_view(transform)[0, 3].
 *
 * @param[in] matrix   The matrix, which must outlive the view.
 * @return The 3 by 3 view.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] constexpr MatrixView<T> matrix_view(Mat3<T>& matrix) noexcept
{
    return MatrixView<T>(matrix.data(), 3, 3);
}

/** @copydoc matrix_view(Mat3<T>&) */
template<typename T>
[[nodiscard]] constexpr MatrixView<const T> matrix_view(const Mat3<T>& matrix) noexcept
{
    return MatrixView<const T>(matrix.data(), 3, 3);
}

/**
 * Borrows a fixed matrix as a view, for access by row and column: matrix_view(transform)[0, 3].
 *
 * @param[in] matrix   The matrix, which must outlive the view.
 * @return The 4 by 4 view.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] constexpr MatrixView<T> matrix_view(Mat4<T>& matrix) noexcept
{
    return MatrixView<T>(matrix.data(), 4, 4);
}

/** @copydoc matrix_view(Mat4<T>&) */
template<typename T>
[[nodiscard]] constexpr MatrixView<const T> matrix_view(const Mat4<T>& matrix) noexcept
{
    return MatrixView<const T>(matrix.data(), 4, 4);
}

/** A view of a temporary would dangle. */
template<typename T>
void matrix_view(const Mat3<T>&&) = delete;

/** A view of a temporary would dangle. */
template<typename T>
void matrix_view(const Mat4<T>&&) = delete;

/**
 * @param[in] a   A vector.
 * @param[in] b   Another one, in the same unit and frame.
 * @return Their scalar product.
 * @since 3.0.0
 */
template<std::floating_point T>
[[nodiscard]] constexpr T dot(const Vec3<T>& a, const Vec3<T>& b) noexcept
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/**
 * @param[in] a   A vector.
 * @param[in] b   Another one.
 * @return Their vector product: perpendicular to both, so that a, b and the product are right-handed.
 * @since 3.0.0
 */
template<std::floating_point T>
[[nodiscard]] constexpr Vec3<T> cross(const Vec3<T>& a, const Vec3<T>& b) noexcept
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

/**
 * @param[in] matrix   A linear map.
 * @return Its determinant: +1 for a rotation, negative if it exchanges left and right.
 * @since 3.0.0
 */
template<std::floating_point T>
[[nodiscard]] constexpr T determinant(const Mat3<T>& matrix) noexcept
{
    const auto& m = matrix;
    return m[0] * (m[4] * m[8] - m[7] * m[5]) - m[3] * (m[1] * m[8] - m[7] * m[2]) + m[6] * (m[1] * m[5] - m[4] * m[2]);
}

/**
 * @param[in] vector   A vector.
 * @return Its Euclidean length.
 * @since 3.0.0
 */
template<std::floating_point T>
[[nodiscard]] T norm(const Vec3<T>& vector) noexcept
{
    return std::sqrt(dot(vector, vector));
}

/**
 * @param[in] vector   A vector, e.g. a position in mm.
 * @param[in] factor   What to multiply it with, e.g. 1e-3.
 * @return The product, e.g. the position in m.
 * @since 3.0.0
 */
template<std::floating_point T>
[[nodiscard]] constexpr Vec3<T> scaled(const Vec3<T>& vector, std::type_identity_t<T> factor) noexcept
{
    return {vector[0] * factor, vector[1] * factor, vector[2] * factor};
}

/**
 * Compares two vectors or fixed matrices relative to their size: |a - b| <= tolerance * min(|a|, |b|). Zeros are only
 * approximately equal to zeros, and nothing is to NaN.
 *
 * @param[in] a           A vector or matrix.
 * @param[in] b           Another one of the same size, in the same unit and frame.
 * @param[in] tolerance   Largest relative difference.
 * @return Whether they agree.
 * @since 3.0.0
 */
template<std::floating_point T, std::size_t N>
[[nodiscard]] constexpr bool is_approx(const std::array<T, N>& a, const std::array<T, N>& b, T tolerance) noexcept
{
    T difference{};
    T normA{};
    T normB{};
    for (std::size_t i = 0; i < N; ++i) {
        difference += (a[i] - b[i]) * (a[i] - b[i]);
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    return difference <= tolerance * tolerance * (normA < normB ? normA : normB);
}

/**
 * @param[in] x        Image of the first axis.
 * @param[in] y        Image of the second axis.
 * @param[in] z        Image of the third axis.
 * @param[in] origin   Image of the origin: the translation.
 * @return The transform with these columns.
 * @since 3.0.0
 */
template<std::floating_point T>
[[nodiscard]] constexpr Transform3D<T> make_transform(const Vec3<T>& x, const Vec3<T>& y, const Vec3<T>& z, const Vec3<T>& origin) noexcept
{
    return {x[0], x[1], x[2], T{0}, y[0], y[1], y[2], T{0}, z[0], z[1], z[2], T{0}, origin[0], origin[1], origin[2], T{1}};
}

/**
 * @param[in] matrix   A fixed matrix or vector.
 * @return Whether no element is infinite or not a number, e.g. whether the inverse of a transform exists.
 * @since 3.0.0
 */
template<std::floating_point T, std::size_t N>
[[nodiscard]] bool is_finite(const std::array<T, N>& matrix) noexcept
{
    for (const T value : matrix) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

/** @return The transform that leaves every point where it is. @since 3.0.0 */
template<std::floating_point T>
[[nodiscard]] constexpr Transform3D<T> identity_transform() noexcept
{
    return make_transform<T>({1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0});
}

/**
 * @param[in] matrix   A fixed matrix, e.g. a single precision transform of a file.
 * @return The same matrix in the precision @p To, for calculations that need it.
 * @since 3.0.0
 */
template<std::floating_point To, std::floating_point From>
[[nodiscard]] constexpr Mat4<To> matrix_cast(const Mat4<From>& matrix) noexcept
{
    Mat4<To> converted{};
    for (std::size_t i = 0; i < 16; ++i) {
        converted[i] = static_cast<To>(matrix[i]);
    }
    return converted;
}

/**
 * @param[in] transform   A homogeneous transform.
 * @param[in] column      0, 1 or 2 for the image of an axis, 3 for the translation.
 * @return The first three rows of the column.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] constexpr Vec3<T> transform_column(const Transform3D<T>& transform, std::size_t column) noexcept
{
    return {transform[4 * column], transform[4 * column + 1], transform[4 * column + 2]};
}

/**
 * @param[in] transform   A homogeneous transform.
 * @return Its first three rows and columns: the rotation, with any scale.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] constexpr Mat3<T> linear_part(const Transform3D<T>& transform) noexcept
{
    return {transform[0], transform[1], transform[2], transform[4], transform[5], transform[6], transform[8], transform[9], transform[10]};
}

/**
 * Maps a direction: the translation does not apply.
 *
 * @param[in] transform   An affine transform.
 * @param[in] direction   The direction in the frame the transform starts from.
 * @return The direction in the frame it leads to; its length changes if the transform scales.
 * @since 3.0.0
 */
template<std::floating_point T>
[[nodiscard]] constexpr Vec3<T> transform_direction(const Transform3D<T>& transform, const Vec3<T>& direction) noexcept
{
    Vec3<T> mapped{};
    for (std::size_t row = 0; row < 3; ++row) {
        mapped[row] = transform[row] * direction[0] + transform[4 + row] * direction[1] + transform[8 + row] * direction[2];
    }
    return mapped;
}

/**
 * @param[in] transform   An affine transform.
 * @param[in] point       The point in the frame the transform starts from.
 * @return The point in the frame it leads to.
 * @since 3.0.0
 */
template<std::floating_point T>
[[nodiscard]] constexpr Vec3<T> transform_point(const Transform3D<T>& transform, const Vec3<T>& point) noexcept
{
    Vec3<T> mapped = transform_direction(transform, point);
    for (std::size_t row = 0; row < 3; ++row) {
        mapped[row] += transform[12 + row];
    }
    return mapped;
}

/**
 * @param[in] second   The transform applied last.
 * @param[in] first    The transform applied first.
 * @return The matrix product, which applies both.
 * @since 3.0.0
 */
template<std::floating_point T>
[[nodiscard]] constexpr Mat4<T> matmul(const Mat4<T>& second, const Mat4<T>& first) noexcept
{
    Mat4<T> product{};
    for (std::size_t column = 0; column < 4; ++column) {
        for (std::size_t inner = 0; inner < 4; ++inner) {
            for (std::size_t row = 0; row < 4; ++row) {
                product[4 * column + row] += second[4 * inner + row] * first[4 * column + inner];
            }
        }
    }
    return product;
}

/**
 * Inverts a 4 by 4 matrix by elimination with row pivoting, in double precision for either type.
 *
 * @param[in] matrix   The matrix.
 * @return The inverse, or nullopt if the matrix is singular or holds values that are not finite.
 * @since 3.0.0
 */
template<std::floating_point T>
[[nodiscard]] std::optional<Mat4<T>> inverse(const Mat4<T>& matrix) noexcept
{
    std::array<std::array<double, 8>, 4> rows{};
    for (std::size_t row = 0; row < 4; ++row) {
        for (std::size_t column = 0; column < 4; ++column) {
            rows[row][column] = static_cast<double>(matrix[4 * column + row]);
        }
        rows[row][4 + row] = 1.0;
    }
    for (std::size_t pivot = 0; pivot < 4; ++pivot) {
        std::size_t best = pivot;
        for (std::size_t row = pivot + 1; row < 4; ++row) {
            if (std::abs(rows[row][pivot]) > std::abs(rows[best][pivot])) {
                best = row;
            }
        }
        std::swap(rows[pivot], rows[best]);
        const double divisor = rows[pivot][pivot];
        if (!std::isfinite(divisor) || divisor == 0.0) {
            return std::nullopt;
        }
        for (double& value : rows[pivot]) {
            value /= divisor;
        }
        for (std::size_t row = 0; row < 4; ++row) {
            const double factor = rows[row][pivot];
            if (row == pivot || factor == 0.0) {
                continue;
            }
            for (std::size_t column = 0; column < 8; ++column) {
                rows[row][column] -= factor * rows[pivot][column];
            }
        }
    }
    Mat4<T> result{};
    for (std::size_t row = 0; row < 4; ++row) {
        for (std::size_t column = 0; column < 4; ++column) {
            result[4 * column + row] = static_cast<T>(rows[row][4 + column]);
            if (!std::isfinite(result[4 * column + row])) {
                return std::nullopt;
            }
        }
    }
    return result;
}

} // namespace mne

#endif // MATH_GEOMETRY_H
