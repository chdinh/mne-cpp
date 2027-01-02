//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     matrix.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Native numeric storage, column-major views, fixed geometry and sparse columns.
 */

#ifndef MATH_MATRIX_H
#define MATH_MATRIX_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "math_global.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <mdspan>
#include <memory_resource>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace mne
{

/**
 * Validate the capacity and element strides before borrowing a column-major matrix. The caller owns the storage.
 * @param[in] storage Contiguous CPU memory of the requested scalar type.
 * @param[in] rows Number of rows.
 * @param[in] columns Number of columns.
 * @param[in] row_stride Distance between rows in elements.
 * @param[in] column_stride Distance between columns in elements.
 * @return A non-owning view, or nullopt if the layout or storage length is incompatible.
 * @since 3.0.0
 */
template<typename T, std::size_t Extent>
[[nodiscard]] constexpr std::optional<MatrixView<T>> checked_matrix_view(std::span<T, Extent> storage, std::size_t rows, std::size_t columns,
                                                                         std::size_t row_stride, std::size_t column_stride) noexcept
{
    if (rows && columns && ((rows > 1 && row_stride != 1) || (columns > 1 && column_stride != rows) || columns > storage.size() / rows)) {
        return std::nullopt;
    }
    return MatrixView<T>(storage.data(), rows, columns);
}

/** Three Cartesian coordinates in x, y, z order. @since 3.0.0 */
template<typename T>
using Vec3 = std::array<T, 3>;

/** Column-major 3 by 3 linear map. @since 3.0.0 */
template<typename T>
using Mat3 = std::array<T, 9>;

/** Column-major 4 by 4 matrix. @since 3.0.0 */
template<typename T>
using Mat4 = std::array<T, 16>;

/** Homogeneous transform of column vectors, translation at indices 12, 13 and 14. @since 3.0.0 */
template<typename T>
using Transform3D = Mat4<T>;

namespace detail
{

// Keep the alignment constant across translation units compiled for different target CPUs.
template<typename T>
struct NumericAllocator
{
    using value_type = T;
    NumericAllocator() = default;
    template<typename U>
    NumericAllocator(const NumericAllocator<U>&) noexcept
    {
    }

    [[nodiscard]] T* allocate(std::size_t count)
    {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        return static_cast<T*>(std::pmr::new_delete_resource()->allocate(count * sizeof(T), 64));
    }

    void deallocate(T* data, std::size_t count) noexcept
    {
        std::pmr::new_delete_resource()->deallocate(data, count * sizeof(T), 64);
    }

    bool operator==(const NumericAllocator&) const noexcept = default;
};

MATHSHARED_EXPORT void validate_csc(std::size_t rows, std::size_t count, std::span<const int> indices, std::span<const int> starts);
} // namespace detail

template<typename T>
requires(ArithmeticScalar<T> || std::same_as<T, int>) class Vector;

/**
 * @brief Owning, value-initialized matrix.
 *
 * Borrow views only from lvalues; reassignment invalidates them.
 * For offline formulas, `A * B` is matrix multiplication and `A * x` applies A to a vector.
 * `A.T()` transposes; `A.H()` also conjugates. Scalar multiplication works on either side.
 * For example, `X * X.T() / (n - 1)` is the sample covariance of n centred real columns.
 * Use preallocated linalg kernels in real-time code.
 *
 * @snippet ex_math/main.cpp native_dense
 * @since 3.0.0
 */
template<typename Scalar>
requires(ArithmeticScalar<Scalar> || std::same_as<Scalar, int>) class Matrix
{
public:
    // Creating, copying and assigning are inline: whoever holds an Info or a PositionSet need not link mne_math
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t columns)
    : m_rows(rows)
    , m_columns(columns)
    {
        if (rows != 0 && columns > m_values.max_size() / rows) {
            throw std::length_error("Matrix dimensions exceed the storage limit");
        }
        m_values.resize(rows * columns);
    }

    /**
     * Writes a matrix row by row, as numpy.array([[...], [...]]): `{{10, 0, 1}, {20, 1, 0}}` has two rows.
     *
     * @param[in] rows   The rows, all of the same length; throws std::invalid_argument otherwise.
     * @since 3.0.0
     */
    Matrix(std::initializer_list<std::initializer_list<Scalar>> rows)
    : Matrix(rows.size(), rows.size() == 0 ? 0 : rows.begin()->size())
    {
        std::size_t r = 0;
        for (const auto& row : rows) {
            if (row.size() != m_columns) {
                throw std::invalid_argument("The rows of a matrix must have the same length.");
            }
            std::size_t c = 0;
            for (const Scalar& value : row) {
                m_values[r + m_rows * c++] = value;
            }
            ++r;
        }
    }

    Matrix(const Matrix&) = default;
    Matrix(Matrix&& other) noexcept
    : m_values(std::move(other.m_values))
    , m_rows(std::exchange(other.m_rows, 0))
    , m_columns(std::exchange(other.m_columns, 0))
    {
    }
    Matrix& operator=(Matrix other) noexcept
    {
        m_values.swap(other.m_values);
        std::swap(m_rows, other.m_rows);
        std::swap(m_columns, other.m_columns);
        return *this;
    }

    [[nodiscard]] MatrixView<Scalar> view() & noexcept
    {
        return MatrixView<Scalar>(m_values.data(), m_rows, m_columns);
    }
    [[nodiscard]] MatrixView<const Scalar> view() const& noexcept
    {
        return MatrixView<const Scalar>(m_values.data(), m_rows, m_columns);
    }
    MatrixView<const Scalar> view() const&& = delete;
    operator MatrixView<Scalar>() & noexcept
    {
        return view();
    }
    operator MatrixView<const Scalar>() const& noexcept
    {
        return view();
    }
    operator MatrixView<const Scalar>() const&& = delete;

    /** @return Whether both have the same shape and the same values. NaN equals nothing. @since 3.0.0 */
    friend bool operator==(const Matrix& a, const Matrix& b) noexcept
    {
        return a.m_rows == b.m_rows && a.m_columns == b.m_columns && std::ranges::equal(a.m_values, b.m_values);
    }

    [[nodiscard]] std::size_t extent(std::size_t axis) const noexcept
    {
        return view().extent(axis);
    }
    [[nodiscard]] std::size_t size() const noexcept
    {
        return m_values.size();
    }
    [[nodiscard]] Scalar* data_handle() noexcept
    {
        return m_values.data();
    }
    [[nodiscard]] const Scalar* data_handle() const noexcept
    {
        return m_values.data();
    }
    Scalar& operator[](std::size_t row, std::size_t column) noexcept
    {
        return view()[row, column];
    }
    const Scalar& operator[](std::size_t row, std::size_t column) const noexcept
    {
        return view()[row, column];
    }

    /**
     * Allocating, non-conjugating transpose for offline use.
     *
     * @return A new matrix with rows and columns exchanged.
     * @since 3.0.0
     */
    [[nodiscard]] MATHSHARED_EXPORT Matrix transpose() const requires ArithmeticScalar<Scalar>;
    /** @return Frobenius norm, scaled to avoid overflow and underflow of intermediate squares. @since 3.0.0 */
    [[nodiscard]] MATHSHARED_EXPORT decltype(std::abs(Scalar{})) norm() const requires ArithmeticScalar<Scalar>;
    /** @return Non-conjugating transpose, as in `X.T() * X`. @since 3.0.0 */
    [[nodiscard]] MATHSHARED_EXPORT Matrix T() const requires ArithmeticScalar<Scalar>;
    /** @return Hermitian (conjugate) transpose, as in `X.H() * X`. @since 3.0.0 */
    [[nodiscard]] MATHSHARED_EXPORT Matrix H() const requires ArithmeticScalar<Scalar>;
    /**
     * Allocating offline arithmetic. Incompatible dimensions throw std::invalid_argument.
     *
     * @param[in] rhs Matrix of the same shape.
     * @return Element-wise sum in independent storage.
     * @since 3.0.0
     */
    [[nodiscard]] MATHSHARED_EXPORT Matrix operator+(const Matrix& rhs) const requires ArithmeticScalar<Scalar>;
    /**
     * @param[in] rhs Matrix of the same dimensions.
     * @return Element-wise difference.
     * @since 3.0.0
     */
    [[nodiscard]] MATHSHARED_EXPORT Matrix operator-(const Matrix& rhs) const requires ArithmeticScalar<Scalar>;
    /**
     * @param[in] rhs Right factor with one row per column of the left factor.
     * @return Matrix product.
     * @since 3.0.0
     */
    [[nodiscard]] MATHSHARED_EXPORT Matrix operator*(const Matrix& rhs) const requires ArithmeticScalar<Scalar>;
    /**
     * @param[in] rhs Vector with one entry per matrix column.
     * @return Matrix-vector product with one entry per row.
     * @since 3.0.0
     */
    [[nodiscard]] MATHSHARED_EXPORT Vector<Scalar> operator*(const Vector<Scalar>& rhs) const requires ArithmeticScalar<Scalar>;
    /** @return A negated copy of this matrix. @since 3.0.0 */
    [[nodiscard]] MATHSHARED_EXPORT Matrix operator-() const requires ArithmeticScalar<Scalar>;
    /**
     * @param[in] rhs Matrix of the same shape to add.
     * @return This matrix after addition.
     * @since 3.0.0
     */
    MATHSHARED_EXPORT Matrix& operator+=(const Matrix& rhs) requires ArithmeticScalar<Scalar>;
    /**
     * @param[in] rhs Matrix of the same shape to subtract.
     * @return This matrix after subtraction.
     * @since 3.0.0
     */
    MATHSHARED_EXPORT Matrix& operator-=(const Matrix& rhs) requires ArithmeticScalar<Scalar>;
    /**
     * @param[in] factor Scalar multiplier.
     * @return This matrix after scaling.
     * @since 3.0.0
     */
    MATHSHARED_EXPORT Matrix& operator*=(Scalar factor) requires ArithmeticScalar<Scalar>;
    /**
     * @param[in] divisor Nonzero scalar. Zero throws std::domain_error before any change.
     * @return This matrix after division.
     * @since 3.0.0
     */
    MATHSHARED_EXPORT Matrix& operator/=(Scalar divisor) requires ArithmeticScalar<Scalar>;

private:
    std::vector<Scalar, detail::NumericAllocator<Scalar>> m_values;
    std::size_t m_rows = 0;
    std::size_t m_columns = 0;
};

/**
 * @brief Owning, value-initialized vector with the same alignment as Matrix.
 *
 * Use `y - A * x` for a residual or `x -= rate * gradient` for a step. Vector addition and
 * subtraction require equal lengths. Scalar multiplication works on either side.
 *
 * @snippet ex_math/main.cpp native_dense
 * @since 3.0.0
 */
template<typename T>
requires(ArithmeticScalar<T> || std::same_as<T, int>) class Vector
{
public:
    Vector() = default;
    explicit Vector(std::size_t size)
    : m_values(size)
    {
    }
    [[nodiscard]] VectorView<T> view() & noexcept
    {
        return m_values;
    }
    [[nodiscard]] VectorView<const T> view() const& noexcept
    {
        return m_values;
    }
    VectorView<const T> view() const&& = delete;
    operator VectorView<T>() & noexcept
    {
        return view();
    }
    operator VectorView<const T>() const& noexcept
    {
        return view();
    }
    operator VectorView<const T>() const&& = delete;
    [[nodiscard]] std::size_t size() const noexcept
    {
        return m_values.size();
    }
    [[nodiscard]] T* data_handle() noexcept
    {
        return m_values.data();
    }
    [[nodiscard]] const T* data_handle() const noexcept
    {
        return m_values.data();
    }
    T& operator[](std::size_t i) noexcept
    {
        return m_values[i];
    }
    const T& operator[](std::size_t i) const noexcept
    {
        return m_values[i];
    }

    /** @return Euclidean norm, scaled to avoid overflow and underflow of intermediate squares. @since 3.0.0 */
    [[nodiscard]] MATHSHARED_EXPORT decltype(std::abs(T{})) norm() const requires ArithmeticScalar<T>;
    /**
     * @param[in] rhs Vector of the same length.
     * @return Element-wise sum.
     * @since 3.0.0
     */
    [[nodiscard]] MATHSHARED_EXPORT Vector operator+(const Vector& rhs) const requires ArithmeticScalar<T>;
    /**
     * @param[in] rhs Vector of the same length.
     * @return Element-wise difference.
     * @since 3.0.0
     */
    [[nodiscard]] MATHSHARED_EXPORT Vector operator-(const Vector& rhs) const requires ArithmeticScalar<T>;
    /** @return A negated copy of this vector. @since 3.0.0 */
    [[nodiscard]] MATHSHARED_EXPORT Vector operator-() const requires ArithmeticScalar<T>;
    /**
     * @param[in] rhs Vector of the same length to add.
     * @return This vector after addition.
     * @since 3.0.0
     */
    MATHSHARED_EXPORT Vector& operator+=(const Vector& rhs) requires ArithmeticScalar<T>;
    /**
     * @param[in] rhs Vector of the same length to subtract.
     * @return This vector after subtraction.
     * @since 3.0.0
     */
    MATHSHARED_EXPORT Vector& operator-=(const Vector& rhs) requires ArithmeticScalar<T>;
    /**
     * @param[in] factor Scalar multiplier.
     * @return This vector after scaling.
     * @since 3.0.0
     */
    MATHSHARED_EXPORT Vector& operator*=(T factor) requires ArithmeticScalar<T>;
    /**
     * @param[in] divisor Nonzero scalar. Zero throws std::domain_error before any change.
     * @return This vector after division.
     * @since 3.0.0
     */
    MATHSHARED_EXPORT Vector& operator/=(T divisor) requires ArithmeticScalar<T>;

private:
    std::vector<T, detail::NumericAllocator<T>> m_values;
};

/**
 * @param[in] matrix Input matrix.
 * @param[in] factor Scalar multiplier.
 * @return Scaled matrix, reusing temporary storage.
 * @since 3.0.0
 */
template<ArithmeticScalar S>
[[nodiscard]] MATHSHARED_EXPORT Matrix<S> operator*(Matrix<S> matrix, std::type_identity_t<S> factor);
/**
 * @param[in] factor Scalar multiplier.
 * @param[in] matrix Input matrix.
 * @return Scaled matrix.
 * @since 3.0.0
 */
template<ArithmeticScalar S>
[[nodiscard]] MATHSHARED_EXPORT Matrix<S> operator*(std::type_identity_t<S> factor, Matrix<S> matrix);
/**
 * @param[in] matrix Input matrix.
 * @param[in] divisor Nonzero scalar. Zero throws std::domain_error.
 * @return Matrix of quotients.
 * @since 3.0.0
 */
template<ArithmeticScalar S>
[[nodiscard]] MATHSHARED_EXPORT Matrix<S> operator/(Matrix<S> matrix, std::type_identity_t<S> divisor);
/**
 * @param[in] vector Input vector.
 * @param[in] factor Scalar multiplier.
 * @return Scaled vector, reusing temporary storage.
 * @since 3.0.0
 */
template<ArithmeticScalar S>
[[nodiscard]] MATHSHARED_EXPORT Vector<S> operator*(Vector<S> vector, std::type_identity_t<S> factor);
/**
 * @param[in] factor Scalar multiplier.
 * @param[in] vector Input vector.
 * @return Scaled vector.
 * @since 3.0.0
 */
template<ArithmeticScalar S>
[[nodiscard]] MATHSHARED_EXPORT Vector<S> operator*(std::type_identity_t<S> factor, Vector<S> vector);
/**
 * @param[in] vector Input vector.
 * @param[in] divisor Nonzero scalar. Zero throws std::domain_error.
 * @return Vector of quotients.
 * @since 3.0.0
 */
template<ArithmeticScalar S>
[[nodiscard]] MATHSHARED_EXPORT Vector<S> operator/(Vector<S> vector, std::type_identity_t<S> divisor);

/**
 * A view of rows or columns that are not adjacent in memory: row() and block().
 *
 * @since 3.0.0
 */
template<typename T>
using StridedView = std::mdspan<T, std::dextents<std::size_t, 2>, std::layout_stride>;

/** The entries of one row, [0] to [columns - 1]. @since 3.0.0 */
template<typename T>
using RowView = std::mdspan<T, std::dextents<std::size_t, 1>, std::layout_stride>;

/**
 * Borrows one column, e.g. the channels at one sample: its entries are adjacent in memory.
 *
 * @param[in] matrix   The matrix, which must outlive the view.
 * @param[in] index    Its column, from 0.
 * @return The column.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] constexpr VectorView<T> column(MatrixView<T> matrix, std::size_t index) noexcept
{
    return VectorView<T>(matrix.data_handle() + index * matrix.extent(0), matrix.extent(0));
}

/**
 * Borrows adjacent columns, e.g. the samples of an epoch from a recording of channels x samples.
 *
 * @param[in] matrix   The matrix, which must outlive the view.
 * @param[in] first    The first column, from 0.
 * @param[in] count    How many; first + count is at most the number of columns.
 * @return All rows of these columns.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] constexpr MatrixView<T> columns(MatrixView<T> matrix, std::size_t first, std::size_t count) noexcept
{
    return MatrixView<T>(matrix.data_handle() + first * matrix.extent(0), matrix.extent(0), count);
}

/**
 * Borrows one row, e.g. the time course of a channel.
 *
 * @param[in] matrix   The matrix, which must outlive the view.
 * @param[in] index    Its row, from 0.
 * @return The row; its entries are as far apart as the matrix has rows.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] constexpr RowView<T> row(MatrixView<T> matrix, std::size_t index) noexcept
{
    using Extents = std::dextents<std::size_t, 1>;
    return RowView<T>(matrix.data_handle() + index, std::layout_stride::mapping<Extents>(Extents(matrix.extent(1)), std::array<std::size_t, 1>{matrix.extent(0)}));
}

/**
 * Borrows a rectangle, e.g. some channels of an epoch.
 *
 * @param[in] matrix        The matrix, which must outlive the view.
 * @param[in] firstRow      Its first row, from 0.
 * @param[in] firstColumn   Its first column, from 0.
 * @param[in] rowCount      How many rows.
 * @param[in] columnCount   How many columns.
 * @return The rectangle.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] constexpr StridedView<T> block(MatrixView<T> matrix, std::size_t firstRow, std::size_t firstColumn, std::size_t rowCount, std::size_t columnCount) noexcept
{
    using Extents = std::dextents<std::size_t, 2>;
    return StridedView<T>(matrix.data_handle() + firstColumn * matrix.extent(0) + firstRow,
                          std::layout_stride::mapping<Extents>(Extents(rowCount, columnCount), std::array<std::size_t, 2>{1, matrix.extent(0)}));
}

/**
 * Borrows one column of an owning matrix, which deduces no view by itself. A view of a temporary would dangle and does
 * not compile; the same holds for columns(), row() and block().
 *
 * @param[in] matrix   The matrix, which must outlive the view.
 * @param[in] index    Its column, from 0.
 * @return The column.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] VectorView<T> column(Matrix<T>& matrix, std::size_t index) noexcept
{
    return column(matrix.view(), index);
}

/**
 * Borrows one column of a constant matrix.
 *
 * @param[in] matrix   The matrix, which must outlive the view.
 * @param[in] index    Its column, from 0.
 * @return The column, read only.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] VectorView<const T> column(const Matrix<T>& matrix, std::size_t index) noexcept
{
    return column(matrix.view(), index);
}

template<typename T>
void column(const Matrix<T>&&, std::size_t) = delete;

/** @copydoc columns(MatrixView<T>, std::size_t, std::size_t) */
template<typename T>
[[nodiscard]] MatrixView<T> columns(Matrix<T>& matrix, std::size_t first, std::size_t count) noexcept
{
    return columns(matrix.view(), first, count);
}

/** @copydoc columns(MatrixView<T>, std::size_t, std::size_t) */
template<typename T>
[[nodiscard]] MatrixView<const T> columns(const Matrix<T>& matrix, std::size_t first, std::size_t count) noexcept
{
    return columns(matrix.view(), first, count);
}

template<typename T>
void columns(const Matrix<T>&&, std::size_t, std::size_t) = delete;

/** @copydoc row(MatrixView<T>, std::size_t) */
template<typename T>
[[nodiscard]] RowView<T> row(Matrix<T>& matrix, std::size_t index) noexcept
{
    return row(matrix.view(), index);
}

/** @copydoc row(MatrixView<T>, std::size_t) */
template<typename T>
[[nodiscard]] RowView<const T> row(const Matrix<T>& matrix, std::size_t index) noexcept
{
    return row(matrix.view(), index);
}

template<typename T>
void row(const Matrix<T>&&, std::size_t) = delete;

/** @copydoc block(MatrixView<T>, std::size_t, std::size_t, std::size_t, std::size_t) */
template<typename T>
[[nodiscard]] StridedView<T> block(Matrix<T>& matrix, std::size_t firstRow, std::size_t firstColumn, std::size_t rowCount, std::size_t columnCount) noexcept
{
    return block(matrix.view(), firstRow, firstColumn, rowCount, columnCount);
}

/** @copydoc block(MatrixView<T>, std::size_t, std::size_t, std::size_t, std::size_t) */
template<typename T>
[[nodiscard]] StridedView<const T> block(const Matrix<T>& matrix, std::size_t firstRow, std::size_t firstColumn, std::size_t rowCount, std::size_t columnCount) noexcept
{
    return block(matrix.view(), firstRow, firstColumn, rowCount, columnCount);
}

template<typename T>
void block(const Matrix<T>&&, std::size_t, std::size_t, std::size_t, std::size_t) = delete;

/**
 * @param[in] size   Number of rows and of columns.
 * @return The identity matrix.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] Matrix<T> identity_matrix(std::size_t size)
{
    Matrix<T> identity(size, size);
    for (std::size_t i = 0; i < size; ++i) {
        identity[i, i] = T{1};
    }
    return identity;
}

/**
 * @param[in] rows      Number of rows.
 * @param[in] columns   Number of columns.
 * @param[in] value     The value of every entry.
 * @return A matrix of one value, e.g. the weights of an average.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] Matrix<T> filled_matrix(std::size_t rows, std::size_t columns, std::type_identity_t<T> value)
{
    Matrix<T> filled(rows, columns);
    std::fill_n(filled.data_handle(), filled.size(), value);
    return filled;
}

/**
 * Puts one matrix below another, as numpy.vstack([above, below]), e.g. the gains of the EEG below those of the MEG.
 *
 * @param[in] above   The first rows.
 * @param[in] below   The rows that follow; as many columns. Throws std::invalid_argument otherwise.
 * @return Both in one matrix.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] Matrix<T> stack_rows(const Matrix<T>& above, const Matrix<T>& below)
{
    if (above.extent(1) != below.extent(1)) {
        throw std::invalid_argument("Matrices put below each other must have the same number of columns.");
    }
    Matrix<T> both(above.extent(0) + below.extent(0), above.extent(1));
    for (std::size_t c = 0; c < both.extent(1); ++c) {
        const auto joined = column(both, c);
        const auto next = std::ranges::copy(column(above, c), joined.begin()).out;
        std::ranges::copy(column(below, c), next);
    }
    return both;
}

/**
 * Compares two matrices relative to their size: |a - b| <= tolerance * min(|a|, |b|) in the Frobenius norm. Zeros are
 * only approximately equal to zeros, and nothing is to NaN.
 *
 * @param[in] a           A matrix.
 * @param[in] b           Another one, in the same unit.
 * @param[in] tolerance   Largest relative difference.
 * @return Whether they have the same shape and agree.
 * @since 3.0.0
 */
template<std::floating_point T>
[[nodiscard]] bool is_approx(MatrixView<const T> a, MatrixView<const T> b, std::type_identity_t<T> tolerance) noexcept
{
    if (a.extent(0) != b.extent(0) || a.extent(1) != b.extent(1)) {
        return false;
    }
    T difference{};
    T normA{};
    T normB{};
    for (std::size_t i = 0; i < a.extent(0) * a.extent(1); ++i) {
        const T x = a.data_handle()[i];
        const T y = b.data_handle()[i];
        difference += (x - y) * (x - y);
        normA += x * x;
        normB += y * y;
    }
    return difference <= tolerance * tolerance * std::min(normA, normB);
}

/** @copydoc is_approx(MatrixView<const T>, MatrixView<const T>, std::type_identity_t<T>) */
template<std::floating_point T>
[[nodiscard]] bool is_approx(const Matrix<T>& a, const Matrix<T>& b, std::type_identity_t<T> tolerance) noexcept
{
    return is_approx<T>(a.view(), b.view(), tolerance);
}

/**
 * Copies a view into a matrix of its own, e.g. a block that is changed or kept.
 *
 * @param[in] view   Any two-dimensional view.
 * @return Its entries.
 * @since 3.0.0
 */
template<typename T, typename Layout>
[[nodiscard]] Matrix<std::remove_const_t<T>> to_matrix(std::mdspan<T, std::dextents<std::size_t, 2>, Layout> view)
{
    Matrix<std::remove_const_t<T>> copy(view.extent(0), view.extent(1));
    for (std::size_t c = 0; c < view.extent(1); ++c) {
        for (std::size_t r = 0; r < view.extent(0); ++r) {
            copy[r, c] = view[r, c];
        }
    }
    return copy;
}

/**
 * @param[in] matrix   A matrix.
 * @return The same values in the precision @p To.
 * @since 3.0.0
 */
template<typename To, typename From>
[[nodiscard]] Matrix<To> matrix_cast(const Matrix<From>& matrix)
{
    Matrix<To> converted(matrix.extent(0), matrix.extent(1));
    std::transform(matrix.data_handle(), matrix.data_handle() + matrix.size(), converted.data_handle(), [](From value) { return static_cast<To>(value); });
    return converted;
}

/**
 * @brief Zero-based compressed sparse columns.
 *
 * Each column has strictly increasing row indices. Only values may be edited.
 *
 * @snippet ex_math/main.cpp native_sparse
 * @since 3.0.0
 */
template<typename T>
class SparseMatrix
{
public:
    /** An empty matrix without rows and columns. @since 3.0.0 */
    SparseMatrix() = default;

    /**
     * The number of columns is outer_starts.size() - 1. Throws std::invalid_argument for invalid CSC.
     *
     * @param[in] rows Row count.
     * @param[in] values Nonzero coefficients grouped by column.
     * @param[in] inner_indices Strictly increasing row numbers within each column.
     * @param[in] outer_starts Column offsets starting at zero and ending at the number of values.
     * @since 3.0.0
     */
    SparseMatrix(std::size_t rows, std::vector<T> values, std::vector<int> inner_indices, std::vector<int> outer_starts)
    : m_rows(rows)
    , m_values(std::move(values))
    , m_indices(std::move(inner_indices))
    , m_starts(std::move(outer_starts))
    {
        detail::validate_csc(rows, m_values.size(), m_indices, m_starts);
    }
    [[nodiscard]] std::size_t extent(std::size_t axis) const noexcept
    {
        return axis == 0 ? m_rows : (m_starts.empty() ? 0 : m_starts.size() - 1);
    }
    [[nodiscard]] std::span<T> values() noexcept
    {
        return m_values;
    }
    [[nodiscard]] std::span<const T> values() const noexcept
    {
        return m_values;
    }
    [[nodiscard]] std::span<const int> inner_indices() const noexcept
    {
        return m_indices;
    }
    [[nodiscard]] std::span<const int> outer_starts() const noexcept
    {
        return m_starts;
    }

private:
    std::size_t m_rows = 0;
    std::vector<T> m_values;
    std::vector<int> m_indices;
    std::vector<int> m_starts;
};
} // namespace mne

#endif // MATH_MATRIX_H
