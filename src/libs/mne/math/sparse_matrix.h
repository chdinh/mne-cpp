//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026-2027 MNE-CPP Authors
 *
 * @file     sparse_matrix.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    Builds sparse matrices from their entries and lists the entries of sparse matrices.
 */

#ifndef MATH_SPARSE_MATRIX_H
#define MATH_SPARSE_MATRIX_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "matrix.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <concepts>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

/**
 * One stored number of a sparse matrix.
 *
 * @snippet ex_math/main.cpp native_sparse
 *
 * @since 3.0.0
 */
template<typename T>
struct SparseEntry
{
    int row = 0;    /**< Its row, from 0. */
    int column = 0; /**< Its column, from 0. */
    T value{};      /**< The number. */
};

/**
 * Builds a sparse matrix from entries in any order, as scipy.sparse.coo_array(...).tocsc(). Repeated entries are summed.
 *
 * @param[in] rows      Number of rows.
 * @param[in] columns   Number of columns.
 * @param[in] entries   The stored numbers, within the matrix.
 * @return The matrix, compressed by columns.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] SparseMatrix<T> sparse_from_entries(std::size_t rows, std::size_t columns, std::vector<SparseEntry<T>> entries)
{
    std::ranges::stable_sort(entries, {}, [](const SparseEntry<T>& entry) { return std::pair(entry.column, entry.row); });
    std::vector<T> values;
    std::vector<int> inner;
    std::vector<int> starts(columns + 1, 0);
    values.reserve(entries.size());
    inner.reserve(entries.size());
    for (std::size_t k = 0; k < entries.size(); ++k) {
        if (k > 0 && entries[k - 1].column == entries[k].column && entries[k - 1].row == entries[k].row) {
            values.back() += entries[k].value;
            continue;
        }
        values.push_back(entries[k].value);
        inner.push_back(entries[k].row);
        ++starts.at(static_cast<std::size_t>(entries[k].column) + 1);
    }
    std::partial_sum(starts.begin(), starts.end(), starts.begin());
    return SparseMatrix<T>(rows, std::move(values), std::move(inner), std::move(starts));
}

/**
 * Lists the stored numbers of a sparse matrix, column by column and by ascending rows within a column.
 *
 * @param[in] matrix   The matrix.
 * @return Its entries.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] std::vector<SparseEntry<T>> sparse_entries(const SparseMatrix<T>& matrix)
{
    std::vector<SparseEntry<T>> entries;
    entries.reserve(matrix.values().size());
    for (std::size_t column = 0; column < matrix.extent(1); ++column) {
        for (int k = matrix.outer_starts()[column]; k < matrix.outer_starts()[column + 1]; ++k) {
            entries.push_back({matrix.inner_indices()[static_cast<std::size_t>(k)], static_cast<int>(column), matrix.values()[static_cast<std::size_t>(k)]});
        }
    }
    return entries;
}

/**
 * Writes a sparse matrix out, as scipy's toarray().
 *
 * @param[in] matrix   The matrix.
 * @return All its entries, 0 where none is stored.
 * @since 3.0.0
 */
template<typename T>
[[nodiscard]] Matrix<T> to_matrix(const SparseMatrix<T>& matrix)
{
    Matrix<T> dense(matrix.extent(0), matrix.extent(1));
    for (const SparseEntry<T>& entry : sparse_entries(matrix)) {
        dense[entry.row, entry.column] = entry.value;
    }
    return dense;
}

/**
 * Compares two sparse matrices relative to their size: |a - b| <= tolerance * min(|a|, |b|) in the Frobenius norm,
 * without writing them out. An entry that is not stored is 0.
 *
 * @param[in] a           A matrix.
 * @param[in] b           Another one, in the same unit.
 * @param[in] tolerance   Largest relative difference.
 * @return Whether they have the same shape and agree.
 * @since 3.0.0
 */
template<std::floating_point T>
[[nodiscard]] bool is_approx(const SparseMatrix<T>& a, const SparseMatrix<T>& b, std::type_identity_t<T> tolerance)
{
    if (a.extent(0) != b.extent(0) || a.extent(1) != b.extent(1)) {
        return false;
    }
    std::vector<SparseEntry<T>> entries = sparse_entries(a);
    for (const SparseEntry<T>& entry : sparse_entries(b)) {
        entries.push_back({entry.row, entry.column, -entry.value});
    }
    const auto squares = [](std::span<const T> values) {
        return std::inner_product(values.begin(), values.end(), values.begin(), T{});
    };
    const SparseMatrix<T> difference = sparse_from_entries(a.extent(0), a.extent(1), std::move(entries));
    return squares(difference.values()) <= tolerance * tolerance * std::min(squares(a.values()), squares(b.values()));
}

} // namespace mne

#endif // MATH_SPARSE_MATRIX_H
