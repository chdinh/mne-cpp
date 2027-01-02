//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     named_matrix.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Christof Pieloth <pieloth@labp.htwk-leipzig.de>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Juan GPC <jgarciaprieto@mgh.harvard.edu>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>
 * @since    0.1.0
 * @date     September 2012
 * @brief    Matrix paired with row and column name lists, the on-disk form of FIFFB_PROJ_ITEM / FIFFB_MNE_NAMED_MATRIX payloads.
 *
 * Several FIFF blocks store a matrix whose rows and columns refer to
 * channel names (SSP projection vectors, CTF compensation matrices,
 * forward gain matrices, MNE noise-covariance whiteners, ...). The
 * on-disk representation is a @c FIFF_MNE_NROW + @c FIFF_MNE_NCOL pair
 * plus a dense or sparse matrix tag plus two string-list tags with the
 * row and column names. @ref mne::NamedMatrix bundles all of that into a
 * single object: the matrix and the two @c StringList name
 * vectors, with the same default-construction semantics as
 * @c numpy.zeros + name lists in @c mne.SourceEstimate / @c mne.Forward.
 */

#ifndef CORE_NAMED_MATRIX_H
#define CORE_NAMED_MATRIX_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "core_global.h"

#include <mne/math/matrix.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <algorithm>
#include <memory>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief FIFF named matrix: dense matrix plus row-name and column-name string lists.
 *
 * Used wherever the on-disk FIFF block pairs a matrix with channel-name
 * metadata: SSP projectors (@c FIFFB_PROJ_ITEM), CTF compensators
 * (@c FIFFB_MNE_CTF_COMP_DATA), forward gain matrices, MNE inverse
 * operators, noise covariances. The name lists let downstream code index
 * the matrix by name instead of by position, which is what the
 * @c pick_channels / @c apply_proj paths rely on.
 *
 * @snippet ex_core_api/main.cpp fiff_proj_usage
 */
class CORESHARED_EXPORT NamedMatrix
{
public:
    //=========================================================================================================
    /**
     * Default constructor.
     */
    NamedMatrix();

    //=========================================================================================================
    /**
     * Constructs named matrix with given parameters. (No plausibility check is performed)
     *
     * @param[in] p_nrow         Number of rows.
     * @param[in] p_ncol         Number of cols.
     * @param[in] p_row_names    Row names.
     * @param[in] p_col_names    Column names.
     * @param[in] p_data         Data of the named matrix.
     */
    explicit NamedMatrix(std::int32_t p_nrow,
                         std::int32_t p_ncol,
                         const StringList& p_row_names,
                         const StringList& p_col_names,
                         Matrix<double> p_data);

    //=========================================================================================================
    /**
     * Initializes the named matrix.
     */
    void clear();

    //=========================================================================================================
    /**
     * Returns true if named matrix contains no data.
     *
     * @return true if named matrix is empty.
     */
    inline bool empty() const;

    //ToDo return the transposed matrix instead of applying it to its members
    //=========================================================================================================
    /**
     * Transpose a named matrix (NamedMatrix)
     */
    void transpose_named_matrix();

    //=========================================================================================================
    /**
     * overloading the stream out operator<<
     *
     * @param[in] out                The stream to which the fiff projector should be assigned to.
     * @param[in] p_NamedMatrix  Fiff named matrix which should be assigned to the stream.
     *
     * @return the stream with the attached fiff named matrix.
     */
    friend std::ostream& operator<<(std::ostream& out, const mne::NamedMatrix& p_NamedMatrix);

    /**
     * Overloaded == operator to compare an object to this instance.
     *
     * @param[in] a    The object which should be compared to.
     * @param[in] b Right-hand named matrix.
     *
     * @return true if equal, false otherwise.
     */
    friend bool operator==(const NamedMatrix& a, const NamedMatrix& b);

public:
    std::int32_t nrow;    /**< Number of rows. */
    std::int32_t ncol;    /**< Number of columns. */
    StringList row_names; /**< Row names. */
    StringList col_names; /**< Column names. */
    Matrix<double> data;  /**< Matrix data. */
};

//=============================================================================================================
// INLINE DEFINITIONS
//=============================================================================================================

inline bool NamedMatrix::empty() const
{
    return !(this->data.size() > 0);
}

//=============================================================================================================

inline std::ostream& operator<<(std::ostream& out, const mne::NamedMatrix& p_NamedMatrix)
{
    // At most the first and the last three of a list
    const auto shorten = [&out](std::size_t count, const auto& print) {
        const std::size_t half = std::min<std::size_t>(count, 6) / 2;
        for (std::size_t i = 0; i < half; ++i) {
            print(i);
        }
        out << "... ";
        for (std::size_t i = count - half; i < count; ++i) {
            print(i);
        }
    };
    const auto& matrix = p_NamedMatrix;
    out << "#### Fiff Named Matrix ####\n\tnrow: " << matrix.nrow << "\n\tncol: " << matrix.ncol;
    out << "\n\trow_names " << matrix.row_names.size() << ":\n\t";
    shorten(matrix.row_names.size(), [&](std::size_t i) { out << matrix.row_names[i] << ' '; });
    out << "\n\tcol_names " << matrix.col_names.size() << ":\n\t";
    shorten(matrix.col_names.size(), [&](std::size_t i) { out << matrix.col_names[i] << ' '; });
    out << "\n\tdata " << matrix.data.extent(0) << " x " << matrix.data.extent(1) << ":\n\t";
    const auto row = [&](std::size_t r) {
        shorten(matrix.data.extent(1), [&](std::size_t c) { out << matrix.data[r, c] << ' '; });
        out << "\n\t";
    };
    if (matrix.data.extent(0) == 1) {
        row(0);
    } else {
        shorten(matrix.data.extent(0), row);
    }
    out << '\n';
    return out;
}

//=============================================================================================================

inline bool operator==(const NamedMatrix& a, const NamedMatrix& b)
{
    return (a.nrow == b.nrow &&
            a.ncol == b.ncol &&
            a.row_names == b.row_names &&
            a.col_names == b.col_names &&
            is_approx(a.data, b.data, 0.0001));
}
} // NAMESPACE

#endif // CORE_NAMED_MATRIX_H
