//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2017-2026 MNE-CPP Authors
 *
 * @file     fiff_sparse_matrix.h
 * @author   Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     January 2017
 * @brief    FIFF sparse matrix: column / row-compressed sparse storage.
 *
 * The FIFF matrix tag format supports three storage modes encoded in the
 * type word (see @ref fiff_tag.h): dense, column-compressed sparse
 * (@c MATRIX_CODING_CCS) and row-compressed sparse (@c MATRIX_CODING_RCS).
 * @ref mne::FIFFSparseMatrix is the in-memory representation of the two sparse
 * forms. It owns the value array, the index array and the pointer array
 * in the layout the FIFF stream produced, and exposes a conversion to
 * @ref SparseMatrix so downstream linear-algebra code can operate
 * on it directly. This is what backs large sparse blocks such as the
 * source-space adjacency, the SourceSpace patch matrices and the
 * volume-source-space neighbourhood matrices.
 */

#ifndef IO_FIFF_SPARSE_MATRIX_H
#define IO_FIFF_SPARSE_MATRIX_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/io/io_global.h>
#include "fiff_types.h"
#include "fiff_tag.h"
#include <mne/math/sparse_matrix.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <memory>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief Sparse FIFF matrix: CCS or RCS storage with the value / index / pointer triple as written by FIFFStream::write_float_sparse_*.
 *
 * Holds the three arrays the FIFF sparse-matrix tag stores on disk
 * (values, inner indices, outer pointers) and the (nrow, ncol, nnz)
 * shape, so it can be streamed in and out without conversion. Convert to
 * an mne::SparseMatrix for arithmetic and back for serialization.
 *
 * @snippet ex_core_api/main.cpp fiff_sparse_matrix_usage
 */
class IOSHARED_EXPORT FIFFSparseMatrix
{
public:
    //=========================================================================================================
    /**
     * Constructs an empty FIFFSparseMatrix.
     */
    FIFFSparseMatrix();

    //=========================================================================================================
    /**
     * Takes a sparse matrix over for writing it.
     *
     * @param[in] matrix    The matrix.
     * @param[in] storage   FIFF storage coding (FIFFTS_MC_RCS or FIFFTS_MC_CCS).
     */
    explicit FIFFSparseMatrix(mne::SparseMatrix<float> matrix, mne::fiff_int_t storage = FIFFTS_MC_RCS);

    //=========================================================================================================
    /**
     * Default copy constructor.
     *
     * @param[in] mat   Sparse matrix to copy.
     */
    FIFFSparseMatrix(const FIFFSparseMatrix& mat) = default;

    //=========================================================================================================
    /**
     * Default move constructor.
     *
     * @param[in] mat   Sparse matrix to move from; left in a valid but unspecified state.
     */
    FIFFSparseMatrix(FIFFSparseMatrix&& mat) = default;

    //=========================================================================================================
    /**
     * Default copy-assignment operator.
     *
     * @return Reference to this object.
     */
    FIFFSparseMatrix& operator=(const FIFFSparseMatrix&) = default;

    //=========================================================================================================
    /**
     * Default move-assignment operator.
     *
     * @return Reference to this object.
     */
    FIFFSparseMatrix& operator=(FIFFSparseMatrix&&) = default;

    //=========================================================================================================
    /**
     * Default destructor.
     */
    ~FIFFSparseMatrix() = default;

    /** @return The matrix, compressed by columns whatever the coding in the file is. */
    [[nodiscard]] const mne::SparseMatrix<float>& matrix() const noexcept
    {
        return m_matrix;
    }

    /**
     * Number of rows.
     * @return Row count of the matrix.
     */
    inline int rows() const
    {
        return static_cast<int>(m_matrix.extent(0));
    }

    /**
     * Number of columns.
     * @return Column count of the matrix.
     */
    inline int cols() const
    {
        return static_cast<int>(m_matrix.extent(1));
    }

    /**
     * Number of stored non-zero elements.
     * @return Count of explicitly stored entries in the matrix.
     */
    inline int nonZeros() const
    {
        return static_cast<int>(m_matrix.values().size());
    }

    //============================= fiff_sparse.c =============================

    /**
     * Interpret dimensions and nz from matrix data.
     *
     * @param[in] tag   The tag containing sparse matrix data.
     *
     * @return A vector with the matrix dimension info, or empty on error.
     */
    static std::vector<int> fiff_get_matrix_sparse_dims(const mne::FIFFTag& tag);

    /**
     * Conversion of tag data into the standard sparse representation.
     *
     * @param[in] tag   The tag containing sparse matrix data.
     *
     * @return A unique pointer to the newly constructed FIFFSparseMatrix, or nullptr on error.
     */
    static std::unique_ptr<FIFFSparseMatrix> fiff_get_float_sparse_matrix(const mne::FIFFTag& tag);

    //============================= mne_sparse_matop.c =============================

    /**
     * Add the upper triangle to a lower-triangular sparse RCS matrix.
     *
     * @return A unique pointer to the newly constructed FIFFSparseMatrix with both triangles.
     */
    std::unique_ptr<FIFFSparseMatrix> mne_add_upper_triangle_rcs();

    /**
     * Extract only the lower triangle (including diagonal) from a square RCS matrix.
     *
     * @return A unique pointer to the newly constructed FIFFSparseMatrix with lower-triangle elements.
     */
    std::unique_ptr<FIFFSparseMatrix> pickLowerTriangleRcs() const;

    /**
     * Check whether this sparse matrix is empty (no non-zero elements).
     *
     * @return true if the matrix has no data.
     */
    inline bool empty() const;

public:
    mne::fiff_int_t coding; /**< FIFF coding type (FIFFTS_MC_RCS or FIFFTS_MC_CCS). Used for serialization only. */

private:
    mne::SparseMatrix<float> m_matrix; /**< The sparse matrix data. */
};

//=============================================================================================================
// INLINE DEFINITIONS
//=============================================================================================================

inline bool FIFFSparseMatrix::empty() const
{
    return m_matrix.values().empty();
}

} // NAMESPACE mne_io

#endif // IO_FIFF_SPARSE_MATRIX_H
