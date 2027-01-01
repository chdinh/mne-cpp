//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_source_morph.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for SourceMorph class.
 */

#include "../common/mne_test.h"
#include <mne/inv/morph/source_morph.h>
#include <mne/inv/source_estimate.h>

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <cmath>

using namespace mne;
using namespace Eigen;

class TestSourceMorph
{
public:
    void testComputeAndApply()
    {
        // Simple identity morph
        int nFrom = 5, nTo = 5, nTimes = 10;

        VectorXi vertsFrom(nFrom), vertsTo(nTo);
        for (int i = 0; i < nFrom; ++i)
            vertsFrom(i) = i;
        for (int i = 0; i < nTo; ++i)
            vertsTo(i) = i;

        // Identity sparse matrix
        Eigen::SparseMatrix<double> morphMap(nTo, nFrom);
        for (int i = 0; i < nTo; ++i)
            morphMap.insert(i, i) = 1.0;
        morphMap.makeCompressed();

        SourceMorph morph;
        morph.compute(make_indices<VertexIndex>(vertsFrom), make_indices<VertexIndex>(vertsTo), morphMap);
        MNE_VERIFY(morph.isComputed());
        MNE_COMPARE(morph.nVerticesTo(), nTo);

        // Create source estimate
        MatrixXd data = MatrixXd::Ones(nFrom, nTimes);
        SourceEstimate stc(data, make_indices<VertexIndex>(vertsFrom), 0.0f, 0.001f);

        SourceEstimate morphed = morph.apply(stc);

        MNE_VERIFY(!morphed.empty());
        MNE_COMPARE(morphed.data.rows(), static_cast<Index>(nTo));
        MNE_COMPARE(morphed.data.cols(), static_cast<Index>(nTimes));

        // Identity morph should preserve data
        MNE_VERIFY((morphed.data - data).norm() < 1e-10);
    }

    void testDownsampling()
    {
        // Morph from 10 to 5 vertices (average pairs)
        int nFrom = 10, nTo = 5, nTimes = 4;

        VectorXi vertsFrom(nFrom), vertsTo(nTo);
        for (int i = 0; i < nFrom; ++i)
            vertsFrom(i) = i;
        for (int i = 0; i < nTo; ++i)
            vertsTo(i) = i;

        Eigen::SparseMatrix<double> morphMap(nTo, nFrom);
        for (int i = 0; i < nTo; ++i) {
            morphMap.insert(i, 2 * i) = 0.5;
            morphMap.insert(i, 2 * i + 1) = 0.5;
        }
        morphMap.makeCompressed();

        SourceMorph morph;
        morph.compute(make_indices<VertexIndex>(vertsFrom), make_indices<VertexIndex>(vertsTo), morphMap);

        MatrixXd data = MatrixXd::Ones(nFrom, nTimes) * 4.0;
        SourceEstimate stc(data, make_indices<VertexIndex>(vertsFrom), 0.0f, 0.001f);

        SourceEstimate morphed = morph.apply(stc);

        MNE_COMPARE(morphed.data.rows(), static_cast<Index>(nTo));
        // Average of 4.0 and 4.0 should be 4.0
        MNE_VERIFY(std::abs(morphed.data(0, 0) - 4.0) < 1e-10);
    }

    void testNotComputed()
    {
        SourceMorph morph;
        MNE_VERIFY(!morph.isComputed());

        SourceEstimate stc;
        SourceEstimate result = morph.apply(stc);
        MNE_VERIFY(result.empty());
    }

    void testDimensionMismatch()
    {
        VectorXi vertsFrom(3), vertsTo(2);
        vertsFrom << 0, 1, 2;
        vertsTo << 0, 1;

        Eigen::SparseMatrix<double> morphMap(2, 3);
        morphMap.insert(0, 0) = 1.0;
        morphMap.insert(1, 1) = 1.0;
        morphMap.makeCompressed();

        SourceMorph morph;
        morph.compute(make_indices<VertexIndex>(vertsFrom), make_indices<VertexIndex>(vertsTo), morphMap);
        MNE_VERIFY(morph.isComputed());

        // Wrong number of source rows
        MatrixXd data = MatrixXd::Ones(5, 4); // 5 != 3
        SourceEstimate stc(data, index_range<VertexIndex>(5), 0.0f, 0.001f);

        SourceEstimate result = morph.apply(stc);
        MNE_VERIFY(result.empty());
    }

    void testPreservesMetadata()
    {
        int n = 3, nTimes = 5;
        VectorXi verts(n);
        for (int i = 0; i < n; ++i)
            verts(i) = i;

        Eigen::SparseMatrix<double> morphMap(n, n);
        for (int i = 0; i < n; ++i)
            morphMap.insert(i, i) = 1.0;
        morphMap.makeCompressed();

        SourceMorph morph;
        morph.compute(make_indices<VertexIndex>(verts), make_indices<VertexIndex>(verts), morphMap);

        MatrixXd data = MatrixXd::Random(n, nTimes);
        SourceEstimate stc(data, make_indices<VertexIndex>(verts), 0.1f, 0.002f);
        stc.method = InverseMethod::dSPM;
        stc.sourceSpaceType = SourceSpaceType::Surface;

        SourceEstimate morphed = morph.apply(stc);

        MNE_COMPARE(morphed.tmin, 0.1f);
        MNE_COMPARE(morphed.tstep, 0.002f);
        MNE_VERIFY(morphed.method == InverseMethod::dSPM);
        MNE_VERIFY(morphed.sourceSpaceType == SourceSpaceType::Surface);
    }

    void testEmptyInput()
    {
        VectorXi v(2);
        v << 0, 1;
        Eigen::SparseMatrix<double> m(2, 2);
        m.insert(0, 0) = 1.0;
        m.insert(1, 1) = 1.0;
        m.makeCompressed();

        SourceMorph morph;
        morph.compute(make_indices<VertexIndex>(v), make_indices<VertexIndex>(v), m);

        SourceEstimate empty;
        SourceEstimate result = morph.apply(empty);
        MNE_VERIFY(result.empty());
    }
};

MNE_TEST_MAIN(TestSourceMorph, MNE_TEST(testComputeAndApply), MNE_TEST(testDownsampling), MNE_TEST(testNotComputed), MNE_TEST(testDimensionMismatch), MNE_TEST(testPreservesMetadata), MNE_TEST(testEmptyInput))
