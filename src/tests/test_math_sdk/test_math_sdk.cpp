//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_math_sdk.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Test the native C++23 SDK without any backend headers or libraries in the consumer.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/math/math.h>
#include "../common/mne_test.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

using namespace mne;
using namespace mne::linalg;

class TestMathSdk
{
public:
    void storage()
    {
        Matrix<int> a(2, 3);
        a[1, 2] = 17;
        const auto view = std::as_const(a).view();
        MNE_VERIFY(reinterpret_cast<std::uintptr_t>(view.data_handle()) % 64 == 0);
        MNE_COMPARE(view.data_handle()[5], 17);
        auto b = a;
        b[1, 2] = 21;
        MNE_COMPARE((a[1, 2]), 17);
        a = std::move(b);
        MNE_COMPARE((a[1, 2]), 21);
        MNE_VERIFY(b.view().empty());
        MNE_VERIFY_THROWS_EXCEPTION(std::length_error, Matrix<double>(std::numeric_limits<std::size_t>::max(), 2));
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, SparseMatrix<int>(2, {1}, {0}, {0, 2, 1}));
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, SparseMatrix<int>(2, {1, 2}, {1, 1}, {0, 2}));
    }

    void kernels()
    {
        double data[]{1, 4, 2, 5, 3, 6};
        const auto buffer = std::span(data);
        const auto borrowed = mne::checked_matrix_view(buffer, 2, 3, 1, 2);
        MNE_VERIFY(borrowed && borrowed->data_handle() == data);
        MNE_VERIFY(!mne::checked_matrix_view(buffer, 2, 3, 3, 1));
        MNE_VERIFY(!mne::checked_matrix_view(buffer, 2, 4, 1, 2));
        MNE_VERIFY(!mne::checked_matrix_view(buffer, 2, std::numeric_limits<std::size_t>::max(), 1, 2));
        const MatrixView<const double> a = *borrowed;
        Vector<double> x(3), y(2);
        x[0] = 1;
        x[1] = -1;
        x[2] = 2;
        MNE_VERIFY(matrix_vector_product(a, x.view(), y.view()));
        MNE_COMPARE(y[0], 5.0);
        MNE_COMPARE(y[1], 11.0);
        MNE_COMPARE(dot(y.view(), y.view()), 146.0);
        Matrix<double> gram(2, 2);
        gram[0, 1] = -7;
        MNE_VERIFY(symmetric_matrix_rank_k_update(2.0, a, gram.view(), lower_triangle));
        MNE_COMPARE((gram[1, 0]), 64.0);
        MNE_COMPARE((gram[0, 1]), -7.0);
        MNE_VERIFY(!matrix_product(a, a, gram.view()));
        MNE_COMPARE((gram[1, 0]), 64.0);
        Matrix<double> result(2, 3), check(2, 3);
        gram[0, 1] = 0;
        MNE_VERIFY(triangular_matrix_matrix_left_solve(gram.view(), lower_triangle, explicit_diagonal, a, result.view()));
        MNE_VERIFY(matrix_product(gram.view(), result.view(), check.view()));
        for (std::size_t i = 0; i < check.size(); ++i) {
            MNE_VERIFY(std::abs(check.data_handle()[i] - data[i]) < 1e-12);
        }
        gram[1, 1] = 0;
        MNE_VERIFY(!triangular_matrix_matrix_left_solve(gram.view(), upper_triangle, explicit_diagonal, a, result.view()));
        MNE_VERIFY(triangular_matrix_matrix_left_solve(gram.view(), upper_triangle, implicit_unit_diagonal, a, result.view()));
        MNE_COMPARE((result[1, 2]), 6.0);
    }

    void rankAndPseudoinverse()
    {
        Matrix<double> a(2, 3);
        MNE_COMPARE(Linalg::rank(a.view()), 0);

        // Only singular values strictly above the relative cutoff count.
        a[0, 0] = 8;
        a[1, 1] = 2;
        MNE_COMPARE(Linalg::rank(a.view(), 0.25), 1);
        MNE_COMPARE(Linalg::rank(a.view(), 0.125), 2);

        const auto inverse = Linalg::pinv(a.view());
        MNE_VERIFY(inverse.extent(0) == 3 && inverse.extent(1) == 2);
        for (std::size_t j = 0; j < 2; ++j) {
            for (std::size_t i = 0; i < 3; ++i) {
                const double expected = i == j ? 1.0 / a[j, j] : 0.0;
                MNE_VERIFY((std::abs(inverse[i, j] - expected) < 1e-12));
            }
        }

        const Matrix<double> empty(3, 0);
        const auto emptyInverse = Linalg::pinv(empty.view());
        MNE_VERIFY(emptyInverse.extent(0) == 0 && emptyInverse.extent(1) == 3);
    }

    void rectangularBlocks()
    {
        // Two 2 x 3 blocks, stored by column.
        const double data[]{1, 7, 2, 8, 3, 9, 4, 10, 5, 11, 6, 12};
        const MatrixView<const double> a(data, 2, 6);
        const auto blocks = Linalg::make_block_diag(a, 3);
        MNE_VERIFY(blocks.extent(0) == 4 && blocks.extent(1) == 6);
        MNE_VERIFY(std::ranges::equal(blocks.outer_starts(), std::array{0, 2, 4, 6, 8, 10, 12}));
        MNE_VERIFY(std::ranges::equal(blocks.inner_indices(), std::array{0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3}));
        MNE_VERIFY(std::ranges::equal(blocks.values(), data));

        for (const int n : {0, -3, 4, 7}) {
            const auto invalid = Linalg::make_block_diag(a, n);
            MNE_VERIFY(invalid.extent(0) == 0 && invalid.extent(1) == 0);
        }
    }

    void invalidColumnKeys()
    {
        std::array keys{2.0, 1.0};
        std::array columns{10.0, 40.0, 20.0, 50.0, 30.0, 60.0};
        const auto originalKeys = keys;
        const auto originalColumns = columns;
        const MatrixView<double> matrix(columns.data(), 2, 3);
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, Linalg::sort<double>(keys, matrix, false));
        MNE_COMPARE(keys, originalKeys);
        MNE_COMPARE(columns, originalColumns);
    }

    void simplexMinimum()
    {
        // f(x, y) = 1 + (x - 2)^2 + (y + 3)^2 has a unique minimum at (2, -3).
        Matrix<double> vertices(3, 2);
        vertices[1, 0] = 1;
        vertices[2, 1] = 1;
        Vector<double> values(3);
        values[0] = 14;
        values[1] = 11;
        values[2] = 21;
        int calls = 0;
        const auto cost = [&calls](std::span<const double> x) {
            ++calls;
            return 1 + (x[0] - 2) * (x[0] - 2) + (x[1] + 3) * (x[1] + 3);
        };
        int evaluations = -1;
        MNE_VERIFY(SimplexAlgorithm::simplex_minimize<double>(vertices, values, 1e-12, 0.0, cost, 500, evaluations));
        MNE_COMPARE(evaluations, calls);
        const auto best = std::ranges::min_element(values.view()) - values.view().begin();
        MNE_VERIFY((std::hypot(vertices[best, 0] - 2, vertices[best, 1] + 3) < 1e-5));
        MNE_VERIFY(std::abs(values[best] - 1) < 1e-10);
    }

    void simplexReports()
    {
        float buffer[] = {0, 1, 0, 0, 0, 1};
        MatrixView<float> vertices(buffer, 3, 2);
        float values[] = {14, 11, 21};
        auto cost = [](std::span<const float> x) {
            return 1 + (x[0] - 2) * (x[0] - 2) + (x[1] + 3) * (x[1] + 3);
        };
        int reports = 0;
        bool initial = false, expanded = false;
        auto report = [&](int loop, std::span<const float> x, double low, double high, double distance) {
            ++reports;
            if (loop == 0)
                initial = x.size() == 2 && x[0] == 0 && x[1] == 0 && low == -1 && high == -1 && distance == 0;
            if (loop == 2)
                expanded = x[0] == 1.5f && x[1] == -2 && low == 2.25 && high == 14 && std::abs(distance - std::sqrt(2.0)) < 1e-12;
            return false; // The initial announcement is informational; the next report cancels.
        };
        int evaluations = -1;
        MNE_VERIFY(!SimplexAlgorithm::simplex_minimize<float>(vertices, values, 1e-5f, 1e-4f, cost, 500, evaluations, 1, report));
        MNE_VERIFY(initial && expanded);
        MNE_COMPARE(reports, 2);
        MNE_COMPARE(evaluations, 2);
        MNE_COMPARE(buffer[2], 1.5f);
        MNE_COMPARE(buffer[5], -2.0f);
        MNE_COMPARE(values[2], 2.25f); // Not moved to row zero, even on cancellation.
    }

    void simplexBudgetAndCollapse()
    {
        float buffer[] = {0, 2, 0, 0, 0, 2};
        MatrixView<float> vertices(buffer, 3, 2);
        std::array<float, 3> values{1, 2, 2};
        int evaluations = -1;
        int calls = 0;
        auto plateau = [&](std::span<const float> x) {
            ++calls;
            return x[0] == 0 && x[1] == 0 ? 1.0f : 2.0f;
        };
        // A rejected reflection and contraction trigger a complete shrink before the budget check.
        MNE_VERIFY(!SimplexAlgorithm::simplex_minimize<float>(vertices, values, 1e-5f, 0.0f, plateau, 1, evaluations));
        MNE_COMPARE(evaluations, 4);
        MNE_COMPARE(calls, 4);
        MNE_COMPARE(buffer[1], 1.0f);
        MNE_COMPARE(buffer[5], 1.0f);

        // All-zero costs cannot meet the relative criterion. The spatial check starts on iteration six.
        values.fill(0);
        auto zero = [](std::span<const float>) {
            return 0.0f;
        };
        MNE_VERIFY(SimplexAlgorithm::simplex_minimize<float>(vertices, values, 1e-5f, 2.0f, zero, 20, evaluations));
        MNE_COMPARE(evaluations, 10);
    }

    void simplexInvalidShape()
    {
        std::array<double, 6> buffer{0, 1, 0, 0, 0, 1};
        std::array<double, 3> values{3, 2, 1};
        const auto original = buffer;
        const auto costs = values;
        int evaluations = -1;
        int calls = 0;
        auto cost = [&](std::span<const double>) {
            return ++calls;
        };
        for (const auto vertices : {MatrixView<double>(buffer.data(), 2, 1), MatrixView<double>(buffer.data(), 2, 2)}) {
            MNE_VERIFY(!SimplexAlgorithm::simplex_minimize<double>(vertices, std::span(values).first(2), 1e-5, 0.0, cost, 10, evaluations));
            MNE_COMPARE(evaluations, 0);
        }
        const MatrixView<double> vertices(buffer.data(), 3, 2);
        MNE_VERIFY(!SimplexAlgorithm::simplex_minimize<double>(vertices, std::span(values).first(2), 1e-5, 0.0, cost, 10, evaluations));
        MNE_COMPARE(calls, 0);
        MNE_COMPARE(buffer, original);
        MNE_COMPARE(values, costs);
    }

    void offlineProducts()
    {
        Matrix<float> a(2, 3);
        a[1, 0] = 4;
        a[1, 2] = 3;
        const auto product = (a + a - a) * a.transpose();
        MNE_COMPARE((product[1, 1]), 25.0f);
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, static_cast<void>(a * a));
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, static_cast<void>(a - product));
    }

    void readableFormulas()
    {
        // Two centred channels: [-1, 0, 1] and [-2, 1, 1].
        Matrix<double> x(2, 3);
        x[0, 0] = -1;
        x[0, 2] = 1;
        x[1, 0] = -2;
        x[1, 1] = x[1, 2] = 1;
        const auto covariance = x * x.T() / 2;
        MNE_VERIFY((covariance[0, 0] == 1 && covariance[1, 1] == 3));
        MNE_VERIFY((covariance[0, 1] == 1.5 && covariance[1, 0] == 1.5));

        Vector<double> weights(3), observed(2);
        weights[0] = 2;
        weights[1] = -1;
        weights[2] = 3;
        observed[0] = 5;
        observed[1] = 1;
        const auto residual = observed - x * weights;
        MNE_VERIFY(residual[0] == 4 && residual[1] == 3);
        MNE_COMPARE(residual.norm(), 5.0);
        auto step = -0.5 * (x.T() * residual);
        MNE_VERIFY(step[0] == 5 && step[1] == -1.5 && step[2] == -3.5);
        const auto midpoint = (weights + (weights - step)) / 2;
        MNE_VERIFY(midpoint[0] == -0.5 && midpoint[1] == -0.25 && midpoint[2] == 4.75);
        weights += -step;
        weights -= step * 0.5;
        MNE_VERIFY(weights[0] == -5.5 && weights[1] == 1.25 && weights[2] == 8.25);

        auto update = 2 * x;
        update += x;
        update -= x;
        update /= 2;
        const auto delta = update + (-x);
        MNE_VERIFY((delta[1, 0] == 0 && delta[0, 2] == 0 && x[1, 0] == -2));
        MNE_VERIFY_THROWS_EXCEPTION(std::domain_error, update /= 0.0);
        MNE_VERIFY_THROWS_EXCEPTION(std::domain_error, step /= 0.0);
        MNE_VERIFY((update[1, 0] == -2 && step[0] == 5));
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, static_cast<void>(x * observed));
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, step += observed);
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, update += x.T());
        const Matrix<double> empty(2, 0);
        const auto zero = empty * Vector<double>{};
        MNE_VERIFY(zero.size() == 2 && zero[0] == 0 && zero[1] == 0);
    }

    void complexTranspose()
    {
        using C = std::complex<double>;
        Matrix<C> x(2, 1);
        x[0, 0] = C{0, 1};
        x[1, 0] = C{1, 2};
        const auto bilinear = x.T() * x;
        const auto gram = x * x.H();
        MNE_VERIFY((bilinear[0, 0] == C(-4, 4)));
        MNE_VERIFY((gram[0, 0] == C(1) && gram[1, 1] == C(5)));
        MNE_VERIFY((gram[0, 1] == C(2, 1) && gram[1, 0] == C(2, -1)));
        const auto rotated = (C{0, 1} * x) / 2;
        MNE_VERIFY((rotated[1, 0] == C(-1, 0.5) && x[1, 0] == C(1, 2)));
        MNE_VERIFY(std::abs(x.norm() - std::sqrt(6.0)) < 1e-14);
        for (const double scale : {1e-200, 1e200}) {
            MNE_VERIFY(std::abs((x * scale).norm() / scale - std::sqrt(6.0)) < 1e-14);
        }
    }

    template<typename T>
    void realFactors()
    {
        Matrix<T> a(2, 2), b(2, 2), vectors(2, 2), vt(2, 2);
        Vector<T> spectrum(2);
        const T tolerance = 32 * std::numeric_limits<T>::epsilon();
        a[0, 0] = 4;
        a[1, 1] = 9;
        b[0, 0] = 2;
        b[1, 1] = 3;
        MNE_VERIFY(svd(a.view(), vectors.view(), spectrum.view(), vt.view()));
        MNE_VERIFY(std::abs(spectrum[0] - 9) < tolerance && std::abs(spectrum[1] - 4) < tolerance);
        MNE_VERIFY(eigh(a.view(), spectrum.view(), vectors.view()));
        MNE_VERIFY(std::abs(spectrum[0] - 4) < tolerance && std::abs(spectrum[1] - 9) < tolerance);
        MNE_VERIFY(generalized_eigh(a.view(), b.view(), spectrum.view(), vectors.view()));
        MNE_VERIFY(std::abs(spectrum[0] - 2) < tolerance && std::abs(spectrum[1] - 3) < tolerance);
        MNE_VERIFY(cholesky(a.view(), vectors.view()));
        MNE_VERIFY((vectors[0, 0] == 2 && vectors[1, 1] == 3));
        MNE_VERIFY((a[0, 0] == 4 && a[1, 1] == 9 && b[1, 1] == 3));
    }

    void singleAndDouble()
    {
        realFactors<float>();
        realFactors<double>();
    }

    void complexFactors()
    {
        using C = std::complex<double>;
        Matrix<C> a(2, 2), b(2, 2), vectors(2, 2), l(2, 2);
        Vector<double> values(2);
        a[0, 0] = a[1, 1] = b[0, 0] = b[1, 1] = 2;
        a[0, 1] = C{0, 1};
        a[1, 0] = C{0, -1};
        b[0, 1] = b[1, 0] = 1;
        l[0, 1] = 99;
        MNE_VERIFY(cholesky(a.view(), l.view()));
        MNE_VERIFY((std::abs(l[0, 1]) == 0));
        MNE_VERIFY((std::abs(l[1, 0] * std::conj(l[0, 0]) - a[1, 0]) < 1e-12));
        MNE_VERIFY(eigh(a.view(), values.view(), vectors.view()));
        MNE_VERIFY(std::abs(values[0] - 1.0) < 1e-12 && std::abs(values[1] - 3.0) < 1e-12);
        MNE_VERIFY(generalized_eigh(a.view(), b.view(), values.view(), vectors.view()));
        const auto av = a * vectors;
        const auto bv = b * vectors;
        for (std::size_t j = 0; j < 2; ++j) {
            const double expected = (4.0 + (j == 0 ? -1 : 1) * std::sqrt(7.0)) / 3.0;
            MNE_VERIFY(std::abs(values[j] - expected) < 1e-12);
            for (std::size_t i = 0; i < 2; ++i) {
                MNE_VERIFY((std::abs(av[i, j] - expected * bv[i, j]) < 1e-12));
            }
            MNE_VERIFY((std::abs(std::conj(vectors[0, j]) * bv[0, j] + std::conj(vectors[1, j]) * bv[1, j] - 1.0) < 1e-12));
        }
        b[0, 0] = -1;
        MNE_VERIFY(!cholesky(b.view(), l.view()));
        MNE_VERIFY(!generalized_eigh(a.view(), b.view(), values.view(), vectors.view()));
        a[0, 1] = 0;
        MNE_VERIFY(!eigh(a.view(), values.view(), vectors.view()));
    }

    void complexThinSvd()
    {
        using C = std::complex<double>;
        Matrix<C> a(2, 3), u(2, 2), vt(2, 3);
        Vector<double> s(2);
        a[0, 2] = C{3, 4};
        a[1, 0] = C{0, -2};
        MNE_VERIFY(svd(a.view(), u.view(), s.view(), vt.view()));
        MNE_VERIFY(std::abs(s[0] - 5.0) < 1e-12 && std::abs(s[1] - 2.0) < 1e-12);
        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t j = 0; j < 3; ++j) {
                MNE_VERIFY((std::abs(u[i, 0] * s[0] * vt[0, j] + u[i, 1] * s[1] * vt[1, j] - a[i, j]) < 1e-12));
            }
        }
        a[1, 1] = std::numeric_limits<double>::quiet_NaN();
        MNE_VERIFY(!svd(a.view(), u.view(), s.view(), vt.view()));
    }

    void transforms()
    {
        // A quarter turn about z and a shift by (10, 20, 30), then twice the size: p = (1, 2, 3) -> (8, 21, 33) -> (16, 42, 66)
        constexpr auto turn = make_transform<double>({0, 1, 0}, {-1, 0, 0}, {0, 0, 1}, {10, 20, 30});
        constexpr auto grow = make_transform<double>({2, 0, 0}, {0, 2, 0}, {0, 0, 2}, {0, 0, 0});
        constexpr Vec3<double> p{1, 2, 3};
        static_assert(transform_point(turn, p) == Vec3<double>{8, 21, 33});
        static_assert(transform_direction(turn, p) == Vec3<double>{-2, 1, 3});
        static_assert(transform_point(matmul(grow, turn), p) == Vec3<double>{16, 42, 66});
        // The order matters: first twice the size, then the turn and shift
        static_assert(transform_point(matmul(turn, grow), p) == Vec3<double>{6, 22, 36});
        static_assert(matmul(turn, identity_transform<double>()) == turn);
        static_assert(transform_column(turn, 3) == Vec3<double>{10, 20, 30});
        MNE_COMPARE(norm(Vec3<double>{2, 3, 6}), 7.0);
        MNE_VERIFY((matrix_view(turn)[0, 3] == 10.0 && matrix_view(turn)[0, 1] == -1.0 && matrix_view(turn)[1, 0] == 1.0));

        // The rotation inverts to its transpose, in either precision
        const auto back = inverse(turn);
        MNE_VERIFY(back.has_value());
        MNE_VERIFY((*back == make_transform<double>({0, -1, 0}, {1, 0, 0}, {0, 0, 1}, {-20, 10, -30})));
        const auto single = inverse(matrix_cast<float>(turn));
        MNE_VERIFY(single && *single == matrix_cast<float>(*back));
    }

    void inverses()
    {
        // The exact inverse of this integer matrix, with zeros on the diagonal so that rows have to be exchanged
        const Mat4<double> a{0, 2, 1, 0, 1, 0, 0, 1, 2, 1, 0, 0, 0, 0, 1, 3};
        const auto inverted = inverse(a);
        MNE_VERIFY(inverted.has_value());
        const auto left = matmul(*inverted, a), right = matmul(a, *inverted);
        for (std::size_t i = 0; i < 16; ++i) {
            const double one = i % 5 == 0 ? 1.0 : 0.0;
            MNE_VERIFY(std::abs(left[i] - one) < 1e-14 && std::abs(right[i] - one) < 1e-14);
        }
        // Voxels of 1 mm stored in metres, far from the origin: the centre voxel is found to a thousandth of a voxel
        const auto voxelToRas = make_transform<float>({-1e-3f, 0, 0}, {0, 0, -1e-3f}, {0, 1e-3f, 0}, {1.128f, -2.128f, 3.128f});
        const auto rasToVoxel = inverse(voxelToRas);
        MNE_VERIFY(rasToVoxel.has_value());
        const Vec3<float> voxel = transform_point(*rasToVoxel, transform_point(voxelToRas, {128, 127, 126}));
        MNE_VERIFY(std::abs(voxel[0] - 128) < 1e-3f && std::abs(voxel[1] - 127) < 1e-3f && std::abs(voxel[2] - 126) < 1e-3f);

        // No inverse: a plane, and values that are not finite
        MNE_VERIFY(!inverse(make_transform<double>({1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {0, 0, 0})));
        MNE_VERIFY(!inverse(make_transform<float>({std::numeric_limits<float>::quiet_NaN(), 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0})));
        MNE_VERIFY(!inverse(make_transform<double>({1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {std::numeric_limits<double>::infinity(), 0, 0})));
        MNE_VERIFY(!inverse(make_transform<float>({1e-40f, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0})));
    }

    void comparesRelativeToTheSize()
    {
        const Vec3<float> a{0.03f, -0.04f, 0.12f}; // 0.13 m from the origin
        MNE_VERIFY(is_approx(a, a, 0.0f));
        // 0.01 mm of 130 mm is within a tolerance of 1e-4, 0.02 mm is not
        MNE_VERIFY(is_approx(a, Vec3<float>{0.03f, -0.04f, 0.12001f}, 1e-4f));
        MNE_VERIFY(!is_approx(a, Vec3<float>{0.03f, -0.04f, 0.12002f}, 1e-4f));
        MNE_VERIFY(!is_approx(a, Vec3<float>{-0.03f, 0.04f, -0.12f}, 1e-4f));
        // Only zeros are like zeros, and nothing is like a position that is not known
        MNE_VERIFY(is_approx(Vec3<float>{}, Vec3<float>{}, 1e-4f));
        MNE_VERIFY(!is_approx(Vec3<float>{}, Vec3<float>{1e-9f, 0.0f, 0.0f}, 1e-4f));
        const Vec3<float> unknown{0.03f, std::numeric_limits<float>::quiet_NaN(), 0.12f};
        MNE_VERIFY(!is_approx(unknown, unknown, 1e-4f) && !is_approx(a, unknown, 1e-4f));
        MNE_VERIFY(is_approx(identity_transform<double>(), identity_transform<double>(), 1e-12));
    }

    void borrowsPartsOfAMatrix()
    {
        Matrix<double> x(3, 4); // x[r, c] = 10 r + c
        for (std::size_t r = 0; r < 3; ++r) {
            for (std::size_t c = 0; c < 4; ++c) {
                x[r, c] = static_cast<double>(10 * r + c);
            }
        }
        const VectorView<double> second = column(x, 1);
        MNE_VERIFY(second.size() == 3 && second[0] == 1.0 && second[2] == 21.0);
        const auto last = row(x, 2);
        MNE_VERIFY(last.extent(0) == 4 && last[0] == 20.0 && last[3] == 23.0);
        const MatrixView<double> middle = columns(x, 1, 2);
        MNE_VERIFY((middle.extent(0) == 3 && middle.extent(1) == 2 && middle[0, 0] == 1.0 && middle[2, 1] == 22.0));
        const auto corner = block(x, 1, 2, 2, 2);
        MNE_VERIFY((corner.extent(0) == 2 && corner.extent(1) == 2 && corner[0, 0] == 12.0 && corner[1, 1] == 23.0));

        // They are views: a change is seen in the matrix. A copy is not
        const Matrix<double> copy = to_matrix(corner);
        corner[1, 0] = -1.0;
        second[0] = -2.0;
        last[3] = -3.0;
        MNE_VERIFY((x[2, 2] == -1.0 && x[0, 1] == -2.0 && x[2, 3] == -3.0 && middle[2, 1] == -1.0));
        MNE_VERIFY((copy.extent(0) == 2 && copy[1, 0] == 22.0 && copy[1, 1] == 23.0));

        const Matrix<double>& constant = x;
        static_assert(std::is_same_v<decltype(column(constant, 0)), VectorView<const double>>);
        static_assert(std::is_same_v<decltype(columns(constant, 0, 1)), MatrixView<const double>>);
        const Matrix<float> single = matrix_cast<float>(constant);
        MNE_VERIFY((single.extent(1) == 4 && single[1, 3] == 13.0f));
        MNE_VERIFY(columns(x, 4, 0).extent(1) == 0);
    }

    void writesMatricesByRows()
    {
        const Matrix<int> events{{10, 0, 1}, {20, 1, 0}};
        MNE_VERIFY((events.extent(0) == 2 && events.extent(1) == 3 && events[0, 2] == 1 && events[1, 0] == 20));
        MNE_VERIFY((events == Matrix<int>{{10, 0, 1}, {20, 1, 0}}));
        MNE_VERIFY((events != Matrix<int>{{10, 0, 1}, {20, 1, 2}}));
        MNE_VERIFY((events != Matrix<int>{{10, 0}, {1, 20}, {1, 0}})); // the same values in another shape
        bool refused = false;
        try {
            const Matrix<int> ragged{{1, 2}, {3}};
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        MNE_VERIFY(refused);

        const Matrix<double> gains = stack_rows(Matrix<double>{{1.0, 2.0}, {3.0, 4.0}}, Matrix<double>{{5.0, 6.0}});
        MNE_VERIFY((gains == Matrix<double>{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}}));
        MNE_VERIFY((filled_matrix<double>(1, 3, 0.5) == Matrix<double>{{0.5, 0.5, 0.5}}));
        MNE_VERIFY((identity_matrix<double>(2) == Matrix<double>{{1.0, 0.0}, {0.0, 1.0}}));
    }

    void solvesLinearSystems()
    {
        // 2 x + y = 3, x + 3 y = 5 has the solution 0.8, 1.4; the first pivot of the second system is zero
        const Matrix<double> a{{2.0, 1.0}, {1.0, 3.0}};
        const Matrix<double> b{{3.0}, {5.0}};
        Matrix<double> x(2, 1);
        MNE_VERIFY(linalg::solve<double>(a, b, x));
        MNE_VERIFY((std::abs(x[0, 0] - 0.8) < 1e-15 && std::abs(x[1, 0] - 1.4) < 1e-15));
        const Matrix<double> exchanged{{0.0, 1.0}, {1.0, 0.0}};
        MNE_VERIFY(linalg::solve<double>(exchanged, b, x));
        MNE_VERIFY((x == Matrix<double>{{5.0}, {3.0}}));
        const Matrix<double> identity = identity_matrix<double>(2);
        Matrix<double> inverse(2, 2);
        MNE_VERIFY(linalg::solve<double>(a, identity, inverse));
        MNE_VERIFY(is_approx(a * inverse, identity, 1e-15));

        const Matrix<double> singular{{1.0, 2.0}, {2.0, 4.0}};
        MNE_VERIFY(!linalg::solve<double>(singular, b, x));
        const Matrix<double> wide(2, 3);
        MNE_VERIFY(!linalg::solve<double>(wide, b, x));
    }
};

MNE_TEST_MAIN(TestMathSdk, MNE_TEST(storage), MNE_TEST(kernels), MNE_TEST(rankAndPseudoinverse), MNE_TEST(rectangularBlocks), MNE_TEST(invalidColumnKeys), MNE_TEST(simplexMinimum), MNE_TEST(simplexReports), MNE_TEST(simplexBudgetAndCollapse), MNE_TEST(simplexInvalidShape), MNE_TEST(offlineProducts), MNE_TEST(readableFormulas), MNE_TEST(complexTranspose), MNE_TEST(singleAndDouble), MNE_TEST(complexFactors), MNE_TEST(complexThinSvd), MNE_TEST(transforms), MNE_TEST(inverses), MNE_TEST(comparesRelativeToTheSize), MNE_TEST(borrowsPartsOfAMatrix), MNE_TEST(writesMatricesByRows), MNE_TEST(solvesLinearSystems))
