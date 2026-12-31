//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     orica.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Online RLS whitening and recursive ICA with symmetric orthogonalization.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "orica_p.h"
#include <mne/math/linalg_kernels.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace mne::detail
{

struct ORICA::State
{
    Matrix<double> whitening;
    Matrix<double> weights;
    Vector<double> whitened;
    Vector<double> sources;
    std::uint64_t updates{0};

    explicit State(std::size_t channels)
    : whitening(channels, channels)
    , weights(channels, channels)
    , whitened(channels)
    , sources(channels)
    {
    }

    bool infer(std::span<const double> sample) noexcept MNE_NONBLOCKING
    {
        if (sample.size() != sources.size()) {
            return false;
        }
        for (double value : sample) {
            if (!std::isfinite(value)) {
                return false;
            }
        }
        if (!linalg::matrix_vector_product(whitening.view(), sample, whitened.view()) ||
            !linalg::matrix_vector_product(weights.view(), whitened.view(), sources.view())) {
            return false;
        }
        for (double value : sources.view()) {
            if (!std::isfinite(value)) {
                return false;
            }
        }
        return true;
    }

    bool update()
    {
        using Eigen::MatrixXd;
        using Eigen::VectorXd;
        const auto channels = static_cast<Eigen::Index>(sources.size());
        const Eigen::Map<const VectorXd> v(whitened.data_handle(), channels);
        const Eigen::Map<const VectorXd> y(sources.data_handle(), channels);
        static_assert(!MatrixXd::IsRowMajor);
        Eigen::Map<MatrixXd> m(whitening.data_handle(), channels, channels);
        Eigen::Map<MatrixXd> w(weights.data_handle(), channels, channels);

        // Hsu et al. (2016), Eq. 7 and II-B.3. A non-positive Eq. 4 denominator crosses a pole.
        const double lambda = 1.0 / (20.0 * static_cast<double>(v.size()) * std::pow(static_cast<double>(updates) + 1.0, 0.25));
        const double decay = 1.0 - lambda;
        const VectorXd score = -2.0 * y.array().tanh();
        const double denominator = decay + lambda * score.dot(y);
        if (!(denominator > std::sqrt(std::numeric_limits<double>::epsilon()))) {
            return false;
        }

        // Eqs. 1 and 4: factor out 1/(1-lambda) and evaluate both rank-one corrections on the old state.
        const double scale = lambda / (decay + lambda * v.squaredNorm());
        const MatrixXd nextWhitening = (m - scale * v * (v.transpose() * m)) / decay;
        const MatrixXd raw = (w - (lambda / denominator) * y * (score.transpose() * w)) / decay;
        const MatrixXd gram = raw * raw.transpose();
        if (!nextWhitening.allFinite() || !gram.allFinite()) {
            return false;
        }

        // Eq. 5: (raw raw^T)^(-1/2) raw. Do not commit a partially learned or singular update.
        VectorXd values(channels);
        MatrixXd vectors(channels, channels);
        if (!linalg::eigh(MatrixView<const double>(gram.data(), channels, channels), {values.data(), sources.size()},
                          MatrixView<double>(vectors.data(), channels, channels)) ||
            values[0] <= std::numeric_limits<double>::epsilon() * values[channels - 1]) {
            return false;
        }
        const MatrixXd nextWeights = vectors * values.array().rsqrt().matrix().asDiagonal() * vectors.transpose() * raw;
        if (!nextWeights.allFinite()) {
            return false;
        }
        m = nextWhitening;
        w = nextWeights;
        ++updates;
        return true;
    }
};

//=============================================================================================================

ORICA::ORICA(std::size_t channels)
{
    if (channels >= 2 && channels <= 64) {
        m_pState = std::make_unique<State>(channels);
        reset();
    }
}

ORICA::~ORICA() = default;

//=============================================================================================================

ORICA::ORICA(const ORICA& other)
: m_pState(other.m_pState ? std::make_unique<State>(*other.m_pState) : nullptr)
, m_bFrozen(other.m_bFrozen)
{
}

//=============================================================================================================

ORICA& ORICA::operator=(const ORICA& other)
{
    if (this != &other) {
        m_pState = other.m_pState ? std::make_unique<State>(*other.m_pState) : nullptr;
        m_bFrozen = other.m_bFrozen;
    }
    return *this;
}

//=============================================================================================================

std::uint64_t ORICA::updates() const noexcept
{
    return m_pState ? m_pState->updates : 0;
}

//=============================================================================================================

std::vector<ORICA::Match> ORICA::matchComponents(MatrixView<const double> reference, MatrixView<const double> candidate,
                                                 double minCorrelation, double minMargin)
{
    const auto channels = reference.extent(0);
    const auto samples = reference.extent(1);
    if (channels < 2 || channels > 64 || samples <= channels || candidate.extent(0) != channels || candidate.extent(1) != samples ||
        !(minCorrelation > 0 && minCorrelation <= 1 && minMargin > 0 && minMargin <= 1)) {
        return {};
    }
    // Normalize each row after scaling to avoid squaring raw EEG amplitudes.
    // Probe rank is assessed on the correlation matrix, independent of units.
    const auto normalize = [channels, samples](MatrixView<const double> traces, Matrix<double>& normalized) {
        for (std::size_t row = 0; row < channels; ++row) {
            double maximum = 0;
            for (std::size_t i = 0; i < samples; ++i) {
                if (!std::isfinite(traces[row, i])) {
                    return false;
                }
                maximum = std::max(maximum, std::abs(traces[row, i]));
            }
            if (maximum == 0) {
                return false;
            }
            double mean = 0;
            for (std::size_t i = 0; i < samples; ++i) {
                normalized[row, i] = traces[row, i] / maximum;
                mean += normalized[row, i];
            }
            mean /= static_cast<double>(samples);
            double sum = 0;
            for (std::size_t i = 0; i < samples; ++i) {
                const double centered = normalized[row, i] - mean;
                normalized[row, i] = centered;
                sum += centered * centered;
            }
            if (!(sum > 0)) {
                return false;
            }
            const double scale = 1.0 / std::sqrt(sum);
            for (std::size_t i = 0; i < samples; ++i) {
                normalized[row, i] *= scale;
            }
        }
        const auto correlation = normalized * normalized.T();
        Vector<double> values(channels);
        Matrix<double> axes(channels, channels);
        return linalg::eigh(correlation.view(), values.view(), axes.view()) &&
            values[0] > std::sqrt(std::numeric_limits<double>::epsilon()) * values[channels - 1];
    };
    Matrix<double> a(channels, samples), b(channels, samples);
    if (!normalize(reference, a) || !normalize(candidate, b)) {
        return {};
    }
    const auto correlation = a * b.T();
    std::vector<Match> result;
    result.reserve(channels);
    for (std::size_t row = 0; row < channels; ++row) {
        std::size_t best = 0;
        for (std::size_t j = 1; j < channels; ++j) {
            if (std::abs(correlation[row, j]) > std::abs(correlation[row, best])) {
                best = j;
            }
        }
        const double signedValue = std::clamp(correlation[row, best], -1.0, 1.0);
        const double strength = std::abs(signedValue);
        if (!(strength >= minCorrelation)) {
            return {};
        }
        // Both directions must select the same pair with the requested margin.
        // Never force an identity just to complete a permutation.
        for (std::size_t i = 0; i < channels; ++i) {
            if ((i != best && strength - std::abs(correlation[row, i]) < minMargin) ||
                (i != row && strength - std::abs(correlation[i, best]) < minMargin)) {
                return {};
            }
        }
        result.push_back({best, signedValue});
    }
    return result;
}

//=============================================================================================================

void ORICA::reset()
{
    if (m_pState) {
        const auto channels = m_pState->sources.size();
        for (std::size_t j = 0; j < channels; ++j) {
            for (std::size_t i = 0; i < channels; ++i) {
                m_pState->whitening[i, j] = m_pState->weights[i, j] = i == j ? 1.0 : 0.0;
            }
        }
        m_pState->updates = 0;
    }
    m_bFrozen = false;
}

//=============================================================================================================

void ORICA::setFrozen(bool frozen)
{
    m_bFrozen = frozen;
}

//=============================================================================================================

std::span<const double> ORICA::process(std::span<const double> sample)
{
    if (!m_pState || !m_pState->infer(sample) || (!m_bFrozen && !m_pState->update())) {
        return {};
    }
    return m_pState->sources.view();
}

//=============================================================================================================

std::span<const double> ORICA::processFrozen(std::span<const double> sample) noexcept MNE_NONBLOCKING
{
    if (!m_bFrozen || !m_pState || !m_pState->infer(sample)) {
        return {};
    }
    return m_pState->sources.view();
}

} // namespace mne::detail
