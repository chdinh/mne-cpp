//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     robust_scaler.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Implementation of RobustScaler.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "robust_scaler.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <limits>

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

/** Drops the NaN of @p values and sorts the rest; returns how many remain. */
Index sort_finite(VectorXd& values)
{
    double* begin = values.data();
    double* end = std::remove_if(begin, begin + values.size(), [](double v) { return std::isnan(v); });
    std::sort(begin, end);
    return end - begin;
}

/** Linear interpolation as numpy's _lerp, exact at both ends. */
double lerp(double a, double b, double t)
{
    const double diff = b - a;
    return t >= 0.5 ? b - diff * (1.0 - t) : a + diff * t;
}

/** The percentile @p q of the first @p n sorted values (numpy's "linear" method). */
double sorted_percentile(const VectorXd& sorted, Index n, double q)
{
    if (n == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double virtualIndex = q / 100.0 * static_cast<double>(n - 1);
    const auto previous = std::clamp<Index>(static_cast<Index>(std::floor(virtualIndex)), 0, n - 1);
    const Index next = std::min<Index>(previous + 1, n - 1);
    return lerp(sorted(previous), sorted(next), virtualIndex - static_cast<double>(previous));
}

/** The median of the first @p n sorted values, the mean of the two middle ones for even n (numpy.median). */
double sorted_median(const VectorXd& sorted, Index n)
{
    if (n == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return n % 2 == 1 ? sorted(n / 2) : (sorted(n / 2 - 1) + sorted(n / 2)) / 2.0;
}

} // namespace

//=============================================================================================================
// MEMBER METHODS
//=============================================================================================================

RobustScaler::RobustScaler(double lowerPercentile, double upperPercentile)
: m_lowerPercentile(lowerPercentile)
, m_upperPercentile(upperPercentile)
{
}

//=============================================================================================================

void RobustScaler::fit(const MatrixXd& data)
{
    m_center.resize(data.rows());
    m_scale.resize(data.rows());
    VectorXd row;
    for (Index r = 0; r < data.rows(); ++r) {
        row = data.row(r).transpose();
        const Index n = sort_finite(row);
        m_center(r) = sorted_median(row, n);
        const double scale = sorted_percentile(row, n, m_upperPercentile) - sorted_percentile(row, n, m_lowerPercentile);
        // sklearn's _handle_zeros_in_scale: almost constant rows are only centred
        m_scale(r) = scale < 10.0 * std::numeric_limits<double>::epsilon() ? 1.0 : scale;
    }
}

//=============================================================================================================

MatrixXd RobustScaler::transform(const MatrixXd& data) const
{
    if (data.rows() != m_center.size()) {
        return data;
    }
    return (data.colwise() - m_center).array().colwise() / m_scale.array();
}

//=============================================================================================================

MatrixXd RobustScaler::fitTransform(const MatrixXd& data)
{
    fit(data);
    return transform(data);
}

//=============================================================================================================

double RobustScaler::percentile(VectorXd& values, double percentile)
{
    const Index n = sort_finite(values);
    return sorted_percentile(values, n, percentile);
}
