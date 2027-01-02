//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     noise_whitener.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Definition of the NoiseWhitener class.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "noise_whitener.h"
#include "inv_convenience.h"
#include <mne/core/channel_name.h>
#include <mne/core/covariance.h>
#include <mne/core/evoked.h>
#include <mne/core/info.h>
#include <mne/fwd/forward.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Expected<NoiseWhitener> NoiseWhitener::compute(const Forward& fwd, const Covariance& noiseCov, const Info& info)
{
    NoiseWhitener whitener;
    for (const std::string& name : fwd.sol.row_names) {
        if (has_channel(info.ch_names, name) && !has_channel(info.bads, name) && has_channel(noiseCov.names, name) && !has_channel(noiseCov.bads, name)) {
            whitener.m_channels.push_back(name);
        }
    }
    if (whitener.m_channels.empty()) {
        return fail(ErrorCode::InvalidArgument, "the forward solution, the measurement and the noise covariance share no good channel");
    }
    whitener.m_matrix = compute_whitener(noiseCov.prepare_noise_cov(info, whitener.m_channels)).first;
    if (whitener.m_matrix.rows() != std::ssize(whitener.m_channels) || whitener.m_matrix.cols() != std::ssize(whitener.m_channels)) {
        return fail(ErrorCode::InvalidArgument, "a whitener of {} x {} for {} channels", whitener.m_matrix.rows(), whitener.m_matrix.cols(), whitener.m_channels.size());
    }
    return whitener;
}

//=============================================================================================================

Expected<Forward> NoiseWhitener::apply(const Forward& fwd) const
{
    Forward whitened = fwd.pick_channels(m_channels);
    if (whitened.sol.row_names != m_channels || static_cast<Eigen::Index>(whitened.sol.data.extent(0)) != m_matrix.rows()) {
        return fail(ErrorCode::InvalidArgument, "the forward solution does not have the {} whitened channels in their order", m_channels.size());
    }
    const Eigen::MatrixXd product = m_matrix * Eigen::Map<const Eigen::MatrixXd>(whitened.sol.data.data_handle(), static_cast<Eigen::Index>(whitened.sol.data.extent(0)), static_cast<Eigen::Index>(whitened.sol.data.extent(1)));
    whitened.sol.data = mne::to_matrix(mne::MatrixView<const double>(product.data(), static_cast<std::size_t>(product.rows()), static_cast<std::size_t>(product.cols())));
    return whitened;
}

//=============================================================================================================

Expected<Evoked> NoiseWhitener::apply(const Evoked& evoked) const
{
    Evoked whitened = evoked.pick_channels(m_channels);
    if (!std::ranges::equal(whitened.info.ch_names, m_channels, [](const std::string& a, const std::string& b) { return same_channel(a, b); }) ||
        static_cast<Eigen::Index>(whitened.data.extent(0)) != m_matrix.rows()) {
        return fail(ErrorCode::InvalidArgument, "the evoked data '{}' do not have the {} whitened channels in their order", evoked.comment, m_channels.size());
    }
    {
        const Eigen::MatrixXd value = m_matrix * Eigen::Map<const Eigen::MatrixXd>(whitened.data.data_handle(), static_cast<Eigen::Index>(whitened.data.extent(0)), static_cast<Eigen::Index>(whitened.data.extent(1)));
        whitened.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }
    return whitened;
}

//=============================================================================================================

Expected<mne::Matrix<double>> NoiseWhitener::apply(mne::MatrixView<const double> data, const StringList& rowNames) const
{
    if (rowNames.size() != data.extent(0)) {
        return fail(ErrorCode::InvalidArgument, "{} channel names for {} rows of data", rowNames.size(), data.extent(0));
    }
    std::vector<Eigen::Index> rows;
    rows.reserve(m_channels.size());
    for (const std::string& name : m_channels) {
        const int row = channel_index(rowNames, name);
        if (row < 0) {
            return fail(ErrorCode::InvalidArgument, "the data have no channel {}", name);
        }
        rows.push_back(row);
    }
    const Eigen::MatrixXd whitened = m_matrix * Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1)))(rows, Eigen::placeholders::all);
    return mne::to_matrix(mne::MatrixView<const double>(whitened.data(), static_cast<std::size_t>(whitened.rows()), static_cast<std::size_t>(whitened.cols())));
}
