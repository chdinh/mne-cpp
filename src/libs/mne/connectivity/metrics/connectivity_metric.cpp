//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2018-2026 MNE-CPP Authors
 *
 * @file     connectivity_metric.cpp
 * @author   Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    0.1.0
 * @date     January 2018
 * @brief    Implementation of @ref mne::ConnectivityMetric - holds the static control knobs (storage-mode flag and band-averaging window) shared by every mne_connectivity estimator.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "connectivity_metric.h"

#include "../network/connectivity_network.h"
#include <mne/core/position_set.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

ConnectivityMetric::ConnectivityMetric()
{
}

//=============================================================================================================

void ConnectivityMetric::add_nodes(ConnectivityNetwork& network, int count, const PositionSet& positions)
{
    network.reserve(static_cast<std::size_t>(count), static_cast<std::size_t>(count) * static_cast<std::size_t>(count));
    network.set_frame(positions.frame());
    for (int i = 0; i < count; ++i) {
        network.add_node(i < positions.size() ? Eigen::Vector3f(Eigen::Map<const Eigen::MatrixXf>(positions.rr().data_handle(), static_cast<Eigen::Index>(positions.rr().extent(0)), static_cast<Eigen::Index>(positions.rr().extent(1))).row(i).transpose()) : Eigen::Vector3f::Zero());
    }
}
