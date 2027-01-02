//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     display_correction.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Implementation of DisplayCorrection.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "display_correction.h"
#include <mne/core/compensation.h>
#include <mne/core/info.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/SparseCore>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

void DisplayCorrection::reset(int channels)
{
    m_projActive = false;
    m_compActive = false;
    m_proj = mne::Matrix<double>(0, 0);
    m_comp.resize(0, 0);
    m_sparseProj = Eigen::SparseMatrix<double>(channels, channels);
    m_sparseProj.setIdentity();
    m_sparseComp = m_sparseProj;
    m_sparseProjComp = m_sparseProj;
}

//=============================================================================================================

void DisplayCorrection::update_projection(const Info& info)
{
    m_projActive = std::ranges::any_of(info.projs, [](const Projection& proj) { return proj.active; });

    info.make_projector(m_proj);

    StringList emptyExclude;
    const std::vector<int> bads = info.bads.empty() ? std::vector<int>() : InfoBase::pick_channels(info.ch_names, info.bads, emptyExclude);
    for (Index j = 0; j < std::ssize(bads); ++j) {
        if (bads[j] < static_cast<Eigen::Index>(m_proj.extent(1))) {
            Eigen::Map<Eigen::MatrixXd>(m_proj.data_handle(), static_cast<Eigen::Index>(m_proj.extent(0)), static_cast<Eigen::Index>(m_proj.extent(1))).col(bads[j]).setZero();
        }
    }

    m_sparseProj = Eigen::Map<const Eigen::MatrixXd>(m_proj.data_handle(), static_cast<Eigen::Index>(m_proj.extent(0)), static_cast<Eigen::Index>(m_proj.extent(1))).sparseView();
    combine();
}

//=============================================================================================================

void DisplayCorrection::update_compensator(const Info& info, int to)
{
    m_compActive = to != 0;

    // Always from grade 0: the viewer receives uncompensated data and never re-applies to corrected data.
    Compensation comp;
    info.make_compensator(0, to, comp);
    m_comp = Eigen::Map<const Eigen::MatrixXd>(comp.data.data.data_handle(), static_cast<Eigen::Index>(comp.data.data.extent(0)), static_cast<Eigen::Index>(comp.data.data.extent(1)));

    m_sparseComp = m_comp.sparseView();
    combine();
}

//=============================================================================================================

MatrixXd DisplayCorrection::apply(const MatrixXd& data) const
{
    const bool doProj = m_projActive && data.cols() > 0 && data.rows() == static_cast<Eigen::Index>(m_proj.extent(1));
    const bool doComp = m_compActive && data.cols() > 0 && data.rows() == m_comp.cols();

    if (doComp) {
        return doProj ? MatrixXd(m_sparseProjComp * data) : MatrixXd(m_sparseComp * data);
    }
    return doProj ? MatrixXd(m_sparseProj * data) : data;
}

//=============================================================================================================

void DisplayCorrection::combine()
{
    if (m_sparseProj.cols() == m_sparseComp.rows()) {
        m_sparseProjComp = m_sparseProj * m_sparseComp;
    }
}
