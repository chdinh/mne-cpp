//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     stc_loading_worker.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     March 2026
 * @brief    Background STC file parse plus per-hemisphere sparse interpolation matrix construction.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "stc_loading_worker.h"

#include <mne/viz/brain/brainsurface.h>
#include <mne/viz/brain/mesh_interpolation.h>
#include <mne/viz/brain/geometryinfo.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/SparseCore>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <utility>
#include <format>
#include <string>

namespace mne::viz
{

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

STCLoadingWorker::STCLoadingWorker(const std::filesystem::path& lhPath,
                                   const std::filesystem::path& rhPath,
                                   std::shared_ptr<const SurfaceGeometry> lhGeometry,
                                   std::shared_ptr<const SurfaceGeometry> rhGeometry,
                                   double cancelDist)
: m_lhPath(lhPath)
, m_rhPath(rhPath)
, m_lhGeometry(std::move(lhGeometry))
, m_rhGeometry(std::move(rhGeometry))
, m_cancelDist(cancelDist)
{
}

//=============================================================================================================

STCLoadingWorker::STCLoadingWorker(mne::SourceEstimate lhEstimate,
                                   mne::SourceEstimate rhEstimate,
                                   std::shared_ptr<const SurfaceGeometry> lhGeometry,
                                   std::shared_ptr<const SurfaceGeometry> rhGeometry,
                                   double cancelDist,
                                   InterpolationBuilder builder)
: m_lhGeometry(std::move(lhGeometry))
, m_rhGeometry(std::move(rhGeometry))
, m_cancelDist(cancelDist)
, m_builder(std::move(builder))
, m_stcLh(std::move(lhEstimate))
, m_stcRh(std::move(rhEstimate))
, m_hasLh(!m_stcLh.empty())
, m_hasRh(!m_stcRh.empty())
{
}

//=============================================================================================================

STCLoadingWorker::~STCLoadingWorker()
{
}

//=============================================================================================================

const mne::SourceEstimate& STCLoadingWorker::stcLh() const
{
    return m_stcLh;
}

//=============================================================================================================

const mne::SourceEstimate& STCLoadingWorker::stcRh() const
{
    return m_stcRh;
}

//=============================================================================================================

std::shared_ptr<Eigen::SparseMatrix<float>> STCLoadingWorker::interpolationMatLh() const
{
    return m_interpMatLh;
}

//=============================================================================================================

std::shared_ptr<Eigen::SparseMatrix<float>> STCLoadingWorker::interpolationMatRh() const
{
    return m_interpMatRh;
}

//=============================================================================================================

std::shared_ptr<Eigen::SparseMatrix<float>> STCLoadingWorker::computeInterpolationMatrix(
    const SurfaceGeometry& geometry,
    const std::vector<mne::VertexIndex>& vecSourceVertices,
    double cancelDist,
    const std::string& hemiLabel,
    int progressStart,
    int progressEnd)
{
    if (m_progressCallback) {
        m_progressCallback(progressStart, std::format("Computing {} geodesic interpolation...", hemiLabel));
    }

    const std::vector<Eigen::VectorXi> vecNeighbors = geometry.neighbors();

    // Use sparse SCDC+interpolation: runs Dijkstra per source vertex and directly
    // builds the sparse interpolation matrix without a dense intermediate distance table.
    // This produces identical results to the old scdc() + createInterpolationMat() pipeline
    // but uses ~18 MB instead of ~8.7 GB for a typical fsaverage source space.
    const int progressRange = progressEnd - progressStart;
    auto progressCallback = [this, &hemiLabel, progressStart, progressRange](int current, int total) {
        if (m_cancelled.load(std::memory_order_relaxed))
            return;
        int pct = progressStart + (progressRange * current) / total;
        if (m_progressCallback) {
            m_progressCallback(pct, std::format("{} geodesic interpolation {}/{}", hemiLabel, current, total));
        }
    };

    auto interpMat = mne::viz::GeometryInfo::scdcInterpolationMat(
        geometry.rr,
        vecNeighbors,
        vecSourceVertices,
        mne::viz::MeshInterpolation::cubic,
        cancelDist,
        progressCallback,
        &m_cancelled);

    if (m_cancelled.load(std::memory_order_relaxed))
        return std::shared_ptr<Eigen::SparseMatrix<float>>();

    if (m_progressCallback) {
        m_progressCallback(progressEnd, std::format("{} interpolation matrix ready", hemiLabel));
    }
    return interpMat;
}

//=============================================================================================================

void STCLoadingWorker::process()
{
    if (m_progressCallback) {
        m_progressCallback(0, std::string("Loading STC files..."));
    }

    // Load LH STC file
    if (!m_lhPath.empty()) {
        if (auto stc = mne::SourceEstimate::read(m_lhPath)) {
            m_stcLh = std::move(*stc);
            m_hasLh = true;
        } else {
            if (m_errorCallback) {
                m_errorCallback(std::format("Failed to read LH STC file: {}", stc.error().what()));
            }
        }
    }

    if (m_progressCallback) {
        m_progressCallback(5, std::string("Loading RH STC file..."));
    }

    // Load RH STC file
    if (!m_rhPath.empty()) {
        if (auto stc = mne::SourceEstimate::read(m_rhPath)) {
            m_stcRh = std::move(*stc);
            m_hasRh = true;
        } else {
            if (m_errorCallback) {
                m_errorCallback(std::format("Failed to read RH STC file: {}", stc.error().what()));
            }
        }
    }

    if (!m_hasLh && !m_hasRh) {
        if (m_errorCallback) {
            m_errorCallback(std::string("No STC data could be loaded."));
        }
        if (m_finishedCallback) {
            m_finishedCallback(false);
        }
        return;
    }

    if (m_cancelled.load(std::memory_order_relaxed)) {
        if (m_finishedCallback) {
            m_finishedCallback(false);
        }
        return;
    }

    // The interpolation matrices from the builder, as the library places the values of the sources
    if (m_builder) {
        for (const int hemi : {0, 1}) {
            const SurfaceGeometry* geometry = (hemi == 0 ? m_lhGeometry : m_rhGeometry).get();
            const mne::SourceEstimate& stc = hemi == 0 ? m_stcLh : m_stcRh;
            if (!(hemi == 0 ? m_hasLh : m_hasRh) || !geometry) {
                continue;
            }
            if (m_progressCallback) {
                m_progressCallback(hemi == 0 ? 10 : 50, std::format("Placing the {} sources on the surface...", hemi == 0 ? "LH" : "RH"));
            }
            auto matrix = m_builder(*geometry, hemi);
            if (matrix && matrix->cols() != stc.data.rows()) {
                matrix = mne::fail(mne::ErrorCode::InvalidArgument, "an interpolation matrix of {} columns for {} sources", matrix->cols(), stc.data.rows());
            }
            if (!matrix || m_cancelled.load(std::memory_order_relaxed)) {
                if (!matrix && m_errorCallback) {
                    m_errorCallback(matrix.error().what());
                }
                if (m_finishedCallback) {
                    m_finishedCallback(false);
                }
                return;
            }
            (hemi == 0 ? m_interpMatLh : m_interpMatRh) = std::make_shared<Eigen::SparseMatrix<float>>(std::move(*matrix));
        }
        if (m_progressCallback) {
            m_progressCallback(100, std::string("Complete"));
        }
        if (m_finishedCallback) {
            m_finishedCallback(true);
        }
        return;
    }

    // Compute LH interpolation matrix
    if (m_hasLh && m_lhGeometry) {
        const std::vector<mne::VertexIndex>& vecSourceVertices = m_stcLh.vertices;

        if (!vecSourceVertices.empty()) {
            m_interpMatLh = computeInterpolationMatrix(*m_lhGeometry, vecSourceVertices, m_cancelDist,
                                                       "LH", 10, 45);
            if (m_cancelled.load(std::memory_order_relaxed)) {
                if (m_finishedCallback) {
                    m_finishedCallback(false);
                }
                return;
            }
        }
    }

    // Compute RH interpolation matrix
    if (m_hasRh && m_rhGeometry) {
        const std::vector<mne::VertexIndex>& vecSourceVertices = m_stcRh.vertices;

        if (!vecSourceVertices.empty()) {
            m_interpMatRh = computeInterpolationMatrix(*m_rhGeometry, vecSourceVertices, m_cancelDist,
                                                       "RH", 50, 90);
            if (m_cancelled.load(std::memory_order_relaxed)) {
                if (m_finishedCallback) {
                    m_finishedCallback(false);
                }
                return;
            }
        }
    }

    if (m_progressCallback) {
        m_progressCallback(95, std::string("Finalizing..."));
    }
    if (m_progressCallback) {
        m_progressCallback(100, std::string("Complete"));
    }
    if (m_finishedCallback) {
        m_finishedCallback(true);
    }
}


//=============================================================================================================

void STCLoadingWorker::setProgressCallback(std::function<void(int, const std::string&)> callback)
{
    m_progressCallback = std::move(callback);
}

//=============================================================================================================

void STCLoadingWorker::setFinishedCallback(std::function<void(bool)> callback)
{
    m_finishedCallback = std::move(callback);
}

//=============================================================================================================

void STCLoadingWorker::setErrorCallback(std::function<void(const std::string&)> callback)
{
    m_errorCallback = std::move(callback);
}

} // namespace mne::viz
