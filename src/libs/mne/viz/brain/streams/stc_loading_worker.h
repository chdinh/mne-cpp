//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     stc_loading_worker.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     March 2026
 * @brief    Background worker that loads source-time-course (.stc) files and prepares per-hemisphere interpolation matrices.
 *
 * STCLoadingWorker pulls the LH and RH @c .stc files from disk in a
 * background thread, parses them into an @ref
 * mne::SourceEstimate per hemisphere and builds the sparse
 * vertex-to-source interpolation matrix using
 * @ref mne::viz::GeometryInfo::scdc "GeometryInfo::scdc" / @ref mne::viz::MeshInterpolation::createInterpolationMat "MeshInterpolation::createInterpolationMat"
 * with a configurable geodesic cancel distance.
 *
 * On completion the controller signals the GUI to attach the data
 * to the cortical surfaces, after which scrubbing and playback are
 * served by @ref mne::viz::SourceEstimateOverlay without any further I/O.
 */

#ifndef VIZ_STC_LOADING_WORKER_H
#define VIZ_STC_LOADING_WORKER_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/viz/viz_global.h>
#include <mne/base/error.h>
#include <mne/inv/source_estimate.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Sparse>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <functional>
#include <atomic>
#include <filesystem>
#include <memory>
#include <string>

//=============================================================================================================
// FORWARD DECLARATIONS
//=============================================================================================================

namespace mne::viz
{
struct SurfaceGeometry;
} // namespace mne::viz

namespace mne::viz
{
//=============================================================================================================
/**
 * STCLoadingWorker performs source estimate loading and interpolation matrix computation
 * in a background thread to avoid blocking the UI. It reads the immutable geometry of the surfaces as they were
 * loaded, never the surfaces themselves, which the drawing thread moves meanwhile.
 *
 * @brief Background worker that loads source estimate (STC) files and emits loaded data for visualization.
 */
class VIZSHARED_EXPORT STCLoadingWorker
{
public:
    /**
     * Builds the interpolation matrix of a hemisphere on the geometry of its surface as loaded: one row per vertex,
     * one column per row of the hemisphere's estimate. It runs on the loading thread.
     *
     * @since 3.0.0
     */
    using InterpolationBuilder = std::function<mne::Expected<Eigen::SparseMatrix<float>>(const SurfaceGeometry& geometry, int hemi)>;

    //=========================================================================================================
    /**
     * Constructor
     *
     * @param[in] lhPath         Path to left hemisphere STC file.
     * @param[in] rhPath         Path to right hemisphere STC file.
     * @param[in] lhGeometry     Geometry of the left hemisphere surface as loaded; null for none.
     * @param[in] rhGeometry     Geometry of the right hemisphere surface as loaded; null for none.
     * @param[in] cancelDist     Cancel distance for interpolation.
     */
    STCLoadingWorker(const std::filesystem::path& lhPath,
                     const std::filesystem::path& rhPath,
                     std::shared_ptr<const SurfaceGeometry> lhGeometry,
                     std::shared_ptr<const SurfaceGeometry> rhGeometry,
                     double cancelDist = 0.05);

    //=========================================================================================================
    /**
     * Constructor for estimates in memory: process() only computes the interpolation matrices.
     *
     * @param[in] lhEstimate     Estimate of the left hemisphere, its vertices rows of the left surface; empty for none.
     * @param[in] rhEstimate     Estimate of the right hemisphere, its vertices rows of the right surface; empty for none.
     * @param[in] lhGeometry     Geometry of the left hemisphere surface as loaded; null for none.
     * @param[in] rhGeometry     Geometry of the right hemisphere surface as loaded; null for none.
     * @param[in] cancelDist     Cancel distance for interpolation.
     * @param[in] builder        Builds the interpolation matrices; empty for the geodesic interpolation from the
     *                           vertices of the estimates.
     *
     * @since 3.0.0
     */
    STCLoadingWorker(mne::SourceEstimate lhEstimate,
                     mne::SourceEstimate rhEstimate,
                     std::shared_ptr<const SurfaceGeometry> lhGeometry,
                     std::shared_ptr<const SurfaceGeometry> rhGeometry,
                     double cancelDist = 0.05,
                     InterpolationBuilder builder = {});

    //=========================================================================================================
    /**
     * Destructor
     */
    ~STCLoadingWorker();

    //=========================================================================================================
    /**
     * Get the loaded left hemisphere source estimate.
     *
     * @return The left hemisphere source estimate.
     */
    const mne::SourceEstimate& stcLh() const;

    //=========================================================================================================
    /**
     * Get the loaded right hemisphere source estimate.
     *
     * @return The right hemisphere source estimate.
     */
    const mne::SourceEstimate& stcRh() const;

    //=========================================================================================================
    /**
     * Get the computed left hemisphere interpolation matrix.
     *
     * @return Shared pointer to the interpolation matrix.
     */
    std::shared_ptr<Eigen::SparseMatrix<float>> interpolationMatLh() const;

    //=========================================================================================================
    /**
     * Get the computed right hemisphere interpolation matrix.
     *
     * @return Shared pointer to the interpolation matrix.
     */
    std::shared_ptr<Eigen::SparseMatrix<float>> interpolationMatRh() const;

    //=========================================================================================================
    /**
     * Check if left hemisphere data was loaded.
     *
     * @return True if LH data is loaded.
     */
    bool hasLh() const
    {
        return m_hasLh;
    }

    //=========================================================================================================
    /**
     * Check if right hemisphere data was loaded.
     *
     * @return True if RH data is loaded.
     */
    bool hasRh() const
    {
        return m_hasRh;
    }

    //=========================================================================================================
    /**
     * Request cancellation of the current loading/interpolation.
     * Thread-safe; takes effect at the next progress check.
     */
    void requestCancel()
    {
        m_cancelled.store(true, std::memory_order_relaxed);
    }

    /** @return true if cancellation has been requested. */
    bool isCancelled() const
    {
        return m_cancelled.load(std::memory_order_relaxed);
    }

public:
    //=========================================================================================================
    /**
     * Perform the loading and computation work.
     * This slot should be called after moving the worker to a thread.
     */
    void process();

public:
    //=========================================================================================================
    /**
     * Set the callback for progress. Called to report progress. It runs on the thread that produced the result.
     *
     * @param[in] callback   Receives (percent, message); empty to drop the results.
     */
    void setProgressCallback(std::function<void(int, const std::string&)> callback);

    //=========================================================================================================
    /**
     * Set the callback for finished. Called when loading is complete. It runs on the thread that produced the result.
     *
     * @param[in] callback   Receives (success); empty to drop the results.
     */
    void setFinishedCallback(std::function<void(bool)> callback);

    //=========================================================================================================
    /**
     * Set the callback for error. Called when an error occurs. It runs on the thread that produced the result.
     *
     * @param[in] callback   Receives (message); empty to drop the results.
     */
    void setErrorCallback(std::function<void(const std::string&)> callback);

private:
    std::shared_ptr<Eigen::SparseMatrix<float>> computeInterpolationMatrix(
        const SurfaceGeometry& geometry,
        const std::vector<mne::VertexIndex>& vecSourceVertices,
        double cancelDist,
        const std::string& hemiLabel,
        int progressStart,
        int progressEnd);

    std::filesystem::path m_lhPath;                      /**< Path to LH STC file. */
    std::filesystem::path m_rhPath;                      /**< Path to RH STC file. */
    std::shared_ptr<const SurfaceGeometry> m_lhGeometry; /**< Geometry of the LH surface as loaded. */
    std::shared_ptr<const SurfaceGeometry> m_rhGeometry; /**< Geometry of the RH surface as loaded. */
    double m_cancelDist;                                 /**< Cancel distance for interpolation. */
    InterpolationBuilder m_builder;                      /**< Builds the interpolation matrices, if set. */

    mne::SourceEstimate m_stcLh; /**< Loaded LH source estimate. */
    mne::SourceEstimate m_stcRh; /**< Loaded RH source estimate. */
    bool m_hasLh = false;        /**< Flag indicating LH data loaded. */
    bool m_hasRh = false;        /**< Flag indicating RH data loaded. */

    std::shared_ptr<Eigen::SparseMatrix<float>> m_interpMatLh; /**< LH interpolation matrix. */
    std::shared_ptr<Eigen::SparseMatrix<float>> m_interpMatRh; /**< RH interpolation matrix. */
    std::atomic<bool> m_cancelled{false};                      /**< Cancellation flag. */

    std::function<void(int, const std::string&)> m_progressCallback; /**< Receives progress. */
    std::function<void(bool)> m_finishedCallback;                    /**< Receives finished. */
    std::function<void(const std::string&)> m_errorCallback;         /**< Receives error. */
};

} // namespace mne::viz

#endif // VIZ_STC_LOADING_WORKER_H
