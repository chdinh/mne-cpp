//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     covariance.h
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Christof Pieloth <pieloth@labp.htwk-leipzig.de>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Juan GPC <jgarciaprieto@mgh.harvard.edu>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>
 * @since    0.1.0
 * @date     October 2012
 * @brief    Noise / data covariance matrix with channel names, kind, projector list and rank info.
 *
 * @ref mne::Covariance is the C++ counterpart of MNE-Python's @c mne.Covariance.
 * It holds the (typically channel × channel) covariance matrix, the
 * channel-name list it is indexed by, the kind tag
 * (@c FIFFV_MNE_NOISE_COV / @c FIFFV_MNE_SOURCE_COV / ...), the diagonal
 * flag, the projector list that was active when the covariance was
 * estimated (@ref mne::Projection), the bad-channel list, the nfree degrees of
 * freedom and an optional pre-whitening eigendecomposition. The class is
 * what read_cov() and write_cov() in @c fiff_cov_io.h read from / write to
 * ``*-cov.fif`` files and what the source-localization pipeline consumes to
 * whiten the forward gain matrix and the measurement data.
 */

#ifndef CORE_COVARIANCE_H
#define CORE_COVARIANCE_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "core_global.h"

#include <mne/math/matrix.h>
#include "info.h"
#include "projection.h"
#include <mne/base/error.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <vector>
#include <memory>
#include <cstdint>
#include <optional>
#include <string>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
// FORWARD DECLARATIONS
//=============================================================================================================

class Raw;
struct RejectionParams;
struct CovDescription;

//=============================================================================================================
/**
 * @brief FIFF noise / data covariance: matrix, channel names, kind, applied projectors, bads, dof and optional whitening eigendecomposition.
 *
 * The counterpart of @c mne.Covariance in MNE-Python; read_cov() and
 * write_cov() round-trip it with ``*-cov.fif`` files. Carries both the raw matrix and the metadata needed to
 * regularize, project away SSP subspaces, and pre-whiten downstream
 * forward / inverse computations.
 *
 * @snippet ex_core_api/main.cpp fiff_cov_usage
 */
class CORESHARED_EXPORT Covariance
{
public:
    //=========================================================================================================
    /**
     * Constructs the covariance data matrix.
     */
    Covariance();

    //=========================================================================================================
    /**
     * Initializes the covariance data matrix.
     */
    void clear();

    //=========================================================================================================
    /**
     * True if FIFF covariance is empty.
     *
     * @return true if FIFF covariance is empty.
     */
    inline bool empty() const;

    //=========================================================================================================
    /**
     * python pick_channels_cov
     *
     * Pick channels from covariance matrix
     *
     * @param[in] p_include  List of channels to include (if empty, include all available). (optional).
     * @param[in] p_exclude  Channels to exclude (if empty, do not exclude any). (optional).
     *
     * @return Covariance solution restricted to selected channels; a diagonal one stays diagonal.
     */
    Covariance pick_channels(const StringList& p_include = {}, const StringList& p_exclude = {}) const;

    //=========================================================================================================
    /**
     * Prepares the noise covariance for whitening, as mne.cov.prepare_noise_cov: orders it as the channels given,
     * applies the projectors of the measurement and of the covariance and decomposes MEG and EEG separately.
     *
     * @param[in] p_info     measurement info.
     * @param[in] p_chNames  The channels, all of which the covariance must hold; throws std::invalid_argument naming
     *                       those it does not.
     *
     * @return the prepared noise covariance matrix.
     */
    Covariance prepare_noise_cov(const Info& p_info, const StringList& p_chNames) const;

    //=========================================================================================================
    /**
     * Regularize noise covariance matrix
     *
     * This method works by adding a constant to the diagonal for each channel type separatly.
     * Special care is taken to keep the rank of the data constant.
     *
     * @param[in] p_info     The measurement info (used to get channel types and bad channels).
     * @param[in] p_fMag      Regularization factor for MEG magnetometers.
     * @param[in] p_fGrad     Regularization factor for MEG gradiometers.
     * @param[in] p_fEeg      Regularization factor for EEG.
     * @param[in] p_bProj     Apply or not projections to keep rank of data.
     * @param[in] p_exclude  List of channels to mark as bad. If None, bads channels are extracted from both info['bads'] and cov['bads'].
     *
     * @return the regularized covariance matrix.
     */
    Covariance regularize(const Info& p_info, double p_fMag = 0.1, double p_fGrad = 0.1, double p_fEeg = 0.1, bool p_bProj = true, StringList p_exclude = {}) const;

    //=========================================================================================================
    /**
     * Compute a noise covariance matrix from raw data based on event-locked epochs.
     * Ported from compute_cov.c (MNE-C).
     *
     * @param[in] raw           The raw data.
     * @param[in] events        Event matrix (nEvents x 3): [sample, before, after].
     * @param[in] eventCodes    Which event codes to include.
     * @param[in] tmin          Start of time window relative to event (seconds).
     * @param[in] tmax          End of time window relative to event (seconds).
     * @param[in] bmin          Baseline start (seconds, relative to event). Only used if doBaseline is true.
     * @param[in] bmax          Baseline end (seconds, relative to event). Only used if doBaseline is true.
     * @param[in] doBaseline    Whether to apply baseline correction before covariance computation.
     * @param[in] removeMean    Whether to remove each event code's average response from the epochs (mne keep_sample_mean=False).
     * @param[in] ignoreMask    Bit mask ANDed away from event codes before matching (default: 0 = no masking).
     * @param[in] delay         Delay in seconds applied to the event sample before extracting the epoch (default: 0).
     * @param[in] rej           If given, epochs failing these limits (before baseline, as MNE-C compute_cov) are skipped.
     *
     * @return The computed noise covariance matrix, or empty Covariance on failure.
     */
    static Covariance compute_from_epochs(const Raw& raw,
                                          MatrixView<const int> events,
                                          const std::vector<int>& eventCodes,
                                          float tmin,
                                          float tmax,
                                          float bmin = 0.0f,
                                          float bmax = 0.0f,
                                          bool doBaseline = false,
                                          bool removeMean = true,
                                          unsigned int ignoreMask = 0,
                                          float delay = 0.0f,
                                          const RejectionParams* rej = nullptr);

    //=========================================================================================================
    /**
     * Compute a noise covariance matrix from epochs that are already in memory, e.g. filtered ones.
     *
     * @param[in] epochs        The epochs (channels x samples), grouped by event code.
     * @param[in] info          Measurement info whose channels the epoch rows are.
     * @param[in] removeMean    Whether to remove each group's average response (mne keep_sample_mean=False).
     *
     * @return The computed noise covariance matrix, or empty Covariance on failure.
     */
    static Covariance compute_from_epochs(const std::vector<std::vector<Matrix<double>>>& epochs,
                                          const Info& info,
                                          bool removeMean = true);

    //=========================================================================================================
    /**
     * Compute the noise covariance matrix of a description as one estimate over all its definitions, which may differ in
     * their time windows. The sums of squares of all event codes add up before they are divided by the samples, as in
     * mne.compute_covariance() with a list of epochs.
     *
     * @param[in] raw           The raw data.
     * @param[in] events        Event matrix (nEvents x 3): [sample, before, after].
     * @param[in] description   The definitions, the rejection limits and whether to remove the mean of each event code.
     * @param[out] log          The degrees of freedom of each definition, as text.
     *
     * @return The computed noise covariance matrix, or an error if one of the definitions yields no data.
     *
     * @since 3.0.0
     */
    [[nodiscard]] static Expected<Covariance> compute_from_description(const Raw& raw, MatrixView<const int> events, const CovDescription& description, std::string& log);

    //=========================================================================================================
    /**
     * Compute a weighted grand-average covariance from multiple covariance matrices,
     * weighting each by its degrees of freedom (nfree).
     *
     * @param[in] covs      List of covariance matrices of the same channels in the same order and the same projectors.
     * @return The grand-average covariance matrix with the bad channels of all, or an empty Covariance if covs is
     *         empty, if their channels or projectors differ or if they state no degrees of freedom.
     */
    static Covariance compute_grand_average(const std::vector<Covariance>& covs);

public:
    std::int32_t kind;             /**< Covariance kind -> fiff_constants.h. */
    std::vector<int> chClass;      /**< Channel classification vector. */
    bool diag;                     /**< If the covariance is stored in a diagonal order. */
    std::int32_t dim;              /**< Dimension of the covariance (dim x dim). */
    StringList names;              /**< Channel names. */
    Matrix<double> data;           /**< Covariance data. */
    std::vector<Projection> projs; /**< List of available ssp projectors. */
    StringList bads;               /**< List of bad channels. */
    std::int32_t nfree;            /**< Number of degrees of freedom. */
    std::vector<double> eig;       /**< Vector of eigenvalues. */
    Matrix<double> eigvec;         /**< Matrix of eigenvectors (each row represents an eigenvector). */
    std::string method;            /**< The estimator that made it, as cov["method"] of MNE-Python (e.g. "shrunk"); empty if not known (not stored in files). @since 3.0.0 */
    std::optional<double> loglik;  /**< Its cross-validated log-likelihood on unseen data, as cov["loglik"] of MNE-Python; none if not computed. @since 3.0.0 */
};

//=============================================================================================================
// INLINE DEFINITIONS
//=============================================================================================================

inline bool Covariance::empty() const
{
    return this->dim <= -1;
}

//=============================================================================================================

/**
 * Prints a short description: the kind, the names and corners of the matrices, the projectors and the bad channels.
 *
 * @param[in, out] out   Stream to print to.
 * @param[in] cov        The covariance.
 *
 * @return @p out.
 */
CORESHARED_EXPORT std::ostream& operator<<(std::ostream& out, const Covariance& cov);
} // NAMESPACE

#endif // CORE_COVARIANCE_H
