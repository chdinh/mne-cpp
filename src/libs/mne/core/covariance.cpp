//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     covariance.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Florian Schlembach <fschlembach@web.de>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>
 * @since    0.1.0
 * @date     October 2012
 * @brief    Implementation of @ref Covariance: computation from epochs, projector application, regularization and whitening eigendecomposition.
 *
 * Round-trips with @c mne.Covariance in MNE-Python. Carries the matrix,
 * the channel names, the kind, the active SSP projectors and the
 * nfree degrees-of-freedom count needed by the source-localization
 * pipeline.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "covariance.h"

#include "channel_name.h"
#include "covariance_description.h"
#include "evoked_set.h"
#include "info_base.h"
#include "raw.h"
#include <mne/base/log.h>
#include <mne/base/string_utils.h>
#include <mne/math/linalg.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <memory>
#include <algorithm>
#include <cmath>
#include <format>
#include <iterator>
#include <optional>
#include <ostream>
#include <vector>
#include <utility>
#include <stdexcept>
#include <cstdint>
#include <string_view>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Covariance::Covariance()
: kind(-1)
, diag(false)
, dim(-1)
, nfree(-1)
{
}

//=============================================================================================================

void Covariance::clear()
{
    kind = -1;
    diag = false;
    dim = -1;
    names.clear();
    data = {};
    projs.clear();
    bads.clear();
    nfree = -1;
    eig.clear();
    eigvec = {};
    method.clear();
    loglik.reset();
}

//=============================================================================================================

Covariance Covariance::pick_channels(const StringList& p_include, const StringList& p_exclude) const
{
    std::vector<int> sel = InfoBase::pick_channels(this->names, p_include, p_exclude);
    Covariance res; //No deep copy here - since almost everything else is adapted anyway

    res.kind = this->kind;
    res.diag = this->diag;
    res.dim = static_cast<std::int32_t>(sel.size());

    for (std::int32_t k = 0; k < std::ssize(sel); ++k)
        res.names.push_back(this->names[sel[k]]);

    // A diagonal covariance holds the variances in one column
    res.data = mne::Matrix<double>(sel.size(), res.diag ? 1 : sel.size());
    for (std::size_t j = 0; j < res.data.extent(1); ++j)
        for (std::size_t i = 0; i < sel.size(); ++i)
            res.data[i, j] = this->data[static_cast<std::size_t>(sel[i]), res.diag ? 0 : static_cast<std::size_t>(sel[j])];
    res.projs = this->projs;

    for (std::int32_t k = 0; k < static_cast<int>(this->bads.size()); ++k)
        if (mne::has_channel(res.names, this->bads[k]))
            res.bads.push_back(this->bads[k]);
    res.nfree = this->nfree;

    return res;
}

//=============================================================================================================

Covariance Covariance::prepare_noise_cov(const Info& p_Info, const StringList& p_ChNames) const
{
    Covariance p_NoiseCov(*this);

    // A channel left out would shift the rows of all that follow against their names
    std::vector<int> C_ch_idx;
    StringList missing;
    for (const std::string& name : p_ChNames) {
        if (const int idx = mne::channel_index(p_NoiseCov.names, name); idx > -1) {
            C_ch_idx.push_back(idx);
        } else {
            missing.push_back(name);
        }
    }
    if (!missing.empty()) {
        throw std::invalid_argument("The noise covariance has no channel " + mne::join(missing, ", "));
    }
    std::int32_t count = static_cast<std::int32_t>(C_ch_idx.size());

    const auto channels = static_cast<std::size_t>(count);
    mne::Matrix<double> C(channels, channels);
    for (std::size_t i = 0; i < channels; ++i) {
        const auto from = static_cast<std::size_t>(C_ch_idx[i]);
        if (p_NoiseCov.diag) {
            C[i, i] = p_NoiseCov.data[from, 0];
        } else {
            for (std::size_t j = 0; j < channels; ++j)
                C[i, j] = p_NoiseCov.data[from, static_cast<std::size_t>(C_ch_idx[j])];
        }
    }

    // The projectors of the measurement and those of the covariance, as mne.cov.prepare_noise_cov: also those the
    // measurement holds without having applied them, since make_projector() takes the active ones only
    std::vector<Projection> allProjs = p_Info.projs;
    allProjs.insert(allProjs.end(), p_NoiseCov.projs.begin(), p_NoiseCov.projs.end());
    Projection::activate_projs(allProjs);
    mne::Matrix<double> proj;
    std::int32_t ncomp = Projection::make_projector(allProjs, p_ChNames, proj, p_Info.bads);

    //Create the projection operator
    if (ncomp > 0 && std::cmp_equal(proj.extent(0), count)) {
        Log::info("Created an SSP operator (subspace dimension = {})\n", ncomp);
        C = proj * (C * proj.T());
    } else {
        Log::warning("Warning in Covariance::prepare_noise_cov: No projections applied since no projectors specified or projector dimensions do not match!");
    }

    // The rows of the good MEG and EEG channels, which are decomposed separately
    const auto rowsOf = [&](const std::vector<int>& picks) {
        StringList names;
        for (const int pick : picks)
            names.push_back(p_Info.chs[static_cast<std::size_t>(pick)].ch_name);
        std::vector<std::size_t> rows;
        for (std::size_t k = 0; k < channels; ++k) {
            if (mne::has_channel(names, p_ChNames[k]))
                rows.push_back(k);
        }
        return rows;
    };
    const std::vector<std::size_t> megRows = rowsOf(p_Info.pick_types(true, false, false, {}, p_Info.bads));
    const std::vector<std::size_t> eegRows = rowsOf(p_Info.pick_types(false, true, false, {}, p_Info.bads));

    std::int32_t n_chan = static_cast<int>(p_ChNames.size());
    p_NoiseCov.eigvec = mne::Matrix<double>(channels, channels);
    p_NoiseCov.eig.assign(channels, 0.0);

    const auto whitenChannels = [&](const std::vector<std::size_t>& indices, const std::string& channelType) {
        const auto size = indices.size();
        if (size == 0)
            return;

        mne::Matrix<double> block(size, size);
        for (std::size_t j = 0; j < size; ++j)
            for (std::size_t i = 0; i < size; ++i)
                block[i, j] = C[indices[i], indices[j]];

        mne::Vector<double> eigenvalues;
        mne::Matrix<double> eigenvectors;
        Linalg::get_whitener(block, false, channelType, eigenvalues, eigenvectors);
        // Eigenvectors are rows, ordered within each channel type.
        for (std::size_t j = 0; j < size; ++j) {
            p_NoiseCov.eig[indices[j]] = eigenvalues[j];
            for (std::size_t i = 0; i < size; ++i)
                p_NoiseCov.eigvec[indices[i], indices[j]] = eigenvectors[i, j];
        }
    };
    whitenChannels(megRows, "MEG");
    whitenChannels(eegRows, "EEG");

    if (std::cmp_not_equal(megRows.size() + eegRows.size(), n_chan)) {
        Log::warning("Covariance::prepare_noise_cov: {} MEG + {} EEG channels != {} total (unclassified channels present)", megRows.size(), eegRows.size(), n_chan);
    }

    p_NoiseCov.data = std::move(C);
    p_NoiseCov.dim = static_cast<int>(p_ChNames.size());
    p_NoiseCov.diag = false;
    p_NoiseCov.names = p_ChNames;

    return p_NoiseCov;
}

//=============================================================================================================

Covariance Covariance::regularize(const Info& p_info, double p_fRegMag, double p_fRegGrad, double p_fRegEeg, bool p_bProj, StringList p_exclude) const
{
    Covariance cov(*this);
    if (cov.diag) {
        // Regularized with projectors it is diagonal no longer
        cov.data = mne::Matrix<double>(this->data.extent(0), this->data.extent(0));
        for (std::size_t i = 0; i < cov.data.extent(0); ++i)
            cov.data[i, i] = this->data[i, 0];
        cov.diag = false;
    }

    if (p_exclude.size() == 0) {
        p_exclude = p_info.bads;
        for (std::int32_t i = 0; i < static_cast<int>(cov.bads.size()); ++i)
            if (!mne::has_channel(p_exclude, cov.bads[i]))
                p_exclude.push_back(cov.bads[i]);
    }

    //Allways exclude all STI channels from covariance computation
    for (int i = 0; i < std::ssize(p_info.chs); i++) {
        if (p_info.chs[i].kind == FIFFV_STIM_CH) {
            p_exclude.push_back(p_info.chs[i].ch_name);
        }
    }

    std::vector<int> sel_eeg = p_info.pick_types(false, true, false, {}, p_exclude);
    std::vector<int> sel_mag = p_info.pick_types(std::string("mag"), false, false, {}, p_exclude);
    std::vector<int> sel_grad = p_info.pick_types(std::string("grad"), false, false, {}, p_exclude);

    StringList info_ch_names = p_info.ch_names;
    StringList ch_names_eeg, ch_names_mag, ch_names_grad;
    for (std::int32_t i = 0; i < std::ssize(sel_eeg); ++i)
        ch_names_eeg.push_back(info_ch_names[sel_eeg[i]]);
    for (std::int32_t i = 0; i < std::ssize(sel_mag); ++i)
        ch_names_mag.push_back(info_ch_names[sel_mag[i]]);
    for (std::int32_t i = 0; i < std::ssize(sel_grad); ++i)
        ch_names_grad.push_back(info_ch_names[sel_grad[i]]);

    // This actually removes bad channels from the cov, which is not backward
    // compatible, so let's leave all channels in
    Covariance cov_good = cov.pick_channels(info_ch_names, p_exclude);
    StringList ch_names = cov_good.names;

    std::vector<std::int32_t> idx_eeg, idx_mag, idx_grad;
    for (std::int32_t i = 0; i < static_cast<int>(ch_names.size()); ++i) {
        if (mne::has_channel(ch_names_eeg, ch_names[i]))
            idx_eeg.push_back(i);
        else if (mne::has_channel(ch_names_mag, ch_names[i]))
            idx_mag.push_back(i);
        else if (mne::has_channel(ch_names_grad, ch_names[i]))
            idx_grad.push_back(i);
    }

    mne::Matrix<double> C = cov_good.data;

    //Check dimension consistency (channels not classified as EEG/MAG/GRAD, e.g. EOG/MISC, are expected)
    if (C.extent(0) != idx_eeg.size() + idx_mag.size() + idx_grad.size()) {
        Log::warning("Covariance::regularize: {} channels in cov but only {} classified as EEG/MAG/GRAD (others will not be regularized)", C.extent(0), idx_eeg.size() + idx_mag.size() + idx_grad.size());
    }

    std::vector<Projection> t_listProjs;
    if (p_bProj) {
        t_listProjs.reserve(p_info.projs.size() + cov_good.projs.size());
        t_listProjs.insert(t_listProjs.end(), p_info.projs.begin(), p_info.projs.end());
        t_listProjs.insert(t_listProjs.end(), cov_good.projs.begin(), cov_good.projs.end());
        Projection::activate_projs(t_listProjs);
    }

    struct Regularization
    {
        std::string_view desc;
        double reg;
        const std::vector<std::int32_t>& idx;
    };
    const Regularization regData[] = {{"EEG", p_fRegEeg, idx_eeg}, {"GRAD", p_fRegGrad, idx_grad}, {"MAG", p_fRegMag, idx_mag}};

    for (const auto& [desc, reg, idx] : regData) {
        if (idx.size() == 0 || reg == 0.0)
            Log::info("\tNothing to regularize within {} data.\n", desc);
        else {
            Log::info("\tRegularize {}: {:f}\n", desc, reg);
            mne::Matrix<double> this_C(idx.size(), idx.size());
            for (std::size_t j = 0; j < idx.size(); ++j)
                for (std::size_t i = 0; i < idx.size(); ++i)
                    this_C[i, j] = cov_good.data[static_cast<std::size_t>(idx[i]), static_cast<std::size_t>(idx[j])];

            mne::Matrix<double> U;
            // Only assigned when projecting, but read again below to decide
            // whether the SSP operator has to be undone. Without projection
            // there are no components to remove.
            std::int32_t ncomp = 0;
            if (p_bProj) {
                StringList this_ch_names;
                for (std::uint32_t k = 0; k < idx.size(); ++k)
                    this_ch_names.push_back(ch_names[idx[k]]);

                mne::Matrix<double> projector;
                ncomp = Projection::make_projector(t_listProjs, this_ch_names, projector); //ToDo: Synchronize with mne-python and debug

                // The directions the projectors leave: the left singular vectors, in descending order, without the last ncomp
                const Linalg::ThinSvd svd = Linalg::thin_svd(projector.view());
                U = mne::to_matrix(mne::columns(svd.U, 0, svd.U.extent(1) - static_cast<std::size_t>(ncomp)));

                if (ncomp > 0) {
                    Log::info("\tCreated an SSP operator for {} (dimension = {}).\n", desc, ncomp);
                    this_C = U.T() * (this_C * U);
                }
            }

            // The average reference removes the only direction of a single electrode. MNE-Python refuses such data.
            // What is left here is zero, which whitening and inverse operators must not take for a noise estimate.
            if (this_C.extent(0) == 0) {
                Log::warning("[Covariance::regularize] The projectors leave no {} component of {} channels.", desc, idx.size());
            } else {
                double sigma = 0.0;
                for (std::size_t i = 0; i < this_C.extent(0); ++i)
                    sigma += this_C[i, i];
                sigma /= static_cast<double>(this_C.extent(0));
                for (std::size_t i = 0; i < this_C.extent(0); ++i)
                    this_C[i, i] += reg * sigma;
            }
            if (p_bProj && ncomp > 0)
                this_C = U * (this_C * U.T());

            for (std::size_t j = 0; j < this_C.extent(1); ++j)
                for (std::size_t i = 0; i < this_C.extent(0); ++i)
                    C[static_cast<std::size_t>(idx[i]), static_cast<std::size_t>(idx[j])] = this_C[i, j];
        }
    }

    // Put data back in correct locations
    std::vector<int> idx = Info::pick_channels(cov.names, info_ch_names, p_exclude);
    for (std::size_t j = 0; j < idx.size(); ++j)
        for (std::size_t i = 0; i < idx.size(); ++i)
            cov.data[static_cast<std::size_t>(idx[i]), static_cast<std::size_t>(idx[j])] = C[i, j];

    return cov;
}

//=============================================================================================================

namespace
{

/** Sums of squares and products of epochs, which add up over event codes and definitions of different length. */
struct EpochScatter
{
    mne::Matrix<double> products;
    double norm = 0.0; /**< Samples less those the removed means take. */
    int samples = 0;
    int epochs = 0;

    void add(const std::vector<std::vector<mne::Matrix<double>>>& groups, bool removeMean)
    {
        for (const std::vector<mne::Matrix<double>>& codeEpochs : groups) {
            if (codeEpochs.empty())
                continue;
            const auto count = static_cast<double>(codeEpochs.size());
            mne::Matrix<double> sum(products.extent(0), codeEpochs.front().extent(1));
            for (const mne::Matrix<double>& epoch : codeEpochs) {
                products = products + epoch * epoch.T();
                sum = sum + epoch;
                samples += static_cast<int>(epoch.extent(1));
            }
            epochs += static_cast<int>(codeEpochs.size());
            if (removeMean) {
                // As mne.compute_covariance(keep_sample_mean=False) and MNE-C compute_cov: subtract each code's evoked response
                products = products - sum * sum.T() / count;
                norm += static_cast<double>(sum.extent(1)) * (count - 1.0);
            }
        }
    }

    [[nodiscard]] Covariance covariance(const Info& info, bool removeMean) const
    {
        Covariance cov;
        if (samples < 2) {
            Log::warning("[Covariance::compute_from_epochs] Not enough data.");
            return cov;
        }
        if (removeMean && norm <= 0.0) {
            Log::warning("[Covariance::compute_from_epochs] Removing the sample mean needs two epochs of one event code.");
            return cov;
        }
        cov.data = products / (removeMean ? norm : static_cast<double>(samples - 1));
        cov.kind = FIFFV_MNE_NOISE_COV;
        cov.dim = info.nchan;
        cov.names = info.ch_names;
        cov.nfree = samples - 1;
        cov.bads = info.bads;
        cov.projs = info.projs;
        Log::info("[Covariance::compute_from_epochs] Computed: {} channels, {} epochs, {} total samples.", info.nchan, epochs, samples);
        return cov;
    }
};

/** @return The accepted epochs of @p def, grouped by event code. */
std::vector<std::vector<mne::Matrix<double>>> accepted_epochs(const Raw& raw, MatrixView<const int> events, const CovDefinition& def, const RejectionParams* rej)
{
    const float sfreq = raw.info.sfreq;
    const int minSamp = static_cast<int>(std::round(def.tmin * sfreq));
    const int maxSamp = static_cast<int>(std::round(def.tmax * sfreq));
    const int delaySamp = static_cast<int>(std::round(def.delay * sfreq));
    std::vector<std::vector<mne::Matrix<double>>> epochs(def.events.size());

    if (maxSamp < minSamp) {
        Log::warning("[Covariance::compute_from_epochs] Invalid time window.");
        return epochs;
    }

    for (int k = 0; k < static_cast<int>(events.extent(0)); ++k) {
        int evFrom = events[k, 1] & ~static_cast<int>(def.ignore);
        int evTo = events[k, 2] & ~static_cast<int>(def.ignore);

        const auto codeIt = std::ranges::find(def.events, static_cast<unsigned int>(evTo));
        const int iCode = evFrom == 0 && codeIt != def.events.end() ? static_cast<int>(codeIt - def.events.begin()) : -1;
        if (iCode < 0)
            continue;

        int evSample = events[k, 0];
        int epochStart = evSample + delaySamp + minSamp;
        int epochEnd = evSample + delaySamp + maxSamp;

        if (epochStart < raw.first_samp || epochEnd > raw.last_samp)
            continue;

        mne::Matrix<double> epochData;
        std::vector<double> epochTimes;
        if (!raw.read_raw_segment(epochData, epochTimes, epochStart, epochEnd))
            continue;
        std::string reason;
        if (rej && !EvokedSet::checkArtifacts(epochData.view(), raw.info, raw.info.bads, *rej, reason)) {
            Log::info("[Covariance::compute_from_epochs] Rejected epoch at {} {}", evSample, reason);
            continue;
        }

        // Baseline subtraction
        if (def.doBaseline) {
            int bminIdx = std::max(0, static_cast<int>(std::round(def.bmin * sfreq)) - minSamp);
            int bmaxIdx = std::min(static_cast<int>(epochData.extent(1)) - 1, static_cast<int>(std::round(def.bmax * sfreq)) - minSamp);
            if (bmaxIdx >= bminIdx) {
                int nBase = bmaxIdx - bminIdx + 1;
                for (std::size_t c = 0; c < epochData.extent(0); ++c) {
                    double baseline = 0.0;
                    for (int t = bminIdx; t <= bmaxIdx; ++t)
                        baseline += epochData[c, static_cast<std::size_t>(t)];
                    baseline /= nBase;
                    for (std::size_t t = 0; t < epochData.extent(1); ++t)
                        epochData[c, t] -= baseline;
                }
            }
        }

        epochs[iCode].push_back(std::move(epochData));
    }
    return epochs;
}

} // namespace

//=============================================================================================================

Covariance Covariance::compute_from_epochs(const Raw& raw,
                                           MatrixView<const int> events,
                                           const std::vector<int>& eventCodes,
                                           float tmin,
                                           float tmax,
                                           float bmin,
                                           float bmax,
                                           bool doBaseline,
                                           bool removeMean,
                                           unsigned int ignoreMask,
                                           float delay,
                                           const RejectionParams* rej)
{
    const CovDefinition def{.events = {eventCodes.begin(), eventCodes.end()}, .ignore = ignoreMask, .delay = delay, .tmin = tmin, .tmax = tmax, .bmin = bmin, .bmax = bmax, .doBaseline = doBaseline};
    return compute_from_epochs(accepted_epochs(raw, events, def, rej), raw.info, removeMean);
}

//=============================================================================================================

Covariance Covariance::compute_from_epochs(const std::vector<std::vector<mne::Matrix<double>>>& epochs,
                                           const Info& info,
                                           bool removeMean)
{
    EpochScatter scatter{.products = mne::Matrix<double>(static_cast<std::size_t>(info.nchan), static_cast<std::size_t>(info.nchan))};
    scatter.add(epochs, removeMean);
    return scatter.covariance(info, removeMean);
}

//=============================================================================================================

Expected<Covariance> Covariance::compute_from_description(const Raw& raw, MatrixView<const int> events, const CovDescription& description, std::string& log)
{
    if (description.defs.empty()) {
        return fail(ErrorCode::InvalidArgument, "The covariance description has no definition.");
    }
    EpochScatter scatter{.products = mne::Matrix<double>(static_cast<std::size_t>(raw.info.nchan), static_cast<std::size_t>(raw.info.nchan))};
    log = "Computing covariance matrix\n";
    for (std::size_t d = 0; d < description.defs.size(); ++d) {
        const double norm = scatter.norm;
        const int samples = scatter.samples;
        scatter.add(accepted_epochs(raw, events, description.defs[d], &description.rej), description.removeSampleMean);
        if (scatter.samples - samples < 2 || (description.removeSampleMean && scatter.norm <= norm)) {
            return fail(ErrorCode::InvalidArgument, "Covariance definition {} yielded no data. Check its events, time window and rejection limits{}.", d + 1,
                        description.removeSampleMean ? ", and that one event code has two epochs to remove their mean from" : "");
        }
        std::format_to(std::back_inserter(log), "  Definition {}: {} degrees of freedom\n", d + 1, scatter.samples - samples - 1);
    }
    return scatter.covariance(raw.info, description.removeSampleMean);
}

//=============================================================================================================

Covariance Covariance::compute_grand_average(const std::vector<Covariance>& covs)
{
    Covariance grandCov;

    if (covs.empty()) {
        Log::warning("[Covariance::compute_grand_average] No covariance matrices provided.");
        return grandCov;
    }

    grandCov = covs[0];
    mne::Matrix<double> sumCov = grandCov.data * static_cast<double>(grandCov.nfree);
    int totalNfree = grandCov.nfree;

    for (int k = 1; k < std::ssize(covs); ++k) {
        // As in MNE-Python, each element must stand for the same pair of channels behind the same projectors
        const auto sameProjector = [](const Projection& a, const Projection& b) {
            return a.desc == b.desc && a.active == b.active && a.data.nrow == b.data.nrow;
        };
        if (covs[k].dim != grandCov.dim || covs[k].diag != grandCov.diag || covs[k].names != grandCov.names) {
            Log::warning("[Covariance::compute_grand_average] Covariance {} has other channels, or another order of them, than the first.", k + 1);
            return Covariance();
        }
        if (!std::ranges::equal(covs[k].projs, grandCov.projs, sameProjector)) {
            Log::warning("[Covariance::compute_grand_average] Covariance {} has other SSP projectors than the first.", k + 1);
            return Covariance();
        }
        // A channel that is bad in one run is bad in the combination
        for (const std::string& bad : covs[k].bads) {
            if (!mne::has_channel(grandCov.bads, bad)) {
                grandCov.bads.push_back(bad);
            }
        }
        sumCov = sumCov + covs[k].data * static_cast<double>(covs[k].nfree);
        totalNfree += covs[k].nfree;
    }

    if (totalNfree <= 0) {
        Log::warning("[Covariance::compute_grand_average] The covariances state no degrees of freedom to weight them by.");
        return Covariance();
    }
    grandCov.data = sumCov / static_cast<double>(totalNfree);
    grandCov.nfree = totalNfree;

    return grandCov;
}

//=============================================================================================================

namespace
{

/** Prints the first and last three rows and columns of a matrix. */
void print_corners(std::ostream& out, MatrixView<const double> matrix)
{
    const auto ends = [](std::size_t length, const auto& visit) {
        for (std::size_t i = 0; i < length; ++i) {
            if (i < 3 || i + 3 >= length)
                visit(i);
            else if (i == 3)
                visit(std::nullopt);
        }
    };
    ends(matrix.extent(0), [&](std::optional<std::size_t> row) {
        if (row)
            ends(matrix.extent(1), [&](std::optional<std::size_t> column) { column ? out << matrix[*row, *column] << " " : out << "... "; });
        else
            out << "...";
        out << "\n\t";
    });
    out << "\n";
}

} // namespace

//=============================================================================================================

std::ostream& mne::operator<<(std::ostream& out, const Covariance& cov)
{
    out << "#### Covariance ####\n\tkind: " << cov.kind << "\n\tdiagonal: " << cov.diag << "\n\tdim: " << cov.dim << "\n\tnames " << cov.names.size() << ":\n\t";
    for (std::size_t i = 0; i < cov.names.size(); ++i) {
        if (i < 3 || i + 3 >= cov.names.size())
            out << cov.names[i] << " ";
        else if (i == 3)
            out << "... ";
    }
    out << "\n\tdata " << cov.data.extent(0) << " x " << cov.data.extent(1) << ":\n\t";
    print_corners(out, cov.data.view());
    out << "\tprojectors " << cov.projs.size() << ":\n";
    for (const Projection& projection : cov.projs)
        out << "\t" << projection;
    out << "\tbads " << cov.bads.size() << ": " << mne::join(cov.bads, " ") << "\n\tfree: " << cov.nfree << "\n\teig " << cov.eig.size() << ":\n\t";
    print_corners(out, MatrixView<const double>(cov.eig.data(), cov.eig.empty() ? 0 : 1, cov.eig.size()));
    out << "\teigvec " << cov.eigvec.extent(0) << " x " << cov.eigvec.extent(1) << ":\n\t";
    print_corners(out, cov.eigvec.view());
    return out;
}
