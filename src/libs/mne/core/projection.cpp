//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     projection.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Florian Schlembach <fschlembach@web.de>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Andreas Griesshammer <ag@fieldlineinc.com>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>
 * @since    0.1.0
 * @date     October 2012
 * @brief    Implementation of @ref Projection: read / write of one FIFFB_PROJ_ITEM block and the projector-combination helpers.
 *
 * Multiple @ref Projection instances form @c info['projs'] and are
 * combined into one projection operator by @c make_projector at raw /
 * evoked load time.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "projection.h"

#include "channel_name.h"
#include "constants.h"
#include "evoked.h"
#include "raw.h"
#include <mne/base/log.h>
#include <mne/base/string_utils.h>
#include <stdio.h>
#include <mne/math/linalg.h>
#include <mne/math/linalg_kernels.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/SVD>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>
#include <map>
#include <string>
#include <algorithm>
#include <iterator>
#include <vector>
#include <limits>
#include <utility>
#include <string_view>
#include <cmath>
#include <array>
#include <span>
#include <stdexcept>
#include <cstdint>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;


//=============================================================================================================
// DEFINE LOCAL METHODS
//=============================================================================================================

namespace
{

/** Good gradiometer, magnetometer and EEG channel indices, in that order (mne "grad", "mag", "eeg"). */
std::array<std::vector<int>, 3> pcaChannelGroups(const Info& info)
{
    std::array<std::vector<int>, 3> groups;
    for (int k = 0; k < std::ssize(info.chs); ++k) {
        if (has_channel(info.bads, info.ch_names[k])) {
            continue;
        }
        if (info.chs[k].kind == FIFFV_MEG_CH) {
            groups[info.chs[k].unit == FIFF_UNIT_T ? 1 : 0].push_back(k);
        } else if (info.chs[k].kind == FIFFV_EEG_CH) {
            groups[2].push_back(k);
        }
    }
    return groups;
}

/**
 * Unprojected PCA projectors of data (channels x samples) restricted to chIdx: the first nVec left
 * singular vectors, i.e. eigenvectors of the uncentred second moment, padded to all channels.
 */
std::vector<Projection> pcaProjectors(const MatrixXd& data, const std::vector<int>& chIdx, const StringList& chNames,
                                      int nVec, const StringList& descs)
{
    std::vector<Projection> projs;
    if (nVec <= 0 || chIdx.empty()) {
        return projs;
    }
    MatrixXd sub(chIdx.size(), data.cols());
    for (int c = 0; c < std::ssize(chIdx); ++c) {
        sub.row(c) = data.row(chIdx[c]);
    }
    const JacobiSVD<MatrixXd> svd(sub, ComputeThinU);
    const int nComp = std::min(nVec, static_cast<int>(svd.matrixU().cols()));
    for (int v = 0; v < nComp; ++v) {
        Projection proj;
        proj.kind = FIFFV_PROJ_ITEM_FIELD;
        proj.active = false;
        proj.desc = descs[static_cast<std::size_t>(v)];
        // As MNE-Python's _compute_proj: the vector over the channels of its group only
        proj.data.nrow = 1;
        proj.data.ncol = static_cast<int>(chIdx.size());
        proj.data.col_names.clear();
        proj.data.data = mne::Matrix<double>(1, chIdx.size());
        for (int c = 0; c < std::ssize(chIdx); ++c) {
            proj.data.col_names.push_back(chNames[static_cast<std::size_t>(chIdx[c])]);
            proj.data.data[0, c] = svd.matrixU()(c, v);
        }
        projs.push_back(proj);
    }
    return projs;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Projection::Projection()
: kind(-1)
, active(false)
, desc("")
{
}

//=============================================================================================================

Projection::Projection(const Projection& p_Projection)
: kind(p_Projection.kind)
, active(p_Projection.active)
, desc(p_Projection.desc)
, data(p_Projection.data)
{
}

//=============================================================================================================

Projection::Projection(std::int32_t p_kind, bool p_active, std::string p_desc, NamedMatrix& p_data)
: kind(p_kind)
, active(p_active)
, desc(std::move(p_desc))
, data(p_data)
{
}

//=============================================================================================================

Projection::~Projection()
{
}

//=============================================================================================================

void Projection::activate_projs(std::vector<Projection>& p_qListProjection)
{
    // Activate the projection items
    for (Projection& proj : p_qListProjection)
        proj.active = true;

    Log::info("\t{} projection items activated.\n", p_qListProjection.size());
}

//=============================================================================================================

std::int32_t Projection::make_projector(const std::vector<Projection>& projs, const StringList& ch_names, Matrix<double>& proj, const StringList& bads, Matrix<double>& U)
{
    std::int32_t nchan = static_cast<int>(ch_names.size());
    if (nchan == 0) {
        throw std::invalid_argument("No channel names specified");
    }

    const auto channels = static_cast<std::size_t>(nchan);
    proj = Matrix<double>(channels, channels);
    for (std::size_t c = 0; c < channels; ++c) {
        proj[c, c] = 1.0;
    }
    std::int32_t nproj = 0;
    U = {};

    //
    //   Check trivial cases first
    //
    if (projs.size() == 0)
        return 0;

    std::int32_t nvec = 0;
    std::int32_t k;
    for (k = 0; k < std::ssize(projs); ++k) {
        if (projs[k].active) {
            const auto& item = projs[k].data;
            if (item.nrow <= 0 || std::cmp_not_equal(item.nrow, item.data.extent(0)) || item.data.extent(1) != item.col_names.size() ||
                !std::ranges::all_of(std::span(item.data.data_handle(), item.data.size()), [](double v) { return std::isfinite(v); }) || item.nrow > std::numeric_limits<std::int32_t>::max() - nvec) {
                Log::warning("Invalid vector dimensions or coefficients in projector {}.", projs[k].desc);
                return 0;
            }
            ++nproj;
            nvec += item.nrow;
        }
    }

    if (nproj == 0) {
        Log::warning("Projection::make_projector - No projectors nproj=0\n");
        return 0;
    }

    if (nvec <= 0) {
        Log::warning("Projection::make_projector - No rows in projector matrices found nvec<=0\n");
        return 0;
    }

    //
    //   Pick the appropriate entries
    //
    Matrix<double> vecs(channels, static_cast<std::size_t>(nvec));
    nvec = 0;
    std::int32_t nonzero = 0;
    // Use the same case- and space-insensitive names for uniqueness and lookup. Two aliases
    // of one sensor must never populate two vectors or index past the selected channel list.
    const auto channelKey = [](std::string_view name) {
        auto key = to_lower(name);
        std::erase(key, ' ');
        return key;
    };
    StringList keys;
    keys.reserve(ch_names.size());
    for (const auto& channel : ch_names)
        keys.push_back(has_channel(bads, channel) ? std::string() : channelKey(channel));
    for (const auto& item : projs) {
        if (!item.active)
            continue;
        const auto& one = item.data;
        std::map<std::string, std::size_t> columns;
        for (std::size_t col = 0; col < one.data.extent(1); ++col) {
            auto key = channelKey(one.col_names[col]);
            if (key.empty() || !columns.emplace(std::move(key), col).second) {
                Log::warning("Empty or duplicate channel {} in projector {}.", one.col_names[col], item.desc);
                return 0;
            }
        }
        for (std::int32_t c = 0; c < nchan; ++c) {
            const auto found = columns.find(keys[c]);
            if (found != columns.end()) {
                for (std::int32_t v = 0; v < one.nrow; ++v) {
                    vecs[c, nvec + v] = one.data[v, found->second];
                }
            }
        }
        // Normalize selected rows of each projection before the rank threshold, as in MNE-Python.
        for (std::int32_t v = 0; v < one.nrow; ++v) {
            const VectorView<double> vector = column(vecs, static_cast<std::size_t>(nvec + v));
            double largest = 0.0; // scaled by it, the squares of values near 1e-13 T do not underflow
            for (const double value : vector) {
                largest = std::max(largest, std::abs(value));
            }
            if (largest > 0) {
                double sum = 0.0;
                for (const double value : vector) {
                    sum += (value / largest) * (value / largest);
                }
                for (double& value : vector) {
                    value /= largest * std::sqrt(sum);
                }
                ++nonzero;
            }
        }
        nvec += one.nrow;
    }
    //
    //   Check whether all of the vectors are exactly zero
    //
    if (nonzero == 0)
        return 0;

    //
    //   Reorthogonalize the vectors
    //
    const std::size_t rank = std::min(channels, static_cast<std::size_t>(nvec));
    Matrix<double> left(channels, rank);
    Matrix<double> right(rank, static_cast<std::size_t>(nvec));
    Vector<double> values(rank);
    if (!linalg::svd<double>(vecs, left, values, right)) {
        Log::warning("The projection vectors have no singular value decomposition.");
        return 0;
    }

    //
    //   Throw away the linearly dependent guys: the values are in descending order
    //
    nproj = static_cast<std::int32_t>(std::ranges::count_if(std::span(values.data_handle(), rank), [&values](double value) { return value / values[0] > 1e-2; }));
    U = to_matrix(mne::columns(left, 0, static_cast<std::size_t>(nproj)));

    //
    //   Here is the celebrated result
    //
    proj -= U * U.T();

    return nproj;
}

//=============================================================================================================

std::int32_t Projection::make_projector(const std::vector<Projection>& projs, const StringList& ch_names, Matrix<double>& proj, const StringList& bads)
{
    Matrix<double> U;
    return make_projector(projs, ch_names, proj, bads, U);
}

//=============================================================================================================

//=============================================================================================================

std::vector<Projection> Projection::compute_from_raw(const Raw& raw,
                                                     MatrixView<const int> events,
                                                     int eventCode,
                                                     float tmin,
                                                     float tmax,
                                                     int nGrad,
                                                     int nMag,
                                                     int nEeg,
                                                     const std::map<std::string, double>& mapReject)
{
    float sfreq = raw.info.sfreq;
    int nchan = raw.info.nchan;

    int minSamp = static_cast<int>(std::round(tmin * sfreq));
    int maxSamp = static_cast<int>(std::round(tmax * sfreq));
    int ns = maxSamp - minSamp + 1;

    if (ns <= 0) {
        Log::warning("[compute_proj_raw] Invalid time window.");
        return {};
    }

    // Collect matching epochs
    std::vector<MatrixXd> epochs;
    const auto reject = [&mapReject](const char* type) {
        const auto it = mapReject.find(type);
        return it == mapReject.end() ? 0.0 : it->second;
    };
    double gradReject = reject("grad");
    double magReject = reject("mag");
    double eegReject = reject("eeg");

    for (int k = 0; k < static_cast<int>(events.extent(0)); ++k) {
        if (events[k, 1] != 0 || events[k, 2] != eventCode)
            continue;

        int evSample = events[k, 0];
        int epochStart = evSample + minSamp;
        int epochEnd = evSample + maxSamp;

        if (epochStart < raw.first_samp || epochEnd > raw.last_samp)
            continue;

        mne::Matrix<double> epochData;
        std::vector<double> epochTimes;
        if (!raw.read_raw_segment(epochData, epochTimes, epochStart, epochEnd))
            continue;

        // Simple peak-to-peak rejection
        bool ok = true;
        for (int c = 0; c < nchan && ok; ++c) {
            if (has_channel(raw.info.bads, raw.info.ch_names[c]))
                continue;
            double pp = Eigen::Map<const Eigen::MatrixXd>(epochData.data_handle(), static_cast<Eigen::Index>(epochData.extent(0)), static_cast<Eigen::Index>(epochData.extent(1))).row(c).maxCoeff() - Eigen::Map<const Eigen::MatrixXd>(epochData.data_handle(), static_cast<Eigen::Index>(epochData.extent(0)), static_cast<Eigen::Index>(epochData.extent(1))).row(c).minCoeff();
            if (raw.info.chs[c].kind == FIFFV_MEG_CH) {
                if (raw.info.chs[c].unit == FIFF_UNIT_T && magReject > 0 && pp > magReject)
                    ok = false;
                else if (raw.info.chs[c].unit != FIFF_UNIT_T && gradReject > 0 && pp > gradReject)
                    ok = false;
            } else if (raw.info.chs[c].kind == FIFFV_EEG_CH && eegReject > 0 && pp > eegReject) {
                ok = false;
            }
        }
        if (!ok)
            continue;

        epochs.emplace_back(Eigen::Map<const Eigen::MatrixXd>(epochData.data_handle(), static_cast<Eigen::Index>(epochData.extent(0)), static_cast<Eigen::Index>(epochData.extent(1))));
    }

    if (epochs.empty()) {
        Log::warning("[compute_proj_raw] No valid epochs found for event {}", eventCode);
        return {};
    }

    Log::info("[compute_proj_raw] {} epochs collected for event {}", epochs.size(), eventCode);

    // SVD of the uncentred data (MNE-C compute_cov_raw_epoch with remove_sample_mean = FALSE,
    // mne.compute_proj_epochs); removing the mean first yields a different subspace.
    MatrixXd data(nchan, epochs.size() * ns);
    for (int e = 0; e < std::ssize(epochs); ++e) {
        data.middleCols(static_cast<Eigen::Index>(e) * ns, ns) = epochs[e];
    }
    const std::array<std::vector<int>, 3> groups = pcaChannelGroups(raw.info);
    const int nVec[3] = {nGrad, nMag, nEeg};
    const char* kinds[3] = {"grad", "mag", "eeg"};
    std::vector<Projection> projs;
    for (int g = 0; g < 3; ++g) {
        StringList descs;
        for (int v = 0; v < nVec[g]; ++v) {
            descs.push_back(std::format("PCA-{}-v{}", kinds[g], v + 1));
        }
        std::ranges::move(pcaProjectors(data, groups[g], raw.info.ch_names, nVec[g], descs), std::back_inserter(projs));
    }

    return projs;
}

//=============================================================================================================

std::vector<Projection> Projection::compute_from_evoked(const Evoked& evoked, int nGrad, int nMag, int nEeg)
{
    if (evoked.data.cols() == 0 || evoked.times.size() == 0) {
        return {};
    }
    const std::string prefix = std::format("{:.3f}-{:.3f}", evoked.times(0), evoked.times(evoked.times.size() - 1));
    const std::array<std::vector<int>, 3> groups = pcaChannelGroups(evoked.info);
    const int nVec[3] = {nGrad, nMag, nEeg};
    const char* kinds[3] = {"planar", "axial", "eeg"};
    std::vector<Projection> projs;
    for (int g = 0; g < 3; ++g) {
        StringList descs;
        for (int v = 0; v < nVec[g]; ++v) {
            descs.push_back(std::format("{}-{}-PCA-{:02}", kinds[g], prefix, v + 1));
        }
        std::ranges::move(pcaProjectors(evoked.data, groups[g], evoked.info.ch_names, nVec[g], descs), std::back_inserter(projs));
    }
    return projs;
}
