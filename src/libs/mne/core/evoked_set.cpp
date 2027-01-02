//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     evoked_set.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Florian Schlembach <fschlembach@web.de>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Andreas Griesshammer <ag@fieldlineinc.com>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>
 * @since    0.1.0
 * @date     July 2012
 * @brief    Implementation of @ref EvokedSet: channel picking, compensation, grand average and batch averaging.
 *
 * Owns one @ref Info and one @ref Evoked per averaging
 * condition. The ave-description structs (@ref RejectionParams,
 * @ref AverageCategory, @ref AverageDescription) feed the batch
 * averaging path.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "evoked_set.h"

#include "average_description.h"
#include "channel_name.h"
#include "events.h"
#include "raw.h"
#include <mne/base/log.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <memory>
#include <format>
#include <cmath>
#include <numeric>
#include <functional>
#include <utility>
#include <vector>
#include <cstdint>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

EvokedSet::EvokedSet()
{
}

//=============================================================================================================

EvokedSet::EvokedSet(const EvokedSet& p_EvokedSet)
: info(p_EvokedSet.info)
, evoked(p_EvokedSet.evoked)
{
}

//=============================================================================================================

EvokedSet::~EvokedSet()
{
}

//=============================================================================================================

void EvokedSet::clear()
{
    info.clear();
    evoked.clear();
}

//=============================================================================================================

EvokedSet EvokedSet::pick_channels(const StringList& include,
                                   const StringList& exclude) const
{
    EvokedSet res;

    //
    //   Update info to match the channel selection
    //
    std::vector<int> sel = Info::pick_channels(this->info.ch_names, include, exclude);
    if (std::ssize(sel) > 0) {
        res.info = this->info.pick_info(sel);
    } else {
        res.info = this->info;
    }

    res.evoked.reserve(evoked.size());
    for (const Evoked& ev : evoked)
        res.evoked.push_back(ev.pick_channels(include, exclude));

    return res;
}

//=============================================================================================================

bool EvokedSet::compensate_to(std::int32_t to)
{
    const std::int32_t now = info.get_current_comp();

    if (now == to) {
        Log::info("Data is already compensated as desired.\n");
        return false;
    }

    Compensation ctf_comp;
    if (!info.make_compensator(now, to, ctf_comp)) {
        Log::warning("[EvokedSet::compensate_to] Cannot change compensation from grade {} to {}.", now, to);
        return false;
    }

    for (Evoked& response : evoked) {
        response.data = ctf_comp.data.data * response.data;
        response.info.set_current_comp(to);
    }
    info.set_current_comp(to);

    return true;
}

//=============================================================================================================

bool EvokedSet::find_evoked(const EvokedSet& p_EvokedSet) const
{
    if (!p_EvokedSet.evoked.size()) {
        Log::warning("No evoked response data sets in {}\n", p_EvokedSet.info.filename);
        return false;
    } else
        Log::info("\nFound {} evoked response data sets in {} :\n", p_EvokedSet.evoked.size(), p_EvokedSet.info.filename);

    for (std::int32_t i = 0; i < std::ssize(p_EvokedSet.evoked); ++i) {
        Log::info("{} ({})\n", p_EvokedSet.evoked.at(i).comment, p_EvokedSet.evoked.at(i).aspectKindToString());
    }

    return true;
}

//=============================================================================================================

EvokedSet EvokedSet::computeGrandAverage(const std::vector<EvokedSet>& evokedSets)
{
    EvokedSet grandAvg;

    if (evokedSets.empty()) {
        Log::warning("[EvokedSet::computeGrandAverage] No evoked sets provided.");
        return grandAvg;
    }

    int nCat = static_cast<int>(evokedSets.front().evoked.size());
    for (const EvokedSet& eset : evokedSets) {
        nCat = std::min(nCat, static_cast<int>(eset.evoked.size()));
    }

    for (int j = 0; j < nCat; ++j) {
        // Drop every channel marked bad in any data set, then keep the common channels.
        StringList bads;
        for (const EvokedSet& eset : evokedSets) {
            for (const std::string& bad : eset.evoked[j].info.bads) {
                if (!mne::has_channel(bads, bad)) {
                    bads.push_back(bad);
                }
            }
        }
        StringList common;
        for (const std::string& name : evokedSets.front().evoked[j].info.ch_names) {
            bool inAll = !mne::has_channel(bads, name);
            for (const EvokedSet& eset : evokedSets) {
                inAll = inAll && mne::has_channel(eset.evoked[j].info.ch_names, name);
            }
            if (inAll) {
                common.push_back(name);
            }
        }

        std::vector<Evoked> picked;
        picked.reserve(evokedSets.size());
        for (const EvokedSet& eset : evokedSets) {
            picked.push_back(eset.evoked[j].pick_channels(common));
        }
        Evoked avg = Evoked::combine(picked, Evoked::CombineWeights::Equal);
        if (avg.empty()) {
            continue;
        }
        avg.nave = static_cast<std::int32_t>(evokedSets.size());
        avg.comment = std::format("Grand average (n = {})", avg.nave);
        grandAvg.info = avg.info;
        grandAvg.evoked.push_back(avg);
    }

    return grandAvg;
}

//=============================================================================================================

void EvokedSet::subtractBaseline(MatrixView<double> epoch, int bminSamp, int bmaxSamp)
{
    const int first = std::max(bminSamp, 0);
    const int last = std::min(bmaxSamp, static_cast<int>(epoch.extent(1)) - 1);
    if (first >= last) {
        return;
    }
    for (std::size_t c = 0; c < epoch.extent(0); ++c) {
        double sum = 0.0;
        for (int s = first; s <= last; ++s) {
            sum += epoch[c, s];
        }
        const double mean = sum / (last - first + 1);
        for (std::size_t s = 0; s < epoch.extent(1); ++s) {
            epoch[c, s] -= mean;
        }
    }
}

//=============================================================================================================

EvokedSet EvokedSet::computeAverages(const Raw& raw,
                                     const AverageDescription& desc,
                                     MatrixView<const int> events,
                                     std::string& log)
{
    EvokedSet evokedSet;
    evokedSet.info = raw.info;

    float sfreq = raw.info.sfreq;
    int nchan = raw.info.nchan;

    log.clear();
    log += std::format("Averaging: {}\n", desc.comment);

    // Process each category
    for (int j = 0; j < std::ssize(desc.categories); ++j) {
        const AverageCategory& cat = desc.categories[j];

        // Compute sample indices
        int minSamp = static_cast<int>(std::round(cat.tmin * sfreq));
        int maxSamp = static_cast<int>(std::round(cat.tmax * sfreq));
        int ns = maxSamp - minSamp + 1;
        int delaySamp = static_cast<int>(std::round(cat.delay * sfreq));

        // Baseline sample range (relative to epoch start)
        int bminSamp = 0, bmaxSamp = 0;
        if (cat.doBaseline) {
            bminSamp = static_cast<int>(std::round(cat.bmin * sfreq)) - minSamp;
            bmaxSamp = static_cast<int>(std::round(cat.bmax * sfreq)) - minSamp;
        }

        // Accumulator
        mne::Matrix<double> sumData(static_cast<std::size_t>(nchan), static_cast<std::size_t>(ns));
        // The mean so far and the sum of squared deviations from it (Welford), which lose no digits to a large offset
        mne::Matrix<double> mean(cat.doStdErr ? sumData.extent(0) : 0, cat.doStdErr ? sumData.extent(1) : 0);
        mne::Matrix<double> squares = mean;
        int nave = 0;

        log += std::format("\n  Category: {}\n", cat.comment);
        log += std::format("    t = {:.1f} ... {:.1f} ms\n", 1000.0 * cat.tmin, 1000.0 * cat.tmax);

        // Iterate over events
        for (int k = 0; k < static_cast<int>(events.extent(0)); ++k) {
            if (!Events::match_event(cat, events, k))
                continue;

            int evSample = events[k, 0];
            int epochStart = evSample + delaySamp + minSamp;
            int epochEnd = evSample + delaySamp + maxSamp;

            // Check bounds
            if (epochStart < raw.first_samp || epochEnd > raw.last_samp)
                continue;

            // Read epoch
            mne::Matrix<double> epochData;
            std::vector<double> epochTimes;
            if (!raw.read_raw_segment(epochData, epochTimes, epochStart, epochEnd)) {
                log += std::format("    Error reading epoch at sample {}\n", evSample);
                continue;
            }

            // Artifact rejection
            std::string rejReason;
            if (!checkArtifacts(epochData.view(), raw.info, raw.info.bads, desc.rej, rejReason)) {
                log += std::format("    {:>7} {:<10.3f} {:>3} {:>3} [{}] {} [omit]\n", evSample, static_cast<float>(evSample) / sfreq, events[k, 1], events[k, 2], cat.comment, rejReason);
                continue;
            }

            // Baseline correction
            if (cat.doBaseline) {
                subtractBaseline(epochData.view(), bminSamp, bmaxSamp);
            }

            // Absolute value
            if (cat.doAbs) {
                std::transform(epochData.data_handle(), epochData.data_handle() + epochData.size(), epochData.data_handle(), [](double value) { return std::abs(value); });
            }

            // Accumulate
            std::transform(sumData.data_handle(), sumData.data_handle() + sumData.size(), epochData.data_handle(), sumData.data_handle(), std::plus{});
            nave++;
            for (std::size_t i = 0; i < mean.size(); ++i) {
                const double value = epochData.data_handle()[i];
                const double deviation = value - mean.data_handle()[i];
                mean.data_handle()[i] += deviation / nave;
                squares.data_handle()[i] += deviation * (value - mean.data_handle()[i]);
            }

            log += std::format("    {:>7} {:<10.3f} {:>3} {:>3} [{}]\n", evSample, static_cast<float>(evSample) / sfreq, events[k, 1], events[k, 2], cat.comment);
        }

        // Compute average
        Evoked evoked;
        evoked.comment = cat.comment;
        evoked.first = minSamp;
        evoked.last = maxSamp;
        evoked.nave = nave;
        evoked.aspect_kind = FIFFV_ASPECT_AVERAGE;

        // Build times vector
        for (int k = 0; k < ns; ++k)
            evoked.times.push_back(static_cast<float>(minSamp + k) / sfreq);

        evoked.data = nave > 0 ? std::move(sumData) / static_cast<double>(nave) : std::move(sumData);

        evoked.info = raw.info;

        evokedSet.evoked.push_back(evoked);
        if (cat.doStdErr && nave < 2) {
            Log::warning("[EvokedSet::computeAverages] The standard error of {} needs at least two epochs.", cat.comment);
        } else if (cat.doStdErr) {
            const double n = nave;
            std::transform(squares.data_handle(), squares.data_handle() + squares.size(), squares.data_handle(), [n](double sum) { return std::sqrt(sum / ((n - 1.0) * n)); });
            evoked.data = std::move(squares);
            evoked.aspect_kind = FIFFV_ASPECT_STD_ERR;
            evokedSet.evoked.push_back(std::move(evoked));
        }
        log += std::format("    nave = {}\n", nave);
    }

    return evokedSet;
}

//=============================================================================================================

bool EvokedSet::checkArtifacts(MatrixView<const double> epoch,
                               const Info& info,
                               const StringList& bads,
                               const RejectionParams& rej,
                               std::string& reason)
{
    if (epoch.extent(1) == 0) {
        reason = "Epoch has no samples.";
        return false;
    }
    if (epoch.extent(0) != info.chs.size() || epoch.extent(0) != info.ch_names.size()) {
        reason = "Epoch channel count does not match channel metadata.";
        return false;
    }
    for (std::size_t c = 0; c < epoch.extent(0); ++c) {
        if (mne::has_channel(bads, info.ch_names[c]))
            continue;

        double minVal = epoch[c, 0];
        double maxVal = minVal;
        for (std::size_t t = 1; t < epoch.extent(1); ++t) {
            const double sample = epoch[c, t];
            minVal = std::min(minVal, sample);
            maxVal = std::max(maxVal, sample);
        }
        const double pp = maxVal - minVal;

        int chKind = info.chs[c].kind;
        int chUnit = info.chs[c].unit;

        if (chKind == FIFFV_MEG_CH) {
            if (chUnit == FIFF_UNIT_T) {
                // Magnetometer
                if (rej.megMagReject > 0 && pp > rej.megMagReject) {
                    reason = std::format("{} : {:.1f} fT > {:.1f} fT", info.ch_names[c], pp * 1e15, rej.megMagReject * 1e15);
                    return false;
                }
                if (rej.megMagFlat > 0 && pp < rej.megMagFlat) {
                    reason = std::format("{} : {:.1f} fT < {:.1f} fT (flat)", info.ch_names[c], pp * 1e15, rej.megMagFlat * 1e15);
                    return false;
                }
            } else {
                // Gradiometer
                if (rej.megGradReject > 0 && pp > rej.megGradReject) {
                    reason = std::format("{} : {:.1f} fT/cm > {:.1f} fT/cm", info.ch_names[c], pp * 1e13, rej.megGradReject * 1e13);
                    return false;
                }
                if (rej.megGradFlat > 0 && pp < rej.megGradFlat) {
                    reason = std::format("{} : {:.1f} fT/cm < {:.1f} fT/cm (flat)", info.ch_names[c], pp * 1e13, rej.megGradFlat * 1e13);
                    return false;
                }
            }
        } else if (chKind == FIFFV_EEG_CH) {
            if (rej.eegReject > 0 && pp > rej.eegReject) {
                reason = std::format("{} : {:.1f} uV > {:.1f} uV", info.ch_names[c], pp * 1e6, rej.eegReject * 1e6);
                return false;
            }
            if (rej.eegFlat > 0 && pp < rej.eegFlat) {
                reason = std::format("{} : {:.1f} uV < {:.1f} uV (flat)", info.ch_names[c], pp * 1e6, rej.eegFlat * 1e6);
                return false;
            }
        } else if (chKind == FIFFV_EOG_CH) {
            if (rej.eogReject > 0 && pp > rej.eogReject) {
                reason = std::format("{} : {:.1f} uV > {:.1f} uV (EOG)", info.ch_names[c], pp * 1e6, rej.eogReject * 1e6);
                return false;
            }
            if (rej.eogFlat > 0 && pp < rej.eogFlat) {
                reason = std::format("{} : EOG flat", info.ch_names[c]);
                return false;
            }
        } else if (chKind == FIFFV_ECG_CH) {
            if (rej.ecgReject > 0 && pp > rej.ecgReject) {
                reason = std::format("{} : {:.2f} mV > {:.2f} mV (ECG)", info.ch_names[c], pp * 1e3, rej.ecgReject * 1e3);
                return false;
            }
            if (rej.ecgFlat > 0 && pp < rej.ecgFlat) {
                reason = std::format("{} : ECG flat", info.ch_names[c]);
                return false;
            }
        }
    }
    return true;
}
