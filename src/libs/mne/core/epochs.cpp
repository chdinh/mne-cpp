//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     epochs.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christof Pieloth <pieloth@labp.htwk-leipzig.de>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Juan GPC <jgarciaprieto@mgh.harvard.edu>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Andreas Griesshammer <ag@fieldlineinc.com>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Implementation of @ref mne::EpochData and @ref mne::Epochs.
 *
 * Reads event-locked epochs from a @ref mne::Raw with peak-to-peak rejection, corrects their baseline and
 * averages them (per event category into an @ref mne::EvokedSet), and cuts continuous data matrices into
 * fixed-length epochs. Parity with @c mne.Epochs and @c mne.make_fixed_length_epochs.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "epochs.h"
#include "channel_name.h"
#include "constants.h"
#include "evoked.h"
#include "evoked_set.h"
#include <mne/base/log.h>
#include <mne/base/string_utils.h>
#include <mne/math/numerics.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <numeric>
#include <utility>
#include <functional>
#include <stdexcept>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINE LOCAL FUNCTIONS
//=============================================================================================================

namespace
{

/** Largest minus smallest value; 0 without values. */
double peak_to_peak(RowView<const double> values)
{
    if (values.extent(0) == 0) {
        return 0.0;
    }
    double least = values[0];
    double greatest = values[0];
    for (std::size_t i = 1; i < values.extent(0); ++i) {
        least = std::min(least, values[i]);
        greatest = std::max(greatest, values[i]);
    }
    return greatest - least;
}

/** Adds @p term to @p sum, of the same shape. */
void add_to(mne::Matrix<double>& sum, const mne::Matrix<double>& term)
{
    std::transform(sum.data_handle(), sum.data_handle() + sum.size(), term.data_handle(), sum.data_handle(), std::plus{});
}

bool same_shape(const mne::Matrix<double>& a, const mne::Matrix<double>& b)
{
    return a.extent(0) == b.extent(0) && a.extent(1) == b.extent(1);
}

/** Subtracts from each channel its mean over the samples @p first to @p last. */
void applyEpochBaseline(mne::Matrix<double>& epoch, int first, int last)
{
    if (first > last || first < 0 || std::cmp_greater_equal(last, epoch.extent(1)))
        return;
    const auto samples = static_cast<double>(last - first + 1);
    std::vector<double> baseline(epoch.extent(0));
    for (int t = first; t <= last; ++t) {
        for (std::size_t channel = 0; channel < baseline.size(); ++channel) {
            baseline[channel] += epoch[channel, static_cast<std::size_t>(t)];
        }
    }
    for (std::size_t t = 0; t < epoch.extent(1); ++t) {
        for (std::size_t channel = 0; channel < baseline.size(); ++channel) {
            epoch[channel, t] -= baseline[channel] / samples;
        }
    }
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

std::vector<EpochData> Epochs::makeFixedLengthEpochs(MatrixView<const double> matData,
                                                     double dSFreq,
                                                     double dDuration,
                                                     double dOverlap,
                                                     bool bDropLast)
{
    std::vector<EpochData> epochs;

    if (matData.size() == 0 || dSFreq <= 0.0 || dDuration <= 0.0) {
        mne::Log::warning("[Epochs::makeFixedLengthEpochs] Invalid input parameters.");
        return epochs;
    }

    if (dOverlap >= dDuration) {
        mne::Log::warning("[Epochs::makeFixedLengthEpochs] Overlap must be less than duration.");
        return epochs;
    }

    const int nTimes = static_cast<int>(matData.extent(1));
    const int epochSamples = static_cast<int>(std::round(dDuration * dSFreq));
    const int stepSamples = static_cast<int>(std::round((dDuration - dOverlap) * dSFreq));

    if (epochSamples <= 0 || stepSamples <= 0)
        return epochs;

    int start = 0;
    while (start + epochSamples <= nTimes) {
        EpochData epoch;
        epoch.data = to_matrix(columns(matData, static_cast<std::size_t>(start), static_cast<std::size_t>(epochSamples)));
        epoch.tmin = static_cast<double>(start) / dSFreq;
        epoch.tmax = static_cast<double>(start + epochSamples - 1) / dSFreq;
        epochs.push_back(epoch);
        start += stepSamples;
    }

    // Handle remaining samples if not dropping last
    if (!bDropLast && start < nTimes) {
        int remaining = nTimes - start;
        EpochData epoch;
        epoch.data = to_matrix(columns(matData, static_cast<std::size_t>(start), static_cast<std::size_t>(remaining)));
        epoch.tmin = static_cast<double>(start) / dSFreq;
        epoch.tmax = static_cast<double>(nTimes - 1) / dSFreq;
        epochs.push_back(epoch);
    }

    return epochs;
}

//=============================================================================================================

std::vector<EpochData> Epochs::concatenateEpochs(const std::vector<std::vector<EpochData>>& epochSets)
{
    std::vector<EpochData> result;
    std::size_t total = 0;
    for (const auto& epochSet : epochSets)
        total += epochSet.size();
    result.reserve(total);

    for (const auto& epochSet : epochSets)
        result.insert(result.end(), epochSet.begin(), epochSet.end());

    return result;
}

//=============================================================================================================

Evoked Epochs::averageEpochs(const std::vector<EpochData>& epochs,
                             double dSFreq,
                             const std::string& comment)
{
    Evoked evoked;

    if (epochs.empty()) {
        mne::Log::warning("[Epochs::averageEpochs] Empty epoch list.");
        return evoked;
    }

    const int nTimes = static_cast<int>(epochs[0].data.extent(1));
    int nEpochs = 0;

    mne::Matrix<double> avg(epochs[0].data.extent(0), epochs[0].data.extent(1));
    for (const auto& epoch : epochs) {
        if (!same_shape(epoch.data, avg)) {
            mne::Log::warning("[Epochs::averageEpochs] Inconsistent epoch dimensions; skipping.");
            continue;
        }
        add_to(avg, epoch.data);
        ++nEpochs;
    }
    avg = std::move(avg) / static_cast<double>(nEpochs);

    // Populate the evoked
    evoked.data = Map<const MatrixXd>(avg.data_handle(), static_cast<Index>(avg.extent(0)), static_cast<Index>(avg.extent(1)));
    evoked.nave = nEpochs;
    evoked.aspect_kind = FIFFV_ASPECT_AVERAGE;
    evoked.comment = comment;

    // Compute times vector from the first epoch
    const double tmin = epochs[0].tmin;
    evoked.first = static_cast<std::int32_t>(std::round(tmin * dSFreq));
    evoked.last = evoked.first + nTimes - 1;

    RowVectorXf times(nTimes);
    for (int i = 0; i < nTimes; ++i)
        times(i) = static_cast<float>(tmin + static_cast<double>(i) / dSFreq);
    evoked.times = times;

    return evoked;
}

//=============================================================================================================

std::vector<mne::Matrix<double>> Epochs::toMatrixList(const std::vector<EpochData>& epochs)
{
    std::vector<mne::Matrix<double>> result;
    result.reserve(epochs.size());

    for (const auto& epoch : epochs)
        result.push_back(epoch.data);

    return result;
}

//=============================================================================================================

void EpochData::applyBaselineCorrection(const std::pair<float, float>& baseline)
{
    // Times on whole sample offsets: an interpolated float grid puts the stimulus sample just after 0
    const std::size_t n = this->data.extent(1);
    const double step = n > 1 ? (this->tmax - this->tmin) / static_cast<double>(n - 1) : 1.0;
    const double first = std::round(this->tmin / step);
    std::vector<float> times(n);
    for (std::size_t i = 0; i < n; ++i)
        times[i] = static_cast<float>((first + static_cast<double>(i)) * step);
    Numerics::rescale(data.view(), times, baseline, "mean");
}

//=============================================================================================================

void EpochData::pick_channels(std::span<const int> sel)
{
    if (std::ssize(sel) == 0) {
        Log::warning("EpochData::pick_channels - Warning : No channels were provided.\n");
        return;
    }

    check_picks(sel, data.extent(0), "EpochData::pick_channels");
    mne::Matrix<double> picked(sel.size(), data.extent(1));
    for (std::size_t t = 0; t < picked.extent(1); ++t) {
        for (std::size_t row = 0; row < sel.size(); ++row) {
            picked[row, t] = data[static_cast<std::size_t>(sel[row]), t];
        }
    }
    data = std::move(picked);
}

//=============================================================================================================

Epochs Epochs::readEpochs(const Raw& raw,
                          MatrixView<const int> events,
                          float tmin,
                          float tmax,
                          std::int32_t event,
                          const std::map<std::string, double>& mapReject,
                          const StringList& lExcludeChs,
                          std::span<const int> picks)
{
    Epochs data;
    data.drop_log.assign(static_cast<std::size_t>(static_cast<int>(events.extent(0))), {});

    // Select the desired events; as mne.Epochs, the others are ignored
    std::vector<std::int32_t> selected;
    for (std::int32_t p = 0; p < static_cast<int>(events.extent(0)); ++p) {
        if (events[p, 2] == event) {
            selected.push_back(p);
        } else {
            data.drop_log[static_cast<std::size_t>(p)] = {"IGNORED"};
        }
    }
    if (!selected.empty()) {
        Log::info("[Epochs::readEpochs] {} matching events found", selected.size());
    } else {
        Log::warning("[Epochs::readEpochs] No desired events found.");
        return data;
    }

    // If picks are empty, pick all
    std::vector<int> picksNew = {picks.begin(), picks.end()};
    if (std::ssize(picks) <= 0) {
        picksNew.resize(raw.info.chs.size());
        for (int i = 0; i < std::ssize(raw.info.chs); ++i) {
            picksNew[i] = i;
        }
    }

    // The rows of an epoch are the picked channels, so their types and names come from the picked info
    const Info pickedInfo = raw.info.pick_info(picksNew);

    std::int32_t dropCount = 0;
    std::vector<double> timesDummy;

    for (const std::int32_t p : selected) {
        std::vector<std::string>& log = data.drop_log[static_cast<std::size_t>(p)];
        // Read a data segment; like mne.Epochs: both ends rounded to the nearest sample
        const std::int32_t event_samp = events[p, 0];
        const std::int32_t from = event_samp + static_cast<std::int32_t>(std::lround(tmin * raw.info.sfreq));
        const std::int32_t to = event_samp + static_cast<std::int32_t>(std::lround(tmax * raw.info.sfreq));
        // A window that begins before the data has no data, one that ends after it is too short
        if (from < raw.first_samp) {
            log = {"NO_DATA"};
            continue;
        }
        if (to > raw.last_samp) {
            log = {"TOO_SHORT"};
            continue;
        }

        auto epoch = std::make_shared<EpochData>();
        if (!raw.read_raw_segment(epoch->data, timesDummy, from, to, picksNew)) {
            Log::warning("[Epochs::readEpochs] Can't read the event data segments.");
            log = {"NO_DATA"};
            continue;
        }
        if (!data.empty() && epoch->data.size() != data.back()->data.size()) {
            log = {"TOO_SHORT"};
            continue;
        }
        epoch->event = event;
        epoch->eventSample = event_samp;
        epoch->tmin = tmin;
        epoch->tmax = tmax;
        epoch->rejectReasons = artifactChannels(epoch->data.view(), pickedInfo, mapReject, lExcludeChs);
        epoch->bReject = !epoch->rejectReasons.empty();
        if (epoch->bReject) {
            Log::info("[Epochs::readEpochs] Reject trial because of channel {}", epoch->rejectReasons.front());
            dropCount++;
        }
        data.push_back(std::move(epoch));
        data.selection.push_back(p);
    }

    Log::info("[Epochs::readEpochs] Read a total of {} epochs of type {} and marked {} for rejection.", data.size(), event, dropCount);

    return data;
}

//=============================================================================================================

Evoked Epochs::average(const Info& info,
                       std::int32_t first,
                       std::int32_t last,
                       std::span<const int> sel,
                       bool proj) const
{
    Evoked p_evoked;

    Log::info("[Epochs::average] Calculate evoked. ");

    if (this->empty()) {
        p_evoked.aspect_kind = FIFFV_ASPECT_STD_ERR;
        return p_evoked;
    }
    mne::Matrix<double> average(this->front()->data.extent(0), this->front()->data.extent(1));
    const auto add = [&average](const EpochData& epoch) {
        if (!same_shape(epoch.data, average)) {
            throw std::invalid_argument("Epochs::average: the epochs have different sizes");
        }
        add_to(average, epoch.data);
    };
    if (!sel.empty()) {
        p_evoked.nave = static_cast<int>(sel.size());
        for (const int k : sel) {
            add(*this->at(static_cast<std::size_t>(k)));
        }
    } else {
        p_evoked.nave = static_cast<int>(this->size());
        for (const std::shared_ptr<EpochData>& epoch : *this) {
            add(*epoch);
        }
    }
    average = std::move(average) / static_cast<double>(p_evoked.nave);

    Log::info("[Epochs::average] {} averages used [done]", p_evoked.nave);

    p_evoked.setInfo(info, proj);

    p_evoked.aspect_kind = FIFFV_ASPECT_AVERAGE;

    p_evoked.first = first;
    p_evoked.last = last;

    // Sample times relative to the event, as in readEpochs (and mne.Epochs.times)
    const long firstSample = std::lround(static_cast<float>(this->front()->tmin) * info.sfreq);
    p_evoked.times.resize(static_cast<Eigen::Index>(this->front()->data.extent(1)));
    for (Eigen::Index i = 0; i < p_evoked.times.size(); ++i) {
        p_evoked.times[i] = static_cast<float>((firstSample + i) / info.sfreq);
    }

    p_evoked.comment = std::to_string(this->front()->event);

    if (p_evoked.proj.extent(0) > 0) {
        average = p_evoked.proj * average;
        Log::info("[Epochs::average] SSP projectors applied to the evoked data");
    }

    p_evoked.data = Map<const MatrixXd>(average.data_handle(), static_cast<Index>(average.extent(0)), static_cast<Index>(average.extent(1)));

    return p_evoked;
}

//=============================================================================================================

void Epochs::applyBaselineCorrection(const std::pair<float, float>& baseline)
{
    // Run baseline correction
    for (const std::shared_ptr<EpochData>& epoch : *this) {
        epoch->applyBaselineCorrection(baseline);
    }
}

//=============================================================================================================

void Epochs::dropRejected()
{
    const bool indexed = selection.size() == size();
    std::vector<std::shared_ptr<EpochData>> keptEpochs;
    std::vector<int> keptSelection;
    for (std::size_t k = 0; k < size(); ++k) {
        const std::shared_ptr<EpochData>& epoch = (*this)[k];
        if (!epoch->isRejected()) {
            keptEpochs.push_back(epoch);
            if (indexed) {
                keptSelection.push_back(selection[k]);
            }
        } else if (indexed && selection[k] >= 0 && static_cast<std::size_t>(selection[k]) < drop_log.size()) {
            drop_log[static_cast<std::size_t>(selection[k])] = epoch->bUserReject ? std::vector<std::string>{"USER"} : epoch->rejectReasons;
        }
    }
    static_cast<std::vector<std::shared_ptr<EpochData>>&>(*this) = std::move(keptEpochs);
    if (indexed) {
        selection = std::move(keptSelection);
    }
}

//=============================================================================================================

void Epochs::resetIndex()
{
    selection.resize(size());
    std::iota(selection.begin(), selection.end(), 0);
    drop_log.assign(size(), {});
}

//=============================================================================================================

void Epochs::pick_channels(std::span<const int> sel)
{
    for (const std::shared_ptr<EpochData>& epoch : *this) {
        epoch->pick_channels(sel);
    }
}

//=============================================================================================================

bool Epochs::checkForArtifact(MatrixView<const double> data,
                              const Info& pInfo,
                              const std::map<std::string, double>& mapReject,
                              const StringList& lExcludeChs)
{
    return !artifactChannels(data, pInfo, mapReject, lExcludeChs).empty();
}

//=============================================================================================================

StringList Epochs::artifactChannels(MatrixView<const double> data,
                                    const Info& pInfo,
                                    const std::map<std::string, double>& mapReject,
                                    const StringList& lExcludeChs)
{
    StringList offending;
    if (mapReject.empty()) {
        return offending;
    }
    const auto type_of = [](const ChannelInfo& ch) -> const char* {
        if (ch.kind == FIFFV_MEG_CH && ch.unit == FIFF_UNIT_T) {
            return "mag";
        }
        if (ch.kind == FIFFV_MEG_CH && ch.unit == FIFF_UNIT_T_M) {
            return "grad";
        }
        if (ch.kind == FIFFV_EEG_CH) {
            return "eeg";
        }
        if (ch.kind == FIFFV_EOG_CH) {
            return "eog";
        }
        return nullptr;
    };
    // As mne.Epochs(reject=...) reports them: by channel type in the order of the limits, then in channel order
    int checked = 0;
    for (const auto& [type, limit] : mapReject) {
        for (int i = 0; i < std::ssize(pInfo.chs) && std::cmp_less(i, data.extent(0)); ++i) {
            const ChannelInfo& ch = pInfo.chs.at(static_cast<std::size_t>(i));
            const char* key = type_of(ch);
            if (key == nullptr || type != key || mne::has_channel(lExcludeChs, ch.ch_name) || mne::has_channel(pInfo.bads, ch.ch_name) || ch.chpos.coil_type == FIFFV_COIL_BABY_REF_MAG || ch.chpos.coil_type == FIFFV_COIL_BABY_REF_MAG2) {
                continue;
            }
            ++checked;
            if (peak_to_peak(row(data, static_cast<std::size_t>(i))) > limit) {
                offending.push_back(ch.ch_name);
            }
        }
    }
    if (checked == 0) {
        Log::warning("[Epochs::checkForArtifact] No channels found to scan for artifacts. Do not reject. Returning.");
    }
    return offending;
}

//=============================================================================================================

EvokedSet Epochs::averageCategories(const Raw& raw,
                                    MatrixView<const int> events,
                                    const std::vector<int>& eventCodes,
                                    const StringList& comments,
                                    float tmin,
                                    float tmax,
                                    const std::map<std::string, double>& mapReject,
                                    const std::pair<float, float>& baseline,
                                    bool proj)
{
    EvokedSet evokedSet;
    evokedSet.info = raw.info;

    float sfreq = raw.info.sfreq;

    bool doBaseline = (baseline.first != baseline.second);

    // Process each category (event code)
    for (int j = 0; j < std::ssize(eventCodes); ++j) {
        int eventCode = eventCodes[j];
        const std::string comment = (j < std::ssize(comments)) ? comments[static_cast<std::size_t>(j)]
                                                               : std::format("cat_{}", eventCode);

        // Read epochs for this event code using the existing readEpochs
        Epochs epochList = Epochs::readEpochs(raw, events,
                                              tmin, tmax,
                                              eventCode,
                                              mapReject);

        if (epochList.empty()) {
            Log::warning("[Epochs::averageCategories] No epochs found for event {} - skipping category.", eventCode);
            continue;
        }

        // Apply baseline correction
        if (doBaseline) {
            epochList.applyBaselineCorrection(baseline);
        }

        // Drop rejected epochs
        epochList.dropRejected();

        if (epochList.empty()) {
            Log::warning("[Epochs::averageCategories] All epochs rejected for event {} - skipping category.", eventCode);
            continue;
        }

        // Compute the average
        int minSamp = static_cast<int>(std::round(tmin * sfreq));
        int maxSamp = static_cast<int>(std::round(tmax * sfreq));

        Evoked evoked = epochList.average(raw.info,
                                          minSamp,
                                          maxSamp,
                                          {},
                                          proj);

        evoked.comment = comment;
        evoked.baseline = doBaseline ? baseline : std::pair<float, float>(0.0f, 0.0f);
        evokedSet.evoked.push_back(evoked);
    }

    return evokedSet;
}

//=============================================================================================================

Evoked Epochs::computeAverage(const Raw& raw,
                              MatrixView<const int> matEvents,
                              float fTMinS,
                              float fTMaxS,
                              std::int32_t eventType,
                              bool bApplyBaseline,
                              float fTBaselineFromS,
                              float fTBaselineToS,
                              const std::map<std::string, double>& mapReject,
                              const StringList& lExcludeChs,
                              std::span<const int> picks)
{
    Epochs lstEpochDataList = Epochs::readEpochs(raw,
                                                 matEvents,
                                                 fTMinS,
                                                 fTMaxS,
                                                 eventType,
                                                 mapReject,
                                                 lExcludeChs,
                                                 picks);

    if (bApplyBaseline) {
        std::pair<float, float> baselinePair(fTBaselineFromS, fTBaselineToS);
        lstEpochDataList.applyBaselineCorrection(baselinePair);
    }

    if (!mapReject.empty()) {
        lstEpochDataList.dropRejected();
    }

    if (lstEpochDataList.empty())
        return Evoked();

    const std::int32_t first = static_cast<std::int32_t>(std::lround(fTMinS * raw.info.sfreq));
    Evoked evoked = lstEpochDataList.average(raw.info.pick_info(picks),
                                             first,
                                             first + static_cast<std::int32_t>(lstEpochDataList.front()->data.extent(1)) - 1);
    evoked.baseline = bApplyBaseline ? std::pair<float, float>(fTBaselineFromS, fTBaselineToS)
                                     : std::pair<float, float>(0.0f, 0.0f);
    return evoked;
}

//=============================================================================================================

std::vector<EpochData> Epochs::extractEpochs(MatrixView<const double> matData,
                                             const std::vector<int>& eventSamples,
                                             double dSFreq,
                                             double dTmin,
                                             double dTmax,
                                             const std::optional<std::pair<double, double>>& baseline,
                                             double dReject,
                                             const std::vector<int>& eventCodes)
{
    std::vector<EpochData> epochs;

    if (matData.size() == 0 || eventSamples.empty())
        return epochs;
    if (dSFreq <= 0.0) {
        Log::warning("Epochs::extractEpochs: invalid sampling frequency.");
        return epochs;
    }

    const int nSamp = static_cast<int>(matData.extent(1));
    const int nCh = static_cast<int>(matData.extent(0));

    // Convert time to sample offsets
    const int iOffset0 = static_cast<int>(std::round(dTmin * dSFreq));
    const int iOffset1 = static_cast<int>(std::round(dTmax * dSFreq));
    const int epochLen = iOffset1 - iOffset0 + 1;

    if (epochLen <= 0) {
        Log::warning("Epochs::extractEpochs: tmax must be > tmin.");
        return epochs;
    }

    // Baseline window sample indices within the epoch (0-based)
    const int iBase0 = baseline ? static_cast<int>(std::round((baseline->first - dTmin) * dSFreq)) : 0;
    const int iBase1 = baseline ? static_cast<int>(std::round((baseline->second - dTmin) * dSFreq)) : -1;

    const bool bHaveCodes = (eventCodes.size() == eventSamples.size());

    for (int ev = 0; ev < std::ssize(eventSamples); ++ev) {
        const int evSamp = eventSamples[ev];
        const int s0 = evSamp + iOffset0;
        const int s1 = evSamp + iOffset1;

        // Skip if epoch extends outside the recording
        if (s0 < 0 || s1 >= nSamp)
            continue;

        EpochData epoch;
        epoch.data = to_matrix(columns(matData, static_cast<std::size_t>(s0), static_cast<std::size_t>(epochLen)));
        epoch.tmin = static_cast<float>(dTmin);
        epoch.tmax = static_cast<float>(dTmax);
        epoch.event = bHaveCodes ? eventCodes[ev] : 1;
        epoch.eventSample = evSamp;
        epoch.bReject = false;

        // Baseline correction
        if (baseline) {
            applyEpochBaseline(epoch.data, iBase0, iBase1);
        }

        // Amplitude rejection: peak-to-peak per channel
        if (dReject > 0.0) {
            for (int ch = 0; ch < nCh; ++ch) {
                if (peak_to_peak(row(epoch.data, static_cast<std::size_t>(ch))) > dReject) {
                    epoch.bReject = true;
                    break;
                }
            }
        }

        epochs.push_back(epoch);
    }

    return epochs;
}

//=============================================================================================================

mne::Matrix<double> Epochs::averageData(const std::vector<EpochData>& epochs)
{
    mne::Matrix<double> result;
    int nGood = 0;

    for (const EpochData& ep : epochs) {
        if (ep.bReject)
            continue;
        if (result.size() == 0) {
            result = ep.data;
        } else {
            if (!same_shape(ep.data, result)) {
                Log::warning("Epochs::averageData: epoch dimension mismatch, skipping.");
                continue;
            }
            add_to(result, ep.data);
        }
        ++nGood;
    }

    if (nGood > 1)
        result = std::move(result) / static_cast<double>(nGood);
    return result;
}

//=============================================================================================================

std::vector<EpochData> Epochs::rejectMarked(const std::vector<EpochData>& epochs)
{
    std::vector<EpochData> good;
    good.reserve(epochs.size());
    for (const EpochData& ep : epochs) {
        if (!ep.bReject)
            good.push_back(ep);
    }
    return good;
}
