//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     evoked.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Florian Schlembach <fschlembach@web.de>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Andreas Griesshammer <ag@fieldlineinc.com>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>
 * @since    0.1.0
 * @date     July 2012
 * @brief    Implementation of @ref Evoked: read / write of one FIFFB_EVOKED block plus baseline / projector / pick operations.
 *
 * Drop-in counterpart of @c mne.Evoked in MNE-Python.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "evoked.h"

#include "channel_name.h"
#include <mne/base/log.h>
#include <mne/base/string_utils.h>
#include <mne/math/numerics.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
#include <cmath>
#include <format>
#include <iterator>
#include <string_view>
#include <cstdint>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Evoked::Evoked()
: nave(-1)
, aspect_kind(-1)
, first(-1)
, last(-1)
, baseline(std::make_pair(-1.0f, -1.0f))
{
}

//=============================================================================================================

void Evoked::clear()
{
    info.clear();
    nave = -1;
    aspect_kind = -1;
    first = -1;
    last = -1;
    comment.clear();
    times.clear();
    data = {};
    proj = {};
    baseline = {-1.0f, -1.0f};
}

//=============================================================================================================

Evoked Evoked::pick_channels(const StringList& include,
                             const StringList& exclude) const
{
    if (include.size() == 0 && exclude.size() == 0)
        return Evoked(*this);

    std::vector<int> sel = Info::pick_channels(this->info.ch_names, include, exclude);
    if (std::ssize(sel) == 0) {
        Log::warning("Warning : No channels match the selection.\n");
        return Evoked(*this);
    }

    Evoked res(*this);
    //
    //   Modify the measurement info
    //
    res.info = Info(res.info.pick_info(sel));
    //
    //   Create the reduced data set
    //
    check_picks(sel, data.extent(0), "Evoked::pick_channels");
    res.data = mne::Matrix<double>(sel.size(), data.extent(1));
    for (std::size_t t = 0; t < data.extent(1); ++t) {
        for (std::size_t row = 0; row < sel.size(); ++row) {
            res.data[row, t] = data[static_cast<std::size_t>(sel[row]), t];
        }
    }

    return res;
}

//=============================================================================================================

mne::Expected<Evoked> Evoked::crop(double tmin, double tmax) const
{
    if (tmin > tmax) {
        return mne::fail(mne::ErrorCode::InvalidArgument, "tmin ({}) must be less than or equal to tmax ({})", tmin, tmax);
    }
    // Each bound a half sample past its nearest sample, as mne.utils._time_mask
    const double sfreq = info.sfreq;
    const double from = std::round(tmin * sfreq) / sfreq - 0.5 / sfreq;
    const double to = std::round(tmax * sfreq) / sfreq + 0.5 / sfreq;
    std::size_t begin = 0;
    while (begin < times.size() && times[begin] < from) {
        ++begin;
    }
    std::size_t end = begin;
    while (end < times.size() && times[end] <= to) {
        ++end;
    }
    if (end == begin) {
        return mne::fail(mne::ErrorCode::InvalidArgument, "no samples remain between tmin {} and tmax {} (the data span {} to {} s)", tmin, tmax,
                         times.empty() ? 0.0f : times.front(), times.empty() ? 0.0f : times.back());
    }
    Evoked res(*this);
    res.data = to_matrix(columns(data, begin, end - begin));
    res.times.assign(times.begin() + static_cast<std::ptrdiff_t>(begin), times.begin() + static_cast<std::ptrdiff_t>(end));
    res.first = first + static_cast<std::int32_t>(begin);
    res.last = res.first + static_cast<std::int32_t>(end - begin) - 1;
    return res;
}

//=============================================================================================================

void Evoked::setInfo(const Info& p_info,
                     bool applyProj)
{
    info = p_info;
    //
    // Set up projection
    //
    if (info.projs.size() == 0 || !applyProj) {
        Log::info("\tNo projector specified for these data.\n");
        this->proj = {};
    } else {
        //   Create the projector
        mne::Matrix<double> projection;
        std::int32_t nproj = info.make_projector(projection);
        if (nproj == 0) {
            Log::warning("\tThe projection vectors do not apply to these channels\n");
            this->proj = {};
        } else {
            Log::info("\tCreated an SSP operator (subspace dimension = {})\n", nproj);
            this->proj = std::move(projection);
        }

        //   The projection items have been activated
        Projection::activate_projs(info.projs);
    }
}

//=============================================================================================================

Evoked& Evoked::operator+=(MatrixView<const double> newData)
{
    if (nave <= 0) {
        data = mne::Matrix<double>(newData.extent(0), newData.extent(1));
        nave = 0;
    }
    if (data.extent(0) != newData.extent(0) || data.extent(1) != newData.extent(1)) {
        throw std::invalid_argument(std::format("Evoked: {} x {} values cannot be added to an average of {} x {}", newData.extent(0), newData.extent(1), data.extent(0), data.extent(1)));
    }
    const auto before = static_cast<double>(nave);
    ++nave;
    for (std::size_t t = 0; t < data.extent(1); ++t) {
        for (std::size_t channel = 0; channel < data.extent(0); ++channel) {
            data[channel, t] = (data[channel, t] * before + newData[channel, t]) / static_cast<double>(nave);
        }
    }
    return *this;
}

//=============================================================================================================

Evoked Evoked::combine(const std::vector<Evoked>& evokeds, CombineWeights weights)
{
    std::vector<double> w;
    double naveSum = 0.0;
    for (const Evoked& e : evokeds) {
        naveSum += e.nave;
    }
    for (const Evoked& e : evokeds) {
        w.push_back(weights == CombineWeights::Nave ? e.nave / naveSum : 1.0 / static_cast<double>(evokeds.size()));
    }
    return combine(evokeds, w);
}

//=============================================================================================================

Evoked Evoked::combine(const std::vector<Evoked>& evokeds, std::span<const double> weights)
{
    if (evokeds.empty() || weights.size() != evokeds.size()) {
        Log::warning("[Evoked::combine] weights must be the same size as the evoked list.");
        return Evoked();
    }
    const Evoked& ref = evokeds.front();
    for (const Evoked& e : evokeds) {
        if (e.info.ch_names != ref.info.ch_names || !std::ranges::equal(e.times, ref.times, [](float a, float b) { return std::abs(a - b) <= 1e-6f; }) || e.data.extent(0) != ref.data.extent(0) || e.data.extent(1) != ref.data.extent(1)) {
            Log::warning("[Evoked::combine] All evoked data must have the same channels and times.");
            return Evoked();
        }
        if ((e.aspect_kind == FIFFV_ASPECT_STD_ERR) != (ref.aspect_kind == FIFFV_ASPECT_STD_ERR)) {
            Log::warning("[Evoked::combine] An average cannot be combined with a standard error.");
            return Evoked();
        }
    }

    const bool errors = ref.aspect_kind == FIFFV_ASPECT_STD_ERR;
    Evoked res(ref);
    res.data = mne::Matrix<double>(ref.data.extent(0), ref.data.extent(1));
    double invNave = 0.0;
    std::string comment;
    for (int i = 0; i < std::ssize(evokeds); ++i) {
        const Evoked& e = evokeds[i];
        const double w = weights[static_cast<std::size_t>(i)];
        std::transform(res.data.data_handle(), res.data.data_handle() + res.data.size(), e.data.data_handle(), res.data.data_handle(), [w, errors](double sum, double value) { return errors ? std::hypot(sum, w * value) : sum + w * value; });
        invNave += w * w / e.nave;
        for (const std::string& bad : e.info.bads) {
            if (!mne::has_channel(res.info.bads, bad)) {
                res.info.bads.push_back(bad);
            }
        }

        const bool unitWeight = std::abs(std::abs(w) - 1.0) <= 1e-8 + 1e-5;
        const std::string weight = unitWeight ? std::string() : std::format("{:.3f} \u00d7 ", std::abs(w));
        const std::string_view sign = w >= 0.0 ? (i == 0 ? "" : " + ") : (i == 0 ? "-" : " - ");
        if (e.comment.contains(" + ")) {
            std::format_to(std::back_inserter(comment), "{}{}({})", sign, weight, e.comment);
        } else {
            std::format_to(std::back_inserter(comment), "{}{}{}", sign, weight, e.comment.empty() ? std::string_view("unknown") : std::string_view(e.comment));
        }
    }
    for (std::size_t at = comment.find(" - - "); at != std::string::npos; at = comment.find(" - - ", at + 3)) {
        comment.replace(at, 5, " + ");
    }
    if (!(invNave > 0.0) || !std::isfinite(invNave)) {
        Log::warning("[Evoked::combine] The weights are all zero, or an evoked data set averages no epochs.");
        return Evoked();
    }
    res.comment = std::move(comment);
    res.nave = static_cast<std::int32_t>(std::lround(1.0 / invNave));
    return res;
}

//=============================================================================================================

void Evoked::applyBaselineCorrection(std::pair<float, float>& p_baseline)
{
    // Skip baseline correction if sentinel value (-1, -1) or equal bounds are passed
    if (p_baseline.first == p_baseline.second) {
        Log::info("\tNo baseline correction applied\n");
        return;
    }

    // Run baseline correction
    Log::info("Applying baseline correction ... (mode: mean)\n");
    Numerics::rescale(data.view(), times, p_baseline, "mean");
    this->baseline = p_baseline;
}
