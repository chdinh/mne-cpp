//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     eog_regression.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.1
 * @date     May 2026
 * @brief    Implementation of EOGRegression.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "eog_regression.h"

#include <mne/core/channel_name.h>
#include <mne/base/log.h>
#include <mne/base/string_utils.h>
#include <mne/core/info.h>
#include <mne/core/channel_info.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/math/linalg_kernels.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// STATIC HELPERS
//=============================================================================================================

namespace
{

bool consistent_channels(const Info& info, std::size_t rows)
{
    if (!rows || info.ch_names.size() != rows || info.chs.size() != rows || (info.nchan > 0 && !std::cmp_equal(info.nchan, rows))) {
        return false;
    }
    std::set<std::string_view> unique;
    for (std::size_t i = 0; i < rows; ++i) {
        const auto& name = info.ch_names[i];
        if (name.empty() || !unique.insert(name).second || (!info.chs[i].ch_name.empty() && !same_channel(name, info.chs[i].ch_name))) {
            return false;
        }
    }
    return true;
}

// Prefer exact names. A case/space-insensitive match is safe only when unique.
int unique_channel(const StringList& names, const std::string& name)
{
    const int row = channel_index(names, name);
    if (row < 0 || names[static_cast<std::size_t>(row)] == name) {
        return row;
    }
    return std::ranges::count_if(names, [&](const auto& candidate) { return same_channel(candidate, name); }) == 1 ? row : -1;
}

bool centered_signal(MatrixView<const double> data, std::size_t row, VectorView<double> signal)
{
    // Subtract a fixed sample first. An exactly flat reference then has zero power even
    // when an offset is large or the sample mean is not representable in binary.
    const double origin = data[row, 0];
    double sum = 0.;
    for (std::size_t t = 0; t < signal.size(); ++t) {
        signal[t] = data[row, t] - origin;
        sum += signal[t];
    }
    if (!std::isfinite(sum)) {
        return false;
    }
    const double mean = sum / static_cast<double>(signal.size());
    for (double& x : signal) {
        x -= mean;
    }
    return true;
}

bool valid_names(const StringList& targets, const StringList& references, const Info* info)
{
    if (targets.empty() || references.empty() || (info && !consistent_channels(*info, info->ch_names.size()))) {
        return false;
    }
    std::set<std::string_view> names;
    std::set<int> rows;
    for (const auto* group : {&targets, &references}) {
        for (const auto& name : *group) {
            if (name.empty() || !names.insert(name).second) {
                return false;
            }
            if (info) {
                const int row = unique_channel(info->ch_names, name);
                if (row < 0 || !rows.insert(row).second) {
                    return false;
                }
            }
        }
    }
    return true;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

bool EOGRegression::fit(MatrixView<const double> data, const Info& info, const StringList& eogChannels)
{
    // A caller may refit using this model's own info() and eogNames().
    [[maybe_unused]] const auto previousInfo = m_info;
    const auto requested = eogChannels;
    *this = {};
    const auto samples = data.extent(1);
    if (!consistent_channels(info, data.extent(0)) || samples < 2) {
        Log::warning("EOGRegression::fit: match every data row to one named channel and provide at least two samples.");
        return false;
    }
    std::vector<std::size_t> references, targets;
    if (requested.empty()) {
        for (std::size_t i = 0; i < info.chs.size(); ++i) {
            if (info.chs[i].kind == FIFFV_EOG_CH && !has_channel(info.bads, info.ch_names[i])) {
                references.push_back(i);
            }
        }
    } else {
        for (const auto& name : requested) {
            const int row = unique_channel(info.ch_names, name);
            if (row < 0 || std::ranges::find(references, static_cast<std::size_t>(row)) != references.end()) {
                Log::warning("EOGRegression::fit: missing, ambiguous or repeated reference channel {}.", name);
                return false;
            }
            references.push_back(static_cast<std::size_t>(row));
        }
    }
    for (const int row : info.pick_data_channels(info.bads)) {
        const auto i = static_cast<std::size_t>(row);
        if (std::ranges::find(references, i) == references.end()) {
            targets.push_back(i);
        }
    }
    const auto count = references.size();
    if (!count || targets.empty() || samples <= count) {
        Log::warning("EOGRegression::fit: provide distinct target and reference channels and more samples than references.");
        return false;
    }

    // One column per centered, unit-length reference. Regress each target independently
    // to avoid a second copy of the recording and a potentially ill-conditioned normal equation.
    Matrix<double> design(samples, count), u(samples, count), vt(count, count);
    Vector<double> scale(count), singular(count), signal(samples);
    for (std::size_t j = 0; j < count; ++j) {
        scale[j] = centered_signal(data, references[j], signal.view()) ? signal.norm() : 0.;
        if (!(scale[j] > 0.) || !std::isfinite(scale[j])) {
            Log::warning("EOGRegression::fit: reference {} is flat or nonfinite.", info.ch_names[references[j]]);
            return false;
        }
        for (std::size_t t = 0; t < samples; ++t) {
            design[t, j] = signal[t] / scale[j];
        }
    }
    if (!linalg::svd(design.view(), u.view(), singular.view(), vt.view()) ||
        !(singular[count - 1] > std::numeric_limits<double>::epsilon() * static_cast<double>(samples) * singular[0])) {
        Log::warning("EOGRegression::fit: reference channels are linearly dependent. Remove redundant references.");
        return false;
    }
    Matrix<double> beta(targets.size(), count);
    Vector<double> projected(count);
    for (std::size_t i = 0; i < targets.size(); ++i) {
        if (!centered_signal(data, targets[i], signal.view())) {
            Log::warning("EOGRegression::fit: nonfinite data on {}.", info.ch_names[targets[i]]);
            return false;
        }
        for (std::size_t j = 0; j < count; ++j) {
            const VectorView<const double> basis(u.data_handle() + j * samples, samples);
            projected[j] = linalg::dot(basis, signal.view()) / singular[j];
        }
        for (std::size_t j = 0; j < count; ++j) {
            const VectorView<const double> vector(vt.data_handle() + j * count, count);
            beta[i, j] = linalg::dot(vector, projected.view()) / scale[j];
            if (!std::isfinite(beta[i, j])) {
                Log::warning("EOGRegression::fit: coefficient outside the numeric range.");
                return false;
            }
        }
    }
    for (auto i : references) {
        m_eogNames.push_back(info.ch_names[i]);
    }
    for (auto i : targets) {
        m_targetNames.push_back(info.ch_names[i]);
    }
    m_matBeta = std::move(beta);
    m_info = std::make_shared<const Info>(info);
    m_bFitted = true;
    return true;
}

//=============================================================================================================

EOGRegression EOGRegression::fromCoefficients(Matrix<double> coefficients, StringList targetNames, StringList eogNames, std::shared_ptr<const Info> info)
{
    EOGRegression reg;
    if (coefficients.extent(0) != targetNames.size() || coefficients.extent(1) != eogNames.size() ||
        !valid_names(targetNames, eogNames, info.get()) ||
        !std::ranges::all_of(std::span(coefficients.data_handle(), coefficients.size()), [](double x) { return std::isfinite(x); })) {
        Log::warning("EOGRegression::fromCoefficients: expected finite coefficients for distinct, named targets and references.");
        return reg;
    }
    reg.m_matBeta = std::move(coefficients);
    reg.m_targetNames = std::move(targetNames);
    reg.m_eogNames = std::move(eogNames);
    reg.m_info = std::move(info);
    reg.m_bFitted = true;
    return reg;
}

//=============================================================================================================

bool EOGRegression::apply(MatrixView<double> data, const Info& info) const
{
    if (!m_bFitted || !data.extent(1) || !consistent_channels(info, data.extent(0))) {
        Log::warning("EOGRegression::apply: provide a fitted model and one named channel per data row.");
        return false;
    }
    std::vector<std::size_t> references, targets;
    std::set<int> used;
    for (const auto& [names, rows] : {std::pair(&m_eogNames, &references), std::pair(&m_targetNames, &targets)}) {
        for (const auto& name : *names) {
            const int row = unique_channel(info.ch_names, name);
            if (row < 0 || !used.insert(row).second) {
                Log::warning("EOGRegression::apply: missing or ambiguous channel {}.", name);
                return false;
            }
            const auto index = static_cast<std::size_t>(row);
            if (m_info) {
                const auto original = unique_channel(m_info->ch_names, name);
                if (original < 0 || static_cast<std::size_t>(original) >= m_info->chs.size()) {
                    return false;
                }
                const auto& before = m_info->chs[static_cast<std::size_t>(original)];
                const auto& now = info.chs[index];
                if (before.kind != now.kind || before.unit != now.unit || before.unit_mul != now.unit_mul) {
                    Log::warning("EOGRegression::apply: channel {} changed type or units.", name);
                    return false;
                }
            }
            rows->push_back(index);
        }
    }

    const auto samples = data.extent(1);
    Matrix<double> centered(samples, references.size());
    for (std::size_t j = 0; j < references.size(); ++j) {
        if (!centered_signal(data, references[j], {centered.data_handle() + j * samples, samples})) {
            Log::warning("EOGRegression::apply: nonfinite reference {}.", m_eogNames[j]);
            return false;
        }
    }
    // Validate the entire projection before writing. A failed correction must never leave
    // a recording with only its first few channels or time points repaired.
    for (const bool commit : {false, true}) {
        for (std::size_t t = 0; t < samples; ++t) {
            for (std::size_t i = 0; i < targets.size(); ++i) {
                double corrected = data[targets[i], t];
                for (std::size_t j = 0; j < references.size(); ++j) {
                    corrected -= m_matBeta[i, j] * centered[t, j];
                }
                if (commit) {
                    data[targets[i], t] = corrected;
                } else if (!std::isfinite(corrected)) {
                    Log::warning("EOGRegression::apply: nonfinite correction on {}.", m_targetNames[i]);
                    return false;
                }
            }
        }
    }
    return true;
}

//=============================================================================================================

bool EOGRegression::fitApply(MatrixView<double> data, const Info& info, const StringList& eogChannels)
{
    EOGRegression reg;
    return reg.fit(data, info, eogChannels) && reg.apply(data, info);
}
