//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     raw.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Florian Schlembach <fschlembach@web.de>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Ruben Doerfel <doerfelruben@aol.com>
 * @since    0.1.0
 * @date     October 2012
 * @brief    Implementation of @ref Raw: a continuous recording that reads its samples from a @ref RawSource.
 *
 * @ref Raw::read_raw_segment hands the requested sample window to the
 * source of the file format, which decodes it through the channel cals,
 * the compensator and the active projectors into a contiguous Eigen matrix.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "raw.h"

#include <mne/base/log.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Raw::~Raw()
{
}

//=============================================================================================================

void Raw::clear()
{
    info.clear();
    first_samp = -1;
    last_samp = -1;
    cals = RowVectorXd();
    source.reset();
    proj = {};
    comp.clear();
    annotations.clear();
}

//=============================================================================================================

std::pair<VectorXd, VectorXd> Raw::get_annotation_spans() const
{
    const double firstTime = static_cast<double>(first_samp) / static_cast<double>(info.sfreq);
    VectorXd onsets(static_cast<Eigen::Index>(annotations.size()));
    VectorXd ends(onsets.size());
    for (std::size_t k = 0; k < annotations.size(); ++k) {
        onsets(static_cast<Eigen::Index>(k)) = annotations[k].onset - firstTime;
        ends(static_cast<Eigen::Index>(k)) = onsets(static_cast<Eigen::Index>(k)) + annotations[k].duration;
    }
    return {onsets, ends};
}

//=============================================================================================================

RawSource::~RawSource() = default;

//=============================================================================================================

Expected<void> Raw::read_samples(MatrixView<double> samples, std::size_t start, std::span<const int> picks) const
{
    const std::int64_t length = static_cast<std::int64_t>(last_samp) - first_samp + 1;
    const auto count = samples.extent(1);
    if (!source || info.nchan <= 0 || length <= 0 || start >= static_cast<std::uint64_t>(length) || count == 0 || count > static_cast<std::uint64_t>(length) - start || count > std::numeric_limits<std::int32_t>::max()) {
        return fail(ErrorCode::InvalidArgument, "The requested sample window is empty or outside the recording.");
    }
    const auto rows = picks.empty() ? static_cast<std::size_t>(info.nchan) : picks.size();
    if (samples.extent(0) != rows || rows > std::numeric_limits<int>::max() || samples.data_handle() == nullptr || std::ranges::any_of(picks, [this](int channel) { return channel < 0 || channel >= info.nchan; })) {
        return fail(ErrorCode::InvalidArgument, "The destination rows and selected recording channels must agree.");
    }
    std::vector<int> selection(static_cast<Eigen::Index>(picks.size()));
    std::copy(picks.begin(), picks.end(), selection.data());
    const auto first = static_cast<std::int32_t>(first_samp + static_cast<std::int64_t>(start));
    const auto last = static_cast<std::int32_t>(first + static_cast<std::int64_t>(count) - 1);
    MatrixXd data, times;
    if (!read_raw_segment(data, times, first, last, selection) || data.rows() != static_cast<Eigen::Index>(rows) || data.cols() != static_cast<Eigen::Index>(count)) {
        return fail(ErrorCode::Io, "Could not read the entire sample window.");
    }
    std::copy_n(data.data(), data.size(), samples.data_handle());
    return {};
}

//=============================================================================================================

bool Raw::read_raw_segment(MatrixXd& data,
                           MatrixXd& times,
                           std::int32_t from,
                           std::int32_t to,
                           std::span<const int> sel,
                           bool do_debug) const
{
    if (from == -1)
        from = this->first_samp;
    if (to == -1)
        to = this->last_samp;
    if (from < this->first_samp)
        from = this->first_samp;
    if (to > this->last_samp)
        to = this->last_samp;
    if (from > to) {
        mne::Log::warning("No data in this range {} ... {}  =  {:9.3f} ... {:9.3f} secs...", from, to, (static_cast<float>(from)) / this->info.sfreq, (static_cast<float>(to)) / this->info.sfreq);
        return false;
    }
    Eigen::SparseMatrix<double> multSegment;
    return read_raw_segment(data, times, multSegment, from, to, sel, do_debug);
}

//=============================================================================================================

bool Raw::read_raw_segment(MatrixXd& data,
                           MatrixXd& times,
                           Eigen::SparseMatrix<double>& multSegment,
                           std::int32_t from,
                           std::int32_t to,
                           std::span<const int> sel,
                           bool do_debug) const
{
    if (!source) {
        mne::Log::warning("No data source to read from");
        return false;
    }
    return source->read_segment(*this, data, times, multSegment, from, to, sel, do_debug);
}

//=============================================================================================================

bool Raw::read_raw_segment_times(MatrixXd& data,
                                 MatrixXd& times,
                                 double from,
                                 double to,
                                 std::span<const int> sel) const
{
    // A time computed from a sample number and the sampling rate, a float, misses the sample by a few thousandths
    constexpr double rounding = 1e-2; // samples
    const auto sample = [this](double time, auto round_outwards) {
        const double exact = time * static_cast<double>(this->info.sfreq);
        const double nearest = std::round(exact);
        return std::abs(exact - nearest) < rounding ? nearest : round_outwards(exact);
    };
    const double first = std::max(sample(from, [](double s) { return std::floor(s); }), static_cast<double>(this->first_samp));
    const double last = std::min(sample(to, [](double s) { return std::ceil(s); }), static_cast<double>(this->last_samp));
    if (!(first <= last)) { // also when a time is not a number
        mne::Log::warning("No data between {} s and {} s; the recording goes from {:.3f} s to {:.3f} s", from, to, static_cast<double>(this->first_samp) / this->info.sfreq, static_cast<double>(this->last_samp) / this->info.sfreq);
        return false;
    }
    return this->read_raw_segment(data, times, static_cast<std::int32_t>(first), static_cast<std::int32_t>(last), sel);
}

//=============================================================================================================

int Raw::activate_projections()
{
    if (info.projs.empty()) {
        return 0;
    }
    for (Projection& projection : info.projs) {
        projection.active = true;
    }
    return info.make_projector(proj);
}

//=============================================================================================================

mne::Expected<void> Raw::apply_gradient_compensation(int grade)
{
    const int current = info.get_current_comp();
    if (current == grade) {
        return {};
    }
    if (!info.make_compensator(current, grade, comp)) {
        return mne::fail(mne::ErrorCode::Format, "cannot compensate from grade {} to grade {}", current, grade);
    }
    info.set_current_comp(grade);
    return {};
}

//=============================================================================================================
