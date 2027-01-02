//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     events.cpp
 * @author   Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     July 2012
 * @brief    Implementation of @ref Events: the stim-channel event-detection path and the event list operations.
 *
 * Detection follows @c mne.find_events; selection, merging, counting and
 * concatenation follow @c mne.pick_events, @c mne.merge_events,
 * @c mne.count_events and @c mne.concatenate_events.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "events.h"

#include "average_description.h"
#include "channel_name.h"
#include "constants.h"
#include "raw.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <memory>
#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <cstdint>
#include <array>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

using mne::ErrorCode;
using mne::Expected;
using mne::fail;

//=============================================================================================================
// DEFINE STATIC METHODS
//=============================================================================================================

namespace
{

/** One event: sample, value before, value after. */
using Row = std::array<int, 3>;

std::vector<Row> rows_of(MatrixView<const int> events)
{
    std::vector<Row> rows(events.extent(0));
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = {events[i, 0], events[i, 1], events[i, 2]};
    }
    return rows;
}

Matrix<int> table_of(const std::vector<Row>& rows)
{
    Matrix<int> events(rows.size(), 3);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (std::size_t column = 0; column < 3; ++column) {
            events[i, column] = rows[i][column];
        }
    }
    return events;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Expected<Events> Events::find_events(const Raw& raw, std::string_view stim_channel, unsigned int mask, bool leading_edge)
{
    const auto length = static_cast<std::int64_t>(raw.last_samp) - raw.first_samp + 1;
    return find_events_in(raw, stim_channel, 0, static_cast<std::size_t>(std::max<std::int64_t>(length, 0)), mask, leading_edge);
}

//=============================================================================================================

Expected<Events> Events::find_events_in(const Raw& raw, std::string_view stim_channel, std::size_t start, std::size_t count, unsigned int mask, bool leading_edge)
{
    const int index = channel_index(raw.info.ch_names, stim_channel);
    if (index < 0) {
        return fail(ErrorCode::NotFound, "no stimulus channel {}", stim_channel);
    }
    const std::int64_t length = static_cast<std::int64_t>(raw.last_samp) - raw.first_samp + 1;
    if (length <= 0 || !count || start >= static_cast<std::uint64_t>(length) || count > static_cast<std::uint64_t>(length) - start || count > std::numeric_limits<std::size_t>::max() - start) {
        return fail(ErrorCode::InvalidArgument, "Choose a nonempty trigger interval inside the recording.");
    }

    // One sample of look-behind distinguishes a step at the left edge from
    // a held trigger. At the recording start there is no previous value.
    std::size_t offset = start > 0 ? start - 1 : start;
    const auto stop = start + count;
    constexpr std::size_t block = 4096;
    std::vector<double> data(std::min(stop - offset, block));
    std::vector<Row> rows;
    int previous = 0;
    while (offset < stop) {
        const auto size = std::min(stop - offset, block);
        MatrixView<double> samples(data.data(), 1, size);
        if (auto read = raw.read_samples(samples, offset, std::array{index}); !read) {
            return fail(ErrorCode::Io, "cannot read stimulus channel {} at offset {}: {}", stim_channel, offset, read.error().what());
        }
        for (std::size_t i = 0; i < size; ++i) {
            const auto sample = static_cast<std::int64_t>(raw.first_samp) + static_cast<std::int64_t>(offset + i);
            const double value = samples[0, i];
            if (!std::isfinite(value) || value != std::trunc(value) || value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
                return fail(ErrorCode::Format, "Channel {} at sample {} must contain a finite 32-bit integer trigger code.", stim_channel, sample);
            }
            const int current = static_cast<int>(static_cast<unsigned int>(static_cast<int>(value)) & mask);
            if (offset + i >= start && offset + i > 0 && current != previous && (!leading_edge || (previous == 0 && current != 0))) {
                rows.push_back({static_cast<int>(sample), previous, current});
            }
            previous = current;
        }
        offset += size;
    }
    return Events(table_of(rows));
}

//=============================================================================================================

Expected<int> Events::stimulus_channel(const Raw& raw, std::string_view name, bool allow_sti_label)
{
    const auto& names = raw.info.ch_names;
    const int index = channel_index(names, name);
    if (index < 0 || static_cast<std::size_t>(index) >= raw.info.chs.size()) {
        return fail(ErrorCode::NotFound, "No stimulus channel named '{}'. Check the channel names.", name);
    }
    const auto& channel = raw.info.chs[static_cast<std::size_t>(index)];
    const bool exact = channel.ch_name == name;
    if (std::ranges::count_if(names, [&](const auto& candidate) { return exact ? candidate == name : same_channel(candidate, name); }) != 1) {
        return fail(ErrorCode::InvalidArgument, "Ambiguous stimulus channel '{}'. Use a unique channel name.", name);
    }
    // EDF and BDF infer channel types. Without an explicit selection MNE-Python
    // recognizes Status and Trigger, but classifies a label such as STI 014 as EEG.
    const std::string_view label = channel.ch_name;
    const bool named = allow_sti_label && label.size() >= 6 && same_channel(label.substr(0, label.size() - 3), "STI") && label.substr(label.size() - 3).find_first_not_of("0123456789") == std::string_view::npos;
    if (channel.kind != FIFFV_STIM_CH && !(named && channel.kind == FIFFV_EEG_CH)) {
        return fail(ErrorCode::InvalidArgument, "Channel '{}' is not a stimulus channel. Select a channel carrying digital codes.", label);
    }
    if ((channel.unit != FIFF_UNIT_NONE && channel.unit != FIFF_UNIT_V) || channel.unit_mul != FIFF_UNITM_NONE) {
        return fail(ErrorCode::Format, "Channel '{}' must contain unscaled digital codes. Check the recording units and multiplier.", label);
    }
    return index;
}

//=============================================================================================================

bool Events::match_event(const AverageCategory& cat, MatrixView<const int> events, int event_idx)
{
    if (event_idx < 0 || event_idx >= static_cast<int>(events.extent(0)))
        return false;

    int evFrom = events[event_idx, 1];
    int evTo = events[event_idx, 2];

    // Check if any of the category's event codes match
    bool match = false;
    for (const auto event : cat.events) {
        if ((evFrom & ~cat.ignore) == 0 &&
            (evTo & ~cat.ignore) == event) {
            match = true;
            break;
        }
    }
    if (!match)
        return false;

    // Check previous event constraint
    if (cat.prevEvent != 0) {
        bool found = false;
        for (int j = event_idx - 1; j >= 0; --j) {
            if ((events[j, 1] & ~cat.prevIgnore) == 0) {
                found = true;
                match = match && ((events[j, 2] & ~cat.prevIgnore) == cat.prevEvent);
                break;
            }
        }
        if (!found)
            match = false;
    }

    // Check next event constraint
    if (cat.nextEvent != 0) {
        bool found = false;
        for (int j = event_idx + 1; j < static_cast<int>(events.extent(0)); ++j) {
            if ((events[j, 1] & ~cat.nextIgnore) == 0) {
                found = true;
                match = match && ((events[j, 2] & ~cat.nextIgnore) == cat.nextEvent);
                break;
            }
        }
        if (!found)
            match = false;
    }

    return match;
}

//=============================================================================================================

Events Events::pick(const std::vector<int>& include, const std::vector<int>& exclude, bool step) const
{
    std::vector<Row> rows = rows_of(events);
    std::erase_if(rows, [&](const Row& row) {
        const auto listed = [&](const std::vector<int>& codes) {
            return std::ranges::contains(codes, row[2]) || (step && std::ranges::contains(codes, row[1]));
        };
        return include.empty() ? listed(exclude) : !listed(include);
    });
    return Events(table_of(rows));
}

//=============================================================================================================

Events Events::merge(const std::vector<int>& ids, int new_id, bool replace_events) const
{
    std::vector<Row> rows = rows_of(events);
    std::vector<Row> originals;
    for (Row& row : rows) {
        const Row original = row;
        for (const std::size_t column : {1U, 2U}) {
            if (std::ranges::contains(ids, row[column])) {
                row[column] = new_id;
            }
        }
        if (row != original) {
            originals.push_back(original);
        }
    }
    if (!replace_events) {
        rows.insert(rows.end(), originals.begin(), originals.end());
        std::ranges::stable_sort(rows);
    }
    return Events(table_of(rows));
}

//=============================================================================================================

std::map<int, int> Events::count(const std::vector<int>& ids) const
{
    std::map<int, int> counts;
    for (const int id : ids) {
        counts.emplace(id, 0);
    }
    for (const Row& row : rows_of(events)) {
        if (ids.empty() || counts.contains(row[2])) {
            ++counts[row[2]];
        }
    }
    return counts;
}

//=============================================================================================================

Events Events::concatenate(const std::vector<Events>& events, const std::vector<int>& first_samps, const std::vector<int>& last_samps)
{
    if (events.empty() || events.size() != first_samps.size() || events.size() != last_samps.size()) {
        return {};
    }
    std::vector<Row> all;
    int offset = 0;
    for (std::size_t k = 0; k < events.size(); ++k) {
        for (Row row : rows_of(events[k].events)) {
            if (k > 0) {
                row[0] += offset + first_samps[0] - first_samps[k];
            }
            all.push_back(row);
        }
        offset += last_samps[k] - first_samps[k] + 1;
    }
    return Events(table_of(all));
}

//=============================================================================================================

Events Events::find_stim_steps(MatrixView<const int> stim_data, int first_samp, std::optional<int> pad_start, std::optional<int> pad_stop, int merge)
{
    std::vector<Row> steps;
    for (std::size_t t = 0; t + 1 < stim_data.extent(1); ++t) {
        bool all = true;
        for (std::size_t channel = 0; channel < stim_data.extent(0); ++channel) {
            all = all && stim_data[channel, t + 1] != stim_data[channel, t];
        }
        if (all && stim_data.extent(0) > 0) {
            steps.push_back({static_cast<int>(t + 1) + first_samp, stim_data[0, t], stim_data[0, t + 1]});
        }
    }
    if (steps.empty()) {
        return {};
    }
    if (pad_start && steps.front()[1] != *pad_start) {
        steps.insert(steps.begin(), Row{0, *pad_start, steps.front()[1]});
    }
    if (pad_stop && steps.back()[2] != *pad_stop) {
        steps.push_back({static_cast<int>(stim_data.extent(1)) + first_samp, steps.back()[2], *pad_stop});
    }
    if (merge != 0) {
        const std::size_t n = steps.size();
        std::vector<bool> close(n - 1);
        for (std::size_t i = 0; i + 1 < n; ++i) {
            close[i] = steps[i + 1][0] - steps[i][0] <= std::abs(merge);
        }
        if (std::ranges::contains(close, true)) {
            // Merged steps take the outer values; the step that is merged away is dropped
            std::vector<bool> keep(n, true);
            const std::vector<Row> original = steps;
            for (std::size_t i = 0; i + 1 < n; ++i) {
                if (!close[i]) {
                    continue;
                }
                if (merge > 0) {
                    steps[i + 1][1] = original[i][1];
                    keep[i] = false;
                } else {
                    steps[i][2] = original[i + 1][2];
                    keep[i + 1] = false;
                }
            }
            std::vector<Row> kept;
            for (std::size_t i = 0; i < n; ++i) {
                if (keep[i] && steps[i][1] != steps[i][2]) {
                    kept.push_back(steps[i]);
                }
            }
            steps.swap(kept);
        }
    }
    return Events(table_of(steps));
}

//=============================================================================================================

Events Events::make_fixed_length(const Raw& raw, int id, double start, double stop, double duration, bool first_samp, double overlap)
{
    Events out;
    const double sfreq = raw.info.sfreq;
    if (overlap < 0.0 || overlap >= duration || sfreq <= 0.0)
        return out;
    double first = std::nearbyint(start * sfreq);
    double last = stop >= 0.0 ? std::nearbyint(stop * sfreq) : raw.last_samp + 1.0;
    if (first_samp) {
        first += raw.first_samp;
        last = std::min(last + (stop >= 0.0 ? raw.first_samp : 0), raw.last_samp + 1.0);
    } else {
        last = std::min(last - (stop >= 0.0 ? 0 : raw.first_samp), static_cast<double>(raw.last_samp - raw.first_samp + 1));
    }
    last -= std::nearbyint(sfreq * duration);
    const double stepSamples = sfreq * (duration - overlap);
    const auto count = static_cast<std::size_t>(std::max(0.0, std::ceil((last + 1.0 - first) / stepSamples)));
    out.events = Matrix<int>(count, 3);
    for (std::size_t i = 0; i < count; ++i) {
        out.events[i, 0] = static_cast<int>(first + static_cast<double>(i) * stepSamples);
        out.events[i, 2] = id;
    }
    return out;
}
