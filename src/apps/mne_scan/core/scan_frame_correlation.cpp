//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_frame_correlation.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Join headless frame evidence by Scan event sequence, without inferring observations.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_frame_correlation.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <charconv>
#include <cmath>
#include <system_error>
#include <limits>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{
bool valid_uncertainty(std::optional<double> ns)
{
    return !ns || (std::isfinite(*ns) && *ns >= 0);
}

// Check the signed intermediate operations of tickOf() and map_range_exact() before touching them.
bool representable_tick(const StreamTimebase& from, const StreamTimebase& to, std::uint64_t sample) noexcept
{
    constexpr auto high = std::numeric_limits<std::int64_t>::max();
    constexpr auto low = std::numeric_limits<std::int64_t>::min();
    const auto room = from.originTick > 0 ? high - from.originTick : high;
    if (!from.ticksPerSample || sample > static_cast<std::uint64_t>(room) / from.ticksPerSample) {
        return false;
    }
    const auto tick = from.tickOf(sample);
    return !(to.originTick < 0 && tick > high + to.originTick) && !(to.originTick > 0 && tick < low + to.originTick);
}

bool anchored(const ClockModel& clock) noexcept
{
    const double rate = clock.sfreq * clock.rateCorrection;
    // A nominal clock can be an accelerated replay. Its start time supplies no
    // synchronization evidence for a second, independently running stream.
    return clock.source != ClockSource::Nominal && clock.source <= ClockSource::External &&
        !clock.output && clock.sfreq > 0 && rate > 0 && std::isfinite(rate) && clock.pipelineDelayNs >= 0 &&
        clock.anchorHostNs > 0 && clock.uncertaintyNs >= 0;
}
} // namespace

ScanTriggerTiming mne::scan_trigger_timing(const StreamEvent& event, bool same_stream,
                                           const StreamTimebase& from, const StreamTimebase& to,
                                           const ClockModel& source, const ClockModel& reference) noexcept
{
    constexpr auto high = std::numeric_limits<std::int64_t>::max();
    if (event.sample > static_cast<std::uint64_t>(high)) {
        return {};
    }
    if (same_stream) {
        return {static_cast<std::int64_t>(event.sample), event.duration, "reference"};
    }
    const auto end = event.sample + event.duration;
    if (from.domain && from.domain == to.domain && from.lock == ClockLockState::PhaseLocked && to.lock == ClockLockState::PhaseLocked) {
        if (from.ticksPerSecond != to.ticksPerSecond || !representable_tick(from, to, event.sample) || !representable_tick(from, to, end) ||
            (from.tickOf(event.sample) < to.originTick && from.tickOf(end) <= to.originTick)) {
            return {};
        }
        // Every input sample counts, irrespective of the device's output scheduling alignment.
        const auto range = map_range_exact(from, to, event.sample, end);
        if (!range) {
            return {};
        }
        return {static_cast<std::int64_t>(range->first), static_cast<std::int64_t>(range->end - range->first), "phase_locked"};
    }
    if (!anchored(source) || !anchored(reference)) {
        return {};
    }
    const auto firstNs = source.physicalNs(event.sample);
    const auto endNs = source.physicalNs(end);
    if (firstNs < 0 || firstNs < reference.physicalNs(0) || endNs >= high || endNs < firstNs) {
        return {};
    }
    const auto first = reference.sampleAt(firstNs);
    const auto last = reference.sampleAt(endNs);
    if (last < first || last > static_cast<std::uint64_t>(high)) {
        return {};
    }
    return {static_cast<std::int64_t>(first), static_cast<std::int64_t>(last - first), "clock_estimate"};
}

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

ScanTriggerTiming ScanTriggerStats::receive(ScanTriggerTiming timing) noexcept
{
    ++received;
    // The stream delivers events in onset order. Clock changes may make a
    // later event appear earlier. Never clamp it to a plausible-looking time.
    // Equal samples are valid for simultaneous codes and slower references.
    if (timing.sample >= 0 && timing.sample < m_lastMappedSample) {
        timing = ScanTriggerTiming{.discontinuity = true};
    }
    if (timing.sample < 0) {
        ++unmapped;
    } else {
        m_lastMappedSample = timing.sample;
    }
    return timing;
}

//=============================================================================================================

bool ScanTriggerStats::update(const StreamReaderStats& current) noexcept
{
    const bool lost = current.eventsLost > reader.eventsLost || current.lost > reader.lost || current.overruns > reader.overruns;
    reader = current;
    return lost;
}

//=============================================================================================================

JSONObject ScanTriggerStats::report(const std::string& source, const std::string& stream) const
{
    return JSONObject{{"source", source}, {"stream", stream}, {"reader", "trigger"}, {"next_sample", reader.position}, {"events_received", received}, {"events_unmapped", unmapped}, {"events_lost", reader.eventsLost}, {"samples_lost", reader.lost}, {"overruns", reader.overruns}};
}

//=============================================================================================================

std::optional<ScanFrameSchedule::Time> ScanFrameCorrelation::Record::estimatedSampleTime() const noexcept
{
    using Status = ScanFrameSchedule::Status;
    if (!timing.sampleClock || frame.sample < 0 || frame.status == Status::Gap || frame.status == Status::Lost || frame.status == Status::Invalid) {
        return std::nullopt;
    }
    const auto& clock = *timing.sampleClock;
    const double rate = clock.sfreq * clock.rateCorrection;
    if (clock.output || !(clock.sfreq > 0) || !(rate > 0) || !std::isfinite(rate) || !(clock.uncertaintyNs >= 0) || clock.anchorHostNs < 0 || clock.pipelineDelayNs < 0) {
        return std::nullopt;
    }

    // Only the distance from the local anchor is converted to double.
    const auto sample = static_cast<std::uint64_t>(frame.sample);
    const auto distance = sample >= clock.anchorSample ? sample - clock.anchorSample : clock.anchorSample - sample;
    if (distance > (1ULL << 53)) {
        return std::nullopt;
    }
    const double offset = static_cast<double>(distance) * 1e9 / rate * (sample < clock.anchorSample ? -1 : 1);
    if (std::abs(offset) >= 0x1p63) {
        return std::nullopt;
    }
    const auto delta = std::llround(offset);
    const auto anchor = clock.anchorHostNs - clock.pipelineDelayNs;
    if ((anchor > 0 && delta > std::numeric_limits<std::int64_t>::max() - anchor) || delta < -anchor) {
        return std::nullopt;
    }
    return ScanFrameSchedule::Time{std::chrono::nanoseconds{clock.physicalNs(sample)}};
}

//=============================================================================================================

ScanFrameCorrelation::ScanFrameCorrelation(std::size_t capacity)
: m_capacity(capacity)
{
}

//=============================================================================================================

bool ScanFrameCorrelation::add(const ScanEvent& event, const ScanFrameSchedule::Frame& frame, Timing timing)
{
    if (m_pending.size() >= m_capacity || event.sequence <= m_lastEvent || event.sequence != frame.event || !frame.requested ||
        (event.sample != -1 && event.sample != frame.sample) || timing.referenceDomain.empty() || !valid_uncertainty(timing.requestedUncertaintyNs) ||
        !valid_uncertainty(timing.submittedUncertaintyNs) || !valid_uncertainty(timing.decidedUncertaintyNs)) {
        return false;
    }
    m_pending.emplace(frame.event, Record{frame, std::move(timing)});
    m_lastEvent = frame.event;
    return true;
}

//=============================================================================================================

bool ScanFrameCorrelation::respond(const ScanFrameSchedule::Response& response, std::optional<double> uncertaintyNs)
{
    const auto it = m_pending.find(response.event);
    if (it == m_pending.end() || it->second.response || !valid_uncertainty(uncertaintyNs)) {
        return false;
    }
    Record& record = it->second;
    const auto& frame = record.frame;
    if ((frame.status != ScanFrameSchedule::Status::OnTime && frame.status != ScanFrameSchedule::Status::Late) ||
        !frame.responseEnd || response.captured >= *frame.responseEnd || response.frame != frame.index || response.frame_sample != frame.sample || response.sample < frame.sample || response.code == 0 || response.captured < frame.submitted) {
        return false;
    }
    record.response = response;
    record.responseUncertaintyNs = uncertaintyNs;
    return true;
}

//=============================================================================================================

bool ScanFrameCorrelation::observe(std::uint64_t event, Kind kind, Observation observation)
{
    const auto it = m_pending.find(event);
    if (it == m_pending.end() || observation.domain.empty() || (!observation.time && (!observation.streamEvent || observation.uncertaintyNs)) ||
        !valid_uncertainty(observation.uncertaintyNs)) {
        return false;
    }
    if (const auto& pulse = observation.streamEvent; pulse && pulse->duration > std::numeric_limits<std::uint64_t>::max() - pulse->sample) {
        return false;
    }
    Record& record = it->second;
    // Delivery order can differ from physical order. Compare timestamps directly
    // to avoid overflowing a signed duration, and never compare independent clocks.
    const auto precedes = [](const Observation& a, const Observation& b) {
        return a.time && b.time && a.domain == b.domain && *a.time < *b.time;
    };
    if ((kind == Kind::Presented && record.measured && precedes(*record.measured, observation)) ||
        (kind == Kind::Measured && record.presented && precedes(observation, *record.presented))) {
        return false;
    }
    const auto attach = [&](std::optional<Observation>& slot) {
        if (slot) {
            return false;
        }
        slot = std::move(observation);
        return true;
    };
    switch (kind) {
        case Kind::Trigger:
            return attach(record.trigger);
        case Kind::Marker:
            return attach(record.marker);
        case Kind::Presented:
            return attach(record.presented);
        case Kind::Measured:
            return attach(record.measured);
    }
    return false;
}

//=============================================================================================================

std::optional<ScanFrameCorrelation::LslMarker> ScanFrameCorrelation::parseLslMarker(std::span<const std::string> fields, double seconds, std::string domain,
                                                                                    std::optional<double> uncertaintyNs)
{
    if (domain.empty() || !valid_uncertainty(uncertaintyNs) || fields.size() != 2 || fields[0].empty() || fields[1].empty() || !std::isfinite(seconds) || seconds < 0) {
        return std::nullopt;
    }
    const auto* begin = fields[0].data();
    const auto* end = begin + fields[0].size();
    std::uint64_t id = 0;
    const auto parsed = std::from_chars(begin, end, id);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !id) {
        return std::nullopt;
    }
    // Preserve fractional seconds when the absolute timestamp in ns
    // exceeds double's exact integer range. Keep the original clock.
    constexpr std::int64_t unit = 1'000'000'000;
    constexpr auto high = std::numeric_limits<std::int64_t>::max();
    double whole = 0;
    const auto fraction = std::llround(std::modf(seconds, &whole) * unit);
    if (whole > static_cast<double>((high - fraction) / unit)) {
        return std::nullopt;
    }
    const auto ns = std::chrono::nanoseconds{static_cast<std::int64_t>(whole) * unit + fraction};
    return LslMarker{id, {std::move(domain), ns, uncertaintyNs, {}, fields[1]}};
}

//=============================================================================================================

bool ScanFrameCorrelation::observeLslMarker(std::span<const std::string> fields, double seconds, std::string domain,
                                            std::optional<double> uncertaintyNs)
{
    auto marker = parseLslMarker(fields, seconds, std::move(domain), uncertaintyNs);
    return marker && observe(marker->event, Kind::Marker, std::move(marker->observation));
}

//=============================================================================================================

std::optional<ScanFrameCorrelation::Record> ScanFrameCorrelation::takeNext()
{
    if (m_pending.empty()) {
        return std::nullopt;
    }
    auto first = m_pending.extract(m_pending.begin());
    return std::move(first.mapped());
}
