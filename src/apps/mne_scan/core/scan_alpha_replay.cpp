//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_alpha_replay.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Join logged Scan alpha decisions and operator responses on a recorded frame grid.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_alpha_replay.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <expected>
#include <format>
#include <limits>
#include <map>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

using namespace mne;

//=============================================================================================================

namespace
{
// Keep the spellings used for clock_source in StreamRecorder's FIFF provenance.
constexpr std::array<std::string_view, 5> sources{"Nominal", "Host", "Device", "Lsl", "External"};

bool valid_alpha_grid(const JSONObject& summary, double previous)
{
    const double rate = summary["sfreq"].to_double();
    if (!(rate > 26 && rate <= 100000) || (previous > 0 && previous != rate)) {
        return false;
    }
    const auto window = std::llround(rate);
    return summary["window"].is_integer() && summary["window"].to_integer() == window &&
        summary["hop"].is_integer() && summary["hop"].to_integer() == window / 4;
}

bool calibrated(const JSONObject& summary)
{
    // At best the first four windows are clean. The current window must
    // start strictly after the last sample of the fourth one. A hop
    // truncated to whole samples may require a fifth step to clear it.
    const auto window = summary["window"].to_integer();
    const auto hop = summary["hop"].to_integer();
    const auto steps = 3 + (window + hop - 1) / hop;
    return summary["sample"].to_integer() >= window - 1 + steps * hop &&
        summary["version"].to_integer() >= steps + 1;
}

// Called only for consecutive feedback on an already validated sample grid.
// An older log can omit the model throughout. Never silently drop it mid-run.
bool valid_alpha_model(const JSONObject& summary, const JSONObject& previous, bool first, bool sliding)
{
    if (!summary.contains("baseline_model")) {
        return previous.empty();
    }
    const auto& model = summary["baseline_model"].to_object();
    const auto revision = model["version"].to_integer();
    const auto applied = model["sample"].to_integer();
    const auto& ends = model["window_ends"].to_array();
    const auto sample = summary["sample"].to_integer();
    const auto window = summary["window"].to_integer();
    const auto hop = summary["hop"].to_integer();
    const auto firstUse = 3 + (window + hop - 1) / hop;
    if (!model["version"].is_integer() || revision < 1 || revision > summary["version"].to_integer() - firstUse ||
        !model["sample"].is_integer() || applied < 0 || applied > sample || (sample - applied) % hop ||
        model["reason"].to_string() != (revision == 1 ? "calibration" : "sliding") || (!sliding && revision != 1) || ends.size() != 4) {
        return false;
    }
    auto last = -1LL;
    for (const auto& end : ends) {
        const auto value = end.to_integer();
        if (!end.is_integer() || value < window - 1 || value <= last || value > applied - window || (applied - value) % hop) {
            return false;
        }
        last = value;
    }
    const auto mean = model["mean_v2"].to_double(-1);
    const auto sd = model["sd_v2"].to_double(-1);
    // The log carries round-trip doubles. Repeat the kernel's population
    // normalization and variance floor before showing any reported level.
    if (!(mean >= 0) || !std::isfinite(mean) || !std::isfinite(sd) || !(sd > 1e-12 * mean) ||
        (summary["power_v2"].to_double() - mean) / sd != summary["z_score"].to_double()) {
        return false;
    }
    if (first || model == previous) {
        return true;
    }
    if (previous.empty() || !sliding || revision - previous["version"].to_integer() != 1 || applied != sample) {
        return false;
    }
    // A single hop makes at most one new window eligible.
    const auto& prior = previous["window_ends"].to_array();
    return ends[0] == prior[1] && ends[1] == prior[2] && ends[2] == prior[3] && sample - last - window < hop;
}

bool valid_input_clock(const ClockModel& clock)
{
    const double effective = clock.sfreq * clock.rateCorrection;
    return !clock.output && clock.sfreq > 0 && effective > 0 && std::isfinite(effective) && clock.uncertaintyNs >= 0 &&
        clock.anchorHostNs >= 0 && clock.pipelineDelayNs >= 0 && static_cast<std::size_t>(clock.source) < sources.size();
}

JSONObject clock_fields(const ClockModel& clock)
{
    return JSONObject{{"sfreq", clock.sfreq}, {"anchor_sample", clock.anchorSample}, {"anchor_host_ns", clock.anchorHostNs}, {"pipeline_delay_ns", clock.pipelineDelayNs}, {"rate_correction", clock.rateCorrection}, {"clock_source", std::string(sources[static_cast<std::size_t>(clock.source)])}, {"uncertainty_ns", std::isfinite(clock.uncertaintyNs) ? JSONValue(clock.uncertaintyNs) : JSONValue(nullptr)}};
}

std::optional<ClockModel> parse_clock(const JSONValue& input)
{
    const auto source = std::ranges::find(sources, input["clock_source"].to_string());
    if (source == sources.end() || input["device"].to_string().empty() || input["stream"].to_string().empty() ||
        !input["anchor_sample"].is_integer() || !input["committed"].is_integer() ||
        !input["anchor_host_ns"].is_integer() || !input["pipeline_delay_ns"].is_integer()) {
        return {};
    }
    ClockModel clock;
    clock.sfreq = input["sfreq"].to_double();
    clock.rateCorrection = input["rate_correction"].to_double();
    clock.anchorSample = static_cast<std::uint64_t>(input["anchor_sample"].to_integer());
    clock.anchorHostNs = input["anchor_host_ns"].to_integer();
    clock.pipelineDelayNs = input["pipeline_delay_ns"].to_integer();
    clock.source = static_cast<ClockSource>(source - sources.begin());
    if (!input["uncertainty_ns"].is_null()) {
        clock.uncertaintyNs = input["uncertainty_ns"].to_double(-1);
        if (!std::isfinite(clock.uncertaintyNs)) {
            return {};
        }
    }
    return valid_input_clock(clock) ? std::optional(clock) : std::nullopt;
}
} // namespace

std::optional<JSONObject> mne::scan_input_clock(const SampleStream& stream, const std::string& host_domain, const std::string& device)
{
    const auto info = stream.info();
    if (!info || info->direction != StreamDirection::Input || info->name.empty() || host_domain.empty() || device.empty()) {
        return {};
    }
    const auto committed = stream.stats().committed;
    const auto clock = stream.clock();
    constexpr auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (!committed || committed > limit || clock.anchorSample > limit || clock.sfreq != info->sfreq || !valid_input_clock(clock)) {
        return {};
    }
    auto snapshot = clock_fields(clock);
    snapshot.insert("host_domain", host_domain);
    snapshot.insert("device", device);
    snapshot.insert("stream", info->name);
    snapshot.insert("committed", committed);
    return snapshot;
}

//=============================================================================================================

JSONObject mne::scan_trigger_data(const StreamEvent& event, const ScanTriggerTiming& timing,
                                  const std::string& host_domain, const std::string& source,
                                  const ClockModel& input, const ClockModel& reference)
{
    constexpr auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    const auto code = static_cast<std::int64_t>(event.code);
    JSONObject data{{"source", source}, {"host_domain", host_domain}, {"code", code}, {"stream_sample", event.sample <= limit ? JSONValue(event.sample) : JSONValue(nullptr)}, {"stream_duration_samples", event.duration}, {"sample_mapping", timing.mapping}, {"duration_samples", timing.sample >= 0 ? JSONValue(timing.duration) : JSONValue(nullptr)}};
    // The trigger log sequence is not a frame ID. Association requires an independent
    // event match, never a guess from arrival order, sample, label or code.
    if (event.sample <= limit && !host_domain.empty() && !source.empty()) {
        data.insert("trigger", JSONObject{{"domain", host_domain + "/samples/" + source}, {"code", code}, {"stream_sample", event.sample}, {"stream_duration_samples", event.duration}});
    }
    if (timing.sample < 0) {
        data.insert("mapping_error", timing.discontinuity ? "clock_discontinuity" : "no_reference_sample");
        data.insert("recovery", timing.discontinuity ? "The reference sample moved backwards. Check clock synchronization before correlating this event." : "Check the clock anchors and that the event falls within the reference stream.");
    }
    if (std::string_view(timing.mapping) == "clock_estimate") {
        if (input.anchorSample <= limit && valid_input_clock(input)) {
            data.insert("source_clock", clock_fields(input));
        }
        if (reference.anchorSample <= limit && valid_input_clock(reference)) {
            data.insert("reference_clock", clock_fields(reference));
        }
    }
    return data;
}

//=============================================================================================================

double mne::scan_alpha_level(double score) noexcept
{
    return std::clamp(0.5 + 0.25 * score, 0.0, 1.0);
}

//=============================================================================================================

ScanAlphaReplay::ScanAlphaReplay(std::string referenceDomain, std::string channel)
: m_referenceDomain(std::move(referenceDomain))
, m_channel(std::move(channel))
{
}

//=============================================================================================================

bool ScanAlphaReplay::armByOperator(Time first, std::chrono::nanoseconds period, std::chrono::nanoseconds maxAge)
{
    // The meter expires at one second, including when a caller asks for a longer slot.
    m_maxAge = std::min(maxAge, std::chrono::nanoseconds{999'999'999});
    m_lastValidPaint = Time::max();
    m_sliding.reset();
    m_lastModel = {};
    m_rate = 0;
    m_lastSample = -1;
    return !m_referenceDomain.empty() && !m_channel.empty() && m_schedule.armByOperator(first, period, m_maxAge);
}

//=============================================================================================================

std::optional<ScanFrameCorrelation::Record> ScanAlphaReplay::submit(const ScanEvent& event, Time decided, Time submitted, std::optional<Capture> response, ScanFrameCorrelation::Timing timing)
{
    using Source = ScanFrameSchedule::Source;
    if (!m_schedule.nextRequest()) {
        return std::nullopt;
    }
    const auto& result = event.data;
    const auto status = result["status"].to_string();
    const auto& score = result["z_score"];
    const auto& power = result["power_v2"];
    const auto version = result["version"].to_integer();
    // Summaries predating the sliding mode always used a frozen baseline.
    const std::string_view baseline = result.contains("baseline") ? result["baseline"].to_string() : "frozen";
    const auto hop = result["hop"].to_integer();
    ScanFrameSchedule::Request request{event.sequence, event.sample, {}};
    Source source = Source::Invalid;
    if (result.empty()) {
        source = Source::Lost;
    } else if (status == "stopped") {
        source = Source::Stopped;
    } else if (status == "stale") {
        source = Source::Stale;
    } else if (status == "gap") {
        source = Source::Gap;
    } else if (status == "feedback" && result["name"].to_string() == "alpha" && result["channel"].to_string() == m_channel &&
               result["sample"].is_integer() && event.sample >= 0 && result["sample"].to_integer() == event.sample &&
               result["version"].is_integer() && version > 0 && result["hop"].is_integer() && hop > 0 &&
               valid_alpha_grid(result, m_rate) && calibrated(result) &&
               power.is_number() && std::isfinite(power.to_double()) && power.to_double() >= 0 && score.is_number() && std::isfinite(score.to_double())) {
        // A repeated latest value is not a new decision. A skipped publication could have been a blank.
        // Age at the service query is already a lower bound on age at submission.
        // Query age and the host decision-to-submission interval may overlap.
        const auto& age = result["age_ns"];
        if ((baseline != "frozen" && baseline != "sliding") || (m_sliding && *m_sliding != (baseline == "sliding")) ||
            (result.contains("age_ns") && (!age.is_integer() || age.to_integer() < 0))) {
            source = Source::Invalid;
        } else if (version <= m_lastVersion || (age.is_integer() && age.to_integer() > m_maxAge.count())) {
            source = Source::Stale;
        } else if (m_lastSample >= 0 && (version - m_lastVersion != 1 || event.sample - m_lastSample != hop)) {
            source = Source::Gap;
        } else if (!valid_alpha_model(result, m_lastModel, m_lastSample < 0, baseline == "sliding")) {
            source = Source::Invalid;
        } else {
            source = Source::Ready;
            request.visual = ScanFrameSchedule::Gauge{scan_alpha_level(score.to_double()), decided};
            // At submission the publication is at least as old as it was at query.
            // At every later paint that lower bound has advanced by the elapsed host time.
            const auto remaining = m_maxAge - std::chrono::nanoseconds{age.to_integer()};
            m_lastValidPaint = submitted > Time::max() - remaining ? Time::max() : submitted + remaining;
        }
    }
    const auto frame = m_schedule.submit(submitted, source, request);
    if (timing.referenceDomain.empty()) {
        timing.referenceDomain = m_referenceDomain;
    }
    if (timing.referenceDomain != m_referenceDomain || !m_correlation.add(event, frame, std::move(timing))) {
        static_cast<void>(m_schedule.stop(submitted));
        return std::nullopt;
    }
    if (m_schedule.nextRequest()) {
        m_sliding = baseline == "sliding";
        m_rate = result["sfreq"].to_double();
        m_lastModel = result["baseline_model"].to_object();
        m_lastSample = event.sample;
        m_lastVersion = version;
        if (response && response->event == event.sequence) {
            if (const auto captured = m_schedule.captureResponse(response->captured, response->code, response->sample)) {
                static_cast<void>(m_correlation.respond(*captured, response->uncertaintyNs));
            }
        }
    }
    return m_correlation.takeNext();
}

//=============================================================================================================

ScanFrameSchedule::Visual ScanAlphaReplay::refresh(Time now, ScanFrameSchedule::Source source) noexcept
{
    return m_schedule.refresh(now, now > m_lastValidPaint ? ScanFrameSchedule::Source::Stale : source);
}

//=============================================================================================================

namespace
{
using Time = ScanFrameSchedule::Time;
using Ns = std::chrono::nanoseconds;
using Status = ScanFrameSchedule::Status;

const char* frame_status(Status status)
{
    switch (status) {
        case Status::OnTime:
            return "on_time";
        case Status::Late:
            return "late";
        case Status::Missed:
            return "missed";
        case Status::Invalid:
            return "invalid";
        case Status::Stale:
            return "stale";
        case Status::Gap:
            return "gap";
        case Status::Lost:
            return "lost";
        case Status::Stopped:
            return "stopped";
        case Status::Disarmed:
            return "disarmed";
    }
    return "invalid";
}

// Offline nearest ranks include zero durations and retain integer nanoseconds above 2^53.
JSONObject percentiles(std::vector<std::int64_t>& values)
{
    std::ranges::sort(values);
    const auto count = static_cast<std::int64_t>(values.size());
    JSONObject result{{"count", count}};
    if (count != 0) {
        const auto rank = [&](std::size_t perMille) {
            return values[(values.size() * perMille - 1) / 1000];
        };
        result.insert("p50", rank(500));
        result.insert("p99", rank(990));
        result.insert("p999", rank(999));
    }
    return result;
}

CommandOutcome replay_alpha(const JSONObject& params)
{
    const auto invalid = [](std::string message) -> CommandOutcome {
        return std::unexpected(CommandError{"invalid_params", std::move(message), "Replay one contiguous armed interval. Use original alpha summaries and integer nanoseconds."});
    };
    const auto domain = params["host_domain"].to_std_string();
    ScanAlphaReplay replay(domain, params["channel"].to_std_string());
    for (const auto* key : {"first_ns", "period_ns", "max_age_ns", "filter_delay_ns"}) {
        if (params.contains(key) && !params[key].is_integer()) {
            return invalid(std::format("{} must be an integer.", key));
        }
    }
    if (!replay.armByOperator(Time{Ns{params["first_ns"].to_integer()}}, Ns{params["period_ns"].to_integer()}, Ns{params["max_age_ns"].to_integer()})) {
        return invalid("Specify a channel, host clock domain and valid frame grid.");
    }

    // A recorded marker can arrive after a later frame. Index by event ID,
    // then validate each clock's chronology in frame order below.
    std::map<std::uint64_t, JSONValue> lslMarkers;
    for (const auto& raw : params["lsl_markers"].to_array()) {
        std::optional<double> uncertainty;
        if (raw.to_object().contains("uncertainty_ns")) {
            uncertainty = raw["uncertainty_ns"].to_double(-1);
        }
        const auto marker = ScanFrameCorrelation::parseLslMarker(raw["fields"].to_array().to_string_list(), raw["timestamp_s"].to_double(-1), raw["domain"].to_std_string(), uncertainty);
        if (!marker || !std::in_range<std::int64_t>(marker->event)) {
            return invalid(std::format("lsl_markers[{}] needs a clock domain, a valid outlet time in seconds and two strings for the logged event ID and label.", lslMarkers.size()));
        }
        const auto& reading = marker->observation;
        JSONObject stamp{{"event", static_cast<std::int64_t>(marker->event)}, {"label", reading.label}, {"domain", reading.domain}, {"ns", reading.time->count()}};
        if (reading.uncertaintyNs) {
            stamp.insert("uncertainty_ns", *reading.uncertaintyNs);
        }
        if (!lslMarkers.emplace(marker->event, std::move(stamp)).second) {
            return invalid(std::format("Multiple LSL markers for event {}. Supply one marker per frame.", marker->event));
        }
    }

    // A session sequence identifies a logged pulse once. Only the experiment can
    // associate that pulse with a frame, independently of order, code or sample.
    std::map<std::uint64_t, JSONValue> triggerLog;
    std::set<std::int64_t> pulseSequences;
    for (const auto& match : params["trigger_log"].to_array()) {
        const auto& record = match["record"];
        const auto& data = record["data"];
        const auto& pulse = data["trigger"];
        const auto source = data["source"].to_std_string();
        const auto sequence = record["sequence"].to_integer();
        const auto event = match["event"].to_integer();
        if (!match["event"].is_integer() || event < 1 || !record["sequence"].is_integer() || sequence < 1 ||
            record["kind"].to_string() != "trigger" || data["host_domain"].to_string() != domain ||
            source.empty() || pulse["domain"].to_string() != domain + "/samples/" + source) {
            return invalid(std::format("trigger_log[{}] needs a frame event ID and a trigger record from this run and source.", triggerLog.size()));
        }
        for (const auto* key : {"stream_sample", "stream_duration_samples", "code"}) {
            if (!data[key].is_integer() || !pulse[key].is_integer() || data[key].to_integer() != pulse[key].to_integer()) {
                return invalid(std::format("Trigger sequence {} has inconsistent {}. Use the original logged pulse.", sequence, key));
            }
        }
        if (!pulseSequences.insert(sequence).second || !triggerLog.emplace(static_cast<std::uint64_t>(event), record).second) {
            return invalid(std::format("Repeated trigger sequence {} or event {}. Match each trigger and frame at most once.", sequence, event));
        }
    }

    JSONArray frames;
    std::vector<std::int64_t> processing, handoff, presentation, display, loopback, markerOffsets, responses;
    std::vector<std::int64_t> sampleToDecision, sampleToMeasurement, blockSpan, blockToUpdate, arrivalToDecision, queryAge;
    std::vector<std::int64_t> renderQueue, rendering, renderToPresentation;
    int renderMisses = 0;
    // Arrival order is irrelevant here: the input slots are in logged frame order.
    // Keep counters separate even when two kinds use the same clock. A device
    // trigger may correctly be later than the corresponding optical observation.
    struct Position
    {
        std::int64_t ns = -1;
        std::int64_t sample = -1;
    };
    std::map<std::pair<std::string_view, std::string>, Position> observations;
    std::optional<std::int64_t> previousEstimate;
    std::string device, stream;
    std::int64_t committed = 0;
    int late = 0, missed = 0, blanks = 0, losses = 0;
    double rate = 0;
    for (const auto& slot : params["slots"].to_array()) {
        const auto error = [&](const char* message) {
            return invalid(std::format("slots[{}] {}", frames.size(), message));
        };
        if (!slot["event"].is_integer() || !slot["sample"].is_integer() || !slot["decided_ns"].is_integer() || !slot["submitted_ns"].is_integer()) {
            return error("needs integer event, sample and host times.");
        }
        ScanEvent event;
        event.sequence = static_cast<std::uint64_t>(slot["event"].to_integer());
        event.sample = slot["sample"].to_integer();
        event.data = slot["alpha"].to_object();
        const auto decided = slot["decided_ns"].to_integer();
        const auto submitted = slot["submitted_ns"].to_integer();
        std::optional<ScanAlphaReplay::Capture> capture;
        const auto& response = slot["response"];
        if (response.is_object()) {
            if (!response["event"].is_integer() || !response["code"].is_integer() || !response["sample"].is_integer() || !response["captured_ns"].is_integer()) {
                return error("needs an integer event ID, code, sample and host timestamp for the response.");
            }
            capture.emplace(static_cast<std::uint64_t>(response["event"].to_integer()), Time{Ns{response["captured_ns"].to_integer()}},
                            static_cast<std::uint32_t>(response["code"].to_integer()), response["sample"].to_integer());
            if (response.to_object().contains("uncertainty_ns")) {
                capture->uncertaintyNs = response["uncertainty_ns"].to_double();
            }
        }
        const auto& snapshot = slot["sample_clock"];
        std::optional<ClockModel> clock;
        if (snapshot.is_object()) {
            clock = parse_clock(snapshot);
            if (!clock || snapshot["host_domain"].to_string() != domain || snapshot["committed"].to_integer() <= event.sample ||
                snapshot["committed"].to_integer() < committed || (!device.empty() && (snapshot["device"].to_string() != device || snapshot["stream"].to_string() != stream))) {
                return error("needs an input clock from the same run and stream, covering this sample without a counter reset.");
            }
            device = snapshot["device"].to_std_string();
            stream = snapshot["stream"].to_std_string();
            committed = snapshot["committed"].to_integer();
        }
        ScanFrameCorrelation::Timing timing{domain, clock};
        const auto readUncertainty = [&](const char* key, std::optional<double>& value) {
            if (slot.to_object().contains(key)) {
                value = slot[key].to_double(-1);
                return *value >= 0 && std::isfinite(*value);
            }
            return true;
        };
        if (!readUncertainty("requested_uncertainty_ns", timing.requestedUncertaintyNs) ||
            !readUncertainty("decided_uncertainty_ns", timing.decidedUncertaintyNs) ||
            !readUncertainty("submitted_uncertainty_ns", timing.submittedUncertaintyNs)) {
            return error("host clock uncertainties must be finite and nonnegative.");
        }
        if (const auto& summary = event.data; summary["status"].to_string() == "feedback" && !valid_alpha_grid(summary, rate)) {
            return error("needs a consistent alpha sample rate, one-second window and quarter-window hop.");
        }
        const auto record = replay.submit(event, Time{Ns{decided}}, Time{Ns{submitted}}, capture, std::move(timing));
        if (!record) {
            return error("cannot be scheduled after a blank or a repeated or decreasing event ID.");
        }
        const auto& frame = record->frame;
        JSONObject row{{"event", slot["event"]}, {"sample", event.sample}, {"requested_ns", frame.requested->time_since_epoch().count()}, {"submitted_ns", submitted}, {"decided_ns", decided}, {"status", frame_status(frame.status)}, {"level", nullptr}};
        for (const auto* key : {"requested_uncertainty_ns", "decided_uncertainty_ns", "submitted_uncertainty_ns"}) {
            if (slot.to_object().contains(key)) {
                row.insert(key, slot[key]);
            }
        }
        if (clock) {
            row.insert("sample_clock", snapshot);
        }
        if (capture) {
            if (!record->response) {
                return error("response must match the event and reference sample and fall inside its submitted slot before the next deadline.");
            }
            row.insert("response", response);
        }
        late += frame.status == Status::Late;
        missed += frame.status == Status::Missed;
        losses += frame.status == Status::Gap || frame.status == Status::Lost;
        const auto* gauge = std::get_if<ScanFrameSchedule::Gauge>(&frame.visual);
        const auto& alpha = event.data;
        for (const auto* key : {"window_span_ns", "block_tail_samples", "block_to_update_ns", "age_ns"}) {
            if (alpha.contains(key)) {
                if (!alpha[key].is_integer() || alpha[key].to_integer() < 0) {
                    return error("alpha timing needs nonnegative integer durations and sample counts.");
                }
                row.insert(key, alpha[key]);
            }
        }
        if (!gauge) {
            ++blanks;
        } else {
            const double sfreq = alpha["sfreq"].to_double();
            if (clock && clock->sfreq != sfreq) {
                return error("the clock must describe the alpha input at its original sampling rate.");
            }
            if (alpha.contains("window_span_ns") && alpha["window_span_ns"].to_integer() != std::llround((std::lround(sfreq) - 1) * 1e9 / sfreq)) {
                return error("alpha window span must measure from the first to the last sample.");
            }
            if (alpha.contains("block_tail_samples")) {
                const auto tail = alpha["block_tail_samples"].to_integer();
                const auto span = static_cast<double>(tail) * 1e9 / sfreq;
                if (tail > std::numeric_limits<std::int64_t>::max() - event.sample || span >= 0x1p63 ||
                    (clock && event.sample + tail >= committed)) {
                    return error("alpha block tail must fit on the sample grid and within the saved input clock snapshot.");
                }
                const auto ns = static_cast<std::int64_t>(std::llround(span));
                row.insert("block_tail_span_ns", ns);
                blockSpan.push_back(ns);
            }
            if (alpha.contains("block_to_update_ns")) {
                blockToUpdate.push_back(alpha["block_to_update_ns"].to_integer());
            }
            if (alpha.contains("age_ns")) {
                queryAge.push_back(alpha["age_ns"].to_integer());
            }
            rate = sfreq;
            row.insert("level", gauge->level);
            row.insert("baseline", std::string(alpha["baseline"].to_string("frozen")));
            handoff.push_back(submitted - decided);
        }
        if (slot.to_object().contains("processing_start_ns")) {
            const auto& start = slot["processing_start_ns"];
            if (!start.is_integer() || start.to_integer() > decided) {
                return error("processing must start no later than its decision.");
            }
            row.insert("processing_start_ns", start);
            if (gauge) {
                processing.push_back(decided - start.to_integer());
            }
        }
        // Keep external readings in their own clock. Never subtract times across domains.
        const auto lsl = lslMarkers.extract(event.sequence);
        if (lsl && slot.to_object().contains("marker")) {
            return error("has both an inline marker and an LSL marker. Supply just one for this event.");
        }
        const auto& marker = lsl ? lsl.mapped() : slot["marker"];
        const auto logged = triggerLog.extract(event.sequence);
        if (logged && slot.to_object().contains("trigger")) {
            return error("has both an inline trigger and a logged pulse. Supply just one for this event.");
        }
        if (logged) {
            row.insert("trigger_sequence", logged.mapped()["sequence"]);
        }
        const auto& trigger = logged ? logged.mapped()["data"]["trigger"] : slot["trigger"];
        for (const auto* key : {"presented", "measured", "trigger", "marker"}) {
            const auto& stamp = std::string_view(key) == "marker" ? marker : std::string_view(key) == "trigger" ? trigger
                                                                                                                : slot[key];
            if (!stamp.is_undefined()) {
                const auto& fields = stamp.to_object();
                if (fields.contains("event") && (!stamp["event"].is_integer() || stamp["event"] != slot["event"])) {
                    return error("an observation belongs to another event. Match the logged event IDs.");
                }
                if (stamp["domain"].to_string().empty() || (fields.contains("ns") && !stamp["ns"].is_integer()) ||
                    (fields.contains("uncertainty_ns") && !std::isfinite(stamp["uncertainty_ns"].to_double()))) {
                    return error("each observation needs its clock domain and any timestamp in integer ns with finite uncertainty when supplied.");
                }
                if ((fields.contains("stream_sample") && !stamp["stream_sample"].is_integer()) ||
                    (fields.contains("stream_duration_samples") && (!stamp["stream_duration_samples"].is_integer() || !fields.contains("stream_sample")))) {
                    return error("a stream event needs an integer sample and any duration in whole samples.");
                }
                if (stamp.to_object().contains("code") && !stamp["code"].is_integer()) {
                    return error("the trigger code must be an integer.");
                }
                if (stamp.to_object().contains("label") && stamp["label"].to_string().empty()) {
                    return error("the marker label must be nonempty.");
                }
                auto& last = observations[{key, stamp["domain"].to_std_string()}];
                if (fields.contains("ns")) {
                    if (stamp["ns"].to_integer() < last.ns) {
                        return invalid(std::format("slots[{}] {} time moved backward. Check event IDs or change the clock domain after a reset.", frames.size(), key));
                    }
                    last.ns = stamp["ns"].to_integer();
                }
                if (fields.contains("stream_sample")) {
                    if (stamp["stream_sample"].to_integer() < last.sample) {
                        return invalid(std::format("slots[{}] {} sample moved backward. Check event IDs or change the stream domain after a reset.", frames.size(), key));
                    }
                    last.sample = stamp["stream_sample"].to_integer();
                }
                row.insert(key, stamp);
            }
        }
        const auto& presented = slot["presented"];
        const auto& measured = slot["measured"];
        // A blank is also a submitted frame. Validate its evidence even though
        // it does not contribute to any feedback latency distribution.
        if (presented["domain"].to_string() == domain && presented["ns"].to_integer() < submitted) {
            return error("presentation precedes submission on the same host clock.");
        }
        if (measured["domain"].to_string() == domain && measured["ns"].to_integer() < submitted) {
            return error("measured onset precedes submission on the same host clock.");
        }
        if (measured.is_object() && presented["domain"] == measured["domain"] && measured["ns"].to_integer() < presented["ns"].to_integer()) {
            return error("measured onset precedes presentation on the same clock.");
        }
        // Host rendering starts after handoff. Its completion is distinct from any
        // observed presentation and never supplies a missing presentation timestamp.
        const auto& render = slot["render"];
        if (render.is_object()) {
            if (render["host_domain"].to_string() != domain || !render["event"].is_integer() || render["event"] != slot["event"]) {
                return error("render times must belong to this host clock and event ID.");
            }
            const auto start = render["started_ns"].to_integer();
            const auto finish = render["finished_ns"].to_integer();
            if (!render["started_ns"].is_integer() || !render["finished_ns"].is_integer() || start < submitted || finish < start) {
                return error("rendering needs integer start and finish times in order after host submission.");
            }
            if ((presented["domain"].to_string() == domain && presented["ns"].to_integer() < finish) ||
                (measured["domain"].to_string() == domain && measured["ns"].to_integer() < finish)) {
                return error("presentation and measured onset cannot precede rendering on the same host clock.");
            }
            row.insert("render", render);
            if (gauge) {
                renderQueue.push_back(start - submitted);
                rendering.push_back(finish - start);
                const bool missedDeadline = Time{Ns{finish}} >= *frame.responseEnd;
                row.insert("render_missed", missedDeadline);
                renderMisses += missedDeadline;
                if (presented["domain"].to_string() == domain) {
                    renderToPresentation.push_back(presented["ns"].to_integer() - finish);
                }
            }
        }
        // Nominal anchors (including accelerated file replay) are not acquisition timing evidence.
        // Never reuse a previous frame's clock or substitute a model for a measured display onset.
        if (gauge && clock && clock->source != ClockSource::Nominal) {
            const auto time = record->estimatedSampleTime();
            if (!time) {
                return error("input sample time cannot be represented on this host clock.");
            }
            const auto estimate = time->time_since_epoch().count();
            if (previousEstimate && estimate <= *previousEstimate) {
                return error("input clock does not advance between decisions. Check the run and clock alignment.");
            }
            // Even older summaries without a block tail require the decision
            // sample to have arrived. Compare before adding the input delay.
            const auto latest = decided - clock->pipelineDelayNs;
            if (estimate > latest) {
                return error("input clock places sample arrival after the decision. Check the pipeline delay and host clock.");
            }
            if (alpha.contains("block_tail_samples")) {
                const auto last = event.sample + alpha["block_tail_samples"].to_integer();
                const auto end = clock->physicalNs(static_cast<std::uint64_t>(last));
                if (end < estimate || end > latest) {
                    return error("input clock puts the block end before the decision sample or its arrival after the decision.");
                }
                const auto arrival = end + clock->pipelineDelayNs;
                row.insert("estimated_block_arrival_ns", arrival);
                arrivalToDecision.push_back(decided - arrival);
            }
            previousEstimate = estimate;
            row.insert("estimated_sample_ns", estimate);
            sampleToDecision.push_back(decided - estimate);
            if (measured["domain"].to_string() == domain) {
                sampleToMeasurement.push_back(measured["ns"].to_integer() - estimate);
            }
        }
        if (gauge && presented["domain"].to_string() == domain) {
            presentation.push_back(presented["ns"].to_integer() - submitted);
        }
        if (gauge && measured.is_object()) {
            if (record->response && measured["domain"].to_string() == domain) {
                // Capture before the photodiode edge remains a negative offset, never a reaction time.
                responses.push_back(record->response->captured.time_since_epoch().count() - measured["ns"].to_integer());
            }
            if (presented["domain"] == measured["domain"]) {
                display.push_back(measured["ns"].to_integer() - presented["ns"].to_integer());
            }
            if (trigger["ns"].is_integer() && trigger["domain"] == measured["domain"]) {
                // A late trigger makes this signed offset negative.
                loopback.push_back(measured["ns"].to_integer() - trigger["ns"].to_integer());
            }
            if (marker["ns"].is_integer() && marker["domain"] == measured["domain"]) {
                markerOffsets.push_back(measured["ns"].to_integer() - marker["ns"].to_integer());
            }
        }
        frames.append(std::move(row));
    }
    if (!triggerLog.empty()) {
        return invalid(std::format("Trigger event {} has no slot. Check the logged event IDs and replay interval.", triggerLog.begin()->first));
    }
    if (!lslMarkers.empty()) {
        return invalid(std::format("LSL marker event {} has no slot. Check the logged event IDs and replay interval.", lslMarkers.begin()->first));
    }
    JSONObject result{{"offline", true}, {"host_domain", domain}, {"channel", params["channel"]}, {"frames", std::move(frames)}, {"late", late}, {"missed", missed}, {"blank", blanks}, {"source_faults", losses}, {"processing_ns", percentiles(processing)}, {"decision_to_submission_ns", percentiles(handoff)}, {"submission_to_presentation_ns", percentiles(presentation)}, {"presentation_to_measurement_ns", percentiles(display)}, {"measurement_minus_trigger_ns", percentiles(loopback)}, {"capture_minus_measurement_ns", percentiles(responses)}};
    result.insert("submission_to_render_ns", percentiles(renderQueue));
    result.insert("render_ns", percentiles(rendering));
    result.insert("render_to_presentation_ns", percentiles(renderToPresentation));
    result.insert("render_missed", renderMisses);
    result.insert("block_tail_span_ns", percentiles(blockSpan));
    result.insert("block_to_update_ns", percentiles(blockToUpdate));
    result.insert("age_ns", percentiles(queryAge));
    result.insert("measurement_minus_marker_ns", percentiles(markerOffsets));
    result.insert("estimated_block_arrival_to_decision_ns", percentiles(arrivalToDecision));
    result.insert("estimated_sample_to_decision_ns", percentiles(sampleToDecision));
    result.insert("estimated_sample_to_measurement_ns", percentiles(sampleToMeasurement));
    if (rate > 0) {
        result.insert("window_span_ns", static_cast<std::int64_t>(std::llround((std::lround(rate) - 1) * 1e9 / rate)));
    }
    if (params.contains("filter_delay_ns")) {
        result.insert("filter_delay_ns", params["filter_delay_ns"]);
    }
    return result;
}
} // namespace

//=============================================================================================================

CommandEntry mne::scan_alpha_replay_command()
{
    CommandEntry entry;
    entry.id = "scan.alpha.replay";
    entry.label = "Replay alpha feedback";
    entry.group = "Decoding";
    entry.description = "Simulate one armed interval from logged alpha summaries. No device or participant display. Supply host times in integer nanoseconds and optional external observations in their own clock domains. Only same-clock pairs contribute to timing percentiles.";
    const JSONObject text{{"type", "string"}};
    const JSONObject integer{{"type", "integer"}};
    const JSONObject natural{{"type", "integer"}, {"minimum", 0}};
    const JSONObject positive{{"type", "integer"}, {"minimum", 1}};
    const auto object = [](const JSONObject& fields, const JSONArray& required) {
        return JSONObject{{"type", "object"}, {"properties", fields}, {"required", required}, {"additionalProperties", false}};
    };
    const auto array = [](const JSONObject& fields) {
        return JSONObject{{"type", "array"}, {"items", fields}, {"minItems", 1}, {"maxItems", 4096}};
    };
    const JSONObject uncertainty{{"type", "number"}, {"minimum", 0}};
    const JSONObject reading{{"domain", text}, {"event", positive}, {"ns", natural}, {"uncertainty_ns", uncertainty}};
    const auto observation = object(reading, {"domain", "ns"});
    const JSONObject triggerCode{{"type", "integer"}, {"minimum", std::numeric_limits<std::int32_t>::min()}, {"maximum", std::numeric_limits<std::int32_t>::max()}};
    const JSONObject pulseDuration{{"type", "integer"}, {"minimum", 0}, {"maximum", std::numeric_limits<std::uint32_t>::max()}};
    // A sample counter alone carries no timestamp or timestamp uncertainty.
    const auto streamReading = [&](bool marker) {
        JSONObject fields{{"domain", text}, {"event", positive}, {"stream_sample", natural}, {"stream_duration_samples", pulseDuration}};
        JSONArray required{"domain"};
        if (marker) {
            fields.insert("label", text);
            required.append("label");
        } else {
            fields.insert("code", triggerCode);
        }
        auto sampled = required;
        sampled.append("stream_sample");
        const auto sampleOnly = object(fields, sampled);
        fields.insert("ns", natural);
        fields.insert("uncertainty_ns", uncertainty);
        required.append("ns");
        return JSONObject{{"type", "object"}, {"oneOf", JSONArray{sampleOnly, object(fields, required)}}};
    };
    const auto response = object({{"event", positive}, {"sample", natural}, {"captured_ns", natural}, {"uncertainty_ns", uncertainty}, {"code", JSONObject{{"type", "integer"}, {"minimum", 1}, {"maximum", std::numeric_limits<std::uint32_t>::max()}}}},
                                 {"event", "sample", "captured_ns", "code"});
    JSONObject frame{{"event", positive}, {"sample", JSONObject{{"type", "integer"}, {"minimum", -1}}}, {"decided_ns", natural}, {"submitted_ns", natural}, {"processing_start_ns", natural}, {"presented", observation}, {"trigger", streamReading(false)}, {"marker", streamReading(true)}, {"response", response}, {"measured", observation}};
    const JSONObject clock{{"host_domain", text}, {"device", text}, {"stream", text}, {"committed", positive}, {"sfreq", JSONObject{{"type", "number"}}}, {"rate_correction", JSONObject{{"type", "number"}}}, {"anchor_sample", natural}, {"anchor_host_ns", natural}, {"pipeline_delay_ns", natural}, {"clock_source", JSONObject{{"type", "string"}, {"enum", JSONArray{"Nominal", "Host", "Device", "Lsl", "External"}}}}, {"uncertainty_ns", JSONObject{{"type", JSONArray{"number", "null"}}, {"minimum", 0}}}};
    frame.insert("sample_clock", object(clock, JSONArray::from_string_list(clock.keys())));
    for (const auto* key : {"requested_uncertainty_ns", "decided_uncertainty_ns", "submitted_uncertainty_ns"}) {
        frame.insert(key, uncertainty);
    }
    frame.insert("render", object({{"host_domain", text}, {"event", positive}, {"started_ns", natural}, {"finished_ns", natural}}, {"host_domain", "event", "started_ns", "finished_ns"}));
    auto slot = frame;
    slot.insert("alpha", JSONObject{{"type", "object"}, {"description", "Unmodified alpha_feedback summary, or {} for source loss."}});
    const auto input = object(slot, {"event", "sample", "alpha", "decided_ns", "submitted_ns"});
    const JSONObject channels{{"type", "array"}, {"items", text}, {"minItems", 2}, {"maxItems", 2}, {"description", "Decimal event ID followed by the marker label, both strings."}};
    const auto lsl = object({{"domain", text}, {"fields", channels}, {"timestamp_s", JSONObject{{"type", "number"}, {"minimum", 0}, {"description", "Original outlet time in seconds."}}}, {"uncertainty_ns", uncertainty}}, {"domain", "fields", "timestamp_s"});
    const auto pulse = object({{"domain", text}, {"stream_sample", natural}, {"stream_duration_samples", pulseDuration}, {"code", triggerCode}}, {"domain", "stream_sample", "stream_duration_samples", "code"});
    const JSONObject data{{"type", "object"}, {"properties", JSONObject{{"host_domain", text}, {"source", text}, {"trigger", pulse}, {"stream_sample", natural}, {"stream_duration_samples", natural}, {"code", integer}}}, {"required", JSONArray{"host_domain", "source", "trigger", "stream_sample", "stream_duration_samples", "code"}}};
    const JSONObject record{{"type", "object"}, {"description", "Original Scan trigger entry from this run. Its log sequence identifies the pulse, not the frame."}, {"properties", JSONObject{{"kind", JSONObject{{"type", "string"}, {"enum", JSONArray{"trigger"}}}}, {"sequence", positive}, {"data", data}}}, {"required", JSONArray{"kind", "sequence", "data"}}};
    const auto match = object({{"event", positive}, {"record", record}}, {"event", "record"});
    entry.params = object({{"trigger_log", array(match)}, {"lsl_markers", array(lsl)}, {"host_domain", text}, {"channel", text}, {"first_ns", natural}, {"period_ns", positive}, {"max_age_ns", positive}, {"filter_delay_ns", natural}, {"slots", array(input)}}, {"host_domain", "channel", "first_ns", "period_ns", "max_age_ns", "slots"});
    for (const auto* key : {"window_span_ns", "block_tail_samples", "block_tail_span_ns", "block_to_update_ns", "age_ns"}) {
        frame.insert(key, natural);
    }
    frame.insert("trigger_sequence", positive);
    frame.insert("baseline", JSONObject{{"type", "string"}, {"enum", JSONArray{"frozen", "sliding"}}});
    frame.insert("render_missed", JSONObject{{"type", "boolean"}});
    frame.insert("estimated_block_arrival_ns", natural);
    frame.insert("estimated_sample_ns", natural);
    frame.insert("requested_ns", natural);
    frame.insert("status", text);
    frame.insert("level", JSONObject{{"type", JSONArray{"number", "null"}}, {"minimum", 0}, {"maximum", 1}});
    const auto output = object(frame, {"event", "sample", "decided_ns", "submitted_ns", "requested_ns", "status", "level"});
    const auto stats = object({{"count", natural}, {"p50", integer}, {"p99", integer}, {"p999", integer}}, {"count"});
    JSONObject report{{"offline", JSONObject{{"type", "boolean"}}}, {"channel", text}, {"host_domain", text}, {"frames", array(output)}, {"late", natural}, {"missed", natural}, {"blank", natural}, {"source_faults", natural}, {"processing_ns", stats}, {"decision_to_submission_ns", stats}, {"submission_to_presentation_ns", stats}, {"presentation_to_measurement_ns", stats}, {"measurement_minus_trigger_ns", stats}, {"capture_minus_measurement_ns", stats}};
    report.insert("submission_to_render_ns", stats);
    report.insert("render_ns", stats);
    report.insert("render_to_presentation_ns", stats);
    report.insert("render_missed", natural);
    report.insert("block_tail_span_ns", stats);
    report.insert("block_to_update_ns", stats);
    report.insert("age_ns", stats);
    report.insert("measurement_minus_marker_ns", stats);
    report.insert("estimated_block_arrival_to_decision_ns", stats);
    report.insert("estimated_sample_to_decision_ns", stats);
    report.insert("estimated_sample_to_measurement_ns", stats);
    const auto required = JSONArray::from_string_list(report.keys());
    report.insert("window_span_ns", natural);
    report.insert("filter_delay_ns", natural);
    entry.result = object(report, required);
    const JSONObject alpha{{"name", "alpha"}, {"kind", "other"}, {"channel", "Oz"}, {"sfreq", 100}, {"window", 100}, {"hop", 25}, {"sample", 274}, {"version", 8}, {"status", "feedback"}, {"power_v2", 3e-12}, {"z_score", -1}};
    const JSONObject example{{"event", 9}, {"sample", 274}, {"alpha", alpha}, {"processing_start_ns", 4000000}, {"decided_ns", 5000000}, {"submitted_ns", 10000000}};
    entry.examples = {JSONObject{{"host_domain", "simulation"}, {"channel", "Oz"}, {"first_ns", 10000000}, {"period_ns", 250000000}, {"max_age_ns", 10000000}, {"slots", JSONArray{example}}}};
    entry.handler = replay_alpha;
    return entry;
}
