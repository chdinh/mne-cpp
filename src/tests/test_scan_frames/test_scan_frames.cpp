//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_scan_frames.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Deterministic replay of Scan's sensory schedule. No participant display or hardware.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "scan_alpha.h"
#include "scan_alpha_replay.h"
#include "scan_event_log.h"
#include "scan_frame_correlation.h"
#include "scan_frame_schedule.h"
#include <mne/acq/clock_model.h>
#include <mne/acq/sample_block.h>
#include <mne/acq/sample_stream.h>
#include <mne/base/cycle_clock.h>
#include <mne/base/string_utils.h>
#include <mne/core/constants.h>
#include <mne/core/info.h>
#include <mne/engine/command_registry.h>
#include <mne/engine/command_schema.h>
#include <mne/engine/node_registry.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string_view>
#include <string>
#include <variant>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

namespace
{
using Correlation = ScanFrameCorrelation;
using Kind = Correlation::Kind;
using Schedule = ScanFrameSchedule;
using Source = Schedule::Source;
using Status = Schedule::Status;
using Cue = Schedule::Cue;
using Gauge = Schedule::Gauge;
using Request = Schedule::Request;

constexpr Schedule::Time first{9007199254740993ns};
constexpr std::uint64_t event = 5000000001ULL;
constexpr std::int64_t sample = 6000000002LL;
constexpr Request cue{event, sample, Cue{7}};

bool blank(const Schedule::Frame& frame)
{
    return std::holds_alternative<std::monostate>(frame.visual);
}
} // namespace

//=============================================================================================================

class TestScanFrames
{
public:
    void replay()
    {
        // 100 Hz: slot k spans [10k, 10(k+1)) ms, independent of previous submission jitter.
        constexpr std::array<std::chrono::nanoseconds, 5> offsets{0ms, 13ms, 20ms, 40ms - 1ns, 50ms};
        constexpr std::array expected{Status::OnTime, Status::Late, Status::OnTime, Status::Late, Status::Missed};
        constexpr std::array requests{cue, Request{event + 1, sample + 4, Gauge{0.25, first + 5ms}}, Request{event + 2, sample + 9, Gauge{0.75, first + 19ms}},
                                      Request{event + 3, sample + 11, Cue{2}}, Request{event + 4, sample + 20, Cue{3}}};
        Schedule schedule;
        for (int pass = 0; pass < 2; ++pass) {
            MNE_VERIFY(schedule.armByOperator(first, 10ms, 8ms));
            for (std::size_t k = 0; k < requests.size(); ++k) {
                const auto due = first + 10ms * static_cast<int>(k);
                MNE_VERIFY(schedule.nextRequest() == due);
                const auto frame = schedule.submit(first + offsets[k], Source::Ready, requests[k]);
                MNE_COMPARE(frame.index, k);
                MNE_VERIFY(frame.requested == due);
                MNE_COMPARE(frame.submitted, first + offsets[k]);
                MNE_COMPARE(frame.status, expected[k]);
                MNE_COMPARE(frame.event, requests[k].event);
                MNE_COMPARE(frame.sample, requests[k].sample);
                if (expected[k] == Status::Missed) {
                    MNE_VERIFY(blank(frame));
                } else if (const auto* gauge = std::get_if<Gauge>(&requests[k].visual)) {
                    MNE_VERIFY(std::holds_alternative<Gauge>(frame.visual));
                    MNE_COMPARE(std::get<Gauge>(frame.visual).level, gauge->level);
                    MNE_COMPARE(std::get<Gauge>(frame.visual).decided, gauge->decided);
                } else {
                    MNE_VERIFY(std::holds_alternative<Cue>(frame.visual));
                    MNE_COMPARE(std::get<Cue>(frame.visual).code, std::get<Cue>(requests[k].visual).code);
                }
            }
            MNE_VERIFY(!schedule.nextRequest());
            MNE_VERIFY(!schedule.captureResponse(first + 50ms, 1, sample + 21));
            MNE_VERIFY(blank(schedule.submit(first + 51ms, Source::Ready, requests.back())));
        }
    }

    void responses()
    {
        Schedule schedule;
        MNE_VERIFY(schedule.armByOperator(first, 10ms, 8ms));
        MNE_VERIFY(!schedule.captureResponse(first, 1, sample));
        MNE_VERIFY(!blank(schedule.submit(first + 2ms, Source::Ready, cue)));
        MNE_VERIFY(!schedule.captureResponse(first + 1ms, 1, sample));
        MNE_VERIFY(!schedule.captureResponse(first + 3ms, 0, sample));
        MNE_VERIFY(!schedule.captureResponse(first + 4ms, 1, sample - 1));
        const auto response = schedule.captureResponse(first + 5ms, 42, sample + 3);
        MNE_VERIFY(response);
        MNE_COMPARE(response->frame, 0ULL);
        MNE_COMPARE(response->event, event);
        MNE_COMPARE(response->frame_sample, sample);
        MNE_COMPARE(response->code, 42U);
        MNE_COMPARE(response->sample, sample + 3);
        MNE_COMPARE(response->captured, first + 5ms);
        MNE_VERIFY(!schedule.captureResponse(first + 6ms, 42, sample + 4));
        MNE_VERIFY(!blank(schedule.submit(first + 10ms, Source::Ready, {event + 1, sample + 5, Cue{8}})));
        MNE_VERIFY(!schedule.captureResponse(first + 20ms, 1, sample + 7));
        MNE_VERIFY(!blank(schedule.submit(first + 20ms, Source::Ready, {event + 2, sample + 8, Cue{9}})));
        const auto next = schedule.captureResponse(first + 20ms, 2, sample + 8);
        MNE_VERIFY(next);
        MNE_COMPARE(next->frame, 2ULL);
        MNE_COMPARE(next->event, event + 2);
    }

    void correlateOnce()
    {
        ScanEventLog log;
        ScanEvent entry;
        entry.time = "2026-12-01T00:00:00.000Z";
        entry.kind = "marker";
        for (int k = 0; k < 3; ++k) {
            entry.sample = sample + 10 * k;
            log.append(entry);
        }
        const auto events = log.since(0);
        MNE_COMPARE(events.size(), 3U);
        for (int pass = 0; pass < 2; ++pass) {
            Schedule schedule;
            Correlation pending(2);
            MNE_VERIFY(schedule.armByOperator(first, 10ms, 8ms));
            const auto one = schedule.submit(first + 2ms, Source::Ready, {events[0].sequence, sample, Cue{7}});
            const auto response = schedule.captureResponse(first + 8ms, 42, sample + 6);
            MNE_VERIFY(response);
            const auto two = schedule.submit(first + 10ms, Source::Ready, {events[1].sequence, sample + 10, Cue{7}});
            const auto three = schedule.submit(first + 30ms, Source::Ready, {events[2].sequence, sample + 20, Cue{7}});
            MNE_VERIFY(!pending.add(events[1], one, {"ref"}));
            MNE_VERIFY(pending.add(events[0], one, {"ref", {}, 0.0, 12.5}));
            MNE_VERIFY(!pending.add(events[0], one, {"ref"}));
            MNE_VERIFY(pending.add(events[1], two, {"ref"}));
            MNE_VERIFY(!pending.add(events[2], three, {"ref"}));

            // Evidence for the first slot arrives after the second. Repeated codes are not identities.
            MNE_VERIFY(pending.observe(two.event, Kind::Marker, {"lsl:b", 0ns, 1.0, {}, "second"}));
            MNE_VERIFY(pending.observe(one.event, Kind::Marker, {"lsl:a", 123ns, 4.5, {}, "first"}));
            MNE_VERIFY(!pending.observe(one.event, Kind::Marker, {"lsl:b", 3ns}));
            MNE_VERIFY(pending.observe(one.event, Kind::Trigger, {"device", 500ns, 2.0, StreamEvent{9007199254740993ULL, 3, 7}}));
            MNE_VERIFY(pending.observe(one.event, Kind::Presented, {"swap", 800ns, 17.0}));
            MNE_VERIFY(pending.observe(one.event, Kind::Measured, {"sensor", 90ns, 6.0}));
            MNE_VERIFY(!pending.observe(one.event, Kind::Measured, {"sensor", 91ns, 5.0}));
            auto wrong = *response;
            wrong.event = two.event;
            MNE_VERIFY(!pending.respond(wrong));
            wrong = *response;
            wrong.captured = first + 10ms;
            MNE_VERIFY(!pending.respond(wrong)); // Late evidence is legal, late capture is not.
            MNE_VERIFY(pending.respond(*response, 8.25));
            MNE_VERIFY(!pending.respond(*response, 99.0));

            const auto a = pending.takeNext();
            MNE_VERIFY(a && a->response && a->trigger && a->trigger->streamEvent && a->marker && a->presented && a->measured);
            MNE_COMPARE(a->frame.event, events[0].sequence);
            MNE_COMPARE(a->frame.sample, sample);
            MNE_COMPARE(a->frame.status, Status::Late);
            MNE_VERIFY(a->frame.requested == first && a->frame.submitted == first + 2ms);
            MNE_VERIFY(a->timing.requestedUncertaintyNs == 0.0 && a->timing.submittedUncertaintyNs == 12.5);
            MNE_VERIFY(a->response->frame == a->frame.index && a->response->event == one.event && a->response->frame_sample == sample);
            MNE_VERIFY(a->response->sample == sample + 6 && a->response->code == 42 && a->response->captured == first + 8ms && a->responseUncertaintyNs == 8.25);
            MNE_VERIFY(a->trigger->domain == "device" && a->trigger->time == 500ns && a->trigger->uncertaintyNs == 2.0);
            MNE_VERIFY(a->trigger->streamEvent->sample == 9007199254740993ULL && a->trigger->streamEvent->code == 7 && a->trigger->streamEvent->duration == 3);
            MNE_VERIFY(a->marker->domain == "lsl:a" && a->marker->time == 123ns && a->marker->label == "first" && a->marker->uncertaintyNs == 4.5);
            MNE_VERIFY(a->presented->domain == "swap" && a->presented->time == 800ns && a->presented->uncertaintyNs == 17.0);
            MNE_VERIFY(a->measured->domain == "sensor" && a->measured->time == 90ns && a->measured->uncertaintyNs == 6.0);
            MNE_VERIFY(!pending.observe(one.event, Kind::Trigger, {"device", 501ns}));
            MNE_VERIFY(!pending.respond(*response));
            MNE_VERIFY(!pending.add(events[0], one, {"ref"}));
            MNE_VERIFY(pending.add(events[2], three, {"ref"}));
            const auto b = pending.takeNext();
            MNE_VERIFY(b && b->frame.event == two.event && b->marker && b->marker->time == 0ns && b->marker->label == "second");
            MNE_VERIFY(!b->trigger && !b->response && !b->responseUncertaintyNs && !b->presented && !b->measured && !b->estimatedSampleTime());
            const auto c = pending.takeNext();
            MNE_VERIFY(c && c->frame.status == Status::Missed && blank(c->frame) && c->frame.requested == first + 20ms && c->frame.submitted == first + 30ms);
            MNE_VERIFY(!c->marker && !c->presented && !c->measured && !c->timing.submittedUncertaintyNs);
            MNE_VERIFY(!pending.takeNext());
            MNE_VERIFY(!pending.add(events[2], three, {"ref"}));
        }
    }

    void sampleClockDiscontinuity()
    {
        ClockModel clock;
        clock.sfreq = 1000;
        clock.rateCorrection = 1.0001;
        clock.anchorSample = sample - 10001;
        clock.anchorHostNs = first.time_since_epoch().count() - 10000000000LL;
        clock.pipelineDelayNs = 250000;
        clock.uncertaintyNs = 27.5;
        clock.source = ClockSource::Device;
        Schedule schedule;
        Correlation pending(3);
        ScanEvent entry;
        entry.sequence = event;
        entry.sample = sample;
        MNE_VERIFY(schedule.armByOperator(first, 10ms, 8ms));
        MNE_VERIFY(pending.add(entry, schedule.submit(first, Source::Ready, cue), {"ref:1", clock}));
        ++entry.sequence;
        const auto gap = schedule.submit(first + 10ms, Source::Gap, {entry.sequence, sample, Cue{7}});
        MNE_VERIFY(pending.add(entry, gap, {"ref:1", clock}));

        // Restart with both sample and slot numbers reset. A new host anchor is not a continuation.
        ++entry.sequence;
        entry.sample = 0;
        clock.anchorSample = 0;
        clock.anchorHostNs = first.time_since_epoch().count() + 1000000000;
        clock.uncertaintyNs = 500;
        MNE_VERIFY(schedule.armByOperator(first + 1s, 10ms, 8ms));
        const auto restarted = schedule.submit(first + 1s, Source::Ready, {entry.sequence, 0, Cue{7}});
        MNE_VERIFY(pending.add(entry, restarted, {"ref:2", clock}));
        MNE_VERIFY(pending.observe(event, Kind::Trigger, {"ref:1", {}, {}, StreamEvent{sample, 0, 7}}));
        const auto a = pending.takeNext();
        // 10001 samples / (1000 Hz * 1.0001) = 10 s, not 10.001 s; subtract the input pipeline delay.
        MNE_VERIFY(a && a->estimatedSampleTime() == first - 250us && a->timing.sampleClock && a->timing.sampleClock->uncertaintyNs == 27.5);
        MNE_VERIFY(a->frame.event == event && a->timing.referenceDomain == "ref:1" && a->trigger && !a->trigger->time && !a->trigger->uncertaintyNs);
        const auto b = pending.takeNext();
        MNE_VERIFY(b && b->frame.status == Status::Gap && !b->estimatedSampleTime() && !b->measured);
        const auto c = pending.takeNext();
        MNE_VERIFY(c && c->frame.index == 0 && c->frame.sample == 0 && c->timing.referenceDomain == "ref:2" && !c->trigger && !c->measured);
        MNE_VERIFY(c->estimatedSampleTime() == first + 1s - 250us && c->timing.sampleClock && c->timing.sampleClock->uncertaintyNs == 500);
    }

    void invalidEvidence()
    {
        Correlation pending(1);
        Schedule schedule;
        ScanEvent entry;
        entry.sequence = event;
        entry.sample = sample + 1;
        MNE_VERIFY(schedule.armByOperator(first, 10ms, 8ms));
        const auto frame = schedule.submit(first, Source::Ready, cue);
        MNE_VERIFY(!pending.add(entry, frame, {"ref"}));
        entry.sample = sample;
        MNE_VERIFY(!pending.add(entry, frame, {"ref", {}, -1.0}));
        MNE_VERIFY(pending.add(entry, frame, {"ref", ClockModel{}}));
        MNE_VERIFY(!pending.observe(event, Kind::Marker, {"", 1ns}));
        MNE_VERIFY(!pending.observe(event, Kind::Measured, {"sensor"}));
        MNE_VERIFY(!pending.observe(event, Kind::Measured, {"sensor", 1ns, std::numeric_limits<double>::quiet_NaN()}));
        MNE_VERIFY(!pending.observe(event + 1, Kind::Trigger, {"device", 10ns}));
        auto record = pending.takeNext();
        MNE_VERIFY(record && record->timing.sampleClock && !record->estimatedSampleTime() && !record->measured && !record->marker);
        auto& clock = *record->timing.sampleClock;
        clock.sfreq = 1000;
        clock.anchorHostNs = 6'000'000;
        clock.pipelineDelayNs = 500'000;
        clock.anchorSample = (1ULL << 53) + 1;
        record->frame.sample = clock.anchorSample - 1;
        MNE_VERIFY(record->estimatedSampleTime() == Schedule::Time{4500us});
        record->frame.sample = clock.anchorSample + 1;
        MNE_VERIFY(record->estimatedSampleTime() == Schedule::Time{6500us});
        clock.sfreq = 1e-12;
        MNE_VERIFY(!record->estimatedSampleTime());
        clock.sfreq = 1000;
        clock.anchorHostNs = std::numeric_limits<std::int64_t>::max();
        MNE_VERIFY(!record->estimatedSampleTime());
    }

    void faultsBlankUntilRearmed()
    {
        const auto check = [](Source source, const Request& request, Status expected) {
            Schedule schedule;
            MNE_VERIFY(schedule.armByOperator(first, 10ms, 10ms));
            MNE_VERIFY(!blank(schedule.submit(first, Source::Ready, {event, sample, Gauge{1.0, first}})));
            const auto fault = schedule.submit(first + 10ms + 1ns, source, request);
            MNE_COMPARE(fault.status, expected);
            MNE_VERIFY(blank(fault));
            MNE_VERIFY(!schedule.captureResponse(first + 11ms, 1, sample + 8));
            const auto recovered = schedule.submit(first + 20ms, Source::Ready, cue);
            MNE_VERIFY(blank(recovered));
            MNE_COMPARE(recovered.status, Status::Disarmed);
        };
        check(Source::Lost, {}, Status::Lost);
        check(Source::Gap, cue, Status::Gap);
        check(Source::Invalid, cue, Status::Invalid);
        check(Source::Ready, {event, sample, Gauge{1.0, first}}, Status::Stale);
        check(Source::Ready, {event, sample, Gauge{0.5, first + 11ms}}, Status::Invalid);
        for (double level : {-0.1, 1.1, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
            check(Source::Ready, {event, sample, Gauge{level, first + 10ms}}, Status::Invalid);
        }
        check(Source::Ready, {0, sample, Cue{1}}, Status::Invalid);
        check(Source::Ready, {event, sample - 1, Cue{1}}, Status::Invalid);
        check(Source::Ready, {event, sample, Cue{0}}, Status::Invalid);
        check(Source::Ready, {event, sample, {}}, Status::Invalid);
    }

    void motorImagery()
    {
        using Target = Schedule::Target;
        using Cursor = Schedule::Cursor;
        Schedule schedule;
        for (auto target : {Target::Left, Target::Right}) {
            MNE_VERIFY(schedule.armByOperator(first, 10ms, 8ms));
            const auto instruction = schedule.submit(first, Source::Ready, {event, sample, target});
            MNE_VERIFY(std::get<Target>(instruction.visual) == target);
            std::uint64_t id = event;
            auto due = first;
            // Keep the instructed side fixed even when the decoder favours the opposite direction.
            for (double position : {-1.0, -0.5, 0.0, 0.5, 1.0}) {
                due += 10ms;
                const auto frame = schedule.submit(due + 2ms, Source::Ready, {++id, sample, Cursor{position, due - 6ms, target}});
                MNE_VERIFY(frame.status == Status::Late && frame.responseEnd == due + 10ms);
                const auto* cursor = std::get_if<Cursor>(&frame.visual);
                MNE_VERIFY(cursor && cursor->position == position && cursor->target == target && cursor->decided == due - 6ms);
            }
            const auto duplicate = schedule.submit(due + 10ms, Source::Ready, {id, sample, target});
            MNE_VERIFY(blank(duplicate) && duplicate.status == Status::Invalid && !duplicate.responseEnd);
            MNE_VERIFY(!schedule.nextRequest());
        }
        const auto reject = [&](Schedule::Visual visual, Status status) {
            MNE_VERIFY(schedule.armByOperator(first, 10ms, 8ms));
            const auto frame = schedule.submit(first, Source::Ready, {event, sample, visual});
            MNE_VERIFY(blank(frame) && frame.status == status && !frame.responseEnd && !schedule.nextRequest());
        };
        reject(Cursor{1, first - 8ms - 1ns}, Status::Stale);
        reject(Cursor{-1, first + 1ns}, Status::Invalid);
        reject(Cursor{}, Status::Invalid);
        reject(static_cast<Target>(42), Status::Invalid);
        reject(Cursor{0, first, static_cast<Target>(42)}, Status::Invalid);
        for (double position : {-1.01, 1.01, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
            reject(Cursor{position, first}, Status::Invalid);
        }
    }

    void alphaGauge()
    {
        // Exactly one impulse per 100-sample window. All six positive alpha bins have magnitude A,
        // so P = 12 A²/100². Baseline squared amplitudes 3,3,5,5 (µV²) have mean 4 and population SD 1.
        constexpr std::array squared{3, 5, 1, 3, 4, 5, 7};
        std::array<double, 650> eeg{};
        for (std::size_t i = 0; i < squared.size(); ++i) {
            eeg[25 + 100 * i] = 1e-6 * std::sqrt(squared[i]);
        }
        auto info = std::make_shared<Info>();
        info->sfreq = 100;
        info->nchan = 1;
        info->ch_names = {"Oz"};
        auto& channel = info->chs.emplace_back();
        channel.ch_name = "Oz";
        channel.kind = FIFFV_EEG_CH;
        channel.unit = FIFF_UNIT_V;
        std::atomic<bool> ended{false};
        static std::uint64_t ticks = 0;
        ticks = 0;
        NodeRegistry nodes;
        register_scan_alpha(nodes, ended, []() noexcept MNE_NONBLOCKING { return ticks; });
        const auto sink = nodes.create("alpha_feedback", JSONObject{{"channel", "Oz"}});
        MNE_VERIFY(sink);
        const std::array inputs{SignalInfo{.channels = 1, .sfreq = 100.0, .info = info}};
        MNE_VERIFY((*sink)->prepare(inputs, 25));
        ScanEventLog log;
        ScanEvent entry;
        UtcTime replayTime{std::chrono::sys_days{2026y / 12 / 1}};
        entry.time = format_iso8601(replayTime, true);
        entry.kind = "session";
        log.append(entry); // The event number isn't the result version or frame index.
        entry.kind = "alpha";
        const auto record = [&] {
            const auto result = (*sink)->result_summary("alpha");
            MNE_VERIFY(result);
            entry.time = format_iso8601(replayTime, true);
            entry.data = *result;
            entry.sample = entry.data["sample"].to_integer(-1);
            log.append(entry);
        };
        struct RecordedSlot
        {
            Schedule::Time decided;
            Schedule::Time submitted;
            ScanAlphaReplay::Capture response;
        };
        std::array<RecordedSlot, 16> slots{};
        constexpr std::int64_t start = 9007199254740993LL;
        const auto step = static_cast<std::uint64_t>(250e6 / CycleClock::ns_per_tick());
        for (int i = 0; i < 650; i += 25) {
            ticks += step;
            replayTime += 250ms;
            const auto decision = first - 5ms + (i / 25 - 10) * 250ms;
            const std::array block{BlockView(eeg.data() + i, 1, 25, start + i, 100.0)};
            MNE_VERIFY((*sink)->process(block, {}));
            if (i >= 75) {
                record();
            }
            if (i >= 250) {
                const int index = i / 25 - 10;
                slots[index] = {decision, decision + 5ms + (index % 2) * 2ms, {log.last(), decision + 25ms, 42, entry.sample + 2}};
            }
        }
        const auto updates = log.since(1);
        MNE_COMPARE(updates.size(), 23U);
        constexpr std::array levels{0.0, 0.25, 0.5, 0.75, 1.0};
        for (int pass = 0; pass < 2; ++pass) {
            ScanAlphaReplay replay("eeg:1", "Oz");
            MNE_VERIFY(!replay.submit(updates[7], first - 5ms, first));
            MNE_VERIFY(replay.armByOperator(first - 250ms, 250ms, 10ms));
            const auto calibrating = replay.submit(updates[6], first - 255ms, first - 250ms);
            MNE_VERIFY(calibrating && blank(calibrating->frame));
            MNE_VERIFY(!replay.submit(updates[7], first - 5ms, first));
            MNE_VERIFY(replay.armByOperator(first, 250ms, 10ms));
            for (int i = 0; i < 16; ++i) {
                const auto& update = updates[7 + i];
                const auto due = first + i * 250ms;
                const auto sent = due + (i % 2) * 2ms;
                const auto last = start + 274 + 25 * i;
                const auto id = static_cast<std::uint64_t>(9 + i);
                const auto& slot = slots[i];
                const auto result = replay.submit(update, slot.decided, slot.submitted, slot.response);
                MNE_VERIFY(result && result->response && !result->presented && !result->measured && !result->estimatedSampleTime());
                const auto& frame = result->frame;
                MNE_COMPARE(result->timing.referenceDomain, "eeg:1");
                MNE_COMPARE(frame.event, id);
                MNE_COMPARE(frame.sample, last);
                MNE_COMPARE(update.data["version"].to_integer(), 8 + i);
                MNE_VERIFY(frame.requested == due && frame.submitted == sent);
                MNE_COMPARE(frame.status, i % 2 ? Status::Late : Status::OnTime);
                const auto* gauge = std::get_if<Gauge>(&frame.visual);
                MNE_VERIFY(gauge && gauge->decided == due - 5ms);
                MNE_VERIFY(std::abs(gauge->level - levels[(i + 1) / 4]) < 1e-12);
                const auto& reply = *result->response;
                MNE_VERIFY(reply.event == id && reply.frame == static_cast<std::uint64_t>(i) && reply.frame_sample == last);
                MNE_VERIFY(reply.code == 42 && reply.sample == last + 2 && reply.captured == due + 20ms);
            }
        }

        ticks += 8 * step;
        replayTime += 2s;
        record();
        ended = true;
        record();
        ended = false;
        const double artifact = std::numeric_limits<double>::quiet_NaN();
        const std::array rejected{BlockView(&artifact, 1, 1, start + 650, 100.0)};
        MNE_VERIFY((*sink)->process(rejected, {}));
        record();
        for (int i = 0; i < 275; i += 25) {
            ticks += step;
            replayTime += 250ms;
            const std::array block{BlockView(eeg.data() + i, 1, 25, start + 700 + i, 100.0)};
            MNE_VERIFY((*sink)->process(block, {}));
            if (i == 0 || i == 250) {
                record(); // Gap, then a clean decision after recalibration.
            }
        }
        const auto faults = log.since(updates.back().sequence);
        MNE_COMPARE(faults.size(), 5U);
        const auto check = [&](const ScanEvent& fault, Status expected, auto age) {
            ScanAlphaReplay replay("eeg:1", "Oz");
            MNE_VERIFY(replay.armByOperator(first, 250ms, 10ms));
            const auto valid = replay.submit(updates[7], first, first);
            MNE_VERIFY(valid && !blank(valid->frame));
            const auto due = first + 250ms;
            const auto rejectedFrame = replay.submit(fault, due - age, due, ScanAlphaReplay::Capture{fault.sequence, due + 1ms, 1, fault.sample});
            MNE_VERIFY(rejectedFrame && blank(rejectedFrame->frame) && !rejectedFrame->response);
            MNE_COMPARE(rejectedFrame->frame.status, expected);
            MNE_COMPARE(rejectedFrame->frame.event, fault.sequence);
            MNE_VERIFY(!replay.submit(faults.back(), first + 500ms, first + 500ms));
            MNE_VERIFY(replay.armByOperator(first + 500ms, 250ms, 10ms));
            const auto resumed = replay.submit(faults.back(), first + 500ms, first + 500ms, ScanAlphaReplay::Capture{fault.sequence, first + 501ms, 1, faults.back().sample});
            MNE_VERIFY(resumed && !blank(resumed->frame) && !resumed->response);
        };
        check(faults[0], Status::Stale, 0ms);
        check(faults[1], Status::Stopped, 0ms);
        check(faults[2], Status::Invalid, 0ms);
        check(faults[3], Status::Gap, 0ms);
        check(updates[8], Status::Stale, 10ms + 1ns);
        check(updates[9], Status::Gap, 0ms);
        auto bad = updates[8];
        bad.data = updates[7].data;
        bad.sample = updates[7].sample;
        check(bad, Status::Stale, 0ms);
        bad = updates[8];
        ++bad.sample;
        check(bad, Status::Invalid, 0ms);
        bad = updates[8];
        bad.data["z_score"] = nullptr;
        check(bad, Status::Invalid, 0ms);
        bad.data["z_score"] = std::numeric_limits<double>::infinity();
        check(bad, Status::Invalid, 0ms);
        bad.data = {};
        bad.sample = -1;
        check(bad, Status::Lost, 0ms);
    }

    void alphaTiming()
    {
        CommandRegistry registry;
        auto command = scan_alpha_replay_command();
        MNE_VERIFY(command.effects == EffectObserve && registry.add(command));
        auto params = command.examples.front();
        const auto example = registry.invoke(command.id, params);
        MNE_VERIFY(example && check_json_schema(*example, command.result).empty());
        MNE_VERIFY((*example)["offline"].to_bool() && (*example)["frames"][0]["level"].to_double() == 0.25);
        MNE_COMPARE((*example)["window_span_ns"].to_integer(), 990000000);
        MNE_COMPARE((*example)["processing_ns"]["p50"].to_integer(), 1000000);
        MNE_COMPARE((*example)["decision_to_submission_ns"]["p50"].to_integer(), 5000000);
        MNE_VERIFY(!example->to_object().contains("filter_delay_ns"));
        MNE_COMPARE((*example)["measurement_minus_trigger_ns"]["count"].to_integer(), 0);
        MNE_VERIFY(!(*example)["measurement_minus_trigger_ns"].to_object().contains("p50"));

        auto slot = params["slots"][0].to_object();
        auto alpha = slot["alpha"].to_object();
        const auto start = first.time_since_epoch().count();
        params["first_ns"] = start;
        params["filter_delay_ns"] = 2345;
        JSONArray slots;
        // Delays 1000..1 ns, deliberately descending. Nearest ranks are 500, 990 and 999 ns.
        for (int i = 0; i < 1000; ++i) {
            const auto sent = start + i * 250000000LL;
            const auto decided = sent - (1000 - i);
            slot["event"] = 9 + i;
            slot["sample"] = 274 + 25 * i;
            alpha["sample"] = 274 + 25 * i;
            alpha["version"] = 8 + i;
            slot["alpha"] = alpha;
            slot["processing_start_ns"] = decided - 22;
            slot["decided_ns"] = decided;
            slot["submitted_ns"] = sent;
            if (i == 998) {
                slot["presented"] = JSONObject{{"domain", "simulation"}, {"ns", sent + 3}};
                slot["measured"] = JSONObject{{"domain", "simulation"}, {"ns", sent + 7}, {"uncertainty_ns", 1.25}};
                slot["trigger"] = JSONObject{{"domain", "probe"}, {"ns", 9}};
            }
            if (i == 999) {
                slot["presented"] = JSONObject{{"domain", "swap"}, {"ns", 18}};
                slot["measured"] = JSONObject{{"domain", "probe"}, {"ns", 8}};
            }
            slots.append(slot);
        }
        params["slots"] = slots;
        const auto report = registry.invoke(command.id, params);
        MNE_VERIFY(report && check_json_schema(*report, command.result).empty());
        const auto& delays = (*report)["decision_to_submission_ns"];
        MNE_COMPARE(delays["count"].to_integer(), 1000);
        MNE_COMPARE(delays["p50"].to_integer(), 500);
        MNE_COMPARE(delays["p99"].to_integer(), 990);
        MNE_COMPARE(delays["p999"].to_integer(), 999);
        MNE_COMPARE((*report)["filter_delay_ns"].to_integer(), 2345);
        MNE_COMPARE((*report)["frames"][998]["measured"]["uncertainty_ns"].to_double(), 1.25);
        MNE_COMPARE((*report)["submission_to_presentation_ns"]["count"].to_integer(), 1);
        MNE_COMPARE((*report)["submission_to_presentation_ns"]["p50"].to_integer(), 3);
        MNE_COMPARE((*report)["presentation_to_measurement_ns"]["count"].to_integer(), 1);
        MNE_COMPARE((*report)["presentation_to_measurement_ns"]["p50"].to_integer(), 4);
        MNE_COMPARE((*report)["measurement_minus_trigger_ns"]["count"].to_integer(), 1);
        MNE_COMPARE((*report)["measurement_minus_trigger_ns"]["p50"].to_integer(), -1);

        params["slots"] = JSONArray{slots[0], slots[0]};
        MNE_VERIFY(!registry.invoke(command.id, params));
        slot = slots[0].to_object();
        slot["measured"] = JSONObject{{"domain", ""}, {"ns", 3}};
        params["slots"] = JSONArray{slot};
        MNE_VERIFY(!registry.invoke(command.id, params));
        slot = slots[0].to_object();
        slot["submitted_ns"] = start + 250000000;
        params["slots"] = JSONArray{slot};
        const auto missed = registry.invoke(command.id, params);
        MNE_VERIFY(missed && check_json_schema(*missed, command.result).empty());
        MNE_VERIFY((*missed)["missed"].to_integer() == 1 && (*missed)["blank"].to_integer() == 1 && (*missed)["frames"][0]["level"].is_null());
        MNE_COMPARE((*missed)["processing_ns"]["count"].to_integer(), 0);
        slot = slots[0].to_object();
        slot["alpha"] = JSONObject{};
        params["slots"] = JSONArray{slot};
        const auto lost = registry.invoke(command.id, params);
        MNE_VERIFY(lost && (*lost)["source_faults"].to_integer() == 1 && (*lost)["frames"][0]["status"].to_string() == "lost");
        params["slots"] = JSONArray{slot, slots[1]};
        MNE_VERIFY(!registry.invoke(command.id, params));
    }

    void triggerMapping()
    {
        constexpr std::uint64_t anchor = 9'007'199'254'740'993ULL;
        const auto direct = scan_trigger_timing({anchor, 3, 5}, true, {}, {}, {}, {});
        MNE_COMPARE(direct.sample, static_cast<std::int64_t>(anchor));
        MNE_COMPARE(direct.duration, 3);
        MNE_COMPARE(std::string(direct.mapping), std::string("reference"));

        // Independent enumeration of the reference sample instants in each half-open interval.
        // Include phase offsets, clipping before reference sample zero and zero-duration markers.
        StreamTimebase from{.domain = 1, .ticksPerSecond = 840, .lock = ClockLockState::PhaseLocked};
        StreamTimebase to = from;
        to.originTick = 3;
        to.sampleAlignment = 4; // An output scheduling alignment must not discard input samples.
        for (const int origin : {-5, 0, 3, 7}) {
            from.originTick = origin;
            for (const std::uint64_t stride : {1U, 3U, 7U}) {
                from.ticksPerSample = stride;
                for (const std::uint64_t period : {1U, 2U, 5U}) {
                    to.ticksPerSample = period;
                    for (std::uint64_t onset = 0; onset < 10; ++onset) {
                        for (std::uint32_t duration = 0; duration < 4; ++duration) {
                            const auto a = origin + static_cast<std::int64_t>(onset * stride);
                            const auto b = a + static_cast<std::int64_t>(duration * stride);
                            const auto mapped = scan_trigger_timing({onset, duration, 1}, false, from, to, {}, {});
                            if (a < 3 && b <= 3) {
                                MNE_COMPARE(mapped.sample, -1);
                                continue;
                            }
                            int before = 0;
                            int inside = 0;
                            for (std::int64_t tick = 3; tick < std::max(a, b); tick += static_cast<std::int64_t>(period)) {
                                if (tick < a) {
                                    ++before;
                                } else {
                                    ++inside;
                                }
                            }
                            MNE_COMPARE(mapped.sample, before);
                            MNE_COMPARE(mapped.duration, inside);
                            MNE_COMPARE(std::string(mapped.mapping), std::string("phase_locked"));
                        }
                    }
                }
            }
        }
        from.ticksPerSample = to.ticksPerSample = 1;
        const auto precise = scan_trigger_timing({anchor, 3, 1}, false, from, to, {}, {});
        MNE_COMPARE(precise.sample, static_cast<std::int64_t>(anchor + 4));
        MNE_COMPARE(precise.duration, 3);
        from.originTick = std::numeric_limits<std::int64_t>::max();
        MNE_COMPARE(scan_trigger_timing({0, 1, 1}, false, from, to, {}, {}).sample, -1);
        from.originTick = 0;
        to.originTick = std::numeric_limits<std::int64_t>::min();
        MNE_COMPARE(scan_trigger_timing({0, 1, 1}, false, from, to, {}, {}).sample, -1);
        from.ticksPerSample = 0;
        MNE_COMPARE(scan_trigger_timing({1, 1, 1}, false, from, to, {}, {}).sample, -1);
        MNE_COMPARE(scan_trigger_timing({anchor, 1, 1}, false, {}, {}, {}, {}).sample, -1);

        // Independent clocks. Arrival at 5 ms, input delay 1 ms. The two edges at
        // 4 and 5 ms straddle two target samples (sample 1 at 2 ms, half rounds later).
        const ClockModel sensor{.sfreq = 1000, .anchorSample = anchor, .anchorHostNs = 5'000'000, .pipelineDelayNs = 1'000'000, .source = ClockSource::Device};
        const ClockModel reference{.sfreq = 500, .anchorSample = 1, .anchorHostNs = 2'000'000, .source = ClockSource::Host};
        const auto estimated = scan_trigger_timing({anchor, 1, 5}, false, {}, {}, sensor, reference);
        MNE_COMPARE(estimated.sample, 2);
        MNE_COMPARE(estimated.duration, 1);
        MNE_COMPARE(std::string(estimated.mapping), std::string("clock_estimate"));
        const auto adjacent = scan_trigger_timing({anchor + 1, 1, 5}, false, {}, {}, sensor, reference);
        MNE_COMPARE(adjacent.sample, estimated.sample + estimated.duration);
        MNE_COMPARE(adjacent.duration, 0);
    }

    void inputClock()
    {
        StreamInfo info;
        info.name = "eeg";
        info.sfreq = 100;
        auto& eeg = info.channels.emplace_back();
        eeg.name = "Oz";
        eeg.kind = StreamChannelKind::Eeg;
        eeg.unit = StreamUnit::Volt;
        auto writer = StreamWriter::create(info);
        MNE_VERIFY(writer);
        const auto snapshot = [&] {
            return scan_input_clock(writer->stream(), "simulation", "amp");
        };
        const auto origin = first.time_since_epoch().count();
        ClockModel clock;
        clock.source = ClockSource::Device;
        clock.sfreq = info.sfreq;
        clock.rateCorrection = 1.0001;
        clock.uncertaintyNs = 37.5;
        clock.anchorHostNs = origin - 100'009'750'000LL;
        clock.pipelineDelayNs = 250'000;
        writer->setClock(clock);
        MNE_VERIFY(!snapshot());
        auto block = writer->beginWrite(10240);
        MNE_VERIFY(block);
        writer->commit(10240);
        const auto input = snapshot();
        MNE_VERIFY(input && (*input)["anchor_host_ns"].to_integer() == clock.anchorHostNs);
        MNE_COMPARE((*input)["committed"].to_integer(), 10240);
        CommandRegistry registry;
        const auto command = scan_alpha_replay_command();
        MNE_VERIFY(registry.add(command));
        auto params = command.examples.front();
        auto slot = params["slots"][0].to_object();
        auto alpha = slot["alpha"].to_object();
        params["first_ns"] = origin;
        alpha["sample"] = 10001;
        slot["alpha"] = alpha;
        slot["sample"] = 10001;
        slot["processing_start_ns"] = origin - 6'000'000;
        slot["decided_ns"] = origin - 5'000'000;
        slot["submitted_ns"] = origin;
        slot["measured"] = JSONObject{{"domain", "simulation"}, {"ns", origin + 12'000'000}};
        const auto run = [&](const JSONObject& model) {
            slot["sample_clock"] = model;
            params["slots"] = JSONArray{slot};
            return registry.invoke(command.id, params);
        };
        // 10001 samples at 100 Hz with +100 ppm drift span exactly 100 s.
        // Subtract 250 us of input pipeline delay from the host arrival.
        const auto report = run(*input);
        MNE_VERIFY2(report, report.error().message);
        MNE_VERIFY(check_json_schema(*report, command.result).empty());
        const auto& row = (*report)["frames"][0];
        MNE_COMPARE(row["estimated_sample_ns"].to_integer(), origin - 10'000'000);
        MNE_COMPARE(row["sample_clock"]["uncertainty_ns"].to_double(), 37.5);
        MNE_COMPARE((*report)["estimated_sample_to_decision_ns"]["p50"].to_integer(), 5'000'000);
        MNE_COMPARE((*report)["estimated_sample_to_measurement_ns"]["p999"].to_integer(), 22'000'000);
        MNE_VERIFY(!row.to_object().contains("estimated_block_arrival_ns"));
        MNE_COMPARE((*report)["estimated_block_arrival_to_decision_ns"]["count"].to_integer(-1), 0);
        // No tail count in the saved summary. The decision sample still has to
        // cross the host boundary before it can enter the meter.
        auto shifted = *input;
        shifted["anchor_host_ns"] = clock.anchorHostNs + 4'750'000;
        MNE_VERIFY(run(shifted));
        shifted["anchor_host_ns"] = clock.anchorHostNs + 4'750'001;
        MNE_VERIFY(!run(shifted));
        auto delayed = alpha;
        delayed["block_tail_samples"] = 1; // One 100 Hz sample cannot arrive in the 5 ms available.
        slot["alpha"] = delayed;
        MNE_VERIFY(!run(*input));
        // Shift the clock 15 ms earlier. The extra sample adds 1/100.01 s,
        // or 9,999,000 ns to the arrival, independently of the nominal span.
        shifted["anchor_host_ns"] = clock.anchorHostNs - 15'000'000;
        const auto drifted = run(shifted);
        MNE_VERIFY(drifted && check_json_schema(*drifted, command.result).empty());
        MNE_COMPARE((*drifted)["frames"][0]["estimated_block_arrival_ns"].to_integer(), origin - 14'751'000);
        MNE_COMPARE((*drifted)["estimated_block_arrival_to_decision_ns"]["p50"].to_integer(), 9'751'000);
        MNE_COMPARE((*drifted)["block_tail_span_ns"]["p50"].to_integer(), 10'000'000);
        delayed["block_tail_samples"] = 0;
        slot["alpha"] = delayed;
        const auto zeroTail = run(*input);
        MNE_VERIFY(zeroTail);
        MNE_COMPARE((*zeroTail)["estimated_block_arrival_to_decision_ns"]["p999"].to_integer(), 4'750'000);
        slot["alpha"] = alpha;
        slot["measured"] = JSONObject{{"domain", "photodiode"}, {"ns", 5}};
        const auto remote = run(*input);
        MNE_VERIFY(remote && (*remote)["estimated_sample_to_measurement_ns"]["count"].to_int() == 0);

        clock.source = ClockSource::Nominal;
        clock.uncertaintyNs = std::numeric_limits<double>::infinity();
        writer->setClock(clock);
        const auto nominal = snapshot();
        MNE_VERIFY(nominal && (*nominal)["uncertainty_ns"].is_null());
        const auto simulated = run(*nominal);
        MNE_VERIFY(simulated && check_json_schema(*simulated, command.result).empty());
        MNE_VERIFY(!(*simulated)["frames"][0].to_object().contains("estimated_sample_ns"));
        MNE_COMPARE((*simulated)["estimated_sample_to_decision_ns"]["count"].to_int(), 0);
        clock.output = true;
        writer->setClock(clock);
        MNE_VERIFY(!snapshot());
        for (const auto& change : {JSONObject{{"host_domain", "other-run"}}, JSONObject{{"sfreq", 200}}, JSONObject{{"committed", 10001}},
                                   JSONObject{{"rate_correction", 0}}, JSONObject{{"anchor_host_ns", origin}}, JSONObject{{"uncertainty_ns", -1}}}) {
            auto bad = *input;
            for (const auto& key : change.keys()) {
                bad[key] = change[key];
            }
            MNE_VERIFY(!run(bad));
        }

        slot["sample_clock"] = *input;
        auto next = slot;
        next["event"] = 10;
        next["sample"] = 10026;
        alpha["sample"] = 10026;
        alpha["version"] = 9;
        next["alpha"] = alpha;
        next["decided_ns"] = origin + 245'000'000;
        next["submitted_ns"] = origin + 250'000'000;
        next["processing_start_ns"] = origin + 244'000'000;
        const auto pair = [&] {
            params["slots"] = JSONArray{slot, next};
            return registry.invoke(command.id, params);
        };
        MNE_VERIFY(pair());
        next.remove("sample_clock");
        const auto missing = pair();
        MNE_VERIFY(missing && (*missing)["estimated_sample_to_decision_ns"]["count"].to_int() == 1);
        for (const auto& change : {JSONObject{{"device", "another"}}, JSONObject{{"stream", "eeg2"}}, JSONObject{{"committed", 10100}},
                                   JSONObject{{"anchor_host_ns", clock.anchorHostNs - 1'000'000'000}}}) {
            auto bad = *input;
            for (const auto& key : change.keys()) {
                bad[key] = change[key];
            }
            next["sample_clock"] = bad;
            MNE_VERIFY(!pair());
        }
    }

    void responseTiming()
    {
        CommandRegistry registry;
        auto command = scan_alpha_replay_command();
        MNE_VERIFY(registry.add(command));
        auto params = command.examples.front();
        auto slot = params["slots"][0].to_object();
        constexpr std::int64_t streamSample = 9007199254740993LL;
        slot["trigger"] = JSONObject{{"domain", "device"}, {"ns", 15}, {"code", 7}, {"stream_sample", streamSample}};
        slot["marker"] = JSONObject{{"domain", "lsl"}, {"ns", 24}, {"label", "alpha"}, {"stream_sample", 1042}};
        slot["measured"] = JSONObject{{"domain", "simulation"}, {"ns", 20000000}};
        JSONObject response{{"event", 9}, {"sample", 275}, {"captured_ns", 15000000}, {"code", 2}, {"uncertainty_ns", 1.25}};
        const auto run = [&] {
            slot["response"] = response;
            params["slots"] = JSONArray{slot};
            return registry.invoke(command.id, params);
        };
        const auto report = run();
        MNE_VERIFY(report && check_json_schema(*report, command.result).empty());
        const auto& row = (*report)["frames"][0];
        MNE_COMPARE(row["trigger"]["stream_sample"].to_integer(), streamSample);
        MNE_COMPARE(row["marker"]["label"].to_string(), "alpha");
        MNE_VERIFY(row["response"] == JSONValue(response));
        MNE_COMPARE((*report)["capture_minus_measurement_ns"]["p50"].to_integer(), -5000000);
        slot["measured"] = JSONObject{{"domain", "diode"}, {"ns", 1}};
        const auto separate = run();
        MNE_VERIFY(separate && (*separate)["capture_minus_measurement_ns"]["count"].to_integer() == 0);
        response["event"] = 10;
        MNE_VERIFY(!run());
        response["event"] = 9;
        response["sample"] = 273;
        MNE_VERIFY(!run());
        response["sample"] = 275;
        response["captured_ns"] = 260000000;
        MNE_VERIFY(!run());
        response["captured_ns"] = 259999999;
        MNE_VERIFY(run());
        response["code"] = 0;
        MNE_VERIFY(!run());
    }

    void evidence()
    {
        CommandRegistry registry;
        auto command = scan_alpha_replay_command();
        MNE_VERIFY(registry.add(command));
        auto params = command.examples.front();
        auto slot = params["slots"][0].to_object();
        constexpr std::int64_t firstSample = 9007199254740993LL;
        JSONObject trigger{{"domain", "diode"}, {"event", 9}, {"stream_sample", firstSample}, {"stream_duration_samples", 5}, {"code", 7}};
        JSONObject marker{{"domain", "diode"}, {"event", 9}, {"stream_sample", firstSample + 1}, {"label", "flash"}};
        slot["measured"] = JSONObject{{"domain", "diode"}, {"ns", 1200}, {"event", 9}};
        slot["requested_uncertainty_ns"] = 2.5;
        slot["submitted_uncertainty_ns"] = 0;
        slot["decided_uncertainty_ns"] = 1.25;
        const auto run = [&] {
            slot["trigger"] = trigger;
            slot["marker"] = marker;
            params["slots"] = JSONArray{slot};
            return registry.invoke(command.id, params);
        };
        const auto report = run();
        MNE_VERIFY(report && check_json_schema(*report, command.result).empty());
        const auto& row = (*report)["frames"][0];
        MNE_VERIFY(row["trigger"] == JSONValue(trigger));
        MNE_VERIFY(row["marker"] == JSONValue(marker));
        MNE_COMPARE(row["trigger"]["stream_sample"].to_integer(), firstSample);
        MNE_COMPARE(row["submitted_uncertainty_ns"].to_integer(-1), 0);
        MNE_COMPARE(row["requested_uncertainty_ns"].to_double(), 2.5);
        MNE_COMPARE(row["decided_uncertainty_ns"].to_double(), 1.25);
        MNE_COMPARE((*report)["measurement_minus_trigger_ns"]["count"].to_integer(-1), 0);
        MNE_COMPARE((*report)["measurement_minus_marker_ns"]["count"].to_integer(-1), 0);
        marker["uncertainty_ns"] = 1;
        MNE_VERIFY(!run());
        marker["ns"] = 1207;
        trigger["ns"] = 1175;
        const auto timed = run();
        MNE_VERIFY(timed && check_json_schema(*timed, command.result).empty());
        MNE_COMPARE((*timed)["measurement_minus_trigger_ns"]["p50"].to_integer(), 25);
        MNE_COMPARE((*timed)["measurement_minus_marker_ns"]["p50"].to_integer(), -7);
        marker["domain"] = "lsl";
        const auto detached = run();
        MNE_VERIFY(detached && (*detached)["measurement_minus_marker_ns"]["count"].to_integer(-1) == 0);
        marker["event"] = 10;
        MNE_VERIFY(!run());
        marker["event"] = 9;
        slot["decided_uncertainty_ns"] = -1;
        MNE_VERIFY(!run());
        slot["decided_uncertainty_ns"] = 0;
        trigger = JSONObject{{"domain", "diode"}, {"ns", 100}, {"stream_duration_samples", 3}};
        MNE_VERIFY(!run());
        trigger = JSONObject{{"domain", "diode"}, {"code", 2}};
        MNE_VERIFY(!run());
    }

    void readerLoss()
    {
        StreamInfo info;
        info.name = "eeg";
        info.sfreq = 100;
        auto& eeg = info.channels.emplace_back();
        eeg.name = "Oz";
        eeg.kind = StreamChannelKind::Eeg;
        eeg.unit = StreamUnit::Volt;
        SampleStreamOptions options;
        options.eventCapacity = 4;
        auto writer = StreamWriter::create(info, options);
        MNE_VERIFY(writer);
        auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
        MNE_VERIFY(reader);
        ScanTriggerStats stats;
        MNE_VERIFY(!stats.update(reader->stats()));
        const auto publish = [&](std::uint64_t begin, std::size_t count) {
            if (!writer->beginWrite(count)) {
                return false;
            }
            for (std::size_t i = 0; i < count; ++i) {
                if (!writer->pushEvent({begin + i, 1, 5}).ok()) {
                    return false;
                }
            }
            writer->commit(count);
            return true;
        };
        // Losing six of ten trigger records does not require losing a single sample.
        MNE_VERIFY(publish(0, 10));
        auto view = reader->acquire(0, 0ns);
        MNE_VERIFY(view && view->events().size() == 4);
        MNE_COMPARE(view->events()[0].sample, std::uint64_t{6});
        MNE_VERIFY(reader->release(*view).ok());
        for (int i = 6; i < 10; ++i) {
            stats.receive({i, 1, "reference"});
        }
        MNE_VERIFY(stats.update(reader->stats()));
        MNE_VERIFY(!stats.update(reader->stats()));
        const auto firstReport = stats.report("source", "eeg");
        MNE_COMPARE(firstReport["events_lost"].to_integer(-1), 6);
        MNE_COMPARE(firstReport["samples_lost"].to_integer(-1), 0);
        MNE_COMPARE(firstReport["events_received"].to_integer(-1), 4);
        MNE_COMPARE(firstReport["next_sample"].to_integer(-1), 10);

        // Wrap the event ring while a view is held. None of its events can be trusted.
        MNE_VERIFY(publish(10, 4));
        auto held = reader->acquire(0, 0ns);
        MNE_VERIFY(held && held->events().size() == 4);
        MNE_VERIFY(publish(14, 4));
        MNE_VERIFY(reader->release(*held).code() == StreamErrorCode::Overrun);
        MNE_VERIFY(stats.update(reader->stats()));
        auto last = reader->acquire(0, 0ns);
        MNE_VERIFY(last && last->events().size() == 4);
        MNE_VERIFY(reader->release(*last).ok());
        for (int i = 0; i < 4; ++i) {
            stats.receive({}); // received on the source but no usable reference clock
        }
        MNE_VERIFY(!stats.update(reader->stats()));
        const auto finalReport = stats.report("source", "eeg");
        MNE_COMPARE(finalReport["events_received"].to_integer(-1), 8);
        MNE_COMPARE(finalReport["events_lost"].to_integer(-1), 10);
        MNE_COMPARE(finalReport["events_unmapped"].to_integer(-1), 4);
        MNE_COMPARE(finalReport["samples_lost"].to_integer(-1), 4);
        MNE_COMPARE(finalReport["overruns"].to_integer(-1), 1);
        MNE_COMPARE(stats.received + stats.reader.eventsLost, writer->stream().stats().events);
    }

    void blockTiming()
    {
        CommandRegistry registry;
        auto command = scan_alpha_replay_command();
        MNE_VERIFY(registry.add(command));
        auto params = command.examples.front();
        auto slot = params["slots"][0].to_object();
        auto alpha = slot["alpha"].to_object();
        const auto run = [&] {
            slot["alpha"] = alpha;
            params["slots"] = JSONArray{slot};
            return registry.invoke(command.id, params);
        };
        const auto missing = run();
        MNE_VERIFY(missing && check_json_schema(*missing, command.result).empty());
        MNE_COMPARE((*missing)["frames"][0]["baseline"].to_string(), "frozen");
        alpha["baseline"] = "sliding";
        const auto sliding = run();
        MNE_VERIFY(sliding && (*sliding)["frames"][0]["baseline"].to_string() == "sliding");
        auto next = slot;
        next["event"] = 10;
        next["sample"] = 299;
        next["decided_ns"] = 255'000'000;
        next["submitted_ns"] = 260'000'000;
        auto switched = alpha;
        switched["sample"] = 299;
        switched["version"] = 9;
        switched["baseline"] = "frozen";
        next["alpha"] = switched;
        params["slots"] = JSONArray{slot, next};
        const auto mixed = registry.invoke(command.id, params);
        MNE_VERIFY(mixed && (*mixed)["frames"][1]["level"].is_null() && (*mixed)["frames"][1]["status"].to_string() == "invalid");
        MNE_COMPARE((*missing)["age_ns"]["count"].to_integer(-1), 0);
        MNE_COMPARE((*missing)["block_to_update_ns"]["count"].to_integer(-1), 0);
        MNE_COMPARE((*missing)["block_tail_span_ns"]["count"].to_integer(-1), 0);
        alpha["block_tail_samples"] = 3;
        alpha["window_span_ns"] = 990'000'000;
        alpha["block_to_update_ns"] = 1250;
        alpha["age_ns"] = 5'000'000;
        const auto live = run();
        MNE_VERIFY(live && check_json_schema(*live, command.result).empty());
        const auto& row = (*live)["frames"][0];
        MNE_COMPARE(row["block_tail_samples"].to_integer(), 3);
        MNE_COMPARE(row["block_tail_span_ns"].to_integer(), 30'000'000);
        MNE_COMPARE((*live)["block_tail_span_ns"]["p50"].to_integer(), 30'000'000);
        MNE_COMPARE((*live)["block_to_update_ns"]["p99"].to_integer(), 1250);
        MNE_COMPARE((*live)["age_ns"]["p999"].to_integer(), 5'000'000);
        MNE_COMPARE((*live)["processing_ns"]["p50"].to_integer(), 1'000'000);
        MNE_COMPARE((*live)["decision_to_submission_ns"]["p50"].to_integer(), 5'000'000);
        alpha["age_ns"] = 10'000'001; // Over budget at query even if the host decision time looks fresh.
        const auto stale = run();
        MNE_VERIFY(stale && (*stale)["frames"][0]["status"].to_string() == "stale");
        MNE_COMPARE((*stale)["frames"][0]["age_ns"].to_integer(), 10'000'001);
        MNE_COMPARE((*stale)["age_ns"]["count"].to_integer(-1), 0);
        MNE_COMPARE((*stale)["block_to_update_ns"]["count"].to_integer(-1), 0);
        params["max_age_ns"] = 2'000'000'000;
        alpha["age_ns"] = 1'000'000'000; // The meter's one-second expiry still applies.
        const auto expired = run();
        MNE_VERIFY(expired && (*expired)["frames"][0]["level"].is_null());
        alpha["age_ns"] = 0;
        alpha["block_to_update_ns"] = 0;
        alpha["block_tail_samples"] = 0;
        const auto zero = run();
        MNE_VERIFY(zero && (*zero)["age_ns"]["count"].to_integer(-1) == 1);
        MNE_COMPARE((*zero)["block_tail_span_ns"]["p50"].to_integer(-1), 0);
        alpha["block_tail_samples"] = std::numeric_limits<std::int64_t>::max();
        MNE_VERIFY(!run());
        alpha["block_tail_samples"] = -1;
        MNE_VERIFY(!run());
        alpha["block_tail_samples"] = 2;
        alpha["window_span_ns"] = 1'000'000'000;
        MNE_VERIFY(!run());
        alpha["window_span_ns"] = 990'000'000;
        alpha["block_to_update_ns"] = 0.25;
        MNE_VERIFY(!run());
    }

    void renderTiming()
    {
        CommandRegistry registry;
        auto command = scan_alpha_replay_command();
        MNE_VERIFY(registry.add(command));
        auto params = command.examples.front();
        auto slot = params["slots"][0].to_object();
        const auto origin = first.time_since_epoch().count();
        params["first_ns"] = origin;
        params["period_ns"] = 100;
        slot["processing_start_ns"] = origin - 44;
        slot["decided_ns"] = origin - 12;
        slot["submitted_ns"] = origin + 2;
        JSONObject render{{"host_domain", "simulation"}, {"event", 9}, {"started_ns", origin + 7}, {"finished_ns", origin + 37}};
        const auto run = [&] {
            slot["render"] = render;
            params["slots"] = JSONArray{slot};
            return registry.invoke(command.id, params);
        };
        const auto unseen = run();
        MNE_VERIFY(unseen && check_json_schema(*unseen, command.result).empty());
        MNE_COMPARE((*unseen)["submission_to_render_ns"]["p50"].to_integer(), 5);
        MNE_COMPARE((*unseen)["render_ns"]["p999"].to_integer(), 30);
        MNE_COMPARE((*unseen)["render_to_presentation_ns"]["count"].to_integer(-1), 0);
        MNE_VERIFY(!(*unseen)["frames"][0].to_object().contains("presented"));
        MNE_VERIFY(!(*unseen)["frames"][0]["render_missed"].to_bool(true));

        slot["presented"] = JSONObject{{"domain", "simulation"}, {"ns", origin + 48}};
        slot["measured"] = JSONObject{{"domain", "simulation"}, {"ns", origin + 53}};
        const auto observed = run();
        MNE_VERIFY(observed && check_json_schema(*observed, command.result).empty());
        MNE_COMPARE((*observed)["render_to_presentation_ns"]["p50"].to_integer(), 11);
        MNE_COMPARE((*observed)["submission_to_presentation_ns"]["p50"].to_integer(), 46);
        MNE_COMPARE((*observed)["presentation_to_measurement_ns"]["p50"].to_integer(), 5);
        render["finished_ns"] = origin + 49;
        MNE_VERIFY(!run());
        slot["presented"] = JSONObject{{"domain", "display"}, {"ns", 40}};
        render["finished_ns"] = origin + 54;
        MNE_VERIFY(!run());
        slot["measured"] = JSONObject{{"domain", "display"}, {"ns", 45}};
        render["finished_ns"] = origin + 100; // Exclusive deadline, independent of the late submission.
        const auto missed = run();
        MNE_VERIFY(missed && check_json_schema(*missed, command.result).empty());
        MNE_VERIFY((*missed)["frames"][0]["render_missed"].to_bool());
        MNE_COMPARE((*missed)["render_missed"].to_integer(), 1);
        MNE_COMPARE((*missed)["missed"].to_integer(-1), 0);
        MNE_COMPARE((*missed)["render_to_presentation_ns"]["count"].to_integer(-1), 0);
        render["started_ns"] = origin + 1;
        MNE_VERIFY(!run());
        render["started_ns"] = origin + 101;
        MNE_VERIFY(!run());
        render["started_ns"] = origin + 99;
        render["event"] = 10;
        MNE_VERIFY(!run());
        render["event"] = 9;
        render["host_domain"] = "gpu";
        MNE_VERIFY(!run());
        render["host_domain"] = "simulation";
        slot["alpha"] = JSONObject{};
        const auto lost = run();
        MNE_VERIFY(lost && (*lost)["render_ns"]["count"].to_integer(-1) == 0);
        MNE_VERIFY(!(*lost)["frames"][0].to_object().contains("render_missed"));
    }

    void chronology()
    {
        using Clock = ScanFrameCorrelation;
        using Reading = Clock::Kind;
        using Grid = ScanFrameSchedule;
        for (const bool measuredFirst : {true, false}) {
            Clock pending(2);
            Grid schedule;
            MNE_VERIFY(schedule.armByOperator(first, 10ms, 8ms));
            ScanEvent entry;
            entry.sequence = 120;
            entry.sample = 450;
            MNE_VERIFY(pending.add(entry, schedule.submit(first, Grid::Source::Ready, {120, 450, Grid::Cue{1}}), {"EEG"}));
            const auto time = first.time_since_epoch();
            if (measuredFirst) {
                MNE_VERIFY(pending.observe(120, Reading::Measured, {"probe", time}));
                MNE_VERIFY(!pending.observe(120, Reading::Presented, {"probe", time + 1ns}));
                MNE_VERIFY(pending.observe(120, Reading::Presented, {"probe", time}));
            } else {
                MNE_VERIFY(pending.observe(120, Reading::Presented, {"probe", time}));
                MNE_VERIFY(!pending.observe(120, Reading::Measured, {"probe", time - 1ns}));
                MNE_VERIFY(pending.observe(120, Reading::Measured, {"probe", time}));
            }
            constexpr auto high = std::numeric_limits<std::uint64_t>::max();
            MNE_VERIFY(!pending.observe(120, Reading::Trigger, {"EEG", {}, {}, StreamEvent{high - 1, 2, 7}}));
            MNE_VERIFY(!pending.observe(120, Reading::Trigger, {"EEG", {}, 5.0, StreamEvent{high - 1, 1, 7}}));
            MNE_VERIFY(pending.observe(120, Reading::Trigger, {"EEG", {}, {}, StreamEvent{high - 1, 1, 7}}));
            const auto paired = pending.takeNext();
            MNE_VERIFY(paired && paired->measured && paired->presented && paired->trigger);
            MNE_VERIFY(paired->measured->time == time && paired->presented->time == time);
            MNE_VERIFY(!pending.takeNext());
            ++entry.sequence;
            ++entry.sample;
            MNE_VERIFY(pending.add(entry, schedule.submit(first + 10ms, Grid::Source::Ready, {121, 451, Grid::Cue{2}}), {"EEG"}));
            MNE_VERIFY(pending.observe(121, Reading::Presented, {"swap", time + 20ms}));
            MNE_VERIFY(pending.observe(121, Reading::Measured, {"photodiode", 100ns}));
        }
    }

    void triggerEvidence()
    {
        constexpr std::uint64_t anchor = 9'007'199'254'740'993ULL;
        const StreamEvent triggerEvent{anchor + 2, 4, -7};
        ClockModel input{.sfreq = 1000, .rateCorrection = 1.25, .uncertaintyNs = 4.5, .anchorSample = anchor, .anchorHostNs = 20'000'000, .pipelineDelayNs = 1'600'000, .source = ClockSource::Device};
        ClockModel reference{.sfreq = 500, .anchorHostNs = 10'000'000, .source = ClockSource::Lsl};
        const auto map = [&] {
            return scan_trigger_timing(triggerEvent, false, {}, {}, input, reference);
        };
        const auto mapping = map();
        // Physical pulse [20, 23.2) ms. Nearest reference samples to both boundaries are 5 and 7.
        MNE_COMPARE(mapping.sample, 5);
        MNE_COMPARE(mapping.duration, 2);
        const auto data = scan_trigger_data(triggerEvent, mapping, "run-1", "task", input, reference);
        MNE_COMPARE(data["source_clock"]["anchor_sample"].to_integer(), static_cast<std::int64_t>(anchor));
        MNE_COMPARE(data["source_clock"]["rate_correction"].to_double(), 1.25);
        MNE_COMPARE(data["source_clock"]["uncertainty_ns"].to_double(), 4.5);
        MNE_COMPARE(data["reference_clock"]["clock_source"].to_string(), "Lsl");
        MNE_VERIFY(data["reference_clock"]["uncertainty_ns"].is_null());
        const auto pulse = data["trigger"].to_object();
        MNE_COMPARE(pulse["domain"].to_string(), "run-1/samples/task");
        MNE_COMPARE(pulse["stream_sample"].to_integer(), static_cast<std::int64_t>(anchor + 2));
        MNE_COMPARE(pulse["stream_duration_samples"].to_integer(), 4);
        MNE_COMPARE(pulse["code"].to_integer(), -7);
        MNE_VERIFY(!pulse.contains("ns") && !pulse.contains("event") && !pulse.contains("uncertainty_ns"));
        CommandRegistry registry;
        auto command = scan_alpha_replay_command();
        MNE_VERIFY(registry.add(command));
        auto params = command.examples.front();
        auto slot = params["slots"][0].to_object();
        slot["trigger"] = pulse;
        params["slots"] = JSONArray{slot};
        const auto report = registry.invoke(command.id, params);
        MNE_VERIFY(report && check_json_schema(*report, command.result).empty());
        MNE_VERIFY((*report)["frames"][0]["trigger"] == JSONValue(pulse));
        MNE_COMPARE((*report)["measurement_minus_trigger_ns"]["count"].to_integer(-1), 0);

        reference.source = ClockSource::Nominal;
        MNE_COMPARE(map().sample, -1);
        reference.source = ClockSource::Host;
        input.source = ClockSource::Nominal;
        MNE_COMPARE(map().sample, -1);
        const auto unmapped = scan_trigger_data(triggerEvent, map(), "run-2", "task", input, reference);
        MNE_COMPARE(unmapped["trigger"]["domain"].to_string(), "run-2/samples/task");
        MNE_COMPARE(unmapped["mapping_error"].to_string(), "no_reference_sample");
        MNE_VERIFY(!unmapped["recovery"].to_string().empty());

        // The source delivers events in order. A reference anchor jumps from
        // 10 to 16 ms. At 500 Hz the next event at 24 ms now maps to sample 4
        // instead of 7, behind sample 5. Keep the stream evidence and withhold
        // its recording position until the reference catches up.
        ScanTriggerStats stats;
        MNE_COMPARE(stats.receive(mapping).sample, 5);
        MNE_COMPARE(stats.receive(mapping).sample, 5);
        auto changed = reference;
        changed.anchorHostNs = 16'000'000;
        auto measured = input;
        measured.source = ClockSource::Device;
        const StreamEvent later{triggerEvent.sample + 5, 1, 8};
        const auto regressed = stats.receive(scan_trigger_timing(later, false, {}, {}, measured, changed));
        MNE_COMPARE(regressed.sample, -1);
        const auto withheld = scan_trigger_data(later, regressed, "run-2", "task", measured, changed);
        MNE_COMPARE(withheld["mapping_error"].to_string(), "clock_discontinuity");
        MNE_VERIFY(!withheld["recovery"].to_string().empty());
        MNE_COMPARE(withheld["sample_mapping"].to_string(), "unmapped");
        MNE_VERIFY(withheld["duration_samples"].is_null() && !withheld.contains("reference_clock"));
        MNE_COMPARE(withheld["trigger"]["stream_sample"].to_integer(), static_cast<std::int64_t>(later.sample));
        MNE_COMPARE(stats.receive(scan_trigger_timing({later.sample + 5, 1, 9}, false, {}, {}, measured, changed)).sample, 6);
        MNE_COMPARE(stats.unmapped, std::uint64_t{1});
        MNE_COMPARE(stats.received, std::uint64_t{4});
        MNE_VERIFY(!unmapped.contains("source_clock") && unmapped["duration_samples"].is_null());
        MNE_COMPARE(scan_trigger_timing(triggerEvent, true, {}, {}, input, reference).sample, static_cast<std::int64_t>(triggerEvent.sample));
        const auto large = scan_trigger_data({std::numeric_limits<std::uint64_t>::max(), 0, 7}, {}, "run-2", "task", input, reference);
        MNE_VERIFY(!large.contains("trigger") && large["stream_sample"].is_null());
    }

    void observationResets()
    {
        CommandRegistry registry;
        auto command = scan_alpha_replay_command();
        MNE_VERIFY(registry.add(command));
        auto params = command.examples.front();
        const auto make = [&](int i) {
            auto slot = command.examples.front()["slots"][0].to_object();
            auto alpha = slot["alpha"].to_object();
            slot["event"] = 9 + i;
            slot["sample"] = 274 + 25 * i;
            alpha["sample"] = 274 + 25 * i;
            alpha["version"] = 8 + i;
            slot["alpha"] = alpha;
            slot["processing_start_ns"] = 4'000'000 + 250'000'000 * i;
            slot["decided_ns"] = 5'000'000 + 250'000'000 * i;
            slot["submitted_ns"] = 10'000'000 + 250'000'000 * i;
            return slot;
        };
        constexpr std::int64_t edge = 9'007'199'254'740'993LL;
        for (const auto* key : {"trigger", "marker", "measured", "presented"}) {
            const bool marker = std::string_view(key) == "marker";
            const bool pulse = marker || std::string_view(key) == "trigger";
            auto one = make(0);
            auto three = make(2);
            JSONObject observation{{"domain", "probe"}, {"ns", edge}};
            if (marker) {
                observation["label"] = "flash";
            }
            if (pulse) {
                observation["stream_sample"] = edge;
            }
            one[key] = observation;
            const auto run = [&] {
                three[key] = observation;
                params["slots"] = JSONArray{one, make(1), three};
                return registry.invoke(command.id, params);
            };
            MNE_VERIFY(run()); // A coarse clock may give two edges the same time.
            observation["ns"] = edge - 1;
            MNE_VERIFY(!run()); // No evidence on slot 2 must not mask a reset.
            observation["ns"] = edge + 1;
            MNE_VERIFY(run());
            if (pulse) {
                observation["stream_sample"] = edge - 1;
                MNE_VERIFY(!run());
            }
            observation["domain"] = "probe-after-reset";
            observation["ns"] = 0;
            MNE_VERIFY(run());
        }
        auto blank = make(0);
        blank["alpha"] = JSONObject{};
        blank["presented"] = JSONObject{{"domain", "swap"}, {"ns", 9}};
        blank["measured"] = JSONObject{{"domain", "swap"}, {"ns", 8}};
        params["slots"] = JSONArray{blank};
        MNE_VERIFY(!registry.invoke(command.id, params));
        blank["measured"] = JSONObject{{"domain", "swap"}, {"ns", 10}};
        params["slots"] = JSONArray{blank};
        const auto lost = registry.invoke(command.id, params);
        MNE_VERIFY(lost && (*lost)["presentation_to_measurement_ns"]["count"].to_integer(-1) == 0);
    }

    void calibrationGrid()
    {
        const auto command = scan_alpha_replay_command();
        auto params = command.examples.front();
        auto slot = params["slots"][0].to_object();
        auto alpha = slot["alpha"].to_object();
        const auto run = [&](int sampleIndex, int version) {
            alpha["sample"] = sampleIndex;
            alpha["version"] = version;
            slot["sample"] = sampleIndex;
            slot["alpha"] = alpha;
            params["slots"] = JSONArray{slot};
            return command.handler(params);
        };
        // At 101 Hz calibration ends on samples 100, 125, 150 and 175.
        // [175,275] still shares sample 175. [200,300] is the first clean split.
        alpha["sfreq"] = 101;
        alpha["window"] = 101;
        for (const auto& bad : {run(275, 8), run(299, 9), run(300, 8)}) {
            MNE_VERIFY(bad && (*bad)["frames"][0]["status"].to_string() == "invalid");
            MNE_VERIFY((*bad)["frames"][0]["level"].is_null());
        }
        const auto ready = run(300, 9);
        MNE_VERIFY(ready && (*ready)["frames"][0]["level"].to_double() == 0.25);
        ScanAlphaReplay replay("sensor", "Oz");
        MNE_VERIFY(replay.armByOperator(first, 250ms, 10ms));
        ScanEvent entry;
        entry.sequence = 9;
        entry.sample = 300;
        entry.data = alpha;
        const auto valid = replay.submit(entry, first, first);
        MNE_VERIFY(valid && valid->frame.status == ScanFrameSchedule::Status::OnTime);
        // Same rounded grid and consecutive samples, but a different acquisition rate.
        entry.sequence = 10;
        entry.sample = 325;
        entry.data["sample"] = 325;
        entry.data["version"] = 10;
        entry.data["sfreq"] = 101.1;
        const auto changed = replay.submit(entry, first + 250ms, first + 250ms);
        MNE_VERIFY(changed && changed->frame.status == ScanFrameSchedule::Status::Invalid);
        MNE_VERIFY(!replay.submit(entry, first + 500ms, first + 500ms));
    }

    void baselineEvidence()
    {
        const auto command = scan_alpha_replay_command();
        auto params = command.examples.front();
        auto slot = params["slots"][0].to_object();
        auto alpha = slot["alpha"].to_object();
        alpha["baseline"] = "sliding";
        alpha["power_v2"] = 4e-12;
        alpha["z_score"] = 1.0;
        const JSONObject original{{"sample", 274}, {"version", 1}, {"reason", "calibration"}, {"mean_v2", 2e-12}, {"sd_v2", 2e-12}, {"window_ends", JSONArray{99, 124, 149, 174}}};
        const auto run = [&](const JSONObject& model) {
            alpha["baseline_model"] = model;
            slot["alpha"] = alpha;
            params["slots"] = JSONArray{slot};
            return command.handler(params);
        };
        const auto valid = run(original);
        MNE_VERIFY(valid && (*valid)["frames"][0]["level"].to_double() == 0.75);
        const auto invalid = [&](std::string_view key, JSONValue value) {
            auto model = original;
            model[key] = std::move(value);
            const auto response = run(model);
            return response && (*response)["frames"][0]["status"].to_string() == "invalid" && (*response)["frames"][0]["level"].is_null();
        };
        MNE_VERIFY(invalid("window_ends", JSONArray{99, 124, 149, 199})); // Overlap with current decision.
        MNE_VERIFY(invalid("window_ends", JSONArray{99, 124, 124, 174}));
        MNE_VERIFY(invalid("window_ends", JSONArray{99, 124, 150, 174}));
        MNE_VERIFY(invalid("sample", 299));
        MNE_VERIFY(invalid("version", 2));
        MNE_VERIFY(invalid("reason", "sliding"));
        MNE_VERIFY(invalid("mean_v2", 1e-12));
        MNE_VERIFY(invalid("sd_v2", 0));
        MNE_VERIFY(invalid("sd_v2", 1e-12));
        alpha["baseline_model"] = original;
        slot["alpha"] = alpha;
        auto next = slot;
        next["event"] = 10;
        next["sample"] = 299;
        next["processing_start_ns"] = 254'000'000;
        next["decided_ns"] = 255'000'000;
        next["submitted_ns"] = 260'000'000;
        alpha["sample"] = 299;
        alpha["version"] = 9;
        const auto second = [&] {
            next["alpha"] = alpha;
            params["slots"] = JSONArray{slot, next};
            const auto response = command.handler(params);
            return response && (*response)["frames"][1]["level"].to_double() == 0.75;
        };
        auto revised = original;
        revised["sample"] = 299;
        revised["version"] = 2;
        revised["reason"] = "sliding";
        revised["window_ends"] = JSONArray{124, 149, 174, 199};
        alpha["baseline_model"] = revised;
        MNE_VERIFY(second());
        revised["version"] = 1;
        revised["reason"] = "calibration";
        alpha["baseline_model"] = revised;
        MNE_VERIFY(!second()); // A changed population cannot reuse version 1.
        alpha.remove("baseline_model");
        MNE_VERIFY(!second());
    }

    void lslMarkers()
    {
        using Grid = ScanFrameSchedule;
        ScanFrameCorrelation pending(2);
        Grid schedule;
        MNE_VERIFY(schedule.armByOperator(first, 10ms, 8ms));
        ScanEvent entry;
        entry.sequence = 9'007'199'254'740'992ULL;
        entry.sample = 750;
        MNE_VERIFY(pending.add(entry, schedule.submit(first, Grid::Source::Ready, {entry.sequence, 750, Grid::Cue{1}}), {"EEG"}));
        ++entry.sequence;
        entry.sample = 760;
        MNE_VERIFY(pending.add(entry, schedule.submit(first + 10ms, Grid::Source::Ready, {entry.sequence, 760, Grid::Cue{1}}), {"EEG"}));
        // These IDs alias if converted to double. Repeated timestamps are legal.
        const std::array later{std::string("9007199254740993"), std::string("cue:right")};
        const std::array earlier{std::string("9007199254740992"), std::string("cue:left")};
        constexpr double seconds = 0x1p25 + 3 * 0x1p-27;
        for (const auto* malformed : {"", "0", "9007199254740993.0", "9007199254740993x", " 9007199254740993", "18446744073709551616"}) {
            const std::array bad{std::string(malformed), later[1]};
            MNE_VERIFY(!pending.observeLslMarker(bad, seconds, "remote"));
        }
        MNE_VERIFY(!pending.observeLslMarker({}, seconds, "remote"));
        MNE_VERIFY(!pending.observeLslMarker(later, seconds, ""));
        MNE_VERIFY(!pending.observeLslMarker(later, seconds, "remote", -0.5));
        for (double invalid : {-1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 9223372036.9}) {
            MNE_VERIFY(!pending.observeLslMarker(later, invalid, "remote"));
        }
        MNE_VERIFY(pending.observeLslMarker(later, seconds, "remote", 7.5));
        MNE_VERIFY(!pending.observeLslMarker(later, seconds, "remote", 0.0));
        MNE_VERIFY(pending.observeLslMarker(earlier, seconds, "remote"));
        const auto one = pending.takeNext();
        const auto two = pending.takeNext();
        MNE_VERIFY(one && one->marker && two && two->marker);
        MNE_COMPARE(one->marker->label, "cue:left");
        MNE_COMPARE(two->marker->label, "cue:right");
        MNE_VERIFY(one->marker->domain == "remote" && two->marker->domain == "remote");
        MNE_VERIFY(!one->marker->uncertaintyNs && two->marker->uncertaintyNs == 7.5);
        // 3 / 2^27 seconds rounds to 22 ns, before adding whole seconds.
        MNE_VERIFY(one->marker->time == 33'554'432'000'000'022ns && two->marker->time == one->marker->time);
        MNE_VERIFY(!pending.observeLslMarker(earlier, seconds, "remote"));
    }

    void lslMarkerReplay()
    {
        CommandRegistry registry;
        auto command = scan_alpha_replay_command();
        MNE_VERIFY(registry.add(command));
        auto params = command.examples.front();
        auto one = params["slots"][0].to_object();
        auto two = one;
        // Two adjacent IDs above 2^53 can compare equal after a double conversion.
        constexpr std::int64_t id = 9'007'199'254'740'995LL;
        one["event"] = id;
        two["event"] = id + 1;
        one["measured"] = JSONObject{{"domain", "probe"}, {"ns", 1'024'124'999'975LL}};
        two["measured"] = JSONObject{{"domain", "probe"}, {"ns", 1'024'375'000'045LL}};
        auto alpha = two["alpha"].to_object();
        alpha["sample"] = 299;
        alpha["version"] = 9;
        two["alpha"] = alpha;
        two["sample"] = 299;
        two["processing_start_ns"] = 254'000'000;
        two["decided_ns"] = 255'000'000;
        two["submitted_ns"] = 260'000'000;
        const JSONObject a{{"domain", "probe"}, {"timestamp_s", 1024.125}, {"fields", JSONArray{"9007199254740995", "cue:left"}}};
        const JSONObject b{{"domain", "probe"}, {"timestamp_s", 1024.375}, {"fields", JSONArray{"9007199254740996", "cue:right"}}, {"uncertainty_ns", 1.5}};
        const auto run = [&](const JSONObject& late) {
            params["slots"] = JSONArray{one, two};
            params["lsl_markers"] = JSONArray{late, a};
            return registry.invoke(command.id, params);
        };
        const auto result = run(b);
        MNE_VERIFY(result && check_json_schema(*result, command.result).empty());
        const auto& frames = (*result)["frames"];
        MNE_COMPARE(frames[0]["marker"]["event"].to_integer(), id);
        MNE_COMPARE(frames[1]["marker"]["event"].to_integer(), id + 1);
        MNE_COMPARE(frames[0]["marker"]["label"].to_std_string(), "cue:left");
        MNE_COMPARE(frames[1]["marker"]["label"].to_std_string(), "cue:right");
        MNE_VERIFY(frames[0]["marker"]["uncertainty_ns"].is_undefined());
        MNE_COMPARE(frames[1]["marker"]["uncertainty_ns"].to_double(), 1.5);
        MNE_COMPARE((*result)["measurement_minus_marker_ns"]["p50"].to_integer(), -25);
        MNE_COMPARE((*result)["measurement_minus_marker_ns"]["p99"].to_integer(), 45);
        auto edited = b;
        edited["timestamp_s"] = 0.125;
        MNE_VERIFY(!run(edited));
        edited["domain"] = "reset";
        const auto reset = run(edited);
        MNE_VERIFY(reset && (*reset)["measurement_minus_marker_ns"]["count"].to_integer() == 1);
        for (const auto& fields : {JSONArray{"09007199254740995", "duplicate"}, JSONArray{"1", "unknown"}, JSONArray{"9223372036854775808", "overflow"}, JSONArray{"9007199254740996", ""}, JSONArray{"9007199254740996"}, JSONArray{id + 1, "numeric"}}) {
            edited["fields"] = fields;
            MNE_VERIFY(!run(edited));
        }
        two["marker"] = JSONObject{{"domain", "probe"}, {"ns", 100}, {"label", "duplicate"}};
        MNE_VERIFY(!run(b));
    }

    void loggedTriggers()
    {
        CommandRegistry registry;
        auto command = scan_alpha_replay_command();
        MNE_VERIFY(registry.add(command));
        auto params = command.examples.front();
        auto firstSlot = params["slots"][0].to_object();
        auto secondSlot = firstSlot;
        secondSlot["event"] = 10;
        secondSlot["sample"] = 299;
        auto alpha = secondSlot["alpha"].to_object();
        alpha["version"] = 9;
        alpha["sample"] = 299;
        secondSlot["alpha"] = alpha;
        secondSlot["processing_start_ns"] = 254'000'000;
        secondSlot["decided_ns"] = 255'000'000;
        secondSlot["submitted_ns"] = 260'000'000;
        constexpr std::int64_t anchor = 9'007'199'254'740'995LL;
        const auto record = [](std::uint64_t position, std::uint64_t sequence) {
            const StreamEvent pulse{position, 2, -7};
            ScanEvent entry;
            entry.sequence = sequence;
            entry.kind = "trigger";
            entry.data = scan_trigger_data(pulse, {}, "simulation", "task", {}, {});
            return entry.to_json();
        };
        auto a = record(anchor, anchor + 2);
        auto b = record(anchor + 1, anchor + 3);
        const auto run = [&](const JSONObject& late, int frameId = 10) {
            params["slots"] = JSONArray{firstSlot, secondSlot};
            params["trigger_log"] = JSONArray{JSONObject{{"event", frameId}, {"record", late}}, JSONObject{{"event", 9}, {"record", a}}};
            return registry.invoke(command.id, params);
        };
        const auto result = run(b);
        MNE_VERIFY(result && check_json_schema(*result, command.result).empty());
        const auto& frames = (*result)["frames"];
        for (int i = 0; i < 2; ++i) {
            const auto& row = frames[i];
            MNE_COMPARE(row["trigger_sequence"].to_integer(), anchor + 2 + i);
            MNE_COMPARE(row["trigger"]["stream_sample"].to_integer(), anchor + i);
            MNE_COMPARE(row["trigger"]["stream_duration_samples"].to_integer(), 2);
            MNE_COMPARE(row["trigger"]["code"].to_integer(), -7);
            MNE_VERIFY(row["trigger"]["ns"].is_undefined());
        }
        MNE_COMPARE((*result)["measurement_minus_trigger_ns"]["count"].to_integer(-1), 0);
        MNE_VERIFY(!run(a));
        MNE_VERIFY(!run(b, 9));
        MNE_VERIFY(!run(b, 11));
        auto edited = b;
        edited["kind"] = "marker";
        MNE_VERIFY(!run(edited));
        for (const auto* key : {"host_domain", "source", "stream_sample", "stream_duration_samples", "code"}) {
            edited = b;
            auto data = b["data"].to_object();
            if (data[key].is_integer()) {
                data[key] = data[key].to_integer() - 1;
            } else {
                data[key] = "another";
            }
            edited["data"] = data;
            MNE_VERIFY(!run(edited));
        }
        secondSlot["trigger"] = b["data"]["trigger"];
        MNE_VERIFY(!run(b));
    }

    void operatorAndStop()
    {
        Schedule schedule;
        MNE_VERIFY(blank(schedule.submit(first, Source::Ready, cue)));
        MNE_VERIFY(!schedule.armByOperator(first, 0ns, 1ms));
        MNE_VERIFY(!schedule.armByOperator(first, 1ms, 0ns));
        MNE_VERIFY(!schedule.armByOperator(Schedule::Time::max(), 1ms, 1ms));
        MNE_VERIFY(schedule.armByOperator(first, 10ms, 10ms));
        MNE_VERIFY(blank(schedule.submit(first - 1ns, Source::Ready, cue)));
        MNE_VERIFY(schedule.armByOperator(first, 10ms, 10ms));
        MNE_VERIFY(!blank(schedule.submit(first, Source::Ready, cue)));
        const auto stopped = schedule.stop(first + 1ms);
        MNE_COMPARE(stopped.status, Status::Stopped);
        MNE_VERIFY(blank(stopped));
        MNE_VERIFY(!stopped.requested);
        MNE_COMPARE(stopped.submitted, first + 1ms);
        MNE_VERIFY(!schedule.captureResponse(first + 2ms, 1, sample));
        MNE_VERIFY(blank(schedule.submit(first + 10ms, Source::Ready, cue)));
    }
};

MNE_TEST_MAIN(TestScanFrames, MNE_TEST(replay), MNE_TEST(responses), MNE_TEST(correlateOnce), MNE_TEST(sampleClockDiscontinuity), MNE_TEST(invalidEvidence), MNE_TEST(faultsBlankUntilRearmed), MNE_TEST(motorImagery), MNE_TEST(alphaGauge), MNE_TEST(alphaTiming), MNE_TEST(triggerMapping), MNE_TEST(inputClock), MNE_TEST(responseTiming), MNE_TEST(evidence), MNE_TEST(readerLoss), MNE_TEST(blockTiming), MNE_TEST(renderTiming), MNE_TEST(chronology), MNE_TEST(triggerEvidence), MNE_TEST(observationResets), MNE_TEST(calibrationGrid), MNE_TEST(baselineEvidence), MNE_TEST(lslMarkers), MNE_TEST(lslMarkerReplay), MNE_TEST(loggedTriggers), MNE_TEST(operatorAndStop))
