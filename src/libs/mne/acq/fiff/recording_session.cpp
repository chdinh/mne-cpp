//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     recording_session.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    RecordingSession: one BIDS StreamRecorder per modality, the events mapped onto every stream's samples.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "recording_session.h"
#include <mne/acq/clock_model.h>
#include <mne/acq/stream_info.h>
#include <mne/acq/stream_timebase.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE LOCAL
//=============================================================================================================

namespace
{

/** The BIDS datatype and file extension of a stream's modality (D69). */
std::pair<std::string, std::string> modality_of(const StreamInfo& info, SessionEegFormat eeg)
{
    std::size_t meg = 0;
    std::size_t nirs = 0;
    for (const StreamChannelInfo& c : info.channels) {
        meg += c.kind == StreamChannelKind::Meg || c.kind == StreamChannelKind::Opm ? 1U : 0U;
        nirs += c.kind == StreamChannelKind::Fnirs ? 1U : 0U;
    }
    if (meg > 0) {
        return {"meg", ".fif"};
    }
    if (nirs > 0 && nirs * 2 >= info.channels.size()) {
        return {"nirs", ".snirf"};
    }
    switch (eeg) {
        case SessionEegFormat::BrainVision:
            return {"eeg", ".vhdr"};
        case SessionEegFormat::EDF:
            return {"eeg", ".edf"};
        case SessionEegFormat::BDF:
            return {"eeg", ".bdf"};
        case SessionEegFormat::FIFF:
            break;
    }
    return {"meg", ".fif"}; // BIDS stores FIFF under meg, whatever the channel types
}

/** UTC sample zero of a phase-locked domain before the individual recorders start. */
struct DomainOrigin
{
    StreamTimebase base;
    std::int64_t utcNs = 0;
    bool anchored = false;
};

/** A session opened before acquisition must not turn file-opening delays into offsets between modalities. */
StreamExpected<std::vector<std::optional<std::int64_t>>> session_origins(std::span<const SampleStream> streams)
{
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::map<std::uint64_t, DomainOrigin> domains;
    std::vector<StreamTimebase> pending(streams.size());
    const auto add = [](std::int64_t a, std::int64_t b) -> std::optional<std::int64_t> {
        if ((b > 0 && a > std::numeric_limits<std::int64_t>::max() - b) || (b < 0 && a < std::numeric_limits<std::int64_t>::min() - b)) {
            return {};
        }
        return a + b;
    };
    for (std::size_t i = 0; i < streams.size(); ++i) {
        const auto tb = streams[i].timebase();
        if (!tb.domain || tb.lock != ClockLockState::PhaseLocked || streams[i].info()->replayFirstSample) {
            continue;
        }
        auto& origin = domains.try_emplace(tb.domain, DomainOrigin{tb, now}).first->second;
        if (!tb.ticksPerSecond || !tb.ticksPerSample || tb.ticksPerSecond != origin.base.ticksPerSecond) {
            return StreamError(StreamErrorCode::InvalidParameter, "inconsistent tick rates in a phase-locked recording domain");
        }
        const auto clock = streams[i].clock();
        if (clock.sfreq > 0.0 && (clock.anchorHostNs || clock.utcOffsetNs)) {
            // A device's own physical time always takes precedence. A known UTC
            // anchor can also date any peer whose ring does not have one yet.
            if (!origin.anchored && clock.utcOffsetNs) {
                const auto stamp = add(clock.physicalNs(0), clock.utcOffsetNs);
                if (!stamp) {
                    return StreamError(StreamErrorCode::InvalidParameter, "recording clock exceeds the UTC range");
                }
                origin = {tb, *stamp, true};
            }
        } else if (streams[i].stats().committed == 0) {
            pending[i] = tb;
        }
    }
    std::vector<std::optional<std::int64_t>> result(streams.size());
    for (std::size_t i = 0; i < pending.size(); ++i) {
        const auto& tb = pending[i];
        if (!tb.domain) {
            continue;
        }
        const auto& origin = domains.at(tb.domain);
        // Subtract as integers before scaling. Large absolute device ticks can differ by one.
        const auto [low, high] = std::minmax(tb.originTick, origin.base.originTick);
        const auto ticks = static_cast<std::uint64_t>(high) - static_cast<std::uint64_t>(low);
        const auto seconds = ticks / tb.ticksPerSecond;
        if (seconds <= std::numeric_limits<std::uint32_t>::max()) {
            const auto fraction = std::llround(1e9 * static_cast<double>(ticks % tb.ticksPerSecond) / static_cast<double>(tb.ticksPerSecond));
            const auto offset = static_cast<std::int64_t>(seconds) * 1'000'000'000 + fraction;
            result[i] = add(origin.utcNs, tb.originTick < origin.base.originTick ? -offset : offset);
        }
        if (!result[i]) {
            return StreamError(StreamErrorCode::InvalidParameter, "phase-locked recording offset exceeds the UTC range");
        }
    }
    return result;
}

} // namespace

//=============================================================================================================
// DEFINE PRIVATE IMPLEMENTATION
//=============================================================================================================

struct RecordingSession::Impl
{
    std::vector<SampleStream> streams;
    std::vector<StreamRecorder> recorders;
    std::vector<std::string> datatypes;
    std::size_t eventStream = 0;
    std::atomic<bool> stopped{false};

    /** Map both boundaries with one clock snapshot, including instantaneous events. */
    StreamExpected<SampleRange> mapEvent(std::size_t to, const RecorderEvent& event) const
    {
        if (event.duration > std::numeric_limits<std::uint64_t>::max() - event.sample) {
            return StreamErrorCode::InvalidParameter;
        }
        const auto end = event.sample + event.duration;
        const auto& from = streams[eventStream];
        const auto a = from.timebase();
        const auto b = streams[to].timebase();
        if (a.domain && a.domain == b.domain && a.lock == ClockLockState::PhaseLocked && b.lock == ClockLockState::PhaseLocked) {
            // Every acquired input sample counts. The device's output pulse
            // scheduling alignment has no bearing on the event's onset.
            return map_range_exact(a, b, event.sample, end);
        }
        const auto source = from.clock();
        const auto target = streams[to].clock();
        return SampleRange{map_sample(source, target, event.sample), map_sample(source, target, end)};
    }
};

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

StreamExpected<RecordingSession> RecordingSession::start(std::span<const SampleStream> streams, const BIDSPath& bids,
                                                         const RecordingSessionOptions& options)
{
    if (streams.empty()) {
        return StreamError(StreamErrorCode::InvalidParameter, "a session records at least one stream");
    }
    if (options.eventStream >= streams.size()) {
        return StreamError(StreamErrorCode::InvalidParameter, "the event stream is not a stream of the session");
    }
    auto impl = std::make_unique<Impl>();
    impl->eventStream = options.eventStream;
    std::set<std::string> taken;
    std::vector<std::string> extensions;
    for (std::size_t i = 0; i < streams.size(); ++i) {
        const auto info = streams[i].info();
        if (!info) {
            return StreamError(StreamErrorCode::InvalidState, "the stream has no description");
        }
        auto [datatype, extension] = modality_of(*info, options.eeg);
        if (!taken.insert(datatype).second) {
            return StreamError(StreamErrorCode::InvalidParameter, "two streams of the session are stored as " + datatype);
        }
        impl->datatypes.push_back(datatype);
        extensions.push_back(extension);
    }
    const auto origins = session_origins(streams);
    if (!origins) {
        return origins.error();
    }
    // Take one snapshot even if a device updates its labels while the files open.
    const auto eventInfo = streams[options.eventStream].info();
    for (std::size_t i = 0; i < streams.size(); ++i) {
        const auto& extension = extensions[i];
        BIDSPath path = bids;
        path.set_extension(extension);
        StreamRecorderOptions recorder;
        recorder.bufferSamples = options.bufferSamples;
        recorder.gating = options.gating;
        recorder.directIo = options.directIo;
        recorder.thread = options.thread;
        recorder.datasetName = options.datasetName;
        if (i < options.impedanceOhms.size()) {
            recorder.impedanceOhms = options.impedanceOhms[i];
        }
        if (i < options.badChannels.size()) {
            recorder.badChannels = options.badChannels[i];
        }
        recorder.stimChannel = extension == ".fif"; // MNE's convention for FIFF
        if (extension == ".fif") {
            recorder.dig = options.dig;
            recorder.devHeadT = options.devHeadT;
        }
        if (i < options.channelDig.size() && options.channelDig[i] && extension == ".vhdr") {
            recorder.dig = options.channelDig[i];
        }
        recorder.streamEvents = i == options.eventStream;
        recorder.closeAtEndOfStream = false; // the events of the event stream come at stop()
        if (i < options.devices.size()) {
            recorder.device = options.devices[i];
        }
        auto started = StreamRecorder::startBids(streams[i], path, recorder, eventInfo, (*origins)[i]);
        if (!started) {
            return started.error(); // the recorders started so far stop in their destructors
        }
        impl->streams.push_back(streams[i]);
        impl->recorders.push_back(std::move(*started));
    }
    return RecordingSession(std::move(impl));
}

//=============================================================================================================

RecordingSession::RecordingSession() noexcept = default;

//=============================================================================================================

RecordingSession::RecordingSession(std::unique_ptr<Impl> impl) noexcept
: m_pImpl(std::move(impl))
{
}

//=============================================================================================================

RecordingSession::~RecordingSession()
{
    stop();
}

//=============================================================================================================

RecordingSession::RecordingSession(RecordingSession&& other) noexcept = default;

//=============================================================================================================

RecordingSession& RecordingSession::operator=(RecordingSession&& other) noexcept
{
    if (this != &other) {
        stop();
        m_pImpl = std::move(other.m_pImpl);
    }
    return *this;
}

//=============================================================================================================

bool RecordingSession::isRecording() const noexcept
{
    return m_pImpl && !m_pImpl->stopped;
}

//=============================================================================================================

StreamError RecordingSession::stop()
{
    if (!m_pImpl || m_pImpl->stopped.exchange(true)) {
        return {};
    }
    Impl& d = *m_pImpl;
    // The event stream first: then its events are complete.
    StreamError error = d.recorders[d.eventStream].stop();
    const std::vector<RecorderEvent> events = d.recorders[d.eventStream].events();
    for (std::size_t i = 0; i < d.recorders.size(); ++i) {
        if (i == d.eventStream) {
            continue;
        }
        StreamRecorder& recorder = d.recorders[i];
        for (const RecorderEvent& e : events) {
            const auto range = d.mapEvent(i, e);
            if (!range) {
                if (error.ok()) {
                    error = range.error();
                }
                continue;
            }
            const auto mapped = recorder.queueEvent({range->first, range->end - range->first, e.code, e.description, e.text, e.extras});
            if (!mapped.ok() && error.ok()) {
                error = mapped;
            }
        }
        if (StreamError e = recorder.stop(); !e.ok() && error.ok()) {
            error = e;
        }
    }
    return error;
}

//=============================================================================================================

StreamError RecordingSession::annotate(std::uint64_t sample, std::uint64_t duration, std::string description, Annotation::Extras extras)
{
    if (!m_pImpl || m_pImpl->stopped) {
        return StreamError(StreamErrorCode::InvalidState, "the session does not record");
    }
    return m_pImpl->recorders[m_pImpl->eventStream].annotate(sample, duration, std::move(description), std::move(extras));
}

//=============================================================================================================

std::vector<SessionModality> RecordingSession::modalities() const
{
    std::vector<SessionModality> out;
    if (!m_pImpl) {
        return out;
    }
    for (std::size_t i = 0; i < m_pImpl->recorders.size(); ++i) {
        const auto files = m_pImpl->recorders[i].files();
        out.push_back({m_pImpl->datatypes[i], files.empty() ? std::filesystem::path() : files.front(), m_pImpl->recorders[i].stats()});
    }
    return out;
}

//=============================================================================================================

const StreamRecorder& RecordingSession::recorder(std::size_t index) const
{
    return m_pImpl->recorders.at(index);
}
