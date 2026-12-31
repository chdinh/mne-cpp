//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_alpha.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Publish the causal EEG alpha estimate through Scan's existing observation commands.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_alpha.h"
#include "scan_alpha_replay.h"
#include <mne/core/core.h>
#include <mne/dsp/alpha_feedback_p.h>
#include <mne/engine/engine.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace mne;

namespace
{

using Alpha = mne::detail::AlphaFeedback;

std::optional<Alpha::Baseline> parse_baseline(std::string_view name)
{
    if (name == "frozen") {
        return Alpha::Baseline::Frozen;
    }
    if (name == "sliding") {
        return Alpha::Baseline::Sliding;
    }
    return std::nullopt;
}

constexpr int history = 4;

Alpha make_meter(double rate, int window, Alpha::Baseline baseline)
{
    return Alpha(rate, window, window / 4, history, 100e-6, baseline);
}

struct MeterUpdate
{
    Alpha::Update update{-1, Alpha::Status::Gap};
    std::array<std::int64_t, history> ends{};
    Alpha::Reference reference{};
};

MeterUpdate snapshot(const Alpha& meter, const Alpha::Update& update) noexcept MNE_NONBLOCKING
{
    MeterUpdate current{update};
    if (update.status == Alpha::Status::Feedback || update.status == Alpha::Status::ZeroVariance) {
        current.reference = meter.reference(current.ends);
    }
    return current;
}

void describe_update(JSONObject& result, const MeterUpdate& current)
{
    const auto& update = current.update;
    if (const auto& model = current.reference; model.version) {
        JSONArray ends;
        for (auto sample : current.ends) {
            ends.append(sample);
        }
        result.insert("baseline_model", JSONObject{{"version", model.version}, {"sample", model.sample}, {"reason", model.version == 1 ? "calibration" : "sliding"}, {"window_ends", std::move(ends)}, {"mean_v2", model.mean}, {"sd_v2", model.deviation}});
    }
    if (update.status == Alpha::Status::Gap) {
        result.insert("status", "gap");
    } else if (update.status == Alpha::Status::Rejected) {
        result.insert("status", "rejected");
    } else {
        result.insert("power_v2", update.power);
        if (update.zScore) {
            result.insert("status", "feedback");
            result.insert("z_score", *update.zScore);
        } else {
            result.insert("status", update.status == Alpha::Status::ZeroVariance ? "zero_variance" : "calibrating");
        }
    }
}

/** @brief An observation only: no signal output or participant display. @since 3.0.0 */
class ScanAlpha final : public Node
{
public:
    ScanAlpha(std::string channel, Alpha::Baseline baseline, const std::atomic<bool>& runEnded, ScanAlphaTicks ticks)
    : m_channel(std::move(channel))
    , m_baseline(baseline)
    , m_runEnded(runEnded)
    , m_ticks(ticks)
    {
    }

    NodeSpec spec() const override
    {
        return {.type = "alpha_feedback", .inputs = {"in"}, .outputs = {}};
    }

    EngineExpected<std::vector<SignalInfo>> prepare(std::span<const SignalInfo> inputs, Eigen::Index max_samples) override
    {
        reset();
        m_kernel.reset();
        if (inputs.size() != 1 || !inputs.front().info || max_samples < 1) {
            return engine_error(EngineErrorCode::ShapeMismatch, "alpha_feedback needs one input with EEG channel information");
        }
        const SignalInfo& signal = inputs.front();
        const auto& channels = signal.info->chs;
        if (std::ssize(channels) != signal.channels || m_channel.empty() || std::ranges::count(channels, m_channel, &ChannelInfo::ch_name) != 1) {
            return engine_error(EngineErrorCode::InvalidParameter, "alpha_feedback needs a unique channel name");
        }
        const auto pick = std::ranges::find(channels, m_channel, &ChannelInfo::ch_name);
        if (pick->kind != FIFFV_EEG_CH || pick->unit != FIFF_UNIT_V || has_channel(signal.info->bads, m_channel)) {
            return engine_error(EngineErrorCode::InvalidParameter, "alpha_feedback needs a good EEG channel in volts");
        }
        if (!std::isfinite(signal.sfreq) || signal.sfreq <= 26.0 || signal.sfreq > 100000.0) {
            return engine_error(EngineErrorCode::InvalidParameter, "alpha_feedback needs a sampling rate above 26 Hz and at most 100 kHz");
        }
        m_iPick = pick - channels.begin();
        m_iChannels = signal.channels;
        m_dRate = signal.sfreq;
        m_iWindow = static_cast<int>(std::lround(m_dRate));
        m_samples.resize(static_cast<std::size_t>(max_samples));
        m_kernel.emplace(make_meter(m_dRate, m_iWindow, m_baseline));
        return std::vector<SignalInfo>{};
    }

    BlockResult process(std::span<const BlockView> inputs, std::span<const BlockWriteView>) noexcept MNE_NONBLOCKING override
    {
        if (!m_kernel) {
            return std::unexpected(EngineErrorCode::NotPrepared);
        }
        if (inputs.size() != 1 || inputs.front().channels() != m_iChannels || inputs.front().sfreq() != m_dRate ||
            inputs.front().samples() < 1 || inputs.front().samples() > std::ssize(m_samples) || !inputs.front().data().data()) {
            reset();
            return std::unexpected(EngineErrorCode::ShapeMismatch);
        }
        const BlockView& block = inputs.front();
        if (block.first_sample() > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max() - (block.samples() - 1))) {
            reset();
            return std::unexpected(EngineErrorCode::InvalidParameter);
        }
        const auto started = m_ticks();
        const auto last = static_cast<std::int64_t>(block.first_sample()) + (block.samples() - 1);
        const double* data = block.data().data();
        for (Eigen::Index i = 0; i < block.samples(); ++i) {
            m_samples[static_cast<std::size_t>(i)] = data[i * m_iChannels + m_iPick];
        }
        m_kernel->process(static_cast<std::int64_t>(block.first_sample()), std::span(m_samples.data(), static_cast<std::size_t>(block.samples())),
                          [this, started, last](Alpha::Update update) noexcept {
                              m_latest.back() = {snapshot(*m_kernel, update), started, last - update.sample};
                              m_latest.publish(m_ticks());
                          });
        return {};
    }

    void reset() noexcept MNE_NONBLOCKING override
    {
        if (m_kernel) {
            m_kernel->reset();
        }
        if (m_latest.version() != 0) {
            m_latest.back() = {};
            m_latest.publish();
        }
    }

    std::vector<PublishedResultInfo> published_results() const override
    {
        return {{.name = "alpha", .kind = ResultKind::Other, .description = "EEG alpha power in V² and baseline z-score at the last sample of the window."}};
    }

    EngineExpected<JSONObject> result_summary(std::string_view name) const override
    {
        if (name != "alpha") {
            return engine_error(EngineErrorCode::UnknownData, "alpha_feedback publishes only alpha");
        }
        Publication publication;
        std::uint64_t written = 0;
        const auto version = m_latest.read(publication, &written);
        const auto& update = publication.current.update;
        JSONObject result{{"name", "alpha"}, {"kind", "other"}, {"version", version}, {"sample", update.sample}, {"channel", m_channel}, {"sfreq", m_dRate}, {"window", m_iWindow}, {"hop", m_iWindow / 4}, {"status", "waiting"}, {"power_v2", nullptr}, {"z_score", nullptr}};
        result.insert("baseline", m_baseline == Alpha::Baseline::Frozen ? "frozen" : "sliding");
        if (update.sample < 0) {
            return result;
        }
        const auto now = m_ticks();
        result.insert("block_tail_samples", publication.tail);
        result.insert("window_span_ns", static_cast<std::int64_t>(std::llround((m_iWindow - 1) * 1e9 / m_dRate)));
        if (written >= publication.started) {
            result.insert("block_to_update_ns", CycleClock::to_nanoseconds(written - publication.started).count());
        }
        const auto age = now >= written ? CycleClock::to_nanoseconds(now - written) : std::chrono::nanoseconds::max();
        if (now >= written) {
            result.insert("age_ns", age.count());
        }
        if (m_runEnded.load()) {
            result.insert("status", "stopped");
        } else if (written < publication.started || age >= std::chrono::seconds(1)) {
            result.insert("status", "stale");
        } else {
            describe_update(result, publication.current);
        }
        return result;
    }

private:
    std::string m_channel;
    Alpha::Baseline m_baseline;
    const std::atomic<bool>& m_runEnded;
    ScanAlphaTicks m_ticks;
    Eigen::Index m_iPick = 0;
    Eigen::Index m_iChannels = 0;
    double m_dRate = 0.0;
    int m_iWindow = 0;
    std::vector<double> m_samples;
    std::optional<Alpha> m_kernel;
    struct Publication
    {
        MeterUpdate current;
        std::uint64_t started = 0;
        std::int64_t tail = 0;
    };
    LatestValue<Publication> m_latest{Publication{}};
};

} // namespace

//=============================================================================================================

void mne::register_scan_alpha(NodeRegistry& nodes, const std::atomic<bool>& runEnded, ScanAlphaTicks ticks)
{
    nodes.register_node("alpha_feedback", "Causal EEG alpha power and z-score for observation.",
                        [&runEnded, ticks](const JSONObject& attributes) -> EngineExpected<std::shared_ptr<Node>> {
                            const auto baseline = parse_baseline(attributes.contains("baseline") ? attributes["baseline"].to_string() : "frozen");
                            if (!baseline) {
                                return engine_error(EngineErrorCode::InvalidParameter, "alpha_feedback baseline must be frozen or sliding");
                            }
                            return std::make_shared<ScanAlpha>(attributes["channel"].to_std_string(), *baseline, runEnded, ticks);
                        });
}

//=============================================================================================================

std::expected<JSONObject, std::string> mne::scan_alpha_series(std::span<const double> volts, std::int64_t first, double rate, std::string_view baseline)
{
    if (!std::isfinite(rate) || rate <= 26 || rate > 100000 || first < 0 || volts.empty() ||
        first > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(volts.size() - 1)) {
        return std::unexpected("Check the EEG sampling rate and recording clock.");
    }
    const auto window = static_cast<int>(std::lround(rate));
    if (volts.size() < static_cast<std::size_t>(window)) {
        return std::unexpected("Provide at least one full second of EEG.");
    }
    const auto mode = parse_baseline(baseline);
    if (!mode) {
        return std::unexpected("Alpha baseline must be frozen or sliding.");
    }
    auto meter = make_meter(rate, window, *mode);
    // Keep allocation and JSON construction outside the nonblocking sink.
    constexpr std::size_t limit = 4096;
    std::vector<MeterUpdate> updates(std::min(limit, volts.size()));
    std::size_t count = 0;
    meter.process(first, volts, [&](const Alpha::Update& update) noexcept MNE_NONBLOCKING {
        if (count < updates.size()) {
            updates[count] = snapshot(meter, update);
        }
        ++count;
    });
    if (count > limit) {
        return std::unexpected("More than 4096 alpha updates including artifact blanks. Choose a shorter contiguous recording.");
    }
    JSONArray rows;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& update = updates[i].update;
        const auto offset = update.sample - first;
        JSONObject row{{"version", i + 1}, {"sample", update.sample}, {"stream_sample", offset}, {"time_s", static_cast<double>(offset) / rate}, {"power_v2", nullptr}, {"z_score", nullptr}, {"level", update.zScore ? JSONValue(scan_alpha_level(*update.zScore)) : JSONValue(nullptr)}};
        describe_update(row, updates[i]);
        rows.append(std::move(row));
    }
    return JSONObject{{"offline", true}, {"baseline", std::string(baseline)}, {"first_sample", first}, {"sfreq", rate}, {"window", window}, {"hop", window / 4}, {"window_span_ns", static_cast<std::int64_t>(std::llround((window - 1) * 1e9 / rate))}, {"updates", std::move(rows)}};
}
