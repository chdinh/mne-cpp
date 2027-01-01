//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_ubm_stream.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Bounded acquisition handoff to a single UBM inference worker.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_ubm_stream.h"
#include "../../common/ubm_event_p.h"
#include "../../common/ubm_geometry_p.h"
#include "../../common/ubm_pool_p.h"
#include <mne/ml/ml.h>
#ifdef MNE_SCAN_HAS_ONNX
#include <mne/ml/backends/onnx/ml_onnx.h>
#endif

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <expected>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>

using namespace mne;

namespace
{
using Window = ScanUBMWindow;
using Probe = mne::detail::UniversalBrainProbe;
constexpr auto stopped = std::numeric_limits<std::uint64_t>::max();
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

// As in the engine's isolated runner, only the wake-up crosses into the platform's atomic wait implementation.
MNE_NONBLOCKING_UNCHECKED_BEGIN
void wake_worker(std::atomic<std::uint64_t>& posted) noexcept MNE_NONBLOCKING
{
    posted.notify_one();
}
MNE_NONBLOCKING_UNCHECKED_END

bool matches_channel(const StreamChannelInfo& input, const auto& channel, bool eeg)
{
    const auto& position = channel.position;
    if (input.unitExponent != 0 || channel.name.empty() || input.name != channel.name ||
        !std::ranges::all_of(position, [](float v) { return std::isfinite(v); })) {
        return false;
    }
    if (eeg) {
        return input.kind == StreamChannelKind::Eeg && input.unit == StreamUnit::Volt && position.size() == 3;
    }
    return input.kind == StreamChannelKind::Meg && position.size() == 8 &&
        ((input.unit == StreamUnit::Tesla && position[6] == 1 && position[7] == 0) ||
         (input.unit == StreamUnit::TeslaPerMeter && position[6] == 0 && position[7] == 1));
}

Expected<void> validate_input(const StreamInfo& info, const auto& channels, bool eeg)
{
    if (info.direction != StreamDirection::Input || info.sfreq != Window::modelRate || info.segmentation.mode != StreamSegmentation::Mode::Continuous ||
        info.replayFirstSample.value_or(0) < 0) {
        return fail(ErrorCode::InvalidArgument, "Need continuous 200 Hz input with nonnegative original samples.");
    }
    if (channels.empty() || channels.size() != info.channels.size() || channels.size() > (eeg ? 129u : 306u)) {
        return fail(ErrorCode::InvalidArgument, "Expected one set of MNI305 features per input channel (up to 129 EEG or 306 MEG).");
    }
    // Use the same physical checks as offline decoding, before the worker starts.
    std::vector<mne::detail::UBMSensor> sensors;
    sensors.reserve(channels.size());
    for (std::size_t i = 0; i < channels.size(); ++i) {
        const auto& channel = channels[i];
        if (!matches_channel(info.channels[i], channel, eeg)) {
            return fail(ErrorCode::InvalidArgument, "Check channel order, SI units and MNI305 features at row {}.", i);
        }
        sensors.push_back({channel.name, std::vector<double>(channel.position.begin(), channel.position.end())});
    }
    if (const auto error = mne::detail::ubm_geometry_error(sensors, !eeg); !error.empty()) {
        return fail(ErrorCode::InvalidArgument, "{}", error);
    }
    return {};
}

InferenceTensor channel_positions(std::span<const ScanUBMStream::Channel> channels)
{
    std::vector<float> features;
    for (const auto& channel : channels) {
        features.insert(features.end(), channel.position.begin(), channel.position.end());
    }
    return InferenceTensor(std::move(features), {1, std::ssize(channels), std::ssize(channels.front().position)});
}

double normalized_sample(double sample, const ScanUBMStream::Channel& channel) noexcept MNE_NONBLOCKING
{
    return (sample - channel.median) / channel.iqr;
}

float clipped_sample(double normalized) noexcept MNE_NONBLOCKING
{
    return static_cast<float>(std::clamp(normalized, -20.0, 20.0));
}

constexpr bool valid_training_prefix(std::int64_t first, std::int64_t trainingEnd, std::size_t available)
{
    return first >= 0 && trainingEnd >= first && trainingEnd - first >= 2 && std::cmp_less_equal(trainingEnd - first, available);
}

// Exercise the full sample clock even when StreamInfo stores a narrower replay offset.
constexpr auto lastSample = std::numeric_limits<std::int64_t>::max();
static_assert(valid_training_prefix(lastSample - 2, lastSample, 2));
static_assert(!valid_training_prefix(lastSample - 1, lastSample, 2));
static_assert(!valid_training_prefix(lastSample, std::numeric_limits<std::int64_t>::min(), 2));
} // namespace

struct ScanUBMStream::State
{
    using Issue = Report::Issue;

    struct Job
    {
        std::vector<float> data;
        std::int64_t end = 0;
        std::int64_t blockEnd = 0;
        std::uint64_t ready = 0;
        std::uint64_t queued = 0;
        std::uint64_t gaps = 0;
        std::uint64_t drops = 0;
    };

    const std::vector<Channel> channels;
    const int stride;
    const std::uint32_t version;
    const std::uint64_t validFrom;
    const std::int64_t offset;
    const std::int64_t trainingEnd;
    std::uint64_t runEnd = std::numeric_limits<std::uint64_t>::max(); // stream index, exclusive
    const Probe probe;
    StreamReader reader;
    std::vector<double> scratch;
    Encoder encoder;
    InferenceTensor positions;
    std::vector<float> ring;
    int cursor = 0;
    int remaining = Window::length;
    // Exclusive stream position accepted by push(). Zero denotes an empty context.
    std::atomic<std::uint64_t> next{0};

    // One producer and one consumer. A slot belongs to the consumer until inference has finished.
    std::array<Job, 2> jobs;
    std::atomic<std::uint64_t> posted{0};
    std::atomic<std::uint64_t> completed{0};
    std::atomic<std::uint64_t> gaps{0};
    std::atomic<std::uint64_t> reportedLostSamples{0};
    std::atomic<std::uint64_t> drops{0};
    std::mutex control;
    DurationHistogram queueWait;
    DurationHistogram compute;
    DurationHistogram fromReady;
    // A worker moves each score vector into a bounded slot. The producer
    // never touches these slots or waits for the control thread to read them.
    std::array<Decision, 256> history{};
    std::uint64_t successful = 0;
    const Decision* latest = nullptr;
    Issue lastIssue = Issue::None;
    std::uint64_t publishedGaps = 0;
    std::uint64_t publishedDrops = 0;
    std::uint64_t failed = 0;
    bool replay;
    std::thread worker;

    State(const StreamInfo& info, std::vector<Channel> calibration, int hop, std::int64_t boundary, Probe frozen, Encoder backend)
    : channels(std::move(calibration))
    , stride(hop)
    , version(info.version)
    , validFrom(info.validFromSample)
    , offset(info.replayFirstSample.value_or(0))
    , trainingEnd(boundary)
    , probe(std::move(frozen))
    , encoder(std::move(backend))
    , ring(channels.size() * Window::length)
    , replay(info.replayFirstSample.has_value())
    {
        positions = channel_positions(channels);
        for (auto& job : jobs) {
            job.data.resize(ring.size());
        }
        static_cast<void>(CycleClock::ns_per_tick());
    }

    void enqueue(std::int64_t end, std::int64_t blockEnd, std::uint64_t ready) noexcept MNE_NONBLOCKING
    {
        const auto index = posted.load(std::memory_order_relaxed);
        if (index - completed.load(std::memory_order_acquire) == jobs.size()) {
            ++drops;
            return;
        }
        auto& job = jobs[index % jobs.size()];
        job.ready = ready;
        job.end = end;
        job.blockEnd = blockEnd;
        job.gaps = gaps.load();
        job.drops = drops.load();
        for (std::size_t row = 0; row < ring.size(); row += Window::length) {
            const auto* source = ring.data() + row;
            auto* out = std::copy_n(source + cursor, Window::length - cursor, job.data.data() + row);
            std::copy_n(source, cursor, out);
        }
        job.queued = CycleClock::now();
        posted.store(index + 1, std::memory_order_release);
        wake_worker(posted);
    }

    std::expected<Decision, Issue> infer(Job& job)
    {
        const auto x = InferenceTensor::view(job.data.data(), {1, std::ssize(channels), Window::length});
        const auto tokens = encoder.encode(x, positions);
        if (!tokens) {
            return std::unexpected(Issue::EncoderFailed);
        }
        if (tokens->ndim() != 3 || tokens->shape(1) != std::ssize(channels) * (Window::length / UniversalBrainEncoder::tokenSamples)) {
            return std::unexpected(Issue::InvalidTokens);
        }
        const auto pooled = mne::detail::pool_ubm_event(*tokens);
        if (!pooled) {
            return std::unexpected(Issue::InvalidTokens);
        }
        const auto begin = job.end - Window::length;
        const auto sample = begin + Window::anchor;
        std::vector<double> scores(probe.conditionIds().size());
        if (const auto id = probe.predict(encoder.identity, {sample, *pooled}, scores)) {
            return Decision{{begin, sample, job.end, std::nullopt, begin - offset}, job.blockEnd, *id, std::move(scores)};
        }
        return std::unexpected(Issue::ProbeRejected);
    }

    void run()
    {
        for (std::uint64_t index = 0;; ++index) {
            posted.wait(index, std::memory_order_acquire);
            if (posted.load(std::memory_order_acquire) == stopped) {
                return;
            }
            auto& job = jobs[index % jobs.size()];
            const auto start = CycleClock::now();
            std::expected<Decision, Issue> decision = std::unexpected(Issue::EncoderFailed);
            try {
                decision = infer(job);
            } catch (...) {
                // A backend exception invalidates this observation, not the reader or the worker.
            }
            const auto finish = CycleClock::now();
            {
                std::lock_guard lock(control);
                queueWait.record(CycleClock::to_nanoseconds(start - job.queued));
                compute.record(CycleClock::to_nanoseconds(finish - start));
                fromReady.record(CycleClock::to_nanoseconds(finish - job.ready));
                failed += !decision;
                lastIssue = decision ? Issue::None : decision.error();
                latest = nullptr;
                if (decision) {
                    auto& slot = history[successful % history.size()];
                    slot = std::move(*decision);
                    slot.published = std::chrono::steady_clock::now();
                    ++successful;
                    latest = &slot;
                }
                publishedGaps = job.gaps;
                publishedDrops = job.drops;
            }
            completed.store(index + 1, std::memory_order_release);
            completed.notify_all();
        }
    }
};

Expected<std::vector<ScanUBMStream::Channel>> ScanUBMStream::fitCalibration(const StreamInfo& info, std::span<const ChannelFeatures> features,
                                                                            std::span<const double> samples, std::int64_t trainingEnd)
{
    const bool eeg = !info.channels.empty() && info.channels.front().kind == StreamChannelKind::Eeg;
    if (auto valid = validate_input(info, features, eeg); !valid) {
        return std::unexpected(valid.error());
    }
    const std::int64_t first = info.replayFirstSample.value_or(0);
    const auto rows = features.size();
    if (info.validFromSample != 0 || samples.size() % rows != 0 || !valid_training_prefix(first, trainingEnd, samples.size() / rows)) {
        return fail(ErrorCode::InvalidArgument, "Need complete SI columns from stream zero through training_end - 1 and at least two training samples.");
    }
    const auto count = static_cast<std::size_t>(trainingEnd - first);
    const auto training = samples.first(count * rows);
    std::vector<double> row(count);
    std::vector<Channel> channels;
    channels.reserve(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < count; ++j) {
            row[j] = training[j * rows + i];
            if (!std::isfinite(row[j])) {
                return fail(ErrorCode::InvalidArgument, "Nonfinite training sample in channel {}.", features[i].name);
            }
        }
        // RobustScaler::fit replaces tiny IQRs with 1, which would erase real MEG scales in tesla.
        const double lower = RobustScaler::percentile(row, 25);
        const double median = RobustScaler::percentile(row, 50);
        const double iqr = RobustScaler::percentile(row, 75) - lower;
        if (!std::isfinite(median) || !std::isfinite(iqr) || iqr <= 0) {
            return fail(ErrorCode::InvalidArgument, "Need a finite median and finite positive training IQR for channel {}.", features[i].name);
        }
        channels.push_back({features[i].name, median, iqr, features[i].position, trainingEnd});
    }
    return channels;
}

std::string ScanUBMStream::recipe(std::span<const Channel> channels)
{
    JSONArray calibration;
    for (const auto& channel : channels) {
        JSONArray position;
        for (const float value : channel.position) {
            position.append(value);
        }
        calibration.append(JSONArray{channel.name, channel.median, channel.iqr, position});
    }
    return "mne-cpp.ubm-native-si-200-event-mean/1:" + to_hex(SHA256::hash(JSONDocument(calibration).to_json(JSONDocument::Compact)));
}

Expected<ScanUBMStream::Encoder> ScanUBMStream::loadEncoder(const std::string& model)
{
#ifdef MNE_SCAN_HAS_ONNX
    register_onnx_backend();
#endif
    auto encoder = mne::detail::load_ubm_event_encoder(model);
    if (!encoder)
        return std::unexpected(encoder.error());
    return bind(std::move(*encoder));
}

//=============================================================================================================

JSONObject ScanUBMStream::Calibration::toJson() const
{
    JSONArray ordered;
    for (const auto& channel : channels) {
        JSONArray features;
        for (const auto value : channel.position)
            features.append(value);
        ordered.append(JSONObject{{"name", channel.name}, {"median_si", channel.median}, {"iqr_si", channel.iqr}, {"mni305_features", features}, {"training_end", channel.trainingEnd}});
    }
    return JSONObject{{"schema", "mne-cpp.scan-ubm-calibration/1"}, {"sfreq_hz", Window::modelRate}, {"channels", ordered}, {"probe", JSONDocument::from_json(probeJson).object()}};
}

//=============================================================================================================

Expected<ScanUBMStream::Calibration> ScanUBMStream::Calibration::fromJson(const JSONObject& package)
{
    const auto probe = package["probe"].to_object();
    const auto identity = probe["features"].to_object();
    const auto device = identity["mne_cpp.device"].to_string();
    const bool eeg = device == "eeg";
    const auto ordered = package["channels"].to_array();
    const auto boundary = probe["training_end"].to_integer(-1);
    if (package["schema"].to_string() != "mne-cpp.scan-ubm-calibration/1" ||
        package["sfreq_hz"].to_double() != Window::modelRate || (!eeg && device != "meg") ||
        boundary < 0 || ordered.empty() || ordered.size() > (eeg ? 129 : 306)) {
        return fail(ErrorCode::Format, "Expected a native 200 Hz Scan calibration with a frozen EEG or MEG probe.");
    }
    Calibration result;
    for (const auto& item : ordered) {
        const auto row = item.to_object();
        Channel channel{row["name"].to_std_string(), row["median_si"].to_double(std::numeric_limits<double>::quiet_NaN()), row["iqr_si"].to_double(), {}, row["training_end"].to_integer(-1)};
        const auto values = row["mni305_features"].to_array();
        if (channel.name.empty() || !std::isfinite(channel.median) || !std::isfinite(channel.iqr) ||
            channel.iqr <= 0 || channel.trainingEnd != boundary || values.size() != (eeg ? 3 : 8)) {
            return fail(ErrorCode::Format, "Invalid native calibration row {}. Check SI statistics, MNI305 features and training_end.", result.channels.size() + 1);
        }
        for (const auto& feature : values) {
            const auto value = feature.to_double(std::numeric_limits<double>::quiet_NaN());
            if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                return fail(ErrorCode::Format, "Expected finite MNI305 features for {}.", channel.name);
            channel.position.push_back(static_cast<float>(value));
        }
        result.channels.push_back(std::move(channel));
    }
    if (recipe(result.channels) != identity["feature_id"].to_string())
        return fail(ErrorCode::Format, "The probe does not match these channel names, positions or SI statistics.");
    result.probeJson = JSONDocument(probe).to_json(JSONDocument::Compact);
    return result;
}

//=============================================================================================================

ScanUBMStream::Encoder::Encoder(Probe::Features features, Function run, std::int64_t channels)
: identity(std::move(features))
, encode(std::move(run))
, capacity(channels)
{
}

Expected<ScanUBMStream::Encoder> ScanUBMStream::bind(UniversalBrainEncoder encoder)
{
    const auto modality = encoder.metadata("mne_cpp.device");
    const auto size = encoder.metadata("mne_cpp.size");
    if (encoder.metadata("mne_cpp.model") != "universal-brain" || size.empty() || encoder.samples() != Window::length ||
        (modality != "meg" && modality != "eeg") || encoder.features() != (modality == "meg" ? 8 : 3)) {
        return fail(ErrorCode::Format, "Expected an eight-second EEG or MEG UBM export.");
    }
    Probe::Features identity{"universal-brain-" + size + "-" + modality, modality, encoder.metadata("mne_cpp.weights"), encoder.metadata("mne_cpp.weights_licence"), encoder.metadata("mne_cpp.weights_sha256"), encoder.metadata("mne_cpp.attribution"), {}, static_cast<std::size_t>(encoder.width())};
    const auto capacity = encoder.channels();
    return Encoder{std::move(identity), [model = std::make_shared<UniversalBrainEncoder>(std::move(encoder))](const InferenceTensor& x, const InferenceTensor& positions) {
                       return model->encode(x, positions);
                   },
                   capacity};
}

Expected<ScanUBMStream::Calibration> ScanUBMStream::fitProbe(const StreamInfo& info, std::span<const ChannelFeatures> features,
                                                             std::span<const double> samples, std::span<const int> conditionIds, std::span<const Stimulus> stimuli, Encoder& encoder, double shrinkage)
{
    if (!encoder.encode || std::ssize(features) > encoder.capacity || stimuli.empty() ||
        (encoder.identity.modality != "eeg" && encoder.identity.modality != "meg")) {
        return fail(ErrorCode::InvalidArgument, "Need training stimuli and a bound EEG or MEG encoder with capacity for all channels.");
    }
    const auto first = info.replayFirstSample.value_or(0);
    auto end = first;
    constexpr int after = Window::length - Window::anchor;
    for (const auto& stimulus : stimuli) {
        if (end < 0 || stimulus.sample < end || stimulus.sample - end < Window::anchor ||
            stimulus.sample > std::numeric_limits<std::int64_t>::max() - after ||
            std::ranges::find(conditionIds, stimulus.conditionId) == conditionIds.end()) {
            return fail(ErrorCode::InvalidArgument, "Check the condition and full, disjoint context [-2, 6) s at training sample {}.", stimulus.sample);
        }
        end = stimulus.sample + after;
    }
    auto channels = fitCalibration(info, features, samples, end);
    if (!channels) {
        return std::unexpected(channels.error());
    }
    auto identity = encoder.identity;
    const auto featureId = recipe(*channels);
    if (identity.modality != (features.front().position.size() == 3 ? "eeg" : "meg") ||
        (!identity.featureId.empty() && identity.featureId != featureId)) {
        return fail(ErrorCode::InvalidArgument, "The encoder modality or feature recipe differs from the training channels.");
    }
    identity.featureId = featureId;
    const auto positions = channel_positions(*channels);
    const auto rows = channels->size();
    std::vector<float> data(rows * Window::length);
    std::vector<std::vector<double>> embeddings;
    std::vector<Probe::Event> training;
    embeddings.reserve(stimuli.size());
    training.reserve(stimuli.size());
    for (const auto& stimulus : stimuli) {
        const auto begin = stimulus.sample - Window::anchor;
        const auto start = static_cast<std::size_t>(begin - first);
        for (std::size_t i = 0; i < Window::length; ++i) {
            for (std::size_t c = 0; c < rows; ++c) {
                const auto value = normalized_sample(samples[(start + i) * rows + c], (*channels)[c]);
                if (!std::isfinite(value)) {
                    return fail(ErrorCode::InvalidArgument, "Non-finite standardized training sample at channel {}.", (*channels)[c].name);
                }
                data[c * Window::length + i] = clipped_sample(value);
            }
        }
        const auto x = InferenceTensor::view(data.data(), {1, std::ssize(*channels), Window::length});
        const auto tokens = encoder.encode(x, positions);
        if (!tokens) {
            return std::unexpected(tokens.error());
        }
        if (tokens->ndim() != 3 || tokens->shape(1) != std::ssize(*channels) * (Window::length / UniversalBrainEncoder::tokenSamples)) {
            return fail(ErrorCode::Format, "Expected 16 tokens per channel at training sample {}.", stimulus.sample);
        }
        auto pooled = mne::detail::pool_ubm_event(*tokens);
        if (!pooled) {
            return std::unexpected(pooled.error());
        }
        embeddings.push_back(std::move(*pooled));
        training.push_back({begin, stimulus.sample + after, stimulus.conditionId, {stimulus.sample, embeddings.back()}});
    }
    const auto probe = Probe::fit(identity, conditionIds, training, shrinkage);
    if (!probe) {
        return std::unexpected(probe.error());
    }
    return Calibration{std::move(*channels), probe->toJson()};
}

Expected<std::unique_ptr<ScanUBMStream>> ScanUBMStream::prepare(const StreamInfo& info, std::vector<Channel> channels, int stride,
                                                                std::string_view probeJson, Encoder encoder)
{
    if (auto valid = validate_input(info, channels, encoder.identity.modality == "eeg"); !valid) {
        return std::unexpected(valid.error());
    }
    if (stride < 1 || stride >= Window::length || !encoder.encode || std::ssize(channels) > encoder.capacity) {
        return fail(ErrorCode::InvalidArgument, "Need overlapping stride and a bound UBM encoder with capacity for all channels.");
    }
    for (const auto& channel : channels) {
        if (!std::isfinite(channel.median) || !std::isfinite(channel.iqr) || channel.iqr <= 0) {
            return fail(ErrorCode::InvalidArgument, "Check training median and positive IQR for channel {}.", channel.name);
        }
    }
    const auto featureId = recipe(channels);
    if (!encoder.identity.featureId.empty() && encoder.identity.featureId != featureId) {
        return fail(ErrorCode::InvalidArgument, "The encoder's feature recipe differs from the native 200 Hz calibration.");
    }
    encoder.identity.featureId = featureId;
    auto probe = Probe::fromJson(probeJson, encoder.identity);
    if (!probe) {
        return std::unexpected(probe.error());
    }
    const auto boundary = JSONDocument::from_json(probeJson).object()["training_end"].to_integer();
    for (const auto& channel : channels) {
        if (channel.trainingEnd != 0 && channel.trainingEnd != boundary) {
            return fail(ErrorCode::InvalidArgument, "The fitted calibration and probe must use the same training_end.");
        }
    }
    auto state = std::make_unique<State>(info, std::move(channels), stride, boundary, std::move(*probe), std::move(encoder));
    return std::unique_ptr<ScanUBMStream>(new ScanUBMStream(std::move(state)));
}

ScanUBMStream::ScanUBMStream(std::unique_ptr<State> state)
: m_state(std::move(state))
{
    m_state->worker = std::thread([this] { m_state->run(); });
}

ScanUBMStream::~ScanUBMStream()
{
    drain();
    m_state->posted.store(stopped, std::memory_order_release);
    m_state->posted.notify_one();
    m_state->worker.join();
}

Expected<std::unique_ptr<ScanUBMStream>> ScanUBMStream::attach(const SampleStream& source, std::vector<Channel> channels, int stride,
                                                               std::string_view probeJson, Encoder encoder)
{
    const auto info = source.info();
    if (!info) {
        return fail(ErrorCode::InvalidArgument, "No acquisition input for UBM.");
    }
    auto reader = source.reader(StreamReader::ReadMode::Lossless);
    if (!reader) {
        return fail(ErrorCode::InvalidArgument, "Cannot attach a UBM reader: {}", reader.error().text());
    }
    auto stream = prepare(*info, std::move(channels), stride, probeJson, std::move(encoder));
    if (stream) {
        auto& state = *(*stream)->m_state;
        state.scratch.resize(state.channels.size() * Window::modelRate);
        state.reader = std::move(*reader);
    }
    return stream;
}

void ScanUBMStream::end_after(std::uint64_t samples) noexcept
{
    m_state->runEnd = samples;
}

StreamExpected<std::size_t> ScanUBMStream::poll() noexcept
{
    auto& s = *m_state;
    auto view = s.reader.acquire(1, {}, Window::modelRate);
    if (!view) {
        const auto code = view.error().code();
        if (code == StreamErrorCode::Timeout) {
            return std::size_t{0};
        }
        if (code != StreamErrorCode::EndOfStream) {
            reset();
        }
        return code;
    }
    const StreamReadResult block{view->firstSample(), view->sampleCount(), view->lost(), view->infoVersion()};
    const auto out = StridedMatrixRef<double>::columnMajor(s.scratch.data(), s.channels.size(), block.samples);
    const auto decoded = decode(*view, out);
    // On overrun even previously decoded values can be torn. Release before touching any context.
    const auto released = s.reader.release(*view);
    if (!released.ok() || !decoded.ok()) {
        reset();
        return released.ok() ? decoded.code() : released.code();
    }
    // A live reader starts at sample zero. Exclude the frozen training prefix even when the boundary
    // falls inside a device block, so the first held-out window is independent of polling cadence.
    const auto firstHeldOut = static_cast<std::uint64_t>(std::max<std::int64_t>(0, s.trainingEnd - s.offset));
    auto heldOut = block;
    if (block.firstSample >= s.runEnd) {
        return block.samples;
    }
    heldOut.samples = static_cast<std::size_t>(std::min<std::uint64_t>(block.samples, s.runEnd - block.firstSample));
    std::size_t first = 0;
    if (block.firstSample < firstHeldOut) {
        const auto skip = firstHeldOut - block.firstSample;
        if (skip >= heldOut.samples) {
            return block.samples;
        }
        heldOut.firstSample = firstHeldOut;
        first = static_cast<std::size_t>(skip);
        heldOut.samples -= first;
    }
    if (!push(heldOut, std::span(s.scratch).subspan(out.rows * first, out.rows * heldOut.samples))) {
        return StreamErrorCode::InvalidParameter;
    }
    return block.samples;
}

bool ScanUBMStream::push(const StreamReadResult& block, std::span<const double> samples) noexcept MNE_NONBLOCKING
{
    auto& s = *m_state;
    const auto ready = CycleClock::now();
    const auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max() - s.offset);
    if (block.infoVersion != s.version || block.firstSample < s.validFrom || block.firstSample > limit || block.samples > limit - block.firstSample ||
        !block.samples || samples.size() / s.channels.size() != block.samples || samples.size() % s.channels.size() != 0) {
        reset();
        return false;
    }
    auto original = s.offset + static_cast<std::int64_t>(block.firstSample);
    if (original < s.trainingEnd) {
        reset();
        return false;
    }
    // A reader overrun can straddle training_end. Only missing held-out samples interrupt inference.
    const auto lost = std::min(block.lost, static_cast<std::uint64_t>(original - s.trainingEnd));
    const auto next = s.next.load(std::memory_order_relaxed);
    if (lost || (next && next != block.firstSample)) {
        reset();
        s.reportedLostSamples += lost;
    }
    const auto blockEnd = original + static_cast<std::int64_t>(block.samples);
    for (std::size_t i = 0; i < block.samples; ++i) {
        for (std::size_t c = 0; c < s.channels.size(); ++c) {
            const auto& channel = s.channels[c];
            const double value = normalized_sample(samples[i * s.channels.size() + c], channel);
            if (!std::isfinite(value)) {
                reset();
                return false;
            }
            s.ring[c * Window::length + s.cursor] = clipped_sample(value);
        }
        ++original;
        s.cursor = (s.cursor + 1) % Window::length;
        if (--s.remaining == 0) {
            s.enqueue(original, blockEnd, ready);
            s.remaining = s.stride;
        }
    }
    s.next.store(block.firstSample + block.samples, std::memory_order_release);
    return true;
}

void ScanUBMStream::reset() noexcept MNE_NONBLOCKING
{
    ++m_state->gaps;
    m_state->cursor = 0;
    m_state->remaining = Window::length;
    m_state->next.store(0, std::memory_order_release);
}

void ScanUBMStream::drain()
{
    const auto target = m_state->posted.load();
    auto completed = m_state->completed.load();
    while (completed < target) {
        m_state->completed.wait(completed);
        completed = m_state->completed.load();
    }
}

ScanUBMStream::Report ScanUBMStream::report(bool includeDecisions) const
{
    auto& s = *m_state;
    std::lock_guard lock(s.control);
    Report result;
    result.replay = s.replay;
    // The reader can advance past a gap in acquire() before push() invalidates the old generation.
    // Snapshot the accepted position before the generation counters, never the reader's live cursor.
    const auto next = s.next.load(std::memory_order_acquire);
    result.reportedLostSamples = s.reportedLostSamples.load();
    result.discontinuities = s.gaps.load();
    result.dropped = s.drops.load();
    result.failed = s.failed;
    result.queueWait = s.queueWait.summary();
    result.compute = s.compute.summary();
    result.fromReady = s.fromReady.summary();
    if (s.publishedGaps != result.discontinuities) {
        result.issue = Report::Issue::Discontinuity;
    } else if (s.publishedDrops != result.dropped) {
        result.issue = Report::Issue::QueueFull;
    }
    if (s.reader.isValid()) {
        const auto source = s.reader.stream();
        const auto stats = source.stats();
        // A recalibration requirement persists even after poll() resets the context.
        const auto info = stats.committed ? source.infoAt(stats.committed - 1) : nullptr;
        if (stats.committed && (!info || info->version != s.version)) {
            result.issue = Report::Issue::MetadataChanged;
        } else if (result.issue == Report::Issue::None && s.latest && stats.committed > next && stats.committed - next > stats.capacitySamples) {
            // A full ring is still intact. Once the writer passes it, the next unread sample is gone.
            result.issue = Report::Issue::ReaderOverrun;
        }
    }
    result.stale = result.issue != Report::Issue::None;
    if (!result.stale) {
        result.issue = s.lastIssue;
        if (s.latest)
            result.latest = *s.latest;
        if (includeDecisions && s.latest && !result.discontinuities && !result.reportedLostSamples && !result.dropped && !result.failed) {
            const auto kept = std::min<std::uint64_t>(s.successful, s.history.size());
            result.omitted = s.successful - kept;
            result.decisions.reserve(static_cast<std::size_t>(kept));
            for (auto i = result.omitted; i < s.successful; ++i)
                result.decisions.push_back(s.history[i % s.history.size()]);
        }
    }
    const auto ids = s.probe.conditionIds();
    result.conditionIds.assign(ids.begin(), ids.end());
    return result;
}
