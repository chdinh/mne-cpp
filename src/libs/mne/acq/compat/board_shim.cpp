//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     board_shim.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    BrainFlow-compatible board access through AcquisitionDevice and a bounded stream ring.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "board_shim.h"
#include <mne/acq/acquisition_device.h>
#include <mne/acq/device_registry.h>
#include <mne/acq/devices/brainflow/brainflow_stream.h>
#include <mne/acq/devices/device_schemes.h>
#include <mne/acq/sample_convert.h>
#include <mne/acq/stream_reader.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace mne::compat
{
namespace
{
using namespace std::chrono_literals;

void require_default(int preset)
{
    if (preset != 0)
        throw std::invalid_argument("BoardShim supports the default preset (0) only");
}

void require_success(const StreamError& error)
{
    if (!error.ok())
        throw std::runtime_error(error.text());
}

template<class T>
T take(StreamExpected<T> result)
{
    if (!result)
        throw std::runtime_error(result.error().text());
    return std::move(*result);
}

std::string board_uri(int board, const BrainFlowInputParams& p)
{
    DeviceURI uri{"brainflow", std::to_string(board), {}};
    const auto text = [&](const char* key, const std::string& value) {
        if (!value.empty())
            uri.params.emplace_back(key, value);
    };
    text("serial_port", p.serial_port);
    text("mac_address", p.mac_address);
    text("ip_address", p.ip_address);
    text("ip_address_aux", p.ip_address_aux);
    text("ip_address_anc", p.ip_address_anc);
    text("other_info", p.other_info);
    text("serial_number", p.serial_number);
    text("file", p.file);
    text("file_aux", p.file_aux);
    text("file_anc", p.file_anc);
    text("ip_port", std::to_string(p.ip_port));
    text("ip_port_aux", std::to_string(p.ip_port_aux));
    text("ip_port_anc", std::to_string(p.ip_port_anc));
    text("ip_protocol", std::to_string(p.ip_protocol));
    text("timeout", std::to_string(p.timeout));
    text("master_board", std::to_string(p.master_board));
    return uri.toString();
}

detail::BrainFlowDescription describe(int board, int preset)
{
    require_default(preset);
    return take(detail::brainflow_board(std::to_string(board))).second;
}

int require_row(int row)
{
    if (row < 0)
        throw std::invalid_argument("The selected board does not provide this row");
    return row;
}

int single_row(const detail::BrainFlowDescription& board, std::string_view role)
{
    const auto rows = board.role(role);
    return require_row(rows.empty() ? -1 : rows.front());
}

bool is_exg(StreamChannelKind kind)
{
    return kind == StreamChannelKind::Eeg || kind == StreamChannelKind::Eog ||
        kind == StreamChannelKind::Emg || kind == StreamChannelKind::Ecg;
}

} // namespace

BoardData::BoardData(int rows, int samples)
: m_rows(rows)
, m_samples(samples)
, m_values(static_cast<std::size_t>(rows) * samples)
{
}

int BoardData::get_size(int dimension) const
{
    if (dimension != 0 && dimension != 1)
        throw std::out_of_range("Board data have two dimensions: rows (0) and samples (1)");
    return dimension == 0 ? m_rows : m_samples;
}

const double& BoardData::at(int channel, int sample) const
{
    if (channel < 0 || channel >= m_rows || sample < 0 || sample >= m_samples)
        throw std::out_of_range("Board data index outside the returned rows or samples");
    return m_values[static_cast<std::size_t>(channel) * m_samples + sample];
}

double& BoardData::at(int channel, int sample)
{
    return const_cast<double&>(std::as_const(*this).at(channel, sample));
}

const double* BoardData::get_address(int channel, int sample) const
{
    if (m_values.empty() && sample == 0 && channel >= 0 && channel < m_rows)
        return nullptr;
    return &at(channel, sample);
}

double* BoardData::get_address(int channel, int sample)
{
    return const_cast<double*>(std::as_const(*this).get_address(channel, sample));
}

//=============================================================================================================

struct BoardShim::Impl
{
    std::string uri;
    std::optional<int> board;
    AcquisitionDevice device;
    std::shared_ptr<const StreamInfo> info;
    std::vector<std::pair<std::size_t, double>> microvolts;
    bool runtime = false;
    int rows = 0;
    int timestamp = -1;
    int marker = -1;
    std::vector<int> eeg;

    // Control calls own the unread cursor. The producer uses the existing acquisition ring protocol.
    // This private overwrite ring has one pump and one control reader. An
    // overrun check after copying cannot prevent a concurrent payload write.
    std::mutex snapshot;
    StreamWriter writer;
    SampleStream buffer;
    std::uint64_t capacity = 0;
    std::uint64_t consumed = 0;
    std::uint64_t origin = 0;
    std::deque<std::pair<std::uint64_t, double>> markers;
    std::vector<double> scratch;
    std::size_t chunk = 0;
    std::atomic<StreamErrorCode> failure{StreamErrorCode::None};
    std::jthread worker;

    ~Impl()
    {
        if (worker.joinable()) {
            static_cast<void>(device.stop());
            worker.request_stop();
            worker.join();
        }
    }

    void prepared() const
    {
        if (!info)
            throw std::logic_error("Call prepare_session() before accessing the board");
    }

    void healthy() const
    {
        prepared();
        const auto code = failure.load(std::memory_order_acquire);
        if (code != StreamErrorCode::None)
            throw std::runtime_error(StreamError(code).text());
        require_success(device.lastError());
    }

    void prepare()
    {
        if (info)
            throw std::logic_error("Board session is already prepared");
        const auto parsed = take(DeviceURI::parse(uri));
        if (parsed.scheme == "brainflow")
            static_cast<void>(register_brainflow_scheme());
        auto opened = take(AcquisitionDevice::open(uri));
        const auto stream = opened.stream();
        const auto layout = stream.info();
        if (!layout || stream.direction() != StreamDirection::Input || is_complex(layout->format) ||
            layout->channelCount() == 0 || !(layout->sfreq > 0) ||
            layout->channelCount() > static_cast<std::size_t>(std::numeric_limits<int>::max() - 2))
            throw std::invalid_argument("BoardShim needs a regular sample input stream");
        runtime = opened.description().backend == "brainflow";
        rows = static_cast<int>(layout->channelCount());
        timestamp = marker = -1;
        microvolts.clear();
        eeg.clear();
        for (std::size_t i = 0; i < layout->channels.size(); ++i) {
            const auto& channel = layout->channels[i];
            if (channel.kind == StreamChannelKind::Eeg)
                eeg.push_back(static_cast<int>(i));
            if (channel.kind == StreamChannelKind::Timestamp)
                timestamp = static_cast<int>(i);
            if (channel.kind == StreamChannelKind::Marker)
                marker = static_cast<int>(i);
            if (!runtime && is_exg(channel.kind) && channel.unit == StreamUnit::Volt) {
                // Physical decoding applies calibration but retains the SI prefix of each channel.
                const double factor = std::pow(10.0, 6.0 + channel.unitExponent);
                if (!(factor > 0) || !std::isfinite(factor))
                    throw std::invalid_argument("Cannot convert the source channel units to microvolts");
                if (factor != 1.0)
                    microvolts.emplace_back(i, factor);
            }
        }
        if (!runtime) {
            timestamp = rows++;
            marker = rows++;
        }
        device = std::move(opened);
        info = layout;
    }

    // One preallocated conversion buffer handles split views, both native layouts and all real formats.
    StreamErrorCode copy(const SampleBlock& view)
    {
        const auto width = static_cast<std::size_t>(rows);
        const auto n = view.sampleCount();
        SampleConvertOptions options;
        options.scaling = runtime ? SampleScaling::Raw : SampleScaling::Physical;
        const StridedMatrixRef<double> out{scratch.data(), info->channelCount(), n, 1, rows};
        if (auto decoded = decode(view, out, options); !decoded.ok())
            return decoded.code();
        if (!runtime) {
            const auto& clock = view.clock();
            if (!(clock.sfreq > 0) || clock.utcOffsetNs == 0)
                return StreamErrorCode::NotSupported;
            for (std::size_t i = 0; i < n; ++i) {
                double* frame = scratch.data() + i * width;
                for (const auto& [channel, factor] : microvolts)
                    frame[channel] *= factor;
                const auto physical = clock.physicalNs(view.firstSample() + i);
                frame[timestamp] = static_cast<double>((static_cast<long double>(physical) + clock.utcOffsetNs) * 1e-9L);
                frame[marker] = 0.0;
            }
        }
        return StreamErrorCode::None;
    }

    void pump(StreamReader& reader, std::stop_token stop)
    {
        const auto stream = reader.stream();
        while (!stop.stop_requested() || reader.stats().position < stream.stats().committed) {
            auto view = reader.acquire(1, std::chrono::milliseconds(10), chunk);
            if (!view) {
                const auto code = view.error().code();
                if (code == StreamErrorCode::Timeout)
                    continue;
                if (code != StreamErrorCode::EndOfStream && code != StreamErrorCode::DeviceStopped)
                    failure.store(code);
                break;
            }
            const auto n = view->sampleCount();
            const auto status = copy(*view);
            const auto released = reader.release(*view);
            if (status != StreamErrorCode::None || !released.ok() || reader.stats().lost != 0) {
                failure.store(status == StreamErrorCode::None ? StreamErrorCode::Overrun : status);
                break;
            }
            const std::lock_guard lock(snapshot);
            auto output = writer.beginWrite(n, std::chrono::nanoseconds::zero());
            if (!output) {
                failure.store(output.error().code());
                break;
            }
            std::size_t first = 0;
            const auto width = static_cast<std::size_t>(rows);
            for (std::size_t i = 0; i < output->partCount(); ++i) {
                const auto part = output->part(i);
                std::memcpy(part.data, scratch.data() + first * width, part.samples * width * sizeof(double));
                first += part.samples;
            }
            writer.commit(n);
        }
        writer.finish();
    }

    void start(int size, const std::string& streamer)
    {
        prepared();
        if (worker.joinable())
            throw std::logic_error("Board stream is already running");
        if (size <= 0)
            throw std::invalid_argument("Board buffer size must be positive");
        StreamInfo layout;
        layout.name = "BoardShim";
        layout.sfreq = info->sfreq;
        layout.format = SampleFormat::Float64;
        layout.layout = SampleLayout::Interleaved;
        layout.channels.resize(static_cast<std::size_t>(rows));
        for (int i = 0; i < rows; ++i)
            layout.channels[static_cast<std::size_t>(i)].name = "Row " + std::to_string(i);
        SampleStreamOptions options;
        options.capacitySamples = static_cast<std::size_t>(size);
        auto output = take(StreamWriter::create(std::move(layout), options));
        const auto source = device.stream();
        StreamReaderOptions readOptions;
        const auto parsed = take(DeviceURI::parse(uri));
        readOptions.gating = parsed.param("realtime") == std::optional<std::string_view>{"0"} &&
            (parsed.scheme == "synthetic" || parsed.scheme == "fiff" || parsed.scheme == "brainflow_file");
        auto reader = take(source.reader(StreamReader::ReadMode::Lossless, readOptions));
        origin = reader.stats().position;
        chunk = static_cast<std::size_t>(std::min(size, 256));
        scratch.resize(chunk * static_cast<std::size_t>(rows));
        if (runtime)
            require_success(device.write("streamer_params", streamer));
        require_success(device.start());
        capacity = static_cast<std::uint64_t>(size);
        consumed = 0;
        markers.clear();
        failure.store(StreamErrorCode::None);
        writer = std::move(output);
        buffer = writer.stream();
        try {
            worker = std::jthread([this, input = std::move(reader)](std::stop_token stop) mutable { pump(input, stop); });
        } catch (...) {
            static_cast<void>(device.stop());
            throw;
        }
    }

    void stop()
    {
        if (!worker.joinable())
            throw std::logic_error("Board stream is not running");
        const auto error = device.stop();
        worker.request_stop();
        worker.join();
        require_success(error);
        healthy();
    }

    std::uint64_t oldest(std::uint64_t end) const noexcept
    {
        return std::max(consumed, end > capacity ? end - capacity : 0);
    }

    BoardData read(int count, bool latest)
    {
        healthy();
        if (count < 0)
            throw std::invalid_argument("Number of requested frames cannot be negative");
        const auto end = buffer.stats().committed;
        const auto n = std::min<std::uint64_t>(static_cast<std::uint64_t>(count), end - oldest(end));
        BoardData data(rows, static_cast<int>(n));
        if (!n)
            return data;
        // Allocate before excluding the pump. The number of available frames
        // cannot decrease here, but the oldest frame may have moved.
        std::unique_lock lock(snapshot);
        const auto begin = oldest(buffer.stats().committed);
        StreamReaderOptions options;
        options.startAtOldest = true;
        auto reader = take(buffer.reader(latest ? StreamReader::ReadMode::Latest : StreamReader::ReadMode::Lossless, options));
        auto view = take(reader.acquire(latest ? static_cast<std::size_t>(n) : 1, std::chrono::nanoseconds::zero()));
        const auto first = latest ? view.firstSample() : begin;
        if (first < view.firstSample() || first + n > view.firstSample() + view.sampleCount()) {
            static_cast<void>(reader.release(view));
            throw std::runtime_error("Board buffer advanced during read. Use a larger buffer.");
        }
        std::uint64_t position = view.firstSample();
        for (std::size_t i = 0; i < view.partCount(); ++i) {
            const auto part = view.part(i);
            const auto partEnd = position + part.samples;
            for (auto index = std::max(first, position); index < std::min(first + n, partEnd); ++index) {
                for (int c = 0; c < rows; ++c)
                    std::memcpy(&data.at(c, static_cast<int>(index - first)),
                                part.at(static_cast<std::size_t>(c), static_cast<std::size_t>(index - position)), sizeof(double));
            }
            position = partEnd;
        }
        require_success(reader.release(view));
        lock.unlock();
        for (const auto& [index, value] : markers)
            if (index >= first && index < first + n)
                data.at(marker, static_cast<int>(index - first)) = value;
        if (!latest) {
            consumed = first + n;
            while (!markers.empty() && markers.front().first < consumed)
                markers.pop_front();
        }
        return data;
    }
};

//=============================================================================================================

BoardShim::BoardShim(int board_id, const BrainFlowInputParams& params)
: BoardShim(board_uri(board_id, params))
{
    m_impl->board = board_id;
}

BoardShim::BoardShim(std::string uri)
: m_impl(std::make_unique<Impl>())
{
    m_impl->uri = std::move(uri);
}

BoardShim::~BoardShim() = default;

void BoardShim::prepare_session()
{
    m_impl->prepare();
}

bool BoardShim::is_prepared() const noexcept
{
    return m_impl->info != nullptr;
}

void BoardShim::start_stream(int buffer_size, const std::string& streamer_params)
{
    if (!streamer_params.empty() && !m_impl->runtime)
        throw std::invalid_argument("BrainFlow streamers require a BrainFlow board. Use mne_acq stream for URI sources.");
    m_impl->start(buffer_size, streamer_params);
}

void BoardShim::stop_stream()
{
    m_impl->stop();
}

void BoardShim::release_session()
{
    auto released = std::make_unique<Impl>();
    released->board = m_impl->board;
    released->uri = m_impl->uri;
    m_impl.swap(released);
    if (released->worker.joinable())
        released->stop();
}

void BoardShim::insert_marker(double value, int preset)
{
    require_default(preset);
    m_impl->healthy();
    if (!m_impl->worker.joinable())
        throw std::logic_error("Call start_stream() before inserting a marker");
    if (!std::isfinite(value) || value == 0.0)
        throw std::invalid_argument("Markers must be finite and nonzero");
    static_cast<void>(require_row(m_impl->marker));
    if (m_impl->runtime) {
        static_cast<void>(take(m_impl->device.invoke("insert_marker", std::array<ControlValue, 1>{value})));
        return;
    }
    auto& queue = m_impl->markers;
    const auto earliest = m_impl->oldest(m_impl->buffer.stats().committed);
    while (!queue.empty() && queue.front().first < earliest)
        queue.pop_front();
    auto index = m_impl->device.stream().stats().committed - m_impl->origin;
    if (!queue.empty())
        index = std::max(index, queue.back().first + 1);
    queue.emplace_back(index, value);
}

int BoardShim::get_board_data_count(int preset) const
{
    require_default(preset);
    m_impl->healthy();
    const auto end = m_impl->buffer.stats().committed;
    return static_cast<int>(end - m_impl->oldest(end));
}

BoardData BoardShim::get_current_board_data(int num_samples, int preset) const
{
    require_default(preset);
    return m_impl->read(num_samples, true);
}

BoardData BoardShim::get_board_data(int preset)
{
    return get_board_data(std::numeric_limits<int>::max(), preset);
}

BoardData BoardShim::get_board_data(int num_datapoints, int preset)
{
    require_default(preset);
    return m_impl->read(num_datapoints, false);
}

int BoardShim::get_board_id() const
{
    if (!m_impl->board)
        throw std::logic_error("URI sessions have no numeric BrainFlow board ID");
    return *m_impl->board;
}

double BoardShim::get_sampling_rate() const
{
    m_impl->prepared();
    return m_impl->info->sfreq;
}

int BoardShim::get_num_rows() const
{
    m_impl->prepared();
    return m_impl->rows;
}

std::vector<int> BoardShim::get_eeg_channels() const
{
    m_impl->prepared();
    return m_impl->eeg;
}

int BoardShim::get_timestamp_channel() const
{
    m_impl->prepared();
    return require_row(m_impl->timestamp);
}

int BoardShim::get_marker_channel() const
{
    m_impl->prepared();
    return require_row(m_impl->marker);
}

int BoardShim::get_sampling_rate(int board_id, int preset)
{
    return describe(board_id, preset).sampling_rate;
}

int BoardShim::get_num_rows(int board_id, int preset)
{
    return static_cast<int>(describe(board_id, preset).rows);
}

std::vector<int> BoardShim::get_eeg_channels(int board_id, int preset)
{
    const auto board = describe(board_id, preset);
    const auto rows = board.role("eeg_channels");
    return {rows.begin(), rows.end()};
}

int BoardShim::get_timestamp_channel(int board_id, int preset)
{
    return single_row(describe(board_id, preset), "timestamp_channel");
}

int BoardShim::get_marker_channel(int board_id, int preset)
{
    return single_row(describe(board_id, preset), "marker_channel");
}

} // namespace mne::compat
