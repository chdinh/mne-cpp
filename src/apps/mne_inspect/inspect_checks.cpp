//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     inspect_checks.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Read-only recording checks on the original FIFF sample clock.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "inspect_library.h"

#include <mne/acq/acq.h>
#include <mne/acq/fiff/acq_fiff.h>
#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/io/io.h>
#include <mne/math/math.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace mne;

namespace
{
struct Modality
{
    const char* type;
    const char* unit;
    int unitId;
    double threshold;
};
constexpr std::array modalities{Modality{"mag", "T", FIFF_UNIT_T, 4e-12}, Modality{"grad", "T/m", FIFF_UNIT_T_M, 4e-10}, Modality{"eeg", "V", FIFF_UNIT_V, 150e-6}};

struct Sensor
{
    std::size_t row;
    std::size_t group;
    std::size_t flat = 0;
    std::size_t noisy = 0;
};

// For the six bins of interest, direct evaluation of Welch's periodogram avoids a full FFT.
// Hamming is periodic, the mean is removed before tapering and only interior positive bins are used.
struct Bin
{
    std::vector<double> cosine, sine;
    std::array<double, 3> power{};

    Bin(std::size_t n, double rate, int index)
    : cosine(n)
    , sine(n)
    {
        const double step = 2 * std::numbers::pi / static_cast<double>(n);
        const double scale = std::sqrt(2 / (rate * static_cast<double>(n) * (0.54 * 0.54 + 0.46 * 0.46 / 2)));
        for (std::size_t j = 0; j < n; ++j) {
            const double phase = step * static_cast<double>(j);
            const double weight = scale * (0.54 - 0.46 * std::cos(phase));
            cosine[j] = weight * std::cos(index * phase);
            sine[j] = weight * std::sin(index * phase);
        }
    }

    void add(std::size_t group, const std::vector<double>& centered)
    {
        const double real = std::inner_product(centered.begin(), centered.end(), cosine.begin(), 0.0);
        const double imag = std::inner_product(centered.begin(), centered.end(), sine.begin(), 0.0);
        power[group] += real * real + imag * imag;
    }
};

JSONObject coordinates(const Info& info)
{
    std::map<int, std::size_t> channels, digitization;
    for (const auto& ch : info.chs)
        ++channels[ch.coord_frame];
    for (const auto& point : info.dig)
        ++digitization[point.coord_frame];
    const auto frames = [](const auto& counts) {
        JSONArray entries;
        for (const auto& [id, count] : counts)
            entries.append(JSONObject{{"id", id}, {"name", std::string(Transform::frame_name(id))}, {"count", count}});
        return entries;
    };
    JSONArray transforms;
    std::set<std::pair<int, int>> pairs;
    const auto add = [&](const Transform& t) {
        if (!t.empty() && pairs.emplace(t.from, t.to).second)
            transforms.append(JSONObject{{"from", t.from}, {"to", t.to}, {"source", std::string(Transform::frame_name(t.from))}, {"target", std::string(Transform::frame_name(t.to))}});
    };
    for (const auto& t : info.all_coord_trans)
        add(t);
    add(info.dev_head_t);
    add(info.ctf_head_t);
    add(info.dev_ctf_t);
    add(info.dig_trans);
    const bool present = pairs.contains({FIFFV_COORD_DEVICE, FIFFV_COORD_HEAD});
    const bool meg = std::ranges::any_of(info.chs, [](const auto& ch) { return ch.kind == FIFFV_MEG_CH; });
    return JSONObject{{"id", "coordinates"}, {"label", "Device to head"}, {"detail", present ? "present" : (meg ? "missing" : "not recorded")}, {"warning", meg && !present}, {"device_to_head", present}, {"channel_frames", frames(channels)}, {"digitization_frames", frames(digitization)}, {"transforms", transforms}};
}

struct Movement
{
    std::array<std::optional<std::size_t>, 6> rows{}; // q1 to q3 (rotation), q4 to q6 (translation)
    std::array<double, 6> scale{};                    // to metres for the translation
    std::array<double, 3> first{};
    std::optional<double> maximum;

    // The unit of a translation is the metre. MNE-Python's maxwell_filter stores metres without a unit but with the
    // multiplier "deci"; a multiplier of no unit has no meaning, so it is not applied. That of a real unit is.
    bool add(const ChannelInfo& ch, std::size_t row)
    {
        const auto i = static_cast<std::size_t>(ch.kind - FIFFV_QUAT_1);
        const bool metres = ch.unit == FIFF_UNIT_M;
        if (rows[i] || (!metres && ch.unit != FIFF_UNIT_NONE))
            return false;
        rows[i] = row;
        scale[i] = metres ? std::pow(10.0, ch.unit_mul) : 1.0;
        return true;
    }

    bool observe(const Matrix<double>& block, std::size_t j)
    {
        if (!rows[3] || !rows[4] || !rows[5])
            return true;
        // All six parameters are exactly zero while no position was fitted, e.g. before the coils are switched on
        if (rows[0] && rows[1] && rows[2] && std::ranges::all_of(rows, [&](const auto& row) { return block[*row, j] == 0.0; }))
            return true;
        std::array<double, 3> delta{};
        for (std::size_t i = 0; i < 3; ++i) {
            const double value = scale[i + 3] * block[*rows[i + 3], j];
            if (!std::isfinite(value))
                return false;
            if (!maximum)
                first[i] = value;
            delta[i] = value - first[i];
        }
        maximum = std::max(maximum.value_or(0.0), 1000 * std::hypot(delta[0], delta[1], delta[2]));
        return std::isfinite(*maximum);
    }

    JSONObject summary(const Info& info) const
    {
        JSONArray frequencies;
        for (float frequency : info.hpi_coil_freqs)
            if (std::isfinite(frequency) && frequency > 0)
                frequencies.append(frequency);
        const auto coils = std::ranges::count_if(info.dig, [](const auto& point) { return point.kind == FIFFV_POINT_HPI; });
        const auto motion = maximum ? std::format("{:.2f} mm max translation", *maximum) : "translation unavailable";
        return JSONObject{{"id", "hpi"}, {"label", "Head position"}, {"detail", std::format("{} HPI points, {}", coils, motion)}, {"warning", false}, {"hpi_points", static_cast<std::int64_t>(coils)}, {"coil_frequencies_hz", frequencies}, {"max_translation_mm", maximum ? JSONValue(*maximum) : JSONValue(nullptr)}};
    }
};

struct Triggers
{
    std::optional<std::size_t> row;
    std::map<int, std::size_t> counts;
    int previous = 0;
    std::size_t total = 0;
    std::int64_t first = 0, last = 0;

    bool observe(double value, std::int64_t sample)
    {
        if (!std::isfinite(value) || value < 0 || value > std::numeric_limits<int>::max() || value != std::floor(value))
            return false;
        const int code = static_cast<int>(value);
        if (code != 0 && code != previous) {
            if (total == 0)
                first = sample;
            last = sample;
            ++counts[code];
            ++total;
        }
        previous = code;
        return true;
    }

    JSONObject summary(const Info& info) const
    {
        JSONArray byCode;
        for (const auto& [code, count] : counts)
            byCode.append(JSONObject{{"code", code}, {"count", count}});
        return JSONObject{{"id", "events"}, {"label", "Trigger events"}, {"detail", row ? std::format("{} on {}", total, info.ch_names[*row]) : "no usable stimulus channel"}, {"warning", row && total == 0}, {"channel", row ? JSONValue(info.ch_names[*row]) : JSONValue(nullptr)}, {"total", row ? JSONValue(total) : JSONValue(nullptr)}, {"counts", byCode}, {"first_sample", total ? JSONValue(first) : JSONValue(nullptr)}, {"last_sample", total ? JSONValue(last) : JSONValue(nullptr)}};
    }
};

struct Mains
{
    int target;
    double frequency;
    std::array<Bin, 3> bins;

    Mains(int hz, double rate, std::size_t n, int k)
    : target(hz)
    , frequency(rate * k / static_cast<double>(n))
    , bins{Bin(n, rate, k - 2), Bin(n, rate, k), Bin(n, rate, k + 2)}
    {
    }
};
} // namespace

Expected<JSONObject> mne::inspect_quick_checks(const InspectLibraryItem& item)
{
    const auto raw = read_raw(item.path);
    if (!raw)
        return std::unexpected(raw.error());
    const auto& info = raw->info;
    const auto first = static_cast<std::int64_t>(raw->first_samp);
    const auto length = static_cast<std::int64_t>(raw->last_samp) - first + 1;
    const double rate = info.sfreq;
    if (length < 1 || !std::isfinite(rate) || rate < 2 || rate > 100000 || info.chs.empty() || info.chs.size() != info.ch_names.size())
        return fail(ErrorCode::InvalidArgument, "Invalid FIFF sample range, channel table or sampling rate (expected 2–100000 Hz)");
    const auto n = static_cast<std::size_t>(std::lround(rate));
    const auto samples = static_cast<std::size_t>(length);
    const auto windows = samples / n;
    const auto& bads = item.info.source.contains("bads") && item.info.source.at("bads") == "sidecar" ? item.info.bads : info.bads;
    JSONArray marked;
    for (const auto& name : bads)
        marked.append(name);
    std::vector<Sensor> sensors;
    std::array<std::size_t, 3> counts{};
    Triggers triggers;
    Movement movement;
    const auto priority = [](const std::string& name) {
        // As default_stim_channel(): the 16-bit sum channel of newer systems before the one of older systems
        return name == "STI101" ? 3 : (name == "STI 101" ? 2 : (name == "STI 014" ? 1 : 0));
    };
    for (std::size_t i = 0; i < info.chs.size(); ++i) {
        const auto& ch = info.chs[i];
        if (std::ranges::contains(bads, ch.ch_name))
            continue;
        if (ch.kind == FIFFV_STIM_CH && (!triggers.row || priority(ch.ch_name) > priority(info.ch_names[*triggers.row])))
            triggers.row = i;
        if (ch.kind >= FIFFV_QUAT_1 && ch.kind <= FIFFV_QUAT_6 && !movement.add(ch, i))
            return fail(ErrorCode::InvalidArgument, "Ambiguous head position channel {}", ch.ch_name);
        const auto type = info.channel_type(static_cast<int>(i));
        for (std::size_t group = 0; group < modalities.size(); ++group) {
            if (type != modalities[group].type)
                continue;
            if (ch.unit != modalities[group].unitId || ch.unit_mul != 0)
                return fail(ErrorCode::InvalidArgument, "Expected {} for {}", modalities[group].unit, ch.ch_name);
            ++counts[group];
            sensors.push_back({i, group});
        }
    }
    if (sensors.size() > 16000000 / n || info.chs.size() > 16384)
        return fail(ErrorCode::InvalidArgument, "One second of this recording exceeds the quick check memory limit");
    std::vector<Mains> lines;
    for (int hz : {50, 60}) {
        const auto k = static_cast<int>(std::lround(hz * static_cast<double>(n) / rate));
        if (k > 2 && 2 * (k + 2) < static_cast<int>(n))
            lines.emplace_back(hz, rate, n, k);
    }
    if (!register_fiff_scheme().ok())
        return fail(ErrorCode::Io, "FIFF replay is unavailable");
    auto device = AcquisitionDevice::open(DeviceURI{"fiff", utf8_from_path(item.path), {{"realtime", "0"}, {"events", "0"}}}.toString());
    if (!device)
        return fail(ErrorCode::Io, "Cannot open recording for lossless FIFF replay");
    const auto stream = device->stream();
    const auto source = stream.info();
    if (!source || source->replayFirstSample != first || source->sfreq != rate || source->channels.size() != info.chs.size())
        return fail(ErrorCode::InvalidArgument, "FIFF replay clock or channel count differs from the header");
    for (std::size_t i = 0; i < info.chs.size(); ++i) {
        if (source->channels[i].name != info.ch_names[i])
            return fail(ErrorCode::InvalidArgument, "FIFF channel order differs from the header");
    }
    StreamReaderOptions options;
    options.gating = true;
    auto reader = stream.reader(StreamReader::ReadMode::Lossless, options);
    if (!reader || !device->start().ok())
        return fail(ErrorCode::Io, "Cannot start lossless FIFF replay");
    Matrix<double> block(info.chs.size(), 1024), window(n, sensors.size());
    std::vector<double> centered(n);
    std::size_t written = 0, flat = 0, noisy = 0;
    JSONArray examples;
    while (written < samples) {
        auto view = reader->acquire(1, std::chrono::seconds(10), 1024);
        if (!view)
            return fail(ErrorCode::Io, "FIFF replay stopped before the end of the recording");
        const auto count = view->sampleCount();
        const auto target = StridedMatrixRef<double>::columnMajor(block.data_handle(), info.chs.size(), count);
        const bool valid = count && count <= samples - written && !view->lost() && view->firstSample() == written && decode(*view, target).ok();
        if (!reader->release(*view).ok() || !valid)
            return fail(ErrorCode::Io, "Lost samples or invalid calibration during FIFF replay");
        for (std::size_t j = 0; j < count; ++j, ++written) {
            const auto sample = first + static_cast<std::int64_t>(written);
            if (triggers.row && !triggers.observe(block[*triggers.row, j], sample))
                return fail(ErrorCode::InvalidArgument, "Invalid stimulus code at sample {}", sample);
            if (!movement.observe(block, j))
                return fail(ErrorCode::InvalidArgument, "Invalid head translation at sample {}", sample);
            const auto t = written % n;
            for (std::size_t c = 0; c < sensors.size(); ++c) {
                const double value = block[sensors[c].row, j];
                if (!std::isfinite(value))
                    return fail(ErrorCode::InvalidArgument, "Nonfinite {} at sample {}", info.ch_names[sensors[c].row], sample);
                window[t, c] = value;
            }
            if (t + 1 != n)
                continue;
            for (std::size_t c = 0; c < sensors.size(); ++c) {
                auto& sensor = sensors[c];
                const auto& modality = modalities[sensor.group];
                double sum = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    centered[i] = window[i, c];
                    sum += centered[i];
                }
                const auto [low, high] = std::ranges::minmax_element(centered);
                const double peak = *high - *low;
                if (!std::isfinite(peak) || !std::isfinite(sum))
                    return fail(ErrorCode::InvalidArgument, "Invalid amplitude on {}", info.ch_names[sensor.row]);
                if (peak == 0 || peak > modality.threshold) {
                    if (peak == 0) {
                        ++sensor.flat;
                        ++flat;
                    } else {
                        ++sensor.noisy;
                        ++noisy;
                    }
                    if (examples.size() < 64)
                        examples.append(JSONObject{{"channel", info.ch_names[sensor.row]}, {"first_sample", sample + 1 - static_cast<std::int64_t>(n)}, {"last_sample", sample}, {"kind", peak == 0 ? "flat" : "noisy"}, {"peak_to_peak", peak}, {"unit", modality.unit}});
                }
                const double mean = sum / static_cast<double>(n);
                for (double& value : centered)
                    value -= mean;
                for (auto& line : lines)
                    for (auto& bin : line.bins)
                        bin.add(sensor.group, centered);
            }
        }
    }
    device->close();
    JSONArray candidates, limits, spectrum;
    for (const auto& sensor : sensors) {
        if (windows && 2 * (sensor.flat + sensor.noisy) >= windows)
            candidates.append(JSONObject{{"channel", info.ch_names[sensor.row]}, {"flat", sensor.flat}, {"noisy", sensor.noisy}});
    }
    std::optional<double> strongest;
    std::string detail = "insufficient data";
    for (std::size_t group = 0; group < modalities.size(); ++group) {
        if (!counts[group])
            continue;
        const auto& modality = modalities[group];
        limits.append(JSONObject{{"type", modality.type}, {"channels", counts[group]}, {"unit", modality.unit}, {"threshold", modality.threshold}});
        if (!windows)
            continue;
        for (const auto& line : lines) {
            const double divisor = static_cast<double>(windows) * static_cast<double>(counts[group]);
            const double density = line.bins[1].power[group] / divisor;
            const double reference = (line.bins[0].power[group] + line.bins[2].power[group]) / (2 * divisor);
            if (!std::isfinite(density) || !std::isfinite(reference))
                return fail(ErrorCode::InvalidArgument, "Power spectral density overflow");
            const bool defined = density > 0 && reference > 0;
            const double db = defined ? 10 * (std::log10(density) - std::log10(reference)) : 0.0;
            if (defined && (!strongest || db > *strongest)) {
                strongest = db;
                detail = std::format("{} Hz {} {:+.1f} dB", line.target, modality.type, db);
            }
            spectrum.append(JSONObject{{"type", modality.type}, {"unit", std::format("({})²/Hz", modality.unit)}, {"target_hz", line.target}, {"bin_hz", line.frequency}, {"psd", density}, {"reference_psd", reference}, {"excess_db", defined ? JSONValue(db) : JSONValue(nullptr)}});
        }
    }
    const bool usable = windows && !sensors.empty();
    JSONArray checks;
    checks.append(JSONObject{{"id", "bad_channels"}, {"label", "Bad channels"}, {"detail", std::format("{} marked, {} candidates", marked.size(), candidates.size())}, {"warning", marked.size() != 0 || candidates.size() != 0}, {"marked", marked}, {"candidates", candidates}});
    checks.append(JSONObject{{"id", "segments"}, {"label", "Channel windows"}, {"detail", usable ? std::format("{} flat, {} noisy", flat, noisy) : "insufficient data"}, {"warning", flat > 0 || noisy > 0}, {"available", usable}, {"flat", flat}, {"noisy", noisy}, {"limits", limits}, {"examples", examples}, {"truncated", flat + noisy > examples.size()}});
    checks.append(JSONObject{{"id", "line_noise"}, {"label", "Strongest line"}, {"detail", detail}, {"warning", strongest && *strongest >= 10}, {"spectrum", spectrum}});
    checks.append(triggers.summary(info));
    checks.append(movement.summary(info));
    checks.append(coordinates(info));
    return JSONObject{{"item", item.id}, {"first_sample", first}, {"samples", samples}, {"sfreq", rate}, {"window_samples", n}, {"windows", windows}, {"remainder_samples", samples % n}, {"checks", checks}};
}
