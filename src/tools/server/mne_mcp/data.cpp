//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     data.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Registry commands for opening, inspecting and previewing local raw recordings.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "data.h"
#include "cli_tools.h"
#include <mne/core/core.h>
#include <mne/engine/engine.h>
#include <mne/io/bids/bids_const.h>
#include <mne/io/io.h>
#include <mne/math/math.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <map>
#include <mutex>
#include <fstream>
#include <iterator>
#include <limits>
#include <type_traits>
#include <variant>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace mne;
namespace fs = std::filesystem;

namespace mcpgateway
{
namespace
{

using Roots = std::vector<fs::path>;

bool inside(const fs::path& path, const fs::path& root)
{
    const auto relative = path.lexically_relative(root);
    return !relative.empty() && *relative.begin() != "..";
}

Roots existing_roots(const Roots& provided)
{
    Roots roots;
    for (const auto& root : provided) {
        std::error_code error;
        const auto resolved = fs::canonical(root, error);
        if (!error && fs::is_directory(resolved, error)) {
            roots.push_back(resolved);
        }
    }
    return roots;
}

/**
 * A path below a folder as the person named it in @p granted, moved below the folder that name stands for: on macOS
 * /tmp and /var are links, so the paths of a granted /tmp/study are those of /private/tmp/study. Only the granted
 * prefix is replaced. permitted() checks everything below it as ever, links and parent navigation included.
 */
fs::path below_granted(const Roots& granted, const fs::path& requested)
{
    if (!requested.is_absolute()) {
        return requested;
    }
    for (const auto& root : granted) {
        std::error_code error;
        const auto target = fs::canonical(root, error);
        if (error || target == root) {
            continue;
        }
        const auto relative = requested.lexically_relative(root.lexically_normal());
        if (relative == ".") {
            return target;
        }
        if (!relative.empty() && *relative.begin() != "..") {
            return target / relative;
        }
    }
    return requested;
}

/** Resolve one component at a time. Never follow a link, inspect a named pipe or accept parent navigation. */
fs::path permitted(const Roots& roots, const fs::path& requested, bool output = false)
{
    if (roots.empty() || requested.empty() || utf8_from_path(requested).contains('\0')) {
        return {};
    }
    if (requested.has_root_name() && !requested.is_absolute()) {
        return {};
    }
    const auto path = requested.is_absolute() ? requested : roots.front() / requested;
    for (const auto& part : path.relative_path()) {
        const auto name = utf8_from_path(part);
        if (name == ".." || name.contains(':') || (name != "." && (name.ends_with('.') || name.ends_with(' ')))) {
            return {};
        }
    }
    for (const auto& root : roots) {
        const auto normal = path.lexically_normal();
        if (normal == root) {
            return output ? fs::path{} : root;
        }
        if (!inside(normal, root)) {
            continue;
        }
        auto current = root;
        std::error_code error;
        for (const auto& part : normal.lexically_relative(root)) {
            current /= part;
            const auto status = fs::symlink_status(current, error);
            if (output && current == normal && status.type() == fs::file_type::not_found) {
                return current;
            }
            if (error || fs::is_symlink(status) || (!fs::is_regular_file(status) && !fs::is_directory(status))) {
                return {};
            }
            const auto canonical = fs::canonical(current, error);
            if (error || canonical != current.lexically_normal() || !inside(canonical, root)) {
                return {};
            }
        }
        return output ? fs::path{} : normal;
    }
    return {};
}

std::unexpected<CommandError> refused(std::string message, std::string hint)
{
    return std::unexpected(CommandError{"forbidden", std::move(message), std::move(hint)});
}

std::unexpected<CommandError> invalid(std::string message)
{
    return std::unexpected(CommandError{"invalid_params", std::move(message), "Check the action parameters in mne_data."});
}

struct Dependency
{
    fs::path file;
    fs::file_time_type modified;
    std::uintmax_t bytes;
};

struct Recording
{
    Raw raw;
    fs::path file;
    fs::file_time_type modified;
    std::uintmax_t bytes = 0;
    JSONArray markers;
    JSONObject bids;
    std::vector<std::string> bidsUnits;
    std::vector<Dependency> dependencies;
    std::string markerDataFile;          /**< Data file named by a BrainVision marker file if it is another one. */
    std::vector<std::string> companions; /**< BrainVision data and optional markers, before BIDS metadata. */

    bool remember(const fs::path& input)
    {
        std::error_code error;
        if (input.empty() || !fs::is_regular_file(input, error)) {
            return false;
        }
        const auto timestamp = fs::last_write_time(input, error);
        if (error) {
            return false;
        }
        const auto size = fs::file_size(input, error);
        if (error) {
            return false;
        }
        dependencies.push_back({input, timestamp, size});
        return true;
    }

    [[nodiscard]] JSONObject summary(const std::string& handle) const
    {
        return JSONObject{{"handle", handle}, {"file", utf8_from_path(file)}, {"channels", raw.info.nchan}, {"sfreq_hz", raw.info.sfreq}, {"first_sample", raw.first_samp}, {"last_sample", raw.last_samp}, {"samples", static_cast<std::int64_t>(raw.last_samp) - raw.first_samp + 1}};
    }

    [[nodiscard]] bool unchanged(const Roots& roots) const
    {
        std::error_code error;
        return permitted(roots, file) == file && fs::last_write_time(file, error) == modified && !error && fs::file_size(file, error) == bytes && !error &&
            std::ranges::all_of(dependencies, [&](const Dependency& input) {
                   return permitted(roots, input.file) == input.file && fs::last_write_time(input.file, error) == input.modified && !error &&
                       fs::file_size(input.file, error) == input.bytes && !error;
               });
    }
};

std::expected<void, CommandError> read_bids_table(Recording& recording, const fs::path& file, bool channels)
{
    std::vector<std::string> headers;
    const auto rows = BIDSTSVFile::read_tsv(file, headers);
    const auto has = [&](std::string_view column) {
        return std::ranges::find(headers, column) != headers.end();
    };
    if (std::set<std::string>(headers.begin(), headers.end()).size() != headers.size() ||
        std::ranges::any_of(rows, [&](const BIDSTSVRow& row) { return row.size() != headers.size(); })) {
        return invalid("BIDS sidecar columns must be distinct and complete. Use n/a for missing values.");
    }
    auto& raw = recording.raw;
    if (channels) {
        if (!has("name") || !has("type") || !has("units") || rows.size() != raw.info.chs.size()) {
            return invalid("BIDS channels.tsv needs name, type and units for every recording channel.");
        }
        StringList bads;
        for (std::size_t index = 0; index < rows.size(); ++index) {
            const auto& row = rows[index];
            if (BIDSTSVFile::value(row, "name") != raw.info.chs[index].ch_name) {
                return invalid(std::format("BIDS channel {} does not match the recording. Keep channel names and order unchanged.", index + 1));
            }
            recording.bidsUnits.emplace_back(BIDSTSVFile::value(row, "units"));
            const auto type = BIDSTSVFile::value(row, "type");
            const auto kind = std::ranges::find_if(BIDS_TYPE_TO_FIFF_KIND, [&](const auto& entry) { return iequals(entry.first, type); });
            if (kind != BIDS_TYPE_TO_FIFF_KIND.end()) {
                raw.info.chs[index].kind = kind->second;
            }
            const auto status = BIDSTSVFile::value(row, "status", "n/a");
            if (iequals(status, "bad")) {
                bads.push_back(raw.info.chs[index].ch_name);
            } else if (!iequals(status, "good") && status != "n/a") {
                return invalid(std::format("Invalid BIDS status for channel {}. Use good, bad or n/a.", index + 1));
            }
        }
        if (has("status")) {
            recording.bids.insert("recording_bads", JSONArray::from_string_list(raw.info.bads));
            raw.info.bads = std::move(bads);
        }
        return {};
    }
    if (!has("onset") || !has("duration") || rows.size() > 10000) {
        return invalid("BIDS events.tsv needs onset and duration in seconds and at most 10000 rows per inspection.");
    }
    JSONArray events;
    std::size_t line = 1;
    for (const auto& row : rows) {
        ++line;
        const auto field = [&](const char* key) {
            return BIDSTSVFile::value(row, key, "n/a");
        };
        const auto onset = mne::to_double(field("onset"));
        const auto duration = mne::to_double(field("duration"));
        const auto sample = mne::to_int(field("sample"));
        if ((field("onset") != "n/a" && (!onset || !std::isfinite(*onset))) ||
            (field("duration") != "n/a" && (!duration || !std::isfinite(*duration) || *duration < 0)) ||
            (field("sample") != "n/a" && !sample)) {
            return invalid(std::format("Invalid BIDS event timing on line {}. Use seconds for onset and nonnegative duration, and integer sample offsets.", line));
        }
        JSONObject event{{"onset_s", onset ? JSONValue(*onset) : JSONValue(nullptr)},
                         {"duration_s", duration ? JSONValue(*duration) : JSONValue(nullptr)}};
        for (const char* key : {"trial_type", "value"}) {
            if (field(key) != "n/a") {
                event.insert(key, std::string(field(key)));
            }
        }
        if (sample || onset) {
            const double offset = onset ? *onset * raw.info.sfreq : static_cast<double>(*sample);
            if (std::abs(offset) > 0x1p52 || (sample && std::abs(offset - *sample) > 0.5)) {
                return invalid(std::format("BIDS onset and sample disagree on line {}. Sample offsets start at zero in this recording.", line));
            }
            // Keep fractional onset seconds. Sample positions use the nearest sample, ties to even.
            const auto relative = sample ? static_cast<std::int64_t>(*sample) : static_cast<std::int64_t>(std::nearbyint(offset));
            event.insert("sample_offset", relative);
            event.insert("sample", static_cast<std::int64_t>(raw.first_samp) + relative);
        }
        events.append(std::move(event));
    }
    recording.bids.insert("events", events);
    return {};
}

std::expected<void, CommandError> read_bids_sidecars(Recording& recording, const fs::path& root)
{
    const auto stem = utf8_from_path(recording.file.stem());
    if (!stem.ends_with("_meg") && !stem.ends_with("_eeg") && !stem.ends_with("_ieeg")) {
        return {};
    }
    const auto files = BIDSDataset::sidecars(root, recording.file);
    if (!files) {
        return invalid(files.error().what());
    }
    auto paths = files->recording_json;
    paths.insert(paths.end(), files->coordsystem_json.begin(), files->coordsystem_json.end());
    for (const auto& table : {files->channels, files->events, files->electrodes}) {
        if (!table.empty()) {
            paths.push_back(table);
        }
    }
    JSONArray names;
    JSONObject metadata;
    JSONObject coordinateFields;
    for (const auto& path : paths) {
        if (permitted({root}, path) != path || !recording.remember(path)) {
            return refused("A BIDS sidecar is unavailable.", "Use regular files inside the selected dataset without links.");
        }
        if (recording.dependencies.back().bytes > 1024 * 1024) {
            return invalid("A BIDS sidecar exceeds the 1 MiB inspection limit. Open the raw file directly to inspect its header alone.");
        }
        names.append(utf8_from_path(path.lexically_relative(root)));
        if (path == files->electrodes) {
            std::vector<std::string> headers;
            const auto rows = BIDSTSVFile::read_tsv(path, headers);
            if (rows.empty() || !std::ranges::contains(headers, "name") || !std::ranges::contains(headers, "x") ||
                !std::ranges::contains(headers, "y") || !std::ranges::contains(headers, "z") ||
                std::set<std::string>(headers.begin(), headers.end()).size() != headers.size()) {
                return invalid("BIDS electrodes.tsv needs distinct name, x, y and z columns and at least one electrode.");
            }
            std::vector<BIDSElectrode> electrodes;
            electrodes.reserve(rows.size());
            for (const auto& row : rows) {
                if (row.size() != headers.size()) {
                    return invalid("Incomplete row in electrodes.tsv. Use n/a for missing coordinates.");
                }
                auto& point = electrodes.emplace_back();
                point.name = BIDSTSVFile::value(row, "name");
                point.x = BIDSTSVFile::value(row, "x");
                point.y = BIDSTSVFile::value(row, "y");
                point.z = BIDSTSVFile::value(row, "z");
            }
            const auto coordinates = BIDSCoordinateSystem::from_json(coordinateFields, stem.substr(stem.rfind('_') + 1));
            if (const auto applied = BIDSRawData::apply_electrodes(recording.raw.info, electrodes, coordinates); !applied) {
                return invalid(applied.error().what());
            }
            recording.bids.insert("coordinate_system", coordinates.system);
            recording.bids.insert("coordinate_units", coordinates.units);
            continue;
        }
        if (path == files->channels || path == files->events) {
            if (const auto result = read_bids_table(recording, path, path == files->channels); !result) {
                return result;
            }
            continue;
        }
        std::ifstream input(path, std::ios::binary);
        const std::string json{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
        const auto doc = JSONDocument::from_json(json);
        if (!doc.is_object()) {
            return invalid("The recording's BIDS JSON sidecar is not a JSON object.");
        }
        auto& fields = std::ranges::contains(files->coordsystem_json, path) ? coordinateFields : metadata;
        for (const auto& [key, value] : doc.object()) {
            fields.insert(key, value);
        }
    }
    const auto rate = metadata.value("SamplingFrequency");
    if (!rate.is_undefined() && rate.to_string() != "n/a" && (!rate.is_number() || !std::isfinite(rate.to_double()) || static_cast<float>(rate.to_double()) != recording.raw.info.sfreq)) {
        return invalid("BIDS SamplingFrequency disagrees with the recording. Check that the selected file and sidecars belong together.");
    }
    const auto line = metadata.value("PowerLineFrequency");
    if (!line.is_undefined() && line.to_string() != "n/a") {
        if (!line.is_number() || !std::isfinite(line.to_double()) || line.to_double() <= 0.0) {
            return invalid("BIDS PowerLineFrequency must be a positive number in Hz or n/a.");
        }
        recording.bids.insert("power_line_frequency_hz", line);
    }
    if (!names.empty()) {
        recording.bids.insert("sidecars", names);
    }
    return {};
}

JSONObject object_of(const JSONObject& properties, const JSONArray& required)
{
    return JSONObject{{"type", "object"}, {"properties", properties}, {"required", required}, {"additionalProperties", false}};
}

JSONObject text_field(std::string_view description)
{
    return JSONObject{{"type", "string"}, {"description", std::string(description)}, {"minLength", 1}};
}

JSONObject number_field(std::string_view description, int minimum, int maximum)
{
    return JSONObject{{"type", "integer"}, {"description", std::string(description)}, {"minimum", minimum}, {"maximum", maximum}};
}

} // namespace

struct MCPData::State
{
    Roots granted;
    Roots readable;
    Roots writable;
    const MCPCallContext* active = nullptr; /**< Borrowed only for a synchronous registry invocation under mutex. */
    std::mutex mutex;
    std::map<std::string, Recording> recordings;
    std::uint64_t next = 1;
    CommandRegistry registry;

    State(const Roots& readRoots, const Roots& writeRoots);
    [[nodiscard]] bool roots_valid() const;
    CommandOutcome open(const JSONObject& params);
    CommandOutcome inspect(const JSONObject& params, const Recording& recording) const;
    CommandOutcome preview(const JSONObject& params, const Recording& recording) const;
    CommandOutcome events(const JSONObject& params, const Recording& recording) const;
    CommandOutcome save(const JSONObject& params, const Recording& recording) const;
    CommandOutcome run(const std::string& action, const JSONObject& params);
};

MCPData::State::State(const Roots& readRoots, const Roots& writeRoots)
: granted(readRoots)
, readable(existing_roots(readRoots))
, writable(existing_roots(writeRoots))
{
    granted.insert(granted.end(), writeRoots.begin(), writeRoots.end());
    readable.insert(readable.end(), writable.begin(), writable.end());
    const auto handle = text_field("The handle returned by open in this session.");
    const JSONObject strings{{"type", "array"}, {"items", text_field("Channel name.")}, {"minItems", 1}, {"maxItems", 64}};
    const JSONObject text{{"type", "string"}};
    const JSONObject integer{{"type", "integer"}};
    const JSONObject number{{"type", "number"}};
    const JSONObject array{{"type", "array"}};
    const JSONObject summary{{"handle", text}, {"file", text}, {"channels", integer}, {"sfreq_hz", number}, {"first_sample", integer}, {"last_sample", integer}, {"samples", integer}};
    std::vector<CommandEntry> commands;
    const auto add = [&](const std::string& action, const std::string& description, const JSONObject& params, const JSONObject& results, std::uint32_t effects) {
        JSONArray required;
        for (const auto& key : results.keys()) {
            required.append(key);
        }
        commands.push_back(CommandEntry{.id = "data." + action, .label = action, .group = "Data", .description = description, .params = params, .result = object_of(results, required), .effects = effects, .handler = [this, action](const JSONObject& values) { return run(action, values); }});
    };
    add("open", "Open a raw FIFF, EDF, BDF or BrainVision file, or name a BIDS folder and a recording within it.",
        object_of(JSONObject{{"file", text_field("Input file or BIDS root within a --read-root.")},
                             {"recording", text_field("For BIDS, the relative path of one raw recording.")}},
                  {"file"}),
        summary, EffectConfigure);
    JSONObject details = summary;
    for (const auto* key : {"channel_info", "bads", "annotations", "markers", "projectors", "digitization"}) {
        details.insert(key, array);
    }
    details.insert("companion_files", JSONObject{{"type", "array"}, {"items", text}, {"description", "BrainVision data and optional marker filenames. Confirm both names before copying."}});
    details.insert("marker_data_file", JSONObject{{"type", "string"}, {"description", "Data file the BrainVision marker file names if it is not the header's, else empty. If set, ask whether the recording was renamed before trusting the markers."}});
    details.insert("bids", JSONObject{{"type", "object"}, {"description", "Inherited BIDS sidecars when supplied. Event sample is absolute, sample_offset and onset_s start at the first stored sample."}});
    add("inspect", "Inspect channels, bads, annotations with absolute sample and relative onset_s, markers, projectors, digitization and inherited BIDS sidecars.",
        object_of(JSONObject{{"handle", handle}}, {"handle"}), details, EffectObserve);
    const auto offset = number_field("Sample offset from recording start, default 0. Omit for a preview by absolute sample.", 0, 2147483647);
    const auto transition = JSONObject{{"type", "string"}, {"enum", JSONArray{"onset", "increasing", "rising", "step"}}, {"description", "onset (default) includes changes to nonzero codes, increasing only to larger codes as in mne_raw_to_bids, rising only from zero, step every change."}};
    const auto event = object_of(JSONObject{{"sample", integer}, {"sample_offset", integer}, {"onset_s", number}, {"previous", integer}, {"code", integer}}, {"sample", "sample_offset", "onset_s", "previous", "code"});
    add("events", "Find recorded stimulus changes, scanning up to 65536 samples per page. When has_more, repeat with start = next_start even for an empty page. Pass an event sample to preview.",
        object_of(JSONObject{{"handle", handle}, {"channel", text_field("Exact stimulus channel name from inspect.")}, {"start", offset}, {"transition", transition}, {"mask", JSONObject{{"type", "integer"}, {"minimum", 1}, {"maximum", std::int64_t{4294967295}}, {"description", "Bitwise AND applied before comparing integer codes, default all bits."}}}, {"limit", number_field("Maximum events per page, default 256.", 1, 1024)}}, {"handle", "channel"}),
        JSONObject{{"handle", text}, {"channel", text}, {"transition", transition}, {"mask", integer}, {"sfreq_hz", number}, {"first_sample", integer}, {"last_sample", integer}, {"next_start", integer}, {"has_more", JSONObject{{"type", "boolean"}}}, {"events", JSONObject{{"type", "array"}, {"items", event}}}}, EffectObserve);
    add("preview", "Read calibrated samples and times_s from recording start. Use start for an offset or sample to jump to an event. Select up to 64 channels in order, or use the first eight.",
        object_of(JSONObject{{"handle", handle}, {"start", offset}, {"sample", number_field("Absolute sample number from inspect. Omit with start.", std::numeric_limits<int>::min(), std::numeric_limits<int>::max())}, {"before", number_field("Include this many samples before sample in the total count, default 0. Requires sample.", 0, 4095)}, {"count", number_field("Number of samples, default up to 128.", 1, 4096)}, {"channels", strings}}, {"handle"}),
        JSONObject{{"handle", text}, {"sfreq_hz", number}, {"first_sample", integer}, {"last_sample", integer}, {"sample_offset", integer}, {"first_acquisition_s", number}, {"times_s", JSONObject{{"type", "array"}, {"items", number}}}, {"channel_info", array}, {"data", array}}, EffectObserve);
    if (!writable.empty()) {
        add("save", "Save a byte-for-byte copy within a --write-root. For BrainVision, review inspect.companion_files and pass these names as companions to copy them next to the new header.",
            object_of(JSONObject{{"handle", handle}, {"output", text_field("New file with the same extension as the input.")}, {"companions", JSONObject{{"type", "array"}, {"items", text_field("BrainVision companion filename. Keep the names and order returned by inspect.")}, {"minItems", 1}, {"maxItems", 2}}}}, {"handle", "output"}),
            JSONObject{{"handle", text}, {"file", text}, {"files", JSONObject{{"type", "array"}, {"items", text}}}, {"bytes", integer}}, EffectWriteFile);
    }
    add("close", "Release a recording and invalidate its handle.", object_of(JSONObject{{"handle", handle}}, {"handle"}), JSONObject{{"handle", text}}, EffectConfigure);
    if (!registry.add_all(std::move(commands))) {
        throw std::logic_error("Cannot register the gateway's data commands.");
    }
}

bool MCPData::State::roots_valid() const
{
    // Match the exact destinations at startup, including grants through a
    // link. A newly appearing directory must not become a fresh grant.
    return granted.size() == readable.size() && existing_roots(granted) == readable;
}

CommandOutcome MCPData::State::open(const JSONObject& params)
{
    if (recordings.size() >= 16) {
        return invalid("Close a recording before opening another. This session already holds 16 recordings.");
    }
    fs::path file = permitted(readable, below_granted(granted, path_from_utf8(params["file"].to_string())));
    std::error_code error;
    if (file.empty()) {
        return refused("The requested input is unavailable or outside the read roots.", "Use an existing path under --read-root without links or parent navigation.");
    }
    Recording recording;
    fs::path datasetRoot;
    if (fs::is_directory(file, error)) {
        datasetRoot = file;
        const auto relative = path_from_utf8(params["recording"].to_string());
        if (relative.empty() || relative.has_root_path()) {
            return invalid("Specify the path of a recording relative to the BIDS dataset root.");
        }
        const auto description = permitted({file}, "dataset_description.json");
        if (!recording.remember(description) || recording.dependencies.back().bytes > 1024 * 1024) {
            return invalid("The BIDS folder must contain dataset_description.json.");
        }
        std::ifstream input(description, std::ios::binary);
        const std::string json{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
        const auto dataset = JSONDocument::from_json(json);
        if (!dataset.is_object() || dataset["BIDSVersion"].to_string().empty() || dataset["Name"].to_string().empty()) {
            return invalid("The BIDS dataset description needs a Name and BIDSVersion.");
        }
        file = permitted({file}, relative);
    } else if (params.contains("recording")) {
        return invalid("Use recording only with a BIDS folder.");
    }
    if (file.empty() || !fs::is_regular_file(file, error)) {
        return refused("The recording is unavailable.", "Choose a regular file within the permitted folder.");
    }
    recording.file = file;
    recording.modified = fs::last_write_time(file, error);
    if (error) {
        return invalid("Cannot inspect the input recording.");
    }
    recording.bytes = fs::file_size(file, error);
    if (error || recording.bytes == 0) {
        return invalid("The recording is empty or unavailable.");
    }
    const auto extension = utf8_from_path(file.extension());
    if (iequals(extension, ".vhdr") || iequals(extension, ".ahdr")) {
        auto reader = std::make_unique<BrainVisionReader>();
        bool denied = false;
        if (!reader->open_checked(file, [&](const fs::path& input) {
                // A header may name its files by the path of a granted link, as the caller may name the header
                const auto requested = below_granted(granted, input);
                auto path = datasetRoot.empty() ? permitted(readable, requested) : permitted({datasetRoot}, requested);
                if (!recording.remember(path)) {
                    denied = true;
                    return fs::path{};
                }
                return path;
            })) {
            if (denied) {
                return refused("A BrainVision header, data file or marker file is unavailable.", "Place all recording files under --read-root without links.");
            }
            return std::unexpected(CommandError{"invalid_params", "Cannot open the BrainVision recording.", "Check that the header names one data file, that the data hold complete frames and that every marker has a numeric position, duration and channel."});
        }
        for (const auto& part : recording.dependencies) {
            if (part.file != file) {
                recording.companions.push_back(utf8_from_path(part.file.filename()));
            }
        }
        for (const auto& marker : reader->markers()) {
            recording.markers.append(JSONObject{{"type", marker.type}, {"description", marker.description}, {"sample", static_cast<std::int64_t>(marker.position)}, {"duration_samples", static_cast<std::int64_t>(marker.duration)}, {"channel", marker.channel}});
        }
        recording.markerDataFile = reader->marker_data_file();
        recording.raw = reader->to_raw();
        recording.raw.annotations = reader->annotations();
        recording.raw.source = std::make_unique<RawReaderSource>(std::move(reader));
    } else {
        if (!iequals(extension, ".fif") && !iequals(extension, ".edf") && !iequals(extension, ".bdf")) {
            return invalid("Choose a raw FIFF, EDF, BDF or BrainVision header file.");
        }
        auto raw = read_raw(file);
        if (!raw) {
            return std::unexpected(CommandError{"format", raw.error().what(), "Choose a readable raw recording."});
        }
        recording.raw = std::move(*raw);
        if (const auto* source = fiff_raw_source(recording.raw)) {
            const auto& tree = source->file->dirtree();
            if (!tree || !tree->dir_tree_find(FIFFB_REF).empty()) {
                return std::unexpected(CommandError{"unsupported", "A linked FIFF part is not a complete recording.", "Open a single-file recording. The gateway does not follow FIFF links."});
            }
        }
    }
    const auto& raw = recording.raw;
    if (raw.info.nchan <= 0 || raw.info.chs.size() != static_cast<std::size_t>(raw.info.nchan) || raw.info.ch_names.size() != raw.info.chs.size() || raw.last_samp < raw.first_samp ||
        !std::isfinite(raw.info.sfreq) || raw.info.sfreq <= 0 || !recording.unchanged(readable)) {
        return invalid("The recording changed or has invalid channel or sample metadata.");
    }
    if (!datasetRoot.empty()) {
        if (const auto sidecars = read_bids_sidecars(recording, datasetRoot); !sidecars) {
            return std::unexpected(sidecars.error());
        }
        if (!recording.unchanged(readable)) {
            return invalid("The selected BIDS recording changed while opening it. Try again.");
        }
    }
    const auto handle = std::format("raw-{}", next++);
    auto result = recording.summary(handle);
    recordings.emplace(handle, std::move(recording));
    return result;
}

namespace
{
JSONObject channel_info(const Recording& recording, int index)
{
    const auto& info = recording.raw.info;
    const auto& channel = info.chs[static_cast<std::size_t>(index)];
    JSONObject item{{"name", channel.ch_name}, {"type", info.channel_type(index)}, {"fiff_unit", channel.unit}};
    if (!recording.bidsUnits.empty()) {
        item.insert("bids_units", recording.bidsUnits[static_cast<std::size_t>(index)]);
    }
    if (channel.kind == FIFFV_EEG_CH || channel.kind == FIFFV_SEEG_CH || channel.kind == FIFFV_ECOG_CH || channel.kind == FIFFV_DBS_CH) {
        const auto& position = channel.chpos.r0;
        if (std::isfinite(position[0]) && std::isfinite(position[1]) && std::isfinite(position[2]) &&
            (recording.bids.contains("coordinate_system") || position[0] != 0.0f || position[1] != 0.0f || position[2] != 0.0f)) {
            item.insert("position_m", JSONArray{position[0], position[1], position[2]});
            item.insert("fiff_coord_frame", channel.coord_frame);
        }
    }
    return item;
}
} // namespace

CommandOutcome MCPData::State::inspect(const JSONObject& params, const Recording& recording) const
{
    const auto& raw = recording.raw;
    JSONObject result = recording.summary(params["handle"].to_std_string());
    JSONArray channels, bads, annotations, projs, points;
    for (int i = 0; i < raw.info.nchan; ++i) {
        channels.append(channel_info(recording, i));
    }
    for (const auto& bad : raw.info.bads) {
        bads.append(bad);
    }
    const double firstTime = static_cast<double>(raw.first_samp) / raw.info.sfreq;
    for (const auto& annotation : raw.annotations) {
        const double onset = annotation.onset - firstTime;
        const double offset = onset * raw.info.sfreq;
        if (!std::isfinite(offset) || std::abs(offset) > 0x1p52 || !std::isfinite(annotation.duration) || annotation.duration < 0) {
            return invalid("An annotation has invalid onset or duration. Check its time origin and units in seconds.");
        }
        // Keep sub-sample timing and use MNE's nearest (ties-to-even) index for navigation.
        const auto relative = static_cast<std::int64_t>(std::nearbyint(offset));
        JSONArray names;
        for (const auto& name : annotation.ch_names) {
            names.append(name);
        }
        JSONObject extras;
        for (const auto& [key, value] : annotation.extras) {
            extras.insert(key, std::visit([](const auto& field) -> JSONValue {
                              if constexpr (std::is_same_v<std::decay_t<decltype(field)>, std::monostate>) {
                                  return nullptr;
                              } else {
                                  return field;
                              }
                          },
                                          value));
        }
        annotations.append(JSONObject{{"onset_acquisition_s", annotation.onset}, {"onset_s", onset}, {"sample_offset", relative}, {"sample", raw.first_samp + relative}, {"duration_s", annotation.duration}, {"description", annotation.description}, {"channels", names}, {"extras", extras}});
    }
    for (const auto& projector : raw.info.projs) {
        projs.append(JSONObject{{"description", projector.desc}, {"active", projector.active}, {"kind", projector.kind}});
    }
    for (const auto& point : raw.info.dig) {
        points.append(JSONObject{{"kind", point.kind}, {"ident", point.ident}, {"fiff_coord_frame", point.coord_frame}, {"position_m", JSONArray{point.r[0], point.r[1], point.r[2]}}});
    }
    result.insert("channel_info", channels);
    result.insert("bads", bads);
    result.insert("annotations", annotations);
    result.insert("markers", recording.markers);
    result.insert("companion_files", JSONArray::from_string_list(recording.companions));
    result.insert("marker_data_file", recording.markerDataFile);
    result.insert("projectors", projs);
    result.insert("digitization", points);
    result.insert("bids", recording.bids);
    return result;
}

CommandOutcome MCPData::State::preview(const JSONObject& params, const Recording& recording) const
{
    const Raw& raw = recording.raw;
    const bool absolute = params.contains("sample");
    if (absolute && params.contains("start")) {
        return invalid("Choose either an absolute sample or a start offset, not both.");
    }
    if (!absolute && params.contains("before")) {
        return invalid("Use before with the absolute sample of an event. The count includes the earlier samples.");
    }
    const auto before = params["before"].to_integer();
    const auto start = absolute ? params["sample"].to_integer() - raw.first_samp - before : params["start"].to_integer();
    const auto first = raw.first_samp + start;
    const auto available = static_cast<std::int64_t>(raw.last_samp) - first + 1;
    const auto count = params["count"].to_integer(std::min<std::int64_t>(128, available));
    if (start < 0 || count < 1 || count > 4096 || count > available) {
        return invalid(std::format("Choose a preview within samples {} through {} inclusive. Reduce before or count to stay in the recording.", raw.first_samp, raw.last_samp));
    }
    if (before < 0 || before >= count) {
        return invalid("Choose before smaller than count so that the requested sample is inside the preview.");
    }
    std::vector<int> picks;
    if (params.contains("channels")) {
        for (const auto& requested : params["channels"].to_array()) {
            int found = -1;
            for (int i = 0; i < raw.info.nchan; ++i) {
                if (raw.info.chs[static_cast<std::size_t>(i)].ch_name == requested.to_string()) {
                    if (found >= 0) {
                        return invalid("A requested channel name is ambiguous in this recording.");
                    }
                    found = i;
                }
            }
            if (found < 0 || std::ranges::contains(picks, found)) {
                return invalid("Channel names must be unique and present in the recording. Use inspect for available names.");
            }
            picks.push_back(found);
        }
    } else {
        for (int i = 0; i < std::min(8, raw.info.nchan); ++i) {
            picks.push_back(i);
        }
    }
    const auto samples = static_cast<std::size_t>(count);
    if (picks.empty() || picks.size() > 64 || picks.size() * samples > 65536) {
        return invalid("Request one to 64 channels and at most 65536 values per preview.");
    }
    Matrix<double> values(picks.size(), samples);
    if (auto read = raw.read_samples(values.view(), static_cast<std::size_t>(start), picks); !read) {
        return std::unexpected(CommandError{"io", read.error().what(), "Reopen the recording and inspect its sample range."});
    }
    JSONArray channels, data, times;
    for (std::int64_t j = 0; j < count; ++j) {
        times.append(static_cast<double>(start + j) / raw.info.sfreq);
    }
    for (std::size_t i = 0; i < picks.size(); ++i) {
        channels.append(channel_info(recording, picks[i]));
        JSONArray row;
        for (std::size_t j = 0; j < samples; ++j) {
            if (!std::isfinite(values[i, j])) {
                return invalid("The selected window contains non-finite samples.");
            }
            row.append(values[i, j]);
        }
        data.append(row);
    }
    return JSONObject{{"handle", params["handle"]}, {"first_sample", first}, {"last_sample", first + count - 1}, {"sample_offset", start}, {"first_acquisition_s", static_cast<double>(first) / raw.info.sfreq}, {"times_s", times}, {"sfreq_hz", raw.info.sfreq}, {"channel_info", channels}, {"data", data}};
}

CommandOutcome MCPData::State::events(const JSONObject& params, const Recording& recording) const
{
    const Raw& raw = recording.raw;
    const auto name = params["channel"].to_std_string();
    const auto extension = utf8_from_path(recording.file.extension());
    const auto selected = Events::stimulus_channel(raw, name, iequals(extension, ".edf") || iequals(extension, ".bdf"));
    if (!selected) {
        return invalid(selected.error().what());
    }
    const auto index = static_cast<std::size_t>(*selected);
    if (raw.info.ch_names[index] != name) {
        return invalid("Use the exact stimulus channel name from inspect, including spaces.");
    }
    if (!recording.bidsUnits.empty()) {
        const auto& unit = recording.bidsUnits[index];
        if (unit != "n/a" && unit != "1" && unit != "V") {
            return invalid("Check trigger units in BIDS channels.tsv. Use n/a, 1 or V for unscaled stimulus codes.");
        }
    }
    const auto start = params["start"].to_integer();
    const auto length = static_cast<std::int64_t>(raw.last_samp) - raw.first_samp + 1;
    if (start < 0 || start >= length) {
        return invalid("Choose an event search start offset within the recording.");
    }
    const auto mode = params.contains("transition") ? params["transition"].to_std_string() : std::string("onset");
    const auto mask = params["mask"].to_integer(4294967295LL);
    const auto limit = static_cast<std::size_t>(params["limit"].to_integer(256));
    JSONArray rows;
    auto cursor = start;
    const auto stop = std::min(length, start + 65536);
    while (cursor < stop && rows.size() < limit) {
        if (active->is_cancelled()) {
            return std::unexpected(CommandError{"cancelled", "The event search was cancelled.", "Repeat the page to resume."});
        }
        // Leave room for the previous value in each 4096-sample reader block.
        const auto count = std::min<std::int64_t>(4095, stop - cursor);
        const auto changes = Events::find_events_in(raw, name, static_cast<std::size_t>(cursor), static_cast<std::size_t>(count), static_cast<unsigned int>(mask), mode == "rising");
        if (!changes) {
            if (changes.error().code == ErrorCode::Io) {
                return std::unexpected(CommandError{"io", changes.error().what(), "Reopen the recording and inspect its sample range."});
            }
            return invalid(changes.error().what());
        }
        cursor += count;
        for (int i = 0; i < changes->num_events(); ++i) {
            const int code = changes->events(i, 2);
            if ((mode == "onset" && code == 0) || (mode == "increasing" && code <= changes->events(i, 1))) {
                continue;
            }
            const auto sample = changes->events(i, 0);
            const auto offset = static_cast<std::int64_t>(sample) - raw.first_samp;
            rows.append(JSONObject{{"sample", sample}, {"sample_offset", offset}, {"onset_s", static_cast<double>(offset) / raw.info.sfreq}, {"previous", changes->events(i, 1)}, {"code", code}});
            if (rows.size() == limit) {
                cursor = offset + 1;
                break;
            }
        }
    }
    if (!roots_valid() || !recording.unchanged(readable)) {
        return refused("The recording or its granted folder changed during the event search.", "Reopen the recording before continuing.");
    }
    return JSONObject{{"handle", params["handle"]}, {"channel", name}, {"transition", mode}, {"mask", mask}, {"sfreq_hz", raw.info.sfreq}, {"first_sample", raw.first_samp + start}, {"last_sample", raw.first_samp + cursor - 1}, {"next_start", cursor}, {"has_more", cursor < length}, {"events", rows}};
}

CommandOutcome MCPData::State::save(const JSONObject& params, const Recording& recording) const
{
    const auto output = permitted(writable, below_granted(granted, path_from_utf8(params["output"].to_string())), true);
    if (output.empty()) {
        return refused("The output must be new and inside a write root.", "Choose an unused filename under --write-root without links.");
    }
    if (!recording.bids.empty()) {
        return std::unexpected(CommandError{"unsupported", "Copying only the recording would omit BIDS sidecars.", "Open the raw file directly if you need only an unchanged copy of its bytes."});
    }
    const auto extension = utf8_from_path(recording.file.extension());
    if (!iequals(extension, utf8_from_path(output.extension()))) {
        return invalid("The output extension must match the source. Save preserves the original bytes.");
    }
    const auto names = params["companions"].to_array().to_string_list();
    if (names != recording.companions) {
        return invalid("Review companion_files from inspect. Pass exactly those names as companions for BrainVision, or omit companions for a single file.");
    }
    struct Part
    {
        fs::path source;
        fs::path target;
        std::uintmax_t bytes;
    };
    std::vector<Part> parts;
    auto bytes = recording.bytes;
    if (iequals(extension, ".vhdr") || iequals(extension, ".ahdr")) {
        if (names.empty() || recording.dependencies.size() != names.size() + 1 || recording.dependencies.front().file != recording.file) {
            return invalid("Expected a distinct BrainVision header, data file and optional marker file.");
        }
        for (std::size_t i = 0; i < names.size(); ++i) {
            const auto& input = recording.dependencies[i + 1];
            if (input.file.parent_path() != recording.file.parent_path() || names[i].find_first_of("\\/:") != std::string::npos) {
                return invalid("Save needs BrainVision companion files in the header folder. Convert the recording to FIFF first.");
            }
            const auto target = output.parent_path() / input.file.filename();
            if (target == output || permitted(writable, target, true) != target) {
                return refused("A BrainVision companion filename is already in use or unavailable.", "Choose a new folder for the header, data and markers under --write-root.");
            }
            if (input.bytes > std::numeric_limits<std::uintmax_t>::max() - bytes) {
                return invalid("The total recording size cannot be represented.");
            }
            parts.push_back({input.file, target, input.bytes});
            bytes += input.bytes;
        }
    }
    if (bytes > static_cast<std::uintmax_t>(std::numeric_limits<std::int64_t>::max())) {
        return invalid("The total recording size cannot be represented.");
    }
    // Publish the entry point last. Opening the new header must never reveal an incomplete set.
    parts.push_back({recording.file, output, recording.bytes});
    TemporaryDirectory staging(utf8_from_path(output.parent_path() / ".mne-data"));
    std::error_code error;
    const auto incomplete = [] {
        return std::unexpected(CommandError{"io", "Cannot stage a complete recording.", "Check the source, output directory and free space."});
    };
    if (!staging.is_valid() || staging.path().parent_path() != output.parent_path()) {
        return incomplete();
    }
    const auto cancelled = [] {
        return CommandError{"cancelled", "The copy was cancelled.", "No output was published."};
    };
    constexpr std::uintmax_t blockBytes = 4U * 1024U * 1024U;
    std::vector<char> buffer(static_cast<std::size_t>(std::min(blockBytes, bytes)));
    const auto total = static_cast<double>(bytes);
    std::uintmax_t copied = 0;
    for (const auto& part : parts) {
        if (!roots_valid() || permitted(readable, part.source) != part.source || permitted(writable, part.target, true) != part.target) {
            return refused("A source or destination is no longer available.", "Check the selected folders and reopen the recording.");
        }
        const auto temporary = staging.path() / part.target.filename();
        if (permitted({staging.path()}, temporary, true) != temporary) {
            return invalid("Choose distinct filenames for the recording and all companion files.");
        }
        std::ifstream input(part.source, std::ios::binary);
        std::ofstream staged(temporary, std::ios::binary);
        if (!input || !staged) {
            return incomplete();
        }
#ifndef _WIN32
        fs::permissions(temporary, fs::perms::owner_read | fs::perms::owner_write, error);
        if (error) {
            return incomplete();
        }
#endif
        std::uintmax_t remaining = part.bytes;
        while (remaining > 0) {
            if (active->is_cancelled()) {
                return std::unexpected(cancelled());
            }
            if (remaining == part.bytes || (part.bytes - remaining) % (16 * blockBytes) == 0) {
                active->report(static_cast<double>(copied), total, "Copying recording (bytes)");
            }
            const auto count = static_cast<std::streamsize>(std::min(blockBytes, remaining));
            if (!input.read(buffer.data(), count) || !staged.write(buffer.data(), count)) {
                return incomplete();
            }
            copied += static_cast<std::uintmax_t>(count);
            remaining -= static_cast<std::uintmax_t>(count);
        }
        staged.close();
        if (!staged || fs::file_size(temporary, error) != part.bytes || error) {
            return incomplete();
        }
    }
    if (active->is_cancelled()) {
        return std::unexpected(cancelled());
    }
    if (!names.empty()) {
        // A byte-for-byte copy of an absolute header reference could still read the
        // original data. Resolve only staged siblings and check them in header order.
        BrainVisionReader staged;
        std::size_t index = 0;
        if (!staged.open_checked(staging.path() / output.filename(), [&](const fs::path& input) {
                if (index >= parts.size()) {
                    return fs::path{};
                }
                const auto expected = staging.path() / (index == 0 ? output : parts[index - 1].target).filename();
                ++index;
                return permitted({staging.path()}, input) == expected ? expected : fs::path{};
            }) ||
            index != parts.size()) {
            return invalid("The copied BrainVision header and markers must reference the copied files by relative filename. Convert to FIFF to save a single recording.");
        }
    }
    if (!recording.unchanged(readable)) {
        return incomplete();
    }
    std::size_t published = 0;
    const auto rollback = [&](CommandError issue) {
        while (published > 0) {
            const auto& target = parts[--published].target;
            // Do not remove a replacement or follow a changed output directory.
            if (permitted(writable, target) != target || !fs::equivalent(staging.path() / target.filename(), target, error) || error || !fs::remove(target, error)) {
                issue = {"io", "Could not roll back every companion file.", "Inspect the chosen output folder before trying again."};
            }
        }
        return std::unexpected(std::move(issue));
    };
    JSONArray files;
    for (const auto& part : parts) {
        if (!roots_valid() || permitted(writable, part.target, true) != part.target) {
            return rollback({"forbidden", "The output is no longer available.", "Check both granted folders and choose unused output paths."});
        }
        if (active->is_cancelled()) {
            return rollback(cancelled());
        }
        fs::create_hard_link(staging.path() / part.target.filename(), part.target, error);
        if (error) {
            return rollback({"io", "Cannot publish the recording.", "Use unused output paths on a filesystem that supports hard links."});
        }
        ++published;
        files.append(utf8_from_path(part.target));
    }
    active->report(total, total, "Recording saved (bytes)");
    return JSONObject{{"handle", params["handle"]}, {"file", utf8_from_path(output)}, {"files", files}, {"bytes", static_cast<std::int64_t>(bytes)}};
}

CommandOutcome MCPData::State::run(const std::string& action, const JSONObject& params)
{
    if (action != "close" && !roots_valid()) {
        recordings.clear();
        return refused("A granted folder is unavailable or points to a different location. All recording handles were closed.",
                       "Restore the original folders and reopen the recording, or restart the gateway with the intended roots.");
    }
    if (active->is_cancelled()) {
        return std::unexpected(CommandError{"cancelled", "The call was cancelled before it ran.", "Check agent access before retrying."});
    }
    if (action == "open") {
        return open(params);
    }
    const auto id = params["handle"].to_std_string();
    auto found = recordings.find(id);
    if (found == recordings.end()) {
        return std::unexpected(CommandError{"not_found", "This recording handle is not open in the current session.", "Use the handle from a successful open."});
    }
    if (action == "close") {
        recordings.erase(found);
        return JSONObject{{"handle", id}};
    }
    const auto& recording = found->second;
    if (!recording.unchanged(readable)) {
        recordings.erase(found);
        return refused("The input changed and its handle is closed.", "Reopen the recording before continuing.");
    }
    if (action == "inspect") {
        return inspect(params, recording);
    }
    if (action == "preview") {
        return preview(params, recording);
    }
    if (action == "events") {
        return events(params, recording);
    }
    return save(params, recording);
}

MCPData::MCPData(const Roots& readRoots, const Roots& writeRoots)
: m_state(std::make_unique<State>(readRoots, writeRoots))
{
}

MCPData::~MCPData() = default;

JSONObject MCPData::tool() const
{
    JSONArray names, results, commands;
    JSONObject properties;
    std::string description = "Read raw recordings within explicit roots through session handles. Sample and first_sample are absolute. Offsets start at the first stored sample. "
                              "Preview returns one row per channel in physical SI units or trigger codes.";
    std::uint32_t effects = 0;
    for (const auto& entry : m_state->registry.list()) {
        const auto action = entry.id.substr(5);
        names.append(action);
        description += std::format("\n{}: {}", action, entry.description);
        effects |= entry.effects;
        auto params = entry.params["properties"].to_object();
        for (const auto& key : params.keys()) {
            properties.insert(key, params[key]);
        }
        const JSONObject select{{"type", "string"}, {"enum", JSONArray{action}}};
        params.insert("action", select);
        auto required = entry.params["required"].to_array();
        required.append("action");
        commands.append(object_of(params, required));
        results.append(object_of(JSONObject{{"action", select}, {"result", entry.result}}, {"action", "result"}));
    }
    results.append(object_of(JSONObject{{"action", JSONObject{{"type", "string"}}}, {"error", JSONObject{{"type", "object"}}}}, {"action", "error"}));
    properties.insert("action", JSONObject{{"type", "string"}, {"enum", names}});
    JSONObject input = object_of(properties, {"action"});
    input.insert("oneOf", commands);
    const bool writes = (effects & EffectWriteFile) != 0;
    return JSONObject{{"name", "mne_data"}, {"title", "Raw recordings"}, {"description", description}, {"inputSchema", input}, {"outputSchema", JSONObject{{"type", "object"}, {"oneOf", results}}}, {"annotations", JSONObject{{"readOnlyHint", effects == EffectObserve}, {"destructiveHint", writes}, {"openWorldHint", false}, {"idempotentHint", false}}}};
}

JSONObject MCPData::call(const JSONObject& arguments, const MCPCallContext& context)
{
    std::lock_guard lock(m_state->mutex);
    auto params = arguments;
    const std::string action = params.take("action").to_std_string();
    const auto id = "data." + action;
    m_state->active = &context;
    auto outcome = m_state->registry.invoke(id, params);
    m_state->active = nullptr;
    if (action == "save" && m_state->writable.empty()) {
        outcome = refused("Saving requires an explicit write root.", "Start mne mcp with --write-root for an authorized folder.");
    }
    if (outcome) {
        const auto entry = m_state->registry.find(id);
        if (!entry || !check_json_schema(*outcome, entry->result).empty()) {
            outcome = std::unexpected(CommandError{"failed", "The result does not match the data command schema.", "Check the recording metadata."});
        }
    }
    JSONObject result{{"action", action}};
    if (outcome) {
        result.insert("result", *outcome);
    } else {
        result.insert("error", outcome.error().to_json());
    }
    return JSONObject{{"content", JSONArray{JSONObject{{"type", "text"}, {"text", JSONDocument(result).to_json(JSONDocument::Compact)}}}},
                      {"structuredContent", result},
                      {"isError", !outcome}};
}

} // namespace mcpgateway
