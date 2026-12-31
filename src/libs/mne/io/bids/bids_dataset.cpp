//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     bids_dataset.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Implementation of @ref mne::BIDSDataset: the recordings of a BIDS dataset and their sidecars.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "bids_dataset.h"
#include "bids_metadata_p.h"
#include "bids_channel.h"
#include "bids_const.h"
#include "bids_electrode.h"
#include <mne/base/byte_stream.h>
#include <mne/base/json.h>
#include <mne/base/log.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <expected>
#include <iterator>
#include <set>
#include <system_error>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

/** Extensions of the data files of MEG, EEG and iEEG in BIDS, lowercase; .ds and .mff are folders. */
constexpr std::array<std::string_view, 12> kDataExtensions = {".fif", ".edf", ".bdf", ".vhdr", ".set", ".con", ".sqd", ".ds", ".mef", ".nwb", ".mff", ".snirf"};

/** MNE-Python's channel type of each BIDS channel type; MEG as mne-bids reads it from a Neuromag, CTF or KIT file. */
constexpr std::array<std::pair<std::string_view, std::string_view>, 22> kMneTypes{{{"MEGGRADPLANAR", "grad"},
                                                                                   {"MEGMAG", "mag"},
                                                                                   {"MEGGRADAXIAL", "mag"},
                                                                                   {"MEGREFMAG", "ref_meg"},
                                                                                   {"MEGREFGRADAXIAL", "ref_meg"},
                                                                                   {"MEGREFGRADPLANAR", "ref_meg"},
                                                                                   {"MEGOTHER", "meg_other"},
                                                                                   {"EEG", "eeg"},
                                                                                   {"MISC", "misc"},
                                                                                   {"TRIG", "stim"},
                                                                                   {"EMG", "emg"},
                                                                                   {"ECOG", "ecog"},
                                                                                   {"SEEG", "seeg"},
                                                                                   {"EOG", "eog"},
                                                                                   {"ECG", "ecg"},
                                                                                   {"RESP", "resp"},
                                                                                   {"DBS", "dbs"},
                                                                                   {"GSR", "gsr"},
                                                                                   {"TEMP", "temperature"},
                                                                                   {"HLU", "chpi"},
                                                                                   {"VEOG", "eog"},
                                                                                   {"HEOG", "eog"}}};

/** The entity names of BIDSDataset::entity_values() and their keys in file names. */
constexpr std::array<std::pair<std::string_view, std::string_view>, 10> kEntityKeys{{{"subject", "sub"},
                                                                                     {"session", "ses"},
                                                                                     {"task", "task"},
                                                                                     {"acquisition", "acq"},
                                                                                     {"run", "run"},
                                                                                     {"processing", "proc"},
                                                                                     {"space", "space"},
                                                                                     {"recording", "recording"},
                                                                                     {"split", "split"},
                                                                                     {"description", "desc"}}};

/** @return @p text in upper case (ASCII). */
std::string upper(std::string_view text)
{
    std::string result(text);
    std::ranges::transform(result, result.begin(), [](unsigned char c) { return static_cast<char>(c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c); });
    return result;
}

/** @return Whether the walk below a root skips this entry: hidden ones and the derived and source data. */
bool skipped(const std::filesystem::recursive_directory_iterator& it)
{
    const std::string name = utf8_from_path(it->path().filename());
    return name.starts_with('.') || (it.depth() == 0 && (name == "derivatives" || name == "sourcedata"));
}

/** @return A number of a sidecar; unset for a missing key, "n/a" or another type. */
std::optional<double> number_of(const JSONObject& json, std::string_view key)
{
    const JSONValue& value = json.value(key);
    return value.is_double() || value.is_integer() ? std::optional<double>(value.to_double()) : std::nullopt;
}

namespace fs = std::filesystem;

// A metadata file can omit any recording entity, including sub- at dataset level.
// Keep every entity, including keys BIDSPath does not yet expose, to avoid false matches.
struct MetadataFile
{
    fs::path file;
    std::string type;
    StringList entities;
};

using FolderIndex = std::map<fs::path, std::vector<MetadataFile>>;

Expected<void> index_sidecars(const fs::path& folder, std::vector<MetadataFile>& files)
{
    std::error_code error;
    for (fs::directory_iterator it(folder, error); !error && it != fs::directory_iterator{}; it.increment(error)) {
        const auto& path = it->path();
        const auto extension = to_lower(utf8_from_path(path.extension()));
        if (extension != ".json" && extension != ".tsv") {
            continue;
        }
        const auto stem = utf8_from_path(path.stem());
        if (stem.empty() || stem.starts_with('.')) {
            continue;
        }
        auto parts = split(stem, '_');
        if (parts.empty()) {
            continue;
        }
        const std::string type = parts.back() + extension;
        parts.pop_back();
        files.push_back(MetadataFile{path, type, std::move(parts)});
    }
    if (error) {
        return fail(ErrorCode::Io, "cannot inspect the BIDS metadata in {}", utf8_from_path(folder));
    }
    return {};
}

Expected<BIDSSidecars> resolve_sidecars(const fs::path& root, const fs::path& file, FolderIndex& cache)
{
    const auto relative = file.lexically_relative(root);
    if (root.empty() || relative.empty() || relative.filename().empty() || relative == "." || std::ranges::any_of(relative, [](const fs::path& part) { return part == ".."; })) {
        return fail(ErrorCode::InvalidArgument, "the recording must be inside the BIDS root");
    }
    const auto name = utf8_from_path(file.filename());
    auto parts = split(name.substr(0, name.find('.')), '_');
    if (parts.empty() || std::ranges::find(BIDS_ELECTROPHYSIOLOGY_DATATYPES, parts.back()) == BIDS_ELECTROPHYSIOLOGY_DATATYPES.end()) {
        return fail(ErrorCode::InvalidArgument, "expected a MEG, EEG or iEEG recording name, got {}", name);
    }
    const std::string jsonType = parts.back() + ".json";
    parts.pop_back();
    BIDSSidecars result;
    std::vector<fs::path> folders{root};
    for (const auto& part : relative.parent_path()) {
        folders.push_back(folders.back() / part);
    }
    for (const auto& folder : folders) {
        auto [it, added] = cache.try_emplace(folder);
        if (added) {
            if (const auto indexed = index_sidecars(folder, it->second); !indexed) {
                return std::unexpected(indexed.error());
            }
        }
        std::map<std::string, fs::path, std::less<>> matches;
        for (const auto& candidate : it->second) {
            const auto& type = candidate.type;
            if (type != jsonType && type != "channels.tsv" && type != "events.tsv" && type != "coordsystem.json" && type != "electrodes.tsv") {
                continue;
            }
            if (!std::ranges::all_of(candidate.entities, [&](const std::string& entity) { return std::ranges::find(parts, entity) != parts.end(); })) {
                continue;
            }
            const auto [prior, unique] = matches.emplace(type, candidate.file);
            if (!unique) {
                return fail(ErrorCode::Format, "ambiguous BIDS sidecars for {} at one level: {} and {}", name, utf8_from_path(prior->second.filename()), utf8_from_path(candidate.file.filename()));
            }
        }
        // JSON keys are inherited from the top down. A lower-level table replaces the whole table.
        for (const auto& [type, path] : matches) {
            if (type == jsonType) {
                result.recording_json.push_back(path);
            } else if (type == "channels.tsv") {
                result.channels = path;
            } else if (type == "events.tsv") {
                result.events = path;
            } else if (type == "coordsystem.json") {
                result.coordsystem_json.push_back(path);
            } else {
                result.electrodes = path;
            }
        }
    }
    return result;
}

/** @return The files of a folder of a dataset as BIDS paths, the datatype that of the folder. */
std::vector<BIDSPath> folder_files(const std::filesystem::path& root, const std::filesystem::path& folder)
{
    std::vector<BIDSPath> files;
    std::error_code error;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(folder, error)) {
        if (std::optional<BIDSPath> path = BIDSPath::from_file(root, entry.path())) {
            files.push_back(std::move(*path));
        }
    }
    return files;
}

/** @return The datatype folders of a subject or session folder that hold recordings. */
std::vector<std::filesystem::path> datatype_folders(const std::filesystem::path& folder)
{
    std::vector<std::filesystem::path> folders;
    for (std::string_view datatype : BIDS_ELECTROPHYSIOLOGY_DATATYPES) {
        std::error_code error;
        if (const std::filesystem::path candidate = folder / datatype; std::filesystem::is_directory(candidate, error)) {
            folders.push_back(candidate);
        }
    }
    return folders;
}

/** @return The sub-* or ses-* folders of a folder, sorted. */
std::vector<std::filesystem::path> entity_folders(const std::filesystem::path& folder, std::string_view prefix)
{
    std::vector<std::filesystem::path> folders;
    std::error_code error;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(folder, error)) {
        std::error_code kind;
        if (entry.is_directory(kind) && utf8_from_path(entry.path().filename()).starts_with(prefix)) {
            folders.push_back(entry.path());
        }
    }
    std::ranges::sort(folders);
    return folders;
}

/** Reads the session's scans.tsv into the acquisition times of its files ("meg/sub-01_..._meg.fif"). */
std::map<std::string, std::string, std::less<>> read_scans(const std::filesystem::path& folder)
{
    std::map<std::string, std::string, std::less<>> times;
    std::error_code error;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(folder, error)) {
        if (!utf8_from_path(entry.path().filename()).ends_with("_scans.tsv")) {
            continue;
        }
        std::vector<std::string> headers;
        for (const BIDSTSVRow& row : BIDSTSVFile::read_tsv(entry.path(), headers)) {
            std::string file(BIDSTSVFile::value(row, "filename"));
            std::ranges::replace(file, '\\', '/');
            times[file] = std::string(BIDSTSVFile::value(row, "acq_time"));
        }
    }
    return times;
}

/** Fills a recording from its inherited JSON keys and closest tables. */
Expected<void> read_sidecars(BIDSRecording& recording, FolderIndex& cache)
{
    const BIDSPath& data = recording.path;
    const auto files = resolve_sidecars(data.root(), data.file_path(), cache);
    if (!files) {
        return std::unexpected(files.error());
    }
    if (!files->recording_json.empty()) {
        recording.sidecar = files->recording_json.back();
        const auto metadata = detail::read_bids_metadata(files->recording_json);
        if (!metadata) {
            return std::unexpected(metadata.error());
        }
        const auto& json = *metadata;
        recording.sfreq = number_of(json, "SamplingFrequency");
        recording.line_freq = number_of(json, "PowerLineFrequency");
        recording.duration = number_of(json, "RecordingDuration");
        if (data.datatype() == BIDS_DATATYPE_MEG && (json.contains("DigitizedHeadPoints") || json.contains("DigitizedLandmarks"))) {
            recording.digitized = json.value("DigitizedHeadPoints").to_bool(false) || json.value("DigitizedLandmarks").to_bool(false);
        }
    }
    recording.channels = files->channels;
    if (!recording.channels.empty()) {
        for (const BIDSChannel& channel : BIDSChannel::read_tsv(recording.channels)) {
            const std::string_view type = bids_lookup(kMneTypes, upper(channel.type)).value_or("misc");
            ++recording.channel_types[std::string(type)];
            if (iequals(channel.status, "bad")) {
                recording.bads.push_back(channel.name);
            }
        }
    }
    recording.events_file = files->events;
    if (!recording.events_file.empty()) {
        std::vector<std::string> headers;
        recording.events = static_cast<int>(BIDSTSVFile::read_tsv(recording.events_file, headers).size());
    }
    if (!files->coordsystem_json.empty()) {
        recording.coordsystem = files->coordsystem_json.back();
    }
    recording.electrodes = files->electrodes;
    if (data.datatype() != BIDS_DATATYPE_MEG) {
        const std::vector<BIDSElectrode> electrodes = recording.electrodes.empty() ? std::vector<BIDSElectrode>() : BIDSElectrode::read_tsv(recording.electrodes);
        recording.digitized = std::ranges::any_of(electrodes, [](const BIDSElectrode& electrode) { return electrode.x != "n/a" && !electrode.x.empty(); });
    }
    return {};
}

/** @return Whether a file of a datatype folder is a data file of MEG, EEG or iEEG. */
bool is_data_file(const BIDSPath& path)
{
    const std::string extension = to_lower(path.extension());
    return path.suffix() == path.datatype() && std::ranges::find(kDataExtensions, extension) != kDataExtensions.end();
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Expected<JSONObject> mne::detail::read_bids_metadata(std::span<const std::filesystem::path> paths)
{
    JSONObject json;
    for (const auto& file : paths) {
        const auto text = read_text_file(file);
        if (!text) {
            return std::unexpected(text.error());
        }
        const auto doc = JSONDocument::from_json(*text);
        if (!doc.is_object()) {
            return fail(ErrorCode::Format, "expected a JSON object in BIDS sidecar {}", utf8_from_path(file));
        }
        for (const auto& [key, value] : doc.object()) {
            json.insert(key, value);
        }
    }
    return json;
}

//=============================================================================================================

int BIDSRecording::channel_count() const
{
    int count = 0;
    for (const auto& [type, number] : channel_types) {
        count += number;
    }
    return count;
}

//=============================================================================================================

bool BIDSDataset::is_dataset(const std::filesystem::path& folder)
{
    std::error_code error;
    if (!std::filesystem::is_directory(folder, error)) {
        return false;
    }
    return std::filesystem::is_regular_file(folder / "dataset_description.json", error) || !entity_folders(folder, "sub-").empty();
}

//=============================================================================================================

Expected<BIDSSidecars> BIDSDataset::sidecars(const std::filesystem::path& root, const std::filesystem::path& file)
{
    FolderIndex cache;
    return resolve_sidecars(root, file, cache);
}

//=============================================================================================================

Expected<BIDSDataset> BIDSDataset::read(const std::filesystem::path& root)
{
    std::error_code error;
    if (!std::filesystem::is_directory(root, error)) {
        return fail(ErrorCode::NotFound, "no folder {}", utf8_from_path(root));
    }
    if (!is_dataset(root)) {
        return fail(ErrorCode::InvalidArgument, "{} is no BIDS dataset: it has neither dataset_description.json nor a sub-* folder", utf8_from_path(root));
    }
    BIDSDataset dataset;
    FolderIndex cache;
    dataset.m_root = root;
    if (std::filesystem::is_regular_file(root / "dataset_description.json", error)) {
        dataset.m_description = BIDSDatasetDescription::read(root / "dataset_description.json");
    }
    if (std::filesystem::is_regular_file(root / "participants.tsv", error)) {
        std::vector<std::string> headers;
        dataset.m_participants = BIDSTSVFile::read_tsv(root / "participants.tsv", headers);
    }
    for (const std::filesystem::path& subject : entity_folders(root, "sub-")) {
        // The subject's own datatype folders, then those of each session
        std::vector<std::filesystem::path> visits{subject};
        std::ranges::copy(entity_folders(subject, "ses-"), std::back_inserter(visits));
        for (const std::filesystem::path& visit : visits) {
            const std::map<std::string, std::string, std::less<>> scans = read_scans(visit);
            for (const std::filesystem::path& folder : datatype_folders(visit)) {
                const std::vector<BIDSPath> files = folder_files(root, folder);
                for (const BIDSPath& file : files) {
                    if (!is_data_file(file)) {
                        continue;
                    }
                    BIDSRecording recording;
                    recording.path = file;
                    if (const auto result = read_sidecars(recording, cache); !result) {
                        return std::unexpected(result.error());
                    }
                    if (const auto found = scans.find(file.datatype() + "/" + file.basename()); found != scans.end() && found->second != "n/a") {
                        recording.acq_time = found->second;
                    }
                    dataset.m_recordings.push_back(std::move(recording));
                }
            }
        }
    }
    std::ranges::sort(dataset.m_recordings, {}, [](const BIDSRecording& recording) { return recording.path.file_path(); });
    return dataset;
}

//=============================================================================================================

BIDSRecording BIDSDataset::read_recording(const BIDSPath& path)
{
    BIDSRecording recording;
    recording.path = path;
    FolderIndex cache;
    if (const auto result = read_sidecars(recording, cache); !result) {
        Log::warning("BIDSDataset: {}", result.error().what());
    }
    return recording;
}

//=============================================================================================================

const BIDSTSVRow* BIDSDataset::participant(std::string_view subject) const
{
    const std::string id = "sub-" + std::string(subject);
    const auto found = std::ranges::find_if(m_participants, [&id](const BIDSTSVRow& row) { return BIDSTSVFile::value(row, "participant_id") == id; });
    return found == m_participants.end() ? nullptr : &*found;
}

//=============================================================================================================

std::vector<std::string> BIDSDataset::entity_values(const std::filesystem::path& root, std::string_view entity)
{
    const std::optional<std::string_view> key = bids_lookup(kEntityKeys, entity);
    if (!key) {
        return {};
    }
    // Every file name below the root counts, sidecars too, as in mne_bids.get_entity_vals
    std::set<std::string, std::less<>> values;
    const std::string prefix = std::string(*key) + "-";
    std::error_code error;
    for (auto it = std::filesystem::recursive_directory_iterator(root, error); it != std::filesystem::recursive_directory_iterator(); it.increment(error)) {
        if (skipped(it)) {
            if (it->is_directory(error)) {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!it->is_regular_file(error)) {
            continue;
        }
        const std::string name = utf8_from_path(it->path().filename());
        for (const std::string& part : split(std::string_view(name).substr(0, name.find('.')), '_')) {
            if (part.starts_with(prefix) && part.size() > prefix.size()) {
                values.insert(part.substr(prefix.size()));
            }
        }
    }
    return {values.begin(), values.end()};
}
