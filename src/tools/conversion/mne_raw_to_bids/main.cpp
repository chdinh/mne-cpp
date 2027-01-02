//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    mne_raw_to_bids: writes a raw recording into a BIDS dataset with its sidecars, as mne_bids raw_to_bids
 *           does - FIFF, EDF, BDF and BrainVision; a FIFF recording can be cropped and its events found on a
 *           stimulus channel.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/io/io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <print>
#include <string>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

/** @return The description of a label the tool needs. */
CommandLineValueInfo required_label()
{
    CommandLineValueInfo info;
    info.type = CommandLineType::String;
    info.required = true;
    return info;
}

/** @return Whether a recording has MEG channels. */
bool has_meg(const Info& info)
{
    for (const ChannelInfo& channel : info.chs) {
        if (channel.kind == FIFFV_MEG_CH) {
            return true;
        }
    }
    return false;
}

/** @return The number of an option, nothing if it is not given, or an error message if it is no number. */
std::expected<std::optional<double>, std::string> number_option(const CommandLineParser& parser, const std::string& name)
{
    if (!parser.is_set(name)) {
        return std::optional<double>();
    }
    const std::optional<double> value = to_double(parser.value(name));
    if (!value || !std::isfinite(*value) || *value < 0) {
        return std::unexpected(std::format("--{} requires a nonnegative, finite number. Got {}.", name, parser.value(name)));
    }
    return value;
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Writes a raw recording (FIFF, EDF, BDF or BrainVision) into a BIDS dataset with its sidecars - channels.tsv, the "
                             "datatype's JSON, coordsystem.json, electrodes.tsv, events.tsv, participants.tsv and the session's scans.tsv - as "
                             "mne_bids raw_to_bids does. A FIFF recording can be cropped (--tmin, --tmax) and its events found on a stimulus channel "
                             "(--events).");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"raw"}, "The recording: .fif, .edf, .bdf or .vhdr.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"bids-root"}, "The root folder of the BIDS dataset; made if it does not exist.", "folder", {}, CommandLineValueInfo::output_file(true)});
    parser.add_option({{"subject"}, "The subject label, without \"sub-\".", "label", {}, required_label()});
    parser.add_option({{"task"}, "The task label.", "label", {}, required_label()});
    parser.add_option({{"session"}, "The session label, without \"ses-\"; none if not given.", "label", {}});
    parser.add_option({{"run"}, "The run index; none if not given.", "index", {}});
    parser.add_option({{"acquisition"}, "The acquisition label; none if not given.", "label", {}});
    parser.add_option({{"datatype"}, "meg, eeg or ieeg; meg for a recording with MEG channels, else eeg, if not given.", "type", {}, CommandLineValueInfo::one_of({"meg", "eeg", "ieeg"})});
    parser.add_option({{"line-freq"}, "The power line frequency, Hz, for the sidecar; the recording's if not given.", "Hz", {}, CommandLineValueInfo::number(0.0)});
    parser.add_option({{"bads"}, "Channels to mark bad in channels.tsv beside those of the recording, separated by commas.", "names", {}});
    parser.add_option({{"tmin"}, "Start of the part of a FIFF recording to write, s from its first sample.", "s", {}, CommandLineValueInfo::number(0.0)});
    parser.add_option({{"tmax"}, "Exclusive end of the FIFF interval in seconds from its first sample. Defaults to the end of the recording.", "s", {}, CommandLineValueInfo::number(0.0)});
    parser.add_option({{"events"}, "Export increasing digital trigger changes from this channel, e.g. \"STI 014\". A crop preserves the original transitions.", "channel", {}});
    parser.add_option({{"dataset-name"}, "The Name of dataset_description.json when it is made.", "name", {}});
    parser.add_option({{"overwrite"}, "Replace the files of the recording if they exist.", {}, {}});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"datatype", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"sfreq_hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}, {"exclusiveMinimum", 0}}},
                                                  {"first_sample", JSONObject{{"type", "integer"}}},
                                                  {"last_sample", JSONObject{{"type", "integer"}}},
                                                  {"events", JSONObject{{"type", "integer"}}},
                                                  {"event_file", JSONObject{{"type", "string"}, {"description", "Written events.tsv, present when events were exported."}}},
                                                  {"event_channel", JSONObject{{"type", "string"}, {"description", "Resolved stimulus channel, present when requested."}}},
                                                  {"first_event_sample", JSONObject{{"type", "integer"}, {"description", "First exported trigger on the original sample clock."}}},
                                                  {"last_event_sample", JSONObject{{"type", "integer"}, {"description", "Last exported trigger on the original sample clock."}}}}},
                                      {"required", JSONArray{"file", "datatype", "channels", "samples", "sfreq_hz", "first_sample", "last_sample", "events"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_raw_to_bids", MNE_CPP_VERSION);

    for (const char* required : {"raw", "bids-root", "subject", "task"}) {
        if (parser.value(required).empty()) {
            return parser.fail("usage", std::format("--{} is required.", required));
        }
    }
    for (const char* entity : {"subject", "session", "task", "acquisition"}) {
        if (!BIDSPath::is_valid_entity_value(parser.value(entity)))
            return parser.fail("usage", std::format("--{} accepts only ASCII letters and digits, without the BIDS prefix.", entity));
    }
    const auto run = parser.value("run");
    if (parser.is_set("run") && (run.empty() || !std::ranges::all_of(run, [](char c) { return c >= '0' && c <= '9'; })))
        return parser.fail("usage", "--run must contain digits only.");

    const std::filesystem::path source = path_from_utf8(parser.value("raw"));
    const std::string extension = to_lower(utf8_from_path(source.extension()));
    const bool fiff = extension == ".fif";
    if (!fiff && extension != ".edf" && extension != ".bdf" && extension != ".vhdr")
        return parser.fail("usage", "Use a FIFF, EDF, BDF or BrainVision header as the recording.");
    Expected<Raw> raw = fiff ? read_raw_fif(source, true) : read_raw(source);
    if (!raw) {
        return parser.fail("format", std::format("Cannot read {}: {}", utf8_from_path(source), raw.error().what()));
    }
    if (const auto* input = fiff_raw_source(*raw)) {
        const auto& tree = input->file->dirtree();
        if (!tree || !tree->dir_tree_find(FIFFB_REF).empty()) {
            return parser.fail("format", "Linked FIFF parts are not a complete recording. Supply a single-file recording before exporting to BIDS.");
        }
    }
    std::string eventChannel;
    if (parser.is_set("events")) {
        const auto index = Events::stimulus_channel(*raw, parser.value("events"), extension == ".edf" || extension == ".bdf");
        if (!index) {
            return parser.fail("usage", index.error().what());
        }
        auto& channel = raw->info.chs[static_cast<std::size_t>(*index)];
        channel.kind = FIFFV_STIM_CH;
        eventChannel = channel.ch_name;
    }
    const std::expected<std::optional<double>, std::string> tmin = number_option(parser, "tmin");
    const std::expected<std::optional<double>, std::string> tmax = number_option(parser, "tmax");
    const std::expected<std::optional<double>, std::string> lineFreq = number_option(parser, "line-freq");
    for (const auto* number : {&tmin, &tmax, &lineFreq}) {
        if (!*number) {
            return parser.fail("usage", number->error());
        }
    }

    if (!std::isfinite(raw->info.sfreq) || raw->info.sfreq <= 0 || raw->last_samp < raw->first_samp)
        return parser.fail("format", "The recording must contain samples with a valid sampling frequency.");
    if (lineFreq->has_value() && (**lineFreq <= 0 || **lineFreq > std::numeric_limits<float>::max()))
        return parser.fail("usage", "Supply a positive power line frequency in Hz.");

    // A part of a FIFF recording is written to a file of its own first, which the dataset then gets
    std::filesystem::path copied = source;
    const TemporaryDirectory work("mne_raw_to_bids");
    std::optional<Raw> original;
    if (tmin->has_value() || tmax->has_value()) {
        if (!fiff) {
            return parser.fail("usage", "--tmin and --tmax crop FIFF recordings only");
        }
        const double sfreq = static_cast<double>(raw->info.sfreq);
        const double count = static_cast<double>(raw->last_samp) - raw->first_samp + 1;
        const double begin = std::nearbyint(tmin->value_or(0.0) * sfreq);
        const double end = tmax->has_value() ? std::min(count, std::nearbyint(**tmax * sfreq)) : count;
        if (!(begin < end))
            return parser.fail("usage", std::format("--tmin and --tmax select no samples in the {:.3f} s of {}.", count / sfreq, utf8_from_path(source.filename())));
        if (!work.is_valid())
            return parser.fail("io", "Cannot create temporary storage for the FIFF crop.");
        const int from = static_cast<int>(raw->first_samp + begin);
        const int to = static_cast<int>(raw->first_samp + end - 1);
        if (from < 0) {
            return parser.fail("usage", "The selected FIFF crop starts at a negative sample. Choose a later --tmin or export the whole recording.");
        }
        copied = work.file_path("crop_raw.fif");
        if (!write_raw_fif(copied, *raw, {}, 1, from, to)) {
            return parser.fail("io", std::format("Cannot write the part of {} to {}", utf8_from_path(source), utf8_from_path(copied)));
        }
        original.emplace(std::move(*raw));
        raw = read_raw_fif(copied, true);
        if (!raw) {
            return parser.fail("format", std::format("Cannot read the part of {}: {}", utf8_from_path(source), raw.error().what()));
        }
        if (raw->first_samp != from || raw->last_samp != to || raw->info.sfreq != original->info.sfreq || raw->info.ch_names != original->info.ch_names) {
            return parser.fail("format", "The cropped FIFF did not preserve the requested sample clock and channels.");
        }
    }

    BIDSRawData data;
    data.raw = std::move(*raw);
    if (!eventChannel.empty()) {
        // Find transitions on the source clock. Cropping before detection would
        // discard an onset on the first selected sample or invent one on a plateau.
        const Raw& input = original ? *original : data.raw;
        const auto offset = static_cast<std::size_t>(data.raw.first_samp - input.first_samp);
        const auto count = static_cast<std::size_t>(data.raw.last_samp - data.raw.first_samp) + 1;
        const auto found = Events::find_events_in(input, eventChannel, offset, count, 0xFFFFFFFFu, false);
        if (!found) {
            return parser.fail("format", std::format("Cannot find the events of {}: {}", eventChannel, found.error().what()));
        }
        const double sfreq = static_cast<double>(data.raw.info.sfreq);
        for (int e = 0; e < found->num_events(); ++e) {
            const int previous = found->events[e, 1];
            const int current = found->events[e, 2];
            if (previous < 0 || current < 0) {
                return parser.fail("format", std::format("Negative trigger codes on {}. Convert the stimulus channel to unsigned codes before exporting.", eventChannel));
            }
            if (current <= previous) {
                continue;
            }
            BIDSEvent event;
            event.sample = found->events[e, 0] - data.raw.first_samp;
            event.onset = static_cast<double>(event.sample) / sfreq;
            event.value = found->events[e, 2];
            event.trialType = std::format("event_{}", event.value);
            data.events.push_back(std::move(event));
        }
    }
    for (const std::string& bad : split(parser.value("bads"), ',', true)) {
        if (const std::string name(trimmed(bad)); !name.empty() && std::ranges::find(data.raw.info.bads, name) == data.raw.info.bads.end()) {
            if (std::ranges::find(data.raw.info.ch_names, name) == data.raw.info.ch_names.end())
                return parser.fail("usage", std::format("Unknown bad channel '{}'. Use the exact channel name from the recording.", name));
            data.raw.info.bads.push_back(name);
        }
    }
    if (lineFreq->has_value()) {
        data.raw.info.linefreq = static_cast<float>(**lineFreq);
    }

    const std::string datatype = parser.value("datatype").empty() ? std::string(has_meg(data.raw.info) ? "meg" : "eeg") : parser.value("datatype");
    if (datatype != "meg" && datatype != "eeg" && datatype != "ieeg")
        return parser.fail("usage", "Choose meg, eeg or ieeg for --datatype.");
    BIDSPath path(path_from_utf8(parser.value("bids-root")), parser.value("subject"), parser.value("session"), parser.value("task"), datatype, datatype, extension);
    path.set_run(parser.value("run"));
    path.set_acquisition(parser.value("acquisition"));
    std::error_code fileError;
    if (std::filesystem::equivalent(source, path.file_path(), fileError))
        return parser.fail("usage", "Choose a dataset path distinct from the original recording.");
    BIDSRawData::WriteOptions options;
    options.overwrite = parser.is_set("overwrite");
    options.datasetName = parser.value("dataset-name");
    if (options.overwrite && data.events.empty() && std::filesystem::exists(path.events_tsv_path().file_path(), fileError))
        return parser.fail("usage", "This recording already has events.tsv. Supply --events with a stimulus channel or choose a new run to avoid stale event times.");
    if (data.write(path, copied, options) != path) {
        return parser.fail("io", std::format("Cannot write {} (it exists without --overwrite, or the folder cannot be written)", utf8_from_path(path.file_path())));
    }
    if (!parser.json_output())
        std::println("{}", utf8_from_path(path.file_path()));
    JSONObject result{{"file", utf8_from_path(path.file_path())},
                      {"datatype", datatype},
                      {"channels", data.raw.info.nchan},
                      {"samples", static_cast<double>(data.raw.last_samp) - data.raw.first_samp + 1},
                      {"sfreq_hz", data.raw.info.sfreq},
                      {"first_sample", data.raw.first_samp},
                      {"last_sample", data.raw.last_samp},
                      {"events", static_cast<int>(data.events.size())}};
    if (!eventChannel.empty()) {
        result.insert("event_channel", eventChannel);
    }
    if (!data.events.empty()) {
        result.insert("event_file", utf8_from_path(path.events_tsv_path().file_path()));
        result.insert("first_event_sample", data.raw.first_samp + data.events.front().sample);
        result.insert("last_event_sample", data.raw.first_samp + data.events.back().sample);
    }
    parser.print_result(result);
    return 0;
}
