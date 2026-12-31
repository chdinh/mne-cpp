//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2004
 * @brief    mne_process_raw main entry point.
 *
 *           Batch processing of raw MEG/EEG data.
 *           Ported from mne_browse_raw/mne_process_raw (MNE-C) by Matti Hamalainen.
 *
 *           Features:
 *           - Filter and decimate raw data
 *           - Detect and save events from trigger channels
 *           - Compute averages from description files
 *           - Compute noise covariance matrices from description files
 *           - Create SSP (Signal-Space Projection) operators
 *           - Grand averaging across multiple files
 *
 *           Compatible with MNE-C command-line options.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "batchprocessor.h"
#include <mne/base/base.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <optional>
#include <print>
#include <span>
#include <format>
#include <string>
#include <string_view>
#include <system_error>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace MNEPROCESSRAWAPP;
using namespace mne;

//=============================================================================================================
// VERSION
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================
// HELPERS
//=============================================================================================================

// Parses a number as QString::toDouble: an infinity when it overflows, 0 with @p ok false when it is no number
static double toDouble(std::string_view text, bool& ok)
{
    if (const std::optional<double> value = to_double(text)) {
        ok = true;
        return *value;
    }
    ok = false;
    // to_double rejects a number beyond the double range, for which QString returns an infinity
    const std::string number(trimmed(text));
    char* end = nullptr;
    const double parsed = std::strtod(number.c_str(), &end);
    return !number.empty() && end == number.c_str() + number.size() && std::isinf(parsed) ? parsed : 0.0;
}

//=============================================================================================================

// Parses a number as QString::toFloat: an infinity when it overflows the float range, a signed 0 when it underflows
static float toFloat(std::string_view text, bool& ok)
{
    const double value = toDouble(text, ok);
    if (std::isfinite(value) && std::abs(value) > std::numeric_limits<float>::max()) {
        ok = false;
        return value > 0 ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
    }
    const auto single = static_cast<float>(value);
    if (value != 0.0 && single == 0.0f) {
        ok = false;
    }
    return single;
}

//=============================================================================================================

static float toFloat(std::string_view text)
{
    bool ok = false;
    return toFloat(text, ok);
}

//=============================================================================================================

// A zero mask means no masking in MNE-C. Keep an invalid mask distinct from zero.
static std::optional<unsigned int> parse_mask(std::string_view text)
{
    int base = 10;
    if (text.size() >= 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        text.remove_prefix(2);
        base = 16;
    }
    text = trimmed(text);
    if (text.starts_with('+'))
        text.remove_prefix(1);
    unsigned int value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
    if (text.empty() || error != std::errc() || end != text.data() + text.size())
        return std::nullopt;
    return value;
}

//=============================================================================================================

/**
 * Prints a richly formatted, grouped help text to stdout.
 */
static void printHelp()
{
    std::print("{}",
               "\n"
               "Usage: mne_process_raw [options]\n"
               "\n"
               "  Process raw MEG/EEG data — filtering, averaging, covariance\n"
               "  computation, event detection, SSP operator creation, and decimation.\n"
               "\n"
               "  Ported from MNE-C mne_process_raw by Matti Hamalainen.\n"
               "\n"
               "General:\n"
               "  --help                    Print this help and exit.\n"
               "  --version                 Print version information and exit.\n"
               "  --cd <dir>                Change working directory before processing.\n"
               "\n"
               "Input:\n"
               "  --raw <file>              Raw data file to process.  May be given\n"
               "                            multiple times for grand averaging.\n"
               "  --grad <number>           Desired software gradient compensation order.\n"
               "  --json                    Report files and per-run sampling, events, projection and averaging counts.\n"
               "  --allowmaxshield          Allow loading of unprocessed MaxShield data.\n"
               "\n"
               "Events:\n"
               "  --events <file>           Load event list from file.\n"
               "  --eventsout <file>        Save detected events to file.\n"
               "  --allevents               Detect all trigger transitions, not just\n"
               "                            rising edges.\n"
               "  --digtrig <name>          Trigger channel name (default: 'STI 014').\n"
               "                            Use underscores for spaces (e.g. STI_014).\n"
               "  --digtrigmask <value>     Trigger channel bit mask (decimal or 0xHex).\n"
               "\n"
               "Projection (SSP):\n"
               "  --proj <file>             Load SSP vectors from file (repeatable).\n"
               "  --projon                  Activate SSP when processing.\n"
               "  --projoff                 Skip new SSP. Already projected data stay active.\n"
               "  --makeproj                Compute new SSP operators from the data.\n"
               "  --projevent <code>        Event code for projector computation.\n"
               "  --projtmin <sec>          Start time for projector window.\n"
               "  --projtmax <sec>          End time for projector window.\n"
               "  --projngrad <n>           Gradiometer SSP components  (default: 2).\n"
               "  --projnmag <n>            Magnetometer SSP components (default: 2).\n"
               "  --projneeg <n>            EEG SSP components          (default: 0).\n"
               "  --projgradrej <fT/cm>     Grad rejection for SSP      (default: 2000).\n"
               "  --projmagrej <fT>         Mag  rejection for SSP      (default: 3000).\n"
               "  --projeegrej <uV>         EEG  rejection for SSP      (default: 0).\n"
               "  --saveprojtag <tag>       Tag appended to SSP output filenames.\n"
               "\n"
               "Filtering:\n"
               "  --filtersize <n>          FIR length in samples (auto, rounded up to odd).\n"
               "  --highpass <Hz>           High-pass corner frequency.\n"
               "  --lowpass <Hz>            Low-pass  corner frequency.\n"
               "  --highpassw <Hz>          High-pass transition bandwidth.\n"
               "  --lowpassw <Hz>           Low-pass  transition bandwidth.\n"
               "  --filteroff               Do not filter the data.\n"
               "\n"
               "Output / Decimation:\n"
               "  --save <file>             Save processed raw data to file.\n"
               "  --decim <factor>          Keep every nth sample. Low-pass first to avoid aliasing.\n"
               "  --split <MiB>             Save linked FIFF parts (up to 2048 MiB).\n"
               "  --anon                    Omit the subject block and acquisition text.\n"
               "                            Dates, digitization and annotations may identify people.\n"
               "  --savehere                Write output to current dir instead of\n"
               "                            the raw file's directory.\n"
               "\n"
               "Averaging:\n"
               "  --ave <file>              Average description file (repeatable).\n"
               "  --saveavetag <tag>        Tag appended to average output filenames.\n"
               "  --gave <file>             Grand average output file.\n"
               "\n"
               "Covariance:\n"
               "  --cov <file>              Covariance description file (repeatable).\n"
               "  --savecovtag <tag>        Tag appended to covariance output filenames.\n"
               "  --gcov <file>             Grand covariance output file.\n"
               "\n"
               "Examples:\n"
               "\n"
               "  Detect events and save them:\n"
               "    mne_process_raw --raw data.fif --eventsout events.fif\n"
               "\n"
               "  Band-pass filter and save:\n"
               "    mne_process_raw --raw data.fif --highpass 1 --lowpass 40 \\\n"
               "                    --save filtered.fif\n"
               "\n"
               "  Compute averages from a description file:\n"
               "    mne_process_raw --raw data.fif --ave auditory.ave\n"
               "\n"
               "  Compute noise covariance:\n"
               "    mne_process_raw --raw data.fif --cov noise.cov\n"
               "\n"
               "  Grand average across subjects:\n"
               "    mne_process_raw --raw subj1.fif --raw subj2.fif \\\n"
               "                    --ave paradigm.ave --gave grand_avg.fif\n"
               "\n"
               "  Decimate and save with projection:\n"
               "    mne_process_raw --raw data.fif --proj ssp.fif --projon \\\n"
               "                    --decim 4 --save decimated.fif\n"
               "\n"
               "  Create SSP operators from empty-room data:\n"
               "    mne_process_raw --raw empty_room.fif --makeproj \\\n"
               "                    --projngrad 3 --projnmag 3\n"
               "\n");
}

//=============================================================================================================
// MAIN
//=============================================================================================================

/**
 * The main entry point of mne_process_raw.
 *
 * @param[in] argc  Number of command-line arguments.
 * @param[in] argv  Array of command-line argument strings.
 * @return Application exit code.
 */
int main(int argc, char* argv[])
{
    //=========================================================================
    // Set up command-line parser
    //=========================================================================
    CommandLineParser parser(
        "Process raw MEG/EEG data.\n\n"
        "Ported from MNE-C mne_process_raw by Matti Hamalainen.\n"
        "Supports filtering, averaging, covariance computation, event detection,\n"
        "SSP operator creation, and decimation of raw data files.");
    parser.add_version_option();

    // Custom help option (replaces the default one with grouped output)
    parser.add_option({{"h", "help"}, "Print this help and exit.", {}, {}});

    // --- Working directory ---
    const auto list = [](CommandLineValueInfo value) {
        value.repeatable = true;
        return value;
    };
    parser.add_option({{"cd"}, "Change working directory.", "dir", {}, CommandLineValueInfo::input_file()});

    // --- Raw data files ---
    parser.add_option({{"raw"}, "Input raw data file (may be specified multiple times).", "file", {}, list(CommandLineValueInfo::input_file(true))});

    // --- Gradient compensation ---
    parser.add_option({{"grad"}, "Desired software gradient compensation order.", "number", {}, CommandLineValueInfo::integer(0)});

    // --- MaxShield ---
    parser.add_option({{"allowmaxshield"}, "Allow unprocessed MaxShield data.", {}, {}});

    // --- Event I/O ---
    parser.add_option({{"events"}, "Load events from this file.", "file", {}, list(CommandLineValueInfo::input_file())});
    parser.add_option({{"eventsout"}, "Save detected events to this file.", "file", {}, list(CommandLineValueInfo::output_file())});
    parser.add_option({{"allevents"}, "Save all trigger line transitions (not just rising edges).", {}, {}});

    // --- Projection ---
    parser.add_option({{"proj"}, "Load SSP projection from this file (may be specified multiple times).", "file", {}, list(CommandLineValueInfo::input_file())});
    parser.add_option({{"projon"}, "Apply SSP to the data.", {}, {}});
    parser.add_option({{"projoff"}, "Skip new SSP. Already projected data stay active.", {}, {}});
    parser.add_option({{"makeproj"}, "Create new SSP operators from the data.", {}, {}});
    parser.add_option({{"projevent"}, "Event code for projector creation.", "number", {}, CommandLineValueInfo::integer(0)});
    parser.add_option({{"projtmin"}, "Start time for projector calculation (sec).", "time", {}, CommandLineValueInfo::number()});
    parser.add_option({{"projtmax"}, "End time for projector calculation (sec).", "time", {}, CommandLineValueInfo::number()});
    parser.add_option({{"projngrad"}, "Number of gradiometer components for SSP (default=2).", "value", "2", CommandLineValueInfo::integer(0)});
    parser.add_option({{"projnmag"}, "Number of magnetometer components for SSP (default=2).", "value", "2", CommandLineValueInfo::integer(0)});
    parser.add_option({{"projneeg"}, "Number of EEG components for SSP (default=0).", "value", "0", CommandLineValueInfo::integer(0)});
    parser.add_option({{"projgradrej"}, "Grad rejection for SSP (fT/cm, default=2000).", "value", "2000", CommandLineValueInfo::number(0)});
    parser.add_option({{"projmagrej"}, "Mag rejection for SSP (fT, default=3000).", "value", "3000", CommandLineValueInfo::number(0)});
    parser.add_option({{"projeegrej"}, "EEG rejection for SSP (uV, default=0).", "value", "0", CommandLineValueInfo::number(0)});
    parser.add_option({{"saveprojtag"}, "Tag for projection output files.", "tag", {}});

    // --- Filter ---
    parser.add_option({{"filtersize"}, "Zero-phase MEG/EEG FIR length in samples (auto, rounded up to odd).", "size", {}, CommandLineValueInfo::integer(1)});
    parser.add_option({{"highpass"}, "Highpass corner frequency (Hz).", "freq", {}, CommandLineValueInfo::number(0)});
    parser.add_option({{"lowpass"}, "Lowpass corner frequency (Hz).", "freq", {}, CommandLineValueInfo::number(0)});
    parser.add_option({{"highpassw"}, "Highpass transition width (Hz).", "freq", {}, CommandLineValueInfo::number(0)});
    parser.add_option({{"lowpassw"}, "Lowpass transition width (Hz).", "freq", {}, CommandLineValueInfo::number(0)});
    parser.add_option({{"filteroff"}, "Do not filter the data.", {}, {}});

    // --- Save/Decimate ---
    parser.add_option({{"save"}, "Save filtered/decimated raw data to this file.", "file", {}, list(CommandLineValueInfo::output_file())});
    parser.add_option({{"anon"}, "Omit the subject block and acquisition text. Dates, digitization and annotations may identify people.", {}, {}});
    parser.add_option({{"decim"}, "Keep every nth sample when saving (default 1). Low-pass first to avoid aliasing.", "factor", "1", CommandLineValueInfo::integer(1)});
    parser.add_option({{"split"}, "Limit each linked FIFF part to this many MiB (maximum 2048). Use new filenames.", "size", {}, CommandLineValueInfo::number(0)});

    // --- Averaging ---
    parser.add_option({{"ave"}, "Average description file (may be specified multiple times).", "file", {}, list(CommandLineValueInfo::input_file())});
    parser.add_option({{"saveavetag"}, "Tag for average output files.", "tag", {}});
    parser.add_option({{"gave"}, "Grand average output file.", "file", {}, CommandLineValueInfo::output_file()});

    // --- Covariance ---
    parser.add_option({{"cov"}, "Covariance description file (may be specified multiple times).", "file", {}, list(CommandLineValueInfo::input_file())});
    parser.add_option({{"savecovtag"}, "Tag for covariance output files.", "tag", {}});
    parser.add_option({{"gcov"}, "Grand average covariance output file.", "file", {}, CommandLineValueInfo::output_file()});

    // --- Save location ---
    parser.add_option({{"savehere"}, "Save output files in current directory instead of raw data directory.", {}, {}});

    // --- Trigger ---
    parser.add_option({{"digtrig"}, "Digital trigger channel name (default='STI 014').", "name", "STI 014"});
    parser.add_option({{"digtrigmask"}, "Mask for digital trigger channel (decimal or 0x hex).", "value", {}});

    //=========================================================================
    // Parse command-line arguments
    //=========================================================================
    const JSONObject integer{{"type", "integer"}}, text{{"type", "string"}}, flag{{"type", "boolean"}};
    const JSONObject hz{{"type", "number"}, {"x-unit", "Hz"}};
    const JSONObject saved{{"type", "object"}, {"description", "Written FIFF clock and storage after processing and decimation."}, {"properties", JSONObject{{"files", JSONObject{{"type", "array"}, {"items", text}, {"minItems", 1}}}, {"samples", integer}, {"first_sample", integer}, {"last_sample", integer}, {"last_source_sample", integer}, {"sfreq_hz", hz}, {"sample_type", JSONObject{{"type", "string"}, {"enum", JSONArray{"int32", "float32", "float64"}}}}}}, {"required", JSONArray{"files", "samples", "first_sample", "last_sample", "last_source_sample", "sfreq_hz", "sample_type"}}};
    const JSONObject run{{"type", "object"}, {"properties", JSONObject{{"channels", integer}, {"samples", integer}, {"first_sample", integer}, {"last_sample", integer}, {"sfreq_hz", hz}, {"highpass_hz", hz}, {"lowpass_hz", hz}, {"filter_taps", integer}, {"events", integer}, {"compensation", integer}, {"projectors", integer}, {"applied_projectors", integer}, {"nave", JSONObject{{"type", "array"}, {"items", integer}}}, {"covariance_dof", integer}, {"saved", saved}}}, {"required", JSONArray{"channels", "samples", "first_sample", "last_sample", "sfreq_hz", "highpass_hz", "lowpass_hz", "filter_taps", "events", "compensation", "projectors", "applied_projectors", "nave", "covariance_dof"}}};
    parser.add_json_option(JSONObject{{"type", "object"}, {"properties", JSONObject{{"files", JSONObject{{"type", "array"}, {"items", text}}}, {"runs", JSONObject{{"type", "array"}, {"items", run}, {"minItems", 1}}}, {"decimation", integer}, {"omit_subject_info", flag}}}, {"required", JSONArray{"files", "runs", "decimation", "omit_subject_info"}}});
    parser.set_effects({"write_file"});
    const bool structured = std::ranges::any_of(std::span(argv, static_cast<std::size_t>(argc)), [](const char* arg) { return std::string_view(arg) == "--json"; });
    if (structured)
        parser.process(argc, argv, "mne_process_raw", PROGRAM_VERSION);
    else if (!parser.parse(argc, argv)) {
        // The parser stops at the first problem; an unknown option is reported by name as before
        const std::string& error = parser.error_text();
        const std::string_view prefix = "Unknown option '";
        if (error.starts_with(prefix) && error.ends_with("'."))
            Log::critical("Unknown option: {}", std::string_view(error).substr(prefix.size(), error.size() - prefix.size() - 2));
        else
            Log::critical("{}", error);
        printHelp();
        return 1;
    }

    if (parser.describe_requested()) {
        std::println("{}", JSONDocument(parser.describe_json("mne_process_raw", PROGRAM_VERSION)).to_json());
        return 0;
    }
    if (parser.is_set("help")) {
        printHelp();
        return 0;
    }
    if (parser.is_set("version")) {
        std::println("mne_process_raw {}", PROGRAM_VERSION);
        return 0;
    }

    //=========================================================================
    // Change working directory if requested
    //=========================================================================
    for (const char* name : {"grad", "projevent", "projngrad", "projnmag", "projneeg", "filtersize", "decim"}) {
        const auto value = to_int(parser.value(name));
        if (parser.is_set(name) && (!value || *value < 0))
            return parser.fail("usage", std::format("Choose a nonnegative integer for --{}.", name));
    }
    for (const char* name : {"projtmin", "projtmax", "projgradrej", "projmagrej", "projeegrej", "highpass", "lowpass", "highpassw", "lowpassw", "split"}) {
        bool ok = false;
        const float value = toFloat(parser.value(name), ok);
        if (parser.is_set(name) && (!ok || !std::isfinite(value) || (value < 0 && std::string_view(name) != "projtmin" && std::string_view(name) != "projtmax")))
            return parser.fail("usage", std::format("Invalid --{} value.", name));
    }
    if (parser.is_set("projon") && parser.is_set("projoff"))
        return parser.fail("usage", "Choose either --projon or --projoff.");
    if (parser.is_set("split") && !parser.is_set("save"))
        return parser.fail("usage", "Specify --save with --split.");
    if (parser.is_set("cd")) {
        std::error_code error;
        std::filesystem::current_path(path_from_utf8(parser.value("cd")), error);
        if (error)
            return parser.fail("io", std::format("Cannot change directory to {}: {}", parser.value("cd"), error.message()));
        Log::info("Working directory changed to: {}", utf8_from_path(std::filesystem::current_path(error)));
    }

    //=========================================================================
    // Populate ProcessingSettings
    //=========================================================================
    ProcessingSettings settings;

    // Raw files
    settings.rawFiles = parser.values("raw");
    settings.strictInputs = structured;
    settings.allowMaxShield = parser.is_set("allowmaxshield");
    settings.omitSubjectInfo = parser.is_set("anon");

    // Event files
    settings.eventFiles = parser.values("events");
    settings.eventsOutFiles = parser.values("eventsout");
    settings.saveAllEvents = parser.is_set("allevents");

    // Software gradient compensation
    if (parser.is_set("grad"))
        settings.compensateTo = to_int(parser.value("grad")).value_or(-1);

    // Trigger settings
    // Underscores stand for spaces, as in MNE-C
    settings.digTrigger = parser.value("digtrig");
    std::ranges::replace(settings.digTrigger, '_', ' ');

    if (parser.is_set("digtrigmask")) {
        const auto mask = parse_mask(parser.value("digtrigmask"));
        if (!mask)
            return parser.fail("usage", "Choose an unsigned 32-bit --digtrigmask in decimal or 0x hexadecimal.");
        settings.digTriggerMask = *mask;
    }

    // Projection settings
    settings.projFiles = parser.values("proj");
    if (parser.is_set("projon"))
        settings.projOn = 1;
    else if (parser.is_set("projoff"))
        settings.projOn = 0;

    settings.makeProj = parser.is_set("makeproj");
    settings.projEvent = to_int(parser.value("projevent")).value_or(0);
    settings.projTmin = toFloat(parser.value("projtmin"));
    settings.projTmax = toFloat(parser.value("projtmax"));
    settings.projNGrad = to_int(parser.value("projngrad")).value_or(0);
    settings.projNMag = to_int(parser.value("projnmag")).value_or(0);
    settings.projNEeg = to_int(parser.value("projneeg")).value_or(0);
    settings.projGradReject = toFloat(parser.value("projgradrej")) * 1e-13f;
    settings.projMagReject = toFloat(parser.value("projmagrej")) * 1e-15f;
    settings.projEegReject = toFloat(parser.value("projeegrej")) * 1e-6f;
    settings.saveProjTag = parser.value("saveprojtag");
    if (!settings.saveProjTag.empty())
        settings.makeProj = true;

    if (!parser.is_set("filteroff")) {
        settings.highpass = to_double(parser.value("highpass")).value_or(0.0);
        settings.lowpass = to_double(parser.value("lowpass")).value_or(0.0);
        settings.highpassWidth = to_double(parser.value("highpassw")).value_or(0.0);
        settings.lowpassWidth = to_double(parser.value("lowpassw")).value_or(0.0);
        settings.filterLength = to_int(parser.value("filtersize")).value_or(0);
        if (parser.is_set("filtersize") && (settings.filterLength <= 0 || (settings.highpass == 0 && settings.lowpass == 0)))
            return parser.fail("usage", "Choose a positive --filtersize with --highpass or --lowpass.");
        if ((parser.is_set("highpassw") && settings.highpass == 0) || (parser.is_set("lowpassw") && settings.lowpass == 0))
            return parser.fail("usage", "Set --highpass with --highpassw and --lowpass with --lowpassw.");
        if (settings.lowpass > 0 && settings.highpass >= settings.lowpass)
            return parser.fail("usage", "Choose a --highpass frequency below --lowpass.");
    }

    // Save settings
    settings.saveFiles = parser.values("save");
    if (parser.is_set("split")) {
        const double mib = to_double(parser.value("split")).value_or(0.0);
        if (mib <= 1.0 || mib > 2048.0)
            return parser.fail("usage", "Choose --split above 1 MiB and at most 2048 MiB. Allow space for the header, one data buffer and the annotation reserve.");
        settings.splitSize = static_cast<std::uint64_t>(mib * 1048576.0);
    }
    settings.decimation = to_int(parser.value("decim")).value_or(0);


    // Averaging settings
    settings.aveFiles = parser.values("ave");
    settings.saveAveTag = parser.value("saveavetag");
    settings.grandAveFile = parser.value("gave");

    // Covariance settings
    settings.covFiles = parser.values("cov");
    settings.saveCovTag = parser.value("savecovtag");
    settings.grandCovFile = parser.value("gcov");

    // Other settings
    settings.saveHere = parser.is_set("savehere");

    //=========================================================================
    // Validate required options
    //=========================================================================
    if (settings.rawFiles.empty()) {
        if (structured)
            return parser.fail("usage", "At least one --raw file must be specified.");
        Log::critical("Error: At least one --raw file must be specified.");
        printHelp();
        return 1;
    }

    //=========================================================================
    // Run batch processing
    //=========================================================================
    if (settings.decimation < 1 || settings.decimation > std::numeric_limits<int>::max() / 2000)
        return parser.fail("usage", "Choose a positive --decim factor supported by the FIFF writer.");
    if (settings.makeProj && !settings.projFiles.empty())
        return parser.fail("usage", "Choose existing --proj files or create new projectors.");
    if ((!settings.grandAveFile.empty() && (settings.aveFiles.empty() || settings.rawFiles.size() < 2)) ||
        (!settings.grandCovFile.empty() && (settings.covFiles.empty() || settings.rawFiles.size() < 2)))
        return parser.fail("usage", "Grand outputs require at least two recordings and the corresponding --ave or --cov description.");
    for (const char* key : {"events", "eventsout", "ave", "cov", "save"})
        if (parser.values(key).size() > settings.rawFiles.size())
            return parser.fail("usage", std::format("More --{} options than --raw inputs.", key));

    if (!structured)
        return BatchProcessor::run(settings);
    LogCapture capture;
    Log::set_level(Log::Level::Warning);
    JSONObject result;
    if (BatchProcessor::run(settings, &result) != 0) {
        std::string diagnostic;
        for (const auto& entry : capture.entries()) {
            if (!diagnostic.empty())
                diagnostic += " ";
            diagnostic += entry.message;
        }
        return parser.fail("processing", diagnostic.empty() ? "Raw processing failed." : diagnostic);
    }
    parser.print_result(result);
    return 0;
}
