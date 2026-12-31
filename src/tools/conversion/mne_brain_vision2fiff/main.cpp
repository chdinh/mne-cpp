//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2007
 * @brief    Convert BrainVision EEG files (.vhdr/.vmrk/.eeg) to FIFF format.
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

#include <cmath>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <string>
#include <system_error>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Convert BrainVision EEG files (.vhdr/.vmrk/.eeg) to FIFF format.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"vhdr"}, "Input BrainVision header file (.vhdr).", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"out"}, "Output FIFF file.", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"sfreq_hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}, {"exclusiveMinimum", 0}}},
                                                  {"annotations", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"file", "channels", "samples", "sfreq_hz", "annotations"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_brain_vision2fiff", MNE_CPP_VERSION);

    const std::string vhdrFile = parser.value("vhdr");
    const std::string outFile = parser.value("out");

    if (vhdrFile.empty()) {
        return parser.fail("usage", "--vhdr is required.");
    }
    if (outFile.empty()) {
        return parser.fail("usage", "--out is required.");
    }

    const auto header = path_from_utf8(vhdrFile);
    std::error_code error;
    const auto output = std::filesystem::absolute(path_from_utf8(outFile), error);
    if (error || output.filename().empty()) {
        return parser.fail("usage", "Choose a valid FIFF output filename.");
    }

    auto reader = std::make_unique<BrainVisionReader>();
    bool aliasesInput = false;
    const auto opened = reader->open_checked(header, [&](const std::filesystem::path& input) {
        if (std::filesystem::equivalent(output, input, error)) {
            aliasesInput = true;
            return std::filesystem::path{};
        }
        return std::filesystem::absolute(input, error);
    });
    if (aliasesInput) {
        return parser.fail("usage", "Choose an output path distinct from the BrainVision header, data and markers.");
    }
    if (!opened) {
        return parser.fail("format", std::format("Cannot read {}. Check the binary format, complete data frames and declared marker file.", vhdrFile));
    }
    const float sfreq = reader->sfreq();
    if (!std::isfinite(sfreq) || sfreq <= 0) {
        return parser.fail("format", "SamplingInterval must be positive and finite in microseconds.");
    }

    Raw raw = reader->to_raw();
    const int nSamples = static_cast<int>(reader->sample_count());
    const int nChan = reader->channel_count();
    raw.annotations = reader->annotations();
    raw.source = std::make_unique<RawReaderSource>(std::move(reader));

    // FIFF DATE_NONE prevents a missing start time becoming the output file's creation time.
    if (raw.info.meas_date[0] == -1 && raw.info.meas_date[1] == 0) {
        raw.info.meas_date[0] = 0;
        raw.info.meas_date[1] = std::numeric_limits<fiff_int_t>::max();
    }
    for (int c = 0; c < nChan; ++c) {
        auto& ch = raw.info.chs[static_cast<std::size_t>(c)];
        const auto lower = to_lower(ch.ch_name);
        if (lower.starts_with("sti") || lower.starts_with("trig")) {
            ch.kind = FIFFV_STIM_CH;
        }
        // The format reader has already applied the resolution and SI scale.
        ch.scanNo = ch.logNo = c + 1;
        ch.cal = 1.0f;
        ch.unit_mul = FIFF_UNITM_NONE;
        ch.chpos.coil_type = ch.kind == FIFFV_EEG_CH ? FIFFV_COIL_EEG : FIFFV_COIL_NONE;
    }

    // Stream bounded windows. Never truncate a prior recording if the
    // input ends early or a later buffer cannot be written.
    TemporaryDirectory staging(utf8_from_path(output.parent_path() / ".mne-bv"));
    const auto staged = staging.file_path("converted-raw.fif");
    if (!staging.is_valid() || staging.path().parent_path() != output.parent_path() || !write_raw_fif(staged, raw)) {
        return parser.fail("io", std::format("Cannot finish {}. Check the input samples, output folder and free space.", outFile));
    }
    std::filesystem::rename(staged, output, error);
    if (error) {
        return parser.fail("io", std::format("Cannot publish {}: {}", outFile, error.message()));
    }
    Log::info("Written FIFF: {} ({} channels, {} samples, {:.1f} Hz)", outFile, nChan, nSamples, sfreq);

    parser.print_result(JSONObject{{"file", outFile},
                                   {"channels", nChan},
                                   {"samples", nSamples},
                                   {"sfreq_hz", sfreq},
                                   {"annotations", static_cast<int>(raw.annotations.size())}});
    return 0;
}
