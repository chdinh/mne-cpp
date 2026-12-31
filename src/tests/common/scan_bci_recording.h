//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_bci_recording.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Temporary scaled EEG and trigger recording shared by Scan replay tests.
 */

#ifndef TEST_SCAN_BCI_RECORDING_H
#define TEST_SCAN_BCI_RECORDING_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/acq/fiff/fiff_recorder.h>
#include <mne/acq/sample_stream.h>
#include <mne/base/json.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>
#include <cstring>
#include <string>

namespace mne::test
{
// Two scaled channels. Each pulse stays high for 42 samples, including across
// file buffers and replay commits. Each rising edge is one flash.
inline bool write_p300_recording(const std::string& path, const JSONObject& example, bool markBad, bool malformed)
{
    StreamInfo info;
    info.name = "p300";
    info.sfreq = 100;
    info.format = SampleFormat::Float64;
    info.replayFirstSample = 1000;
    info.channels = {{.name = "STI 014", .kind = StreamChannelKind::Stim, .unit = StreamUnit::None, .fiff = {}, .location = {}},
                     {.name = "Pz", .kind = StreamChannelKind::Eeg, .unit = StreamUnit::Volt, .scale = 0.125, .fiff = {}, .location = {}}};
    auto writer = StreamWriter::create(info);
    if (!writer) {
        return false;
    }
    FIFFRecorderOptions options;
    options.bufferSamples = 83;
    options.directIo = false;
    auto recorder = FIFFRecorder::start(writer->stream(), path, options);
    if (!recorder || (markBad && !recorder->annotate(300, 10, "BAD_ACQ_SKIP").ok())) {
        return false;
    }
    const auto& eeg = example["eeg_v"].to_array();
    auto view = writer->beginWrite(eeg.size());
    if (!view) {
        return false;
    }
    std::size_t i = 0;
    for (std::size_t p = 0; p < view->partCount(); ++p) {
        const auto& part = view->part(p);
        for (std::size_t j = 0; j < part.samples; ++j, ++i) {
            const auto code = example["selections"][i / 260]["flashes"][(i / 65) % 4]["code"].to_int();
            const auto t = i % 65;
            const double pulse = malformed && i == 280 ? 1.5 : (t >= 20 && t < 62 ? code : 0);
            const double sample = eeg[i].to_double() * 8;
            std::memcpy(part.at(0, j), &pulse, sizeof(double));
            std::memcpy(part.at(1, j), &sample, sizeof(double));
        }
    }
    writer->commit(eeg.size());
    writer->finish();
    return recorder->stop().ok() && recorder->stats().samples == eeg.size() && recorder->stats().lost == 0;
}

// Deliberately reverse C3 and C4 in the file and give them different scale factors.
// The trigger pulse and EEG cross both the 83-sample file buffers and replay commits.
inline bool write_imagery_recording(const std::string& path, const JSONArray& trials, int leftCode = 769, int rightCode = 770)
{
    StreamInfo info;
    info.name = "imagery";
    info.sfreq = 100;
    info.format = SampleFormat::Float64;
    info.replayFirstSample = 990;
    info.channels = {{.name = "C4", .kind = StreamChannelKind::Eeg, .unit = StreamUnit::Volt, .scale = 0.125, .fiff = {}, .location = {}},
                     {.name = "STI 014", .kind = StreamChannelKind::Stim, .unit = StreamUnit::None, .fiff = {}, .location = {}},
                     {.name = "C3", .kind = StreamChannelKind::Eeg, .unit = StreamUnit::Volt, .scale = 0.5, .fiff = {}, .location = {}}};
    auto writer = StreamWriter::create(info);
    if (!writer) {
        return false;
    }
    FIFFRecorderOptions options;
    options.bufferSamples = 83;
    options.directIo = false;
    auto recorder = FIFFRecorder::start(writer->stream(), path, options);
    const auto length = 10 + trials.size() * 160;
    auto view = writer->beginWrite(length);
    if (!recorder || !view) {
        return false;
    }
    std::size_t sample = 0;
    for (std::size_t part = 0; part < view->partCount(); ++part) {
        const auto& block = view->part(part);
        for (std::size_t i = 0; i < block.samples; ++i, ++sample) {
            // Large artifacts in the inter-trial gaps must never enter a trial.
            double c3 = 0.001, c4 = 0.001, pulse = 0;
            if (sample >= 10) {
                const auto n = (sample - 10) / 160;
                const auto j = (sample - 10) % 160;
                if (j < 150) {
                    c3 = trials[n]["c3_v"][j].to_double() * 2;
                    c4 = trials[n]["c4_v"][j].to_double() * 8;
                }
                if (j < 80) {
                    pulse = n % 2 == 0 ? leftCode : rightCode;
                }
            }
            std::memcpy(block.at(0, i), &c4, sizeof(double));
            std::memcpy(block.at(1, i), &pulse, sizeof(double));
            std::memcpy(block.at(2, i), &c3, sizeof(double));
        }
    }
    writer->commit(length);
    writer->finish();
    return recorder->stop().ok() && recorder->stats().samples == length && recorder->stats().lost == 0;
}
} // namespace mne::test

#endif // TEST_SCAN_BCI_RECORDING_H
