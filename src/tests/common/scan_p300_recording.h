//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_p300_recording.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Temporary scaled EEG and trigger recording shared by Scan replay tests.
 */

#ifndef TEST_SCAN_P300_RECORDING_H
#define TEST_SCAN_P300_RECORDING_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/acq/fiff/fiff_recorder.h>
#include <mne/acq/sample_stream.h>
#include <mne/base/json.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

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
    info.channels = {{.name = "STI 014", .kind = StreamChannelKind::Stim, .unit = StreamUnit::None},
                     {.name = "Pz", .kind = StreamChannelKind::Eeg, .unit = StreamUnit::Volt, .scale = 0.125}};
    auto writer = StreamWriter::create(info);
    if (!writer) {
        return false;
    }
    auto recorder = FIFFRecorder::start(writer->stream(), path, {.bufferSamples = 83, .directIo = false});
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
} // namespace mne::test

#endif // TEST_SCAN_P300_RECORDING_H
