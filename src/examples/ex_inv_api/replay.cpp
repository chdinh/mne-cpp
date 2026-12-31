//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     replay.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Replay right visual events from FIFF and localize the average within left V1.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/engine/engine.h>
#include <mne/fs/fs.h>
#include <mne/fwd/fwd.h>
#include <mne/inv/inv.h>
#include <mne/io/io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <print>
#include <string>
#include <string_view>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

/** Replay the short sample recording and check a right-field visual response in left V1. @since 3.0.0 */
int replay_to_sources(const std::string& data)
{
    const auto failReplay = [](std::string_view message) {
        std::println(stderr, "Visual replay failed. {}", message);
        return EXIT_FAILURE;
    };

    //! [inv_replay_trigger]
    const auto path = data + "/MEG/sample/sample_audvis_trunc_raw.fif";
    const auto raw = read_raw_fif(path);
    if (!raw) {
        return failReplay("Check --data and the sample_audvis_trunc_raw.fif fixture.");
    }
    const auto& names = raw->info.ch_names;
    const auto trigger = std::ranges::find(names, "STI 014");
    if (trigger == names.end() || std::abs(raw->info.sfreq - 300.3074951171875) > 1e-6) {
        return failReplay("Expected the 300.3075 Hz sample recording with STI 014.");
    }
    auto input = StreamSource::open("fiff://" + path + "?realtime=1&speed=10");
    if (!input) {
        return failReplay(input.error().message);
    }
    auto average = std::make_shared<EvokedStream>(EvokedStream::Settings{
        .pre_stim = 30, .post_stim = 150, .trigger_channel = static_cast<int>(trigger - names.begin()), .averages = 50, .baseline = std::pair(-0.1f, 0.0f), .event_codes = {4}});
    NodeGraph graph;
    graph.add("source", *input).add("average", average);
    graph.connect("source", "average");
    auto compiled = CompiledGraph::compile(graph, {.block_size = 64});
    if (!compiled) {
        return failReplay(compiled.error().message);
    }
    BlockExecutor executor(*compiled);
    auto stats = executor.run({.timeout = std::chrono::seconds(5)});
    if (!stats || stats->lost || stats->gaps || stats->samples != 6007) {
        return failReplay("Expected 6007 uninterrupted samples. Check source timing and device status.");
    }
    auto responses = average->evoked();
    if (responses.evoked.size() != 1 || responses.evoked.front().nave != 5) {
        return failReplay("Expected five complete epochs for STI 014 code 4.");
    }
    //! [inv_replay_trigger]

    //! [inv_replay_inverse]
    auto& response = responses.evoked.front();
    if (response.info.ch_names != names || response.info.sfreq != raw->info.sfreq) {
        return failReplay("The stream channel order or sample rate differs from the original FIFF.");
    }
    // Restore the original geometry, bad channels and projectors on the same ordered sensors.
    response.info = raw->info;
    for (auto& projection : response.info.projs) {
        projection.active = true;
    }
    const auto subjects = path_from_utf8(data + "/subjects");
    Label v1;
    Label::read(subjects / "sample/label/lh.V1.label", v1);
    const auto forward = Forward(path_from_utf8(data + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif")).pick_regions({v1});
    const auto noise = read_cov(data + "/MEG/sample/sample_audvis-cov.fif");
    if (!noise || response.info.projs.size() != 4 || forward.nsource != 70) {
        return failReplay("Check the covariance, four SSP projectors, sample forward model and left V1 label.");
    }
    const auto inverse = InverseOperator::make_inverse_operator(response.info, forward, *noise, 0.2f, 0.8f);
    MinimumNorm solver(inverse, 1.0f / 9.0f, "dSPM");
    const auto estimate = solver.calculateInverse(response);
    //! [inv_replay_inverse]

    //! [inv_replay_peak]
    if (estimate.vertices.size() != 70 || estimate.data.rows() != 70 || estimate.data.cols() != 180 ||
        estimate.times.size() != 180 || !estimate.data.allFinite()) {
        return failReplay("Expected 70 left V1 sources and 180 finite time samples.");
    }
    double peak = -1;
    int vertex = -1;
    double latency = 0;
    for (int t = 0; t < estimate.times.size(); ++t) {
        const double seconds = estimate.times(t);
        if (seconds >= 0.05 && seconds <= 0.20) {
            for (std::size_t row = 0; row < estimate.vertices.size(); ++row) {
                if (estimate.data(row, t) > peak) {
                    peak = estimate.data(row, t);
                    vertex = estimate.vertices[row].value();
                    latency = seconds;
                }
            }
        }
    }
    const FreeSurferSurface white("sample", 0, "white", subjects);
    if (vertex < 0 || vertex >= white.rr().rows()) {
        return failReplay("The peak vertex is missing from sample/surf/lh.white.");
    }
    const auto& rr = white.rr();
    std::println("{} epochs, left V1 vertex {}, {:.3f} ms, dSPM {:.6f}, surface RAS ({:.3f}, {:.3f}, {:.3f}) mm",
                 response.nave, vertex, latency * 1000, peak, rr(vertex, 0) * 1000, rr(vertex, 1) * 1000, rr(vertex, 2) * 1000);
    if (vertex != 12460 || std::abs(latency - 55.0 / raw->info.sfreq) > 1e-7 || std::abs(peak - 9.932711089955127) > 1e-5 ||
        std::abs(rr(vertex, 0) * 1000 + 4.907101) > 1e-4 || std::abs(rr(vertex, 1) * 1000 + 67.790359) > 1e-4 ||
        std::abs(rr(vertex, 2) * 1000 - 9.145612) > 1e-4) {
        return failReplay("The peak differs from the MNE-Python sample reference. Check the recording and anatomical files.");
    }
    //! [inv_replay_peak]
    return EXIT_SUCCESS;
}
