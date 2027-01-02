//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     ubm_event_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Private offline UBM event recipe shared by Analyze and Scan.
 */

#ifndef APPS_UBM_EVENT_P_H
#define APPS_UBM_EVENT_P_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "ubm_geometry_p.h"
#include "ubm_pool_p.h"
#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/dsp/dsp.h>
#include <mne/ml/ml.h>
#include <mne/ml/universal_brain_encoder.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cmath>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace mne::detail
{
/**
 * Export or verify the exact ordered spatial inputs to the encoder. The low-level
 * preprocessor supports missing-position sentinels. An offline probe tied to a
 * particular recording requires an actual finite position for every sensor.
 * @since 3.0.0
 */
inline Expected<JSONArray> ubm_sensor_calibration(const UniversalBrainRecording& recording, const Info& info, const JSONArray* frozen = nullptr)
{
    const bool meg = recording.device == UniversalBrainDevice::Meg;
    const auto count = std::ssize(recording.channelNames);
    const auto selected = UniversalBrainPreprocessor(recording.device).picks(info);
    const auto& features = recording.channelFeatures;
    const auto& positions = recording.positions;
    if (!count || std::ssize(selected) != count || positions.frame() != FIFFV_MNE_COORD_MNI_TAL || positions.size() != count ||
        features.rows() != count || features.cols() != (meg ? 8 : 3) || recording.center.size() != count || recording.scale.size() != count ||
        (frozen && std::ssize(*frozen) != count)) {
        return fail(ErrorCode::InvalidArgument, "Expected one MNI305 position and calibration per selected UBM channel.");
    }
    std::vector<UBMSensor> current, expected;
    for (std::size_t i = 0; i < selected.size(); ++i) {
        const auto& ch = info.chs[selected[i]];
        const auto& name = recording.channelNames[i];
        if (ch.ch_name != name || (!meg && ch.unit != FIFF_UNIT_V) ||
            (meg && (features(i, 6) != (ch.unit == FIFF_UNIT_T ? 1.0f : 0.0f) || features(i, 7) != (ch.unit == FIFF_UNIT_T_M ? 1.0f : 0.0f)))) {
            return fail(ErrorCode::InvalidArgument, "Check channel order and SI units (V, T or T/m) at {}.", name);
        }
        auto& sensor = current.emplace_back(UBMSensor{name, {}});
        for (int j = 0; j < features.cols(); ++j) {
            const double value = features(i, j);
            if (j < 3 && (!std::isfinite(positions.rr()[i, j]) || value != positions.rr()[i, j])) {
                return fail(ErrorCode::InvalidArgument, "Missing or inconsistent MNI305 position for {}. Check the montage and device-to-head transform.", name);
            }
            sensor.features.push_back(value);
        }
        if (frozen) {
            const auto& row = (*frozen)[i];
            const auto& values = row["mni305"].to_array();
            if (values.size() != sensor.features.size()) {
                return fail(ErrorCode::InvalidArgument, "Missing MNI305 features for {}. Regenerate the report and probe with Analyze.", name);
            }
            auto& target = expected.emplace_back(UBMSensor{row["name"].to_std_string(), {}});
            for (const auto& value : values) {
                if (!value.is_number()) {
                    return fail(ErrorCode::InvalidArgument, "Expected numeric MNI305 features for {}.", name);
                }
                target.features.push_back(value.to_double());
            }
        }
    }
    if (const auto error = ubm_geometry_error(current, meg, expected); !error.empty()) {
        return fail(ErrorCode::InvalidArgument, "{}", error);
    }
    JSONArray channels;
    if (!frozen) {
        for (std::size_t i = 0; i < current.size(); ++i) {
            JSONArray values;
            for (const auto value : current[i].features) {
                values.append(value);
            }
            channels.append(JSONObject{{"name", current[i].name}, {"median", recording.center(i)}, {"iqr_scale", recording.scale(i)}, {"mni305", std::move(values)}});
        }
    }
    return channels;
}

/** Bind the pooling recipe to the ordered training medians, IQRs and spatial features. @since 3.0.0 */
inline std::string ubm_event_recipe(const JSONArray& channels)
{
    return "mne-cpp.ubm-event-mean/1:" + to_hex(SHA256::hash(JSONDocument(channels).to_json(JSONDocument::Compact)));
}

/** Load a CPU export after backend registration: of eight seconds, or with @p anyWindow of any length. @since 3.0.0 */
inline Expected<UniversalBrainEncoder> load_ubm_event_encoder(const std::string& model, bool anyWindow = false)
{
    const std::array variants{ModelVariant{.file = model, .format = "onnx", .backend = "onnx", .device = InferenceDevice::Cpu, .precision = ModelPrecision::Float32}};
    auto encoder = UniversalBrainEncoder::load(variants, {}, InferencePlacement{.threads = 1, .spinning = false});
    if (!encoder) {
        return encoder;
    }
    const auto modality = encoder->metadata("mne_cpp.device");
    const auto size = encoder->metadata("mne_cpp.size");
    const auto weights = encoder->metadata("mne_cpp.weights");
    const auto licence = encoder->metadata("mne_cpp.weights_licence");
    const auto digest = encoder->metadata("mne_cpp.weights_sha256");
    const auto attribution = encoder->metadata("mne_cpp.attribution");
    const bool released = weights == "release facebook/universal-brain-" + size && licence == "CC-BY-NC-4.0" && digest.size() == 64 && !attribution.empty();
    const bool random = weights.starts_with("random initialisation, seed ") && licence == "none (random initialisation)" && digest.empty();
    if (encoder->metadata("mne_cpp.model") != "universal-brain" || size.empty() || (!released && !random) ||
        (modality != "meg" && modality != "eeg") || encoder->features() != (modality == "meg" ? 8 : 3) || (!anyWindow && encoder->samples() != 1600) || encoder->width() > 768) {
        return fail(ErrorCode::Format, "Missing or inconsistent UBM encoder metadata or shape.");
    }
    return encoder;
}

/** Derive the feature identity from the loaded encoder, not from a supplied filename. @since 3.0.0 */
inline JSONObject ubm_event_features(const UniversalBrainEncoder& encoder, const JSONArray& channels)
{
    const auto modality = encoder.metadata("mne_cpp.device");
    return JSONObject{{"model_id", "universal-brain-" + encoder.metadata("mne_cpp.size") + "-" + modality},
                      {"mne_cpp.device", modality},
                      {"mne_cpp.weights", encoder.metadata("mne_cpp.weights")},
                      {"mne_cpp.weights_licence", encoder.metadata("mne_cpp.weights_licence")},
                      {"mne_cpp.weights_sha256", encoder.metadata("mne_cpp.weights_sha256")},
                      {"mne_cpp.attribution", encoder.metadata("mne_cpp.attribution")},
                      {"feature_id", ubm_event_recipe(channels)},
                      {"dimensions", encoder.width()}};
}

/** Cut [-2, 6) s relative to an event whose onset is in seconds from the prepared segment start. @since 3.0.0 */
inline Expected<InferenceTensor> ubm_event_tokens(UniversalBrainEncoder& encoder, const UniversalBrainRecording& recording,
                                                  const InferenceTensor& positions, double onset)
{
    const auto window = recording.windows({onset - 2.0}, 8.0);
    if (!window) {
        return std::unexpected(window.error());
    }
    return encoder.encode(*window, positions);
}

/** Encode and pool one event in the recording's original channel order. @since 3.0.0 */
inline Expected<std::vector<double>> encode_ubm_event(UniversalBrainEncoder& encoder, const UniversalBrainRecording& recording,
                                                      const InferenceTensor& positions, double onset)
{
    const auto tokens = ubm_event_tokens(encoder, recording, positions, onset);
    if (!tokens) {
        return std::unexpected(tokens.error());
    }
    return pool_ubm_event(*tokens);
}
} // namespace mne::detail

#endif // APPS_UBM_EVENT_P_H
