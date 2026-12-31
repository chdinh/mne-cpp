//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     ubm_geometry_p.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Ordered MNI305 geometry checks for offline UBM calibration and replay.
 */

#ifndef APPS_UBM_GEOMETRY_P_H
#define APPS_UBM_GEOMETRY_P_H

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <format>
#include <span>
#include <string>
#include <vector>

namespace mne::detail
{
/** MNI305 metres, followed for MEG by a unit direction and magnetometer/gradiometer indicators. @since 3.0.0 */
struct UBMSensor
{
    std::string name;
    std::vector<double> features;
};

/**
 * Compare full sensor signatures. A planar pair and magnetometer may share a position.
 * Float32 rotations incur rounding in two frame changes. Bound absolute errors as in the
 * pinned application map (2e-7 m) and preprocessing direction oracle (1e-6). Types are exact.
 * @since 3.0.0
 */
inline bool same_ubm_sensor(std::span<const double> a, std::span<const double> b)
{
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t j = 0; j < a.size(); ++j) {
        const double tolerance = j < 3 ? 2e-7 : j < 6 ? 1e-6
                                                      : 0;
        if (!(std::abs(a[j] - b[j]) <= tolerance)) {
            return false;
        }
    }
    return true;
}

/**
 * Return an actionable diagnostic or an empty string. Reject ambiguous identities before
 * comparing the ordered calibration to the recording. Keep co-located MEG triplets distinct.
 * @since 3.0.0
 */
inline std::string ubm_geometry_error(std::span<const UBMSensor> sensors, bool meg, std::span<const UBMSensor> calibration = {})
{
    if (sensors.empty() || (!calibration.empty() && sensors.size() != calibration.size())) {
        return "Check the number of ordered MNI305 sensor rows against the training calibration.";
    }
    const auto validate = [meg](std::span<const UBMSensor> rows) -> std::string {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& [name, f] = rows[i];
            if (name.empty() || f.size() != (meg ? 8u : 3u) ||
                !std::ranges::all_of(f, [](double v) { return std::isfinite(v); }) ||
                (f[0] == 0 && f[1] == 0 && f[2] == 0)) {
                return std::format("Missing or invalid MNI305 geometry for sensor {} at row {}. Check the montage and transforms.", name, i);
            }
            // Neuromag FIFF direction cosines can be rounded to four decimal places.
            // This norm check is separate from the tighter component-wise replay check.
            if (meg && (std::abs(std::hypot(f[3], f[4], f[5]) - 1.0) > 2e-4 || !((f[6] == 1 && f[7] == 0) || (f[6] == 0 && f[7] == 1)))) {
                return std::format("Invalid MEG direction or sensor type for {}. Check the coil axes and device-to-head transform.", name);
            }
            for (std::size_t j = 0; j < i; ++j) {
                if (rows[j].name == name || same_ubm_sensor(rows[j].features, f)) {
                    return std::format("Duplicate UBM sensor name or geometry at rows {} ({}) and {} ({}).", j, rows[j].name, i, name);
                }
            }
        }
        return {};
    };
    if (auto error = validate(sensors); !error.empty() || calibration.empty()) {
        return error;
    }
    if (auto error = validate(calibration); !error.empty()) {
        return error;
    }
    for (std::size_t i = 0; i < sensors.size(); ++i) {
        if (sensors[i].name != calibration[i].name || !same_ubm_sensor(sensors[i].features, calibration[i].features)) {
            return std::format("MNI305 features or order differ at sensor {} (row {}). Use the same montage, coil axes and transforms as Analyze.", sensors[i].name, i);
        }
    }
    return {};
}
} // namespace mne::detail

#endif // APPS_UBM_GEOMETRY_P_H
