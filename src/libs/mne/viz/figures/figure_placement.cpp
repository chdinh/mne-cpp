//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     figure_placement.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    FigurePlacement class definition.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "figure_placement.h"
#include <mne/base/json.h>
#include <mne/base/log.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <format>
#include <fstream>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne::viz;

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

namespace
{

constexpr const char* frame_name(std::int32_t frame)
{
    switch (frame) {
        case FIFFV_COORD_HEAD:
            return "head";
        case FIFFV_COORD_DEVICE:
            return "device";
        case FIFFV_COORD_MRI:
            return "mri";
        default:
            break;
    }
    return "unknown";
}

mne::JSONObject point_json(const PlacementPoint& point)
{
    mne::JSONObject json;
    json.insert("role", point.role());
    if (point.vertex().valid()) {
        json.insert("hemi", point.hemi() == 0 ? "lh" : "rh");
        json.insert("vertex", point.vertex().value());
    }
    if (point.position()) {
        const Eigen::Vector3d p = Eigen::Map<const Eigen::Vector3f>(point.position()->r().data()).cast<double>();
        json.insert("position", mne::JSONArray{p.x(), p.y(), p.z()});
    }
    if (!point.channel().empty()) {
        json.insert("channel", point.channel());
    }
    if (point.layout()) {
        json.insert("layout", mne::JSONArray{(*point.layout())[0], (*point.layout())[1]});
    }
    if (point.voxel()) {
        json.insert("voxel", mne::JSONArray{(*point.voxel())[0], (*point.voxel())[1], (*point.voxel())[2]});
    }
    if (!point.name().empty()) {
        json.insert("name", point.name());
    }
    if (std::isfinite(point.value())) {
        json.insert("value", point.value());
    }
    if (std::isfinite(point.time())) {
        json.insert("time_ms", 1000.0 * point.time());
    }
    return json;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

FigurePlacement::FigurePlacement(std::int32_t frame)
: m_frame(frame)
{
}

//=============================================================================================================

void FigurePlacement::set_surface(std::string surface)
{
    m_surface = std::move(surface);
}

//=============================================================================================================

void FigurePlacement::set_time(double seconds)
{
    m_time = seconds;
}

//=============================================================================================================

PlacementPoint& FigurePlacement::add(std::string role)
{
    return m_points.emplace_back(std::move(role));
}

//=============================================================================================================

void FigurePlacement::add_peak(std::string role, int hemi, const Eigen::VectorXf& values)
{
    if (values.size() == 0) {
        return;
    }
    Eigen::Index vertex = 0;
    const float largest = values.cwiseAbs().maxCoeff(&vertex);
    if (largest > 0.0f) {
        add(std::move(role)).on_vertex(hemi, mne::VertexIndex(static_cast<int>(vertex))).with_value(static_cast<double>(values(vertex)));
    }
}

//=============================================================================================================

const std::vector<PlacementPoint>& FigurePlacement::points() const noexcept
{
    return m_points;
}

//=============================================================================================================

mne::Expected<std::string> FigurePlacement::to_json(const std::string& figure) const
{
    // A record states its positions in one frame, the one the checker transforms from
    for (const PlacementPoint& point : m_points) {
        if (point.position()) {
            if (auto inFrame = point.position()->expect_frame(m_frame, std::format("FigurePlacement: point \"{}\"", point.role())); !inFrame) {
                return std::unexpected(inFrame.error());
            }
        }
    }
    mne::JSONObject json;
    json.insert("format", "mne-cpp-figure-placement/1");
    if (!figure.empty()) {
        json.insert("figure", figure);
    }
    json.insert("frame", frame_name(m_frame));
    json.insert("surface", m_surface);
    if (std::isfinite(m_time)) {
        json.insert("time_ms", 1000.0 * m_time);
    }
    mne::JSONArray points;
    points.reserve(m_points.size());
    for (const PlacementPoint& point : m_points) {
        points.append(point_json(point));
    }
    json.insert("points", std::move(points));
    return mne::JSONDocument(std::move(json)).to_json();
}

//=============================================================================================================

std::filesystem::path FigurePlacement::save(const std::filesystem::path& figure) const
{
    if (figure.empty()) {
        return {};
    }
    const mne::Expected<std::string> json = to_json(mne::utf8_from_path(figure.filename()));
    if (!json) {
        mne::Log::warning("{}; the placement record of {} is not written", json.error().what(), mne::utf8_from_path(figure.filename()));
        return {};
    }
    std::filesystem::path path = figure;
    path.replace_extension(".placement.json");
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream << *json;
    return stream ? path : std::filesystem::path();
}
