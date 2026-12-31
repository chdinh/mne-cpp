//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     scan_frame_preview.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Toolkit-independent drawing of Scan cues, gauges, targets, cursors and RSVP stimuli.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "scan_frame_preview.h"
#include <scan_alpha_replay.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::viz;

namespace
{
using Schedule = ScanFrameSchedule;
constexpr Color accent{75, 219, 201};
constexpr Color track{66, 83, 105};

void draw_target(Canvas& canvas, Point center, double unit, Schedule::Target target)
{
    const double sign = target == Schedule::Target::Left ? -1.0 : 1.0;
    const double x = center.x + sign * 0.4 * unit;
    const double y = center.y;
    const double radius = 0.048 * unit;
    canvas.set_pen(Pen{accent, 0.01 * unit});
    canvas.set_brush(Brush::solid(Color::black()));
    canvas.draw_rounded_rect({x - radius, y - 1.5 * radius, 2 * radius, 3 * radius}, radius * 0.4, radius * 0.4);
    canvas.set_pen(Pen::none());
    canvas.set_brush(Brush::solid(accent));
    canvas.draw_polygon(std::array{Point{x + sign * radius * 1.9, y},
                                   Point{x + sign * radius * 1.35, y - radius * 0.55},
                                   Point{x + sign * radius * 1.35, y + radius * 0.55}});
}

void draw_p300(Canvas& canvas, Point center, double side, std::optional<std::uint8_t> symbol, bool decision)
{
    // Fixed positions throughout the run. The classifier sees independent
    // target labels, but neither a flash nor the feedback reveals them.
    const double cell = side * 0.34;
    const double offset = side * 0.21;
    canvas.set_font(Font{.family = {}, .pixel_size = 0.17 * side, .bold = true});
    for (std::uint8_t i = 0; i < 4; ++i) {
        const double x = center.x + (i % 2 == 0 ? -offset : offset);
        const double y = center.y + (i < 2 ? -offset : offset);
        const bool active = symbol && *symbol == i;
        const Rect tile{x - 0.5 * cell, y - 0.5 * cell, cell, cell};
        canvas.set_pen(Pen::none());
        canvas.set_brush(Brush::solid(active ? (decision ? accent : Color::white()) : track));
        canvas.draw_rounded_rect(tile, 0.04 * side, 0.04 * side);
        canvas.set_pen(active ? Color::black() : Color::white());
        canvas.draw_text(tile, Align::Center, std::to_string(i));
        if (decision && active) {
            canvas.set_pen(Pen{Color::black(), 0.012 * side});
            canvas.draw_polyline(std::array{Point{x + 0.07 * side, y + 0.10 * side}, Point{x + 0.09 * side, y + 0.12 * side}, Point{x + 0.13 * side, y + 0.07 * side}});
        }
    }
    canvas.set_pen(Pen::none());
    canvas.set_brush(Brush::solid(Color::white()));
    if (decision && !symbol) {
        canvas.draw_rect({center.x - 0.03 * side, center.y - 0.005 * side, 0.06 * side, 0.01 * side});
    } else {
        canvas.draw_ellipse(center, 0.01 * side, 0.01 * side);
    }
}

bool draw_rsvp(Canvas& canvas, Point center, double side, const Schedule::Rsvp& stimulus, std::span<const std::shared_ptr<const Image>> images)
{
    if (stimulus.image) {
        const auto id = *stimulus.image;
        if (id >= images.size() || !images[id]) {
            return false;
        }
        const auto& image = *images[id];
        if (image.width <= 0 || image.height <= 0 || image.rgba.size() % 4 != 0 ||
            image.rgba.size() / 4 != static_cast<std::uint64_t>(image.width) * static_cast<std::uint64_t>(image.height)) {
            return false;
        }
        const double scale = 0.75 * side / std::max(image.width, image.height);
        const double w = image.width * scale;
        const double h = image.height * scale;
        canvas.draw_image({center.x - w * 0.5, center.y - h * 0.5, w, h}, images[id], true);
    }
    // A black halo keeps fixation visible over light images. A target changes shape as well as color.
    canvas.set_pen(Pen::none());
    for (const bool halo : {true, false}) {
        const double pad = halo ? side * 0.005 : 0.0;
        const double radius = 0.021 * side + pad;
        const double half = 0.005 * side + pad;
        canvas.set_brush(Brush::solid(halo ? Color::black() : (stimulus.target ? accent : Color::white())));
        if (stimulus.target) {
            canvas.draw_ellipse(center, radius, radius);
        } else {
            canvas.draw_rect({center.x - radius, center.y - half, 2 * radius, 2 * half});
            canvas.draw_rect({center.x - half, center.y - radius, 2 * half, 2 * radius});
        }
    }
    return true;
}

DisplayList draw_preview(auto& schedule, Schedule::Time now, Schedule::Source source, int width, int height, std::span<const std::shared_ptr<const Image>> images)
{
    Canvas canvas(std::max(1, width), std::max(1, height), Color::black());
    if (width < 64 || height < 64) {
        static_cast<void>(schedule.refresh(now, Schedule::Source::Invalid));
        return canvas.take();
    }
    const auto visual = schedule.refresh(now, source);
    const Point center{width * 0.5, height * 0.5};
    const double unit = std::min<double>(width, 1.5 * height);
    const double span = 0.8 * unit;
    const double left = center.x - span * 0.5;
    canvas.set_antialiasing(true);
    canvas.set_pen(Pen::none());
    if (const auto* cue = std::get_if<Schedule::Cue>(&visual)) {
        const auto text = std::to_string(cue->code);
        const double size = std::min(0.24 * unit, span / static_cast<double>(text.size()));
        canvas.set_pen(Color::white());
        canvas.set_font(Font{.family = {}, .pixel_size = size, .bold = true});
        canvas.draw_text({0, 0, static_cast<double>(width), static_cast<double>(height)}, Align::Center, text);
    } else if (const auto* gauge = std::get_if<Schedule::Gauge>(&visual)) {
        const double radius = unit * 0.02;
        canvas.set_brush(Brush::solid(track));
        canvas.draw_rounded_rect({left, center.y - radius, span, 2 * radius}, radius, radius);
        const double filled = gauge->level * span;
        if (filled > 0) {
            const double r = std::min(radius, 0.5 * filled);
            canvas.set_brush(Brush::solid(accent));
            canvas.draw_rounded_rect({left, center.y - radius, filled, 2 * radius}, r, r);
        }
        canvas.set_brush(Brush::solid(Color::white()));
        canvas.draw_rect({center.x - 0.003 * unit, center.y + 1.6 * radius, 0.006 * unit, 1.2 * radius});
        canvas.draw_rounded_rect({left + filled - 0.006 * unit, center.y - 1.6 * radius, 0.012 * unit, 3.2 * radius}, 0.005 * unit, 0.005 * unit);
    } else if (const auto* target = std::get_if<Schedule::Target>(&visual)) {
        draw_target(canvas, center, unit, *target);
    } else if (const auto* cursor = std::get_if<Schedule::Cursor>(&visual)) {
        canvas.set_brush(Brush::solid(track));
        canvas.draw_rect({left, center.y - unit * 0.004, span, unit * 0.008});
        if (cursor->target) {
            draw_target(canvas, center, unit, *cursor->target);
        }
        canvas.set_brush(Brush::solid(Color::white()));
        canvas.draw_ellipse({center.x + 0.5 * cursor->position * span, center.y}, unit * 0.026, unit * 0.026);
    } else if (const auto* flash = std::get_if<Schedule::P300Flash>(&visual)) {
        draw_p300(canvas, center, std::min(width, height), flash->symbol, false);
    } else if (const auto* selection = std::get_if<Schedule::P300Selection>(&visual)) {
        draw_p300(canvas, center, std::min(width, height), selection->symbol, true);
    } else if (const auto* stimulus = std::get_if<Schedule::Rsvp>(&visual)) {
        if (!draw_rsvp(canvas, center, std::min(width, height), *stimulus, images)) {
            static_cast<void>(schedule.refresh(now, Schedule::Source::Invalid));
        }
    }
    return canvas.take();
}
} // namespace

//=============================================================================================================

DisplayList mne::scan_frame_preview(ScanFrameSchedule& schedule, ScanFrameSchedule::Time now, ScanFrameSchedule::Source source,
                                    int width, int height, std::span<const std::shared_ptr<const Image>> images)
{
    return draw_preview(schedule, now, source, width, height, images);
}

//=============================================================================================================

DisplayList mne::scan_frame_preview(ScanAlphaReplay& replay, ScanFrameSchedule::Time now, ScanFrameSchedule::Source source, int width, int height)
{
    return draw_preview(replay, now, source, width, height, {});
}
