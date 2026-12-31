//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_scan_preview.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Offscreen pixel and interlock checks for Scan feedback, without any display host.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <scan_alpha_replay.h>
#include <scan_frame_preview.h>
#include <scan_frame_schedule.h>
#include <scan_imagery_replay.h>
#include <scan_p300_replay.h>
#include <mne/base/raster_image.h>
#include <mne/viz/figures/display_list.h>
#include <mne/viz/figures/raster_renderer.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <chrono>
#include <limits>
#include <memory>
#include <optional>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::viz;
using namespace std::chrono_literals;

namespace
{
using Schedule = ScanFrameSchedule;
using Source = Schedule::Source;
using Target = Schedule::Target;
constexpr Schedule::Time first{9007199254740993ns};
constexpr RGB black{};
constexpr RGB white{255, 255, 255};
constexpr RGB teal{75, 219, 201};

bool prepare(Schedule& schedule, const Schedule::Visual& visual)
{
    return schedule.armByOperator(first, 20ms, 10ms) &&
        schedule.submit(first, Source::Ready, {8, 177, visual}).status == Schedule::Status::OnTime;
}

bool blank(const DisplayList& scene)
{
    return scene.commands.empty() && scene.background == Color::black();
}

bool has_ink(const RasterImage& image, int start, int end)
{
    for (int x = start; x < end; ++x) {
        for (int y = 0; y < image.height(); ++y) {
            if (image.pixel(x, y) != black) {
                return true;
            }
        }
    }
    return false;
}
} // namespace

//=============================================================================================================

class TestScanPreview
{
public:
    void placement()
    {
        Schedule schedule;
        const auto paint = [&] {
            return scan_frame_preview(schedule, first + 1ms, Source::Ready, 400, 240);
        };
        MNE_VERIFY(prepare(schedule, Schedule::Cue{42}));
        const auto cue = paint();
        MNE_VERIFY(cue == paint());
        MNE_VERIFY(has_ink(to_raster(cue), 150, 250));
        MNE_VERIFY(prepare(schedule, Schedule::Cue{7}));
        MNE_VERIFY(!(cue == paint()));

        // The horizontal range covers 80% of 1.5 times the height, x = 56 to 344.
        MNE_VERIFY(prepare(schedule, Schedule::Gauge{0.25, first}));
        const auto gauge = to_raster(paint());
        MNE_VERIFY(gauge.pixel(80, 120) == teal);
        MNE_VERIFY(gauge.pixel(128, 120) == white);
        MNE_VERIFY(gauge.pixel(200, 120) != teal);
        MNE_VERIFY(gauge.pixel(200, 134) == white);

        for (const auto side : {Target::Left, Target::Right}) {
            MNE_VERIFY(prepare(schedule, side));
            const auto target = to_raster(paint());
            MNE_COMPARE(has_ink(target, 0, 200), side == Target::Left);
            MNE_COMPARE(has_ink(target, 200, 400), side == Target::Right);
        }
        // Target side cannot change the measured cursor position.
        for (const auto position : {-1.0, -0.5, 0.0, 0.5, 1.0}) {
            MNE_VERIFY(prepare(schedule, Schedule::Cursor{position, first, Target::Right}));
            const auto image = to_raster(paint());
            MNE_VERIFY(image.pixel(200 + static_cast<int>(144 * position), 120) == white);
            MNE_VERIFY(has_ink(image, 367, 400));
        }
    }

    void interlocks()
    {
        Schedule schedule;
        const auto paint = [&](Schedule::Time now, Source source = Source::Ready) {
            return scan_frame_preview(schedule, now, source, 400, 240);
        };
        const Schedule::Gauge gauge{0.5, first};
        MNE_VERIFY(blank(paint(first)));
        MNE_VERIFY(schedule.armByOperator(first, 20ms, 10ms));
        MNE_VERIFY(blank(paint(first)));
        MNE_VERIFY(schedule.nextRequest());
        for (const auto source : {Source::Stopped, Source::Lost, Source::Invalid, Source::Gap, Source::Stale}) {
            MNE_VERIFY(prepare(schedule, gauge));
            MNE_VERIFY(!blank(paint(first)));
            MNE_VERIFY(blank(paint(first + 1ms, source)));
            MNE_VERIFY(!schedule.nextRequest());
            MNE_VERIFY(blank(paint(first + 2ms)));
            MNE_VERIFY(!schedule.captureResponse(first + 3ms, 1, 180));
        }
        MNE_VERIFY(prepare(schedule, gauge));
        MNE_VERIFY(!blank(paint(first + 10ms)));
        MNE_VERIFY(blank(paint(first + 10ms + 1ns)));
        MNE_VERIFY(!schedule.nextRequest());
        MNE_VERIFY(prepare(schedule, Schedule::Cursor{0.2, first, Target::Left}));
        MNE_VERIFY(blank(paint(first + 11ms)));
        MNE_VERIFY(prepare(schedule, Target::Right));
        MNE_VERIFY(!blank(paint(first + 20ms - 1ns)));
        MNE_VERIFY(blank(paint(first + 20ms)));
        MNE_VERIFY(prepare(schedule, Target::Left));
        MNE_VERIFY(!blank(paint(first + 2ms)));
        MNE_VERIFY(blank(paint(first + 2ms - 1ns)));
        MNE_VERIFY(!schedule.nextRequest());

        MNE_VERIFY(prepare(schedule, gauge));
        static_cast<void>(schedule.stop(first + 1ms));
        MNE_VERIFY(!has_ink(to_raster(paint(first + 2ms)), 0, 400));
        MNE_VERIFY(prepare(schedule, gauge));
        MNE_VERIFY(blank(scan_frame_preview(schedule, first, Source::Ready, 0, 200)));
        MNE_VERIFY(!schedule.nextRequest());
        MNE_VERIFY(schedule.armByOperator(first, 20ms, 10ms));
        const auto missed = schedule.submit(first + 20ms, Source::Ready, {1, 1, Target::Left});
        MNE_COMPARE(missed.status, Schedule::Status::Missed);
        MNE_VERIFY(blank(paint(first + 20ms)));
    }

    void alphaPlayback()
    {
        ScanAlphaReplay replay("sensor", "Oz");
        ScanEvent event;
        event.sequence = 9;
        event.sample = 274;
        event.data = scan_alpha_replay_command().examples.front()["slots"][0]["alpha"].to_object();
        event.data["age_ns"] = 8'000'000;
        const auto paint = [&](auto now) {
            return scan_frame_preview(replay, now, Source::Ready, 400, 240);
        };
        MNE_VERIFY(blank(paint(first)));
        MNE_VERIFY(replay.armByOperator(first, 250ms, 10ms));
        const auto frame = replay.submit(event, first - 5ms, first);
        MNE_VERIFY(frame && frame->frame.status == Schedule::Status::OnTime);
        const auto image = to_raster(paint(first + 2ms));
        MNE_VERIFY(image.pixel(128, 120) == white); // z = -1 maps to one quarter
        MNE_VERIFY(blank(paint(first + 2ms + 1ns)));
        MNE_VERIFY(!replay.submit(event, first + 245ms, first + 250ms));

        event.sequence = 10;
        event.sample = 299;
        event.data["sample"] = event.sample;
        event.data["version"] = 9;
        event.data["age_ns"] = 0;
        MNE_VERIFY(replay.armByOperator(first + 250ms, 250ms, 10ms));
        MNE_VERIFY(replay.submit(event, first + 245ms, first + 250ms));
        MNE_VERIFY(!blank(paint(first + 255ms)));
        MNE_VERIFY(blank(paint(first + 255ms + 1ns))); // host age expires first

        event.sequence = 11;
        event.sample = 324;
        event.data["sample"] = event.sample;
        event.data["version"] = 10;
        MNE_VERIFY(replay.armByOperator(first + 500ms, 250ms, 2s));
        const auto expired = replay.submit(event, first - 500ms, first + 500ms);
        MNE_VERIFY(expired && expired->frame.status == Schedule::Status::Stale);
        MNE_VERIFY(blank(paint(first + 500ms)));
    }

    void p300Selection()
    {
        Schedule schedule;
        const auto paint = [&](Schedule::Time now = first) {
            return scan_frame_preview(schedule, now, Source::Ready, 400, 240);
        };
        const auto tile = [](const RasterImage& image, int symbol) {
            return image.pixel(symbol % 2 == 0 ? 120 : 220, symbol < 2 ? 40 : 140);
        };
        constexpr RGB neutral{66, 83, 105};
        MNE_VERIFY(prepare(schedule, Schedule::P300Flash{}));
        const auto rest = to_raster(paint());
        for (std::uint8_t symbol = 0; symbol < 4; ++symbol) {
            MNE_VERIFY(tile(rest, symbol) == neutral);
            MNE_VERIFY(prepare(schedule, Schedule::P300Flash{symbol}));
            const auto flash = to_raster(paint());
            for (int i = 0; i < 4; ++i) {
                MNE_VERIFY(tile(flash, i) == (i == symbol ? white : neutral));
            }
        }
        MNE_VERIFY(!prepare(schedule, Schedule::P300Flash{4}) && blank(paint()));
        MNE_VERIFY(!prepare(schedule, Schedule::P300Selection{4, first}) && blank(paint()));
        MNE_VERIFY(!prepare(schedule, Schedule::P300Selection{0, first - 11ms}) && blank(paint()));

        const auto command = scan_p300_replay_command();
        const auto report = command.handler(command.examples.front());
        MNE_VERIFY(report);
        auto row = (*report)["decisions"][0].to_object();
        row["target"] = 3; // The label may not choose the feedback tile.
        for (bool adaptive : {true, false}) {
            const auto request = scan_p300_selection(41, row, adaptive, first);
            MNE_COMPARE(request.sample, 1519);
            MNE_VERIFY(schedule.armByOperator(first, 20ms, 10ms));
            const auto frame = schedule.submit(first, Source::Ready, request);
            MNE_COMPARE(frame.event, 41u);
            const auto selection = to_raster(paint());
            for (int i = 0; i < 4; ++i) {
                MNE_VERIFY(tile(selection, i) == (i == 2 ? teal : neutral));
            }
            const auto response = schedule.captureResponse(first + 2ms, 1, 1520);
            MNE_VERIFY(response && response->event == 41 && response->frame_sample == 1519);
            MNE_VERIFY(!schedule.captureResponse(first + 3ms, 1, 1521));
            MNE_VERIFY(!blank(paint(first + 10ms)));
            MNE_VERIFY(blank(paint(first + 10ms + 1ns)) && !schedule.nextRequest());
        }
        const auto submit = [&] {
            return schedule.armByOperator(first, 20ms, 10ms) &&
                schedule.submit(first, Source::Ready, scan_p300_selection(42, row, false, first)).status == Schedule::Status::OnTime;
        };
        row["frozen_symbol"] = 3;
        MNE_VERIFY(!submit() && blank(paint())); // Report disagrees with scores.
        auto flashes = row["flashes"].to_array();
        auto flash = flashes[0].to_object();
        flash["frozen_log_odds"] = flashes[1]["frozen_log_odds"];
        flashes[0] = flash;
        row["flashes"] = flashes;
        row["frozen_symbol"] = nullptr;
        MNE_VERIFY(submit());
        const auto tie = to_raster(paint());
        MNE_VERIFY(tie.pixel(205, 120) == white);
        for (int i = 0; i < 4; ++i) {
            MNE_VERIFY(tile(tie, i) == neutral);
        }
        flash["decision_sample"] = flashes[1]["baseline_begin"];
        flashes[0] = flash;
        row["flashes"] = flashes;
        MNE_VERIFY(!submit() && blank(paint())); // Epochs share one sample.
        flash["decision_sample"] = 1324;
        flash["symbol"] = flashes[1]["symbol"];
        flashes[0] = flash;
        row["flashes"] = flashes;
        MNE_VERIFY(!submit() && blank(paint()));
    }

    void imageryCursor()
    {
        const auto command = scan_imagery_replay_command();
        const auto report = command.handler(command.examples.front());
        MNE_VERIFY(report);
        auto trial = (*report)["decisions"][5].to_object();
        Schedule schedule;
        const auto paint = [&](Schedule::Time now = first) {
            return scan_frame_preview(schedule, now, Source::Ready, 400, 240);
        };
        const auto submit = [&](bool adaptive) {
            return schedule.armByOperator(first, 20ms, 10ms) &&
                schedule.submit(first, Source::Ready, scan_imagery_cursor(52, trial, adaptive, first)).status == Schedule::Status::OnTime;
        };
        // MNE-Python/SciPy reference positions -0.155431 and +0.545133.
        // On this image x=200+144*position. The same target stays at right.
        for (const bool adaptive : {false, true}) {
            MNE_VERIFY(submit(adaptive));
            const auto image = to_raster(paint());
            MNE_VERIFY(image.pixel(adaptive ? 279 : 178, 120) == white);
            MNE_VERIFY(image.pixel(adaptive ? 178 : 279, 120) != white);
            MNE_VERIFY(has_ink(image, 367, 400));
            const auto response = schedule.captureResponse(first + 2ms, 1, 2270);
            MNE_VERIFY(response && response->event == 52 && response->frame_sample == 2269);
            MNE_VERIFY(blank(paint(first + 10ms + 1ns)) && !schedule.nextRequest());
        }
        trial["target"] = "left";
        MNE_VERIFY(submit(true));
        const auto swapped = to_raster(paint());
        MNE_VERIFY(swapped.pixel(279, 120) == white && has_ink(swapped, 0, 33));
        auto scores = trial["adaptive"].to_object();
        scores["cursor"] = -scores["cursor"].to_double();
        trial["adaptive"] = scores;
        MNE_VERIFY(!submit(true) && blank(paint()));
        scores["cursor"] = 0;
        scores["left_distance"] = scores["right_distance"];
        trial["adaptive"] = scores;
        MNE_VERIFY(!submit(true) && blank(paint())); // Tie reported as a win.
        scores["prediction"] = nullptr;
        trial["adaptive"] = scores;
        MNE_VERIFY(submit(true) && to_raster(paint()).pixel(200, 120) == white);
        trial.remove("adaptive");
        MNE_VERIFY(!submit(true) && blank(paint()));
        MNE_VERIFY(submit(false));
        trial["decision_sample"] = trial["window_begin"];
        MNE_VERIFY(!submit(false) && blank(paint()));
    }

    void fixation()
    {
        Schedule schedule;
        auto image = std::make_shared<Image>(Image::transparent(2, 1));
        image->set_pixel(0, 0, {255, 0, 0});
        image->set_pixel(1, 0, {0, 0, 255});
        const std::array<std::shared_ptr<const Image>, 2> images{nullptr, image};
        const auto paint = [&] {
            return scan_frame_preview(schedule, first, Source::Ready, 400, 240, images);
        };
        MNE_VERIFY(prepare(schedule, Schedule::Rsvp{1, false}));
        const auto picture = to_raster(paint());
        // A 2:1 image occupies the central 180 by 90 rectangle without stretching.
        MNE_VERIFY(picture.pixel(120, 76).r == 255);
        MNE_VERIFY(picture.pixel(280, 76).b == 255);
        MNE_VERIFY(picture.pixel(120, 74) == black);
        MNE_VERIFY(picture.pixel(200, 120) == white);
        MNE_VERIFY(prepare(schedule, Schedule::Rsvp{std::nullopt, true}));
        const auto fixation = to_raster(paint());
        MNE_VERIFY(fixation.pixel(120, 76) == black);
        MNE_VERIFY(fixation.pixel(200, 120) == teal);
        for (const auto id : {0U, 2U, std::numeric_limits<unsigned>::max()}) {
            MNE_VERIFY(prepare(schedule, Schedule::Rsvp{id, false}));
            MNE_VERIFY(blank(paint()) && !schedule.nextRequest());
        }
        image->rgba.pop_back();
        MNE_VERIFY(prepare(schedule, Schedule::Rsvp{1, true}));
        MNE_VERIFY(blank(paint()) && !schedule.nextRequest());
    }
};

MNE_TEST_MAIN(TestScanPreview, MNE_TEST(placement), MNE_TEST(interlocks), MNE_TEST(alphaPlayback), MNE_TEST(p300Selection), MNE_TEST(imageryCursor), MNE_TEST(fixation))
