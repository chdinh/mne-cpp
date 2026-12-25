//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_browse_ubm_search.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Browse registry search against closed-form cosines on a synthetic FIFF clock.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <browse_commands.h>
#include <browse_session.h>
#include <mne/base/json.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/core/info.h>
#include <mne/engine/command_registry.h>
#include <mne/engine/command_schema.h>
#include <mne/io/channel_kinds_p.h>
#include <mne/io/fiff/fiff_raw_writer.h>
#include <mne/io/raw_writer.h>
#include <mne/viz/app/application.h>
#include <mne/viz/app/command_history.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cmath>
#include <limits>

using namespace mne;

namespace
{
constexpr auto command = "browse.ubm.search";

JSONObject window(int begin, int sample, int end, double x, double y)
{
    return JSONObject{{"begin", begin}, {"sample", sample}, {"end", end}, {"embedding", JSONArray{x, y}}};
}
} // namespace

class TestBrowseUBMSearch
{
public:
    void initTestCase()
    {
        MNE_VERIFY(m_dir.is_valid());
        const auto entry = m_app.registry().find(command);
        MNE_VERIFY(entry && entry->effects == EffectObserve && !entry->examples.empty());
        m_params = JSONObject{{"file", "example_raw.fif"}, {"first_sample", 500}, {"last_sample", 1499}, {"sfreq", 250}, {"query_sample", 500}, {"windows", JSONArray{window(500, 500, 750, 1, 0), window(750, 750, 1000, 3, 4)}}};
        const auto closed = m_app.run(command, m_params);
        MNE_VERIFY(!closed && closed.error().code == "disabled");

        const auto path = m_dir.file_path("example_raw.fif");
        Info info;
        info.nchan = 1;
        info.sfreq = 250.0f;
        info.lowpass = 125.0f;
        info.ch_names.push_back("Cz");
        info.chs.push_back(mne::detail::make_channel("Cz", "eeg", 0));
        FIFFRawWriter writer;
        RawWriterOptions options;
        options.firstSample = 500;
        const std::array<float, 1000> data{};
        MNE_VERIFY(writer.begin(path, info, options));
        MNE_VERIFY(writer.append(0, RawBlockView(data.data(), 1, 1000, 1, 1)));
        MNE_VERIFY(writer.finish());
        const auto opened = m_app.run("browse.open", JSONObject{{"file", utf8_from_path(path)}});
        MNE_VERIFY2(opened, opened.error().message);
        m_params["file"] = (*opened)["file"];
    }

    void rankAndLocate()
    {
        const auto example = m_app.run(command, m_params);
        MNE_VERIFY2(example, example.error().message);
        MNE_COMPARE((*example)["matches"][0]["similarity"].to_double(), 0.6);
        MNE_COMPARE((*example)["matches"][0]["time"].to_double(), 1.0);

        // Against (3,4) of length 5: parallel, two positive x axes, perpendicular and antiparallel.
        auto params = m_params;
        params["query_sample"] = 750;
        params["windows"] = JSONArray{window(1400, 1499, 1500, 1e300, 0), window(1200, 1250, 1300, -3, -4),
                                      window(950, 1000, 1050, 4, -3), window(700, 750, 800, 3, 4),
                                      window(500, 500, 750, 1, 0), window(600, 625, 700, 6e-300, 8e-300)};
        const auto result = m_app.run(command, JSONDocument::from_json(JSONDocument(params).to_json()).object());
        MNE_VERIFY2(result, result.error().message);
        MNE_VERIFY(check_json_schema(*result, m_app.registry().find(command)->result).empty());
        MNE_COMPARE((*result)["query"]["sample"].to_int(), 750);
        MNE_COMPARE((*result)["query"]["time"].to_double(), 1.0);
        const auto& matches = (*result)["matches"].to_array();
        const std::array anchors{625, 500, 1499, 1000, 1250};
        const std::array times{0.5, 0.0, 3.996, 2.0, 3.0};
        const std::array scores{1.0, 0.6, 0.6, 0.0, -1.0};
        MNE_COMPARE(matches.size(), anchors.size());
        for (std::size_t i = 0; i < anchors.size(); ++i) {
            MNE_COMPARE(matches[i]["sample"].to_int(), anchors[i]);
            MNE_COMPARE(matches[i]["time"].to_double(), times[i]);
            MNE_VERIFY(std::abs(matches[i]["similarity"].to_double() - scores[i]) < 1e-14);
        }
        MNE_COMPARE(matches[2]["begin"].to_int(), 1400);
        MNE_COMPARE(matches[2]["end"].to_int(), 1500);
        params["limit"] = 2;
        const auto top = m_app.run(command, params);
        MNE_VERIFY(top);
        MNE_COMPARE((*top)["matches"].to_array().size(), 2U);
        MNE_VERIFY((*top)["matches"][1] == matches[1]);
        MNE_VERIFY(!m_app.history().can_undo() && m_session.unsaved().empty());
    }

    void refuseInvalidInput()
    {
        const auto rejected = [this](const JSONObject& params) {
            const auto result = m_app.run(command, params);
            return !result && result.error().code == "invalid_params" && !result.error().hint.empty();
        };
        for (const auto& [key, value] : JSONObject{{"file", "other_raw.fif"}, {"first_sample", 0}, {"last_sample", 1500}, {"sfreq", 200}, {"query_sample", 501}, {"limit", 0}, {"windows", JSONArray{window(500, 500, 750, 1, 0)}}}) {
            auto params = m_params;
            params[key] = value;
            MNE_VERIFY2(rejected(params), key);
        }
        for (const auto& [key, value] : JSONObject{{"begin", 499}, {"end", 1501}, {"sample", 750.0}, {"valid", false}, {"unknown", true}}) {
            auto bad = window(750, 750, 1000, 3, 4);
            bad[key] = value;
            auto params = m_params;
            params["windows"] = JSONArray{window(500, 500, 750, 1, 0), bad};
            MNE_VERIFY2(rejected(params), key);
        }
        for (const auto& invalid : {window(500, 500, 600, 1, 0), window(600, 700, 700, 1, 0), window(700, 699, 800, 1, 0),
                                    window(700, 750, 800, 0, 0), window(700, 750, 800, 1, std::numeric_limits<double>::infinity()),
                                    JSONObject{{"begin", 700}, {"sample", 750}, {"end", 800}, {"embedding", JSONArray{1}}}}) {
            auto params = m_params;
            params["limit"] = 1;
            params["windows"] = JSONArray{window(500, 500, 750, 1, 0), window(600, 625, 700, 1, 0), invalid};
            MNE_VERIFY(rejected(params));
        }
        MNE_VERIFY(m_session.is_open() && !m_app.history().can_undo() && m_session.unsaved().empty());
    }

private:
    TemporaryDirectory m_dir{"test_browse_ubm_search"};
    BrowseSession m_session;
    viz::Application m_app{browse_application_description(), m_dir.file_path("settings")};
    BrowseCommands m_commands{m_app, m_session};
    JSONObject m_params;
};

MNE_TEST_MAIN(TestBrowseUBMSearch, MNE_TEST(rankAndLocate), MNE_TEST(refuseInvalidInput))
