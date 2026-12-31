//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     February 2009
 * @brief    Convert Polhemus digitization data between FIFF, hpts, and elp formats.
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

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <limits>
#include <fstream>
#include <optional>
#include <ostream>
#include <print>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================

static DigPointSet readHpts(const std::string& filename)
{
    DigPointSet points;
    std::ifstream in(mne::path_from_utf8(filename));
    if (!in) {
        Log::critical("Cannot open hpts file: {}", filename);
        return {};
    }

    std::string rawLine;
    while (std::getline(in, rawLine)) {
        const std::string_view line = mne::trimmed(rawLine);
        if (line.empty() || line.starts_with('#'))
            continue;

        const std::vector<std::string_view> parts = mne::split_whitespace(line);
        if (parts.size() < 5)
            return {};

        DigPoint p;
        const std::string cat = mne::to_lower(parts[0]);
        if (cat == "cardinal" || cat == "fiducial")
            p.kind = FIFFV_POINT_CARDINAL;
        else if (cat == "hpi")
            p.kind = FIFFV_POINT_HPI;
        else if (cat == "eeg")
            p.kind = FIFFV_POINT_EEG;
        else
            p.kind = FIFFV_POINT_EXTRA;

        const auto id = mne::to_int(parts[1]);
        if (!id)
            return {};
        p.ident = *id;
        p.coord_frame = FIFFV_COORD_HEAD;
        for (int i = 0; i < 3; ++i) {
            const auto mm = mne::to_double(parts[2 + i]);
            if (!mm || !std::isfinite(*mm) || std::abs(*mm * 1e-3) > std::numeric_limits<float>::max())
                return {};
            p.r[i] = static_cast<float>(*mm * 1e-3);
        }
        points.push_back(p);
    }
    if (in.bad())
        return {};
    return points;
}

//=============================================================================================================

static bool writeHpts(const std::string& filename, const DigPointSet& points)
{
    std::ofstream out(mne::path_from_utf8(filename));
    if (!out) {
        Log::critical("Cannot open hpts output file: {}", filename);
        return false;
    }

    for (const DigPoint& p : points) {
        std::string cat;
        if (p.kind == FIFFV_POINT_CARDINAL)
            cat = "cardinal";
        else if (p.kind == FIFFV_POINT_HPI)
            cat = "hpi";
        else if (p.kind == FIFFV_POINT_EEG)
            cat = "eeg";
        else
            cat = "extra";

        std::print(out, "{} {} {} {} {}\n", cat, p.ident,
                   mne::format_number(static_cast<double>(1000.0f * p.r[0]), 'f', 1),
                   mne::format_number(static_cast<double>(1000.0f * p.r[1]), 'f', 1),
                   mne::format_number(static_cast<double>(1000.0f * p.r[2]), 'f', 1));
    }

    out.close();
    return static_cast<bool>(out);
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Convert Polhemus digitization data between FIFF and hpts formats.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"fif"}, "Input FIFF file with digitization data.", "name", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"hpts"}, "Input hpts text file.", "name", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"fifout"}, "Output FIFF file.", "name", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"hptsout"}, "Output hpts file.", "name", {}, CommandLineValueInfo::output_file()});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"files", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}, {"minItems", 1}}},
                                                  {"points", JSONObject{{"type", "integer"}}},
                                                  {"fiff_coord_frame", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"files", "points", "fiff_coord_frame"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_convert_dig_data", PROGRAM_VERSION);

    const std::string fifIn = parser.value("fif");
    const std::string hptsIn = parser.value("hpts");
    const std::string fifOut = parser.value("fifout");
    const std::string hptsOut = parser.value("hptsout");

    if (fifIn.empty() == hptsIn.empty()) {
        return parser.fail("usage", "Specify exactly one input with --fif or --hpts.");
    }
    if (fifOut.empty() && hptsOut.empty()) {
        return parser.fail("usage", "Specify output with --fifout or --hptsout.");
    }

    // Read input
    DigPointSet points;
    if (!fifIn.empty()) {
        auto input = read_dig_fif(path_from_utf8(fifIn));
        if (!input)
            return parser.fail(input.error());
        points = std::move(*input);
        for (const DigPoint& p : points) {
            if (p.coord_frame != FIFFV_COORD_HEAD)
                return parser.fail("format", "Transform digitization points to the head frame before conversion.");
            if (!std::isfinite(p.r[0]) || !std::isfinite(p.r[1]) || !std::isfinite(p.r[2]))
                return parser.fail("format", "Digitization points must have finite coordinates.");
        }
        Log::info("Read {} points from {}", static_cast<long long>(points.size()), fifIn);
    } else {
        points = readHpts(hptsIn);
        Log::info("Read {} points from {}", static_cast<long long>(points.size()), hptsIn);
    }

    if (points.empty()) {
        return parser.fail("format", "No valid digitization points. Check the point types, integer IDs and coordinates in mm.");
    }
    const auto pointCount = static_cast<long long>(points.size());

    const auto& inputFile = fifIn.empty() ? hptsIn : fifIn;
    const auto aliases = [](const std::string& left, const std::string& right) {
        std::error_code error;
        return !left.empty() && !right.empty() && (path_from_utf8(left).lexically_normal() == path_from_utf8(right).lexically_normal() || std::filesystem::equivalent(path_from_utf8(left), path_from_utf8(right), error));
    };
    if (aliases(fifOut, hptsOut) || aliases(fifOut, inputFile) || aliases(hptsOut, inputFile))
        return parser.fail("usage", "Choose distinct input, FIFF output and hpts output paths.");
    JSONArray paths;
    if (!fifOut.empty())
        paths.append(fifOut);
    if (!hptsOut.empty())
        paths.append(hptsOut);

    // Write output(s)
    if (!fifOut.empty()) {
        if (auto written = write_dig(path_from_utf8(fifOut), points); !written)
            return parser.fail("io", std::format("Cannot write digitizer points to {}: {}", fifOut, written.error().what()));
        Log::info("Wrote {} points to {}", pointCount, fifOut);
    }
    if (!hptsOut.empty()) {
        if (!writeHpts(hptsOut, points))
            return parser.fail("io", std::format("Cannot write digitizer points to {}", hptsOut));
        Log::info("Wrote {} points to {}", pointCount, hptsOut);
    }

    Log::info("done.");
    parser.print_result(JSONObject{{"files", paths},
                                   {"points", static_cast<int>(points.size())},
                                   {"fiff_coord_frame", FIFFV_COORD_HEAD}});
    return 0;
}
