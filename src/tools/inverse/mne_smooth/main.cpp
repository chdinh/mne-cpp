//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2002
 * @brief    Smooth source estimates on a cortical surface using iterative Laplacian averaging.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/fs/fs.h>
#include <mne/fwd/fwd.h>
#include <mne/io/io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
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
/**
 * Unique undirected edges of the triangulation. An isolated vertex retains its own value.
 */
static bool build_neighbours(const auto& tris, std::vector<std::vector<int>>& neighbours)
{
    if (tris.rows() == 0 || tris.cols() != 3)
        return false;
    for (int t = 0; t < tris.rows(); ++t) {
        for (int k = 0; k < 3; ++k) {
            const int a = tris(t, k), b = tris(t, (k + 1) % 3);
            if (a < 0 || b < 0 || a >= std::ssize(neighbours) || b >= std::ssize(neighbours) || a == b)
                return false;
            neighbours[a].push_back(b);
            neighbours[b].push_back(a);
        }
    }
    for (int i = 0; i < std::ssize(neighbours); ++i) {
        auto& row = neighbours[i];
        if (row.empty())
            row.push_back(i);
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }
    return true;
}

//=============================================================================================================

/** Update all sample columns synchronously, with one weight per distinct adjacent vertex. */
static void smooth_rows(const std::vector<std::vector<int>>& neighbours, std::vector<std::vector<double>>& rows, int nSmooth)
{
    std::vector<std::vector<double>> next(neighbours.size());
    for (int step = 0; step < nSmooth; ++step) {
        for (int vertex = 0; vertex < std::ssize(neighbours); ++vertex) {
            auto& target = next[vertex];
            target.clear();
            const auto& adjacent = neighbours[vertex];
            const double weight = 1.0 / static_cast<double>(adjacent.size());
            for (const int other : adjacent) {
                const auto& source = rows[other];
                if (source.empty())
                    continue;
                if (target.empty())
                    target.resize(source.size(), 0.0);
                for (std::size_t i = 0; i < source.size(); ++i)
                    target[i] += source[i] * weight;
            }
        }
        rows.swap(next);
    }
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Smooth source estimate data on a cortical surface.");
    parser.add_help_option();
    parser.add_version_option();

    parser.add_option({{"src"}, "Source space FIFF file (for surface connectivity).", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"surf"}, "FreeSurfer surface file (alternative to --src).", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"stc"}, "Text rows: vertex value [value ...], or one value per consecutive vertex.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"out"}, "Text output: vertex and smoothed values for each nonzero row.", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_option({{"smooth"}, "Number of smoothing iterations.", "n", "5", CommandLineValueInfo::integer(0)});

    parser.add_option({{"hemi"}, "Surface hemisphere (default: surface file name, or lh for source spaces).", "hemi", {}, CommandLineValueInfo::one_of({"lh", "rh"})});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"hemisphere", JSONObject{{"type", "string"}}},
                                                  {"vertices", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"iterations", JSONObject{{"type", "integer"}}},
                                                  {"input_vertices", JSONObject{{"type", "integer"}}},
                                                  {"output_vertices", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"file", "hemisphere", "vertices", "samples", "iterations", "input_vertices", "output_vertices"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_smooth", PROGRAM_VERSION);

    const std::string srcFile = parser.value("src");
    const std::string surfFile = parser.value("surf");
    const std::string stcFile = parser.value("stc");
    const std::string outFile = parser.value("out");
    const int nSmooth = to_int(parser.value("smooth")).value_or(-1);

    if (srcFile.empty() == surfFile.empty()) {
        return parser.fail("usage", "Either --src or --surf is required.");
    }
    if (stcFile.empty()) {
        return parser.fail("usage", "--stc is required.");
    }
    if (outFile.empty()) {
        return parser.fail("usage", "--out is required.");
    }

    if (nSmooth < 0)
        return parser.fail("usage", "Use a nonnegative integer for --smooth.");
    std::error_code ec;
    for (const auto& path : {srcFile, surfFile, stcFile})
        if (!path.empty() && std::filesystem::equivalent(path_from_utf8(outFile), path_from_utf8(path), ec))
            return parser.fail("usage", "Choose a separate output path to preserve the inputs.");

    std::string hemi = parser.value("hemi");
    if (parser.is_set("hemi") && hemi != "lh" && hemi != "rh")
        return parser.fail("usage", "Choose --hemi lh or --hemi rh.");
    std::vector<std::vector<int>> neighbours;
    if (!surfFile.empty()) {
        FreeSurferSurface surface;
        if (!FreeSurferSurface::read(path_from_utf8(surfFile), surface))
            return parser.fail("format", std::format("Cannot read surface: {}", surfFile));
        const std::string side = surface.hemi() == 0 ? "lh" : "rh";
        if (!hemi.empty() && hemi != side)
            return parser.fail("usage", "The surface and --hemi refer to different hemispheres.");
        hemi = side;
        neighbours.resize(static_cast<std::size_t>(surface.rr().rows()));
        if (!build_neighbours(surface.tris(), neighbours))
            return parser.fail("format", std::format("Invalid mesh connectivity in {}.", surfFile));
    } else {
        const auto spaces = SourceSpaces::read(path_from_utf8(srcFile));
        if (!spaces)
            return parser.fail(spaces.error());
        if (hemi.empty())
            hemi = "lh";
        for (int i = 0; i < spaces->size(); ++i) {
            const auto& space = (*spaces)[i];
            if (space.type != FIFFV_MNE_SPACE_SURFACE || space.id != (hemi == "lh" ? FIFFV_MNE_SURF_LEFT_HEMI : FIFFV_MNE_SURF_RIGHT_HEMI))
                continue;
            if (space.np <= 0 || !neighbours.empty())
                return parser.fail("format", "Expected one nonempty surface for the selected hemisphere.");
            neighbours.resize(static_cast<std::size_t>(space.np));
            if (!build_neighbours(space.itris, neighbours))
                return parser.fail("format", std::format("Invalid mesh connectivity in {}.", srcFile));
        }
    }
    if (neighbours.empty())
        return parser.fail("format", std::format("No {} mesh found. Check --hemi and the source space.", hemi));
    const auto nVert = static_cast<int>(neighbours.size());
    Log::info("Read {} surface: {} vertices", hemi, nVert);

    std::ifstream stcIn(path_from_utf8(stcFile));
    if (!stcIn)
        return parser.fail("io", std::format("Cannot open STC file: {}", stcFile));
    // Keep silent rows empty, so a sparse multi-sample estimate does not need a dense mesh-sized matrix.
    std::vector<std::vector<double>> rows(neighbours.size());
    int inputCount = 0;
    int samples = 0;
    std::string rawLine;
    int lineNumber = 0;
    while (std::getline(stcIn, rawLine)) {
        ++lineNumber;
        const std::string_view line = trimmed(rawLine);
        if (line.empty() || line.starts_with('#'))
            continue;
        const auto parts = split_whitespace(line);
        const int offset = parts.size() == 1 ? 0 : 1;
        const int vertex = offset == 0 ? inputCount : to_int(parts[0]).value_or(-1);
        if (vertex < 0 || vertex >= nVert || !rows[vertex].empty())
            return parser.fail("format", std::format("{}:{}: expected a unique vertex in 0..{}.", stcFile, lineNumber, nVert - 1));
        const int columns = static_cast<int>(parts.size()) - offset;
        if (samples != 0 && columns != samples)
            return parser.fail("format", std::format("{}:{}: expected {} values per vertex.", stcFile, lineNumber, samples));
        samples = columns;
        auto& row = rows[vertex];
        row.reserve(static_cast<std::size_t>(samples));
        for (int i = 0; i < samples; ++i) {
            const auto value = to_double(parts[i + offset]);
            if (!value || !std::isfinite(*value))
                return parser.fail("format", std::format("{}:{}: expected a finite number at sample {}.", stcFile, lineNumber, i));
            row.push_back(*value);
        }
        ++inputCount;
    }
    if (!stcIn.eof() || !inputCount)
        return parser.fail("format", std::format("No readable vertex values in {}.", stcFile));

    smooth_rows(neighbours, rows, nSmooth);
    for (const auto& row : rows)
        for (double value : row)
            if (!std::isfinite(value))
                return parser.fail("computation", "Smoothing produced non-finite values. Check the input amplitudes.");

    std::ofstream out(path_from_utf8(outFile));
    if (!out)
        return parser.fail("io", std::format("Cannot write output file: {}", outFile));
    out << "# Smoothed source estimate (" << nSmooth << " iterations)\n";
    int written = 0;
    for (int i = 0; i < nVert; ++i) {
        const auto& row = rows[i];
        if (std::ranges::all_of(row, [](double x) { return x == 0.0; }))
            continue;
        out << i;
        for (double x : row)
            out << std::format(" {}", x);
        out << '\n';
        ++written;
    }
    out.close();
    if (!out)
        return parser.fail("io", std::format("Could not finish writing {}.", outFile));
    Log::info("Wrote {} vertices with {} samples after {} iterations to {}", written, samples, nSmooth, outFile);
    parser.print_result(JSONObject{{"file", outFile},
                                   {"hemisphere", hemi},
                                   {"vertices", nVert},
                                   {"samples", samples},
                                   {"iterations", nSmooth},
                                   {"input_vertices", inputCount},
                                   {"output_vertices", written}});
    return 0;
}
