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
 * @brief    Add patch information to a source space using Dijkstra geodesic distances.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/fwd/fwd.h>
#include <mne/io/io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <map>
#include <queue>
#include <vector>
#include <filesystem>
#include <cmath>
#include <limits>
#include <format>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================
/**
 * Build adjacency list from surface triangulation.
 * Returns a vector of vectors of (neighbor_index, edge_length) pairs.
 */
static std::vector<std::vector<std::pair<int, double>>> buildAdjacency(
    const MatrixX3f& rr, const MatrixX3i& tris)
{
    int nVert = rr.rows();
    std::vector<std::vector<std::pair<int, double>>> adj(nVert);

    for (int t = 0; t < tris.rows(); ++t) {
        int v[3] = {tris(t, 0), tris(t, 1), tris(t, 2)};
        for (int e = 0; e < 3; ++e) {
            int a = v[e], b = v[(e + 1) % 3];
            const double d = (rr.row(a).cast<double>() - rr.row(b).cast<double>()).norm();
            adj[a].push_back(std::make_pair(b, d));
            adj[b].push_back(std::make_pair(a, d));
        }
    }

    // Remove duplicate edges
    for (int i = 0; i < nVert; ++i) {
        std::sort(adj[i].begin(), adj[i].end());
        adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
    }

    return adj;
}

//=============================================================================================================
/**
 * Run Dijkstra from a single source vertex, returning the nearest source vertex
 * (from sourceVerts) for each vertex on the surface.
 * This is a multi-source Dijkstra: all source vertices start with distance 0.
 */
static void multiSourceDijkstra(
    const std::vector<std::vector<std::pair<int, double>>>& adj,
    const VectorXi& sourceVerts,
    int nVert,
    VectorXi& nearest,
    VectorXd& dist)
{
    nearest = VectorXi::Constant(nVert, -1);
    dist = VectorXd::Constant(nVert, std::numeric_limits<double>::infinity());

    // Priority queue: (distance, vertex)
    using PQEntry = std::pair<double, int>;
    std::priority_queue<PQEntry, std::vector<PQEntry>, std::greater<PQEntry>> pq;

    for (int i = 0; i < sourceVerts.size(); ++i) {
        int v = sourceVerts(i);
        if (v >= 0 && v < nVert) {
            dist(v) = 0.0f;
            nearest(v) = v;
            pq.push(std::make_pair(0.0f, v));
        }
    }

    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();

        if (d > dist(u))
            continue;

        for (const auto& [v, w] : adj[u]) {
            const double newDist = d + w;
            if (newDist < dist(v)) {
                dist(v) = newDist;
                nearest(v) = nearest(u);
                pq.push(std::make_pair(newDist, v));
            }
        }
    }
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Add patch information to a source space.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"src"}, "Input source space FIFF file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"out"}, "Output source space FIFF file with patch info.", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"surfaces", JSONObject{{"type", "integer"}}},
                                                  {"vertices", JSONObject{{"type", "integer"}}},
                                                  {"patches", JSONObject{{"type", "integer"}}},
                                                  {"min_vertices_per_patch", JSONObject{{"type", "integer"}}},
                                                  {"max_vertices_per_patch", JSONObject{{"type", "integer"}}},
                                                  {"max_distance_m", JSONObject{{"type", "number"}, {"x-unit", "m"}}}}},
                                      {"required", JSONArray{"file", "surfaces", "vertices", "patches", "min_vertices_per_patch", "max_vertices_per_patch", "max_distance_m"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_add_patch_info", PROGRAM_VERSION);

    const std::string srcFile = parser.value("src");
    const std::string outFile = parser.value("out");

    if (srcFile.empty()) {
        return parser.fail("usage", "--src is required.");
    }
    if (outFile.empty()) {
        return parser.fail("usage", "--out is required.");
    }

    std::error_code fileError;
    if (std::filesystem::equivalent(path_from_utf8(srcFile), path_from_utf8(outFile), fileError))
        return parser.fail("usage", "Choose a separate output file to preserve the original source space.");

    // Read source space
    auto read = SourceSpaces::read(path_from_utf8(srcFile));
    if (!read) {
        return parser.fail(read.error());
    }
    SourceSpaces& src = *read;

    Log::info("Read source space: {} hemispheres", static_cast<int>(src.size()));

    if (src.size() == 0)
        return parser.fail("format", "The source space contains no surfaces.");
    int vertices = 0, patches = 0, minimum = std::numeric_limits<int>::max(), maximum = 0;
    double maxDistance = 0;

    // Process each hemisphere
    for (int h = 0; h < src.size(); ++h) {
        SourceSpace& sp = src[h];
        Log::info("\nHemisphere {}: {} vertices, {} active, {} triangles", h + 1, sp.np, sp.nuse, sp.ntri);

        if (sp.ntri <= 0 || sp.np <= 0 || sp.nuse <= 0 || sp.inuse.size() != sp.np || sp.rr.rows() != sp.np || !sp.rr.allFinite() || sp.itris.rows() != sp.ntri || sp.itris.minCoeff() < 0 || sp.itris.maxCoeff() >= sp.np)
            return parser.fail("format", std::format("Source space {} requires a valid triangulated surface and active vertices.", h + 1));

        // Build adjacency
        auto adj = buildAdjacency(sp.rr, sp.itris);

        // Collect active (in-use) vertices
        std::vector<int> activeList;
        for (int i = 0; i < sp.np; ++i) {
            if (sp.inuse[i])
                activeList.push_back(i);
        }

        if (std::ssize(activeList) != sp.nuse || sp.inuse.minCoeff() < 0 || sp.inuse.maxCoeff() > 1)
            return parser.fail("format", std::format("Source selection disagrees with active vertex count in surface {}.", h + 1));
        VectorXi sourceVerts(std::ssize(activeList));
        for (int i = 0; i < std::ssize(activeList); ++i)
            sourceVerts(i) = activeList[static_cast<std::size_t>(i)];

        Log::info("  Running multi-source Dijkstra with {} source vertices...", static_cast<int>(sourceVerts.size()));

        VectorXi nearest;
        VectorXd dist;
        multiSourceDijkstra(adj, sourceVerts, sp.np, nearest, dist);

        if (nearest.minCoeff() < 0 || !dist.allFinite() || dist.maxCoeff() > std::numeric_limits<float>::max())
            return parser.fail("computation", std::format("Surface {} has vertices unreachable from active sources. Check disconnected components.", h + 1));

        // Count patch sizes
        std::map<int, int> patchSizes;
        for (int i = 0; i < sp.np; ++i) {
            if (nearest(i) >= 0)
                patchSizes[nearest(i)]++;
        }

        // Store patch info via setNearestData
        sp.setNearestData(nearest, dist);
        maxDistance = std::max(maxDistance, dist.maxCoeff());
        vertices += sp.np;
        patches += sp.nuse;

        int minPatch = sp.np, maxPatch = 0;
        double avgPatch = 0;
        for (const auto& [vertex, size] : patchSizes) {
            if (size < minPatch)
                minPatch = size;
            if (size > maxPatch)
                maxPatch = size;
            avgPatch += size;
        }
        if (std::ssize(patchSizes) != sp.nuse)
            return parser.fail("computation", "Empty cortical patch after nearest-source mapping.");
        avgPatch /= static_cast<double>(patchSizes.size());
        minimum = std::min(minimum, minPatch);
        maximum = std::max(maximum, maxPatch);

        Log::info("  Patch info: {} patches, size range {}..{} (avg {:.1f})", static_cast<int>(patchSizes.size()), minPatch, maxPatch, avgPatch);
    }

    // Write output
    Log::info("\nWriting source space with patch info to: {}", outFile);

    if (auto written = src.write(path_from_utf8(outFile)); !written)
        return parser.fail(written.error());

    Log::info("Done.");
    parser.print_result(JSONObject{{"file", outFile},
                                   {"surfaces", static_cast<int>(src.size())},
                                   {"vertices", vertices},
                                   {"patches", patches},
                                   {"min_vertices_per_patch", minimum},
                                   {"max_vertices_per_patch", maximum},
                                   {"max_distance_m", maxDistance}});
    return 0;
}
