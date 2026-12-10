//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     source_space_setup.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Definition of setup_source_space().
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "source_space_setup.h"
#include "source_space.h"
#include "source_space_hemisphere.h"
#include <mne/base/log.h>
#include <mne/base/string_utils.h>
#include <mne/base/thread_pool.h>
#include <mne/core/constants.h>
#include <mne/fwd/surface/mesh_surface.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/Geometry>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <queue>
#include <tuple>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATIC METHODS
//=============================================================================================================

namespace
{

// Divides every row by its length, as mne.surface._normalize_vectors; rows of length 0 stay
Eigen::VectorXd normalize_rows(Eigen::MatrixX3d& rr)
{
    Eigen::VectorXd sizes(rr.rows());
    for (Eigen::Index i = 0; i < rr.rows(); ++i) {
        const double size = std::sqrt(rr(i, 0) * rr(i, 0) + rr(i, 1) * rr(i, 1) + rr(i, 2) * rr(i, 2));
        sizes[i] = size;
        if (size > 0.0) {
            rr.row(i) /= size;
        }
    }
    return sizes;
}

// A FreeSurfer surface in mm, as read_surface reads it
struct SurfaceMesh
{
    Eigen::MatrixX3d rr;
    Eigen::MatrixX3i tris;
};

Expected<SurfaceMesh> read_mesh(const std::filesystem::path& path)
{
    std::error_code error;
    if (!std::filesystem::exists(path, error)) {
        return fail(ErrorCode::NotFound, "cannot find the surface {}", utf8_from_path(path));
    }
    const std::unique_ptr<SourceSpace> surface = SourceSpace::load_surface_geom(path, {}, false, false);
    if (!surface || surface->np <= 0) {
        return fail(ErrorCode::Format, "cannot read the surface {}", utf8_from_path(path));
    }
    SurfaceMesh mesh;
    mesh.rr = surface->rr.cast<double>() * 1000.0;
    mesh.tris = surface->itris;
    return mesh;
}

// The triangles each vertex belongs to
std::vector<std::vector<int>> vertex_triangles(const Eigen::MatrixX3i& tris, Eigen::Index np)
{
    std::vector<std::vector<int>> result(static_cast<std::size_t>(np));
    for (Eigen::Index t = 0; t < tris.rows(); ++t) {
        for (int corner = 0; corner < 3; ++corner) {
            result[static_cast<std::size_t>(tris(t, corner))].push_back(static_cast<int>(t));
        }
    }
    return result;
}

// The neighbors of a vertex through its triangles, in increasing order (mne.surface._get_surf_neighbors)
std::vector<int> surface_neighbors(const Eigen::MatrixX3i& tris, const std::vector<int>& triangles, int vertex)
{
    std::vector<int> verts;
    for (const int t : triangles) {
        for (int corner = 0; corner < 3; ++corner) {
            if (tris(t, corner) != vertex) {
                verts.push_back(tris(t, corner));
            }
        }
    }
    std::ranges::sort(verts);
    verts.erase(std::unique(verts.begin(), verts.end()), verts.end());
    return verts;
}

// For every row of "to", the nearest row of "from" (exact, the lowest index among equals)
std::vector<int> nearest_rows(const Eigen::MatrixX3d& from, const Eigen::MatrixX3d& to)
{
    std::vector<int> nearest(static_cast<std::size_t>(to.rows()), -1);
    ThreadPool::global().parallel_for(0, static_cast<std::size_t>(to.rows()), [&](std::size_t k) {
        const Eigen::Index row = static_cast<Eigen::Index>(k);
        const double x = to(row, 0);
        const double y = to(row, 1);
        const double z = to(row, 2);
        double best = std::numeric_limits<double>::infinity();
        int bestIndex = -1;
        for (Eigen::Index i = 0; i < from.rows(); ++i) {
            const double dx = from(i, 0) - x;
            const double dy = from(i, 1) - y;
            const double dz = from(i, 2) - z;
            const double d = dx * dx + dy * dy + dz * dz;
            if (d < best) {
                best = d;
                bestIndex = static_cast<int>(i);
            }
        }
        nearest[k] = bestIndex;
    });
    return nearest;
}

bool report(const SetupProgress& progress, double fraction, std::string_view message)
{
    return !progress || progress(fraction, message);
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Expected<SourceSpacing> SourceSpacing::parse(std::string_view text)
{
    SourceSpacing spacing;
    if (text == "all") {
        spacing.kind = Kind::All;
        spacing.grade = 0;
        return spacing;
    }
    if (text.size() < 4 || (text.substr(0, 3) != "ico" && text.substr(0, 3) != "oct")) {
        return fail(ErrorCode::InvalidArgument, "the spacing must be \"ico#\", \"oct#\" or \"all\", not \"{}\"", text);
    }
    spacing.kind = text.substr(0, 3) == "ico" ? Kind::Ico : Kind::Oct;
    const std::string_view digits = text.substr(3);
    const auto [end, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), spacing.grade);
    if (ec != std::errc() || end != digits.data() + digits.size()) {
        return fail(ErrorCode::InvalidArgument, "the subdivision of \"{}\" must be an integer", text);
    }
    const int lowest = spacing.kind == Kind::Ico ? 0 : 1;
    if (spacing.grade < lowest || spacing.grade > 7) {
        return fail(ErrorCode::InvalidArgument, "the subdivision of \"{}\" must be {} to 7", text, lowest);
    }
    return spacing;
}

//=============================================================================================================

std::string SourceSpacing::name() const
{
    switch (kind) {
        case Kind::Ico:
            return std::format("ico{}", grade);
        case Kind::Oct:
            return std::format("oct{}", grade);
        case Kind::All:
            break;
    }
    return "all";
}

//=============================================================================================================

int SourceSpacing::sources_per_hemisphere() const
{
    switch (kind) {
        case Kind::Ico:
            return 10 * (1 << (2 * grade)) + 2;
        case Kind::Oct:
            return (1 << (2 * grade)) + 2;
        case Kind::All:
            break;
    }
    return 0;
}

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

void mne::tessellate_octahedron(int grade, Eigen::MatrixX3d& rr, Eigen::MatrixX3i& tris)
{
    std::vector<Eigen::Vector3d> points = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    // The octahedron with the corners of every triangle reversed, counter-clockwise from outside
    std::vector<std::array<int, 3>> faces = {{2, 4, 0}, {1, 4, 2}, {3, 4, 1}, {0, 4, 3}, {5, 2, 0}, {5, 1, 2}, {5, 3, 1}, {5, 0, 3}};
    const auto midpoint = [&points](int a, int b) {
        Eigen::Vector3d c = points[static_cast<std::size_t>(a)];
        c += points[static_cast<std::size_t>(b)];
        const double size = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
        return Eigen::Vector3d(c / size);
    };
    for (int level = 1; level < grade; ++level) {
        // New points a = (0+2), b = (0+1), c = (1+2) of every triangle, all a first, then all b, then all c
        const int base = static_cast<int>(points.size());
        const int n = static_cast<int>(faces.size());
        std::vector<Eigen::Vector3d> created(static_cast<std::size_t>(3 * n));
        for (int f = 0; f < n; ++f) {
            const auto& face = faces[static_cast<std::size_t>(f)];
            created[static_cast<std::size_t>(f)] = midpoint(face[0], face[2]);
            created[static_cast<std::size_t>(n + f)] = midpoint(face[0], face[1]);
            created[static_cast<std::size_t>(2 * n + f)] = midpoint(face[1], face[2]);
        }
        points.insert(points.end(), created.begin(), created.end());
        std::vector<std::array<int, 3>> next;
        next.reserve(static_cast<std::size_t>(4 * n));
        for (int f = 0; f < n; ++f) {
            const auto& face = faces[static_cast<std::size_t>(f)];
            const int a = base + f;
            const int b = base + n + f;
            const int c = base + 2 * n + f;
            next.push_back({face[0], b, a});
            next.push_back({b, face[1], c});
            next.push_back({a, b, c});
            next.push_back({a, c, face[2]});
        }
        faces = std::move(next);
    }
    // Number the points in their first appearance among the corners, equal points once
    std::map<std::tuple<double, double, double>, int> numbers;
    std::vector<Eigen::Vector3d> unique;
    tris.resize(static_cast<Eigen::Index>(faces.size()), 3);
    for (std::size_t f = 0; f < faces.size(); ++f) {
        for (int corner = 0; corner < 3; ++corner) {
            const Eigen::Vector3d& point = points[static_cast<std::size_t>(faces[f][static_cast<std::size_t>(corner)])];
            const auto key = std::make_tuple(point[0], point[1], point[2]);
            auto [it, inserted] = numbers.try_emplace(key, static_cast<int>(unique.size()));
            if (inserted) {
                unique.push_back(point);
            }
            tris(static_cast<Eigen::Index>(f), corner) = it->second;
        }
    }
    rr.resize(static_cast<Eigen::Index>(unique.size()), 3);
    for (std::size_t i = 0; i < unique.size(); ++i) {
        rr.row(static_cast<Eigen::Index>(i)) = unique[i].transpose();
    }
}

//=============================================================================================================

Eigen::MatrixX3d mne::surface_vertex_normals(const Eigen::MatrixX3d& rr, const Eigen::MatrixX3i& tris)
{
    Eigen::MatrixX3d nn = Eigen::MatrixX3d::Zero(rr.rows(), 3);
    for (Eigen::Index t = 0; t < tris.rows(); ++t) {
        const Eigen::Vector3d r1 = rr.row(tris(t, 0));
        const Eigen::Vector3d r2 = rr.row(tris(t, 1));
        const Eigen::Vector3d r3 = rr.row(tris(t, 2));
        Eigen::Vector3d normal = (r2 - r1).cross(r3 - r1);
        const double size = normal.norm();
        if (size > 0.0) {
            normal /= size;
        }
        for (int corner = 0; corner < 3; ++corner) {
            nn.row(tris(t, corner)) += normal.transpose();
        }
    }
    normalize_rows(nn);
    return nn;
}

//=============================================================================================================

void mne::nearest_sources_on_surface(const Eigen::MatrixX3d& rr, const Eigen::MatrixX3i& tris, const std::vector<int>& sources,
                                     Eigen::VectorXi& nearest, Eigen::VectorXd& dist)
{
    const auto np = static_cast<std::size_t>(rr.rows());
    // The edges of the mesh, each once per direction
    std::vector<std::vector<std::pair<int, double>>> edges(np);
    for (Eigen::Index t = 0; t < tris.rows(); ++t) {
        for (int corner = 0; corner < 3; ++corner) {
            const int from = tris(t, corner);
            const int to = tris(t, (corner + 1) % 3);
            const double length = (rr.row(from) - rr.row(to)).norm();
            edges[static_cast<std::size_t>(from)].emplace_back(to, length);
            edges[static_cast<std::size_t>(to)].emplace_back(from, length);
        }
    }
    for (auto& list : edges) {
        std::ranges::sort(list);
        list.erase(std::unique(list.begin(), list.end(), [](const auto& a, const auto& b) { return a.first == b.first; }), list.end());
    }
    nearest = Eigen::VectorXi::Constant(static_cast<Eigen::Index>(np), -1);
    dist = Eigen::VectorXd::Constant(static_cast<Eigen::Index>(np), std::numeric_limits<double>::infinity());
    using Item = std::pair<double, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<>> queue;
    for (const int source : sources) {
        dist[source] = 0.0;
        nearest[source] = source;
        queue.emplace(0.0, source);
    }
    std::vector<bool> done(np, false);
    while (!queue.empty()) {
        const auto [d, vertex] = queue.top();
        queue.pop();
        if (done[static_cast<std::size_t>(vertex)]) {
            continue;
        }
        done[static_cast<std::size_t>(vertex)] = true;
        for (const auto& [next, length] : edges[static_cast<std::size_t>(vertex)]) {
            const double candidate = d + length;
            if (candidate < dist[next]) {
                dist[next] = candidate;
                nearest[next] = nearest[vertex];
                queue.emplace(candidate, next);
            }
        }
    }
}

//=============================================================================================================

Expected<SourceSpaces> mne::setup_source_space(const std::filesystem::path& subjects_dir, const std::string& subject, const SourceSpaceSetup& setup)
{
    const SourceSpacing& spacing = setup.spacing;
    const std::filesystem::path surfDir = subjects_dir / path_from_utf8(subject) / "surf";

    // The points of the subdivided icosahedron or octahedron on the unit sphere and their triangles
    Eigen::MatrixX3d ico;
    Eigen::MatrixX3i icoTris;
    if (spacing.kind == SourceSpacing::Kind::Ico) {
        const std::filesystem::path icos = resource_path("general/surf2bem/icos.fif");
        const std::unique_ptr<MeshSurface> surface = MeshSurface::read_bem_surface(icos, 9000 + spacing.grade, false);
        if (!surface) {
            return fail(ErrorCode::NotFound, "cannot read the ico-{} surface from {}", spacing.grade, utf8_from_path(icos));
        }
        ico = surface->rr.cast<double>();
        icoTris = surface->itris;
    } else if (spacing.kind == SourceSpacing::Kind::Oct) {
        tessellate_octahedron(spacing.grade, ico, icoTris);
    }
    if (ico.rows() > 0) {
        normalize_rows(ico);
    }

    const std::array<std::string, 2> hemis = {"lh", "rh"};
    const std::array<int, 2> ids = {FIFFV_MNE_SURF_LEFT_HEMI, FIFFV_MNE_SURF_RIGHT_HEMI};
    SourceSpaces spaces;
    for (std::size_t h = 0; h < hemis.size(); ++h) {
        const double base = 0.5 * static_cast<double>(h);
        if (!report(setup.progress, base, std::format("Reading {}.{}", hemis[h], setup.surface))) {
            return fail(ErrorCode::Cancelled, "the source space setup was cancelled");
        }
        auto surface = read_mesh(surfDir / (hemis[h] + "." + setup.surface));
        if (!surface) {
            return std::unexpected(surface.error());
        }
        const Eigen::Index np = surface->rr.rows();
        const std::vector<std::vector<int>> triangles = vertex_triangles(surface->tris, np);

        Eigen::VectorXi inuse = Eigen::VectorXi::Zero(np);
        Eigen::MatrixX3i useTris;
        if (spacing.kind == SourceSpacing::Kind::All) {
            inuse.setOnes();
        } else {
            if (!report(setup.progress, base + 0.05, std::format("Mapping {} onto {}.sphere", spacing.name(), hemis[h]))) {
                return fail(ErrorCode::Cancelled, "the source space setup was cancelled");
            }
            auto sphere = read_mesh(surfDir / (hemis[h] + ".sphere"));
            if (!sphere) {
                return std::unexpected(sphere.error());
            }
            if (sphere->rr.rows() != np) {
                return fail(ErrorCode::Format, "{}.sphere has {} vertices, {}.{} {}: possible parcellation error", hemis[h], sphere->rr.rows(), hemis[h],
                            setup.surface, np);
            }
            normalize_rows(sphere->rr);
            std::vector<int> map = nearest_rows(sphere->rr, ico);
            for (std::size_t k = 0; k < map.size(); ++k) {
                if (inuse[map[k]] != 0) {
                    // A vertex taken twice: the last free neighbor takes this point
                    const std::vector<int> neighbors = surface_neighbors(surface->tris, triangles[static_cast<std::size_t>(map[k])], map[k]);
                    const auto free = std::find_if(neighbors.rbegin(), neighbors.rend(), [&inuse](int v) { return inuse[v] == 0; });
                    if (free == neighbors.rend()) {
                        return fail(ErrorCode::Format, "cannot find a free neighbor for the point {} of {} on {}", k, spacing.name(), hemis[h]);
                    }
                    Log::info("    Source space vertex moved from {} to {} because of double occupation", map[k], *free);
                    map[k] = *free;
                }
                inuse[map[k]] = 1;
            }
            useTris.resize(icoTris.rows(), 3);
            for (Eigen::Index t = 0; t < icoTris.rows(); ++t) {
                for (int corner = 0; corner < 3; ++corner) {
                    useTris(t, corner) = map[static_cast<std::size_t>(icoTris(t, corner))];
                }
            }
        }

        const Eigen::MatrixX3d nn = surface_vertex_normals(surface->rr, surface->tris);
        for (Eigen::Index i = 0; i < np; ++i) {
            if (nn.row(i).squaredNorm() <= 0.0) {
                inuse[i] = 0;
            }
        }

        SourceSpaceHemisphere hemi;
        hemi.type = FIFFV_MNE_SPACE_SURFACE;
        hemi.id = ids[h];
        hemi.subject = subject;
        hemi.coord_frame = FIFFV_COORD_MRI;
        hemi.np = static_cast<int>(np);
        hemi.rr = (surface->rr / 1000.0).cast<float>();
        hemi.nn = nn.cast<float>();
        hemi.ntri = static_cast<int>(surface->tris.rows());
        hemi.itris = surface->tris;
        hemi.inuse = inuse;
        hemi.nuse = inuse.sum();
        hemi.vertno.clear();
        hemi.vertno.reserve(static_cast<std::size_t>(hemi.nuse));
        std::vector<int> sources;
        sources.reserve(static_cast<std::size_t>(hemi.nuse));
        for (Eigen::Index i = 0; i < np; ++i) {
            if (inuse[i] != 0) {
                hemi.vertno.emplace_back(static_cast<int>(i));
                sources.push_back(static_cast<int>(i));
            }
        }
        hemi.nuse_tri = static_cast<int>(useTris.rows());
        hemi.use_itris = useTris;

        if (setup.patch_info) {
            if (!report(setup.progress, base + 0.25, std::format("Computing the patches of {}", hemis[h]))) {
                return fail(ErrorCode::Cancelled, "the source space setup was cancelled");
            }
            Eigen::VectorXi nearest;
            Eigen::VectorXd dist;
            nearest_sources_on_surface(surface->rr / 1000.0, surface->tris, sources, nearest, dist);
            if ((nearest.array() < 0).any()) {
                Log::info("    Not adding patch information to {}: some vertices are not connected to a source", hemis[h]);
            } else {
                // The distances are kept in single precision, as MNE-Python does
                hemi.setNearestData(nearest, dist.cast<float>().cast<double>());
                hemi.compute_patch_info();
            }
        }
        hemi.complete_source_space_info();
        spaces.append(hemi);
    }
    report(setup.progress, 1.0, "Done");
    return spaces;
}
