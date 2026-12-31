//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     January 2002
 * @brief    Export source estimate frames as image sequences from STC data on cortical surfaces.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/fs/fs.h>
#include <mne/fwd/fwd.h>
#include <mne/inv/inv.h>
#include <mne/io/io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <set>
#include <limits>
#include <cstdint>
#include <utility>
#include <string>
#include <vector>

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

/** MNE-Python clim="auto" percentiles with NumPy's linear interpolation, shared by every frame. */
static std::array<double, 3> automatic_scale(const SourceEstimate* left, const SourceEstimate* right)
{
    std::vector<double> amplitudes;
    amplitudes.reserve((left ? left->data.size() : 0) + (right ? right->data.size() : 0));
    for (const auto* stc : {left, right})
        if (stc)
            for (Index i = 0; i < stc->data.size(); ++i)
                amplitudes.push_back(std::abs(stc->data(i)));
    const auto percentile = [&](double fraction) {
        const double index = fraction * static_cast<double>(amplitudes.size() - 1);
        const auto rank = static_cast<std::ptrdiff_t>(index);
        const auto at = amplitudes.begin() + rank;
        std::nth_element(amplitudes.begin(), at, amplitudes.end());
        if (at + 1 == amplitudes.end())
            return *at;
        return std::lerp(*at, *std::min_element(at + 1, amplitudes.end()), index - static_cast<double>(rank));
    };
    const double low = percentile(0.96);
    double middle = percentile(0.975);
    const double high = percentile(0.9995);
    // Flat or extremely sparse estimates can put all three percentiles at zero.
    if (high == low) {
        const double peak = *std::ranges::max_element(amplitudes);
        return peak == 0 ? std::array{0.0, 1.0, 2.0} : std::array{0.0, peak * 0.5, peak};
    }
    if (middle == low || middle == high)
        middle = std::lerp(low, high, 0.5);
    return {low, middle, high};
}

//=============================================================================================================

static RGB value_to_color(double value, double fthresh, double fmid, double fmax, bool isSigned)
{
    double absVal = std::abs(value);
    if (absVal <= fthresh)
        return {128, 128, 128};

    // Blend in from the background luminance without a dark ring at the threshold.
    const double t = absVal < fmid ? 0.5 * (absVal - fthresh) / (fmid - fthresh) : 0.5 + 0.5 * std::min((absVal - fmid) / (fmax - fmid), 1.0);

    int r, g, b;
    if (t < 0.5) {
        double s = t / 0.5;
        r = static_cast<int>(128 + 127 * s);
        g = 128;
        b = static_cast<int>(128 * (1 - s));
    } else {
        double s = (t - 0.5) / 0.5;
        r = 255;
        g = static_cast<int>(128 + 127 * s);
        b = static_cast<int>((isSigned ? 96 : 255) * s);
    }

    if (isSigned && value < 0) {
        // Cool colors for negative values
        std::swap(r, b);
    }

    return {static_cast<std::uint8_t>(r), static_cast<std::uint8_t>(g), static_cast<std::uint8_t>(b)};
}

//=============================================================================================================

/** Cached graph interpolation in increasing geodesic hop order, independent of sample time. */
struct SurfaceFill
{
    struct Row
    {
        int vertex;
        std::size_t first;
        std::size_t end;
    };
    std::vector<Row> rows;
    std::vector<int> parents;
};

//=============================================================================================================

/**
 * Cache the fill-only steps of mne_render. At each step an unmapped vertex averages all its neighbours
 * from the preceding frontier. The assignment never modifies an original source, including a zero value.
 */
static SurfaceFill surface_fill(const FreeSurferSurface& surf, const std::vector<VertexIndex>& vertices, int steps)
{
    SurfaceFill fill;
    const auto count = static_cast<std::size_t>(surf.rr().rows());
    if (!steps || vertices.size() == count)
        return fill;
    std::vector<std::vector<int>> adjacency(count);
    const auto& faces = surf.tris();
    for (int face = 0; face < faces.rows(); ++face) {
        for (int corner = 0; corner < 3; ++corner) {
            const int a = faces(face, corner), b = faces(face, (corner + 1) % 3);
            adjacency[a].push_back(b);
            adjacency[b].push_back(a);
        }
    }
    for (auto& neighbours : adjacency) {
        std::sort(neighbours.begin(), neighbours.end());
        neighbours.erase(std::unique(neighbours.begin(), neighbours.end()), neighbours.end());
    }
    std::vector<int> distances(count, -1), frontier, next;
    for (const auto vertex : vertices) {
        frontier.push_back(vertex.value());
        distances[vertex.value()] = 0;
    }
    for (int step = 0; step < steps && !frontier.empty(); ++step) {
        next.clear();
        for (const int v : frontier)
            for (const int w : adjacency[v])
                if (distances[w] < 0) {
                    distances[w] = step + 1;
                    next.push_back(w);
                }
        for (const int v : next) {
            const auto first = fill.parents.size();
            for (const int w : adjacency[v])
                if (distances[w] == step)
                    fill.parents.push_back(w);
            fill.rows.push_back({v, first, fill.parents.size()});
        }
        next.swap(frontier);
    }
    return fill;
}

//=============================================================================================================

/** Cached frontmost triangle and barycentric coordinates at a pixel centre. */
struct SurfacePixel
{
    int triangle = -1;
    float depth = -std::numeric_limits<float>::infinity();
    float u = 0, v = 0;
};

/**
 * Orthographic camera in FreeSurfer surface RAS. Cache visibility once for the entire sequence.
 * In a left lateral view anterior is on the left. The right lateral view faces the opposite way.
 */
static std::vector<SurfacePixel> project_surface(const FreeSurferSurface& surf, int width, int height, const std::string& view)
{
    int x = 1, y = 2, z = 0;
    float signX = surf.hemi() == 0 ? -1.f : 1.f, signY = -1.f, signZ = signX;
    if (view == "med" || view == "medial") {
        signX = -signX;
        signZ = -signZ;
    } else if (view == "dor" || view == "dorsal" || view == "ven" || view == "ventral") {
        x = 0;
        y = 1;
        z = 2;
        signX = 1.f;
        signZ = (view == "dor" || view == "dorsal") ? 1.f : -1.f;
        signY = -signZ;
    } else if (view == "ros" || view == "rostral" || view == "cau" || view == "caudal") {
        x = 0;
        y = 2;
        z = 1;
        signZ = (view == "ros" || view == "rostral") ? 1.f : -1.f;
        signX = -signZ;
    } else if (view != "lat" && view != "lateral") {
        return {};
    }
    const auto& rr = surf.rr();
    const float minX = rr.col(x).minCoeff(), maxX = rr.col(x).maxCoeff();
    const float minY = rr.col(y).minCoeff(), maxY = rr.col(y).maxCoeff();
    if (!(maxX > minX && maxY > minY))
        return {};
    const float scale = 0.9f * std::min(static_cast<float>(width) / (maxX - minX), static_cast<float>(height) / (maxY - minY));
    struct Point
    {
        float x, y, z;
    };
    std::vector<Point> points(static_cast<std::size_t>(rr.rows()));
    for (int i = 0; i < rr.rows(); ++i)
        points[i] = {0.5f * width + scale * signX * (rr(i, x) - 0.5f * (minX + maxX)),
                     0.5f * height + scale * signY * (rr(i, y) - 0.5f * (minY + maxY)), signZ * rr(i, z)};
    const auto& faces = surf.tris();
    std::vector<SurfacePixel> pixels(static_cast<std::size_t>(width) * height);
    for (int triangle = 0; triangle < faces.rows(); ++triangle) {
        const auto& a = points[faces(triangle, 0)];
        const auto& b = points[faces(triangle, 1)];
        const auto& c = points[faces(triangle, 2)];
        const float det = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
        if (std::abs(det) < 1e-10f)
            continue;
        const int right = std::min(width - 1, static_cast<int>(std::max({a.x, b.x, c.x})));
        const int bottom = std::min(height - 1, static_cast<int>(std::max({a.y, b.y, c.y})));
        const int left = std::max(0, static_cast<int>(std::min({a.x, b.x, c.x})));
        const int top = std::max(0, static_cast<int>(std::min({a.y, b.y, c.y})));
        for (int py = top; py <= bottom; ++py) {
            for (int px = left; px <= right; ++px) {
                const float dx = px + 0.5f - c.x, dy = py + 0.5f - c.y;
                const float u = ((b.y - c.y) * dx + (c.x - b.x) * dy) / det;
                const float v = ((c.y - a.y) * dx + (a.x - c.x) * dy) / det;
                const float w = 1.f - u - v;
                if (std::min({u, v, w}) < -1e-5f)
                    continue;
                auto& pixel = pixels[static_cast<std::size_t>(py) * width + px];
                const float depth = u * a.z + v * b.z + w * c.z;
                if (depth > pixel.depth)
                    pixel = {triangle, depth, u, v};
            }
        }
    }
    return pixels;
}

//=============================================================================================================

static RasterImage render_frame(const FreeSurferSurface& surf, const std::vector<SurfacePixel>& pixels,
                                const VectorXd& values, int width, int height, double fthresh, double fmid, double fmax,
                                bool isSigned, const std::string& view)
{
    RasterImage image(width, height);
    const int axis = view.starts_with("dor") || view.starts_with("ven") ? 2 : view.starts_with("ros") || view.starts_with("cau") ? 1
                                                                                                                                 : 0;
    const auto& faces = surf.tris();
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto& p = pixels[static_cast<std::size_t>(y) * width + x];
            if (p.triangle < 0)
                continue;
            const int a = faces(p.triangle, 0), b = faces(p.triangle, 1), c = faces(p.triangle, 2);
            const float w = 1.f - p.u - p.v;
            const double value = p.u * values(a) + p.v * values(b) + w * values(c);
            const auto& nn = surf.nn();
            const auto cosine = std::min(1.f, std::abs(p.u * nn(a, axis) + p.v * nn(b, axis) + w * nn(c, axis)));
            const float light = 0.35f + 0.65f * cosine;
            const RGB color = value_to_color(value, fthresh, fmid, fmax, isSigned);
            const auto shade = [light](std::uint8_t channel) {
                return static_cast<std::uint8_t>(light * channel);
            };
            image.set_pixel(x, y, {shade(color.r), shade(color.g), shade(color.b)});
        }
    }
    return image;
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser(
        "Export source estimate frames as image sequences from STC data on cortical surfaces.\n\n"
        "This tool renders source activity overlaid on a cortical surface and exports\n"
        "individual frames as PNG images. The frame sequence can be assembled into a\n"
        "movie using external tools (e.g. ffmpeg).\n\n"
        "Port of the MNE-C mne_make_movie utility.");
    parser.add_help_option();
    parser.add_version_option();

    // Input options
    parser.add_option({{"stcin"}, "Input STC file prefix (left hemisphere assumed; -rh.stc auto-loaded).", "prefix", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"inv"}, "Inverse operator file (alternative to --stcin: compute from data).", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"meas"}, "Measurement file (used with --inv).", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"set"}, "Data set number (default: 0).", "number", "0", CommandLineValueInfo::integer(0)});
    parser.add_option({{"snr"}, "SNR for regularization (default: 3).", "value", "3.0", CommandLineValueInfo::number(0)});
    parser.add_option({{"method"}, "Inverse method: MNE, dSPM, sLORETA (default: dSPM).", "name", "dSPM", CommandLineValueInfo::one_of({"MNE", "dSPM", "sLORETA"})});

    // Time windowing
    parser.add_option({{"tmin"}, "Start time in seconds.", "seconds", {}, CommandLineValueInfo::number()});
    parser.add_option({{"tmax"}, "End time in seconds.", "seconds", {}, CommandLineValueInfo::number()});
    parser.add_option({{"tstep"}, "Time step between frames in seconds.", "seconds", {}, CommandLineValueInfo::number(0)});

    // Surface options
    parser.add_option({{"subject"}, "FreeSurfer subject name.", "name", {}});
    parser.add_option({{"subjects-dir"}, "FreeSurfer SUBJECTS_DIR (default: $SUBJECTS_DIR).", "dir", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"smooth"}, "Fill previously unmapped vertices by mesh-neighbour averages for N rings. Source values stay fixed (default: 0).", "N", "0", CommandLineValueInfo::integer(0)});
    parser.add_option({{"surface"}, "Surface to use (default: inflated).", "name", "inflated"});
    parser.add_option({{"lh"}, "Left hemisphere only.", {}, {}});
    parser.add_option({{"rh"}, "Right hemisphere only.", {}, {}});
    parser.add_option({{"view"}, "View: lat, med, dor, ven, ros, cau (default: lat).", "name", "lat"});

    // Color scaling
    parser.add_option({{"auto-scale"}, "Use the 96th, 97.5th and 99.95th percentiles of absolute source values over all times and selected hemispheres.", {}, {}});
    parser.add_option({{"fthresh"}, "Activation threshold (default: 3.0).", "value", "3.0", CommandLineValueInfo::number(0)});
    parser.add_option({{"fmid"}, "Mid-scale value (default: 6.0).", "value", "6.0", CommandLineValueInfo::number(0)});
    parser.add_option({{"fmax"}, "Maximum scale value (default: 10.0).", "value", "10.0", CommandLineValueInfo::number(0)});
    parser.add_option({{"signed"}, "Show signed values (positive + negative).", {}, {}});

    // Output options
    parser.add_option({{"png"}, "Output PNG prefix.", "prefix", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"width"}, "Image width in pixels (default: 800).", "pixels", "800", CommandLineValueInfo::integer(16, 8192)});
    parser.add_option({{"height"}, "Image height in pixels (default: 600).", "pixels", "600", CommandLineValueInfo::integer(16, 8192)});

    // Label options
    parser.add_option({{"label"}, "Label file(s) for ROI extraction.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"labelout"}, "Output text file for label time courses.", "file", {}, CommandLineValueInfo::output_file()});

    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"files", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}, {"minItems", 1}}},
                                                  {"frames", JSONObject{{"type", "integer"}}},
                                                  {"smooth", JSONObject{{"type", "integer"}}},
                                                  {"auto_scale", JSONObject{{"type", "boolean"}}},
                                                  {"color_limits", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}}},
                                                  {"hemispheres", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}}},
                                                  {"labels", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}}},
                                                  {"matched_vertices", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "integer"}}}}},
                                                  {"first_sample", JSONObject{{"type", "integer"}}},
                                                  {"last_sample", JSONObject{{"type", "integer"}}},
                                                  {"step_samples", JSONObject{{"type", "integer"}}},
                                                  {"tmin_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}},
                                                  {"tmax_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}},
                                                  {"tstep_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}}}},
                                      {"required", JSONArray{"files", "frames", "smooth", "auto_scale", "color_limits", "hemispheres", "labels", "matched_vertices", "first_sample", "last_sample", "step_samples", "tmin_s", "tmax_s", "tstep_s"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_make_movie", PROGRAM_VERSION);

    // Invalid values are rejected before indexing or rendering.
    const auto intValue = [&parser](const char* name) {
        return to_int(parser.value(name)).value_or(-1);
    };
    const auto doubleValue = [&parser](const char* name) {
        return to_double(parser.value(name)).value_or(std::numeric_limits<double>::quiet_NaN());
    };

    //=========================================================================
    // Resolve subjects directory
    //=========================================================================
    std::string subjectsDir = parser.value("subjects-dir");
    if (subjectsDir.empty()) {
        const char* env = std::getenv("SUBJECTS_DIR");
        subjectsDir = env ? env : "";
    }

    std::string subject = parser.value("subject");
    const std::string surfName = parser.value("surface");
    const std::string viewName = parser.value("view");

    const int smooth = intValue("smooth");
    if (smooth < 0 || (parser.is_set("smooth") && !parser.is_set("png")))
        return parser.fail("usage", "Use a nonnegative --smooth count with --png.");
    const int width = intValue("width");
    const int height = intValue("height");
    const bool autoScale = parser.is_set("auto-scale");
    if (autoScale && (!parser.is_set("png") || parser.is_set("fthresh") || parser.is_set("fmid") || parser.is_set("fmax")))
        return parser.fail("usage", "Use --auto-scale with --png and omit --fthresh, --fmid and --fmax.");
    double fthresh = doubleValue("fthresh");
    double fmid = doubleValue("fmid");
    double fmax = doubleValue("fmax");
    const bool isSigned = parser.is_set("signed");

    //=========================================================================
    // Load source estimate
    //=========================================================================
    if (parser.is_set("lh") && parser.is_set("rh"))
        return parser.fail("usage", "Choose --lh or --rh, or omit both to use both hemispheres.");
    if (parser.is_set("stcin") && (parser.is_set("inv") || parser.is_set("meas")))
        return parser.fail("usage", "Choose --stcin or the --inv and --meas pair.");
    if (parser.is_set("label") != parser.is_set("labelout") || (!parser.is_set("png") && !parser.is_set("labelout")))
        return parser.fail("usage", "Choose --png for frames or --label and --labelout for time courses.");
    if (parser.is_set("png") && (parser.value("png").empty() || width < 16 || width > 8192 || height < 16 || height > 8192 || !std::isfinite(fthresh) || !std::isfinite(fmid) || !std::isfinite(fmax) || !(0 <= fthresh && fthresh < fmid && fmid < fmax)))
        return parser.fail("usage", "Choose a nonempty --png prefix, dimensions of 16 to 8192 pixels and 0 <= fthresh < fmid < fmax.");
    SourceEstimate stcLH, stcRH;

    if (parser.is_set("stcin")) {
        // Load from STC files (separate lh/rh)
        const std::string stcPrefix = parser.value("stcin");

        const std::filesystem::path lhFile = path_from_utf8(stcPrefix + "-lh.stc");
        const std::filesystem::path rhFile = path_from_utf8(stcPrefix + "-rh.stc");

        if (std::filesystem::exists(lhFile)) {
            auto read = SourceEstimate::read(lhFile);
            if (!read) {
                return parser.fail(read.error());
            }
            stcLH = std::move(*read);
            Log::info("Read LH STC: {} sources x {} time points (tmin={:.3f}, tstep={:.6f})", static_cast<int>(stcLH.data.rows()), static_cast<int>(stcLH.data.cols()), stcLH.tmin, stcLH.tstep);
        }

        if (std::filesystem::exists(rhFile)) {
            auto read = SourceEstimate::read(rhFile);
            if (!read) {
                return parser.fail(read.error());
            }
            stcRH = std::move(*read);
            Log::info("Read RH STC: {} sources x {} time points", static_cast<int>(stcRH.data.rows()), static_cast<int>(stcRH.data.cols()));
        }

        if (stcLH.empty() && stcRH.empty()) {
            return parser.fail("format", std::format("No STC data loaded from prefix: {}", stcPrefix));
        }
    } else if (parser.is_set("inv") && parser.is_set("meas")) {
        // Compute from inverse operator + measurement
        const std::string invFile = parser.value("inv");
        const std::string measFile = parser.value("meas");
        const int setNo = intValue("set");
        const double snr = doubleValue("snr");
        const float lambda2 = static_cast<float>(1.0 / (snr * snr));
        if (!(snr > 0) || !std::isfinite(lambda2) || lambda2 <= 0)
            return parser.fail("usage", "Choose a finite, positive --snr.");
        const std::string method = parser.value("method");

        if (method != "MNE" && method != "dSPM" && method != "sLORETA")
            return parser.fail("usage", "Choose --method MNE, dSPM or sLORETA.");
        auto invOpRead = InverseOperator::read(path_from_utf8(invFile));
        if (!invOpRead) {
            return parser.fail(invOpRead.error());
        }
        InverseOperator& invOp = *invOpRead;

        auto read = read_evokeds(path_from_utf8(measFile));
        if (!read) {
            return parser.fail(read.error());
        }
        EvokedSet& evokedSet = *read;
        if (setNo < 0 || setNo >= std::ssize(evokedSet.evoked)) {
            return parser.fail("usage", std::format("Set number {} out of range (have {} sets).", setNo, static_cast<long long>(evokedSet.evoked.size())));
        }

        Evoked evoked = evokedSet.evoked[static_cast<std::size_t>(setNo)];
        Log::info("Computing inverse: {}, SNR={:.1f}, lambda2={:.4f}", method, snr, lambda2);

        MinimumNorm minimumNorm(invOp, lambda2, method);
        const SourceEstimate stc = minimumNorm.calculateInverse(evoked);
        if (stc.empty()) {
            return parser.fail("computation", "Inverse computation failed.");
        }

        // The estimate lists the sources of the left hemisphere first, then those of the right one
        const std::vector<std::vector<VertexIndex>> vertno = invOp.src.get_vertno();
        if (vertno.size() != 2 || invOp.src.hemiOf(0) != 0 || invOp.src.hemiOf(1) != 1 || stc.vertices != invOp.src.all_vertices() ||
            stc.data.rows() != std::ssize(stc.vertices))
            return parser.fail("format", "Rendering requires matching left and right cortical source spaces.");
        const Index nLh = std::ssize(vertno[0]);
        const auto lhEnd = stc.vertices.begin() + nLh;
        stcLH = SourceEstimate(stc.data.topRows(nLh), std::vector<VertexIndex>(stc.vertices.begin(), lhEnd), stc.tmin, stc.tstep);
        if (stc.data.rows() > nLh) {
            stcRH = SourceEstimate(stc.data.bottomRows(stc.data.rows() - nLh), std::vector<VertexIndex>(lhEnd, stc.vertices.end()), stc.tmin,
                                   stc.tstep);
        }

        // Vertex numbers belong to a particular cortical reconstruction. Never guess a subject.
        for (int h = 0; h < 2; ++h) {
            const auto& sourceSubject = invOp.src[h].subject;
            if (sourceSubject.empty())
                continue;
            if (!subject.empty() && subject != sourceSubject)
                return parser.fail("format", std::format("Source space belongs to {}, incompatible with {}.", sourceSubject, subject));
            subject = sourceSubject;
        }

        Log::info("Computed STC: {} sources x {} time points", static_cast<int>(stcLH.data.rows()), static_cast<int>(stcLH.data.cols()));
    } else {
        return parser.fail("usage", "Provide either --stcin or both --inv and --meas.");
    }

    if ((parser.is_set("lh") && stcLH.empty()) || (parser.is_set("rh") && stcRH.empty()))
        return parser.fail("usage", "The selected hemisphere has no source estimate.");
    const SourceEstimate& refStc = stcLH.empty() ? stcRH : stcLH;
    for (const auto* stc : {&stcLH, &stcRH}) {
        if (stc->empty())
            continue;
        if (stc->data.cols() != refStc.data.cols() || stc->tmin != refStc.tmin || stc->tstep != refStc.tstep ||
            !std::isfinite(stc->tmin) || !std::isfinite(stc->tstep) || !(stc->tstep > 0))
            return parser.fail("format", "Both hemispheres must have matching sample counts, start times and positive sampling intervals.");
        std::set<int> unique;
        for (const auto vertex : stc->vertices)
            if (!vertex.valid() || !unique.insert(vertex.value()).second)
                return parser.fail("format", "Repeated or invalid source vertex.");
        if (std::ssize(stc->vertices) != stc->data.rows() || !stc->data.allFinite())
            return parser.fail("format", "Expected one finite time series per vertex.");
    }
    const auto sampleTime = [&](int i) {
        return refStc.tmin + static_cast<double>(i) * refStc.tstep;
    };
    const int last = static_cast<int>(refStc.data.cols()) - 1;
    const double start = parser.is_set("tmin") ? doubleValue("tmin") : refStc.tmin;
    const double stop = parser.is_set("tmax") ? doubleValue("tmax") : sampleTime(last);
    const double step = parser.is_set("tstep") ? doubleValue("tstep") : refStc.tstep;
    const double begin = std::round((start - refStc.tmin) / refStc.tstep);
    const double end = std::round((stop - refStc.tmin) / refStc.tstep);
    const double stride = std::round(step / refStc.tstep);
    if (!std::isfinite(begin) || !std::isfinite(end) || !std::isfinite(stride) || start > stop || begin < 0 || end > last ||
        stride < 1 || stride > std::numeric_limits<int>::max() - last)
        return parser.fail("usage", "Use an increasing time window inside the estimate and a positive --tstep of at least one sample.");
    const int tStartIdx = static_cast<int>(begin), tEndIdx = static_cast<int>(end), tStepIdx = static_cast<int>(stride);
    const int lastIndex = tStartIdx + (tEndIdx - tStartIdx) / tStepIdx * tStepIdx;
    const bool doLH = !parser.is_set("rh");
    const bool doRH = !parser.is_set("lh");
    JSONArray limits;
    if (parser.is_set("png")) {
        if (subject.empty() || subjectsDir.empty())
            return parser.fail("usage", "--subject and --subjects-dir (or $SUBJECTS_DIR) are required for rendering.");
        if (autoScale) {
            const auto scale = automatic_scale(doLH ? &stcLH : nullptr, doRH ? &stcRH : nullptr);
            fthresh = scale[0];
            fmid = scale[1];
            fmax = scale[2];
        }
        limits = JSONArray{fthresh, fmid, fmax};
        Log::info("Color limits in source units: {}, {}, {}", fthresh, fmid, fmax);
    }
    JSONArray outputs, labels, matched, rendered;
    int frameCount = 0;
    const StringList labelFiles = parser.values("label");
    if (!labelFiles.empty()) {
        const auto output = path_from_utf8(parser.value("labelout"));
        std::error_code ec;
        for (const auto& file : {parser.value("inv"), parser.value("meas"), parser.value("stcin") + "-lh.stc", parser.value("stcin") + "-rh.stc"})
            if (!file.empty() && std::filesystem::equivalent(output, path_from_utf8(file), ec))
                return parser.fail("usage", "Choose --labelout separately from the input files.");
        std::vector<std::vector<Index>> selected;
        std::vector<const SourceEstimate*> estimates;
        for (const auto& file : labelFiles) {
            Label label;
            if (std::filesystem::equivalent(output, path_from_utf8(file), ec))
                return parser.fail("usage", "Choose --labelout separately from the label files.");
            if (!Label::read(path_from_utf8(file), label) || (label.hemi != 0 && label.hemi != 1))
                return parser.fail("format", std::format("Cannot read a hemisphere-specific label from {}.", file));
            const auto& stc = label.hemi == 1 ? stcRH : stcLH;
            const std::set<int> vertices(label.vertices.data(), label.vertices.data() + label.vertices.size());
            auto& rows = selected.emplace_back();
            for (Index i = 0; i < std::ssize(stc.vertices); ++i)
                if (vertices.contains(stc.vertices[static_cast<std::size_t>(i)].value()))
                    rows.push_back(i);
            if (rows.empty())
                return parser.fail("format", std::format("No source in the matching hemisphere lies in label {}.", file));
            estimates.push_back(&stc);
            labels += file;
            matched += static_cast<int>(rows.size());
        }
        std::ofstream out(output);
        if (!out)
            return parser.fail("io", std::format("Cannot open output file: {}", parser.value("labelout")));
        for (int t = tStartIdx; t <= tEndIdx; t += tStepIdx) {
            out << format_number(sampleTime(t), 'f', 9);
            for (std::size_t i = 0; i < selected.size(); ++i) {
                double sum = 0;
                for (const auto row : selected[i])
                    sum += estimates[i]->data(row, t);
                out << '\t' << format_number(sum / static_cast<double>(selected[i].size()), 'e', 12);
            }
            out << '\n';
        }
        out.close();
        if (!out)
            return parser.fail("io", std::format("Cannot finish writing {}.", parser.value("labelout")));
        outputs += parser.value("labelout");
    }
    auto report = [&] {
        parser.print_result(JSONObject{{"files", outputs},
                                       {"frames", frameCount},
                                       {"smooth", smooth},
                                       {"auto_scale", autoScale},
                                       {"color_limits", limits},
                                       {"hemispheres", rendered},
                                       {"labels", labels},
                                       {"matched_vertices", matched},
                                       {"first_sample", tStartIdx},
                                       {"last_sample", lastIndex},
                                       {"step_samples", tStepIdx},
                                       {"tmin_s", sampleTime(tStartIdx)},
                                       {"tmax_s", sampleTime(lastIndex)},
                                       {"tstep_s", static_cast<double>(tStepIdx) * refStc.tstep}});
    };

    //=========================================================================
    // Load surface and render frames
    //=========================================================================
    const std::string pngPrefix = parser.value("png");

    if (pngPrefix.empty()) {
        Log::info("No --png specified; skipping frame rendering.");
        report();
        return 0;
    }

    auto renderHemi = [&](const std::string& hemi) -> int {
        const SourceEstimate& hemiStc = (hemi == "lh") ? stcLH : stcRH;
        if (hemiStc.empty())
            return 0;
        const std::string surfPath = subjectsDir + "/" + subject + "/surf/" + hemi + "." + surfName;
        FreeSurferSurface surf;
        if (!FreeSurferSurface::read(path_from_utf8(surfPath), surf, false)) {
            return parser.fail("format", std::format("Cannot read surface: {}", surfPath));
        }
        Log::info("Loaded surface {}: {} vertices, {} triangles", surfPath, static_cast<int>(surf.rr().rows()), static_cast<int>(surf.tris().rows()));

        if (surf.rr().rows() == 0 || surf.tris().rows() == 0 || !surf.rr().allFinite() || !surf.nn().allFinite() ||
            surf.tris().minCoeff() < 0 || surf.tris().maxCoeff() >= surf.rr().rows())
            return parser.fail("format", std::format("Invalid mesh in {}.", surfPath));
        for (const auto vertex : hemiStc.vertices)
            if (vertex.value() >= surf.rr().rows())
                return parser.fail("format", std::format("STC vertex {} is outside {}.", vertex.value(), surfPath));
        const auto fill = surface_fill(surf, hemiStc.vertices, smooth);
        const auto pixels = project_surface(surf, width, height, viewName);
        if (pixels.empty())
            return parser.fail("usage", "Choose a valid --view and a nondegenerate surface.");
        rendered += hemi;
        VectorXd surfValues = VectorXd::Zero(surf.rr().rows());
        for (int t = tStartIdx; t <= tEndIdx; t += tStepIdx) {
            for (int i = 0; i < std::ssize(hemiStc.vertices); ++i)
                surfValues(hemiStc.vertices[i].value()) = hemiStc.data(i, t);
            for (const auto& row : fill.rows) {
                double sum = 0;
                for (auto p = row.first; p < row.end; ++p)
                    sum += surfValues(fill.parents[p]);
                surfValues(row.vertex) = sum / static_cast<double>(row.end - row.first);
            }
            RasterImage frame = render_frame(surf, pixels, surfValues, width, height, fthresh, fmid, fmax, isSigned, viewName);

            // Add time annotation
            const double time = sampleTime(t);
            if (width >= 200 && height >= 100)
                frame.draw_text(10, height - 10, std::format("t = {} ms", format_number(time * 1000.0, 'f', 1)), {255, 255, 255}, 2);

            const std::string framePath = std::format("{}-{}-{:05}.png", pngPrefix, hemi, frameCount);
            if (!frame.save_png(path_from_utf8(framePath))) {
                return parser.fail("io", std::format("Cannot save frame: {}", framePath));
            }
            outputs += framePath;
            frameCount++;
        }
        return 0;
    };

    if (doLH && renderHemi("lh") != 0)
        return 1;
    if (doRH && renderHemi("rh") != 0)
        return 1;

    Log::info("Exported {} frame(s) to {}-*.png", frameCount, pngPrefix);
    Log::info("\nTo create a movie, use:");
    const bool left = doLH && !stcLH.empty();
    if (left)
        Log::info("  ffmpeg -framerate 24 -i \"{}-lh-%05d.png\" -c:v libx264 -pix_fmt yuv420p left.mp4", pngPrefix);
    if (doRH && !stcRH.empty())
        Log::info("  ffmpeg -framerate 24 -start_number {} -i \"{}-rh-%05d.png\" -c:v libx264 -pix_fmt yuv420p right.mp4", left ? frameCount / 2 : 0, pngPrefix);

    report();
    return 0;
}
