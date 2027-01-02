//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Renders raw data traces or a surface with a source estimate to PNG or SVG, without Qt or a GPU.
 *
 * mne_render drives the views of mne_scene headless: the trace view (TraceView, TraceBuffer, TraceFrameBuilder)
 * for a raw FIFF file and the brain view (BrainFrameBuilder) for a FreeSurfer surface with an optional source
 * estimate, both executed by the software backend of the GPU frame description.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/fs/fs.h>
#include <mne/inv/inv.h>
#include <mne/io/io.h>
#include <mne/viz/viz.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/Geometry>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <format>
#include <limits>
#include <span>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::viz;

//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

namespace
{

/** Trace colour, type label and amplitude scale of a channel, as the raw browser shows them. */
TraceBuffer::ChannelSpec channel_spec(const ChannelInfo& info, const std::string& name, bool bad)
{
    TraceBuffer::ChannelSpec spec;
    spec.name = name;
    spec.bad = bad;
    switch (info.kind) {
        case FIFFV_MEG_CH:
            spec.type_label = info.unit == FIFF_UNIT_T_M ? "MEG grad" : "MEG mag";
            spec.color = Color{20, 90, 180};
            spec.default_scale = info.unit == FIFF_UNIT_T_M ? 400e-13f : 1.2e-12f;
            break;
        case FIFFV_EEG_CH:
            spec.type_label = "EEG";
            spec.color = Color{170, 55, 10};
            spec.default_scale = 30e-6f;
            break;
        case FIFFV_EOG_CH:
            spec.type_label = "EOG";
            spec.color = Color{130, 0, 130};
            spec.default_scale = 150e-6f;
            break;
        case FIFFV_ECG_CH:
            spec.type_label = "ECG";
            spec.color = Color{190, 15, 45};
            spec.default_scale = 1e-3f;
            break;
        case FIFFV_EMG_CH:
            spec.type_label = "EMG";
            spec.color = Color{20, 110, 20};
            spec.default_scale = 1e-3f;
            break;
        case FIFFV_STIM_CH:
            spec.type_label = "STIM";
            spec.color = Color{180, 100, 0};
            spec.default_scale = 5.f;
            break;
        default:
            spec.type_label = "MISC";
            spec.default_scale = 1.f;
            break;
    }
    return spec;
}

/** Sets the scale of every channel type to five times the median standard deviation of its channels. */
void autoscale(std::vector<TraceBuffer::ChannelSpec>& specs, const Eigen::MatrixXd& data)
{
    std::map<std::string, std::vector<double>> deviations;
    for (std::size_t ch = 0; ch < specs.size() && static_cast<Eigen::Index>(ch) < data.rows(); ++ch) {
        const Eigen::RowVectorXd row = data.row(static_cast<Eigen::Index>(ch));
        const double deviation = std::sqrt((row.array() - row.mean()).square().mean());
        if (deviation > 0.0) {
            deviations[specs[ch].type_label].push_back(deviation);
        }
    }
    for (auto& entry : deviations)
        std::sort(entry.second.begin(), entry.second.end());
    for (TraceBuffer::ChannelSpec& spec : specs) {
        const auto& values = deviations[spec.type_label];
        if (!values.empty()) {
            const double median = 0.5 * (values[values.size() / 2] + values[(values.size() - 1) / 2]);
            spec.default_scale = static_cast<float>(5.0 * median);
        }
    }
}

/** RGB of an RGBA image on its own (opaque) background. */
RasterImage to_rgb(const Image& image)
{
    RasterImage rgb(image.width, image.height);
    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            const Color c = image.pixel(x, y);
            rgb.set_pixel(x, y, {c.r, c.g, c.b});
        }
    }
    return rgb;
}

bool write_text(const std::filesystem::path& path, const std::string& text)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
    return static_cast<bool>(out.flush());
}

bool is_svg(const std::string& file)
{
    return file.size() > 4 && to_lower(file.substr(file.size() - 4)) == ".svg";
}

//=============================================================================================================

int render_raw(const CommandLineParser& parser, const std::string& outFile, int width, int height, double scale)
{
    const std::string rawFile = parser.value("raw");
    auto rawRead = read_raw_fif(path_from_utf8(rawFile));
    if (!rawRead || rawRead->info.nchan <= 0) {
        return parser.fail("format", std::format("Cannot read raw data from {}", rawFile));
    }
    Raw& raw = *rawRead;
    const double sfreq = raw.info.sfreq;
    const double start = to_double(parser.value("start")).value_or(-1);
    const double duration = to_double(parser.value("duration")).value_or(-1);
    const int firstChannel = to_int(parser.value("first-channel")).value_or(-1);
    const int channels = to_int(parser.value("channels")).value_or(0);
    if (!std::isfinite(sfreq) || sfreq <= 0 || raw.last_samp < raw.first_samp)
        return parser.fail("format", "The recording needs samples at a positive finite sampling rate.");
    if (!std::isfinite(start) || start < 0 || std::round(start * sfreq) > static_cast<double>(raw.last_samp) - raw.first_samp ||
        !std::isfinite(duration) || duration <= 0)
        return parser.fail("usage", "Choose --start within the recording and a positive --duration in seconds.");
    if (firstChannel < 0 || firstChannel >= raw.info.nchan || channels < 1)
        return parser.fail("usage", std::format("Choose --first-channel from 0 to {} and a positive --channels count.", raw.info.nchan - 1));
    const int first = static_cast<int>(raw.first_samp + std::round(start * sfreq));
    const double count = std::min(std::max(1.0, std::round(duration * sfreq)), static_cast<double>(raw.last_samp) - first + 1.0);
    if (count > std::numeric_limits<int>::max())
        return parser.fail("usage", "Choose a shorter --duration.");
    const int last = first + (static_cast<int>(count) - 1);

    mne::Matrix<double> data;
    std::vector<double> times;
    if (!raw.read_raw_segment(data, times, first, last) || !Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))).allFinite()) {
        return parser.fail("format", std::format("Cannot read samples {} to {} of {}", first, last, rawFile));
    }

    TraceBuffer buffer;
    std::vector<TraceBuffer::ChannelSpec> specs;
    for (int ch = 0; ch < raw.info.nchan; ++ch) {
        const std::string& name = raw.info.ch_names[static_cast<std::size_t>(ch)];
        specs.push_back(channel_spec(raw.info.chs[static_cast<std::size_t>(ch)], name, std::ranges::contains(raw.info.bads, name)));
    }
    if (parser.is_set("autoscale")) {
        autoscale(specs, Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))));
    }
    buffer.set_channels(std::move(specs));
    buffer.set_sample_rate(static_cast<float>(sfreq));
    buffer.set_data(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))), first);

    TraceView view;
    view.set_source(&buffer);
    view.set_view_size(width, height);
    view.set_sfreq(sfreq);
    view.set_first_file_sample(raw.first_samp);
    view.set_last_file_sample(raw.last_samp);
    view.set_samples_per_pixel(static_cast<double>(last - first + 1) / width);
    view.set_scroll_sample(first);
    view.set_visible_channel_count(std::min(channels, raw.info.nchan - firstChannel));
    view.set_first_visible_channel(firstChannel);
    view.set_scalebars_visible(parser.is_set("scalebars"));
    TraceStyle style;
    style.background = Color::white();
    const TraceMarkers markers;
    // PNG text in the bundled fonts on request; the default bitmap font keeps images identical across versions
    const bool fonts = parser.is_set("fonts") && !is_svg(outFile);
    const ApproximateTextMetrics approximateMetrics;
    const FontTextMetrics fontMetrics(FontLibrary::shared());
    const TextMetrics& metrics = fonts ? static_cast<const TextMetrics&>(fontMetrics) : approximateMetrics;

    if (is_svg(outFile)) {
        Canvas canvas(width, height, style.background);
        draw_trace_figure(canvas, metrics, Font{}, view, buffer, markers, style);
        if (view.overlays_visible()) {
            view.draw_overlays(canvas, metrics);
        }
        if (!write_text(path_from_utf8(outFile), to_svg(canvas.take()))) {
            return parser.fail("io", std::format("Cannot write {}", outFile));
        }
    } else {
        TraceFrameBuilder builder;
        GPUFrameTarget target;
        target.pixel_width = static_cast<int>(std::lround(width * scale));
        target.pixel_height = static_cast<int>(std::lround(height * scale));
        target.device_pixel_ratio = scale;
        const GPUFrame frame = builder.build(view, buffer, style, markers, metrics, target);
        SoftwareRenderer renderer;
        if (fonts) {
            renderer.set_fonts(FontLibrary::shared());
        }
        const Expected<void> written = to_rgb(renderer.render(frame, builder.resources())).save_png(path_from_utf8(outFile));
        if (!written) {
            return parser.fail(written.error());
        }
    }
    Log::info("Rendered {} channels, samples {} to {}, into {}", view.visible_channel_count(), first, last, outFile);
    parser.print_result(JSONObject{{"file", outFile}, {"mode", "raw"}, {"width_px", static_cast<int>(std::lround(width * scale))}, {"height_px", static_cast<int>(std::lround(height * scale))}, {"channels", view.visible_channel_count()}, {"first_channel", firstChannel}, {"first_sample", first}, {"last_sample", last}, {"sfreq_hz", sfreq}});
    return 0;
}

//=============================================================================================================

/**
 * Spreads the values of the source vertices over the surface: every step gives each vertex without a value the
 * mean of its neighbours that have one, as the smoothing steps of MNE-C.
 */
Eigen::VectorXf spread(const FreeSurferSurface& surface, const std::vector<VertexIndex>& vertices, const Eigen::VectorXd& values, int steps)
{
    const auto count = static_cast<std::size_t>(surface.rr().rows());
    std::vector<std::vector<int>> neighbours(count);
    for (Eigen::Index t = 0; t < surface.tris().rows(); ++t) {
        for (int k = 0; k < 3; ++k) {
            const int a = surface.tris()(t, k);
            const int b = surface.tris()(t, (k + 1) % 3);
            neighbours[static_cast<std::size_t>(a)].push_back(b);
            neighbours[static_cast<std::size_t>(b)].push_back(a);
        }
    }
    for (auto& adjacent : neighbours) {
        std::sort(adjacent.begin(), adjacent.end());
        adjacent.erase(std::unique(adjacent.begin(), adjacent.end()), adjacent.end());
    }
    Eigen::VectorXf value = Eigen::VectorXf::Zero(static_cast<Eigen::Index>(count));
    std::vector<bool> known(count, false);
    for (Eigen::Index i = 0; i < std::ssize(vertices) && i < values.size(); ++i) {
        const int vertex = vertices[static_cast<std::size_t>(i)].value();
        if (vertex >= 0 && static_cast<std::size_t>(vertex) < count) {
            value[vertex] = static_cast<float>(values[i]);
            known[static_cast<std::size_t>(vertex)] = true;
        }
    }
    for (int step = 0; step < steps; ++step) {
        bool changed = false;
        Eigen::VectorXf next = value;
        std::vector<bool> nextKnown = known;
        for (std::size_t v = 0; v < count; ++v) {
            if (known[v]) {
                continue;
            }
            float sum = 0.f;
            int n = 0;
            for (const int w : neighbours[v]) {
                if (known[static_cast<std::size_t>(w)]) {
                    sum += value[w];
                    ++n;
                }
            }
            if (n > 0) {
                next[static_cast<Eigen::Index>(v)] = sum / static_cast<float>(n);
                nextKnown[v] = true;
                changed = true;
            }
        }
        if (!changed)
            break;
        value = std::move(next);
        known = std::move(nextKnown);
    }
    return value;
}

int render_brain(const CommandLineParser& parser, const std::string& outFile, int width, int height, double scale)
{
    if (is_svg(outFile)) {
        return parser.fail("usage", "The brain view renders PNG files only");
    }
    const std::string surfFile = parser.value("surf");
    FreeSurferSurface surface;
    const auto surfacePath = path_from_utf8(surfFile);
    const auto curvaturePath = surfacePath.parent_path() / (utf8_from_path(surfacePath.filename()).starts_with("lh.") ? "lh.curv" : "rh.curv");
    std::error_code fileError;
    const bool loadCurvature = std::filesystem::exists(curvaturePath, fileError);
    if (!FreeSurferSurface::read(surfacePath, surface, loadCurvature) || surface.rr().rows() == 0) {
        return parser.fail("format", std::format("Cannot read the surface {}", surfFile));
    }
    const Eigen::Index vertexCount = surface.rr().rows();
    if (fileError || (loadCurvature && (surface.curv().size() != vertexCount || !surface.curv().allFinite())))
        return parser.fail("format", std::format("Cannot match curvature values to {}.", surfFile));
    if (!surface.rr().allFinite() || !surface.nn().allFinite() || surface.tris().rows() == 0 || surface.tris().minCoeff() < 0 || surface.tris().maxCoeff() >= vertexCount)
        return parser.fail("format", "Surface requires finite coordinates, normals and triangles.");
    JSONObject result{{"file", outFile}, {"mode", "surface"}, {"width_px", static_cast<int>(std::lround(width * scale))}, {"height_px", static_cast<int>(std::lround(height * scale))}, {"vertices", static_cast<int>(vertexCount)}, {"hemisphere", surface.hemi() == 0 ? "lh" : "rh"}, {"fiff_coord_frame", FIFFV_COORD_MRI}};

    // Source estimate at the requested time, thresholded and mapped to a colour scale
    Eigen::VectorXf activity = Eigen::VectorXf::Zero(vertexCount);
    float fmax = 0.f;
    if (parser.is_set("stc")) {
        const Expected<SourceEstimate> stc = SourceEstimate::read(path_from_utf8(parser.value("stc")));
        if (!stc || stc->data.cols() == 0) {
            return parser.fail("format", std::format("Cannot read the source estimate {}", parser.value("stc")));
        }
        const auto name = utf8_from_path(path_from_utf8(parser.value("stc")).filename());
        if ((surface.hemi() == 0 && name.ends_with("-rh.stc")) || (surface.hemi() == 1 && name.ends_with("-lh.stc")))
            return parser.fail("format", "The source estimate and surface are from different hemispheres.");
        if (stc->vertices.empty() || !std::isfinite(stc->tmin) || !std::isfinite(stc->tstep) || stc->tstep <= 0)
            return parser.fail("format", "The source estimate needs vertices and a positive time step.");
        std::vector<bool> used(static_cast<std::size_t>(vertexCount));
        for (const auto vertex : stc->vertices) {
            if (!vertex.valid() || vertex.value() >= vertexCount || used[vertex.value()])
                return parser.fail("format", std::format("Invalid or repeated STC vertex {} for {}. Check the hemisphere and mesh.", vertex.value(), surfFile));
            used[vertex.value()] = true;
        }
        const double time = parser.is_set("time") ? to_double(parser.value("time")).value_or(std::numeric_limits<double>::quiet_NaN()) : stc->tmin;
        const double sample = std::round((time - stc->tmin) / stc->tstep);
        const int steps = to_int(parser.value("smooth")).value_or(-1);
        if (!std::isfinite(sample) || sample < 0 || sample >= static_cast<double>(stc->data.cols()) || steps < 0)
            return parser.fail("usage", "Choose --time within the STC interval and a nonnegative --smooth count.");
        const auto column = static_cast<Eigen::Index>(sample);
        const auto amplitudes = stc->data.col(column).cwiseAbs();
        if (!amplitudes.allFinite())
            return parser.fail("format", "The selected STC samples are non-finite.");
        Eigen::Index peak;
        static_cast<void>(amplitudes.maxCoeff(&peak));
        const int vertex = stc->vertices[static_cast<std::size_t>(peak)].value();
        result["time_s"] = stc->tmin + sample * stc->tstep;
        result["peak_vertex"] = vertex;
        result["peak_position_m"] = JSONArray{surface.rr()(vertex, 0), surface.rr()(vertex, 1), surface.rr()(vertex, 2)};
        activity = spread(surface, stc->vertices, amplitudes, steps);
        fmax = parser.is_set("fmax") ? static_cast<float>(to_double(parser.value("fmax")).value_or(-1)) : activity.maxCoeff();
    }
    const float fthresh = parser.is_set("fthresh") ? static_cast<float>(to_double(parser.value("fthresh")).value_or(-1)) : 0.3f * fmax;
    if (!std::isfinite(fmax) || !std::isfinite(fthresh) || fthresh < 0 || fmax < 0 ||
        (parser.is_set("fmax") && fmax == 0) || (fmax > 0 && fthresh >= fmax))
        return parser.fail("usage", "Choose a finite, nonnegative --fthresh below a positive --fmax.");
    const std::optional<Colormap> colormap = colormap_from_name(parser.value("colormap"));
    if (!colormap) {
        return parser.fail("usage", std::format("Unknown colour map {}", parser.value("colormap")));
    }

    std::vector<float> geometry;
    std::vector<std::uint32_t> colors;
    geometry.reserve(static_cast<std::size_t>(vertexCount) * 6);
    for (Eigen::Index v = 0; v < vertexCount; ++v) {
        const Eigen::Vector3f position = surface.rr().row(v).transpose() + surface.offset();
        const Eigen::Vector3f normal = surface.nn().row(v);
        geometry.insert(geometry.end(), {position.x(), position.y(), position.z(), normal.x(), normal.y(), normal.z()});
        const bool sulcus = v < surface.curv().size() && surface.curv()[v] > 0.f;
        const std::uint8_t grey = sulcus ? 90 : 160;
        Color color{grey, grey, grey};
        if (fmax > 0.f && activity[v] >= fthresh) {
            color = map_color(*colormap, std::clamp((activity[v] - fthresh) / (fmax - fthresh), 0.f, 1.f));
        }
        colors.push_back(std::uint32_t{color.r} | (std::uint32_t{color.g} << 8) | (std::uint32_t{color.b} << 16) | (std::uint32_t{grey} << 24));
    }
    const std::vector<std::uint32_t> annotations(static_cast<std::size_t>(vertexCount), 0u);
    std::vector<std::uint32_t> indices;
    indices.reserve(static_cast<std::size_t>(surface.tris().size()));
    for (Eigen::Index t = 0; t < surface.tris().rows(); ++t) {
        for (int k = 0; k < 3; ++k) {
            indices.push_back(static_cast<std::uint32_t>(surface.tris()(t, k)));
        }
    }
    BrainSurfaceStreams streams;
    streams.geometry = {std::as_bytes(std::span(geometry)), 1};
    streams.colors = {std::as_bytes(std::span(colors)), 1};
    streams.annotations = {std::as_bytes(std::span(annotations)), 1};
    streams.indices = {std::as_bytes(std::span(indices)), 1};
    streams.index_count = static_cast<std::uint32_t>(indices.size());

    // Camera on the surface's bounding box from the requested side
    const std::string viewName = to_lower(parser.value("view"));
    int preset = -1;
    for (int p = 0; p < view_preset_count; ++p) {
        if (to_lower(std::string(view_preset_name(p))) == viewName) {
            preset = p;
        }
    }
    if (preset < 0) {
        return parser.fail("usage", std::format("Unknown view {}", parser.value("view")));
    }
    Eigen::Vector3f low = Eigen::Vector3f::Constant(std::numeric_limits<float>::max());
    Eigen::Vector3f high = -low;
    for (Eigen::Index v = 0; v < vertexCount; ++v) {
        const Eigen::Vector3f position = surface.rr().row(v).transpose() + surface.offset();
        low = low.cwiseMin(position);
        high = high.cwiseMax(position);
    }
    OrbitCamera camera;
    camera.set_scene_center((low + high) * 0.5f);
    camera.set_scene_size((high - low).maxCoeff());
    PaneCamera pane;
    pane.preset = preset;
    const CameraMatrices matrices = camera.pane_view(pane, static_cast<float>(width) / static_cast<float>(height));

    BrainSurfaceUniforms uniforms;
    const Eigen::Matrix4f pvm = matrices.pvm();
    std::copy(pvm.data(), pvm.data() + 16, uniforms.mvp);
    std::copy(matrices.eye.data(), matrices.eye.data() + 3, uniforms.camera_pos);
    const Eigen::Vector3f light = matrices.eye.normalized();
    std::copy(light.data(), light.data() + 3, uniforms.light_dir);
    uniforms.overlay_mode = 3.f;

    GPUFrameTarget target;
    target.pixel_width = static_cast<int>(std::lround(width * scale));
    target.pixel_height = static_cast<int>(std::lround(height * scale));
    target.device_pixel_ratio = scale;
    BrainFrameBuilder builder;
    builder.begin(target, Color::black());
    builder.draw_surface(1, streams, BrainShader::Standard, uniforms, GPURect{0, 0, target.pixel_width, target.pixel_height});
    const GPUFrame frame = builder.finish();
    SoftwareRenderer renderer;
    const Expected<void> written = to_rgb(renderer.render(frame, builder.resources())).save_png(path_from_utf8(outFile));
    if (!written) {
        return parser.fail(written.error());
    }
    Log::info("Rendered {} vertices into {}", vertexCount, outFile);
    parser.print_result(result);
    return 0;
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Render raw data traces or a surface with a source estimate to PNG or SVG, without Qt or a GPU.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"raw"}, "Raw FIFF file whose traces are rendered.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"surf"}, "FreeSurfer surface to render, e.g. lh.white (the curvature next to it is read too).", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"out"}, "Output image, .png or (raw data only) .svg.", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_option({{"width"}, "Image width in pixels.", "pixels", "1200", CommandLineValueInfo::integer(16, 16384)});
    parser.add_option({{"height"}, "Image height in pixels.", "pixels", "800", CommandLineValueInfo::integer(16, 16384)});
    parser.add_option({{"scale"}, "Pixels per figure pixel of a PNG, e.g. 2 for high resolution.", "factor", "1", CommandLineValueInfo::number(0.25, 8)});
    parser.add_option({{"start"}, "Raw data: first second shown, from the start of the file.", "sec", "0", CommandLineValueInfo::number(0)});
    parser.add_option({{"duration"}, "Raw data: seconds shown.", "sec", "10", CommandLineValueInfo::number(0)});
    parser.add_option({{"channels"}, "Raw data: number of channel rows.", "n", "20", CommandLineValueInfo::integer(1)});
    parser.add_option({{"first-channel"}, "Raw data: first channel row.", "n", "0", CommandLineValueInfo::integer(0)});
    parser.add_option({{"autoscale"}, "Raw data: scale every channel type to its signals instead of the raw browser's defaults.", {}, {}});
    parser.add_option({{"scalebars"}, "Raw data: draw scalebars.", {}, {}});
    parser.add_option({{"fonts"}, "Raw data: draw the text of a PNG anti-aliased in the bundled fonts instead of the bitmap font.", {}, {}});
    parser.add_option({{"stc"}, "Surface: source estimate (.stc) of the hemisphere.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"time"}, "Surface: time of the source estimate in seconds (default: the first sample).", "sec", {}, CommandLineValueInfo::number()});
    parser.add_option({{"smooth"}, "Surface: smoothing steps that spread the source values over the surface.", "n", "10", CommandLineValueInfo::integer(0)});
    parser.add_option({{"fthresh"}, "Surface: lowest absolute value shown (default: 30 % of fmax).", "value", {}, CommandLineValueInfo::number(0)});
    parser.add_option({{"fmax"}, "Surface: value at the top of the colour scale (default: the largest value).", "value", {}, CommandLineValueInfo::number(0)});
    std::string colormaps;
    for (const std::string& name : colormap_names()) {
        colormaps += (colormaps.empty() ? "" : ", ") + name;
    }
    parser.add_option({{"colormap"}, "Surface: colour map (" + colormaps + ").", "name", "hot"});
    parser.add_option({{"view"}, "Surface: camera, one of top, perspective, front, left, bottom, back, right.", "name", "left"});
    const JSONObject integer{{"type", "integer"}};
    parser.add_json_option(JSONObject{{"type", "object"}, {"properties", JSONObject{{"file", JSONObject{{"type", "string"}}}, {"mode", JSONObject{{"type", "string"}, {"enum", JSONArray{"raw", "surface"}}}}, {"width_px", integer}, {"height_px", integer}, {"first_channel", integer}, {"channels", integer}, {"first_sample", integer}, {"last_sample", integer}, {"sfreq_hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}}}, {"vertices", integer}, {"hemisphere", JSONObject{{"type", "string"}}}, {"fiff_coord_frame", integer}, {"time_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}}, {"peak_vertex", integer}, {"peak_position_m", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 3}, {"maxItems", 3}, {"x-unit", "m"}}}}}, {"required", JSONArray{"file", "mode", "width_px", "height_px"}}});
    parser.set_effects({"write_file"});
    parser.process(argc, argv, "mne_render", PROGRAM_VERSION);

    const std::string outFile = parser.value("out");
    if (outFile.empty() || parser.is_set("raw") == parser.is_set("surf")) {
        return parser.fail("usage", "Give --out and either --raw or --surf.");
    }
    if (!is_svg(outFile) && !to_lower(outFile).ends_with(".png"))
        return parser.fail("usage", "Use a PNG output or SVG for raw traces.");
    if ((parser.is_set("stc") && !parser.is_set("surf")) ||
        (!parser.is_set("stc") && (parser.is_set("time") || parser.is_set("smooth") || parser.is_set("fmax") || parser.is_set("fthresh"))))
        return parser.fail("usage", "Supply --surf and --stc together for a source overlay.");
    std::error_code fileError;
    for (const char* option : {"raw", "surf", "stc"})
        if (parser.is_set(option) && std::filesystem::equivalent(path_from_utf8(parser.value(option)), path_from_utf8(outFile), fileError))
            return parser.fail("usage", "Use a separate output path to preserve input data.");
    const int width = to_int(parser.value("width")).value_or(0);
    const int height = to_int(parser.value("height")).value_or(0);
    const double scale = to_double(parser.value("scale")).value_or(0);
    if (width < 16 || height < 16 || width > 16384 || height > 16384 || !std::isfinite(scale) || scale < 0.25 || scale > 8 ||
        width * scale > 16384 || height * scale > 16384 || (is_svg(outFile) && scale != 1))
        return parser.fail("usage", "Use dimensions of 16 to 16384 pixels and a PNG scale from 0.25 to 8. Scaled dimensions cannot exceed 16384.");
    return parser.is_set("raw") ? render_raw(parser, outFile, width, height, scale) : render_brain(parser, outFile, width, height, scale);
}
