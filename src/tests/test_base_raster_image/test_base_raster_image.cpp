//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_base_raster_image.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Tests RasterImage: polygon coverage, text and PNG files, checked chunk by chunk with their CRCs, and PNG
 *           files of another writer (Qt 6.12, qt_png_files.h; Qt decoded the files before the test left Qt Test, TASK 26).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "qt_png_files.h"
#include <mne/base/gif_writer.h>
#include <mne/base/raster_image.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

/** The CRC-32 of PNG chunks (ISO 3309, reflected polynomial 0xEDB88320). */
std::uint32_t crc32(std::span<const std::uint8_t> bytes)
{
    std::uint32_t crc = 0xFFFFFFFFu;
    for (const std::uint8_t byte : bytes) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 1u) != 0 ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

std::uint32_t big32(std::span<const std::uint8_t> bytes, std::size_t at)
{
    return (std::uint32_t{bytes[at]} << 24) | (std::uint32_t{bytes[at + 1]} << 16) | (std::uint32_t{bytes[at + 2]} << 8) | std::uint32_t{bytes[at + 3]};
}

/** One chunk of a PNG file: its type and data. */
struct Chunk
{
    std::string type;
    std::vector<std::uint8_t> data;
};

/** The chunks of @p png, or nothing unless it has the signature, IHDR first, IEND last and every CRC right. */
std::optional<std::vector<Chunk>> chunks(std::span<const std::uint8_t> png)
{
    constexpr std::array<std::uint8_t, 8> signature = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    if (png.size() < 8 || !std::equal(signature.begin(), signature.end(), png.begin())) {
        return std::nullopt;
    }
    std::vector<Chunk> out;
    for (std::size_t at = 8; at + 12 <= png.size();) {
        const std::uint32_t length = big32(png, at);
        if (at + 12 + length > png.size() || crc32(png.subspan(at + 4, length + 4)) != big32(png, at + 8 + length)) {
            return std::nullopt;
        }
        out.push_back({std::string(reinterpret_cast<const char*>(png.data() + at + 4), 4), {png.begin() + at + 8, png.begin() + at + 8 + length}});
        at += 12 + length;
    }
    if (out.empty() || out.front().type != "IHDR" || out.back().type != "IEND") {
        return std::nullopt;
    }
    return out;
}

/** Whether @p png is a well-formed 8-bit RGB PNG file of @p width x @p height pixels. */
bool well_formed_rgb(std::span<const std::uint8_t> png, int width, int height)
{
    const auto parts = chunks(png);
    if (!parts) {
        return false;
    }
    const std::vector<std::uint8_t>& header = parts->front().data;
    return header.size() == 13 && big32(header, 0) == std::uint32_t(width) && big32(header, 4) == std::uint32_t(height) && header[8] == 8 &&
        header[9] == 2;
}

/** The data of the first chunk of @p type in @p png, empty if there is none. */
std::vector<std::uint8_t> chunk_data(std::span<const std::uint8_t> png, std::string_view type)
{
    const auto parts = chunks(png);
    if (parts) {
        for (const Chunk& chunk : *parts) {
            if (chunk.type == type) {
                return chunk.data;
            }
        }
    }
    return {};
}

std::vector<std::uint8_t> bytes_of(std::string_view text)
{
    return {text.begin(), text.end()};
}

} // namespace

//=============================================================================================================
/**
 * @brief Tests RasterImage.
 */
class TestBaseRasterImage
{
public:
    void pngDecodesToTheSamePixels();
    void decodePngReadsOwnAndForeignFiles();
    void alignedRectangleCoversWholePixels();
    void triangleCoverageMatchesItsArea();
    void overlappingPolygonUsesTheNonZeroRule();
    void textDrawsTheGlyphs();
    void translucentPolygonBlendsWithWhatIsUnderneath();
    void blendPixelMixesByAlpha();
    void overlappingPolygonsBlendOnce();
    void savePngReportsUnwritablePaths();
    void pngTextRoundTripsAndQtReadsIt();
    void pngTextReadsQtWrittenChunks();
    void animatedGifHoldsEveryFrame();
};

//=============================================================================================================

void TestBaseRasterImage::pngDecodesToTheSamePixels()
{
    RasterImage image(37, 11, {10, 20, 30});
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); x += 2) {
            image.set_pixel(x, y, {static_cast<std::uint8_t>(7 * x), static_cast<std::uint8_t>(23 * y), static_cast<std::uint8_t>(x * y)});
        }
    }
    const std::array<PointF, 3> triangle = {{{2.3, 1.1}, {30.7, 4.2}, {9.5, 10.6}}};
    image.fill_polygon(triangle, {250, 128, 0});

    const std::vector<std::uint8_t> png = image.encode_png();
    MNE_VERIFY(well_formed_rgb(png, image.width(), image.height()));
    const Expected<RasterImage> decoded = RasterImage::decode_png(png);
    MNE_VERIFY(decoded.has_value());
    MNE_COMPARE(decoded->width(), image.width());
    MNE_COMPARE(decoded->height(), image.height());
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            const RGB back = decoded->pixel(x, y);
            const RGB own = image.pixel(x, y);
            MNE_COMPARE(int(back.r), int(own.r));
            MNE_COMPARE(int(back.g), int(own.g));
            MNE_COMPARE(int(back.b), int(own.b));
        }
    }
}

//=============================================================================================================

void TestBaseRasterImage::decodePngReadsOwnAndForeignFiles()
{
    RasterImage image(23, 9, {10, 20, 30});
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            image.set_pixel(x, y, {static_cast<std::uint8_t>(11 * x), static_cast<std::uint8_t>(29 * y), static_cast<std::uint8_t>(x * y + 3)});
        }
    }
    const auto samePixels = [&image](const RasterImage& other) {
        if (other.width() != image.width() || other.height() != image.height()) {
            return false;
        }
        return std::equal(image.rgb().begin(), image.rgb().end(), other.rgb().begin());
    };

    // Its own files
    const Expected<RasterImage> own = RasterImage::decode_png(image.encode_png());
    MNE_VERIFY(own.has_value());
    MNE_VERIFY(samePixels(*own));

    // RGB and RGBA files of another writer, which uses every row filter
    const TemporaryDirectory dir("test_base_raster_image");
    const std::array<std::span<const std::uint8_t>, 2> files = {kQtRgbPng, kQtRgbaPng};
    for (std::size_t f = 0; f < files.size(); ++f) {
        const std::filesystem::path path = dir.file_path(std::format("qt{}.png", f));
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(files[f].data()), static_cast<std::streamsize>(files[f].size()));
        MNE_VERIFY(std::filesystem::file_size(path) == files[f].size());
        const Expected<RasterImage> foreign = RasterImage::load_png(path);
        MNE_VERIFY2(foreign.has_value(), foreign ? "" : foreign.error().what());
        MNE_VERIFY(samePixels(*foreign));
    }

    // Damaged and missing files
    std::vector<std::uint8_t> damaged = image.encode_png();
    damaged.resize(damaged.size() / 2);
    MNE_VERIFY(!RasterImage::decode_png(damaged).has_value());
    MNE_COMPARE(RasterImage::decode_png(std::vector<std::uint8_t>{1, 2, 3}).error().code, ErrorCode::Format);
    MNE_COMPARE(RasterImage::load_png(dir.file_path("missing.png")).error().code, ErrorCode::Io);
}

//=============================================================================================================

void TestBaseRasterImage::translucentPolygonBlendsWithWhatIsUnderneath()
{
    RasterImage image(8, 8, {0, 0, 200});
    const std::array<PointF, 4> rectangle = {{{2, 2}, {6, 2}, {6, 6}, {2, 6}}};
    image.fill_polygon(rectangle, {255, 0, 0}, 128);
    MNE_COMPARE(image.pixel(3, 3), (RGB{128, 0, 100}));
    MNE_COMPARE(image.pixel(1, 1), (RGB{0, 0, 200}));

    // Opacity 255 is the opaque fill, 0 leaves the image alone
    image.fill_polygon(rectangle, {0, 255, 0}, 0);
    MNE_COMPARE(image.pixel(3, 3), (RGB{128, 0, 100}));
    image.fill_polygon(rectangle, {0, 255, 0}, 255);
    MNE_COMPARE(image.pixel(3, 3), (RGB{0, 255, 0}));
}

//=============================================================================================================

void TestBaseRasterImage::blendPixelMixesByAlpha()
{
    RasterImage image(2, 1, {100, 100, 100});
    image.blend_pixel(0, 0, {200, 0, 255}, 64);
    MNE_COMPARE(image.pixel(0, 0), (RGB{125, 75, 139}));
    image.blend_pixel(1, 0, {1, 2, 3}, 255);
    MNE_COMPARE(image.pixel(1, 0), (RGB{1, 2, 3}));
    // Outside the image and alpha 0 change nothing
    image.blend_pixel(5, 0, {1, 2, 3}, 255);
    image.blend_pixel(0, 0, {0, 0, 0}, 0);
    MNE_COMPARE(image.pixel(0, 0), (RGB{125, 75, 139}));
}

//=============================================================================================================

void TestBaseRasterImage::overlappingPolygonsBlendOnce()
{
    RasterImage image(10, 4, {0, 0, 0});
    const std::vector<std::vector<PointF>> polygons = {{{0, 0}, {6, 0}, {6, 4}, {0, 4}}, {{4, 0}, {10, 0}, {10, 4}, {4, 4}}};
    image.fill_polygons(polygons, {200, 100, 0}, 128);
    MNE_COMPARE(image.pixel(1, 1), (RGB{100, 50, 0}));
    MNE_COMPARE(image.pixel(5, 1), (RGB{100, 50, 0}));
    MNE_COMPARE(image.pixel(8, 1), (RGB{100, 50, 0}));
}

//=============================================================================================================

void TestBaseRasterImage::alignedRectangleCoversWholePixels()
{
    RasterImage image(8, 8);
    const std::array<PointF, 4> rectangle = {{{2, 3}, {6, 3}, {6, 5}, {2, 5}}};
    image.fill_polygon(rectangle, {255, 255, 255});
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            const bool inside = x >= 2 && x < 6 && y >= 3 && y < 5;
            MNE_COMPARE(image.pixel(x, y), (inside ? RGB{255, 255, 255} : RGB{}));
        }
    }
}

//=============================================================================================================

void TestBaseRasterImage::triangleCoverageMatchesItsArea()
{
    RasterImage image(64, 64);
    const std::array<PointF, 3> triangle = {{{3.2, 5.7}, {60.1, 12.4}, {20.3, 58.9}}};
    image.fill_polygon(triangle, {255, 255, 255});

    double covered = 0.0;
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            covered += image.pixel(x, y).r / 255.0;
        }
    }
    const double area = std::abs((triangle[1].x - triangle[0].x) * (triangle[2].y - triangle[0].y) - (triangle[2].x - triangle[0].x) * (triangle[1].y - triangle[0].y)) / 2;
    MNE_VERIFY2(std::abs(covered - area) < 0.005 * area, std::format("{} vs {}", covered, area));
    MNE_COMPARE(image.pixel(25, 25), (RGB{255, 255, 255}));
    MNE_COMPARE(image.pixel(60, 60), RGB{});
}

//=============================================================================================================

void TestBaseRasterImage::overlappingPolygonUsesTheNonZeroRule()
{
    // A pentagram: its centre is enclosed twice and stays filled with the non-zero rule
    std::vector<PointF> star;
    for (int i = 0; i < 5; ++i) {
        const double angle = -std::numbers::pi / 2 + i * 4 * std::numbers::pi / 5;
        star.push_back({50 + 40 * std::cos(angle), 50 + 40 * std::sin(angle)});
    }
    RasterImage image(100, 100);
    image.fill_polygon(star, {0, 200, 0});
    MNE_COMPARE(image.pixel(50, 50), (RGB{0, 200, 0}));
    MNE_COMPARE(image.pixel(50, 15), (RGB{0, 200, 0}));
    MNE_COMPARE(image.pixel(5, 5), RGB{});
}

//=============================================================================================================

void TestBaseRasterImage::textDrawsTheGlyphs()
{
    RasterImage image(20, 20);
    image.draw_text(1, 8, "1-", {255, 0, 0});
    // "1": stem in column 2 of the glyph, foot from column 1 to 3 in the last row
    MNE_COMPARE(image.pixel(3, 1), (RGB{255, 0, 0}));
    MNE_COMPARE(image.pixel(2, 7), (RGB{255, 0, 0}));
    MNE_COMPARE(image.pixel(4, 7), (RGB{255, 0, 0}));
    MNE_COMPARE(image.pixel(1, 4), RGB{});
    // "-": the middle row of the second glyph, six pixels to the right
    for (int x = 7; x < 12; ++x) {
        MNE_COMPARE(image.pixel(x, 4), (RGB{255, 0, 0}));
    }
    MNE_COMPARE(image.pixel(7, 3), RGB{});

    RasterImage scaled(20, 20);
    scaled.draw_text(0, 14, "-", {1, 2, 3}, 2);
    MNE_COMPARE(scaled.pixel(0, 6), (RGB{1, 2, 3}));
    MNE_COMPARE(scaled.pixel(9, 7), (RGB{1, 2, 3}));
    MNE_COMPARE(scaled.pixel(0, 5), RGB{});
}

//=============================================================================================================

void TestBaseRasterImage::savePngReportsUnwritablePaths()
{
    const TemporaryDirectory dir("test_base_raster_image");
    const RasterImage image(4, 4, {1, 2, 3});
    const std::filesystem::path path = dir.file_path("frame.png");
    MNE_VERIFY(image.save_png(path));
    MNE_COMPARE(RasterImage::load_png(path).value().pixel(3, 3), (RGB{1, 2, 3}));
    MNE_COMPARE(image.save_png(dir.file_path("missing/frame.png")).error().code, ErrorCode::Io);
}

//=============================================================================================================

void TestBaseRasterImage::pngTextRoundTripsAndQtReadsIt()
{
    const RasterImage image(5, 3, {1, 2, 3});
    const std::string latin1 = "Évoked response, 3 µV";
    const std::string unicode = "Alpha band α ≥ 8 Hz";
    const std::vector<std::uint8_t> png = image.encode_png({{"Description", latin1}, {"Title", unicode}, {"", "no keyword"}});

    // Latin-1 values are tEXt, others iTXt, both before the image data; chunks without keyword are left out
    const std::string_view bytes(reinterpret_cast<const char*>(png.data()), png.size());
    MNE_VERIFY(bytes.find("tEXtDescription") < bytes.find("iTXtTitle"));
    MNE_VERIFY(bytes.find("iTXtTitle") < bytes.find("IDAT"));
    const std::vector<PNGText> text = RasterImage::png_text(png);
    MNE_COMPARE(text.size(), std::size_t{2});
    MNE_VERIFY((text[0] == PNGText{"Description", latin1}));
    MNE_VERIFY((text[1] == PNGText{"Title", unicode}));

    // The chunks hold the text as the PNG specification writes it: keyword, NUL and Latin-1 (tEXt), or keyword, NUL,
    // no compression, empty language and translated keyword and UTF-8 (iTXt)
    MNE_VERIFY(well_formed_rgb(png, 5, 3));
    MNE_COMPARE(chunk_data(png, "tEXt"), bytes_of(std::string("Description") + '\0' + "\xC9voked response, 3 \xB5V"));
    MNE_COMPARE(chunk_data(png, "iTXt"), bytes_of(std::string("Title") + std::string(5, '\0') + unicode));
    MNE_COMPARE(RasterImage::decode_png(png).value().pixel(4, 2), (RGB{1, 2, 3}));

    // Existing calls write no text; other data has none
    MNE_VERIFY(RasterImage::png_text(image.encode_png()).empty());
    MNE_VERIFY(RasterImage::png_text(std::vector<std::uint8_t>{1, 2, 3}).empty());
}

//=============================================================================================================

void TestBaseRasterImage::pngTextReadsQtWrittenChunks()
{
    // Qt compresses long values (zTXt, compressed iTXt)
    const std::string shortText = "short";
    const std::string longLatin1 = std::string(200, 'x') + " é";
    const std::string longUnicode = std::string(200, 'y') + " ≥";
    // The file QImage::save wrote for a white 4 x 4 image with these texts
    MNE_VERIFY(chunks(kQtTextPng).has_value());
    MNE_VERIFY(!chunk_data(kQtTextPng, "zTXt").empty());
    const std::vector<PNGText> text = RasterImage::png_text(kQtTextPng);
    const auto valueOf = [&text](const std::string& keyword) {
        const auto it = std::find_if(text.begin(), text.end(), [&keyword](const PNGText& chunk) {
            return chunk.keyword == keyword;
        });
        return it == text.end() ? std::string("<missing>") : it->value;
    };
    MNE_COMPARE(valueOf("Short"), shortText);
    MNE_COMPARE(valueOf("LongLatin"), longLatin1);
    MNE_COMPARE(valueOf("LongUnicode"), longUnicode);
}

//=============================================================================================================

namespace
{

/** The frames of a GIF as 24-bit pixels and their times in hundredths of a second, decoded as the format says. */
struct DecodedGif
{
    std::vector<std::vector<std::uint8_t>> frames;
    std::vector<int> delays;
    std::string comment;
    bool loops = false;
    bool complete = false;
};

DecodedGif decode_gif(const std::vector<std::uint8_t>& gif)
{
    DecodedGif decoded;
    const auto word = [&gif](std::size_t at) {
        return gif[at] | (gif[at + 1] << 8);
    };
    std::size_t at = 13; // header, size and no common palette
    const auto blocks = [&]() {
        std::vector<std::uint8_t> data;
        while (gif.at(at) != 0) {
            data.insert(data.end(), gif.begin() + static_cast<std::ptrdiff_t>(at + 1), gif.begin() + static_cast<std::ptrdiff_t>(at + 1 + gif[at]));
            at += 1 + gif[at];
        }
        ++at;
        return data;
    };
    while (at < gif.size()) {
        if (gif[at] == 0x3B) {
            decoded.complete = at + 1 == gif.size();
            return decoded;
        }
        if (gif[at] == 0x21) {
            const int kind = gif[at + 1];
            at += 2;
            const std::vector<std::uint8_t> data = blocks();
            if (kind == 0xF9) {
                decoded.delays.push_back(data[1] | (data[2] << 8));
            } else if (kind == 0xFE) {
                decoded.comment.assign(data.begin(), data.end());
            } else {
                decoded.loops = std::string(data.begin(), data.begin() + 11) == "NETSCAPE2.0" && data[12] == 0 && data[13] == 0;
            }
            continue;
        }
        const std::size_t pixels = static_cast<std::size_t>(word(at + 5)) * static_cast<std::size_t>(word(at + 7));
        const std::size_t colours = std::size_t{2} << (gif[at + 9] & 7);
        const std::size_t palette = at + 10;
        at = palette + 3 * colours;
        const int bits = gif[at++];
        const std::vector<std::uint8_t> data = blocks();
        const int clear = 1 << bits;
        std::vector<std::vector<std::uint8_t>> table;
        const auto reset = [&]() {
            table.assign(static_cast<std::size_t>(clear + 2), {});
            for (int c = 0; c < clear; ++c) {
                table[static_cast<std::size_t>(c)] = {static_cast<std::uint8_t>(c)};
            }
        };
        reset();
        std::vector<std::uint8_t> indices;
        std::vector<std::uint8_t> previous;
        int codeBits = bits + 1;
        for (std::size_t bit = 0; bit + static_cast<std::size_t>(codeBits) <= 8 * data.size();) {
            int code = 0;
            for (int b = 0; b < codeBits; ++b, ++bit) {
                code |= ((data[bit / 8] >> (bit % 8)) & 1) << b;
            }
            if (code == clear) {
                reset();
                previous.clear();
                codeBits = bits + 1;
                continue;
            }
            if (code == clear + 1) {
                break;
            }
            std::vector<std::uint8_t> entry = static_cast<std::size_t>(code) < table.size() ? table[static_cast<std::size_t>(code)] : previous;
            if (static_cast<std::size_t>(code) == table.size()) {
                entry.push_back(previous.front());
            }
            if (!previous.empty() && table.size() < 4096) {
                previous.push_back(entry.front());
                table.push_back(previous);
            }
            indices.insert(indices.end(), entry.begin(), entry.end());
            previous = std::move(entry);
            if (table.size() == std::size_t{1} << codeBits && codeBits < 12) {
                ++codeBits;
            }
        }
        std::vector<std::uint8_t> rgb;
        for (const std::uint8_t index : indices) {
            rgb.insert(rgb.end(), gif.begin() + static_cast<std::ptrdiff_t>(palette + 3 * std::size_t{index}), gif.begin() + static_cast<std::ptrdiff_t>(palette + 3 * std::size_t{index} + 3));
        }
        if (rgb.size() != 3 * pixels) {
            return decoded; // incomplete
        }
        decoded.frames.push_back(std::move(rgb));
    }
    return decoded;
}

std::vector<std::uint8_t> bytes_of(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

} // namespace

void TestBaseRasterImage::animatedGifHoldsEveryFrame()
{
    const mne::TemporaryDirectory dir("test_gif");
    const auto path = dir.file_path("movie.gif");

    // Up to 256 colours are exact: two colours, all greys in long runs, and greys at random, which fill the code table
    std::mt19937 random(1);
    std::vector<RasterImage> frames;
    frames.emplace_back(97, 61, RGB{200, 30, 40});
    frames.back().set_pixel(3, 1, {255, 255, 255});
    frames.emplace_back(97, 61, RGB{0, 0, 0});
    frames.emplace_back(97, 61, RGB{0, 0, 0});
    for (int y = 0; y < 61; ++y) {
        for (int x = 0; x < 97; ++x) {
            const auto run = static_cast<std::uint8_t>((97 * y + x) / 24);
            const auto noise = static_cast<std::uint8_t>(random() % 256);
            frames[1].set_pixel(x, y, {run, run, run});
            frames[2].set_pixel(x, y, {noise, noise, noise});
        }
    }
    {
        auto movie = mne::GIFWriter::create(path, 97, 61, 125, "dSPM");
        MNE_VERIFY(movie.has_value());
        for (const RasterImage& frame : frames) {
            MNE_VERIFY(movie->add(frame).has_value());
        }
        MNE_VERIFY(!movie->add(RasterImage(3, 3)).has_value());
        MNE_VERIFY(!std::filesystem::exists(path)); // under its name only once it is complete
        MNE_VERIFY(movie->finish().has_value());
    }
    const DecodedGif decoded = decode_gif(bytes_of(path));
    MNE_VERIFY(decoded.complete && decoded.loops);
    MNE_COMPARE(decoded.comment, std::string("dSPM"));
    MNE_COMPARE(decoded.delays, (std::vector<int>{13, 13, 13})); // 125 ms in steps of 10 ms
    MNE_COMPARE(decoded.frames.size(), frames.size());
    for (std::size_t f = 0; f < frames.size(); ++f) {
        MNE_VERIFY(std::ranges::equal(decoded.frames[f], frames[f].rgb()));
    }

    // More colours become the nearest of 256: a heat map over grey, as the brain views show it
    RasterImage map(160, 120, RGB{255, 255, 255});
    for (int y = 0; y < 120; ++y) {
        for (int x = 0; x < 160; ++x) {
            const double grey = 120.0 + 60.0 * std::sin(x / 7.0) * std::cos(y / 9.0);
            const double heat = std::exp(-((x - 80) * (x - 80) + (y - 60) * (y - 60)) / 900.0);
            map.set_pixel(x, y, {static_cast<std::uint8_t>(grey + (255 - grey) * heat), static_cast<std::uint8_t>(grey * (1 - heat) + 255 * heat * heat), static_cast<std::uint8_t>(grey * (1 - heat))});
        }
    }
    auto coloured = mne::GIFWriter::create(path, 160, 120, 100);
    MNE_VERIFY(coloured && coloured->add(map).has_value() && coloured->finish().has_value());
    const DecodedGif reduced = decode_gif(bytes_of(path));
    MNE_COMPARE(reduced.frames.size(), std::size_t{1});
    int largest = 0;
    for (std::size_t k = 0; k < map.rgb().size(); ++k) {
        largest = std::max(largest, std::abs(int{reduced.frames[0][k]} - int{map.rgb()[k]}));
    }
    MNE_VERIFY2(largest <= 12, std::format("largest difference {}", largest));

    // An animation that is not finished leaves the earlier one, and nothing beside it
    const std::vector<std::uint8_t> earlier = bytes_of(path);
    {
        auto cancelled = mne::GIFWriter::create(path, 160, 120, 100);
        MNE_VERIFY(cancelled && cancelled->add(map).has_value());
    }
    MNE_VERIFY(bytes_of(path) == earlier);
    MNE_COMPARE(std::distance(std::filesystem::directory_iterator(dir.path()), {}), std::ptrdiff_t{1});

    // No frames, sizes and times GIF has no room for, and a folder that does not exist are refused
    auto empty = mne::GIFWriter::create(path, 4, 4, 100);
    MNE_VERIFY(empty && !empty->finish().has_value());
    MNE_VERIFY(!mne::GIFWriter::create(path, 0, 4, 100).has_value());
    MNE_VERIFY(!mne::GIFWriter::create(path, 4, 70000, 100).has_value());
    MNE_VERIFY(!mne::GIFWriter::create(path, 4, 4, 10).has_value());
    MNE_VERIFY(!mne::GIFWriter::create(dir.path() / "none" / "movie.gif", 4, 4, 100).has_value());
}

//=============================================================================================================

MNE_TEST_MAIN(TestBaseRasterImage, MNE_TEST(pngDecodesToTheSamePixels), MNE_TEST(decodePngReadsOwnAndForeignFiles), MNE_TEST(alignedRectangleCoversWholePixels), MNE_TEST(triangleCoverageMatchesItsArea), MNE_TEST(overlappingPolygonUsesTheNonZeroRule), MNE_TEST(textDrawsTheGlyphs), MNE_TEST(translucentPolygonBlendsWithWhatIsUnderneath), MNE_TEST(blendPixelMixesByAlpha), MNE_TEST(overlappingPolygonsBlendOnce), MNE_TEST(savePngReportsUnwritablePaths), MNE_TEST(pngTextRoundTripsAndQtReadsIt), MNE_TEST(pngTextReadsQtWrittenChunks), MNE_TEST(animatedGifHoldsEveryFrame))
