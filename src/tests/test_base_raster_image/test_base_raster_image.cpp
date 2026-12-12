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
#include <format>
#include <fstream>
#include <numbers>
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
    void animatedPngHoldsEveryFrame();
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

void TestBaseRasterImage::animatedPngHoldsEveryFrame()
{
    // Three frames of one colour each, a pixel marking where they differ
    std::vector<RasterImage> frames;
    for (const RGB color : {RGB{200, 30, 40}, RGB{20, 160, 60}, RGB{10, 20, 230}}) {
        RasterImage frame(7, 4, color);
        frame.set_pixel(static_cast<int>(frames.size()), 1, {255, 255, 255});
        frames.push_back(std::move(frame));
    }
    const Expected<std::vector<std::uint8_t>> apng = RasterImage::encode_apng(frames, 125, {{"Description", "movie"}});
    MNE_VERIFY(apng.has_value());

    // The chunks: header and text, the animation control, a frame control before every frame, the first frame's data
    // the default image and the others' in fdAT with increasing sequence numbers
    const auto big32 = [&apng](std::size_t at) {
        return (std::uint32_t{(*apng)[at]} << 24) | (std::uint32_t{(*apng)[at + 1]} << 16) | (std::uint32_t{(*apng)[at + 2]} << 8) | std::uint32_t{(*apng)[at + 3]};
    };
    std::vector<std::string> types;
    std::vector<std::vector<std::uint8_t>> frameData;
    std::vector<std::uint32_t> sequence;
    std::vector<std::uint8_t> header;
    for (std::size_t at = 8; at + 12 <= apng->size();) {
        const std::uint32_t length = big32(at);
        const std::string type(reinterpret_cast<const char*>(apng->data() + at + 4), 4);
        const auto body = apng->begin() + static_cast<std::ptrdiff_t>(at + 8);
        types.push_back(type);
        if (type == "IHDR") {
            header.assign(apng->begin() + static_cast<std::ptrdiff_t>(at), body + length + 4);
        } else if (type == "acTL") {
            MNE_COMPARE(big32(at + 8), std::uint32_t{3});
            MNE_COMPARE(big32(at + 12), std::uint32_t{0});
        } else if (type == "fcTL") {
            sequence.push_back(big32(at + 8));
            MNE_COMPARE(big32(at + 12), std::uint32_t{7});
            MNE_COMPARE(big32(at + 16), std::uint32_t{4});
            MNE_COMPARE((std::uint32_t{(*apng)[at + 28]} << 8) | (*apng)[at + 29], std::uint32_t{125});
            MNE_COMPARE((std::uint32_t{(*apng)[at + 30]} << 8) | (*apng)[at + 31], std::uint32_t{1000});
        } else if (type == "IDAT") {
            frameData.emplace_back(body, body + length);
        } else if (type == "fdAT") {
            sequence.push_back(big32(at + 8));
            frameData.emplace_back(body + 4, body + length);
        }
        at += 12 + length;
    }
    MNE_COMPARE(types, (std::vector<std::string>{"IHDR", "tEXt", "acTL", "fcTL", "IDAT", "fcTL", "fdAT", "fcTL", "fdAT", "IEND"}));
    MNE_COMPARE(sequence, (std::vector<std::uint32_t>{0, 1, 2, 3, 4}));

    // Every frame's data decodes to its pixels; viewers without animation show the first frame
    const Expected<RasterImage> still = RasterImage::decode_png(*apng);
    MNE_VERIFY(still.has_value());
    MNE_VERIFY(std::ranges::equal(still->rgb(), frames[0].rgb()));
    MNE_VERIFY(well_formed_rgb(*apng, 7, 4));
    MNE_COMPARE(still->pixel(0, 0), (RGB{200, 30, 40}));
    for (std::size_t f = 0; f < frames.size(); ++f) {
        std::vector<std::uint8_t> png{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
        png.insert(png.end(), header.begin(), header.end());
        const auto length = static_cast<std::uint32_t>(frameData[f].size());
        png.insert(png.end(), {static_cast<std::uint8_t>(length >> 24), static_cast<std::uint8_t>(length >> 16), static_cast<std::uint8_t>(length >> 8), static_cast<std::uint8_t>(length)});
        png.insert(png.end(), {'I', 'D', 'A', 'T'});
        png.insert(png.end(), frameData[f].begin(), frameData[f].end());
        png.insert(png.end(), {0, 0, 0, 0, 0, 0, 0, 0, 'I', 'E', 'N', 'D', 0, 0, 0, 0});
        const Expected<RasterImage> decoded = RasterImage::decode_png(png);
        MNE_VERIFY(decoded.has_value());
        MNE_VERIFY(std::ranges::equal(decoded->rgb(), frames[f].rgb()));
    }

    // No frames, frames of two sizes or a delay out of range are refused
    MNE_VERIFY(!RasterImage::encode_apng({}, 100).has_value());
    frames.emplace_back(3, 3);
    MNE_VERIFY(!RasterImage::encode_apng(frames, 100).has_value());
    frames.pop_back();
    MNE_VERIFY(!RasterImage::encode_apng(frames, 0).has_value());
}

//=============================================================================================================

MNE_TEST_MAIN(TestBaseRasterImage, MNE_TEST(pngDecodesToTheSamePixels), MNE_TEST(decodePngReadsOwnAndForeignFiles), MNE_TEST(alignedRectangleCoversWholePixels), MNE_TEST(triangleCoverageMatchesItsArea), MNE_TEST(overlappingPolygonUsesTheNonZeroRule), MNE_TEST(textDrawsTheGlyphs), MNE_TEST(translucentPolygonBlendsWithWhatIsUnderneath), MNE_TEST(blendPixelMixesByAlpha), MNE_TEST(overlappingPolygonsBlendOnce), MNE_TEST(savePngReportsUnwritablePaths), MNE_TEST(pngTextRoundTripsAndQtReadsIt), MNE_TEST(pngTextReadsQtWrittenChunks), MNE_TEST(animatedPngHoldsEveryFrame))
