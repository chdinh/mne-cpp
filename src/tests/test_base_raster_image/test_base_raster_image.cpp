//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_base_raster_image.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Tests RasterImage: polygon coverage, text and PNG files that Qt decodes.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/raster_image.h>

//=============================================================================================================
// QT INCLUDES
//=============================================================================================================

#include <QFile>
#include <QImage>
#include <QTemporaryDir>
#include <QtTest>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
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
/**
 * @brief Tests RasterImage.
 */
class TestBaseRasterImage : public QObject
{
    Q_OBJECT

private slots:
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
    QImage decoded;
    QVERIFY(decoded.loadFromData(png.data(), static_cast<int>(png.size()), "PNG"));
    QCOMPARE(decoded.width(), image.width());
    QCOMPARE(decoded.height(), image.height());
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            const QRgb qt = decoded.pixel(x, y);
            const RGB own = image.pixel(x, y);
            QCOMPARE(qRed(qt), int(own.r));
            QCOMPARE(qGreen(qt), int(own.g));
            QCOMPARE(qBlue(qt), int(own.b));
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
    QVERIFY(own.has_value());
    QVERIFY(samePixels(*own));

    // RGB and RGBA files of another writer, which uses every row filter
    QImage qt(image.width(), image.height(), QImage::Format_RGB888);
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            const RGB c = image.pixel(x, y);
            qt.setPixel(x, y, qRgb(c.r, c.g, c.b));
        }
    }
    QTemporaryDir dir;
    for (const QImage::Format format : {QImage::Format_RGB888, QImage::Format_RGBA8888}) {
        const QString path = dir.filePath(QStringLiteral("qt%1.png").arg(int(format)));
        QVERIFY(qt.convertToFormat(format).save(path, "PNG"));
        const Expected<RasterImage> foreign = RasterImage::load_png(path.toStdString());
        QVERIFY2(foreign.has_value(), foreign ? "" : foreign.error().what());
        QVERIFY(samePixels(*foreign));
    }

    // Damaged and missing files
    std::vector<std::uint8_t> damaged = image.encode_png();
    damaged.resize(damaged.size() / 2);
    QVERIFY(!RasterImage::decode_png(damaged).has_value());
    QCOMPARE(RasterImage::decode_png(std::vector<std::uint8_t>{1, 2, 3}).error().code, ErrorCode::Format);
    QCOMPARE(RasterImage::load_png(dir.filePath(QStringLiteral("missing.png")).toStdString()).error().code, ErrorCode::Io);
}

//=============================================================================================================

void TestBaseRasterImage::translucentPolygonBlendsWithWhatIsUnderneath()
{
    RasterImage image(8, 8, {0, 0, 200});
    const std::array<PointF, 4> rectangle = {{{2, 2}, {6, 2}, {6, 6}, {2, 6}}};
    image.fill_polygon(rectangle, {255, 0, 0}, 128);
    QCOMPARE(image.pixel(3, 3), (RGB{128, 0, 100}));
    QCOMPARE(image.pixel(1, 1), (RGB{0, 0, 200}));

    // Opacity 255 is the opaque fill, 0 leaves the image alone
    image.fill_polygon(rectangle, {0, 255, 0}, 0);
    QCOMPARE(image.pixel(3, 3), (RGB{128, 0, 100}));
    image.fill_polygon(rectangle, {0, 255, 0}, 255);
    QCOMPARE(image.pixel(3, 3), (RGB{0, 255, 0}));
}

//=============================================================================================================

void TestBaseRasterImage::blendPixelMixesByAlpha()
{
    RasterImage image(2, 1, {100, 100, 100});
    image.blend_pixel(0, 0, {200, 0, 255}, 64);
    QCOMPARE(image.pixel(0, 0), (RGB{125, 75, 139}));
    image.blend_pixel(1, 0, {1, 2, 3}, 255);
    QCOMPARE(image.pixel(1, 0), (RGB{1, 2, 3}));
    // Outside the image and alpha 0 change nothing
    image.blend_pixel(5, 0, {1, 2, 3}, 255);
    image.blend_pixel(0, 0, {0, 0, 0}, 0);
    QCOMPARE(image.pixel(0, 0), (RGB{125, 75, 139}));
}

//=============================================================================================================

void TestBaseRasterImage::overlappingPolygonsBlendOnce()
{
    RasterImage image(10, 4, {0, 0, 0});
    const std::vector<std::vector<PointF>> polygons = {{{0, 0}, {6, 0}, {6, 4}, {0, 4}}, {{4, 0}, {10, 0}, {10, 4}, {4, 4}}};
    image.fill_polygons(polygons, {200, 100, 0}, 128);
    QCOMPARE(image.pixel(1, 1), (RGB{100, 50, 0}));
    QCOMPARE(image.pixel(5, 1), (RGB{100, 50, 0}));
    QCOMPARE(image.pixel(8, 1), (RGB{100, 50, 0}));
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
            QCOMPARE(image.pixel(x, y), (inside ? RGB{255, 255, 255} : RGB{}));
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
    QVERIFY2(std::abs(covered - area) < 0.005 * area, qPrintable(QString("%1 vs %2").arg(covered).arg(area)));
    QCOMPARE(image.pixel(25, 25), (RGB{255, 255, 255}));
    QCOMPARE(image.pixel(60, 60), RGB{});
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
    QCOMPARE(image.pixel(50, 50), (RGB{0, 200, 0}));
    QCOMPARE(image.pixel(50, 15), (RGB{0, 200, 0}));
    QCOMPARE(image.pixel(5, 5), RGB{});
}

//=============================================================================================================

void TestBaseRasterImage::textDrawsTheGlyphs()
{
    RasterImage image(20, 20);
    image.draw_text(1, 8, "1-", {255, 0, 0});
    // "1": stem in column 2 of the glyph, foot from column 1 to 3 in the last row
    QCOMPARE(image.pixel(3, 1), (RGB{255, 0, 0}));
    QCOMPARE(image.pixel(2, 7), (RGB{255, 0, 0}));
    QCOMPARE(image.pixel(4, 7), (RGB{255, 0, 0}));
    QCOMPARE(image.pixel(1, 4), RGB{});
    // "-": the middle row of the second glyph, six pixels to the right
    for (int x = 7; x < 12; ++x) {
        QCOMPARE(image.pixel(x, 4), (RGB{255, 0, 0}));
    }
    QCOMPARE(image.pixel(7, 3), RGB{});

    RasterImage scaled(20, 20);
    scaled.draw_text(0, 14, "-", {1, 2, 3}, 2);
    QCOMPARE(scaled.pixel(0, 6), (RGB{1, 2, 3}));
    QCOMPARE(scaled.pixel(9, 7), (RGB{1, 2, 3}));
    QCOMPARE(scaled.pixel(0, 5), RGB{});
}

//=============================================================================================================

void TestBaseRasterImage::savePngReportsUnwritablePaths()
{
    QTemporaryDir dir;
    const RasterImage image(4, 4, {1, 2, 3});
    const std::filesystem::path path = dir.filePath("frame.png").toStdU16String();
    QVERIFY(image.save_png(path));
    QCOMPARE(QImage(dir.filePath("frame.png")).pixel(3, 3), qRgb(1, 2, 3));
    QCOMPARE(image.save_png(dir.filePath("missing/frame.png").toStdU16String()).error().code, ErrorCode::Io);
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
    QVERIFY(bytes.find("tEXtDescription") < bytes.find("iTXtTitle"));
    QVERIFY(bytes.find("iTXtTitle") < bytes.find("IDAT"));
    const std::vector<PNGText> text = RasterImage::png_text(png);
    QCOMPARE(text.size(), std::size_t{2});
    QVERIFY((text[0] == PNGText{"Description", latin1}));
    QVERIFY((text[1] == PNGText{"Title", unicode}));

    // Another reader decodes the text and the pixels
    QImage decoded;
    QVERIFY(decoded.loadFromData(png.data(), static_cast<int>(png.size()), "PNG"));
    QCOMPARE(decoded.text("Description"), QString::fromStdString(latin1));
    QCOMPARE(decoded.text("Title"), QString::fromStdString(unicode));
    QCOMPARE(decoded.pixel(4, 2), qRgb(1, 2, 3));

    // Existing calls write no text; other data has none
    QVERIFY(RasterImage::png_text(image.encode_png()).empty());
    QVERIFY(RasterImage::png_text(std::vector<std::uint8_t>{1, 2, 3}).empty());
}

//=============================================================================================================

void TestBaseRasterImage::pngTextReadsQtWrittenChunks()
{
    // Qt compresses long values (zTXt, compressed iTXt)
    const std::string shortText = "short";
    const std::string longLatin1 = std::string(200, 'x') + " é";
    const std::string longUnicode = std::string(200, 'y') + " ≥";
    QImage qt(4, 4, QImage::Format_RGB32);
    qt.fill(Qt::white);
    qt.setText("Short", QString::fromStdString(shortText));
    qt.setText("LongLatin", QString::fromStdString(longLatin1));
    qt.setText("LongUnicode", QString::fromStdString(longUnicode));
    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("text.png"));
    QVERIFY(qt.save(path, "PNG"));
    QFile file(path);
    QVERIFY(file.open(QIODevice::ReadOnly));
    const QByteArray data = file.readAll();
    const std::vector<PNGText> text = RasterImage::png_text(std::span(reinterpret_cast<const std::uint8_t*>(data.constData()),
                                                                      static_cast<std::size_t>(data.size())));
    const auto valueOf = [&text](const std::string& keyword) {
        const auto it = std::find_if(text.begin(), text.end(), [&keyword](const PNGText& chunk) {
            return chunk.keyword == keyword;
        });
        return it == text.end() ? std::string("<missing>") : it->value;
    };
    QCOMPARE(valueOf("Short"), shortText);
    QCOMPARE(valueOf("LongLatin"), longLatin1);
    QCOMPARE(valueOf("LongUnicode"), longUnicode);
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
    QVERIFY(apng.has_value());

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
            QCOMPARE(big32(at + 8), std::uint32_t{3});
            QCOMPARE(big32(at + 12), std::uint32_t{0});
        } else if (type == "fcTL") {
            sequence.push_back(big32(at + 8));
            QCOMPARE(big32(at + 12), std::uint32_t{7});
            QCOMPARE(big32(at + 16), std::uint32_t{4});
            QCOMPARE((std::uint32_t{(*apng)[at + 28]} << 8) | (*apng)[at + 29], std::uint32_t{125});
            QCOMPARE((std::uint32_t{(*apng)[at + 30]} << 8) | (*apng)[at + 31], std::uint32_t{1000});
        } else if (type == "IDAT") {
            frameData.emplace_back(body, body + length);
        } else if (type == "fdAT") {
            sequence.push_back(big32(at + 8));
            frameData.emplace_back(body + 4, body + length);
        }
        at += 12 + length;
    }
    QCOMPARE(types, (std::vector<std::string>{"IHDR", "tEXt", "acTL", "fcTL", "IDAT", "fcTL", "fdAT", "fcTL", "fdAT", "IEND"}));
    QCOMPARE(sequence, (std::vector<std::uint32_t>{0, 1, 2, 3, 4}));

    // Every frame's data decodes to its pixels; viewers without animation show the first frame
    const Expected<RasterImage> still = RasterImage::decode_png(*apng);
    QVERIFY(still.has_value());
    QVERIFY(std::ranges::equal(still->rgb(), frames[0].rgb()));
    QImage qt;
    QVERIFY(qt.loadFromData(apng->data(), static_cast<int>(apng->size()), "PNG"));
    QCOMPARE(qt.pixel(0, 0), qRgb(200, 30, 40));
    for (std::size_t f = 0; f < frames.size(); ++f) {
        std::vector<std::uint8_t> png{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
        png.insert(png.end(), header.begin(), header.end());
        const auto length = static_cast<std::uint32_t>(frameData[f].size());
        png.insert(png.end(), {static_cast<std::uint8_t>(length >> 24), static_cast<std::uint8_t>(length >> 16), static_cast<std::uint8_t>(length >> 8), static_cast<std::uint8_t>(length)});
        png.insert(png.end(), {'I', 'D', 'A', 'T'});
        png.insert(png.end(), frameData[f].begin(), frameData[f].end());
        png.insert(png.end(), {0, 0, 0, 0, 0, 0, 0, 0, 'I', 'E', 'N', 'D', 0, 0, 0, 0});
        const Expected<RasterImage> decoded = RasterImage::decode_png(png);
        QVERIFY(decoded.has_value());
        QVERIFY(std::ranges::equal(decoded->rgb(), frames[f].rgb()));
    }

    // No frames, frames of two sizes or a delay out of range are refused
    QVERIFY(!RasterImage::encode_apng({}, 100).has_value());
    frames.emplace_back(3, 3);
    QVERIFY(!RasterImage::encode_apng(frames, 100).has_value());
    frames.pop_back();
    QVERIFY(!RasterImage::encode_apng(frames, 0).has_value());
}

//=============================================================================================================

QTEST_GUILESS_MAIN(TestBaseRasterImage)
#include "test_base_raster_image.moc"
