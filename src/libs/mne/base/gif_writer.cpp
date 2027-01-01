//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     gif_writer.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    Definition of the GIFWriter class: colour reduction by median cut and LZW compression.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "gif_writer.h"
#include "raster_image.h"
#include "string_utils.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{

constexpr std::size_t kColours = 256;

using Bytes = std::vector<std::uint8_t>;
using Colour = std::array<std::uint8_t, 3>;

/** A colour of the frame and how many pixels have it. */
struct Counted
{
    Colour colour{};
    std::size_t pixels = 0;
};

/** The colours of a frame as indices into at most 256 of them. */
struct Indexed
{
    std::vector<Colour> palette;
    Bytes pixels;
};

std::uint32_t key_of(const Colour& colour)
{
    return (std::uint32_t{colour[0]} << 16U) | (std::uint32_t{colour[1]} << 8U) | std::uint32_t{colour[2]};
}

/** The range of a box of colours along its longest channel, and that channel. */
std::pair<int, std::size_t> longest_side(std::span<const Counted> box)
{
    std::pair<int, std::size_t> longest{-1, 0};
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const auto [low, high] = std::ranges::minmax(box, {}, [channel](const Counted& c) { return c.colour[channel]; });
        longest = std::max(longest, {high.colour[channel] - low.colour[channel], channel}, [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    return longest;
}

/** The mean colour of a box, each colour as often as it occurs. */
Colour mean_of(std::span<const Counted> box)
{
    std::array<std::uint64_t, 3> sum{};
    std::uint64_t pixels = 0;
    for (const Counted& c : box) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            sum[channel] += std::uint64_t{c.colour[channel]} * c.pixels;
        }
        pixels += c.pixels;
    }
    return {static_cast<std::uint8_t>((sum[0] + pixels / 2) / pixels), static_cast<std::uint8_t>((sum[1] + pixels / 2) / pixels), static_cast<std::uint8_t>((sum[2] + pixels / 2) / pixels)};
}

/** At most 256 colours for a frame: its own if they suffice, otherwise the means of boxes cut at their medians. */
std::vector<Colour> palette_of(std::vector<Counted>& colours)
{
    std::vector<Colour> palette;
    if (colours.size() <= kColours) {
        for (const Counted& c : colours) {
            palette.push_back(c.colour);
        }
        return palette;
    }
    std::vector<std::span<Counted>> boxes{colours};
    while (boxes.size() < kColours) {
        // The box with the largest error is cut: its longest side, weighted by the root of its pixels
        std::size_t worst = 0;
        double largest = 0.0;
        for (std::size_t b = 0; b < boxes.size(); ++b) {
            if (boxes[b].size() < 2) {
                continue;
            }
            double pixels = 0.0;
            for (const Counted& c : boxes[b]) {
                pixels += static_cast<double>(c.pixels);
            }
            const double error = longest_side(boxes[b]).first * std::sqrt(pixels);
            if (error > largest) {
                largest = error;
                worst = b;
            }
        }
        if (largest <= 0.0) {
            break;
        }
        const std::span<Counted> box = boxes[worst];
        const std::size_t channel = longest_side(box).second;
        std::ranges::sort(box, {}, [channel](const Counted& c) { return std::pair(c.colour[channel], key_of(c.colour)); });
        std::size_t total = 0;
        for (const Counted& c : box) {
            total += c.pixels;
        }
        std::size_t below = 0;
        std::size_t cut = 0;
        while (cut + 1 < box.size() && (cut == 0 || 2 * below < total)) {
            below += box[cut++].pixels;
        }
        boxes[worst] = box.first(cut);
        boxes.push_back(box.subspan(cut));
    }
    for (const std::span<Counted> box : boxes) {
        palette.push_back(mean_of(box));
    }
    return palette;
}

Indexed reduce(const RasterImage& frame)
{
    const auto rgb = frame.rgb();
    std::unordered_map<std::uint32_t, std::size_t> counts;
    for (std::size_t i = 0; i + 2 < rgb.size(); i += 3) {
        ++counts[key_of({rgb[i], rgb[i + 1], rgb[i + 2]})];
    }
    std::vector<Counted> colours;
    colours.reserve(counts.size());
    for (const auto& [key, pixels] : counts) {
        colours.push_back({{static_cast<std::uint8_t>(key >> 16U), static_cast<std::uint8_t>(key >> 8U), static_cast<std::uint8_t>(key)}, pixels});
    }
    // The order of a hash table differs between standard libraries; the file must not
    std::ranges::sort(colours, {}, [](const Counted& c) { return key_of(c.colour); });

    Indexed indexed;
    indexed.palette = palette_of(colours);
    std::unordered_map<std::uint32_t, std::uint8_t> nearest;
    nearest.reserve(colours.size());
    for (const Counted& c : colours) {
        int best = std::numeric_limits<int>::max();
        std::size_t index = 0;
        for (std::size_t p = 0; p < indexed.palette.size() && best > 0; ++p) {
            int distance = 0;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const int d = int{c.colour[channel]} - int{indexed.palette[p][channel]};
                distance += d * d;
            }
            if (distance < best) {
                best = distance;
                index = p;
            }
        }
        nearest[key_of(c.colour)] = static_cast<std::uint8_t>(index);
    }
    indexed.pixels.reserve(rgb.size() / 3);
    for (std::size_t i = 0; i + 2 < rgb.size(); i += 3) {
        indexed.pixels.push_back(nearest[key_of({rgb[i], rgb[i + 1], rgb[i + 2]})]);
    }
    return indexed;
}

/** The pixels of a frame as GIF stores them: variable-length LZW codes in blocks of at most 255 bytes. */
Bytes compress(const Bytes& pixels, int bits)
{
    constexpr int kMaximum = 4096;
    const int clear = 1 << bits;
    Bytes packed;
    std::uint32_t pending = 0;
    int pendingBits = 0;
    int codeBits = bits + 1;
    const auto put = [&](int code) {
        pending |= static_cast<std::uint32_t>(code) << static_cast<unsigned>(pendingBits);
        pendingBits += codeBits;
        while (pendingBits >= 8) {
            packed.push_back(static_cast<std::uint8_t>(pending));
            pending >>= 8U;
            pendingBits -= 8;
        }
    };
    // next[code * 256 + pixel] is the code of that string followed by that pixel, 0 while there is none
    std::vector<std::uint16_t> next(static_cast<std::size_t>(kMaximum) * kColours, 0);
    int free = clear + 2;
    put(clear);
    int current = pixels.front();
    for (std::size_t i = 1; i < pixels.size(); ++i) {
        std::uint16_t& extended = next[static_cast<std::size_t>(current) * kColours + pixels[i]];
        if (extended != 0) {
            current = extended;
            continue;
        }
        put(current);
        if (free < kMaximum) {
            extended = static_cast<std::uint16_t>(free);
            if (free == 1 << codeBits) {
                ++codeBits;
            }
            ++free;
        } else {
            put(clear);
            std::ranges::fill(next, std::uint16_t{0});
            free = clear + 2;
            codeBits = bits + 1;
        }
        current = pixels[i];
    }
    put(current);
    put(clear + 1); // end
    if (pendingBits > 0) {
        packed.push_back(static_cast<std::uint8_t>(pending));
    }

    Bytes blocks{static_cast<std::uint8_t>(bits)};
    for (std::size_t at = 0; at < packed.size(); at += 255) {
        const std::size_t size = std::min<std::size_t>(255, packed.size() - at);
        blocks.push_back(static_cast<std::uint8_t>(size));
        blocks.insert(blocks.end(), packed.begin() + static_cast<std::ptrdiff_t>(at), packed.begin() + static_cast<std::ptrdiff_t>(at + size));
    }
    blocks.push_back(0);
    return blocks;
}

void append16(Bytes& bytes, int value)
{
    bytes.push_back(static_cast<std::uint8_t>(value & 0xFF));
    bytes.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFF));
}

void write(std::ofstream& stream, const Bytes& bytes)
{
    stream.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Expected<GIFWriter> GIFWriter::create(const std::filesystem::path& path, int width, int height, int delay_ms, std::string_view comment)
{
    if (width < 1 || width > 65535 || height < 1 || height > 65535) {
        return fail(ErrorCode::InvalidArgument, "a GIF has 1 to 65535 pixels along each side, not {} x {}", width, height);
    }
    if (delay_ms < 20 || delay_ms > 655350) {
        return fail(ErrorCode::InvalidArgument, "a frame of a GIF is shown for 20 to 655350 ms, not {}", delay_ms);
    }
    GIFWriter writer;
    writer.m_path = path;
    writer.m_width = width;
    writer.m_height = height;
    writer.m_delay = (delay_ms + 5) / 10;
    auto part = path;
    part += ".part";
    writer.m_stream.open(part, std::ios::binary | std::ios::trunc);
    if (!writer.m_stream) {
        return fail(ErrorCode::Io, "cannot write {}", utf8_from_path(part));
    }
    writer.m_part = part;

    Bytes header{'G', 'I', 'F', '8', '9', 'a'};
    append16(header, width);
    append16(header, height);
    header.insert(header.end(), {0x70, 0, 0}); // 8 bits per channel, no common palette
    // Play it again and again
    header.insert(header.end(), {0x21, 0xFF, 11, 'N', 'E', 'T', 'S', 'C', 'A', 'P', 'E', '2', '.', '0', 3, 1, 0, 0, 0});
    if (!comment.empty()) {
        header.insert(header.end(), {0x21, 0xFE});
        for (std::size_t at = 0; at < comment.size(); at += 255) {
            const std::string_view block = comment.substr(at, 255);
            header.push_back(static_cast<std::uint8_t>(block.size()));
            header.insert(header.end(), block.begin(), block.end());
        }
        header.push_back(0);
    }
    write(writer.m_stream, header);
    return writer;
}

//=============================================================================================================

GIFWriter::GIFWriter(GIFWriter&& other) noexcept
: m_path(std::move(other.m_path))
, m_part(std::exchange(other.m_part, {}))
, m_stream(std::move(other.m_stream))
, m_width(other.m_width)
, m_height(other.m_height)
, m_delay(other.m_delay)
, m_frames(other.m_frames)
{
}

//=============================================================================================================

GIFWriter::~GIFWriter()
{
    if (!m_part.empty()) {
        m_stream.close();
        std::error_code ignored;
        std::filesystem::remove(m_part, ignored);
    }
}

//=============================================================================================================

Expected<void> GIFWriter::add(const RasterImage& frame)
{
    if (frame.width() != m_width || frame.height() != m_height) {
        return fail(ErrorCode::InvalidArgument, "a frame of {} x {} pixels does not fit the animation of {} x {}", frame.width(), frame.height(), m_width, m_height);
    }
    const Indexed indexed = reduce(frame);
    int bits = 2; // the smallest code size GIF allows
    while ((std::size_t{1} << static_cast<unsigned>(bits)) < indexed.palette.size()) {
        ++bits;
    }
    Bytes bytes{0x21, 0xF9, 4, 0x04}; // the frame stays until the next one covers it
    append16(bytes, m_delay);
    bytes.insert(bytes.end(), {0, 0, 0x2C, 0, 0, 0, 0});
    append16(bytes, m_width);
    append16(bytes, m_height);
    bytes.push_back(static_cast<std::uint8_t>(0x80 | (bits - 1))); // a palette of its own
    for (std::size_t c = 0; c < std::size_t{1} << static_cast<unsigned>(bits); ++c) {
        const Colour colour = c < indexed.palette.size() ? indexed.palette[c] : Colour{};
        bytes.insert(bytes.end(), colour.begin(), colour.end());
    }
    write(m_stream, bytes);
    write(m_stream, compress(indexed.pixels, bits));
    if (!m_stream) {
        return fail(ErrorCode::Io, "cannot write frame {} of {}", m_frames + 1, utf8_from_path(m_path));
    }
    ++m_frames;
    return {};
}

//=============================================================================================================

Expected<void> GIFWriter::finish()
{
    if (m_frames == 0 || m_part.empty()) {
        return fail(ErrorCode::InvalidArgument, "an animation needs at least one frame");
    }
    m_stream.put(0x3B);
    m_stream.close();
    std::error_code error;
    if (m_stream) {
        std::filesystem::rename(m_part, m_path, error);
    }
    if (!m_stream || error) {
        return fail(ErrorCode::Io, "cannot complete {}", utf8_from_path(m_path));
    }
    m_part.clear();
    return {};
}
