//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     fiff_events_io.cpp
 * @author   Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Reading and writing event files: FIFFB_MNE_EVENTS in FIFF and the text format of MNE-C.
 *
 * The (sample, prev, new) triples are written under @c FIFFB_MNE_EVENTS so
 * ``-eve.fif'' files round-trip through MNE-Python unchanged.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "fiff_events_io.h"

#include "fiff_constants.h"
#include "fiff_dir_node.h"
#include "fiff_stream.h"
#include "fiff_tag.h"
#include <mne/base/string_utils.h>
#include <mne/base/byte_stream.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <cstdint>
#include <system_error>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

using mne::ErrorCode;
using mne::Expected;
using mne::fail;

//=============================================================================================================
// DEFINE LOCAL METHODS
//=============================================================================================================

namespace
{

// Pads to |width|, right-aligned for a positive width and left-aligned for a negative one.
std::string padded(const std::string& text, int width)
{
    const std::size_t size = static_cast<std::size_t>(std::abs(width));
    if (text.size() >= size)
        return text;
    const std::string fill(size - text.size(), ' ');
    return width < 0 ? text + fill : fill + text;
}

bool isFif(const std::filesystem::path& path)
{
    return mne::utf8_from_path(path.filename()).find(".fif") != std::string::npos;
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

Expected<Events> mne::read_events(const std::filesystem::path& path)
{
    return isFif(path) ? read_events_fif(path) : read_events_ascii(path);
}

//=============================================================================================================

Expected<Events> mne::read_events_fif(const std::filesystem::path& path)
{
    auto stream = FIFFStream::open(path);
    if (!stream) {
        return std::unexpected(stream.error());
    }
    const std::vector<std::shared_ptr<FIFFDirNode>> blocks = stream->dirtree()->dir_tree_find(FIFFB_MNE_EVENTS);
    if (blocks.empty()) {
        return fail(ErrorCode::NotFound, "{} holds no events", mne::utf8_from_path(path));
    }
    for (const FIFFDirEntry& entry : blocks.front()->dir) {
        if (entry.kind != FIFF_MNE_EVENT_LIST) {
            continue;
        }
        const std::optional<FIFFTag> tag = stream->read_tag(entry.pos);
        if (!tag || (tag->type != FIFFT_INT && tag->type != FIFFT_UINT) || tag->size() == 0 || tag->size() % 12 != 0)
            return fail(ErrorCode::Format, "{}: expected complete integer event triples", mne::utf8_from_path(path));
        // Stored row by row (sample, before, after); unsigned lists are read as their bit patterns
        const auto* stored = reinterpret_cast<const int*>(tag->data());
        Matrix<int> events(tag->size() / 12, 3);
        for (std::size_t row = 0; row < events.extent(0); ++row) {
            for (std::size_t column = 0; column < 3; ++column) {
                events[row, column] = stored[3 * row + column];
            }
        }
        return Events(std::move(events));
    }
    return fail(ErrorCode::NotFound, "{} holds no event list", mne::utf8_from_path(path));
}

//=============================================================================================================

Expected<Events> mne::read_events_ascii(const std::filesystem::path& path)
{
    std::ifstream file(path);
    if (!file) {
        return fail(ErrorCode::Io, "cannot read {}", mne::utf8_from_path(path));
    }
    std::vector<std::array<int, 3>> rows;
    std::string line;
    for (int number = 1; std::getline(file, line); ++number) {
        // "sample time before after" as written by write_events_ascii, or just "sample before after"
        std::vector<std::string> fields;
        std::istringstream words(line);
        for (std::string word; words >> word;) {
            if (word.starts_with('%') || word.starts_with('#'))
                break;
            fields.push_back(word);
        }
        if (fields.empty())
            continue;
        if (fields.size() != 3 && fields.size() != 4)
            return fail(ErrorCode::Format, "{} line {}: expected sample [time] before after", mne::utf8_from_path(path), number);
        const auto sample = mne::to_int(fields.front());
        const auto time = fields.size() == 4 ? mne::to_double(fields[1]) : std::optional<double>(0);
        const auto before = mne::to_int(fields[fields.size() - 2]);
        const auto after = mne::to_int(fields.back());
        if (!sample || !time || !std::isfinite(*time) || !before || !after) {
            return fail(ErrorCode::Format, "{} line {} is not 'sample [time] before after': {}", mne::utf8_from_path(path), number, line);
        }
        rows.push_back({*sample, *before, *after});
    }
    if (file.bad())
        return fail(ErrorCode::Io, "cannot finish reading {}", mne::utf8_from_path(path));
    Matrix<int> events(rows.size(), 3);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (std::size_t column = 0; column < 3; ++column) {
            events[i, column] = rows[i][column];
        }
    }
    return Events(std::move(events));
}

//=============================================================================================================

Expected<void> mne::write_events(const std::filesystem::path& path, const Events& events, float sfreq)
{
    return isFif(path) ? write_events_fif(path, events) : write_events_ascii(path, events, sfreq);
}

//=============================================================================================================

Expected<void> mne::write_events_fif(const std::filesystem::path& path, const Events& events)
{
    if (events.events.extent(0) == 0 || events.events.extent(1) != 3 || events.events.extent(0) > static_cast<std::size_t>(std::numeric_limits<fiff_int_t>::max() / 12))
        return fail(ErrorCode::Format, "expected nonempty sample/before/after triples for {}", mne::utf8_from_path(path));
    auto stream = FIFFStream::start_file(path);
    if (!stream) {
        return fail(ErrorCode::Io, "cannot write {}", mne::utf8_from_path(path));
    }
    // FIFF stores the list row by row (sample, before, after).
    const std::size_t count = events.events.extent(0);
    std::vector<int> rows;
    rows.reserve(3 * count);
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t column = 0; column < 3; ++column) {
            rows.push_back(events.events[i, column]);
        }
    }
    stream->start_block(FIFFB_MNE_EVENTS);
    const auto start = stream->byte_stream().pos();
    stream->write_int(FIFF_MNE_EVENT_LIST, rows.data(), static_cast<fiff_int_t>(rows.size()));
    if (stream->byte_stream().pos() - start != static_cast<std::uint64_t>(FIFFTag::storage_size()) + 12ULL * count)
        return fail(ErrorCode::Io, "incomplete event list in {}", mne::utf8_from_path(path));
    stream->end_block(FIFFB_MNE_EVENTS);
    stream->end_file();
    stream->close();
    std::error_code ec;
    if (std::filesystem::file_size(path, ec) != stream->byte_stream().pos() || ec)
        return fail(ErrorCode::Io, "cannot finish writing {}", mne::utf8_from_path(path));
    return {};
}

//=============================================================================================================

Expected<void> mne::write_events_ascii(const std::filesystem::path& path, const Events& events, float sfreq)
{
    if ((events.events.extent(0) > 0 && events.events.extent(1) != 3) || sfreq < 0 || !std::isfinite(sfreq))
        return fail(ErrorCode::Format, "expected sample/before/after triples and a finite nonnegative sampling frequency for {}", mne::utf8_from_path(path));
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        return fail(ErrorCode::Io, "cannot write {}", mne::utf8_from_path(path));
    }
    const Matrix<int>& list = events.events;
    for (std::size_t k = 0; k < list.extent(0); ++k) {
        const int sample = list[k, 0];
        const int before = list[k, 1];
        const int after = list[k, 2];
        const float time = sfreq > 0.0f ? static_cast<float>(sample) / sfreq : 0.0f;
        char digits[64];
        const auto result = std::to_chars(digits, digits + sizeof(digits), static_cast<double>(time), std::chars_format::fixed, 3);
        out << padded(std::to_string(sample), 6) << ' '
            << padded(std::string(digits, result.ptr), -10) << ' '
            << padded(std::to_string(before), 3) << ' '
            << padded(std::to_string(after), 3) << '\n';
    }
    if (!out.flush()) {
        return fail(ErrorCode::Io, "cannot write {}", mne::utf8_from_path(path));
    }
    return {};
}
