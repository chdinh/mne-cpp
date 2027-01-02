//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     fiff_raw_io.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Reading and writing raw data in FIFF files: read_raw_fif(), write_raw_fif() and FIFFRawSource.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "fiff_raw_io.h"

#include "fiff_dir_node.h"
#include "fiff_raw_directory_p.h"
#include "fiff_constants.h"
#include "fiff_stream.h"
#include "fiff_tag.h"
#include "fiff_tag_values_p.h"
#include <mne/base/byte_stream.h>
#include <mne/base/log.h>
#include <mne/base/string_utils.h>
#include <mne/core/annotations.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <format>
#include <functional>
#include <limits>
#include <numeric>
#include <utility>
#include <memory>
#include <optional>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE LOCAL METHODS
//=============================================================================================================

namespace
{

//=============================================================================================================
/**
 * The annotations of a raw FIFF file as mne.io.read_raw_fif sets them (Raw.set_annotations): onsets in acquisition
 * time (the first sample at first_samp / sfreq), moved from the time origin of the annotations to the measurement
 * date and cropped to the data; a file without a measurement date stores them in acquisition time already.
 */
mne::Annotations annotations_of_raw(FIFFStream& stream, const Raw& raw)
{
    mne::Annotations stored;
    fiff_int_t origTime[2] = {-1, 0};
    if (!stream.read_annotations(stream.dirtree(), stored, origTime) || stored.empty()) {
        return {};
    }
    const double sfreq = static_cast<double>(raw.info.sfreq);
    const double firstTime = static_cast<double>(raw.first_samp) / sfreq;
    const double end = static_cast<double>(raw.last_samp - raw.first_samp) / sfreq + 1.0 / sfreq;
    // mne's DATE_NONE marks a recording without measurement date
    const bool measDate = !(raw.info.meas_date[0] == 0 && raw.info.meas_date[1] == 2147483647);
    double shift = 0.0;
    if (measDate && origTime[0] != -1) {
        shift = static_cast<double>(raw.info.meas_date[0] - origTime[0]) + 1e-6 * static_cast<double>(raw.info.meas_date[1] - origTime[1]);
    } else if (measDate) {
        // Without their own time origin the onsets count from the first sample
        shift = -firstTime;
    }
    mne::Annotations moved;
    for (mne::Annotation annotation : stored) {
        annotation.onset -= shift;
        moved.push_back(std::move(annotation));
    }
    return moved.crop(firstTime, firstTime + end);
}

} // namespace

//=============================================================================================================

mne::Expected<mne::detail::FIFFRawDirectory> mne::detail::read_raw_directory(FIFFStream& stream, Info& info, bool allowMaxShield)
{
    const std::string name = stream.stream_name();
    if (!stream.open()) {
        return fail(ErrorCode::Io, "cannot open {}", name);
    }
    if (stream.dirtree()->dir_tree_find(FIFFB_MEAS).empty()) {
        return fail(ErrorCode::NotFound, "no measurement in {}", name);
    }
    FIFFRawDirectory index;
    std::shared_ptr<FIFFDirNode> meas;
    if (!stream.read_meas_info(stream.dirtree(), info, meas)) {
        return fail(ErrorCode::Format, "cannot read the measurement info of {}", name);
    }

    // The block of interest, as mne.io.read_raw_fif looks for it
    std::vector<std::shared_ptr<FIFFDirNode>> blocks = meas->dir_tree_find(FIFFB_RAW_DATA);
    if (blocks.empty()) {
        blocks = meas->dir_tree_find(FIFFB_CONTINUOUS_DATA);
    }
    if (blocks.empty()) {
        blocks = meas->dir_tree_find(FIFFB_SMSH_RAW_DATA);
        if (blocks.empty()) {
            return fail(ErrorCode::NotFound, "no raw data in {}", name);
        }
        if (!allowMaxShield) {
            return fail(ErrorCode::Format, "{} holds raw Internal Active Shielding data, which must be processed with MaxFilter first", name);
        }
    }
    const std::vector<FIFFDirEntry>& dir = blocks.front()->dir;
    // An empty directory or no channels would leave no buffer to index and no sample count to derive
    if (dir.empty()) {
        return fail(ErrorCode::Format, "the raw data block of {} is empty", name);
    }
    if (info.nchan <= 0) {
        return fail(ErrorCode::Format, "the measurement info of {} reports {} channels", name, info.nchan);
    }
    const auto readInt = [&stream](const FIFFDirEntry& entry) {
        return fiff_int_of(stream.read_tag(entry.pos));
    };

    std::size_t first = 0;
    fiff_int_t firstSkip = 0;
    if (dir[first].kind == FIFF_FIRST_SAMPLE) {
        const std::optional<fiff_int_t> value = readInt(dir[first++]);
        if (!value) {
            return fail(ErrorCode::Format, "cannot read the first sample of {}", name);
        }
        index.firstSample = *value;
    }
    // An initial skip can only be applied once the buffer size is known
    if (first < dir.size() && dir[first].kind == FIFF_DATA_SKIP) {
        const std::optional<fiff_int_t> value = readInt(dir[first++]);
        if (!value || *value < 0) {
            return fail(ErrorCode::Format, "cannot read the initial skip of {}", name);
        }
        firstSkip = *value;
    }

    std::int64_t nextSample = index.firstSample;
    fiff_int_t nskip = 0;
    for (std::size_t k = first; k < dir.size(); ++k) {
        const FIFFDirEntry& ent = dir[k];
        if (ent.kind == FIFF_DATA_SKIP) {
            const std::optional<fiff_int_t> value = readInt(ent);
            if (!value || *value < 0) {
                return fail(ErrorCode::Format, "cannot read a skip of {}", name);
            }
            nskip = *value;
            continue;
        }
        if (ent.kind != FIFF_DATA_BUFFER) {
            continue;
        }
        fiff_int_t bytesPerValue = 0;
        switch (ent.type) {
            case FIFFT_DAU_PACK16:
            case FIFFT_SHORT:
                bytesPerValue = 2;
                break;
            case FIFFT_FLOAT:
            case FIFFT_INT:
                bytesPerValue = 4;
                break;
            case FIFFT_DOUBLE:
                bytesPerValue = 8;
                break;
            default:
                return fail(ErrorCode::Format, "{} has data buffers of type {}, which cannot be read", name, ent.type);
        }
        const std::int64_t frameBytes = static_cast<std::int64_t>(bytesPerValue) * info.nchan;
        if (ent.size <= 0 || ent.size % frameBytes != 0) {
            return fail(ErrorCode::Format, "raw buffer at {} in {} has {} bytes, expected whole frames of {} bytes", ent.pos, name, ent.size, frameBytes);
        }
        const std::int64_t nsamp = ent.size / frameBytes;
        // Check the inclusive endpoints before narrowing; even a small file can skip many buffers.
        const std::int64_t start = nextSample + firstSkip * nsamp;
        const std::int64_t dataStart = start + nskip * nsamp;
        const std::int64_t last = dataStart + nsamp - 1;
        constexpr auto maxSample = std::numeric_limits<fiff_int_t>::max();
        if (last > maxSample || last - (firstSkip > 0 ? start : index.firstSample) >= maxSample) {
            return fail(ErrorCode::Format, "raw sample range in {} exceeds the FIFF sample index range", name);
        }
        if (firstSkip > 0) {
            index.firstSample = static_cast<fiff_int_t>(start);
            firstSkip = 0;
        }
        if (nskip > 0) {
            // A skip has the default entry (kind -1); readers fill it with zeros
            index.buffers.push_back({FIFFDirEntry{}, static_cast<fiff_int_t>(start), static_cast<fiff_int_t>(dataStart - 1), static_cast<fiff_int_t>(nskip * nsamp)});
            nskip = 0;
        }
        index.buffers.push_back({ent, static_cast<fiff_int_t>(dataStart), static_cast<fiff_int_t>(last), static_cast<fiff_int_t>(nsamp)});
        nextSample = last + 1;
    }
    if (nextSample <= std::numeric_limits<fiff_int_t>::min()) {
        return fail(ErrorCode::Format, "invalid last sample in {}", name);
    }
    index.lastSample = static_cast<fiff_int_t>(nextSample - 1);
    info.filename = name;
    return index;
}

//=============================================================================================================

namespace
{

mne::Expected<Raw> readRawFif(std::unique_ptr<FIFFStream> stream, bool allow_maxshield)
{
    Raw data;
    Info& info = data.info;
    auto index = mne::detail::read_raw_directory(*stream, info, allow_maxshield);
    if (!index) {
        return std::unexpected(index.error());
    }
    auto source = std::make_unique<FIFFRawSource>();
    source->rawdir = std::move(index->buffers);
    data.first_samp = index->firstSample;
    data.last_samp = index->lastSample;
    data.cals.resize(info.nchan);
    for (fiff_int_t k = 0; k < info.nchan; ++k) {
        data.cals[k] = static_cast<double>(info.chs[k].range) * info.chs[k].cal;
    }
    data.annotations = annotations_of_raw(*stream, data);
    source->file = std::move(stream);
    source->file->close();
    data.source = std::move(source);

    mne::Log::info("\tRange : {} ... {}  =  {:9.3f} ... {:9.3f} secs", data.first_samp, data.last_samp, static_cast<double>(data.first_samp) / data.info.sfreq, static_cast<double>(data.last_samp) / data.info.sfreq);
    return data;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

namespace
{

/** The gains from the stored values of all channels to the rows wanted, by channel and without the zeros. */
struct StoredGains
{
    struct Gain
    {
        std::size_t row;
        double value;
    };

    StoredGains(const Matrix<double>& op, std::span<const double> cals)
    {
        for (std::size_t channel = 0; channel < op.extent(1); ++channel) {
            for (std::size_t row = 0; row < op.extent(0); ++row) {
                if (const double gain = op[row, channel] * cals[channel]; gain != 0.0) {
                    gains.push_back({row, gain});
                }
            }
            ends.push_back(gains.size());
        }
    }

    std::vector<Gain> gains;
    std::vector<std::size_t> ends; /**< Where the gains of each channel end. */
};

/** Calibrated samples of the channels @p picks. */
template<typename T>
void read_picks(const T* stored, std::size_t channels, std::span<const int> picks, std::span<const double> cals, MatrixView<double> out)
{
    for (std::size_t sample = 0; sample < out.extent(1); ++sample, stored += channels) {
        double* const target = &out[0, sample];
        for (std::size_t row = 0; row < picks.size(); ++row) {
            const auto channel = static_cast<std::size_t>(picks[row]);
            target[row] = cals[channel] * static_cast<double>(stored[channel]);
        }
    }
}

/** Samples of all channels combined by the gains. */
template<typename T>
void read_combined(const T* stored, std::size_t channels, const StoredGains& gains, MatrixView<double> out)
{
    for (std::size_t sample = 0; sample < out.extent(1); ++sample, stored += channels) {
        const auto target = column(out, sample);
        std::ranges::fill(target, 0.0);
        std::size_t k = 0;
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const auto value = static_cast<double>(stored[channel]);
            for (; k < gains.ends[channel]; ++k) {
                target[gains.gains[k].row] += gains.gains[k].value * value;
            }
        }
    }
}

/** Opens a file for one read if it is closed, and leaves it as it was. */
class OpenForRead
{
public:
    explicit OpenForRead(FIFFStream& stream)
    : m_stream(stream)
    , m_closes(!stream.is_open())
    , m_ok(!m_closes || stream.reopen())
    {
    }
    OpenForRead(const OpenForRead&) = delete;
    OpenForRead& operator=(const OpenForRead&) = delete;
    ~OpenForRead()
    {
        if (m_closes && m_ok) {
            m_stream.close();
        }
    }
    explicit operator bool() const
    {
        return m_ok;
    }

private:
    FIFFStream& m_stream;
    bool m_closes;
    bool m_ok;
};

} // namespace

//=============================================================================================================

bool FIFFRawSource::read_segment(const Raw& raw, Matrix<double>& data, std::vector<double>& times, std::int32_t from, std::int32_t to, std::span<const int> sel) const
{
    from = from == -1 ? raw.first_samp : std::max(from, raw.first_samp);
    to = to == -1 ? raw.last_samp : std::min(to, raw.last_samp);
    if (from > to) {
        mne::Log::warning("No data in this range");
        return false;
    }
    const auto channels = static_cast<std::size_t>(raw.info.nchan);
    if (raw.cals.size() != channels || std::ranges::any_of(sel, [&](int channel) { return channel < 0 || std::cmp_greater_equal(channel, channels); })) {
        mne::Log::warning("The calibrations or the selected channels do not fit the {} channels of {}", channels, raw.info.filename);
        return false;
    }

    std::vector<int> picks(sel.begin(), sel.end());
    if (picks.empty()) {
        picks.resize(channels);
        std::ranges::iota(picks, 0);
    }
    const Matrix<double> op = raw.read_operator(sel);
    const StoredGains gains(op, raw.cals);

    const OpenForRead open(*this->file);
    if (!open) {
        mne::Log::warning("Cannot open file {}", raw.info.filename);
        return false;
    }
    const auto samples = static_cast<std::size_t>(static_cast<std::int64_t>(to) - from + 1);
    data = Matrix<double>(picks.size(), samples);
    std::size_t done = 0;
    // A window near the end of a long recording should not traverse all preceding buffers.
    for (auto buffer = std::ranges::lower_bound(rawdir, from, {}, &FIFFRawDir::last); buffer != rawdir.end() && buffer->first <= to; ++buffer) {
        // Intersect the inclusive sample ranges before subtracting the buffer origin.
        const auto first = static_cast<std::size_t>(std::max(from, buffer->first) - buffer->first);
        const auto count = static_cast<std::size_t>(std::min(to, buffer->last) - buffer->first) - first + 1;
        const MatrixView<double> out = columns(data, done, count);
        done += count;
        if (buffer->ent.kind == -1) {
            // A skip can span many buffers; zero only the requested samples.
            std::fill_n(out.data_handle(), out.size(), 0.0);
            continue;
        }
        const auto tag = this->file->read_tag(buffer->ent.pos);
        if (!tag || tag->kind != FIFF_DATA_BUFFER || tag->type != buffer->ent.type || tag->size() != static_cast<std::size_t>(buffer->ent.size)) {
            mne::Log::warning("[FIFFRawSource::read_segment] Missing or changed data buffer at {} in {}", buffer->ent.pos, raw.info.filename);
            return false;
        }
        const auto read = [&](const auto* stored) {
            stored += first * channels;
            if (op.size() == 0) {
                read_picks(stored, channels, picks, raw.cals, out);
            } else {
                read_combined(stored, channels, gains, out);
            }
        };
        switch (tag->type) {
            case FIFFT_DAU_PACK16:
                read(tag->to_dau_pack16());
                break;
            case FIFFT_SHORT:
                read(tag->to_short());
                break;
            case FIFFT_INT:
                read(tag->to_int());
                break;
            case FIFFT_FLOAT:
                read(tag->to_float());
                break;
            case FIFFT_DOUBLE:
                read(tag->to_double());
                break;
            default:
                mne::Log::warning("Data buffers of type {} cannot be read", tag->type);
                return false;
        }
    }
    if (done != samples) {
        mne::Log::warning("{} holds only {} of the {} samples from {} on", raw.info.filename, done, samples, from);
        return false;
    }

    times = raw.sample_times(from, samples);
    return true;
}

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

mne::Expected<Raw> mne::read_raw_fif(const std::filesystem::path& path, bool allow_maxshield)
{
    auto bytes = mne::FileByteStream::open(path, mne::FileByteStream::Mode::Read);
    if (!bytes) {
        return mne::fail(mne::ErrorCode::Io, "cannot open {}", mne::utf8_from_path(path));
    }
    return readRawFif(std::make_unique<FIFFStream>(std::move(bytes), mne::utf8_from_path(path)), allow_maxshield);
}

//=============================================================================================================

mne::Expected<Raw> mne::read_raw_fif(std::unique_ptr<mne::ByteStream> bytes, bool allow_maxshield)
{
    if (!bytes) {
        return mne::fail(mne::ErrorCode::Io, "no raw data bytes");
    }
    return readRawFif(std::make_unique<FIFFStream>(std::move(bytes)), allow_maxshield);
}

//=============================================================================================================

FIFFRawSource* mne::fiff_raw_source(Raw& raw)
{
    return dynamic_cast<FIFFRawSource*>(raw.source.get());
}

//=============================================================================================================

const FIFFRawSource* mne::fiff_raw_source(const Raw& raw)
{
    return dynamic_cast<const FIFFRawSource*>(raw.source.get());
}

//=============================================================================================================

namespace
{

/** Preserve the on-disk precision of the selected buffers. A transformed integer signal may have fractional samples. */
fiff_int_t output_sample_type(const FIFFRawSource* source, int first, int last, bool unmodified)
{
    if (!source) {
        return FIFFT_FLOAT;
    }
    bool integer = false;
    bool single = false;
    for (const auto& block : source->rawdir) {
        if (block.last < first || block.first > last || block.ent.kind != FIFF_DATA_BUFFER) {
            continue;
        }
        if (block.ent.type == FIFFT_DOUBLE) {
            return FIFFT_DOUBLE;
        }
        if (block.ent.type == FIFFT_INT) {
            integer = true;
        } else {
            single = true;
        }
    }
    if (!integer) {
        return FIFFT_FLOAT;
    }
    return unmodified && !single ? FIFFT_INT : FIFFT_DOUBLE;
}

/** Whether stored values can be divided by it. */
bool usable_calibration(double cal)
{
    return std::isfinite(cal) && cal != 0.0;
}

/** Write raw channel counts without narrowing 32-bit trigger labels or double measurements to float. */
bool write_wide_buffer(FIFFStream& stream, const Matrix<double>& data, fiff_int_t type, std::vector<fiff_int_t>& integers)
{
    const int width = type == FIFFT_INT ? 4 : 8;
    if (std::cmp_greater(data.size(), std::numeric_limits<fiff_int_t>::max() / width)) {
        return false;
    }
    const auto count = static_cast<fiff_int_t>(data.size());
    const auto start = stream.byte_stream().pos();
    if (type == FIFFT_INT) {
        integers.resize(static_cast<std::size_t>(count));
        for (fiff_int_t i = 0; i < count; ++i) {
            const double value = data.data_handle()[i];
            if (!std::isfinite(value) || value < std::numeric_limits<fiff_int_t>::min() || value > std::numeric_limits<fiff_int_t>::max() || value != std::trunc(value)) {
                return false;
            }
            integers[static_cast<std::size_t>(i)] = static_cast<fiff_int_t>(value);
        }
        stream.write_int(FIFF_DATA_BUFFER, integers.data(), count);
    } else {
        stream.write_double(FIFF_DATA_BUFFER, data.data_handle(), count);
    }
    return stream.byte_stream().pos() - start == static_cast<std::uint64_t>(FIFFTag::storage_size()) + static_cast<std::uint64_t>(width * count);
}

} // namespace

//=============================================================================================================

bool mne::write_raw_fif(const std::filesystem::path& path,
                        const Raw& raw,
                        std::span<const int> picks,
                        int decim,
                        int from,
                        int to)
{
    if (decim < 1 || from < -1 || to < -1 || (picks.size() && (std::ranges::min(picks) < 0 || std::ranges::max(picks) >= raw.info.nchan))) {
        mne::Log::warning("[write_raw_fif] Invalid decimation, sample index or channel selection.");
        return false;
    }

    int firstSamp = (from >= 0) ? from : raw.first_samp;
    int lastSamp = (to >= 0) ? to : raw.last_samp;

    if (firstSamp > lastSamp || firstSamp < raw.first_samp || lastSamp > raw.last_samp) {
        mne::Log::warning("[write_raw_fif] Invalid sample range.");
        return false;
    }

    const auto* source = fiff_raw_source(raw);
    if (!raw.source || raw.info.nchan <= 0 || raw.info.chs.size() != static_cast<std::size_t>(raw.info.nchan) ||
        (source && (!source->file || raw.cals.size() != raw.info.chs.size()))) {
        mne::Log::warning("[write_raw_fif] Missing source, channels or calibrations.");
        return false;
    }
    // A lazy reader may reopen the input for every buffer. Opening an alias as
    // output would truncate the recording before the first read.
    const std::string name = source ? source->file->stream_name() : raw.info.filename;
    std::error_code fileError;
    if (!name.empty() && std::filesystem::equivalent(path, path_from_utf8(name), fileError)) {
        mne::Log::warning("[write_raw_fif] Choose an output distinct from the recording {}.", name);
        return false;
    }
    bool unmodified = source && !raw.proj.size() && raw.comp.kind == -1;
    for (int i = 0; unmodified && i < raw.info.nchan; ++i) {
        const auto& ch = raw.info.chs[static_cast<std::size_t>(i)];
        unmodified = raw.cals[i] == static_cast<double>(ch.range) * ch.cal;
    }
    const auto type = output_sample_type(source, firstSamp, lastSamp, unmodified);
    const bool stored = unmodified && type != FIFFT_FLOAT;
    // Keep on-disk counts for unmodified wide buffers. Unit calibration in the
    // reader avoids multiplying and then dividing by inexact SI scale factors.
    // start_writing_raw picks the channels itself; picking info here would apply picks twice.
    Raw storage;
    storage.info = raw.info;
    Info& outInfo = storage.info;
    if (stored) {
        storage.first_samp = raw.first_samp;
        storage.last_samp = raw.last_samp;
        storage.cals.assign(raw.info.chs.size(), 1.0);
    }

    // Adjust sampling frequency for decimation
    if (decim > 1) {
        outInfo.sfreq = raw.info.sfreq / static_cast<float>(decim);
    }

    // Use the standard start_writing_raw pipeline
    std::vector<double> calsOut;
    auto pStream = FIFFStream::start_writing_raw(path, outInfo, calsOut, picks, type == FIFFT_FLOAT, type);
    if (!pStream || !std::ranges::all_of(calsOut, usable_calibration)) {
        mne::Log::warning("[write_raw_fif] Cannot start writing raw file.");
        return false;
    }

    // Without this the copy restarts at sample 0 instead of at its position in the recording.
    int firstOut = firstSamp / decim;
    pStream->write_int(FIFF_FIRST_SAMPLE, &firstOut);

    // Bound the input buffer independently of decimation. Iterate over kept samples in
    // 64 bits, including the final sample of a recording near the signed FIFF index limit.
    const std::int64_t total = 1 + (static_cast<std::int64_t>(lastSamp) - firstSamp) / decim;
    const std::int64_t blockSize = std::max(1, 2000 / decim);
    Matrix<double> segData;
    std::vector<double> segTimes;
    std::vector<fiff_int_t> integers;
    for (std::int64_t first = 0; first < total; first += blockSize) {
        const auto count = static_cast<int>(std::min(blockSize, total - first));
        const int samp = static_cast<int>(firstSamp + first * decim);
        const int last = samp + (count - 1) * decim;
        const bool read = stored ? source->read_segment(storage, segData, segTimes, samp, last, picks) : raw.read_raw_segment(segData, segTimes, samp, last, picks);
        if (!read) {
            mne::Log::warning("[write_raw_fif] Error reading data at sample {}", samp);
            return false;
        }
        if (decim > 1) {
            Matrix<double> kept(segData.extent(0), static_cast<std::size_t>(count));
            for (std::size_t i = 0; i < kept.extent(1); ++i) {
                std::ranges::copy(column(segData, i * static_cast<std::size_t>(decim)), column(kept, i).begin());
            }
            segData = std::move(kept);
        }
        if (type == FIFFT_DOUBLE && !stored) {
            for (std::size_t i = 0; i < segData.extent(1); ++i) {
                std::ranges::transform(column(segData, i), calsOut, column(segData, i).begin(), std::divides{});
            }
        }
        const bool written = type == FIFFT_FLOAT ? pStream->write_raw_buffer(segData.view(), calsOut) : write_wide_buffer(*pStream, segData, type, integers);
        if (!written) {
            mne::Log::warning("[write_raw_fif] Error writing data at sample {}", samp);
            return false;
        }
    }

    // As raw.save: every annotation of the recording, mne.io.read_raw_fif crops them to the data written
    pStream->finish_writing_raw(&raw.annotations, raw.info.meas_date);

    std::error_code ec;
    if (std::filesystem::file_size(path, ec) != pStream->byte_stream().pos() || ec) {
        mne::Log::warning("[write_raw_fif] Incomplete output {}", utf8_from_path(path));
        return false;
    }
    mne::Log::info("[write_raw_fif] Saved raw data from sample {} to {} (decim= {} )", firstSamp, lastSamp, decim);
    return true;
}

//=============================================================================================================

Expected<void> mne::save_raw(const std::filesystem::path& path, const Info& info, int first_samp, MatrixView<const double> data, const Annotations& annotations)
{
    if (std::cmp_not_equal(data.extent(0), info.nchan)) {
        return std::unexpected(Error(ErrorCode::InvalidArgument, std::format("save_raw: {} rows of data for {} channels", data.extent(0), info.nchan)));
    }
    std::vector<double> cals;
    std::unique_ptr<FIFFStream> stream = FIFFStream::start_writing_raw(path, info, cals);
    if (!stream) {
        return std::unexpected(Error(ErrorCode::Io, std::format("save_raw: cannot write {}", utf8_from_path(path))));
    }
    stream->write_int(FIFF_FIRST_SAMPLE, &first_samp);
    if (!std::ranges::all_of(cals, usable_calibration))
        return fail(ErrorCode::InvalidArgument, "save_raw: invalid channel calibration");
    constexpr std::size_t block = 2000;
    for (std::size_t from = 0; from < data.extent(1); from += block) {
        if (!stream->write_raw_buffer(columns(data, from, std::min(block, data.extent(1) - from)), cals))
            return fail(ErrorCode::Io, "save_raw: cannot write samples to {}", utf8_from_path(path));
    }
    stream->finish_writing_raw(&annotations, info.meas_date);
    std::error_code ec;
    if (std::filesystem::file_size(path, ec) != stream->byte_stream().pos() || ec)
        return fail(ErrorCode::Io, "save_raw: incomplete output {}", utf8_from_path(path));
    return {};
}
