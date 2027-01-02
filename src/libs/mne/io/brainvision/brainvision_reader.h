//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     brainvision_reader.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.1.0
 * @date     March 2026
 * @brief    @ref mne::RawReader implementation for the BrainVision ``.vhdr / .vmrk / .eeg`` triplet.
 *
 * BrainVision is the de-facto wire format for sEEG / ECoG / scalp-EEG
 * recordings shared as BIDS datasets: an ASCII @c .vhdr describing
 * sampling rate, channel labels, calibration factors and the binary
 * layout; a parallel ASCII @c .vmrk carrying stimulus / response /
 * segment markers; and a flat @c .eeg payload holding the samples as
 * little-endian @c INT_16, @c INT_32 or @c IEEE_FLOAT_32 values, laid
 * out either @c MULTIPLEXED (channels interleaved at every time point)
 * or @c VECTORIZED (one contiguous channel after another).
 *
 * @ref mne::BrainVisionReader parses the @c .vhdr / @c .vmrk once
 * on @ref mne::BrainVisionReader::open, then services arbitrary
 * segment reads by seeking into the still-open @c .eeg file and
 * applying the per-channel @c resolution / unit scaling so callers
 * always see physical-unit values. The auxiliary @ref
 * mne::BrainVisionMarker and @ref mne::BrainVisionChannelInfo
 * structs expose the parsed header data unchanged for callers that
 * want to convert markers into BIDS events or channels into
 * @c _channels.tsv rows.
 *
 * Format reference: BrainVision Core Data Format 1.0
 * (https://www.brainproducts.com/downloads/more-software-tools/#bvcdf).
 */

#ifndef IO_BRAINVISION_READER_H
#define IO_BRAINVISION_READER_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/io/io_global.h>
#include <mne/io/raw_reader.h>
#include <mne/core/annotations.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// FORWARD DECLARATIONS
//=============================================================================================================

namespace mne
{
class FileByteStream;
}

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief Marker entry from the .vmrk file.
 *
 * @snippet ex_bids/main.cpp brain_vision_metadata
 */
struct IOSHARED_EXPORT BrainVisionMarker
{
    std::string type;                                                     /**< Marker type (e.g., "New Segment", "Stimulus", "Response"). */
    std::string description;                                              /**< Description (e.g., "S253", "R255"). */
    std::int64_t position{0};                                             /**< 0-based sample position. */
    std::int64_t duration{0};                                             /**< Duration in samples (0 = point marker). */
    int channel{0};                                                       /**< Channel number (0 = all channels). */
    std::optional<std::chrono::sys_time<std::chrono::microseconds>> date; /**< Optional UTC date/time (for New Segment markers). */
};

//=============================================================================================================
/**
 * @brief Channel info from the .vhdr header.
 *
 * @snippet ex_bids/main.cpp brain_vision_metadata
 */
struct IOSHARED_EXPORT BrainVisionChannelInfo
{
    int channelNumber{0};
    std::string name;
    std::string reference;
    double resolution{1.0}; /**< Scaling factor (calibration value). */
    std::string unit;       /**< Physical unit in UTF-8 (e.g. "µV", "V"). */

    /** @return The FIFF channel description: kind from the name and unit, calibration from the resolution. */
    mne::ChannelInfo to_channel_info() const;
};

//=============================================================================================================
/**
 * @brief Binary format enumeration for BrainVision data files.
 */
enum class BrainVisionBinaryFormat
{
    INT_16,
    INT_32,
    IEEE_FLOAT_32,
    UINT_16
};

//=============================================================================================================
/**
 * @brief Data orientation enumeration.
 */
enum class BrainVisionOrientation
{
    MULTIPLEXED,
    VECTORIZED
};

//=============================================================================================================
/**
 * @brief The BrainVisionReader reads BrainVision file triplets (.vhdr/.vmrk/.eeg) and exposes
 *        them through the RawReader interface.
 *
 *        BrainVision is the most common format for iEEG (sEEG/ECoG) recordings in BIDS datasets.
 *        The format stores data as little-endian binary (INT_16, UINT_16, INT_32 or IEEE_FLOAT_32),
 *        either MULTIPLEXED (channels interleaved per time point) or VECTORIZED (channels contiguous).
 *
 * @snippet ex_bids/main.cpp brain_vision_reader_usage
 */
class IOSHARED_EXPORT BrainVisionReader : public RawReader
{
public:
    BrainVisionReader();
    ~BrainVisionReader() override;

    bool open(const std::filesystem::path& path) override;

    /**
     * Open a BrainVision recording with a resolver for every input file. A gateway can enforce the same
     * access policy on the .vhdr and the files named inside it before the reader opens any of them.
     * @param[in] path     Header path.
     * @param[in] resolve  Return a permitted absolute path or an empty path to refuse a file.
     * @return Whether all requested paths are permitted and the recording can be read.
     * @since 3.0.0
     */
    bool open_checked(const std::filesystem::path& path, const std::function<std::filesystem::path(const std::filesystem::path&)>& resolve);

    mne::Info info() const override;
    mne::Matrix<double> read_raw_segment(std::int64_t first, std::int64_t last) const override;
    std::int64_t sample_count() const override;
    float sfreq() const override;
    int channel_count() const override;
    std::string_view format_name() const override;
    bool supports_extension(std::string_view extension) const override;

    /**
     * @return Markers in file order; empty if no marker file was parsed. They are limited to the recording as
     *         MNE-Python limits annotations: 0 <= position <= sample_count(), and position + duration is at most
     *         sample_count(). Markers that lie outside are omitted.
     */
    const std::vector<BrainVisionMarker>& markers() const
    {
        return m_markers;
    }

    /**
     * @return The data file the marker file names if it is not the header's, e.g. after the files were renamed;
     *         empty if they agree or it names none. The markers are read either way, as in MNE-Python.
     * @since 3.0.0
     */
    const std::string& marker_data_file() const
    {
        return m_markerDataFile;
    }

    /**
     * @return Marker annotations in acquisition seconds. The initial New Segment
     * sets the measurement date and is omitted. Later segments remain visible.
     * @since 3.0.0
     */
    [[nodiscard]] Annotations annotations() const;

    /** @return Channel infos parsed from the .vhdr header, in channel order. */
    const std::vector<BrainVisionChannelInfo>& channel_infos() const
    {
        return m_channels;
    }

    /**
     * @param[in] unit   Unit from the header in UTF-8, e.g. "µV".
     *
     * @return Factor from the unit into SI (V for voltages, S for siemens); unknown units scale by 1, like mne.
     */
    static double unit_scale(std::string_view unit);

    /**
     * @param[in] unit   Unit from the header in UTF-8.
     *
     * @return Whether the unit is a voltage (V, mV, µV, uV, nV); other channels are typed misc, like mne.
     */
    static bool is_voltage_unit(std::string_view unit);

private:
    bool parse_header(const std::filesystem::path& vhdrPath);
    bool parse_markers(const std::filesystem::path& vmrkPath);

    std::filesystem::path m_dataPath;
    std::filesystem::path m_markerPath;

    float m_sfreq{0.0f};
    int m_numChannels{0};
    BrainVisionBinaryFormat m_binaryFormat{BrainVisionBinaryFormat::INT_16};
    BrainVisionOrientation m_orientation{BrainVisionOrientation::MULTIPLEXED};
    std::int64_t m_sampleCount{0};

    std::vector<BrainVisionChannelInfo> m_channels;
    std::vector<BrainVisionMarker> m_markers;
    std::string m_markerDataFile;                                               /**< DataFile of the marker file if it differs from the header's. */
    std::optional<std::chrono::sys_time<std::chrono::microseconds>> m_measDate; /**< Date of the first dated New Segment marker. */

    std::unique_ptr<mne::FileByteStream> m_dataFile;
};

//=============================================================================================================
/**
 * Opens a BrainVision recording, like mne.io.read_raw_brainvision(path, preload=False): reads the header and
 * marker files and keeps the binary data file for reading segments through a @ref mne::RawReaderSource.
 *
 * @param[in] path   The header file (.vhdr or .ahdr, in any letter case), as in MNE-Python.
 *
 * @return The raw data, or why the recording cannot be read: Io if the header does not exist, Format if it
 *         is not a BrainVision header or its data cannot be read.
 *
 * @since 3.0.0
 */
[[nodiscard]] IOSHARED_EXPORT mne::Expected<Raw> read_raw_brainvision(const std::filesystem::path& path);

} // namespace mne

#endif // IO_BRAINVISION_READER_H
