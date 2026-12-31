//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2007
 * @brief    Convert BrainVision EEG files (.vhdr/.vmrk/.eeg) to FIFF format.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/io/io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <chrono>
#include <limits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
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
// BrainVision header structures
//=============================================================================================================

struct BVChannelInfo
{
    std::string name;
    std::string refName;
    double resolution{1.0}; // channel units per bit
    std::string unit;
};

struct BVMarker
{
    std::string type;
    std::string description;
    int position; // one-based sample index
    int duration; // in samples
    int channel;  // 0 = all channels
};

struct BVHeader
{
    // Common Infos
    std::string dataFile;
    std::string markerFile;
    std::string dataFormat; // BINARY or ASCII
    int dataOrientation;    // 0 = MULTIPLEXED, 1 = VECTORIZED
    int numberOfChannels;
    double samplingInterval; // in microseconds

    // Binary Format
    std::string binaryFormat; // INT_16, UINT_16, IEEE_FLOAT_32

    // Channel info
    std::vector<BVChannelInfo> channels;

    // Markers
    std::vector<BVMarker> markers;
    std::string startDate;
};

//=============================================================================================================

// BrainVision escapes commas in names and marker descriptions as \1.
static std::string decode_bv_text(std::string_view input)
{
    std::string text(input);
    for (auto pos = text.find("\\1"); pos != std::string::npos; pos = text.find("\\1", pos + 1))
        text.replace(pos, 2, ",");
    return text;
}

//=============================================================================================================

static bool parseBVHeader(const std::string& vhdrPath, BVHeader& hdr)
{
    std::ifstream file(mne::path_from_utf8(vhdrPath));
    if (!file) {
        Log::critical("Cannot open header file: {}", vhdrPath);
        return false;
    }

    std::string currentSection;
    constexpr int maxChannels = 65535;

    hdr.dataOrientation = 0; // default: multiplexed
    hdr.numberOfChannels = 0;
    hdr.samplingInterval = 1000.0; // 1 ms default
    hdr.binaryFormat = "INT_16";

    std::string rawLine;
    while (std::getline(file, rawLine)) {
        const std::string line(mne::trimmed(rawLine));

        // Skip empty lines and comments
        if (line.empty() || line.starts_with(';'))
            continue;

        // Section header
        if (line.starts_with('[') && line.ends_with(']')) {
            currentSection = line.substr(1, line.length() - 2);
            continue;
        }

        // Key=value
        const std::size_t eqPos = line.find('=');
        if (eqPos == std::string::npos)
            continue;

        const std::string key(mne::trimmed(std::string_view(line).substr(0, eqPos)));
        const std::string value(mne::trimmed(std::string_view(line).substr(eqPos + 1)));

        if (currentSection == "Common Infos") {
            if (key == "DataFile")
                hdr.dataFile = value;
            else if (key == "MarkerFile")
                hdr.markerFile = value;
            else if (key == "DataFormat")
                hdr.dataFormat = value;
            else if (key == "DataOrientation") {
                if (!mne::iequals(value, "VECTORIZED") && !mne::iequals(value, "MULTIPLEXED"))
                    return false;
                hdr.dataOrientation = mne::iequals(value, "VECTORIZED") ? 1 : 0;
            } else if (key == "NumberOfChannels")
                hdr.numberOfChannels = mne::to_int(value).value_or(0);
            else if (key == "SamplingInterval")
                hdr.samplingInterval = mne::to_double(value).value_or(0.0);
        } else if (currentSection == "Binary Infos") {
            if (key == "BinaryFormat")
                hdr.binaryFormat = value;
        } else if (currentSection == "Channel Infos") {
            // Format: ChN=name,refName,resolution,unit
            const StringList parts = mne::split(value, ',');
            if (!key.starts_with("Ch"))
                continue;
            const int index = mne::to_int(std::string_view(key).substr(2)).value_or(0);
            if (index <= 0 || index > maxChannels || parts.empty())
                return false;
            if (std::ssize(hdr.channels) < index)
                hdr.channels.resize(index);
            BVChannelInfo& ch = hdr.channels[index - 1];
            ch.name = decode_bv_text(mne::trimmed(parts[0]));
            if (parts.size() > 1)
                ch.refName = decode_bv_text(mne::trimmed(parts[1]));
            if (parts.size() > 2 && !parts[2].empty())
                ch.resolution = mne::to_double(parts[2]).value_or(0.0);
            if (!std::isfinite(ch.resolution) || ch.resolution == 0.0)
                return false;
            if (parts.size() > 3)
                ch.unit = mne::trimmed(parts[3]);
            // Windows-1252 micro sign, or Greek mu used in place of it.
            if (ch.unit.starts_with("\xB5"))
                ch.unit.replace(0, 1, "\xC2\xB5");
            if (ch.unit.starts_with("\xCE\xBC"))
                ch.unit.replace(0, 2, "\xC2\xB5");
        }
    }

    if (hdr.numberOfChannels == 0)
        hdr.numberOfChannels = static_cast<int>(hdr.channels.size());
    if (hdr.numberOfChannels <= 0 || hdr.numberOfChannels > maxChannels || std::ssize(hdr.channels) > hdr.numberOfChannels)
        return false;
    hdr.channels.resize(hdr.numberOfChannels);
    for (int c = 0; c < hdr.numberOfChannels; ++c) {
        auto& ch = hdr.channels[c];
        if (ch.name.empty())
            ch.name = std::format("Ch{}", c + 1);
        if (ch.unit.empty())
            ch.unit = "uV";
    }

    return true;
}

//=============================================================================================================
// Parse BrainVision .vmrk marker file
//=============================================================================================================

static bool parseBVMarkers(const std::string& vmrkPath, BVHeader& hdr)
{
    std::ifstream file(mne::path_from_utf8(vmrkPath));
    if (!file) {
        Log::info("Warning: Cannot open marker file: {}", vmrkPath);
        return false;
    }

    std::string currentSection;

    std::string rawLine;
    while (std::getline(file, rawLine)) {
        const std::string line(mne::trimmed(rawLine));
        if (line.empty() || line.starts_with(';'))
            continue;

        if (line.starts_with('[') && line.ends_with(']')) {
            currentSection = line.substr(1, line.length() - 2);
            continue;
        }

        if (currentSection == "Marker Infos") {
            const std::size_t eqPos = line.find('=');
            if (eqPos == std::string::npos)
                continue;

            const std::string_view value = mne::trimmed(std::string_view(line).substr(eqPos + 1));
            const StringList parts = mne::split(value, ',');
            if (parts.size() < 4)
                return false;
            BVMarker mkr;
            mkr.type = decode_bv_text(mne::trimmed(parts[0]));
            mkr.description = decode_bv_text(mne::trimmed(parts[1]));
            mkr.position = mne::to_int(parts[2]).value_or(0);
            mkr.duration = parts[3].empty() ? 0 : mne::to_int(parts[3]).value_or(-1);
            mkr.channel = (parts.size() > 4 && !parts[4].empty()) ? mne::to_int(parts[4]).value_or(-1) : 0;
            if (mkr.position <= 0 || mkr.duration < 0 || mkr.channel < 0)
                return false;
            if (mkr.type == "New Segment" && parts.size() > 5 && hdr.startDate.empty())
                hdr.startDate = mne::trimmed(parts[5]);
            hdr.markers.push_back(mkr);
        }
    }

    return true;
}

//=============================================================================================================
// Read BrainVision binary data
//=============================================================================================================

/** Reads a little-endian value at @p offset of @p bytes; 0 past the end, like QDataStream. */
template<typename T>
static T readBVLittleEndian(const std::vector<char>& bytes, std::size_t offset)
{
    T value{};
    if (offset + sizeof(T) <= bytes.size()) {
        std::memcpy(&value, bytes.data() + offset, sizeof(T));
        value = mne::from_little_endian(value);
    }
    return value;
}

//=============================================================================================================

static bool readBVData(const std::string& dataPath, const BVHeader& hdr, MatrixXd& data)
{
    std::ifstream file(mne::path_from_utf8(dataPath), std::ios::binary);
    if (!file) {
        Log::critical("Cannot open data file: {}", dataPath);
        return false;
    }
    const int nChan = hdr.numberOfChannels;
    const bool wide = hdr.binaryFormat == "IEEE_FLOAT_32" || hdr.binaryFormat == "INT_32";
    if (nChan <= 0 || std::ssize(hdr.channels) != nChan || (!wide && hdr.binaryFormat != "INT_16" && hdr.binaryFormat != "UINT_16"))
        return false;
    const int bytesPerSample = wide ? 4 : 2;
    file.seekg(0, std::ios::end);
    const std::int64_t fileSize = file.tellg();
    const auto frameSize = static_cast<std::int64_t>(nChan) * bytesPerSample;
    if (fileSize <= 0 || fileSize % frameSize || fileSize / frameSize > std::numeric_limits<int>::max())
        return false;
    const int nSamples = static_cast<int>(fileSize / frameSize);
    std::vector<char> bytes(static_cast<std::size_t>(fileSize));
    file.seekg(0);
    if (!file.read(bytes.data(), fileSize))
        return false;

    Log::info("Data: {} channels x {} samples ({})", nChan, nSamples, hdr.binaryFormat);

    data.resize(nChan, nSamples);
    std::size_t offset = 0;
    const auto readValue = [&]() {
        double val = 0.0;
        if (hdr.binaryFormat == "IEEE_FLOAT_32") {
            val = static_cast<double>(readBVLittleEndian<float>(bytes, offset));
        } else if (hdr.binaryFormat == "INT_32") {
            val = static_cast<double>(readBVLittleEndian<std::int32_t>(bytes, offset));
        } else if (hdr.binaryFormat == "INT_16") {
            val = static_cast<double>(readBVLittleEndian<std::int16_t>(bytes, offset));
        } else { // UINT_16
            val = static_cast<double>(readBVLittleEndian<std::uint16_t>(bytes, offset));
        }
        offset += static_cast<std::size_t>(bytesPerSample);
        return val;
    };

    if (hdr.dataOrientation == 0) {
        // Multiplexed
        for (std::int64_t s = 0; s < nSamples; ++s) {
            for (int c = 0; c < nChan; ++c)
                data(c, s) = readValue() * hdr.channels[c].resolution;
        }
    } else {
        // Vectorized
        for (int c = 0; c < nChan; ++c) {
            for (std::int64_t s = 0; s < nSamples; ++s)
                data(c, s) = readValue() * hdr.channels[c].resolution;
        }
    }

    return true;
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Convert BrainVision EEG files (.vhdr/.vmrk/.eeg) to FIFF format.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"vhdr"}, "Input BrainVision header file (.vhdr).", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"out"}, "Output FIFF file.", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"sfreq_hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}, {"exclusiveMinimum", 0}}},
                                                  {"annotations", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"file", "channels", "samples", "sfreq_hz", "annotations"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_brain_vision2fiff", PROGRAM_VERSION);

    const std::string vhdrFile = parser.value("vhdr");
    const std::string outFile = parser.value("out");

    if (vhdrFile.empty()) {
        return parser.fail("usage", "--vhdr is required.");
    }
    if (outFile.empty()) {
        return parser.fail("usage", "--out is required.");
    }

    BVHeader hdr;
    if (!parseBVHeader(vhdrFile, hdr) || hdr.dataFile.empty() || !mne::iequals(hdr.dataFormat, "BINARY"))
        return parser.fail("format", std::format("Expected a binary BrainVision header with valid channels and DataFile in {}.", vhdrFile));

    const auto header = path_from_utf8(vhdrFile);
    const auto output = path_from_utf8(outFile);
    const auto dataPath = header.parent_path() / path_from_utf8(hdr.dataFile);
    const auto markerPath = header.parent_path() / path_from_utf8(hdr.markerFile);
    std::error_code ec;
    if (std::filesystem::equivalent(output, header, ec) || std::filesystem::equivalent(output, dataPath, ec) || (!hdr.markerFile.empty() && std::filesystem::equivalent(output, markerPath, ec)))
        return parser.fail("usage", "Choose an output path distinct from the BrainVision header, data and markers.");

    if (!hdr.markerFile.empty() && !parseBVMarkers(utf8_from_path(markerPath), hdr))
        return parser.fail("format", std::format("Cannot read declared markers in {}.", utf8_from_path(markerPath)));
    const float sfreq = static_cast<float>(1e6 / hdr.samplingInterval);
    if (!std::isfinite(sfreq) || sfreq <= 0)
        return parser.fail("format", "SamplingInterval must be positive and finite in microseconds.");

    MatrixXd data;
    if (!readBVData(utf8_from_path(dataPath), hdr, data))
        return parser.fail("format", std::format("Cannot read {} as complete {} frames for {} channels.", utf8_from_path(dataPath), hdr.binaryFormat, hdr.numberOfChannels));
    const int nSamples = static_cast<int>(data.cols());
    const int nChan = hdr.numberOfChannels;
    Info info;
    info.sfreq = sfreq;
    info.nchan = nChan;
    // FIFF DATE_NONE prevents readers inferring an acquisition date from the output file ID.
    info.meas_date[0] = 0;
    info.meas_date[1] = std::numeric_limits<fiff_int_t>::max();
    if (!hdr.startDate.empty() && hdr.startDate != "00000000000000000000") {
        using namespace std::chrono;
        const auto& digits = hdr.startDate;
        if (digits.size() != 20 || digits.find_first_not_of("0123456789") != std::string::npos)
            return parser.fail("format", "Expected New Segment UTC timestamp YYYYMMDDhhmmssffffff.");
        const auto field = [&digits](int offset, int width = 2) {
            return mne::to_int(std::string_view(digits).substr(offset, width)).value_or(-1);
        };
        const year_month_day date{year(field(0, 4)), month(field(4)), day(field(6))};
        if (!date.ok() || field(8) > 23 || field(10) > 59 || field(12) > 59)
            return parser.fail("format", "Invalid New Segment UTC timestamp.");
        const auto start = sys_days(date) + hours(field(8)) + minutes(field(10)) + seconds(field(12));
        if (start.time_since_epoch().count() > std::numeric_limits<fiff_int_t>::max() || start.time_since_epoch().count() < std::numeric_limits<fiff_int_t>::min())
            return parser.fail("format", "New Segment timestamp outside the FIFF date range.");
        info.set_meas_date(start + microseconds(field(14, 6)));
    }

    for (int c = 0; c < nChan; ++c) {
        const auto& src = hdr.channels[c];
        // readBVData applies the channel resolution. FIFF stores calibrated SI samples.
        data.row(c) *= BrainVisionReader::unit_scale(src.unit);
        ChannelInfo ch = BrainVisionChannelInfo{c + 1, src.name, src.refName, 1.0f, src.unit}.to_channel_info();
        const auto lower = mne::to_lower(src.name);
        if (lower.starts_with("sti") || lower.starts_with("trig"))
            ch.kind = FIFFV_STIM_CH;
        ch.unit_mul = FIFF_UNITM_NONE;
        ch.chpos.coil_type = ch.kind == FIFFV_EEG_CH ? FIFFV_COIL_EEG : FIFFV_COIL_NONE;
        info.chs.push_back(ch);
        info.ch_names.push_back(ch.ch_name);
    }
    if (!data.allFinite() || data.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max())
        return parser.fail("format", "BrainVision samples exceed the FIFF floating-point range.");

    Annotations annotations;
    for (const auto& marker : hdr.markers) {
        const int sample = marker.position - 1;
        if (sample >= nSamples || marker.duration > nSamples - sample || marker.channel > nChan)
            return parser.fail("format", std::format("Marker at sample {} outside the recording or channel range.", marker.position));
        if (&marker == &hdr.markers.front() && marker.type == "New Segment")
            continue;
        StringList names;
        if (marker.channel > 0)
            names.push_back(info.ch_names[marker.channel - 1]);
        annotations.append(sample / static_cast<double>(sfreq), marker.duration / static_cast<double>(sfreq), marker.type + "/" + marker.description, names);
    }

    // Write FIFF
    Eigen::RowVectorXd cals;
    auto stream = FIFFStream::start_writing_raw(mne::path_from_utf8(outFile), info, cals);
    if (!stream) {
        return parser.fail("io", std::format("Cannot open output: {}", outFile));
    }

    for (int start = 0; start < nSamples;) {
        const int count = std::min(10000, nSamples - start);
        if (!stream->write_raw_buffer(data.middleCols(start, count)))
            return parser.fail("io", std::format("Cannot write {} at sample {}.", outFile, start));
        start += count;
    }

    stream->finish_writing_raw(&annotations, info.meas_date);
    Log::info("Written FIFF: {} ({} channels, {} samples, {:.1f} Hz)", outFile, nChan, nSamples, sfreq);

    parser.print_result(JSONObject{{"file", outFile},
                                   {"channels", nChan},
                                   {"samples", nSamples},
                                   {"sfreq_hz", sfreq},
                                   {"annotations", static_cast<int>(annotations.size())}});
    return 0;
}
