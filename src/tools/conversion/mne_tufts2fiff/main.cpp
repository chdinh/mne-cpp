//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2005
 * @brief    Implements mne_tufts2fiff: convert Tufts University EEG data to FIFF format.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/io/io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINES
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================
// Tufts raw file header structure
//=============================================================================================================

struct TuftsHeader
{
    std::int32_t nChannels;
    std::int32_t nSamples;
    float sFreq;
    std::int32_t dataOffset;
    bool defaultRate = false;
};

//=============================================================================================================

/**
 * Reads the little-endian Tufts header and data, tracking incomplete reads.
 */
class TuftsLittleEndianReader
{
public:
    explicit TuftsLittleEndianReader(const std::string& path)
    : m_stream(mne::FileByteStream::open(mne::path_from_utf8(path), mne::FileByteStream::Mode::Read))
    {
    }

    bool isOpen() const
    {
        return m_stream != nullptr;
    }

    bool failed() const
    {
        return m_failed;
    }
    std::uint64_t size() const
    {
        return m_stream->size();
    }

    void seek(std::uint64_t position)
    {
        if (!m_stream->seek(position))
            m_failed = true;
    }

    template<typename T>
    T read()
    {
        T value{};
        if (!m_stream->read_little_endian(value))
            m_failed = true;
        return value;
    }

private:
    std::unique_ptr<mne::FileByteStream> m_stream;
    bool m_failed = false;
};

//=============================================================================================================

/** @return @p text as a float, or nothing if it is not a number or out of float range. */
static std::optional<float> tuftsToFloat(std::string_view text)
{
    const std::optional<double> value = mne::to_double(text);
    if (!value)
        return std::nullopt;
    if (!std::isfinite(*value))
        return std::nullopt;
    if (std::abs(*value) > static_cast<double>(std::numeric_limits<float>::max()))
        return std::nullopt;
    const float result = static_cast<float>(*value);
    if (*value != 0.0 && result == 0.0f)
        return std::nullopt;
    return result;
}

//=============================================================================================================

static bool readTuftsHeader(TuftsLittleEndianReader& in, TuftsHeader& header)
{
    // Tufts raw format header
    header.nChannels = in.read<std::int16_t>();

    [[maybe_unused]] const std::int16_t dummy = in.read<std::int16_t>(); // epoch size or flags

    header.nSamples = in.read<std::int32_t>();

    // Sampling frequency (typically stored as period in ms)
    const std::int16_t periodMs = in.read<std::int16_t>();
    if (in.failed() || header.nChannels <= 0 || header.nSamples <= 0 || periodMs < 0)
        return false;
    header.defaultRate = periodMs == 0;
    if (periodMs > 0)
        header.sFreq = 1000.0f / periodMs;
    else
        header.sFreq = 250.0f; // default

    header.dataOffset = 512; // typical header size

    const auto bytes = static_cast<std::uint64_t>(header.nChannels) * header.nSamples * sizeof(std::int16_t);
    if (bytes + header.dataOffset > in.size())
        return false;

    Log::info("Tufts header: {} channels, {} samples, {:.1f} Hz", header.nChannels, header.nSamples, header.sFreq);
    return true;
}

//=============================================================================================================

static bool readElpFile(const std::string& filename, MatrixX3f& positions, StringList& names)
{
    std::ifstream in(mne::path_from_utf8(filename));
    if (!in) {
        Log::critical("Cannot open elp file: {}", filename);
        return false;
    }

    std::vector<Vector3f> posVec;
    std::string rawLine;
    while (std::getline(in, rawLine)) {
        const std::string_view line = mne::trimmed(rawLine);
        if (line.empty() || line.starts_with('#') || line.starts_with('%'))
            continue;
        const std::vector<std::string_view> parts = mne::split_whitespace(line);
        if (parts.size() >= 4) {
            const auto x = tuftsToFloat(parts[1]);
            const auto y = tuftsToFloat(parts[2]);
            const auto z = tuftsToFloat(parts[3]);
            if (!x || !y || !z)
                return false;
            names.emplace_back(parts[0]);
            posVec.emplace_back(*x * 0.001f, *y * 0.001f, *z * 0.001f);
        }
    }
    if (in.bad() || posVec.empty())
        return false;
    positions.resize(std::ssize(posVec), 3);
    for (int i = 0; i < std::ssize(posVec); i++) {
        positions.row(i) = posVec[i].transpose();
    }
    Log::info("Read {} electrode positions from {}", static_cast<int>(posVec.size()), filename);
    return true;
}

//=============================================================================================================

static bool readCalibration(const std::string& filename, VectorXf& cals)
{
    std::ifstream in(mne::path_from_utf8(filename));
    if (!in) {
        Log::critical("Cannot open calibration file: {}", filename);
        return false;
    }
    std::vector<float> calVec;
    std::string rawLine;
    while (std::getline(in, rawLine)) {
        const std::string_view line = mne::trimmed(rawLine);
        if (line.empty() || line.starts_with('#'))
            continue;
        const std::optional<float> val = tuftsToFloat(line);
        if (val && *val != 0.0f)
            calVec.push_back(*val);
    }
    if (in.bad() || calVec.empty())
        return false;
    cals.resize(std::ssize(calVec));
    for (int i = 0; i < std::ssize(calVec); i++)
        cals(i) = calVec[i];
    Log::info("Read {} calibration values", static_cast<int>(calVec.size()));
    return true;
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Convert Tufts University EEG data to FIFF format.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"raw"}, "Tufts raw data file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"cal"}, "Calibration file.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"elp"}, "Electrode position file.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"out"}, "Output FIFF file.", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_option({{"sfreq"}, "Override sampling frequency.", "Hz", {}, CommandLineValueInfo::number(0)});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"sfreq_hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}, {"exclusiveMinimum", 0}}},
                                                  {"sfreq_source", JSONObject{{"type", "string"}}},
                                                  {"calibrated_channels", JSONObject{{"type", "integer"}}},
                                                  {"digitization_points", JSONObject{{"type", "integer"}}},
                                                  {"fiducials", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"file", "channels", "samples", "sfreq_hz", "sfreq_source", "calibrated_channels", "digitization_points", "fiducials"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_tufts2fiff", PROGRAM_VERSION);

    const std::string rawFile = parser.value("raw");
    const std::string calFile = parser.value("cal");
    const std::string elpFile = parser.value("elp");
    const std::string outFile = parser.value("out");
    float sfreqOverride = parser.is_set("sfreq") ? tuftsToFloat(parser.value("sfreq")).value_or(0.0f) : 0.0f;

    if (rawFile.empty()) {
        return parser.fail("usage", "Raw data file (--raw) is required.");
    }
    if (outFile.empty()) {
        return parser.fail("usage", "Output file (--out) is required.");
    }

    if (parser.is_set("sfreq") && (!(sfreqOverride > 0) || static_cast<double>(sfreqOverride) * 10 > std::numeric_limits<int>::max()))
        return parser.fail("usage", "Supply a positive, finite sampling frequency in Hz.");
    std::error_code fileError;
    for (const auto& source : {rawFile, calFile, elpFile}) {
        if (!source.empty() && std::filesystem::equivalent(path_from_utf8(source), path_from_utf8(outFile), fileError))
            return parser.fail("usage", "Choose an output path distinct from the recording, calibration and electrode files.");
    }

    //
    // Read Tufts raw data
    //
    TuftsLittleEndianReader raw(rawFile);
    if (!raw.isOpen()) {
        return parser.fail("io", std::format("Cannot open raw file: {}", rawFile));
    }

    TuftsHeader header;
    if (!readTuftsHeader(raw, header)) {
        return parser.fail("format", "Invalid Tufts header or incomplete recording.");
    }

    if (sfreqOverride > 0.0f)
        header.sFreq = sfreqOverride;

    // Read calibration if provided
    VectorXf cals;
    if (!calFile.empty() && (!readCalibration(calFile, cals) || cals.size() != header.nChannels))
        return parser.fail("format", std::format("Expected one finite nonzero calibration per channel in {}.", calFile));

    // Read electrode positions if provided
    MatrixX3f elpPositions;
    StringList elpNames;
    if (!elpFile.empty() && (!readElpFile(elpFile, elpPositions, elpNames) || elpPositions.rows() != header.nChannels))
        return parser.fail("format", std::format("Expected one named head position in millimetres per channel in {}.", elpFile));

    //
    // Create channel info
    //
    int nch = header.nChannels;
    std::vector<ChannelInfo> chs;
    for (int k = 0; k < nch; k++) {
        ChannelInfo ch;
        ch.scanNo = k + 1;
        ch.logNo = k + 1;
        ch.kind = FIFFV_EEG_CH;
        ch.range = 1.0f;
        ch.cal = (cals.size() > k) ? cals(k) : 1.0f;
        ch.chpos.coil_type = FIFFV_COIL_EEG;
        ch.unit = FIFF_UNIT_V;
        ch.unit_mul = FIFF_UNITM_NONE;

        if (k < std::ssize(elpNames)) {
            ch.ch_name = elpNames[k];
        } else {
            ch.ch_name = std::format("EEG{:03}", k + 1);
        }

        if (k < elpPositions.rows()) {
            ch.chpos.r0[0] = elpPositions(k, 0);
            ch.chpos.r0[1] = elpPositions(k, 1);
            ch.chpos.r0[2] = elpPositions(k, 2);
        }

        chs.push_back(ch);
    }

    //
    // Read raw data
    //
    raw.seek(static_cast<std::uint64_t>(header.dataOffset));
    int nSamples = header.nSamples;
    // The samples stay in A/D units; readers apply the calibration of each channel (ch.cal) as with any raw FIFF file
    //
    // Write FIFF output: measurement info, digitization points and 10 s raw buffers of samples x channels
    //
    Info info;
    info.sfreq = header.sFreq;
    info.nchan = nch;
    info.chs = chs;
    for (const ChannelInfo& ch : chs)
        info.ch_names.push_back(ch.ch_name);

    // Channel rows are not FIFF cardinal IDs. Identify fiducials by label.
    int fiducialCount = 0;
    bool seen[4] = {};
    // Digitization points (if electrode positions provided)
    if (elpPositions.rows() > 0) {
        std::vector<DigPoint> points;
        points.reserve(static_cast<std::size_t>(elpPositions.rows()));
        for (int k = 0; k < elpPositions.rows(); k++) {
            DigPoint dig;
            const auto name = mne::to_lower(elpNames[k]);
            const int id = (name == "nz" || name == "nasion" || name == "nas") ? FIFFV_POINT_NASION : name == "lpa" ? FIFFV_POINT_LPA
                : name == "rpa"                                                                                     ? FIFFV_POINT_RPA
                                                                                                                    : 0;
            if (id != 0) {
                if (seen[id])
                    return parser.fail("format", std::format("Duplicate fiducial {} in {}.", elpNames[k], elpFile));
                seen[id] = true;
                ++fiducialCount;
            }
            dig.kind = id != 0 ? FIFFV_POINT_CARDINAL : FIFFV_POINT_EEG;
            dig.ident = id != 0 ? id : k + 1;
            dig.r[0] = elpPositions(k, 0);
            dig.r[1] = elpPositions(k, 1);
            dig.r[2] = elpPositions(k, 2);
            dig.coord_frame = FIFFV_COORD_HEAD;
            points.push_back(dig);
        }
        info.dig = DigPointSet(std::move(points));
    }

    std::vector<double> writeCals;
    auto stream = FIFFStream::start_writing_raw(mne::path_from_utf8(outFile), info, writeCals);
    if (!stream) {
        return parser.fail("io", std::format("Cannot create output FIFF file: {}", outFile));
    }

    const int bufSize = std::clamp(static_cast<int>(10.0 * header.sFreq), 1, 10000);
    MatrixXd data(nch, std::min(bufSize, nSamples));
    for (int start = 0; start < nSamples;) {
        const int count = std::min(bufSize, nSamples - start);
        for (int s = 0; s < count; ++s) {
            for (int c = 0; c < nch; ++c)
                data(c, s) = raw.read<std::int16_t>();
        }
        if (raw.failed())
            return parser.fail("io", std::format("Incomplete Tufts data at sample {}.", start));
        if (!stream->write_raw_buffer(mne::MatrixView<const double>(data.data(), static_cast<std::size_t>(data.rows()), static_cast<std::size_t>(count))))
            return parser.fail("io", std::format("Cannot write {} at sample {}.", outFile, start));
        start += count;
    }
    stream->finish_writing_raw();

    Log::info("Wrote FIFF: {} channels, {} samples at {:.1f} Hz to {}", nch, nSamples, header.sFreq, outFile);

    parser.print_result(JSONObject{{"file", outFile},
                                   {"channels", nch},
                                   {"samples", nSamples},
                                   {"sfreq_hz", header.sFreq},
                                   {"sfreq_source", parser.is_set("sfreq") ? "override" : (header.defaultRate ? "default" : "header")},
                                   {"calibrated_channels", static_cast<int>(cals.size())},
                                   {"digitization_points", static_cast<int>(info.dig.size())},
                                   {"fiducials", fiducialCount}});
    return 0;
}
