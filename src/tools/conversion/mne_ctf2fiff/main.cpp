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
 * @brief    Convert CTF .ds MEG datasets to FIFF format.
 *
 *           Reads the CTF .ds directory structure (res4 header + meg4 data)
 *           and writes a standard FIFF raw file.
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
#include <array>
#include <numbers>
#include <numeric>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <format>
#include <string>
#include <system_error>
#include <utility>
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

// CTF sensor types (from res4 file)
constexpr auto CTF_SEN_TYPE_MEG = 5;      // Primary first-order gradiometer
constexpr auto CTF_SEN_TYPE_REF_MAG = 0;  // Reference magnetometer
constexpr auto CTF_SEN_TYPE_REF_GRAD = 1; // Reference gradiometer
constexpr auto CTF_SEN_TYPE_EEG = 9;      // EEG channel
constexpr auto CTF_SEN_TYPE_STIM = 11;    // Stimulus/trigger

// CTF res4 layout (MNE-C read_res4.c, mne/io/ctf/res4.py)
constexpr auto CTF_RES4_NSAMP_OFFSET = 1288; // int32 samples per trial, int16 channels
constexpr auto CTF_RES4_SFREQ_OFFSET = 1296; // double sampling rate, double epoch time, int16 trials
constexpr auto CTF_RES4_RDLEN_OFFSET = 1836; // int32 length of the run description
constexpr auto CTF_RES4_HEADER_SIZE = 1844;  // end of the general header, start of the run description
constexpr auto CTF_SENSOR_RECORD_SIZE = 1328;
constexpr auto CTF_SENSOR_NAME_SIZE = 32;
constexpr auto CTF_MAX_COILS = 8;

//=============================================================================================================
// CTF data structures
//=============================================================================================================

struct CtfCoilPos
{
    double x, y, z;    // position in m
    double ox, oy, oz; // orientation
    double area;       // coil area in m^2
};

struct CtfSensorInfo
{
    char name[CTF_SENSOR_NAME_SIZE];
    int sensorType;
    int nCoils;
    int compensationGrade;
    CtfCoilPos coils[CTF_MAX_COILS];
    double properGain; // sensor gain
    double qGain;      // electronics gain
    double ioGain;     // I/O unit gain
    double ioOffset;
};

struct CtfDatasetInfo
{
    std::string dsPath;
    std::string res4Path;
    std::string meg4Path;

    int nChannels;
    int nSamples; // total samples per channel per trial
    int nTrials;
    double sfreq;
    int dataFormat; // 1=short, 4=int, 8=double

    std::vector<CtfSensorInfo> sensors;
};

//=============================================================================================================
// Big-endian file reader
//=============================================================================================================

/**
 * Reads big-endian values from a file; reads past the end give 0 and seeks past the end stay at the end.
 */
class CtfBigEndianReader
{
public:
    explicit CtfBigEndianReader(const std::string& path)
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

    std::uint64_t pos() const
    {
        return m_stream->pos();
    }

    void seek(std::uint64_t position)
    {
        if (!m_stream->seek(position)) {
            m_failed = true;
            m_stream->seek(m_stream->size());
        }
    }

    void skip(std::uint64_t bytes)
    {
        seek(pos() + bytes);
    }

    void readRaw(char* data, std::size_t bytes)
    {
        if (m_stream->read(data, bytes) != bytes)
            m_failed = true;
    }

    template<typename T>
    T read()
    {
        T value{};
        if (!m_stream->read_big_endian(value)) {
            m_failed = true;
            value = T{};
        }
        return value;
    }

private:
    bool m_failed = false;
    std::unique_ptr<mne::FileByteStream> m_stream;
};

//=============================================================================================================
// Parse CTF res4 header
//=============================================================================================================

static bool parseRes4(CtfDatasetInfo& info)
{
    CtfBigEndianReader ds(info.res4Path);
    if (!ds.isOpen()) {
        Log::critical("Cannot open res4: {}", info.res4Path);
        return false;
    }

    // Header identifier (8 bytes: "MEG41RS" or "MEG42RS")
    char headerTag[9] = {0};
    ds.readRaw(headerTag, 8);
    Log::info("Res4 tag: {}", headerTag);

    // General header: samples per trial, channels, sampling rate, epoch time and trials at fixed offsets
    ds.seek(CTF_RES4_NSAMP_OFFSET);
    info.nSamples = ds.read<std::int32_t>();
    info.nChannels = ds.read<std::int16_t>();
    ds.seek(CTF_RES4_SFREQ_OFFSET);
    info.sfreq = ds.read<double>();
    ds.skip(8); // epoch time
    info.nTrials = ds.read<std::int16_t>();
    ds.seek(CTF_RES4_RDLEN_OFFSET);
    const std::int32_t runDescLength = ds.read<std::int32_t>();

    if (info.nChannels <= 0 || info.nSamples <= 0 || info.nTrials <= 0 || !(info.sfreq > 0.0) || !std::isfinite(info.sfreq) || info.sfreq > std::numeric_limits<float>::max() || info.nSamples > std::numeric_limits<int>::max() / info.nTrials) {
        Log::critical("Invalid res4 header in {}: {} channels, {} samples/trial, {} trials, {} Hz", info.res4Path,
                      info.nChannels, info.nSamples, info.nTrials, info.sfreq);
        return false;
    }
    Log::info("Res4: {} channels, {} samples/trial, {} trials, {:.1f} Hz", info.nChannels, info.nSamples, info.nTrials, info.sfreq);

    // The run description, then the filters (frequency, class, type, parameter count, parameters)
    ds.seek(CTF_RES4_HEADER_SIZE + static_cast<std::uint64_t>(std::max(runDescLength, 0)));
    const std::int16_t nFilters = ds.read<std::int16_t>();
    for (int f = 0; f < nFilters; ++f) {
        ds.skip(8 + 4 + 4);
        const std::int16_t nPars = ds.read<std::int16_t>();
        ds.skip(8 * static_cast<std::uint64_t>(std::max<std::int16_t>(nPars, 0)));
    }

    // All channel names, then one sensor record per channel
    info.sensors.assign(static_cast<std::size_t>(info.nChannels), CtfSensorInfo{});
    for (CtfSensorInfo& sen : info.sensors)
        ds.readRaw(sen.name, CTF_SENSOR_NAME_SIZE);

    std::optional<int> primaryGrade;
    for (CtfSensorInfo& sen : info.sensors) {
        const std::uint64_t startPos = ds.pos();

        sen.sensorType = ds.read<std::int16_t>();
        ds.skip(2 + 4); // original run number, CTF coil type

        sen.properGain = ds.read<double>();
        sen.qGain = ds.read<double>();
        sen.ioGain = ds.read<double>();
        sen.ioOffset = ds.read<double>();

        sen.nCoils = ds.read<std::int16_t>();
        sen.compensationGrade = ds.read<std::int16_t>();
        ds.skip(4);
        if (sen.nCoils < 0 || sen.nCoils > CTF_MAX_COILS)
            return false;
        if (sen.sensorType == CTF_SEN_TYPE_MEG) {
            if (primaryGrade && *primaryGrade != sen.compensationGrade) {
                Log::critical("Inconsistent CTF compensation grades on primary sensors.");
                return false;
            }
            primaryGrade = sen.compensationGrade;
        }

        // Coil records: position (cm), padding, normal, padding, turns, padding, area (cm^2)
        for (int j = 0; j < sen.nCoils; ++j) {
            sen.coils[j].x = ds.read<double>() * 0.01;
            sen.coils[j].y = ds.read<double>() * 0.01;
            sen.coils[j].z = ds.read<double>() * 0.01;
            ds.skip(8);
            sen.coils[j].ox = ds.read<double>();
            sen.coils[j].oy = ds.read<double>();
            sen.coils[j].oz = ds.read<double>();
            ds.skip(8 + 2 + 4 + 2);
            sen.coils[j].area = ds.read<double>() * 1e-4;
        }

        ds.seek(startPos + CTF_SENSOR_RECORD_SIZE);
    }

    return !ds.failed();
}

//=============================================================================================================
// Read CTF meg4 data
//=============================================================================================================

static bool readMeg4Data(const CtfDatasetInfo& info, MatrixXd& data)
{
    CtfBigEndianReader ds(info.meg4Path);
    if (!ds.isOpen()) {
        Log::critical("Cannot open meg4: {}", info.meg4Path);
        return false;
    }

    // Skip meg4 header (8 bytes: "MEG41CP" or similar)
    ds.seek(8);

    int nChan = info.nChannels;
    int totalSamples = info.nSamples * info.nTrials;
    const auto expected = 8ULL + static_cast<std::uint64_t>(nChan) * totalSamples * sizeof(std::int32_t);
    if (ds.size() < expected) {
        Log::critical("Incomplete CTF recording: {} bytes, expected at least {}.", ds.size(), expected);
        return false;
    }
    data.resize(nChan, totalSamples);

    // Read trial by trial
    for (int trial = 0; trial < info.nTrials; ++trial) {
        int colOffset = trial * info.nSamples;
        // Data is stored channel-major within each trial
        for (int c = 0; c < nChan; ++c) {
            double gainFactor = 1.0;
            const CtfSensorInfo& sen = info.sensors[c];

            // Calibration as in MNE-C and MNE-Python: 1 / (properGain * qGain); the I/O gain is not applied
            const double gain = sen.properGain * sen.qGain;
            if (gain == 0 || !std::isfinite(gain)) {
                Log::critical("Invalid CTF gain for channel {}.", c + 1);
                return false;
            }
            gainFactor = 1.0 / gain;

            for (int s = 0; s < info.nSamples; ++s) {
                double val = 0.0;
                // CTF datasets typically use 32-bit integers
                const std::int32_t ival = ds.read<std::int32_t>();
                val = static_cast<double>(ival) * gainFactor;
                data(c, colOffset + s) = val;
            }
        }
    }

    if (ds.failed() || !data.allFinite() || data.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max())
        return false;
    Log::info("Read {} channels x {} samples", nChan, totalSamples);
    return true;
}

//=============================================================================================================
// Map CTF sensor type to FIFF channel kind
//=============================================================================================================

// CTF stores the coil table in its own device frame. FIFF uses the Neuromag
// device frame. Only points receive the 19 cm translation (MNE-Python T4).
static bool ctf_meg_geometry(const CtfSensorInfo& sensor, ChannelInfo& channel)
{
    using Axis = std::array<double, 3>;
    if (sensor.nCoils < 1 || sensor.compensationGrade < 0)
        return false;
    const auto& coil = sensor.coils[0];
    Axis origin{coil.x, coil.y, coil.z};
    Axis z{coil.ox, coil.oy, coil.oz};
    const auto norm = [](const Axis& v) {
        return std::hypot(v[0], v[1], v[2]);
    };
    const auto dot = [](const Axis& a, const Axis& b) {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
    };
    const auto size = norm(z);
    const double radius = norm(origin);
    if (!std::isfinite(size) || size < 1e-3 || !std::isfinite(radius) || radius < 1e-3)
        return false;
    for (double& component : z)
        component *= (sensor.properGain > 0 ? -1.0 : 1.0) / size;

    Axis x{};
    bool transverse = false;
    if (sensor.sensorType == CTF_SEN_TYPE_REF_GRAD) {
        if (sensor.nCoils < 2)
            return false;
        const auto& other = sensor.coils[1];
        Axis baseline{coil.x - other.x, coil.y - other.y, coil.z - other.z};
        const double separation = norm(baseline);
        if (!std::isfinite(separation) || separation == 0)
            return false;
        for (double& value : baseline)
            value /= separation;
        transverse = std::abs(dot(baseline, z)) < 1e-3;
        if (transverse) {
            channel.chpos.coil_type = FIFFV_COIL_CTF_REF_GOFF;
            for (std::size_t i = 0; i < 3; ++i)
                origin[i] -= separation * baseline[i] / 2;
            x = baseline;
        }
    }
    if (!transverse) {
        // Match the in-plane axis convention of the CTF reader. Fall back
        // to an orthogonal seed for a normal parallel to a negative axis.
        std::size_t axis = 0;
        if (std::abs(size - std::abs(coil.oz)) >= 1e-5) {
            axis = static_cast<std::size_t>(std::min_element(z.rbegin(), z.rend()).base() - z.begin() - 1);
            if (std::abs(z[axis]) == 1.0)
                axis = (axis + 1) % 3;
        }
        x[axis] = 1;
        const double projection = dot(z, x);
        for (std::size_t i = 0; i < 3; ++i)
            x[i] -= projection * z[i];
        const double length = norm(x);
        if (!(length > 0))
            return false;
        for (double& value : x)
            value /= length;
    }
    const Axis y{z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
    if (norm(origin) > std::numeric_limits<float>::max())
        return false;
    const auto rotate = [](const Axis& v, auto& out, double offset = 0) {
        out[0] = static_cast<float>((v[0] - v[1]) / std::numbers::sqrt2);
        out[1] = static_cast<float>((v[0] + v[1]) / std::numbers::sqrt2);
        out[2] = static_cast<float>(v[2] + offset);
    };
    rotate(origin, channel.chpos.r0, 0.19);
    rotate(x, channel.chpos.ex);
    rotate(y, channel.chpos.ey);
    rotate(z, channel.chpos.ez);
    channel.chpos.coil_type |= sensor.compensationGrade << 16;
    channel.coord_frame = FIFFV_COORD_DEVICE;
    return mne::is_finite(channel.chpos.r0);
}

//=============================================================================================================

static bool mapCtfToFiff(const CtfSensorInfo& sen, ChannelInfo& ch)
{
    ch.ch_name = mne::latin1_to_utf8(std::string_view(sen.name, strnlen(sen.name, CTF_SENSOR_NAME_SIZE)));

    switch (sen.sensorType) {
        case CTF_SEN_TYPE_MEG:
            ch.kind = FIFFV_MEG_CH;
            // The res4 sensor type selects the FIFF coil model, not the number of stored coil positions.
            ch.chpos.coil_type = FIFFV_COIL_CTF_GRAD;
            ch.unit = FIFF_UNIT_T;
            break;

        case CTF_SEN_TYPE_REF_MAG:
            ch.kind = FIFFV_REF_MEG_CH;
            ch.chpos.coil_type = FIFFV_COIL_CTF_REF_MAG;
            ch.unit = FIFF_UNIT_T;
            break;

        case CTF_SEN_TYPE_REF_GRAD:
            ch.kind = FIFFV_REF_MEG_CH;
            ch.chpos.coil_type = FIFFV_COIL_CTF_REF_GRAD;
            ch.unit = FIFF_UNIT_T;
            break;

        case CTF_SEN_TYPE_EEG:
            ch.kind = FIFFV_EEG_CH;
            ch.chpos.coil_type = FIFFV_COIL_EEG;
            ch.unit = FIFF_UNIT_V;
            break;

        case CTF_SEN_TYPE_STIM:
            ch.kind = FIFFV_STIM_CH;
            ch.chpos.coil_type = FIFFV_COIL_NONE;
            ch.unit = FIFF_UNIT_V;
            break;

        default:
            ch.kind = FIFFV_MISC_CH;
            ch.chpos.coil_type = FIFFV_COIL_NONE;
            ch.unit = FIFF_UNIT_V;
            break;
    }

    // Only device-frame MEG geometry is available without a head transform.
    // CTF head coordinates must never masquerade as FIFF head positions.
    if ((ch.kind == FIFFV_MEG_CH || ch.kind == FIFFV_REF_MEG_CH) && !ctf_meg_geometry(sen, ch))
        return false;

    ch.cal = 1.0;
    ch.range = 1.0;
    return true;
}

//=============================================================================================================

/**
 * @return The path of the first non-hidden file in @p dir whose name ends with @p extension, ignoring case, in
 *         case-insensitive name order; empty if there is none.
 */
static std::string ctfFindFile(const std::filesystem::path& dir, const std::string& extension)
{
    // (lower-case name, name) of each candidate; the smallest pair is the first in case-insensitive order
    std::optional<std::pair<std::string, std::string>> first;
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(dir, error)) {
        std::string name = mne::utf8_from_path(entry.path().filename());
        std::string lower = mne::to_lower(name);
        std::error_code typeError;
        if (name.starts_with('.') || !entry.is_regular_file(typeError) || !lower.ends_with(extension))
            continue;
        std::pair<std::string, std::string> candidate(std::move(lower), std::move(name));
        if (!first || candidate < *first)
            first = std::move(candidate);
    }
    if (!first)
        return {};
    return mne::utf8_from_path(dir / mne::path_from_utf8(first->second));
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Convert CTF .ds MEG datasets to FIFF format.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"ds"}, "Input CTF .ds directory.", "dir", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"out"}, "Output FIFF file.", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"sfreq_hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}, {"exclusiveMinimum", 0}}},
                                                  {"trials", JSONObject{{"type", "integer"}}},
                                                  {"samples_per_trial", JSONObject{{"type", "integer"}}},
                                                  {"device_to_head_available", JSONObject{{"type", "boolean"}}}}},
                                      {"required", JSONArray{"file", "channels", "samples", "sfreq_hz", "trials", "samples_per_trial", "device_to_head_available"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_ctf2fiff", PROGRAM_VERSION);

    const std::string dsPath = parser.value("ds");
    const std::string outFile = parser.value("out");

    if (dsPath.empty()) {
        return parser.fail("usage", "--ds is required.");
    }
    if (outFile.empty()) {
        return parser.fail("usage", "--out is required.");
    }

    // Locate res4 and meg4 files in .ds directory
    const std::filesystem::path dsDir = mne::path_from_utf8(dsPath);
    std::error_code dirError;
    if (!std::filesystem::is_directory(dsDir, dirError)) {
        return parser.fail("not_found", std::format("Dataset directory does not exist: {}", dsPath));
    }

    CtfDatasetInfo info;
    info.dsPath = dsPath;

    // Find res4 file
    info.res4Path = ctfFindFile(dsDir, ".res4");
    if (info.res4Path.empty()) {
        return parser.fail("not_found", std::format("No .res4 file found in {}", dsPath));
    }

    // Find meg4 file
    info.meg4Path = ctfFindFile(dsDir, ".meg4");
    if (info.meg4Path.empty()) {
        return parser.fail("not_found", std::format("No .meg4 file found in {}", dsPath));
    }

    const auto output = path_from_utf8(outFile);
    if (std::filesystem::equivalent(output, path_from_utf8(info.res4Path), dirError) ||
        std::filesystem::equivalent(output, path_from_utf8(info.meg4Path), dirError)) {
        return parser.fail("usage", "Choose an output path distinct from the CTF dataset files.");
    }

    Log::info("CTF dataset: {}", dsPath);
    Log::info("  res4: {}", info.res4Path);
    Log::info("  meg4: {}", info.meg4Path);

    // Parse res4 header
    if (!parseRes4(info))
        return parser.fail("format", std::format("Invalid res4 header or sensor table in {}", info.res4Path));

    // Read meg4 data
    MatrixXd data;
    if (!readMeg4Data(info, data))
        return parser.fail("format", std::format("Cannot read all calibrated samples from {}", info.meg4Path));

    // Build Info
    int nChan = info.nChannels;
    Info fiffInfo;
    fiffInfo.sfreq = info.sfreq;
    fiffInfo.nchan = nChan;
    // FIFF DATE_NONE, so readers cannot infer an acquisition time from the new file ID.
    fiffInfo.meas_date[0] = 0;
    fiffInfo.meas_date[1] = std::numeric_limits<fiff_int_t>::max();
    // The res4 coil positions are in CTF device coordinates. Without head
    // localization there is no device-to-head transform to store.

    for (int c = 0; c < nChan; ++c) {
        ChannelInfo ch;
        ch.scanNo = c + 1;
        ch.logNo = c + 1;
        if (!mapCtfToFiff(info.sensors[c], ch)) {
            return parser.fail("format", std::format("Invalid CTF device coil geometry or compensation grade for channel {} ({}).", c + 1, ch.ch_name));
        }
        fiffInfo.chs.push_back(ch);
        fiffInfo.ch_names.push_back(ch.ch_name);
    }

    // Write FIFF output
    std::vector<double> cals;
    auto stream = FIFFStream::start_writing_raw(mne::path_from_utf8(outFile), fiffInfo, cals);
    if (!stream) {
        return parser.fail("io", std::format("Cannot open output: {}", outFile));
    }

    const int nSamples = static_cast<int>(data.cols());
    int chunkSize = 10000;
    for (int start = 0; start < nSamples; start += chunkSize) {
        int end = std::min(start + chunkSize, nSamples);
        MatrixXd chunk = data.block(0, start, nChan, end - start);
        if (!stream->write_raw_buffer(mne::MatrixView<const double>(chunk.data(), static_cast<std::size_t>(chunk.rows()), static_cast<std::size_t>(chunk.cols()))))
            return parser.fail("io", std::format("Cannot write raw data beginning at sample {}.", start));
    }

    stream->finish_writing_raw();
    Log::info("Written FIFF: {} ({} channels, {} samples, {:.1f} Hz)", outFile, nChan, nSamples, info.sfreq);

    parser.print_result(JSONObject{{"file", outFile},
                                   {"channels", nChan},
                                   {"samples", nSamples},
                                   {"sfreq_hz", info.sfreq},
                                   {"trials", info.nTrials},
                                   {"samples_per_trial", info.nSamples},
                                   {"device_to_head_available", !fiffInfo.dev_head_t.empty()}});
    return 0;
}
