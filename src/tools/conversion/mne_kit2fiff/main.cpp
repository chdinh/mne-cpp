//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2006
 * @brief    Convert KIT/Ricoh (Yokogawa) .sqd/.con MEG data to FIFF format.
 *
 *           Reads KIT system data with an optional sensor layout file and
 *           HPI coil definitions for coordinate system alignment, then
 *           writes a FIFF raw file.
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
#include <Eigen/SVD>
#include <Eigen/LU>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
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

// KIT system constants
constexpr auto KIT_HEADER_SIZE = 16384; // Typical header size
constexpr auto KIT_SYSTEM_ID_OFFSET = 16;
constexpr auto KIT_NCHAN_OFFSET = 128;
constexpr auto KIT_SFREQ_OFFSET = 136;
constexpr auto KIT_NSAMP_OFFSET = 144;
constexpr auto KIT_DATA_OFFSET_OFFSET = 152; // offset to data start

//=============================================================================================================
// Structures
//=============================================================================================================

struct KitCoilDef
{
    Vector3d position;    // in m (KIT device coords)
    Vector3d orientation; // unit normal
};

struct KitSensorInfo
{
    std::string name;
    int type; // 1=MEG, 2=ref, 3=trigger, 0=misc
    KitCoilDef coil;
    double gain;
};

struct KitDatasetInfo
{
    int nChannels;
    int nSamples;
    double sfreq;
    int dataOffset; // byte offset to data in sqd file
    int systemId;
    std::vector<KitSensorInfo> sensors;
};

//=============================================================================================================
// Little-endian file reader
//=============================================================================================================

/**
 * Tracks failed reads and seeks in the little-endian KIT stream.
 */
class KitLittleEndianReader
{
public:
    explicit KitLittleEndianReader(const std::string& path)
    : m_stream(mne::FileByteStream::open(mne::path_from_utf8(path), mne::FileByteStream::Mode::Read))
    {
    }

    bool isOpen() const
    {
        return m_stream != nullptr;
    }

    void seek(std::uint64_t position)
    {
        if (!m_stream->seek(position))
            m_failed = true;
    }

    std::uint64_t size() const
    {
        return m_stream->size();
    }

    template<typename T>
    T read()
    {
        T value{};
        if (!m_stream->read_little_endian(value))
            m_failed = true;
        return value;
    }

    bool failed() const
    {
        return m_failed;
    }

private:
    std::unique_ptr<mne::FileByteStream> m_stream;
    bool m_failed = false;
};

//=============================================================================================================
// Parse KIT .sqd header
//=============================================================================================================

static bool parseSqdHeader(const std::string& sqdPath, KitDatasetInfo& info)
{
    KitLittleEndianReader ds(sqdPath);
    if (!ds.isOpen()) {
        Log::critical("Cannot open SQD file: {}", sqdPath);
        return false;
    }

    // Read system ID
    ds.seek(KIT_SYSTEM_ID_OFFSET);
    info.systemId = ds.read<std::int32_t>();

    // Read number of channels
    ds.seek(KIT_NCHAN_OFFSET);
    info.nChannels = ds.read<std::int32_t>();

    // Read sample rate
    ds.seek(KIT_SFREQ_OFFSET);
    info.sfreq = ds.read<double>();

    // Read number of samples
    ds.seek(KIT_NSAMP_OFFSET);
    info.nSamples = ds.read<std::int32_t>();

    // Read data offset
    ds.seek(KIT_DATA_OFFSET_OFFSET);
    info.dataOffset = ds.read<std::int32_t>();
    if (info.dataOffset <= 0)
        info.dataOffset = KIT_HEADER_SIZE;

    Log::info("KIT dataset: system={}, {} channels, {} samples, {:.1f} Hz", info.systemId, info.nChannels, info.nSamples, info.sfreq);

    // The 16-bit samples must lie inside the file; anything else is not this layout (e.g. a KIT/Ricoh file with a
    // directory header as mne.io.read_raw_kit reads it)
    const std::uint64_t dataBytes = 2ull * static_cast<std::uint64_t>(std::max(info.nChannels, 0)) * static_cast<std::uint64_t>(std::max(info.nSamples, 0));
    if (ds.failed() || info.nChannels <= 0 || info.nSamples <= 0 || !(info.sfreq > 0.0) || info.sfreq > std::numeric_limits<float>::max() || info.sfreq < std::numeric_limits<float>::min() || info.dataOffset < KIT_DATA_OFFSET_OFFSET + 4 || static_cast<std::uint64_t>(info.dataOffset) + dataBytes > ds.size()) {
        Log::critical("Unsupported SQD header in {}: {} channels, {} samples, {} Hz, data at {} in {} bytes", sqdPath,
                      info.nChannels, info.nSamples, info.sfreq, info.dataOffset, ds.size());
        return false;
    }

    // Initialize sensors with default info
    for (int c = 0; c < info.nChannels; ++c) {
        KitSensorInfo sen;
        sen.name = std::format("MEG {:03}", c + 1);
        sen.type = (c < 160) ? 1 : 0; // First 160 are typically MEG
        sen.gain = 1.0;
        sen.coil.position = Vector3d::Zero();
        sen.coil.orientation = Vector3d(0, 0, 1);
        info.sensors.push_back(sen);
    }

    return true;
}

//=============================================================================================================
// Read sensor layout file (tab/space-delimited: idx x y z ox oy oz)
//=============================================================================================================

/** @return @p text as a number, NaN if invalid. Validate coordinates before fitting. */
static double kitToDouble(std::string_view text)
{
    return mne::to_double(text).value_or(std::numeric_limits<double>::quiet_NaN());
}

//=============================================================================================================

static bool readSensorLayout(const std::string& snsPath, KitDatasetInfo& info)
{
    std::ifstream in(mne::path_from_utf8(snsPath));
    if (!in) {
        Log::critical("Cannot open sensor file: {}", snsPath);
        return false;
    }

    int count = 0;

    std::string rawLine;
    while (std::getline(in, rawLine)) {
        const std::string_view line = mne::trimmed(rawLine);
        if (line.empty() || line.starts_with('#') || line.starts_with('%'))
            continue;

        const std::vector<std::string_view> parts = mne::split_whitespace(line);
        if (parts.size() < 7)
            continue;

        const int index = mne::to_int(parts[0]).value_or(0);
        if (index <= 0 || index > info.nChannels)
            continue;
        const int idx = index - 1; // 1-based to 0-based

        // Positions in mm, convert to m
        info.sensors[idx].coil.position(0) = kitToDouble(parts[1]) * 0.001;
        info.sensors[idx].coil.position(1) = kitToDouble(parts[2]) * 0.001;
        info.sensors[idx].coil.position(2) = kitToDouble(parts[3]) * 0.001;
        info.sensors[idx].coil.orientation(0) = kitToDouble(parts[4]);
        info.sensors[idx].coil.orientation(1) = kitToDouble(parts[5]);
        info.sensors[idx].coil.orientation(2) = kitToDouble(parts[6]);
        auto& coil = info.sensors[idx].coil;
        if (!coil.position.allFinite() || coil.position.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max() ||
            !coil.orientation.allFinite() || !std::isfinite(coil.orientation.norm()) || !(coil.orientation.norm() > 0))
            return false;
        coil.orientation.normalize();
        info.sensors[idx].type = 1; // MEG channel
        count++;
    }

    Log::info("Read {} sensor positions from {}", count, snsPath);
    return count > 0 && !in.bad();
}

//=============================================================================================================
// Read HPI coil positions and compute Procrustes alignment (device->head transform)
//=============================================================================================================

static bool computeDevHeadTransform(const std::string& hpiPath, mne::Transform& trans)
{
    // HPI file format: pairs of device and head coordinate lines
    // A row of six coordinates (device then head, in mm), or two successive rows of three.
    std::ifstream in(mne::path_from_utf8(hpiPath));
    if (!in) {
        Log::info("Warning: Cannot open HPI file: {}", hpiPath);
        return false;
    }

    std::vector<Vector3d> devicePts;
    std::vector<Vector3d> headPts;

    std::string rawLine;
    while (std::getline(in, rawLine)) {
        const std::string_view line = mne::trimmed(rawLine);
        if (line.empty() || line.starts_with('#'))
            continue;

        const std::vector<std::string_view> parts = mne::split_whitespace(line);
        if (parts.size() == 6 && devicePts.size() == headPts.size()) {
            // Format: dev_x dev_y dev_z head_x head_y head_z
            Vector3d dev, head;
            dev(0) = kitToDouble(parts[0]) * 0.001; // mm to m
            dev(1) = kitToDouble(parts[1]) * 0.001;
            dev(2) = kitToDouble(parts[2]) * 0.001;
            head(0) = kitToDouble(parts[3]) * 0.001;
            head(1) = kitToDouble(parts[4]) * 0.001;
            head(2) = kitToDouble(parts[5]) * 0.001;
            devicePts.push_back(dev);
            headPts.push_back(head);
        } else if (parts.size() == 3) {
            // Alternating device/head lines
            Vector3d pt;
            pt(0) = kitToDouble(parts[0]) * 0.001;
            pt(1) = kitToDouble(parts[1]) * 0.001;
            pt(2) = kitToDouble(parts[2]) * 0.001;
            if (devicePts.size() <= headPts.size())
                devicePts.push_back(pt);
            else
                headPts.push_back(pt);
        } else {
            return false;
        }
    }
    if (in.bad() || devicePts.size() != headPts.size())
        return false;
    const int nPts = static_cast<int>(std::min(devicePts.size(), headPts.size()));
    if (nPts < 3) {
        Log::info("Warning: Need at least 3 HPI points, got {}", nPts);
        return false;
    }

    // Procrustes alignment: find rotation R and translation t such that
    // head = R * device + t  (minimizing least squares)

    // Compute centroids
    Vector3d devCenter = Vector3d::Zero();
    Vector3d headCenter = Vector3d::Zero();
    for (int i = 0; i < nPts; ++i) {
        if (!devicePts[i].allFinite() || !headPts[i].allFinite())
            return false;
        devCenter += devicePts[i];
        headCenter += headPts[i];
    }
    devCenter /= nPts;
    headCenter /= nPts;

    // Center the points
    MatrixXd D(3, nPts), H(3, nPts);
    for (int i = 0; i < nPts; ++i) {
        D.col(i) = devicePts[i] - devCenter;
        H.col(i) = headPts[i] - headCenter;
    }

    // SVD of cross-covariance: H * D^T = U * S * V^T
    Matrix3d crossCov = H * D.transpose();
    if (!crossCov.allFinite())
        return false;
    JacobiSVD<Matrix3d> svd(crossCov, ComputeFullU | ComputeFullV);
    if (svd.info() != Success || svd.rank() < 2)
        return false;
    Matrix3d U = svd.matrixU();
    Matrix3d V = svd.matrixV();

    // Handle reflection
    double det = (U * V.transpose()).determinant();
    Matrix3d S = Matrix3d::Identity();
    if (det < 0)
        S(2, 2) = -1.0;

    Matrix3d R = U * S * V.transpose();
    Vector3d t = headCenter - R * devCenter;

    // Build 4x4 transform
    trans.from = FIFFV_COORD_DEVICE;
    trans.to = FIFFV_COORD_HEAD;
    trans.trans = Matrix4f::Identity();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            trans.trans(i, j) = static_cast<float>(R(i, j));
        trans.trans(i, 3) = static_cast<float>(t(i));
    }

    // Inverse
    Matrix3d Ri = R.transpose();
    Vector3d ti = -Ri * t;
    trans.invtrans = Matrix4f::Identity();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            trans.invtrans(i, j) = static_cast<float>(Ri(i, j));
        trans.invtrans(i, 3) = static_cast<float>(ti(i));
    }

    // Compute alignment error
    double rms = 0.0;
    for (int i = 0; i < nPts; ++i) {
        Vector3d fitted = R * devicePts[i] + t;
        rms += (fitted - headPts[i]).squaredNorm();
    }
    rms = sqrt(rms / nPts);
    if (!std::isfinite(rms) || !trans.trans.allFinite() || !trans.invtrans.allFinite())
        return false;
    Log::info("HPI alignment: {} points, RMS error: {:.2f} mm", nPts, rms * 1000.0);

    return true;
}

//=============================================================================================================
// Read KIT .sqd data
//=============================================================================================================

static bool readSqdData(const std::string& sqdPath, const KitDatasetInfo& info, MatrixXd& data)
{
    KitLittleEndianReader ds(sqdPath);
    if (!ds.isOpen()) {
        Log::critical("Cannot open SQD: {}", sqdPath);
        return false;
    }

    ds.seek(static_cast<std::uint64_t>(info.dataOffset));

    int nChan = info.nChannels;
    int nSamp = info.nSamples;
    data.resize(nChan, nSamp);

    // KIT data is typically stored as 16-bit integers, channel-interleaved
    for (int s = 0; s < nSamp; ++s) {
        for (int c = 0; c < nChan; ++c) {
            const std::int16_t val = ds.read<std::int16_t>();
            data(c, s) = static_cast<double>(val) * info.sensors[c].gain;
        }
    }

    if (ds.failed())
        return false;
    Log::info("Read {} channels x {} samples", nChan, nSamp);
    return true;
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Convert KIT/Ricoh .sqd/.con MEG data to FIFF format.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"sqd"}, "Input KIT .sqd or .con file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"sns"}, "Sensor layout definition file.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"hpi"}, "Paired device and head coordinates of at least three noncollinear HPI coils (mm).", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"out"}, "Output FIFF file.", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_option({{"stim"}, "Comma-separated zero-based stimulus channel indices.", "list", {}});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"sfreq_hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}, {"exclusiveMinimum", 0}}},
                                                  {"device_to_head_available", JSONObject{{"type", "boolean"}}},
                                                  {"system_id", JSONObject{{"type", "integer"}}},
                                                  {"stim_channels", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "integer"}}}}}}},
                                      {"required", JSONArray{"file", "channels", "samples", "sfreq_hz", "device_to_head_available", "system_id", "stim_channels"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_kit2fiff", PROGRAM_VERSION);

    const std::string sqdFile = parser.value("sqd");
    const std::string snsFile = parser.value("sns");
    const std::string hpiFile = parser.value("hpi");
    const std::string outFile = parser.value("out");
    std::vector<int> stimChannels;
    if (parser.is_set("stim")) {
        for (const std::string& p : mne::split(parser.value("stim"), ',')) {
            const auto idx = mne::to_int(mne::trimmed(p));
            if (!idx)
                return parser.fail("usage", "Supply comma-separated integer channel indices with --stim.");
            stimChannels.push_back(*idx);
        }
    }

    if (sqdFile.empty()) {
        return parser.fail("usage", "--sqd is required.");
    }
    if (outFile.empty()) {
        return parser.fail("usage", "--out is required.");
    }

    std::error_code fileError;
    for (const auto& source : {sqdFile, snsFile, hpiFile}) {
        if (!source.empty() && std::filesystem::equivalent(path_from_utf8(source), path_from_utf8(outFile), fileError))
            return parser.fail("usage", "Choose an output path distinct from the recording, layout and HPI files.");
    }

    // Parse SQD header
    KitDatasetInfo info;
    if (!parseSqdHeader(sqdFile, info))
        return parser.fail("format", std::format("Unsupported SQD header or incomplete recording: {}", sqdFile));

    // Read optional sensor layout
    if (!snsFile.empty()) {
        if (!readSensorLayout(snsFile, info))
            return parser.fail("format", std::format("Invalid KIT sensor layout: {}", snsFile));
    }

    // Mark stimulus channels
    for (int idx : stimChannels) {
        if (idx >= 0 && idx < info.nChannels)
            info.sensors[idx].type = 3; // stimulus
    }

    JSONArray stimulus;
    for (int c = 0; c < info.nChannels; ++c) {
        if (info.sensors[c].type == 3)
            stimulus.append(c);
    }
    if (parser.is_set("stim") && stimulus.size() == 0)
        return parser.fail("usage", "No --stim index lies inside the recording.");

    // A missing transform cannot establish alignment between device and head coordinates.
    mne::Transform devHeadTrans;
    if (!hpiFile.empty() && !computeDevHeadTransform(hpiFile, devHeadTrans))
        return parser.fail("format", std::format("Expected at least three finite, paired, noncollinear HPI points in {}.", hpiFile));

    // Read data
    MatrixXd data;
    if (!readSqdData(sqdFile, info, data))
        return parser.fail("io", std::format("Cannot read KIT data from {}", sqdFile));

    // Build Info
    int nChan = info.nChannels;
    Info fiffInfo;
    fiffInfo.sfreq = info.sfreq;
    fiffInfo.nchan = nChan;
    // FIFF DATE_NONE, so readers cannot infer an acquisition time from the new file ID.
    fiffInfo.meas_date[0] = 0;
    fiffInfo.meas_date[1] = std::numeric_limits<fiff_int_t>::max();
    fiffInfo.dev_head_t = devHeadTrans;

    for (int c = 0; c < nChan; ++c) {
        ChannelInfo ch;
        ch.scanNo = c + 1;
        ch.logNo = c + 1;
        ch.ch_name = info.sensors[c].name;
        ch.cal = 1.0;
        ch.range = 1.0;

        switch (info.sensors[c].type) {
            case 1: // MEG
                ch.kind = FIFFV_MEG_CH;
                ch.chpos.coil_type = FIFFV_COIL_KIT_GRAD;
                ch.unit = FIFF_UNIT_T;
                break;
            case 2: // Reference
                ch.kind = FIFFV_REF_MEG_CH;
                ch.chpos.coil_type = FIFFV_COIL_KIT_GRAD;
                ch.unit = FIFF_UNIT_T;
                break;
            case 3: // Stimulus
                ch.kind = FIFFV_STIM_CH;
                ch.chpos.coil_type = FIFFV_COIL_NONE;
                ch.unit = FIFF_UNIT_V;
                break;
            default: // Misc
                ch.kind = FIFFV_MISC_CH;
                ch.chpos.coil_type = FIFFV_COIL_NONE;
                ch.unit = FIFF_UNIT_V;
                break;
        }

        // Set coil position
        ch.chpos.r0(0) = static_cast<float>(info.sensors[c].coil.position(0));
        ch.chpos.r0(1) = static_cast<float>(info.sensors[c].coil.position(1));
        ch.chpos.r0(2) = static_cast<float>(info.sensors[c].coil.position(2));
        ch.chpos.ez(0) = static_cast<float>(info.sensors[c].coil.orientation(0));
        ch.chpos.ez(1) = static_cast<float>(info.sensors[c].coil.orientation(1));
        ch.chpos.ez(2) = static_cast<float>(info.sensors[c].coil.orientation(2));

        fiffInfo.chs.push_back(ch);
        fiffInfo.ch_names.push_back(ch.ch_name);
    }

    // Write FIFF
    Eigen::RowVectorXd cals;
    auto stream = FIFFStream::start_writing_raw(mne::path_from_utf8(outFile), fiffInfo, cals);
    if (!stream) {
        return parser.fail("io", std::format("Cannot open output: {}", outFile));
    }

    const int nSamples = static_cast<int>(data.cols());
    for (int start = 0; start < nSamples;) {
        const int count = std::min(10000, nSamples - start);
        if (!stream->write_raw_buffer(data.middleCols(start, count)))
            return parser.fail("io", std::format("Cannot write {} at sample {}.", outFile, start));
        start += count;
    }

    stream->finish_writing_raw();
    Log::info("Written FIFF: {} ({} channels, {} samples, {:.1f} Hz)", outFile, nChan, nSamples, info.sfreq);

    parser.print_result(JSONObject{{"file", outFile},
                                   {"channels", nChan},
                                   {"samples", nSamples},
                                   {"sfreq_hz", info.sfreq},
                                   {"device_to_head_available", !devHeadTrans.empty()},
                                   {"system_id", info.systemId},
                                   {"stim_channels", stimulus}});
    return 0;
}
