//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025-2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2006
 * @brief    Implements mne_insert_4D_comp: merge 4D Magnes compensation channels with Procrustes alignment.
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
#include <Eigen/SVD>
#include <Eigen/LU>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <set>
#include <format>
#include <fstream>
#include <limits>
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

// Parses a number as QString::toDouble: an infinity when it overflows, 0 with @p ok false when it is no number
static double toDouble(std::string_view text, bool& ok)
{
    if (const std::optional<double> value = to_double(text)) {
        ok = true;
        return *value;
    }
    ok = false;
    // to_double rejects a number beyond the double range, for which QString returns an infinity
    const std::string number(trimmed(text));
    char* end = nullptr;
    const double parsed = std::strtod(number.c_str(), &end);
    return !number.empty() && end == number.c_str() + number.size() && std::isinf(parsed) ? parsed : 0.0;
}

//=============================================================================================================

// Parses a number as QString::toFloat: an infinity when it overflows the float range, a signed 0 when it underflows
static float toFloat(std::string_view text, bool& ok)
{
    const double value = toDouble(text, ok);
    if (std::isfinite(value) && std::abs(value) > std::numeric_limits<float>::max()) {
        ok = false;
        return value > 0 ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
    }
    const auto single = static_cast<float>(value);
    if (value != 0.0 && single == 0.0f) {
        ok = false;
    }
    return single;
}

//=============================================================================================================

static bool readSensorPositions(const std::string& filename, MatrixX3f& pos, StringList& names)
{
    std::ifstream file(path_from_utf8(filename));
    if (!file) {
        Log::critical("Cannot open sensor position file: {}", filename);
        return false;
    }
    std::vector<Vector3f> posVec;
    names.clear();
    std::set<std::string> seen;
    std::string raw;
    while (std::getline(file, raw)) {
        const std::string_view line = trimmed(raw);
        if (line.empty() || line.starts_with('#'))
            continue;
        const auto parts = split_whitespace(line);
        if (parts.size() != 4 || !seen.emplace(parts[0]).second)
            return false;
        Vector3f point;
        for (int axis = 0; axis < 3; ++axis) {
            bool ok = false;
            point(axis) = 0.001f * toFloat(parts[axis + 1], ok);
            if (!ok || !std::isfinite(point(axis)))
                return false;
        }
        names.emplace_back(parts[0]);
        posVec.push_back(point);
    }
    if (!file.eof() || posVec.empty())
        return false;
    pos.resize(std::ssize(posVec), 3);
    for (int i = 0; i < std::ssize(posVec); i++)
        pos.row(i) = posVec[i].transpose();
    return true;
}

//=============================================================================================================

static Matrix4f procrustes(const MatrixX3f& source, const MatrixX3f& target)
{
    // Procrustes alignment: find rotation + translation to map source onto target
    // Both matrices should have the same number of rows (corresponding points)

    // Centroids
    Vector3f centS = source.colwise().mean();
    Vector3f centT = target.colwise().mean();

    // Center the point sets
    MatrixX3f srcCentered = source.rowwise() - centS.transpose();
    MatrixX3f tgtCentered = target.rowwise() - centT.transpose();

    // Compute the cross-covariance matrix
    Matrix3f H = srcCentered.transpose() * tgtCentered;

    // SVD
    JacobiSVD<Matrix3f> svd(H, ComputeFullU | ComputeFullV);
    Matrix3f U = svd.matrixU();
    Matrix3f V = svd.matrixV();

    // Handle reflection
    float d = (V * U.transpose()).determinant();
    Matrix3f S = Matrix3f::Identity();
    if (d < 0)
        S(2, 2) = -1.0f;

    // Rotation
    Matrix3f R = V * S * U.transpose();

    // Translation
    Vector3f t = centT - R * centS;

    // Build 4x4 transform
    Matrix4f T = Matrix4f::Identity();
    T.block<3, 3>(0, 0) = R;
    T.block<3, 1>(0, 3) = t;
    return T;
}

//=============================================================================================================

static bool readRefData(const std::string& filename, MatrixXf& refData, int& nChannels, int& nSamples, std::string* message = nullptr)
{
    const auto reject = [message](const std::string& error) {
        if (message)
            *message = error;
        else
            Log::critical("{}", error);
        return false;
    };
    std::ifstream file(path_from_utf8(filename));
    if (!file)
        return reject(std::format("Cannot open reference data file: {}", filename));
    std::vector<float> samples;
    std::string raw;
    nChannels = 0;
    nSamples = 0;
    int lineNumber = 0;
    while (std::getline(file, raw)) {
        ++lineNumber;
        const std::string_view line = trimmed(raw);
        if (line.empty() || line.starts_with('#'))
            continue;
        const auto fields = split_whitespace(line);
        if (nChannels == 0)
            nChannels = static_cast<int>(fields.size());
        if (nChannels <= 0 || std::ssize(fields) != nChannels)
            return reject(std::format("{} line {}: expected {} reference channels, got {}.", filename, lineNumber, nChannels, fields.size()));
        for (auto field : fields) {
            bool ok = false;
            const float value = toFloat(field, ok);
            if (!ok || !std::isfinite(value))
                return reject(std::format("No data in reference file {} can be merged: invalid sample '{}' on line {}.", filename, field, lineNumber));
            samples.push_back(value);
        }
        ++nSamples;
    }
    if (!file.eof() || samples.empty())
        return reject(std::format("No data in reference file {}", filename));
    refData = Map<const MatrixXf>(samples.data(), nChannels, nSamples);
    Log::info("Read reference data: {} channels x {} samples", nChannels, nSamples);
    return true;
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Merge 4D Magnes WH3600 compensation data with a FIFF file.\n\nSupports Procrustes alignment of sensor positions.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"in"}, "Input FIFF file with MEG data.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"ref"}, "One row per raw sample, one column per reference channel (T).", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"refpos"}, "Rows of name x y z in mm, in reference column order, followed by any alignment landmarks.", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"out"}, "Output FIFF file.", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_option({{"megpos"}, "Matching landmark names and device x y z in mm for rigid alignment.", "file", {}, CommandLineValueInfo::input_file()});
    const JSONObject integer{{"type", "integer"}};
    const JSONObject point{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 3}, {"maxItems", 3}, {"x-unit", "m"}};
    parser.add_json_option(JSONObject{{"type", "object"}, {"properties", JSONObject{{"file", JSONObject{{"type", "string"}}}, {"channels", integer}, {"reference_channels", integer}, {"samples", integer}, {"sampling_rate_Hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}}}, {"first_sample", integer}, {"last_sample", integer}, {"reference_names", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}}}, {"reference_unit", JSONObject{{"type", "string"}}}, {"device_positions_m", JSONObject{{"type", "array"}, {"items", point}}}, {"landmarks", integer}, {"alignment_rms_m", JSONObject{{"type", "number"}, {"x-unit", "m"}}}}}, {"required", JSONArray{"file", "channels", "reference_channels", "samples", "sampling_rate_Hz", "first_sample", "last_sample", "reference_names", "reference_unit", "device_positions_m", "landmarks"}}});
    parser.set_effects({"write_file"});
    parser.process(argc, argv, "mne_insert_4D_comp", PROGRAM_VERSION);

    const std::string inFile = parser.value("in");
    const std::string refFile = parser.value("ref");
    const std::string refPosFile = parser.value("refpos");
    const std::string megPosFile = parser.value("megpos");
    const std::string outFile = parser.value("out");

    if (inFile.empty() || refFile.empty() || outFile.empty())
        return parser.fail("usage", "Required: --in, --ref, --out");
    for (const auto& source : {inFile, refFile, refPosFile, megPosFile}) {
        std::error_code ec;
        if (!source.empty() && std::filesystem::equivalent(path_from_utf8(source), path_from_utf8(outFile), ec))
            return parser.fail("usage", "Use an --out file distinct from the recording and reference inputs.");
    }

    auto rawRead = read_raw_fif(path_from_utf8(inFile));
    if (!rawRead)
        return parser.fail(rawRead.error());
    Raw& raw = *rawRead;
    if (raw.info.empty() || !std::isfinite(raw.info.sfreq) || raw.info.sfreq <= 0 || raw.last_samp < raw.first_samp)
        return parser.fail("format", "The FIFF recording has no valid data or sampling rate.");
    MatrixXf refData;
    int nRefCh = 0, nRefSamp = 0;
    std::string message;
    if (!readRefData(refFile, refData, nRefCh, nRefSamp, &message))
        return parser.fail("format", message);
    const auto expected = static_cast<long long>(raw.last_samp) - raw.first_samp + 1;
    if (nRefSamp != expected)
        return parser.fail("format", std::format("Expected {} reference samples, one per raw sample starting at {}, got {}.", expected, raw.first_samp, nRefSamp));

    MatrixX3f refPos;
    StringList refNames;
    if (!refPosFile.empty() && (!readSensorPositions(refPosFile, refPos, refNames) || refPos.rows() < nRefCh))
        return parser.fail("format", std::format("Expected a unique name and x y z in mm for every reference in {}.", refPosFile));
    int landmarks = 0;
    double rms = 0;
    if (!megPosFile.empty()) {
        MatrixX3f target;
        StringList names;
        if (refPosFile.empty() || !readSensorPositions(megPosFile, target, names) || target.rows() < 3)
            return parser.fail("format", "Supply --refpos and at least three matching non-collinear --megpos landmarks in device coordinates (mm).");
        landmarks = static_cast<int>(names.size());
        MatrixX3f source(landmarks, 3);
        for (int k = 0; k < landmarks; ++k) {
            const auto row = std::ranges::find(refNames, names[k]);
            if (row == refNames.end())
                return parser.fail("format", std::format("Missing matching landmark {} in {}.", names[k], refPosFile));
            source.row(k) = refPos.row(row - refNames.begin());
        }
        for (const auto* points : {&source, &target}) {
            const MatrixX3f centered = points->rowwise() - points->colwise().mean();
            if (centered.fullPivLu().rank() < 2)
                return parser.fail("format", "Alignment requires non-collinear landmarks.");
        }
        const Matrix4f transform = procrustes(source, target);
        const auto applyTransform = [&transform](const MatrixX3f& points) -> MatrixX3f {
            return (points * transform.topLeftCorner<3, 3>().transpose()).rowwise() + transform.topRightCorner<3, 1>().transpose();
        };
        rms = std::sqrt((applyTransform(source) - target).cast<double>().squaredNorm() / landmarks);
        refPos = applyTransform(refPos);
        if (!refPos.allFinite() || !std::isfinite(rms))
            return parser.fail("format", "Cannot derive a finite rigid sensor alignment.");
        Log::info("Aligned {} landmarks, RMS residual {:.6g} mm.", landmarks, rms * 1000.0);
    }
    JSONArray referenceNames, positions;
    std::vector<ChannelInfo> refChs;
    for (int k = 0; k < nRefCh; k++) {
        ChannelInfo ch;
        ch.scanNo = raw.info.nchan + k + 1;
        ch.logNo = k + 1;
        ch.kind = FIFFV_REF_MEG_CH;
        ch.range = 1.0f;
        ch.cal = 1.0f;
        ch.chpos.coil_type = 4003; // FIFFV_COIL_MAGNES_REF_MAG
        ch.unit = FIFF_UNIT_T;
        ch.unit_mul = FIFF_UNITM_NONE;
        ch.ch_name = std::format("REF{:03}", k + 1);
        if (std::ranges::find(raw.info.ch_names, ch.ch_name) != raw.info.ch_names.end())
            return parser.fail("format", std::format("{} already exists in the source recording.", ch.ch_name));
        if (!refPosFile.empty()) {
            for (int axis = 0; axis < 3; ++axis)
                ch.chpos.r0[axis] = refPos(k, axis);
            positions.append(JSONArray{refPos(k, 0), refPos(k, 1), refPos(k, 2)});
        }
        referenceNames += ch.ch_name;
        refChs.push_back(ch);
    }
    auto info = raw.info;
    for (const auto& ch : refChs) {
        info.chs.push_back(ch);
        info.ch_names.push_back(ch.ch_name);
    }
    info.nchan += nRefCh;
    std::vector<double> cals;
    auto stream = FIFFStream::start_writing_raw(path_from_utf8(outFile), info, cals);
    if (!stream)
        return parser.fail("io", std::format("Cannot create output file {}.", outFile));
    fiff_int_t first = raw.first_samp;
    stream->write_int(FIFF_FIRST_SAMPLE, &first);
    mne::Matrix<double> data;
    std::vector<double> times;
    const int chunk = std::max(1, 1000000 / info.nchan);
    for (int offset = 0; offset < nRefSamp;) {
        const int count = std::min(chunk, nRefSamp - offset);
        const int start = first + offset;
        if (!raw.read_raw_segment(data, times, start, start + (count - 1)) || static_cast<Eigen::Index>(data.extent(1)) != count || static_cast<Eigen::Index>(data.extent(0)) != raw.info.nchan)
            return parser.fail("io", std::format("Cannot read {} samples at {} from {}.", count, start, inFile));
        MatrixXd merged(info.nchan, count);
        merged.topRows(raw.info.nchan) = Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1)));
        merged.bottomRows(nRefCh) = refData.middleCols(offset, count).cast<double>();
        if (!stream->write_raw_buffer(mne::MatrixView<const double>(merged.data(), static_cast<std::size_t>(merged.rows()), static_cast<std::size_t>(merged.cols())), cals))
            return parser.fail("io", std::format("Cannot write the merged samples at {} to {}.", start, outFile));
        offset += count;
    }
    stream->finish_writing_raw(&raw.annotations, raw.info.meas_date);
    Log::info("Wrote {} original and {} reference channels ({} samples) to {}", raw.info.nchan, nRefCh, nRefSamp, outFile);
    JSONObject result{{"file", outFile}, {"channels", info.nchan}, {"reference_channels", nRefCh}, {"samples", nRefSamp}, {"sampling_rate_Hz", info.sfreq}, {"first_sample", raw.first_samp}, {"last_sample", raw.last_samp}, {"reference_names", referenceNames}, {"reference_unit", "T"}, {"device_positions_m", positions}, {"landmarks", landmarks}};
    if (landmarks)
        result["alignment_rms_m"] = rms;
    parser.print_result(result);
    return 0;
}
