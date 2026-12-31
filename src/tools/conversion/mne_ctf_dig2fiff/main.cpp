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
 * @brief    Convert CTF Polhemus digitization data to FIFF and hpts formats.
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
#include <Eigen/Geometry>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <optional>
#include <ostream>
#include <print>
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

//=============================================================================================================

struct CtfDigPoint
{
    int kind; // FIFFV_POINT_CARDINAL, FIFFV_POINT_HPI, FIFFV_POINT_EXTRA, FIFFV_POINT_EEG
    int ident;
    float r[3]; // position in meters
};

//=============================================================================================================

/**
 * @return @p text as a float, or nothing if it is not a number or out of float range.
 */
static std::optional<float> ctfDigToFloat(std::string_view text)
{
    const std::optional<double> value = mne::to_double(text);
    if (!value)
        return std::nullopt;
    if (std::isinf(*value) || std::isnan(*value))
        return static_cast<float>(*value);
    if (std::abs(*value) > static_cast<double>(std::numeric_limits<float>::max()))
        return std::nullopt;
    const float result = static_cast<float>(*value);
    if (*value != 0.0 && result == 0.0f)
        return std::nullopt;
    return result;
}

//=============================================================================================================

/**
 * Read CTF digitization text file.
 * Format: one point per line with x y z coordinates in cm.
 * First three points are fiducials (nasion, left ear, right ear).
 */
static std::vector<CtfDigPoint> readCtfDig(const std::string& filename, [[maybe_unused]] bool numFids)
{
    std::vector<CtfDigPoint> points;
    std::ifstream in(mne::path_from_utf8(filename));
    if (!in) {
        Log::critical("Cannot open CTF digitization file: {}", filename);
        return points;
    }

    int lineNo = 0;
    std::string rawLine;
    while (std::getline(in, rawLine)) {
        const std::string_view line = mne::trimmed(rawLine);
        if (line.empty() || line.starts_with('#'))
            continue;

        const std::vector<std::string_view> parts = mne::split_whitespace(line);
        if (parts.size() < 3) {
            if (lineNo < 3)
                return {};
            continue;
        }

        const std::optional<float> x = ctfDigToFloat(parts[0]);
        const std::optional<float> y = ctfDigToFloat(parts[1]);
        const std::optional<float> z = ctfDigToFloat(parts[2]);
        if (!x || !y || !z) {
            if (lineNo < 3)
                return {};
            continue;
        }
        if (!std::isfinite(*x) || !std::isfinite(*y) || !std::isfinite(*z))
            return {};

        CtfDigPoint p;
        // Convert from cm to meters
        p.r[0] = *x / 100.0f;
        p.r[1] = *y / 100.0f;
        p.r[2] = *z / 100.0f;

        if (lineNo < 3) {
            // First three points are fiducials: nasion, left and right auricular, with the FIFF identifiers. With
            // --numfids MNE-C reads fiducials labelled 1, 2, 3 instead of by name; the output is the same.
            constexpr std::array<int, 3> fiducials = {FIFFV_POINT_NASION, FIFFV_POINT_LPA, FIFFV_POINT_RPA};
            p.kind = FIFFV_POINT_CARDINAL;
            p.ident = fiducials[static_cast<std::size_t>(lineNo)];
        } else {
            p.kind = FIFFV_POINT_EXTRA;
            p.ident = lineNo - 3 + 1;
        }

        points.push_back(p);
        lineNo++;
    }

    return points;
}

//=============================================================================================================

/**
 * Compute head coordinate transform from fiducial points (nasion, LPA, RPA), like
 * mne.transforms.get_ras_to_neuromag_trans. The Neuromag head coordinate system:
 *   X axis from LPA toward RPA
 *   Origin where the X axis meets its perpendicular through the nasion
 *   Y axis toward the nasion
 *   Z axis up (x cross y)
 */
static bool computeHeadTransform(const CtfDigPoint& nasion, const CtfDigPoint& lpa, const CtfDigPoint& rpa,
                                 Matrix4f& trans)
{
    Vector3f n(nasion.r[0], nasion.r[1], nasion.r[2]);
    Vector3f l(lpa.r[0], lpa.r[1], lpa.r[2]);
    Vector3f r(rpa.r[0], rpa.r[1], rpa.r[2]);

    if (!n.allFinite() || !l.allFinite() || !r.allFinite() || (r - l).squaredNorm() <= 0)
        return false;
    Vector3f ex = (r - l).normalized();
    Vector3f origin = l + (n - l).dot(ex) * ex;
    // A nasion on the auricular axis leaves the superior direction undefined.
    const float scale = std::max((n - l).norm(), (r - l).norm());
    if ((n - origin).norm() <= std::numeric_limits<float>::epsilon() * scale)
        return false;
    Vector3f ey = (n - origin).normalized();
    Vector3f ez = ex.cross(ey);
    if (!ez.allFinite() || std::abs(ez.squaredNorm() - 1.0f) > 1e-5f)
        return false;
    ey = ez.cross(ex).normalized();
    ez = ex.cross(ey);

    trans = Matrix4f::Identity();
    trans(0, 0) = ex(0);
    trans(0, 1) = ex(1);
    trans(0, 2) = ex(2);
    trans(1, 0) = ey(0);
    trans(1, 1) = ey(1);
    trans(1, 2) = ey(2);
    trans(2, 0) = ez(0);
    trans(2, 1) = ez(1);
    trans(2, 2) = ez(2);
    trans(0, 3) = -ex.dot(origin);
    trans(1, 3) = -ey.dot(origin);
    trans(2, 3) = -ez.dot(origin);

    return true;
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Convert CTF Polhemus digitization data to FIFF and hpts formats.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"ctf"}, "CTF digitization text file.", "name", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"fif"}, "Output FIFF file.", "name", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"hpts"}, "Output hpts file.", "name", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"numfids"}, "Fiducials are numbered (1=nasion, 2=left, 3=right).", {}, {}});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"files", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}, {"minItems", 1}}},
                                                  {"points", JSONObject{{"type", "integer"}}},
                                                  {"fiff_coord_frame", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"files", "points", "fiff_coord_frame"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_ctf_dig2fiff", PROGRAM_VERSION);

    const std::string ctfName = parser.value("ctf");
    const std::string fifName = parser.value("fif");
    const std::string hptsName = parser.value("hpts");
    bool numFids = parser.is_set("numfids");

    if (ctfName.empty()) {
        return parser.fail("usage", "--ctf is required.");
    }
    if (fifName.empty() && hptsName.empty()) {
        return parser.fail("usage", "At least one of --fif or --hpts must be specified.");
    }

    std::vector<CtfDigPoint> points = readCtfDig(ctfName, numFids);
    const auto pointCount = static_cast<long long>(points.size());
    if (points.size() < 3) {
        return parser.fail("format", std::format("Need at least 3 fiducial points, got {}", pointCount));
    }

    Log::info("Read {} digitization points from {}", pointCount, ctfName);

    // Compute head coordinate transform from fiducials
    Matrix4f headTrans;
    if (!computeHeadTransform(points[0], points[1], points[2], headTrans))
        return parser.fail("format", "Nasion, LPA and RPA must be distinct, finite, noncollinear points in centimetres.");

    // Transform all points to head coordinates
    for (CtfDigPoint& p : points) {
        Vector3f r(p.r[0], p.r[1], p.r[2]);
        Vector3f rt = headTrans.block<3, 3>(0, 0) * r + headTrans.block<3, 1>(0, 3);
        p.r[0] = rt(0);
        p.r[1] = rt(1);
        p.r[2] = rt(2);
    }

    const auto aliases = [](const std::string& left, const std::string& right) {
        std::error_code error;
        return !left.empty() && !right.empty() && (path_from_utf8(left).lexically_normal() == path_from_utf8(right).lexically_normal() || std::filesystem::equivalent(path_from_utf8(left), path_from_utf8(right), error));
    };
    if (aliases(fifName, hptsName) || aliases(fifName, ctfName) || aliases(hptsName, ctfName))
        return parser.fail("usage", "Choose distinct input, FIFF output and hpts output paths.");
    JSONArray paths;
    if (!fifName.empty())
        paths.append(fifName);
    if (!hptsName.empty())
        paths.append(hptsName);

    // Write FIFF output
    if (!fifName.empty()) {
        auto outStream = FIFFStream::start_file(mne::path_from_utf8(fifName));
        if (!outStream) {
            return parser.fail("io", std::format("Cannot open output file: {}", fifName));
        }

        outStream->start_block(FIFFB_ISOTRAK);
        for (const CtfDigPoint& p : points) {
            mne::DigPoint dp;
            dp.kind = p.kind;
            dp.ident = p.ident;
            dp.r[0] = p.r[0];
            dp.r[1] = p.r[1];
            dp.r[2] = p.r[2];
            dp.coord_frame = FIFFV_COORD_HEAD;
            outStream->write_dig_point(dp);
        }
        outStream->end_block(FIFFB_ISOTRAK);
        outStream->end_file();
        Log::info("Wrote {} points to {}", pointCount, fifName);
    }

    // Write hpts output
    if (!hptsName.empty()) {
        std::ofstream out(mne::path_from_utf8(hptsName));
        if (!out) {
            return parser.fail("io", std::format("Cannot open hpts file: {}", hptsName));
        }
        for (const CtfDigPoint& p : points) {
            std::string cat;
            if (p.kind == FIFFV_POINT_CARDINAL)
                cat = "cardinal";
            else if (p.kind == FIFFV_POINT_HPI)
                cat = "hpi";
            else if (p.kind == FIFFV_POINT_EEG)
                cat = "eeg";
            else
                cat = "extra";

            std::print(out, "{} {} {} {} {}\n", cat, p.ident,
                       mne::format_number(static_cast<double>(1000.0f * p.r[0]), 'f', 1),
                       mne::format_number(static_cast<double>(1000.0f * p.r[1]), 'f', 1),
                       mne::format_number(static_cast<double>(1000.0f * p.r[2]), 'f', 1));
        }
        out.close();
        if (!out)
            return parser.fail("io", std::format("Cannot write hpts file: {}", hptsName));
        Log::info("Wrote {} points to {}", pointCount, hptsName);
    }

    parser.print_result(JSONObject{{"files", paths},
                                   {"points", static_cast<int>(points.size())},
                                   {"fiff_coord_frame", FIFFV_COORD_HEAD}});
    return 0;
}
