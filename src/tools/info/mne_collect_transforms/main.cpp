//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2008
 * @brief    Collect coordinate transformations into one FIFF file.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/io/io.h>
#include <mne/mri/mri.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <format>
#include <print>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================

static void printTransform(const mne::Transform& t)
{
    Log::info("{} -> {} transform:", std::string(mne::Transform::frame_name(t.from)), std::string(mne::Transform::frame_name(t.to)));
    for (int i = 0; i < 3; i++) {
        Log::info("  {:10.6f} {:10.6f} {:10.6f}  {:10.4f} mm", mne::matrix_view(t.trans)[i, 0], mne::matrix_view(t.trans)[i, 1], mne::matrix_view(t.trans)[i, 2], 1000.0f * mne::matrix_view(t.trans)[i, 3]);
    }
    Log::info("{}", "");
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Collect coordinate transforms into one FIFF file.\n\n"
                             "Reads the device -> head transform of a measurement, the MRI -> head transform "
                             "of a coregistration, and the surface RAS -> RAS -> MNI Talairach -> Talairach "
                             "chain of an MRI set or of an mgh/mgz volume with its transforms/talairach.xfm.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"meas"}, "MEG measurement file (device->head transform).", "name", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"mri"}, "FIFF MRI description or -trans.fif file (MRI->head transform and, without --mgh, the Talairach chain).", "name", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"mgh"}, "mgh/mgz MRI volume; its centre and transforms/talairach.xfm give the Talairach chain.", "name", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"out"}, "Optional output FIFF file.", "name", {}, CommandLineValueInfo::output_file()});
    const JSONObject rowSchema{{"type", "array"}, {"minItems", 4}, {"maxItems", 4}, {"items", JSONObject{{"type", "number"}}}};
    const JSONObject matrixSchema{{"type", "array"}, {"minItems", 4}, {"maxItems", 4}, {"items", rowSchema}, {"description", "Homogeneous affine by row, applied to column vectors in metres."}};
    const JSONObject transform{{"type", "object"},
                               {"properties", JSONObject{{"from", JSONObject{{"type", "integer"}, {"description", "Source FIFF coordinate frame."}}}, {"to", JSONObject{{"type", "integer"}, {"description", "Destination FIFF coordinate frame."}}}, {"matrix", matrixSchema}}},
                               {"required", JSONArray{"from", "to", "matrix"}}};
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties", JSONObject{{"out", JSONObject{{"type", "string"}}}, {"transforms", JSONObject{{"type", "array"}, {"minItems", 1}, {"items", transform}}}}},
                                      {"required", JSONArray{"transforms"}}});
    parser.set_effects({"observe", "write_file"});
    parser.process(argc, argv, "mne_collect_transforms", PROGRAM_VERSION);

    const std::string measName = parser.value("meas");
    const std::string mriName = parser.value("mri");
    const std::string mghName = parser.value("mgh");
    const std::string outName = parser.value("out");
    if (measName.empty() && mriName.empty() && mghName.empty()) {
        if (!parser.json_output()) {
            std::print("{}", parser.help_text("mne_collect_transforms"));
        }
        return parser.fail("usage", "At least one of --meas, --mri or --mgh must be specified.");
    }

    mne::Transform devHeadT;
    if (!measName.empty()) {
        const auto read = read_trans(path_from_utf8(measName), FIFFV_COORD_DEVICE, FIFFV_COORD_HEAD);
        if (!read) {
            return parser.fail(read.error());
        }
        devHeadT = *read;
    }

    TransformSet chain;
    if (!mghName.empty()) {
        MRIVolume volume;
        std::vector<mne::Transform> volumeTrans;
        const std::filesystem::path mriDir = std::filesystem::absolute(path_from_utf8(mghName)).lexically_normal().parent_path();
        if (!MGHReader::read(mghName, volume, volumeTrans, utf8_from_path(mriDir))) {
            return parser.fail("io", std::format("Cannot read {}", mghName));
        }
        for (const mne::Transform& t : volumeTrans) {
            if (t.from == FIFFV_COORD_MRI && t.to == FIFFV_MNE_COORD_RAS) {
                chain.surf_RAS_RAS_t = t;
            }
        }
        if (chain.surf_RAS_RAS_t.empty()) {
            return parser.fail("format", std::format("No surface RAS to scanner RAS transform in {}", mghName));
        }
        const auto xfm = mriDir / "transforms" / "talairach.xfm";
        if (!chain.addTalairach(read_mni_transform(xfm))) {
            return parser.fail("format", std::format("Cannot read the Talairach transform from {}", utf8_from_path(xfm)), "Use the volume in the subject's FreeSurfer mri directory.");
        }
    }
    if (!mriName.empty()) {
        TransformSet fromFile;
        if (read_trans_chain(path_from_utf8(mriName), fromFile) < 0 || fromFile.head_surf_RAS_t.empty()) {
            return parser.fail("format", std::format("No MRI->head transform in {}", mriName));
        }
        chain.head_surf_RAS_t = fromFile.head_surf_RAS_t;
        if (mghName.empty()) {
            chain = fromFile;
        }
    }

    auto links = chain.links();
    if (!devHeadT.empty()) {
        links.insert(links.begin(), devHeadT);
    }
    JSONArray transforms;
    for (const auto& t : links) {
        if (!parser.json_output()) {
            printTransform(t);
            continue;
        }
        JSONArray matrix;
        for (int i = 0; i < 4; ++i) {
            JSONArray row;
            for (int j = 0; j < 4; ++j) {
                row.append(static_cast<double>(mne::matrix_view(t.trans)[i, j]));
            }
            matrix.append(row);
        }
        transforms.append(JSONObject{{"from", t.from}, {"to", t.to}, {"matrix", matrix}});
    }

    JSONObject result{{"transforms", transforms}};
    if (!outName.empty()) {
        auto outStream = FIFFStream::start_file(path_from_utf8(outName));
        if (!outStream) {
            return parser.fail("io", std::format("Cannot open output file: {}", outName));
        }
        for (const auto& t : links) {
            outStream->write_coord_trans(t);
        }
        outStream->end_file();
        Log::info("Written {}", outName);
        result.insert("out", outName);
    }
    parser.print_result(result);
    return 0;
}
