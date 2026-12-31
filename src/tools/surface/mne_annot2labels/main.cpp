//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2004
 * @brief    Convert FreeSurfer annotation files to individual label files.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/fs/fs.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdlib>
#include <filesystem>
#include <format>
#include <string>
#include <system_error>
#include <set>
#include <vector>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================

static Expected<void> collect_labels(const std::string& subjectsDir, const std::string& subject,
                                     const std::string& hemi, const std::string& annotName,
                                     const std::string& surfName, std::vector<Label>& labels)
{
    // Read surface for vertex coordinates
    const std::string surfPath = std::format("{}/{}/surf/{}.{}", subjectsDir, subject, hemi, surfName);
    FreeSurferSurface surface;
    if (!FreeSurferSurface::read(path_from_utf8(surfPath), surface, false)) {
        return fail(ErrorCode::Format, "Cannot read surface: {}", surfPath);
    }
    Log::info("Read surface: {} ({} vertices)", surfPath, static_cast<long long>(surface.rr().rows()));

    // Read annotation
    const std::string annotPath = std::format("{}/{}/label/{}.{}.annot", subjectsDir, subject, hemi, annotName);
    FreeSurferAnnotation annot;
    if (!FreeSurferAnnotation::read(path_from_utf8(annotPath), annot)) {
        return fail(ErrorCode::Format, "Cannot read annotation: {}", annotPath);
    }
    Log::info("Read annotation: {}", annotPath);

    // Convert to labels using the library method
    const auto previous = labels.size();
    std::vector<Eigen::RowVector4i> labelRgbas;
    if (annot.getVertices().size() != surface.rr().rows() || !surface.rr().allFinite() ||
        !annot.toLabels(surface, labels, labelRgbas) || labels.size() == previous)
        return fail(ErrorCode::Format, "Cannot map {} onto {}. Check the vertex numbers and parcellation.", annotPath, surfPath);
    return {};
}

//=============================================================================================================

int main(int argc, char* argv[])
{
    const char* subjectsDirEnv = std::getenv("SUBJECTS_DIR");

    CommandLineParser parser("Convert FreeSurfer annotation file to individual label files.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"subject"}, "Subject name.", "name", {}, CommandLineValueInfo{.type = CommandLineType::String, .required = true}});
    parser.add_option({{"subjects_dir"}, "Subjects directory.", "dir", subjectsDirEnv ? subjectsDirEnv : "", CommandLineValueInfo::input_file()});
    parser.add_option({{"annot"}, "Annotation name (e.g., aparc, aparc.a2009s).", "name", "aparc"});
    parser.add_option({{"hemi"}, "Hemisphere: lh or rh (default: both).", "hemi", {}, CommandLineValueInfo{.type = CommandLineType::String, .choices = {"lh", "rh"}}});
    parser.add_option({{"outdir"}, "Output directory for label files.", "dir", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"surf"}, "Surface to use for coordinates.", "name", "white"});
    const JSONObject fileSchema{{"type", "object"},
                                {"properties", JSONObject{{"file", JSONObject{{"type", "string"}}}, {"name", JSONObject{{"type", "string"}}}, {"label_id", JSONObject{{"type", "integer"}}}, {"vertices", JSONObject{{"type", "integer"}, {"minimum", 1}}}}},
                                {"required", JSONArray{"file", "name", "label_id", "vertices"}}};
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties", JSONObject{{"files", JSONObject{{"type", "array"}, {"items", fileSchema}, {"minItems", 1}}}, {"subject", JSONObject{{"type", "string"}}}, {"annotation", JSONObject{{"type", "string"}}}, {"fiff_coord_frame", JSONObject{{"type", "integer"}}}, {"labels", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"files", "subject", "annotation", "fiff_coord_frame", "labels"}}});
    parser.set_effects({"write_file"});
    parser.process(argc, argv, "mne_annot2labels", PROGRAM_VERSION);

    const std::string subject = parser.value("subject");
    const std::string subjectsDir = parser.value("subjects_dir");
    const std::string annotName = parser.value("annot");
    const std::string hemi = parser.value("hemi");
    std::string outDir = parser.value("outdir");
    const std::string surfName = parser.value("surf");

    if (subject.empty()) {
        return parser.fail("usage", "--subject is required.");
    }
    if (subjectsDir.empty()) {
        return parser.fail("usage", "--subjects_dir or $SUBJECTS_DIR is required.");
    }

    // Default output dir
    if (outDir.empty())
        outDir = std::format("{}/{}/label", subjectsDir, subject);

    if (!hemi.empty() && hemi != "lh" && hemi != "rh")
        return parser.fail("usage", "Use --hemi lh or --hemi rh, or omit it for both.");
    std::vector<Label> labels;
    for (const std::string side : {"lh", "rh"}) {
        if (!hemi.empty() && hemi != side)
            continue;
        if (const auto ok = collect_labels(subjectsDir, subject, side, annotName, surfName, labels); !ok)
            return parser.fail(ok.error());
    }
    std::set<std::string> names;
    for (const Label& label : labels) {
        if (label.name.empty() || label.name.find_first_of("/\\:\n\r") != std::string::npos || label.name.contains('\0') ||
            !names.insert(label.name).second)
            return parser.fail("format", "Expected unique label names without path separators in the annotation.");
    }
    std::error_code ec;
    std::filesystem::create_directories(path_from_utf8(outDir), ec);
    if (ec)
        return parser.fail("io", std::format("Cannot create output directory {}.", outDir));
    JSONArray files;
    for (Label& label : labels) {
        label.comment = std::format(" {} annotation {} {}", annotName, label.hemi == 0 ? "lh" : "rh", label.name);
        label.values.setZero(); // Parcellation membership carries no measured statistic.
        const auto written = label.write(path_from_utf8(outDir) / path_from_utf8(label.name + ".label"));
        if (!written)
            return parser.fail(written.error());
        files.push_back(JSONObject{{"file", utf8_from_path(*written)}, {"name", label.name}, {"label_id", label.label_id}, {"vertices", static_cast<int>(label.vertices.size())}});
    }
    Log::info("Wrote {} labels to {}", labels.size(), outDir);
    parser.print_result(JSONObject{{"files", std::move(files)}, {"subject", subject}, {"annotation", annotName}, {"fiff_coord_frame", FIFFV_COORD_MRI}, {"labels", static_cast<int>(labels.size())}});
    return 0;
}
