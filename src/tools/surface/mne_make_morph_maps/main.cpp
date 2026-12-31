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
 * @brief    Compute morphing maps between two subjects using sphere-registered surfaces.
 *
 * Writes $SUBJECTS_DIR/morph-maps/<from>-<to>-morph.fif with the maps of both
 * hemispheres in both directions, like MNE-C mne_make_morph_maps and
 * mne.read_morph_map (see mne::MorphMap::compute).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/fs/fs.h>
#include <mne/fwd/fwd.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdlib>
#include <filesystem>
#include <format>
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

int main(int argc, char* argv[])
{
    const char* subjectsDirEnv = std::getenv("SUBJECTS_DIR");

    CommandLineParser parser("Compute the morphing maps between two subjects from their ?h.sphere.reg surfaces.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"from"}, "Source subject name.", "subject", {}, CommandLineValueInfo{.type = CommandLineType::String, .required = true}});
    parser.add_option({{"to"}, "Destination subject name.", "subject", {}, CommandLineValueInfo{.type = CommandLineType::String, .required = true}});
    parser.add_option({{"subjects_dir"}, "Subjects directory.", "dir", subjectsDirEnv ? subjectsDirEnv : "", CommandLineValueInfo::input_file()});
    parser.add_option({{"out"}, "Output morph map FIFF file (default $SUBJECTS_DIR/morph-maps/<from>-<to>-morph.fif).", "file", {}, CommandLineValueInfo::output_file()});
    const JSONObject map{{"type", "object"},
                         {"properties",
                          JSONObject{{"hemi", JSONObject{{"type", "string"}, {"enum", JSONArray{"lh", "rh"}}}},
                                     {"from", JSONObject{{"type", "string"}}},
                                     {"to", JSONObject{{"type", "string"}}},
                                     {"rows", JSONObject{{"type", "integer"}, {"description", "Vertices of the destination sphere."}}},
                                     {"columns", JSONObject{{"type", "integer"}, {"description", "Vertices of the source sphere."}}}}}};
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties", JSONObject{{"out", JSONObject{{"type", "string"}}}, {"maps", JSONObject{{"type", "array"}, {"items", map}}}}},
                                      {"required", JSONArray{"out", "maps"}}});
    parser.add_progress_option();
    parser.set_effects({"write_file"});
    parser.process(argc, argv, "mne_make_morph_maps", PROGRAM_VERSION);

    const std::string fromSubject = parser.value("from");
    const std::string toSubject = parser.value("to");
    const std::string subjectsDir = parser.value("subjects_dir");
    std::string outFile = parser.value("out");

    if (fromSubject.empty() || toSubject.empty()) {
        return parser.fail("usage", "--from and --to are required.");
    }
    if (subjectsDir.empty()) {
        return parser.fail("usage", "$SUBJECTS_DIR not set.", "Give --subjects_dir.");
    }
    if (outFile.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(path_from_utf8(subjectsDir + "/morph-maps"), ec);
        outFile = std::format("{}/morph-maps/{}-{}-morph.fif", subjectsDir, fromSubject, toSubject);
    }

    std::vector<MorphMap> maps;
    JSONArray described;
    for (int hemi = 0; hemi < 2; ++hemi) {
        const std::string name = std::string(hemi == 0 ? "lh" : "rh") + ".sphere.reg";
        FreeSurferSurface fromSphere;
        FreeSurferSurface toSphere;
        if (!FreeSurferSurface::read(path_from_utf8(std::format("{}/{}/surf/{}", subjectsDir, fromSubject, name)), fromSphere, false) ||
            !FreeSurferSurface::read(path_from_utf8(std::format("{}/{}/surf/{}", subjectsDir, toSubject, name)), toSphere, false)) {
            return parser.fail("io", std::format("Cannot read the {} surfaces.", name), "The subjects need surf/lh.sphere.reg and surf/rh.sphere.reg.");
        }
        parser.progress(hemi * 0.5, std::format("{}: {} -> {}", name, fromSubject, toSubject));
        MorphMap fromTo = MorphMap::compute(fromSphere.rr(), fromSphere.tris(), toSphere.rr());
        parser.progress(hemi * 0.5 + 0.25, std::format("{}: {} -> {}", name, toSubject, fromSubject));
        fromTo.hemi = hemi;
        fromTo.from_subj = fromSubject;
        fromTo.to_subj = toSubject;
        MorphMap toFrom = MorphMap::compute(toSphere.rr(), toSphere.tris(), fromSphere.rr());
        if (!fromTo.map || !toFrom.map) {
            return parser.fail("format", std::format("Cannot interpolate the {} registration spheres.", name),
                               "Check sphere coordinates, triangle indices, collapsed faces and isolated vertices.");
        }
        toFrom.hemi = hemi;
        toFrom.from_subj = toSubject;
        toFrom.to_subj = fromSubject;
        Log::info("{}: {} -> {} and {} -> {} vertices", name, fromTo.map->cols(), fromTo.map->rows(), toFrom.map->cols(), toFrom.map->rows());
        const std::string hemisphere = hemi == 0 ? "lh" : "rh";
        described.append(JSONObject{{"hemi", hemisphere}, {"from", fromSubject}, {"to", toSubject}, {"rows", static_cast<std::int64_t>(fromTo.map->rows())}, {"columns", static_cast<std::int64_t>(fromTo.map->cols())}});
        described.append(JSONObject{{"hemi", hemisphere}, {"from", toSubject}, {"to", fromSubject}, {"rows", static_cast<std::int64_t>(toFrom.map->rows())}, {"columns", static_cast<std::int64_t>(toFrom.map->cols())}});
        maps.push_back(std::move(fromTo));
        maps.push_back(std::move(toFrom));
    }
    if (!MorphMap::write(path_from_utf8(outFile), {&maps[0], &maps[2], &maps[1], &maps[3]})) {
        return parser.fail("io", std::format("Cannot write {}", outFile));
    }
    parser.progress(1.0, std::format("written {}", outFile));
    Log::info("Written morph maps to: {}", outFile);
    parser.print_result(JSONObject{{"out", outFile}, {"maps", described}});
    return 0;
}
