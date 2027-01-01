//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     watershedbem.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2006
 * @brief    WatershedBem class definition.
 *
 *           Ported from the original MNE shell script mne_watershed_bem
 *           by Matti Hamalainen (SVN $Id: mne_watershed_bem 3391).
 *
 *           The workflow matches the original shell script:
 *             1. Validate environment (FREESURFER_HOME, SUBJECTS_DIR, subject)
 *             2. Create watershed output directory structure
 *             3. Run mri_watershed for BEM segmentation
 *             4. If .mgz input: convert surfaces (update volume geometry)
 *             5. Create head surface FIFF BEM file from outer_skin_surface
 *
 *           Cross-referenced with MNE-Python's mne.bem.make_watershed_bem().
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/fs/fs.h>
#include <mne/fwd/fwd.h>
#include <mne/io/io.h>
#include <mne/mri/mri.h>
#include "watershedbem.h"
#include "mne_watershed_bem_settings.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdio>
#include <filesystem>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace MNEWATERSHEDBEM;
using namespace mne;
using namespace Eigen;

//=============================================================================================================
// LOCAL HELPERS
//=============================================================================================================

namespace
{

bool fileExists(const std::string& path)
{
    std::error_code ec;
    return std::filesystem::exists(path_from_utf8(path), ec);
}

bool dirExists(const std::string& path)
{
    std::error_code ec;
    return std::filesystem::is_directory(path_from_utf8(path), ec);
}

bool makePath(const std::string& path)
{
    std::error_code ec;
    std::filesystem::create_directories(path_from_utf8(path), ec);
    return std::filesystem::is_directory(path_from_utf8(path), ec);
}

void removeFile(const std::string& path)
{
    std::error_code ec;
    if (!std::filesystem::is_directory(path_from_utf8(path), ec))
        std::filesystem::remove(path_from_utf8(path), ec);
}

void removeRecursively(const std::string& path)
{
    std::error_code ec;
    std::filesystem::remove_all(path_from_utf8(path), ec);
}

bool isUsable(const Expected<FreeSurferSurface::Geometry>& surface)
{
    return surface && surface->rr.rows() > 0 && surface->tris.rows() > 0 && surface->rr.allFinite() && surface->tris.minCoeff() >= 0 &&
        surface->tris.maxCoeff() < surface->rr.rows();
}

// Moves a complete new directory to its place. The previous one is deleted last, and put back if the move fails.
bool replaceDirectory(const std::string& made, const std::string& target)
{
    const std::string previous = target + "-previous";
    std::error_code ec;
    const bool replaces = dirExists(target);
    if (replaces) {
        removeRecursively(previous);
        std::filesystem::rename(path_from_utf8(target), path_from_utf8(previous), ec);
        if (ec) {
            Log::critical("Could not replace {}: {}", target, ec.message());
            return false;
        }
    }
    std::filesystem::rename(path_from_utf8(made), path_from_utf8(target), ec);
    if (ec) {
        Log::critical("Could not move {} to {}: {}", made, target, ec.message());
        if (replaces)
            std::filesystem::rename(path_from_utf8(previous), path_from_utf8(target), ec);
        return false;
    }
    if (replaces)
        removeRecursively(previous);
    return true;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

WatershedBem::WatershedBem(const MNEWatershedBemSettings& settings)
: m_settings(settings)
{
}

//=============================================================================================================

int WatershedBem::run()
{
    //
    // Validate environment — ported from mne_watershed_bem shell script
    //
    const auto& parser = m_settings.commandLine();
    const bool reuse = parser.is_set("reuse");
    if (reuse && (parser.is_set("volume") || parser.is_set("atlas") || parser.is_set("gcaatlas") || parser.is_set("preflood"))) {
        Log::critical("--reuse takes existing surface RAS meshes. Omit segmentation options.");
        return 1;
    }
    if (!reuse && m_settings.freeSurferHome().empty()) {
        Log::critical("The FreeSurfer environment needs to be set up for this tool.");
        Log::critical("Please set FREESURFER_HOME.");
        return 1;
    }

    if (m_settings.subjectsDir().empty()) {
        Log::critical("The subjects directory (SUBJECTS_DIR) is not set.");
        Log::critical("Use --subjects-dir or set the SUBJECTS_DIR environment variable.");
        return 1;
    }

    if (m_settings.subject().empty()) {
        Log::critical("The subject name is not set.");
        Log::critical("Use --subject or set the SUBJECT environment variable.");
        return 1;
    }

    //
    // Set up paths — following the shell script's variable naming
    //
    if (m_settings.subject() == "." || m_settings.subject() == ".." || m_settings.subject().find_first_of("/\\") != std::string::npos) {
        Log::critical("Specify a subject name without directory components.");
        return 1;
    }
    if (m_settings.volume().empty() || m_settings.volume() == "." || m_settings.volume() == ".." || m_settings.volume().find_first_of("/\\") != std::string::npos) {
        Log::critical("Specify an MRI volume name without directory components, such as --volume T1.");
        return 1;
    }
    std::string subjectDir = m_settings.subjectsDir() + "/" + m_settings.subject();
    std::string mriDir = subjectDir + "/mri";
    std::string T1Dir = mriDir + "/" + m_settings.volume();
    std::string T1Mgz = mriDir + "/" + m_settings.volume() + ".mgz";
    std::string bemDir = subjectDir + "/bem";
    std::string wsDir = subjectDir + "/bem/watershed";

    //
    // Validate directory structure
    //
    if (!dirExists(subjectDir)) {
        Log::critical("Could not find the MRI data directory {}", subjectDir);
        return 1;
    }

    const std::string outerSkinSurf = wsDir + "/" + m_settings.subject() + "_outer_skin_surface";
    const std::string headFif = bemDir + "/" + m_settings.subject() + "-head.fif";
    if (fileExists(headFif) && !m_settings.overwrite()) {
        Log::critical("{} already exists. Use --overwrite to replace it.", headFif);
        return 1;
    }
    if (reuse) {
        if (!dirExists(wsDir)) {
            Log::critical("No existing watershed directory {}. Run segmentation first.", wsDir);
            return 1;
        }
    } else {
        // Files in the place of the directories are reported before the segmentation and kept
        if (fileExists(bemDir) && !dirExists(bemDir)) {
            Log::critical("Could not create the model directory {}: it is a file.", bemDir);
            return 1;
        }
        if (fileExists(wsDir) && !dirExists(wsDir)) {
            Log::critical("Could not create the destination directories: {} is a file.", wsDir);
            return 1;
        }

        // Check that MRI data exists (directory or .mgz file)
        bool useMgz = fileExists(T1Mgz);
        if (!dirExists(T1Dir) && !useMgz) {
            Log::critical("Could not find the MRI data.");
            Log::critical("  Looked for directory: {}", T1Dir);
            Log::critical("  Looked for file: {}", T1Mgz);
            return 1;
        }

        // Check for existing watershed directory
        if (dirExists(wsDir) && !m_settings.overwrite()) {
            Log::critical("{} already exists. Use the --overwrite option to recreate it.", wsDir);
            return 1;
        }

        // The segmentation takes minutes: an unreadable volume is reported before it starts
        if (useMgz) {
            MRIVolume input;
            std::vector<mne::Transform> transforms;
            if (!MGHReader::read(T1Mgz, input, transforms, mriDir, m_settings.verbose())) {
                Log::critical("Failed to read MGH/MGZ file {}", T1Mgz);
                return 1;
            }
        }

        //
        // Report parameters
        //
        Log::info("{}", "");
        Log::info("Running mri_watershed for BEM segmentation with the following parameters");
        Log::info("{}", "");
        Log::info("SUBJECTS_DIR = {}", m_settings.subjectsDir());
        Log::info("Subject      = {}", m_settings.subject());
        Log::info("Result dir   = {}", wsDir);
        Log::info("{}", "");

        // Segment into a directory of its own, so a failed or interrupted run keeps the previous surfaces
        const std::string newDir = wsDir + "-new";
        removeRecursively(newDir);
        if (!makePath(newDir + "/ws")) {
            Log::critical("Could not create the destination directory {}.", newDir);
            return 1;
        }

        //
        // Step 1: Run mri_watershed. With -useSRAS the vertices have surface RAS coordinates.
        //
        const std::string mriInput = useMgz ? T1Mgz : T1Dir;
        if (!runMriWatershed(mriInput, newDir) || !checkSurfaces(newDir) || !replaceDirectory(newDir, wsDir)) {
            removeRecursively(newDir);
            return 1;
        }
    }
    // Step 3: Create head surface FIFF BEM file
    //   Equivalent to:
    //     mne_surf2bem --surf $ws_dir/${SUBJECT}_outer_skin_surface --id 4 --fif $SUBJECT-head.fif
    //
    if (!createBemFif(outerSkinSurf, headFif)) {
        return 1;
    }

    Log::info("Created {}", headFif);
    Log::info("\nComplete.\n");
    return 0;
}

//=============================================================================================================

bool WatershedBem::runMriWatershed(const std::string& mriInput, const std::string& wsDir)
{
    //
    // Build the mri_watershed command line
    //   mri_watershed $preflood $atlas -useSRAS -surf $ws_dir/$SUBJECT $T1_input $ws_dir/ws
    //
    std::string watershedBin = m_settings.freeSurferHome() + "/bin/mri_watershed";
    if (!fileExists(watershedBin)) {
        Log::critical("Could not find mri_watershed at {}", watershedBin);
        return false;
    }

    StringList args;

    // Preflood height
    if (m_settings.preflood() >= 0) {
        args.insert(args.end(), {"-h", std::to_string(m_settings.preflood())});
    }

    // Atlas options
    if (m_settings.gcaAtlas()) {
        // GCA atlas: -atlas -T1 -brain_atlas $FREESURFER_HOME/average/RB_all_withskull_2007-08-08.gca
        //            $subject_dir/mri/transforms/talairach_with_skull.lta
        std::string gcaFile = m_settings.freeSurferHome() + "/average/RB_all_withskull_2007-08-08.gca";
        std::string ltaFile = m_settings.subjectsDir() + "/" + m_settings.subject() + "/mri/transforms/talairach_with_skull.lta";
        args.insert(args.end(), {"-atlas", "-T1", "-brain_atlas", gcaFile, ltaFile});
    } else if (m_settings.atlas()) {
        args.push_back("-atlas");
    }

    // Use surface RAS coordinates
    args.push_back("-useSRAS");

    // FreeSurferSurface output prefix
    args.insert(args.end(), {"-surf", wsDir + "/" + m_settings.subject()});

    // Input MRI and output directory
    args.push_back(mriInput);
    args.push_back(wsDir + "/ws");

    Log::info("Running: {} {}\n", watershedBin, join(args, " "));

    //
    // Execute mri_watershed
    //
    // Set up FreeSurfer environment for the subprocess
    ProcessOptions options;
    options.environment = {{"FREESURFER_HOME", m_settings.freeSurferHome()},
                           {"SUBJECTS_DIR", m_settings.subjectsDir()}};

    // Forward the output; wait indefinitely for mri_watershed to finish (it can take minutes)
    if (!m_settings.commandLine().json_output())
        options.on_output = [](ProcessChannel channel, std::string_view data) {
            std::FILE* stream = channel == ProcessChannel::StdOut ? stdout : stderr;
            std::print(stream, "{}", data);
            std::fflush(stream);
        };
    const ProcessResult result = run_process(path_from_utf8(watershedBin), args, options);

    if (!result.started) {
        Log::critical("Failed to start mri_watershed: {}", result.error);
        return false;
    }

    if (result.crashed || result.timed_out) {
        Log::critical("mri_watershed did not finish: {}", result.crashed ? "Process crashed" : "Process timed out");
        return false;
    }

    if (result.exit_code != 0) {
        Log::critical("mri_watershed failed with exit code {}", result.exit_code);
        return false;
    }

    return true;
}

//=============================================================================================================

bool WatershedBem::checkSurfaces(const std::string& wsDir) const
{
    for (const std::string part : {"brain", "inner_skull", "outer_skull", "outer_skin"}) {
        const std::string path = std::format("{}/{}_{}_surface", wsDir, m_settings.subject(), part);
        const bool needed = part == "outer_skin";
        if ((needed || fileExists(path)) && !isUsable(FreeSurferSurface::read_geometry(path_from_utf8(path)))) {
            Log::critical("Failed to read surface from {}", path);
            return false;
        }
    }
    return true;
}

//=============================================================================================================

bool WatershedBem::createBemFif(const std::string& surfFile, const std::string& fifFile)
{
    //
    // Create a FIFF BEM head surface file.
    // Equivalent to: mne_surf2bem --surf $surfFile --id 4 --fif $fifFile
    //
    // Steps:
    //   1. Read FreeSurfer surface via mne::FreeSurferSurface::read_geometry
    //   2. Create BEMSurface with head surface ID (4)
    //   3. Write BEM FIFF file via BEMSurfaceSet::write()
    //

    // Read the FreeSurfer outer skin surface (its name names no hemisphere, which FreeSurferSurface::read() requires)
    JSONArray available, missing;
    const auto dir = path_from_utf8(surfFile).parent_path();
    for (const std::string part : {"brain", "inner_skull", "outer_skull"}) {
        const auto path = dir / path_from_utf8(m_settings.subject() + "_" + part + "_surface");
        if (!fileExists(utf8_from_path(path))) {
            Log::warning("Watershed surface not found: {}", utf8_from_path(path));
            missing += utf8_from_path(path);
            continue;
        }
        if (!isUsable(FreeSurferSurface::read_geometry(path))) {
            Log::critical("Invalid watershed surface: {}", utf8_from_path(path));
            return false;
        }
        available += utf8_from_path(path);
    }
    const auto fsSurface = FreeSurferSurface::read_geometry(path_from_utf8(surfFile));
    if (!isUsable(fsSurface)) {
        Log::critical("Failed to read surface from {}", surfFile);
        return false;
    }

    Log::info("Read surface: {} vertices, {} triangles", static_cast<int>(fsSurface->rr.rows()), static_cast<int>(fsSurface->tris.rows()));

    //
    // Create BEM surface
    //   mne::FreeSurferSurface::read_geometry returns vertices in meters (divided by 1000 during read).
    //   BEMSurface expects vertices in meters as well.
    //
    BEMSurface bemSurface;
    bemSurface.id = FIFFV_BEM_SURF_ID_HEAD; // 4 = head surface
    bemSurface.np = static_cast<int>(fsSurface->rr.rows());
    bemSurface.ntri = static_cast<int>(fsSurface->tris.rows());
    bemSurface.coord_frame = FIFFV_COORD_MRI;
    bemSurface.sigma = 1.0f; // S/m, as mne.bem.make_watershed_bem writes it

    // Copy vertex coordinates and triangles
    bemSurface.rr = fsSurface->rr;
    bemSurface.itris = fsSurface->tris;

    // Compute vertex normals
    bemSurface.nn = FreeSurferSurface::compute_normals(Eigen::MatrixX3f(bemSurface.rr), Eigen::MatrixX3i(bemSurface.itris));

    //
    // Create BEM and write to FIFF file
    //
    BEMSurfaceSet bem;
    bem.push_back(bemSurface);

    // Written and read back beside the final file, so a full disk keeps the previous head surface
    const std::string newFif = fifFile + ".part";
    std::error_code ec;
    const auto written = bem.write(path_from_utf8(newFif));
    const auto stored = BEMSurfaceSet::read(path_from_utf8(newFif));
    const bool complete = written && stored && stored->size() == 1 && (*stored)[0].np == bemSurface.np && (*stored)[0].ntri == bemSurface.ntri;
    if (complete)
        std::filesystem::rename(path_from_utf8(newFif), path_from_utf8(fifFile), ec);
    if (!complete || ec) {
        removeFile(newFif);
        Log::critical("Could not write {}. Use --reuse to try again without a new segmentation.", fifFile);
        return false;
    }

    available += surfFile;
    JSONArray lo, hi;
    for (int axis = 0; axis < 3; ++axis) {
        lo += bemSurface.rr.col(axis).minCoeff();
        hi += bemSurface.rr.col(axis).maxCoeff();
    }
    const auto& parser = m_settings.commandLine();
    parser.print_result(JSONObject{{"file", fifFile}, {"subject", m_settings.subject()}, {"vertices", bemSurface.np}, {"triangles", bemSurface.ntri}, {"id", bemSurface.id}, {"fiff_coord_frame", bemSurface.coord_frame}, {"min_m", lo}, {"max_m", hi}, {"surfaces", available}, {"missing_surfaces", missing}, {"reused", parser.is_set("reuse")}});
    return true;
}
