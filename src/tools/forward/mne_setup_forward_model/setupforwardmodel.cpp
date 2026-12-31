//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     setupforwardmodel.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2006
 * @brief    SetupForwardModel class definition.
 *
 *           Ported from the original MNE shell script mne_setup_forward_model
 *           by Matti Hamalainen (SVN $Id: mne_setup_forward_model 3282
 *           2011-02-02 14:28:16Z gramfort $).
 *
 *           The original script orchestrated three external programs:
 *             1. mne_surf2bem — create BEM geometry FIFF file
 *             2. mne_list_bem — export .pnt and .surf files
 *             3. mne_prepare_bem_model — compute BEM solution matrix
 *
 *           This C++ port uses mne-cpp library classes directly for all
 *           three steps, eliminating the need for external tools.
 *
 *           Cross-referenced with MNE-Python's mne.make_bem_model() and
 *           mne.make_bem_solution().
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/fs/fs.h>
#include <mne/fwd/fwd.h>
#include <mne/io/io.h>
#include "setupforwardmodel.h"
#include "bem_triangle_io.h"
#include "mne_setup_forward_model_settings.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <utility>
#include <format>
#include <fstream>
#include <string>
#include <string_view>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace MNESETUPFORWARDMODEL;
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

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

SetupForwardModel::SetupForwardModel(const MNESetupForwardModelSettings& settings)
: m_settings(settings)
{
}

//=============================================================================================================

int SetupForwardModel::run()
{
    //
    // Validate settings
    //
    if (m_settings.subjectsDir().empty()) {
        Log::critical("The environment variable SUBJECTS_DIR should be set.");
        Log::critical("Use --subjects-dir or set the SUBJECTS_DIR environment variable.");
        return 1;
    }
    if (m_settings.subject().empty()) {
        Log::critical("Subject not specified.");
        Log::critical("Use --subject or set the SUBJECT environment variable.");
        return 1;
    }

    //
    // Derive paths
    //
    for (const auto& name : {m_settings.subject(), m_settings.modelName()}) {
        if (name == "." || name == ".." || name.find_first_of("/\\") != std::string::npos) {
            Log::critical("Specify subject and model names without directory components.");
            return 1;
        }
    }
    if (m_settings.icoLevel() < -1 || m_settings.icoLevel() > 6 ||
        (m_settings.commandLine().is_set("ico") && m_settings.icoLevel() < 0)) {
        Log::critical("Use an integer --ico grade from 0 to 6.");
        return 1;
    }
    for (const auto conductivity : {m_settings.brainConductivity(), m_settings.skullConductivity(), m_settings.scalpConductivity()}) {
        if (!std::isfinite(conductivity) || conductivity <= 0) {
            Log::critical("Use finite positive conductivities in S/m.");
            return 1;
        }
    }
    for (const auto shift : {m_settings.innerShift(), m_settings.outerShift(), m_settings.scalpShift()}) {
        if (!std::isfinite(shift)) {
            Log::critical("Use finite surface shifts in mm.");
            return 1;
        }
    }
    std::string subjectDir = m_settings.subjectsDir() + "/" + m_settings.subject();
    std::string bemDir = subjectDir + "/bem";
    std::string ext = m_settings.useSurfFormat() ? "surf" : "tri";

    if (!dirExists(subjectDir)) {
        Log::critical("Could not find the MRI data directory {}", subjectDir);
        return 1;
    }
    if (!dirExists(bemDir)) {
        Log::critical("Could not find the BEM directory {}", bemDir);
        return 1;
    }

    //
    // Locate surface files
    //
    std::string innerSkullFile;
    if (!locateSurface(bemDir, "inner_skull", ext, innerSkullFile)) {
        Log::critical("Could not find the inner skull triangulation");
        return 1;
    }

    std::string outerSkullFile, outerSkinFile;
    if (!m_settings.homogeneous()) {
        if (!locateSurface(bemDir, "outer_skull", ext, outerSkullFile)) {
            Log::critical("Could not find the outer skull triangulation {}", outerSkullFile);
            return 1;
        }
        if (!locateSurface(bemDir, "outer_skin", ext, outerSkinFile)) {
            Log::critical("Could not find the scalp triangulation {}", outerSkinFile);
            return 1;
        }
    }

    //
    // Step 1: Read surfaces and create BEM geometry
    //
    Log::info("{}", "");
    Log::info("Setting up the BEM with the following parameters:");
    Log::info("{}", "");
    Log::info("SUBJECTS_DIR       = {}", m_settings.subjectsDir());
    Log::info("Subject            = {}", m_settings.subject());

    // Read inner skull
    BEMSurface innerSkull;
    if (m_settings.useSurfFormat()) {
        if (!readFreeSurferSurf(innerSkullFile, FIFFV_BEM_SURF_ID_BRAIN,
                                m_settings.brainConductivity(),
                                m_settings.innerShift(), innerSkull)) {
            return 1;
        }
    } else {
        if (!readAsciiTriFile(innerSkullFile, FIFFV_BEM_SURF_ID_BRAIN,
                              m_settings.brainConductivity(),
                              m_settings.innerShift(), innerSkull)) {
            return 1;
        }
    }
    Log::info("Inner skull        = {} ({} triangles)", innerSkullFile, innerSkull.ntri);

    BEMSurface outerSkull, outerSkin;
    if (!m_settings.homogeneous()) {
        // Read outer skull
        if (m_settings.useSurfFormat()) {
            if (!readFreeSurferSurf(outerSkullFile, FIFFV_BEM_SURF_ID_SKULL,
                                    m_settings.skullConductivity(),
                                    m_settings.outerShift(), outerSkull)) {
                return 1;
            }
        } else {
            if (!readAsciiTriFile(outerSkullFile, FIFFV_BEM_SURF_ID_SKULL,
                                  m_settings.skullConductivity(),
                                  m_settings.outerShift(), outerSkull)) {
                return 1;
            }
        }
        Log::info("Outer skull        = {} ({} triangles)", outerSkullFile, outerSkull.ntri);

        // Read outer skin (scalp)
        if (m_settings.useSurfFormat()) {
            if (!readFreeSurferSurf(outerSkinFile, FIFFV_BEM_SURF_ID_HEAD,
                                    m_settings.scalpConductivity(),
                                    m_settings.scalpShift(), outerSkin)) {
                return 1;
            }
        } else {
            if (!readAsciiTriFile(outerSkinFile, FIFFV_BEM_SURF_ID_HEAD,
                                  m_settings.scalpConductivity(),
                                  m_settings.scalpShift(), outerSkin)) {
                return 1;
            }
        }
        Log::info("Scalp              = {} ({} triangles)", outerSkinFile, outerSkin.ntri);
    }

    Log::info("brain conductivity = {:g} S/m", m_settings.brainConductivity());
    if (!m_settings.homogeneous()) {
        Log::info("skull conductivity = {:g} S/m", m_settings.skullConductivity());
        Log::info("scalp conductivity = {:g} S/m", m_settings.scalpConductivity());
    }

    //
    // Figure out the model name
    //
    std::string modelFile;
    if (m_settings.modelName().empty()) {
        if (m_settings.homogeneous()) {
            modelFile = std::format("{}/{}-{}-bem.fif", bemDir, m_settings.subject(), innerSkull.ntri);
        } else {
            modelFile = std::format("{}/{}-{}-{}-{}-bem.fif", bemDir, m_settings.subject(), innerSkull.ntri, outerSkull.ntri, outerSkin.ntri);
        }
    } else {
        modelFile = bemDir + "/" + m_settings.modelName() + "-bem.fif";
    }

    Log::info("Resulting BEM      = {}\n", modelFile);

    BEMSurfaceSet bem;
    if (m_settings.homogeneous()) {
        bem.push_back(innerSkull);
    } else {
        // Order: head (4), skull (3), brain (1) — standard BEM nesting
        bem.push_back(outerSkin);
        bem.push_back(outerSkull);
        bem.push_back(innerSkull);
    }

    const std::string solFile = modelFile.substr(0, modelFile.size() - 4) + "-sol.fif";
    StringList paths{modelFile};
    JSONArray layers;
    for (const auto& surf : bem) {
        const auto layer = surf.id == FIFFV_BEM_SURF_ID_HEAD ? "outer_skin" : surf.id == FIFFV_BEM_SURF_ID_SKULL ? "outer_skull"
                                                                                                                 : "inner_skull";
        const auto base = std::format("{}/{}-{}-{}", bemDir, m_settings.subject(), layer, surf.ntri);
        paths.push_back(base + ".pnt");
        paths.push_back(base + ".surf");
        layers += JSONObject{{"id", surf.id}, {"vertices", surf.np}, {"triangles", surf.ntri}, {"conductivity_S_per_m", surf.sigma}};
    }
    if (!m_settings.noSolution())
        paths.push_back(solFile);
    JSONArray files;
    for (const auto& file : paths) {
        if (fileExists(file) && (!m_settings.overwrite() || dirExists(file))) {
            Log::critical("Output {} already exists. Use --overwrite to replace existing files.", file);
            return 1;
        }
        for (const auto& input : {innerSkullFile, outerSkullFile, outerSkinFile}) {
            std::error_code ec;
            if (!input.empty() && std::filesystem::equivalent(path_from_utf8(file), path_from_utf8(input), ec)) {
                Log::critical("Output {} would overwrite the input {}.", file, input);
                return 1;
            }
        }
        files += file;
    }
    Log::info(">> 1. Creating the BEM geometry file...");
    if (auto written = bem.write(path_from_utf8(modelFile)); !written) {
        Log::critical("{}", written.error().what());
        return 1;
    }
    Log::info("BEM geometry file written to {}\n", modelFile);

    //
    // >> 2. Creating ascii pnt files and surf files
    //
    Log::info(">> 2. Creating ascii pnt files and surf files...");

    std::size_t next = 1;
    for (const auto& surf : bem) {
        if (!exportPntFile(surf, paths[next]) || !exportSurfFile(surf, paths[next + 1]))
            return 1;
        next += 2;
    }
    if (!m_settings.noSolution()) {
        Log::info(">> 3. Computing the linear collocation solution...");
        if (!prepareBemSolution(modelFile, solFile)) {
            Log::critical("Model preparation failed.");
            return 1;
        } else {
            Log::info("\nThe model {} is now ready for use", solFile);
        }
    }

    m_settings.commandLine().print_result(JSONObject{{"files", files}, {"layers", layers}, {"fiff_coord_frame", FIFFV_COORD_MRI}, {"subject", m_settings.subject()}, {"solution", !m_settings.noSolution()}});
    Log::info("\nComplete.");
    return 0;
}

//=============================================================================================================

bool SetupForwardModel::locateSurface(const std::string& bemDir, const std::string& name,
                                      const std::string& ext, std::string& path) const
{
    // Try: <bem_dir>/<name>.<ext>
    path = bemDir + "/" + name + "." + ext;
    if (fileExists(path)) {
        return true;
    }

    // Try: <bem_dir>/<subject>-<name>.<ext>
    std::string alt = bemDir + "/" + m_settings.subject() + "-" + name + "." + ext;
    if (fileExists(alt)) {
        path = alt;
        return true;
    }

    // Not found
    return false;
}

//=============================================================================================================

bool SetupForwardModel::readAsciiTriFile(const std::string& fileName, int id, float sigma,
                                         float shift, BEMSurface& surf) const
{
    //
    // Read ASCII triangle file
    //
    // Format:
    //   nvert
    //   x1 y1 z1
    //   x2 y2 z2
    //   ...
    //   ntri
    //   v1 v2 v3   (1-based vertex indices)
    //   ...
    //
    if (!mne::tools::read_ascii_bem_tri(fileName, !m_settings.meters(), m_settings.swap(), surf))
        return false;
    surf.coord_frame = FIFFV_COORD_MRI;
    surf.id = id;
    surf.sigma = sigma;

    // Compute vertex normals
    return prepareGeometry(surf, shift);
}

//=============================================================================================================

bool SetupForwardModel::readFreeSurferSurf(const std::string& fileName, int id, float sigma,
                                           float shift, BEMSurface& surf) const
{
    auto geometry = FreeSurferSurface::read_geometry(path_from_utf8(fileName));
    if (!geometry) {
        Log::critical("{}", geometry.error().what());
        return false;
    }

    //
    // Populate BEM surface
    //
    surf.np = static_cast<int>(geometry->rr.rows());
    surf.ntri = static_cast<int>(geometry->tris.rows());
    surf.coord_frame = FIFFV_COORD_MRI;
    surf.rr = geometry->rr;
    surf.itris = geometry->tris;
    surf.id = id;
    surf.sigma = sigma;

    // Compute vertex normals
    surf.nn = FreeSurferSurface::compute_normals(Eigen::MatrixX3f(surf.rr), Eigen::MatrixX3i(surf.itris));

    // Shift vertices if requested
    return prepareGeometry(surf, shift);
}

//=============================================================================================================

bool SetupForwardModel::prepareGeometry(BEMSurface& surf, float shift) const
{
    if (m_settings.icoLevel() >= 0) {
        auto reduced = downsample_bem_surface(surf, m_settings.icoLevel());
        if (!reduced) {
            Log::critical("{}", reduced.error().what());
            return false;
        }
        surf = std::move(*reduced);
    }
    if (shift != 0.0f)
        shiftVertices(surf, shift / 1000.0f);
    if (surf.np <= 0 || surf.ntri <= 0 || !surf.rr.allFinite() || !surf.nn.allFinite()) {
        Log::critical("BEM layer {} has empty or non-finite geometry.", surf.id);
        return false;
    }
    return true;
}

//=============================================================================================================

void SetupForwardModel::shiftVertices(BEMSurface& surf, float shift) const
{
    for (int k = 0; k < surf.np; ++k) {
        surf.rr(k, 0) += shift * surf.nn(k, 0);
        surf.rr(k, 1) += shift * surf.nn(k, 1);
        surf.rr(k, 2) += shift * surf.nn(k, 2);
    }

    // Recompute normals after shifting
    surf.nn = FreeSurferSurface::compute_normals(Eigen::MatrixX3f(surf.rr), Eigen::MatrixX3i(surf.itris));

    Log::info("FreeSurferSurface vertices shifted by {:6.1f} mm.", 1000.0f * shift);
}

//=============================================================================================================

bool SetupForwardModel::exportPntFile(const BEMSurface& surf,
                                      const std::string& fileName) const
{
    //
    // Write ASCII .pnt file (mne_list_bem equivalent)
    //
    // Format: nvert on first line, then one "x y z" per line in mm
    //
    std::ofstream out(path_from_utf8(fileName));
    if (!out) {
        Log::critical("Could not open {} for writing", fileName);
        return false;
    }

    out << surf.np << "\n";
    for (int k = 0; k < surf.np; ++k) {
        // Convert from meters to mm for output
        out << std::format("{:.4f} {:.4f} {:.4f}\n",
                           static_cast<double>(surf.rr(k, 0)) * 1000.0,
                           static_cast<double>(surf.rr(k, 1)) * 1000.0,
                           static_cast<double>(surf.rr(k, 2)) * 1000.0);
    }
    out.close();
    if (!out) {
        Log::critical("Failed to finish writing {}.", fileName);
        return false;
    }
    Log::info("Written {}", fileName);
    return true;
}

//=============================================================================================================

bool SetupForwardModel::exportSurfFile(const BEMSurface& surf,
                                       const std::string& fileName) const
{
    //
    // Write FreeSurfer binary surface file (mne_list_bem --surf equivalent)
    //
    auto file = FileByteStream::open(path_from_utf8(fileName), FileByteStream::Mode::Write);
    if (!file) {
        Log::critical("Could not open {} for writing", fileName);
        return false;
    }

    // Magic number for triangle surface: 0xFFFFFE
    const std::array<std::uint8_t, 3> magic = {0xFF, 0xFF, 0xFE};
    const std::string_view comment = "created by mne_setup_forward_model\n\n";
    bool ok = file->write(magic.data(), magic.size()) == magic.size() &&
        file->write(comment.data(), comment.size()) == comment.size() &&
        file->write_big_endian(static_cast<std::int32_t>(surf.np)) &&
        file->write_big_endian(static_cast<std::int32_t>(surf.ntri));
    for (int k = 0; ok && k < surf.np; ++k)
        for (int axis = 0; axis < 3; ++axis)
            ok = ok && file->write_big_endian(surf.rr(k, axis) * 1000.0f);
    for (int k = 0; ok && k < surf.ntri; ++k)
        for (int corner = 0; corner < 3; ++corner)
            ok = ok && file->write_big_endian(static_cast<std::int32_t>(surf.itris(k, corner)));
    if (!ok || !file->flush()) {
        Log::critical("Failed to finish writing {}.", fileName);
        return false;
    }
    file->close();
    Log::info("Written {}", fileName);
    return true;
}

//=============================================================================================================

bool SetupForwardModel::prepareBemSolution(const std::string& bemFile,
                                           const std::string& solFile) const
{
    //
    // Compute the BEM solution matrix using ConductorModel
    // (mne_prepare_bem_model --bem $model --sol $model_sol --method linear)
    //
    // Steps:
    //   1. Load BEM surfaces from the geometry file
    //   2. Compute the linear collocation solution
    //   3. Save the BEM model with the solution to a new FIFF file
    //
    std::unique_ptr<ConductorModel> bemModel;

    if (m_settings.homogeneous()) {
        bemModel = ConductorModel::fwd_bem_load_homog_surface(path_from_utf8(bemFile));
    } else {
        bemModel = ConductorModel::fwd_bem_load_three_layer_surfaces(path_from_utf8(bemFile));
    }

    if (!bemModel) {
        Log::critical("Could not load BEM surfaces from {}", bemFile);
        return false;
    }

    Log::info("Computing the linear collocation solution...");

    int result = bemModel->fwd_bem_compute_solution(FWD_BEM_LINEAR_COLL);
    if (result != 0) {
        Log::critical("BEM solution computation failed.");
        return false;
    }

    Log::info("Solution computed.");

    Log::info("Saving...");
    if (bemModel->fwd_bem_save_model(path_from_utf8(solFile)) != 0) {
        Log::critical("Could not write {}", solFile);
        return false;
    }
    Log::info("Saved the result to {}", solFile);


    return true;
}
