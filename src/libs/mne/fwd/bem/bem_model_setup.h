//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     bem_model_setup.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Makes the BEM model, its solution and the head surface of a FreeSurfer subject, as mne.make_bem_model,
 *           mne.make_bem_solution and mne.bem.make_scalp_surfaces do.
 */

#ifndef FWD_BEM_MODEL_SETUP_H
#define FWD_BEM_MODEL_SETUP_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/fwd/fwd_global.h>
#include "bem_surface.h"
#include "bem_surface_set.h"
#include "conductor_model.h"
#include <mne/base/error.h>
#include <mne/fwd/source_space/source_space_setup.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE MNE
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief How make_bem_model() works.
 *
 * @since 3.0.0
 */
struct FWDSHARED_EXPORT BEMModelSetup
{
    std::optional<int> ico = 4;                             /**< The ico grade the surfaces are reduced to; none keeps them. */
    std::vector<float> conductivity = {0.3f, 0.006f, 0.3f}; /**< S/m of brain, skull and scalp; one value for a single layer. */
};

//=============================================================================================================
/**
 * @brief The BEM model of make_bem_model(): its surfaces and the smallest distance between neighbouring surfaces.
 *
 * @since 3.0.0
 */
struct FWDSHARED_EXPORT BEMModel
{
    BEMSurfaceSet surfaces;          /**< The surfaces, outermost first (head, skull, brain), in MRI coordinates in m. */
    std::vector<double> thicknesses; /**< The smallest distance from each surface to the next one inside, in m. */
};

//=============================================================================================================
/**
 * Makes the BEM model of a subject as mne.make_bem_model(subject, ico, conductivity) does: the surfaces
 * bem/inner_skull.surf (and with three layers bem/outer_skull.surf and bem/outer_skin.surf) are reduced to the ico
 * grade (they must be subdivided icosahedra of the same numbering, as the watershed and FLASH surfaces are), checked
 * (every vertex in three triangles or more, closed, at least 50 mm wide, every surface inside the next one out) and
 * given their conductivities. The positions are in MRI (surface RAS) coordinates in m.
 *
 * @param[in] subjects_dir  The FreeSurfer SUBJECTS_DIR.
 * @param[in] subject       The subject.
 * @param[in] setup         The ico grade and conductivities.
 *
 * @return The model, or NotFound for a missing surface, Format for a surface that cannot be used,
 *         InvalidArgument for conductivities that are not one or three.
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT Expected<BEMModel> make_bem_model(const std::filesystem::path& subjects_dir, const std::string& subject,
                                                   const BEMModelSetup& setup = {});

//=============================================================================================================
/**
 * Computes the linear collocation solution of a BEM model as mne.make_bem_solution does (with the isolated skull
 * approach for three layers).
 *
 * @param[in] model_file    The model, as written by BEMSurfaceSet::write().
 * @param[in] progress      Reports progress; returning false cancels before the next stage.
 *
 * @return The model with its solution, or why it cannot be computed (Format), or Cancelled.
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT Expected<std::unique_ptr<ConductorModel>> make_bem_solution(const std::filesystem::path& model_file,
                                                                             const SetupProgress& progress = {});

//=============================================================================================================
/**
 * The dense head surface of a subject as mne.bem.make_scalp_surfaces writes it to bem/\<subject\>-head-dense.fif:
 * surf/lh.seghead (or lh.smseghead) of mkheadsurf, checked, as a BEM surface of the head (id 4, sigma 1) in MRI
 * coordinates in m.
 *
 * @param[in] subjects_dir  The FreeSurfer SUBJECTS_DIR.
 * @param[in] subject       The subject.
 *
 * @return The surface, or NotFound if mkheadsurf has not made the scalp surface, Format for a surface with defects.
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT Expected<BEMSurface> make_head_surface(const std::filesystem::path& subjects_dir, const std::string& subject);

//=============================================================================================================
/**
 * @param[in] subject   The subject.
 * @param[in] model     The surfaces of the model.
 *
 * @return The name MNE gives the model file, e.g. "sample-5120-5120-5120-bem.fif".
 *
 * @since 3.0.0
 */
FWDSHARED_EXPORT std::string bem_model_file_name(const std::string& subject, const BEMSurfaceSet& model);

//=============================================================================================================
/**
 * Reduces a BEM surface with canonical MNE icosahedral connectivity. Matches vertices on the unit
 * icosahedron, retains the corresponding anatomical coordinates and recomputes vertex normals.
 *
 * @param[in] surface  Input mesh in metres with the MNE vertex numbering and triangle winding.
 * @param[in] grade    Target subdivision, 0 to 6, at most the input grade.
 * @return The reduced mesh in the original coordinate frame with unchanged id and conductivity,
 *         or an error for inconsistent geometry or missing canonical surfaces.
 * @since 3.0.0
 */
FWDSHARED_EXPORT Expected<BEMSurface> downsample_bem_surface(const BEMSurface& surface, int grade);

} // namespace mne

#endif // FWD_BEM_MODEL_SETUP_H
