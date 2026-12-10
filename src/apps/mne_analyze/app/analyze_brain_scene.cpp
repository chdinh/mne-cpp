//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     analyze_brain_scene.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    AnalyzeBrainScene: a brain scene of MNE Analyze that follows the session.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "analyze_brain_scene.h"

#include <mne/base/base.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/LU>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

/** @return The camera preset of a view direction, as MNE-Python names them, for the hemispheres shown. */
int preset_of(const std::string& direction, const std::string& hemisphere)
{
    const bool right = hemisphere == "rh";
    if (direction == "lateral") {
        return static_cast<int>(right ? viz::ViewPreset::Right : viz::ViewPreset::Left);
    }
    if (direction == "medial") {
        return static_cast<int>(right ? viz::ViewPreset::Left : viz::ViewPreset::Right);
    }
    if (direction == "dorsal") {
        return static_cast<int>(viz::ViewPreset::Top);
    }
    if (direction == "ventral") {
        return static_cast<int>(viz::ViewPreset::Bottom);
    }
    if (direction == "rostral") {
        return static_cast<int>(viz::ViewPreset::Front);
    }
    if (direction == "caudal") {
        return static_cast<int>(viz::ViewPreset::Back);
    }
    return static_cast<int>(viz::ViewPreset::Perspective);
}

std::string colormap_name(const std::string& colormap)
{
    if (colormap == "mne") {
        return "MNE";
    }
    if (colormap == "viridis") {
        return "Viridis";
    }
    if (colormap == "jet") {
        return "Jet";
    }
    if (colormap == "cool") {
        return "Cool";
    }
    if (colormap == "bone") {
        return "Bone";
    }
    if (colormap == "redblue") {
        return "RedBlue";
    }
    return "Hot";
}

std::string bem_name(int id)
{
    switch (id) {
        case FIFFV_BEM_SURF_ID_HEAD:
            return "head";
        case FIFFV_BEM_SURF_ID_SKULL:
            return "outer_skull";
        case FIFFV_BEM_SURF_ID_BRAIN:
            return "inner_skull";
        default:
            return std::format("surface_{}", id);
    }
}

viz::Image image_of(const RasterImage& raster)
{
    viz::Image image = viz::Image::transparent(raster.width(), raster.height());
    for (int y = 0; y < raster.height(); ++y) {
        for (int x = 0; x < raster.width(); ++x) {
            const RGB c = raster.pixel(x, y);
            image.set_pixel(x, y, viz::Color{c.r, c.g, c.b, 255});
        }
    }
    return image;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

AnalyzeBrainScene::AnalyzeBrainScene(AnalyzeSession& session, Mode mode, viz::Dispatcher dispatcher)
: m_session(session)
, m_mode(mode)
, m_tree(std::make_unique<viz::BrainSceneTree>())
, m_view(std::make_unique<viz::BrainSceneView>(std::move(dispatcher)))
{
    m_view->setTree(m_tree.get());
    m_view->setInfoPanelVisible(false);
    m_view->setSensorTransEnabled(true);
    m_view->callbacks().source_estimate_loaded = [this](int) {
        m_estimateShown = true;
        apply_view();
    };
    rebuild();
}

//=============================================================================================================

AnalyzeBrainScene::~AnalyzeBrainScene()
{
    m_view->stopAllStreaming();
    m_view->setElectrodes(nullptr);
    for (int i = 0; i < 3; ++i) {
        m_view->setSlice(i, nullptr);
    }
    m_view->setTree(nullptr);
}

//=============================================================================================================

void AnalyzeBrainScene::update(AnalyzeSession::Change change)
{
    switch (change) {
        case AnalyzeSession::Change::Subject:
        case AnalyzeSession::Change::Files:
            rebuild();
            break;
        case AnalyzeSession::Change::Estimate:
            load_estimate();
            apply_view();
            break;
        case AnalyzeSession::Change::View:
        case AnalyzeSession::Change::Pick:
            slice_mri();
            apply_view();
            break;
        case AnalyzeSession::Change::Step:
            apply_view();
            break;
        case AnalyzeSession::Change::Selection:
            break;
    }
}

//=============================================================================================================

void AnalyzeBrainScene::rebuild()
{
    m_view->stopAllStreaming();
    m_view->setElectrodes(nullptr);
    m_view->clearEvoked();
    m_view->setVideoOverlayEnabled(false);
    m_tree->clear();
    m_view->clearTransformation();
    m_notes.clear();
    m_placed.clear();
    m_bemNames.clear();
    m_hasSensors = false;
    m_hasField = false;
    m_hasVideo = false;
    m_fieldCondition = -1;
    m_estimateShown = false;
    m_preset.clear();
    m_hemisphere.clear();
    m_electrodes.reset();

    const AnalyzeSubject& subject = m_session.subject();
    const std::string name = subject.empty() ? std::string("subject") : subject.name;
    for (const auto& [key, surface] : subject.surfaces) {
        const std::string hemi = key.substr(0, 2);
        const std::string type = key.substr(3);
        // The multimodal scene lies in the MRI: no inflated surface there
        if (m_mode == Mode::Multimodal && type == "inflated") {
            continue;
        }
        m_tree->addSurface(name, hemi, type, *surface);
    }
    for (int hemi = 0; hemi < 2; ++hemi) {
        if (const auto& aparc = subject.aparc.at(static_cast<std::size_t>(hemi))) {
            m_tree->addAnnotation(name, hemi == 0 ? "lh" : "rh", *aparc);
        }
    }
    if (!subject.empty()) {
        m_placed.push_back("cortex");
    }

    // Head coordinates move to the MRI with the session's transform, or stay out
    const std::optional<Transform> headToMri = m_session.head_to_mri();
    if (headToMri) {
        m_view->setTransformation(*headToMri);
    }
    const auto needs_transform = [&](const std::string& what) {
        m_notes.push_back(std::format("{} are in head coordinates: open a -trans.fif (or an inverse operator) to place them on the MRI", what));
    };
    const AnalyzeSession::File* measurement = m_session.latest(AnalyzeFileKind::Evoked);
    if (measurement == nullptr) {
        measurement = m_session.latest(AnalyzeFileKind::Raw);
    }
    if (measurement == nullptr) {
        measurement = m_session.latest(AnalyzeFileKind::Digitizer);
    }
    if (measurement != nullptr) {
        if (!headToMri) {
            needs_transform("Sensors and digitizer points");
        } else if (m_view->loadSensors(measurement->content->path)) {
            m_hasSensors = true;
            m_placed.push_back("sensors");
        }
    }
    if (const AnalyzeSession::File* dipoles = m_session.latest(AnalyzeFileKind::Dipoles)) {
        if (!headToMri) {
            needs_transform("Dipoles");
        } else {
            m_tree->addDipoles(*dipoles->content->dipoles);
            m_placed.push_back("dipoles");
        }
    }
    // Every BEM surface opened, the newest of each name: a model's three layers and a dense head surface together
    for (auto file = m_session.files().rbegin(); file != m_session.files().rend(); ++file) {
        if ((file->content->kind != AnalyzeFileKind::Bem && file->content->kind != AnalyzeFileKind::BemSolution) || !file->content->bem) {
            continue;
        }
        for (const BEMSurface& surface : *file->content->bem) {
            if (surface.coord_frame != FIFFV_COORD_MRI) {
                m_notes.push_back(std::format("The BEM surface {} is not in MRI coordinates", BEMSurface::id_name(surface.id)));
                continue;
            }
            const std::string bemName = bem_name(surface.id);
            if (std::ranges::find(m_bemNames, bemName) == m_bemNames.end()) {
                m_tree->addBemSurface(name, bemName, surface);
                m_bemNames.push_back(bemName);
            }
        }
        if (std::ranges::find(m_placed, "bem") == m_placed.end()) {
            m_placed.push_back("bem");
        }
    }
    if (const AnalyzeSession::File* spaces = m_session.latest(AnalyzeFileKind::SourceSpace)) {
        const SourceSpaceHemisphere* first = spaces->content->source_spaces->hemisphereAt(0);
        if (first != nullptr && first->coord_frame == FIFFV_COORD_MRI) {
            m_tree->addSourceSpace(*spaces->content->source_spaces);
            m_placed.push_back("source_space");
        } else {
            m_notes.push_back("The source space is not in MRI coordinates");
        }
    }
    if (m_mode == Mode::Multimodal) {
        if (const AnalyzeSession::File* electrodes = m_session.latest(AnalyzeFileKind::Electrodes)) {
            IEEGImplantation implantation = *electrodes->content->electrodes;
            bool placed = true;
            if (electrodes->content->electrode_frame == "scanner") {
                // Scanner RAS of the T1 to surface RAS, as MNE's convert_montage_to_mri
                const std::shared_ptr<const MRIVolume> t1 = m_session.mri();
                if (t1) {
                    implantation = implantation.transformed(t1->computeVox2RasTkr() * t1->computeVox2Ras().inverse(), "surface RAS");
                } else {
                    placed = false;
                    m_notes.push_back("The electrodes are in scanner RAS: open the subject (its T1) to place them");
                }
            }
            if (placed) {
                m_electrodes = std::make_unique<viz::ElectrodeObject>();
                m_electrodes->setImplantation(implantation);
                if (const AnalyzeSession::File* values = m_session.latest(AnalyzeFileKind::ContactValues)) {
                    m_electrodes->setContactValues(*values->content->contact_values);
                }
                m_view->setElectrodes(m_electrodes.get());
                m_placed.push_back("electrodes");
            }
        }
        if (const AnalyzeSession::File* image = m_session.latest(AnalyzeFileKind::Image)) {
            Eigen::Vector3f top;
            const Eigen::Vector3f focus = m_view->bemTopVertexInMri(top) ? Eigen::Vector3f(top + Eigen::Vector3f(0.0f, 0.0f, 0.02f)) : Eigen::Vector3f(0.0f, 0.0f, 0.13f);
            m_view->setVideoOverlayFocusPosition(focus);
            m_view->setVideoOverlaySize(0.08f);
            m_view->setVideoOverlayOpacity(0.92f);
            m_view->pushVideoOverlayFrame(image_of(*image->content->image));
            m_hasVideo = true;
            m_placed.push_back("video");
        }
    }
    m_slicedVolume.reset();
    m_slicedAt = {1e9, 1e9, 1e9};
    slice_mri();
    load_estimate();
    apply_view();
}

//=============================================================================================================

void AnalyzeBrainScene::load_estimate()
{
    m_estimateShown = false;
    m_view->clearSourceEstimate();
    const AnalyzeEstimate* estimate = m_session.estimate();
    if (estimate == nullptr || m_session.subject().empty()) {
        return;
    }
    // Every surface type shows the estimate; the active one is set before loading
    m_view->setActiveSurface(m_mode == Mode::Multimodal ? "pial" : m_session.view().surface);
    if (estimate->src) {
        if (const Expected<void> loaded = m_view->loadSourceEstimate(estimate->stc, *estimate->src); !loaded) {
            m_notes.push_back(std::format("The estimate is not shown: {}", loaded.error().what()));
        }
    } else if (!estimate->files[0].empty() || !estimate->files[1].empty()) {
        m_view->loadSourceEstimate(estimate->files[0], estimate->files[1]);
    }
}

//=============================================================================================================

void AnalyzeBrainScene::slice_mri()
{
    if (m_mode != Mode::Multimodal) {
        return;
    }
    const std::shared_ptr<const MRIVolume> volume = m_session.mri();
    const std::array<double, 3>& at = m_session.view().crosshair;
    if (volume == m_slicedVolume && at == m_slicedAt) {
        return;
    }
    for (int i = 0; i < 3; ++i) {
        m_view->setSlice(i, nullptr);
    }
    m_slicedVolume = volume;
    m_slicedAt = at;
    m_slices.clear();
    if (!volume) {
        return;
    }
    m_slices = viz::MRISliceObject::orthogonal(*volume, Eigen::Vector3f(static_cast<float>(at[0]), static_cast<float>(at[1]), static_cast<float>(at[2])));
    for (std::size_t i = 0; i < m_slices.size(); ++i) {
        m_slices[i].setOpacity(0.92f);
        m_view->setSlice(static_cast<int>(i), &m_slices[i]);
    }
}

//=============================================================================================================

void AnalyzeBrainScene::apply_view()
{
    const AnalyzeViewState& state = m_session.view();
    const auto shown = [&state](const std::string& layer) {
        const auto found = state.layers.find(layer);
        return found != state.layers.end() && found->second;
    };
    const std::string surface = m_mode == Mode::Multimodal ? (state.surface == "white" ? "white" : "pial") : state.surface;
    m_view->setActiveSurface(surface);
    m_view->setHemiVisible(0, shown("cortex") && state.hemisphere != "rh");
    m_view->setHemiVisible(1, shown("cortex") && state.hemisphere != "lh");
    // The Anatomy step shows the anatomy alone: the source space, the BEM and the cortex, not what was measured
    const bool anatomy = m_session.step() == "anatomy";
    const bool estimate = !anatomy && shown("estimate") && m_session.estimate() != nullptr;
    m_view->setVisualizationMode(estimate ? "Source Estimate" : (shown("annotation") ? "Annotation" : "Surface"));
    m_view->setSourceColormap(colormap_name(state.colormap));
    const std::array<double, 3> limits = m_session.effective_thresholds();
    if (limits[2] > 0.0) {
        m_view->setSourceThresholds(static_cast<float>(limits[0]), static_cast<float>(limits[1]), static_cast<float>(limits[2]));
    }
    if (m_estimateShown && m_view->stcNumTimePoints() > 0) {
        m_view->setTimePoint(m_view->closestStcIndex(static_cast<float>(state.time)));
    }
    // The inflated cortex has no place in the head: what lies in the MRI is shown with the pial and white surfaces only
    const bool inHead = surface != "inflated";
    m_view->setDipoleVisible(!anatomy && inHead && shown("dipoles"));
    m_view->setSensorVisible("MEG", !anatomy && inHead && shown("sensors"));
    m_view->setSensorVisible("EEG", !anatomy && inHead && shown("sensors"));
    m_view->setSensorVisible("Digitizer", !anatomy && inHead && shown("digitizer"));
    m_view->setSensorVisible("MEG Helmet", !anatomy && inHead && shown("helmet"));
    for (const std::string& name : m_bemNames) {
        m_view->setBemVisible(name, inHead && shown("bem"));
    }
    m_view->setSourceSpaceVisible(inHead && shown("source_space"));
    m_view->setMriSlicesVisible(m_mode == Mode::Multimodal && shown("mri"));
    if (m_electrodes) {
        m_electrodes->setVisible(shown("electrodes"));
    }
    m_view->setVideoOverlayEnabled(m_hasVideo && shown("video"));
    // The field of the evoked responses on the helmet, at the time shown
    const AnalyzeSession::File* evoked = m_session.latest(AnalyzeFileKind::Evoked);
    if (!anatomy && shown("field") && evoked != nullptr && m_session.head_to_mri() && m_mode == Mode::Cortex) {
        if (m_fieldCondition != state.condition) {
            m_hasField = m_view->loadSensorField(evoked->content->path, state.condition);
            m_fieldCondition = state.condition;
        }
        if (m_hasField) {
            m_view->setSensorFieldVisible("MEG", true);
            const int index = m_view->closestSensorFieldIndex(static_cast<float>(state.time));
            if (index >= 0) {
                m_view->setSensorFieldTimePoint(index);
            }
        }
    } else if (m_hasField) {
        m_view->setSensorFieldVisible("MEG", false);
    }
    // The BEM surfaces are glass around the brain
    m_view->setBemShaderMode("Holographic");
    // The multimodal scene shows the cortex as a glass shell around the slices and contacts
    if (m_mode == Mode::Multimodal) {
        for (const int id : m_tree->nodes()) {
            if (m_tree->node(id).kind == viz::BrainSceneTree::Kind::Surface) {
                m_tree->setAlpha(id, shown("mri") && m_slicedVolume ? 0.35f : 1.0f);
            }
        }
    }
    // The camera frames the hemispheres shown of the surface shown
    if (m_mode == Mode::Cortex) {
        Eigen::Vector3f low = Eigen::Vector3f::Constant(std::numeric_limits<float>::max());
        Eigen::Vector3f high = Eigen::Vector3f::Constant(std::numeric_limits<float>::lowest());
        for (const char* hemi : {"lh", "rh"}) {
            if (state.hemisphere != "both" && state.hemisphere != hemi) {
                continue;
            }
            if (const auto found = m_view->surfaces().find(std::string(hemi) + "_" + surface); found != m_view->surfaces().end() && found->second) {
                Eigen::Vector3f a;
                Eigen::Vector3f b;
                found->second->boundingBox(a, b);
                low = low.cwiseMin(a);
                high = high.cwiseMax(b);
            }
        }
        // The BEM surfaces shown are framed with the cortex
        if (inHead && shown("bem")) {
            for (const std::string& name : m_bemNames) {
                if (const auto found = m_view->surfaces().find("bem_" + name); found != m_view->surfaces().end() && found->second) {
                    Eigen::Vector3f a;
                    Eigen::Vector3f b;
                    found->second->boundingBox(a, b);
                    low = low.cwiseMin(a);
                    high = high.cwiseMax(b);
                }
            }
        }
        if ((high - low).minCoeff() > 0.0f) {
            m_view->setCameraFocusOverride((low + high) * 0.5f, (high - low).maxCoeff());
        } else {
            m_view->clearCameraFocusOverride();
        }
    }
    // The direction: a camera preset of the single view, without a user rotation; changed only when it changes,
    // so a user's turn stays until the next direction
    if (state.preset != m_preset || state.hemisphere != m_hemisphere) {
        m_preset = state.preset;
        m_hemisphere = state.hemisphere;
        const Eigen::Quaternionf target = viz::view_preset_rotation(preset_of(state.preset, state.hemisphere));
        m_view->setInitialCameraRotation(target * viz::perspective_preset_rotation().inverse());
    }
}

//=============================================================================================================

JSONObject AnalyzeBrainScene::inspect() const
{
    JSONArray notes;
    for (const std::string& note : m_notes) {
        notes.append(note);
    }
    return JSONObject{{"mode", std::string(m_mode == Mode::Cortex ? "cortex" : "multimodal")},
                      {"placed", JSONArray::from_string_list(m_placed)},
                      {"estimate_shown", m_estimateShown},
                      {"slices", static_cast<std::int64_t>(m_slices.size())},
                      {"electrodes", m_electrodes ? m_electrodes->totalContactCount() : 0},
                      {"notes", notes}};
}
