//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     analyze_dipoles.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The Dipoles step of MNE Analyze: the analyze.dipoles.* commands on DipoleFit (mne_dipole_fit,
 *           mne.fit_dipole) and the .dip and .bdip files of MNE-C and xfit.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "analyze_dipoles.h"
#include "analyze_commands.h"
#include "analyze_inverse.h"
#include "analyze_results.h"
#include "analyze_schema.h"
#include "analyze_session.h"

#include <mne/core/core.h>
#include <mne/engine/engine.h>
#include <mne/fwd/fwd.h>
#include <mne/io/io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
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

using Outcome = std::expected<JSONValue, CommandError>;

JSONArray mm_of(const Eigen::Vector3d& metres)
{
    return JSONArray{metres.x() * 1000.0, metres.y() * 1000.0, metres.z() * 1000.0};
}

/** A file a step reads: its path and, if it is open, its id. */
struct DipoleInput
{
    std::filesystem::path path;
    std::string id;
};

/** An opened file's id or a file of @p params[key]; else the file of one of @p kinds opened last; else the first fallback that exists. */
std::optional<DipoleInput> input_of(const AnalyzeSession& session, const JSONObject& params, const std::string& key, const std::vector<AnalyzeFileKind>& kinds,
                                    const std::vector<std::filesystem::path>& fallbacks)
{
    const std::string given = params[key].to_std_string();
    if (!given.empty()) {
        if (const AnalyzeSession::File* file = session.file(given)) {
            return DipoleInput{file->content->path, file->id};
        }
        return DipoleInput{path_from_utf8(given), {}};
    }
    for (auto it = session.files().rbegin(); it != session.files().rend(); ++it) {
        if (std::ranges::find(kinds, it->content->kind) != kinds.end()) {
            return DipoleInput{it->content->path, it->id};
        }
    }
    std::error_code error;
    for (const std::filesystem::path& fallback : fallbacks) {
        if (!fallback.empty() && std::filesystem::exists(fallback, error)) {
            return DipoleInput{fallback, {}};
        }
    }
    return std::nullopt;
}

/** What a fit job computes and its finish shows. */
struct FitOutcome
{
    AnalyzeDipoles dipoles;
    std::vector<double> inner_skull_mm; /**< Distance of each dipole to the inner skull, negative outside; empty for a sphere. */
};

/** The dipoles with each one's place: what analyze.dipoles.list and the fit return. */
JSONObject dipoles_json(const AnalyzeSession& session, const std::vector<double>& inner_skull_mm = {})
{
    const AnalyzeDipoles* dipoles = session.dipoles();
    if (dipoles == nullptr) {
        return JSONObject{{"count", 0}};
    }
    JSONArray list;
    JSONObject best;
    const int bestIndex = dipoles->best();
    for (int i = 0; i < dipoles->set.size(); ++i) {
        JSONObject entry = analyze_dipole_json(dipoles->set[i], i);
        if (const std::optional<AnalyzeDipolePlace> place = session.dipole_place(i)) {
            for (const auto& [key, value] : place->to_json()) {
                if (key != "head_mm") {
                    entry.insert(key, value);
                }
            }
        }
        if (static_cast<std::size_t>(i) < inner_skull_mm.size()) {
            entry.insert("inner_skull_mm", inner_skull_mm[static_cast<std::size_t>(i)]);
        }
        if (i == bestIndex) {
            best = entry;
        }
        list.append(std::move(entry));
    }
    return JSONObject{{"method", dipoles->method},
                      {"condition", dipoles->condition},
                      {"nave", dipoles->nave},
                      {"file", utf8_from_path(dipoles->file)},
                      {"count", dipoles->set.size()},
                      {"selected", dipoles->selected},
                      {"best", bestIndex >= 0 ? JSONValue(best) : JSONValue(nullptr)},
                      {"parameters", dipoles->parameters},
                      {"dipoles", list}};
}

/** @return The distance of each dipole (head coordinates) to the inner skull of @p bem (MRI), m, negative outside; empty if it has none. */
std::vector<double> inner_skull_distances(const std::filesystem::path& bem, const Transform& head_to_mri, const Dipole& set)
{
    const Expected<BEMSurfaceSet> surfaces = BEMSurfaceSet::read(bem, false);
    if (!surfaces) {
        return {};
    }
    const BEMSurface* inner = nullptr;
    for (std::size_t s = 0; s < surfaces->size(); ++s) {
        if ((*surfaces)[s].id == FIFFV_BEM_SURF_ID_BRAIN && (*surfaces)[s].coord_frame == FIFFV_COORD_MRI) {
            inner = &(*surfaces)[s];
        }
    }
    if (inner == nullptr || inner->rr.rows() == 0 || inner->nn.rows() != inner->rr.rows()) {
        return {};
    }
    const Eigen::Matrix4d trans = head_to_mri.trans.cast<double>();
    std::vector<double> distances;
    for (const ECD& ecd : set) {
        const Eigen::Vector3f at = (trans * ecd.rd.cast<double>().homogeneous()).head<3>().cast<float>();
        Eigen::Index nearest = 0;
        const float squared = (inner->rr.rowwise() - at.transpose()).rowwise().squaredNorm().minCoeff(&nearest);
        // The normals of the inner skull point out of the brain
        const bool outside = (at - inner->rr.row(nearest).transpose()).dot(inner->nn.row(nearest).transpose()) > 0.0f;
        distances.push_back((outside ? -1.0 : 1.0) * std::sqrt(static_cast<double>(squared)));
    }
    return distances;
}

/**
 * @return The first and last sample of @p times in the window [tmin, tmax] as mne.Evoked.crop(tmin, tmax) takes it:
 *         from the sample nearest tmin to the sample nearest tmax, both included; nothing for none.
 */
std::optional<std::pair<Eigen::Index, Eigen::Index>> window_of(const Eigen::RowVectorXf& times, double sfreq, double tmin, double tmax)
{
    // As MNE-Python's _time_mask: the bounds go to half a sample around the samples nearest to them
    const double low = std::round(tmin * sfreq) - 0.5;
    const double high = std::round(tmax * sfreq) + 0.5;
    Eigen::Index first = -1;
    Eigen::Index last = -1;
    for (Eigen::Index i = 0; i < times.size(); ++i) {
        const double sample = static_cast<double>(times(i)) * sfreq;
        if (sample >= low && sample <= high) {
            first = first < 0 ? i : first;
            last = i;
        }
    }
    if (first < 0) {
        return std::nullopt;
    }
    return std::make_pair(first, last);
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

int AnalyzeDipoles::best() const
{
    int best = -1;
    for (int i = 0; i < set.size(); ++i) {
        if (best < 0 || set[i].good > set[best].good) {
            best = i;
        }
    }
    return best;
}

//=============================================================================================================

JSONObject AnalyzeDipolePlace::to_json() const
{
    const bool onSubject = vertex >= 0;
    return JSONObject{{"frame", mri ? "MRI (surface RAS)" : "head"},
                      {"position_mm", mm_of(mri ? *mri : head)},
                      {"head_mm", mm_of(head)},
                      {"orientation_mri", mri_moment ? JSONValue(JSONArray{mri_moment->x(), mri_moment->y(), mri_moment->z()}) : JSONValue(nullptr)},
                      {"hemisphere", onSubject ? JSONValue(std::string(hemisphere == 0 ? "lh" : "rh")) : JSONValue(nullptr)},
                      {"vertex", onSubject ? JSONValue(vertex) : JSONValue(nullptr)},
                      {"label", label},
                      {"white_distance_mm", onSubject ? JSONValue(distance * 1000.0) : JSONValue(nullptr)}};
}

//=============================================================================================================

JSONObject mne::analyze_dipole_json(const ECD& ecd, int index)
{
    const Eigen::Vector3d moment = ecd.Q.cast<double>();
    const double amplitude = moment.norm();
    const Eigen::Vector3d orientation = amplitude > 0.0 ? Eigen::Vector3d(moment / amplitude) : Eigen::Vector3d::Zero();
    // Member by member: GCC 14 at -O1 takes a temporary of an initializer list for uninitialized
    JSONObject json;
    json.insert("index", index);
    json.insert("time_ms", static_cast<double>(ecd.time) * 1000.0);
    json.insert("head_mm", mm_of(ecd.rd.cast<double>()));
    json.insert("orientation", JSONArray{orientation.x(), orientation.y(), orientation.z()});
    json.insert("amplitude_nam", amplitude * 1e9);
    json.insert("gof", static_cast<double>(ecd.good) * 100.0);
    json.insert("khi2", static_cast<double>(ecd.khi2));
    json.insert("nfree", ecd.nfree);
    if (ecd.conf_vol > 0.0f) {
        json.insert("conf_vol_mm3", static_cast<double>(ecd.conf_vol) * 1e9);
    } else {
        json.insert("conf_vol_mm3", JSONValue(nullptr));
    }
    return json;
}

//=============================================================================================================

std::filesystem::path mne::analyze_dipole_file(const std::filesystem::path& evoked, const std::string& condition, const std::string& method, bool binary)
{
    const std::string slug = analyze_file_slug(condition);
    return evoked.parent_path() / path_from_utf8(std::format("{}{}{}-{}.{}", analyze_fiff_stem(evoked), slug.empty() ? "" : "-", slug, method, binary ? "bdip" : "dip"));
}

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

void AnalyzeCommands::push_dipoles_undo(const std::string& command, const std::string& label, std::optional<AnalyzeDipoles> before, AnalyzeViewState view_before)
{
    std::optional<AnalyzeDipoles> after;
    if (const AnalyzeDipoles* now = m_session.dipoles()) {
        after = *now;
    }
    m_application.history().push(viz::UndoableChange{.command = command,
                                                     .label = label,
                                                     .undo =
                                                         [this, before = std::move(before), view_before]() {
                                                             m_session.set_dipoles(before);
                                                             m_session.set_view(view_before);
                                                             m_application.session().set_dirty();
                                                         },
                                                     .redo =
                                                         [this, after = std::move(after), view_after = m_session.view()]() {
                                                             m_session.set_dipoles(after);
                                                             m_session.set_view(view_after);
                                                             m_application.session().set_dirty();
                                                         }});
    m_application.session().set_dirty();
}

//=============================================================================================================

void AnalyzeCommands::show_dipole(int index, bool face)
{
    // The views go to the dipole: the MRI crosshair to where it lies, the time to when it was fitted; facing it, the
    // brain turns to the side of its hemisphere
    m_session.select_dipole(index);
    const AnalyzeDipoles* dipoles = m_session.dipoles();
    if (dipoles == nullptr || index < 0 || index >= dipoles->set.size()) {
        return;
    }
    AnalyzeViewState view = m_session.view();
    view.time = dipoles->set[index].time;
    if (const std::optional<AnalyzeDipolePlace> place = m_session.dipole_place(index); place && place->mri) {
        view.crosshair = {place->mri->x(), place->mri->y(), place->mri->z()};
        if (face && place->vertex >= 0) {
            view.hemisphere = place->hemisphere == 0 ? "lh" : "rh";
            view.preset = "lateral";
        }
    }
    m_session.set_view(std::move(view));
}

//=============================================================================================================

void AnalyzeCommands::register_dipole_commands()
{
    const auto bem_folder = [this]() {
        return m_session.subject().empty() ? std::filesystem::path() : m_session.subject().subjects_dir / path_from_utf8(m_session.subject().name) / "bem";
    };

    //=========================================================================================================
    // Fit
    //=========================================================================================================

    CommandEntry fit;
    fit.id = "analyze.dipoles.fit";
    fit.label = "Fit dipoles";
    fit.group = "Dipoles";
    fit.menu_path = "Dipoles/Fit Dipoles\xE2\x80\xA6";
    fit.description = "Fits an equivalent current dipole to the evoked responses at every sample of a time window, as mne.fit_dipole(evoked, cov, bem, trans) "
                      "and MNE-C's mne_dipole_fit do: the data and the fields whitened with the noise covariance (scaled by the number of averages) "
                      "and projected with the projectors of the responses, the best point of a guess grid inside the inner skull refined by simplex "
                      "searches until the position is accurate to tol; the moment, goodness of fit, khi^2 and the volume of the 95 % confidence "
                      "ellipsoid. The BEM model needs the head to MRI transform of the session (Alignment step or a -trans.fif). Shows the dipoles "
                      "in the brain and the MRI and their time courses, the best one selected.";
    fit.params = analyze_object_schema(JSONObject{
        {"evoked", analyze_file_property("Evoked responses", "An opened file's id or an -ave.fif; empty for the one opened last.")},
        {"condition", JSONObject{{"type", "integer"}, {"title", "Condition"}, {"minimum", 0}, {"default", 0}, {"description", "The index of the condition, e.g. 0 for 'Left Auditory' of the sample data."}}},
        {"tmin", analyze_number_property("Start", "Start of the window, s: every sample from it to tmax is fitted.", 0.07, -10.0, 60.0, "s")},
        {"tmax", analyze_number_property("End", "End of the window, s.", 0.08, -10.0, 60.0, "s")},
        {"baseline", analyze_bool_property("Baseline", "Subtract the mean before the stimulus, as baseline=(None, 0).", true)},
        {"covariance", analyze_file_property("Noise covariance", "An opened file's id or a -cov.fif; empty for the one opened last or <stem>-cov.fif next to the responses.")},
        {"model", analyze_enum_schema({"bem", "sphere"}, "The head model: the BEM solution, or a sphere around origin.", "bem")},
        {"bem_solution",
         analyze_file_property("BEM solution", "An opened file's id or a -bem-sol.fif; empty for the one opened last or the subject's 5120 solution (three layers with EEG).")},
        {"origin", JSONObject{{"type", "array"}, {"title", "Sphere origin"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 3}, {"maxItems", 3}, {"default", JSONArray{0.0, 0.0, 40.0}}, {"x-unit", "mm"}, {"description", "The origin of the sphere model in head coordinates, mm."}}},
        {"meg", analyze_bool_property("MEG", "Fit to the MEG channels.", true)},
        {"eeg", analyze_bool_property("EEG", "Fit to the EEG channels (the BEM needs three layers).", false)},
        {"guess_grid", analyze_number_property("Guess grid", "Spacing of the grid of first guesses inside the inner skull, mm (mne.fit_dipole: 20, MNE-C: 10).", 20.0, 2.0, 50.0, "mm")},
        {"guess_mindist", analyze_number_property("Guess distance", "Leave out guesses closer than this to the inner skull, mm.", 5.0, 0.0, 30.0, "mm")},
        {"guess_exclude", analyze_number_property("Guess exclusion", "Leave out guesses closer than this to the centre of the inner skull, mm.", 20.0, 0.0, 60.0, "mm")},
        {"mag_reg", analyze_number_property("Magnetometer regularisation", "Fraction of the mean magnetometer variance added to the noise covariance (mne.fit_dipole: 0, MNE-C: 0.1).", 0.0, 0.0, 1.0)},
        {"grad_reg", analyze_number_property("Gradiometer regularisation", "Fraction of the mean gradiometer variance added (mne.fit_dipole: 0, MNE-C: 0.1).", 0.0, 0.0, 1.0)},
        {"eeg_reg", analyze_number_property("EEG regularisation", "Fraction of the mean EEG variance added (mne.fit_dipole: 0, MNE-C: 0.1).", 0.0, 0.0, 1.0)},
        {"tol", analyze_number_property("Accuracy", "Accuracy of the positions, mm (the tol of mne.fit_dipole, 0.05); 0 for MNE-C's two simplex passes alone.", 0.05, 0.0, 5.0, "mm")}});
    fit.result = analyze_result_schema("{\"job\", \"label\"}; the job's result: {\"method\", \"condition\", \"nave\", \"count\", \"selected\", \"best\", \"parameters\", \"dipoles\": "
                                       "[{\"index\", \"time_ms\", \"head_mm\", \"orientation\", \"amplitude_nam\", \"gof\", \"khi2\", \"nfree\", \"conf_vol_mm3\", \"frame\", "
                                       "\"position_mm\", \"orientation_mri\", \"hemisphere\", \"vertex\", \"label\", \"white_distance_mm\", \"inner_skull_mm\"}]}");
    fit.effects = EffectConfigure;
    fit.examples = {JSONObject{{"condition", 0}, {"tmin", 0.07}, {"tmax", 0.08}},
                    JSONObject{{"condition", 1}, {"model", "sphere"}, {"origin", JSONArray{0.0, 0.0, 40.0}}, {"meg", true}, {"eeg", true}}};
    add_job(std::move(fit), [this, bem_folder](const JSONObject& params) -> std::expected<viz::JobPlan, CommandError> {
        const std::optional<DipoleInput> evoked = input_of(m_session, params, "evoked", {AnalyzeFileKind::Evoked}, {});
        if (!evoked) {
            return std::unexpected(CommandError{"not_found", "no evoked responses", "open an -ave.fif (analyze.file.open) or the MNE sample data (analyze.sample.open)"});
        }
        // The conditions, times and averages of the responses: of the file opened, else read here
        std::shared_ptr<const EvokedSet> set;
        if (const AnalyzeSession::File* open = evoked->id.empty() ? nullptr : m_session.file(evoked->id); open != nullptr && open->content->evoked) {
            set = open->content->evoked;
        } else {
            Expected<EvokedSet> read = read_evokeds(evoked->path);
            if (!read) {
                return std::unexpected(analyze_error_of(read.error(), "give the -ave.fif of the evoked responses"));
            }
            set = std::make_shared<const EvokedSet>(std::move(*read));
        }
        const int condition = static_cast<int>(params["condition"].to_integer(0));
        if (condition < 0 || condition >= std::ssize(set->evoked)) {
            std::string names;
            for (std::size_t c = 0; c < set->evoked.size(); ++c) {
                names += std::format("{}{} '{}'", c == 0 ? "" : ", ", c, set->evoked[c].comment);
            }
            return std::unexpected(CommandError{"invalid_params", std::format("{} has no condition {}", utf8_from_path(evoked->path.filename()), condition),
                                                std::format("condition is the index of a condition: 0 to {} ({})", std::ssize(set->evoked) - 1, names)});
        }
        const Evoked& responses = set->evoked[static_cast<std::size_t>(condition)];
        const double tmin = params["tmin"].to_double(0.07);
        const double tmax = params["tmax"].to_double(0.08);
        if (tmax < tmin) {
            return std::unexpected(CommandError{"invalid_params", std::format("the window ends at {:g} s before it starts at {:g} s", tmax, tmin),
                                                "tmin <= tmax, in seconds, e.g. 0.07 and 0.08 for the auditory N100"});
        }
        const auto window = window_of(responses.times, responses.info.sfreq, tmin, tmax);
        if (!window || responses.times.size() < 2) {
            return std::unexpected(CommandError{"invalid_params", std::format("no sample of '{}' lies between {:g} and {:g} s", responses.comment, tmin, tmax),
                                                std::format("the responses run from {:.4f} to {:.4f} s", responses.times.size() > 0 ? responses.times(0) : 0.0f,
                                                            responses.times.size() > 0 ? responses.times(responses.times.size() - 1) : 0.0f)});
        }
        const bool meg = params["meg"].to_bool(true);
        const bool eeg = params["eeg"].to_bool(false);
        if (!meg && !eeg) {
            return std::unexpected(CommandError{"invalid_params", "neither MEG nor EEG", "fit to at least one of them"});
        }
        const std::optional<DipoleInput> cov =
            input_of(m_session, params, "covariance", {AnalyzeFileKind::Covariance}, {evoked->path.parent_path() / path_from_utf8(analyze_fiff_stem(evoked->path) + "-cov.fif")});
        std::error_code error;
        if (!cov || !std::filesystem::exists(cov->path, error)) {
            return std::unexpected(CommandError{"not_found", "no noise covariance", "compute one in the Covariance step (analyze.covariance.compute) or open a -cov.fif"});
        }
        const std::string model(params["model"].to_string("bem"));
        const std::string subject = m_session.subject().name;
        std::optional<DipoleInput> bem;
        if (model == "bem") {
            const std::filesystem::path single = bem_folder() / path_from_utf8(subject + "-5120-bem-sol.fif");
            const std::filesystem::path layered = bem_folder() / path_from_utf8(subject + "-5120-5120-5120-bem-sol.fif");
            bem = input_of(m_session, params, "bem_solution", {AnalyzeFileKind::BemSolution}, eeg ? std::vector<std::filesystem::path>{layered} : std::vector<std::filesystem::path>{single, layered});
            if (!bem || !std::filesystem::exists(bem->path, error)) {
                return std::unexpected(CommandError{"not_found", "no BEM solution", "compute one in the Anatomy step (analyze.anatomy.bem_solution), open a -bem-sol.fif or use model sphere"});
            }
        }
        // The fit runs in head coordinates; the BEM and the guesses lie in the MRI and need the session's transform
        const std::optional<Transform> headToMri = m_session.head_to_mri();
        if (model == "bem" && !headToMri) {
            return std::unexpected(CommandError{"not_found", std::format("{} no head to MRI transform: the BEM cannot be placed in the head", placement_issue_tag(PlacementIssue::MissingTransform)),
                                                "align the head and the MRI (the Alignment step) or open a -trans.fif, or use model sphere"});
        }
        std::array<double, 3> origin{0.0, 0.0, 40.0};
        if (const JSONArray given = params["origin"].to_array(JSONArray()); given.size() == 3) {
            for (std::size_t k = 0; k < 3; ++k) {
                origin.at(k) = given.at(k).to_double();
            }
        }

        auto settings = std::make_shared<DipoleFitSettings>();
        settings->measname = utf8_from_path(evoked->path);
        settings->setno = condition + 1;
        settings->include_meg = meg;
        settings->include_eeg = eeg;
        // Every sample of the window: from the first one to just after the last
        const float sfreq = static_cast<float>(responses.info.sfreq);
        settings->tstep = 1.0f / sfreq;
        settings->tmin = responses.times(window->first);
        settings->tmax = responses.times(window->second) + 0.5f * settings->tstep;
        if (params["baseline"].to_bool(true) && responses.times(0) < 0.0f) {
            settings->bmin = responses.times(0);
            settings->bmax = 0.0f;
        }
        settings->noisename = utf8_from_path(cov->path);
        settings->bemname = bem ? utf8_from_path(bem->path) : std::string();
        settings->r0 = Eigen::Vector3f(static_cast<float>(origin[0] / 1000.0), static_cast<float>(origin[1] / 1000.0), static_cast<float>(origin[2] / 1000.0));
        settings->guess_grid = static_cast<float>(params["guess_grid"].to_double(20.0) / 1000.0);
        settings->guess_mindist = static_cast<float>(params["guess_mindist"].to_double(5.0) / 1000.0);
        settings->guess_exclude = static_cast<float>(params["guess_exclude"].to_double(20.0) / 1000.0);
        settings->mag_reg = static_cast<float>(params["mag_reg"].to_double(0.0));
        settings->grad_reg = static_cast<float>(params["grad_reg"].to_double(0.0));
        settings->eeg_reg = static_cast<float>(params["eeg_reg"].to_double(0.0));
        settings->fit_tol = static_cast<float>(params["tol"].to_double(0.05) / 1000.0);
        // mne.fit_dipole uses the normal coil definitions
        settings->accurate = false;

        auto outcome = std::make_shared<FitOutcome>();
        AnalyzeDipoles& dipoles = outcome->dipoles;
        dipoles.method = "ecd";
        dipoles.condition = responses.comment;
        dipoles.nave = responses.nave;
        dipoles.parameters = JSONObject{{"evoked", utf8_from_path(evoked->path)},
                                        {"condition", condition},
                                        {"tmin", static_cast<double>(settings->tmin)},
                                        {"tmax", static_cast<double>(responses.times(window->second))},
                                        {"samples", static_cast<std::int64_t>(window->second - window->first + 1)},
                                        {"baseline", settings->bmax < BIG_TIME},
                                        {"covariance", utf8_from_path(cov->path)},
                                        {"model", model},
                                        {"bem_solution", bem ? JSONValue(utf8_from_path(bem->path)) : JSONValue(nullptr)},
                                        {"origin_mm", model == "sphere" ? JSONValue(JSONArray{origin[0], origin[1], origin[2]}) : JSONValue(nullptr)},
                                        {"transform", m_session.head_to_mri_source()},
                                        {"meg", meg},
                                        {"eeg", eeg},
                                        {"guess_grid_mm", params["guess_grid"].to_double(20.0)},
                                        {"guess_mindist_mm", params["guess_mindist"].to_double(5.0)},
                                        {"guess_exclude_mm", params["guess_exclude"].to_double(20.0)},
                                        {"regularization", JSONObject{{"mag", static_cast<double>(settings->mag_reg)}, {"grad", static_cast<double>(settings->grad_reg)}, {"eeg", static_cast<double>(settings->eeg_reg)}}},
                                        {"tol_mm", params["tol"].to_double(0.05)}};
        const std::filesystem::path bemFile = bem ? bem->path : std::filesystem::path();
        viz::JobPlan plan;
        plan.label = std::format("Fitting dipoles to '{}' from {:.1f} to {:.1f} ms", responses.comment, responses.times(window->first) * 1000.0f, responses.times(window->second) * 1000.0f);
        plan.work = [settings, outcome, headToMri, bemFile](const viz::JobContext& job) -> Outcome {
            // The session's transform, whatever it comes from (the Alignment step, a -trans.fif or an operator), for the fit to read
            std::filesystem::path transFile;
            if (headToMri) {
                std::error_code error;
                static std::atomic<int> counter{0};
                transFile = std::filesystem::temp_directory_path(error) / path_from_utf8(std::format("mne_analyze_dipoles_{}_{}-trans.fif", reinterpret_cast<std::uintptr_t>(outcome.get()), counter++));
                if (Expected<void> written = write_trans(transFile, *headToMri); !written) {
                    return std::unexpected(analyze_error_of(written.error()));
                }
                settings->mriname = utf8_from_path(transFile);
            }
            const auto removeTrans = [&transFile]() {
                std::error_code error;
                if (!transFile.empty()) {
                    std::filesystem::remove(transFile, error);
                }
            };
            if (!settings->checkIntegrity()) {
                removeTrans();
                return std::unexpected(CommandError{"invalid_params", "the fit's settings are incomplete", "see the log"});
            }
            DipoleFit fitter(settings.get());
            Dipole fitted = fitter.calculateFit([&job](float fraction, const std::string& message) {
                job.progress(0.02 + 0.93 * static_cast<double>(fraction), message);
                return !job.cancelled();
            });
            removeTrans();
            if (job.cancelled()) {
                return std::unexpected(CommandError{"cancelled", "cancelled", {}});
            }
            if (fitted.size() == 0) {
                return std::unexpected(CommandError{"failed", "no dipole could be fitted",
                                                    "the responses, the noise covariance and the BEM must belong together (EEG needs a three-layer BEM); see the log"});
            }
            job.progress(0.97, "Placing the dipoles");
            if (headToMri && !bemFile.empty()) {
                outcome->inner_skull_mm.clear();
                for (const double distance : inner_skull_distances(bemFile, *headToMri, fitted)) {
                    outcome->inner_skull_mm.push_back(distance * 1000.0);
                }
                for (std::size_t i = 0; i < outcome->inner_skull_mm.size(); ++i) {
                    if (outcome->inner_skull_mm[i] < 0.0) {
                        Log::warning("{} the dipole at {:.1f} ms lies {:.1f} mm outside the inner skull", placement_issue_tag(PlacementIssue::SourceOffMesh),
                                     fitted[static_cast<int>(i)].time * 1000.0f, -outcome->inner_skull_mm[i]);
                    }
                }
            }
            outcome->dipoles.set = std::move(fitted);
            return JSONValue(JSONObject{{"count", outcome->dipoles.set.size()}});
        };
        plan.finish = [this, outcome](const JSONValue&) -> Outcome {
            std::optional<AnalyzeDipoles> before;
            if (const AnalyzeDipoles* shown = m_session.dipoles()) {
                before = *shown;
            }
            const AnalyzeViewState viewBefore = m_session.view();
            AnalyzeDipoles after = outcome->dipoles;
            const int best = after.best();
            m_session.set_dipoles(std::move(after));
            show_dipole(best, true);
            m_session.set_step("dipoles");
            push_dipoles_undo("analyze.dipoles.fit", "Fit dipoles", std::move(before), viewBefore);
            return JSONValue(dipoles_json(m_session, outcome->inner_skull_mm));
        };
        return plan;
    });

    //=========================================================================================================
    // List, inspect, select
    //=========================================================================================================

    CommandEntry list;
    list.id = "analyze.dipoles.list";
    list.label = "Dipoles";
    list.group = "Dipoles";
    list.description = "The dipoles of the Dipoles step: each one's time, position in head and MRI coordinates (MRI surface RAS through the session's head to MRI "
                       "transform), orientation, amplitude, goodness of fit, khi^2, degrees of freedom and confidence volume, with the nearest vertex of the "
                       "white matter surface and its aparc label; the selected and the best one.";
    list.kind = CommandKind::Status;
    list.params = analyze_object_schema();
    list.result = analyze_result_schema("{\"method\", \"condition\", \"nave\", \"file\", \"count\", \"selected\", \"best\", \"parameters\", \"dipoles\": [...]} (count 0 without dipoles)");
    list.effects = EffectObserve;
    list.handler = [this](const JSONObject&) -> Outcome {
        return JSONValue(dipoles_json(m_session));
    };
    add(std::move(list));

    CommandEntry inspect;
    inspect.id = "analyze.dipoles.inspect";
    inspect.label = "Inspect a dipole";
    inspect.group = "Dipoles";
    inspect.description = "One dipole in detail: its fit and where it lies in the head, in the MRI (surface RAS, scanner RAS and voxel of the T1) and next to "
                          "which white matter vertex and label.";
    inspect.kind = CommandKind::Status;
    inspect.params = analyze_object_schema(
        JSONObject{{"index", JSONObject{{"type", "integer"}, {"minimum", -1}, {"default", -1}, {"description", "The dipole (analyze.dipoles.list); -1 for the selected one, else the best."}}}});
    inspect.result = analyze_result_schema("{\"index\", \"time_ms\", ..., \"position_mm\", \"scanner_ras_mm\", \"voxel\", \"label\"}");
    inspect.effects = EffectObserve;
    inspect.handler = [this](const JSONObject& params) -> Outcome {
        const AnalyzeDipoles* dipoles = m_session.dipoles();
        if (dipoles == nullptr || dipoles->set.empty()) {
            return std::unexpected(CommandError{"not_found", "no dipoles", "fit them (analyze.dipoles.fit) or load a .dip or .bdip file (analyze.dipoles.load)"});
        }
        int index = static_cast<int>(params["index"].to_integer(-1));
        if (index < 0) {
            index = dipoles->selected >= 0 ? dipoles->selected : dipoles->best();
        }
        if (index >= dipoles->set.size()) {
            return std::unexpected(CommandError{"invalid_params", std::format("there is no dipole {}", index), std::format("index is 0 to {} (analyze.dipoles.list)", dipoles->set.size() - 1)});
        }
        JSONObject json = analyze_dipole_json(dipoles->set[index], index);
        if (const std::optional<AnalyzeDipolePlace> place = m_session.dipole_place(index)) {
            for (const auto& [key, value] : place->to_json()) {
                if (key != "head_mm") {
                    json.insert(key, value);
                }
            }
            if (const std::shared_ptr<const MRIVolume> volume = m_session.mri(); volume && place->mri) {
                const Eigen::Vector4d voxel = volume->computeVox2RasTkr().cast<double>().inverse() * place->mri->homogeneous();
                const Eigen::Vector4d scanner = volume->computeVox2Ras().cast<double>() * voxel;
                json.insert("scanner_ras_mm", mm_of(scanner.head<3>()));
                json.insert("voxel", JSONArray{std::lround(voxel.x()), std::lround(voxel.y()), std::lround(voxel.z())});
            }
        }
        json.insert("selected", index == dipoles->selected);
        json.insert("best", index == dipoles->best());
        return JSONValue(json);
    };
    add(std::move(inspect));

    CommandEntry select;
    select.id = "analyze.dipoles.select";
    select.label = "Select a dipole";
    select.group = "Dipoles";
    select.description = "Selects a dipole: the brain marks it, the MRI crosshair goes to where it lies and the views to its time.";
    select.kind = CommandKind::Command;
    select.params = analyze_object_schema(
        JSONObject{{"index", JSONObject{{"type", "integer"}, {"minimum", -1}, {"description", "The dipole (analyze.dipoles.list); -1 for the one of the best goodness of fit."}}}}, {"index"});
    select.result = analyze_result_schema("{\"index\", \"time_ms\", ..., \"frame\", \"position_mm\", \"hemisphere\", \"label\"}: the dipole selected");
    select.effects = EffectConfigure;
    select.examples = {JSONObject{{"index", -1}}, JSONObject{{"index", 3}}};
    select.handler = [this](const JSONObject& params) -> Outcome {
        const AnalyzeDipoles* dipoles = m_session.dipoles();
        if (dipoles == nullptr || dipoles->set.empty()) {
            return std::unexpected(CommandError{"not_found", "no dipoles", "fit them (analyze.dipoles.fit) or load a .dip or .bdip file (analyze.dipoles.load)"});
        }
        int index = static_cast<int>(params["index"].to_integer(-1));
        index = index < 0 ? dipoles->best() : index;
        if (index >= dipoles->set.size()) {
            return std::unexpected(CommandError{"invalid_params", std::format("there is no dipole {}", index), std::format("index is 0 to {} (analyze.dipoles.list)", dipoles->set.size() - 1)});
        }
        const std::optional<AnalyzeDipoles> before = *dipoles;
        const AnalyzeViewState viewBefore = m_session.view();
        show_dipole(index);
        m_session.set_step("dipoles");
        push_dipoles_undo("analyze.dipoles.select", std::format("Select the dipole at {:.1f} ms", m_session.dipoles()->set[index].time * 1000.0f), before, viewBefore);
        JSONObject json = analyze_dipole_json(m_session.dipoles()->set[index], index);
        if (const std::optional<AnalyzeDipolePlace> place = m_session.dipole_place(index)) {
            for (const auto& [key, value] : place->to_json()) {
                if (key != "head_mm") {
                    json.insert(key, value);
                }
            }
        }
        return JSONValue(json);
    };
    add(std::move(select));

    //=========================================================================================================
    // Files
    //=========================================================================================================

    CommandEntry save;
    save.id = "analyze.dipoles.save";
    save.label = "Save the dipoles";
    save.group = "Dipoles";
    save.menu_path = "Dipoles/Save Dipoles\xE2\x80\xA6";
    save.description = "Writes the dipoles as MNE-C and mne.Dipole.save write them: .dip (mrilab's text: times, position in head coordinates, moment and "
                       "goodness of fit) or .bdip (xfit's binary records, with khi^2 and the confidence volume).";
    save.kind = CommandKind::Dialog;
    save.params = analyze_object_schema(JSONObject{{"file", analyze_file_property("File", "A .dip or .bdip file; empty for <stem>-<condition>-ecd.dip next to the evoked responses.")},
                                                   {"overwrite", analyze_overwrite_property()}});
    save.result = analyze_result_schema("{\"file\", \"format\", \"count\"}");
    save.ui_hints = JSONObject{{"file_filters", JSONArray{JSONObject{{"name", "Dipoles"}, {"pattern", "dip;bdip"}}}}};
    save.effects = EffectWriteFile;
    save.examples = {JSONObject{{"file", "sample_audvis-left_auditory-ecd.bdip"}, {"overwrite", true}}};
    save.handler = [this](const JSONObject& params) -> Outcome {
        const AnalyzeDipoles* dipoles = m_session.dipoles();
        if (dipoles == nullptr || dipoles->set.empty()) {
            return std::unexpected(CommandError{"not_found", "no dipoles", "fit them (analyze.dipoles.fit) or load a .dip or .bdip file (analyze.dipoles.load)"});
        }
        const std::filesystem::path evoked = path_from_utf8(dipoles->parameters["evoked"].to_std_string());
        auto file = analyze_output_file(params, analyze_dipole_file(evoked.empty() ? std::filesystem::current_path() / "dipoles" : evoked, dipoles->condition, dipoles->method, false));
        if (!file) {
            return std::unexpected(file.error());
        }
        const std::string extension = to_lower(utf8_from_path(file->extension()));
        if (extension != ".dip" && extension != ".bdip") {
            return std::unexpected(CommandError{"invalid_params", std::format("{} is neither .dip nor .bdip", utf8_from_path(file->filename())), "name the file .dip or .bdip"});
        }
        const bool binary = extension == ".bdip";
        if (!(binary ? dipoles->set.save_dipoles_bdip(*file) : dipoles->set.save_dipoles_dip(*file))) {
            return std::unexpected(CommandError{"io_error", std::format("{} could not be written", utf8_from_path(*file)), "choose a folder you may write to"});
        }
        AnalyzeDipoles saved = *dipoles;
        saved.file = *file;
        m_session.set_dipoles(std::move(saved));
        return JSONValue(JSONObject{{"file", utf8_from_path(*file)}, {"format", binary ? "bdip" : "dip"}, {"count", dipoles->set.size()}});
    };
    add(std::move(save));

    CommandEntry load;
    load.id = "analyze.dipoles.load";
    load.label = "Load dipoles";
    load.group = "Dipoles";
    load.menu_path = "Dipoles/Load Dipoles\xE2\x80\xA6";
    load.description = "Reads dipoles of MNE-C, xfit or MNE-Python (.dip or .bdip, positions in head coordinates) into the Dipoles step and selects the best; "
                       "shown in the MRI through the session's head to MRI transform.";
    load.kind = CommandKind::Dialog;
    load.params = analyze_object_schema(JSONObject{{"file", JSONObject{{"type", "string"}, {"title", "File"}, {"description", "A .dip or .bdip file."}}}}, {"file"});
    load.result = analyze_result_schema("{\"method\": \"file\", \"file\", \"count\", \"selected\", \"best\", \"dipoles\": [...]}");
    load.ui_hints = JSONObject{{"file_filters", JSONArray{JSONObject{{"name", "Dipoles"}, {"pattern", "dip;bdip"}}}}};
    load.effects = EffectConfigure;
    load.examples = {JSONObject{{"file", "MEG/sample/sample_audvis_set1.dip"}}};
    load.handler = [this](const JSONObject& params) -> Outcome {
        const std::filesystem::path file = path_from_utf8(params["file"].to_std_string());
        const std::string extension = to_lower(utf8_from_path(file.extension()));
        std::error_code error;
        if (!std::filesystem::exists(file, error)) {
            return std::unexpected(CommandError{"not_found", std::format("{} does not exist", utf8_from_path(file)), "give a .dip or .bdip file"});
        }
        if (extension != ".dip" && extension != ".bdip") {
            return std::unexpected(CommandError{"invalid_params", std::format("{} is neither .dip nor .bdip", utf8_from_path(file.filename())), "give a .dip or .bdip file"});
        }
        AnalyzeDipoles read;
        read.set = extension == ".bdip" ? Dipole::read_dipoles_bdip(file) : Dipole::read_dipoles_dip(file);
        if (read.set.empty()) {
            return std::unexpected(CommandError{"invalid_params", std::format("{} holds no dipoles", utf8_from_path(file.filename())), "give a .dip or .bdip file of MNE-C, xfit or MNE-Python"});
        }
        read.method = "file";
        read.file = file;
        std::optional<AnalyzeDipoles> before;
        if (const AnalyzeDipoles* shown = m_session.dipoles()) {
            before = *shown;
        }
        const AnalyzeViewState viewBefore = m_session.view();
        const int best = read.best();
        m_session.set_dipoles(std::move(read));
        show_dipole(best, true);
        m_session.set_step("dipoles");
        push_dipoles_undo("analyze.dipoles.load", std::format("Load {}", utf8_from_path(file.filename())), std::move(before), viewBefore);
        return JSONValue(dipoles_json(m_session));
    };
    add(std::move(load));
}
