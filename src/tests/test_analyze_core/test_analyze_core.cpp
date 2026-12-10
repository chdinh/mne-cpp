//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_analyze_core.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The Qt-free core of MNE Analyze: the kind of every file, the file inspector's report of one file of
 *           every kind against MNE-Python (data/file_oracle.json), MNA projects written and read again, the MRI
 *           planes against vox2ras-tkr, the session with its document, and the analyze.* commands with undo and
 *           redo - among them the dSPM of the auditory response of the sample data, whose peak time, vertex, aparc
 *           label and position equal MNE-Python's (data/analyze_oracle.json).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <analyze_commands.h>
#include <analyze_file_content.h>
#include <analyze_file_kind.h>
#include <analyze_mri_planes.h>
#include <analyze_project.h>
#include <analyze_session.h>

#include <mne/base/json.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/engine/command_registry.h>
#include <mne/inv/dipole_fit/dipole.h>
#include <mne/viz/app/application.h>
#include <mne/viz/app/application_session.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

int g_failures = 0; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables): counted by CHECK

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (false)

std::filesystem::path data(const std::string& relative)
{
    return resource_path("data") / path_from_utf8(relative);
}

JSONDocument read_json(const std::filesystem::path& path)
{
    std::ifstream in(path);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return JSONDocument::from_json(text);
}

/** @return The number a fact starts with, e.g. 376 of "376 (306 grad ...)". */
long long leading(const std::string& text)
{
    return std::atoll(text.c_str());
}

bool near(double a, double b, double tolerance)
{
    return std::abs(a - b) <= tolerance;
}

const AnalyzeTreeNode* find_node(const AnalyzeTreeNode& node, const std::string& text)
{
    if (node.text == text) {
        return &node;
    }
    for (const AnalyzeTreeNode& child : node.children) {
        if (const AnalyzeTreeNode* found = find_node(child, text)) {
            return found;
        }
    }
    return nullptr;
}

//=============================================================================================================

void test_kinds()
{
    for (const AnalyzeFileKind kind : analyze_file_kinds()) {
        CHECK(analyze_file_kind_from_name(analyze_file_kind_name(kind)) == kind);
        CHECK(!analyze_file_kind_label(kind).empty());
    }
    CHECK(!analyze_file_kind_from_name("nonsense").has_value());
    CHECK(analyze_stc_partner("/a/b/x-lh.stc") == std::filesystem::path("/a/b/x-rh.stc"));
    CHECK(analyze_stc_partner("/a/b/x-rh.stc") == std::filesystem::path("/a/b/x-lh.stc"));
    CHECK(analyze_stc_partner("/a/b/x.stc").empty());
    CHECK(analyze_hemisphere_of("lh.pial") == 0 && analyze_hemisphere_of("rh.aparc.annot") == 1 && analyze_hemisphere_of("T1.mgz") == -1);
    CHECK(detect_analyze_file_kind(data("mne-cpp-test-data/does-not-exist-ave.fif")) == AnalyzeFileKind::Unknown);

    const std::vector<std::pair<std::string, AnalyzeFileKind>> files = {
        {"mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif", AnalyzeFileKind::Raw},
        {"mne-cpp-test-data/MEG/sample/sample_audvis-ave.fif", AnalyzeFileKind::Evoked},
        {"mne-cpp-test-data/MEG/sample/sample_audvis-cov.fif", AnalyzeFileKind::Covariance},
        {"mne-cpp-test-data/MEG/sample/all-trans.fif", AnalyzeFileKind::Transform},
        {"mne-cpp-test-data/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif", AnalyzeFileKind::Forward},
        {"mne-cpp-test-data/Result/icp-trans.fif", AnalyzeFileKind::Transform},
        {"mne-cpp-test-data/Result/parity/compute_raw_inverse/ref-lh.stc", AnalyzeFileKind::SourceEstimate},
        {"mne-cpp-test-data/subjects/sample/bem/sample-oct-6-src.fif", AnalyzeFileKind::SourceSpace},
        {"mne-cpp-test-data/subjects/sample/bem/sample-5120-bem.fif", AnalyzeFileKind::Bem},
        {"mne-cpp-test-data/subjects/sample/bem/sample-5120-bem-sol.fif", AnalyzeFileKind::BemSolution},
        {"mne-cpp-test-data/subjects/sample/bem/sample-inner_skull-5120.surf", AnalyzeFileKind::Surface},
        {"mne-cpp-test-data/subjects/sample/surf/lh.white", AnalyzeFileKind::Surface},
        {"mne-cpp-test-data/subjects/sample/label/lh.aparc.annot", AnalyzeFileKind::Annotation},
        {"mne-cpp-test-data/subjects/sample/label/lh.V1.label", AnalyzeFileKind::Label},
        {"mne-cpp-test-data/BIDS/sub-01/ses-01/ieeg/sub-01_ses-01_electrodes.tsv", AnalyzeFileKind::Electrodes},
        {"mne-cpp-test-data/EEG/test_reduced.edf", AnalyzeFileKind::Unknown},
    };
    for (const auto& [file, kind] : files) {
        const AnalyzeFileKind found = detect_analyze_file_kind(data(file));
        if (found != kind) {
            std::fprintf(stderr, "%s: %s instead of %s\n", file.c_str(), std::string(analyze_file_kind_name(found)).c_str(), std::string(analyze_file_kind_name(kind)).c_str());
        }
        CHECK(found == kind);
    }
    CHECK(detect_analyze_file_kind(resource_path("mne_scan/setups/scan_dspm.mna")) == AnalyzeFileKind::Project);
    CHECK(detect_analyze_file_kind(resource_path("mne_scan/images/mne_scan_logo_128.png")) == AnalyzeFileKind::Image);
}

//=============================================================================================================

/** Reads a file of each kind and compares what the inspector reports with what MNE-Python reads. */
void test_reports(const std::filesystem::path& dir)
{
    const JSONDocument oracle = read_json(std::filesystem::path(DATA_DIR) / "file_oracle.json");
    CHECK(oracle.is_object());
    const auto open = [](const std::string& relative, AnalyzeFileKind kind = AnalyzeFileKind::Unknown) -> AnalyzeFileContent {
        Expected<AnalyzeFileContent> read = read_analyze_file(data(relative), kind);
        if (!read) {
            std::fprintf(stderr, "%s: %s\n", relative.c_str(), read.error().what());
            ++g_failures;
            return {};
        }
        CHECK(read->report.structure.count() > 1 || read->report.facts.size() > 2);
        return std::move(*read);
    };
    const auto expect = [&oracle](const std::string& file) {
        return oracle.object()[file].to_object(JSONObject());
    };

    {
        const std::string file = "mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif";
        const JSONObject want = expect(file);
        const AnalyzeFileContent raw = open(file);
        CHECK(raw.kind == AnalyzeFileKind::Raw && raw.info);
        CHECK(std::ssize(raw.report.channels) == want["nchan"].to_integer());
        CHECK(leading(raw.report.fact("Channels")) == want["nchan"].to_integer());
        CHECK(raw.info && near(raw.info->sfreq, want["sfreq"].to_double(), 1e-3));
        CHECK(raw.raw_samples && (*raw.raw_samples)[0] == want["first_samp"].to_integer());
        CHECK(raw.raw_samples && (*raw.raw_samples)[1] - (*raw.raw_samples)[0] + 1 == want["n_times"].to_integer());
        CHECK(leading(raw.report.fact("Digitizer points")) == want["dig"].to_integer());
        CHECK(std::ranges::count_if(raw.report.channels, [](const AnalyzeChannel& c) { return c.bad; }) == want["bads"].to_integer());
        // Positions carry their frame: MEG in device, EEG in head, the device to head transform named
        CHECK(std::ranges::any_of(raw.report.frames, [](const auto& f) { return f.first == "MEG sensors" && f.second == "device"; }));
        CHECK(std::ranges::any_of(raw.report.frames, [](const auto& f) { return f.first == "EEG electrodes" && f.second == "head"; }));
        CHECK(std::ranges::any_of(raw.report.frames, [](const auto& f) { return f.first == "Device to head transform"; }));
        // The FIFF tag tree: measurement info inside the measurement, the data buffers as one run
        CHECK(raw.report.format == "FIFF");
        CHECK(find_node(raw.report.structure, "measurement") != nullptr && find_node(raw.report.structure, "meas. info") != nullptr);
        const AnalyzeFileContent dig = open(file, AnalyzeFileKind::Digitizer);
        CHECK(dig.digitizer && std::ssize(*dig.digitizer) == want["dig"].to_integer());
        CHECK(leading(dig.report.fact("Cardinal")) == want["dig_cardinal"].to_integer() && leading(dig.report.fact("HPI coils")) == want["dig_hpi"].to_integer());
        CHECK(leading(dig.report.fact("EEG")) == want["dig_eeg"].to_integer() && leading(dig.report.fact("Extra (head shape)")) == want["dig_extra"].to_integer());
    }
    {
        const std::string file = "mne-cpp-test-data/MEG/sample/sample_audvis-ave.fif";
        const JSONObject want = expect(file);
        const AnalyzeFileContent evoked = open(file);
        CHECK(evoked.evoked && std::ssize(evoked.evoked->evoked) == std::ssize(want["conditions"].to_array()));
        for (std::size_t i = 0; evoked.evoked && i < evoked.evoked->evoked.size(); ++i) {
            CHECK(evoked.evoked->evoked[i].comment == want["conditions"].to_array().at(i).to_std_string());
            CHECK(evoked.evoked->evoked[i].nave == want["nave"].to_array().at(i).to_integer());
            CHECK(leading(evoked.report.fact(evoked.evoked->evoked[i].comment)) == want["nave"].to_array().at(i).to_integer());
        }
        CHECK(leading(evoked.report.fact("Channels")) == want["nchan"].to_integer());
        CHECK(evoked.evoked && near(evoked.evoked->evoked[0].times(0) * 1000.0, want["tmin_ms"].to_double(), 1e-3));
    }
    {
        const std::string file = "mne-cpp-test-data/MEG/sample/sample_audvis-cov.fif";
        const AnalyzeFileContent cov = open(file);
        CHECK(leading(cov.report.fact("Channels")) == expect(file)["nchan"].to_integer());
        CHECK(leading(cov.report.fact("Degrees of freedom")) == expect(file)["nfree"].to_integer());
    }
    {
        const std::string file = "mne-cpp-test-data/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        const AnalyzeFileContent fwd = open(file);
        CHECK(leading(fwd.report.fact("Sources")) == expect(file)["nsource"].to_integer());
        CHECK(leading(fwd.report.fact("Channels")) == expect(file)["nchan"].to_integer());
        CHECK(fwd.report.fact("Coordinate frame") == "head");
    }
    {
        const std::string file = "MNE-sample-data/MEG/sample/sample_audvis-meg-oct-6-meg-inv.fif";
        const AnalyzeFileContent inv = open(file);
        CHECK(leading(inv.report.fact("Sources")) == expect(file)["nsource"].to_integer());
        CHECK(leading(inv.report.fact("Channels")) == expect(file)["nchan"].to_integer());
    }
    {
        const std::string file = "mne-cpp-test-data/subjects/sample/bem/sample-oct-6-src.fif";
        const JSONObject want = expect(file);
        const AnalyzeFileContent src = open(file);
        CHECK(src.report.fact("Left hemisphere") == std::format("{} of {} vertices", want["nuse"].to_array().at(0).to_integer(), want["np"].to_array().at(0).to_integer()));
        CHECK(src.report.fact("Right hemisphere") == std::format("{} of {} vertices", want["nuse"].to_array().at(1).to_integer(), want["np"].to_array().at(1).to_integer()));
        CHECK(std::ranges::any_of(src.report.frames, [](const auto& f) { return f.second == "MRI (surface RAS)"; }));
    }
    {
        const std::string file = "mne-cpp-test-data/Result/parity/compute_raw_inverse/ref-lh.stc";
        const JSONObject want = expect(file);
        const AnalyzeFileContent stc = open(file);
        CHECK(stc.hemisphere == 0 && leading(stc.report.fact("Sources")) == want["lh_vertices"].to_integer());
        CHECK(leading(stc.report.fact("Samples")) == want["n_times"].to_integer());
        CHECK(stc.estimate && near(stc.estimate->tmin * 1000.0, want["tmin_ms"].to_double(), 1e-3) && near(stc.estimate->tstep * 1000.0, want["tstep_ms"].to_double(), 1e-4));
    }
    {
        const std::string file = "mne-cpp-test-data/subjects/sample/surf/lh.white";
        const AnalyzeFileContent surface = open(file);
        CHECK(leading(surface.report.fact("Vertices")) == expect(file)["vertices"].to_integer());
        CHECK(leading(surface.report.fact("Triangles")) == expect(file)["triangles"].to_integer());
        CHECK(surface.hemisphere == 0 && surface.report.frames.front().second == "MRI (surface RAS)");
    }
    {
        const std::string file = "mne-cpp-test-data/subjects/sample/label/lh.aparc.annot";
        const AnalyzeFileContent annotation = open(file);
        CHECK(leading(annotation.report.fact("Vertices")) == expect(file)["vertices"].to_integer());
        CHECK(leading(annotation.report.fact("Labels")) == expect(file)["labels"].to_integer());
        CHECK(find_node(annotation.report.structure, "superiortemporal") != nullptr);
    }
    {
        const std::string file = "mne-cpp-test-data/subjects/sample/label/lh.V1.label";
        const AnalyzeFileContent label = open(file);
        CHECK(leading(label.report.fact("Vertices")) == expect(file)["vertices"].to_integer());
        CHECK(label.hemisphere == 0);
    }
    for (const std::string file : {"mne-cpp-test-data/subjects/sample/bem/sample-5120-bem.fif", "mne-cpp-test-data/subjects/sample/bem/sample-5120-bem-sol.fif",
                                   "mne-cpp-test-data/subjects/sample/bem/sample-1280-1280-1280-bem.fif"}) {
        const JSONObject want = expect(file);
        const AnalyzeFileContent bem = open(file);
        CHECK(bem.bem && std::ssize(*bem.bem) == std::ssize(want["np"].to_array()));
        CHECK(leading(bem.report.fact("Surfaces")) == std::ssize(want["np"].to_array()));
        std::size_t i = 0;
        for (const BEMSurface& surface : bem.bem ? *bem.bem : BEMSurfaceSet()) {
            CHECK(surface.np == want["np"].to_array().at(i).to_integer() && surface.ntri == want["ntri"].to_array().at(i).to_integer());
            ++i;
        }
    }
    {
        const std::string file = "MNE-sample-data/MEG/sample/sample_audvis_raw-trans.fif";
        const JSONObject want = expect(file);
        const AnalyzeFileContent trans = open(file);
        CHECK(trans.transform && trans.transform->from == want["from"].to_integer() && trans.transform->to == want["to"].to_integer());
        for (int k = 0; trans.transform && k < 3; ++k) {
            CHECK(near(trans.transform->trans(k, 3) * 1000.0, want["translation_mm"].to_array().at(static_cast<std::size_t>(k)).to_double(), 1e-3));
        }
        CHECK(trans.report.fact("From") == "head" && trans.report.fact("To") == "MRI (surface RAS)");
    }
    {
        const std::string file = "MNE-sample-data/MEG/sample/sample_audvis_set1.dip";
        const JSONObject want = expect(file);
        const AnalyzeFileContent dip = open(file);
        CHECK(dip.dipoles && dip.dipoles->size() == want["count"].to_integer());
        CHECK(dip.dipoles && near((*dip.dipoles)[0].time * 1000.0, want["first_ms"].to_double(), 1e-3));
        CHECK(dip.report.fact("Best goodness of fit") == std::format("{:.1f} %", want["best_gof"].to_double()));
        CHECK(dip.report.frames.front().second == "head");
        // The same dipoles in xfit's binary format, written by MNE-Python, read as MNE-Python reads them back
        const JSONObject bin = expect("sample_audvis_set1.bdip");
        CHECK(detect_analyze_file_kind(std::filesystem::path(DATA_DIR) / "sample_audvis_set1.bdip") == AnalyzeFileKind::Dipoles);
        Expected<AnalyzeFileContent> bdip = read_analyze_file(std::filesystem::path(DATA_DIR) / "sample_audvis_set1.bdip");
        CHECK(bdip && bdip->dipoles && bdip->dipoles->size() == bin["count"].to_integer() && bdip->report.format == "Dipoles (.bdip, xfit)");
        if (bdip && bdip->dipoles && bdip->dipoles->size() > 0) {
            const ECD& first = (*bdip->dipoles)[0];
            CHECK(near(first.time * 1000.0, bin["first_ms"].to_double(), 1e-3));
            for (int k = 0; k < 3; ++k) {
                CHECK(near(first.rd[k] * 1000.0, bin["first_pos_mm"].to_array().at(static_cast<std::size_t>(k)).to_double(), 1e-3));
            }
            CHECK(near(first.Q.norm() * 1e9, bin["first_amplitude_nam"].to_double(), 1e-3));
            CHECK(bdip->report.fact("Best goodness of fit") == std::format("{:.1f} %", bin["best_gof"].to_double()));
            // Equal to the text file it was written from
            for (int i = 0; dip.dipoles && i < dip.dipoles->size() && i < bdip->dipoles->size(); ++i) {
                CHECK(((*dip.dipoles)[i].rd - (*bdip->dipoles)[i].rd).norm() < 1e-6f && std::abs((*dip.dipoles)[i].good - (*bdip->dipoles)[i].good) < 1e-6f);
            }
        }
        CHECK(Dipole::read_dipoles_bdip(std::filesystem::path(DATA_DIR) / "file_oracle.json").size() == 0);
    }
    {
        const std::string file = "MNE-sample-data/subjects/sample/mri/T1.mgz";
        const JSONObject want = expect(file);
        const AnalyzeFileContent t1 = open(file);
        CHECK(t1.volume && t1.volume->width == want["shape"].to_array().at(0).to_integer() && t1.volume->depth == want["shape"].to_array().at(2).to_integer());
        CHECK(t1.volume && near(t1.volume->xsize, want["zooms"].to_array().at(0).to_double(), 1e-6));
    }
    {
        const std::string file = "mne-cpp-test-data/BIDS/sub-01/ses-01/ieeg/sub-01_ses-01_electrodes.tsv";
        const AnalyzeFileContent electrodes = open(file);
        CHECK(electrodes.electrodes && std::ssize(electrodes.electrodes->contacts()) == expect(file)["contacts"].to_integer());
        CHECK(!electrodes.electrode_frame.empty());
    }
    // Contact values and a CSV of electrodes, as the former MNE Inspect read them
    {
        std::ofstream(dir / "values.csv") << "name,value\nLA1,1.5\nLA2,-2\n";
        std::ofstream(dir / "contacts.csv") << "# name,x,y,z,lead,type\nLA1,0.01,0.02,0.03,LA,depth\nLA2,0.012,0.02,0.03,LA,depth\nG1,0.05,0,0.06,G,grid\n";
        std::ofstream(dir / "broken.csv") << "LA1,one\n";
        Expected<AnalyzeFileContent> values = read_analyze_file(dir / "values.csv");
        CHECK(values && values->kind == AnalyzeFileKind::ContactValues && values->contact_values->size() == 2 && values->contact_values->at("LA2") == -2.0f);
        Expected<AnalyzeFileContent> contacts = read_analyze_file(dir / "contacts.csv");
        CHECK(contacts && contacts->kind == AnalyzeFileKind::Electrodes && contacts->electrodes->contacts().size() == 3 && contacts->electrodes->leads().size() == 2);
        CHECK(contacts && near(contacts->electrodes->contacts()[0].position.z(), 0.03, 1e-6) && contacts->electrode_frame == "mri");
        CHECK(!read_analyze_file(dir / "broken.csv", AnalyzeFileKind::ContactValues).has_value());
        CHECK(!read_analyze_file(dir / "broken.csv").has_value());
        CHECK(!read_analyze_file(dir / "missing.fif").has_value());
    }
    // A camera frame and an MNA project of MNE Scan with its document tree
    {
        Expected<AnalyzeFileContent> image = read_analyze_file(resource_path("mne_scan/images/mne_scan_logo_128.png"));
        CHECK(image && image->image && image->image->width() == 128 && image->report.fact("Pixels") == "128 \xC3\x97 128");
        Expected<AnalyzeFileContent> project = read_analyze_file(resource_path("mne_scan/setups/scan_dspm.mna"));
        CHECK(project && project->project && project->report.fact("Name") == "Auditory Source Estimate");
        CHECK(project && project->report.format == "MNA (JSON, .mna)" && find_node(project->report.structure, "setups") != nullptr);
    }
    // A FIFF file of no kind MNE Analyze reads still shows its structure
    {
        Expected<AnalyzeFileContent> projectors = read_analyze_file(data("MNE-sample-data/MEG/sample/sample_audvis_ecg-proj.fif"));
        CHECK(projectors && projectors->kind == AnalyzeFileKind::Unknown && projectors->report.structure.count() > 3);
        const JSONObject json = projectors ? projectors->report.to_json() : JSONObject();
        CHECK(json["kind"].to_string() == "unknown" && json["structure"]["children"].to_array().size() > 0);
    }
}

//=============================================================================================================

void test_projects(const std::filesystem::path& dir)
{
    AnalyzeSession session;
    Expected<std::vector<std::string>> opened = session.open_file(data("mne-cpp-test-data/MEG/sample/sample_audvis-ave.fif"));
    CHECK(opened && opened->size() == 1);
    CHECK(session.open_file(data("mne-cpp-test-data/subjects/sample/label/lh.aparc.annot")).has_value());
    // A referencing .mna and an embedding .mnx
    CHECK(session.write_project(dir / "session.mna").has_value());
    CHECK(session.write_project(dir / "session.mnx").has_value());
    for (const char* name : {"session.mna", "session.mnx"}) {
        AnalyzeSession other;
        Expected<std::vector<std::string>> project = other.open_file(dir / name);
        CHECK(project && project->size() == 3);
        CHECK(other.latest(AnalyzeFileKind::Project) != nullptr && other.latest(AnalyzeFileKind::Evoked) != nullptr && other.latest(AnalyzeFileKind::Annotation) != nullptr);
        CHECK(other.latest(AnalyzeFileKind::Evoked) && other.latest(AnalyzeFileKind::Evoked)->project == project->front());
        // The files of a project close with it
        CHECK(other.close_file(project->front()) && other.files().empty());
    }
    CHECK(analyze_kind_of_role(ProjectFileRole::Evoked) == AnalyzeFileKind::Evoked && analyze_role_of_kind(AnalyzeFileKind::Bem) == ProjectFileRole::Bem);
    CHECK(analyze_role_of_kind(AnalyzeFileKind::Image) == ProjectFileRole::Custom);
    // An opened project keeps its metadata and the files of roles MNE Analyze does not show
    Project base;
    base.name = "Study";
    Subject subject;
    subject.id = "s01";
    Session visit;
    visit.id = "v1";
    Recording recording;
    recording.id = "r1";
    ProjectFileRef events;
    events.role = ProjectFileRole::Event;
    events.path = utf8_from_path(data("mne-cpp-test-data/MEG/sample/sample_audvis-ave.fif"));
    recording.files.push_back(events);
    visit.recordings.push_back(recording);
    subject.sessions.push_back(visit);
    base.subjects.push_back(subject);
    const Project written = build_analyze_export_project(base, {AnalyzeExportFile{data("mne-cpp-test-data/MEG/sample/sample_audvis-cov.fif"), ProjectFileRole::Covariance}},
                                                         dir / "study.mna", false);
    CHECK(written.name == "Study" && written.subjects[0].sessions[0].recordings[0].files.size() == 2);
    std::vector<std::string> missing;
    Project broken = base;
    broken.subjects[0].sessions[0].recordings[0].files[0].path = "nowhere.fif";
    CHECK(resolve_analyze_project_files(broken, dir / "study.mna", dir / "x", &missing).empty() && missing.size() == 1);
    CHECK(analyze_project_extraction_root(base).filename() == "mne_analyze_study");
}

//=============================================================================================================

void test_mri_planes()
{
    CHECK(!AnalyzeMriPlanes(nullptr).valid());
    auto volume = std::make_shared<MRIVolume>();
    if (!volume->read(utf8_from_path(data("MNE-sample-data/subjects/sample/mri/T1.mgz")))) {
        std::fprintf(stderr, "T1.mgz does not read\n");
        ++g_failures;
        return;
    }
    const AnalyzeMriPlanes planes(volume);
    CHECK(planes.valid() && near(planes.half_size(), 0.128, 1e-9));
    // A point maps to the voxel of vox2ras-tkr's inverse, and every plane puts it where its image says
    const Eigen::Vector3d point(-0.047, 0.0069, 0.0637);
    const std::optional<Eigen::Vector3i> voxel = planes.voxel_of(point);
    const Eigen::Vector4d expected = volume->computeVox2RasTkr().cast<double>().inverse() * point.homogeneous();
    CHECK(voxel && voxel->x() == std::lround(expected.x()) && voxel->y() == std::lround(expected.y()) && voxel->z() == std::lround(expected.z()));
    for (const AnalyzeMriPlanes::Plane plane : {AnalyzeMriPlanes::Plane::Axial, AnalyzeMriPlanes::Plane::Coronal, AnalyzeMriPlanes::Plane::Sagittal}) {
        const Eigen::Vector2d uv = planes.image_position(plane, point);
        CHECK((planes.point_at(plane, point, uv.x(), uv.y()) - point).norm() < 1e-9);
        const AnalyzeMriPlanes::Slice slice = planes.sample(plane, point, 64);
        CHECK(slice.size == 64 && slice.grey.size() == 64u * 64u);
        CHECK(std::ranges::count_if(slice.grey, [](std::uint8_t g) { return g > 40; }) > 500);
        CHECK(!AnalyzeMriPlanes::name(plane).empty());
    }
    // Neurological convention: the subject's left (x < 0) on the left of the axial and coronal images, anterior up
    // on the axial and on the left of the sagittal image
    CHECK(planes.image_position(AnalyzeMriPlanes::Plane::Axial, {-0.05, 0.0, 0.0}).x() < 0.5);
    CHECK(planes.image_position(AnalyzeMriPlanes::Plane::Axial, {0.0, 0.05, 0.0}).y() < 0.5);
    CHECK(planes.image_position(AnalyzeMriPlanes::Plane::Coronal, {-0.05, 0.0, 0.0}).x() < 0.5);
    CHECK(planes.image_position(AnalyzeMriPlanes::Plane::Sagittal, {0.0, 0.05, 0.0}).x() < 0.5);
    CHECK(!planes.voxel_of({1.0, 1.0, 1.0}).has_value() && !planes.grey_at({1.0, 1.0, 1.0}).has_value());
}

//=============================================================================================================

/** The session and its commands on the sample data: dSPM of the auditory response against MNE-Python, undo and redo. */
void test_sample(const std::filesystem::path& dir)
{
    const JSONDocument oracle = read_json(std::filesystem::path(DATA_DIR) / "analyze_oracle.json");
    viz::Application application(analyze_application_description(), dir / "settings");
    AnalyzeSession session;
    const AnalyzeCommands commands(application, session, data("MNE-sample-data"));
    CHECK(commands.errors().empty());
    CHECK(application.description().accent == viz::ThemeAccent::Magenta);
    for (const std::string& error : commands.errors()) {
        std::fprintf(stderr, "%s\n", error.c_str());
    }
    int changes = 0;
    session.add_listener([&changes](AnalyzeSession::Change) { ++changes; });

    // Nothing to compute yet; a pick without a subject is refused
    CHECK(application.run("analyze.results.apply_inverse").error().code == "not_found");
    CHECK(application.run("analyze.pick", JSONObject{{"hemisphere", "lh"}, {"vertex", 1}}).error().code == "not_found");
    CHECK(application.run("analyze.results.peak").error().code == "not_found");
    CHECK(application.run("analyze.file.inspect").error().code == "not_found");
    CHECK(application.run("analyze.file.open", JSONObject{{"file", utf8_from_path(dir / "none.fif")}}).error().code == "io_error");
    CHECK(application.run("analyze.subject.open", JSONObject{{"subjects_dir", utf8_from_path(dir)}, {"subject", "nobody"}}).error().code == "not_found");

    const CommandOutcome sample = application.run("analyze.sample.open");
    CHECK(sample.has_value());
    if (!sample) {
        std::fprintf(stderr, "analyze.sample.open: %s\n", sample.error().message.c_str());
        return;
    }
    CHECK(changes > 0 && session.step() == "results" && session.subject().name == "sample");
    CHECK(session.head_to_mri() && session.head_to_mri_source() == "sample_audvis_raw-trans.fif");

    // The peak equals MNE-Python's: sample, time, hemisphere, vertex, aparc label, position and value
    const CommandOutcome peak = application.run("analyze.results.peak");
    CHECK(peak.has_value());
    const JSONValue& want = oracle["peak"];
    const JSONValue got = peak ? *peak : JSONValue();
    std::printf("dSPM peak: MNE-CPP %s %lld '%s' %.4f s value %.4f at (%.2f, %.2f, %.2f) mm; MNE-Python %s %lld '%s' %.4f s value %.4f\n", got["hemisphere"].to_std_string().c_str(),
                static_cast<long long>(got["vertex"].to_integer()), got["label"].to_std_string().c_str(), got["time"].to_double(), got["value"].to_double(),
                got["position_mm"].to_array(JSONArray()).size() == 3 ? got["position_mm"].to_array().at(0).to_double() : 0.0,
                got["position_mm"].to_array(JSONArray()).size() == 3 ? got["position_mm"].to_array().at(1).to_double() : 0.0,
                got["position_mm"].to_array(JSONArray()).size() == 3 ? got["position_mm"].to_array().at(2).to_double() : 0.0, want["hemi"].to_integer() == 0 ? "lh" : "rh",
                static_cast<long long>(want["vertex"].to_integer()), want["label"].to_std_string().c_str(), oracle["peak_time"].to_double(), want["value"].to_double());
    CHECK(got["sample"].to_integer() == oracle["peak_sample"].to_integer());
    CHECK(near(got["time"].to_double(), oracle["peak_time"].to_double(), 1e-6));
    CHECK(got["hemisphere"].to_std_string() == (want["hemi"].to_integer() == 0 ? "lh" : "rh"));
    CHECK(got["vertex"].to_integer() == want["vertex"].to_integer());
    CHECK(got["label"].to_std_string() == want["label"].to_std_string());
    CHECK(near(got["value"].to_double(), want["value"].to_double(), 1e-4 * std::abs(want["value"].to_double())));
    for (std::size_t k = 0; k < 3 && got["position_mm"].to_array(JSONArray()).size() == 3; ++k) {
        CHECK(near(got["position_mm"].to_array().at(k).to_double(), want["position_mm"].to_array().at(k).to_double(), 0.01));
    }
    CHECK(got["frame"].to_std_string() == "MRI (surface RAS)");
    // The auditory response lies on the auditory cortex: superior temporal or transverse temporal gyrus at ~100 ms
    CHECK(got["label"].to_std_string() == "superiortemporal" || got["label"].to_std_string() == "transversetemporal");
    CHECK(got["time"].to_double() > 0.08 && got["time"].to_double() < 0.12);
    // Values of every 100th source at the peak and the automatic thresholds equal MNE-Python's
    const AnalyzeEstimate* estimate = session.estimate();
    CHECK(estimate != nullptr && estimate->stc.data.rows() == oracle["nsource"].to_integer() && estimate->stc.data.cols() == oracle["nsample"].to_integer());
    double worst = 0.0;
    for (const auto& [row, value] : oracle["values_at_peak"].to_object()) {
        if (estimate != nullptr) {
            worst = std::max(worst, std::abs(estimate->stc.data(std::stoi(row), got["sample"].to_integer()) - value.to_double()));
        }
    }
    std::printf("largest difference of the values at the peak: %.3g (peak %.4g)\n", worst, want["value"].to_double());
    CHECK(worst < 1e-4 * want["value"].to_double());
    const std::array<double, 3> limits = session.effective_thresholds();
    for (std::size_t k = 0; k < 3; ++k) {
        CHECK(near(limits.at(k), oracle["clim"].to_array().at(k).to_double(), 1e-3 * oracle["clim"].to_array().at(k).to_double()));
    }
    // The second hemisphere's largest source at the peak time
    const JSONValue& right = oracle["hemispheres"].to_array().at(1);
    Eigen::Index best = estimate->left_rows;
    for (Eigen::Index r = estimate->left_rows; r < estimate->stc.data.rows(); ++r) {
        if (std::abs(estimate->stc.data(r, got["sample"].to_integer())) > std::abs(estimate->stc.data(best, got["sample"].to_integer()))) {
            best = r;
        }
    }
    CHECK(estimate->stc.vertices[static_cast<std::size_t>(best)].value() == right["vertex"].to_integer());

    // The view went to the peak; the crosshair to its source
    CHECK(near(session.view().time, oracle["peak_time"].to_double(), 1e-6));
    CHECK(near(session.view().crosshair[0] * 1000.0, want["position_mm"].to_array().at(0).to_double(), 0.01));

    // Picking the peak vertex names its label and places it in the T1
    const CommandOutcome picked = application.run("analyze.pick", JSONObject{{"hemisphere", "lh"}, {"vertex", want["vertex"].to_integer()}});
    CHECK(picked && (*picked)["label"].to_std_string() == want["label"].to_std_string() && (*picked)["voxel"].to_array(JSONArray()).size() == 3);
    CHECK(picked && (*picked)["surface"].to_std_string() == "pial" && (*picked)["scanner_ras_mm"].to_array(JSONArray()).size() == 3);
    CHECK(picked && near((*picked)["value"].to_double(), want["value"].to_double(), 1e-3 * want["value"].to_double()));
    // Scanner RAS is surface RAS shifted by the T1's c_ras (MGH header); the voxel rounds by at most half a voxel
    const JSONDocument fileOracle = read_json(std::filesystem::path(DATA_DIR) / "file_oracle.json");
    const JSONValue cRas = fileOracle["MNE-sample-data/subjects/sample/mri/T1.mgz"]["c_ras_mm"];
    for (std::size_t k = 0; picked && k < 3 && (*picked)["scanner_ras_mm"].to_array(JSONArray()).size() == 3; ++k) {
        const double shift = (*picked)["scanner_ras_mm"].to_array().at(k).to_double() - (*picked)["position_mm"].to_array().at(k).to_double();
        CHECK(near(shift, cRas.to_array(JSONArray()).at(k).to_double(), 0.9));
    }
    CHECK(application.run("analyze.pick", JSONObject{{"hemisphere", "rh"}, {"vertex", 999999999}}).error().code == "invalid_params");

    // View commands are undoable; invalid ones are refused
    const AnalyzeViewState before = session.view();
    CHECK(application.run("analyze.view.surface", JSONObject{{"surface", "pial"}}).has_value());
    CHECK(application.run("analyze.view.preset", JSONObject{{"preset", "medial"}}).has_value());
    CHECK(application.run("analyze.view.hemisphere", JSONObject{{"hemisphere", "rh"}}).has_value());
    CHECK(application.run("analyze.view.colormap", JSONObject{{"colormap", "mne"}}).has_value());
    CHECK(application.run("analyze.view.time", JSONObject{{"time", 0.05}}).has_value());
    CHECK(application.run("analyze.view.layer", JSONObject{{"layer", "annotation"}, {"visible", true}}).has_value());
    CHECK(application.run("analyze.view.thresholds", JSONObject{{"min", 2.0}, {"mid", 5.0}, {"max", 10.0}}).has_value());
    CHECK(application.run("analyze.view.thresholds", JSONObject{{"min", 5.0}, {"mid", 2.0}, {"max", 10.0}}).error().code == "invalid_params");
    CHECK(application.run("analyze.view.condition", JSONObject{{"condition", 2}}).has_value());
    CHECK(application.run("analyze.view.condition", JSONObject{{"condition", 9}}).error().code == "invalid_params");
    CHECK(application.run("analyze.view.crosshair", JSONObject{{"x", 10.0}, {"y", 20.0}, {"z", 30.0}}).has_value());
    CHECK(application.run("analyze.view.surface", JSONObject{{"surface", "sphere"}}).error().code == "invalid_params");
    const AnalyzeViewState& view = session.view();
    CHECK(view.surface == "pial" && view.preset == "medial" && view.hemisphere == "rh" && view.colormap == "mne" && near(view.time, 0.05, 1e-12));
    CHECK(view.layers.at("annotation") && !view.auto_thresholds && session.effective_thresholds()[1] == 5.0 && view.condition == 2);
    CHECK(near(view.crosshair[2], 0.03, 1e-12));
    for (int i = 0; i < 9; ++i) {
        CHECK(application.run("edit.undo").has_value());
    }
    CHECK(session.view().to_json() == before.to_json());
    CHECK(application.run("edit.redo").has_value() && session.view().surface == "pial");
    const CommandOutcome state = application.run("analyze.view.state");
    CHECK(state && (*state)["surface"].to_std_string() == "pial" && (*state)["thresholds_in_effect"].to_array(JSONArray()).size() == 3);

    // Steps: each one says whether it works in this version
    CHECK(application.run("analyze.step", JSONObject{{"step", "anatomy"}}) && !(*application.run("analyze.step", JSONObject{{"step", "anatomy"}}))["available"].to_bool(true));
    CHECK(application.run("analyze.step", JSONObject{{"step", "nowhere"}}).error().code == "invalid_params");
    CHECK(analyze_steps().size() == 7 && analyze_steps().front().id == "data" && analyze_steps().back().id == "results");

    // Files: listed, inspected, selected, closed
    const CommandOutcome files = application.run("analyze.files");
    CHECK(files && (*files)["files"].to_array().size() == 3);
    const CommandOutcome inspected = application.run("analyze.file.inspect", JSONObject{{"id", "f2"}, {"structure", false}});
    CHECK(inspected && (*inspected)["kind"].to_std_string() == "inverse" && !inspected->to_object().contains("structure"));
    CHECK(application.run("analyze.file.select", JSONObject{{"id", "f1"}}).has_value() && session.selected_file() == "f1");
    CHECK(application.run("analyze.file.select", JSONObject{{"id", "f9"}}).error().code == "not_found");
    const CommandOutcome status = application.run("analyze.status");
    CHECK(status && (*status)["peak"]["vertex"].to_integer() == want["vertex"].to_integer() && (*status)["head_to_mri"].to_std_string() == "sample_audvis_raw-trans.fif");

    // The session document: written by app.save, read again by app.open with the estimate recomputed
    CHECK(application.run("app.save", JSONObject{{"file", utf8_from_path(dir / "analyze.json")}}).has_value());
    CHECK(application.run("analyze.file.close", JSONObject{{"id", "f2"}}).has_value() && session.estimate() == nullptr);
    CHECK(application.run("analyze.file.close", JSONObject{{"id", "f2"}}).error().code == "not_found");
    CHECK(application.run("app.open", JSONObject{{"file", utf8_from_path(dir / "analyze.json")}}).has_value());
    CHECK(session.files().size() == 3 && session.estimate() != nullptr && session.subject().name == "sample" && session.view().surface == "pial");
    CHECK(session.peak() && session.peak()->vertex == want["vertex"].to_integer());
    CHECK(application.run("analyze.project.write", JSONObject{{"file", utf8_from_path(dir / "sample.mna")}}).has_value());
    CHECK(std::filesystem::exists(dir / "sample.mna"));
    // The project opens beside the files it names, which stay open once, with the estimate
    const std::size_t before_project = session.files().size();
    const CommandOutcome project = application.run("analyze.file.open", JSONObject{{"file", utf8_from_path(dir / "sample.mna")}});
    CHECK(project && (*project)["kind"].to_std_string() == "project");
    std::printf("project: %zu files before, %zu after, estimate %s\n", before_project, session.files().size(), session.estimate() ? "kept" : "gone");
    CHECK(session.files().size() == before_project + 1 && session.estimate() != nullptr);

    // The other methods run too
    CHECK(application.run("analyze.results.apply_inverse", JSONObject{{"method", "sLORETA"}, {"condition", 1}}).has_value());
    CHECK(session.estimate()->method == "sLORETA" && session.estimate()->condition == "Right Auditory");
    CHECK(application.run("analyze.results.apply_inverse", JSONObject{{"condition", 7}}).error().code == "invalid_params");
}

//=============================================================================================================

/** A source estimate from files opens with its other hemisphere and peaks on it; the sample data is not needed. */
void test_estimate_files()
{
    AnalyzeSession session;
    CHECK(session.open_subject(data("mne-cpp-test-data/subjects"), "sample").has_value());
    CHECK(session.subject().surfaces.contains("lh_white") && session.subject().aparc[0] != nullptr);
    Expected<std::vector<std::string>> opened = session.open_file(data("mne-cpp-test-data/Result/parity/compute_raw_inverse/ref-lh.stc"));
    CHECK(opened && opened->size() == 2);
    const AnalyzeEstimate* estimate = session.estimate();
    CHECK(estimate != nullptr && estimate->method == "file" && estimate->left_rows == 3732 && estimate->stc.data.rows() == 3732 + 3766);
    const std::optional<AnalyzePeak> peak = session.peak();
    CHECK(peak && peak->label != "unknown" && peak->time >= 0.0);
    // The same file again is the open one
    Expected<std::vector<std::string>> again = session.open_file(data("mne-cpp-test-data/Result/parity/compute_raw_inverse/ref-lh.stc"));
    CHECK(again && again->front() == opened->front() && session.files().size() == 2);
    CHECK(session.close_file(opened->front()) && session.estimate() == nullptr);
    Expected<AnalyzePick> pick = session.pick(0, 100);
    CHECK(pick && pick->surface == "white" && !pick->voxel.has_value());
    CHECK(!session.pick(2, 0).has_value());
    session.clear();
    CHECK(session.files().empty() && session.subject().empty() && session.step() == "data");
    CHECK(session.to_json()["files"].to_array().empty());
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main()
{
    const TemporaryDirectory dir("test_analyze_core");
    test_kinds();
    test_reports(dir.path());
    test_projects(dir.path());
    test_mri_planes();
    test_estimate_files();
    test_sample(dir.path());
    if (g_failures > 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("test_analyze_core: all checks passed\n");
    return 0;
}
