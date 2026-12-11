//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_inv_sample_results.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Label time courses and the morph to fsaverage of the dSPM of the 'Left Auditory' response of the sample
 *           data against MNE-Python (data/results_oracle.json; the expected values were generated with MNE-Python by
 *           data/make_results_oracle.py): LabelTimeCourse in every mode on the aparc labels of sample against
 *           mne.extract_label_time_course (the sign flips of mne.label_sign_flip through the mean_flip and pca_flip
 *           courses), SourceMorph::computeSurface against mne.compute_source_morph(spacing=5,
 *           smooth=None) - the morph matrix, the values and where the peak lands before and after morphing.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/json.h>
#include <mne/base/string_utils.h>
#include <mne/fs/freesurfer_annotation.h>
#include <mne/fs/freesurfer_color_table.h>
#include <mne/fs/freesurfer_surface.h>
#include <mne/fs/label.h>
#include <mne/fwd/source_space/source_space_hemisphere.h>
#include <mne/inv/inverse_operator.h>
#include <mne/inv/label_time_course.h>
#include <mne/inv/minimum_norm/minimum_norm.h>
#include <mne/inv/morph/source_morph.h>
#include <mne/inv/source_estimate.h>
#include <mne/io/fiff/fiff_evoked_io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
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

JSONDocument read_json(const std::filesystem::path& path)
{
    std::ifstream in(path);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return JSONDocument::from_json(text);
}

std::vector<double> doubles_of(const JSONValue& value)
{
    std::vector<double> out;
    const JSONArray a = value.to_array(JSONArray());
    for (std::size_t i = 0; i < a.size(); ++i) {
        out.push_back(a.at(i).to_double());
    }
    return out;
}

/** The aparc name of every vertex of a hemisphere of a subject; "unknown" where the annotation has none. */
std::vector<std::string> aparc_names(const std::filesystem::path& subjects, const std::string& subject, int hemi)
{
    FreeSurferAnnotation annotation;
    const std::filesystem::path file = subjects / path_from_utf8(subject) / "label" / (hemi == 0 ? "lh.aparc.annot" : "rh.aparc.annot");
    if (!FreeSurferAnnotation::read(file, annotation)) {
        return {};
    }
    const Eigen::VectorXi ids = annotation.getLabelIds();
    const FreeSurferColorTable table = annotation.getColortable();
    const Eigen::VectorXi tableIds = table.getLabelIds();
    const StringList tableNames = table.getNames();
    std::map<int, std::string> nameOf;
    for (Eigen::Index i = 0; i < tableIds.size() && i < std::ssize(tableNames); ++i) {
        nameOf[tableIds(i)] = tableNames[static_cast<std::size_t>(i)];
    }
    std::vector<std::string> names(static_cast<std::size_t>(ids.size()), "unknown");
    for (Eigen::Index v = 0; v < ids.size(); ++v) {
        if (const auto found = nameOf.find(ids(v)); found != nameOf.end()) {
            names[static_cast<std::size_t>(v)] = found->second;
        }
    }
    return names;
}

/** Where |stc| is largest from 0 s: sample, row. */
std::pair<Eigen::Index, Eigen::Index> peak_of(const SourceEstimate& stc)
{
    Eigen::Index first = 0;
    while (first < stc.times.size() && stc.times(first) < 0.0f) {
        ++first;
    }
    Eigen::Index row = 0;
    Eigen::Index col = 0;
    stc.data.rightCols(stc.data.cols() - first).cwiseAbs().maxCoeff(&row, &col);
    return {col + first, row};
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main()
{
    const std::filesystem::path sample = resource_path("data") / "MNE-sample-data";
    const std::filesystem::path subjects = sample / "subjects";
    const JSONDocument document = read_json(std::filesystem::path(DATA_DIR) / "results_oracle.json");
    const JSONObject oracle = document.object();

    const Expected<InverseOperator> inverse = InverseOperator::read(sample / "MEG" / "sample" / "sample_audvis-meg-oct-6-meg-inv.fif");
    Expected<Evoked> evoked = read_evoked(sample / "MEG" / "sample" / "sample_audvis-ave.fif", std::string("Left Auditory"));
    CHECK(inverse.has_value() && evoked.has_value());
    if (!inverse || !evoked) {
        return 1;
    }
    evoked = read_evoked(sample / "MEG" / "sample" / "sample_audvis-ave.fif", std::string("Left Auditory"), std::pair<float, float>{evoked->times(0), 0.0f});
    const auto lambda2 = static_cast<float>(oracle["lambda2"].to_double());
    MinimumNorm dspm(*inverse, lambda2, "dSPM");
    const SourceEstimate stc = dspm.calculateInverse(*evoked);
    MinimumNorm dspmNormal(*inverse, lambda2, "dSPM");
    const SourceEstimate normal = dspmNormal.calculateInverse(*evoked, true);
    CHECK(stc.data.rows() == 7498 && normal.data.rows() == 7498);

    // The peak of the estimate: where MNE-Python finds it, in the auditory cortex of the left hemisphere
    const std::array<std::vector<std::string>, 2> sampleNames{aparc_names(subjects, "sample", 0), aparc_names(subjects, "sample", 1)};
    const auto [peakSample, peakRow] = peak_of(stc);
    const SourceLocation located = inverse->src.locate(SourceIndex(static_cast<int>(peakRow))).value();
    const JSONValue wantPeak = oracle["peak"];
    const std::string peakLabel = sampleNames[static_cast<std::size_t>(located.hemi)][static_cast<std::size_t>(located.vertex.value())];
    std::printf("peak: MNE-CPP %s vertex %d '%s' %.1f ms dSPM %.4f; MNE-Python %s vertex %lld '%s' %.1f ms dSPM %.4f\n", located.hemi == 0 ? "lh" : "rh",
                located.vertex.value(), peakLabel.c_str(), 1000.0 * stc.times(peakSample), stc.data(peakRow, peakSample), wantPeak["hemi"].to_integer() == 0 ? "lh" : "rh",
                static_cast<long long>(wantPeak["vertex"].to_integer()), wantPeak["label"].to_std_string().c_str(), 1000.0 * wantPeak["time"].to_double(), wantPeak["value"].to_double());
    CHECK(peakSample == wantPeak["sample"].to_integer());
    CHECK(located.hemi == wantPeak["hemi"].to_integer() && located.vertex.value() == wantPeak["vertex"].to_integer());
    CHECK(peakLabel == wantPeak["label"].to_std_string() && (peakLabel == "superiortemporal" || peakLabel == "transversetemporal"));
    CHECK(std::abs(stc.data(peakRow, peakSample) - wantPeak["value"].to_double()) < 1e-4 * std::abs(wantPeak["value"].to_double()));

    // The aparc labels of sample, sorted by name as mne.read_labels_from_annot sorts them
    std::vector<Label> labels;
    std::vector<Eigen::RowVector4i> colors;
    for (int hemi = 0; hemi < 2; ++hemi) {
        FreeSurferAnnotation annotation;
        FreeSurferSurface white;
        const bool read = FreeSurferAnnotation::read(subjects / "sample" / "label" / (hemi == 0 ? "lh.aparc.annot" : "rh.aparc.annot"), annotation) &&
            FreeSurferSurface::read("sample", hemi, "white", subjects, white, false);
        CHECK(read && annotation.toLabels(white, labels, colors));
    }
    std::ranges::sort(labels, {}, &Label::name);
    const JSONArray wantNames = oracle["labels"].to_array();
    CHECK(labels.size() == wantNames.size());
    for (std::size_t i = 0; i < labels.size() && i < wantNames.size(); ++i) {
        CHECK(labels[i].name == wantNames.at(i).to_std_string());
    }

    // Every mode on every label: the value at the peak sample and the norm; the auditory labels whole
    for (const char* mode : {"mean", "mean_flip", "pca_flip", "max"}) {
        const Expected<Eigen::MatrixXd> courses = LabelTimeCourse::extract(normal, labels, inverse->src, mode);
        CHECK(courses.has_value());
        if (!courses || courses->rows() != std::ssize(labels)) {
            continue;
        }
        const JSONValue want = oracle["courses"][mode];
        const std::vector<double> atPeak = doubles_of(want["at_peak"]);
        const std::vector<double> norms = doubles_of(want["norm"]);
        double worst = 0.0;
        for (Eigen::Index l = 0; l < courses->rows() && l < std::ssize(norms); ++l) {
            const double scale = std::max(1e-12, norms[static_cast<std::size_t>(l)]);
            worst = std::max(worst, std::abs(courses->row(l).norm() - norms[static_cast<std::size_t>(l)]) / scale);
            worst = std::max(worst, std::abs((*courses)(l, peakSample) - atPeak[static_cast<std::size_t>(l)]) / scale);
        }
        double worstWhole = 0.0;
        const JSONObject whole = want["whole"].to_object();
        for (const auto& [name, values] : whole) {
            const auto found = std::ranges::find(labels, name, &Label::name);
            const std::vector<double> expected = doubles_of(values);
            const Eigen::Index l = std::distance(labels.begin(), found);
            const Eigen::VectorXd reference = Eigen::Map<const Eigen::VectorXd>(expected.data(), std::ssize(expected));
            CHECK(found != labels.end() && reference.size() == courses->cols());
            if (found != labels.end() && reference.size() == courses->cols()) {
                worstWhole = std::max(worstWhole, (courses->row(l).transpose() - reference).cwiseAbs().maxCoeff() / reference.cwiseAbs().maxCoeff());
            }
        }
        const auto st = std::ranges::find(labels, std::string("superiortemporal-lh"), &Label::name);
        std::printf("%-9s superiortemporal-lh at the peak %.5f (MNE-Python %.5f); worst relative difference of %zu labels %.1e, of the auditory time courses %.1e\n", mode,
                    (*courses)(std::distance(labels.begin(), st), peakSample), atPeak[static_cast<std::size_t>(std::distance(labels.begin(), st))], labels.size(), worst,
                    worstWhole);
        CHECK(worst < 1e-4);
        CHECK(worstWhole < 1e-4);
    }

    // The morph to fsaverage: vertices of the source space, ico-5 targets, smoothing until every vertex is reached
    const auto started = std::chrono::steady_clock::now();
    std::array<std::vector<VertexIndex>, 2> from;
    for (std::int32_t s = 0; s < inverse->src.size(); ++s) {
        from[static_cast<std::size_t>(inverse->src.hemiOf(s))] = inverse->src.hemisphereAt(s)->vertno;
    }
    const Expected<SourceMorph> morph = SourceMorph::computeSurface(from, subjects, "sample", "fsaverage", 5);
    CHECK(morph.has_value());
    if (!morph) {
        std::fprintf(stderr, "%s\n", morph.error().what());
        return 1;
    }
    const JSONValue wantMorph = oracle["morph"];
    const Eigen::SparseMatrix<double>& matrix = morph->matrix();
    const std::vector<double> steps = doubles_of(wantMorph["smooth_steps"]);
    std::printf("morph: %lld x %lld, %lld non-zeros, sum %.6f, %d and %d smoothing steps in %.1f s; MNE-Python %lld x %lld, %lld, %.6f, %g and %g\n",
                static_cast<long long>(matrix.rows()), static_cast<long long>(matrix.cols()), static_cast<long long>(matrix.nonZeros()), matrix.sum(), morph->smoothSteps()[0],
                morph->smoothSteps()[1], std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
                static_cast<long long>(wantMorph["shape"].to_array().at(0).to_integer()), static_cast<long long>(wantMorph["shape"].to_array().at(1).to_integer()),
                static_cast<long long>(wantMorph["nnz"].to_integer()), wantMorph["sum"].to_double(), steps.size() == 2 ? steps[0] : -1.0, steps.size() == 2 ? steps[1] : -1.0);
    CHECK(matrix.rows() == wantMorph["shape"].to_array().at(0).to_integer() && matrix.cols() == wantMorph["shape"].to_array().at(1).to_integer());
    CHECK(matrix.nonZeros() == wantMorph["nnz"].to_integer());
    CHECK(std::abs(matrix.sum() - wantMorph["sum"].to_double()) < 1e-6 * wantMorph["sum"].to_double());
    CHECK(steps.size() == 2 && morph->smoothSteps()[0] == static_cast<int>(steps[0]) && morph->smoothSteps()[1] == static_cast<int>(steps[1]));
    CHECK(morph->nVerticesToLh() == 10242 && morph->verticesTo().size() == 20484);

    const SourceEstimate morphed = morph->apply(stc);
    CHECK(morphed.data.rows() == 20484 && morphed.nVerticesLh == 10242);
    const std::array<std::vector<std::string>, 2> fsNames{aparc_names(subjects, "fsaverage", 0), aparc_names(subjects, "fsaverage", 1)};
    const auto [morphedSample, morphedRow] = peak_of(morphed);
    const int morphedHemi = morphedRow < morphed.nVerticesLh ? 0 : 1;
    const int morphedVertex = morphed.vertices[static_cast<std::size_t>(morphedRow)].value();
    const std::string morphedLabel = fsNames[static_cast<std::size_t>(morphedHemi)][static_cast<std::size_t>(morphedVertex)];
    const JSONValue wantMorphedPeak = wantMorph["peak"];
    std::printf("morphed peak: MNE-CPP %s vertex %d '%s' %.1f ms dSPM %.4f; MNE-Python %s vertex %lld '%s' %.1f ms dSPM %.4f\n", morphedHemi == 0 ? "lh" : "rh", morphedVertex,
                morphedLabel.c_str(), 1000.0 * morphed.times(morphedSample), morphed.data(morphedRow, morphedSample), wantMorphedPeak["hemi"].to_integer() == 0 ? "lh" : "rh",
                static_cast<long long>(wantMorphedPeak["vertex"].to_integer()), wantMorphedPeak["label"].to_std_string().c_str(), 1000.0 * wantMorphedPeak["time"].to_double(),
                wantMorphedPeak["value"].to_double());
    CHECK(morphedSample == wantMorphedPeak["sample"].to_integer());
    CHECK(morphedHemi == wantMorphedPeak["hemi"].to_integer() && morphedVertex == wantMorphedPeak["vertex"].to_integer());
    CHECK(morphedLabel == wantMorphedPeak["label"].to_std_string() && (morphedLabel == "superiortemporal" || morphedLabel == "transversetemporal"));
    CHECK(std::abs(morphed.data(morphedRow, morphedSample) - wantMorphedPeak["value"].to_double()) < 1e-4 * std::abs(wantMorphedPeak["value"].to_double()));
    const std::vector<double> values = doubles_of(wantMorph["values_at_peak"]);
    double worstValue = 0.0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        worstValue = std::max(worstValue, std::abs(morphed.data(static_cast<Eigen::Index>(100 * i), morphedSample) - values[i]));
    }
    std::printf("morphed values of every 100th vertex at the peak: worst difference %.2e of %.4f\n", worstValue, std::abs(wantMorphedPeak["value"].to_double()));
    CHECK(worstValue < 1e-4 * std::abs(wantMorphedPeak["value"].to_double()));

    if (g_failures > 0) {
        std::fprintf(stderr, "%d checks failed\n", g_failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
