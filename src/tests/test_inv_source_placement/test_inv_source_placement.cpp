//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_inv_source_placement.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests where the dSPM estimate of the auditory response peaks, unclustered and on a clustered forward
 *           solution, against MNE-Python.
 *
 * The estimate is the one of the clustered-inverse examples: the 'Left Auditory' average with the mean of -200 to
 * 0 ms subtracted, the noise covariance regularised with 0.05, 0.05 and 0.1, loose 0.2, depth 0.8, dSPM with SNR 1,
 * on the MEG+EEG forward solution of mne-cpp-test-data. data/placement_oracle.json, written by
 * data/make_placement_oracle.py with mne.minimum_norm, holds the time and source of its largest value, the aparc
 * label and position of that source, the largest source of each hemisphere and the values of selected sources.
 *
 * On the forward solution clustered within the aparc labels, row k of each hemisphere's estimate belongs to cluster
 * k of the source space: its vertices all lie in the label the cluster names, its centroid is one of them. The
 * largest cluster of each hemisphere must lie in the label of MNE-Python's largest unclustered source of that
 * hemisphere or in a label next to it.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/json.h>
#include <mne/core/covariance.h>
#include <mne/core/evoked.h>
#include <mne/fs/freesurfer_annotation.h>
#include <mne/fs/freesurfer_annotation_set.h>
#include <mne/fs/freesurfer_color_table.h>
#include <mne/fwd/forward.h>
#include <mne/inv/inverse_operator.h>
#include <mne/inv/minimum_norm/minimum_norm.h>
#include <mne/inv/source_estimate.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/log.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>
#include <filesystem>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

namespace
{

// MNE-CPP and MNE-Python agree on the estimate to about 1e-7 of its largest value
constexpr double kValueTolerance = 1e-5;

/** A file of mne-cpp-test-data. */
std::filesystem::path test_data(const char* path)
{
    return (mne::utf8_from_path(mne::executable_dir()) + std::string("/../resources/data/mne-cpp-test-data/") + std::string(path));
}

JSONDocument read_json(const std::string& path)
{
    std::ifstream in(path);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return JSONDocument::from_json(text);
}

/** The aparc label name of every vertex of a hemisphere. */
std::vector<std::string> vertex_labels(const FreeSurferAnnotation& annotation)
{
    const FreeSurferColorTable table = annotation.getColortable();
    const VectorXi ids = table.getLabelIds();
    std::map<int, std::string> names;
    for (Index i = 0; i < ids.size(); ++i) {
        names[ids(i)] = table.getNames()[static_cast<std::size_t>(i)];
    }
    const VectorXi labels = annotation.getLabelIds();
    std::vector<std::string> result(static_cast<std::size_t>(labels.size()), "unknown");
    for (Index v = 0; v < labels.size(); ++v) {
        if (const auto it = names.find(labels(v)); it != names.end()) {
            result[static_cast<std::size_t>(v)] = it->second;
        }
    }
    return result;
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestInvSourcePlacement
 *
 * @brief Tests where the dSPM estimate of the auditory response peaks, against MNE-Python.
 */
class TestInvSourcePlacement
{
public:
    void initTestCase();
    void testUnclusteredPeak();
    void testClusteredPlacement();
    void testClusteredForwardWritten();

private:
    /** The dSPM estimate of the examples on a forward solution. */
    SourceEstimate estimate(const Forward& fwd) const;

    JSONDocument m_oracle;
    Evoked m_evoked;
    Covariance m_noiseCov;
    Forward m_fwd;
    FreeSurferAnnotationSet m_aparc;
    std::array<std::vector<std::string>, 2> m_labels;
};

//=============================================================================================================

void TestInvSourcePlacement::initTestCase()
{
    m_oracle = read_json(std::string(DATA_DIR "/placement_oracle.json"));
    MNE_VERIFY(m_oracle.is_object());
    // The mean of -200 to 0 ms is subtracted, as mne.read_evokeds(baseline=(None, 0))
    m_evoked = read_evoked(test_data("MEG/sample/sample_audvis-ave.fif"), 0, {{-0.2f, 0.0f}}).value();
    m_noiseCov = read_cov(test_data("MEG/sample/sample_audvis-cov.fif")).value().regularize(m_evoked.info, 0.05, 0.05, 0.1, true);
    m_fwd = Forward(test_data("Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif"));
    MNE_VERIFY(!m_fwd.empty());
    m_aparc = FreeSurferAnnotationSet("sample", 2, "aparc", test_data("subjects"));
    MNE_COMPARE(m_aparc.size(), 2);
    for (int h = 0; h < 2; ++h) {
        m_labels[static_cast<std::size_t>(h)] = vertex_labels(m_aparc[h]);
    }
}

//=============================================================================================================

SourceEstimate TestInvSourcePlacement::estimate(const Forward& fwd) const
{
    const InverseOperator inverse(m_evoked.info, fwd, m_noiseCov, 0.2f, 0.8f);
    MinimumNorm minimumNorm(inverse, static_cast<float>(m_oracle["lambda2"].to_double()), "dSPM");
    return minimumNorm.calculateInverse(m_evoked);
}

//=============================================================================================================

void TestInvSourcePlacement::testUnclusteredPeak()
{
    const SourceEstimate stc = estimate(m_fwd);
    MNE_COMPARE(stc.data.rows(), static_cast<Index>(m_oracle["nsource"].to_int()));
    const Index nLh = std::ssize(m_fwd.src[0].vertno);
    const auto rowOf = [&](int hemi, VertexIndex vertex) -> Index {
        const std::vector<VertexIndex>& vertno = m_fwd.src[hemi].vertno;
        const auto found = std::ranges::find(vertno, vertex);
        return found == vertno.end() ? -1 : (hemi == 0 ? 0 : nLh) + (found - vertno.begin());
    };

    // The largest value after the stimulus: same sample, same source
    Index first = 0;
    while (first < stc.times.size() && stc.times(first) < 0.0f) {
        ++first;
    }
    Index peakRow = 0;
    Index peakCol = 0;
    const double peak = stc.data.rightCols(stc.data.cols() - first).cwiseAbs().maxCoeff(&peakRow, &peakCol);
    peakCol += first;
    MNE_COMPARE(static_cast<int>(peakCol), m_oracle["peak_sample"].to_int());
    MNE_VERIFY(std::abs(stc.times(peakCol) - m_oracle["peak_time"].to_double()) < 1e-6);
    const JSONValue& expected = m_oracle["peak"];
    const int hemi = peakRow < nLh ? 0 : 1;
    const int vertex = m_fwd.src[hemi].vertno[static_cast<std::size_t>(peakRow - (hemi == 0 ? 0 : nLh))].value();
    MNE_COMPARE(hemi, expected["hemi"].to_int());
    MNE_COMPARE(vertex, expected["vertex"].to_int());
    MNE_COMPARE(m_labels[static_cast<std::size_t>(hemi)][static_cast<std::size_t>(vertex)], std::string(expected["label"].to_string()));
    const Vector3f position = 1000.0f * m_fwd.src[hemi].rr.row(vertex).transpose();
    for (int i = 0; i < 3; ++i) {
        MNE_VERIFY(std::abs(position(i) - expected["position_mm"][static_cast<std::size_t>(i)].to_double()) < 1e-3);
    }
    mne::Log::info("peak {:.2f} at {:.1f} ms: {} vertex {} in {} at ({:.1f}, {:.1f}, {:.1f}) mm", peak, 1000.0 * stc.times(peakCol), hemi == 0 ? "lh" : "rh", vertex, m_labels[static_cast<std::size_t>(hemi)][static_cast<std::size_t>(vertex)], position.x(), position.y(), position.z());

    // The largest source of each hemisphere at that time
    for (const JSONValue& hemiPeak : m_oracle["hemisphere_peaks"].to_array()) {
        const int h = hemiPeak["hemi"].to_int();
        const Index from = h == 0 ? 0 : nLh;
        const Index count = h == 0 ? nLh : stc.data.rows() - nLh;
        Index k = 0;
        stc.data.col(peakCol).segment(from, count).cwiseAbs().maxCoeff(&k);
        const VertexIndex hemiVertex = m_fwd.src[h].vertno[static_cast<std::size_t>(k)];
        MNE_COMPARE(hemiVertex.value(), hemiPeak["vertex"].to_int());
        MNE_COMPARE(m_labels[static_cast<std::size_t>(h)][static_cast<std::size_t>(hemiVertex.value())], std::string(hemiPeak["label"].to_string()));
    }

    // The values of the selected sources
    double largestError = 0.0;
    for (const JSONValue& source : m_oracle["sources"].to_array()) {
        const Index row = rowOf(source["hemi"].to_int(), VertexIndex(source["vertex"].to_int()));
        MNE_VERIFY(row >= 0);
        largestError = std::max(largestError, std::abs(stc.data(row, peakCol) - source["value"].to_double()));
    }
    MNE_VERIFY2(largestError <= kValueTolerance * peak, std::format("largest difference {} of {}", largestError, peak));
}

//=============================================================================================================

void TestInvSourcePlacement::testClusteredPlacement()
{
    const Forward clustered = m_fwd.cluster_forward_solution(m_aparc, 20);
    const SourceEstimate stc = estimate(clustered);

    // Row k of a hemisphere is its cluster k: the vertices of the cluster lie in its label, the centroid is one of them
    Index rows = 0;
    for (int h = 0; h < 2; ++h) {
        const SourceSpaceHemisphere* hemi = clustered.src.hemisphereAt(h);
        MNE_VERIFY(hemi && hemi->isClustered());
        const ForwardClusterInfo& clusters = hemi->cluster_info;
        const std::size_t n = hemi->vertno.size();
        MNE_COMPARE(clusters.clusterVertnos.size(), n);
        MNE_COMPARE(clusters.centroidVertno.size(), n);
        MNE_COMPARE(clusters.clusterLabelNames.size(), n);
        for (std::size_t k = 0; k < n; ++k) {
            const std::vector<VertexIndex>& members = clusters.clusterVertnos[k];
            MNE_VERIFY(!members.empty());
            // The row stands on its centroid, a vertex of the cluster
            MNE_VERIFY(std::ranges::contains(members, clusters.centroidVertno[k]) && hemi->vertno[k] == clusters.centroidVertno[k]);
            for (const VertexIndex vertex : members) {
                MNE_COMPARE(m_labels[static_cast<std::size_t>(h)][static_cast<std::size_t>(vertex.value())], clusters.clusterLabelNames[k]);
            }
        }
        rows += static_cast<Index>(n);
    }
    MNE_COMPARE(stc.data.rows(), rows);

    // The largest cluster of each hemisphere at the time of MNE-Python's peak lies in the label of its largest source or next to it
    const Index col = m_oracle["peak_sample"].to_int();
    const Index nLh = std::ssize(clustered.src[0].vertno);
    const JSONValue& adjacent = m_oracle["adjacent_labels"];
    for (const JSONValue& hemiPeak : m_oracle["hemisphere_peaks"].to_array()) {
        const int h = hemiPeak["hemi"].to_int();
        const Index from = h == 0 ? 0 : nLh;
        const Index count = h == 0 ? nLh : stc.data.rows() - nLh;
        Index k = 0;
        stc.data.col(col).segment(from, count).cwiseAbs().maxCoeff(&k);
        const ForwardClusterInfo& clusters = clustered.src.hemisphereAt(h)->cluster_info;
        const std::string label = clusters.clusterLabelNames[static_cast<std::size_t>(k)];
        const std::string expectedLabel(hemiPeak["label"].to_string());
        const JSONValue& neighbours = adjacent[std::string(h == 0 ? "lh." : "rh.") + expectedLabel];
        bool near = label == expectedLabel;
        for (const JSONValue& neighbour : neighbours.to_array()) {
            near = near || label == neighbour.to_string();
        }
        const int centroid = clusters.centroidVertno[static_cast<std::size_t>(k)].value();
        const Vector3f position = 1000.0f * m_fwd.src[h].rr.row(centroid).transpose();
        Vector3f expectedPosition;
        for (int i = 0; i < 3; ++i) {
            expectedPosition(i) = static_cast<float>(hemiPeak["position_mm"][static_cast<std::size_t>(i)].to_double());
        }
        mne::Log::info("{}: largest cluster in {}, centroid {} at {:.1f} mm from MNE-Python's largest source in {}", h == 0 ? "lh" : "rh", label, centroid, (position - expectedPosition).norm(), expectedLabel);
        MNE_VERIFY2(near, std::format("{} is neither {} nor next to it", label, expectedLabel));
        MNE_VERIFY((position - expectedPosition).norm() < 30.0f);
    }
}

//=============================================================================================================

void TestInvSourcePlacement::testClusteredForwardWritten()
{
    // A clustered solution keeps its centroids in the order of their labels; written, every gain column must stay on
    // its centroid: a reader finds the centroids (in vertex order) as the sources of the file, with their clustered gains
    const Forward clustered = m_fwd.cluster_forward_solution(m_aparc, 20);
    mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::filesystem::path path = dir.file_path("clustered-fwd.fif");
    MNE_VERIFY(clustered.write(path).has_value());
    const Forward read(path);
    MNE_VERIFY(!read.empty());
    MNE_COMPARE(read.nsource, clustered.nsource);
    MNE_COMPARE(static_cast<Eigen::Index>(read.sol.data.extent(0)), static_cast<Eigen::Index>(clustered.sol.data.extent(0)));
    Index offset = 0;
    Index readOffset = 0;
    for (int h = 0; h < 2; ++h) {
        const std::vector<VertexIndex>& centroids = clustered.src[h].vertno;
        std::vector<VertexIndex> sorted = centroids;
        std::ranges::sort(sorted);
        MNE_VERIFY(read.src[h].vertno == sorted);
        MNE_COMPARE(read.src[h].nuse, static_cast<int>(centroids.size()));
        MNE_COMPARE(static_cast<std::size_t>(read.src[h].inuse.sum()), centroids.size());
        for (std::size_t k = 0; k < centroids.size(); ++k) {
            const auto at = std::ranges::find(read.src[h].vertno, centroids[k]) - read.src[h].vertno.begin();
            const MatrixXd written = Eigen::Map<const Eigen::MatrixXd>(read.sol.data.data_handle(), static_cast<Eigen::Index>(read.sol.data.extent(0)), static_cast<Eigen::Index>(read.sol.data.extent(1))).middleCols(3 * (readOffset + at), 3);
            const MatrixXd gain = Eigen::Map<const Eigen::MatrixXd>(clustered.sol.data.data_handle(), static_cast<Eigen::Index>(clustered.sol.data.extent(0)), static_cast<Eigen::Index>(clustered.sol.data.extent(1))).middleCols(3 * (offset + static_cast<Index>(k)), 3);
            MNE_VERIFY2((written - gain).cwiseAbs().maxCoeff() <= 1e-6 * gain.cwiseAbs().maxCoeff(),
                        std::format("{} centroid {} does not carry its gain", h == 0 ? "lh" : "rh", centroids[k].value()));
        }
        offset += std::ssize(centroids);
        readOffset += std::ssize(read.src[h].vertno);
    }
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestInvSourcePlacement, MNE_TEST(testUnclusteredPeak), MNE_TEST(testClusteredPlacement), MNE_TEST(testClusteredForwardWritten))
