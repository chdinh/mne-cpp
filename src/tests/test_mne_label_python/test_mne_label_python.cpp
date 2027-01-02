//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mne_label_python.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     October 2026
 * @brief    Cross validates label restriction and clustering of forward / inverse operators against mne-python.
 *
 * Restricting an operator to a label is pure bookkeeping, which is exactly why
 * it fails quietly: an offset into the wrong hemisphere or one normal per
 * source instead of three still yields a matrix of the right size.
 *
 * Reference values (ref-sample_audvis-meg-eeg-oct-6-fwd.fif, free orientation,
 * 3956 lh + 3972 rh sources):
 *
 *   from mne.source_space._source_space import label_src_vertno_sel
 *   v1 = mne.read_label('lh.V1.label')
 *   st = [l for l in mne.read_labels_from_annot('sample', 'aparc')
 *         if l.name == 'superiortemporal-rh'][0]
 *   vno, sel = label_src_vertno_sel(label, fwd['src'])
 *   f2 = mne.forward.restrict_forward_to_label(fwd, labels)
 *   np.abs(f2['sol']['data'].astype(float)).sum(), f2['source_rr'][0], ...
 *
 * Clustering (k-means over gain columns) has no mne-python counterpart; it is
 * checked through invariants that hold for any clustering result.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "../common/scoped_log_capture.h"
#include <mne/fwd/forward.h>
#include <mne/base/string_utils.h>
#include <mne/base/log.h>
#include <mne/inv/inverse_operator.h>
#include <mne/fwd/source_space/source_spaces.h>
#include <mne/fwd/source_space/source_space.h>
#include <mne/inv/resolution_matrix.h>
#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/core/channel_name.h>
#include <mne/core/evoked.h>
#include <mne/fs/label.h>
#include <mne/fs/freesurfer_annotation_set.h>
#include <mne/fs/freesurfer_surface_set.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <format>
#include <vector>
#include <string>
#include <algorithm>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * DECLARE CLASS TestMneLabelPython
 *
 * @brief Checks label restriction and clustering of forward and inverse operators.
 */
class TestMneLabelPython
{
public:
    TestMneLabelPython() = default;

private:
    static std::string dataPath(const std::string& file);
    Label label(const std::string& name) const;

    Forward m_fwd;
    FreeSurferAnnotationSet m_annot;
    std::vector<Label> m_aparc;
    Label m_v1;

public:
    void initTestCase();

    void labelSourceSelection_data();
    void labelSourceSelection();
    void pickRegions_matchesPython_data();
    void pickRegions_matchesPython();
    void sourcePositionsByLabel();
    void sourceSpaceReadsLabelVertices();

    void clusterForward_invariants();
    void assembleKernel_label_data();
    void assembleKernel_label();
    void clusterKernel_invariants();
};

//=============================================================================================================
// DEFINE METHODS
//=============================================================================================================

std::string TestMneLabelPython::dataPath(const std::string& file)
{
    return mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/" + file;
}

//=============================================================================================================

Label TestMneLabelPython::label(const std::string& name) const
{
    if (name == "lh.V1") {
        return m_v1;
    }
    for (const Label& l : m_aparc) {
        if (l.name == name) {
            return l;
        }
    }
    return Label();
}

//=============================================================================================================

void TestMneLabelPython::initTestCase()
{
    const std::string fwdPath = dataPath("Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif");
    if (!std::filesystem::exists(mne::path_from_utf8(fwdPath))) {
        MNE_SKIP("Forward solution not found");
    }
    m_fwd = Forward(fwdPath);
    MNE_VERIFY(!m_fwd.empty());
    MNE_VERIFY(!m_fwd.isFixedOrient());
    MNE_COMPARE(m_fwd.src[0].nuse, 3956);
    MNE_COMPARE(m_fwd.src[1].nuse, 3972);

    MNE_VERIFY(Label::read(dataPath("subjects/sample/label/lh.V1.label"), m_v1));

    m_annot = FreeSurferAnnotationSet(dataPath("subjects/sample/label/lh.aparc.annot"), dataPath("subjects/sample/label/rh.aparc.annot"));
    const FreeSurferSurfaceSet white(dataPath("subjects/sample/surf/lh.white"), dataPath("subjects/sample/surf/rh.white"));
    std::vector<RowVector4i> rgbas;
    MNE_VERIFY(m_annot.toLabels(white, m_aparc, rgbas));
}

//=============================================================================================================

void TestMneLabelPython::labelSourceSelection_data()
{
    mne::test::add_column<std::string>("name");
    mne::test::add_column<int>("count");
    mne::test::add_column<int>("first");
    mne::test::add_column<int>("last");
    mne::test::add_column<int>("firstVertno");

    // label_src_vertno_sel: indices into the concatenated lh + rh source list.
    // For a right-hemisphere label they start after the 3956 left sources; the
    // old code offset them by the label's own vertex count (5404) instead.
    mne::test::new_row("lh.V1") << "lh.V1" << 70 << 2 << 1084 << 582;
    mne::test::new_row("superiortemporal-lh") << "superiortemporal-lh" << 138 << 1254 << 3446 << 54493;
    mne::test::new_row("superiortemporal-rh") << "superiortemporal-rh" << 149 << 5341 << 7491 << 59944;
}

//=============================================================================================================

void TestMneLabelPython::labelSourceSelection()
{
    MNE_FETCH(std::string, name);
    MNE_FETCH(int, count);
    MNE_FETCH(int, first);
    MNE_FETCH(int, last);
    MNE_FETCH(int, firstVertno);

    const Label l = label(name);
    MNE_VERIFY2(!l.empty(), name);

    std::vector<SourceIndex> sel;
    const std::vector<std::vector<VertexIndex>> vertno = m_fwd.src.label_src_vertno_sel(l, sel);

    MNE_COMPARE(static_cast<int>(sel.size()), count);
    MNE_COMPARE(sel.front().value(), first);
    MNE_COMPARE(sel.back().value(), last);
    MNE_COMPARE(static_cast<int>(vertno[l.hemi].size()), count);
    MNE_COMPARE(vertno[l.hemi].front().value(), firstVertno);
    MNE_COMPARE(static_cast<int>(vertno[1 - l.hemi].size()), 0);
}

//=============================================================================================================

void TestMneLabelPython::sourceSpaceReadsLabelVertices()
{
    const std::optional<VectorXi> v1 = SourceSpace::read_label(dataPath("subjects/sample/label/lh.V1.label"));
    MNE_VERIFY(v1);
    MNE_COMPARE(*v1, m_v1.vertices);

    mne::TemporaryDirectory dir;
    const auto rejects = [&dir](const char* name, const char* text) {
        const std::filesystem::path path = dir.file_path(name);
        std::ofstream(path) << text;
        return !SourceSpace::read_label(path);
    };
    MNE_VERIFY(rejects("no-hash.label", "label\n1\n3 0 0 0 0\n"));
    MNE_VERIFY(rejects("short.label", "#!ascii\n2\n3 0 0 0 0\n"));
    MNE_VERIFY(rejects("negative.label", "#!ascii\n-2\n"));
    MNE_VERIFY(rejects("letters.label", "#!ascii\n1\nx 0 0 0 0\n"));
    MNE_VERIFY(!SourceSpace::read_label(dir.file_path("missing.label")));
}

//=============================================================================================================

void TestMneLabelPython::pickRegions_matchesPython_data()
{
    mne::test::add_column<mne::StringList>("labels");
    mne::test::add_column<int>("nuseLh");
    mne::test::add_column<int>("nuseRh");
    mne::test::add_column<double>("gainAbsSum");
    mne::test::add_column<std::vector<double>>("firstRr");
    mne::test::add_column<std::vector<double>>("lastRr");

    // mne.forward.restrict_forward_to_label(fwd, labels)
    mne::test::new_row("lh only") << mne::StringList{"lh.V1"} << 70 << 0 << 495998.3601547581 << std::vector<double>{-0.01345682260649108, -0.056182629128693914, 0.08644477516463758} << std::vector<double>{-0.020675333420574378, -0.016903093316528395, 0.06243761194864744};
    mne::test::new_row("rh only") << mne::StringList{"superiortemporal-rh"} << 0 << 149 << 1250462.4633440091 << std::vector<double>{0.059981437077805566, -0.0063803256266439234, 0.06841191879069775} << std::vector<double>{0.03484627047157732, 0.04595065929692144, 0.02361936359956074};
    mne::test::new_row("both") << mne::StringList{"lh.V1", "superiortemporal-rh"} << 70 << 149 << 1746460.8234987673 << std::vector<double>{-0.01345682260649108, -0.056182629128693914, 0.08644477516463758} << std::vector<double>{0.03484627047157732, 0.04595065929692144, 0.02361936359956074};
}

//=============================================================================================================

void TestMneLabelPython::pickRegions_matchesPython()
{
    MNE_FETCH(mne::StringList, labels);
    MNE_FETCH(int, nuseLh);
    MNE_FETCH(int, nuseRh);
    MNE_FETCH(double, gainAbsSum);
    MNE_FETCH(std::vector<double>, firstRr);
    MNE_FETCH(std::vector<double>, lastRr);

    std::vector<Label> picked;
    for (const std::string& name : labels) {
        picked.push_back(label(name));
    }

    const Forward f = m_fwd.pick_regions(picked);
    const int nsrc = nuseLh + nuseRh;

    MNE_COMPARE(f.nsource, nsrc);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(f.sol.data.extent(1))), 3 * nsrc);
    MNE_COMPARE(f.sol.ncol, 3 * nsrc);
    MNE_COMPARE(static_cast<int>(f.source_rr.rows()), nsrc);
    // Free orientation: three normals per source, as in mne-python.
    MNE_COMPARE(static_cast<int>(f.source_nn.rows()), 3 * nsrc);

    MNE_COMPARE(f.src[0].nuse, nuseLh);
    MNE_COMPARE(f.src[1].nuse, nuseRh);
    MNE_COMPARE(f.src[0].inuse.sum(), nuseLh);
    MNE_COMPARE(f.src[1].inuse.sum(), nuseRh);
    for (int h = 0; h < 2; ++h) {
        for (const VertexIndex vertex : f.src[h].vertno) {
            MNE_COMPARE(f.src[h].inuse(vertex.value()), 1);
        }
    }

    // The gain matrix is float32 on disk, so the sums of the same elements
    // agree to summation order (~1e-12 relative); 1e-9 catches one column
    // taken from a neighbouring source.
    const double sum = Eigen::Map<const Eigen::MatrixXd>(f.sol.data.data_handle(), static_cast<Eigen::Index>(f.sol.data.extent(0)), static_cast<Eigen::Index>(f.sol.data.extent(1))).cwiseAbs().sum();
    MNE_VERIFY2(std::fabs(sum - gainAbsSum) < 1e-9 * gainAbsSum, std::format("gain abs sum {:.17g}, mne-python {:.17g}", sum, gainAbsSum));

    // Positions are float32, so compare at float precision.
    for (int c = 0; c < 3; ++c) {
        MNE_VERIFY(std::fabs(f.source_rr(0, c) - firstRr.at(c)) < 1e-7);
        MNE_VERIFY(std::fabs(f.source_rr(nsrc - 1, c) - lastRr.at(c)) < 1e-7);
    }
}

//=============================================================================================================

void TestMneLabelPython::sourcePositionsByLabel()
{
    const FreeSurferSurfaceSet white(dataPath("subjects/sample/surf/lh.white"), dataPath("subjects/sample/surf/rh.white"));

    MNE_VERIFY(m_fwd.getSourcePositionsByLabel({}, white).rows() == 0);
    MNE_VERIFY(m_fwd.getSourcePositionsByLabel({m_v1}, FreeSurferSurfaceSet()).rows() == 0);

    // One row per source of the label, taken from the given surface.
    const MatrixX3f pos = m_fwd.getSourcePositionsByLabel({m_v1, label("superiortemporal-rh")}, white);
    MNE_COMPARE(static_cast<int>(pos.rows()), 70 + 149);
    const Vector3f expected = white[0].rr().row(582).transpose() - white[0].offset();
    MNE_VERIFY((pos.row(0).transpose() - expected).norm() < 1e-6f);
}

//=============================================================================================================

void TestMneLabelPython::clusterForward_invariants()
{
    // Clustering every aparc region is slow, so restrict to two regions first.
    const Forward small = m_fwd.pick_regions({m_v1, label("superiortemporal-rh")});

    // sqeuclidean centroids are means (cityblock would give medians).
    MatrixXd D;
    const Forward c = small.cluster_forward_solution(m_annot, 40, D, Covariance(), Info(), "sqeuclidean");
    MNE_VERIFY(c.isClustered());

    int nClusters = 0;
    int nAssigned = 0;
    for (int h = 0; h < 2; ++h) {
        const ForwardClusterInfo& info = c.src.hemisphereAt(h)->cluster_info;
        nClusters += static_cast<int>(info.clusterVertnos.size());
        MNE_COMPARE(info.centroidVertno.size(), info.clusterVertnos.size());
        // A cluster's source stands on its centroid, a vertex; the id of its label is kept apart
        MNE_VERIFY(c.src[h].vertno == info.centroidVertno);
        MNE_COMPARE(info.clusterLabelIds.size(), info.clusterVertnos.size());
        for (int k = 0; k < std::ssize(info.clusterVertnos); ++k) {
            const auto cluster = static_cast<std::size_t>(k);
            nAssigned += static_cast<int>(info.clusterVertnos[cluster].size());
            // Every centroid is one of the region's own sources, a vertex of its cluster, inside the cluster's label
            MNE_VERIFY(std::ranges::contains(small.src[h].vertno, info.centroidVertno[cluster]));
            MNE_VERIFY(std::ranges::contains(info.clusterVertnos[cluster], info.centroidVertno[cluster]));
            MNE_COMPARE(m_annot[h].getLabelIds()(info.centroidVertno[cluster].value()), info.clusterLabelIds[cluster].value());
        }
    }

    // Each source lands in exactly one cluster, and no region holds more than
    // the requested cluster size on average.
    MNE_COMPARE(nAssigned, small.nsource);
    MNE_COMPARE(c.nsource, nClusters);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(c.sol.data.extent(1))), 3 * nClusters);
    MNE_VERIFY(nClusters >= (small.nsource + 39) / 40);

    // D averages the sources of each cluster: columns sum to one per
    // orientation, each source contributes to exactly one cluster.
    MNE_COMPARE(static_cast<int>(D.rows()), 3 * small.nsource);
    MNE_COMPARE(static_cast<int>(D.cols()), 3 * nClusters);
    MNE_VERIFY((D.colwise().sum().array() - 1.0).abs().maxCoeff() < 1e-12);
    MNE_VERIFY(((D.array() > 0).rowwise().count() == 1).all());

    // The clustered gain is the cluster average of the original gain columns.
    MNE_VERIFY((Eigen::Map<const Eigen::MatrixXd>(c.sol.data.data_handle(), static_cast<Eigen::Index>(c.sol.data.extent(0)), static_cast<Eigen::Index>(c.sol.data.extent(1))) - Eigen::Map<const Eigen::MatrixXd>(small.sol.data.data_handle(), static_cast<Eigen::Index>(small.sol.data.extent(0)), static_cast<Eigen::Index>(small.sol.data.extent(1))) * D).cwiseAbs().maxCoeff() < 1e-9 * Eigen::Map<const Eigen::MatrixXd>(small.sol.data.data_handle(), static_cast<Eigen::Index>(small.sol.data.extent(0)), static_cast<Eigen::Index>(small.sol.data.extent(1))).cwiseAbs().maxCoeff());

    // Surface orientation, as make_inverse_operator applies it, rotates every cluster into the
    // frame of its centroid's normal (it read past vertno before nuse followed the clustering).
    MNE_COMPARE(c.src[0].nuse + c.src[1].nuse, nClusters);
    Forward surf = c;
    surf.convert_to_surf_ori();
    MNE_COMPARE(static_cast<int>(surf.source_rr.rows()), nClusters);
    for (int h = 0, row = 0; h < 2; ++h) {
        const ForwardClusterInfo& info = c.src.hemisphereAt(h)->cluster_info;
        for (int k = 0; k < std::ssize(info.centroidVertno); ++k, ++row) {
            const int v = info.centroidVertno[static_cast<std::size_t>(k)].value();
            MNE_VERIFY((surf.source_rr.row(row) - small.src[h].rr.row(v)).norm() < 1e-6f);
            MNE_VERIFY(std::abs(surf.source_nn.row(3 * row + 2).dot(small.src[h].nn.row(v)) - 1.0f) < 1e-4f);
        }
    }

    // With a noise covariance the clusters are found on the whitened gain (MEG and EEG in
    // comparable units) but the centroids remain averages of the original gain.
    const Covariance cov = read_cov(dataPath("MEG/sample/sample_audvis-cov.fif")).value();
    const Evoked evoked = read_evoked(dataPath("MEG/sample/sample_audvis-ave.fif"), 0).value();
    MatrixXd Dw;
    const Forward cw = small.cluster_forward_solution(m_annot, 40, Dw, cov, evoked.info, "cityblock");
    MNE_VERIFY(cw.isClustered());
    MNE_COMPARE(static_cast<int>(Dw.rows()), 3 * small.nsource);
    MNE_VERIFY((Dw.colwise().sum().array() - 1.0).abs().maxCoeff() < 1e-12);
    MNE_VERIFY(((Dw.array() > 0).rowwise().count() == 1).all());
    MNE_VERIFY((Eigen::Map<const Eigen::MatrixXd>(cw.sol.data.data_handle(), static_cast<Eigen::Index>(cw.sol.data.extent(0)), static_cast<Eigen::Index>(cw.sol.data.extent(1))) - Eigen::Map<const Eigen::MatrixXd>(small.sol.data.data_handle(), static_cast<Eigen::Index>(small.sol.data.extent(0)), static_cast<Eigen::Index>(small.sol.data.extent(1))) * Dw).cwiseAbs().maxCoeff() < 1e-9 * Eigen::Map<const Eigen::MatrixXd>(small.sol.data.data_handle(), static_cast<Eigen::Index>(small.sol.data.extent(0)), static_cast<Eigen::Index>(small.sol.data.extent(1))).cwiseAbs().maxCoeff());

    // Fixed orientation is not supported and returns the input unchanged.
    Forward fixed = small;
    fixed.source_ori = FIFFV_MNE_FIXED_ORI;
    MatrixXd Df;
    ScopedLogCapture capture;
    MNE_VERIFY(!fixed.cluster_forward_solution(m_annot, 40, Df, Covariance(), Info()).isClustered());
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "Error: Fixed orientation not implemented yet!"), capture.dump().c_str());
}

//=============================================================================================================

void TestMneLabelPython::assembleKernel_label_data()
{
    mne::test::add_column<std::string>("method");
    mne::test::add_column<std::string>("name");

    mne::test::new_row("MNE lh") << "MNE" << "lh.V1";
    mne::test::new_row("dSPM lh") << "dSPM" << "lh.V1";
    mne::test::new_row("dSPM rh") << "dSPM" << "superiortemporal-rh";
    mne::test::new_row("sLORETA rh") << "sLORETA" << "superiortemporal-rh";
}

//=============================================================================================================

void TestMneLabelPython::assembleKernel_label()
{
    MNE_FETCH(std::string, method);
    MNE_FETCH(std::string, name);

    const std::string covPath = dataPath("MEG/sample/sample_audvis-cov.fif");
    const std::string avePath = dataPath("MEG/sample/sample_audvis-ave.fif");
    const Covariance cov = read_cov(covPath).value();
    const Evoked evoked = read_evoked(avePath, 0).value();

    // A restricted forward keeps the inverse small while leaving sources in
    // both hemispheres, so the rh offset is exercised.
    const Forward fwd = m_fwd.pick_regions({m_v1, label("superiortemporal-rh")});
    const InverseOperator inv = InverseOperator::make_inverse_operator(evoked.info, fwd, cov, 0.2f, 0.8f, false, true);
    const bool dSPM = method == "dSPM";
    const bool sLORETA = method == "sLORETA";
    InverseOperator prepared = inv.prepare_inverse_operator(evoked.nave, 1.0f / 9.0f, dSPM, sLORETA);

    MatrixXd kFull;
    Eigen::SparseMatrix<double> nnFull;
    std::vector<std::vector<VertexIndex>> vFull;
    MNE_VERIFY(prepared.assemble_kernel(Label(), method, false, kFull, nnFull, vFull));

    const Label l = label(name);
    MatrixXd kLabel;
    Eigen::SparseMatrix<double> nnLabel;
    std::vector<std::vector<VertexIndex>> vLabel;
    MNE_VERIFY(prepared.assemble_kernel(l, method, false, kLabel, nnLabel, vLabel));

    // The label kernel is the label's rows of the full kernel, the same rows
    // mne-python's _assemble_kernel selects with src_sel. It is computed by a
    // separate matrix product, so compare to rounding (FMA/SIMD differ by
    // platform), not bitwise.
    std::vector<SourceIndex> sel;
    prepared.src.label_src_vertno_sel(l, sel);
    MNE_COMPARE(static_cast<int>(kLabel.rows()), 3 * static_cast<int>(sel.size()));
    MNE_COMPARE(kLabel.cols(), kFull.cols());
    const int hemiOffset = l.hemi == 1 ? static_cast<int>(vFull[0].size()) : 0;
    MNE_COMPARE(static_cast<int>(vLabel[l.hemi].size()), static_cast<int>(sel.size()));
    for (int i = 0; i < std::ssize(sel); ++i) {
        const int source = sel[static_cast<std::size_t>(i)].value();
        const MatrixXd rowsFull = kFull.block(3 * source, 0, 3, kFull.cols());
        MNE_VERIFY2((kLabel.block(3 * i, 0, 3, kLabel.cols()) - rowsFull).norm() <= 1e-10 * rowsFull.norm(),
                    std::format("label source {}", i));
        MNE_VERIFY(vLabel[l.hemi][static_cast<std::size_t>(i)] == vFull[l.hemi][static_cast<std::size_t>(source - hemiOffset)]);
    }

    if (method == "MNE") {
        MNE_COMPARE(static_cast<int>(nnLabel.rows()), 0);

        // The resolution matrix K G of a loose inverse: K and G in surface coordinates. mne-python
        // make_inverse_resolution_matrix(fwd, inv, "MNE", 1/9) on make_inverse_operator(..., loose=0.2, depth=0.8)
        // returns its Cartesian kernel times the surface gain; trace and Frobenius norm of the consistent product do
        // not depend on the per-source basis: trace 43.488585536748346, norm 7.8792209245077.
        prepared.getKernel() = kFull;
        const MatrixXd R = ResolutionMatrix::compute(fwd, prepared, evoked.info);
        MNE_COMPARE(R.rows(), kFull.rows());
        MNE_COMPARE(R.cols(), static_cast<Eigen::Index>(fwd.sol.data.extent(1)));
        // Only the inverse's 364 good channels of the 366-row forward enter K G.
        MNE_COMPARE(static_cast<int>(prepared.eigen_fields.col_names.size()), 364);
        Forward surfFwd = fwd;
        surfFwd.convert_to_surf_ori();
        MatrixXd G(364, static_cast<Eigen::Index>(fwd.sol.data.extent(1)));
        for (int c = 0; c < 364; ++c)
            G.row(c) = Eigen::Map<const Eigen::MatrixXd>(surfFwd.sol.data.data_handle(), static_cast<Eigen::Index>(surfFwd.sol.data.extent(0)), static_cast<Eigen::Index>(surfFwd.sol.data.extent(1))).row(mne::channel_index(surfFwd.sol.row_names, prepared.eigen_fields.col_names[c]));
        MNE_VERIFY((R - kFull * G).norm() <= 1e-12 * R.norm());
        MNE_VERIFY2(std::abs(R.trace() - 43.488585536748346) <= 1e-5 * 43.488585536748346, std::format("{:.17g}", R.trace()));
        MNE_VERIFY2(std::abs(R.norm() - 7.8792209245077) <= 1e-5 * 7.8792209245077, std::format("{:.17g}", R.norm()));

        ScopedLogCapture capture;
        MNE_VERIFY(ResolutionMatrix::compute(fwd, inv, evoked.info).size() == 0);
        MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "Inverse kernel is empty"), capture.dump().c_str());
        capture.clear();
        MNE_VERIFY(ResolutionMatrix::compute(Forward(), prepared, evoked.info).size() == 0);
        MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "[ResolutionMatrix::compute] Forward solution is empty."), capture.dump().c_str());
        const Forward noMeg = fwd.pick_channels({}, StringList(fwd.sol.row_names.begin() + 0, fwd.sol.row_names.begin() + 0 + 306));
        capture.clear();
        MNE_VERIFY(ResolutionMatrix::compute(noMeg, prepared, evoked.info).size() == 0);
        MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, std::regex("Channel MEG \\d+ is not in the forward solution")), capture.dump().c_str());
    } else {
        MNE_COMPARE(static_cast<int>(nnLabel.rows()), static_cast<int>(sel.size()));
        MNE_COMPARE(static_cast<int>(nnLabel.cols()), static_cast<int>(sel.size()));
        for (int i = 0; i < std::ssize(sel); ++i) {
            MNE_COMPARE(nnLabel.coeff(i, i), nnFull.coeff(sel[static_cast<std::size_t>(i)].value(), sel[static_cast<std::size_t>(i)].value()));
            MNE_VERIFY(nnLabel.coeff(i, i) > 0.0);
        }
    }
}

//=============================================================================================================

void TestMneLabelPython::clusterKernel_invariants()
{
    const std::string covPath = dataPath("MEG/sample/sample_audvis-cov.fif");
    const Covariance cov = read_cov(covPath).value();
    const Evoked evoked = read_evoked(dataPath("MEG/sample/sample_audvis-ave.fif"), 0).value();

    const Forward fwd = m_fwd.pick_regions({m_v1, label("superiortemporal-rh")});
    InverseOperator inv = InverseOperator::make_inverse_operator(evoked.info, fwd, cov, 0.2f, 0.8f, false, true)
                              .prepare_inverse_operator(evoked.nave, 1.0f / 9.0f, false);
    MatrixXd K;
    Eigen::SparseMatrix<double> nn;
    std::vector<std::vector<VertexIndex>> v;
    MNE_VERIFY(inv.assemble_kernel(Label(), "MNE", false, K, nn, v));

    MatrixXd D;
    const MatrixXd clusteredMT = inv.cluster_kernel(m_annot, 40, D, "sqeuclidean");

    MNE_COMPARE(static_cast<int>(D.rows()), static_cast<int>(K.rows()));
    MNE_COMPARE(clusteredMT.cols(), D.cols());
    MNE_COMPARE(clusteredMT.rows(), K.cols());
    MNE_VERIFY((D.colwise().sum().array() - 1.0).abs().maxCoeff() < 1e-12);
    MNE_VERIFY(((D.array() > 0).rowwise().count() == 1).all());
    // Cluster centroids are the means of the clustered kernel rows.
    MNE_VERIFY((clusteredMT - K.transpose() * D).cwiseAbs().maxCoeff() < 1e-9 * K.cwiseAbs().maxCoeff());
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestMneLabelPython, MNE_TEST_DATA(labelSourceSelection), MNE_TEST_DATA(pickRegions_matchesPython), MNE_TEST(sourcePositionsByLabel), MNE_TEST(sourceSpaceReadsLabelVertices), MNE_TEST(clusterForward_invariants), MNE_TEST_DATA(assembleKernel_label), MNE_TEST(clusterKernel_invariants))
