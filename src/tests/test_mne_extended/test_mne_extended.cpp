//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2010-2026 MNE-CPP Authors
 *
 * @file     test_mne_extended.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @brief    Comprehensive tests for the MNE-C classes of mne_fwd and mne_inv and the data model of mne_core: EpochData,
 *        Epochs, ForwardClusterInfo, SourceSpaces, Forward.
 */
#include "../common/mne_test.h"
#include <memory>

#include <mne/base/byte_stream.h>
#include <mne/base/log.h>
#include "../common/fiff_edit.h"
#include "../common/scoped_log_capture.h"
#include <mne/fwd/forward.h>
#include <mne/fwd/source_space/source_spaces.h>
#include <mne/fwd/source_space/source_space_hemisphere.h>
#include <mne/fwd/forward_cluster_info.h>
#include <mne/core/epochs.h>
#include <mne/fs/label.h>
#include <mne/io/io.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>

#include <filesystem>
#include <format>
#include <vector>
#include <string>
#include <cmath>
#include <utility>
#include <map>

using namespace mne;
using namespace Eigen;

namespace
{

// Edge length of the test tetrahedron (m)
constexpr float kEdge = 0.01f;

// A closed tetrahedron with the corners O, A = (a,0,0), B = (0,a,0), C = (0,0,a) as a source space with every
// vertex in use; the triangles are oriented outwards.
SourceSpaceHemisphere tetrahedron(int id)
{
    SourceSpaceHemisphere h;
    h.type = FIFFV_MNE_SPACE_SURFACE;
    h.id = id;
    h.coord_frame = FIFFV_COORD_MRI;
    h.np = 4;
    h.rr.resize(4, 3);
    h.rr << 0, 0, 0, kEdge, 0, 0, 0, kEdge, 0, 0, 0, kEdge;
    h.nn = h.rr.rowwise() - h.rr.colwise().mean();
    h.nn.rowwise().normalize();
    h.ntri = 4;
    h.itris.resize(4, 3);
    h.itris << 0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3;
    h.nuse = 4;
    h.inuse = VectorXi::Ones(4);
    h.vertno = index_range<VertexIndex>(4);
    return h;
}

// Writes the hemispheres as a source space file
std::filesystem::path writeSourceSpaces(const mne::TemporaryDirectory& dir, const std::string& name, const std::vector<SourceSpaceHemisphere>& hemis)
{
    SourceSpaces spaces;
    for (const SourceSpaceHemisphere& h : hemis) {
        spaces.append(h);
    }
    const std::filesystem::path path = dir.file_path(name);
    return spaces.write(path) ? path : std::filesystem::path();
}

} // namespace

class TestMneExtended
{
private:
    std::string dataPath() const
    {
        return mne::utf8_from_path(mne::executable_dir()) +
            "/../resources/data/mne-cpp-test-data/";
    }

public:
    //=========================================================================
    // EpochData
    //=========================================================================
    void epochData_defaultCtor()
    {
        EpochData e;
        MNE_COMPARE(static_cast<Eigen::Index>(e.data.extent(0)), 0);
        MNE_COMPARE(static_cast<Eigen::Index>(e.data.extent(1)), 0);
        MNE_COMPARE(e.event, -1);
        MNE_COMPARE(e.tmin, -1.0);
        MNE_COMPARE(e.tmax, -1.0);
        MNE_COMPARE(e.bReject, false);
    }

    void epochData_copyCtor()
    {
        EpochData e;
        const MatrixXd random = MatrixXd::Random(3, 100);
        e.data = mne::to_matrix(mne::MatrixView<const double>(random.data(), 3, 100));
        e.event = 1;
        e.tmin = -0.2f;
        e.tmax = 0.5f;
        e.bReject = true;

        EpochData copy(e);
        MNE_VERIFY(copy == e);
        MNE_VERIFY(mne::is_approx(copy.data, e.data, 1e-12));
        MNE_COMPARE(copy.bReject, true);
    }

    void epochData_applyBaseline()
    {
        EpochData e;
        // 2 channels, 10 time points
        e.data = mne::filled_matrix<double>(2, 10, 5.0);
        e.tmin = 0.0f;
        e.tmax = 0.9f;

        // baseline from 0s to 0.4s => samples 0..4
        std::pair<float, float> baseline(0.0f, 0.4f);
        e.applyBaselineCorrection(baseline);

        // After baseline correction, mean of baseline segment should be subtracted
        // Original was all 5s, mean is 5, so result should be ~0
        for (int ch = 0; ch < 2; ++ch) {
            for (int s = 0; s < 10; ++s) {
                MNE_VERIFY(std::abs((e.data[ch, s])) < 1e-10);
            }
        }
    }

    void epochData_pickChannels()
    {
        EpochData e;
        const MatrixXd random = MatrixXd::Random(5, 20);
        e.data = mne::to_matrix(mne::MatrixView<const double>(random.data(), 5, 20));
        e.event = 2;
        e.tmin = -0.1f;
        e.tmax = 0.3f;

        std::vector<int> sel(2);
        sel = {1, 3};
        e.pick_channels(sel);

        MNE_COMPARE(static_cast<Eigen::Index>(e.data.extent(0)), (Eigen::Index)2);
        MNE_COMPARE(static_cast<Eigen::Index>(e.data.extent(1)), (Eigen::Index)20);
    }

    void epochData_equality()
    {
        EpochData a, b;
        a.data = mne::filled_matrix<double>(2, 5, 1.0);
        a.event = 1;
        a.tmin = 0.0f;
        a.tmax = 0.5f;
        a.bReject = false;

        b = a;           // shallow copy
        b.data = a.data; // same data
        MNE_VERIFY(a == b);

        b.event = 2;
        MNE_VERIFY(!(a == b));
    }

    //=========================================================================
    // Epochs
    //=========================================================================
    void epochDataList_defaultCtor()
    {
        Epochs list;
        MNE_COMPARE(list.size(), 0);
    }

    void epochDataList_applyBaselineCorrection()
    {
        Epochs list;
        for (int i = 0; i < 3; ++i) {
            auto ep = std::make_shared<EpochData>();
            ep->data = mne::filled_matrix<double>(2, 10, (i + 1.0));
            ep->tmin = 0.0f;
            ep->tmax = 0.9f;
            ep->event = 1;
            ep->bReject = false;
            list.push_back(ep);
        }

        std::pair<float, float> baseline(0.0f, 0.4f);
        list.applyBaselineCorrection(baseline);

        // All epochs should now be zero-mean in baseline window
        for (const auto& ep : list) {
            for (int ch = 0; ch < static_cast<Eigen::Index>(ep->data.extent(0)); ++ch) {
                for (int s = 0; s < static_cast<Eigen::Index>(ep->data.extent(1)); ++s) {
                    MNE_VERIFY(std::abs((ep->data[ch, s])) < 1e-10);
                }
            }
        }
    }

    void epochDataList_dropRejected()
    {
        Epochs list;
        for (int i = 0; i < 5; ++i) {
            auto ep = std::make_shared<EpochData>();
            const MatrixXd random = MatrixXd::Random(2, 10);
            ep->data = mne::to_matrix(mne::MatrixView<const double>(random.data(), 2, 10));
            ep->event = 1;
            ep->tmin = 0.0f;
            ep->tmax = 0.5f;
            ep->bReject = (i % 2 == 0); // reject even indices
            list.push_back(ep);
        }

        MNE_COMPARE(list.size(), 5);
        list.dropRejected();
        MNE_COMPARE(list.size(), 2); // indices 1 and 3 survive
    }

    void epochDataList_pickChannels()
    {
        Epochs list;
        for (int i = 0; i < 3; ++i) {
            auto ep = std::make_shared<EpochData>();
            const MatrixXd random = MatrixXd::Random(5, 10);
            ep->data = mne::to_matrix(mne::MatrixView<const double>(random.data(), 5, 10));
            ep->event = 1;
            ep->tmin = 0.0f;
            ep->tmax = 0.5f;
            ep->bReject = false;
            list.push_back(ep);
        }

        std::vector<int> sel(2);
        sel = {0, 4};
        list.pick_channels(sel);

        for (const auto& ep : list) {
            MNE_COMPARE(static_cast<Eigen::Index>(ep->data.extent(0)), (Eigen::Index)2);
        }
    }

    void epochDataList_checkForArtifact()
    {
        // Create a synthetic Info with one MEG channel
        Info info;
        ChannelInfo ch;
        ch.ch_name = "MEG 0001";
        ch.kind = FIFFV_MEG_CH;
        ch.chpos.coil_type = FIFFV_COIL_VV_MAG_T3;
        ch.unit = FIFF_UNIT_T;
        info.chs.push_back(ch);
        info.ch_names.push_back("MEG 0001");
        info.nchan = 1;

        // Data well within threshold (peak-to-peak = 0 since all values the same)
        MatrixXd dataOk = MatrixXd::Ones(1, 100) * 1e-13;
        std::map<std::string, double> mapReject;
        mapReject["mag"] = 5e-12;

        bool hasArtifact = Epochs::checkForArtifact(mne::MatrixView<const double>(dataOk.data(), static_cast<std::size_t>(dataOk.rows()), static_cast<std::size_t>(dataOk.cols())), info, mapReject);
        MNE_COMPARE(hasArtifact, false);

        // Data exceeding threshold (peak-to-peak = 2e-10 >> 5e-12)
        MatrixXd dataBad = MatrixXd::Zero(1, 100);
        dataBad(0, 0) = -1e-10;
        dataBad(0, 99) = 1e-10;
        hasArtifact = Epochs::checkForArtifact(mne::MatrixView<const double>(dataBad.data(), static_cast<std::size_t>(dataBad.rows()), static_cast<std::size_t>(dataBad.cols())), info, mapReject);
        MNE_COMPARE(hasArtifact, true);

        // A limit for gradiometers only leaves the magnetometer unchecked, like mne.Epochs(reject=dict(grad=...))
        ScopedLogCapture capture;
        MNE_COMPARE(Epochs::checkForArtifact(mne::MatrixView<const double>(dataBad.data(), static_cast<std::size_t>(dataBad.rows()), static_cast<std::size_t>(dataBad.cols())), info, {{"grad", 5e-12}}), false);
        MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "No channels found"), capture.dump().c_str());
    }

    void epochDataList_average()
    {
        // Create synthetic epochs and average
        Info info;
        ChannelInfo ch;
        ch.ch_name = "MEG 0001";
        ch.kind = FIFFV_MEG_CH;
        ch.chpos.coil_type = FIFFV_COIL_VV_MAG_T3;
        ch.unit = FIFF_UNIT_T;
        info.chs.push_back(ch);
        info.ch_names.push_back("MEG 0001");
        info.nchan = 1;
        info.sfreq = 100.0;

        Epochs list;
        for (int i = 0; i < 4; ++i) {
            auto ep = std::make_shared<EpochData>();
            ep->data = mne::filled_matrix<double>(1, 50, (i + 1.0));
            ep->event = 1;
            ep->tmin = 0.0f;
            ep->tmax = 0.49f;
            ep->bReject = false;
            list.push_back(ep);
        }

        Evoked avg = list.average(info, 0, 49);
        // Average of 1,2,3,4 = 2.5
        MNE_COMPARE(static_cast<Eigen::Index>(avg.data.extent(0)), (Eigen::Index)1);
        MNE_COMPARE(static_cast<Eigen::Index>(avg.data.extent(1)), (Eigen::Index)50);
        MNE_VERIFY(std::abs((avg.data[0, 0]) - 2.5) < 1e-10);
    }

    //=========================================================================
    // ForwardClusterInfo
    //=========================================================================
    void clusterInfo_defaultAndEmpty()
    {
        ForwardClusterInfo ci;
        MNE_VERIFY(ci.empty());
        MNE_COMPARE(ci.numClust(), 0);
    }

    void clusterInfo_addAndClear()
    {
        ForwardClusterInfo ci;
        ci.clusterLabelNames.push_back("label1");
        ci.clusterLabelIds.emplace_back(1);
        ci.centroidVertno.emplace_back(42);
        ci.centroidSource_rr.push_back(Vector3f(0.1f, 0.2f, 0.3f));
        const std::vector<VertexIndex> verts = make_indices<VertexIndex>(std::vector<int>{10, 20, 30});
        ci.clusterVertnos.push_back(verts);
        MatrixX3f rr(3, 3);
        rr.setRandom();
        ci.clusterSource_rr.push_back(rr);
        VectorXd dist(3);
        dist << 0.01, 0.02, 0.03;
        ci.clusterDistances.push_back(dist);

        MNE_VERIFY(!ci.empty());
        MNE_COMPARE(ci.numClust(), 1);

        ci.clear();
        MNE_VERIFY(ci.empty());
        MNE_COMPARE(ci.numClust(), 0);
    }

    void clusterInfo_equality()
    {
        ForwardClusterInfo a, b;

        // Add matching data
        a.clusterLabelNames.push_back("L1");
        a.clusterLabelIds.emplace_back(1);
        a.centroidVertno.emplace_back(10);
        a.centroidSource_rr.push_back(Vector3f(1.0f, 2.0f, 3.0f));
        const std::vector<VertexIndex> verts = make_indices<VertexIndex>(std::vector<int>{10, 20});
        a.clusterVertnos.push_back(verts);
        MatrixX3f rr(2, 3);
        rr << 1, 2, 3, 4, 5, 6;
        a.clusterSource_rr.push_back(rr);
        VectorXd dist(2);
        dist << 0.1, 0.2;
        a.clusterDistances.push_back(dist);

        b = a;
        MNE_VERIFY(a == b);
    }

    void clusterInfo_writeToFile()
    {
        ForwardClusterInfo ci;
        ci.clusterLabelNames.push_back("TestLabel");
        ci.clusterLabelIds.emplace_back(42);
        ci.centroidVertno.emplace_back(7);
        ci.centroidSource_rr.push_back(Vector3f(0.01f, 0.02f, 0.03f));
        const std::vector<VertexIndex> verts = make_indices<VertexIndex>(std::vector<int>{7, 8});
        ci.clusterVertnos.push_back(verts);
        MatrixX3f rr(2, 3);
        rr << 0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f;
        ci.clusterSource_rr.push_back(rr);
        VectorXd dist(2);
        dist << 0.001, 0.002;
        ci.clusterDistances.push_back(dist);

        mne::TemporaryDirectory tmpDir;
        MNE_VERIFY(tmpDir.is_valid());
        const std::filesystem::path filePath = tmpDir.file_path("cluster_info.txt");
        MNE_VERIFY(ci.write(filePath));

        const auto written = mne::read_text_file(filePath);
        MNE_VERIFY(written.has_value());
        MNE_COMPARE(*written, std::string("MNE Cluster Info\n"
                                          "\nLabel : TestLabel\nLabel ID : 42\nCentroid Vertno : 7\n"
                                          "Centroid rr : 0.01, 0.02, 0.03\nVertnos :\n7, 8, \n"
                                          "Distances :\n0.001, 0.002, \nrr :\n0.01, 0.02, 0.03\n0.04, 0.05, 0.06\n\n"));
        const auto centroids = mne::read_text_file(tmpDir.file_path("centroids_cluster_info.txt"));
        MNE_VERIFY(centroids.has_value());
        MNE_COMPARE(*centroids, std::string("7, "));

        MNE_VERIFY(!ci.write(tmpDir.file_path("missing/cluster_info.txt")));
    }

    //=========================================================================
    // SourceSpaces
    //=========================================================================
    void sourceSpace_defaultCtor()
    {
        SourceSpaces ss;
        MNE_VERIFY(ss.empty());
    }

    void sourceSpace_copyCtor()
    {
        SourceSpaces ss;
        SourceSpaces copy(ss);
        MNE_VERIFY(copy.empty());
    }

    void sourceSpace_clear()
    {
        SourceSpaces ss;
        ss.clear();
        MNE_VERIFY(ss.empty());
    }

    //=========================================================================
    // Forward
    //=========================================================================
    void forwardSolution_defaultCtor()
    {
        Forward fwd;
        MNE_VERIFY(fwd.empty());
        // Note: isClustered() crashes on empty forward solution (accesses empty source space)
    }

    void forwardSolution_clear()
    {
        Forward fwd;
        fwd.clear();
        MNE_VERIFY(fwd.empty());
    }

    void forwardSolution_tripletSelection()
    {
        Forward fwd;
        VectorXi sel(3);
        sel << 0, 1, 2;
        VectorXi tri = fwd.tripletSelection(sel);
        // Should produce [0,1,2, 3,4,5, 6,7,8]
        MNE_COMPARE(tri.size(), (Eigen::Index)9);
        MNE_COMPARE(tri(0), 0);
        MNE_COMPARE(tri(1), 1);
        MNE_COMPARE(tri(2), 2);
        MNE_COMPARE(tri(3), 3);
        MNE_COMPARE(tri(4), 4);
        MNE_COMPARE(tri(5), 5);
        MNE_COMPARE(tri(6), 6);
        MNE_COMPARE(tri(7), 7);
        MNE_COMPARE(tri(8), 8);
    }

    void forwardSolution_readFromFile()
    {
        std::string fwdFile = dataPath() + "Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(fwdFile))) {
            MNE_SKIP("Forward solution file not available");
        }

        MNE_VERIFY(!Forward(fwdFile).empty());
    }

    //=========================================================================
    // SourceSpaceHemisphere and SourceSpaces on a tetrahedron
    //=========================================================================
    void hemisphere_copyAssign()
    {
        SourceSpaceHemisphere original = tetrahedron(FIFFV_MNE_SURF_LEFT_HEMI);
        MNE_VERIFY(original.complete_source_space_info());
        original.pinfo = {VectorXi::LinSpaced(2, 0, 1), VectorXi::Constant(1, 3)};
        original.patch_inds = VectorXi::LinSpaced(4, 0, 3);

        SourceSpaceHemisphere copy;
        copy = original;
        MNE_VERIFY(copy == original);
        MNE_VERIFY(copy.tri_area.isApprox(original.tri_area));

        // A deep copy: changing it leaves the original alone
        copy.rr(1, 0) = 1.0f;
        copy.pinfo[0](0) = 7;
        MNE_VERIFY(!(copy == original));
        MNE_COMPARE(original.rr(1, 0), kEdge);
        MNE_COMPARE(original.pinfo[0](0), 0);

        // Self-assignment keeps the object
        SourceSpaceHemisphere& alias = copy;
        copy = alias;
        MNE_COMPARE(copy.rr(1, 0), 1.0f);
        MNE_COMPARE(copy.np, 4);
    }

    void sourceSpaces_readTetrahedron()
    {
        mne::TemporaryDirectory dir;
        SourceSpaceHemisphere lh = tetrahedron(FIFFV_MNE_SURF_LEFT_HEMI);
        const auto path = writeSourceSpaces(dir, "tetra-src.fif", {lh});
        MNE_VERIFY(!path.empty());

        // Without the source space type the space is a surface, as in MNE-Python
        const std::filesystem::path untyped = dir.file_path("untyped-src.fif");
        MNE_VERIFY(copyFiffWithout(path, untyped, [](int, int kind) { return kind == FIFF_MNE_SOURCE_SPACE_TYPE; }));
        for (const auto& file : {path, untyped}) {
            const auto spaces = SourceSpaces::read(file);
            MNE_VERIFY(spaces);
            MNE_COMPARE(spaces->size(), std::size_t(1));
            const SourceSpaceHemisphere* h = spaces->hemisphereAt(0);
            MNE_VERIFY(h);
            MNE_COMPARE(h->type, FIFFV_MNE_SPACE_SURFACE);
            MNE_COMPARE(h->id, FIFFV_MNE_SURF_LEFT_HEMI);
            MNE_VERIFY(h->rr.isApprox(lh.rr));
            MNE_VERIFY(h->itris == lh.itris);
            MNE_VERIFY(h->vertno == lh.vertno);

            // Analytic triangle geometry: three right triangles with the area a^2/2 on the coordinate planes,
            // one equilateral face with the area sqrt(3)/2 a^2 and the normal (1,1,1)/sqrt(3)
            const double a2 = static_cast<double>(kEdge) * static_cast<double>(kEdge);
            MNE_VERIFY((h->tri_area - Vector4d(a2 / 2, a2 / 2, a2 / 2, std::sqrt(3.0) / 2 * a2)).cwiseAbs().maxCoeff() < 1e-12);
            MNE_VERIFY(h->tri_nn.row(0).isApprox(RowVector3d(0, 0, -1), 1e-6));
            MNE_VERIFY(h->tri_nn.row(1).isApprox(RowVector3d(0, -1, 0), 1e-6));
            MNE_VERIFY(h->tri_nn.row(2).isApprox(RowVector3d(-1, 0, 0), 1e-6));
            MNE_VERIFY(h->tri_nn.row(3).isApprox(RowVector3d::Constant(1.0 / std::sqrt(3.0)), 1e-6));
            MNE_VERIFY(h->tri_cent.row(3).isApprox(RowVector3d(1, 1, 1) * static_cast<double>(kEdge) / 3.0, 1e-6));
        }
    }

    void sourceSpaces_readRejects()
    {
        mne::TemporaryDirectory dir;
        const auto valid = writeSourceSpaces(dir, "tetra-src.fif", {tetrahedron(FIFFV_MNE_SURF_LEFT_HEMI)});
        MNE_VERIFY(!valid.empty());

        // Each required tag left out gives a format error that names it
        const std::vector<std::pair<int, const char*>> required{{FIFF_MNE_SOURCE_SPACE_NPOINTS, "has no vertex count"},
                                                                {FIFF_MNE_COORD_FRAME, "has no coordinate frame"},
                                                                {FIFF_MNE_SOURCE_SPACE_POINTS, "has no vertices"},
                                                                {FIFF_MNE_SOURCE_SPACE_NORMALS, "has no vertex normals"},
                                                                {FIFF_MNE_SOURCE_SPACE_TRIANGLES, "has no triangles"},
                                                                {FIFF_MNE_SOURCE_SPACE_SELECTION, "has no source selection"}};
        for (const auto& [kind, message] : required) {
            const std::filesystem::path broken = dir.file_path(std::format("missing-{}-src.fif", kind));
            MNE_VERIFY(copyFiffWithout(valid, broken, [kind](int block, int tag) { return block == FIFFB_MNE_SOURCE_SPACE && tag == kind; }));
            const auto spaces = SourceSpaces::read(broken);
            MNE_VERIFY(!spaces);
            MNE_VERIFY(spaces.error().code == ErrorCode::Format);
            MNE_VERIFY2(std::string(spaces.error().what()).find(message) != std::string::npos, spaces.error().what());
        }

        // Counts that do not fit the arrays
        const auto mismatch = [&dir](const std::string& name, const std::function<void(SourceSpaceHemisphere&)>& edit) {
            SourceSpaceHemisphere h = tetrahedron(FIFFV_MNE_SURF_LEFT_HEMI);
            edit(h);
            const auto spaces = SourceSpaces::read(writeSourceSpaces(dir, name, {h}));
            return spaces ? std::string() : std::string(spaces.error().what());
        };
        MNE_VERIFY(mismatch("np.fif", [](SourceSpaceHemisphere& h) { h.np = 5; }).find("vertex count that does not match its vertices") != std::string::npos);
        MNE_VERIFY(mismatch("nn.fif", [](SourceSpaceHemisphere& h) { h.nn.conservativeResize(3, 3); }).find("normal count that does not match") != std::string::npos);
        MNE_VERIFY(mismatch("ntri.fif", [](SourceSpaceHemisphere& h) { h.ntri = 3; }).find("triangle count that does not match") != std::string::npos);
        MNE_VERIFY(mismatch("inuse.fif", [](SourceSpaceHemisphere& h) { h.inuse = VectorXi::Ones(3); }).find("selection that does not match") != std::string::npos);

        // A file without source spaces, one that cannot be opened and one that cannot be written
        const std::filesystem::path empty = dir.file_path("empty.fif");
        MNE_VERIFY(copyFiffWithout(valid, empty, {}, [](int block) { return block == FIFFB_MNE_SOURCE_SPACE; }));
        const auto none = SourceSpaces::read(empty);
        MNE_VERIFY(!none && none.error().code == ErrorCode::NotFound);
        FIFFStream missing(std::filesystem::path(dir.file_path("missing-src.fif")));
        const auto unopened = SourceSpaces::read(missing);
        MNE_VERIFY(!unopened && unopened.error().code == ErrorCode::Io);
        SourceSpaces spaces;
        spaces.append(tetrahedron(FIFFV_MNE_SURF_LEFT_HEMI));
        const auto written = spaces.write(dir.file_path("no/such/dir-src.fif"));
        MNE_VERIFY(!written && written.error().code == ErrorCode::Io);

        // A source space of unknown type is written with a warning
        SourceSpaceHemisphere odd = tetrahedron(FIFFV_MNE_SURF_LEFT_HEMI);
        odd.type = 7;
        ScopedLogCapture capture;
        MNE_VERIFY(!writeSourceSpaces(dir, "odd-src.fif", {odd}).empty());
        MNE_VERIFY(capture.contains(Log::Level::Warning, "Unknown source space type (7)"));
    }

    void sourceSpaces_indexingAndTransform()
    {
        SourceSpaces spaces;
        spaces.append(tetrahedron(FIFFV_MNE_SURF_LEFT_HEMI));
        spaces.append(tetrahedron(FIFFV_MNE_SURF_RIGHT_HEMI));
        const SourceSpaces& constSpaces = spaces;

        // By hemisphere name; anything else falls back to the left hemisphere with a warning
        ScopedLogCapture capture;
        MNE_COMPARE(spaces["lh"].id, FIFFV_MNE_SURF_LEFT_HEMI);
        MNE_COMPARE(spaces["rh"].id, FIFFV_MNE_SURF_RIGHT_HEMI);
        MNE_COMPARE(constSpaces["lh"].id, FIFFV_MNE_SURF_LEFT_HEMI);
        MNE_COMPARE(constSpaces["rh"].id, FIFFV_MNE_SURF_RIGHT_HEMI);
        MNE_COMPARE(spaces["both"].id, FIFFV_MNE_SURF_LEFT_HEMI);
        MNE_COMPARE(constSpaces["both"].id, FIFFV_MNE_SURF_LEFT_HEMI);
        MNE_COMPARE(capture.count(Log::Level::Warning, "Identifier is not 'lh' or 'rh'"), 2);

        // By index; an index past the end, or a negative one, gives the last space with a warning
        MNE_COMPARE(spaces[0].id, FIFFV_MNE_SURF_LEFT_HEMI);
        MNE_COMPARE(spaces[5].id, FIFFV_MNE_SURF_RIGHT_HEMI);
        MNE_COMPARE(constSpaces[5].id, FIFFV_MNE_SURF_RIGHT_HEMI);
        MNE_COMPARE(spaces[-1].id, FIFFV_MNE_SURF_RIGHT_HEMI);
        MNE_COMPARE(constSpaces[-1].id, FIFFV_MNE_SURF_RIGHT_HEMI);
        MNE_COMPARE(capture.count(Log::Level::Warning, "Index out of bound"), 4);
        MNE_COMPARE(spaces.at(1).get(), static_cast<SourceSpace*>(spaces.hemisphereAt(1)));
        MNE_COMPARE(constSpaces.at(0).get(), static_cast<const SourceSpace*>(constSpaces.hemisphereAt(0)));
        MNE_VERIFY(!spaces.hemisphereAt(2) && !constSpaces.hemisphereAt(-1));

        // A label of neither hemisphere selects nothing
        Label label;
        label.hemi = 2;
        label.vertices = VectorXi::LinSpaced(4, 0, 3);
        std::vector<SourceIndex> sel;
        const auto vertno = spaces.label_src_vertno_sel(label, sel);
        MNE_COMPARE(vertno.size(), std::size_t(2));
        MNE_VERIFY(vertno[0].size() == 0 && vertno[1].size() == 0);
        MNE_VERIFY(capture.contains(Log::Level::Warning, "Unknown hemisphere type"));

        // MRI -> head by a translation of (10, 20, 30) mm; the same transform maps back, inverted
        mne::Transform mriHead(FIFFV_COORD_MRI, FIFFV_COORD_HEAD, mne::make_transform<float>({1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.01f, 0.02f, 0.03f}));
        const SourceSpaceHemisphere::PointsT rr = spaces.hemisphereAt(1)->rr;
        MNE_VERIFY(spaces.transform_source_space_to(FIFFV_COORD_HEAD, mriHead));
        MNE_VERIFY(spaces.hemisphereAt(1)->rr.isApprox(rr.rowwise() + RowVector3f(0.01f, 0.02f, 0.03f)));
        MNE_COMPARE(spaces.hemisphereAt(1)->coord_frame, FIFFV_COORD_HEAD);
        MNE_VERIFY(spaces.transform_source_space_to(FIFFV_COORD_MRI, mriHead));
        MNE_VERIFY((spaces.hemisphereAt(1)->rr - rr).cwiseAbs().maxCoeff() < 1e-7f);

        // A transform between other frames is refused
        mne::Transform devHead = mne::Transform::identity(FIFFV_COORD_DEVICE, FIFFV_COORD_HEAD);
        MNE_VERIFY(!spaces.transform_source_space_to(FIFFV_COORD_HEAD, devHead));
        MNE_VERIFY(capture.contains(Log::Level::Warning, "Cannot transform the source space using this coordinate transformation"));
        MNE_VERIFY(capture.contains(Log::Level::Warning, "Could not transform source space."));
    }
};

MNE_TEST_MAIN(TestMneExtended, MNE_TEST(epochData_defaultCtor), MNE_TEST(epochData_copyCtor), MNE_TEST(epochData_applyBaseline), MNE_TEST(epochData_pickChannels), MNE_TEST(epochData_equality), MNE_TEST(epochDataList_defaultCtor), MNE_TEST(epochDataList_applyBaselineCorrection), MNE_TEST(epochDataList_dropRejected), MNE_TEST(epochDataList_pickChannels), MNE_TEST(epochDataList_checkForArtifact), MNE_TEST(epochDataList_average), MNE_TEST(clusterInfo_defaultAndEmpty), MNE_TEST(clusterInfo_addAndClear), MNE_TEST(clusterInfo_equality), MNE_TEST(clusterInfo_writeToFile), MNE_TEST(sourceSpace_defaultCtor), MNE_TEST(sourceSpace_copyCtor), MNE_TEST(sourceSpace_clear), MNE_TEST(forwardSolution_defaultCtor), MNE_TEST(forwardSolution_clear), MNE_TEST(forwardSolution_tripletSelection), MNE_TEST(forwardSolution_readFromFile), MNE_TEST(hemisphere_copyAssign), MNE_TEST(sourceSpaces_readTetrahedron), MNE_TEST(sourceSpaces_readRejects), MNE_TEST(sourceSpaces_indexingAndTransform))
