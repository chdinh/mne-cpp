// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

#include "../common/mne_test.h"
#include <format>
#include <memory>
#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include <cmath>

#include <mne/base/log.h>

#include <mne/fwd/source_space/source_space_hemisphere.h>
#include <mne/fwd/forward.h>
#include <mne/inv/source_estimate.h>
#include <mne/fwd/source_space/source_spaces.h>
#include <mne/fwd/bem/bem_surface_set.h>
#include <mne/fwd/bem/bem_surface.h>
#include <mne/core/epochs.h>
#include <mne/core/named_matrix.h>
#include <mne/inv/inverse_operator.h>

#include <mne/io/io.h>
#include <mne/core/info.h>
#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/core/raw.h>
#include <mne/core/evoked.h>
#include <mne/core/evoked_set.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/core/transform.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/base/string_utils.h>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <filesystem>

using namespace mne;
using namespace Eigen;

class TestMneHemisphereEpoch
{
private:
    std::string m_sDataPath;

    bool hasData() const
    {
        return !m_sDataPath.empty();
    }

public:
    void initTestCase()
    {
        std::string base = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";
        if (std::filesystem::exists(mne::path_from_utf8(base + "/MEG/sample/sample_audvis_trunc_raw.fif")))
            m_sDataPath = base;
    }
    //=========================================================================
    // SourceSpaceHemisphere
    //=========================================================================
    void hemisphere_defaultCtor()
    {
        SourceSpaceHemisphere h;
        // np defaults to -1 (uninitialized sentinel)
        MNE_COMPARE(h.np, -1);
        MNE_VERIFY(!h.isClustered());
    }

    void hemisphere_copyCtor()
    {
        SourceSpaceHemisphere h;
        h.np = 4;
        h.ntri = 2;
        h.type = 1;
        h.rr = MatrixX3f::Random(4, 3);
        h.nn = MatrixX3f::Random(4, 3);
        // Assign coefficient wise. GCC loses track of a comma initializer here
        // and reports a false -Wmaybe-uninitialized from inside Eigen.
        h.itris = MatrixX3i::Zero(2, 3);
        h.itris(0, 0) = 0;
        h.itris(0, 1) = 1;
        h.itris(0, 2) = 2;
        h.itris(1, 0) = 1;
        h.itris(1, 1) = 2;
        h.itris(1, 2) = 3;

        SourceSpaceHemisphere h2(h);
        MNE_COMPARE(h2.np, 4);
        MNE_COMPARE(h2.ntri, 2);
        MNE_VERIFY(h2.rr.isApprox(h.rr));
    }

    void hemisphere_equalityEmpty()
    {
        SourceSpaceHemisphere a;
        SourceSpaceHemisphere b;
        MNE_VERIFY(a == b);
    }

    void hemisphere_equalityPopulated()
    {
        SourceSpaceHemisphere a;
        a.np = 3;
        a.ntri = 1;
        a.type = 1;
        a.id = 101;
        a.rr = MatrixX3f::Ones(3, 3);
        a.nn = MatrixX3f::Zero(3, 3);
        a.itris = MatrixX3i(1, 3);
        a.itris << 0, 1, 2;
        a.nuse = 3;
        a.inuse = VectorXi::Ones(3);
        a.vertno = index_range<VertexIndex>(3);

        SourceSpaceHemisphere b = a;
        // Verify copy has same basic members
        MNE_COMPARE(b.np, a.np);
        MNE_COMPARE(b.ntri, a.ntri);
        MNE_COMPARE(b.type, a.type);
        MNE_VERIFY(b.rr.isApprox(a.rr));
    }

    void hemisphere_clear()
    {
        SourceSpaceHemisphere h;
        h.np = 10;
        h.ntri = 5;
        h.rr = MatrixX3f::Random(10, 3);
        h.clear();
        // After clear, np may be -1 (reset to default), not 0
        MNE_VERIFY(h.np == 0 || h.np == -1);
    }

    void hemisphere_isClustered()
    {
        SourceSpaceHemisphere h;
        MNE_VERIFY(!h.isClustered());
    }

    //=========================================================================
    // BEMSurface
    //=========================================================================
    void bemSurface_defaultCtor()
    {
        BEMSurface bs;
        MNE_COMPARE(bs.id, -1);
        MNE_COMPARE(bs.np, -1);
        MNE_COMPARE(bs.ntri, -1);
    }

    void bemSurface_copyCtor()
    {
        BEMSurface bs;
        bs.id = FIFFV_BEM_SURF_ID_BRAIN;
        bs.np = 4;
        bs.ntri = 2;

        BEMSurface bs2(bs);
        MNE_COMPARE(bs2.id, (int)FIFFV_BEM_SURF_ID_BRAIN);
        MNE_COMPARE(bs2.np, 4);
    }

    void bemSurface_addTriangleData()
    {
        // Build a tetrahedron (4 vertices, 4 triangles)
        BEMSurface bs;
        bs.id = FIFFV_BEM_SURF_ID_BRAIN;
        bs.np = 4;
        bs.ntri = 4;
        bs.rr.resize(4, 3);
        bs.rr << 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, 0, 1;
        bs.itris.resize(4, 3);
        bs.itris << 0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3;

        bool ok = bs.addTriangleData();
        MNE_VERIFY(ok);
        MNE_COMPARE(bs.tri_cent.rows(), 4);
        MNE_COMPARE(bs.tri_nn.rows(), 4);
        MNE_COMPARE(bs.tri_area.size(), 4);
        for (int i = 0; i < 4; i++) {
            MNE_VERIFY(bs.tri_area(i) > 0);
        }
    }

    void bemSurface_addGeometryInfo()
    {
        // Build a tetrahedron and run addTriangleData (which calls add_geometry_info)
        BEMSurface bs;
        bs.id = FIFFV_BEM_SURF_ID_BRAIN;
        bs.np = 4;
        bs.ntri = 4;
        bs.rr.resize(4, 3);
        bs.rr << 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, 0, 1;
        bs.itris.resize(4, 3);
        bs.itris << 0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3;

        bs.addTriangleData();
        // add_geometry_info creates neighbor_tri and neighbor_vert
        MNE_VERIFY(bs.neighbor_tri.size() > 0);
    }

    void bemSurface_idName()
    {
        std::string brain = BEMSurface::id_name(FIFFV_BEM_SURF_ID_BRAIN);
        MNE_VERIFY(!brain.empty());
    }

    void bemSurface_clear()
    {
        BEMSurface bs;
        bs.id = 5;
        bs.np = 10;
        bs.ntri = 5;
        bs.clear();
        MNE_COMPARE(bs.id, -1);
        MNE_COMPARE(bs.np, -1);
    }

    //=========================================================================
    // SourceEstimate
    //=========================================================================
    void sourceEstimate_defaultCtor()
    {
        SourceEstimate se;
        MNE_VERIFY(se.empty());
        MNE_COMPARE(se.samples(), 0);
    }

    void sourceEstimate_paramCtor()
    {
        MatrixXd data = MatrixXd::Random(10, 5);
        VectorXi verts(10);
        for (int i = 0; i < 10; ++i)
            verts(i) = i;

        SourceEstimate se(data, make_indices<VertexIndex>(verts), 0.0f, 0.001f);
        MNE_VERIFY(!se.empty());
        MNE_COMPARE(se.samples(), 5);
        MNE_COMPARE(se.data.rows(), (Eigen::Index)10);
    }

    void sourceEstimate_copyCtor()
    {
        MatrixXd data = MatrixXd::Random(5, 3);
        VectorXi verts(5);
        verts << 0, 1, 2, 3, 4;
        SourceEstimate se(data, make_indices<VertexIndex>(verts), 0.1f, 0.002f);

        SourceEstimate copy(se);
        MNE_VERIFY(!copy.empty());
        MNE_COMPARE(copy.samples(), 3);
        MNE_VERIFY(copy.data.isApprox(se.data));
    }

    void sourceEstimate_reduce()
    {
        MatrixXd data = MatrixXd::Random(8, 10);
        VectorXi verts(8);
        for (int i = 0; i < 8; ++i)
            verts(i) = i;

        SourceEstimate se(data, make_indices<VertexIndex>(verts), 0.0f, 0.001f);
        SourceEstimate reduced = se.reduce(2, 4);
        MNE_COMPARE(reduced.samples(), 4);
        MNE_COMPARE(reduced.data.rows(), (Eigen::Index)8);
    }

    void sourceEstimate_clear()
    {
        MatrixXd data = MatrixXd::Random(5, 3);
        VectorXi verts(5);
        verts << 0, 1, 2, 3, 4;
        SourceEstimate se(data, make_indices<VertexIndex>(verts), 0.0f, 0.001f);
        MNE_VERIFY(!se.empty());
        se.clear();
        // After clear, check data is zeroed or empty
        MNE_COMPARE(se.data.rows(), (Eigen::Index)0);
    }

    void sourceEstimate_assign()
    {
        MatrixXd data = MatrixXd::Random(5, 3);
        VectorXi verts(5);
        verts << 0, 1, 2, 3, 4;
        SourceEstimate se(data, make_indices<VertexIndex>(verts), 0.0f, 0.001f);

        SourceEstimate se2;
        se2 = se;
        MNE_VERIFY(!se2.empty());
        MNE_COMPARE(se2.samples(), 3);
    }

    //=========================================================================
    // SourceSpaces
    //=========================================================================
    void sourceSpace_defaultCtor()
    {
        SourceSpaces ss;
        MNE_VERIFY(ss.empty());
        MNE_COMPARE(ss.size(), 0);
    }

    void sourceSpace_copyCtor()
    {
        SourceSpaces ss;
        SourceSpaces ss2;
        ss2 = ss;
        MNE_VERIFY(ss2.empty());
    }

    //=========================================================================
    // Forward
    //=========================================================================
    void fwdSol_defaultCtor()
    {
        Forward fwd;
        MNE_VERIFY(fwd.empty());
        MNE_VERIFY(!fwd.isFixedOrient());
    }

    void fwdSol_tripletSelection()
    {
        VectorXi sel(3);
        sel << 0, 2, 5;
        Forward fwd;
        VectorXi result = fwd.tripletSelection(sel);
        // Expect {0,1,2, 6,7,8, 15,16,17}
        MNE_COMPARE(result.size(), (Eigen::Index)9);
        MNE_COMPARE(result(0), 0);
        MNE_COMPARE(result(1), 1);
        MNE_COMPARE(result(2), 2);
        MNE_COMPARE(result(3), 6);
        MNE_COMPARE(result(4), 7);
        MNE_COMPARE(result(5), 8);
        MNE_COMPARE(result(6), 15);
        MNE_COMPARE(result(7), 16);
        MNE_COMPARE(result(8), 17);
    }

    void fwdSol_isEmpty()
    {
        Forward fwd;
        MNE_VERIFY(fwd.empty());
        fwd.nchan = 5;
        MNE_VERIFY(!fwd.empty());
    }

    void fwdSol_clear()
    {
        Forward fwd;
        fwd.nchan = 10;
        fwd.clear();
        MNE_VERIFY(fwd.empty());
    }

    //=========================================================================
    // Epochs
    //=========================================================================
    void epochDataList_defaultCtor()
    {
        Epochs list;
        MNE_COMPARE(list.size(), 0);
    }

    void epochDataList_dropRejected()
    {
        Epochs list;
        for (int i = 0; i < 5; ++i) {
            std::shared_ptr<EpochData> e = std::make_shared<EpochData>();
            const MatrixXd random = MatrixXd::Random(2, 10);
            e->data = mne::to_matrix(mne::MatrixView<const double>(random.data(), 2, 10));
            e->bReject = (i == 1 || i == 3); // reject epochs 1 and 3
            list.push_back(e);
        }
        MNE_COMPARE(list.size(), 5);
        list.dropRejected();
        MNE_COMPARE(list.size(), 3);
    }

    void epochDataList_pickChannels()
    {
        Epochs list;
        for (int i = 0; i < 3; ++i) {
            std::shared_ptr<EpochData> e = std::make_shared<EpochData>();
            const MatrixXd random = MatrixXd::Random(5, 10); // 5 channels, 10 samples
            e->data = mne::to_matrix(mne::MatrixView<const double>(random.data(), 5, 10));
            list.push_back(e);
        }

        std::vector<int> sel(2);
        sel = {0, 3}; // pick channels 0 and 3
        list.pick_channels(sel);

        for (int i = 0; i < std::ssize(list); ++i) {
            MNE_COMPARE(static_cast<Eigen::Index>(list[i]->data.extent(0)), (Eigen::Index)2);
        }

        // One channel too many was read past the end of the data, and larger numbers left rows of random values
        for (const int wrong : {5, 6, -1}) {
            EpochData epoch;
            const MatrixXd random = MatrixXd::Random(5, 10);
            epoch.data = mne::to_matrix(mne::MatrixView<const double>(random.data(), 5, 10));
            const mne::Matrix<double> before = epoch.data;
            std::string message;
            try {
                epoch.pick_channels(std::vector<int>{0, wrong});
            } catch (const std::out_of_range& error) {
                message = error.what();
            }
            MNE_VERIFY2(message.contains(std::format("there is no channel {}", wrong)) && message.contains("from 0 to 4"), message.c_str());
            MNE_VERIFY(epoch.data == before); // refused as a whole, not half done
        }
    }

    //=========================================================================
    // Forward::compute_orient_prior
    //=========================================================================
    void fwdSol_computeOrientPrior()
    {
        Forward fwd;
        fwd.nchan = 10;
        fwd.surf_ori = true;
        fwd.source_ori = FIFFV_MNE_FREE_ORI;

        // sol with proper dimensions
        fwd.sol = NamedMatrix();
        const MatrixXd gain = MatrixXd::Random(10, 12); // 4 sources * 3 orientations
        fwd.sol.data = mne::to_matrix(mne::MatrixView<const double>(gain.data(), static_cast<std::size_t>(gain.rows()), static_cast<std::size_t>(gain.cols())));
        fwd.sol.ncol = 12;
        fwd.sol.nrow = 10;

        Covariance orient_prior = fwd.compute_orient_prior(0.2f);
        MNE_VERIFY(static_cast<Eigen::Index>(orient_prior.data.extent(1)) > 0 || static_cast<Eigen::Index>(orient_prior.data.extent(0)) > 0);
    }

    //=========================================================================
    // DATA-DRIVEN TESTS: SourceSpaces from real file
    //=========================================================================
    void data_sourceSpace_readFromFile()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        std::string path = m_sDataPath + "/subjects/sample/bem/sample-oct-6-src.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("Source space file not found");

        const SourceSpaces srcSpace = SourceSpaces::read(path, false).value();

        for (int h = 0; h < srcSpace.size(); ++h) {
            auto& hemi = srcSpace[h];
            MNE_VERIFY(hemi.np > 0);
            MNE_VERIFY(hemi.nuse > 0);
            MNE_VERIFY(hemi.rr.rows() == hemi.np);
            MNE_VERIFY(hemi.nn.rows() == hemi.np);
            MNE_VERIFY(std::ssize(hemi.vertno) == hemi.nuse);
            MNE_VERIFY(hemi.inuse.size() == hemi.np);
            MNE_VERIFY(hemi.itris.rows() > 0);
        }
    }

    void data_sourceSpace_hemisphereDetails()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        std::string path = m_sDataPath + "/subjects/sample/bem/sample-oct-6-src.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("Source space file not found");

        const SourceSpaces srcSpace = SourceSpaces::read(path, false).value();
        MNE_VERIFY(srcSpace[0].id == FIFFV_MNE_SURF_LEFT_HEMI);
        // Right hemisphere
        MNE_VERIFY(srcSpace[1].id == FIFFV_MNE_SURF_RIGHT_HEMI);

        // Copy and verify
        SourceSpaces copy(srcSpace);
        MNE_COMPARE(copy.size(), srcSpace.size());
        MNE_COMPARE(copy[0].np, srcSpace[0].np);
        MNE_COMPARE(copy[1].nuse, srcSpace[1].nuse);

        // The copy owns its source spaces
        copy[1].nuse = 0;
        MNE_VERIFY(srcSpace[1].nuse > 0);
    }

    //=========================================================================
    // DATA-DRIVEN: BEMSurfaceSet from real file
    //=========================================================================
    void data_bem_readSingleLayer()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        std::string path = m_sDataPath + "/subjects/sample/bem/sample-5120-bem.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("BEM file not found");

        BEMSurfaceSet bem(path);
        MNE_VERIFY(bem.size() > 0);
        BEMSurface& surf = bem[0];
        MNE_VERIFY(surf.np > 0);
        MNE_VERIFY(surf.ntri > 0);
        MNE_VERIFY(surf.rr.rows() == surf.np);
        MNE_VERIFY(surf.itris.rows() == surf.ntri);
    }

    void data_bem_readThreeLayer()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        std::string path = m_sDataPath + "/subjects/sample/bem/sample-1280-1280-1280-bem.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("3-layer BEM not found");

        BEMSurfaceSet bem(path);
        MNE_COMPARE(bem.size(), 3);
        for (int i = 0; i < 3; ++i) {
            MNE_VERIFY(bem[i].np > 0);
            MNE_VERIFY(bem[i].ntri > 0);
        }
    }

    void data_bem_addTriangleData()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        std::string path = m_sDataPath + "/subjects/sample/bem/sample-5120-bem.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("BEM file not found");

        BEMSurfaceSet bem(path);
        if (bem.size() > 0) {
            BEMSurface& surf = bem[0];
            bool ok = surf.addTriangleData();
            MNE_VERIFY(ok);
            MNE_COMPARE(surf.tri_cent.rows(), (Index)surf.ntri);
            MNE_COMPARE(surf.tri_nn.rows(), (Index)surf.ntri);
            MNE_COMPARE(surf.tri_area.size(), (Index)surf.ntri);
        }
    }

    void data_bem_addGeometryInfo()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        std::string path = m_sDataPath + "/subjects/sample/bem/sample-5120-bem.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("BEM file not found");

        BEMSurfaceSet bem(path);
        if (bem.size() > 0) {
            BEMSurface& surf = bem[0];
            surf.addTriangleData();
            bool ok = surf.add_geometry_info();
            MNE_VERIFY(ok);
            MNE_VERIFY(surf.neighbor_tri.size() > 0);
        }
    }

    //=========================================================================
    // DATA-DRIVEN: Forward from real file
    //=========================================================================
    void data_fwdSol_readFromFile()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        std::string path = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("Forward solution not found");

        Forward fwd(path);
        MNE_VERIFY(!fwd.empty());
        MNE_VERIFY(fwd.nchan > 0);
        MNE_VERIFY(fwd.nsource > 0);
        MNE_VERIFY(fwd.source_nn.rows() > 0);
        MNE_VERIFY(fwd.src.size() > 0);
    }

    void data_fwdSol_pickChannels()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        std::string path = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("Forward solution not found");

        Forward fwd(path);
        if (!fwd.empty() && fwd.info.nchan > 0) {
            std::vector<int> megIdx = fwd.info.pick_types(true, false, false);
            if (megIdx.size() > 0) {
                StringList megNames;
                for (int i = 0; i < std::ssize(megIdx); ++i)
                    megNames.push_back(fwd.info.ch_names[megIdx[i]]);
                Forward fwdMeg = fwd.pick_channels(megNames);
                MNE_COMPARE(fwdMeg.nchan, (int)megIdx.size());
            }
        }
    }

    void data_fwdSol_computeOrientPrior()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        std::string path = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("Forward solution not found");

        Forward fwd(path);
        if (!fwd.empty()) {
            Covariance orientPrior = fwd.compute_orient_prior(0.2f);
            MNE_VERIFY(static_cast<Eigen::Index>(orientPrior.data.extent(0)) > 0);
        }
    }

    //=========================================================================
    // DATA-DRIVEN: Epochs from real raw data
    //=========================================================================
    void data_epochList_fromRawData()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        const std::filesystem::path file = mne::path_from_utf8(m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif");
        if (!std::filesystem::exists(file))
            MNE_SKIP("Raw file not found");

        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();
        fiff_int_t epochSamples = (fiff_int_t)(0.5 * raw.info.sfreq);
        fiff_int_t from = raw.first_samp;

        Epochs epochList;
        int nEpochs = 0;
        while (from + epochSamples <= raw.last_samp && nEpochs < 5) {
            mne::Matrix<double> data;
            std::vector<double> times;
            if (raw.read_raw_segment(data, times, from, from + epochSamples - 1)) {
                std::shared_ptr<EpochData> epoch = std::make_shared<EpochData>();
                epoch->data = data;
                epoch->tmin = (float)(from - raw.first_samp) / raw.info.sfreq;
                epoch->tmax = epoch->tmin + 0.5f;
                epochList.push_back(epoch);
                nEpochs++;
            }
            from += epochSamples;
        }
        MNE_VERIFY(epochList.size() >= 3);

        // Average
        Evoked evoked = epochList.average(raw.info, 0, epochSamples - 1);
        MNE_VERIFY(static_cast<Eigen::Index>(evoked.data.extent(0)) > 0);
        MNE_VERIFY(static_cast<Eigen::Index>(evoked.data.extent(1)) > 0);
    }

    void data_epochList_dropRejected()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        const std::filesystem::path file = mne::path_from_utf8(m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif");
        if (!std::filesystem::exists(file))
            MNE_SKIP("Raw file not found");

        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();
        fiff_int_t epochSamples = (fiff_int_t)(0.3 * raw.info.sfreq);
        fiff_int_t from = raw.first_samp;

        Epochs epochList;
        for (int i = 0; i < 5 && from + epochSamples <= raw.last_samp; ++i) {
            mne::Matrix<double> data;
            std::vector<double> times;
            if (raw.read_raw_segment(data, times, from, from + epochSamples - 1)) {
                std::shared_ptr<EpochData> epoch = std::make_shared<EpochData>();
                epoch->data = data;
                epoch->bReject = (i == 2);
                epochList.push_back(epoch);
            }
            from += epochSamples;
        }
        const auto orig = std::ssize(epochList);
        epochList.dropRejected();
        MNE_VERIFY(std::ssize(epochList) <= orig);
    }

    void data_epochList_pickChannels()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        const std::filesystem::path file = mne::path_from_utf8(m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif");
        if (!std::filesystem::exists(file))
            MNE_SKIP("Raw file not found");

        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();
        fiff_int_t epochSamples = (fiff_int_t)(0.2 * raw.info.sfreq);
        fiff_int_t from = raw.first_samp;

        Epochs epochList;
        for (int i = 0; i < 3 && from + epochSamples <= raw.last_samp; ++i) {
            mne::Matrix<double> data;
            std::vector<double> times;
            if (raw.read_raw_segment(data, times, from, from + epochSamples - 1)) {
                std::shared_ptr<EpochData> epoch = std::make_shared<EpochData>();
                epoch->data = data;
                epochList.push_back(epoch);
            }
            from += epochSamples;
        }

        // Pick first 10 channels
        std::vector<int> sel(10);
        for (int i = 0; i < 10; ++i)
            sel[i] = i;
        epochList.pick_channels(sel);
        for (int i = 0; i < std::ssize(epochList); ++i)
            MNE_COMPARE(static_cast<Eigen::Index>(epochList[i]->data.extent(0)), (Eigen::Index)10);
    }

    //=========================================================================
    // DATA-DRIVEN: Covariance from real file
    //=========================================================================
    void data_noiseCov_readFromFile()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        std::string path = m_sDataPath + "/MEG/sample/sample_audvis-cov.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("Covariance file not found");

        Covariance cov = read_cov(path).value();
        MNE_VERIFY(!cov.empty());
        MNE_VERIFY(static_cast<Eigen::Index>(cov.data.extent(0)) > 0);
        MNE_COMPARE(static_cast<Eigen::Index>(cov.data.extent(0)), static_cast<Eigen::Index>(cov.data.extent(1)));
        MNE_VERIFY(cov.names.size() > 0);
    }

    void data_noiseCov_pickChannels()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        std::string path = m_sDataPath + "/MEG/sample/sample_audvis-cov.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("Covariance file not found");

        Covariance cov = read_cov(path).value();
        if (cov.empty())
            MNE_SKIP("Failed to read cov");

        int nPick = std::min(30, static_cast<int>(cov.names.size()));
        StringList pickNames = StringList(cov.names.begin() + 0, cov.names.begin() + 0 + nPick);
        Covariance picked = cov.pick_channels(pickNames);
        MNE_COMPARE(picked.names.size(), nPick);
        MNE_COMPARE(static_cast<Eigen::Index>(picked.data.extent(0)), (Index)nPick);
    }

    //=========================================================================
    // DATA-DRIVEN: Projectors from real raw info
    //=========================================================================
    void data_proj_fromRawInfo()
    {
        if (!hasData())
            MNE_SKIP("No test data");
        const std::filesystem::path file = mne::path_from_utf8(m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif");
        if (!std::filesystem::exists(file))
            MNE_SKIP("Raw file not found");

        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();
        std::vector<Projection>& projs = raw.info.projs;
        if (projs.empty())
            MNE_SKIP("No projectors in raw");

        // Activate all projectors
        Projection::activate_projs(projs);
        for (const Projection& p : projs)
            MNE_VERIFY(p.active);

        // Make projector matrix
        mne::Matrix<double> P;
        int nProj = Projection::make_projector(projs, raw.info.ch_names, P);
        MNE_VERIFY(nProj > 0);
        MNE_COMPARE(static_cast<Eigen::Index>(P.extent(0)), (Index)raw.info.nchan);
        MNE_COMPARE(static_cast<Eigen::Index>(P.extent(1)), (Index)raw.info.nchan);
    }

    //=========================================================================
    // DATA-DRIVEN: InverseOperator from fwd+cov
    //=========================================================================
    void data_invOp_makeFromFwdCov()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string fwdPath = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        std::string covPath = m_sDataPath + "/MEG/sample/sample_audvis-cov.fif";
        std::string rawPath = m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";

        const std::filesystem::path fwdFile = mne::path_from_utf8(fwdPath);
        const std::filesystem::path covFile = mne::path_from_utf8(covPath);
        const std::filesystem::path rawFile = mne::path_from_utf8(rawPath);
        if (!std::filesystem::exists(fwdFile) || !std::filesystem::exists(covFile) || !std::filesystem::exists(rawFile))
            MNE_SKIP("Required files not found");

        Forward fwd(fwdPath);
        Covariance noiseCov = read_cov(covPath).value();
        Raw raw = read_raw_fif(rawPath).value();

        if (fwd.empty() || noiseCov.empty())
            MNE_SKIP("Failed to load");

        InverseOperator invOp = InverseOperator::make_inverse_operator(
            raw.info, fwd, noiseCov, 0.2f, 0.8f, false, true);
        MNE_VERIFY(invOp.nchan > 0);
        MNE_VERIFY(invOp.nsource > 0);
    }

    void cleanupTestCase()
    {
    }
};

MNE_TEST_MAIN(TestMneHemisphereEpoch, MNE_TEST(hemisphere_defaultCtor), MNE_TEST(hemisphere_copyCtor), MNE_TEST(hemisphere_equalityEmpty), MNE_TEST(hemisphere_equalityPopulated), MNE_TEST(hemisphere_clear), MNE_TEST(hemisphere_isClustered), MNE_TEST(bemSurface_defaultCtor), MNE_TEST(bemSurface_copyCtor), MNE_TEST(bemSurface_addTriangleData), MNE_TEST(bemSurface_addGeometryInfo), MNE_TEST(bemSurface_idName), MNE_TEST(bemSurface_clear), MNE_TEST(sourceEstimate_defaultCtor), MNE_TEST(sourceEstimate_paramCtor), MNE_TEST(sourceEstimate_copyCtor), MNE_TEST(sourceEstimate_reduce), MNE_TEST(sourceEstimate_clear), MNE_TEST(sourceEstimate_assign), MNE_TEST(sourceSpace_defaultCtor), MNE_TEST(sourceSpace_copyCtor), MNE_TEST(fwdSol_defaultCtor), MNE_TEST(fwdSol_tripletSelection), MNE_TEST(fwdSol_isEmpty), MNE_TEST(fwdSol_clear), MNE_TEST(epochDataList_defaultCtor), MNE_TEST(epochDataList_dropRejected), MNE_TEST(epochDataList_pickChannels), MNE_TEST(fwdSol_computeOrientPrior), MNE_TEST(data_sourceSpace_readFromFile), MNE_TEST(data_sourceSpace_hemisphereDetails), MNE_TEST(data_bem_readSingleLayer), MNE_TEST(data_bem_readThreeLayer), MNE_TEST(data_bem_addTriangleData), MNE_TEST(data_bem_addGeometryInfo), MNE_TEST(data_fwdSol_readFromFile), MNE_TEST(data_fwdSol_pickChannels), MNE_TEST(data_fwdSol_computeOrientPrior), MNE_TEST(data_epochList_fromRawData), MNE_TEST(data_epochList_dropRejected), MNE_TEST(data_epochList_pickChannels), MNE_TEST(data_noiseCov_readFromFile), MNE_TEST(data_noiseCov_pickChannels), MNE_TEST(data_proj_fromRawInfo), MNE_TEST(data_invOp_makeFromFwdCov))

#include <vector>
