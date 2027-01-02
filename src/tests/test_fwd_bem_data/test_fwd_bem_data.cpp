//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_fwd_bem_data.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    0.1.0
 * @date     March, 2026
 * @brief    Data-driven tests exercising the fwd library with real BEM/source/forward data files.
 *           Reads BEM models, BEM solutions, forward solutions, and exercises ConductorModel,
 *           SensorCoilSet, ForwardSolverSettings, and sphere model computations.
 */
//=============================================================================================================

#include "../common/mne_test.h"
#include <memory>
#include <ranges>

#include <Eigen/Dense>

#include <mne/base/log.h>

#include <mne/io/io.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/core/raw.h>
#include <mne/core/transform.h>
#include <mne/core/info.h>

#include <mne/fwd/forward.h>
#include <mne/fwd/source_space/source_spaces.h>
#include <mne/fwd/bem/bem_surface_set.h>
#include <mne/fwd/bem/bem_surface.h>

#include <mne/fwd/bem/conductor_model.h>
#include <mne/fwd/bem/bem_coil_solution.h>
#include <mne/fwd/compute/sensor_coil_set.h>
#include <mne/fwd/compute/sensor_coil.h>
#include <mne/fwd/bem/eeg_sphere_model.h>
#include <mne/fwd/bem/eeg_sphere_model_set.h>
#include <mne/fwd/compute/forward_solver_settings.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/base/string_utils.h>
#include <string>
#include <filesystem>
#include <optional>

using namespace mne;
using namespace Eigen;

//=============================================================================================================

class TestFwdBemData
{
private:
    std::string m_sDataPath;

    bool hasData() const
    {
        return !m_sDataPath.empty();
    }

public:
    //=========================================================================
    void initTestCase()
    {
        std::string base = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";
        if (std::filesystem::exists(mne::path_from_utf8(base + "/MEG/sample/sample_audvis_trunc_raw.fif")))
            m_sDataPath = base;
        if (m_sDataPath.empty())
            Log::warning("Test data not found");
    }

    //=========================================================================
    // ConductorModel: load single-layer BEM surfaces
    //=========================================================================
    void bemModel_loadSingleLayer()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/subjects/sample/bem/sample-5120-bem.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path)))
            MNE_SKIP("BEM file not found");

        auto model = ConductorModel::fwd_bem_load_homog_surface(path);
        MNE_VERIFY(model != nullptr);

        MNE_VERIFY(model->nsurf > 0);
        MNE_VERIFY(model->ntri.size() > 0);
        MNE_VERIFY(model->np.size() > 0);

        for (int i = 0; i < model->nsurf; ++i) {
            MNE_VERIFY(model->ntri[i] > 0);
            MNE_VERIFY(model->np[i] > 0);
        }
    }

    //=========================================================================
    // ConductorModel: load three-layer BEM surfaces
    //=========================================================================
    void bemModel_loadThreeLayer()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/subjects/sample/bem/sample-1280-1280-1280-bem.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path)))
            MNE_SKIP("3-layer BEM file not found");

        auto model = ConductorModel::fwd_bem_load_three_layer_surfaces(path);
        MNE_VERIFY(model != nullptr);
        MNE_COMPARE(model->nsurf, 3);

        for (int i = 0; i < model->nsurf; ++i) {
            MNE_VERIFY(model->ntri[i] > 0);
            MNE_VERIFY(model->np[i] > 0);
        }
    }

    //=========================================================================
    // ConductorModel: load with generic surface loader
    //=========================================================================
    void bemModel_loadSurfaces()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/subjects/sample/bem/sample-5120-bem.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path)))
            MNE_SKIP("BEM file not found");

        auto model = ConductorModel::fwd_bem_load_surfaces(path, {FIFFV_BEM_SURF_ID_BRAIN});
        MNE_VERIFY(model != nullptr);
        MNE_VERIFY(model->nsurf > 0);
    }

    //=========================================================================
    // ConductorModel: load BEM solution
    //=========================================================================
    void bemModel_loadSolution()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string bemPath = m_sDataPath + "/subjects/sample/bem/sample-5120-bem.fif";
        std::string solPath = m_sDataPath + "/subjects/sample/bem/sample-5120-bem-sol.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(bemPath)) || !std::filesystem::exists(mne::path_from_utf8(solPath)))
            MNE_SKIP("BEM files not found");

        auto model = ConductorModel::fwd_bem_load_homog_surface(bemPath);
        MNE_VERIFY(model != nullptr);

        int result = model->fwd_bem_load_recompute_solution(
            solPath, FWD_BEM_LINEAR_COLL, 0);

        MNE_VERIFY(result == 0 || result == 1); // 0=ok, 1=recomputed
    }

    //=========================================================================
    // Forward solution: read and verify structure
    //=========================================================================
    void fwdSolution_readAndVerify()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path)))
            MNE_SKIP("Forward solution file not found");

        Forward fwd(path);
        MNE_VERIFY(!fwd.empty());
        MNE_VERIFY(fwd.nchan > 0);
        MNE_VERIFY(fwd.nsource > 0);
        MNE_VERIFY(!fwd.sol.empty());
        MNE_VERIFY(static_cast<Eigen::Index>(fwd.sol.data.extent(0)) > 0);
        MNE_VERIFY(static_cast<Eigen::Index>(fwd.sol.data.extent(1)) > 0);

        // Check source space
        MNE_VERIFY(fwd.src.size() > 0);
        for (int h = 0; h < fwd.src.size(); ++h) {
            MNE_VERIFY(fwd.src[h].np > 0);
            MNE_VERIFY(fwd.src[h].nuse > 0);
        }

        // Check info
        MNE_VERIFY(fwd.info.nchan > 0);
    }

    //=========================================================================
    // Forward solution: pick MEG-only channels
    //=========================================================================
    void fwdSolution_pickMegOnly()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path)))
            MNE_SKIP("Forward solution not found");

        Forward fwd(path);
        if (fwd.empty())
            MNE_SKIP("Fwd load failed");

        // Pick MEG channels
        std::vector<int> megIdx = fwd.info.pick_types(true, false, false);
        if (megIdx.size() == 0)
            MNE_SKIP("No MEG channels in fwd");

        StringList megNames;
        for (int i = 0; i < std::ssize(megIdx); ++i)
            megNames.push_back(fwd.info.ch_names[megIdx[i]]);
        Forward fwdMeg = fwd.pick_channels(megNames);
        MNE_COMPARE(fwdMeg.nchan, (int)megIdx.size());
        MNE_COMPARE(fwdMeg.nsource, fwd.nsource); // sources unchanged
    }

    //=========================================================================
    // Forward solution: pick EEG-only channels
    //=========================================================================
    void fwdSolution_pickEegOnly()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path)))
            MNE_SKIP("Forward solution not found");

        Forward fwd(path);
        if (fwd.empty())
            MNE_SKIP("Fwd load failed");

        std::vector<int> eegIdx = fwd.info.pick_types(false, true, false);
        if (eegIdx.size() == 0)
            MNE_SKIP("No EEG channels");

        StringList eegNames;
        for (int i = 0; i < std::ssize(eegIdx); ++i)
            eegNames.push_back(fwd.info.ch_names[eegIdx[i]]);
        Forward fwdEeg = fwd.pick_channels(eegNames);
        MNE_COMPARE(fwdEeg.nchan, (int)eegIdx.size());
    }

    //=========================================================================
    // Forward solution: compute orient prior with real data
    //=========================================================================
    void fwdSolution_computeOrientPrior()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path)))
            MNE_SKIP("Forward solution not found");

        Forward fwd(path);
        if (fwd.empty())
            MNE_SKIP("Fwd load failed");

        Covariance orientPrior = fwd.compute_orient_prior(0.2f);
        MNE_VERIFY(static_cast<Eigen::Index>(orientPrior.data.extent(0)) > 0);
    }

    //=========================================================================
    // Forward solution: compute depth prior with real data
    //=========================================================================
    void fwdSolution_computeDepthPrior()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string fwdPath = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        std::string rawPath = m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(fwdPath)) || !std::filesystem::exists(mne::path_from_utf8(rawPath)))
            MNE_SKIP("Files not found");

        Forward fwd(fwdPath);
        if (fwd.empty())
            MNE_SKIP("Fwd load failed");

        Raw raw = read_raw_fif(rawPath).value();

        // Compute depth prior using raw info
        Covariance depth_prior = fwd.compute_depth_prior(
            Eigen::Map<const Eigen::MatrixXd>(fwd.sol.data.data_handle(), static_cast<Eigen::Index>(fwd.sol.data.extent(0)), static_cast<Eigen::Index>(fwd.sol.data.extent(1))), raw.info, fwd.isFixedOrient(), 0.8, 10.0);

        MNE_VERIFY(static_cast<Eigen::Index>(depth_prior.data.extent(0)) > 0 || static_cast<Eigen::Index>(depth_prior.data.extent(1)) > 0);
    }

    //=========================================================================
    // Source space: read from file
    //=========================================================================
    void sourceSpace_readVerify()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/subjects/sample/bem/sample-oct-6-src.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path)))
            MNE_SKIP("Source space not found");

        const SourceSpaces srcSpace = SourceSpaces::read(path, false).value();
        MNE_COMPARE(srcSpace.size(), 2);

        // Check vertices consistency
        int totalNuse = 0;
        for (int h = 0; h < srcSpace.size(); ++h) {
            totalNuse += srcSpace[h].nuse;
            MNE_VERIFY(std::ssize(srcSpace[h].vertno) == srcSpace[h].nuse);
            // All vertex indices should be within [0, np)
            for (const VertexIndex vertex : srcSpace[h].vertno)
                MNE_VERIFY(vertex.value() >= 0 && vertex.value() < srcSpace[h].np);
        }
        MNE_VERIFY(totalNuse > 0);
    }

    //=========================================================================
    // BEM surfaces via BEMSurfaceSet: verify triangle data computation
    //=========================================================================
    void mneBem_triangleDataFromFile()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/subjects/sample/bem/sample-5120-bem.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path)))
            MNE_SKIP("BEM file not found");

        BEMSurfaceSet bem(path);
        MNE_VERIFY(bem.size() > 0);

        BEMSurface& surf = bem[0];
        bool ok = surf.addTriangleData();
        MNE_VERIFY(ok);

        // centroids
        MNE_COMPARE(surf.tri_cent.rows(), (Index)surf.ntri);
        MNE_COMPARE(surf.tri_cent.cols(), (Index)3);

        // normals
        MNE_COMPARE(surf.tri_nn.rows(), (Index)surf.ntri);
        MNE_COMPARE(surf.tri_nn.cols(), (Index)3);

        // areas should be positive
        MNE_COMPARE(surf.tri_area.size(), (Index)surf.ntri);
        for (int i = 0; i < surf.ntri; ++i)
            MNE_VERIFY(surf.tri_area(i) > 0.0);
    }

    //=========================================================================
    // BEM solution: read tags via FIFFStream
    //=========================================================================
    void bemSolution_readViaTags()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/subjects/sample/bem/sample-5120-bem-sol.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path)))
            MNE_SKIP("BEM solution not found");

        FIFFStream stream(path);
        MNE_VERIFY(stream.open());

        // Navigate the tree
        MNE_VERIFY(stream.dir().size() > 0);
        MNE_VERIFY(stream.dirtree() != nullptr);

        // Find BEM blocks
        std::vector<std::shared_ptr<FIFFDirNode>> bemBlocks = stream.dirtree()->dir_tree_find(FIFFB_BEM);
        if (bemBlocks.empty())
            bemBlocks = stream.dirtree()->dir_tree_find(FIFFB_BEM_SURF);

        // Read tags to exercise parsing
        for (const FIFFDirEntry& entry : stream.dir() | std::views::take(100)) {
            if (entry.pos < 0)
                continue;
            const auto tag = stream.read_tag(entry.pos);
            MNE_VERIFY(tag);
            MNE_COMPARE(tag->kind, entry.kind);
        }

        stream.close();
    }

    //=========================================================================
    // CoordTrans from file
    //=========================================================================
    void coordTrans_readFromFile()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/MEG/sample/all-trans.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path)))
            MNE_SKIP("Transform file not found");

        mne::Transform trans;
        FIFFStream stream(path);
        MNE_VERIFY(stream.open());

        std::vector<std::shared_ptr<FIFFDirNode>> nodes = stream.dirtree()->dir_tree_find(FIFFB_MNE_PARENT_MRI_FILE);
        if (nodes.empty())
            nodes = stream.dirtree()->dir_tree_find(FIFFB_MEAS_INFO);

        // Read any coord transform tags
        for (std::size_t i = 0; i < stream.dir().size(); ++i) {
            if (stream.dir()[i].kind == FIFF_COORD_TRANS) {
                std::optional<FIFFTag> tag;
                tag = stream.read_tag(stream.dir()[i].pos);
                trans = tag->to_coord_trans();
                break;
            }
        }

        if (trans.from > 0 && trans.to > 0) {
            MNE_VERIFY(Eigen::Map<const Eigen::Matrix4f>(trans.trans.data()).rows() == 4);
            MNE_VERIFY(Eigen::Map<const Eigen::Matrix4f>(trans.trans.data()).cols() == 4);

            // Inverse should roundtrip
            mne::Transform inv = trans.inverted();
            MNE_VERIFY(inv.from == trans.to);
            MNE_VERIFY(inv.to == trans.from);
        }

        stream.close();
    }

    //=========================================================================
    // ForwardSolverSettings: set paths from real data
    //=========================================================================
    void computeFwdSettings_withRealPaths()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        ForwardSolverSettings settings;
        settings.measname = (m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif");
        settings.srcname = (m_sDataPath + "/subjects/sample/bem/sample-oct-6-src.fif");
        settings.bemname = (m_sDataPath + "/subjects/sample/bem/sample-5120-bem.fif");
        settings.transname = (m_sDataPath + "/MEG/sample/all-trans.fif");
        settings.include_meg = true;
        settings.include_eeg = false;
        settings.accurate = false;

        MNE_VERIFY(std::filesystem::exists(settings.measname));
        MNE_VERIFY(std::filesystem::exists(settings.srcname));
        MNE_VERIFY(std::filesystem::exists(settings.bemname));

        settings.solname = "fwd.fif";
        MNE_VERIFY(settings.checkIntegrity());
    }

    //=========================================================================
    // SensorCoilSet: create default MEG coils
    //=========================================================================
    void coilSet_createFromTemplate()
    {
        // No channels give an empty coil set, not a null one
        SensorCoilSet coilDefs;
        auto coils = coilDefs.create_meg_coils(std::vector<ChannelInfo>(), 0, FWD_COIL_ACCURACY_NORMAL);
        MNE_VERIFY(coils);
        MNE_COMPARE(coils->ncoil(), 0);
    }


    //=========================================================================
    void cleanupTestCase()
    {
    }
};

MNE_TEST_MAIN(TestFwdBemData, MNE_TEST(bemModel_loadSingleLayer), MNE_TEST(bemModel_loadThreeLayer), MNE_TEST(bemModel_loadSurfaces), MNE_TEST(bemModel_loadSolution), MNE_TEST(fwdSolution_readAndVerify), MNE_TEST(fwdSolution_pickMegOnly), MNE_TEST(fwdSolution_pickEegOnly), MNE_TEST(fwdSolution_computeOrientPrior), MNE_TEST(fwdSolution_computeDepthPrior), MNE_TEST(sourceSpace_readVerify), MNE_TEST(mneBem_triangleDataFromFile), MNE_TEST(bemSolution_readViaTags), MNE_TEST(coordTrans_readFromFile), MNE_TEST(computeFwdSettings_withRealPaths), MNE_TEST(coilSet_createFromTemplate))

#include <vector>
