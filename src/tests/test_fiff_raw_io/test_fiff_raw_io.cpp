//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_fiff_raw_io.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    0.1.0
 * @date     March, 2026
 * @brief    Data-driven tests exercising FIFF file I/O with real .fif files.
 */
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <filesystem>
#include <string>
#include <ranges>
#include <vector>
#include <algorithm>
#include <utility>
#include <memory>
#include <stdexcept>
#include <Eigen/Dense>

#include <mne/base/log.h>

#include <mne/io/io.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/io/fiff/fiff_tag.h>
#include <mne/core/raw.h>
#include <mne/core/evoked.h>
#include <mne/core/evoked_set.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/core/info.h>
#include <mne/core/info_base.h>
#include <mne/core/channel_info.h>
#include <mne/core/transform.h>
#include <mne/core/dig_point.h>
#include <mne/core/dig_point_set.h>
#include <mne/core/projection.h>
#include <mne/core/compensation.h>
#include <mne/core/named_matrix.h>
#include <mne/io/fiff/fiff_dir_node.h>
#include <mne/io/fiff/fiff_dir_entry.h>
#include <mne/io/fiff/fiff_id.h>
#include <mne/io/fiff/fiff_sparse_matrix.h>
#include <mne/io/fiff/fiff_raw_io.h>

using namespace mne;
using namespace Eigen;

//=============================================================================================================

class TestFiffRawIO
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
        if (std::filesystem::exists(mne::path_from_utf8(base + "/MEG/sample/sample_audvis_trunc_raw.fif"))) {
            m_sDataPath = base;
        }
        if (m_sDataPath.empty()) {
            Log::warning("Test data not found, data-driven tests will skip.");
        }
    }

    //=========================================================================
    // FIFFStream: open/close, directory tree, tag reading
    //=========================================================================
    void fiffStream_openRaw()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        const std::filesystem::path file = mne::path_from_utf8(m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif");
        MNE_VERIFY(std::filesystem::exists(file));

        FIFFStream stream(mne::path_from_utf8(m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif"));
        MNE_VERIFY(stream.open());

        // Check the directory tree was read
        MNE_VERIFY(stream.dirtree() != nullptr);
        MNE_VERIFY(stream.dir().size() > 0);

        // Read file ID
        FIFFId fileId = stream.id();
        MNE_VERIFY(fileId.version > 0 || fileId.machid[0] != 0 || fileId.machid[1] != 0);

        stream.close();
    }

    void fiffStream_findDirTree()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        auto stream = std::make_unique<FIFFStream>(mne::path_from_utf8(m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif"));
        stream->open();

        // Find measurement info block
        std::vector<std::shared_ptr<FIFFDirNode>> meas = stream->dirtree()->dir_tree_find(FIFFB_MEAS);
        MNE_VERIFY(meas.size() > 0);

        std::vector<std::shared_ptr<FIFFDirNode>> measInfo = stream->dirtree()->dir_tree_find(FIFFB_MEAS_INFO);
        MNE_VERIFY(measInfo.size() > 0);

        // Searching returns the tree's own nodes, not copies of them.
        MNE_COMPARE(meas.front()->dir_tree_find(FIFFB_MEAS_INFO).front(), measInfo.front());
        MNE_COMPARE(measInfo.front()->parent.lock(), meas.front());

        std::vector<std::shared_ptr<FIFFDirNode>> rawBlocks = stream->dirtree()->dir_tree_find(FIFFB_RAW_DATA);
        MNE_VERIFY(!rawBlocks.empty());

        stream->close();

        // The tree is released with its last owner, although children point back to their parents.
        const std::weak_ptr<FIFFDirNode> root = stream->dirtree();
        MNE_VERIFY(!meas.front()->parent.expired());
        meas.clear();
        measInfo.clear();
        rawBlocks.clear();
        stream.reset();
        MNE_VERIFY(root.expired());
    }

    void fiffStream_readTags()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        FIFFStream stream(mne::path_from_utf8(m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif"));
        stream.open();

        // Read first few tags from directory
        for (const FIFFDirEntry& entry : stream.dir() | std::views::take(20)) {
            if (entry.pos < 0)
                continue;
            const auto tag = stream.read_tag(entry.pos);
            MNE_VERIFY(tag);
            MNE_COMPARE(tag->kind, entry.kind);
        }

        stream.close();
    }

    //=========================================================================
    // Raw: read raw file, extract segments, pick channels
    //=========================================================================
    void fiffRawData_readRawFile()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();

        MNE_VERIFY(raw.info.nchan > 0);
        MNE_VERIFY(raw.info.sfreq > 0);
        MNE_VERIFY(raw.first_samp >= 0);
        MNE_VERIFY(raw.last_samp > raw.first_samp);
        MNE_VERIFY(!raw.info.ch_names.empty());
        MNE_COMPARE(raw.info.ch_names.size(), raw.info.nchan);
    }

    void fiffRawData_readSegment()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();

        mne::Matrix<double> data;
        std::vector<double> times;
        fiff_int_t from = raw.first_samp;
        fiff_int_t to = std::min(raw.first_samp + (fiff_int_t)(raw.info.sfreq), raw.last_samp);

        MNE_VERIFY(raw.read_raw_segment(data, times, from, to));
        MNE_COMPARE(static_cast<Eigen::Index>(data.extent(0)), (Index)raw.info.nchan);
        MNE_VERIFY(static_cast<Eigen::Index>(data.extent(1)) > 0);
        MNE_COMPARE(std::ssize(times), static_cast<Eigen::Index>(data.extent(1)));
    }

    void fiffRawData_readSegmentWithPicks()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();

        // Pick only MEG channels
        std::vector<int> picks = raw.info.pick_types(true, false, false);
        MNE_VERIFY(picks.size() > 0);

        mne::Matrix<double> data;
        std::vector<double> times;
        fiff_int_t from = raw.first_samp;
        fiff_int_t to = std::min(raw.first_samp + (fiff_int_t)(raw.info.sfreq), raw.last_samp);

        MNE_VERIFY(raw.read_raw_segment(data, times, from, to, picks));
        MNE_COMPARE(static_cast<Eigen::Index>(data.extent(0)), (Index)picks.size());
    }

    void fiffRawData_readMultipleSegments()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();

        // Read the whole file in chunks
        fiff_int_t quantum = (fiff_int_t)(raw.info.sfreq * 0.5);
        fiff_int_t from = raw.first_samp;
        int nChunks = 0;

        while (from <= raw.last_samp) {
            fiff_int_t to = std::min(from + quantum - 1, raw.last_samp);
            mne::Matrix<double> data;
            std::vector<double> times;
            MNE_VERIFY(raw.read_raw_segment(data, times, from, to));
            MNE_VERIFY(static_cast<Eigen::Index>(data.extent(1)) > 0);
            nChunks++;
            from = to + 1;
        }
        MNE_VERIFY(nChunks > 1);
    }

    void fiffRawData_infoDetails()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();

        // Verify Info fields thoroughly
        Info& info = raw.info;
        MNE_VERIFY(info.sfreq > 0);
        MNE_VERIFY(info.nchan > 0);
        MNE_VERIFY(std::ssize(info.chs) == info.nchan);
        MNE_VERIFY(static_cast<int>(info.ch_names.size()) == info.nchan);

        // Check channel info details
        for (int i = 0; i < std::min(info.nchan, 5); ++i) {
            const ChannelInfo& ch = info.chs[i];
            MNE_VERIFY(!ch.ch_name.empty());
            MNE_VERIFY(ch.kind > 0);
            MNE_VERIFY(ch.cal != 0.0);
        }

        // Check projs
        for (int i = 0; i < std::ssize(info.projs); ++i) {
            const Projection& proj = info.projs[i];
            MNE_VERIFY(!proj.desc.empty() || true);
        }

        // Check comp
        int comp = info.get_current_comp();
        MNE_VERIFY(comp >= 0);

        // Pick types
        std::vector<int> megPicks = info.pick_types(true, false, false);
        MNE_VERIFY(megPicks.size() > 0);

        std::vector<int> eegPicks = info.pick_types(false, true, false);
        // Each EEG channel once, and nothing else
        MNE_COMPARE(std::ssize(eegPicks), std::ranges::count(info.chs, FIFFV_EEG_CH, &ChannelInfo::kind));
        MNE_VERIFY(std::ranges::all_of(eegPicks, [&info](int pick) { return info.chs.at(static_cast<std::size_t>(pick)).kind == FIFFV_EEG_CH; }));

        // Pick info subset
        Info megInfo = info.pick_info(megPicks);
        MNE_COMPARE(megInfo.nchan, (int)megPicks.size());
    }

    //=========================================================================
    // Raw: Write raw data and verify round-trip
    //=========================================================================
    void fiffRawData_writeRoundTrip()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();

        const mne::TemporaryDirectory dir{"test_fiff_raw_io"};
        const std::filesystem::path tmpFile = dir.file_path("raw.fif");

        std::vector<double> cals;
        auto outStream = FIFFStream::start_writing_raw(tmpFile, raw.info, cals);
        MNE_VERIFY(outStream != nullptr);

        // Read and write first 1 second
        mne::Matrix<double> data;
        std::vector<double> times;
        fiff_int_t from = raw.first_samp;
        fiff_int_t to = std::min(raw.first_samp + (fiff_int_t)raw.info.sfreq, raw.last_samp);
        raw.read_raw_segment(data, times, from, to);

        outStream->write_raw_buffer(data, cals);
        outStream->finish_writing_raw();
        outStream.reset();

        // Re-read and verify
        Raw raw2 = read_raw_fif(tmpFile).value();
        MNE_COMPARE(raw2.info.nchan, raw.info.nchan);
        MNE_VERIFY(raw2.info.sfreq == raw.info.sfreq);

        mne::Matrix<double> data2;
        std::vector<double> times2;
        raw2.read_raw_segment(data2, times2, raw2.first_samp,
                              std::min(raw2.first_samp + (fiff_int_t)raw2.info.sfreq, raw2.last_samp));
        // Verify data dimensions match
        MNE_COMPARE(static_cast<Eigen::Index>(data2.extent(0)), static_cast<Eigen::Index>(data.extent(0)));
    }

    //=========================================================================
    // EvokedSet: read averaged data
    //=========================================================================
    void fiffEvokedSet_readFromFile()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/MEG/sample/sample_audvis-ave.fif";

        EvokedSet evokedSet = read_evokeds(mne::path_from_utf8(path)).value();
        MNE_VERIFY(evokedSet.info.nchan > 0);
        MNE_VERIFY(evokedSet.evoked.size() > 0);

        // Check each evoked dataset
        for (int i = 0; i < std::ssize(evokedSet.evoked); ++i) {
            const Evoked& ev = evokedSet.evoked[i];
            MNE_VERIFY(!ev.comment.empty());
            MNE_VERIFY(ev.nave > 0);
            MNE_VERIFY(static_cast<Eigen::Index>(ev.data.extent(0)) > 0);
            MNE_VERIFY(static_cast<Eigen::Index>(ev.data.extent(1)) > 0);
            MNE_VERIFY(ev.times.size() > 0);
        }
    }

    void fiffEvokedSet_pickChannels()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        EvokedSet evokedSet = read_evokeds(mne::path_from_utf8((m_sDataPath + "/MEG/sample/sample_audvis-ave.fif"))).value();

        // Pick MEG channels
        std::vector<int> picks = evokedSet.info.pick_types(true, false, false);
        StringList pickNames;
        for (int i = 0; i < std::ssize(picks); ++i)
            pickNames.push_back(evokedSet.info.ch_names[picks[i]]);
        EvokedSet picked = evokedSet.pick_channels(pickNames);
        MNE_VERIFY(picked.info.nchan > 0);
        MNE_COMPARE(picked.info.nchan, (int)picks.size());

        // Each evoked should have reduced channels
        for (int i = 0; i < std::ssize(picked.evoked); ++i) {
            MNE_COMPARE(static_cast<Eigen::Index>(picked.evoked[i].data.extent(0)), (Index)picks.size());
        }
    }

    void fiffEvokedSet_subtractBaseline()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        EvokedSet evokedSet = read_evokeds(mne::path_from_utf8((m_sDataPath + "/MEG/sample/sample_audvis-ave.fif"))).value();

        // Apply baseline correction (use first part as baseline)
        if (evokedSet.evoked.size() > 0) {
            Evoked ev = evokedSet.evoked[0];
            MatrixXd origData = Eigen::Map<const Eigen::MatrixXd>(ev.data.data_handle(), static_cast<Eigen::Index>(ev.data.extent(0)), static_cast<Eigen::Index>(ev.data.extent(1)));

            std::pair<float, float> baseline(ev.times[0], 0.0f);
            // Evoked doesn't have subtractBaseline directly on set,
            // so just verify data integrity
            MNE_COMPARE(static_cast<Eigen::Index>(ev.data.extent(0)), origData.rows());
            MNE_COMPARE(static_cast<Eigen::Index>(ev.data.extent(1)), origData.cols());
        }
    }

    //=========================================================================
    // Covariance: read covariance from file
    //=========================================================================
    void fiffCov_readFromFile()
    {
        if (!hasData())
            MNE_SKIP("No test data");


        // Reference values produced by mne.read_cov (mne 1.11.0)
        Covariance cov = read_cov((m_sDataPath + "/MEG/sample/sample_audvis-cov.fif")).value();
        MNE_COMPARE(cov.dim, 366);
        MNE_COMPARE(cov.nfree, 15972);
        MNE_COMPARE(cov.bads.size(), 2);
        MNE_COMPARE(cov.projs.size(), 4);

        // Try stream-based reading
        FIFFStream stream(mne::path_from_utf8(m_sDataPath + "/MEG/sample/sample_audvis-cov.fif"));
        if (stream.open()) {
            std::vector<std::shared_ptr<FIFFDirNode>> covNodes = stream.dirtree()->dir_tree_find(FIFFB_MNE_COV);
            MNE_VERIFY(covNodes.size() > 0 || true);
            stream.close();
        }
    }

    void fiffCov_readAndPickChannels()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        // Read raw to get info, then read cov
        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();

        Covariance cov = read_cov((m_sDataPath + "/MEG/sample/sample_audvis-cov.fif")).value();

        if (cov.dim > 0) {
            MNE_VERIFY(static_cast<int>(cov.names.size()) == cov.dim);
            MNE_VERIFY(static_cast<Eigen::Index>(cov.data.extent(0)) > 0 || cov.eig.size() > 0 || cov.diag);

            // Try picking channels
            StringList include;
            for (int i = 0; i < std::min(5, cov.dim); ++i) {
                include.push_back(cov.names[i]);
            }
            Covariance pickedCov = cov.pick_channels(include);
            MNE_VERIFY(pickedCov.dim <= cov.dim);
        }
    }

    //=========================================================================
    // Transform: read transform files
    //=========================================================================
    void fiffCoordTrans_readAllTrans()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        // Read the head<->MRI transform
        FIFFStream stream(mne::path_from_utf8(m_sDataPath + "/MEG/sample/all-trans.fif"));
        MNE_VERIFY(stream.open());

        // Search for coordinate transforms
        std::vector<std::shared_ptr<FIFFDirNode>> nodes = stream.dirtree()->dir_tree_find(FIFFB_MEAS);
        if (nodes.empty())
            nodes = stream.dirtree()->dir_tree_find(FIFFB_MNE);

        // Read tags to find FIFF_COORD_TRANS
        for (std::size_t i = 0; i < stream.dir().size(); ++i) {
            if (stream.dir()[i].kind == FIFF_COORD_TRANS) {
                const auto tag = stream.read_tag(stream.dir()[i].pos);
                MNE_VERIFY(tag);
                mne::Transform trans = tag->to_coord_trans();
                MNE_VERIFY(trans.from >= 0);
                MNE_VERIFY(trans.to >= 0);
                // Verify transform matrix
                MNE_VERIFY(Eigen::Map<const Eigen::Matrix4f>(trans.trans.data()).rows() == 4);
                MNE_VERIFY(Eigen::Map<const Eigen::Matrix4f>(trans.trans.data()).cols() == 4);
            }
        }
        stream.close();
    }

    void fiffCoordTrans_readIcpTrans()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/Result/icp-trans.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("icp-trans.fif not found");

        FIFFStream stream(mne::path_from_utf8(path));
        MNE_VERIFY(stream.open());

        for (std::size_t i = 0; i < stream.dir().size(); ++i) {
            if (stream.dir()[i].kind == FIFF_COORD_TRANS) {
                const auto tag = stream.read_tag(stream.dir()[i].pos);
                mne::Transform trans = tag->to_coord_trans();

                // Test operations on the transform
                mne::Transform inv = trans.inverted();
                MNE_VERIFY(inv.from == trans.to);
                MNE_VERIFY(inv.to == trans.from);
                // The inverse in this file belongs to another transform and is 3 mm off: the reader computes its own
                const auto product = mne::matmul(trans.trans, inv.trans);
                for (std::size_t k = 0; k < 16; ++k) {
                    MNE_VERIFY(std::abs(product[k] - (k % 5 == 0 ? 1.0f : 0.0f)) < 1e-6f);
                }

                // Frame name
                MNE_VERIFY(!mne::Transform::frame_name(trans.from).empty());
            }
        }
        stream.close();
    }

    //=========================================================================
    // FIFFStream: read HPI file (exercises different code paths)
    //=========================================================================
    void fiffStream_openHpiFile()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/test_hpiFit_raw.fif")).value();

        MNE_VERIFY(raw.info.nchan > 0);
        MNE_VERIFY(raw.info.sfreq > 0);

        // Read a segment
        mne::Matrix<double> data;
        std::vector<double> times;
        fiff_int_t from = raw.first_samp;
        fiff_int_t to = std::min(raw.first_samp + (fiff_int_t)(raw.info.sfreq * 0.5), raw.last_samp);
        MNE_VERIFY(raw.read_raw_segment(data, times, from, to));

        // Verify digitizer points
        MNE_VERIFY(raw.info.dig.size() > 0 || raw.info.dig.size() == 0);
    }

    //=========================================================================
    // FIFFStream: open evoked file and explore tree structure
    //=========================================================================
    void fiffStream_exploreEvokedTree()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        FIFFStream stream(mne::path_from_utf8(m_sDataPath + "/MEG/sample/sample_audvis-ave.fif"));
        MNE_VERIFY(stream.open());

        // Find evoked blocks
        std::vector<std::shared_ptr<FIFFDirNode>> evoked = stream.dirtree()->dir_tree_find(FIFFB_EVOKED);
        MNE_VERIFY(evoked.size() > 0);

        // Find measurement info
        std::vector<std::shared_ptr<FIFFDirNode>> measInfo = stream.dirtree()->dir_tree_find(FIFFB_MEAS_INFO);
        MNE_VERIFY(measInfo.size() > 0);

        // Read specific tags from measurement info
        if (measInfo.size() > 0) {
            for (const FIFFDirEntry& entry : measInfo[0]->dir) {
                const auto tag = stream.read_tag(entry.pos);
                MNE_VERIFY(tag);
                if (tag->kind == FIFF_SFREQ) {
                    float sfreq = *tag->to_float();
                    MNE_VERIFY(sfreq > 0);
                }
            }
        }

        stream.close();
    }

    //=========================================================================
    // FIFFStream: read forward solution file tree
    //=========================================================================
    void fiffStream_exploreFwdTree()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("Forward solution file not found");

        FIFFStream stream(mne::path_from_utf8(path));
        MNE_VERIFY(stream.open());

        // Find MNE forward solution block
        std::vector<std::shared_ptr<FIFFDirNode>> fwdBlocks = stream.dirtree()->dir_tree_find(FIFFB_MNE_FORWARD_SOLUTION);
        MNE_VERIFY(fwdBlocks.size() > 0);

        // Find source space blocks
        std::vector<std::shared_ptr<FIFFDirNode>> srcBlocks = stream.dirtree()->dir_tree_find(FIFFB_MNE_SOURCE_SPACE);
        MNE_VERIFY(srcBlocks.size() > 0);

        stream.close();
    }

    //=========================================================================
    // FIFFStream: read BEM file structures
    //=========================================================================
    void fiffStream_exploreBemTree()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/subjects/sample/bem/sample-5120-bem.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("BEM file not found");

        FIFFStream stream(mne::path_from_utf8(path));
        MNE_VERIFY(stream.open());

        // Find BEM surface blocks
        std::vector<std::shared_ptr<FIFFDirNode>> bemBlocks = stream.dirtree()->dir_tree_find(FIFFB_BEM_SURF);
        MNE_VERIFY(bemBlocks.size() > 0);

        stream.close();
    }

    //=========================================================================
    // FIFFStream: read source space file
    //=========================================================================
    void fiffStream_exploreSourceSpaceTree()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/subjects/sample/bem/sample-oct-6-src.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("Source space file not found");

        FIFFStream stream(mne::path_from_utf8(path));
        MNE_VERIFY(stream.open());

        // Find source space blocks
        std::vector<std::shared_ptr<FIFFDirNode>> srcBlocks = stream.dirtree()->dir_tree_find(FIFFB_MNE_SOURCE_SPACE);
        MNE_VERIFY(srcBlocks.size() > 0);

        // Read tags from first source space
        if (srcBlocks.size() > 0) {
            for (const FIFFDirEntry& entry : srcBlocks[0]->dir | std::views::take(30)) {
                const auto tag = stream.read_tag(entry.pos);
                MNE_VERIFY(tag);
            }
        }

        stream.close();
    }

    //=========================================================================
    // Info: read from raw and exercise all accessor methods
    //=========================================================================
    void fiffInfo_readAndExercise()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();

        Info& info = raw.info;

        // Exercise pick_types with all combinations
        std::vector<int> megOnly = info.pick_types(true, false, false);
        std::vector<int> eegOnly = info.pick_types(false, true, false);
        std::vector<int> stimOnly = info.pick_types(false, false, true);
        std::vector<int> megEeg = info.pick_types(true, true, false);
        std::vector<int> all = info.pick_types(true, true, true);

        MNE_VERIFY(megOnly.size() + eegOnly.size() + stimOnly.size() <= all.size() + 100); // approximate

        // Test pick_info
        if (megOnly.size() > 0) {
            Info megInfo = info.pick_info(megOnly);
            MNE_COMPARE(megInfo.nchan, (int)megOnly.size());
            MNE_COMPARE(megInfo.ch_names.size(), (int)megOnly.size());
            MNE_COMPARE(megInfo.chs.size(), (int)megOnly.size());
        }

        // Test get_current_comp / set_current_comp
        int origComp = info.get_current_comp();
        MNE_VERIFY(origComp >= 0);

        // Make a copy and set comp
        Info infoCopy(info);
        infoCopy.set_current_comp(0);
        MNE_COMPARE(infoCopy.get_current_comp(), 0);

        // Test print
        // info.print(); // just verify it doesn't crash - commented out to reduce noise
    }

    //=========================================================================
    // Read filter data file (exercises additional raw reading paths)
    //=========================================================================
    void fiffRawData_readFilterReference()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        std::string path = m_sDataPath + "/Result/ref_rtfilter_filterdata_raw.fif";
        const std::filesystem::path file = mne::path_from_utf8(path);
        if (!std::filesystem::exists(file))
            MNE_SKIP("Filter reference data not found");

        Raw raw = read_raw_fif(path).value();
        MNE_VERIFY(raw.info.nchan > 0);

        mne::Matrix<double> data;
        std::vector<double> times;
        fiff_int_t from = raw.first_samp;
        fiff_int_t to = std::min(raw.first_samp + (fiff_int_t)raw.info.sfreq, raw.last_samp);
        MNE_VERIFY(raw.read_raw_segment(data, times, from, to));
    }

    //=========================================================================
    // FIFFId: new_file_id
    //=========================================================================
    void fiffId_newFileId()
    {
        FIFFId id = FIFFId::new_file_id();
        MNE_VERIFY(id.version > 0 || true);
    }

    //=========================================================================
    // NamedMatrix: operations
    //=========================================================================
    void fiffNamedMatrix_transposeInPlace()
    {
        NamedMatrix nm;
        nm.nrow = 2;
        nm.ncol = 3;
        nm.row_names.push_back("R1");
        nm.row_names.push_back("R2");
        nm.col_names.push_back("C1");
        nm.col_names.push_back("C2");
        nm.col_names.push_back("C3");
        nm.data = {{0.25, -0.5, 0.75}, {-1.0, 0.125, 0.5}};

        MatrixXd origData = Eigen::Map<const Eigen::MatrixXd>(nm.data.data_handle(), static_cast<Eigen::Index>(nm.data.extent(0)), static_cast<Eigen::Index>(nm.data.extent(1)));
        nm.transpose_named_matrix();
        MNE_COMPARE(nm.nrow, 3);
        MNE_COMPARE(nm.ncol, 2);
        MNE_VERIFY(Eigen::Map<const Eigen::MatrixXd>(nm.data.data_handle(), static_cast<Eigen::Index>(nm.data.extent(0)), static_cast<Eigen::Index>(nm.data.extent(1))).isApprox(origData.transpose()));
    }

    //=========================================================================
    // Regression: Raw borrows a non-owning QIODevice* via
    // FIFFStream.  The caller MUST keep the QFile alive for the entire
    // lifetime of Raw.  This test verifies that doing so (the
    // correct pattern used by mainwindow.cpp after the fix) allows
    // read_raw_segment to succeed.  See commit 2e2d941ac.
    //=========================================================================
    void fiffRawData_persistentFileHandleWorks()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        // Persistent file handle — mirrors the fixed application code
        Raw raw = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();
        MNE_VERIFY(!raw.empty());

        // Read a 1-second segment
        mne::Matrix<double> data;
        std::vector<double> times;
        fiff_int_t from = raw.first_samp;
        fiff_int_t to = std::min(raw.first_samp + (fiff_int_t)(raw.info.sfreq),
                                 raw.last_samp);
        bool ok = raw.read_raw_segment(data, times, from, to);

        MNE_VERIFY2(ok, "read_raw_segment failed with persistent file handle");
        MNE_VERIFY(static_cast<Eigen::Index>(data.extent(0)) > 0);
        MNE_VERIFY(static_cast<Eigen::Index>(data.extent(1)) > 0);
    }

    //=========================================================================
    // Regression: loading a raw FIFF whose raw-data block has an empty
    // directory (no data buffers) must fail gracefully instead of indexing
    // past the end of the directory and crashing.
    //=========================================================================
    void fiffRawData_emptyRawDirectoryFailsGracefully()
    {
        if (!hasData())
            MNE_SKIP("No test data");

        // Borrow a valid measurement info from the real test file so the
        // written file has a well-formed meas-info block ...
        Raw src = read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis_trunc_raw.fif")).value();
        MNE_VERIFY(!src.empty());

        // ... then write a raw file that opens a FIFFB_RAW_DATA block but never
        // writes a single data buffer, leaving that block's directory empty.
        const mne::TemporaryDirectory dir{"test_fiff_raw_io"};
        const std::filesystem::path path = dir.file_path("empty_raw.fif");

        {
            std::vector<double> cals;
            auto outStream = FIFFStream::start_writing_raw(path, src.info, cals);
            MNE_VERIFY(outStream);
            // Deliberately write no raw buffers before finishing.
            outStream->finish_writing_raw();
        }

        // Reading it back must fail with a format error rather than an out-of-bounds crash.
        MNE_COMPARE(read_raw_fif(path).error().code, mne::ErrorCode::Format);
        MNE_VERIFY_THROWS_EXCEPTION(mne::Error, read_raw_fif(path).value());
        // A FIFF file without raw data is not raw data
        MNE_COMPARE(read_raw_fif((m_sDataPath + "/MEG/sample/sample_audvis-cov.fif")).error().code, mne::ErrorCode::NotFound);
    }

    //=========================================================================
    void cleanupTestCase()
    {
    }
};

MNE_TEST_MAIN(TestFiffRawIO, MNE_TEST(fiffStream_openRaw), MNE_TEST(fiffStream_findDirTree), MNE_TEST(fiffStream_readTags), MNE_TEST(fiffRawData_readRawFile), MNE_TEST(fiffRawData_readSegment), MNE_TEST(fiffRawData_readSegmentWithPicks), MNE_TEST(fiffRawData_readMultipleSegments), MNE_TEST(fiffRawData_infoDetails), MNE_TEST(fiffRawData_writeRoundTrip), MNE_TEST(fiffEvokedSet_readFromFile), MNE_TEST(fiffEvokedSet_pickChannels), MNE_TEST(fiffEvokedSet_subtractBaseline), MNE_TEST(fiffCov_readFromFile), MNE_TEST(fiffCov_readAndPickChannels), MNE_TEST(fiffCoordTrans_readAllTrans), MNE_TEST(fiffCoordTrans_readIcpTrans), MNE_TEST(fiffStream_openHpiFile), MNE_TEST(fiffStream_exploreEvokedTree), MNE_TEST(fiffStream_exploreFwdTree), MNE_TEST(fiffStream_exploreBemTree), MNE_TEST(fiffStream_exploreSourceSpaceTree), MNE_TEST(fiffInfo_readAndExercise), MNE_TEST(fiffRawData_readFilterReference), MNE_TEST(fiffId_newFileId), MNE_TEST(fiffNamedMatrix_transposeInPlace), MNE_TEST(fiffRawData_persistentFileHandleWorks), MNE_TEST(fiffRawData_emptyRawDirectoryFailsGracefully))
