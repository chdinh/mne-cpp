// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

#include "../common/mne_test.h"
#include <mne/base/temporary_directory.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <cstdint>
#include <utility>
#include <cmath>
#include <algorithm>
#include <mne/base/string_utils.h>
#include <Eigen/Dense>

#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/core/info.h>
#include <mne/core/info_base.h>
#include <mne/core/channel_info.h>
#include <mne/core/projection.h>
#include <mne/core/events.h>
#include <mne/io/fiff/fiff_events_io.h>
#include <mne/core/evoked.h>
#include <mne/core/evoked_set.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/core/raw.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/core/dig_point_set.h>
#include <mne/core/transform.h>
#include <mne/io/fiff/fiff_raw_io.h>

using namespace mne;
using namespace Eigen;

class TestFiffExtended
{
private:
    std::string dataPath;

    Info createSyntheticInfo(int nCh = 10)
    {
        Info info;
        info.sfreq = 1000.0f;
        info.highpass = 0.1f;
        info.lowpass = 100.0f;
        info.linefreq = 60.0f;

        for (int i = 0; i < nCh; ++i) {
            ChannelInfo ch;
            ch.ch_name = std::format("EEG {:03}", i + 1);
            ch.kind = FIFFV_EEG_CH;
            ch.chpos.coil_type = FIFFV_COIL_EEG;
            ch.unit = FIFF_UNIT_V;
            ch.cal = 1.0;
            ch.range = 1.0;
            info.chs.push_back(ch);
            info.ch_names.push_back(ch.ch_name);
        }
        info.nchan = nCh;
        return info;
    }

    Covariance createSyntheticCov(int dim = 5)
    {
        Covariance cov;
        cov.kind = FIFFV_MNE_NOISE_COV;
        cov.dim = dim;
        cov.diag = false;
        cov.nfree = 100;
        MatrixXd covData = MatrixXd::Identity(dim, dim) * 1e-12;
        // Add some off-diagonal elements
        for (int i = 0; i < dim - 1; ++i) {
            covData(i, i + 1) = 0.5e-12;
            covData(i + 1, i) = 0.5e-12;
        }
        {
            const Eigen::MatrixXd value = covData;
            cov.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
        }
        for (int i = 0; i < dim; ++i) {
            cov.names.push_back(std::format("EEG {:03}", i + 1));
        }
        return cov;
    }

public:
    void initTestCase()
    {
        dataPath = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";
    }

    // === Covariance tests ===
    void testCovarianceDefaultCtor()
    {
        Covariance cov;
        MNE_VERIFY(cov.empty());
    }

    void testCovarianceCopyCtor()
    {
        Covariance cov = createSyntheticCov(5);
        Covariance cov2(cov);
        MNE_COMPARE(cov2.dim, 5);
        MNE_COMPARE(cov2.names.size(), 5);
    }

    void testCovarianceAssignment()
    {
        Covariance cov = createSyntheticCov(5);
        Covariance cov2;
        cov2 = cov;
        MNE_COMPARE(cov2.dim, cov.dim);
        MNE_COMPARE(static_cast<Eigen::Index>(cov2.data.extent(0)), static_cast<Eigen::Index>(cov.data.extent(0)));
    }

    void testCovarianceClear()
    {
        Covariance cov = createSyntheticCov(5);
        cov.clear();
        MNE_VERIFY(cov.empty());
    }

    void testCovariancePickChannels()
    {
        Covariance cov = createSyntheticCov(5);
        StringList include;
        include.push_back("EEG 001");
        include.push_back("EEG 003");
        Covariance picked = cov.pick_channels(include);
        MNE_COMPARE(picked.dim, 2);
        MNE_COMPARE(picked.names.size(), 2);
        MNE_COMPARE(static_cast<Eigen::Index>(picked.data.extent(0)), 2);
        MNE_COMPARE(static_cast<Eigen::Index>(picked.data.extent(1)), 2);
    }

    void testCovariancePickChannelsExclude()
    {
        Covariance cov = createSyntheticCov(5);
        StringList exclude{"EEG 001"};
        Covariance picked = cov.pick_channels({}, exclude);
        MNE_COMPARE(picked.dim, 4);
    }

    void testCovarianceSave()
    {
        Covariance cov = createSyntheticCov(4);
        const mne::TemporaryDirectory dir{"test_fiff_extended"};
        const std::string tmpPath = mne::utf8_from_path(dir.file_path("cov.fif"));

        MNE_VERIFY(write_cov(tmpPath, cov));
        MNE_VERIFY(std::filesystem::file_size(mne::path_from_utf8(tmpPath)) > 0);
    }

    void testCovarianceGrandAverage()
    {
        Covariance cov1 = createSyntheticCov(3);
        cov1.nfree = 50;
        Covariance cov2 = createSyntheticCov(3);
        cov2.nfree = 100;
        cov2.data *= 2.0;

        std::vector<Covariance> covList;
        covList.push_back(cov1);
        covList.push_back(cov2);

        Covariance avg = Covariance::compute_grand_average(covList);
        MNE_COMPARE(avg.dim, 3);
        MNE_COMPARE(avg.nfree, 150);
        // Weighted average: (50*1e-12 + 100*2e-12) / 150 = 250e-12/150
        double expected = (50.0 * 1e-12 + 100.0 * 2e-12) / 150.0;
        MNE_VERIFY(std::abs((avg.data[0, 0]) - expected) < 1e-20);
    }

    void testCovarianceStreamOutput()
    {
        Covariance cov = createSyntheticCov(3);
        std::ostringstream oss;
        oss << cov;
        MNE_VERIFY(!oss.str().empty());
    }

    void testCovarianceFromSampleFile()
    {
        std::string covPath = dataPath + "/MEG/sample/sample_audvis-cov.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(covPath))) {
            MNE_SKIP("Sample covariance file not found");
        }
        Covariance cov = read_cov(covPath).value();
        MNE_VERIFY(!cov.empty());
        MNE_VERIFY(cov.dim > 0);
        MNE_VERIFY(cov.names.size() > 0);
    }

    void testCovarianceRegularize()
    {
        std::string covPath = dataPath + "/MEG/sample/sample_audvis-cov.fif";
        std::string rawPath = dataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(covPath)) || !std::filesystem::exists(mne::path_from_utf8(rawPath))) {
            MNE_SKIP("Sample data not found");
        }
        Covariance cov = read_cov(covPath).value();

        Raw raw = read_raw_fif(rawPath).value();

        Covariance reg = cov.regularize(raw.info, 0.1, 0.1, 0.1, true);
        MNE_COMPARE(reg.dim, cov.dim);
    }

    void testCovariancePrepareNoiseCov()
    {
        std::string covPath = dataPath + "/MEG/sample/sample_audvis-cov.fif";
        std::string rawPath = dataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(covPath)) || !std::filesystem::exists(mne::path_from_utf8(rawPath))) {
            MNE_SKIP("Sample data not found");
        }
        Covariance cov = read_cov(covPath).value();


        Raw raw = read_raw_fif(rawPath).value();

        // prepare_noise_cov requires only MEG+EEG channels that exist in both info and cov
        // Must also exclude bad channels since prepare_noise_cov excludes them internally
        std::vector<int> picks = raw.info.pick_types(true, true, false, {}, raw.info.bads);
        StringList chNames;
        for (int i = 0; i < std::ssize(picks); ++i) {
            if (std::ranges::contains(cov.names, raw.info.ch_names[picks[i]]))
                chNames.push_back(raw.info.ch_names[picks[i]]);
        }
        Covariance prepared = cov.prepare_noise_cov(raw.info, chNames);
        MNE_VERIFY(!prepared.empty());
    }

    // === Events tests ===
    void testEventsDefaultCtor()
    {
        Events events;
        MNE_COMPARE(events.num_events(), 0);
    }

    void testEventsWriteReadAsciiRoundTrip()
    {
        // Create events
        const mne::Matrix<int> eventData{{100, 0, 1}, {200, 0, 2}, {300, 0, 1}};

        Events events;
        events.events = eventData;

        const mne::TemporaryDirectory dir{"test_fiff_extended"};
        const std::string path = mne::utf8_from_path(dir.file_path("events.eve"));
        MNE_VERIFY(write_events_ascii(path, events, 1000.0f).has_value());

        const Events eventsRead = read_events_ascii(path).value();
        MNE_COMPARE(eventsRead.num_events(), 3);

        // Counting the events is not enough. The writer emits four fields per
        // line, the fourth being the trigger code that says which condition
        // the event marks, so the values have to survive the round trip too.
        MNE_COMPARE(static_cast<Eigen::Index>(eventsRead.events.extent(0)), 3);
        MNE_COMPARE(static_cast<Eigen::Index>(eventsRead.events.extent(1)), 3);
        for (int k = 0; k < static_cast<Eigen::Index>(eventData.extent(0)); ++k) {
            MNE_COMPARE((eventsRead.events[k, 0]), (eventData[k, 0]));
            MNE_COMPARE((eventsRead.events[k, 1]), (eventData[k, 1]));
            MNE_COMPARE((eventsRead.events[k, 2]), (eventData[k, 2]));
        }
    }

    void testEventsReadAsciiThreeFieldLines()
    {
        // Files written by other tools may omit the redundant onset column.
        // Those lines carry three integers and must still be understood.
        const mne::TemporaryDirectory dir{"test_fiff_extended"};
        const std::filesystem::path file = dir.file_path("three.eve");
        std::ofstream out(file);
        MNE_VERIFY(out.is_open());
        out << "  100   0   1\n  200   0   2\n";
        out.close();

        const Events eventsRead = read_events_ascii(file).value();
        MNE_COMPARE(eventsRead.num_events(), 2);
        MNE_COMPARE((eventsRead.events[0, 0]), 100);
        MNE_COMPARE((eventsRead.events[0, 2]), 1);
        MNE_COMPARE((eventsRead.events[1, 0]), 200);
        MNE_COMPARE((eventsRead.events[1, 2]), 2);
    }

    void testEventsWriteReadFifRoundTrip()
    {
        const mne::Matrix<int> eventData{{100, 0, 1}, {200, 0, 2}, {300, 0, 1}};

        Events events;
        events.events = eventData;

        const mne::TemporaryDirectory dir{"test_fiff_extended"};
        const std::string path = mne::utf8_from_path(dir.file_path("events-eve.fif"));
        MNE_VERIFY(write_events_fif(path, events).has_value());

        const Events eventsRead = read_events_fif(path).value();
        MNE_COMPARE(eventsRead.num_events(), 3);
    }

    // === Info tests ===
    void testInfoDefaultCtor()
    {
        Info info;
        MNE_COMPARE(info.nchan, -1);
    }

    void testInfoPickInfo()
    {
        Info info = createSyntheticInfo(10);
        std::vector<int> sel(3);
        sel = {0, 3, 7};
        Info picked = info.pick_info(sel);
        MNE_COMPARE(picked.nchan, 3);
        MNE_COMPARE(picked.chs.size(), 3);
        MNE_COMPARE(picked.ch_names.size(), 3);
        MNE_COMPARE(picked.ch_names[0], std::string("EEG 001"));
        MNE_COMPARE(picked.ch_names[1], std::string("EEG 004"));
    }

    void testInfoGetCurrentComp()
    {
        Info info = createSyntheticInfo(5);
        std::int32_t comp = info.get_current_comp();
        MNE_COMPARE(comp, 0); // No compensation set
    }

    void testInfoSetCurrentComp()
    {
        Info info = createSyntheticInfo(5);
        // set_current_comp(value) sets the comp field on MEG channels
        // Our channels are EEG so this should work but have no effect
        info.set_current_comp(3);
        // Static version
        std::vector<ChannelInfo> chs = info.chs;
        std::vector<ChannelInfo> result = Info::set_current_comp(chs, 0);
        MNE_COMPARE(result.size(), 5);
    }


    void testInfoWriteToStream()
    {
        Info info = createSyntheticInfo(5);
        std::vector<double> cals;
        auto pStream = FIFFStream::start_writing_raw(std::make_unique<mne::MemoryByteStream>(), info, cals);
        MNE_VERIFY(pStream);
        pStream->finish_writing_raw();
    }

    void testInfoFromRawFile()
    {
        std::string rawPath = dataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(rawPath))) {
            MNE_SKIP("Sample raw file not found");
        }
        Raw raw = read_raw_fif(rawPath).value();
        MNE_VERIFY(raw.info.nchan > 0);
        MNE_VERIFY(raw.info.sfreq > 0);

        // Test pick_info
        std::vector<int> sel(5);
        sel = {0, 1, 2, 3, 4};
        Info picked = raw.info.pick_info(sel);
        MNE_COMPARE(picked.nchan, 5);
    }

    // === Projection tests ===
    void testProjectionActivate()
    {
        Projection proj;
        proj.kind = FIFFV_MNE_PROJ_ITEM_EEG_AVREF;
        proj.active = false;
        proj.desc = "Average EEG reference";
        // Build a simple 2-channel projector
        NamedMatrix projData;
        projData.nrow = 1;
        projData.ncol = 3;
        projData.row_names.push_back("EEG avg");
        projData.col_names.push_back("EEG 001");
        projData.col_names.push_back("EEG 002");
        projData.col_names.push_back("EEG 003");
        projData.data = mne::filled_matrix<double>(1, 3, 1.0 / std::sqrt(3.0));
        proj.data = projData;

        std::vector<Projection> projList;
        projList.push_back(proj);

        Projection::activate_projs(projList);
        MNE_VERIFY(projList[0].active);
    }

    void testProjectionMakeProjector()
    {
        // Create a simple EEG average reference projector
        Projection proj;
        proj.kind = FIFFV_MNE_PROJ_ITEM_EEG_AVREF;
        proj.active = true;
        proj.desc = "Average EEG reference";

        NamedMatrix projData;
        projData.nrow = 1;
        projData.ncol = 3;
        projData.row_names.push_back("EEG avg");
        projData.col_names.push_back("EEG 001");
        projData.col_names.push_back("EEG 002");
        projData.col_names.push_back("EEG 003");
        projData.data = mne::filled_matrix<double>(1, 3, 1.0 / std::sqrt(3.0));
        proj.data = projData;

        std::vector<Projection> projList;
        projList.push_back(proj);

        StringList chNames;
        chNames.push_back("EEG 001");
        chNames.push_back("EEG 002");
        chNames.push_back("EEG 003");

        mne::Matrix<double> projMat;
        fiff_int_t nProj = Projection::make_projector(projList, chNames, projMat);

        MNE_VERIFY(nProj > 0);
        MNE_COMPARE(static_cast<Eigen::Index>(projMat.extent(0)), 3);
        MNE_COMPARE(static_cast<Eigen::Index>(projMat.extent(1)), 3);
    }

    // === EvokedSet tests ===
    void testEvokedSetReadFromFile()
    {
        std::string avePath = dataPath + "/MEG/sample/sample_audvis-ave.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(avePath))) {
            MNE_SKIP("Sample evoked file not found");
        }
        EvokedSet evokedSet = read_evokeds(mne::path_from_utf8(avePath)).value();
        MNE_VERIFY(evokedSet.evoked.size() > 0);
    }

    void testEvokedSetPickChannels()
    {
        std::string avePath = dataPath + "/MEG/sample/sample_audvis-ave.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(avePath))) {
            MNE_SKIP("Sample evoked file not found");
        }
        EvokedSet evokedSet = read_evokeds(mne::path_from_utf8(avePath)).value();

        StringList include;
        include.push_back(evokedSet.info.ch_names[0]);
        include.push_back(evokedSet.info.ch_names[1]);
        EvokedSet picked = evokedSet.pick_channels(include);
        MNE_COMPARE(picked.info.nchan, 2);
    }

    void testEvokedSetSubtractBaseline()
    {
        int nCh = 3, nSamples = 100;
        MatrixXd epoch = MatrixXd::Random(nCh, nSamples);
        // Add a known offset
        epoch.array() += 5.0;
        [[maybe_unused]] std::pair<float, float> baseline(0, 50);

        EvokedSet::subtractBaseline(mne::MatrixView<double>(epoch.data(), static_cast<std::size_t>(epoch.rows()), static_cast<std::size_t>(epoch.cols())), 0, 49);

        // Mean of baseline region (samples 0..49) per channel should be ~0
        for (int ch = 0; ch < nCh; ++ch) {
            double mean = epoch.row(ch).head(50).mean();
            MNE_VERIFY(std::abs(mean) < 1e-10);
        }
    }

    // === Raw tests ===
    void testRawClear()
    {
        std::string rawPath = dataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(rawPath))) {
            MNE_SKIP("Sample raw file not found");
        }
        Raw raw = read_raw_fif(rawPath).value();
        MNE_VERIFY(raw.info.nchan > 0);
        raw.clear();
        MNE_COMPARE(raw.info.nchan, -1);
    }

    void testRawReadSegment()
    {
        std::string rawPath = dataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(rawPath))) {
            MNE_SKIP("Sample raw file not found");
        }
        Raw raw = read_raw_fif(rawPath).value();

        mne::Matrix<double> data;
        std::vector<double> times;
        raw.read_raw_segment(data, times, raw.first_samp, raw.first_samp + 999);
        MNE_COMPARE(static_cast<Eigen::Index>(data.extent(1)), 1000);
        MNE_COMPARE(static_cast<Eigen::Index>(data.extent(0)), raw.info.nchan);
    }

    void testRawReadSegmentWithPicks()
    {
        std::string rawPath = dataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(rawPath))) {
            MNE_SKIP("Sample raw file not found");
        }
        Raw raw = read_raw_fif(rawPath).value();

        std::vector<int> sel(5);
        sel = {0, 1, 2, 3, 4};

        mne::Matrix<double> data;
        std::vector<double> times;
        raw.read_raw_segment(data, times, raw.first_samp, raw.first_samp + 499, sel);
        MNE_COMPARE(static_cast<Eigen::Index>(data.extent(0)), 5);
        MNE_COMPARE(static_cast<Eigen::Index>(data.extent(1)), 500);
    }

    void testRawSaveInfo()
    {
        std::string rawPath = dataPath + "/MEG/sample/sample_audvis_trunc_raw.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(rawPath))) {
            MNE_SKIP("Sample raw file not found");
        }
        Raw raw = read_raw_fif(rawPath).value();

        // Verify info was loaded correctly
        MNE_VERIFY(raw.info.nchan > 0);
        MNE_VERIFY(raw.info.sfreq > 0);
        MNE_VERIFY(!raw.info.chs.empty());
    }

    // === DigPointSet tests ===
    void testDigPointSetCtor()
    {
        DigPointSet dps;
        MNE_COMPARE(dps.size(), 0);
    }

    // === Transform tests ===
    void testTransformIdentity()
    {
        mne::Transform trans;
        MNE_VERIFY(Eigen::Map<const Eigen::Matrix4f>(trans.trans.data()).isIdentity(1e-10f));
    }
};

MNE_TEST_MAIN(TestFiffExtended, MNE_TEST(testCovarianceDefaultCtor), MNE_TEST(testCovarianceCopyCtor), MNE_TEST(testCovarianceAssignment), MNE_TEST(testCovarianceClear), MNE_TEST(testCovariancePickChannels), MNE_TEST(testCovariancePickChannelsExclude), MNE_TEST(testCovarianceSave), MNE_TEST(testCovarianceGrandAverage), MNE_TEST(testCovarianceStreamOutput), MNE_TEST(testCovarianceFromSampleFile), MNE_TEST(testCovarianceRegularize), MNE_TEST(testCovariancePrepareNoiseCov), MNE_TEST(testEventsDefaultCtor), MNE_TEST(testEventsWriteReadAsciiRoundTrip), MNE_TEST(testEventsReadAsciiThreeFieldLines), MNE_TEST(testEventsWriteReadFifRoundTrip), MNE_TEST(testInfoDefaultCtor), MNE_TEST(testInfoPickInfo), MNE_TEST(testInfoGetCurrentComp), MNE_TEST(testInfoSetCurrentComp), MNE_TEST(testInfoWriteToStream), MNE_TEST(testInfoFromRawFile), MNE_TEST(testProjectionActivate), MNE_TEST(testProjectionMakeProjector), MNE_TEST(testEvokedSetReadFromFile), MNE_TEST(testEvokedSetPickChannels), MNE_TEST(testEvokedSetSubtractBaseline), MNE_TEST(testRawClear), MNE_TEST(testRawReadSegment), MNE_TEST(testRawReadSegmentWithPicks), MNE_TEST(testRawSaveInfo), MNE_TEST(testDigPointSetCtor), MNE_TEST(testTransformIdentity))

#include <vector>
