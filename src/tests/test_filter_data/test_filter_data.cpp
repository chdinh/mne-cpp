// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

#include "../common/mne_test.h"
#include <filesystem>
#include <format>
#include <memory>
#include <vector>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <Eigen/Dense>

#include <mne/dsp/filter/filter_kernel.h>
#include <mne/dsp/filter/overlap_add_filter.h>
#include <mne/dsp/trigger_edge.h>
#include <mne/core/raw.h>
#include <mne/core/info.h>
#include <mne/io/fiff/fiff_raw_io.h>

using namespace mne;
using namespace Eigen;

class TestFilterData
{
private:
    RowVectorXi makePicks(int nCh)
    {
        RowVectorXi picks(nCh);
        for (int i = 0; i < nCh; ++i)
            picks(i) = i;
        return picks;
    }

public:
    //=========================================================================
    // filter_data - various filter types with explicit picks
    //=========================================================================
    void filterData_lpfMultiChannel()
    {
        int nCh = 4, N = 512;
        MatrixXd data = MatrixXd::Random(nCh, N);
        RowVectorXi picks = makePicks(nCh);

        MatrixXd filtered = filter_data(data, 0, 40.0, 0.0, 5.0, 1000.0, 128, 0, picks);
        MNE_COMPARE(filtered.rows(), nCh);
        MNE_COMPARE(filtered.cols(), N);
    }

    void filterData_hpfMultiChannel()
    {
        int nCh = 3, N = 512;
        MatrixXd data = MatrixXd::Random(nCh, N);
        RowVectorXi picks = makePicks(nCh);

        MatrixXd filtered = filter_data(data, 1, 0.0, 5.0, 2.0, 1000.0, 128, 0, picks);
        MNE_COMPARE(filtered.rows(), nCh);
    }

    void filterData_bpfMultiChannel()
    {
        int nCh = 3, N = 512;
        MatrixXd data = MatrixXd::Random(nCh, N);
        RowVectorXi picks = makePicks(nCh);

        MatrixXd filtered = filter_data(data, 2, 20.0, 10.0, 5.0, 1000.0, 128, 0, picks);
        MNE_COMPARE(filtered.rows(), nCh);
    }

    void filterData_withKernelObj()
    {
        int nCh = 3, N = 512;
        MatrixXd data = MatrixXd::Random(nCh, N);
        RowVectorXi picks = makePicks(nCh);

        FilterKernel fk("LPF", 0, 128, 0.2, 0.0, 0.01, 1000.0, 0);
        MatrixXd filtered = filter_data(data, fk, picks);
        MNE_COMPARE(filtered.rows(), nCh);

        // Default picks must mean every channel; Eigen's integer LinSpaced(n, 0, n) overruns only for n <= 2
        const MatrixXd twoChannels = data.topRows(2);
        const MatrixXd allChannels = filter_data(twoChannels, fk);
        MNE_VERIFY((allChannels - filtered.topRows(2)).cwiseAbs().maxCoeff() < 1e-12);
    }

    void filterData_keepOverhead()
    {
        int nCh = 2, N = 256;
        MatrixXd data = MatrixXd::Random(nCh, N);
        RowVectorXi picks = makePicks(nCh);

        FilterKernel fk("LPF", 0, 64, 0.2, 0.0, 0.01, 1000.0, 0);
        MatrixXd filtered = filter_data(data, fk, picks, true, true);
        MNE_COMPARE(filtered.rows(), nCh);
        MNE_VERIFY(filtered.cols() >= N);
    }

    //=========================================================================
    // filter_data_block
    //=========================================================================
    void filterDataBlock_multiChannel()
    {
        int nCh = 3, N = 256;
        MatrixXd data = MatrixXd::Random(nCh, N);
        RowVectorXi picks = makePicks(nCh);

        FilterKernel fk("LPF", 0, 32, 0.2, 0.0, 0.01, 1000.0, 0);
        MatrixXd filtered = filter_data_block(data, picks, fk, false);
        MNE_COMPARE(filtered.rows(), nCh);
    }

    void filterDataBlock_threaded()
    {
        int nCh = 4, N = 256;
        MatrixXd data = MatrixXd::Random(nCh, N);
        RowVectorXi picks = makePicks(nCh);

        FilterKernel fk("LPF", 0, 32, 0.2, 0.0, 0.01, 1000.0, 0);
        MatrixXd filtered = filter_data_block(data, picks, fk, true);
        MNE_COMPARE(filtered.rows(), nCh);
    }

    //=========================================================================
    // OverlapAddFilter - continuous streaming filter
    //=========================================================================
    void filterOverlapAdd_paramsCtor()
    {
        OverlapAddFilter filter;
        int nCh = 3;
        RowVectorXi picks = makePicks(nCh);

        MatrixXd block = MatrixXd::Random(nCh, 256);
        MatrixXd result = filter.calculate(block, 0, 40.0, 0.0, 5.0, 1000.0, 128, 0, picks);
        MNE_COMPARE(result.rows(), nCh);
    }

    void filterOverlapAdd_multipleBlocks()
    {
        OverlapAddFilter filter;
        int nCh = 3;
        RowVectorXi picks = makePicks(nCh);
        FilterKernel fk("LPF", 0, 32, 0.2, 0.0, 0.01, 1000.0, 0);

        for (int b = 0; b < 5; ++b) {
            MatrixXd block = MatrixXd::Random(nCh, 256);
            MatrixXd result = filter.calculate(block, fk, picks);
            MNE_COMPARE(result.rows(), nCh);
        }

        filter.reset();
    }

    //=========================================================================
    // DetectTrigger
    //=========================================================================
    void detectTrigger_flatSignal()
    {
        MatrixXd data = MatrixXd::Zero(1, 1000);
        MNE_VERIFY(detect_trigger_flanks_max(data, 0, 0, 0.5, true).empty());
    }

    void detectTrigger_singlePulse()
    {
        MatrixXd data = MatrixXd::Zero(1, 100);
        data(0, 50) = 1.0;
        data(0, 51) = 1.0;
        data(0, 52) = 1.0;

        MNE_VERIFY(detect_trigger_flanks_max(data, 0, 0, 0.5, true) == (std::vector<TriggerEdge>{{50, 1.0}}));
    }

    void detectTrigger_gradient()
    {
        MatrixXd data = MatrixXd::Zero(1, 100);
        for (int i = 0; i < 100; ++i) {
            data(0, i) = (i < 50) ? 0.0 : 1.0;
        }

        const auto triggers = detect_trigger_flanks_grad(data, std::vector<int>{0}, 0, 0.5, TriggerEdgeDirection::Rising);
        MNE_VERIFY(triggers.at(0) == (std::vector<TriggerEdge>{{50, 1.0}}));
    }

    //=========================================================================
    // filter_file from raw data
    //=========================================================================
    void filterFile_fromRawData()
    {
        const std::filesystem::path rawPath = mne::executable_dir() / ".." / "resources" / "data" / "mne-cpp-test-data" / "MEG" / "sample" / "sample_audvis_trunc_raw.fif";
        if (!std::filesystem::exists(rawPath)) {
            MNE_SKIP("Sample raw file not found");
        }
        auto raw = std::make_shared<Raw>(read_raw_fif(rawPath).value());

        mne::TemporaryDirectory tmpDir;
        MNE_VERIFY(tmpDir.is_valid());
        const std::filesystem::path outPath = tmpDir.file_path("filtered.fif");

        RowVectorXi picks(3);
        picks << 0, 1, 2;
        FilterKernel fk("LPF", 0, 64, 0.2, 0.0, 0.01, raw->info.sfreq, 0);
        bool ok = filter_file(outPath, raw, fk, picks);
        MNE_VERIFY(ok);

        // Same samples, and the channels not picked are copied unchanged at their own times
        Raw filtered = read_raw_fif(outPath).value();
        MNE_COMPARE(filtered.first_samp, raw->first_samp);
        MNE_COMPARE(filtered.last_samp, raw->last_samp);
        MatrixXd a, b, t;
        MNE_VERIFY(raw->read_raw_segment(a, t, raw->first_samp, raw->last_samp));
        MNE_VERIFY(filtered.read_raw_segment(b, t, raw->first_samp, raw->last_samp));
        const int stim = static_cast<int>(mne::index_of(raw->info.ch_names, "STI 014"));
        MNE_VERIFY(stim >= 0);
        MNE_COMPARE(b.row(stim), a.row(stim));
        MNE_VERIFY((b.row(3) - a.row(3)).cwiseAbs().maxCoeff() <= 1e-6 * a.row(3).cwiseAbs().maxCoeff());
        // Block-wise overlap-add gives the picked channels the same values as filtering the whole recording at once
        const MatrixXd whole = filter_data(a.topRows(3), fk, picks, false, false);
        MNE_COMPARE(whole.cols(), a.cols());
        MNE_VERIFY2((b.topRows(3) - whole).cwiseAbs().maxCoeff() <= 1e-4 * whole.cwiseAbs().maxCoeff(),
                    std::format("{}", (b.topRows(3) - whole).cwiseAbs().maxCoeff() / whole.cwiseAbs().maxCoeff()));

        MNE_VERIFY(!filter_file(tmpDir.file_path("no/such/dir/out.fif"), raw, fk, picks));
    }
};

MNE_TEST_MAIN(TestFilterData, MNE_TEST(filterData_lpfMultiChannel), MNE_TEST(filterData_hpfMultiChannel), MNE_TEST(filterData_bpfMultiChannel), MNE_TEST(filterData_withKernelObj), MNE_TEST(filterData_keepOverhead), MNE_TEST(filterDataBlock_multiChannel), MNE_TEST(filterDataBlock_threaded), MNE_TEST(filterOverlapAdd_paramsCtor), MNE_TEST(filterOverlapAdd_multipleBlocks), MNE_TEST(detectTrigger_flatSignal), MNE_TEST(detectTrigger_singlePulse), MNE_TEST(detectTrigger_gradient), MNE_TEST(filterFile_fromRawData))
