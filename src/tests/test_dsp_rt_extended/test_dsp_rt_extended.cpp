// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

#include "../common/mne_test.h"
#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <span>
#include <mne/dsp/trigger_edge.h>
#include <mne/dsp/filter/parks_mcclellan.h>
#include <mne/dsp/filter/filter_kernel.h>
#include <mne/dsp/filter/overlap_add_filter.h>
#include <numbers>
#include <vector>
#include <string>
#include <map>

using namespace mne;
using namespace Eigen;

class TestRtProcessingExtended
{
public:
    // ==================== DetectTrigger tests ====================
    void testDetectTriggerFlanksMaxSingleChannel()
    {
        MatrixXd data = MatrixXd::Zero(1, 200);
        data.block(0, 50, 1, 3).setConstant(5.0);
        data.block(0, 150, 1, 2).setConstant(5.0);

        // The burst length skips the rest of each pulse; the offset index shifts the reported samples
        const std::vector<TriggerEdge> triggers = detect_trigger_flanks_max(data, 0, 1000, 1.0, true, 5);
        MNE_VERIFY(triggers == (std::vector<TriggerEdge>{{1050, 5.0}, {1150, 5.0}}));
    }

    void testDetectTriggerFlanksMaxMultiChannel()
    {
        MatrixXd data = MatrixXd::Zero(3, 200);
        data.block(1, 70, 1, 3).setConstant(10.0);
        data(2, 120) = 4.0;

        const auto triggers = detect_trigger_flanks_max(data, std::vector<int>{1, 2}, 0, 1.0, true, 5);
        MNE_VERIFY(triggers.at(1) == (std::vector<TriggerEdge>{{70, 10.0}}));
        MNE_VERIFY(triggers.at(2) == (std::vector<TriggerEdge>{{120, 4.0}}));
    }

    void testDetectTriggerFlanksGradSingleChannel()
    {
        MatrixXd data = MatrixXd::Zero(1, 200);
        data.block(0, 50, 1, 5).setConstant(10.0);

        const auto triggers = detect_trigger_flanks_grad(data, 0, 0, 1.0, TriggerEdgeDirection::Rising, 5);
        MNE_VERIFY(triggers == (std::vector<TriggerEdge>{{50, 10.0}}));

        // A change has no offset: a 2 V step on a line idling at 5 V is found
        MatrixXd idling = MatrixXd::Constant(1, 200, 5.0);
        idling.rightCols(100).array() += 2.0;
        MNE_VERIFY(detect_trigger_flanks_grad(idling, 0, 0, 1.0, TriggerEdgeDirection::Rising, 5) == (std::vector<TriggerEdge>{{100, 2.0}}));
    }

    void testDetectTriggerFlanksGradFalling()
    {
        MatrixXd data = MatrixXd::Constant(1, 200, 10.0);
        data.rightCols(150).setZero();

        const auto triggers = detect_trigger_flanks_grad(data, 0, 0, 1.0, TriggerEdgeDirection::Falling, 5);
        MNE_VERIFY(triggers == (std::vector<TriggerEdge>{{50, 10.0}}));
    }

    void testDetectTriggerFlanksGradMultiChannel()
    {
        MatrixXd data = MatrixXd::Zero(3, 200);
        data.block(2, 80, 1, 5).setConstant(10.0);
        data.block(0, 30, 1, 5).setConstant(3.0);

        const auto triggers = detect_trigger_flanks_grad(data, std::vector<int>{2, 0}, 0, 1.0, TriggerEdgeDirection::Rising, 5);
        MNE_VERIFY(triggers.at(2) == (std::vector<TriggerEdge>{{80, 10.0}}));
        MNE_VERIFY(triggers.at(0) == (std::vector<TriggerEdge>{{30, 3.0}}));
    }

    void testDetectTriggerFlanksRejectsChannelsOutsideTheData()
    {
        // Row index == rows() is outside the data; for a single-row matrix it would alias the next column
        MatrixXd data = MatrixXd::Zero(1, 200);
        data(0, 100) = 5.0;
        MNE_VERIFY(detect_trigger_flanks_max(data, 1, 0, 1.0, false, 5).empty());
        MNE_VERIFY(detect_trigger_flanks_grad(data, 1, 0, 1.0, TriggerEdgeDirection::Rising, 5).empty());

        // An invalid channel must not stop detection on the channels listed after it
        const std::vector<int> channels{1, 0};
        const auto max = detect_trigger_flanks_max(data, channels, 0, 1.0, false, 5);
        MNE_VERIFY(max.at(1).empty());
        MNE_VERIFY(max.at(0) == (std::vector<TriggerEdge>{{100, 5.0}}));
        const auto grad = detect_trigger_flanks_grad(data, channels, 0, 1.0, TriggerEdgeDirection::Rising, 5);
        MNE_VERIFY(grad.at(1).empty());
        MNE_VERIFY(grad.at(0) == (std::vector<TriggerEdge>{{100, 5.0}}));
    }

    void testFindTriggerFlanksIntoCallerStorage()
    {
        // The per-block kernels find a strided row of a block, stop when the storage is full and allocate nothing
        MatrixXd data = MatrixXd::Zero(2, 200);
        data.block(1, 20, 1, 3).setConstant(5.0);
        data.block(1, 90, 1, 3).setConstant(6.0);
        data.block(1, 160, 1, 3).setConstant(7.0);
        const Map<const RowVectorXd, 0, InnerStride<>> row(data.data() + 1, data.cols(), InnerStride<>(data.rows()));
        std::array<TriggerEdge, 2> flanks{};
        MNE_COMPARE(find_trigger_flanks_max(row, 500, 1.0, false, 5, flanks), std::size_t(2));
        MNE_VERIFY(flanks[0] == (TriggerEdge{520, 5.0}) && flanks[1] == (TriggerEdge{590, 6.0}));
        MNE_VERIFY(detect_trigger_flanks_max(data, 1, 500, 1.0, false, 5) == (std::vector<TriggerEdge>{{520, 5.0}, {590, 6.0}, {660, 7.0}}));

        MNE_COMPARE(find_trigger_flanks_grad(row, 0, 1.0, TriggerEdgeDirection::Falling, 5, flanks), std::size_t(2));
        MNE_VERIFY(flanks[0] == (TriggerEdge{23, 5.0}) && flanks[1] == (TriggerEdge{93, 6.0}));
        MNE_COMPARE(find_trigger_flanks_grad(row, 0, 1.0, TriggerEdgeDirection::Rising, 5, std::span<TriggerEdge>()), std::size_t(0));

        // Without a burst length every sample of a pulse is a flank; the whole-row function sizes for that
        MNE_COMPARE(detect_trigger_flanks_max(data, 1, 0, 1.0, false, 0).size(), std::size_t(9));
    }

    void testToEventMatrix()
    {
        // One event matrix per channel, in channel order: sample, 0, trigger value
        const std::map<int, std::vector<TriggerEdge>> triggers{{0, {{100, 5.0}, {200, 10.0}}}, {1, {{300, 2.0}}}};
        const std::vector<MatrixXi> events = to_event_matrix(triggers);
        MNE_COMPARE(events.size(), std::size_t(2));
        MNE_VERIFY(events[0] == (MatrixXi(2, 3) << 100, 0, 5, 200, 0, 10).finished());
        MNE_VERIFY(events[1] == (MatrixXi(1, 3) << 300, 0, 2).finished());
    }

    // ==================== ParksMcClellan tests ====================

    void testParksMcClellanLPF()
    {
        int numTaps = 51;
        double omegaC = 0.25; // Cutoff at Nyquist/4
        ParksMcClellan pm(numTaps, omegaC, 0.0, 0.01, ParksMcClellan::LPF);
        // Verify coefficients exist and have correct length
        MNE_COMPARE(static_cast<int>(pm.coefficients.size()), numTaps);
        // Coefficients should be symmetric (linear phase FIR)
        for (int i = 0; i < numTaps / 2; ++i) {
            MNE_VERIFY(std::abs(pm.coefficients[i] - pm.coefficients[numTaps - 1 - i]) < 1e-10);
        }
    }

    void testParksMcClellanHPF()
    {
        int numTaps = 51; // Must be odd for HPF
        double omegaC = 0.25;
        ParksMcClellan pm(numTaps, omegaC, 0.0, 0.01, ParksMcClellan::HPF);
        MNE_COMPARE(static_cast<int>(pm.coefficients.size()), numTaps);
    }

    void testParksMcClellanBPF()
    {
        int numTaps = 51;
        double omegaC = 0.25;
        double bw = 0.1;
        ParksMcClellan pm(numTaps, omegaC, bw, 0.01, ParksMcClellan::BPF);
        MNE_COMPARE(static_cast<int>(pm.coefficients.size()), numTaps);
    }

    void testParksMcClellanNOTCH()
    {
        int numTaps = 51;
        double omegaC = 0.25;
        double bw = 0.1;
        ParksMcClellan pm(numTaps, omegaC, bw, 0.01, ParksMcClellan::NOTCH);
        MNE_COMPARE(static_cast<int>(pm.coefficients.size()), numTaps);
    }

    void testParksMcClellanDifferentTapSizes()
    {
        // Test various tap sizes
        for (int taps : {11, 21, 31, 65, 101}) {
            ParksMcClellan pm(taps, 0.3, 0.0, 0.01, ParksMcClellan::LPF);
            MNE_COMPARE(static_cast<int>(pm.coefficients.size()), taps);
        }
    }

    // ==================== FilterKernel tests ====================
    void testFilterKernelDefaultCtor()
    {
        FilterKernel fk;
        MNE_COMPARE(fk.name(), std::string("Unknown"));
    }

    void testFilterKernelLPF()
    {
        FilterKernel fk("TestLPF",
                        0,      // LPF type
                        64,     // filter order
                        0.1,    // center frequency (normed to sFreq/2)
                        0.0,    // bandwidth (ignored for LPF)
                        0.01,   // transition bandwidth
                        1000.0, // sampling frequency
                        0);     // design method = Parks-McClellan

        MNE_COMPARE(fk.name(), std::string("TestLPF"));
        MNE_VERIFY(fk.filter_order() > 0);
        MNE_VERIFY(fk.sampling_frequency() > 0);
        MNE_VERIFY(fk.coefficients().size() > 0);
    }

    void testFilterKernelHPF()
    {
        FilterKernel fk("TestHPF", 1, 64, 0.3, 0.0, 0.01, 1000.0, 0);
        MNE_COMPARE(fk.name(), std::string("TestHPF"));
        MNE_VERIFY(fk.coefficients().size() > 0);
    }

    void testFilterKernelBPF()
    {
        FilterKernel fk("TestBPF", 2, 64, 0.25, 0.1, 0.01, 1000.0, 0);
        MNE_COMPARE(fk.name(), std::string("TestBPF"));
    }

    void testFilterKernelGetters()
    {
        FilterKernel fk("TestFilter", 0, 64, 0.1, 0.0, 0.01, 1000.0, 0);
        MNE_COMPARE(fk.name(), std::string("TestFilter"));
        MNE_VERIFY(fk.sampling_frequency() - 1000.0 < 0.1);
        MNE_VERIFY(fk.filter_order() > 0);
        MNE_VERIFY(!fk.short_description().empty());

        MNE_COMPARE(fk.design_method().name(), std::string("Cosine"));
        MNE_COMPARE(fk.filter_type().name(), std::string("LPF"));
    }

    void testFilterKernelSetters()
    {
        FilterKernel fk;
        fk.set_design_method(1);
        fk.set_filter_type(1);
        MNE_COMPARE(fk.design_method().name(), std::string("Tschebyscheff"));
        MNE_COMPARE(fk.filter_type().name(), std::string("HPF"));

        // Unknown indices (e.g. index_of() of an unknown name) fall back to the first entry
        fk.set_design_method(-1);
        fk.set_filter_type(99);
        MNE_COMPARE(fk.design_method().name(), std::string("Cosine"));
        MNE_COMPARE(fk.filter_type().name(), std::string("LPF"));
    }

    void testFilterKernelPrepareFilter()
    {
        // Coefficients are transformed for the next power of two that holds data plus filter
        FilterKernel fk("TestLPF", 0, 64, 0.1, 0.0, 0.01, 1000.0, 0);
        fk.prepare_filter(256);
        MNE_COMPARE(fk.fft_coefficients().cols(), Eigen::Index(512 / 2 + 1));
    }

    void testFilterKernelApplyConvFilter()
    {
        FilterKernel fk("TestLPF", 0, 32, 0.1, 0.0, 0.01, 1000.0, 0);
        RowVectorXd signal = RowVectorXd::Random(256);
        RowVectorXd filtered = fk.apply_conv_filter(signal, false);
        MNE_VERIFY(filtered.size() > 0);
    }

    void testFilterKernelApplyFftFilter()
    {
        FilterKernel fk("TestLPF", 0, 32, 0.1, 0.0, 0.01, 1000.0, 0);
        fk.prepare_filter(256);
        RowVectorXd signal = RowVectorXd::Random(256);
        fk.apply_fft_filter(signal, false);
        // signal is filtered in-place
        MNE_VERIFY(signal.size() == 256);
    }

    // ==================== Filter function tests ====================
    void testFilterDataWithParameters()
    {
        int nCh = 3, nSamples = 512;
        MatrixXd data = MatrixXd::Random(nCh, nSamples);

        // LPF at 100 Hz, sFreq 1000
        MatrixXd filtered = filter_data(data, 0, 100.0, 0.0, 5.0, 1000.0, 64, 0);
        MNE_COMPARE(filtered.rows(), nCh);
        MNE_VERIFY(filtered.cols() > 0);
    }

    void testFilterDataWithKernel()
    {
        int nCh = 3, nSamples = 512;
        MatrixXd data = MatrixXd::Random(nCh, nSamples);

        FilterKernel fk("LPF", 0, 64, 0.2, 0.0, 0.01, 1000.0, 0);
        // Provide explicit picks to avoid LinSpaced bug
        RowVectorXi picks(nCh);
        for (int i = 0; i < nCh; ++i)
            picks(i) = i;
        MatrixXd filtered = filter_data(data, fk, picks);
        MNE_COMPARE(filtered.rows(), nCh);
    }

    void testFilterDataBlock()
    {
        int nCh = 3, nSamples = 256;
        MatrixXd data = MatrixXd::Random(nCh, nSamples);

        FilterKernel fk("LPF", 0, 32, 0.2, 0.0, 0.01, 1000.0, 0);
        // Provide explicit picks to avoid LinSpaced bug with empty picks
        RowVectorXi picks(nCh);
        for (int i = 0; i < nCh; ++i)
            picks(i) = i;
        MatrixXd filtered = filter_data_block(data, picks, fk, false);
        MNE_COMPARE(filtered.rows(), nCh);
    }

    void testFilterDataLowPassEffect()
    {
        // Create a signal with low freq + high freq component
        int nSamples = 1024;
        int nCh = 3;
        double sFreq = 1000.0;
        MatrixXd data(nCh, nSamples);
        for (int i = 0; i < nSamples; ++i) {
            double t = i / sFreq;
            data(0, i) = std::sin(2.0 * std::numbers::pi * 10.0 * t) +
                std::sin(2.0 * std::numbers::pi * 200.0 * t);
            data(1, i) = data(0, i);
            data(2, i) = data(0, i);
        }

        // Provide explicit picks to avoid LinSpaced bug in filter_data
        RowVectorXi picks(nCh);
        for (int i = 0; i < nCh; ++i)
            picks(i) = i;

        // Low-pass at 50 Hz
        MatrixXd filtered = filter_data(data, 0, 50.0, 0.0, 5.0, sFreq, 128, 0, picks);

        // The 200 Hz component should be attenuated
        double origVar = data.block(0, 256, 1, 512).squaredNorm() / 512.0;
        double filtVar = filtered.block(0, 256, 1, 512).squaredNorm() / 512.0;
        MNE_VERIFY(filtVar < origVar);
    }

    void testFilterOverlapAdd()
    {
        FilterKernel fk("LPF", 0, 32, 0.2, 0.0, 0.01, 1000.0, 0);
        OverlapAddFilter filter;

        int nCh = 2;
        RowVectorXi picks(nCh);
        for (int i = 0; i < nCh; ++i)
            picks(i) = i;

        // Process two blocks with explicit picks
        MatrixXd block1 = MatrixXd::Random(nCh, 256);
        MatrixXd result1 = filter.calculate(block1, fk, picks);
        MNE_COMPARE(result1.rows(), nCh);

        MatrixXd block2 = MatrixXd::Random(nCh, 256);
        MatrixXd result2 = filter.calculate(block2, fk, picks);
        MNE_COMPARE(result2.rows(), nCh);

        // After a reset the next block is filtered like a first block
        filter.reset();
        OverlapAddFilter fresh;
        MNE_COMPARE(filter.calculate(block2, fk, picks), fresh.calculate(block2, fk, picks));
    }

    void testFilterOverlapAddWithPicks()
    {
        FilterKernel fk("LPF", 0, 32, 0.2, 0.0, 0.01, 1000.0, 0);
        OverlapAddFilter filter;

        RowVectorXi picks(2);
        picks << 0, 2;

        MatrixXd block = MatrixXd::Random(3, 256);
        MatrixXd result = filter.calculate(block, fk, picks);
        MNE_COMPARE(result.rows(), 3);
    }
};

MNE_TEST_MAIN(TestRtProcessingExtended, MNE_TEST(testDetectTriggerFlanksMaxSingleChannel), MNE_TEST(testDetectTriggerFlanksMaxMultiChannel), MNE_TEST(testDetectTriggerFlanksGradSingleChannel), MNE_TEST(testDetectTriggerFlanksGradFalling), MNE_TEST(testDetectTriggerFlanksGradMultiChannel), MNE_TEST(testDetectTriggerFlanksRejectsChannelsOutsideTheData), MNE_TEST(testFindTriggerFlanksIntoCallerStorage), MNE_TEST(testToEventMatrix), MNE_TEST(testParksMcClellanLPF), MNE_TEST(testParksMcClellanHPF), MNE_TEST(testParksMcClellanBPF), MNE_TEST(testParksMcClellanNOTCH), MNE_TEST(testParksMcClellanDifferentTapSizes), MNE_TEST(testFilterKernelDefaultCtor), MNE_TEST(testFilterKernelLPF), MNE_TEST(testFilterKernelHPF), MNE_TEST(testFilterKernelBPF), MNE_TEST(testFilterKernelGetters), MNE_TEST(testFilterKernelSetters), MNE_TEST(testFilterKernelPrepareFilter), MNE_TEST(testFilterKernelApplyConvFilter), MNE_TEST(testFilterKernelApplyFftFilter), MNE_TEST(testFilterDataWithParameters), MNE_TEST(testFilterDataWithKernel), MNE_TEST(testFilterDataBlock), MNE_TEST(testFilterDataLowPassEffect), MNE_TEST(testFilterOverlapAdd), MNE_TEST(testFilterOverlapAddWithPicks))
