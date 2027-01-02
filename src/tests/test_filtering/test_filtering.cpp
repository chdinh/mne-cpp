//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2019-2026 MNE-CPP Authors
 *
 * @file     test_filtering.cpp
 * @author   Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Ruben Doerfel <doerfelruben@aol.com>
 * @since    0.1.0
 * @date     12, 2019
 * @brief     test for filter_data function that calls rtproceesing and utils library.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/log.h>
#include <math.h>
#include <mne/io/io.h>
#include <mne/dsp/filter/filter_kernel.h>
#include <mne/dsp/filter/overlap_add_filter.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Dense>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <format>
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * DECLARE CLASS TestFiltering
 *
 * @brief The TestFiltering class provides read filter read fiff verification tests
 *
 */
/**
 * The filter of the reference: the middle @p taps of the 8193 coefficients of mne.filter.design_mne_c_filter(), whose
 * band-pass rises and falls as cos^2 over @p transition Hz. Written out as the cosine sum of its frequency response.
 */
RowVectorXd reference_kernel(int taps, double low, double high, double transition, double sfreq)
{
    constexpr int length = 8193;
    constexpr int bins = length / 2 + 1;
    const double perHz = (bins - 1) / (0.5 * sfreq);
    const int width = (static_cast<int>(perHz * transition) + 1) / 2;
    const auto response = [&](int bin) {
        // 0 at width bins below an edge, 1 at width bins above it
        const auto rise = [&](double edge) {
            return std::clamp((bin - static_cast<int>(perHz * edge)) / static_cast<double>(width), -1.0, 1.0);
        };
        const double passes = std::pow(std::sin(std::numbers::pi / 4.0 * (rise(low) + 1.0)), 2);
        const double stops = std::pow(std::cos(std::numbers::pi / 4.0 * (rise(high) + 1.0)), 2);
        return passes * stops;
    };
    RowVectorXd kernel = RowVectorXd::Zero(taps);
    for (int bin = 1; bin < bins; ++bin) {
        if (const double gain = response(bin); gain != 0.0) {
            for (int tap = 0; tap < taps; ++tap) {
                kernel[tap] += 2.0 * gain * std::cos(2.0 * std::numbers::pi * bin * (tap - taps / 2) / length) / length;
            }
        }
    }
    return kernel;
}

//=============================================================================================================

class TestFiltering
{
public:
    TestFiltering();

public:
    void initTestCase();
    void compareData();
    void compareTimes();
    void designsAFlatPassband();
    void cleanupTestCase();

private:
    double dEpsilon;
    int iOrder;

    mne::Matrix<double> mFirstInData;
    std::vector<double> mFirstInTimes;
    mne::Matrix<double> mFirstFiltered;

    MatrixXd mRefInData;
    std::vector<double> mRefInTimes;
    mne::Matrix<double> mRefFiltered;
};

//=============================================================================================================

TestFiltering::TestFiltering()
: dEpsilon(0.000001)
{
}

//=============================================================================================================

void TestFiltering::initTestCase()
{
    Log::debug("Epsilon {}", dEpsilon);

    const std::filesystem::path t_fileOut = mne::path_from_utf8(mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/rtfilter_filterdata_out_raw.fif");

    // Filter in Python is created with following function: mne.filter.design_mne_c_filter(raw.info['sfreq'], 5, 10, 1, 1)
    // This will create a filter with with 8193 elements/taps/Order. In order to be concise with the MNE-CPP implementation
    // the filter is cut to the Order used in mne-cpp (1024, see below). reference_kernel() gives the same coefficients.
    // The actual filtering was performed with the function: mne.filter._overlap_add_filter(dataIn, filter_python, phase = 'linear')

    // Make sure test folder exists
    std::error_code error;
    std::filesystem::create_directory(t_fileOut.parent_path(), error);

    //*********************************************************************************************************
    // First Read, Filter & Write
    //*********************************************************************************************************

    printf(">>>>>>>>>>>>>>>>>>>>>>>>> Read, Filter & Write >>>>>>>>>>>>>>>>>>>>>>>>>\n");

    // Setup for reading the raw data
    Raw rawFirstInRaw;
    rawFirstInRaw = read_raw_fif(mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif").value();

    // The good MEG channels; the reference leaves the EEG and the channel marked bad unfiltered
    std::vector<int> vPicks = rawFirstInRaw.info.pick_types(true, false, false, {}, rawFirstInRaw.info.bads);
    std::vector<double> vCals;
    auto outfid = FIFFStream::start_writing_raw(t_fileOut, rawFirstInRaw.info, vCals);

    //   Set up the reading parameters
    //   To read the whole file at once set

    fiff_int_t from = rawFirstInRaw.first_samp;
    fiff_int_t to = rawFirstInRaw.last_samp;

    // initialize filter settings
    const std::string sFilterName = "example_cosine";
    double dSFreq = rawFirstInRaw.info.sfreq;
    double dCenterfreq = 10;
    double dBandwidth = 10;
    double dTransition = 1;
    iOrder = 1024;

    MatrixXd mDataFiltered;

    // Reading
    if (!rawFirstInRaw.read_raw_segment(mFirstInData, mFirstInTimes, from, to)) {
        printf("error during read_raw_segment\n");
    }

    // Filtering
    printf("Filtering...");
    FilterKernel kernel;
    kernel.set_filter_order(iOrder);
    kernel.set_coefficients(reference_kernel(iOrder, dCenterfreq - dBandwidth / 2, dCenterfreq + dBandwidth / 2, dTransition, dSFreq));
    const MatrixXd filtered = mne::filter_data(Eigen::Map<const Eigen::MatrixXd>(mFirstInData.data_handle(), static_cast<Eigen::Index>(mFirstInData.extent(0)), static_cast<Eigen::Index>(mFirstInData.extent(1))), kernel, vPicks);
    printf("[done]\n");

    // Writing
    printf("Writing...");
    outfid->write_int(FIFF_FIRST_SAMPLE, &from);
    MNE_VERIFY(outfid->write_raw_buffer(mne::MatrixView<const double>(filtered.data(), static_cast<std::size_t>(filtered.rows()), static_cast<std::size_t>(filtered.cols())), vCals));
    printf("[done]\n");

    outfid->finish_writing_raw();

    // Read filtered data from the filtered output file to check if read and write is working correctly
    Raw rawSecondInRaw;
    rawSecondInRaw = read_raw_fif(t_fileOut).value();

    // Reading
    if (!rawSecondInRaw.read_raw_segment(mFirstFiltered, mFirstInTimes, from, to, vPicks)) {
        printf("error during read_raw_segment\n");
    }

    printf("<<<<<<<<<<<<<<<<<<<<<<<<< Read, Filter & Write Finished <<<<<<<<<<<<<<<<<<<<<<<<<\n");

    //*********************************************************************************************************
    // Read MNE-PYTHON Results As Reference
    //*********************************************************************************************************

    printf(">>>>>>>>>>>>>>>>>>>>>>>>> Read MNE-PYTHON Results As Reference >>>>>>>>>>>>>>>>>>>>>>>>>\n");

    Raw ref_in_raw;
    ref_in_raw = read_raw_fif(mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/Result/ref_rtfilter_filterdata_raw.fif").value();

    // Reading
    if (!ref_in_raw.read_raw_segment(mRefFiltered, mRefInTimes, from, to, vPicks)) {
        printf("error during read_raw_segment\n");
    }

    printf("<<<<<<<<<<<<<<<<<<<<<<<<< Read MNE-PYTHON Results Finished <<<<<<<<<<<<<<<<<<<<<<<<<\n");
}

//=============================================================================================================

void TestFiltering::compareData()
{
    // The reference was filtered causally, so it lags by half the filter length behind filter_data(), which removes the
    // delay. Without the samples a filter length from either end, where the two continue the recording differently.
    const Index delay = iOrder / 2;
    const Index start = iOrder;
    const Eigen::Map<const Eigen::MatrixXd> filtered(mFirstFiltered.data_handle(), static_cast<Eigen::Index>(mFirstFiltered.extent(0)), static_cast<Eigen::Index>(mFirstFiltered.extent(1)));
    const Eigen::Map<const Eigen::MatrixXd> references(mRefFiltered.data_handle(), static_cast<Eigen::Index>(mRefFiltered.extent(0)), static_cast<Eigen::Index>(mRefFiltered.extent(1)));
    MNE_COMPARE(filtered.rows(), references.rows());
    MNE_COMPARE(filtered.cols(), references.cols());
    const Index length = filtered.cols() - 2 * iOrder;
    MNE_VERIFY(length > 1000);
    // Per channel and relative: the values of MEG channels, around 1e-12 T, are all below any absolute limit
    double worst = 0.0;
    Index worstChannel = 0;
    for (Index channel = 0; channel < filtered.rows(); ++channel) {
        const auto reference = references.row(channel).segment(start + delay, length);
        const double difference = (filtered.row(channel).segment(start, length) - reference).norm() / reference.norm();
        MNE_VERIFY(std::isfinite(difference));
        if (difference > worst) {
            worst = difference;
            worstChannel = channel;
        }
    }
    MNE_VERIFY2(worst < dEpsilon, std::format("channel {} differs by {:.3g} of its size", worstChannel, worst));
}

//=============================================================================================================

void TestFiltering::designsAFlatPassband()
{
    // The filters MNE-CPP designs itself pass the band with a gain of 1 and stop what is outside
    const FilterKernel own("own", FilterKernel::filter_type_index("BPF"), iOrder, 10.0 / 150.0, 10.0 / 150.0, 1.0 / 150.0, 300.0, FilterKernel::design_method_index("Cosine"));
    const RowVectorXd& kernel = own.coefficients();
    for (double hz = 0.0; hz <= 150.0; hz += 0.05) {
        const double wanted = hz >= 7.0 && hz <= 13.0 ? 1.0 : 0.0;
        if (wanted == 0.0 && hz > 3.0 && hz < 17.0) {
            continue; // the slopes
        }
        std::complex<double> gain = 0.0;
        for (Index tap = 0; tap < kernel.size(); ++tap) {
            gain += kernel[tap] * std::polar(1.0, -2.0 * std::numbers::pi * hz * static_cast<double>(tap) / 300.0);
        }
        MNE_VERIFY2(std::abs(std::abs(gain) - wanted) < 2e-3, std::format("gain {} at {:.2f} Hz", std::abs(gain), hz));
    }
}

//=============================================================================================================

void TestFiltering::compareTimes()
{
    MNE_COMPARE(std::ssize(mFirstInTimes), std::ssize(mRefInTimes));
    MNE_VERIFY((Map<const VectorXd>(mFirstInTimes.data(), std::ssize(mFirstInTimes)) - Map<const VectorXd>(mRefInTimes.data(), std::ssize(mRefInTimes))).cwiseAbs().maxCoeff() < dEpsilon);
}

void TestFiltering::cleanupTestCase()
{
    std::error_code error;
    std::filesystem::remove(mne::path_from_utf8(mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/rtfilter_filterdata_out_raw.fif"), error);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestFiltering, MNE_TEST(compareData), MNE_TEST(compareTimes), MNE_TEST(designsAFlatPassband))
