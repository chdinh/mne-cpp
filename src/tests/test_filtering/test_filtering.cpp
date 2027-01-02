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

#include <cmath>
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
class TestFiltering
{
public:
    TestFiltering();

public:
    void initTestCase();
    void compareData();
    void compareTimes();
    void cleanupTestCase();

private:
    double dEpsilon;
    int iOrder;

    MatrixXd mFirstInData;
    MatrixXd mFirstInTimes;
    MatrixXd mFirstFiltered;

    MatrixXd mRefInData;
    MatrixXd mRefInTimes;
    MatrixXd mRefFiltered;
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
    // the filter is cut to the Order used in mne-cpp (1024, see below).//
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

    // The MEG channels; the reference leaves the EEG unfiltered
    std::vector<int> vPicks = rawFirstInRaw.info.pick_types(true, false, false);
    RowVectorXd vCals;
    auto outfid = FIFFStream::start_writing_raw(t_fileOut, rawFirstInRaw.info, vCals);

    //   Set up the reading parameters
    //   To read the whole file at once set

    fiff_int_t from = rawFirstInRaw.first_samp;
    fiff_int_t to = rawFirstInRaw.last_samp;

    // initialize filter settings
    const std::string sFilterName = "example_cosine";
    int type = FilterKernel::filter_type_index("BPF");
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
    mFirstFiltered = mne::filter_data(mFirstInData,
                                      type,
                                      dCenterfreq,
                                      dBandwidth,
                                      dTransition,
                                      dSFreq,
                                      1024,
                                      mne::FilterKernel::design_method_index("Cosine"),
                                      vPicks);
    printf("[done]\n");

    // Writing
    printf("Writing...");
    outfid->write_int(FIFF_FIRST_SAMPLE, &from);
    outfid->write_raw_buffer(mFirstFiltered, vCals);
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
    MNE_COMPARE(mFirstFiltered.rows(), mRefFiltered.rows());
    MNE_COMPARE(mFirstFiltered.cols(), mRefFiltered.cols());
    const Index length = mFirstFiltered.cols() - 2 * iOrder;
    MNE_VERIFY(length > 1000);
    // Per channel and relative: the values of MEG channels, around 1e-12 T, are all below any absolute limit
    double worst = 0.0;
    Index worstChannel = 0;
    for (Index channel = 0; channel < mFirstFiltered.rows(); ++channel) {
        const auto reference = mRefFiltered.row(channel).segment(start + delay, length);
        const double difference = (mFirstFiltered.row(channel).segment(start, length) - reference).norm() / reference.norm();
        MNE_VERIFY(std::isfinite(difference));
        if (difference > worst) {
            worst = difference;
            worstChannel = channel;
        }
    }
    MNE_VERIFY2(worst < dEpsilon, std::format("channel {} differs by {:.3g} of its size", worstChannel, worst));
}

//=============================================================================================================

void TestFiltering::compareTimes()
{
    MNE_COMPARE(mFirstInTimes.cols(), mRefInTimes.cols());
    MNE_VERIFY((mFirstInTimes - mRefInTimes).cwiseAbs().maxCoeff() < dEpsilon);
}

void TestFiltering::cleanupTestCase()
{
    std::error_code error;
    std::filesystem::remove(mne::path_from_utf8(mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/rtfilter_filterdata_out_raw.fif"), error);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestFiltering, MNE_TEST(compareData), MNE_TEST(compareTimes))
