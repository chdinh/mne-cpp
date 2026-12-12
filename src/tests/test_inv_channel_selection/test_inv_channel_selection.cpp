//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_inv_channel_selection.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.1.0
 * @date     April, 2026
 * @brief    Tests for the channel matching of FilteredRawReader, DipoleFitFilterSettings, and CovDescription data types.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/core/channel_info.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/channels/channel_selection.h>
#include <mne/inv/dipole_fit/detail/filtered_raw_reader.h>
#include <mne/inv/dipole_fit/dipole_fit_filter_settings.h>
#include <mne/core/covariance_description.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <vector>
#include <string>

using namespace mne;

//=============================================================================================================
// TEST CLASS
//=============================================================================================================

class TestMNEChannelSelection
{
public:
    //=========================================================================================================
    // detail::FilteredRawReader::match_channels tests
    //=========================================================================================================

    void testMatchChannels()
    {
        std::vector<mne::ChannelInfo> chs(4);
        chs[0].ch_name = "MEG0113";
        chs[0].kind = FIFFV_MEG_CH;
        chs[1].ch_name = "EEG 001-REF";
        chs[1].kind = FIFFV_EEG_CH;
        chs[2].ch_name = "eog";
        chs[2].kind = FIFFV_EOG_CH;
        chs[3].ch_name = "STI 014";
        chs[3].kind = FIFFV_STIM_CH;

        // Like MNE-C, a channel matches ignoring case and its own spaces, and by the part of a name before a dash
        const ChannelSelection sel{"fit", {"MEG 0113", "EEG 001", "EOG", "MISSING"}};
        MNE_COMPARE(detail::FilteredRawReader::match_channels(sel, chs), Eigen::Vector4i(0, 1, 2, -1));

        // The spaces of the recorded name are kept, as in MNE-C
        chs[0].ch_name = "MEG 0113";
        MNE_COMPARE(detail::FilteredRawReader::match_channels(ChannelSelection{"fit", {"MEG0113"}}, chs), Eigen::VectorXi::Constant(1, -1));

        // An exact match wins over a match before a dash; an empty selection picks nothing
        chs[2].ch_name = "EEG 001";
        MNE_COMPARE(detail::FilteredRawReader::match_channels(ChannelSelection{"fit", {"eeg 001"}}, chs), Eigen::VectorXi::Constant(1, 2));
        MNE_COMPARE(detail::FilteredRawReader::match_channels(ChannelSelection{}, chs).size(), 0);
    }

    //=========================================================================================================
    // DipoleFitFilterSettings tests
    //=========================================================================================================

    void testFilterDefDefaults()
    {
        DipoleFitFilterSettings filt;
        MNE_COMPARE(filt.filter_on, false);
        MNE_COMPARE(filt.size, 0);
        MNE_COMPARE(filt.taper_size, 0);
        MNE_COMPARE(filt.highpass, 0.0f);
        MNE_COMPARE(filt.highpass_width, 0.0f);
        MNE_COMPARE(filt.lowpass, 0.0f);
        MNE_COMPARE(filt.lowpass_width, 0.0f);
        MNE_COMPARE(filt.eog_highpass, 0.0f);
        MNE_COMPARE(filt.eog_highpass_width, 0.0f);
        MNE_COMPARE(filt.eog_lowpass, 0.0f);
        MNE_COMPARE(filt.eog_lowpass_width, 0.0f);
    }

    void testFilterDefBandpass()
    {
        DipoleFitFilterSettings filt;
        filt.filter_on = true;
        filt.size = 4096;
        filt.taper_size = 128;
        filt.highpass = 1.0f;
        filt.highpass_width = 0.5f;
        filt.lowpass = 40.0f;
        filt.lowpass_width = 5.0f;

        MNE_COMPARE(filt.filter_on, true);
        MNE_COMPARE(filt.size, 4096);
        MNE_COMPARE(filt.taper_size, 128);
        MNE_VERIFY(mne::test::fuzzy_compare(filt.highpass, 1.0f));
        MNE_VERIFY(mne::test::fuzzy_compare(filt.lowpass, 40.0f));
    }

    void testFilterDefEogFilter()
    {
        DipoleFitFilterSettings filt;
        // EOG channels often need different filter settings
        filt.eog_highpass = 0.1f;
        filt.eog_highpass_width = 0.05f;
        filt.eog_lowpass = 30.0f;
        filt.eog_lowpass_width = 3.0f;

        MNE_VERIFY(mne::test::fuzzy_compare(filt.eog_highpass, 0.1f));
        MNE_VERIFY(mne::test::fuzzy_compare(filt.eog_lowpass, 30.0f));
        // Verify main filter not affected
        MNE_COMPARE(filt.highpass, 0.0f);
        MNE_COMPARE(filt.lowpass, 0.0f);
    }

    //=========================================================================================================
    // CovDefinition / CovDescription tests
    //=========================================================================================================

    void testCovDefinitionDefaults()
    {
        CovDefinition covDef;
        MNE_VERIFY(covDef.events.empty());
        MNE_COMPARE(covDef.ignore, 0u);
        MNE_COMPARE(covDef.delay, 0.0f);
        MNE_VERIFY(mne::test::fuzzy_compare(covDef.tmin + 1.0f, -0.2f + 1.0f)); // Compare with offset to avoid near-zero issues
        MNE_COMPARE(covDef.tmax, 0.0f);
        MNE_COMPARE(covDef.bmin, 0.0f);
        MNE_COMPARE(covDef.bmax, 0.0f);
        MNE_COMPARE(covDef.doBaseline, false);
    }

    void testCovDefinitionAssignment()
    {
        CovDefinition covDef;
        covDef.events.push_back(1);
        covDef.events.push_back(2);
        covDef.events.push_back(3);
        covDef.tmin = -0.1f;
        covDef.tmax = 0.5f;
        covDef.bmin = -0.1f;
        covDef.bmax = 0.0f;
        covDef.doBaseline = true;

        MNE_COMPARE(covDef.events.size(), 3);
        MNE_COMPARE(covDef.events[0], 1u);
        MNE_COMPARE(covDef.doBaseline, true);
    }

    void testCovDescriptionDefaults()
    {
        CovDescription covDesc;
        MNE_VERIFY(covDesc.defs.empty());
        MNE_COMPARE(covDesc.removeSampleMean, true);
        MNE_COMPARE(covDesc.fixSkew, false);
        MNE_COMPARE(covDesc.filename, std::string());
        MNE_COMPARE(covDesc.eventFile, std::string());
        MNE_COMPARE(covDesc.logFile, std::string());
    }

    void testCovDescriptionMultipleDefs()
    {
        CovDescription covDesc;
        covDesc.filename = "/tmp/cov_out.fif";
        covDesc.removeSampleMean = false;

        CovDefinition def1;
        def1.events.push_back(1);
        def1.tmin = -0.2f;
        def1.tmax = 0.5f;
        def1.doBaseline = true;
        def1.bmin = -0.2f;
        def1.bmax = 0.0f;

        CovDefinition def2;
        def2.events.push_back(2);
        def2.events.push_back(3);
        def2.tmin = -0.1f;
        def2.tmax = 0.3f;

        covDesc.defs.push_back(def1);
        covDesc.defs.push_back(def2);

        MNE_COMPARE(covDesc.defs.size(), 2);
        MNE_COMPARE(covDesc.defs[0].events.size(), 1);
        MNE_COMPARE(covDesc.defs[1].events.size(), 2);
        MNE_COMPARE(covDesc.removeSampleMean, false);
    }
};

MNE_TEST_MAIN(TestMNEChannelSelection, MNE_TEST(testMatchChannels), MNE_TEST(testFilterDefDefaults), MNE_TEST(testFilterDefBandpass), MNE_TEST(testFilterDefEogFilter), MNE_TEST(testCovDefinitionDefaults), MNE_TEST(testCovDefinitionAssignment), MNE_TEST(testCovDescriptionDefaults), MNE_TEST(testCovDescriptionMultipleDefs))
