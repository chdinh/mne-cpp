//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_filter_kernel_file.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    0.1.10
 * @date     March, 2026
 * @brief    Unit tests for FilterKernelFile.
 */


#include "../common/mne_test.h"
#include <mne/base/byte_stream.h>
#include <mne/base/temporary_directory.h>
#include <mne/dsp/filter/filter_kernel_file.h>

#include <filesystem>
#include <string>

using namespace mne;

class TestDspFilterKernelFile
{
public:
    void initTestCase()
    {
        MNE_VERIFY(m_dir.is_valid());
        m_path = m_dir.file_path("filter.txt");
    }

    void writeAndReadRoundTrip()
    {
        const FilterKernel original("RoundTrip Filter", 2, 33, 25.0, 10.0, 5.0, 1000.0, 1);
        MNE_VERIFY(FilterKernelFile::write_filter(m_path, original));

        const auto restored = FilterKernelFile::read_filter(m_path);
        MNE_VERIFY(restored);
        MNE_COMPARE(restored->name(), original.name());
        MNE_COMPARE(restored->filter_order(), original.filter_order());
        MNE_COMPARE(restored->design_method().name(), original.design_method().name());
        MNE_COMPARE(restored->filter_type().name(), original.filter_type().name());
        MNE_COMPARE(restored->sampling_frequency(), original.sampling_frequency());
        MNE_COMPARE(restored->parks_width(), original.parks_width());
        MNE_COMPARE(restored->highpass_freq(), original.highpass_freq());
        MNE_COMPARE(restored->lowpass_freq(), original.lowpass_freq());
        MNE_COMPARE(restored->center_frequency(), original.center_frequency());
        MNE_VERIFY(restored->coefficients() == original.coefficients());
    }

    void readRejectsMissingFileAndBadValues()
    {
        MNE_VERIFY(!FilterKernelFile::read_filter("/nonexistent/filter.txt"));
        MNE_VERIFY(!FilterKernelFile::write_filter("/nonexistent/dir/filter.txt", FilterKernel()));
        MNE_VERIFY(write_text_file(m_path, "#sFreq 512\n0.25\nnot a number\n"));
        MNE_VERIFY(!FilterKernelFile::read_filter(m_path));
        MNE_VERIFY(write_text_file(m_path, "#sFreq fast\n0.25\n"));
        MNE_VERIFY(!FilterKernelFile::read_filter(m_path));
    }

    void readAdjustsOrderToCoefficientCount()
    {
        MNE_VERIFY(write_text_file(m_path, "#sFreq 512\n"
                                           "#name Manual type filter\n"
                                           "#type LPF\n"
                                           "#order 99\n"
                                           "#HPFreq 0\n"
                                           "#LPFreq 40\n"
                                           "#CenterFreq 20\n"
                                           "#DesignMethod Cosine\n"
                                           "0.25\n"
                                           "0.50\n"
                                           "0.25\n"));
        const auto filter = FilterKernelFile::read_filter(m_path);
        MNE_VERIFY(filter);
        MNE_COMPARE(filter->sampling_frequency(), 512.0);
        MNE_COMPARE(filter->name(), std::string("Manual type filter"));
        MNE_COMPARE(filter->filter_type().name(), std::string("LPF"));
        MNE_COMPARE(filter->lowpass_freq(), 40.0);
        MNE_COMPARE(filter->filter_order(), 3);
        MNE_VERIFY(filter->coefficients() == Eigen::RowVector3d(0.25, 0.5, 0.25));
    }

private:
    mne::TemporaryDirectory m_dir;
    std::filesystem::path m_path;
};

MNE_TEST_MAIN(TestDspFilterKernelFile, MNE_TEST(writeAndReadRoundTrip), MNE_TEST(readRejectsMissingFileAndBadValues), MNE_TEST(readAdjustsOrderToCoefficientCount))
