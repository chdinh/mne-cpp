//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_inv_noise_whitener.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests NoiseWhitener, which whitens a forward solution and its data before RAP-MUSIC.
 *
 * On the 'Left Auditory' average, the noise covariance (regularised with 0.1 for every channel type, as the
 * RAP-MUSIC examples do) and the MEG+EEG forward solution of mne-cpp-test-data, whose channels are named "MEG0113"
 * where the measurement has "MEG 0113": the whitened channels are the good channels all three share, matched by
 * same_channel(), in the order of the forward solution; the whitener turns the prepared noise
 * covariance into a projection of the rank compute_whitener reports (identity on the signal space); the whitened
 * gain matrix and data are exactly the products the examples formed before, also for data whose rows are in
 * another order; and input without the channels is an error.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/core/channel_name.h>
#include <mne/core/covariance.h>
#include <mne/core/evoked.h>
#include <mne/core/info.h>
#include <mne/fwd/forward.h>
#include <mne/inv/inv_convenience.h>
#include <mne/inv/noise_whitener.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/base/string_utils.h>
#include <mne/base/log.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <filesystem>
#include <ranges>
#include <string>
#include <vector>
#include <cmath>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

namespace
{

/** A file of mne-cpp-test-data. */
std::filesystem::path test_data(const char* path)
{
    return (mne::utf8_from_path(mne::executable_dir()) + std::string("/../resources/data/mne-cpp-test-data/") + std::string(path));
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestInvNoiseWhitener
 *
 * @brief Tests NoiseWhitener on the sample average, noise covariance and forward solution.
 */
class TestInvNoiseWhitener
{
public:
    void initTestCase();
    void testChannels();
    void testWhitensNoise();
    void testSameAsExamples();
    void testErrors();

private:
    Evoked m_evoked;
    Covariance m_noiseCov;
    Forward m_fwd;
};

//=============================================================================================================

void TestInvNoiseWhitener::initTestCase()
{
    m_evoked = read_evoked(test_data("MEG/sample/sample_audvis-ave.fif"), 0, {{-0.2f, 0.0f}}).value();
    m_noiseCov = read_cov(test_data("MEG/sample/sample_audvis-cov.fif")).value().regularize(m_evoked.info, 0.1, 0.1, 0.1, true);
    m_fwd = Forward(test_data("Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif"));
    MNE_VERIFY(!m_fwd.empty());
}

//=============================================================================================================

void TestInvNoiseWhitener::testChannels()
{
    const auto whitener = NoiseWhitener::compute(m_fwd, m_noiseCov, m_evoked.info);
    MNE_VERIFY2(whitener.has_value(), whitener ? "" : whitener.error().what());
    const StringList& channels = whitener->channels();
    MNE_VERIFY(!channels.empty());
    MNE_COMPARE(whitener->matrix().rows(), static_cast<Index>(channels.size()));
    MNE_COMPARE(whitener->matrix().cols(), static_cast<Index>(channels.size()));
    // Good channels of all three, in the order of the forward solution
    auto previous = m_fwd.sol.row_names.begin();
    for (const std::string& name : channels) {
        const auto at = std::ranges::find(m_fwd.sol.row_names, name);
        MNE_VERIFY(at != m_fwd.sol.row_names.end() && at >= previous);
        previous = at;
        MNE_VERIFY(has_channel(m_evoked.info.ch_names, name) && !has_channel(m_evoked.info.bads, name));
        MNE_VERIFY(has_channel(m_noiseCov.names, name) && !has_channel(m_noiseCov.bads, name));
    }
    std::size_t expected = 0;
    for (const std::string& name : m_fwd.sol.row_names) {
        const bool good = has_channel(m_evoked.info.ch_names, name) && !has_channel(m_evoked.info.bads, name) &&
            has_channel(m_noiseCov.names, name) && !has_channel(m_noiseCov.bads, name);
        expected += good ? 1 : 0;
    }
    MNE_COMPARE(channels.size(), expected);
    MNE_VERIFY(!m_evoked.info.bads.empty() && channels.size() < m_fwd.sol.row_names.size());
}

//=============================================================================================================

void TestInvNoiseWhitener::testWhitensNoise()
{
    const NoiseWhitener whitener = NoiseWhitener::compute(m_fwd, m_noiseCov, m_evoked.info).value();
    const Covariance prepared = m_noiseCov.prepare_noise_cov(m_evoked.info, whitener.channels());
    const int rank = compute_whitener(prepared).second;
    // The whitened noise covariance is a projection of that rank: identity on the space the whitener keeps
    MatrixXd covariance = Eigen::Map<const Eigen::MatrixXd>(prepared.data.data_handle(), static_cast<Eigen::Index>(prepared.data.extent(0)), static_cast<Eigen::Index>(prepared.data.extent(1)));
    if (prepared.eig.size() > 0 && prepared.eigvec.size() > 0) {
        const Eigen::Map<const Eigen::MatrixXd> eigenvectors(prepared.eigvec.data_handle(), static_cast<Eigen::Index>(prepared.eigvec.extent(0)), static_cast<Eigen::Index>(prepared.eigvec.extent(1))); // one per row
        covariance = eigenvectors.transpose() * Eigen::Map<const Eigen::VectorXd>(prepared.eig.data(), std::ssize(prepared.eig)).asDiagonal() * eigenvectors;
    }
    const MatrixXd whitened = whitener.matrix() * covariance * whitener.matrix().transpose();
    MNE_VERIFY((whitened * whitened - whitened).cwiseAbs().maxCoeff() < 1e-6);
    MNE_VERIFY(std::abs(whitened.trace() - rank) < 1e-6 * rank);
    mne::Log::info("{} channels whitened to rank {}", whitener.channels().size(), rank);
}

//=============================================================================================================

void TestInvNoiseWhitener::testSameAsExamples()
{
    const NoiseWhitener whitener = NoiseWhitener::compute(m_fwd, m_noiseCov, m_evoked.info).value();

    // What ex_inverse_rap_music computed before NoiseWhitener, with the names matched as the library matches them
    StringList channels;
    for (const std::string& name : m_fwd.sol.row_names) {
        if (has_channel(m_evoked.info.ch_names, name) && !has_channel(m_evoked.info.bads, name) && has_channel(m_noiseCov.names, name) &&
            !has_channel(m_noiseCov.bads, name)) {
            channels.push_back(name);
        }
    }
    const MatrixXd matrix = compute_whitener(m_noiseCov.prepare_noise_cov(m_evoked.info, channels)).first;
    Forward expectedFwd = m_fwd.pick_channels(channels);
    Evoked expectedEvoked = m_evoked.pick_channels(channels);
    {
        const Eigen::MatrixXd value = matrix * Eigen::Map<const Eigen::MatrixXd>(expectedFwd.sol.data.data_handle(), static_cast<Eigen::Index>(expectedFwd.sol.data.extent(0)), static_cast<Eigen::Index>(expectedFwd.sol.data.extent(1)));
        expectedFwd.sol.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }
    {
        const Eigen::MatrixXd value = matrix * Eigen::Map<const Eigen::MatrixXd>(expectedEvoked.data.data_handle(), static_cast<Eigen::Index>(expectedEvoked.data.extent(0)), static_cast<Eigen::Index>(expectedEvoked.data.extent(1)));
        expectedEvoked.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }

    MNE_VERIFY(whitener.channels() == channels);
    MNE_VERIFY(whitener.matrix() == matrix);
    const Forward whitenedFwd = whitener.apply(m_fwd).value();
    const Evoked whitenedEvoked = whitener.apply(m_evoked).value();
    MNE_VERIFY(whitenedFwd.sol.row_names == channels && whitenedFwd.sol.data == expectedFwd.sol.data);
    MNE_VERIFY(std::ranges::equal(whitenedEvoked.info.ch_names, channels, [](const std::string& a, const std::string& b) { return same_channel(a, b); }));
    MNE_VERIFY(whitenedEvoked.data == expectedEvoked.data);

    // Data whose rows are in reverse order, with channels that are not whitened, give the same whitened rows
    StringList reversed = m_evoked.info.ch_names;
    std::ranges::reverse(reversed);
    const MatrixXd data = Eigen::Map<const Eigen::MatrixXd>(m_evoked.data.data_handle(), static_cast<Eigen::Index>(m_evoked.data.extent(0)), static_cast<Eigen::Index>(m_evoked.data.extent(1))).colwise().reverse();
    const mne::Matrix<double> whitenedData = whitener.apply(mne::MatrixView<const double>(data.data(), static_cast<std::size_t>(data.rows()), static_cast<std::size_t>(data.cols())), reversed).value();
    MNE_COMPARE(whitenedData.extent(0), channels.size());
    MNE_VERIFY(whitenedData == expectedEvoked.data);
}

//=============================================================================================================

void TestInvNoiseWhitener::testErrors()
{
    // No channel in common with the noise covariance
    Covariance foreign = m_noiseCov;
    for (std::string& name : foreign.names) {
        name += "-foreign";
    }
    const auto none = NoiseWhitener::compute(m_fwd, foreign, m_evoked.info);
    MNE_VERIFY(!none && none.error().code == ErrorCode::InvalidArgument);

    const NoiseWhitener whitener = NoiseWhitener::compute(m_fwd, m_noiseCov, m_evoked.info).value();
    // A forward solution and evoked data without the EEG channels
    const auto meg = whitener.apply(m_fwd.pick_types(true, false));
    MNE_VERIFY(!meg && meg.error().code == ErrorCode::InvalidArgument);
    StringList megNames;
    for (const std::string& name : m_evoked.info.ch_names) {
        if (!name.starts_with("EEG")) {
            megNames.push_back(name);
        }
    }
    MNE_VERIFY(!whitener.apply(m_evoked.pick_channels(megNames)).has_value());
    // Data rows without names, or without a whitened channel
    MNE_VERIFY(!whitener.apply(m_evoked.data, StringList(m_evoked.info.ch_names.begin(), m_evoked.info.ch_names.end() - 1)).has_value());
    StringList renamed = m_evoked.info.ch_names;
    renamed[static_cast<std::size_t>(channel_index(renamed, whitener.channels().front()))] = "MEG 9999";
    MNE_VERIFY(!whitener.apply(m_evoked.data, renamed).has_value());
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestInvNoiseWhitener, MNE_TEST(testChannels), MNE_TEST(testWhitensNoise), MNE_TEST(testSameAsExamples), MNE_TEST(testErrors))
