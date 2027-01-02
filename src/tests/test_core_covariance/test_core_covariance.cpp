//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2017-2026 MNE-CPP Authors
 *
 * @file     test_core_covariance.cpp
 * @author   Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Lars Debor <Lars.Debor@tu-ilmenau.de>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>
 * @since    0.1.0
 * @date     April, 2017
 * @brief    Test for I/O of a Covariance
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/log.h>
#include <mne/base/string_utils.h>
#include <mne/core/covariance.h>
#include <mne/core/covariance_description.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/core/raw.h>
#include <mne/core/average_description.h>
#include <mne/core/constants.h>
#include <mne/math/matrix_io.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <iostream>
#include <format>
#include <stdexcept>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <filesystem>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

namespace
{

std::string sampleDataPath()
{
    return mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample";
}

MatrixXi deriveStimEvents(const Raw& raw)
{
    int stimIdx = -1;
    for (int channelIndex = 0; channelIndex < raw.info.nchan; ++channelIndex) {
        if (raw.info.chs[channelIndex].kind == FIFFV_STIM_CH) {
            stimIdx = channelIndex;
            if (raw.info.ch_names[channelIndex] == "STI 014") {
                break;
            }
        }
    }

    if (stimIdx < 0) {
        return MatrixXi();
    }

    std::vector<int> picks(1);
    picks = {stimIdx};

    mne::Matrix<double> stimData;
    std::vector<double> stimTimes;
    if (!raw.read_raw_segment(stimData, stimTimes, raw.first_samp, raw.last_samp, picks) || static_cast<Eigen::Index>(stimData.extent(0)) != 1) {
        return MatrixXi();
    }

    std::vector<Vector3i> detectedEvents;
    int previousValue = 0;
    for (int sampleOffset = 0; sampleOffset < static_cast<Eigen::Index>(stimData.extent(1)); ++sampleOffset) {
        const int currentValue = static_cast<int>(std::lround(stimData[0, sampleOffset]));
        if (currentValue != previousValue && currentValue != 0) {
            detectedEvents.push_back(Vector3i(raw.first_samp + sampleOffset,
                                              previousValue,
                                              currentValue));
        }
        previousValue = currentValue;
    }

    MatrixXi events(std::ssize(detectedEvents), 3);
    for (Eigen::Index row = 0; row < events.rows(); ++row) {
        events(row, 0) = detectedEvents.at(static_cast<std::size_t>(row))(0);
        events(row, 1) = detectedEvents.at(static_cast<std::size_t>(row))(1);
        events(row, 2) = detectedEvents.at(static_cast<std::size_t>(row))(2);
    }

    return events;
}

std::vector<int> uniqueEventCodes(const MatrixXi& events, int maxCodes = -1)
{
    std::vector<int> codes;
    for (int row = 0; row < events.rows(); ++row) {
        const int code = events(row, 2);
        if (code == 0 || std::ranges::contains(codes, code)) {
            continue;
        }

        codes.push_back(code);
        if (maxCodes > 0 && std::ssize(codes) >= maxCodes) {
            break;
        }
    }

    return codes;
}

}

//=============================================================================================================
/**
 * DECLARE CLASS TestCoreCovariance
 *
 * @brief The TestCoreCovariance class provides covariance reading verification tests
 *
 */
class TestCoreCovariance
{
public:
    TestCoreCovariance();

public:
    void initTestCase();
    void compareData();
    void handlesDiagonalCovariance();
    void refusesMissingChannels();
    void compareKind();
    void compareDiag();
    void compareDim();
    void compareNfree();
    void computeFromEpochs_sampleRaw();
    void computeFromEpochs_matchesPython_data();
    void computeFromEpochs_matchesPython();
    void computeFromDescription_matchesPython();
    void saveRoundTrip_computedCovariance();
    void cleanupTestCase();

private:
    double dEpsilon;

    Covariance covLoaded;
    Covariance covResult;
};

//=============================================================================================================

TestCoreCovariance::TestCoreCovariance()
: dEpsilon(0.000001)
{
}

//=============================================================================================================

void TestCoreCovariance::initTestCase()
{
    Log::debug("Epsilon {}", dEpsilon);
    //Read the results produced with MNE-CPP
    covLoaded = read_cov(mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis-cov.fif").value();

    //Read the result data produced with mne_matlab
    mne::Matrix<double> data;
    MNE_VERIFY(mne::read_matrix(data, mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/Result/ref_data_sample_audvis-cov.dat"));
    MNE_COMPARE(data.extent(0), static_cast<std::size_t>(static_cast<Eigen::Index>(covLoaded.data.extent(0))));
    MNE_COMPARE(data.extent(1), static_cast<std::size_t>(static_cast<Eigen::Index>(covLoaded.data.extent(1))));
    {
        const Eigen::MatrixXd value = Eigen::Map<const MatrixXd>(data.data_handle(), data.extent(0), data.extent(1));
        covResult.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }

    covResult.kind = 1;
    covResult.diag = 0;
    covResult.dim = 366;
    covResult.nfree = 15972;
}

//=============================================================================================================

void TestCoreCovariance::compareData()
{
    // Each entry on the scale of its two channels, from 1e-24 T^2 to 1e-11 V^2; the reference has five digits
    const auto& loaded = covLoaded.data;
    for (std::size_t r = 0; r < loaded.extent(0); ++r) {
        MNE_VERIFY((loaded[r, r] > 0.0));
    }
    for (std::size_t c = 0; c < loaded.extent(1); ++c) {
        for (std::size_t r = 0; r < loaded.extent(0); ++r) {
            MNE_VERIFY((std::abs(covResult.data[r, c] - loaded[r, c]) < 1e-4 * std::sqrt(loaded[r, r] * loaded[c, c])));
        }
    }
}

//=============================================================================================================

void TestCoreCovariance::handlesDiagonalCovariance()
{
    // The variances of a diagonal covariance are one column, which was read and written as a square matrix
    const StringList names = {"EEG 001", "EEG 002", "EEG 003", "EEG 004"};
    Info info;
    for (const std::string& name : names) {
        ChannelInfo channel;
        channel.ch_name = name;
        channel.kind = FIFFV_EEG_CH;
        channel.unit = FIFF_UNIT_V;
        info.chs.push_back(channel);
        info.ch_names.push_back(name);
    }
    info.nchan = 4;
    Covariance cov;
    cov.kind = FIFFV_MNE_NOISE_COV;
    cov.diag = true;
    cov.dim = 4;
    cov.names = names;
    {
        const Eigen::MatrixXd value = Vector4d(1.0, 2.0, 3.0, 6.0);
        cov.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }

    const Covariance picked = cov.pick_channels({"EEG 002", "EEG 004"});
    MNE_VERIFY(picked.diag && picked.dim == 2);
    MNE_COMPARE(picked.data, (mne::Matrix<double>{{2.0}, {6.0}}));

    // The mean variance is 3: 0.1 * 3 is added to each
    const Covariance regularized = cov.regularize(info, 0.0, 0.0, 0.1, false);
    MNE_VERIFY(!regularized.diag);
    MNE_VERIFY(Eigen::Map<const Eigen::MatrixXd>(regularized.data.data_handle(), static_cast<Eigen::Index>(regularized.data.extent(0)), static_cast<Eigen::Index>(regularized.data.extent(1))).isApprox(MatrixXd(Vector4d(1.3, 2.3, 3.3, 6.3).asDiagonal()), 1e-15));

    const Covariance prepared = cov.prepare_noise_cov(info, {"EEG 004", "EEG 001"});
    MNE_VERIFY(!prepared.diag);
    MNE_COMPARE(prepared.data, (mne::Matrix<double>{{6.0, 0.0}, {0.0, 1.0}}));
    const Eigen::Map<const Eigen::MatrixXd> eigenvectors(prepared.eigvec.data_handle(), static_cast<Eigen::Index>(prepared.eigvec.extent(0)), static_cast<Eigen::Index>(prepared.eigvec.extent(1))); // one per row
    MNE_VERIFY(Eigen::Map<const Eigen::MatrixXd>(prepared.data.data_handle(), static_cast<Eigen::Index>(prepared.data.extent(0)), static_cast<Eigen::Index>(prepared.data.extent(1))).isApprox(eigenvectors.transpose() * Eigen::Map<const Eigen::VectorXd>(prepared.eig.data(), std::ssize(prepared.eig)).asDiagonal() * eigenvectors, 1e-14));
}

//=============================================================================================================

void TestCoreCovariance::refusesMissingChannels()
{
    // The rows after a missing channel were taken for those of their predecessors
    Covariance cov = covLoaded;
    const std::string lost = cov.names[5];
    StringList channels = cov.names;
    cov.names[5] = "other";
    Info info;
    info.ch_names = channels;
    std::string message;
    try {
        cov.prepare_noise_cov(info, channels);
    } catch (const std::invalid_argument& error) {
        message = error.what();
    }
    MNE_VERIFY2(message.contains(lost), message);
}

//=============================================================================================================

void TestCoreCovariance::compareKind()
{
    MNE_VERIFY(covResult.kind == covLoaded.kind);
}

//=============================================================================================================

void TestCoreCovariance::compareDiag()
{
    MNE_VERIFY(covResult.diag == covLoaded.diag);
}

//=============================================================================================================

void TestCoreCovariance::compareDim()
{
    MNE_VERIFY(covResult.dim == covLoaded.dim);
}

//=============================================================================================================

void TestCoreCovariance::compareNfree()
{
    MNE_VERIFY(covResult.nfree == covLoaded.nfree);
}

//=============================================================================================================

void TestCoreCovariance::computeFromEpochs_sampleRaw()
{
    const std::filesystem::path rawFile = mne::path_from_utf8(sampleDataPath() + "/sample_audvis_trunc_raw.fif");
    if (!std::filesystem::exists(rawFile)) {
        MNE_SKIP("Sample raw file not found");
    }

    Raw raw = read_raw_fif(sampleDataPath() + "/sample_audvis_trunc_raw.fif").value();
    const MatrixXi events = deriveStimEvents(raw);
    MNE_VERIFY(events.rows() > 0);

    const std::vector<int> codes = uniqueEventCodes(events, 4);
    MNE_VERIFY(!codes.empty());

    const Covariance cov = Covariance::compute_from_epochs(raw,
                                                           mne::MatrixView<const int>(events.data(), static_cast<std::size_t>(events.rows()), static_cast<std::size_t>(events.cols())),
                                                           codes,
                                                           -0.2f,
                                                           0.0f,
                                                           -0.2f,
                                                           0.0f,
                                                           true,
                                                           true);

    MNE_VERIFY(!cov.empty());
    MNE_COMPARE(cov.dim, raw.info.nchan);
    MNE_COMPARE(static_cast<Eigen::Index>(cov.data.extent(0)), static_cast<Index>(raw.info.nchan));
    MNE_COMPARE(static_cast<Eigen::Index>(cov.data.extent(1)), static_cast<Index>(raw.info.nchan));
    MNE_VERIFY(cov.nfree > 0);
}

//=============================================================================================================

void TestCoreCovariance::computeFromEpochs_matchesPython_data()
{
    // mne.compute_covariance(mne.Epochs(raw, find_events(raw), event_id=codes, tmin, tmax, baseline, proj=False,
    // reject) with events shifted by round(delay * sfreq), keep_sample_mean=not removeMean, method="empirical",
    // rank="full") (mne 1.11.0). C[MEG0113], C[EEG001], C[MEG0113,EEG001].
    mne::test::add_column<std::vector<int>>("codes");
    mne::test::add_column<float>("tmin");
    mne::test::add_column<float>("tmax");
    mne::test::add_column<bool>("baseline");
    mne::test::add_column<float>("bmax");
    mne::test::add_column<bool>("removeMean");
    mne::test::add_column<float>("delay");
    mne::test::add_column<int>("nfree");
    mne::test::add_column<Vector3d>("ref");
    mne::test::add_column<double>("eegReject");
    mne::test::new_row("baseline whole window") << std::vector<int>{1, 2} << -0.2f << 0.0f << true << 0.0f << true << 0.0f << 731
                                                << Vector3d(2.856341475350943e-23, 7.511984661709244e-10, 5.82138716385531e-17) << 0.0;
    mne::test::new_row("pre-stimulus baseline, mean kept") << std::vector<int>{3} << -0.1f << 0.1f << true << 0.0f << false << 0.0f << 365
                                                           << Vector3d(1.5669641496512997e-23, 6.454530953715647e-11, 2.74876829057775e-18) << 0.0;
    mne::test::new_row("no baseline, 50 ms delay") << std::vector<int>{1, 2, 3, 4} << -0.2f << 0.0f << false << 0.0f << true << 0.05f << 1402
                                                   << Vector3d(3.2099704227765737e-23, 1.7827298560087966e-09, 9.893502257084542e-17) << 0.0;
    // reject=dict(eeg=4.663142766920579e-05), the median EEG peak-to-peak
    // np.median(np.ptp(epochs.get_data(picks="eeg"), axis=2).max(axis=1)) of the 12 epochs: 6 of them kept
    mne::test::new_row("EEG rejection") << std::vector<int>{1, 2} << -0.2f << 0.0f << false << 0.0f << true << 0.0f << 365
                                        << Vector3d(2.0981312589354267e-23, 9.431970843797748e-11, -2.380880038072566e-18) << 4.663142766920579e-05;
}

void TestCoreCovariance::computeFromEpochs_matchesPython()
{
    MNE_FETCH(std::vector<int>, codes);
    MNE_FETCH(float, tmin);
    MNE_FETCH(float, tmax);
    MNE_FETCH(bool, baseline);
    MNE_FETCH(float, bmax);
    MNE_FETCH(bool, removeMean);
    MNE_FETCH(float, delay);
    MNE_FETCH(int, nfree);
    MNE_FETCH(Vector3d, ref);
    MNE_FETCH(double, eegReject);

    const std::filesystem::path rawFile = mne::path_from_utf8(sampleDataPath() + "/sample_audvis_trunc_raw.fif");
    if (!std::filesystem::exists(rawFile)) {
        MNE_SKIP("Sample raw file not found");
    }
    Raw raw = read_raw_fif(sampleDataPath() + "/sample_audvis_trunc_raw.fif").value();
    const MatrixXi events = deriveStimEvents(raw);

    RejectionParams rej; // 0 turns a limit off; only the EEG one is under test
    rej.megGradReject = rej.megMagReject = rej.eegReject = rej.eogReject = 0.0f;
    rej.eegReject = static_cast<float>(eegReject);
    const Covariance cov = Covariance::compute_from_epochs(raw, mne::MatrixView<const int>(events.data(), static_cast<std::size_t>(events.rows()), static_cast<std::size_t>(events.cols())), codes, tmin, tmax, tmin, bmax, baseline, removeMean, 0, delay, eegReject > 0.0 ? &rej : nullptr);
    MNE_COMPARE(cov.nfree, nfree);
    const int i = mne::index_of(cov.names, "MEG 0113");
    const int e = mne::index_of(cov.names, "EEG 001");
    const Vector3d got(cov.data[i, i], cov.data[e, e], cov.data[i, e]);
    for (int k = 0; k < 3; ++k)
        MNE_VERIFY2(std::abs(got[k] - ref[k]) <= 1e-6 * std::abs(ref[k]), std::format("entry {}: {:.17g} vs {:.17g}", k, got[k], ref[k]));
}

//=============================================================================================================

void TestCoreCovariance::computeFromDescription_matchesPython()
{
    // mne.compute_covariance([epochs of {1, 2}, epochs of {3}], keep_sample_mean=not removed, method="empirical",
    // rank="full") with mne.Epochs(raw, find_events(raw), tmin=-0.2, tmax=0, baseline=None, proj=False, picks="all")
    // (mne 1.13.2). C[MEG0113], C[EEG001], C[MEG0113,EEG001]. The first definition removes two means, not one.
    const std::filesystem::path rawFile = mne::path_from_utf8(sampleDataPath() + "/sample_audvis_trunc_raw.fif");
    if (!std::filesystem::exists(rawFile)) {
        MNE_SKIP("Sample raw file not found");
    }
    const Raw raw = read_raw_fif(rawFile).value();
    const MatrixXi events = deriveStimEvents(raw);
    CovDescription description;
    description.rej.megGradReject = description.rej.megMagReject = description.rej.eegReject = description.rej.eogReject = 0.0f;
    description.defs = {{.events = {1, 2}}, {.events = {3}}};
    for (const bool removed : {true, false}) {
        description.removeSampleMean = removed;
        const Vector3d ref = removed ? Vector3d(3.920175359593101e-23, 2.099009984156558e-09, 1.143528549410246e-16)
                                     : Vector3d(1.4655727680715256e-22, 1.9576187803228697e-09, 9.387243025224753e-17);
        std::string log;
        const auto cov = Covariance::compute_from_description(raw, mne::MatrixView<const int>(events.data(), static_cast<std::size_t>(events.rows()), static_cast<std::size_t>(events.cols())), description, log);
        MNE_VERIFY2(cov, cov ? "" : cov.error().what());
        MNE_COMPARE(cov->nfree, 1097);
        MNE_VERIFY2(log.contains("Definition 1: 731") && log.contains("Definition 2: 365"), log.c_str());
        const int i = mne::index_of(cov->names, "MEG 0113");
        const int e = mne::index_of(cov->names, "EEG 001");
        const Vector3d got(cov->data[i, i], cov->data[e, e], cov->data[i, e]);
        for (int k = 0; k < 3; ++k)
            MNE_VERIFY2(std::abs(got[k] - ref[k]) <= 1e-6 * std::abs(ref[k]), std::format("entry {}: {:.17g} vs {:.17g}", k, got[k], ref[k]));
    }

    // A definition without data is an error, not a covariance of the others
    std::string log;
    description.defs[1].events = {99};
    const auto missing = Covariance::compute_from_description(raw, mne::MatrixView<const int>(events.data(), static_cast<std::size_t>(events.rows()), static_cast<std::size_t>(events.cols())), description, log);
    MNE_VERIFY(!missing && std::string(missing.error().what()).contains("definition 2"));
    description.defs.clear();
    MNE_VERIFY(!Covariance::compute_from_description(raw, mne::MatrixView<const int>(events.data(), static_cast<std::size_t>(events.rows()), static_cast<std::size_t>(events.cols())), description, log));
}

//=============================================================================================================

void TestCoreCovariance::saveRoundTrip_computedCovariance()
{
    const std::filesystem::path rawFile = mne::path_from_utf8(sampleDataPath() + "/sample_audvis_trunc_raw.fif");
    if (!std::filesystem::exists(rawFile)) {
        MNE_SKIP("Sample raw file not found");
    }

    Raw raw = read_raw_fif(sampleDataPath() + "/sample_audvis_trunc_raw.fif").value();
    const MatrixXi events = deriveStimEvents(raw);
    MNE_VERIFY(events.rows() > 0);

    const std::vector<int> codes = uniqueEventCodes(events, 4);
    MNE_VERIFY(!codes.empty());

    const Covariance cov = Covariance::compute_from_epochs(raw,
                                                           mne::MatrixView<const int>(events.data(), static_cast<std::size_t>(events.rows()), static_cast<std::size_t>(events.cols())),
                                                           codes,
                                                           -0.2f,
                                                           0.0f,
                                                           -0.2f,
                                                           0.0f,
                                                           true,
                                                           true);
    MNE_VERIFY(!cov.empty());

    mne::TemporaryDirectory tempDir;
    MNE_VERIFY(tempDir.is_valid());

    const std::string outPath = mne::utf8_from_path(tempDir.file_path("computed-cov.fif"));
    MNE_VERIFY(write_cov(outPath, cov));

    const auto roundTrip = read_cov(outPath);
    MNE_VERIFY(roundTrip);
    MNE_VERIFY(!roundTrip->empty());
    MNE_COMPARE(roundTrip->dim, cov.dim);
    MNE_COMPARE(roundTrip->names, cov.names);
    MNE_VERIFY(is_approx(roundTrip->data, cov.data, 1e-9));

    // A raw file is FIFF but holds no covariance.
    const auto noCov = read_cov(mne::utf8_from_path(rawFile));
    MNE_VERIFY(!noCov);
    MNE_COMPARE(noCov.error().code, mne::ErrorCode::NotFound);
    MNE_VERIFY(std::string_view(noCov.error().what()).contains(mne::utf8_from_path(rawFile)));
    MNE_VERIFY_THROWS_EXCEPTION(mne::Error, read_cov(mne::utf8_from_path(rawFile)).value());
    const auto missing = read_cov(tempDir.file_path("missing-cov.fif"));
    MNE_VERIFY(!missing);
    MNE_COMPARE(missing.error().code, mne::ErrorCode::Io);
    const auto unwritable = write_cov(tempDir.file_path("no/dir/cov.fif"), cov);
    MNE_VERIFY(!unwritable);
    MNE_COMPARE(unwritable.error().code, mne::ErrorCode::Io);
}

//=============================================================================================================

void TestCoreCovariance::cleanupTestCase()
{
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestCoreCovariance, MNE_TEST(compareData), MNE_TEST(handlesDiagonalCovariance), MNE_TEST(refusesMissingChannels), MNE_TEST(compareKind), MNE_TEST(compareDiag), MNE_TEST(compareDim), MNE_TEST(compareNfree), MNE_TEST(computeFromEpochs_sampleRaw), MNE_TEST_DATA(computeFromEpochs_matchesPython), MNE_TEST(computeFromDescription_matchesPython), MNE_TEST(saveRoundTrip_computedCovariance))
