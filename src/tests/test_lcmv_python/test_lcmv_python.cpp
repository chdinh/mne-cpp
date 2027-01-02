//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_lcmv_python.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     October 2026
 * @brief    Cross validates the LCMV and DICS beamformer pipelines against mne-python.
 *
 * test_beamformer_python checks the filter kernel on synthetic whitened
 * inputs. This test runs the whole pipeline on the sample data: noise
 * covariance preparation (SSP + whitening), filter construction from the
 * oct-6 forward and application to data and covariances. Expected values
 * come from mne-python on the same files (the 305 good MEG channels):
 *
 *   fwd = mne.pick_channels_forward(fwd, good, ordered=True)
 *   nc = mne.pick_channels_cov(read_cov(...), good); nc['projs'] = info['projs']
 *   G = fwd['sol']['data']
 *   dc = nc + (20 nAm)^2 g_300 g_300^T + (30 nAm)^2 g_15002 g_15002^T
 *   f = mne.beamformer.make_lcmv(info, fwd, dc, reg=0.05, noise_cov=nc,
 *                                pick_ori=..., weight_norm=...)   # reg=2 for NAI
 *   mne.beamformer.apply_lcmv_cov(dc, f), mne.beamformer.apply_lcmv(evoked, f)
 *
 * with evoked = [20 nAm g_300, 30 nAm g_15002, their sum] (sources 100 and
 * 5000, x and z components). DICS gets the same matrices as a single real
 * cross-spectral density, mne.beamformer.make_dics(..., noise_csd=nc,
 * real_filter=True, depth=None), apply_dics_csd and apply_dics. The
 * resolution matrix uses the forward restricted to lh.V1 (70 sources):
 *
 *   fv = mne.forward.restrict_forward_to_label(fwd, v1)
 *   f = make_lcmv(info, fv, dc, reg=0.05, noise_cov=nc, pick_ori='vector',
 *                 weight_norm='unit-noise-gain')
 *   mne.beamformer.make_lcmv_resolution_matrix(f, fv, info).reshape(210, 210)
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "../common/scoped_log_capture.h"
#include <mne/inv/beamformer/lcmv.h>
#include <mne/base/string_utils.h>
#include <mne/base/log.h>
#include <mne/inv/beamformer/dics.h>
#include <mne/inv/beamformer/beamformer.h>
#include <mne/inv/source_estimate.h>
#include <mne/fwd/forward.h>
#include <mne/fs/label.h>
#include <mne/core/channel_name.h>
#include <mne/core/covariance.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/core/evoked.h>
#include <mne/core/info.h>
#include <mne/io/fiff/fiff_evoked_io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <format>
#include <vector>
#include <string>
#include <cmath>
#include <filesystem>
#include <map>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * Cross validates the LCMV beamformer pipeline against mne-python.
 */
class TestLCMVPython
{
public:
    void initTestCase();
    void powerMatches_data();
    void powerMatches();
    void timeCoursesMatch_data();
    void timeCoursesMatch();
    void dicsPowerMatches_data();
    void dicsPowerMatches();
    void resolutionMatrixMatches();
    void rejectsInvalidInput();

private:
    const Beamformer& makeFilter(BeamformerPickOri pickOri, BeamformerWeightNorm weightNorm, double reg = 0.05);
    const Beamformer& makeDicsFilter(BeamformerPickOri pickOri);

    std::map<std::string, Beamformer> m_filters; /**< Each 7928-source filter takes seconds, so build each once. */
    std::map<int, Beamformer> m_dicsFilters;
    Forward m_fwd;
    Info m_info;
    Covariance m_noiseCov;
    Covariance m_dataCov;
    Evoked m_evoked;
};

//=============================================================================================================

void TestLCMVPython::initTestCase()
{
    const std::string base = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data";
    const std::filesystem::path fwdFile = mne::path_from_utf8(base + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif");
    const std::filesystem::path covFile = mne::path_from_utf8(base + "/MEG/sample/sample_audvis-cov.fif");
    const std::filesystem::path aveFile = mne::path_from_utf8(base + "/MEG/sample/sample_audvis-ave.fif");
    MNE_VERIFY2(std::filesystem::exists(fwdFile) && std::filesystem::exists(covFile) && std::filesystem::exists(aveFile), "test data missing");

    Evoked sampleEvoked = read_evoked((base + "/MEG/sample/sample_audvis-ave.fif"), 0, {}, false).value();
    StringList good;
    for (const std::string& name : sampleEvoked.info.ch_names) {
        if (name.starts_with("MEG") && !std::ranges::contains(sampleEvoked.info.bads, name))
            good.push_back(name);
    }
    MNE_COMPARE(good.size(), 305);

    // The forward stores "MEG0113", the evoked and covariance files "MEG 0113"; both list them in the same order.
    Forward fullFwd((base + "/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif"));
    StringList fwdGood;
    for (const std::string& name : fullFwd.sol.row_names) {
        if (name.starts_with("MEG") && !mne::same_channel(name, "MEG 2443"))
            fwdGood.push_back(name);
    }
    m_fwd = fullFwd.pick_channels(fwdGood);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(m_fwd.sol.data.extent(0))), 305);
    MNE_COMPARE(m_fwd.source_ori, FIFFV_MNE_FREE_ORI);
    m_fwd.sol.row_names = good;

    m_evoked = sampleEvoked.pick_channels(good);
    m_evoked.info.bads.clear();
    m_info = m_evoked.info;

    Covariance cov = read_cov((base + "/MEG/sample/sample_audvis-cov.fif")).value();
    m_noiseCov = cov.pick_channels(good).prepare_noise_cov(m_info, good);
    MNE_COMPARE(static_cast<int>(m_noiseCov.eig.size()), 305);

    const Eigen::Map<const Eigen::MatrixXd> G(m_fwd.sol.data.data_handle(), static_cast<Eigen::Index>(m_fwd.sol.data.extent(0)), static_cast<Eigen::Index>(m_fwd.sol.data.extent(1)));
    const VectorXd g1 = G.col(300) * 20e-9;
    const VectorXd g2 = G.col(15002) * 30e-9;
    m_dataCov = m_noiseCov;
    Eigen::Map<Eigen::MatrixXd>(m_dataCov.data.data_handle(), static_cast<Eigen::Index>(m_dataCov.data.extent(0)), static_cast<Eigen::Index>(m_dataCov.data.extent(1))) += g1 * g1.transpose() + g2 * g2.transpose();

    MatrixXd data(305, 3);
    data << g1, g2, g1 + g2;
    {
        const Eigen::MatrixXd value = data;
        m_evoked.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }
    {
        const Eigen::RowVectorXf value = RowVectorXf::LinSpaced(3, 0.0f, 2.0f / static_cast<float>(m_info.sfreq));
        m_evoked.times.assign(value.data(), value.data() + value.size());
    }
}

//=============================================================================================================

const Beamformer& TestLCMVPython::makeFilter(BeamformerPickOri pickOri, BeamformerWeightNorm weightNorm, double reg)
{
    const std::string key = std::format("{}/{}/{}", static_cast<int>(pickOri), static_cast<int>(weightNorm), reg);
    auto it = m_filters.find(key);
    if (it == m_filters.end())
        it = m_filters.emplace(key, LCMV::makeLCMV(m_info, m_fwd, m_dataCov, reg, m_noiseCov, pickOri, weightNorm)).first;
    return it->second;
}

//=============================================================================================================

const Beamformer& TestLCMVPython::makeDicsFilter(BeamformerPickOri pickOri)
{
    auto it = m_dicsFilters.find(static_cast<int>(pickOri));
    if (it == m_dicsFilters.end())
        it = m_dicsFilters
                 .emplace(static_cast<int>(pickOri), DICS::makeDICS(m_info, m_fwd, {m_dataCov.data}, VectorXd::Constant(1, 10.0), 0.05, true, m_noiseCov, pickOri, BeamformerWeightNorm::UnitNoiseGain))
                 .first;
    return it->second;
}

//=============================================================================================================

void TestLCMVPython::powerMatches_data()
{
    mne::test::add_column<int>("pickOri");
    mne::test::add_column<int>("weightNorm");
    mne::test::add_column<double>("reg");
    mne::test::add_column<int>("filterRows");
    mne::test::add_column<double>("powerSum");
    mne::test::add_column<double>("power100");
    mne::test::add_column<double>("power5000");
    mne::test::add_column<int>("argmax");

    const int none = static_cast<int>(BeamformerPickOri::None);
    const int maxPower = static_cast<int>(BeamformerPickOri::MaxPower);
    mne::test::new_row("free, unnormalised") << none << static_cast<int>(BeamformerWeightNorm::None) << 0.05 << 23784
                                             << 8.834115290796594e-11 << 4.7926169658469376e-15 << 2.032980225149012e-14 << 6133;
    mne::test::new_row("free, unit-noise-gain") << none << static_cast<int>(BeamformerWeightNorm::UnitNoiseGain) << 0.05 << 23784
                                                << 23943.98187560067 << 3.87168888569237 << 3.0750761366811536 << 119;
    mne::test::new_row("max-power, unit-noise-gain") << maxPower << static_cast<int>(BeamformerWeightNorm::UnitNoiseGain) << 0.05 << 7928
                                                     << 8286.943166029216 << 23.582274970244725 << 3.56500089692165 << 100;
    // With reg = 2 the NAI noise level is the loading factor. At reg = 0.05 it is
    // the smallest signal eigenvalue of the whitened covariance, which
    // mne-python's whitener leaves at 0.99999 instead of 1.
    mne::test::new_row("max-power, NAI") << maxPower << static_cast<int>(BeamformerWeightNorm::NAI) << 2.0 << 7928
                                         << 4253.91188058609 << 11.001400403194454 << 1.662518843119221 << 100;
}

void TestLCMVPython::powerMatches()
{
    MNE_FETCH(int, pickOri);
    MNE_FETCH(int, weightNorm);
    MNE_FETCH(double, reg);
    MNE_FETCH(int, filterRows);
    MNE_FETCH(double, powerSum);
    MNE_FETCH(double, power100);
    MNE_FETCH(double, power5000);
    MNE_FETCH(int, argmax);

    const Beamformer& filters = makeFilter(static_cast<BeamformerPickOri>(pickOri), static_cast<BeamformerWeightNorm>(weightNorm), reg);
    MNE_VERIFY(filters.isValid());
    MNE_COMPARE(static_cast<int>(filters.weights[0].rows()), filterRows);

    const VectorXd power = LCMV::applyLCMVCov(m_dataCov, filters).data.col(0);
    MNE_COMPARE(static_cast<int>(power.size()), 7928);
    MNE_VERIFY2(std::abs(power.sum() - powerSum) < 1e-6 * powerSum,
                std::format("power sum {:.12g}", power.sum()));
    MNE_VERIFY2(std::abs(power(100) - power100) < 1e-6 * power100,
                std::format("power[100] {:.12g}", power(100)));
    MNE_VERIFY2(std::abs(power(5000) - power5000) < 1e-6 * power5000,
                std::format("power[5000] {:.12g}", power(5000)));
    Index best = 0;
    power.maxCoeff(&best);
    MNE_COMPARE(static_cast<int>(best), argmax);
}

//=============================================================================================================

void TestLCMVPython::timeCoursesMatch_data()
{
    mne::test::add_column<int>("pickOri");
    mne::test::add_column<Vector3d>("source100");
    mne::test::add_column<Vector3d>("source5000");
    mne::test::add_column<double>("absSum");

    mne::test::new_row("free, combined") << static_cast<int>(BeamformerPickOri::None)
                                         << Vector3d(0.9317371581675588, 0.05962183003068565, 0.9026704338521776)
                                         << Vector3d(0.07574167387977182, 0.2633238075477357, 0.3146747177227996)
                                         << 1879.888976234267;
    mne::test::new_row("max-power") << static_cast<int>(BeamformerPickOri::MaxPower)
                                    << Vector3d(4.7520149375907605, 0.025059300341290825, 4.777074330060717)
                                    << Vector3d(0.011339320536895105, 1.601521818080431, 1.6128611678629459)
                                    << 2550.7834908739705;
}

void TestLCMVPython::timeCoursesMatch()
{
    MNE_FETCH(int, pickOri);
    MNE_FETCH(Vector3d, source100);
    MNE_FETCH(Vector3d, source5000);
    MNE_FETCH(double, absSum);

    const BeamformerPickOri ori = static_cast<BeamformerPickOri>(pickOri);
    const Beamformer& filters = makeFilter(ori, BeamformerWeightNorm::UnitNoiseGain);
    const Beamformer& dics = makeDicsFilter(ori);
    const float tstep = 1.0f / static_cast<float>(m_info.sfreq);

    // mne-python's apply_dics on the same matrices gives the LCMV values too.
    std::vector<SourceEstimate> stcs{LCMV::applyLCMV(m_evoked, filters),
                                     LCMV::applyLCMVRaw(m_evoked.data, 0.5f, tstep, filters),
                                     DICS::applyDICS(m_evoked.data, 0.5f, tstep, dics)};
    for (auto&& epochs : {LCMV::applyLCMVEpochs({m_evoked.data, m_evoked.data}, 0.5f, tstep, filters),
                          DICS::applyDICSEpochs({m_evoked.data, m_evoked.data}, 0.5f, tstep, dics)}) {
        stcs.insert(stcs.end(), epochs.begin(), epochs.end()); // append_range needs libstdc++ 15
    }
    MNE_COMPARE(stcs.size(), std::size_t{7});

    for (int i = 0; i < std::ssize(stcs); ++i) {
        const SourceEstimate& stc = stcs[i];
        MNE_COMPARE(static_cast<int>(stc.data.rows()), 7928);
        MNE_COMPARE(static_cast<int>(stc.data.cols()), 3);
        MNE_COMPARE(stc.tmin, i == 0 ? 0.0f : 0.5f);
        MNE_COMPARE(stc.tstep, tstep);

        const Vector3d s100 = stc.data.row(100).transpose();
        const Vector3d s5000 = stc.data.row(5000).transpose();
        MNE_VERIFY2((s100 - source100).norm() < 1e-6 * source100.norm(),
                    std::format("{} source 100: {:.10g} {:.10g} {:.10g}", i, s100[0], s100[1], s100[2]));
        MNE_VERIFY2((s5000 - source5000).norm() < 1e-6 * source5000.norm(),
                    std::format("{} source 5000: {:.10g} {:.10g} {:.10g}", i, s5000[0], s5000[1], s5000[2]));
        const double sum = stc.data.cwiseAbs().sum();
        MNE_VERIFY2(std::abs(sum - absSum) < 1e-6 * absSum, std::format("{} abs sum {:.12g}", i, sum));
    }

    // Evoked channels are matched to the filter by name, as mne's apply_lcmv, whatever their order
    MNE_COMPARE(filters.chNames.size(), static_cast<Eigen::Index>(m_evoked.data.extent(0)));
    Evoked reordered = m_evoked;
    {
        const Eigen::MatrixXd value = Eigen::Map<const Eigen::MatrixXd>(m_evoked.data.data_handle(), static_cast<Eigen::Index>(m_evoked.data.extent(0)), static_cast<Eigen::Index>(m_evoked.data.extent(1))).colwise().reverse();
        reordered.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }
    std::reverse(reordered.info.ch_names.begin(), reordered.info.ch_names.end());
    MNE_VERIFY(LCMV::applyLCMV(reordered, filters).data.isApprox(stcs[0].data));

    ScopedLogCapture capture;
    MNE_VERIFY(LCMV::applyLCMVEpochs({m_evoked.data}, 0.0f, tstep, dics).empty());
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "LCMV::applyLCMVEpochs - Invalid or non-LCMV filters!"), capture.dump().c_str());
    capture.clear();
    MNE_VERIFY(DICS::applyDICS(m_evoked.data, 0.0f, tstep, dics, 1).empty());
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "DICS::applyDICS - freqIdx 1 out of range (0..0)!"), capture.dump().c_str());
}

//=============================================================================================================

void TestLCMVPython::dicsPowerMatches_data()
{
    mne::test::add_column<int>("pickOri");
    mne::test::add_column<double>("powerSum");
    mne::test::add_column<double>("power100");
    mne::test::add_column<int>("argmax");

    mne::test::new_row("free") << static_cast<int>(BeamformerPickOri::None) << 23943.98187563626 << 3.871688885703522 << 119;
    mne::test::new_row("max-power") << static_cast<int>(BeamformerPickOri::MaxPower) << 8286.94316605092 << 23.58227497083058 << 100;
}

void TestLCMVPython::dicsPowerMatches()
{
    MNE_FETCH(int, pickOri);
    MNE_FETCH(double, powerSum);
    MNE_FETCH(double, power100);
    MNE_FETCH(int, argmax);

    const Beamformer& filters = makeDicsFilter(static_cast<BeamformerPickOri>(pickOri));
    MNE_VERIFY(filters.isValid());

    const VectorXd power = DICS::applyDICSCsd({m_dataCov.data}, VectorXd::Constant(1, 10.0), filters).data.col(0);
    MNE_COMPARE(static_cast<int>(power.size()), 7928);
    MNE_VERIFY2(std::abs(power.sum() - powerSum) < 1e-6 * powerSum,
                std::format("power sum {:.12g}", power.sum()));
    MNE_VERIFY2(std::abs(power(100) - power100) < 1e-6 * power100,
                std::format("power[100] {:.12g}", power(100)));
    Index best = 0;
    power.maxCoeff(&best);
    MNE_COMPARE(static_cast<int>(best), argmax);

    // Same matrices as LCMV, so the signed max-power orientations must agree.
    if (filters.pickOri == BeamformerPickOri::MaxPower) {
        const Beamformer& lcmv = makeFilter(BeamformerPickOri::MaxPower, BeamformerWeightNorm::UnitNoiseGain);
        MNE_VERIFY((filters.maxPowerOri - lcmv.maxPowerOri).cwiseAbs().maxCoeff() < 1e-6);
    }
}

//=============================================================================================================

void TestLCMVPython::resolutionMatrixMatches()
{
    Label v1;
    MNE_VERIFY(Label::read((mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/subjects/sample/label/lh.V1.label"), v1));
    const Forward fwd = m_fwd.pick_regions({v1});
    MNE_COMPARE(static_cast<int>(fwd.nsource), 70);

    const MatrixXd R = LCMV::makeLCMVResolutionMatrix(fwd, m_info, m_dataCov, 0.05, m_noiseCov);
    MNE_COMPARE(static_cast<int>(R.rows()), 210);
    MNE_COMPARE(static_cast<int>(R.cols()), 210);

    const double trace = R.trace();
    const double absSum = R.cwiseAbs().sum();
    MNE_VERIFY2(std::abs(trace - 18618495563.21897) < 1e-6 * 18618495563.21897, std::format("trace {:.12g}", trace));
    MNE_VERIFY2(std::abs(absSum - 1267800906128.2031) < 1e-6 * 1267800906128.2031, std::format("abs sum {:.12g}", absSum));
    MNE_VERIFY(std::abs(R(0, 0) - 380180129.19977117) < 1e-6 * 380180129.19977117);
    MNE_VERIFY(std::abs(R(4, 7) - 51239160.0045701) < 1e-6 * 51239160.0045701);
    Index row = 0;
    Index col = 0;
    R.cwiseAbs().maxCoeff(&row, &col);
    MNE_COMPARE(static_cast<int>(row * 210 + col), 23400);
}

//=============================================================================================================

void TestLCMVPython::rejectsInvalidInput()
{
    ScopedLogCapture capture;
    MNE_VERIFY(!LCMV::makeLCMV(m_info, Forward(), m_dataCov, 0.05, m_noiseCov).isValid());
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "LCMV::makeLCMV - Forward solution has no gain matrix!"), capture.dump().c_str());
    Covariance smallCov = m_dataCov;
    {
        const Eigen::MatrixXd value = Eigen::Map<const Eigen::MatrixXd>(smallCov.data.data_handle(), static_cast<Eigen::Index>(smallCov.data.extent(0)), static_cast<Eigen::Index>(smallCov.data.extent(1))).topLeftCorner(10, 10).eval();
        smallCov.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }
    capture.clear();
    MNE_VERIFY(!LCMV::makeLCMV(m_info, m_fwd, smallCov, 0.05, m_noiseCov).isValid());
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, std::regex("Data covariance dimension \\(10 x 10\\)")), capture.dump().c_str());

    const VectorXd f10 = VectorXd::Constant(1, 10.0);
    capture.clear();
    MNE_VERIFY(!DICS::makeDICS(m_info, m_fwd, {}, f10).isValid());
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "DICS::makeDICS - No CSD matrices provided!"), capture.dump().c_str());
    capture.clear();
    MNE_VERIFY(!DICS::makeDICS(m_info, m_fwd, {m_dataCov.data, m_dataCov.data}, f10).isValid());
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "DICS::makeDICS - Frequency vector size mismatch with CSD count!"), capture.dump().c_str());
    capture.clear();
    MNE_VERIFY(!DICS::makeDICS(m_info, Forward(), {m_dataCov.data}, f10).isValid());
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "DICS::makeDICS - Forward solution has no gain matrix!"), capture.dump().c_str());
    capture.clear();
    MNE_VERIFY(!DICS::makeDICS(m_info, m_fwd, {smallCov.data}, f10).isValid());
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "DICS::makeDICS - CSD[0] dimension mismatch!"), capture.dump().c_str());

    // A DICS filter for one frequency rejects two CSDs, a bad frequency index and LCMV filters.
    const Beamformer& dics = makeDicsFilter(BeamformerPickOri::MaxPower);
    capture.clear();
    MNE_COMPARE(DICS::applyDICSCsd({m_dataCov.data, m_dataCov.data}, VectorXd::Constant(2, 10.0), dics).data.size(), Index(0));
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "DICS::applyDICSCsd - CSD count (2) does not match filter count (1)!"), capture.dump().c_str());
    capture.clear();
    MNE_COMPARE(DICS::applyDICS(m_evoked.data, 0.0f, 0.01f, dics, 1).data.size(), Index(0));
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "DICS::applyDICS - freqIdx 1 out of range (0..0)!"), capture.dump().c_str());
    const Beamformer& lcmv = makeFilter(BeamformerPickOri::MaxPower, BeamformerWeightNorm::UnitNoiseGain);
    capture.clear();
    MNE_COMPARE(DICS::applyDICS(m_evoked.data, 0.0f, 0.01f, lcmv, 0).data.size(), Index(0));
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "DICS::applyDICS - Invalid or non-DICS filters!"), capture.dump().c_str());
    capture.clear();
    MNE_COMPARE(DICS::applyDICSCsd({m_dataCov.data}, f10, lcmv).data.size(), Index(0));
    MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "DICS::applyDICSCsd - Invalid or non-DICS filters!"), capture.dump().c_str());
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestLCMVPython, MNE_TEST_DATA(powerMatches), MNE_TEST_DATA(timeCoursesMatch), MNE_TEST_DATA(dicsPowerMatches), MNE_TEST(resolutionMatrixMatches), MNE_TEST(rejectsInvalidInput))
