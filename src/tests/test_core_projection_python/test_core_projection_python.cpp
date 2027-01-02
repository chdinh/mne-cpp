//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_core_projection_python.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     July, 2026
 * @brief    Checks SSP projections and the projector against mne-python.
 *
 * A wrong projector does not crash anything, it quietly removes the wrong
 * signal subspace from every later result, so this is worth pinning to an
 * independent implementation rather than to MNE-CPP's own output.
 *
 * Reference values were produced with:
 *
 *   import mne
 *   from mne._fiff.proj import make_projector
 *   raw = mne.io.read_raw_fif('sample_audvis_trunc_raw.fif')
 *   for p in raw.info['projs']:
 *       print(p['desc'], p['kind'], p['data']['ncol'], p['data']['data'].sum())
 *   proj, nproj, U = make_projector(raw.info['projs'], raw.info['ch_names'],
 *                                   bads=raw.info['bads'])
 *   print(nproj, proj.shape, np.trace(proj), proj.sum())
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/core/raw.h>
#include <mne/core/projection.h>
#include <mne/core/info.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>
#include <string>
#include <cmath>
#include <filesystem>
#include <cstdint>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * DECLARE CLASS TestProjectionPython
 *
 * @brief Compares Projection against mne-python reference values.
 */
class TestProjectionPython
{
public:
    TestProjectionPython() = default;

private:
    static std::string rawPath();

    Info m_info;

public:
    void initTestCase();

    void projections_matchPython_data();
    void projections_matchPython();

    void projector_matchesPython();
    void projector_isIdempotentAndSymmetric();
    void projector_withoutProjsIsIdentity();
    void projector_ignoresInactiveProjections();
};

//=============================================================================================================
// DEFINE METHODS
//=============================================================================================================

std::string TestProjectionPython::rawPath()
{
    return mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif";
}

//=============================================================================================================

void TestProjectionPython::initTestCase()
{
    if (!std::filesystem::exists(mne::path_from_utf8(rawPath()))) {
        MNE_SKIP("Raw test data not found");
    }

    Raw raw = read_raw_fif(rawPath()).value();
    m_info = raw.info;

    // mne-python reports four projections and 376 channels for this file.
    MNE_COMPARE(m_info.projs.size(), 4);
    MNE_COMPARE(m_info.ch_names.size(), 376);
}

//=============================================================================================================

void TestProjectionPython::projections_matchPython_data()
{
    mne::test::add_column<int>("index");
    mne::test::add_column<std::string>("desc");
    mne::test::add_column<int>("kind");
    mne::test::add_column<int>("ncol");
    mne::test::add_column<double>("dataSum");

    // Straight from mne-python. The sum pins all 102 or 60 weights of each
    // vector, so a reader that dropped or reordered entries still fails.
    mne::test::new_row("PCA-v1") << 0 << "PCA-v1" << 1 << 102 << 2.479997158;
    mne::test::new_row("PCA-v2") << 1 << "PCA-v2" << 1 << 102 << -7.375615597;
    mne::test::new_row("PCA-v3") << 2 << "PCA-v3" << 1 << 102 << 1.150934458;
    mne::test::new_row("EEG ref") << 3 << "Average EEG reference" << 10 << 60 << 7.745965958;
}

//=============================================================================================================

void TestProjectionPython::projections_matchPython()
{
    MNE_FETCH(int, index);
    MNE_FETCH(std::string, desc);
    MNE_FETCH(int, kind);
    MNE_FETCH(int, ncol);
    MNE_FETCH(double, dataSum);

    const Projection& p = m_info.projs.at(index);

    MNE_COMPARE(p.desc, desc);
    MNE_COMPARE(static_cast<int>(p.kind), kind);
    MNE_VERIFY2(!p.data.empty(), "projection carries no data");
    MNE_COMPARE(static_cast<int>(p.data.ncol), ncol);
    MNE_COMPARE(static_cast<int>(p.data.nrow), 1);

    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(p.data.data.extent(1))), ncol);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(p.data.data.extent(0))), 1);

    const double sum = Eigen::Map<const Eigen::MatrixXd>(p.data.data.data_handle(), static_cast<Eigen::Index>(p.data.data.extent(0)), static_cast<Eigen::Index>(p.data.data.extent(1))).sum();
    MNE_VERIFY2(std::fabs(sum - dataSum) < 1.0e-6,
                std::format("{} weights sum to {:.12g}, mne-python says {:.12g}", desc, sum, dataSum));

    // The vector names have to line up with the weights, otherwise the
    // projector is applied to the wrong channels.
    MNE_COMPARE(p.data.col_names.size(), ncol);

    // Projections come out of the file inactive; activation is a later step.
    MNE_COMPARE(p.active, false);
}

//=============================================================================================================

void TestProjectionPython::projector_matchesPython()
{
    // MNE-CPP and mne-python differ here, deliberately. Projection::make_projector
    // only counts projections whose active flag is set, while mne-python builds
    // the projector from every projection it is given regardless of the flag.
    // Projections come out of a file inactive, so MNE-CPP callers have to call
    // activate_projs first, which is what Evoked does. Without it the
    // projector is the identity and the file's projections silently do nothing.
    Info info = m_info;
    Projection::activate_projs(info.projs);

    mne::Matrix<double> proj;
    const std::int32_t nproj = info.make_projector(proj);

    // mne-python: nproj 4, shape 376x376, trace 372, sum 255.125263745.
    MNE_COMPARE(static_cast<int>(nproj), 4);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(proj.extent(0))), 376);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(proj.extent(1))), 376);

    // The trace of a projector is its rank. Removing four vectors from 376
    // channels has to leave 372, so this single number confirms the projector
    // removes exactly as much as it should, no more and no less.
    const double trace = Eigen::Map<const Eigen::MatrixXd>(proj.data_handle(), static_cast<Eigen::Index>(proj.extent(0)), static_cast<Eigen::Index>(proj.extent(1))).trace();
    MNE_VERIFY2(std::fabs(trace - 372.0) < 1.0e-6,
                std::format("projector trace is {:.12g}, expected 372 (376 channels minus 4 projections)", trace));

    const double sum = Eigen::Map<const Eigen::MatrixXd>(proj.data_handle(), static_cast<Eigen::Index>(proj.extent(0)), static_cast<Eigen::Index>(proj.extent(1))).sum();
    MNE_VERIFY2(std::fabs(sum - 255.125263745) < 1.0e-5,
                std::format("projector sums to {:.12g}, mne-python says 255.125263745", sum));
}

//=============================================================================================================

void TestProjectionPython::projector_isIdempotentAndSymmetric()
{
    Info info = m_info;
    Projection::activate_projs(info.projs);

    mne::Matrix<double> proj;
    MNE_COMPARE(static_cast<int>(info.make_projector(proj)), 4);

    // These are the defining properties of an orthogonal projector and they
    // hold whatever the data is, so they catch an error the reference numbers
    // above could only catch on this one file.
    const mne::Matrix<double> again = (proj * proj - proj);
    const double idem = Eigen::Map<const Eigen::MatrixXd>(again.data_handle(), static_cast<Eigen::Index>(again.extent(0)), static_cast<Eigen::Index>(again.extent(1))).cwiseAbs().maxCoeff();
    MNE_VERIFY2(idem < 1.0e-10,
                std::format("P*P differs from P by up to {}, projector is not idempotent", idem));

    const mne::Matrix<double> skew = (proj - proj.transpose());
    const double asym = Eigen::Map<const Eigen::MatrixXd>(skew.data_handle(), static_cast<Eigen::Index>(skew.extent(0)), static_cast<Eigen::Index>(skew.extent(1))).cwiseAbs().maxCoeff();
    MNE_VERIFY2(asym < 1.0e-12,
                std::format("P differs from its transpose by up to {}", asym));

    // Applying the projector twice must equal applying it once, on real data
    // rather than on the matrix alone.
    VectorXd v = VectorXd::LinSpaced(static_cast<Eigen::Index>(proj.extent(1)), -1.0, 1.0);
    const VectorXd once = Eigen::Map<const Eigen::MatrixXd>(proj.data_handle(), static_cast<Eigen::Index>(proj.extent(0)), static_cast<Eigen::Index>(proj.extent(1))) * v;
    const VectorXd twice = Eigen::Map<const Eigen::MatrixXd>(proj.data_handle(), static_cast<Eigen::Index>(proj.extent(0)), static_cast<Eigen::Index>(proj.extent(1))) * once;
    MNE_VERIFY2((once - twice).cwiseAbs().maxCoeff() < 1.0e-10,
                "projecting twice differs from projecting once");
}

//=============================================================================================================

void TestProjectionPython::projector_withoutProjsIsIdentity()
{
    Info info = m_info;
    info.projs.clear();

    mne::Matrix<double> proj;
    const std::int32_t nproj = info.make_projector(proj);

    // With nothing to remove the projector has to be the identity, otherwise
    // it would alter data it was never asked to touch.
    MNE_COMPARE(static_cast<int>(nproj), 0);
    MNE_COMPARE(static_cast<int>(static_cast<Eigen::Index>(proj.extent(0))), 376);

    const double err = (Eigen::Map<const Eigen::MatrixXd>(proj.data_handle(), static_cast<Eigen::Index>(proj.extent(0)), static_cast<Eigen::Index>(proj.extent(1))) - MatrixXd::Identity(static_cast<Eigen::Index>(proj.extent(0)), static_cast<Eigen::Index>(proj.extent(1)))).cwiseAbs().maxCoeff();
    MNE_VERIFY2(err < 1.0e-12,
                std::format("empty projector differs from identity by up to {}", err));
}

//=============================================================================================================

void TestProjectionPython::projector_ignoresInactiveProjections()
{
    // Pinning the behaviour that differs from mne-python, so a future change
    // to it is a deliberate decision rather than an accident. As loaded, the
    // projections are inactive and MNE-CPP builds no projector from them.
    for (const Projection& p : m_info.projs) {
        MNE_COMPARE(p.active, false);
    }

    mne::Matrix<double> proj;
    Info info = m_info;
    MNE_COMPARE(static_cast<int>(info.make_projector(proj)), 0);

    // Activating them is what makes the projector real.
    Projection::activate_projs(info.projs);
    for (const Projection& p : info.projs) {
        MNE_COMPARE(p.active, true);
    }
    MNE_COMPARE(static_cast<int>(info.make_projector(proj)), 4);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestProjectionPython, MNE_TEST_DATA(projections_matchPython), MNE_TEST(projector_matchesPython), MNE_TEST(projector_isIdempotentAndSymmetric), MNE_TEST(projector_withoutProjsIsIdentity), MNE_TEST(projector_ignoresInactiveProjections))
