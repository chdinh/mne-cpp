//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2020-2026 MNE-CPP Authors
 *
 * @file     test_core_transform.cpp
 * @author   Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Ruben Dörfel <doerfelruben@aol.com>
 * @since    0.1.6
 * @date     September, 2020
 * @brief     Testframe for Transform.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/log.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/core/transform.h>
#include <mne/core/dig_point.h>
#include <mne/core/dig_point_set.h>
#include <mne/io/fiff/fiff_trans_io.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/byte_stream.h>

//=============================================================================================================
// Eigen
//=============================================================================================================

#include <Eigen/Dense>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>
#include <string>
#include <cmath>
#include <filesystem>

//=============================================================================================================
// Used Namespaces
//=============================================================================================================

using namespace mne;

//=============================================================================================================
/**
 * DECLARE CLASS TestCoreTransform
 *
 * @brief The TestCoreTransform class provides read write read fiff verification tests
 *
 */
class TestCoreTransform
{
public:
    TestCoreTransform();

public:
    void initTestCase();
    void compareTrans();
    void transformsMatchMnePython();
    void transformToHeadMatchesMnePython();
    void readersReportWhyTheyFail();
    void readsAsciiTransforms();

private:
    std::string transPath() const;

    mne::TemporaryDirectory m_tempDir;
    mne::Transform m_transRef;
    mne::Transform m_transTest;
};

//=============================================================================================================

TestCoreTransform::TestCoreTransform()
{
}

//=============================================================================================================

void TestCoreTransform::initTestCase()
{
    MNE_VERIFY(m_tempDir.is_valid());
    const std::string testPath = mne::utf8_from_path(m_tempDir.file_path("test-trans.fif"));
    const auto ref = read_trans(transPath());
    MNE_VERIFY(ref);
    m_transRef = *ref;
    MNE_VERIFY(write_trans(testPath, m_transRef));
    const auto test = read_trans(testPath);
    MNE_VERIFY(test);
    m_transTest = *test;
}

//=============================================================================================================

std::string TestCoreTransform::transPath() const
{
    return mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/all-trans.fif";
}

//=============================================================================================================

void TestCoreTransform::compareTrans()
{
    // write_trans: what write_trans() stores reads back unchanged.
    MNE_VERIFY(m_transRef == m_transTest);
}

//=============================================================================================================

void TestCoreTransform::transformsMatchMnePython()
{
    // Reference values produced by mne.read_trans(all-trans.fif) (meg -> head, the first transform),
    // mne.transforms.invert_transform of it, and mne.head_to_mri(pos, "sample", mri_head_t, kind="mri")
    // with the mri -> head transform of the same file (mne 1.11).
    const double readTrans[12] = {9.9141997098922729e-01, -3.9936363697052002e-02, -1.2446729093790054e-01, -6.1293090693652630e-03,
                                  6.0661152005195618e-02, 9.8401170969009399e-01, 1.6745623946189880e-01, 6.3605606555938721e-05,
                                  1.1578965932130814e-01, -1.7356973886489868e-01, 9.7799116373062134e-01, 6.4741522073745728e-02};
    const double invTrans[12] = {0.9914193955587981, 0.06066112332867531, 0.11578959703722973, -0.00142353724729645,
                                 -0.03993634163644685, 0.9840113043178268, -0.17356966725036418, 0.01092979362676358,
                                 -0.12446723340628951, 0.167456169748572, 0.9779907586670634, -0.06409015958396738};
    MNE_COMPARE(m_transRef.from, FIFFV_COORD_DEVICE);
    MNE_COMPARE(m_transRef.to, FIFFV_COORD_HEAD);
    const mne::Transform inv = m_transRef.inverted();
    MNE_COMPARE(inv.from, FIFFV_COORD_HEAD);
    MNE_COMPARE(inv.to, FIFFV_COORD_DEVICE);
    for (int k = 0; k < 12; ++k) {
        MNE_VERIFY(std::abs(mne::matrix_view(m_transRef.trans)[k / 4, k % 4] - readTrans[k]) < 1e-7);
        MNE_VERIFY(std::abs(mne::matrix_view(inv.trans)[k / 4, k % 4] - invTrans[k]) < 1e-6);
    }

    const mne::Transform mriHead = read_trans(transPath(), FIFFV_COORD_MRI, FIFFV_COORD_HEAD).value();
    MNE_COMPARE(mriHead.from, FIFFV_COORD_MRI);
    // A transform stored the other way round is returned inverted.
    const mne::Transform headDevice = read_trans(transPath(), FIFFV_COORD_HEAD, FIFFV_COORD_DEVICE).value();
    MNE_VERIFY(headDevice == m_transRef.inverted());
    Eigen::MatrixX3f pos(3, 3);
    pos << 0.01f, -0.02f, 0.05f, -0.07f, 0.03f, 0.04f, 0.0f, 0.09f, -0.01f;
    // head_to_mri = head -> MRI in mm
    const Eigen::MatrixX3f mri = Eigen::Map<const Eigen::MatrixX3f>(mriHead.apply_inverse_trans(mne::MatrixView<const float>(pos.data(), pos.rows(), 3)).data_handle(), pos.rows(), 3) * 1000.0f;
    const double expected[9] = {13.55253029986492, -33.996522836108035, 1.0136428961476027, -66.10321186244052, 11.655015359808171,
                                24.907160211429286, 2.8693068357474707, 90.24865002689394, 16.793511554342192};
    for (int k = 0; k < 9; ++k) {
        MNE_VERIFY2(std::abs(mri(k / 3, k % 3) - expected[k]) < 1e-3, std::format("head_to_mri {}: {}", k, mri(k / 3, k % 3)));
    }
}

//=============================================================================================================

void TestCoreTransform::transformToHeadMatchesMnePython()
{
    // Reference values produced by mne.channels.transform_to_head(make_dig_montage(ch_pos={E1, E2},
    // nasion, lpa, rpa, coord_frame="unknown")) (mne 1.11).
    auto point = [](int kind, int ident, float x, float y, float z) {
        DigPoint p;
        p.kind = kind;
        p.ident = ident;
        p.coord_frame = FIFFV_COORD_UNKNOWN;
        p.r[0] = x;
        p.r[1] = y;
        p.r[2] = z;
        return p;
    };
    DigPointSet dig({point(FIFFV_POINT_CARDINAL, FIFFV_POINT_LPA, -0.071f, 0.008f, -0.013f),
                     point(FIFFV_POINT_CARDINAL, FIFFV_POINT_NASION, 0.012f, 0.105f, 0.021f),
                     point(FIFFV_POINT_CARDINAL, FIFFV_POINT_RPA, 0.077f, 0.011f, -0.004f),
                     point(FIFFV_POINT_EEG, 1, 0.02f, 0.05f, 0.09f),
                     point(FIFFV_POINT_EEG, 2, -0.06f, -0.03f, 0.07f)});
    MNE_VERIFY(dig.transform_to_head());

    const double expected[5][3] = {{-8.6855529027317899e-02, 0.0, 0.0},
                                   {0.0, 9.9549570955302175e-02, 0.0},
                                   {6.1448213339488196e-02, 0.0, 0.0},
                                   {0.01105838580892796, 0.06654609421407334, 0.08147688399964782},
                                   {-0.07160979103098487, -0.01280946393687563, 0.08976349540095378}};
    for (int i = 0; i < 5; ++i) {
        MNE_COMPARE(dig[i].coord_frame, FIFFV_COORD_HEAD);
        for (int c = 0; c < 3; ++c) {
            MNE_VERIFY2(std::abs(dig[i].r[c] - expected[i][c]) < 1e-6, std::format("point {} axis {}: {}", i, c, dig[i].r[c]));
        }
    }

    DigPointSet noFiducials;
    noFiducials.push_back(point(FIFFV_POINT_EEG, 1, 0.02f, 0.05f, 0.09f));
    MNE_VERIFY(!noFiducials.transform_to_head());
}

//=============================================================================================================

void TestCoreTransform::readersReportWhyTheyFail()
{
    using mne::ErrorCode;
    const std::string missing = mne::utf8_from_path(m_tempDir.file_path("missing-trans.fif"));
    const auto noFile = read_trans(missing);
    MNE_VERIFY(!noFile);
    MNE_COMPARE(noFile.error().code, ErrorCode::Io);
    MNE_VERIFY(std::string_view(noFile.error().what()).contains("missing-trans.fif"));
    // The compact forms throw the same error, so an unhandled failure still names its cause.
    try {
        const mne::Transform trans = read_trans(missing).value();
        MNE_FAIL("no exception");
    } catch (const mne::Error& error) {
        MNE_COMPARE(error.code, ErrorCode::Io);
        MNE_VERIFY(std::string_view(error.what()).contains("missing-trans.fif"));
    }
    MNE_VERIFY_THROWS_EXCEPTION(mne::Error, std::ignore = read_trans(missing).value());
    MNE_VERIFY_THROWS_EXCEPTION(mne::Error, std::ignore = read_trans(transPath(), FIFFV_COORD_MRI, FIFFV_COORD_DEVICE).value());
    const mne::Transform mriHead = read_trans(transPath(), FIFFV_COORD_MRI, FIFFV_COORD_HEAD).value();
    MNE_COMPARE(mriHead.to, FIFFV_COORD_HEAD);

    const std::filesystem::path text = m_tempDir.file_path("not-fiff.fif");
    MNE_VERIFY(mne::write_text_file(text, "not a FIFF file").has_value());
    const auto notFiff = read_trans(text);
    MNE_VERIFY(!notFiff);
    MNE_COMPARE(notFiff.error().code, ErrorCode::Format);

    const auto noSuchFrames = read_trans(transPath(), FIFFV_COORD_MRI, FIFFV_COORD_DEVICE);
    MNE_VERIFY(!noSuchFrames);
    MNE_COMPARE(noSuchFrames.error().code, ErrorCode::NotFound);

    const auto unwritable = write_trans(m_tempDir.file_path("no-dir/trans.fif"), m_transRef);
    MNE_VERIFY(!unwritable);
    MNE_COMPARE(unwritable.error().code, ErrorCode::Io);
}

//=============================================================================================================

void TestCoreTransform::readsAsciiTransforms()
{
    using mne::ErrorCode;
    const std::filesystem::path file = m_tempDir.file_path("head-mri.txt");
    MNE_VERIFY(mne::write_text_file(file, "# head -> MRI, translation in mm\n0 -1 0 10\n1 0 0 -20\n0 0 1 30\n0 0 0 1\n").has_value());
    const auto headMri = read_trans_ascii(file, FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
    MNE_VERIFY(headMri);
    MNE_COMPARE(headMri->from, FIFFV_COORD_HEAD);
    MNE_COMPARE(headMri->to, FIFFV_COORD_MRI);
    MNE_VERIFY((headMri->trans == mne::make_transform<float>({0, 1, 0}, {-1, 0, 0}, {0, 0, 1}, {10.0f / 1000.0f, -20.0f / 1000.0f, 30.0f / 1000.0f})));

    const std::filesystem::path shortFile = m_tempDir.file_path("short.txt");
    MNE_VERIFY(mne::write_text_file(shortFile, "1 0 0 0\n0 1 0 0\n").has_value());
    const auto truncated = read_trans_ascii(shortFile, FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
    MNE_VERIFY(!truncated);
    MNE_COMPARE(truncated.error().code, ErrorCode::Format);

    const auto noFile = read_trans_ascii(m_tempDir.file_path("none.txt"), FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
    MNE_VERIFY(!noFile);
    MNE_COMPARE(noFile.error().code, ErrorCode::Io);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestCoreTransform, MNE_TEST(compareTrans), MNE_TEST(transformsMatchMnePython), MNE_TEST(transformToHeadMatchesMnePython), MNE_TEST(readersReportWhyTheyFail), MNE_TEST(readsAsciiTransforms))
