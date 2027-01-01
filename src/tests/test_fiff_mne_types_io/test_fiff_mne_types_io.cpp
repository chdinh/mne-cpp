//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2015-2026 MNE-CPP Authors
 *
 * @file     test_fiff_mne_types_io.cpp
 * @author   Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>
 * @since    0.1.0
 * @date     December, 2015
 * @brief    The fiff mne types io unit test
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/string_utils.h>
#include "fiff_types_ref.h"
#include <mne/base/log.h>
#include <mne/io/io.h>
#include <mne/io/fiff/fiff_stream.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <string>
#include <iostream>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
/**
 * DECLARE CLASS TestFiffRWR
 *
 * @brief The TestFiffRWR class provides read write read fiff verification tests
 *
 */
class TestFiffMneTypesIO
{
public:
    TestFiffMneTypesIO();

public:
    void initTestCase();
    void checkTransform();
    void cleanupTestCase();

private:
    double dEpsilon;

    std::string sRawName;
    std::string sEvokedName;
};

//=============================================================================================================

TestFiffMneTypesIO::TestFiffMneTypesIO()
: dEpsilon(0.000001)
, sRawName(mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif")
, sEvokedName(mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis-ave.fif")
{
}

//=============================================================================================================

void TestFiffMneTypesIO::initTestCase()
{
    Log::debug("Epsilon {}", dEpsilon);
    Log::debug("Raw File Name {}", sRawName);
    Log::debug("Evoked File Name {}", sEvokedName);
}

//=============================================================================================================

void TestFiffMneTypesIO::checkTransform()
{
    const std::filesystem::path file = mne::path_from_utf8(sEvokedName);
    FIFFStream stream(mne::path_from_utf8(sEvokedName));
    if (!stream.open())
        MNE_FAIL("Failed to open data file.");

    std::optional<FIFFTag> t_pTag;
    fiffCoordTransRec_REF refTransReference;
    mne::Transform transTest;

    bool bTransFound = false;

    for (std::size_t k = 0; k < stream.dir().size(); k++) {
        if (stream.dir()[k].kind == FIFF_COORD_TRANS) {
            if (t_pTag = stream.read_tag(stream.dir()[k].pos); !t_pTag)
                MNE_FAIL("Failed to read FIFF_COORD_TRANS tag.");
            refTransReference = *(fiffCoordTrans_REF)t_pTag->data();
            transTest = t_pTag->to_coord_trans();

            //CHECKS
            MNE_VERIFY(refTransReference.from == transTest.from);
            MNE_VERIFY(refTransReference.to == transTest.to);
            //Check rot
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    //                    printf("rot %f == %f ", refTransReference.rot[i][j], transTest.trans(i,j));
                    MNE_VERIFY(refTransReference.rot[i][j] == (mne::matrix_view(transTest.trans)[i, j]));
                }
            }
            //Check move
            for (int i = 0; i < 3; ++i) {
                //                    printf("move %f == %f ", refTransReference.move[i], transTest.trans(i,3));
                MNE_VERIFY(refTransReference.move[i] == (mne::matrix_view(transTest.trans)[i, 3]));
            }
            //Check invrot
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    //                    printf("invrot %f == %f ", refTransReference.invrot[i][j], transTest.invtrans(i,j));
                    MNE_VERIFY(refTransReference.invrot[i][j] == (mne::matrix_view(transTest.invtrans)[i, j]));
                }
            }
            //Check invmove
            for (int i = 0; i < 3; ++i) {
                //                    printf("invmove %f == %f ", refTransReference.invmove[i], transTest.invtrans(i,3));
                MNE_VERIFY(refTransReference.invmove[i] == (mne::matrix_view(transTest.invtrans)[i, 3]));
            }

            bTransFound = true;
        }
    }

    if (!bTransFound)
        MNE_FAIL("No FIFF_COORD_TRANS found.");

    stream.close();
}

//=============================================================================================================

void TestFiffMneTypesIO::cleanupTestCase()
{
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestFiffMneTypesIO, MNE_TEST(checkTransform))
