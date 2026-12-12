//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2022-2026 MNE-CPP Authors
 *
 * @file     test_hpi_model_parameters.cpp
 * @author   Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Ruben Dörfel <doerfelruben@aol.com>
 * @since    0.1.9
 * @date     February, 2022
 * @brief     Test the HPIModelParameters class.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/log.h>
#include <mne/inv/hpi/hpi_model_parameters.h>

//=============================================================================================================
// Eigen
//=============================================================================================================

#include <Eigen/Dense>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
/**
 * DECLARE CLASS TestHPIModelParameters
 *
 * @brief The TestFiffRWR class provides read write read fiff verification tests
 *
 */
class TestHPIModelParameters
{
public:
    TestHPIModelParameters();

public:
    void initTestCase();
    void testDefaultConsturctor();
    void testConstructor();
    void testConstructor_basicModel();
    void testCopyConstructor();
    void testCopyAssignment();
    void testCompare_equal();
    void testCompare_notequal();

    // add other compareFunctions here
    void cleanupTestCase();

private:
};

//=============================================================================================================

TestHPIModelParameters::TestHPIModelParameters()
{
}

//=============================================================================================================

void TestHPIModelParameters::initTestCase()
{
    // test your function here
}

//=============================================================================================================

void TestHPIModelParameters::testDefaultConsturctor()
{
    int iExpectedSampleFreq = 0;
    int iExpectedLineFreq = 0;
    std::vector<int> vecExpectedHpiFreqs;
    int iExpectedNHpiCoils = 0;
    bool bExpectedBasic = true;

    HPIModelParameters actualHpiModelParameters;
    MNE_VERIFY2(actualHpiModelParameters.vecHpiFreqs() == vecExpectedHpiFreqs, "HPI frequencies do not match.");
    MNE_VERIFY2(actualHpiModelParameters.iNHpiCoils() == iExpectedNHpiCoils, "Number of coils does not match.");
    MNE_VERIFY2(actualHpiModelParameters.iSampleFreq() == iExpectedSampleFreq, "Sampling frequency does not match.");
    MNE_VERIFY2(actualHpiModelParameters.iLineFreq() == iExpectedLineFreq, "Line frequency does not match.");
    MNE_VERIFY2(actualHpiModelParameters.bBasic() == bExpectedBasic, "Model selection does not match.");
}

//=============================================================================================================

void TestHPIModelParameters::testConstructor()
{
    int iExpectedSampleFreq = 1;
    int iExpectedLineFreq = 2;
    int iExpectedNHpiCoils = 2;
    std::vector<int> vecExpectedHpiFreqs = {1, 2};
    bool bExpectedBasic = false;

    HPIModelParameters actualHpiModelParameters(vecExpectedHpiFreqs,
                                                iExpectedSampleFreq,
                                                iExpectedLineFreq,
                                                bExpectedBasic);

    MNE_VERIFY2(actualHpiModelParameters.vecHpiFreqs() == vecExpectedHpiFreqs, "HPI frequencies do not match.");
    MNE_VERIFY2(actualHpiModelParameters.iNHpiCoils() == iExpectedNHpiCoils, "Number of coils does not match.");
    MNE_VERIFY2(actualHpiModelParameters.iSampleFreq() == iExpectedSampleFreq, "Sampling frequency does not match.");
    MNE_VERIFY2(actualHpiModelParameters.iLineFreq() == iExpectedLineFreq, "Line frequency does not match.");
    MNE_VERIFY2(actualHpiModelParameters.bBasic() == bExpectedBasic, "Model selection does not match.");
}

//=============================================================================================================

void TestHPIModelParameters::testConstructor_basicModel()
{
    int iExpectedSampleFreq = 1;
    int iExpectedLineFreq = 0;
    int iExpectedNHpiCoils = 2;
    std::vector<int> vecExpectedHpiFreqs = {1, 2};
    bool bExpectedBasic = true;

    HPIModelParameters actualHpiModelParameters(vecExpectedHpiFreqs,
                                                iExpectedSampleFreq,
                                                iExpectedLineFreq,
                                                false);

    MNE_VERIFY2(actualHpiModelParameters.vecHpiFreqs() == vecExpectedHpiFreqs, "HPI frequencies do not match.");
    MNE_VERIFY2(actualHpiModelParameters.iNHpiCoils() == iExpectedNHpiCoils, "Number of coils does not match.");
    MNE_VERIFY2(actualHpiModelParameters.iSampleFreq() == iExpectedSampleFreq, "Sampling frequency does not match.");
    MNE_VERIFY2(actualHpiModelParameters.iLineFreq() == iExpectedLineFreq, "Line frequency does not match.");
    MNE_VERIFY2(actualHpiModelParameters.bBasic() == bExpectedBasic, "Model selection does not match.");
}

//=============================================================================================================

void TestHPIModelParameters::testCopyConstructor()
{
    int iExpectedSampleFreq = 1;
    int iExpectedLineFreq = 2;
    std::vector<int> vecExpectedHpiFreqs = {1, 2};
    bool bExpectedBasic = true;

    HPIModelParameters expectedHpiModelParameters(vecExpectedHpiFreqs,
                                                  iExpectedSampleFreq,
                                                  iExpectedLineFreq,
                                                  bExpectedBasic);

    HPIModelParameters actualHpiModelParameters(expectedHpiModelParameters);

    MNE_VERIFY(expectedHpiModelParameters == actualHpiModelParameters);
}

//=============================================================================================================

void TestHPIModelParameters::testCopyAssignment()
{
    int iExpectedSampleFreq = 1;
    int iExpectedLineFreq = 2;
    std::vector<int> vecExpectedHpiFreqs = {1, 2};
    bool bExpectedBasic = true;

    HPIModelParameters expectedHpiModelParameters(vecExpectedHpiFreqs,
                                                  iExpectedSampleFreq,
                                                  iExpectedLineFreq,
                                                  bExpectedBasic);

    HPIModelParameters actualHpiModelParameters = expectedHpiModelParameters;

    MNE_VERIFY(expectedHpiModelParameters == actualHpiModelParameters);
}

//=============================================================================================================

void TestHPIModelParameters::testCompare_equal()
{
    int iExpectedSampleFreq = 1;
    int iExpectedLineFreq = 2;
    std::vector<int> vecExpectedHpiFreqs = {1, 2};
    bool bExpectedBasic = true;

    HPIModelParameters expectedHpiModelParameters(vecExpectedHpiFreqs,
                                                  iExpectedSampleFreq,
                                                  iExpectedLineFreq,
                                                  bExpectedBasic);

    HPIModelParameters actualHpiModelParameters = expectedHpiModelParameters;

    MNE_VERIFY(expectedHpiModelParameters == actualHpiModelParameters);
}

//=============================================================================================================

void TestHPIModelParameters::testCompare_notequal()
{
    int iExpectedSampleFreq = 1;
    int iExpectedLineFreq = 2;
    std::vector<int> vecExpectedHpiFreqs = {1, 2};

    HPIModelParameters expectedHpiModelParameters(vecExpectedHpiFreqs,
                                                  iExpectedSampleFreq,
                                                  iExpectedLineFreq,
                                                  true);

    HPIModelParameters actualHpiModelParameters(vecExpectedHpiFreqs,
                                                iExpectedSampleFreq,
                                                iExpectedLineFreq,
                                                false);

    MNE_VERIFY(expectedHpiModelParameters != actualHpiModelParameters);
}

//=============================================================================================================

void TestHPIModelParameters::cleanupTestCase()
{
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestHPIModelParameters, MNE_TEST(testDefaultConsturctor), MNE_TEST(testConstructor), MNE_TEST(testConstructor_basicModel), MNE_TEST(testCopyConstructor), MNE_TEST(testCopyAssignment), MNE_TEST(testCompare_equal), MNE_TEST(testCompare_notequal))
