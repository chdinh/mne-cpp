//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_example.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    A small Qt Test, the input of the fixture of scripts/quality/port_qtest.py.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/string_utils.h>

//=============================================================================================================
// QT INCLUDES
//=============================================================================================================

#include <QtCore>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <string>

//=============================================================================================================
// DEFINE CLASS
//=============================================================================================================

class TestExample
{
public:
    void initTestCase();
    void trims_data();
    void trims();
    void message()
    {
        const QString text = QStringLiteral("abc");
        MNE_VERIFY2(text.size() == 3, (text + " has three letters").toStdString());
        MNE_VERIFY2(!text.isEmpty(), text.toStdString());
        // QVERIFY in a comment stays
        MNE_COMPARE(std::string("QVERIFY in a string stays"), std::string("QVERIFY in a string stays"));
    }
    void skipped()
    {
        MNE_SKIP("not here");
    }
    void cleanupTestCase();

private:
    int m_count = 0;
};

void TestExample::initTestCase()
{
    m_count = 1;
}

void TestExample::trims_data()
{
    mne::test::add_column<std::string>("input");
    mne::test::add_column<int>("length");
    mne::test::new_row("spaces") << std::string("  a  ") << 1;
    mne::test::add_row("row %d", 2) << std::string("b") << 1;
}

void TestExample::trims()
{
    MNE_FETCH(std::string, input);
    MNE_FETCH(int, length);
    MNE_VERIFY(m_count == 1);
    MNE_COMPARE(static_cast<int>(mne::trimmed(input).size()), length);
    MNE_VERIFY(mne::test::current_data_tag().c_str() != nullptr);
}

void TestExample::cleanupTestCase()
{
    m_count = 0;
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestExample, MNE_TEST_DATA(trims), MNE_TEST(message), MNE_TEST(skipped))
