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

#include <mne/base/string_utils.h>

//=============================================================================================================
// QT INCLUDES
//=============================================================================================================

#include <QObject>
#include <QtTest>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <string>

//=============================================================================================================
// DEFINE CLASS
//=============================================================================================================

class TestExample : public QObject
{
    Q_OBJECT

private slots:
    void initTestCase();
    void trims_data();
    void trims();
    void message()
    {
        const QString text = QStringLiteral("abc");
        QVERIFY2(text.size() == 3, qPrintable(text + " has three letters"));
        QVERIFY2(!text.isEmpty(), text.toUtf8().constData());
        // QVERIFY in a comment stays
        QCOMPARE(std::string("QVERIFY in a string stays"), std::string("QVERIFY in a string stays"));
    }
    void skipped()
    {
        QSKIP("not here");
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
    QTest::addColumn<std::string>("input");
    QTest::addColumn<int>("length");
    QTest::newRow("spaces") << std::string("  a  ") << 1;
    QTest::addRow("row %d", 2) << std::string("b") << 1;
}

void TestExample::trims()
{
    QFETCH(std::string, input);
    QFETCH(int, length);
    QVERIFY(m_count == 1);
    QCOMPARE(static_cast<int>(mne::trimmed(input).size()), length);
    QVERIFY(QTest::currentDataTag() != nullptr);
}

void TestExample::cleanupTestCase()
{
    m_count = 0;
}

//=============================================================================================================
// MAIN
//=============================================================================================================

QTEST_GUILESS_MAIN(TestExample)
#include "test_example.moc"
