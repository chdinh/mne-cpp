//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_tool_check_eeg_locations.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December, 2026
 * @brief    Runs mne_check_eeg_locations with --json on the sample montage and on copies of it with an undefined,
 *           a duplicate and misplaced electrodes, and checks the results and the error objects.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/core/constants.h>
#include <mne/core/raw.h>
#include <mne/io/fiff/fiff_raw_io.h>

//=============================================================================================================
// QT INCLUDES
//=============================================================================================================

#include <QCoreApplication>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QTemporaryDir>
#include <QtTest>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// TEST CLASS
//=============================================================================================================

class TestToolCheckEegLocations : public QObject
{
    Q_OBJECT

private:
    struct Run
    {
        int exitCode = -1;
        QByteArray out;
        QByteArray err;
    };

    QString m_toolPath;
    QString m_rawPath;
    QTemporaryDir m_dir;

    Run run(const QStringList& args) const
    {
        QProcess proc;
        proc.start(m_toolPath, args);
        Run result;
        if (!proc.waitForFinished(60000) || proc.exitStatus() != QProcess::NormalExit) {
            return result;
        }
        result.exitCode = proc.exitCode();
        result.out = proc.readAllStandardOutput();
        result.err = proc.readAllStandardError();
        return result;
    }

    /** @return The JSON object that makes up all of @p text, or an empty object. */
    static QJsonObject object(const QByteArray& text)
    {
        QJsonParseError error;
        const QJsonDocument doc = QJsonDocument::fromJson(text.trimmed(), &error);
        return error.error == QJsonParseError::NoError && doc.isObject() ? doc.object() : QJsonObject();
    }

    /** @return The error object on the last line of @p err, or an empty object. */
    static QJsonObject errorObject(const QByteArray& err)
    {
        const QList<QByteArray> lines = err.trimmed().split('\n');
        return object(lines.last());
    }

    /** Writes the first 100 samples of the channels @p picks of @p raw to @p name in the temporary directory. */
    QString write(const Raw& raw, const std::vector<int>& picks, const QString& name) const
    {
        const QString path = m_dir.filePath(name);
        const Eigen::RowVectorXi sel = Eigen::Map<const Eigen::RowVectorXi>(picks.data(), static_cast<Eigen::Index>(picks.size()));
        if (!write_raw_fif(path.toStdString(), raw, sel, 1, raw.first_samp, raw.first_samp + 99)) {
            return {};
        }
        return path;
    }

private slots:
    void initTestCase();
    void testValidMontage();
    void testProblems();
    void testNoEegChannels();
    void testUsageError();
    void testMissingFile();
    void testUnreadableFile();
    void testNoMeasurement();
};

//=============================================================================================================

void TestToolCheckEegLocations::initTestCase()
{
    QVERIFY(m_dir.isValid());
    const QString binDir = QCoreApplication::applicationDirPath();
    m_toolPath = binDir + "/../bin/mne_check_eeg_locations";
#ifdef Q_OS_WIN
    m_toolPath += ".exe";
#endif
    if (!QFile::exists(m_toolPath)) {
        QSKIP("mne_check_eeg_locations binary not found - build the tools first");
    }
    m_rawPath = binDir + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif";
}

//=============================================================================================================

void TestToolCheckEegLocations::testValidMontage()
{
    if (!QFile::exists(m_rawPath)) {
        QSKIP("sample_audvis_trunc_raw.fif not available");
    }
    const Run result = run({"--meas", m_rawPath, "--json"});
    QCOMPARE(result.exitCode, 0);
    const QJsonObject json = object(result.out);
    QVERIFY2(!json.isEmpty(), result.out.constData());
    QCOMPARE(json["file"].toString(), m_rawPath);
    QCOMPARE(json["eeg_channels"].toInt(), 60);
    QCOMPARE(json["valid"].toBool(), true);
    QVERIFY(json["problems"].isArray());
    QVERIFY(json["problems"].toArray().isEmpty());
}

//=============================================================================================================

void TestToolCheckEegLocations::testProblems()
{
    if (!QFile::exists(m_rawPath)) {
        QSKIP("sample_audvis_trunc_raw.fif not available");
    }
    auto read = read_raw_fif(m_rawPath.toStdString());
    QVERIFY(read.has_value());
    Raw& raw = *read;

    std::vector<int> eeg;
    for (int k = 0; k < raw.info.nchan; ++k) {
        if (raw.info.chs[k].kind == FIFFV_EEG_CH) {
            eeg.push_back(k);
        }
    }
    QCOMPARE(eeg.size(), std::size_t(60));
    const auto name = [&raw](int k) {
        return QString::fromStdString(raw.info.chs[k].ch_name);
    };
    // One electrode without a location, one on top of another, one 200 mm and one 30 mm from the origin
    raw.info.chs[eeg[2]].chpos.r0.setZero();
    raw.info.chs[eeg[10]].chpos.r0 = raw.info.chs[eeg[5]].chpos.r0;
    raw.info.chs[eeg[20]].chpos.r0 = Eigen::Vector3f(0.0f, 0.0f, 0.2f);
    raw.info.chs[eeg[30]].chpos.r0 = Eigen::Vector3f(0.0f, 0.03f, 0.0f);
    const QString path = write(raw, eeg, "problems_raw.fif");
    QVERIFY(!path.isEmpty());

    const Run result = run({"--meas", path, "--json"});
    QCOMPARE(result.exitCode, 1);
    const QJsonObject json = object(result.out);
    QVERIFY2(!json.isEmpty(), result.out.constData());
    QCOMPARE(json["file"].toString(), path);
    QCOMPARE(json["eeg_channels"].toInt(), 60);
    QCOMPARE(json["valid"].toBool(), false);

    // The checks run in this order: undefined, duplicates, distance from the origin
    const QJsonArray problems = json["problems"].toArray();
    QCOMPARE(problems.size(), 4);
    const QJsonObject undefined = problems[0].toObject();
    QCOMPARE(undefined["problem"].toString(), QString("undefined"));
    QCOMPARE(undefined["channel"].toString(), name(eeg[2]));
    const QJsonObject duplicate = problems[1].toObject();
    QCOMPARE(duplicate["problem"].toString(), QString("duplicate"));
    QCOMPARE(duplicate["channel"].toString(), name(eeg[5]));
    QCOMPARE(duplicate["other"].toString(), name(eeg[10]));
    QCOMPARE(duplicate["distance_mm"].toDouble(), 0.0);
    const QJsonObject tooFar = problems[2].toObject();
    QCOMPARE(tooFar["problem"].toString(), QString("distance"));
    QCOMPARE(tooFar["channel"].toString(), name(eeg[20]));
    QVERIFY(qAbs(tooFar["distance_mm"].toDouble() - 200.0) < 1e-4);
    const QJsonObject tooNear = problems[3].toObject();
    QCOMPARE(tooNear["problem"].toString(), QString("distance"));
    QCOMPARE(tooNear["channel"].toString(), name(eeg[30]));
    QVERIFY(qAbs(tooNear["distance_mm"].toDouble() - 30.0) < 1e-4);

    // Without --json the same file fails as well
    QCOMPARE(run({"--meas", path}).exitCode, 1);
}

//=============================================================================================================

void TestToolCheckEegLocations::testNoEegChannels()
{
    if (!QFile::exists(m_rawPath)) {
        QSKIP("sample_audvis_trunc_raw.fif not available");
    }
    auto read = read_raw_fif(m_rawPath.toStdString());
    QVERIFY(read.has_value());
    std::vector<int> other;
    for (int k = 0; k < read->info.nchan && other.size() < 5; ++k) {
        if (read->info.chs[k].kind != FIFFV_EEG_CH) {
            other.push_back(k);
        }
    }
    const QString path = write(*read, other, "no_eeg_raw.fif");
    QVERIFY(!path.isEmpty());

    const Run result = run({"--meas", path, "--json"});
    QCOMPARE(result.exitCode, 0);
    const QJsonObject json = object(result.out);
    QVERIFY2(!json.isEmpty(), result.out.constData());
    QCOMPARE(json["eeg_channels"].toInt(), 0);
    QCOMPARE(json["valid"].toBool(), true);
    QVERIFY(json["problems"].toArray().isEmpty());
}

//=============================================================================================================

void TestToolCheckEegLocations::testUsageError()
{
    const Run result = run({"--json"});
    QCOMPARE(result.exitCode, 1);
    QVERIFY(result.out.isEmpty());
    const QJsonObject error = errorObject(result.err);
    QVERIFY2(!error.isEmpty(), result.err.constData());
    QCOMPARE(error["type"].toString(), QString("error"));
    QCOMPARE(error["code"].toString(), QString("usage"));
    QCOMPARE(error["exit_code"].toInt(), 1);
    QVERIFY(error["message"].toString().contains("--meas"));
    QVERIFY(!error["hint"].toString().isEmpty());
}

//=============================================================================================================

void TestToolCheckEegLocations::testMissingFile()
{
    const Run result = run({"--meas", m_dir.filePath("missing_raw.fif"), "--json"});
    QCOMPARE(result.exitCode, 1);
    QVERIFY(result.out.isEmpty());
    const QJsonObject error = errorObject(result.err);
    QVERIFY2(!error.isEmpty(), result.err.constData());
    QCOMPARE(error["type"].toString(), QString("error"));
    QCOMPARE(error["code"].toString(), QString("io"));
    QCOMPARE(error["exit_code"].toInt(), 1);
    QVERIFY(error["message"].toString().contains("missing_raw.fif"));
}

//=============================================================================================================

void TestToolCheckEegLocations::testUnreadableFile()
{
    const QString path = m_dir.filePath("text_raw.fif");
    {
        QFile file(path);
        QVERIFY(file.open(QIODevice::WriteOnly));
        file.write("not a FIFF file\n");
    }
    const Run result = run({"--meas", path, "--json"});
    QCOMPARE(result.exitCode, 1);
    QVERIFY(result.out.isEmpty());
    const QJsonObject error = errorObject(result.err);
    QVERIFY2(!error.isEmpty(), result.err.constData());
    QCOMPARE(error["type"].toString(), QString("error"));
    QCOMPARE(error["code"].toString(), QString("io"));
    QCOMPARE(error["exit_code"].toInt(), 1);
    QVERIFY(error["message"].toString().contains("text_raw.fif"));
}

//=============================================================================================================

void TestToolCheckEegLocations::testNoMeasurement()
{
    // A FIFF file with a transform but no measurement
    const QString path = QCoreApplication::applicationDirPath() + "/../resources/data/mne-cpp-test-data/MEG/sample/all-trans.fif";
    if (!QFile::exists(path)) {
        QSKIP("all-trans.fif not available");
    }
    const Run result = run({"--meas", path, "--json"});
    QCOMPARE(result.exitCode, 1);
    QVERIFY(result.out.isEmpty());
    const QJsonObject error = errorObject(result.err);
    QVERIFY2(!error.isEmpty(), result.err.constData());
    QCOMPARE(error["type"].toString(), QString("error"));
    QCOMPARE(error["code"].toString(), QString("not_found"));
    QVERIFY(error["message"].toString().contains("all-trans.fif"));
}

//=============================================================================================================

QTEST_GUILESS_MAIN(TestToolCheckEegLocations)
#include "test_tool_check_eeg_locations.moc"
