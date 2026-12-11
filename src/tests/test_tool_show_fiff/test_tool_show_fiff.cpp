//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_tool_show_fiff.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.1.0
 * @date     April, 2026
 * @brief    Integration tests for the mne_show_fiff CLI tool.
 *           Runs the tool binary against sample FIFF files and validates
 *           that expected FIFF block/tag names appear in the output, and
 *           checks the --json block tree, values and error objects.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/io/fiff/fiff_constants.h>
#include <mne/io/fiff/fiff_stream.h>

//=============================================================================================================
// QT INCLUDES
//=============================================================================================================

#include <QtTest>
#include <QProcess>
#include <QCoreApplication>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcessEnvironment>
#include <QTemporaryDir>

//=============================================================================================================
// TEST CLASS
//=============================================================================================================

class TestToolShowFiff : public QObject
{
    Q_OBJECT

private:
    QString m_sToolPath;
    QString m_sResourcePath;

    QString runTool(const QStringList& args, int timeoutMs = 10000)
    {
        QProcess proc;
        proc.setProgram(m_sToolPath);
        proc.setArguments(args);
        proc.start();
        proc.waitForFinished(timeoutMs);
        return proc.readAllStandardOutput() + proc.readAllStandardError();
    }

    /** Runs the tool with @p args; @p out and @p err get what it wrote. @return Its exit code, -1 if it did not end. */
    int runJson(const QStringList& args, QJsonObject& out, QJsonObject& err, const QProcessEnvironment& environment = QProcessEnvironment::systemEnvironment())
    {
        QProcess proc;
        proc.setProcessEnvironment(environment);
        proc.start(m_sToolPath, args);
        if (!proc.waitForFinished(30000) || proc.exitStatus() != QProcess::NormalExit) {
            return -1;
        }
        out = QJsonDocument::fromJson(proc.readAllStandardOutput()).object();
        // The error object is the last line on standard error
        err = QJsonDocument::fromJson(proc.readAllStandardError().trimmed().split('\n').last()).object();
        return proc.exitCode();
    }

    /** @return The first block @p id below @p parent, depth first, or an empty object. */
    static QJsonObject findBlock(const QJsonObject& parent, int id)
    {
        for (const QJsonValue& child : parent["blocks"].toArray()) {
            if (child.toObject()["block"].toInt() == id) {
                return child.toObject();
            }
            if (const QJsonObject found = findBlock(child.toObject(), id); !found.isEmpty()) {
                return found;
            }
        }
        return {};
    }

    /** @return The first run of tags of @p kind in @p block, or an empty object. */
    static QJsonObject findTags(const QJsonObject& block, int kind)
    {
        for (const QJsonValue& run : block["tags"].toArray()) {
            if (run.toObject()["kind"].toInt() == kind) {
                return run.toObject();
            }
        }
        return {};
    }

    /** @return The number of tags in @p block and its blocks, each block counting its start and end. */
    static qint64 countEntries(const QJsonObject& block)
    {
        qint64 entries = 0;
        for (const QJsonValue& run : block["tags"].toArray()) {
            entries += run.toObject()["count"].toInteger();
        }
        for (const QJsonValue& child : block["blocks"].toArray()) {
            entries += 2 + countEntries(child.toObject());
        }
        return entries;
    }

private slots:

    void initTestCase()
    {
        QString binDir = QCoreApplication::applicationDirPath();
        // Tests live in out/<config>/tests/, tools in out/<config>/bin/
        m_sToolPath = binDir + "/../bin/mne_show_fiff";
#ifdef Q_OS_WIN
        m_sToolPath += ".exe";
#endif
        m_sResourcePath = binDir + "/../resources/data/mne-cpp-test-data/";

        if (!QFile::exists(m_sToolPath)) {
            QSKIP("mne_show_fiff binary not found — build tools first");
        }
    }

    //=========================================================================================================
    // Test: running with no arguments prints usage/help (exit code != 0 is fine)
    //=========================================================================================================

    void testNoArgs()
    {
        QProcess proc;
        proc.setProgram(m_sToolPath);
        proc.start();
        proc.waitForFinished(5000);
        QString output = proc.readAllStandardOutput() + proc.readAllStandardError();

        // Should mention usage or the tool name
        QVERIFY(output.contains("show_fiff", Qt::CaseInsensitive) ||
                output.contains("usage", Qt::CaseInsensitive) ||
                output.contains("file", Qt::CaseInsensitive));
    }

    //=========================================================================================================
    // Test: show_fiff on a raw FIFF file should list measurement blocks
    //=========================================================================================================

    void testShowRawFiff()
    {
        QString rawFile = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
        if (!QFile::exists(rawFile)) {
            QSKIP("sample_audvis_trunc_raw.fif not available");
        }

        QString output = runTool({rawFile});

        // Output should contain FIFF block names
        QVERIFY(output.contains("meas", Qt::CaseInsensitive) ||
                output.contains("FIFF_BLOCK", Qt::CaseInsensitive) ||
                output.contains("raw", Qt::CaseInsensitive));

        // Should mention channel info or nchan
        QVERIFY(output.contains("ch_info", Qt::CaseInsensitive) ||
                output.contains("nchan", Qt::CaseInsensitive) ||
                output.contains("FIFF_NCHAN", Qt::CaseInsensitive) ||
                output.contains("MEG", Qt::CaseInsensitive));
    }

    //=========================================================================================================
    // Test: show_fiff on covariance file
    //=========================================================================================================

    void testShowCovFiff()
    {
        QString covFile = m_sResourcePath + "MEG/sample/sample_audvis-cov.fif";
        if (!QFile::exists(covFile)) {
            QSKIP("sample_audvis-cov.fif not available");
        }

        QString output = runTool({covFile});
        // Should contain covariance-related tags
        QVERIFY(output.contains("cov", Qt::CaseInsensitive) ||
                output.contains("noise", Qt::CaseInsensitive));
    }

    //=========================================================================================================
    // Test: show_fiff on BEM file
    //=========================================================================================================

    void testShowBemFiff()
    {
        QString bemFile = m_sResourcePath + "subjects/sample/bem/sample-5120-bem.fif";
        if (!QFile::exists(bemFile)) {
            QSKIP("sample-5120-bem.fif not available");
        }

        QString output = runTool({bemFile});
        // Should contain BEM-related tags
        QVERIFY(output.contains("bem", Qt::CaseInsensitive) ||
                output.contains("surf", Qt::CaseInsensitive) ||
                output.contains("surface", Qt::CaseInsensitive));
    }

    //=========================================================================================================
    // Test: show_fiff on source space file
    //=========================================================================================================

    void testShowSourceSpaceFiff()
    {
        QString srcFile = m_sResourcePath + "subjects/sample/bem/sample-oct-6-src.fif";
        if (!QFile::exists(srcFile)) {
            QSKIP("sample-oct-6-src.fif not available");
        }

        QString output = runTool({srcFile});
        QVERIFY(output.contains("source", Qt::CaseInsensitive) ||
                output.contains("src", Qt::CaseInsensitive));
    }

    //=========================================================================================================
    // Test: --blocks mode shows tree structure
    //=========================================================================================================

    void testBlocksMode()
    {
        QString rawFile = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
        if (!QFile::exists(rawFile)) {
            QSKIP("sample_audvis_trunc_raw.fif not available");
        }

        QString output = runTool({"--in", rawFile, "--blocks"});
        // Block mode should show tree-like block structure
        QVERIFY(!output.isEmpty());
        // Should contain measurement block indicators
        QVERIFY(output.contains("meas", Qt::CaseInsensitive) ||
                output.contains("block", Qt::CaseInsensitive) ||
                output.contains("root", Qt::CaseInsensitive));
    }

    //=========================================================================================================
    // Test: --verbose mode produces more output than terse
    //=========================================================================================================

    void testVerboseMode()
    {
        QString rawFile = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
        if (!QFile::exists(rawFile)) {
            QSKIP("sample_audvis_trunc_raw.fif not available");
        }

        QString terseOutput = runTool({"--in", rawFile});
        QString verboseOutput = runTool({"--in", rawFile, "--verbose"});

        // Verbose should produce at least as much output
        QVERIFY(verboseOutput.length() >= terseOutput.length());
    }

    //=========================================================================================================
    // Test: --tag mode to show specific tag numbers (exercises mne_fiff_exp_set lookup)
    //=========================================================================================================

    void testTagMode()
    {
        QString rawFile = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
        if (!QFile::exists(rawFile)) {
            QSKIP("sample_audvis_trunc_raw.fif not available");
        }

        // Tag 100 = FIFF_BLOCK_START, Tag 200 = FIFF_NCHAN — common tags
        QString output = runTool({"--in", rawFile, "--tag", "100", "--tag", "200"});
        // Should produce some filtered output
        QVERIFY(!output.isEmpty());
    }

    //=========================================================================================================
    // Test: show_fiff on forward solution file
    //=========================================================================================================

    void testShowForwardSolutionFiff()
    {
        QString fwdFile = m_sResourcePath + "Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif";
        if (!QFile::exists(fwdFile)) {
            QSKIP("forward solution file not available");
        }

        QString output = runTool({"--in", fwdFile, "--verbose"});
        QVERIFY(!output.isEmpty());
        // Forward solution should contain forward-related tags
        QVERIFY(output.contains("forward", Qt::CaseInsensitive) ||
                output.contains("fwd", Qt::CaseInsensitive) ||
                output.contains("source", Qt::CaseInsensitive) ||
                output.contains("mne", Qt::CaseInsensitive));
    }

    //=========================================================================================================
    // Test: show_fiff on averaged data file
    //=========================================================================================================

    void testShowAveragedFiff()
    {
        QString aveFile = m_sResourcePath + "MEG/sample/sample_audvis-ave.fif";
        if (!QFile::exists(aveFile)) {
            QSKIP("sample_audvis-ave.fif not available");
        }

        QString output = runTool({"--in", aveFile, "--verbose"});
        QVERIFY(!output.isEmpty());
        // Averaged data should contain evoked-related info
        QVERIFY(output.contains("evoked", Qt::CaseInsensitive) ||
                output.contains("average", Qt::CaseInsensitive) ||
                output.contains("meas", Qt::CaseInsensitive) ||
                output.contains("nave", Qt::CaseInsensitive));
    }

    //=========================================================================================================
    // Test: show_fiff on coordinate transform file
    //=========================================================================================================

    void testShowTransformFiff()
    {
        QString transFile = m_sResourcePath + "Result/icp-trans.fif";
        if (!QFile::exists(transFile)) {
            QSKIP("icp-trans.fif not available");
        }

        QString output = runTool({"--in", transFile, "--verbose"});
        QVERIFY(!output.isEmpty());
        QVERIFY(output.contains("coord", Qt::CaseInsensitive) ||
                output.contains("trans", Qt::CaseInsensitive));
    }

    //=========================================================================================================
    // Test: --indent option exercises indentation formatting code
    //=========================================================================================================

    void testIndentOption()
    {
        QString rawFile = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
        if (!QFile::exists(rawFile)) {
            QSKIP("sample_audvis_trunc_raw.fif not available");
        }

        QString output = runTool({"--in", rawFile, "--indent", "4"});
        QVERIFY(!output.isEmpty());
    }

    //=========================================================================================================
    // Test: --long option for full string output
    //=========================================================================================================

    void testLongStrings()
    {
        QString rawFile = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
        if (!QFile::exists(rawFile)) {
            QSKIP("sample_audvis_trunc_raw.fif not available");
        }

        QString output = runTool({"--in", rawFile, "--verbose", "--long"});
        QVERIFY(!output.isEmpty());
    }

    //=========================================================================================================
    // Test: show_fiff on BEM solution file (exercises different FIFF block types)
    //=========================================================================================================

    void testShowBemSolutionFiff()
    {
        QString bemSolFile = m_sResourcePath + "subjects/sample/bem/sample-5120-bem-sol.fif";
        if (!QFile::exists(bemSolFile)) {
            QSKIP("sample-5120-bem-sol.fif not available");
        }

        QString output = runTool({"--in", bemSolFile, "--verbose"});
        QVERIFY(!output.isEmpty());
        // BEM solution should have solver-related info
        QVERIFY(output.contains("bem", Qt::CaseInsensitive) ||
                output.contains("surf", Qt::CaseInsensitive) ||
                output.contains("sol", Qt::CaseInsensitive));
    }

    //=========================================================================================================
    // Test: --json lists the block tree with runs of tags, as mne.io.show_fiff lists them
    //=========================================================================================================

    void testJsonContents()
    {
        const QString rawFile = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
        if (!QFile::exists(rawFile)) {
            QSKIP("sample_audvis_trunc_raw.fif not available");
        }
        QJsonObject out;
        QJsonObject err;
        QCOMPARE(runJson({"--in", rawFile, "--json"}, out, err), 0);
        QCOMPARE(out["file"].toString(), rawFile);
        // Every entry of the directory but the end of directory is a tag or a block start or end
        QCOMPARE(countEntries(out), out["entries"].toInteger() - 1);

        const QJsonArray top = out["tags"].toArray();
        QCOMPARE(top.size(), 4);
        QCOMPARE(top[0].toObject()["kind"].toInt(), 100);
        QCOMPARE(top[0].toObject()["name"].toString(), QString("file ID"));

        const QJsonArray blocks = out["blocks"].toArray();
        QCOMPARE(blocks.size(), 1);
        QCOMPARE(blocks[0].toObject()["block"].toInt(), 100);
        QCOMPARE(blocks[0].toObject()["name"].toString(), QString("measurement"));
        const QJsonObject info = findBlock(out, 101);
        QCOMPARE(info["name"].toString(), QString("meas. info"));
        const QJsonObject chs = findTags(info, 203);
        QCOMPARE(chs["count"].toInt(), 376);
        QCOMPARE(chs["bytes"].toInt(), 376 * 96);
        QVERIFY(!chs.contains("value"));
        QCOMPARE(findTags(findBlock(out, 107), 213)["count"].toInt(), 146);
        QCOMPARE(findBlock(findBlock(out, 108), 110)["tags"].toArray().size(), 4);
        QCOMPARE(findBlock(out, 313)["blocks"].toArray().size(), 4);
    }

    //=========================================================================================================
    // Test: --json --verbose lists every tag with the value of single numbers and texts
    //=========================================================================================================

    void testJsonVerboseValues()
    {
        const QString rawFile = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
        if (!QFile::exists(rawFile)) {
            QSKIP("sample_audvis_trunc_raw.fif not available");
        }
        QJsonObject out;
        QJsonObject err;
        QCOMPARE(runJson({"--in", rawFile, "--json", "--verbose"}, out, err), 0);
        const QJsonObject info = findBlock(out, 101);
        QCOMPARE(findTags(info, 200)["value"].toInt(), 376);
        QCOMPARE(findTags(info, 201)["value"].toDouble(), double(300.3075f));
        QCOMPARE(findTags(info, 219)["value"].toDouble(), 80.0);
        // Not merged: each channel is its own entry, without a value
        QCOMPARE(findTags(info, 203)["count"].toInt(), 1);
        QVERIFY(!findTags(info, 203).contains("value"));
        // Two ints are no single number
        QVERIFY(!findTags(info, 204).contains("value"));
        QCOMPARE(findTags(findBlock(out, 108), 113)["value"].toString(), QString("hpi_psd 1.0"));
        // A matrix has no value
        const QJsonObject item = findBlock(out, 314);
        QVERIFY(!findTags(item, 3415).contains("value"));
        QCOMPARE(findTags(item, 233)["value"].toString(), QString("PCA-v1"));
        // The 917 characters of the channel names are cut after 80 unless --long
        const QString names = findTags(item, 3417)["value"].toString();
        QCOMPARE(names.size(), 83);
        QVERIFY(names.startsWith("MEG 0111:MEG 0121:"));
        QVERIFY(names.endsWith("..."));

        QCOMPARE(runJson({"--in", rawFile, "--json", "--verbose", "--long"}, out, err), 0);
        QCOMPARE(findTags(findBlock(out, 314), 3417)["value"].toString().size(), 917);
    }

    //=========================================================================================================
    // Test: --json --blocks drops the tags, --json --tag keeps only those kinds
    //=========================================================================================================

    void testJsonBlocksAndTags()
    {
        const QString rawFile = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
        if (!QFile::exists(rawFile)) {
            QSKIP("sample_audvis_trunc_raw.fif not available");
        }
        QJsonObject out;
        QJsonObject err;
        QCOMPARE(runJson({"--in", rawFile, "--json", "--blocks"}, out, err), 0);
        QVERIFY(out["tags"].toArray().isEmpty());
        QVERIFY(findBlock(out, 101)["tags"].toArray().isEmpty());
        QCOMPARE(findBlock(out, 313)["blocks"].toArray().size(), 4);
        QCOMPARE(findBlock(out, 102)["name"].toString(), QString("raw data"));

        QCOMPARE(runJson({"--in", rawFile, "--json", "--tag", "200", "--tag", "300"}, out, err), 0);
        QVERIFY(out["tags"].toArray().isEmpty());
        const QJsonArray infoTags = findBlock(out, 101)["tags"].toArray();
        QCOMPARE(infoTags.size(), 1);
        QCOMPARE(infoTags[0].toObject()["kind"].toInt(), 200);
        const QJsonArray rawTags = findBlock(out, 102)["tags"].toArray();
        QCOMPARE(rawTags.size(), 1);
        QCOMPARE(rawTags[0].toObject()["kind"].toInt(), 300);
        QCOMPARE(rawTags[0].toObject()["count"].toInt(), 2);
    }

    //=========================================================================================================
    // Test: --json --verbose gives a single int date as text, a single double, texts with a newline, unknown kinds
    //=========================================================================================================

    void testJsonScalarValues()
    {
        QTemporaryDir dir;
        const QString path = dir.filePath("values.fif");
        {
            auto stream = mne::FIFFStream::start_file(path.toStdString());
            QVERIFY(stream);
            stream->start_block(FIFFB_MEAS);
            stream->start_block(FIFFB_MEAS_INFO);
            // The measurement date of the sample data, 2002-12-03 19:01:10 UTC
            const mne::fiff_int_t date = 1038942070;
            stream->write_int(FIFF_MEAS_DATE, &date);
            const double sfreq = 1000.5;
            stream->write_double(FIFF_SFREQ, &sfreq);
            const double pair[] = {1.0, 2.0};
            stream->write_double(FIFF_HIGHPASS, pair, 2);
            stream->write_string(FIFF_COMMENT, "first line\nsecond line");
            const mne::fiff_int_t unknown = 5;
            stream->write_int(31999, &unknown);
            stream->end_block(FIFFB_MEAS_INFO);
            stream->end_block(FIFFB_MEAS);
            stream->end_file();
        }
        // The date is local time, as MNE-C prints it
        QProcessEnvironment environment = QProcessEnvironment::systemEnvironment();
        environment.insert("TZ", "UTC0");
        QJsonObject out;
        QJsonObject err;
        QCOMPARE(runJson({"--in", path, "--json", "--verbose"}, out, err, environment), 0);
        const QJsonObject info = findBlock(out, FIFFB_MEAS_INFO);
        QCOMPARE(findTags(info, FIFF_MEAS_DATE)["value"].toString(), QString("Tue Dec 3 19:01:10 2002"));
        QCOMPARE(findTags(info, FIFF_SFREQ)["value"].toDouble(), 1000.5);
        QCOMPARE(findTags(info, FIFF_SFREQ)["type"].toInt(), 5);
        QVERIFY(!findTags(info, FIFF_HIGHPASS).contains("value"));
        QCOMPARE(findTags(info, FIFF_HIGHPASS)["bytes"].toInt(), 16);
        // Like MNE-C, a text loses its newline and the character after it
        QCOMPARE(findTags(info, FIFF_COMMENT)["value"].toString(), QString("first lineecond line"));
        const QJsonObject unknownTag = findTags(info, 31999);
        QCOMPARE(unknownTag["name"].toString(), QString("Not explained"));
        QCOMPARE(unknownTag["value"].toInt(), 5);
    }

    //=========================================================================================================
    // Test: a file cut short still lists the blocks it opened
    //=========================================================================================================

    void testJsonFileCutShort()
    {
        const QString rawFile = m_sResourcePath + "MEG/sample/sample_audvis_trunc_raw.fif";
        if (!QFile::exists(rawFile)) {
            QSKIP("sample_audvis_trunc_raw.fif not available");
        }
        QTemporaryDir dir;
        const QString cut = dir.filePath("cut_raw.fif");
        {
            QFile in(rawFile);
            QVERIFY(in.open(QIODevice::ReadOnly));
            QFile file(cut);
            QVERIFY(file.open(QIODevice::WriteOnly));
            file.write(in.read(30000));
        }
        QJsonObject out;
        QJsonObject err;
        QCOMPARE(runJson({"--in", cut, "--json"}, out, err), 0);
        // The cut falls into the first HPI epoch: the HPI result block is whole, the coil has its number only
        QCOMPARE(out["blocks"].toArray().size(), 1);
        QCOMPARE(findBlock(out, 109)["tags"].toArray().size(), 9);
        const QJsonArray coil = findBlock(findBlock(out, 108), 110)["tags"].toArray();
        QCOMPARE(coil.size(), 1);
        QCOMPARE(coil[0].toObject()["kind"].toInt(), 245);
        QVERIFY(findBlock(out, 102).isEmpty());
        // Measurement, measurement info, HPI measurement and HPI coil were never closed
        QCOMPARE(countEntries(out), out["entries"].toInteger() - 1 + 4);
    }

    //=========================================================================================================
    // Test: with --json, errors are JSON objects on standard error
    //=========================================================================================================

    void testJsonErrors()
    {
        QJsonObject out;
        QJsonObject err;
        QCOMPARE(runJson({"--json"}, out, err), 1);
        QVERIFY(out.isEmpty());
        QCOMPARE(err["type"].toString(), QString("error"));
        QCOMPARE(err["code"].toString(), QString("usage"));
        QCOMPARE(err["exit_code"].toInt(), 1);
        QVERIFY(err["message"].toString().contains("--in"));

        QCOMPARE(runJson({"--json", "--in", "/no/such/file.fif"}, out, err), 1);
        QVERIFY(out.isEmpty());
        QCOMPARE(err["code"].toString(), QString("format"));
        QVERIFY(err["message"].toString().contains("/no/such/file.fif"));

        QCOMPARE(runJson({"--json", "--in", "a.fif", "extra"}, out, err), 1);
        QCOMPARE(err["code"].toString(), QString("usage"));
        QVERIFY(err["message"].toString().contains("extra"));
        QVERIFY(!err["hint"].toString().isEmpty());

        QCOMPARE(runJson({"--json", "--in", "a.fif", "--indent", "wide"}, out, err), 1);
        QCOMPARE(err["code"].toString(), QString("usage"));
        QVERIFY(err["message"].toString().contains("wide"));

        QCOMPARE(runJson({"--json", "--in", "a.fif", "--tag", "x1"}, out, err), 1);
        QCOMPARE(err["code"].toString(), QString("usage"));
        QVERIFY(err["message"].toString().contains("x1"));
    }
};

QTEST_GUILESS_MAIN(TestToolShowFiff)
#include "test_tool_show_fiff.moc"
