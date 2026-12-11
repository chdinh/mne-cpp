//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     shot_mne_analyze_window.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 *
 * @brief    Renderer for the `mne_analyze_window` shot kind: the MNE Analyze window driven by its own commands and
 *           drawn offscreen.
 */

#include "shot_mne_analyze_window.h"

#include "shot_runner.h"

#include <analyze_commands.h>
#include <analyze_session.h>
#include <analyze_window.h>

#include <mne/base/base.h>
#include <mne/engine/engine.h>
#include <mne/viz/viz.h>

#include <QByteArray>
#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace DOCSHOTS
{

namespace
{

std::int64_t now_ms()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/** Runs the frame until @p done holds or @p timeout passes. */
bool pump(mne::viz::ApplicationFrame& frame, const std::function<bool()>& done, std::chrono::milliseconds timeout)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        frame.update(now_ms());
        if (done()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return done();
}

/** @return The MNE-sample-data folder: $MNE_DATA/MNE-sample-data, else resources/data/MNE-sample-data. */
std::filesystem::path sample_data()
{
    const QByteArray env = qgetenv("MNE_DATA");
    if (!env.isEmpty()) {
        const std::filesystem::path candidate = std::filesystem::path(env.toStdString()) / "MNE-sample-data";
        if (std::filesystem::exists(candidate / "MEG" / "sample" / "sample_audvis-ave.fif")) {
            return candidate;
        }
    }
    return std::filesystem::path(MNE_DOC_SHOTS_REPO_ROOT) / "resources" / "data" / "MNE-sample-data";
}

/** @return @p object as the JSON of mne_base; a file or folder parameter in "{tmp}/" goes to @p temporary, another
 *  relative one is resolved against the repository. */
mne::JSONObject json_of(QJsonObject object, const QString& temporary)
{
    for (const char* key : {"file", "folder", "measurement", "source_space", "bem_solution", "forward", "covariance"}) {
        const QString name = QString::fromLatin1(key);
        const QString path = object.value(name).toString();
        if (path.startsWith(QLatin1String("{tmp}/"))) {
            object.insert(name, QDir(temporary).filePath(path.mid(6)));
        } else if (!path.isEmpty() && QDir::isRelativePath(path)) {
            object.insert(name, QDir(QStringLiteral(MNE_DOC_SHOTS_REPO_ROOT)).filePath(path));
        }
    }
    return mne::JSONDocument::from_json(QJsonDocument(object).toJson(QJsonDocument::Compact).toStdString()).object();
}

} // namespace

bool renderMneAnalyzeWindow(const ShotSpec& spec, const QString& outPath, bool& skipped, QString& err)
{
    skipped = false;
    // Private settings: no recent sessions of the user
    QTemporaryDir dir;
    if (!dir.isValid()) {
        err = QStringLiteral("cannot create a temporary folder");
        return false;
    }
    bool ok = true;
    {
        mne::viz::Application application(mne::analyze_application_description(), std::filesystem::path(QDir(dir.path()).filePath(QStringLiteral("settings")).toStdString()));
        mne::AnalyzeSession session;
        const mne::AnalyzeCommands commands(application, session, sample_data());
        mne::viz::ApplicationFrame::Options options;
        options.dark = spec.setup.value(QStringLiteral("dark")).toBool(false);
        // The window outlives its frame, as in mne_analyze: the frame lets go of the window's views when it goes
        std::unique_ptr<mne::AnalyzeWindow> owner;
        mne::viz::ApplicationFrame frame(application, options);
        owner = std::make_unique<mne::AnalyzeWindow>(frame, application, session);
        mne::AnalyzeWindow& window = *owner;
        frame.start();
        pump(frame, []() { return false; }, std::chrono::milliseconds(100));

        for (const QJsonValue& value : spec.setup.value(QStringLiteral("actions")).toArray()) {
            if (!ok) {
                break;
            }
            const QJsonObject action = value.toObject();
            if (action.contains(QStringLiteral("run"))) {
                const std::string id = action.value(QStringLiteral("run")).toString().toStdString();
                const mne::CommandOutcome done = application.run(id, json_of(action.value(QStringLiteral("params")).toObject(), dir.path()));
                if (!done) {
                    err = QStringLiteral("%1 failed: %2").arg(QString::fromStdString(id), QString::fromStdString(done.error().message));
                    ok = false;
                }
                pump(frame, []() { return false; }, std::chrono::milliseconds(100));
            } else if (action.contains(QStringLiteral("chrome"))) {
                const std::string command = action.value(QStringLiteral("chrome")).toString().toStdString();
                if (!window.chrome_command(command)) {
                    err = QStringLiteral("the window has no command %1").arg(QString::fromStdString(command));
                    ok = false;
                }
                pump(frame, []() { return false; }, std::chrono::milliseconds(100));
            } else if (action.contains(QStringLiteral("trigger"))) {
                // A control of the window's chrome as a click on it, e.g. "arrange.open" for the layout popover
                frame.trigger(action.value(QStringLiteral("trigger")).toString().toStdString());
                pump(frame, []() { return false; }, std::chrono::milliseconds(100));
            } else if (action.contains(QStringLiteral("wait_s"))) {
                pump(frame, []() { return false; }, std::chrono::milliseconds(static_cast<std::int64_t>(action.value(QStringLiteral("wait_s")).toDouble() * 1000.0)));
            } else if (action.value(QStringLiteral("wait_for")).toString() == QLatin1String("estimate")) {
                if (!pump(frame, [&]() { return window.brain().estimate_shown(); }, std::chrono::seconds(60))) {
                    err = QStringLiteral("the source estimate did not appear on the cortex");
                    ok = false;
                }
            } else if (action.value(QStringLiteral("wait_for")).toString() == QLatin1String("jobs")) {
                // The long commands end, and their results are applied
                const auto running = [&application]() {
                    return std::ranges::any_of(application.jobs(), [](const mne::viz::JobStatus& job) { return job.state == mne::viz::JobState::Running; });
                };
                if (!pump(frame, [&]() { return !running(); }, std::chrono::seconds(300))) {
                    err = QStringLiteral("the jobs did not end");
                    ok = false;
                }
                for (const mne::viz::JobStatus& job : application.jobs()) {
                    if (job.state == mne::viz::JobState::Failed) {
                        err = QStringLiteral("%1 failed: %2").arg(QString::fromStdString(job.label), QString::fromStdString(job.error_message));
                        ok = false;
                    }
                }
            } else {
                err = QStringLiteral("unknown action %1").arg(QString::fromUtf8(QJsonDocument(action).toJson(QJsonDocument::Compact)));
                ok = false;
            }
        }

        if (ok) {
            for (const std::string& id : frame.shell().toasts()) {
                frame.shell().dismiss_toast(id);
            }
            // Panels slide in and toasts out with the frame clock
            pump(frame, []() { return false; }, std::chrono::milliseconds(600));
            const std::string tile = spec.setup.value(QStringLiteral("tile")).toString().toStdString();
            const std::optional<mne::viz::Image> image = frame.screenshot(tile, spec.size.width(), spec.size.height(), 1.0);
            const std::vector<std::uint8_t> png = image ? mne::viz::png_of(*image, "MNE Analyze") : std::vector<std::uint8_t>{};
            QFile file(outPath);
            if (png.empty() || !file.open(QIODevice::WriteOnly) ||
                file.write(reinterpret_cast<const char*>(png.data()), static_cast<qint64>(png.size())) != static_cast<qint64>(png.size())) { // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast): bytes
                err = image ? QStringLiteral("cannot write %1").arg(outPath) : QStringLiteral("the window has no tile '%1'").arg(QString::fromStdString(tile));
                ok = false;
            }
        }
    }
    return ok;
}

} // namespace DOCSHOTS
