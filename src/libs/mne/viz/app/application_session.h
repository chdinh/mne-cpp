//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     application_session.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    ApplicationSession: the project and session document of an application (D49): the workspace layout,
 *           the theme and a section per application, read and written as JSON, with the recent files.
 */

#ifndef VIZ_APPLICATION_SESSION_H
#define VIZ_APPLICATION_SESSION_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/json.h>
#include <mne/viz/viz_global.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>
#include <expected>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne::viz
//=============================================================================================================

namespace mne
{
struct CommandError;
} // namespace mne

namespace mne::viz
{

//=============================================================================================================
/**
 * @brief The document of an application session: what the user arranged (the workspace layout and the theme) and
 * what the application keeps (its sections), stored as one JSON file:
 *
 *     {"schema": "mne-cpp.application-session/1", "application": "mne_analyze", "version": "3.0.0",
 *      "theme": "light", "workspace": {"layout": {...}}, "sections": {"<name>": {...}}}
 *
 * A file of another application or another schema is refused. Opening or saving a file adds it to the recent files
 * of the application, kept in "<settings>/recent.json"; the window keeps its layout in "<settings>/layout.json". The document lives on the application's thread.
 *
 * @snippet ex_viz_application/main.cpp application_usage
 *
 * @since 3.0.0
 */
class VIZSHARED_EXPORT ApplicationSession
{
public:
    /** The schema of the document. @since 3.0.0 */
    static constexpr std::string_view kSchema = "mne-cpp.application-session/1";

    /** How many recent files are kept. @since 3.0.0 */
    static constexpr std::size_t kRecentFiles = 10;

    //=========================================================================================================
    /**
     * @param[in] application   The application, e.g. "mne_analyze".
     * @param[in] settings      Where the recent files are kept; empty for user_settings_dir()/\<application\>.
     *
     * @since 3.0.0
     */
    explicit ApplicationSession(std::string application, std::filesystem::path settings = {});

    /** @return The application. @since 3.0.0 */
    [[nodiscard]] const std::string& application() const noexcept
    {
        return m_application;
    }

    /** @return The folder of the application's settings: the recent files, the window's layout. @since 3.0.0 */
    [[nodiscard]] const std::filesystem::path& settings_dir() const noexcept
    {
        return m_settings;
    }

    /** @return The file last read or written; empty for a new document. @since 3.0.0 */
    [[nodiscard]] const std::filesystem::path& file() const noexcept
    {
        return m_file;
    }

    /** @return Whether the document changed since it was last read or written. @since 3.0.0 */
    [[nodiscard]] bool dirty() const noexcept
    {
        return m_dirty;
    }

    /** @param[in] dirty   Whether the document has unsaved changes. @since 3.0.0 */
    void set_dirty(bool dirty = true) noexcept
    {
        m_dirty = dirty;
    }

    /** @return "light" or "dark". @since 3.0.0 */
    [[nodiscard]] const std::string& theme() const noexcept
    {
        return m_theme;
    }

    /** @param[in] theme   "light" or "dark". @since 3.0.0 */
    void set_theme(std::string theme);

    /** @return The workspace: {"layout": TileLayout as JSON, ...}. @since 3.0.0 */
    [[nodiscard]] const JSONObject& workspace() const noexcept
    {
        return m_workspace;
    }

    /** @param[in] workspace   The workspace. @since 3.0.0 */
    void set_workspace(JSONObject workspace);

    //=========================================================================================================
    /**
     * @param[in] name  A section, e.g. "analyze".
     *
     * @return Its content; empty if it has none.
     *
     * @since 3.0.0
     */
    [[nodiscard]] JSONObject section(std::string_view name) const;

    //=========================================================================================================
    /**
     * @param[in] name      A section.
     * @param[in] content   Its new content; marks the document dirty.
     *
     * @since 3.0.0
     */
    void set_section(const std::string& name, JSONObject content);

    /** Starts a new document: no file, light theme, no workspace and no sections. @since 3.0.0 */
    void reset();

    /** @return The document as JSON. @since 3.0.0 */
    [[nodiscard]] JSONObject to_json() const;

    //=========================================================================================================
    /**
     * Takes a document; the file stays as it is.
     *
     * @param[in] document  A document of this application.
     *
     * @return Nothing, or "invalid_document" for another schema or application.
     *
     * @since 3.0.0
     */
    std::expected<void, CommandError> from_json(const JSONObject& document);

    //=========================================================================================================
    /**
     * Reads a document and notes it as a recent file.
     *
     * @param[in] file  A session file.
     *
     * @return Nothing, or "not_found", "invalid_document".
     *
     * @since 3.0.0
     */
    std::expected<void, CommandError> read(const std::filesystem::path& file);

    /**
     * Checks the candidate before replacing this document or updating recent files.
     * @param[in] file   A session file.
     * @param[in] check  Validates the application sections, or empty for a schema check alone.
     * @return Nothing on success, or the read or validation error with the current document intact.
     * @since 3.0.0
     */
    std::expected<void, CommandError> read_checked(const std::filesystem::path& file, const std::function<std::expected<void, CommandError>(const ApplicationSession&)>& check);

    //=========================================================================================================
    /**
     * Writes the document and notes it as a recent file.
     *
     * @param[in] file  The file; empty for the file last read or written.
     *
     * @return Nothing, or "invalid_params" without a file, "failed" if it cannot be written.
     *
     * @since 3.0.0
     */
    std::expected<void, CommandError> write(const std::filesystem::path& file = {});

    //=========================================================================================================
    /** @return The recent files that still exist, the last used first. @since 3.0.0 */
    [[nodiscard]] std::vector<std::filesystem::path> recent_files() const;

    //=========================================================================================================
    /**
     * @param[in] file  A file just opened or saved; it moves to the top of the recent files.
     *
     * @since 3.0.0
     */
    void note_recent(const std::filesystem::path& file);

private:
    std::string m_application;
    std::filesystem::path m_settings;
    std::filesystem::path m_file;
    std::string m_theme{"light"};
    JSONObject m_workspace;
    JSONObject m_sections;
    bool m_dirty = false;
};

} // namespace mne::viz

#endif // VIZ_APPLICATION_SESSION_H
