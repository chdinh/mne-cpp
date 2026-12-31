//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     application_session.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    ApplicationSession: the project and session document of an application.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "application_session.h"

#include <mne/base/byte_stream.h>
#include <mne/base/string_utils.h>
#include <mne/engine/command_registry.h>
#include <mne/base/process.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <format>
#include <system_error>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::viz;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

ApplicationSession::ApplicationSession(std::string application, std::filesystem::path settings)
: m_application(std::move(application))
, m_settings(settings.empty() ? user_settings_dir() / m_application : std::move(settings))
{
}

//=============================================================================================================

void ApplicationSession::set_theme(std::string theme)
{
    if (theme != m_theme) {
        m_theme = std::move(theme);
        m_dirty = true;
    }
}

//=============================================================================================================

void ApplicationSession::set_workspace(JSONObject workspace)
{
    m_workspace = std::move(workspace);
    m_dirty = true;
}

//=============================================================================================================

JSONObject ApplicationSession::section(std::string_view name) const
{
    return m_sections[std::string(name)].to_object(JSONObject());
}

//=============================================================================================================

void ApplicationSession::set_section(const std::string& name, JSONObject content)
{
    m_sections.insert(name, std::move(content));
    m_dirty = true;
}

//=============================================================================================================

void ApplicationSession::reset()
{
    m_file.clear();
    m_theme = "light";
    m_workspace = JSONObject();
    m_sections = JSONObject();
    m_dirty = false;
}

//=============================================================================================================

JSONObject ApplicationSession::to_json() const
{
    return JSONObject{{"schema", std::string(kSchema)},
                      {"application", m_application},
                      {"version", std::string(MNE_CPP_VERSION)},
                      {"theme", m_theme},
                      {"workspace", m_workspace},
                      {"sections", m_sections}};
}

//=============================================================================================================

std::expected<void, CommandError> ApplicationSession::from_json(const JSONObject& document)
{
    const std::string_view schema = document["schema"].to_string();
    const std::string_view application = document["application"].to_string();
    if (schema != kSchema) {
        return std::unexpected(CommandError{"invalid_document", std::format("not a session document ({})", schema.empty() ? std::string_view("no schema") : schema),
                                            std::format("A session file has \"schema\": \"{}\".", kSchema)});
    }
    if (application != m_application) {
        return std::unexpected(CommandError{"invalid_document", std::format("a session of {}, not of {}", application, m_application),
                                            std::format("Open it with {}.", application)});
    }
    const std::string_view theme = document["theme"].to_string("light");
    m_theme = theme == "dark" ? "dark" : "light";
    m_workspace = document["workspace"].to_object(JSONObject());
    m_sections = document["sections"].to_object(JSONObject());
    m_dirty = false;
    return {};
}

//=============================================================================================================

std::expected<void, CommandError> ApplicationSession::read(const std::filesystem::path& file)
{
    return read_checked(file, {});
}

//=============================================================================================================

std::expected<void, CommandError> ApplicationSession::read_checked(const std::filesystem::path& file, const std::function<std::expected<void, CommandError>(const ApplicationSession&)>& check)
{
    const Expected<std::string> text = read_text_file(file);
    if (!text) {
        return std::unexpected(CommandError{"not_found", std::format("cannot read {}", utf8_from_path(file)), "Choose an existing session file."});
    }
    JSONParseError error;
    const JSONDocument document = JSONDocument::from_json(*text, &error);
    if (error.error != JSONParseError::NoError || !document.is_object()) {
        return std::unexpected(CommandError{"invalid_document", std::format("{} is not JSON: {} at byte {}", utf8_from_path(file), error.error_string(), error.offset), {}});
    }
    ApplicationSession incoming(m_application, m_settings);
    if (auto taken = incoming.from_json(document.object()); !taken) {
        return taken;
    }
    incoming.m_file = file;
    if (check) {
        if (auto valid = check(incoming); !valid) {
            return valid;
        }
    }
    *this = std::move(incoming);
    note_recent(file);
    return {};
}

//=============================================================================================================

std::expected<void, CommandError> ApplicationSession::write(const std::filesystem::path& file)
{
    const std::filesystem::path target = file.empty() ? m_file : file;
    if (target.empty()) {
        return std::unexpected(CommandError{"invalid_params", "the session has no file yet", "Save it with a file name."});
    }
    if (const Expected<void> written = write_text_file(target, JSONDocument(to_json()).to_json()); !written) {
        return std::unexpected(CommandError{"failed", std::format("cannot write {}: {}", utf8_from_path(target), written.error().what()), "Choose a folder you may write to."});
    }
    m_file = target;
    m_dirty = false;
    note_recent(target);
    return {};
}

//=============================================================================================================

std::vector<std::filesystem::path> ApplicationSession::recent_files() const
{
    std::vector<std::filesystem::path> files;
    const Expected<std::string> text = read_text_file(m_settings / "recent.json");
    if (!text) {
        return files;
    }
    std::error_code error;
    for (const JSONValue& file : JSONDocument::from_json(*text).object()["recent"].to_array(JSONArray())) {
        const std::filesystem::path path = path_from_utf8(file.to_string());
        if (!path.empty() && std::filesystem::exists(path, error)) {
            files.push_back(path);
        }
    }
    return files;
}

//=============================================================================================================

void ApplicationSession::note_recent(const std::filesystem::path& file)
{
    std::error_code error;
    const std::filesystem::path absolute = std::filesystem::absolute(file, error);
    std::vector<std::filesystem::path> files = recent_files();
    std::erase(files, error ? file : absolute);
    files.insert(files.begin(), error ? file : absolute);
    if (files.size() > kRecentFiles) {
        files.resize(kRecentFiles);
    }
    JSONArray list;
    for (const std::filesystem::path& path : files) {
        list.append(utf8_from_path(path));
    }
    std::filesystem::create_directories(m_settings, error);
    // The recent files are a convenience: a settings folder that cannot be written loses them, nothing else
    static_cast<void>(write_text_file(m_settings / "recent.json", JSONDocument(JSONObject{{"recent", list}}).to_json()));
}
