//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     user_settings.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The settings every MNE-CPP program shares (settings.json) and the policy an administrator sets for all
 *           users of a computer (policy.json).
 *
 * T17.3, T17.4. A person's settings that are not one application's own live in user_settings_dir()/settings.json, one
 * object per section: {"updates": {"check_at_startup": false}, "agents": {"allowed": true}}. The applications, the
 * command-line tools and the maintenance tool (through mne_mcp) read and write the same file.
 *
 * An administrator decides for every user of a computer in a policy file, which wins over the settings of a person:
 * the file named by the variable MNE_CPP_POLICY, else %ProgramData%\\MNE-CPP\\policy.json on Windows,
 * /Library/Application Support/MNE-CPP/policy.json on macOS and /etc/mne-cpp/policy.json elsewhere. It has the same
 * sections, e.g. {"updates": {"check": false, "pin": "3.0"}, "agents": {"allowed": false}} on an acquisition computer.
 */

#ifndef ENGINE_USER_SETTINGS_H
#define ENGINE_USER_SETTINGS_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "engine_global.h"
#include <mne/base/error.h>
#include <mne/base/json.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief A value of a policy file and the file it came from.
 *
 * @since 3.0.0
 */
struct ENGINESHARED_EXPORT PolicyValue
{
    JSONValue value{};            /**< The value. */
    std::filesystem::path file{}; /**< The policy file that sets it. */
};

//=============================================================================================================
/**
 * @return user_settings_dir()/settings.json, the settings MNE-CPP programs share.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT std::filesystem::path user_settings_file();

//=============================================================================================================
/**
 * @return The policy files of this computer, the most authoritative first: the file of the variable MNE_CPP_POLICY
 *         if it is set, then the system's (%ProgramData%\\MNE-CPP\\policy.json, /Library/Application
 *         Support/MNE-CPP/policy.json or /etc/mne-cpp/policy.json). They need not exist.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT std::vector<std::filesystem::path> policy_files();

//=============================================================================================================
/**
 * @param[in] file   A JSON file.
 *
 * @return Its object; an empty object if it does not exist or is no JSON object.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT JSONObject read_settings_object(const std::filesystem::path& file);

//=============================================================================================================
/**
 * @param[in] file      A settings file, e.g. user_settings_file().
 * @param[in] section   The section, e.g. "updates".
 * @param[in] key       The key in the section, e.g. "check_at_startup".
 *
 * @return The value, or nothing if the file, the section or the key is missing.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT std::optional<JSONValue> read_setting(const std::filesystem::path& file, std::string_view section, std::string_view key);

//=============================================================================================================
/**
 * Sets one key of a section and keeps everything else of the file; the file is replaced at once, so a reader never
 * sees half of it. A file that exists but is no JSON object is not touched.
 *
 * @param[in] file      A settings file, e.g. user_settings_file(); its folder is created.
 * @param[in] section   The section.
 * @param[in] key       The key.
 * @param[in] value     The value; null removes the key.
 *
 * @return Nothing, or Format (the file is no JSON object) or Io.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT Expected<void> write_setting(const std::filesystem::path& file, std::string_view section, std::string_view key, const JSONValue& value);

//=============================================================================================================
/**
 * @param[in] files     Policy files, the most authoritative first (policy_files()).
 * @param[in] section   The section.
 * @param[in] key       The key.
 *
 * @return The value of the first file that sets the key, with that file; nothing if none does.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT std::optional<PolicyValue> read_policy(std::span<const std::filesystem::path> files, std::string_view section, std::string_view key);

//=============================================================================================================
/**
 * Writes a JSON object to a file atomically: into \<file\>.tmp, which then replaces the file.
 *
 * @param[in] file      The file; its folder is created.
 * @param[in] object    The object.
 *
 * @return Nothing, or Io.
 *
 * @since 3.0.0
 */
ENGINESHARED_EXPORT Expected<void> write_json_object_file(const std::filesystem::path& file, const JSONObject& object);

} // namespace mne

#endif // ENGINE_USER_SETTINGS_H
