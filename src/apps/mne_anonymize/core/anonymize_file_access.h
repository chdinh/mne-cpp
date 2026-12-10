//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     anonymize_file_access.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    AnonymizeFileAccess: where MNE Anonymize reads and writes files - the file system of the computer, or the
 *           files a browser picked and the origin-private file system (D51), so files never leave the browser.
 */

#ifndef MNE_ANONYMIZE_FILE_ACCESS_H
#define MNE_ANONYMIZE_FILE_ACCESS_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief The host service through which MNE Anonymize reads and writes files. The anonymization itself works on
 * byte streams; native_file_access() maps file names to the file system, a browser build maps them to the files the
 * user picked and to its origin-private file system, from where the user downloads the anonymized files.
 *
 * @since 3.0.0
 */
class AnonymizeFileAccess
{
public:
    virtual ~AnonymizeFileAccess() = default;

    /** @param[in] file A file. @return Its bytes, positioned at 0; nullptr if it cannot be read. */
    [[nodiscard]] virtual std::unique_ptr<ByteStream> open_read(const std::string& file) = 0;

    /** @param[in] file A file. @return An empty stream that writes it, replacing it; nullptr if it cannot be written. */
    [[nodiscard]] virtual std::unique_ptr<ByteStream> open_write(const std::string& file) = 0;

    /** @param[in] file A file. @return Its size; nullopt if it is no file. */
    [[nodiscard]] virtual std::optional<std::uint64_t> size(const std::string& file) const = 0;

    //=========================================================================================================
    /**
     * Moves a file over another, e.g. an anonymized file over its input.
     *
     * @param[in] from  The file moved.
     * @param[in] to    The file it replaces.
     *
     * @return Whether it was moved.
     */
    virtual bool replace(const std::string& from, const std::string& to) = 0;

    /** @param[in] file A file. @return Whether it was removed. */
    virtual bool remove(const std::string& file) = 0;

    /** @param[in] folder A folder. @return Whether it exists now, made with its parents if need be. */
    virtual bool make_folder(const std::string& folder) = 0;

    /** @param[in] file A file name as given. @return The name the file is known by, e.g. an absolute path. */
    [[nodiscard]] virtual std::string canonical(const std::string& file) const = 0;
};

//=============================================================================================================
/**
 * @return The file system of this computer: UTF-8 paths, relative ones to the working directory.
 *
 * @since 3.0.0
 */
std::shared_ptr<AnonymizeFileAccess> native_file_access();

} // namespace mne

#endif // MNE_ANONYMIZE_FILE_ACCESS_H
