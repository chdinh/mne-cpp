//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     anonymize_file_access.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The native AnonymizeFileAccess.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "anonymize_file_access.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <system_error>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

/** The file system of this computer. */
class NativeFileAccess : public AnonymizeFileAccess
{
public:
    std::unique_ptr<ByteStream> open_read(const std::string& file) override
    {
        return FileByteStream::open(path_from_utf8(file), FileByteStream::Mode::Read);
    }

    std::unique_ptr<ByteStream> open_write(const std::string& file) override
    {
        return FileByteStream::open(path_from_utf8(file), FileByteStream::Mode::Write);
    }

    std::optional<std::uint64_t> size(const std::string& file) const override
    {
        std::error_code error;
        const std::filesystem::path path = path_from_utf8(file);
        if (!std::filesystem::is_regular_file(path, error)) {
            return std::nullopt;
        }
        const std::uintmax_t bytes = std::filesystem::file_size(path, error);
        return error ? std::nullopt : std::optional<std::uint64_t>(bytes);
    }

    bool replace(const std::string& from, const std::string& to) override
    {
        std::error_code error;
        std::filesystem::rename(path_from_utf8(from), path_from_utf8(to), error);
        if (error) {
            // Windows does not rename over an existing file
            std::filesystem::remove(path_from_utf8(to), error);
            std::filesystem::rename(path_from_utf8(from), path_from_utf8(to), error);
        }
        return !error;
    }

    bool remove(const std::string& file) override
    {
        std::error_code error;
        return std::filesystem::remove(path_from_utf8(file), error);
    }

    bool make_folder(const std::string& folder) override
    {
        std::error_code error;
        std::filesystem::create_directories(path_from_utf8(folder), error);
        return std::filesystem::is_directory(path_from_utf8(folder), error);
    }

    std::string canonical(const std::string& file) const override
    {
        std::error_code error;
        return utf8_from_path(std::filesystem::absolute(path_from_utf8(file), error).lexically_normal());
    }
};

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

std::shared_ptr<AnonymizeFileAccess> mne::native_file_access()
{
    return std::make_shared<NativeFileAccess>();
}
