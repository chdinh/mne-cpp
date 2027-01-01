//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2027 MNE-CPP Authors
 *
 * @file     surface_file.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    Writes small FreeSurfer surfaces for tests whose vertices have to be known.
 *
 * It links mne_base. The reader of the surfaces takes the hemisphere from the name of the file, lh.* or rh.*.
 */

#ifndef MNE_TESTS_SURFACE_FILE_H
#define MNE_TESTS_SURFACE_FILE_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/byte_stream.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>

//=============================================================================================================
// DEFINE NAMESPACE mne::test
//=============================================================================================================

namespace mne::test
{

//=============================================================================================================
/**
 * Writes a FreeSurfer triangle surface.
 *
 * @param[in] path   The file, e.g. lh.white.
 * @param[in] rrMm   Vertices in mm, a matrix of three columns.
 * @param[in] tris   Vertex indices of the triangles, counted from 0, a matrix of three columns.
 *
 * @return Whether the file was written.
 *
 * @since 3.0.0
 */
bool write_surface(const std::filesystem::path& path, const auto& rrMm, const auto& tris)
{
    const std::unique_ptr<FileByteStream> file = FileByteStream::open(path, FileByteStream::Mode::Write);
    if (!file)
        return false;
    // Big-endian 4-byte integers and floats
    const std::string_view header = "\xff\xff\xfe"
                                    "created by the tests of MNE-CPP\n\n";
    bool ok = file->write(header.data(), header.size()) == header.size();
    ok = ok && file->write_big_endian(static_cast<std::int32_t>(rrMm.rows())) && file->write_big_endian(static_cast<std::int32_t>(tris.rows()));
    for (std::ptrdiff_t k = 0; k < rrMm.rows(); ++k)
        ok = ok && file->write_big_endian(static_cast<float>(rrMm(k, 0))) && file->write_big_endian(static_cast<float>(rrMm(k, 1))) &&
            file->write_big_endian(static_cast<float>(rrMm(k, 2)));
    for (std::ptrdiff_t k = 0; k < tris.rows(); ++k)
        ok = ok && file->write_big_endian(static_cast<std::int32_t>(tris(k, 0))) && file->write_big_endian(static_cast<std::int32_t>(tris(k, 1))) &&
            file->write_big_endian(static_cast<std::int32_t>(tris(k, 2)));
    return ok;
}

} // namespace mne::test

#endif // MNE_TESTS_SURFACE_FILE_H
