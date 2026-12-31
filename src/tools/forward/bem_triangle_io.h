//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     bem_triangle_io.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Shared input of numbered and plain ASCII BEM triangles for the forward tools.
 */

#ifndef FORWARD_BEM_TRIANGLE_IO_H
#define FORWARD_BEM_TRIANGLE_IO_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/fs/fs.h>
#include <mne/fwd/fwd.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace mne::tools
{

//=============================================================================================================
/**
 * Reads one-based triangles with optional running indices and computes vertex normals in output winding.
 *
 * @param[in] fileName  Input path.
 * @param[in] mm        Convert vertex coordinates from millimetres to metres.
 * @param[in] swap      Swap the second and third corners of each face.
 * @param[out] bemSurf  Surface geometry, excluding coordinate frame, id and conductivity.
 * @return True on success.
 * @since 3.0.0
 */
inline bool read_ascii_bem_tri(const std::string& fileName, bool mm, bool swap, BEMSurface& bemSurf)
{
    std::ifstream in(path_from_utf8(fileName));
    if (!in) {
        Log::critical("Could not open ASCII triangle file: {}", fileName);
        return false;
    }

    // Read number of vertices
    std::string line;
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(path_from_utf8(fileName), ec);
    int nvert = 0;
    if (!std::getline(in, line) || !(std::istringstream(line) >> nvert) || nvert <= 0 || ec || static_cast<std::uintmax_t>(nvert) > bytes / 3) {
        Log::critical("Invalid vertex count in {}", fileName);
        return false;
    }

    // Read vertices
    auto& rr = bemSurf.rr;
    rr.resize(nvert, 3);
    bool numbered = false;
    for (int k = 0; k < nvert; ++k) {
        if (!std::getline(in, line)) {
            Log::critical("Error reading vertex {} from {}", k, fileName);
            return false;
        }
        if (k == 0) {
            std::istringstream items(line);
            std::size_t count = 0;
            for (std::string item; items >> item;)
                ++count;
            if (count != 3 && count != 4 && count != 6 && count != 7 && count != 14 && count != 17) {
                Log::critical("{}: cannot understand {}-item lines.", fileName, count);
                return false;
            }
            numbered = count == 4 || count == 7;
        }
        std::istringstream vertex(line);
        int number = 0;
        if (numbered)
            vertex >> number;
        // Read as double and round to float, as QTextStream did
        double x = 0.0, y = 0.0, z = 0.0;
        vertex >> x >> y >> z;
        if (!vertex || (numbered && number != k + 1)) {
            Log::critical("Error reading vertex {} from {}", k, fileName);
            return false;
        }
        rr(k, 0) = static_cast<float>(x);
        rr(k, 1) = static_cast<float>(y);
        rr(k, 2) = static_cast<float>(z);
    }

    // Read number of triangles
    int ntri = 0;
    in >> ntri;
    if (!in || ntri <= 0 || static_cast<std::uintmax_t>(ntri) > bytes / 5) {
        Log::critical("Invalid triangle count in {}", fileName);
        return false;
    }

    // Read triangles (1-based in file, convert to 0-based)
    auto& tris = bemSurf.itris;
    tris.resize(ntri, 3);
    for (int k = 0; k < ntri; ++k) {
        int number = 0, v1 = 0, v2 = 0, v3 = 0;
        if (numbered)
            in >> number;
        in >> v1 >> v2 >> v3;
        if (!in || (numbered && number != k + 1) || v1 == v2 || v1 == v3 || v2 == v3 || std::min({v1, v2, v3}) < 1 || std::max({v1, v2, v3}) > nvert) {
            Log::critical("Error reading triangle {} from {}", k, fileName);
            return false;
        }
        if (swap) {
            tris(k, 0) = v1 - 1;
            tris(k, 1) = v3 - 1; // Swapped
            tris(k, 2) = v2 - 1; // Swapped
        } else {
            tris(k, 0) = v1 - 1;
            tris(k, 1) = v2 - 1;
            tris(k, 2) = v3 - 1;
        }
    }
    in.close();

    //
    // Convert units: if mm==true (default), convert from mm to meters
    //
    if (mm) {
        rr /= 1000.0f;
    }

    //
    // Populate BEM surface
    //
    if (!rr.allFinite()) {
        Log::critical("Non-finite vertex in {}", fileName);
        return false;
    }
    bemSurf.np = nvert;
    bemSurf.ntri = ntri;

    // Compute vertex normals
    bemSurf.nn = FreeSurferSurface::compute_normals(rr, tris);

    Log::info("Read ASCII triangle surface: {} vertices, {} triangles", bemSurf.np, bemSurf.ntri);

    return true;
}

} // namespace mne::tools

#endif // FORWARD_BEM_TRIANGLE_IO_H
