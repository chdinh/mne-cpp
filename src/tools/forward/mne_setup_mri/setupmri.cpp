//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     setupmri.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2006
 * @brief    SetupMri class definition.
 *           Ported from the original MNE C tools by Matti Hamalainen:
 *             - mne_setup_mri (shell script): directory orchestration
 *             - mne_make_cor_set (C program): COR/MGZ to COR.fif conversion
 *
 *           Cross-referenced with MNE-Python, which never ported this tool.
 *           In modern MNE-Python, .mgz files are read directly via nibabel,
 *           making the COR.fif conversion unnecessary. However, this tool
 *           maintains compatibility with the original MNE C workflow.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/mri/mri.h>
#include "setupmri.h"
#include "mne_setup_mri_settings.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <filesystem>
#include <utility>
#include <format>
#include <string>
#include <system_error>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace MNESETUPMRI;
using namespace mne;

//=============================================================================================================
// LOCAL HELPERS
//=============================================================================================================

namespace
{

bool fileExists(const std::string& path)
{
    std::error_code ec;
    return std::filesystem::exists(path_from_utf8(path), ec);
}

bool dirExists(const std::string& path)
{
    std::error_code ec;
    return std::filesystem::is_directory(path_from_utf8(path), ec);
}

bool makePath(const std::string& path)
{
    std::error_code ec;
    std::filesystem::create_directories(path_from_utf8(path), ec);
    return std::filesystem::is_directory(path_from_utf8(path), ec);
}

void removeFile(const std::string& path)
{
    std::error_code ec;
    if (!std::filesystem::is_directory(path_from_utf8(path), ec))
        std::filesystem::remove(path_from_utf8(path), ec);
}

// Matches a QDir name filter: '*' and '?' wildcards, ASCII case-insensitive
bool wildcardMatch(std::string_view pattern, std::string_view name)
{
    std::size_t p = 0, n = 0, star = std::string_view::npos, mark = 0;
    const auto same = [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
    };
    while (n < name.size()) {
        if (p < pattern.size() && (pattern[p] == '?' || same(pattern[p], name[n]))) {
            ++p;
            ++n;
        } else if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            mark = n;
        } else if (star != std::string_view::npos) {
            p = star + 1;
            n = ++mark;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*')
        ++p;
    return p == pattern.size();
}

// The names of the visible files in a directory that match any of the patterns (all if none), sorted by name
StringList listFiles(const std::string& dir, const StringList& patterns = {})
{
    StringList names;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(path_from_utf8(dir), ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec))
            continue;
        const std::string name = utf8_from_path(it->path().filename());
        if (name.starts_with('.'))
            continue;
        if (!patterns.empty() && std::ranges::none_of(patterns, [&](const std::string& pattern) { return wildcardMatch(pattern, name); }))
            continue;
        names.push_back(name);
    }
    std::ranges::sort(names);
    return names;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

SetupMri::SetupMri(const MNESetupMriSettings& settings)
: m_settings(settings)
{
}

//=============================================================================================================

int SetupMri::run()
{
    // Validate settings
    if (m_settings.subjectsDir().empty()) {
        Log::critical("The subjects directory (SUBJECTS_DIR) is not set.\nUse --subjects-dir or set the SUBJECTS_DIR environment variable.");
        return 1;
    }
    if (m_settings.subject().empty()) {
        Log::critical("The subject name is not set.\nUse --subject or set the SUBJECT environment variable.");
        return 1;
    }

    if (m_settings.subject() == "." || m_settings.subject() == ".." || m_settings.subject().find_first_of("/\\") != std::string::npos) {
        Log::critical("Specify a subject name without directory components. Use --subjects-dir for the parent folder.");
        return 1;
    }
    std::string subjectDir = m_settings.subjectsDir() + "/" + m_settings.subject();
    std::string mriDir = subjectDir + "/mri";

    if (!dirExists(subjectDir)) {
        Log::critical("Could not find the MRI data directory {}", subjectDir);
        return 1;
    }
    if (!dirExists(mriDir)) {
        Log::critical("Could not find the MRI directory {}", mriDir);
        return 1;
    }

    // Process each MRI set
    const StringList mriSets = m_settings.mriSets();
    JSONArray files;
    for (const std::string& mriName : mriSets) {
        Log::info("-----------------------------------------------------------------------------------------------");
        Log::info("Setting up {}...", mriName);

        if (!processMriSet(mriName, files)) {
            return 1;
        }
    }

    Log::info("-----------------------------------------------------------------------------------------------");
    Log::info("\nComplete.\n");
    m_settings.commandLine().print_result(JSONObject{{"files", files}, {"subject", m_settings.subject()}});
    return 0;
}

//=============================================================================================================

bool SetupMri::processMriSet(const std::string& mriName, JSONArray& files)
{
    std::string mriDir = m_settings.subjectsDir() + "/" + m_settings.subject() + "/mri";

    // Determine paths, handling absolute paths with '/'
    // Ported from the shell script logic: if mri name contains '/', use as-is
    auto path = path_from_utf8(mriName);
    if (path.filename().empty() || path.filename() == "." || path.filename() == "..") {
        Log::critical("Expected a volume or COR directory name after --mri.");
        return false;
    }
    if (!path.has_parent_path()) {
        path = path_from_utf8(mriDir) / path;
    } else {
        std::error_code ec;
        path = std::filesystem::absolute(path, ec).lexically_normal();
        if (ec) {
            Log::critical("Cannot resolve MRI input {}: {}", mriName, ec.message());
            return false;
        }
    }
    const bool explicitVolume = path.extension() == ".mgz" || path.extension() == ".mgh";
    const std::string supplied = utf8_from_path(path);
    if (explicitVolume)
        path.replace_extension();
    const std::string thisDir = utf8_from_path(path);
    const std::string neuromagDir = thisDir + "-neuromag";
    std::string thisMgz = explicitVolume ? supplied : thisDir + ".mgz";
    if (!explicitVolume && !fileExists(thisMgz) && !dirExists(thisDir))
        thisMgz = thisDir + ".mgh";
    const bool mgzExists = fileExists(thisMgz);
    if (!mgzExists && (explicitVolume || !dirExists(thisDir))) {
        Log::critical("Could not find the MRI data for {}. Checked {}.", mriName, thisMgz);
        return false;
    }

    if (dirExists(neuromagDir) && !m_settings.overwrite()) {
        Log::critical("Destination directory {} already exists.", neuromagDir);
        Log::critical("Use --overwrite option to overwrite existing data.");
        return false;
    }

    std::vector<MRISlice> slices;
    std::vector<mne::Transform> additionalTrans;

    if (mgzExists) {
        // MGZ/MGH path — use mne::MGHReader
        Log::info("Reading {}...", thisMgz);

        MRIVolume volData;
        std::string subjectMriDir = m_settings.subjectsDir() + "/" + m_settings.subject() + "/mri";

        if (!MGHReader::read(thisMgz, volData, additionalTrans, subjectMriDir, m_settings.verbose())) {
            Log::critical("Failed to read MGZ/MGH file {}", thisMgz);
            return false;
        }
        if (volData.nframes != 1) {
            Log::critical("{} contains {} frames. Select one anatomical volume before exporting COR.", thisMgz, volData.nframes);
            return false;
        }
        slices = std::move(volData.slices);
    } else {
        // COR slices path — use mne::FreeSurferCORReader
        Log::info("Reading COR files from {}...", thisDir);

        if (!FreeSurferCORReader::read(thisDir, slices, m_settings.verbose())) {
            Log::critical("Failed to read COR slices from {}", thisDir);
            return false;
        }
    }
    if (slices.empty()) {
        Log::critical("No MRI slices in {}.", mriName);
        return false;
    }
    std::string setsDir = neuromagDir + "/sets";
    std::string slicesDir = neuromagDir + "/slices";

    if (!makePath(setsDir)) {
        Log::critical("Could not create sets directory {}", setsDir);
        return false;
    }
    if (!makePath(slicesDir)) {
        Log::critical("Could not create slices directory {}", slicesDir);
        return false;
    }

    // Link validated slices using absolute source paths so relative subject directories work.

    if (!mgzExists) {
        const StringList corFiles = listFiles(thisDir, {"COR-*"});
        for (const std::string& corFile : corFiles) {
            std::error_code ec;
            const auto fullPath = std::filesystem::absolute(path_from_utf8(thisDir) / path_from_utf8(corFile), ec);
            if (ec) {
                Log::critical("Cannot resolve {} in {}.", corFile, thisDir);
                return false;
            }
            const auto src = utf8_from_path(fullPath);
            std::string dst = std::format("{}/{}", slicesDir, corFile);
            removeFile(dst);
            std::filesystem::create_symlink(path_from_utf8(src), path_from_utf8(dst), ec);
#ifdef _WIN32
            // Windows can deny symbolic links without Developer Mode. The subject's slices normally
            // share a volume, so a hard link can expose the same bytes without duplicating the scan.
            if (ec) {
                std::filesystem::create_hard_link(path_from_utf8(src), path_from_utf8(dst), ec);
            }
#endif
            if (ec) {
                Log::critical("Could not link {} to {}: {}", dst, src, ec.message());
                return false;
            }
        }
    }

    // Write COR.fif — use mne::CORFIFFWriter
    std::string corFifPath = setsDir + "/COR.fif";
    // Stage alongside the final file so a read, write or rename failure preserves a previous valid set.
    const auto staging = path_from_utf8(setsDir) / std::format(".cor-{}", std::chrono::steady_clock::now().time_since_epoch().count());
    std::error_code ec;
    if (!std::filesystem::create_directory(staging, ec)) {
        Log::critical("Cannot stage {}: {}", corFifPath, ec.message());
        return false;
    }
    const auto temporary = staging / "COR.fif";
    const bool written = CORFIFFWriter::write(utf8_from_path(temporary), slices, additionalTrans);
    if (written)
        std::filesystem::rename(temporary, path_from_utf8(corFifPath), ec);
    std::error_code cleanup;
    if (!written || ec) {
        std::filesystem::remove(temporary, cleanup);
        std::filesystem::remove(staging, cleanup);
        Log::critical("Failed to write {}: {}", corFifPath, written ? ec.message() : "invalid MRI data or output");
        return false;
    }
    std::filesystem::remove(staging, cleanup);
    const auto origin = [](const MRISlice& slice) {
        return JSONArray{mne::matrix_view(slice.trans.trans)[0, 3], mne::matrix_view(slice.trans.trans)[1, 3], mne::matrix_view(slice.trans.trans)[2, 3]};
    };
    const auto& first = slices.front();
    files += JSONObject{{"file", corFifPath}, {"source", mgzExists ? thisMgz : thisDir}, {"format", !mgzExists ? "COR" : thisMgz.ends_with(".mgz") ? "MGZ"
                                                                                                                                                   : "MGH"},
                        {"width", first.width},
                        {"height", first.height},
                        {"depth", static_cast<int>(slices.size())},
                        {"pixel_size_m", JSONArray{first.dimx, first.dimy}},
                        {"fiff_coord_frame", first.trans.to},
                        {"first_origin_m", origin(first)},
                        {"last_origin_m", origin(slices.back())}};
    Log::info("Created {}", corFifPath);

    return true;
}
