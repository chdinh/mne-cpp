//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     flashbem.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     May 2006
 * @brief    FlashBem class definition.
 *
 *           Ported from the original MNE shell script mne_flash_bem
 *           by Matti Hamalainen (SVN $Id: mne_flash_bem 3255 2010-11-15 18:34:59Z msh $).
 *
 *           Cross-referenced with MNE-Python's mne.bem.make_flash_bem().
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/fs/fs.h>
#include <mne/fwd/fwd.h>
#include <mne/io/io.h>
#include <mne/mri/mri.h>
#include "flashbem.h"
#include "mne_flash_bem_settings.h"

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace MNEFLASHBEM;
using namespace mne;
using namespace Eigen;

//=============================================================================================================
// LOCAL HELPERS
//=============================================================================================================

namespace
{

// Hidden, so programs that look for volumes in parameter_maps do not take it for one
constexpr const char* kNoteName = ".mne_flash_bem";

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

void removeRecursively(const std::string& path)
{
    std::error_code ec;
    std::filesystem::remove_all(path_from_utf8(path), ec);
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

// The local time in the format of QDateTime::toString(), e.g. "Tue Nov 24 08:32:48 2026"
std::string currentDateTimeText()
{
    static constexpr std::array<const char*, 7> days = {"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"};
    static constexpr std::array<const char*, 12> months = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    const std::time_t now = std::time(nullptr);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    return std::format("{} {} {} {:02}:{:02}:{:02} {}",
                       days[static_cast<std::size_t>(local.tm_wday)],
                       months[static_cast<std::size_t>(local.tm_mon)],
                       local.tm_mday,
                       local.tm_hour,
                       local.tm_min,
                       local.tm_sec,
                       local.tm_year + 1900);
}

// Reads an ASCII triangle file as mne_convert_surface --tri --swap does (mne_load_ascii_surface of MNE-C, read_tri
// of MNE-Python): mri_make_bem_surfaces numbers every vertex and triangle line ("k x y z", "k v1 v2 v3"), plain files
// do not, and vertex lines may carry normals (6/7 items) or patch geometry (14/17 items). The triangles are
// clockwise and 1-based; they come back counterclockwise and 0-based, the vertices in mm.
bool readTriFile(const std::string& fileName, MatrixX3f& rr, MatrixX3i& tris)
{
    std::ifstream in(path_from_utf8(fileName));
    if (!in) {
        Log::critical("Could not open {}", fileName);
        return false;
    }
    std::string line;
    int nvert = 0;
    std::error_code fileError;
    const auto bytes = std::filesystem::file_size(path_from_utf8(fileName), fileError);
    if (!std::getline(in, line) || !(std::istringstream(line) >> nvert) || nvert <= 0 || fileError || static_cast<std::uintmax_t>(nvert) > bytes / 3) {
        Log::critical("Invalid vertex count in {}", fileName);
        return false;
    }
    std::vector<std::string> lines;
    lines.reserve(static_cast<std::size_t>(nvert));
    for (int k = 0; k < nvert && std::getline(in, line); ++k)
        lines.push_back(line);
    std::size_t items = 0;
    if (!lines.empty()) {
        std::istringstream first(lines.front());
        for (std::string item; first >> item;)
            ++items;
    }
    if (std::ssize(lines) != nvert || (items != 3 && items != 4 && items != 6 && items != 7 && items != 14 && items != 17)) {
        Log::critical("Cannot understand the vertex lines of {}", fileName);
        return false;
    }
    const bool numbered = items == 4 || items == 7;

    rr.resize(nvert, 3);
    for (int k = 0; k < nvert; ++k) {
        std::istringstream vertex(lines[static_cast<std::size_t>(k)]);
        int number = 0;
        double x = 0.0, y = 0.0, z = 0.0;
        if (numbered)
            vertex >> number;
        // Read as double and round to float, as QTextStream did
        if (!(vertex >> x >> y >> z) || (numbered && number != k + 1)) {
            Log::critical("Error reading vertex {} from {}", k, fileName);
            return false;
        }
        rr(k, 0) = static_cast<float>(x);
        rr(k, 1) = static_cast<float>(y);
        rr(k, 2) = static_cast<float>(z);
    }

    int ntri = 0;
    in >> ntri;
    if (!in || ntri <= 0 || static_cast<std::uintmax_t>(ntri) > bytes / 5 || !rr.allFinite()) {
        Log::critical("Invalid triangle count in {}", fileName);
        return false;
    }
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
        // Swap winding order (--swap) and convert from 1-based to 0-based
        tris(k, 0) = v1 - 1;
        tris(k, 1) = v3 - 1;
        tris(k, 2) = v2 - 1;
    }
    return true;
}

// The converted echoes of a flip angle ("05", "30"): the unwarped ones (mef05_001u.mgz) or those as acquired, never both
StringList echoVolumes(const std::string& mriFlashDir, std::string_view angle, bool unwarped)
{
    StringList paths;
    for (const std::string& name : listFiles(mriFlashDir, {std::format("mef{}*.mgz", angle)})) {
        if (name.ends_with("u.mgz") == unwarped)
            paths.push_back(mriFlashDir + "/" + name);
    }
    return paths;
}

// Removes the slices of a COR volume, and the directory if nothing else is in it
void removeCorVolume(const std::string& dir)
{
    for (const std::string& slice : listFiles(dir, {"COR-*"}))
        removeFile(dir + "/" + slice);
    std::error_code ec;
    std::filesystem::remove(path_from_utf8(dir), ec);
}

// The note in parameter_maps of the data its volumes were made from
std::string readNote(const std::string& path)
{
    std::ifstream in(path_from_utf8(path));
    std::string line;
    std::getline(in, line);
    return line;
}

// Runs a program with its output forwarded to this process's standard output and error
ProcessResult runForwarded(const std::string& program, const StringList& args, ProcessOptions options)
{
    options.on_output = [](ProcessChannel channel, std::string_view data) {
        std::FILE* stream = channel == ProcessChannel::StdOut ? stdout : stderr;
        std::print(stream, "{}", data);
        std::fflush(stream);
    };
    return run_process(path_from_utf8(program), args, options);
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

FlashBem::FlashBem(const MNEFlashBemSettings& settings)
: m_settings(settings)
, m_step(0)
{
}

//=============================================================================================================

int FlashBem::run()
{
    //
    // Validate environment — ported from mne_flash_bem shell script
    //
    const auto& parser = m_settings.commandLine();
    const bool reuse = parser.is_set("reuse");
    if (reuse && (parser.is_set("noconvert") || parser.is_set("noflash30") || parser.is_set("flash-dir") || parser.is_set("unwarp"))) {
        Log::critical("--reuse takes meshes from bem/flash. Omit MRI acquisition and segmentation options.");
        return 1;
    }
    if (!reuse && parser.is_set("overwrite")) {
        Log::critical("Use --overwrite with --reuse to replace existing .surf files.");
        return 1;
    }
    if (!reuse && m_settings.freeSurferHome().empty()) {
        Log::critical("The FreeSurfer environment needs to be set up for this script.");
        Log::critical("Please set FREESURFER_HOME.");
        return 1;
    }
    if (m_settings.subjectsDir().empty()) {
        Log::critical("SUBJECTS_DIR has not been set.");
        return 1;
    }
    if (m_settings.subject().empty()) {
        Log::critical("SUBJECT has not been set.");
        return 1;
    }

    //
    // Derive paths
    //
    if (m_settings.subject() == "." || m_settings.subject() == ".." || m_settings.subject().find_first_of("/\\") != std::string::npos) {
        Log::critical("Specify a subject name without directory components.");
        return 1;
    }
    std::string subjectDir = m_settings.subjectsDir() + "/" + m_settings.subject();
    std::string mriDir = subjectDir + "/mri";
    std::string mriFlashDir = mriDir + "/flash";
    std::string paramDir = mriFlashDir + "/parameter_maps";
    std::string bemDir = subjectDir + "/bem";
    std::string flashBemDir = bemDir + "/flash";
    std::string flashDir = m_settings.flashDir();

    // Everything below is created inside the subject directory, so a mistyped one must not be created silently
    if (!dirExists(subjectDir)) {
        Log::critical("Could not find the subject directory {}", subjectDir);
        return 1;
    }

    if (reuse)
        return convertTriToSurf(bemDir, paramDir) ? 0 : 1;
    const std::string startTime = currentDateTimeText();

    Log::info("{}", "");
    Log::info("Processing the flash MRI data for subject {} to produce", m_settings.subject());
    Log::info("BEM meshes under {}", flashBemDir);
    Log::info("{}", "");

    //
    // Step 1: Convert DICOM images to MGZ format
    //
    if (!makePath(paramDir)) {
        Log::critical("Could not create directory {}", paramDir);
        return 1;
    }

    if (!m_settings.noConvert()) {
        int echosConverted = 0;
        const bool converted = convertImages(flashDir, mriFlashDir, echosConverted);
        // Maps of other echoes are of no use, also if a later step or echo fails
        if (echosConverted > 0) {
            removeRecursively(paramDir);
            makePath(paramDir);
            Log::info("Parameter maps directory cleared");
        }
        if (!converted) {
            return 1;
        }
    }

    //
    // Change to flash directory
    //
    if (!dirExists(mriFlashDir)) {
        Log::critical("Could not find directory {}", mriFlashDir);
        return 1;
    }

    //
    // Optional gradient unwarping
    //
    if (!m_settings.unwarp().empty()) {
        if (!unwarpImages(mriFlashDir)) {
            return 1;
        }
    }

    //
    // Clear parameter maps made from other data
    //
    if (!prepareParameterMaps(mriFlashDir, paramDir)) {
        return 1;
    }

    //
    // Step 2: Create parameter maps (only if flash30 available)
    //
    if (!m_settings.noFlash30()) {
        if (!createParameterMaps(mriFlashDir, paramDir)) {
            return 1;
        }
    }

    //
    // Step 3: Synthesize or average flash-5 volume
    //
    if (!createFlash5Volume(mriFlashDir, paramDir)) {
        return 1;
    }
    if (std::ofstream note(path_from_utf8(paramDir + "/" + kNoteName)); !(note << dataNote() << std::endl)) {
        Log::critical("Could not write to {}", paramDir);
        return 1;
    }

    //
    // Step 4: Register flash5 with MPRAGE
    //
    if (!registerWithMprage(paramDir, mriDir)) {
        return 1;
    }

    //
    // Step 5: Convert to COR format
    //
    bool convertedT1 = false;
    bool convertedBrain = false;
    if (!convertToCor(paramDir, mriDir, convertedT1, convertedBrain)) {
        return 1;
    }

    //
    // Step 6: Create BEM surfaces
    //
    if (!createBemSurfaces()) {
        return 1;
    }

    //
    // Step 7: Convert tri files to surf files
    //
    if (!convertTriToSurf(bemDir, paramDir)) {
        return 1;
    }

    //
    // Cleanup
    //
    cleanup(bemDir, mriDir, convertedT1, convertedBrain);

    Log::info("\nThank you for waiting.");
    Log::info("The BEM triangulations for this subject are now available at {}", flashBemDir);
    Log::info("We hope the BEM meshes created will facilitate your MEG and EEG data analyses.");
    Log::info("\nProcessing started at {}", startTime);
    Log::info("Processing finished at {}\n", currentDateTimeText());

    return 0;
}

//=============================================================================================================

bool FlashBem::runCommand(const std::string& program, const StringList& args,
                          const std::string& output)
{
    // Print the command being run
    Log::info("Running: {} {}", program, join(args, " "));

    // Set up FreeSurfer environment
    ProcessOptions options;
    options.environment = {{"FREESURFER_HOME", m_settings.freeSurferHome()},
                           {"SUBJECTS_DIR", m_settings.subjectsDir()},
                           {"SUBJECT", m_settings.subject()}};

    const ProcessResult result = m_settings.commandLine().json_output() ? run_process(path_from_utf8(program), args, options) : runForwarded(program, args, options);

    // An incomplete file would count as done in the next run
    if (!output.empty() && !result.ok())
        removeFile(output);

    if (!result.started) {
        Log::critical("Failed to start {} : {}", program, result.error);
        return false;
    }

    if (result.crashed || result.timed_out) {
        Log::critical("{} did not finish: {}", program, result.crashed ? "Process crashed" : "Process timed out");
        return false;
    }

    if (result.exit_code != 0) {
        Log::critical("{} failed with exit code {}", program, result.exit_code);
        return false;
    }

    return true;
}

//=============================================================================================================

bool FlashBem::convertImages(const std::string& flashDir, const std::string& mriFlashDir,
                             int& echosConverted)
{
    m_step++;
    Log::info("{}", "");
    Log::info("Step {} : Converting images...\n", m_step);

    //
    // Determine which flash angles to process
    //
    StringList flashes = {"05"};
    if (!m_settings.noFlash30()) {
        flashes.push_back("30");
    }

    //
    // Determine echo numbering: try 001-008 first, then 002-009
    //   (matching the original shell script behavior)
    //
    StringList echos = {"001", "002", "003", "004", "005", "006", "007", "008"};

    bool missing = false;
    for (const std::string& flash : flashes) {
        for (const std::string& echo : echos) {
            std::string dir = std::format("{}/flash{}/{}", flashDir, flash, echo);
            if (!dirExists(dir)) {
                missing = true;
                break;
            }
        }
        if (missing)
            break;
    }

    if (missing) {
        echos = {"002", "003", "004", "005", "006", "007", "008", "009"};
    }

    //
    // Verify all directories exist
    //
    for (const std::string& flash : flashes) {
        for (const std::string& echo : echos) {
            std::string dir = std::format("{}/flash{}/{}", flashDir, flash, echo);
            if (!dirExists(dir)) {
                Log::critical("Directory {} is missing", dir);
                return false;
            }
        }
    }

    //
    // Convert each echo
    //
    std::string mriConvert = m_settings.freeSurferHome() + "/bin/mri_convert";

    echosConverted = 0;
    for (const std::string& flash : flashes) {
        for (const std::string& echo : echos) {
            std::string dir = std::format("{}/flash{}/{}", flashDir, flash, echo);
            std::string destFile = std::format("{}/mef{}_{}.mgz", mriFlashDir, flash, echo);

            // Skip if already converted
            if (fileExists(destFile)) {
                Log::info("{} is already there", destFile);
                continue;
            }

            // Pick the first file in the directory
            const StringList entries = listFiles(dir);
            if (entries.empty()) {
                Log::critical("No files found in {}", dir);
                return false;
            }

            std::string sampleFile = dir + "/" + entries.front();
            if (!runCommand(mriConvert, {sampleFile, destFile}, destFile)) {
                return false;
            }
            echosConverted++;
        }
    }

    return true;
}

//=============================================================================================================

bool FlashBem::unwarpImages(const std::string& mriFlashDir)
{
    Log::info("\nApplying gradient unwarping...\n");

    const StringList files = listFiles(mriFlashDir, {"mef*.mgz"});

    for (const std::string& file : files) {
        // Skip files already unwarped (ending in u.mgz)
        if (file.ends_with("u.mgz"))
            continue;

        std::string inFile = std::format("{}/{}", mriFlashDir, file);
        const std::string baseName = file.substr(0, file.size() - 4); // Remove .mgz
        std::string outFile = std::format("{}/{}u.mgz", mriFlashDir, baseName);

        if (!runCommand("grad_unwarp",
                        {"-i", inFile, "-o", outFile, "-unwarp", m_settings.unwarp()}, outFile)) {
            Log::critical("Could not unwarp with option {}", m_settings.unwarp());
            return false;
        }
    }

    return true;
}

//=============================================================================================================

bool FlashBem::prepareParameterMaps(const std::string& mriFlashDir, const std::string& paramDir)
{
    const bool unwarped = !m_settings.unwarp().empty();
    const bool hasMaps = fileExists(paramDir + "/T1.mgz") && fileExists(paramDir + "/PD.mgz");
    const std::string made = readNote(paramDir + "/" + kNoteName);

    // Without a note (MNE-C, MNE-Python, an earlier version) maps count as those of the echoes as acquired. A flash-5
    // volume without maps is then an average of the flash-5 echoes, not the synthesized one.
    const bool sameData = made.empty() ? !unwarped : made == dataNote();
    const bool reuse = sameData && hasMaps != m_settings.noFlash30();
    if (!m_settings.noFlash30()) {
        // A flash-5 volume supplied without any echoes is the start of a run that only registers and segments it
        const bool supplied = fileExists(paramDir + "/flash5.mgz") && listFiles(mriFlashDir, {"mef*.mgz"}).empty();
        if (reuse || (sameData && supplied))
            return true;
    }

    StringList angles = {"05"};
    if (!m_settings.noFlash30())
        angles.push_back("30");
    for (const std::string& angle : angles) {
        if (echoVolumes(mriFlashDir, angle, unwarped).empty()) {
            Log::critical("No converted echoes mef{}*.mgz in {}.{}", angle, mriFlashDir,
                          angle == "30" ? " Use --noflash30 if only 5-degree data were acquired." : " Run without --noconvert first.");
            return false;
        }
    }
    if (!reuse && !listFiles(paramDir).empty()) {
        removeRecursively(paramDir);
        Log::info("Parameter maps directory cleared: its volumes were made from other data");
    }
    if (!makePath(paramDir)) {
        Log::critical("Could not create directory {}", paramDir);
        return false;
    }
    return true;
}

//=============================================================================================================

std::string FlashBem::dataNote() const
{
    return std::format("flash30={} unwarp={}", m_settings.noFlash30() ? "no" : "yes", m_settings.unwarp());
}

//=============================================================================================================

bool FlashBem::createParameterMaps(const std::string& mriFlashDir, const std::string& paramDir)
{
    m_step++;
    Log::info("{}", "");
    Log::info("Step {} : Creating the parameter maps...\n", m_step);

    //
    // Check if parameter maps already exist
    //
    if (fileExists(paramDir + "/flash5.mgz") || (fileExists(paramDir + "/T1.mgz") && fileExists(paramDir + "/PD.mgz"))) {
        Log::info("Parameter maps were already computed");
        return true;
    }

    //
    // Collect all echo files
    //
    const bool unwarped = !m_settings.unwarp().empty();
    StringList args = echoVolumes(mriFlashDir, "05", unwarped);
    for (const std::string& path : echoVolumes(mriFlashDir, "30", unwarped)) {
        args.push_back(path);
    }

    // mri_ms_fitparms <files> <output_dir>
    args.push_back(paramDir);

    if (!runCommand(m_settings.freeSurferHome() + "/bin/mri_ms_fitparms", args)) {
        removeRecursively(paramDir);
        return false;
    }
    return true;
}

//=============================================================================================================

bool FlashBem::createFlash5Volume(const std::string& mriFlashDir, const std::string& paramDir)
{
    m_step++;

    std::string flash5File = paramDir + "/flash5.mgz";

    if (!m_settings.noFlash30()) {
        //
        // With flash30: synthesize from T1 and PD parameter maps
        //
        Log::info("{}", "");
        Log::info("Step {} : Synthesizing flash 5...\n", m_step);

        if (fileExists(flash5File)) {
            Log::info("Synthesized flash 5 volume is already there");
            return true;
        }

        // Remove old registered version
        removeFile(paramDir + "/flash5_reg.mgz");

        // mri_synthesize 20 5 5 T1.mgz PD.mgz flash5.mgz
        return runCommand(m_settings.freeSurferHome() + "/bin/mri_synthesize",
                          {"20", "5", "5",
                           paramDir + "/T1.mgz",
                           paramDir + "/PD.mgz",
                           flash5File},
                          flash5File);
    } else {
        //
        // Without flash30: average all flash-5 echoes
        //
        Log::info("{}", "");
        Log::info("Step {} : Averaging flash5 echoes...\n", m_step);

        StringList args = {"-noconform"};
        for (const std::string& path : echoVolumes(mriFlashDir, "05", !m_settings.unwarp().empty())) {
            args.push_back(path);
        }
        args.push_back(flash5File);

        // Remove old registered version
        removeFile(paramDir + "/flash5_reg.mgz");

        return runCommand(m_settings.freeSurferHome() + "/bin/mri_average", args, flash5File);
    }
}

//=============================================================================================================

bool FlashBem::registerWithMprage(const std::string& paramDir, const std::string& mriDir)
{
    m_step++;
    Log::info("{}", "");
    Log::info("Step {} : Registering flash 5 with MPRAGE...\n", m_step);

    std::string flash5Reg = paramDir + "/flash5_reg.mgz";
    if (fileExists(flash5Reg)) {
        Log::info("Registered flash 5 image is already there");
        return true;
    }

    // Determine reference volume
    std::string refVolume;
    if (fileExists(mriDir + "/T1.mgz")) {
        refVolume = mriDir + "/T1.mgz";
    } else if (dirExists(mriDir + "/T1")) {
        refVolume = mriDir + "/T1";
    } else {
        Log::critical("Could not find T1 reference volume in {}", mriDir);
        return false;
    }

    return runCommand(m_settings.freeSurferHome() + "/bin/fsl_rigid_register",
                      {"-r", refVolume,
                       "-i", paramDir + "/flash5.mgz",
                       "-o", flash5Reg},
                      flash5Reg);
}

//=============================================================================================================

bool FlashBem::convertToCor(const std::string& paramDir, const std::string& mriDir,
                            bool& convertedT1, bool& convertedBrain)
{
    m_step++;
    std::string mriConvert = m_settings.freeSurferHome() + "/bin/mri_convert";

    //
    // Step 5a: Convert flash5_reg.mgz to COR format
    //
    Log::info("{}", "");
    Log::info("Step {}a: Converting flash5 volume into COR format...\n", m_step);

    std::string flash5Dir = mriDir + "/flash5";
    makePath(flash5Dir);

    // Remove old COR files
    for (const std::string& f : listFiles(flash5Dir)) {
        removeFile(std::format("{}/{}", flash5Dir, f));
    }

    if (!runCommand(mriConvert, {paramDir + "/flash5_reg.mgz", flash5Dir})) {
        Log::critical("flash5 volume conversion to COR failed");
        return false;
    }

    //
    // Step 5b: Convert T1 to COR if needed
    //
    convertedT1 = false;
    std::string t1Dir = mriDir + "/T1";
    bool needT1 = false;

    if (dirExists(t1Dir)) {
        // Check if COR files exist
        if (listFiles(t1Dir, {"COR*"}).empty()) {
            needT1 = true;
        }
    } else {
        needT1 = true;
    }

    if (needT1) {
        Log::info("{}", "");
        Log::info("Step {}b : Converting T1 volume into COR format...\n", m_step);

        std::string t1Mgz = mriDir + "/T1.mgz";
        if (!fileExists(t1Mgz)) {
            Log::critical("Both T1 mgz and T1 COR volumes missing");
            return false;
        }

        makePath(t1Dir);
        if (!runCommand(mriConvert, {t1Mgz, t1Dir})) {
            removeCorVolume(t1Dir); // incomplete slices would count as the volume in the next run
            Log::critical("T1 volume conversion to COR failed");
            return false;
        }
        convertedT1 = true;
    } else {
        Log::info("{}", "");
        Log::info("Step {}b : T1 volume is already in COR format\n", m_step);
    }

    //
    // Step 5c: Convert brain to COR if needed
    //
    convertedBrain = false;
    std::string brainDir = mriDir + "/brain";
    bool needBrain = false;

    if (dirExists(brainDir)) {
        if (listFiles(brainDir, {"COR*"}).empty()) {
            needBrain = true;
        }
    } else {
        needBrain = true;
    }

    if (needBrain) {
        Log::info("{}", "");
        Log::info("Step {}c : Converting brain volume into COR format...\n", m_step);

        std::string brainMgz = mriDir + "/brain.mgz";
        if (!fileExists(brainMgz)) {
            Log::critical("Both brain mgz and brain COR volumes missing");
            return false;
        }

        makePath(brainDir);
        if (!runCommand(mriConvert, {brainMgz, brainDir})) {
            removeCorVolume(brainDir);
            Log::critical("brain volume conversion to COR failed");
            return false;
        }
        convertedBrain = true;
    } else {
        Log::info("{}", "");
        Log::info("Step {}c : brain volume is already in COR format\n", m_step);
    }

    return true;
}

//=============================================================================================================

bool FlashBem::createBemSurfaces()
{
    m_step++;
    Log::info("{}", "");
    Log::info("Step {} : Creating the BEM surfaces...\n", m_step);

    return runCommand(m_settings.freeSurferHome() + "/bin/mri_make_bem_surfaces",
                      {m_settings.subject()});
}

//=============================================================================================================

bool FlashBem::convertTriToSurf(const std::string& bemDir, const std::string& paramDir)
{
    m_step++;
    Log::info("{}", "");
    Log::info("Step {} : Converting the tri files into surf files...", m_step);

    //
    // Create flash output directory
    //
    std::string flashBemDir = bemDir + "/flash";
    const auto& parser = m_settings.commandLine();
    const bool reuse = parser.is_set("reuse");
    if (reuse ? !dirExists(flashBemDir) : !makePath(flashBemDir)) {
        Log::critical("Cannot access the surface directory {}.", flashBemDir);
        return false;
    }
    const std::string flash5RegFile = paramDir + "/flash5_reg.mgz";
    JSONArray files;
    const StringList surfNames = {"inner_skull", "outer_skull", "outer_skin"};

    // Existing TRI files are in surface RAS (mm). Validate all inputs and outputs before replacing anything.
    if (reuse) {
        for (const auto& layer : surfNames) {
            const auto base = flashBemDir + "/" + layer;
            if (fileExists(base + ".surf") && (!parser.is_set("overwrite") || dirExists(base + ".surf"))) {
                Log::critical("{}.surf already exists. Use --reuse --overwrite to replace generated surfaces.", base);
                return false;
            }
            MatrixX3f rr;
            MatrixX3i tris;
            if (!readTriFile(base + ".tri", rr, tris))
                return false;
        }
    }

    // All three are of this run: a surface of an earlier one in bem/flash is no replacement for a missing one
    if (!reuse) {
        for (const auto& layer : surfNames) {
            if (!fileExists(std::format("{}/{}.tri", bemDir, layer))) {
                Log::critical("Could not find {} .tri file", layer);
                return false;
            }
        }
    }

    for (const std::string& surfName : surfNames) {
        Log::info("\n{} ...\n", surfName);

        // Move .tri file from bem/ to bem/flash/
        std::string triSrc = std::format("{}/{}.tri", bemDir, surfName);
        std::string triDst = std::format("{}/{}.tri", flashBemDir, surfName);

        if (!reuse) {
            // Remove existing destination if present
            removeFile(triDst);
            std::error_code ec;
            std::filesystem::rename(path_from_utf8(triSrc), path_from_utf8(triDst), ec);
            if (ec) {
                Log::critical("Could not move {} to {}", triSrc, triDst);
                return false;
            }
        }

        //
        // A reused TRI set is self-contained and always uses the native converter.
        std::string mneConvertSurface;

        // Try to find mne_convert_surface in PATH or known locations
        StringList searchPaths;
        if (const char* mneBinDir = std::getenv("MNE_BIN_DIR"); mneBinDir && *mneBinDir) {
            searchPaths.emplace_back(mneBinDir);
        }
        if (const char* mneRoot = std::getenv("MNE_ROOT"); mneRoot && *mneRoot) {
            searchPaths.push_back(std::string(mneRoot) + "/bin");
        }
        searchPaths.push_back(m_settings.freeSurferHome() + "/bin");

        if (!reuse)
            for (const std::string& path : searchPaths) {
                std::string candidate = path + "/mne_convert_surface";
                if (fileExists(candidate)) {
                    mneConvertSurface = candidate;
                    break;
                }
            }

        if (mneConvertSurface.empty()) {
            //
            // mne_convert_surface not found — perform the conversion
            // directly using mne-cpp libraries.
            //
            // This is the equivalent of:
            //   mne_convert_surface --tri ${surf}.tri --surfout ${surf}.surf
            //                       --swap --mghmri flash5_reg.mgz
            //
            // Steps:
            //   1. Read the .tri file (ASCII triangle format)
            //   2. Swap triangle winding order
            //   3. Read the MGH volume for vox-to-RAS transform
            //   4. Apply the transform to vertex coordinates
            //   5. Write as FreeSurfer binary surface
            //
            Log::info("mne_convert_surface not found, using built-in conversion.");

            // Read .tri file
            MatrixX3f rr;
            MatrixX3i tris;
            if (!readTriFile(triDst, rr, tris)) {
                return false;
            }
            const auto nvert = static_cast<int>(rr.rows());
            const auto ntri = static_cast<int>(tris.rows());

            Log::info("Read {} vertices, {} triangles from {}", nvert, ntri, triDst);

            //
            // Read the MGH volume to get vox-to-RAS transform
            //
            MRIVolume volData;
            std::vector<mne::Transform> additionalTrans;
            std::string subjectMriDir = m_settings.subjectsDir() + "/" + m_settings.subject() + "/mri";

            if (!reuse && !MGHReader::read(flash5RegFile, volData, additionalTrans, subjectMriDir, false)) {
                Log::critical("Could not read MGH file {}", flash5RegFile);
                return false;
            }

            // mri_make_bem_surfaces already writes the .tri vertices in
            // surface RAS coordinates, in millimetres, so no vox-to-surface-RAS
            // transform is applied here. FreeSurfer surfaces are in millimetres
            // too, so the vertices are written as read (as make_flash_bem does).

            //
            // Write as FreeSurfer binary surface (big-endian triangle format)
            //
            std::string surfOut = std::format("{}/{}.surf", flashBemDir, surfName);

            auto surfFile = FileByteStream::open(path_from_utf8(surfOut), FileByteStream::Mode::Write);
            if (!surfFile) {
                Log::critical("Could not open {} for writing", surfOut);
                return false;
            }

            // Magic number for triangle surface: 0xFFFFFE
            const std::array<std::uint8_t, 3> magic = {0xFF, 0xFF, 0xFE};
            const std::string_view comment = "created by mne_flash_bem\n\n";
            bool ok = surfFile->write(magic.data(), magic.size()) == magic.size() && surfFile->write(comment.data(), comment.size()) == comment.size() &&
                surfFile->write_big_endian(static_cast<std::int32_t>(nvert)) && surfFile->write_big_endian(static_cast<std::int32_t>(ntri));
            for (int k = 0; ok && k < nvert; ++k)
                for (int axis = 0; axis < 3; ++axis)
                    ok = ok && surfFile->write_big_endian(rr(k, axis));
            for (int k = 0; ok && k < ntri; ++k)
                for (int corner = 0; corner < 3; ++corner)
                    ok = ok && surfFile->write_big_endian(static_cast<std::int32_t>(tris(k, corner)));
            if (!ok || !surfFile->flush()) {
                Log::critical("Could not finish writing {}.", surfOut);
                return false;
            }
            surfFile->close();
            Log::info("Written {}", surfOut);
        } else {
            //
            // mne_convert_surface is available — use it directly
            //
            std::string surfOut = std::format("{}/{}.surf", flashBemDir, surfName);
            if (!runCommand(mneConvertSurface,
                            {"--tri", triDst,
                             "--surfout", surfOut,
                             "--swap",
                             "--mghmri", flash5RegFile})) {
                return false;
            }
        }
        const auto output = flashBemDir + "/" + surfName + ".surf";
        const auto mesh = FreeSurferSurface::read_geometry(path_from_utf8(output));
        if (!mesh || mesh->rr.rows() == 0 || mesh->tris.rows() == 0 || !mesh->rr.allFinite() ||
            mesh->tris.minCoeff() < 0 || mesh->tris.maxCoeff() >= mesh->rr.rows()) {
            Log::critical("Invalid FreeSurfer surface in {}.", output);
            return false;
        }
        JSONArray lo, hi;
        for (int axis = 0; axis < 3; ++axis) {
            lo += mesh->rr.col(axis).minCoeff();
            hi += mesh->rr.col(axis).maxCoeff();
        }
        files += JSONObject{{"file", output}, {"layer", surfName}, {"vertices", static_cast<int>(mesh->rr.rows())}, {"triangles", static_cast<int>(mesh->tris.rows())}, {"min_m", lo}, {"max_m", hi}};
    }
    parser.print_result(JSONObject{{"files", files}, {"subject", m_settings.subject()}, {"fiff_coord_frame", FIFFV_COORD_MRI}, {"reused", reuse}});

    return true;
}

//=============================================================================================================

void FlashBem::cleanup(const std::string& bemDir, const std::string& mriDir,
                       bool convertedT1, bool convertedBrain)
{
    Log::info("{}", "");
    Log::info("Final step : Cleaning up...\n");

    // Remove inner_skull_tmp.tri
    removeFile(bemDir + "/inner_skull_tmp.tri");

    // Remove COR volumes created during this run
    if (convertedT1) {
        removeCorVolume(mriDir + "/T1");
        Log::info("Deleted the T1 COR volume");
    }
    if (convertedBrain) {
        removeCorVolume(mriDir + "/brain");
        Log::info("Deleted the brain COR volume");
    }

    // Always remove flash5 COR volume (created fresh each run)
    removeRecursively(mriDir + "/flash5");
    Log::info("Deleted the flash5 COR volume");
}
