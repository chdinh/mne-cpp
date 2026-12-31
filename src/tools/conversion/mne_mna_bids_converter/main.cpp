//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    MNA/MNX ↔ BIDS converter.
 *
 *  Commands:
 *    extract   Extract embedded files from an .mnx to a BIDS directory tree.
 *    pack      Import a BIDS directory tree into an .mna or .mnx project.
 *    convert   Convert between .mna (JSON) and .mnx (CBOR) formats.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/mna/mna.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <format>
#include <set>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// PATH HELPERS
//=============================================================================================================

/** @return @p path as a std::filesystem path. */
static std::filesystem::path fsPath(const std::string& path)
{
    return path_from_utf8(path);
}

/**
 * @return @p name inside the directory @p dir, joined with '/'; @p name itself if it is absolute.
 */
static std::string dirFilePath(std::string dir, const std::string& name)
{
    if (fsPath(name).is_absolute())
        return name;
    if (dir.empty())
        dir = ".";
    else if (dir.size() > 1 && dir.ends_with('/'))
        dir.pop_back();
    if (name.empty())
        return dir;
    return dir.ends_with('/') ? dir + name : dir + "/" + name;
}

/** @return The final component of @p path. */
static std::string fileNameOf(const std::string& path)
{
    return utf8_from_path(fsPath(path).filename());
}

/** @return The text after the last '.' of the file name of @p path, empty if there is none. */
static std::string suffixOf(const std::string& path)
{
    const std::string name = fileNameOf(path);
    const std::size_t dot = name.rfind('.');
    return dot == std::string::npos ? std::string() : name.substr(dot + 1);
}

/** @return The absolute path of the directory that contains @p path. */
static std::string absoluteDirOf(const std::string& path)
{
    std::error_code error;
    const std::filesystem::path absolute = std::filesystem::absolute(fsPath(path), error);
    return utf8_from_path(absolute.lexically_normal().parent_path());
}

/** @return @p path with "." and ".." resolved lexically, as written; no trailing separator. */
static std::string cleanPath(const std::string& path)
{
    std::string clean = utf8_from_path(fsPath(path).lexically_normal());
    if constexpr (std::filesystem::path::preferred_separator != '/')
        std::ranges::replace(clean, static_cast<char>(std::filesystem::path::preferred_separator), '/');
    if (clean.size() > 1 && clean.ends_with('/'))
        clean.pop_back();
    return clean;
}

/**
 * @return @p path relative to the directory @p dir, both taken absolute (relative ones against the working
 *         directory), cleaned and joined with '/'.
 */
static std::string relativeFilePath(const std::string& dir, const std::string& path)
{
    std::error_code error;
    const std::filesystem::path base = std::filesystem::absolute(fsPath(dir), error).lexically_normal();
    const std::filesystem::path target = std::filesystem::absolute(fsPath(path), error).lexically_normal();
    return cleanPath(utf8_from_path(target.lexically_relative(base)));
}

/** Creates @p dir and its parents. */
static void makePath(const std::string& dir)
{
    std::error_code error;
    std::filesystem::create_directories(fsPath(dir), error);
}

/**
 * @return The non-hidden subdirectories (or files) of @p dir whose names start with @p prefix ignoring case, in
 *         case-insensitive name order.
 */
static StringList entryList(const std::string& dir, bool directories, std::string_view prefix = {})
{
    StringList names;
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(fsPath(dir), error)) {
        const std::string name = utf8_from_path(entry.path().filename());
        if (name.starts_with('.') || !to_lower(name).starts_with(to_lower(prefix)))
            continue;
        std::error_code typeError;
        if (directories ? entry.is_directory(typeError) : entry.is_regular_file(typeError))
            names.push_back(name);
    }
    std::ranges::sort(names, [](const std::string& a, const std::string& b) {
        const std::string lowerA = to_lower(a);
        const std::string lowerB = to_lower(b);
        return lowerA != lowerB ? lowerA < lowerB : a < b;
    });
    return names;
}

/** @return Whether @p path exists. */
static bool pathExists(const std::string& path)
{
    std::error_code error;
    return std::filesystem::exists(fsPath(path), error);
}

//=============================================================================================================
// BIDS HELPERS
//=============================================================================================================

/**
 * Map a ProjectFileRole to a BIDS-like subdirectory.
 */
static std::string bidsSubdirForRole(ProjectFileRole role)
{
    switch (role) {
        case ProjectFileRole::Surface:
        case ProjectFileRole::Annotation:
            return "anat";
        case ProjectFileRole::Bem:
        case ProjectFileRole::SourceSpace:
            return "bem";
        case ProjectFileRole::Digitizer:
        case ProjectFileRole::Transform:
        case ProjectFileRole::Evoked:
            return "meg";
        case ProjectFileRole::SourceEstimate:
            return "source";
        default:
            return "other";
    }
}

/**
 * Build a BIDS-like relative path: sub-<subj>/ses-<sess>/<modality>/<filename>
 */
static std::string bidsBuildRelPath(const std::string& subjId, const std::string& sessId,
                                    ProjectFileRole role, const std::string& fileName)
{
    return "sub-" + subjId + "/ses-" + sessId + "/" + bidsSubdirForRole(role) + "/" + fileNameOf(fileName);
}

/**
 * Guess ProjectFileRole from a file name.
 */
static ProjectFileRole guessRoleFromFileName(const std::string& fileName)
{
    const std::string fn = to_lower(fileName);

    // Surface files
    if (fn.ends_with(".pial") || fn.ends_with(".inflated") || fn.ends_with(".white") || fn.ends_with(".orig") || fn.ends_with(".sphere"))
        return ProjectFileRole::Surface;

    // Annotations
    if (fn.ends_with(".annot"))
        return ProjectFileRole::Annotation;

    // Source estimates
    if (fn.ends_with(".stc") || fn.ends_with(".w"))
        return ProjectFileRole::SourceEstimate;

    // FIFF-based files — use name heuristics
    if (fn.contains("-bem") || fn.contains("_bem"))
        return ProjectFileRole::Bem;
    if (fn.contains("-src") || fn.contains("_src") || fn.contains("-oct-"))
        return ProjectFileRole::SourceSpace;
    if (fn.contains("-trans") || fn.contains("_trans") || fn.contains("all-trans"))
        return ProjectFileRole::Transform;
    if (fn.contains("-ave") || fn.contains("_ave"))
        return ProjectFileRole::Evoked;
    if (fn.contains("-fwd") || fn.contains("_fwd"))
        return ProjectFileRole::Forward;
    if (fn.contains("-inv") || fn.contains("_inv"))
        return ProjectFileRole::Inverse;
    if (fn.contains("-cov") || fn.contains("_cov"))
        return ProjectFileRole::Covariance;
    if (fn.contains("_raw") || fn.contains("-raw"))
        return ProjectFileRole::Raw;
    if (fn.contains("_dig") || fn.contains("digitizer"))
        return ProjectFileRole::Digitizer;

    return ProjectFileRole::Custom;
}

/**
 * Infer BIDS modality directory from a subdirectory name.
 */
static ProjectFileRole guessRoleFromBidsDir(const std::string& dirName)
{
    if (dirName == "anat")
        return ProjectFileRole::Surface; // default; file name will disambiguate
    if (dirName == "bem")
        return ProjectFileRole::Bem;
    if (dirName == "meg" || dirName == "eeg")
        return ProjectFileRole::Raw;
    if (dirName == "source")
        return ProjectFileRole::SourceEstimate;
    return ProjectFileRole::Custom;
}

//=============================================================================================================
// COMMAND: extract
//=============================================================================================================

/** @return The project at @p path, or nothing after reporting why it cannot be read. */
static std::optional<Project> readProject(const std::string& path)
{
    Expected<Project> project = MnaFile::read(fsPath(path));
    if (!project) {
        Log::critical("failed to read project: {}", project.error().what());
        return std::nullopt;
    }
    return std::move(*project);
}

struct ConversionSummary
{
    int subjects = 0;
    int recordings = 0;
    int references = 0;
    int embedded = 0;
    int extracted = 0;
    int skipped = 0;
    int failed = 0;
    int dropped = 0;
};

/** Writes @p project to @p path and reports the outcome; returns the exit code. */
static int writeProject(const Project& project, const std::string& path, const std::string& done, ConversionSummary& summary)
{
    if (const Expected<void> written = MnaFile::write(project, fsPath(path)); !written) {
        Log::critical("failed to write {}", written.error().what());
        return 1;
    }
    summary.subjects = static_cast<int>(project.subjects.size());
    for (const auto& subject : project.subjects) {
        for (const auto& session : subject.sessions) {
            for (const auto& recording : session.recordings) {
                ++summary.recordings;
                for (const auto& file : recording.files) {
                    ++summary.references;
                    if (file.embedded)
                        ++summary.embedded;
                }
            }
        }
    }
    Log::info("{}", done);
    return 0;
}

static UtcTime now()
{
    return std::chrono::time_point_cast<std::chrono::milliseconds>(std::chrono::system_clock::now());
}

// Only write project entries below the selected output directory, including through existing links.
static bool inside_output(const std::filesystem::path& directory, const std::filesystem::path& file)
{
    std::error_code error;
    const auto root = std::filesystem::weakly_canonical(directory, error);
    if (error || root.empty())
        return false;
    const auto target = std::filesystem::weakly_canonical(file, error);
    if (error)
        return false;
    const auto rel = target.lexically_relative(root);
    return !rel.empty() && rel != "." && *rel.begin() != "..";
}

static int cmdExtract(const std::string& inputPath, const std::string& outputDir, ConversionSummary& summary)
{
    std::optional<Project> read = readProject(inputPath);
    if (!read || read->subjects.empty()) {
        Log::critical("empty project: {}", inputPath);
        return 1;
    }
    Project& proj = *read;
    auto& extracted = summary.extracted;
    auto& skipped = summary.skipped;
    const std::string sidecarPath = dirFilePath(outputDir, "project.mna");
    makePath(outputDir);
    std::error_code fileError;
    if (!inside_output(fsPath(outputDir), fsPath(sidecarPath)) ||
        std::filesystem::equivalent(fsPath(inputPath), fsPath(sidecarPath), fileError))
        return 1;
    std::set<std::string> destinations{cleanPath(sidecarPath)};
    for (auto& subj : proj.subjects) {
        for (auto& sess : subj.sessions) {
            for (auto& rec : sess.recordings) {
                for (auto& ref : rec.files) {
                    // Build BIDS output path
                    const std::string& refPath = ref.path;
                    std::string relPath = refPath;
                    if (relPath.empty())
                        relPath = bidsBuildRelPath(subj.id, sess.id, ref.role, "file_" + std::to_string(extracted));

                    const std::string fullPath = dirFilePath(outputDir, relPath);
                    if (fsPath(relPath).has_root_path() || !inside_output(fsPath(outputDir), fsPath(fullPath)) ||
                        !destinations.insert(cleanPath(fullPath)).second ||
                        std::filesystem::equivalent(fsPath(inputPath), fsPath(fullPath), fileError)) {
                        Log::critical("Failed: {} (copy error). Choose a unique path inside the extraction directory.", relPath);
                        ++summary.failed;
                        continue;
                    }

                    if (ref.embedded && !ref.data.empty()) {
                        makePath(absoluteDirOf(fullPath));
                        if (write_file_bytes(fsPath(fullPath), ref.data)) {
                            ref.path = relPath;
                            Log::info("  extracted: {}", relPath);
                            ++extracted;
                        } else {
                            Log::critical("Failed: {}", relPath);
                            ++summary.failed;
                        }
                    } else if (!ref.embedded) {
                        // Copy from source location relative to the project file
                        const std::string srcDir = absoluteDirOf(inputPath);
                        // Resolve ".." lexically, as written; the OS would follow symlinks out of the project folder
                        const std::string srcPath = cleanPath(dirFilePath(srcDir, refPath));
                        if (pathExists(srcPath)) {
                            makePath(absoluteDirOf(fullPath));
                            std::error_code copyError;
                            if (std::filesystem::copy_file(fsPath(srcPath), fsPath(fullPath), copyError)) {
                                Log::info("  copied:    {}", relPath);
                                ++extracted;
                            } else {
                                Log::critical("Failed: {} (copy error)", relPath);
                                ++summary.failed;
                            }
                        } else {
                            Log::warning("Skipped: {} (source not found)", refPath);
                            ++skipped;
                        }
                    } else {
                        Log::warning("Skipped: {} (empty embedded data)", refPath);
                        ++skipped;
                    }
                }
            }
        }
    }

    // Write a sidecar .mna with non-embedded references pointing into BIDS tree
    for (Subject& subj : proj.subjects) {
        for (Session& sess : subj.sessions) {
            for (Recording& rec : sess.recordings) {
                for (ProjectFileRef& ref : rec.files) {
                    ref.embedded = false;
                    ref.data.clear();
                }
            }
        }
    }
    proj.modified = now();
    if (writeProject(proj, sidecarPath, "  Sidecar written: " + sidecarPath, summary) != 0) {
        return 1;
    }

    Log::info("  Done. Extracted: {}  Skipped: {}  Failed: {}", extracted, skipped, summary.failed);
    return summary.failed == 0 ? 0 : 1;
}

//=============================================================================================================
// COMMAND: pack
//=============================================================================================================

static int cmdPack(const std::string& inputDir, const std::string& outputPath, bool embed, ConversionSummary& summary)
{
    // Check if there's an existing project.mna sidecar to use as template
    const std::string sidecarPath = dirFilePath(inputDir, "project.mna");
    Project proj;

    if (pathExists(sidecarPath)) {
        std::optional<Project> sidecar = readProject(sidecarPath);
        if (!sidecar) {
            return 1;
        }
        proj = std::move(*sidecar);
        Log::info("  Using existing sidecar: {}", sidecarPath);

        if (!embed) {
            for (auto& subject : proj.subjects) {
                for (auto& session : subject.sessions) {
                    for (auto& recording : session.recordings) {
                        for (auto& ref : recording.files) {
                            if (ref.embedded) {
                                ref.embedded = false;
                                ref.data.clear();
                                ++summary.dropped;
                            }
                        }
                    }
                }
            }
        } else {
            // Read file data into each ref
            for (Subject& subj : proj.subjects) {
                for (Session& sess : subj.sessions) {
                    for (Recording& rec : sess.recordings) {
                        for (ProjectFileRef& ref : rec.files) {
                            const std::string filePath = dirFilePath(inputDir, ref.path);
                            if (!ref.embedded && !ref.embed(fsPath(filePath))) {
                                ++summary.skipped;
                                Log::warning("cannot read {}", filePath);
                            }
                        }
                    }
                }
            }
        }
    } else {
        // Scan the directory for BIDS structure: sub-*/ses-*/<modality>/*
        Log::info("  Scanning BIDS directory: {}", inputDir);

        proj.name = "BIDS Import";
        proj.description = "Imported from BIDS directory";

        // Find sub-* directories
        const std::string& rootDir = inputDir;
        StringList subDirs = entryList(rootDir, true, "sub-");

        if (subDirs.empty()) {
            // Flat structure — treat all files as belonging to one subject
            subDirs.push_back(".");
        }

        for (const std::string& subDirName : subDirs) {
            Subject subj;
            subj.id = subDirName.starts_with("sub-") ? subDirName.substr(4) : subDirName;

            const std::string subDir = dirFilePath(rootDir, subDirName);
            StringList sesDirs = entryList(subDir, true, "ses-");
            if (sesDirs.empty())
                sesDirs.push_back(".");

            for (const std::string& sesDirName : sesDirs) {
                Session sess;
                sess.id = sesDirName.starts_with("ses-") ? sesDirName.substr(4) : std::string("01");

                Recording rec;
                rec.id = "recording-01";

                const std::string sesDir = dirFilePath(subDir, sesDirName);
                // Iterate modality dirs: anat, meg, bem, source, etc.
                StringList modDirs = entryList(sesDir, true);
                if (modDirs.empty())
                    modDirs.push_back(".");

                for (const std::string& modDirName : modDirs) {
                    const std::string modDir = dirFilePath(sesDir, modDirName);
                    ProjectFileRole defaultRole = guessRoleFromBidsDir(modDirName);

                    const StringList files = entryList(modDir, false);
                    for (const std::string& fileName : files) {
                        ProjectFileRef ref;
                        // Prefer file-name heuristic; fall back to directory-based guess
                        ref.role = guessRoleFromFileName(fileName);
                        if (ref.role == ProjectFileRole::Custom && defaultRole != ProjectFileRole::Custom)
                            ref.role = defaultRole;

                        const std::string absPath = dirFilePath(modDir, fileName);
                        ref.path = relativeFilePath(rootDir, absPath);
                        ref.format = suffixOf(fileName);

                        if (embed) {
                            if (!ref.embed(fsPath(absPath))) {
                                ++summary.skipped;
                                Log::warning("cannot read {}", absPath);
                            }
                        } else {
                            ref.embedded = false;
                            std::error_code sizeError;
                            const std::uintmax_t size = std::filesystem::file_size(fsPath(absPath), sizeError);
                            ref.size_bytes = sizeError ? 0 : static_cast<decltype(ref.size_bytes)>(size);
                        }

                        Log::info("  + {}  {}", to_string(ref.role), ref.path);
                        rec.files.push_back(std::move(ref));
                    }
                }

                if (!rec.files.empty()) {
                    sess.recordings.push_back(std::move(rec));
                }
                if (!sess.recordings.empty()) {
                    subj.sessions.push_back(std::move(sess));
                }
            }

            if (!subj.sessions.empty()) {
                proj.subjects.push_back(std::move(subj));
            }
        }
    }

    proj.modified = now();
    return writeProject(proj, outputPath, "  Written: " + outputPath, summary);
}

//=============================================================================================================
// COMMAND: convert
//=============================================================================================================

static int cmdConvert(const std::string& inputPath, const std::string& outputPath, ConversionSummary& summary)
{
    std::optional<Project> read = readProject(inputPath);
    if (!read) {
        return 1;
    }
    Project& proj = *read;

    const std::string outSuffix = to_lower(suffixOf(outputPath));
    const std::string inSuffix = to_lower(suffixOf(inputPath));

    // When converting .mna → .mnx, embed file data automatically
    if (outSuffix == "mnx" && inSuffix == "mna") {
        const std::string projDir = absoluteDirOf(inputPath);
        for (Subject& subj : proj.subjects) {
            for (Session& sess : subj.sessions) {
                for (Recording& rec : sess.recordings) {
                    for (ProjectFileRef& ref : rec.files) {
                        if (!ref.embedded) {
                            const std::string filePath = cleanPath(dirFilePath(projDir, ref.path));
                            if (ref.embed(fsPath(filePath))) {
                                const auto relative = fsPath(ref.path).lexically_normal();
                                ref.path = relative.has_root_path() || relative.empty() || *relative.begin() == ".." ? fileNameOf(filePath) : cleanPath(ref.path);
                                Log::info("  embedded: {}", filePath);
                            } else {
                                ++summary.skipped;
                                Log::warning("cannot read {}, keeping as reference", filePath);
                            }
                        }
                    }
                }
            }
        }
    }

    // When converting .mnx → .mna, strip embedded data (files must be extracted first)
    if (outSuffix == "mna" && inSuffix == "mnx") {
        Log::info("  Note: embedded data will be dropped. Use 'extract' first to write files to disk.");
        for (Subject& subj : proj.subjects) {
            for (Session& sess : subj.sessions) {
                for (Recording& rec : sess.recordings) {
                    for (ProjectFileRef& ref : rec.files) {
                        if (ref.embedded)
                            ++summary.dropped;
                        ref.embedded = false;
                        ref.data.clear();
                    }
                }
            }
        }
    }

    proj.modified = now();
    return writeProject(proj, outputPath, "  Converted: " + inputPath + " -> " + outputPath, summary);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

/** @return The command line as --describe-json describes it. */
static CommandLineParser described_command_line()
{
    CommandLineParser parser("Converts between MNA/MNX projects and BIDS directories: extract a project's files into a BIDS tree, pack a "
                             "BIDS tree into a project, or convert between MNA (JSON) and MNX (CBOR).");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"embed"}, "(pack) Embed file data into the output (default for .mnx).", {}, {}});
    parser.add_option({{"no-embed"}, "(pack) Store file references only (default for .mna).", {}, {}});
    parser.add_positional_argument("command", "extract, pack or convert.", CommandLineValueInfo{.type = CommandLineType::String, .choices = {"extract", "pack", "convert"}, .required = true});
    parser.add_positional_argument("input", "The project (extract, convert) or the BIDS directory (pack).", CommandLineValueInfo::input_file(true));
    parser.add_positional_argument("output", "The BIDS directory (extract) or the project (pack, convert).", CommandLineValueInfo::output_file(true));
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"command", JSONObject{{"type", "string"}}}, {"file", JSONObject{{"type", "string"}}}, {"subjects", JSONObject{{"type", "integer"}}}, {"recordings", JSONObject{{"type", "integer"}}}, {"references", JSONObject{{"type", "integer"}}}, {"embedded", JSONObject{{"type", "integer"}}}, {"extracted", JSONObject{{"type", "integer"}}}, {"skipped", JSONObject{{"type", "integer"}}}, {"dropped", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"command", "file", "subjects", "recordings", "references", "embedded", "extracted", "skipped", "dropped"}}});
    parser.set_effects({"write_file"});
    return parser;
}

int main(int argc, char* argv[])
{
    CommandLineParser parser = described_command_line();
    if (argc <= 1) {
        std::print(stderr, "{}", parser.help_text("mne_mna_bids_converter"));
        return 1;
    }
    parser.process(argc, argv, "mne_mna_bids_converter", MNE_CPP_VERSION);
    const auto& args = parser.positional_arguments();
    if (args.size() != 3)
        return parser.fail("usage", "Supply one command (extract, pack or convert), an input and an output path.");
    const auto& command = args[0];
    const auto& input = args[1];
    const auto& output = args[2];
    const bool forceEmbed = parser.is_set("embed"), forceNoEmbed = parser.is_set("no-embed");
    if ((forceEmbed && forceNoEmbed) || (command != "pack" && (forceEmbed || forceNoEmbed)))
        return parser.fail("usage", "Use either --embed or --no-embed, only with pack.");
    std::error_code fileError;
    const auto destination = command == "extract" ? dirFilePath(output, "project.mna") : output;
    if (std::filesystem::equivalent(fsPath(input), fsPath(destination), fileError))
        return parser.fail("usage", "Choose an output path distinct from the original project.");
    ConversionSummary summary;
    int status;
    if (command == "extract") {
        status = cmdExtract(input, output, summary);
    } else if (command == "pack") {
        if (!std::filesystem::is_directory(fsPath(input), fileError))
            return parser.fail("not_found", std::format("Cannot open BIDS directory: {}", input));
        if (std::filesystem::equivalent(fsPath(output), fsPath(dirFilePath(input, "project.mna")), fileError))
            return parser.fail("usage", "Choose a path distinct from the existing project.mna sidecar.");
        const bool embed = forceEmbed || (!forceNoEmbed && to_lower(output).ends_with(".mnx"));
        status = cmdPack(input, output, embed, summary);
    } else if (command == "convert") {
        status = cmdConvert(input, output, summary);
    } else {
        return parser.fail("usage", std::format("Unknown command '{}'. Use extract, pack or convert.", command));
    }
    if (summary.failed != 0)
        return parser.fail("io", std::format("Extracted {} files, skipped {}, failed to write {} in {}.", summary.extracted, summary.skipped, summary.failed, output));
    if (status != 0)
        return parser.fail("io", std::format("Cannot {} {} to {}. Check the source and output paths.", command, input, output));
    parser.print_result(JSONObject{{"command", command}, {"file", destination}, {"subjects", summary.subjects}, {"recordings", summary.recordings}, {"references", summary.references}, {"embedded", summary.embedded}, {"extracted", summary.extracted}, {"skipped", summary.skipped}, {"dropped", summary.dropped}});
    return 0;
}
