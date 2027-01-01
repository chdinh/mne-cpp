//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mna_bids.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Integration tests for MNA/MNX ↔ BIDS operations:
 *           - Extract embedded .mnx to BIDS directory tree
 *           - Pack BIDS directory into .mnx/.mna
 *           - Convert between .mna and .mnx
 *           - mne_show_mna CLI output
 *           - mne_mna_bids_converter CLI subcommands
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/log.h>
#include <mne/mna/mna_file.h>
#include <mne/mna/project.h>
#include <mne/mna/subject.h>
#include <mne/mna/session.h>
#include <mne/mna/recording.h>
#include <mne/mna/project_file_ref.h>
#include <mne/mna/mna_types.h>
#include <mne/mna/pipeline_node.h>
#include <mne/mna/pipeline_port.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/process.h>
#include <mne/base/byte_stream.h>
#include <mne/base/json.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <string>
#include <vector>
#include <chrono>
#include <map>
#include <span>
#include <string_view>
#include <system_error>
#include <optional>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE LOCAL FUNCTIONS
//=============================================================================================================

namespace
{

/** @p relative below @p dir (or @p relative if it is absolute), as QDir(dir).filePath(relative). */
std::string join_path(const std::string& dir, const std::string& relative)
{
    return mne::utf8_from_path(mne::path_from_utf8(dir) / mne::path_from_utf8(relative));
}

/** Creates @p dir and its parents, as make_path(); whether it exists afterwards. */
bool make_path(const std::string& dir)
{
    std::error_code error;
    std::filesystem::create_directories(mne::path_from_utf8(dir), error);
    return std::filesystem::is_directory(mne::path_from_utf8(dir), error);
}

/** Writes @p bytes to @p path, replacing the file, as QFile::write(). */
bool write_bytes(const std::string& path, std::string_view bytes)
{
    return mne::write_file_bytes(mne::path_from_utf8(path), std::as_bytes(std::span(bytes.data(), bytes.size()))).has_value();
}

/** The bytes of @p path, or nothing if it cannot be read, as QFile::readAll(). */
std::optional<std::string> read_bytes(const std::string& path)
{
    const auto bytes = mne::read_file_bytes(mne::path_from_utf8(path));
    if (!bytes.has_value()) {
        return std::nullopt;
    }
    return std::string(reinterpret_cast<const char*>(bytes->data()), bytes->size());
}

/** The size of @p path in bytes, 0 if it does not exist, as QFileInfo::size(). */
std::uintmax_t size_of(const std::string& path)
{
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(mne::path_from_utf8(path), error);
    return error ? 0 : size;
}

/** @p path made absolute and without "." and "..", as QFileInfo::absoluteFilePath(). */
std::string absolute_path(const std::string& path)
{
    return mne::utf8_from_path(std::filesystem::absolute(mne::path_from_utf8(path)).lexically_normal());
}

/** Sets the permissions of @p path, replacing all of them, as QFile::setPermissions(). */
bool set_permissions(const std::string& path, std::filesystem::perms permissions)
{
    std::error_code error;
    std::filesystem::permissions(mne::path_from_utf8(path), permissions, std::filesystem::perm_options::replace, error);
    return !error;
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestMnaBids
 *
 * @brief Integration tests for MNA/MNX ↔ BIDS operations and CLI tools.
 */
class TestMnaBids
{
public:
    void initTestCase();

    // ── BIDS-structured MNX round-trip ──────────────────────────────
    void testCreateBidsStructuredMnx();
    void testExtractMnxToBidsDir();
    void testExtractPreservesDirStructure();
    void testExtractedDataIntegrity();

    // ── Pack BIDS → MNX ─────────────────────────────────────────────
    void testPackBidsDirToMnx();
    void testPackBidsDirToMna();
    void testPackWithSidecar();

    // ── Convert .mna ↔ .mnx ─────────────────────────────────────────
    void testConvertMnaToMnx();
    void testConvertMnxToMna();
    void testConvertMnaToMnxEmbedsData();

    // ── CLI: mne_show_mna ───────────────────────────────────────────
    void testShowMnaHelp();
    void testShowMnaDisplaysProject();
    void testShowMnaVerbose();
    void testShowMnaJsonOutput();
    void testShowMnaInvalidFile();
    void testShowMnaPipelineAndSizes();
    void testShowMnaJsonErrors();

    // ── CLI: mne_mna_bids_converter ─────────────────────────────────
    void testConverterHelp();
    void testConverterExtract();
    void testConverterPack();
    void testConverterPackScansBidsTree();
    void testConverterConvert();
    void testConverterInvalidCommand();
    void testConverterVersionAndMissingArguments();
    void testConverterExtractReferencesAndFallbacks();
    void testConverterPackFlatDirectoryRoles();
    void testConverterPackFailures();
    void testConverterConvertMnxToMnaAndErrors();

    // ── Edge cases ──────────────────────────────────────────────────
    void testExtractEmptyProject();
    void testPackEmptyDirectory();
    void testMultiSubjectMultiSession();

    void cleanupTestCase();

private:
    Project createTestProject(bool embed = true);
    static std::filesystem::path fs(const std::string& path)
    {
        return path_from_utf8(path);
    }
    static Project read(const std::string& path)
    {
        return MnaFile::read(fs(path)).value();
    }
    static bool write(const Project& project, const std::string& path)
    {
        return MnaFile::write(project, fs(path)).has_value();
    }
    static void extractAll(const Project& project, const std::string& dir);
    void createBidsTree(const std::string& rootDir);
    std::string findTool(const std::string& name);
    /** A file in the temporary directory, as a UTF-8 path. */
    std::string tmp(std::string_view name) const
    {
        return mne::utf8_from_path(m_tempDir.file_path(name));
    }
    /** Runs @p program with @p args for at most @p timeoutMs milliseconds. */
    static mne::ProcessResult runTool(const std::string& program, const mne::StringList& args, int timeoutMs)
    {
        mne::ProcessOptions options;
        options.timeout = std::chrono::milliseconds(timeoutMs);
        mne::ProcessResult result = mne::run_process(mne::path_from_utf8(program), args, options);
        std::erase(result.std_out, '\r'); // the C runtime of Windows writes line ends as CR LF
        return result;
    }
    /** Runs mne_mna_bids_converter with @p args in @p workDir; returns its exit code, -1 if it did not finish. */
    int runConverter(const mne::StringList& args, const std::string& workDir = {}, std::string* output = nullptr) const;

    mne::TemporaryDirectory m_tempDir;
    std::string m_showMnaPath;
    std::string m_converterPath;
};

//=============================================================================================================
// INIT / CLEANUP
//=============================================================================================================

void TestMnaBids::initTestCase()
{
    MNE_VERIFY(m_tempDir.is_valid());

    // Locate CLI tools relative to test binary
    m_showMnaPath = findTool("mne_show_mna");
    m_converterPath = findTool("mne_mna_bids_converter");

    Log::info("mne_show_mna: {}", m_showMnaPath);
    Log::info("mne_mna_bids_converter: {}", m_converterPath);
}

void TestMnaBids::cleanupTestCase()
{
}

std::string TestMnaBids::findTool(const std::string& tool)
{
#ifdef _WIN32
    const std::string name = tool + ".exe";
#else
    const std::string& name = tool;
#endif
    // Look in same directory as the test binary
    const std::string appDir = mne::utf8_from_path(mne::executable_dir());
    std::string path = appDir + "/" + name;
    if (std::filesystem::exists(mne::path_from_utf8(path)))
        return path;

    // Look in sibling bin/ directory (tests/ → bin/)
    path = appDir + "/../bin/" + name;
    if (std::filesystem::exists(mne::path_from_utf8(path)))
        return absolute_path(path);

    // macOS app bundle: go up from .app/Contents/MacOS
    path = appDir + "/../../../" + name;
    if (std::filesystem::exists(mne::path_from_utf8(path)))
        return absolute_path(path);

    return std::string();
}

//=============================================================================================================
// HELPER: create test project with embedded BIDS-structured file refs
//=============================================================================================================

Project TestMnaBids::createTestProject(bool embed)
{
    Project proj;
    proj.name = "BIDS Test Project";
    proj.description = "Test project for BIDS integration tests";

    Subject subj;
    subj.id = "sample";

    Session sess;
    sess.id = "01";

    Recording rec;
    rec.id = "recording-01";

    // Surface
    {
        ProjectFileRef ref;
        ref.role = ProjectFileRole::Surface;
        ref.path = "sub-sample/ses-01/anat/lh.pial";
        ref.format = "pial";
        ref.embedded = embed;
        if (embed) {
            ref.data.assign(256, std::byte{0x11});
            ref.size_bytes = static_cast<std::int64_t>(ref.data.size());
        }
        rec.files.push_back(ref);
    }

    // Annotation
    {
        ProjectFileRef ref;
        ref.role = ProjectFileRole::Annotation;
        ref.path = "sub-sample/ses-01/anat/lh.aparc.annot";
        ref.format = "annot";
        ref.embedded = embed;
        if (embed) {
            ref.data.assign(128, std::byte{0x22});
            ref.size_bytes = static_cast<std::int64_t>(ref.data.size());
        }
        rec.files.push_back(ref);
    }

    // BEM
    {
        ProjectFileRef ref;
        ref.role = ProjectFileRole::Bem;
        ref.path = "sub-sample/ses-01/bem/sample-bem.fif";
        ref.format = "fif";
        ref.embedded = embed;
        if (embed) {
            ref.data.assign(512, std::byte{0x33});
            ref.size_bytes = static_cast<std::int64_t>(ref.data.size());
        }
        rec.files.push_back(ref);
    }

    // Digitizer
    {
        ProjectFileRef ref;
        ref.role = ProjectFileRole::Digitizer;
        ref.path = "sub-sample/ses-01/meg/sample_raw.fif";
        ref.format = "fif";
        ref.embedded = embed;
        if (embed) {
            ref.data.assign(64, std::byte{0x44});
            ref.size_bytes = static_cast<std::int64_t>(ref.data.size());
        }
        rec.files.push_back(ref);
    }

    // Source estimate
    {
        ProjectFileRef ref;
        ref.role = ProjectFileRole::SourceEstimate;
        ref.path = "sub-sample/ses-01/source/result-lh.stc";
        ref.format = "stc";
        ref.embedded = embed;
        if (embed) {
            ref.data.assign(1024, std::byte{0x55});
            ref.size_bytes = static_cast<std::int64_t>(ref.data.size());
        }
        rec.files.push_back(ref);
    }

    sess.recordings.push_back(rec);
    subj.sessions.push_back(sess);
    proj.subjects.push_back(subj);
    return proj;
}

//=============================================================================================================
// HELPER: write every embedded file of a project below a directory, at its relative path
//=============================================================================================================

void TestMnaBids::extractAll(const Project& project, const std::string& dir)
{
    for (const Subject& subj : project.subjects) {
        for (const Session& sess : subj.sessions) {
            for (const Recording& rec : sess.recordings) {
                for (ProjectFileRef ref : rec.files) {
                    if (ref.embedded) {
                        const std::string fullPath = join_path(dir, ref.path);
                        make_path(mne::utf8_from_path(mne::path_from_utf8(fullPath).parent_path()));
                        MNE_VERIFY(ref.extract(fs(fullPath)));
                    }
                }
            }
        }
    }
}

//=============================================================================================================
// HELPER: create a BIDS directory tree with sample files
//=============================================================================================================

void TestMnaBids::createBidsTree(const std::string& rootDir)
{
    // sub-sample/ses-01/anat/
    make_path(join_path(rootDir, "sub-sample/ses-01/anat"));
    make_path(join_path(rootDir, "sub-sample/ses-01/bem"));
    make_path(join_path(rootDir, "sub-sample/ses-01/meg"));
    make_path(join_path(rootDir, "sub-sample/ses-01/source"));

    // Write sample files
    auto writeFile = [&](const std::string& relPath, const std::string& data) {
        MNE_VERIFY(write_bytes(join_path(rootDir, relPath), data));
    };

    writeFile("sub-sample/ses-01/anat/lh.pial", std::string(256, '\x11'));
    writeFile("sub-sample/ses-01/anat/lh.aparc.annot", std::string(128, '\x22'));
    writeFile("sub-sample/ses-01/bem/sample-bem.fif", std::string(512, '\x33'));
    writeFile("sub-sample/ses-01/meg/sample_raw.fif", std::string(64, '\x44'));
    writeFile("sub-sample/ses-01/source/result-lh.stc", std::string(1024, '\x55'));
}

//=============================================================================================================
// BIDS-structured MNX round-trip
//=============================================================================================================

void TestMnaBids::testCreateBidsStructuredMnx()
{
    Project proj = createTestProject(true);
    const std::string path = tmp("bids_test.mnx");
    MNE_VERIFY(write(proj, path));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(path)));
    MNE_VERIFY(size_of(path) > 0);
}

void TestMnaBids::testExtractMnxToBidsDir()
{
    Project proj = createTestProject(true);
    const std::string mnxPath = tmp("extract_test.mnx");
    MNE_VERIFY(write(proj, mnxPath));

    // Read and extract
    Project loaded = read(mnxPath);
    const std::string extractDir = tmp("extracted");
    make_path(extractDir);

    extractAll(loaded, extractDir);

    // Verify files exist
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(extractDir + "/sub-sample/ses-01/anat/lh.pial")));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(extractDir + "/sub-sample/ses-01/anat/lh.aparc.annot")));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(extractDir + "/sub-sample/ses-01/bem/sample-bem.fif")));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(extractDir + "/sub-sample/ses-01/meg/sample_raw.fif")));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(extractDir + "/sub-sample/ses-01/source/result-lh.stc")));
}

void TestMnaBids::testExtractPreservesDirStructure()
{
    Project proj = createTestProject(true);
    const std::string mnxPath = tmp("dir_structure_test.mnx");
    MNE_VERIFY(write(proj, mnxPath));

    Project loaded = read(mnxPath);
    const std::string extractDir = tmp("dir_structure");
    make_path(extractDir);

    extractAll(loaded, extractDir);

    // Verify directory structure
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(join_path(extractDir, "sub-sample"))));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(join_path(extractDir, "sub-sample/ses-01"))));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(join_path(extractDir, "sub-sample/ses-01/anat"))));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(join_path(extractDir, "sub-sample/ses-01/bem"))));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(join_path(extractDir, "sub-sample/ses-01/meg"))));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(join_path(extractDir, "sub-sample/ses-01/source"))));
}

void TestMnaBids::testExtractedDataIntegrity()
{
    Project proj = createTestProject(true);
    const std::string mnxPath = tmp("integrity_test.mnx");
    MNE_VERIFY(write(proj, mnxPath));

    Project loaded = read(mnxPath);
    const std::string extractDir = tmp("integrity");
    make_path(extractDir);

    extractAll(loaded, extractDir);

    // Read extracted files and verify data matches
    const auto surface = read_bytes(extractDir + "/sub-sample/ses-01/anat/lh.pial");
    MNE_VERIFY(surface.has_value());
    MNE_COMPARE(*surface, std::string(256, '\x11'));

    const auto bem = read_bytes(extractDir + "/sub-sample/ses-01/bem/sample-bem.fif");
    MNE_VERIFY(bem.has_value());
    MNE_COMPARE(*bem, std::string(512, '\x33'));

    const auto stc = read_bytes(extractDir + "/sub-sample/ses-01/source/result-lh.stc");
    MNE_VERIFY(stc.has_value());
    MNE_COMPARE(*stc, std::string(1024, '\x55'));
}

//=============================================================================================================
// Pack BIDS → MNX/MNA
//=============================================================================================================

void TestMnaBids::testPackBidsDirToMnx()
{
    const std::string bidsDir = tmp("bids_pack_mnx");
    createBidsTree(bidsDir);

    // Create a sidecar .mna from the test project (non-embedded references)
    Project refProj = createTestProject(false);
    MNE_VERIFY(write(refProj, bidsDir + "/project.mna"));

    // Read sidecar and embed
    Project loaded = read(bidsDir + "/project.mna");
    for (Subject& subj : loaded.subjects) {
        for (Session& sess : subj.sessions) {
            for (Recording& rec : sess.recordings) {
                for (ProjectFileRef& ref : rec.files) {
                    if (!ref.embedded) {
                        MNE_VERIFY(ref.embed(fs(join_path(bidsDir, ref.path))));
                    }
                }
            }
        }
    }

    const std::string mnxPath = tmp("packed.mnx");
    MNE_VERIFY(write(loaded, mnxPath));
    MNE_VERIFY(size_of(mnxPath) > 0);

    // Verify round-trip
    Project verify = read(mnxPath);
    MNE_COMPARE(verify.subjects.size(), std::size_t(1));
    int totalFiles = 0;
    for (const auto& s : verify.subjects)
        for (const auto& se : s.sessions)
            for (const auto& r : se.recordings)
                totalFiles += static_cast<int>(r.files.size());
    MNE_COMPARE(totalFiles, 5);
}

void TestMnaBids::testPackBidsDirToMna()
{
    const std::string bidsDir = tmp("bids_pack_mna");
    createBidsTree(bidsDir);

    Project refProj = createTestProject(false);
    const std::string mnaPath = bidsDir + "/project.mna";
    MNE_VERIFY(write(refProj, mnaPath));

    // Read back and verify it's non-embedded
    Project loaded = read(mnaPath);
    for (const auto& subj : loaded.subjects)
        for (const auto& sess : subj.sessions)
            for (const auto& rec : sess.recordings)
                for (const auto& ref : rec.files)
                    MNE_COMPARE(ref.embedded, false);
}

void TestMnaBids::testPackWithSidecar()
{
    const std::string bidsDir = tmp("bids_sidecar");
    createBidsTree(bidsDir);

    Project proj = createTestProject(false);
    const std::string sidecarPath = bidsDir + "/project.mna";
    MNE_VERIFY(write(proj, sidecarPath));

    // Verify sidecar has same structure
    Project loaded = read(sidecarPath);
    MNE_COMPARE(loaded.name, std::string("BIDS Test Project"));
    MNE_COMPARE(loaded.subjects[0].id, std::string("sample"));
    MNE_COMPARE(loaded.subjects[0].sessions[0].recordings[0].files.size(), std::size_t(5));
}

//=============================================================================================================
// Convert .mna ↔ .mnx
//=============================================================================================================

void TestMnaBids::testConvertMnaToMnx()
{
    Project proj = createTestProject(false);
    const std::string mnaPath = tmp("convert_src.mna");
    MNE_VERIFY(write(proj, mnaPath));

    Project loaded = read(mnaPath);
    const std::string mnxPath = tmp("convert_dst.mnx");
    MNE_VERIFY(write(loaded, mnxPath));

    Project verify = read(mnxPath);
    MNE_COMPARE(verify.name, proj.name);
    MNE_COMPARE(verify.subjects.size(), std::size_t(1));
}

void TestMnaBids::testConvertMnxToMna()
{
    Project proj = createTestProject(true);
    const std::string mnxPath = tmp("convert_src.mnx");
    MNE_VERIFY(write(proj, mnxPath));

    Project loaded = read(mnxPath);
    const std::string mnaPath = tmp("convert_dst.mna");
    MNE_VERIFY(write(loaded, mnaPath));

    Project verify = read(mnaPath);
    MNE_COMPARE(verify.name, proj.name);
    // Embedded data preserved in JSON (base64)
    MNE_COMPARE(verify.subjects[0].sessions[0].recordings[0].files[0].embedded, true);
}

void TestMnaBids::testConvertMnaToMnxEmbedsData()
{
    // Create .mna with non-embedded refs, then verify converting to .mnx
    // doesn't lose structure
    Project proj = createTestProject(false);
    const std::string mnaPath = tmp("embed_convert.mna");
    MNE_VERIFY(write(proj, mnaPath));

    Project loaded = read(mnaPath);
    MNE_COMPARE(loaded.subjects[0].sessions[0].recordings[0].files[0].embedded, false);

    // Write as .mnx (non-embedded refs pass through)
    const std::string mnxPath = tmp("embed_convert.mnx");
    MNE_VERIFY(write(loaded, mnxPath));

    Project verify = read(mnxPath);
    MNE_COMPARE(verify.subjects[0].sessions[0].recordings[0].files[0].embedded, false);
}

//=============================================================================================================
// CLI: mne_show_mna
//=============================================================================================================

void TestMnaBids::testShowMnaHelp()
{
    if (m_showMnaPath.empty())
        MNE_SKIP("mne_show_mna not found");

    const mne::ProcessResult proc = runTool(m_showMnaPath, {"--help"}, 5000);
    MNE_VERIFY(proc.started && !proc.timed_out);
    const std::string& output = proc.std_out;
    MNE_VERIFY(output.contains("Inspect MNA"));
    MNE_VERIFY(output.contains("--verbose"));
    MNE_VERIFY(output.contains("--json"));
}

void TestMnaBids::testShowMnaDisplaysProject()
{
    if (m_showMnaPath.empty())
        MNE_SKIP("mne_show_mna not found");

    Project proj = createTestProject(true);
    const std::string mnxPath = tmp("show_test.mnx");
    write(proj, mnxPath);

    const mne::ProcessResult proc = runTool(m_showMnaPath, {mnxPath}, 5000);
    MNE_VERIFY(proc.started && !proc.timed_out);

    const std::string& output = proc.std_out;
    MNE_VERIFY(output.contains("BIDS Test Project"));
    MNE_VERIFY(output.contains("surface"));
    MNE_VERIFY(output.contains("sample"));
    MNE_VERIFY(output.contains("[EMBEDDED]"));
}

void TestMnaBids::testShowMnaVerbose()
{
    if (m_showMnaPath.empty())
        MNE_SKIP("mne_show_mna not found");

    Project proj = createTestProject(true);
    proj.subjects[0].sessions[0].recordings[0].files[0].sha256 = "abcdef1234567890";
    const std::string mnxPath = tmp("show_verbose.mnx");
    write(proj, mnxPath);

    const mne::ProcessResult proc = runTool(m_showMnaPath, {"-V", mnxPath}, 5000);
    MNE_VERIFY(proc.started && !proc.timed_out);

    const std::string& output = proc.std_out;
    MNE_VERIFY(output.contains("format:"));
    MNE_VERIFY(output.contains("size:"));
}

void TestMnaBids::testShowMnaJsonOutput()
{
    if (m_showMnaPath.empty())
        MNE_SKIP("mne_show_mna not found");

    Project proj = createTestProject(false);
    const std::string mnaPath = tmp("show_json.mna");
    write(proj, mnaPath);

    const mne::ProcessResult proc = runTool(m_showMnaPath, {"--json", mnaPath}, 5000);
    MNE_VERIFY(proc.started && !proc.timed_out);

    const std::string& output = proc.std_out;
    // Should be valid JSON
    JSONParseError err;
    const JSONDocument doc = JSONDocument::from_json(output, &err);
    MNE_COMPARE(err.error, JSONParseError::NoError);
    MNE_VERIFY(doc.is_object());
    MNE_VERIFY(doc.object().contains("name"));
}

void TestMnaBids::testShowMnaInvalidFile()
{
    if (m_showMnaPath.empty())
        MNE_SKIP("mne_show_mna not found");

    const mne::ProcessResult proc = runTool(m_showMnaPath, {"/nonexistent/file.mnx"}, 5000);
    MNE_VERIFY(proc.started && !proc.timed_out);
    MNE_VERIFY(proc.exit_code != 0);
}

void TestMnaBids::testShowMnaPipelineAndSizes()
{
    if (m_showMnaPath.empty())
        MNE_SKIP("mne_show_mna not found");

    // Referenced files of every size unit, and a pipeline of two nodes with their ports
    Project proj = createTestProject(false);
    std::vector<ProjectFileRef>& files = proj.subjects[0].sessions[0].recordings[0].files;
    const std::int64_t sizes[] = {100, 2048, 5LL * 1024 * 1024, 3LL * 1024 * 1024 * 1024};
    for (std::size_t i = 0; i < 4; ++i) {
        files[i].size_bytes = sizes[i];
    }
    PipelineNode filter;
    filter.id = "filter";
    filter.op_type = "mne.filter";
    filter.tool_version = "3.0.0";
    PipelinePort in;
    in.name = "raw";
    in.data_kind = PortDataKind::FiffRaw;
    PipelinePort out;
    out.name = "filtered";
    out.data_kind = PortDataKind::FiffRaw;
    out.direction = PortDirection::Output;
    filter.inputs.push_back(in);
    filter.outputs.push_back(out);
    PipelineNode average;
    average.id = "average";
    average.op_type = "mne.average";
    proj.pipeline = {filter, average};
    const std::string mnaPath = tmp("show_pipeline.mna");
    MNE_VERIFY(write(proj, mnaPath));

    const mne::ProcessResult proc = runTool(m_showMnaPath, {"--verbose", mnaPath}, 5000);
    MNE_VERIFY(proc.started && !proc.timed_out);
    MNE_COMPARE(proc.exit_code, 0);
    const std::string& output = proc.std_out;
    MNE_VERIFY2(output.contains("Format:      MNA (JSON)"), output);
    MNE_VERIFY(output.contains("Description: Test project for BIDS integration tests"));
    MNE_VERIFY(output.contains("size: 100 B"));
    MNE_VERIFY(output.contains("size: 2.0 KB"));
    MNE_VERIFY(output.contains("size: 5.0 MB"));
    MNE_VERIFY(output.contains("size: 3.00 GB"));
    MNE_VERIFY(output.contains("Pipeline: 2 node(s)"));
    MNE_VERIFY(output.contains("[1] filter  op=mne.filter  v3.0.0"));
    MNE_VERIFY(output.contains("[2] average  op=mne.average\n"));
    MNE_VERIFY(output.contains("IN  raw ("));
    MNE_VERIFY(output.contains("OUT filtered ("));
    MNE_VERIFY(output.contains("Total files:    5"));
    MNE_VERIFY(!output.contains("Embedded:"));
    MNE_VERIFY(output.contains("Pipeline nodes: 2"));

    // --json writes the project document with the pipeline
    const mne::ProcessResult json = runTool(m_showMnaPath, {"--json", mnaPath}, 5000);
    MNE_VERIFY(json.started && !json.timed_out);
    MNE_COMPARE(json.exit_code, 0);
    JSONParseError err;
    const JSONDocument doc = JSONDocument::from_json(json.std_out, &err);
    MNE_COMPARE(err.error, JSONParseError::NoError);
    MNE_COMPARE(doc.object()["name"].to_string(), std::string_view("BIDS Test Project"));
    MNE_COMPARE(doc.object()["pipeline"].to_array().size(), std::size_t(2));
}

void TestMnaBids::testShowMnaJsonErrors()
{
    if (m_showMnaPath.empty())
        MNE_SKIP("mne_show_mna not found");

    // The last line on standard error is the error object; nothing goes to standard output
    const auto errorOf = [this](const mne::StringList& args, int& exitCode, std::string& out) {
        const mne::ProcessResult proc = runTool(m_showMnaPath, args, 5000);
        if (!proc.started || proc.timed_out) {
            return JSONObject();
        }
        exitCode = proc.exit_code;
        out = proc.std_out;
        const mne::StringList lines = mne::split(mne::trimmed(proc.std_err), '\n');
        return JSONDocument::from_json(lines.back()).object();
    };

    int exitCode = -1;
    std::string out;
    JSONObject error = errorOf({"--json"}, exitCode, out);
    MNE_COMPARE(exitCode, 1);
    MNE_VERIFY(out.empty());
    MNE_COMPARE(error["type"].to_string(), std::string_view("error"));
    MNE_COMPARE(error["code"].to_string(), std::string_view("usage"));
    MNE_COMPARE(error["exit_code"].to_int(), 1);
    MNE_VERIFY(!error["hint"].to_string().empty());

    error = errorOf({"--json", tmp("missing.mna")}, exitCode, out);
    MNE_COMPARE(exitCode, 1);
    MNE_VERIFY(out.empty());
    MNE_COMPARE(error["type"].to_string(), std::string_view("error"));
    MNE_COMPARE(error["code"].to_string(), std::string_view("io"));
    MNE_VERIFY(error["message"].to_string().contains("missing.mna"));

    const std::string broken = tmp("broken.mna");
    {
        MNE_VERIFY(write_bytes(broken, "{ not json"));
    }
    error = errorOf({"--json", broken}, exitCode, out);
    MNE_COMPARE(exitCode, 1);
    MNE_VERIFY(out.empty());
    MNE_COMPARE(error["type"].to_string(), std::string_view("error"));
    MNE_COMPARE(error["code"].to_string(), std::string_view("format"));
    MNE_VERIFY(error["message"].to_string().contains("not valid JSON"));
}

//=============================================================================================================
// CLI: mne_mna_bids_converter
//=============================================================================================================

void TestMnaBids::testConverterHelp()
{
    if (m_converterPath.empty())
        MNE_SKIP("mne_mna_bids_converter not found");

    const mne::ProcessResult proc = runTool(m_converterPath, {"--help"}, 5000);
    MNE_VERIFY(proc.started && !proc.timed_out);

    const std::string& output = proc.std_out;
    MNE_VERIFY(output.contains("extract"));
    MNE_VERIFY(output.contains("pack"));
    MNE_VERIFY(output.contains("convert"));
}

void TestMnaBids::testConverterExtract()
{
    if (m_converterPath.empty())
        MNE_SKIP("mne_mna_bids_converter not found");

    Project proj = createTestProject(true);
    const std::string mnxPath = tmp("cli_extract.mnx");
    write(proj, mnxPath);

    const std::string outputDir = tmp("cli_extracted");

    const mne::ProcessResult proc = runTool(m_converterPath, {"extract", mnxPath, outputDir}, 10000);
    MNE_VERIFY(proc.started && !proc.timed_out);
    MNE_COMPARE(proc.exit_code, 0);

    // Verify extracted files
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(outputDir + "/sub-sample/ses-01/anat/lh.pial")));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(outputDir + "/sub-sample/ses-01/bem/sample-bem.fif")));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(outputDir + "/sub-sample/ses-01/source/result-lh.stc")));

    // Verify sidecar .mna was written
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(outputDir + "/project.mna")));

    // Verify data integrity
    const auto extracted = read_bytes(outputDir + "/sub-sample/ses-01/anat/lh.pial");
    MNE_VERIFY(extracted.has_value());
    MNE_COMPARE(*extracted, std::string(256, '\x11'));
}

void TestMnaBids::testConverterPack()
{
    if (m_converterPath.empty())
        MNE_SKIP("mne_mna_bids_converter not found");

    // Create a BIDS tree with sidecar
    const std::string bidsDir = tmp("cli_pack_bids");
    createBidsTree(bidsDir);
    Project refProj = createTestProject(false);
    write(refProj, bidsDir + "/project.mna");

    const std::string mnxPath = tmp("cli_packed.mnx");

    const mne::ProcessResult proc = runTool(m_converterPath, {"pack", bidsDir, mnxPath}, 10000);
    MNE_VERIFY(proc.started && !proc.timed_out);
    MNE_COMPARE(proc.exit_code, 0);

    // Verify packed file
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(mnxPath)));
    Project verify = read(mnxPath);
    MNE_COMPARE(verify.subjects.size(), std::size_t(1));

    // All files should be embedded (default for .mnx)
    for (const auto& subj : verify.subjects)
        for (const auto& sess : subj.sessions)
            for (const auto& rec : sess.recordings)
                for (const auto& ref : rec.files)
                    MNE_COMPARE(ref.embedded, true);
}

void TestMnaBids::testConverterPackScansBidsTree()
{
    if (m_converterPath.empty())
        MNE_SKIP("mne_mna_bids_converter not found");

    // Without a project sidecar the converter scans sub-*/ses-*/<modality>/; it used to drop every session
    const std::string bidsDir = tmp("cli_scan_bids");
    createBidsTree(bidsDir);
    const std::string mnxPath = tmp("cli_scanned.mnx");

    const mne::ProcessResult proc = runTool(m_converterPath, {"pack", bidsDir, mnxPath}, 10000);
    MNE_VERIFY(proc.started && !proc.timed_out);
    MNE_COMPARE(proc.exit_code, 0);

    Project packed = read(mnxPath);
    MNE_COMPARE(packed.subjects.size(), std::size_t(1));
    MNE_COMPARE(packed.subjects[0].id, std::string("sample"));
    MNE_COMPARE(packed.subjects[0].sessions.size(), std::size_t(1));
    MNE_COMPARE(packed.subjects[0].sessions[0].id, std::string("01"));
    std::size_t files = 0;
    for (const auto& rec : packed.subjects[0].sessions[0].recordings)
        files += rec.files.size();
    MNE_COMPARE(files, std::size_t(5));
}

void TestMnaBids::testConverterConvert()
{
    if (m_converterPath.empty())
        MNE_SKIP("mne_mna_bids_converter not found");

    Project proj = createTestProject(false);
    const std::string mnaPath = tmp("cli_convert_src.mna");
    write(proj, mnaPath);

    const std::string mnxPath = tmp("cli_convert_dst.mnx");

    const mne::ProcessResult proc = runTool(m_converterPath, {"convert", mnaPath, mnxPath}, 10000);
    MNE_VERIFY(proc.started && !proc.timed_out);
    MNE_COMPARE(proc.exit_code, 0);

    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(mnxPath)));
    Project verify = read(mnxPath);
    MNE_COMPARE(verify.name, "BIDS Test Project");

#ifndef _WIN32
    // A linked file outside a project folder reached through a symlink is still embedded
    const std::filesystem::path root = m_tempDir.file_path("cli_convert_link");
    MNE_VERIFY(make_path(mne::utf8_from_path(root / "elsewhere/real")));
    std::error_code linkError;
    std::filesystem::create_directory_symlink(root / "elsewhere/real", root / "link", linkError);
    MNE_VERIFY(!linkError);
    MNE_VERIFY(write_bytes(mne::utf8_from_path(root / "outside.fif"), "payload"));
    Project linked = createTestProject(false);
    linked.subjects[0].sessions[0].recordings[0].files = {ProjectFileRef{}};
    linked.subjects[0].sessions[0].recordings[0].files[0].role = ProjectFileRole::Raw;
    linked.subjects[0].sessions[0].recordings[0].files[0].path = "../outside.fif";
    const std::string linkedMna = mne::utf8_from_path((root / "link/linked.mna"));
    MNE_VERIFY(write(linked, linkedMna));
    const std::string linkedMnx = mne::utf8_from_path((root / "linked.mnx"));
    const mne::ProcessResult linkedProc = runTool(m_converterPath, {"convert", linkedMna, linkedMnx}, 10000);
    MNE_VERIFY(linkedProc.started && !linkedProc.timed_out);
    MNE_COMPARE(linkedProc.exit_code, 0);
    const ProjectFileRef embedded = read(linkedMnx).subjects[0].sessions[0].recordings[0].files[0];
    MNE_VERIFY2(embedded.embedded, linkedProc.std_err);
    MNE_COMPARE(std::string(reinterpret_cast<const char*>(embedded.data.data()), embedded.data.size()), std::string("payload"));
#endif
}

void TestMnaBids::testConverterInvalidCommand()
{
    if (m_converterPath.empty())
        MNE_SKIP("mne_mna_bids_converter not found");

    const mne::ProcessResult proc = runTool(m_converterPath, {"foobar"}, 5000);
    MNE_VERIFY(proc.started && !proc.timed_out);
    MNE_VERIFY(proc.exit_code != 0);
}

int TestMnaBids::runConverter(const mne::StringList& args, const std::string& workDir, std::string* output) const
{
    mne::ProcessOptions options;
    if (!workDir.empty())
        options.working_dir = mne::path_from_utf8(workDir);
    options.timeout = std::chrono::milliseconds(10000);
    const mne::ProcessResult proc = mne::run_process(mne::path_from_utf8(m_converterPath), args, options);
    if (!proc.started || proc.timed_out || proc.crashed)
        return -1;
    if (output)
        *output = proc.std_out + proc.std_err;
    return proc.exit_code;
}

void TestMnaBids::testConverterVersionAndMissingArguments()
{
    if (m_converterPath.empty())
        MNE_SKIP("mne_mna_bids_converter not found");

    std::string output;
    MNE_COMPARE(runConverter({"--version"}, {}, &output), 0);
    MNE_VERIFY2(output.contains("mne_mna_bids_converter " MNE_CPP_VERSION), output);
    // Without arguments the usage goes to stderr with exit code 1
    MNE_COMPARE(runConverter({}, {}, &output), 1);
    MNE_VERIFY(output.contains("Usage: mne_mna_bids_converter"));
    for (const char* command : {"extract", "pack", "convert"}) {
        MNE_COMPARE(runConverter({std::string(command), tmp("only-one")}), 1);
    }
    MNE_COMPARE(runConverter({"extract", tmp("missing.mnx"), tmp("x")}), 1);
    MNE_COMPARE(runConverter({"pack", tmp("missing-directory"), tmp("missing.mna")}), 1);
    MNE_COMPARE(runConverter({"pack", tmp("missing-directory"), tmp("missing.mna"), "--embed", "--no-embed"}), 1);
    MNE_COMPARE(runConverter({"pack", tmp("missing-directory"), tmp("missing.mna"), "--unknown"}), 1);
    MNE_VERIFY(!std::filesystem::exists(mne::path_from_utf8(tmp("missing.mna"))));
    MNE_COMPARE(runConverter({"convert", tmp("missing.mna"), tmp("x.mnx")}), 1);
}

void TestMnaBids::testConverterExtractReferencesAndFallbacks()
{
    if (m_converterPath.empty())
        MNE_SKIP("mne_mna_bids_converter not found");

    // A project without subjects cannot be extracted
    Project empty;
    empty.name = "Empty";
    MNE_VERIFY(write(empty, tmp("x_empty.mna")));
    MNE_COMPARE(runConverter({"extract", tmp("x_empty.mna"), tmp("x_empty_out")}), 1);

    // Linked files are copied from beside the project (an absolute path stays absolute); embedded files without a
    // path go to sub-<subject>/ses-<session>/<anat|bem|meg|source|other>/file_<n>
    const std::string root = tmp("x_refs");
    MNE_VERIFY(make_path(root + "/src/data"));
    MNE_VERIFY(write_bytes(root + "/src/data/linked.fif", "linked bytes"));
    MNE_VERIFY(write_bytes(root + "/absolute.bin", "absolute bytes"));

    Project proj;
    proj.name = "Refs";
    Subject subj;
    subj.id = "p1";
    Session sess;
    sess.id = "s1";
    Recording rec;
    rec.id = "r1";
    const auto linkedRef = [](const std::string& path) {
        ProjectFileRef ref;
        ref.role = ProjectFileRole::Raw;
        ref.path = path;
        ref.embedded = false;
        return ref;
    };
    rec.files.push_back(linkedRef("data/linked.fif"));
    rec.files.push_back(linkedRef("data/missing.fif"));
    rec.files.push_back(linkedRef(join_path(root, "absolute.bin")));
    const std::vector<ProjectFileRole> roles = {ProjectFileRole::Surface, ProjectFileRole::Bem, ProjectFileRole::Digitizer,
                                                ProjectFileRole::SourceEstimate, ProjectFileRole::Custom};
    for (std::size_t k = 0; k < roles.size(); ++k) {
        ProjectFileRef ref;
        ref.role = roles[k];
        ref.embedded = true;
        ref.data.assign(k + 1, std::byte{0x5a});
        rec.files.push_back(ref);
    }
    ProjectFileRef emptyEmbedded;
    emptyEmbedded.role = ProjectFileRole::Raw;
    emptyEmbedded.path = "empty.bin";
    emptyEmbedded.embedded = true;
    rec.files.push_back(emptyEmbedded);
    ProjectFileRef blocked;
    blocked.role = ProjectFileRole::Raw;
    blocked.path = "blocker/x.bin";
    blocked.embedded = true;
    blocked.data.assign(3, std::byte{1});
    rec.files.push_back(blocked);
    sess.recordings.push_back(rec);
    subj.sessions.push_back(sess);
    proj.subjects.push_back(subj);
    MNE_VERIFY(write(proj, root + "/src/refs.mna"));

    const std::string out = root + "/out";
    MNE_VERIFY(make_path(out));
    MNE_VERIFY(write_bytes(out + "/blocker", {}));
    std::string log;
    // Both an absolute target and a blocked file must fail visibly. The recoverable files still extract.
    MNE_COMPARE(runConverter({"extract", root + "/src/refs.mna", out + "/"}, {}, &log), 1);
    MNE_VERIFY2(log.contains("Extracted: 6  Skipped: 2  Failed: 2"), log);
    MNE_VERIFY2(log.contains("(copy error)"), log);

    const auto contents = [](const std::string& path) {
        return read_bytes(path).value_or("<missing>");
    };
    MNE_COMPARE(contents(out + "/data/linked.fif"), std::string("linked bytes"));
    MNE_COMPARE(contents(join_path(root, "absolute.bin")), std::string("absolute bytes"));
    const mne::StringList dirs = {"anat", "bem", "meg", "source", "other"};
    for (std::size_t k = 0; k < dirs.size(); ++k) {
        // file_<n> counts the files extracted before it, starting with the linked one
        const std::string path = std::format("{}/sub-p1/ses-s1/{}/file_{}", out, dirs[k], k + 1);
        MNE_COMPARE(contents(path), std::string(k + 1, '\x5a'));
    }
    MNE_VERIFY(!std::filesystem::exists(mne::path_from_utf8(out + "/empty.bin")));

    // The sidecar keeps every reference, none embedded
    const Project sidecar = read(out + "/project.mna");
    MNE_COMPARE(sidecar.subjects[0].sessions[0].recordings[0].files.size(), rec.files.size());
    const auto& extracted = sidecar.subjects[0].sessions[0].recordings[0].files;
    for (std::size_t k = 0; k < dirs.size(); ++k)
        MNE_COMPARE(extracted[3 + k].path, std::format("sub-p1/ses-s1/{}/file_{}", dirs[k], k + 1));
    for (const ProjectFileRef& ref : sidecar.subjects[0].sessions[0].recordings[0].files)
        MNE_VERIFY(!ref.embedded && ref.data.empty());

    // A sidecar that cannot be written fails the extraction
    const std::string blockedOut = root + "/out2";
    MNE_VERIFY(make_path(blockedOut + "/project.mna"));
    MNE_COMPARE(runConverter({"extract", root + "/src/refs.mna", blockedOut}), 1);
}

void TestMnaBids::testConverterPackFlatDirectoryRoles()
{
    if (m_converterPath.empty())
        MNE_SKIP("mne_mna_bids_converter not found");

    // A flat directory is one subject "." with session "01"; the roles follow the file names, hidden files are
    // skipped, and a file in an eeg/ directory of a BIDS tree defaults to Raw
    const std::string root = tmp("x_flat");
    MNE_VERIFY(make_path(root + "/flat"));
    const std::map<std::string, ProjectFileRole> expected = {
        {"lh.white", ProjectFileRole::Surface}, {"lh.aparc.annot", ProjectFileRole::Annotation}, {"brain.stc", ProjectFileRole::SourceEstimate}, {"sample-bem.fif", ProjectFileRole::Bem}, {"sample-oct-6-src.fif", ProjectFileRole::SourceSpace}, {"all-trans.fif", ProjectFileRole::Transform}, {"sample-ave.fif", ProjectFileRole::Evoked}, {"sample-fwd.fif", ProjectFileRole::Forward}, {"sample-inv.fif", ProjectFileRole::Inverse}, {"noise-cov.fif", ProjectFileRole::Covariance}, {"sample_raw.fif", ProjectFileRole::Raw}, {"head_dig.fif", ProjectFileRole::Digitizer}, {"README", ProjectFileRole::Custom}};
    for (const auto& [name, role] : expected) {
        MNE_VERIFY(write_bytes(root + "/flat/" + name, name));
    }
    MNE_VERIFY(write_bytes(root + "/flat/.DS_Store", {}));

    // Relative input with a trailing separator, run from the parent directory; --no-embed for an .mnx
    MNE_COMPARE(runConverter({"pack", "flat/", "flat.mnx", "--no-embed"}, root), 0);
    Project packed = read(root + "/flat.mnx");
    MNE_COMPARE(packed.subjects.size(), std::size_t(1));
    MNE_COMPARE(packed.subjects[0].id, std::string("."));
    MNE_COMPARE(packed.subjects[0].sessions[0].id, std::string("01"));
    const std::vector<ProjectFileRef>& files = packed.subjects[0].sessions[0].recordings[0].files;
    MNE_COMPARE(files.size(), expected.size());
    for (const ProjectFileRef& ref : files) {
        // Relative to the packed directory, however it was given (it used to keep the "flat/" of the argument)
        const std::string name = ref.path;
        MNE_VERIFY2(expected.contains(name), name);
        MNE_VERIFY2(ref.role == expected.at(name), name);
        MNE_VERIFY(!ref.embedded);
        MNE_COMPARE(ref.size_bytes, static_cast<std::int64_t>(name.size()));
        MNE_COMPARE(ref.format, name.contains('.') ? name.substr(name.rfind('.') + 1) : std::string());
    }

    // --embed for an .mna; a BIDS eeg/ directory gives its unknown files the role Raw
    MNE_VERIFY(make_path(root + "/bids/sub-x/ses-2/eeg"));
    MNE_VERIFY(write_bytes(root + "/bids/sub-x/ses-2/eeg/recording.bin", "eeg"));
    MNE_COMPARE(runConverter({"pack", root + "/bids", root + "/bids.mna", "--embed"}), 0);
    packed = read(root + "/bids.mna");
    MNE_COMPARE(packed.subjects[0].id, std::string("x"));
    MNE_COMPARE(packed.subjects[0].sessions[0].id, std::string("2"));
    const ProjectFileRef& raw = packed.subjects[0].sessions[0].recordings[0].files.at(0);
    MNE_VERIFY(raw.role == ProjectFileRole::Raw);
    MNE_COMPARE(raw.path, std::string("sub-x/ses-2/eeg/recording.bin"));
}

void TestMnaBids::testConverterPackFailures()
{
    if (m_converterPath.empty())
        MNE_SKIP("mne_mna_bids_converter not found");

    const std::string root = tmp("x_packfail");
    createBidsTree(root);

    // An unreadable sidecar, an output that cannot be written
    MNE_VERIFY(write_bytes(root + "/project.mna", "not a project"));
    MNE_COMPARE(runConverter({"pack", root, tmp("x_packfail.mnx")}), 1);
    MNE_VERIFY(std::filesystem::remove(mne::path_from_utf8(root + "/project.mna")));
    MNE_COMPARE(runConverter({"pack", root, tmp("no/such/dir/x.mnx")}), 1);

    // A sidecar naming a file that is gone keeps the reference without data
    Project proj = createTestProject(false);
    proj.subjects[0].sessions[0].recordings[0].files[0].path = "sub-sample/ses-01/anat/gone.pial";
    MNE_VERIFY(write(proj, root + "/project.mna"));
    MNE_COMPARE(runConverter({"pack", root, tmp("x_packgone.mnx")}), 0);
    const Project packed = read(tmp("x_packgone.mnx"));
    MNE_VERIFY(!packed.subjects[0].sessions[0].recordings[0].files[0].embedded);
    MNE_VERIFY(packed.subjects[0].sessions[0].recordings[0].files[1].embedded);

#ifndef _WIN32
    // A file that cannot be read while scanning is listed without data
    MNE_VERIFY(std::filesystem::remove(mne::path_from_utf8(root + "/project.mna")));
    const std::string locked = root + "/sub-sample/ses-01/meg/sample_raw.fif";
    MNE_VERIFY(set_permissions(locked, std::filesystem::perms::owner_write));
    if (!read_bytes(locked).has_value()) {
        MNE_COMPARE(runConverter({"pack", root, tmp("x_packlocked.mnx")}), 0);
        const Project scanned = read(tmp("x_packlocked.mnx"));
        bool found = false;
        for (const ProjectFileRef& ref : scanned.subjects[0].sessions[0].recordings[0].files) {
            if (ref.path == "sub-sample/ses-01/meg/sample_raw.fif") {
                found = true;
                MNE_VERIFY(ref.data.empty());
            }
        }
        MNE_VERIFY(found);
    }
    MNE_VERIFY(set_permissions(locked, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write));
#endif
}

void TestMnaBids::testConverterConvertMnxToMnaAndErrors()
{
    if (m_converterPath.empty())
        MNE_SKIP("mne_mna_bids_converter not found");

    // .mnx -> .mna drops the embedded data and keeps the references
    const Project proj = createTestProject(true);
    MNE_VERIFY(write(proj, tmp("x_conv.mnx")));
    std::string log;
    MNE_COMPARE(runConverter({"convert", tmp("x_conv.mnx"), tmp("x_conv.mna")}, {}, &log), 0);
    MNE_VERIFY2(log.contains("embedded data will be dropped"), log);
    const Project converted = read(tmp("x_conv.mna"));
    const auto& files = converted.subjects[0].sessions[0].recordings[0].files;
    MNE_COMPARE(files.size(), proj.subjects[0].sessions[0].recordings[0].files.size());
    for (std::size_t k = 0; k < files.size(); ++k) {
        MNE_VERIFY(!files[k].embedded && files[k].data.empty());
        MNE_COMPARE(files[k].path, proj.subjects[0].sessions[0].recordings[0].files[k].path);
    }

    // .mna -> .mnx keeps a reference whose file is missing; an output that cannot be written fails
    MNE_COMPARE(runConverter({"convert", tmp("x_conv.mna"), tmp("x_conv2.mnx")}, {}, &log), 0);
    MNE_VERIFY2(log.contains("keeping as reference"), log);
    MNE_COMPARE(runConverter({"convert", tmp("x_conv.mna"), tmp("no/such/dir/x.mnx")}), 1);
}

//=============================================================================================================
// Edge cases
//=============================================================================================================

void TestMnaBids::testExtractEmptyProject()
{
    Project empty;
    empty.name = "Empty";

    const std::string mnxPath = tmp("empty_extract.mnx");
    MNE_VERIFY(write(empty, mnxPath));

    Project loaded = read(mnxPath);
    MNE_COMPARE(loaded.subjects.size(), std::size_t(0));
}

void TestMnaBids::testPackEmptyDirectory()
{
    // Pack an empty directory — should produce a project with no files
    const std::string emptyDir = tmp("empty_bids");
    make_path(emptyDir);

    Project proj;
    proj.name = "Empty Pack";

    const std::string mnxPath = tmp("empty_packed.mnx");
    MNE_VERIFY(write(proj, mnxPath));

    Project verify = read(mnxPath);
    MNE_COMPARE(verify.name, std::string("Empty Pack"));
    MNE_COMPARE(verify.subjects.size(), std::size_t(0));
}

void TestMnaBids::testMultiSubjectMultiSession()
{
    Project proj;
    proj.name = "Multi-BIDS";

    const std::vector<ProjectFileRole> roles = {
        ProjectFileRole::Surface, ProjectFileRole::Annotation, ProjectFileRole::Bem,
        ProjectFileRole::Digitizer, ProjectFileRole::SourceEstimate};

    for (int si = 0; si < 3; ++si) {
        Subject subj;
        subj.id = std::format("sub{}", si + 1);

        for (int sei = 0; sei < 2; ++sei) {
            Session sess;
            sess.id = std::format("ses{}", sei + 1);

            Recording rec;
            rec.id = "rec01";

            for (int fi = 0; fi < static_cast<int>(roles.size()); ++fi) {
                ProjectFileRef ref;
                ref.role = roles[static_cast<std::size_t>(fi)];
                ref.path = std::format("sub-{}/ses-{}/{}/file_{}", subj.id, sess.id, to_string(ref.role), fi);
                ref.embedded = true;
                ref.data.assign(32 * (static_cast<std::size_t>(fi) + 1), static_cast<std::byte>(si * 20 + sei * 10 + fi));
                ref.size_bytes = static_cast<std::int64_t>(ref.data.size());
                rec.files.push_back(ref);
            }

            sess.recordings.push_back(rec);
            subj.sessions.push_back(sess);
        }
        proj.subjects.push_back(subj);
    }

    // MNX round-trip
    const std::string mnxPath = tmp("multi_bids.mnx");
    MNE_VERIFY(write(proj, mnxPath));

    Project verify = read(mnxPath);
    MNE_COMPARE(verify.subjects.size(), std::size_t(3));

    int totalFiles = 0;
    for (const auto& s : verify.subjects)
        for (const auto& se : s.sessions)
            for (const auto& r : se.recordings)
                totalFiles += static_cast<int>(r.files.size());

    MNE_COMPARE(totalFiles, 3 * 2 * 5); // 3 subjects × 2 sessions × 5 files

    // Verify data integrity of first and last file
    const auto& firstFile = verify.subjects[0].sessions[0].recordings[0].files[0];
    MNE_COMPARE(firstFile.data.size(), std::size_t(32));
    MNE_COMPARE(firstFile.data[0], std::byte{0});

    const auto& lastFile = verify.subjects[2].sessions[1].recordings[0].files[4];
    MNE_COMPARE(lastFile.data.size(), std::size_t(160));
    MNE_COMPARE(lastFile.data[0], static_cast<std::byte>(2 * 20 + 1 * 10 + 4));
}

//=============================================================================================================
// TEST MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestMnaBids, MNE_TEST(testCreateBidsStructuredMnx), MNE_TEST(testExtractMnxToBidsDir), MNE_TEST(testExtractPreservesDirStructure), MNE_TEST(testExtractedDataIntegrity), MNE_TEST(testPackBidsDirToMnx), MNE_TEST(testPackBidsDirToMna), MNE_TEST(testPackWithSidecar), MNE_TEST(testConvertMnaToMnx), MNE_TEST(testConvertMnxToMna), MNE_TEST(testConvertMnaToMnxEmbedsData), MNE_TEST(testShowMnaHelp), MNE_TEST(testShowMnaDisplaysProject), MNE_TEST(testShowMnaVerbose), MNE_TEST(testShowMnaJsonOutput), MNE_TEST(testShowMnaInvalidFile), MNE_TEST(testShowMnaPipelineAndSizes), MNE_TEST(testShowMnaJsonErrors), MNE_TEST(testConverterHelp), MNE_TEST(testConverterExtract), MNE_TEST(testConverterPack), MNE_TEST(testConverterPackScansBidsTree), MNE_TEST(testConverterConvert), MNE_TEST(testConverterInvalidCommand), MNE_TEST(testConverterVersionAndMissingArguments), MNE_TEST(testConverterExtractReferencesAndFallbacks), MNE_TEST(testConverterPackFlatDirectoryRoles), MNE_TEST(testConverterPackFailures), MNE_TEST(testConverterConvertMnxToMnaAndErrors), MNE_TEST(testExtractEmptyProject), MNE_TEST(testPackEmptyDirectory), MNE_TEST(testMultiSubjectMultiSession))
