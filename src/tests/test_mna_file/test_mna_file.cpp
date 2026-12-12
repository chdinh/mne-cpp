//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mna_file.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Tests for MNA I/O, Project, and data model serialization (JSON/CBOR).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/mna/mna_file.h>
#include <mne/mna/project.h>
#include <mne/mna/pipeline_node.h>
#include <mne/mna/pipeline_port.h>
#include <mne/mna/mna_types.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/json.h>
#include <mne/base/byte_stream.h>
#include <mne/base/cbor.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>
#include <cstddef>
#include <span>
#include <string_view>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
/**
 * DECLARE CLASS TestMnaFile
 *
 * @brief The TestMnaFile class provides tests for MNA I/O and data model serialization.
 */
class TestMnaFile
{
public:
    void initTestCase();

    // Project construction
    void testProjectDefault();
    void testProjectFieldAssignment();

    // Subject / Session / Recording / ProjectFileRef
    void testSubjectConstruction();
    void testSessionConstruction();
    void testRecordingConstruction();
    void testFileRefConstruction();
    void testFileRoleEnumRoundTrip();

    // PipelineNode (pipeline node)
    void testNodeConstruction();

    // JSON serialization
    void testProjectJsonRoundTrip();
    void testSubjectJsonRoundTrip();
    void testSessionJsonRoundTrip();
    void testRecordingJsonRoundTrip();
    void testFileRefJsonRoundTrip();
    void testNodeJsonRoundTrip();

    // CBOR serialization
    void testProjectCborRoundTrip();

    // File I/O — .mna (JSON) and .mnx (CBOR)
    void testWriteReadJsonFile();
    void testWriteReadCborFile();
    void testMnaIoStaticRead();
    void testMnaIoStaticWrite();

    // Edge cases
    void testEmptyProject();
    void testReadNonexistentFile();
    void testWriteInvalidPath();

    // Compatibility with files written and read by Qt
    void testCborFileIsReadableByQt();
    void testReadsCborWrittenByQt();
    void testEmbeddedDataJsonIsStandardBase64();

    void cleanupTestCase();

private:
    Project createSampleProject();
    std::filesystem::path tempPath(const std::string& name) const
    {
        return m_tempDir.file_path(name);
    }
    mne::TemporaryDirectory m_tempDir;
};

//=============================================================================================================

void TestMnaFile::initTestCase()
{
    MNE_VERIFY(m_tempDir.is_valid());
}

//=============================================================================================================

Project TestMnaFile::createSampleProject()
{
    Project project;
    project.name = "TestProject";
    project.description = "A test MNA project for unit testing";
    project.mna_version = Project::CURRENT_SCHEMA_VERSION;
    project.created = mne::UtcTime(std::chrono::milliseconds(1'800'000'000'000));
    project.modified = mne::UtcTime(std::chrono::milliseconds(1'800'000'000'000));

    // Add a subject with a session and recording
    ProjectFileRef fileRef;
    fileRef.role = ProjectFileRole::Raw;
    fileRef.path = "sub-01/ses-01/meg/sub-01_task-rest_meg.fif";
    fileRef.format = "fif";
    fileRef.size_bytes = 123456;

    Recording recording;
    recording.id = "rec-01";
    recording.files.push_back(fileRef);

    Session session;
    session.id = "ses-01";
    session.recordings.push_back(recording);

    Subject subject;
    subject.id = "sub-01";
    subject.freesurfer_dir = "/data/subjects/sub-01";
    subject.sessions.push_back(session);

    project.subjects.push_back(subject);

    // Add a pipeline node
    PipelineNode node;
    node.id = "step-01";
    node.op_type = "mne_compute_raw_inverse";
    node.tool_version = "2.2.0";
    node.attributes.insert("method", "dSPM");
    node.attributes.insert("snr", 3.0);

    PipelinePort inPort;
    inPort.name = "raw";
    inPort.data_kind = PortDataKind::Matrix;
    inPort.direction = PortDirection::Input;
    node.inputs.push_back(inPort);

    PipelinePort outPort;
    outPort.name = "stc";
    outPort.data_kind = PortDataKind::Matrix;
    outPort.direction = PortDirection::Output;
    node.outputs.push_back(outPort);

    node.executed_at = mne::UtcTime(std::chrono::milliseconds(1'800'000'000'000));

    project.pipeline.push_back(node);

    return project;
}

//=============================================================================================================

void TestMnaFile::testProjectDefault()
{
    Project project;
    MNE_VERIFY(project.name.empty());
    MNE_VERIFY(project.subjects.empty());
    MNE_VERIFY(project.pipeline.empty());
}

//=============================================================================================================

void TestMnaFile::testProjectFieldAssignment()
{
    Project project;
    project.name = "MyProject";
    project.description = "Test description";
    MNE_COMPARE(project.name, std::string("MyProject"));
    MNE_COMPARE(project.description, std::string("Test description"));
}

//=============================================================================================================

void TestMnaFile::testSubjectConstruction()
{
    Subject subject;
    subject.id = "sub-01";
    subject.freesurfer_dir = "/path/to/fs";
    MNE_COMPARE(subject.id, std::string("sub-01"));
    MNE_VERIFY(subject.sessions.empty());
}

//=============================================================================================================

void TestMnaFile::testSessionConstruction()
{
    Session session;
    session.id = "ses-01";
    MNE_COMPARE(session.id, std::string("ses-01"));
    MNE_VERIFY(session.recordings.empty());
}

//=============================================================================================================

void TestMnaFile::testRecordingConstruction()
{
    Recording recording;
    recording.id = "rec-01";
    MNE_COMPARE(recording.id, std::string("rec-01"));
    MNE_VERIFY(recording.files.empty());
}

//=============================================================================================================

void TestMnaFile::testFileRefConstruction()
{
    ProjectFileRef ref;
    ref.role = ProjectFileRole::Forward;
    ref.path = "test.fif";
    ref.sha256 = "abc123";
    ref.format = "fif";
    ref.size_bytes = 42;

    MNE_COMPARE(ref.role, ProjectFileRole::Forward);
    MNE_COMPARE(ref.path, std::string("test.fif"));
    MNE_COMPARE(ref.size_bytes, std::int64_t(42));
    MNE_VERIFY(!ref.embedded);
}

//=============================================================================================================

void TestMnaFile::testFileRoleEnumRoundTrip()
{
    // Test enum ↔ string conversion
    const std::vector<ProjectFileRole> roles = {
        ProjectFileRole::Raw, ProjectFileRole::Forward, ProjectFileRole::Inverse,
        ProjectFileRole::Covariance, ProjectFileRole::SourceEstimate,
        ProjectFileRole::Bem, ProjectFileRole::Surface, ProjectFileRole::Annotation,
        ProjectFileRole::Custom};

    for (ProjectFileRole role : roles) {
        const std::string_view str = to_string(role);
        MNE_VERIFY(!str.empty());
        ProjectFileRole restored = file_role_from_string(str);
        MNE_COMPARE(restored, role);
    }
}

//=============================================================================================================

void TestMnaFile::testNodeConstruction()
{
    PipelineNode node;
    node.id = "step-01";
    node.op_type = "filter";
    node.tool_version = "1.0";
    node.attributes.insert("lowpass", 40.0);

    PipelinePort inPort;
    inPort.name = "raw";
    inPort.data_kind = PortDataKind::Matrix;
    inPort.direction = PortDirection::Input;
    node.inputs.push_back(inPort);

    PipelinePort outPort;
    outPort.name = "filtered";
    outPort.data_kind = PortDataKind::Matrix;
    outPort.direction = PortDirection::Output;
    node.outputs.push_back(outPort);

    MNE_COMPARE(node.id, std::string("step-01"));
    MNE_COMPARE(node.attributes["lowpass"].to_double(), 40.0);
    MNE_COMPARE(node.inputs.size(), std::size_t(1));
    MNE_COMPARE(node.outputs.size(), std::size_t(1));
}

//=============================================================================================================

void TestMnaFile::testProjectJsonRoundTrip()
{
    Project original = createSampleProject();
    JSONObject json = original.to_json();
    Project restored = Project::from_json(json);

    MNE_COMPARE(restored.name, original.name);
    MNE_COMPARE(restored.description, original.description);
    MNE_COMPARE(restored.mna_version, original.mna_version);
    MNE_COMPARE(restored.subjects.size(), original.subjects.size());
    MNE_COMPARE(restored.pipeline.size(), original.pipeline.size());

    // Verify nested data survived
    MNE_COMPARE(restored.subjects[0].id, original.subjects[0].id);
    MNE_COMPARE(restored.subjects[0].sessions[0].id, original.subjects[0].sessions[0].id);
    MNE_COMPARE(restored.pipeline[0].op_type, original.pipeline[0].op_type);
}

//=============================================================================================================

void TestMnaFile::testSubjectJsonRoundTrip()
{
    Subject original;
    original.id = "sub-02";
    original.freesurfer_dir = "/data/fs/sub-02";

    JSONObject json = original.to_json();
    Subject restored = Subject::from_json(json);

    MNE_COMPARE(restored.id, original.id);
    MNE_COMPARE(restored.freesurfer_dir, original.freesurfer_dir);
}

//=============================================================================================================

void TestMnaFile::testSessionJsonRoundTrip()
{
    Session original;
    original.id = "ses-03";

    Recording rec;
    rec.id = "rec-01";
    original.recordings.push_back(rec);

    JSONObject json = original.to_json();
    Session restored = Session::from_json(json);

    MNE_COMPARE(restored.id, original.id);
    MNE_COMPARE(restored.recordings.size(), std::size_t(1));
}

//=============================================================================================================

void TestMnaFile::testRecordingJsonRoundTrip()
{
    Recording original;
    original.id = "rec-02";

    ProjectFileRef ref;
    ref.role = ProjectFileRole::Covariance;
    ref.path = "cov.fif";
    original.files.push_back(ref);

    JSONObject json = original.to_json();
    Recording restored = Recording::from_json(json);

    MNE_COMPARE(restored.id, original.id);
    MNE_COMPARE(restored.files.size(), std::size_t(1));
    MNE_COMPARE(restored.files[0].role, ProjectFileRole::Covariance);
}

//=============================================================================================================

void TestMnaFile::testFileRefJsonRoundTrip()
{
    ProjectFileRef original;
    original.role = ProjectFileRole::SourceEstimate;
    original.path = "stc.stc";
    original.sha256 = "deadbeef";
    original.format = "stc";
    original.size_bytes = 999999;
    original.embedded = false;

    JSONObject json = original.to_json();
    ProjectFileRef restored = ProjectFileRef::from_json(json);

    MNE_COMPARE(restored.role, original.role);
    MNE_COMPARE(restored.path, original.path);
    MNE_COMPARE(restored.sha256, original.sha256);
    MNE_COMPARE(restored.size_bytes, original.size_bytes);
}

//=============================================================================================================

void TestMnaFile::testNodeJsonRoundTrip()
{
    PipelineNode original;
    original.id = "step-02";
    original.op_type = "csd_compute";
    original.tool_version = "2.2.0";
    original.attributes.insert("fmin", 7.0);
    original.attributes.insert("fmax", 30.0);

    PipelinePort in1;
    in1.name = "epochs";
    in1.data_kind = PortDataKind::Epochs;
    in1.direction = PortDirection::Input;
    original.inputs.push_back(in1);

    PipelinePort in2;
    in2.name = "noise_cov";
    in2.data_kind = PortDataKind::Matrix;
    in2.direction = PortDirection::Input;
    original.inputs.push_back(in2);

    PipelinePort out;
    out.name = "csd";
    out.data_kind = PortDataKind::Custom;
    out.direction = PortDirection::Output;
    original.outputs.push_back(out);

    original.executed_at = mne::UtcTime(std::chrono::milliseconds(1'800'000'000'000));

    JSONObject json = original.to_json();
    PipelineNode restored = PipelineNode::from_json(json);

    MNE_COMPARE(restored.id, original.id);
    MNE_COMPARE(restored.op_type, original.op_type);
    MNE_COMPARE(restored.inputs.size(), std::size_t(2));
    MNE_COMPARE(restored.outputs.size(), std::size_t(1));
    MNE_COMPARE(restored.attributes["fmin"].to_double(), 7.0);
}

//=============================================================================================================

void TestMnaFile::testProjectCborRoundTrip()
{
    Project original = createSampleProject();
    CBORMap cbor = original.to_cbor();
    Project restored = Project::from_cbor(cbor);

    MNE_COMPARE(restored.name, original.name);
    MNE_COMPARE(restored.description, original.description);
    MNE_COMPARE(restored.subjects.size(), original.subjects.size());
    MNE_COMPARE(restored.pipeline.size(), original.pipeline.size());
}

//=============================================================================================================

void TestMnaFile::testWriteReadJsonFile()
{
    Project original = createSampleProject();
    const std::filesystem::path filePath = tempPath("test_project.mna");

    MNE_VERIFY(original.write(filePath));
    MNE_VERIFY(std::filesystem::exists(filePath));

    const Project restored = Project::read(filePath).value();
    MNE_COMPARE(restored.name, original.name);
    MNE_COMPARE(restored.subjects.size(), original.subjects.size());
}

//=============================================================================================================

void TestMnaFile::testWriteReadCborFile()
{
    Project original = createSampleProject();
    const std::filesystem::path filePath = tempPath("test_project.mnx");

    MNE_VERIFY(original.write(filePath));
    MNE_VERIFY(std::filesystem::exists(filePath));

    const Project restored = Project::read(filePath).value();
    MNE_COMPARE(restored.name, original.name);
    MNE_COMPARE(restored.subjects.size(), original.subjects.size());
}

//=============================================================================================================

void TestMnaFile::testMnaIoStaticRead()
{
    // Write with Project, read with MnaFile
    Project original = createSampleProject();
    const std::filesystem::path filePath = tempPath("test_io_read.mna");
    MNE_VERIFY(original.write(filePath));

    const Project restored = MnaFile::read(filePath).value();
    MNE_COMPARE(restored.name, original.name);
}

//=============================================================================================================

void TestMnaFile::testMnaIoStaticWrite()
{
    // Write with MnaFile, read with Project
    Project original = createSampleProject();
    const std::filesystem::path filePath = tempPath("test_io_write.mna");

    MNE_VERIFY(MnaFile::write(original, filePath));

    const Project restored = Project::read(filePath).value();
    MNE_COMPARE(restored.name, original.name);
}

//=============================================================================================================

void TestMnaFile::testEmptyProject()
{
    Project empty;
    JSONObject json = empty.to_json();
    Project restored = Project::from_json(json);

    MNE_VERIFY(restored.subjects.empty());
    MNE_VERIFY(restored.pipeline.empty());
}

//=============================================================================================================

void TestMnaFile::testReadNonexistentFile()
{
    const Expected<Project> project = MnaFile::read("/nonexistent/path/file.mna");
    MNE_VERIFY(!project);
    MNE_COMPARE(project.error().code, ErrorCode::Io);
}

//=============================================================================================================

void TestMnaFile::testWriteInvalidPath()
{
    Project project = createSampleProject();
    // Writing to an invalid path should return false
    MNE_VERIFY(!MnaFile::write(project, "/nonexistent/directory/file.mna"));
}

//=============================================================================================================

void TestMnaFile::testCborFileIsReadableByQt()
{
    Project project = createSampleProject();
    project.created = parse_iso8601("2026-11-15T09:30:05.250Z");
    ProjectFileRef& ref = project.subjects[0].sessions[0].recordings[0].files[0];
    ref.embedded = true;
    ref.data = {std::byte{0}, std::byte{0xFF}, std::byte{'M'}};
    const std::filesystem::path path = tempPath("qt_reads.mnx");
    MNE_VERIFY(project.write(path));

    // What QCborValue::fromCbor() reads: the magic, then one CBOR map (RFC 8949) with the creation time as a tag 0
    // date-time string and the embedded data as a byte string
    const auto bytes = read_file_bytes(path);
    MNE_VERIFY(bytes.has_value());
    MNE_COMPARE(std::string(reinterpret_cast<const char*>(bytes->data()), 4), std::string("MNX1"));
    CBORParseError error;
    const CBORValue root = CBORValue::from_cbor(std::span<const std::byte>(*bytes).subspan(4), &error);
    MNE_COMPARE(error.error, CBORParseError::NoError);
    MNE_COMPARE(root["name"].to_string(), std::string_view("TestProject"));
    MNE_VERIFY(root["created"].is_tag() && root["created"].tag() == 0 && root["created"].tagged_value().is_string());
    MNE_COMPARE(parse_iso8601(root["created"].tagged_value().to_string()), parse_iso8601("2026-11-15T09:30:05.250Z"));
    const CBORValue& data = root["subjects"][0]["sessions"][0]["recordings"][0]["files"][0]["data"];
    MNE_VERIFY(data.is_byte_array());
    MNE_VERIFY(data.to_byte_array() == (CborByteArray{std::byte{0}, std::byte{0xFF}, std::byte{'M'}}));
}

//=============================================================================================================

void TestMnaFile::testReadsCborWrittenByQt()
{
    // The bytes Qt 6's QCborValue::toCbor() wrote, after the magic "MNX1", for a map of mna_version "1.0", name
    // "from Qt", created (the QDateTime 2025-01-02T03:04:05.006Z), subjects (sub-01, session ses-01, recording
    // run-01 with the embedded raw file raw.fif of the bytes 01 02 and size_bytes 2) and the unknown future_key 42
    const std::string_view qtCbor = "a56b6d6e615f76657273696f6e63312e30646e616d656766726f6d2051746763726561746564c07818323032352d30312d"
                                    "30325430333a30343a30352e3030365a687375626a6563747381a2626964667375622d30316873657373696f6e7381a2"
                                    "626964667365732d30316a7265636f7264696e677381a26269646672756e2d30316566696c657381a564726f6c656372"
                                    "61776470617468677261772e66696668656d626564646564f564646174614201026a73697a655f6279746573026a6675"
                                    "747572655f6b6579182a";
    std::vector<std::byte> bytes = {std::byte{'M'}, std::byte{'N'}, std::byte{'X'}, std::byte{'1'}};
    for (std::size_t i = 0; i + 1 < qtCbor.size(); i += 2) {
        bytes.push_back(static_cast<std::byte>(std::stoi(std::string(qtCbor.substr(i, 2)), nullptr, 16)));
    }
    const std::filesystem::path path = tempPath("qt_wrote.mnx");
    MNE_VERIFY(write_file_bytes(path, bytes).has_value());

    const Project project = Project::read(path).value();
    MNE_COMPARE(project.name, std::string("from Qt"));
    MNE_COMPARE(project.created, parse_iso8601("2025-01-02T03:04:05.006Z"));
    MNE_COMPARE(project.extras["future_key"].to_int(), 42);
    const ProjectFileRef& ref = project.subjects.at(0).sessions.at(0).recordings.at(0).files.at(0);
    MNE_COMPARE(ref.path, std::string("raw.fif"));
    MNE_VERIFY(ref.data == (std::vector<std::byte>{std::byte{1}, std::byte{2}}));
}

//=============================================================================================================

void TestMnaFile::testEmbeddedDataJsonIsStandardBase64()
{
    ProjectFileRef ref;
    ref.embedded = true;
    for (int i = 0; i < 64; ++i) {
        ref.data.push_back(static_cast<std::byte>(250 + i)); // bytes that differ between base64 and base64url
    }
    // The 64 bytes in standard base64 with padding, as QByteArray::toBase64() and Python's base64.b64encode write them
    MNE_COMPARE(std::string(ref.to_json()["data"].to_string()),
                std::string("+vv8/f7/AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8gISIjJCUmJygpKissLS4vMDEyMzQ1Njc4OQ=="));
    MNE_VERIFY(ProjectFileRef::from_json(ref.to_json()).data == ref.data);
    MNE_VERIFY(ProjectFileRef::from_cbor(ref.to_cbor()).data == ref.data);
}

//=============================================================================================================

void TestMnaFile::cleanupTestCase()
{
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestMnaFile, MNE_TEST(testProjectDefault), MNE_TEST(testProjectFieldAssignment), MNE_TEST(testSubjectConstruction), MNE_TEST(testSessionConstruction), MNE_TEST(testRecordingConstruction), MNE_TEST(testFileRefConstruction), MNE_TEST(testFileRoleEnumRoundTrip), MNE_TEST(testNodeConstruction), MNE_TEST(testProjectJsonRoundTrip), MNE_TEST(testSubjectJsonRoundTrip), MNE_TEST(testSessionJsonRoundTrip), MNE_TEST(testRecordingJsonRoundTrip), MNE_TEST(testFileRefJsonRoundTrip), MNE_TEST(testNodeJsonRoundTrip), MNE_TEST(testProjectCborRoundTrip), MNE_TEST(testWriteReadJsonFile), MNE_TEST(testWriteReadCborFile), MNE_TEST(testMnaIoStaticRead), MNE_TEST(testMnaIoStaticWrite), MNE_TEST(testEmptyProject), MNE_TEST(testReadNonexistentFile), MNE_TEST(testWriteInvalidPath), MNE_TEST(testCborFileIsReadableByQt), MNE_TEST(testReadsCborWrittenByQt), MNE_TEST(testEmbeddedDataJsonIsStandardBase64))
