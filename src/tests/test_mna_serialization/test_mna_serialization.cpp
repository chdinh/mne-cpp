//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mna_serialization.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Serialization tests for all MNA data model classes: enum round-trips,
 *           embedded file data, PipelineScript, ProjectVerification, ParameterBinding,
 *           ParameterTree, OperationSchema, PipelineGraph, and edge cases.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/mna/mna_file.h>
#include <mne/mna/project.h>
#include <mne/mna/subject.h>
#include <mne/mna/session.h>
#include <mne/mna/recording.h>
#include <mne/mna/project_file_ref.h>
#include <mne/mna/pipeline_node.h>
#include <mne/mna/pipeline_port.h>
#include <mne/mna/pipeline_script.h>
#include <mne/mna/project_verification.h>
#include <mne/mna/parameter_binding.h>
#include <mne/mna/parameter_tree.h>
#include <mne/engine/operation_schema.h>
#include <mne/engine/operation_registry.h>
#include <mne/mna/pipeline_graph.h>
#include <mne/mna/mna_types.h>
#include <mne/base/json.h>
#include <mne/base/cbor.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>
#include <filesystem>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{

UtcTime utc(int y, unsigned mo, unsigned d, int h, int mi, int sec, int ms = 0)
{
    using namespace std::chrono;
    return sys_days{year{y} / month{mo} / day{d}} + hours{h} + minutes{mi} + seconds{sec} + milliseconds{ms};
}

UtcTime now()
{
    return std::chrono::time_point_cast<std::chrono::milliseconds>(std::chrono::system_clock::now());
}

std::vector<std::byte> bytes(std::initializer_list<unsigned char> values)
{
    std::vector<std::byte> out;
    out.reserve(values.size());
    for (const unsigned char v : values)
        out.push_back(static_cast<std::byte>(v));
    return out;
}

std::filesystem::path fs(const std::string& path)
{
    return path_from_utf8(path);
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestMnaSerialization
 *
 * @brief Serialization tests for all MNA library data model classes.
 */
class TestMnaSerialization
{
public:
    void initTestCase();

    // ── ProjectFileRole enum ─────────────────────────────────────────────
    void testFileRoleToString_data();
    void testFileRoleToString();
    void testFileRoleFromString_data();
    void testFileRoleFromString();
    void testFileRoleFromStringUnknown();

    // ── PortDataKind enum ─────────────────────────────────────────────
    void testDataKindToString_data();
    void testDataKindToString();
    void testDataKindFromString_data();
    void testDataKindFromString();
    void testDataKindFromStringUnknown();

    // ── ProjectFileRef with embedded data ────────────────────────────────
    void testFileRefEmbeddedJsonRoundTrip();
    void testFileRefEmbeddedCborRoundTrip();
    void testFileRefEmbeddedLargeData();
    void testFileRefNonEmbeddedHasNoData();

    // ── PipelinePort with stream fields ───────────────────────────────────
    void testPortStreamFieldsJson();
    void testPortStreamFieldsCbor();
    void testPortCachedResultFields();

    // ── PipelineScript ────────────────────────────────────────────────────
    void testScriptDefaults();
    void testScriptJsonRoundTrip();
    void testScriptCborRoundTrip();
    void testScriptWithAllFields();

    // ── ProjectVerificationCheck ─────────────────────────────────────────
    void testVerificationCheckJsonRoundTrip();
    void testVerificationCheckCborRoundTrip();
    void testVerificationCheckWithScript();

    // ── ProjectVerificationResult ────────────────────────────────────────
    void testVerificationResultJsonRoundTrip();
    void testVerificationResultCborRoundTrip();

    // ── Provenance ────────────────────────────────────────────────
    void testProvenanceJsonRoundTrip();
    void testProvenanceCborRoundTrip();
    void testProvenanceAllFields();

    // ── ProjectVerification (composite) ──────────────────────────────────
    void testVerificationJsonRoundTrip();
    void testVerificationCborRoundTrip();
    void testVerificationRoundTripsEveryField();

    // ── PipelineNode with IPC/Script/Verification ─────────────────────────
    void testNodeExecModeIpcJson();
    void testNodeExecModeScriptJson();
    void testNodeExecModeCbor_data();
    void testNodeExecModeCbor();
    void testNodeWithVerificationRoundTrip();
    void testNodeRoundTripsEveryField_data();
    void testNodeRoundTripsEveryField();

    // ── ParameterBinding ──────────────────────────────────────────────
    void testParamBindingDefaults();
    void testParamBindingJsonRoundTrip();
    void testParamBindingCborRoundTrip();

    // ── ParameterTree ─────────────────────────────────────────────────
    void testParamTreeSetGet();
    void testParamTreeHasParam();
    void testParamTreeAllPaths();
    void testParamTreeBindings();
    void testParamTreeEvaluateExpression();
    void testParamTreeEvaluateBindings();
    void testParamTreeJsonRoundTrip();

    // ── OperationSchema ──────────────────────────────────────────────────
    void testOpSchemaValidateValidNode();
    void testOpSchemaValidateMissingInput();
    void testOpSchemaValidateMissingAttribute();
    void testOpSchemaValidateExtraInputOk();

    // ── PipelineGraph serialization ───────────────────────────────────────
    void testGraphJsonRoundTrip();
    void testGraphCborRoundTrip();
    void testGraphWithParamTree();

    // ── Full project with embedded data → file round-trip ────────────
    void testProjectEmbeddedMnxRoundTrip();
    void testProjectEmbeddedMnaRoundTrip();
    void testProjectMultiSubjectRoundTrip();

    // ── Edge cases ───────────────────────────────────────────────────
    void testEmptyScriptRoundTrip();
    void testEmptyVerificationRoundTrip();
    void testEmptyProvenanceRoundTrip();
    void testNodeWithAllExecModes_data();
    void testNodeWithAllExecModes();

    void cleanupTestCase();

private:
    mne::TemporaryDirectory m_tempDir;
};

//=============================================================================================================
// INIT / CLEANUP
//=============================================================================================================

void TestMnaSerialization::initTestCase()
{
    MNE_VERIFY(m_tempDir.is_valid());
}

void TestMnaSerialization::cleanupTestCase()
{
}

//=============================================================================================================
// ProjectFileRole enum — data-driven
//=============================================================================================================

void TestMnaSerialization::testFileRoleToString_data()
{
    mne::test::add_column<int>("role");
    mne::test::add_column<std::string>("expected");

    mne::test::new_row("Raw") << static_cast<int>(ProjectFileRole::Raw) << "raw";
    mne::test::new_row("Forward") << static_cast<int>(ProjectFileRole::Forward) << "forward";
    mne::test::new_row("Inverse") << static_cast<int>(ProjectFileRole::Inverse) << "inverse";
    mne::test::new_row("Covariance") << static_cast<int>(ProjectFileRole::Covariance) << "covariance";
    mne::test::new_row("SourceEstimate") << static_cast<int>(ProjectFileRole::SourceEstimate) << "source_estimate";
    mne::test::new_row("Bem") << static_cast<int>(ProjectFileRole::Bem) << "bem";
    mne::test::new_row("Surface") << static_cast<int>(ProjectFileRole::Surface) << "surface";
    mne::test::new_row("Annotation") << static_cast<int>(ProjectFileRole::Annotation) << "annotation";
    mne::test::new_row("Digitizer") << static_cast<int>(ProjectFileRole::Digitizer) << "digitizer";
    mne::test::new_row("Transform") << static_cast<int>(ProjectFileRole::Transform) << "transform";
    mne::test::new_row("SourceSpace") << static_cast<int>(ProjectFileRole::SourceSpace) << "source_space";
    mne::test::new_row("Evoked") << static_cast<int>(ProjectFileRole::Evoked) << "evoked";
    mne::test::new_row("Custom") << static_cast<int>(ProjectFileRole::Custom) << "custom";
}

void TestMnaSerialization::testFileRoleToString()
{
    MNE_FETCH(int, role);
    MNE_FETCH(std::string, expected);
    MNE_COMPARE(to_string(static_cast<ProjectFileRole>(role)), expected);
}

void TestMnaSerialization::testFileRoleFromString_data()
{
    mne::test::add_column<std::string>("input");
    mne::test::add_column<int>("expected");

    mne::test::new_row("Raw") << "raw" << static_cast<int>(ProjectFileRole::Raw);
    mne::test::new_row("Forward") << "forward" << static_cast<int>(ProjectFileRole::Forward);
    mne::test::new_row("Inverse") << "inverse" << static_cast<int>(ProjectFileRole::Inverse);
    mne::test::new_row("Covariance") << "covariance" << static_cast<int>(ProjectFileRole::Covariance);
    mne::test::new_row("SourceEstimate") << "source_estimate" << static_cast<int>(ProjectFileRole::SourceEstimate);
    mne::test::new_row("Bem") << "bem" << static_cast<int>(ProjectFileRole::Bem);
    mne::test::new_row("Surface") << "surface" << static_cast<int>(ProjectFileRole::Surface);
    mne::test::new_row("Annotation") << "annotation" << static_cast<int>(ProjectFileRole::Annotation);
    mne::test::new_row("Digitizer") << "digitizer" << static_cast<int>(ProjectFileRole::Digitizer);
    mne::test::new_row("Transform") << "transform" << static_cast<int>(ProjectFileRole::Transform);
    mne::test::new_row("SourceSpace") << "source_space" << static_cast<int>(ProjectFileRole::SourceSpace);
    mne::test::new_row("Evoked") << "evoked" << static_cast<int>(ProjectFileRole::Evoked);
    mne::test::new_row("Custom") << "custom" << static_cast<int>(ProjectFileRole::Custom);
}

void TestMnaSerialization::testFileRoleFromString()
{
    MNE_FETCH(std::string, input);
    MNE_FETCH(int, expected);
    MNE_COMPARE(static_cast<int>(file_role_from_string(input)), expected);
}

void TestMnaSerialization::testFileRoleFromStringUnknown()
{
    MNE_COMPARE(file_role_from_string("NonExistentRole"), ProjectFileRole::Custom);
}

//=============================================================================================================
// PortDataKind enum — data-driven
//=============================================================================================================

void TestMnaSerialization::testDataKindToString_data()
{
    mne::test::add_column<int>("kind");
    mne::test::add_column<std::string>("expected");

    mne::test::new_row("FiffRaw") << static_cast<int>(PortDataKind::FiffRaw) << "FiffRaw";
    mne::test::new_row("Forward") << static_cast<int>(PortDataKind::Forward) << "Forward";
    mne::test::new_row("Inverse") << static_cast<int>(PortDataKind::Inverse) << "Inverse";
    mne::test::new_row("Covariance") << static_cast<int>(PortDataKind::Covariance) << "Covariance";
    mne::test::new_row("SourceEstimate") << static_cast<int>(PortDataKind::SourceEstimate) << "SourceEstimate";
    mne::test::new_row("Epochs") << static_cast<int>(PortDataKind::Epochs) << "Epochs";
    mne::test::new_row("Evoked") << static_cast<int>(PortDataKind::Evoked) << "Evoked";
    mne::test::new_row("Matrix") << static_cast<int>(PortDataKind::Matrix) << "Matrix";
    mne::test::new_row("Volume") << static_cast<int>(PortDataKind::Volume) << "Volume";
    mne::test::new_row("Surface") << static_cast<int>(PortDataKind::Surface) << "Surface";
    mne::test::new_row("Bem") << static_cast<int>(PortDataKind::Bem) << "Bem";
    mne::test::new_row("Annotation") << static_cast<int>(PortDataKind::Annotation) << "Annotation";
    mne::test::new_row("Label") << static_cast<int>(PortDataKind::Label) << "Label";
    mne::test::new_row("RealTimeStream") << static_cast<int>(PortDataKind::RealTimeStream) << "RealTimeStream";
    mne::test::new_row("Custom") << static_cast<int>(PortDataKind::Custom) << "Custom";
}

void TestMnaSerialization::testDataKindToString()
{
    MNE_FETCH(int, kind);
    MNE_FETCH(std::string, expected);
    MNE_COMPARE(to_string(static_cast<PortDataKind>(kind)), expected);
}

void TestMnaSerialization::testDataKindFromString_data()
{
    mne::test::add_column<std::string>("input");
    mne::test::add_column<int>("expected");

    mne::test::new_row("FiffRaw") << "FiffRaw" << static_cast<int>(PortDataKind::FiffRaw);
    mne::test::new_row("Forward") << "Forward" << static_cast<int>(PortDataKind::Forward);
    mne::test::new_row("Inverse") << "Inverse" << static_cast<int>(PortDataKind::Inverse);
    mne::test::new_row("Covariance") << "Covariance" << static_cast<int>(PortDataKind::Covariance);
    mne::test::new_row("SourceEstimate") << "SourceEstimate" << static_cast<int>(PortDataKind::SourceEstimate);
    mne::test::new_row("Epochs") << "Epochs" << static_cast<int>(PortDataKind::Epochs);
    mne::test::new_row("Evoked") << "Evoked" << static_cast<int>(PortDataKind::Evoked);
    mne::test::new_row("Matrix") << "Matrix" << static_cast<int>(PortDataKind::Matrix);
    mne::test::new_row("Volume") << "Volume" << static_cast<int>(PortDataKind::Volume);
    mne::test::new_row("Surface") << "Surface" << static_cast<int>(PortDataKind::Surface);
    mne::test::new_row("Bem") << "Bem" << static_cast<int>(PortDataKind::Bem);
    mne::test::new_row("Annotation") << "Annotation" << static_cast<int>(PortDataKind::Annotation);
    mne::test::new_row("Label") << "Label" << static_cast<int>(PortDataKind::Label);
    mne::test::new_row("RealTimeStream") << "RealTimeStream" << static_cast<int>(PortDataKind::RealTimeStream);
    mne::test::new_row("Custom") << "Custom" << static_cast<int>(PortDataKind::Custom);
}

void TestMnaSerialization::testDataKindFromString()
{
    MNE_FETCH(std::string, input);
    MNE_FETCH(int, expected);
    MNE_COMPARE(static_cast<int>(data_kind_from_string(input)), expected);
}

void TestMnaSerialization::testDataKindFromStringUnknown()
{
    MNE_COMPARE(data_kind_from_string("NonExistentKind"), PortDataKind::Custom);
    for (const char* other : {"Info", "FilePath", "DirectoryPath"})
        MNE_COMPARE(data_kind_from_string(other), PortDataKind::Custom);

    // Every role and kind survives its string form; kinds also read back from their snake_case spelling
    for (int r = static_cast<int>(ProjectFileRole::Raw); r <= static_cast<int>(ProjectFileRole::Custom); ++r) {
        const auto role = static_cast<ProjectFileRole>(r);
        MNE_COMPARE(file_role_from_string(to_string(role)), role);
    }
    for (int k = static_cast<int>(PortDataKind::FiffRaw); k <= static_cast<int>(PortDataKind::Custom); ++k) {
        const auto kind = static_cast<PortDataKind>(k);
        MNE_COMPARE(data_kind_from_string(to_string(kind)), kind);
        MNE_COMPARE(data_kind_from_string(data_kind_key(kind)), kind);
    }
}

//=============================================================================================================
// ProjectFileRef — embedded data
//=============================================================================================================

void TestMnaSerialization::testFileRefEmbeddedJsonRoundTrip()
{
    ProjectFileRef original;
    original.role = ProjectFileRole::Surface;
    original.path = "sub-01/anat/lh.pial";
    original.format = "pial";
    original.size_bytes = 12345;
    original.embedded = true;
    original.data = bytes({0x00, 0x01, 0x02, 0x03, 0xFF, 0xFE, 0xFD});
    original.sha256 = "abc123def456";

    JSONObject json = original.to_json();
    MNE_VERIFY(json.contains("data"));
    MNE_VERIFY(json["embedded"].to_bool());

    ProjectFileRef restored = ProjectFileRef::from_json(json);
    MNE_COMPARE(restored.role, original.role);
    MNE_COMPARE(restored.path, original.path);
    MNE_COMPARE(restored.embedded, true);
    MNE_COMPARE(restored.data, original.data);
    MNE_COMPARE(restored.size_bytes, original.size_bytes);
    MNE_COMPARE(restored.sha256, original.sha256);
}

void TestMnaSerialization::testFileRefEmbeddedCborRoundTrip()
{
    ProjectFileRef original;
    original.role = ProjectFileRole::Bem;
    original.path = "sub-01/bem/sample-bem.fif";
    original.format = "fif";
    original.size_bytes = 99999;
    original.embedded = true;
    original.data.assign(1024, std::byte{'X'}); // 1KB of 'X'

    CBORMap cbor = original.to_cbor();
    ProjectFileRef restored = ProjectFileRef::from_cbor(cbor);
    MNE_COMPARE(restored.role, original.role);
    MNE_COMPARE(restored.path, original.path);
    MNE_COMPARE(restored.embedded, true);
    MNE_COMPARE(restored.data.size(), std::size_t(1024));
    MNE_COMPARE(restored.data, original.data);
}

void TestMnaSerialization::testFileRefEmbeddedLargeData()
{
    // Test with 100KB of random-ish data to verify base64/cbor handling at scale
    std::vector<std::byte> largeData(100 * 1024);
    for (std::size_t i = 0; i < largeData.size(); ++i)
        largeData[i] = static_cast<std::byte>(i % 256);

    ProjectFileRef ref;
    ref.role = ProjectFileRole::Raw;
    ref.path = "large_file.fif";
    ref.embedded = true;
    ref.data = largeData;
    ref.size_bytes = static_cast<std::int64_t>(largeData.size());

    // JSON round-trip
    JSONObject json = ref.to_json();
    ProjectFileRef fromJ = ProjectFileRef::from_json(json);
    MNE_COMPARE(fromJ.data.size(), largeData.size());
    MNE_COMPARE(fromJ.data, largeData);

    // CBOR round-trip
    CBORMap cbor = ref.to_cbor();
    ProjectFileRef fromC = ProjectFileRef::from_cbor(cbor);
    MNE_COMPARE(fromC.data.size(), largeData.size());
    MNE_COMPARE(fromC.data, largeData);
}

void TestMnaSerialization::testFileRefNonEmbeddedHasNoData()
{
    ProjectFileRef ref;
    ref.role = ProjectFileRole::Forward;
    ref.path = "fwd.fif";
    ref.embedded = false;
    ref.data.clear();

    JSONObject json = ref.to_json();
    MNE_VERIFY(!json.contains("data"));

    ProjectFileRef restored = ProjectFileRef::from_json(json);
    MNE_COMPARE(restored.embedded, false);
    MNE_VERIFY(restored.data.empty());
}

//=============================================================================================================
// PipelinePort — stream and cached result fields
//=============================================================================================================

void TestMnaSerialization::testPortStreamFieldsJson()
{
    PipelinePort port;
    port.name = "raw_stream";
    port.data_kind = PortDataKind::RealTimeStream;
    port.direction = PortDirection::Input;
    port.stream_protocol = "lsl";
    port.stream_endpoint = "type='EEG'";
    port.stream_buffer_ms = 5000;

    JSONObject json = port.to_json();
    PipelinePort restored = PipelinePort::from_json(json);

    MNE_COMPARE(restored.stream_protocol, "lsl");
    MNE_COMPARE(restored.stream_endpoint, "type='EEG'");
    MNE_COMPARE(restored.stream_buffer_ms, 5000);
}

void TestMnaSerialization::testPortStreamFieldsCbor()
{
    PipelinePort port;
    port.name = "fiff_rt";
    port.data_kind = PortDataKind::RealTimeStream;
    port.direction = PortDirection::Output;
    port.stream_protocol = "fiff-rt";
    port.stream_endpoint = "localhost:4217";
    port.stream_buffer_ms = 2000;

    CBORMap cbor = port.to_cbor();
    PipelinePort restored = PipelinePort::from_cbor(cbor);

    MNE_COMPARE(restored.stream_protocol, "fiff-rt");
    MNE_COMPARE(restored.stream_endpoint, "localhost:4217");
    MNE_COMPARE(restored.stream_buffer_ms, 2000);
}

void TestMnaSerialization::testPortCachedResultFields()
{
    PipelinePort port;
    port.name = "inverse";
    port.data_kind = PortDataKind::Inverse;
    port.direction = PortDirection::Output;
    port.cached_result_path = "/tmp/inv_cache.fif";
    port.cached_result_hash = "sha256:aabbccdd";

    JSONObject json = port.to_json();
    PipelinePort restored = PipelinePort::from_json(json);

    MNE_COMPARE(restored.cached_result_path, "/tmp/inv_cache.fif");
    MNE_COMPARE(restored.cached_result_hash, "sha256:aabbccdd");
}

//=============================================================================================================
// PipelineScript
//=============================================================================================================

void TestMnaSerialization::testScriptDefaults()
{
    PipelineScript script;
    MNE_VERIFY(script.language.empty());
    MNE_VERIFY(script.interpreter.empty());
    MNE_VERIFY(script.interpreter_args.empty());
    MNE_VERIFY(script.code.empty());
    MNE_VERIFY(script.source_uri.empty());
    MNE_VERIFY(script.code_sha256.empty());
    MNE_COMPARE(script.keep_temp_file, false);
}

void TestMnaSerialization::testScriptJsonRoundTrip()
{
    PipelineScript original;
    original.language = "python";
    original.interpreter = "python3";
    original.interpreter_args = {"-u", "--no-site"};
    original.code = "import mne\nprint('hello')";
    original.source_uri = "file:///lab/scripts/hello.py";
    original.code_sha256 = "deadbeef1234";
    original.keep_temp_file = true;

    JSONObject json = original.to_json();
    PipelineScript restored = PipelineScript::from_json(json);

    MNE_COMPARE(restored.language, original.language);
    MNE_COMPARE(restored.interpreter, original.interpreter);
    MNE_COMPARE(restored.interpreter_args, original.interpreter_args);
    MNE_COMPARE(restored.code, original.code);
    MNE_COMPARE(restored.source_uri, original.source_uri);
    MNE_COMPARE(restored.code_sha256, original.code_sha256);
    MNE_COMPARE(restored.keep_temp_file, true);
}

void TestMnaSerialization::testScriptCborRoundTrip()
{
    PipelineScript original;
    original.language = "shell";
    original.interpreter = "/bin/bash";
    original.code = "echo 'test'";
    original.keep_temp_file = false;

    CBORMap cbor = original.to_cbor();
    PipelineScript restored = PipelineScript::from_cbor(cbor);

    MNE_COMPARE(restored.language, original.language);
    MNE_COMPARE(restored.interpreter, original.interpreter);
    MNE_COMPARE(restored.code, original.code);
    MNE_COMPARE(restored.keep_temp_file, false);
}

void TestMnaSerialization::testScriptWithAllFields()
{
    PipelineScript script;
    script.language = "r";
    script.interpreter = "Rscript";
    script.interpreter_args = {"--vanilla"};
    script.code = "library(tidyverse)\nprint('R script')";
    script.source_uri = "file:///scripts/analysis.R";
    script.code_sha256 = "abcdef0123456789";
    script.keep_temp_file = true;

    // JSON
    JSONObject json = script.to_json();
    PipelineScript rJ = PipelineScript::from_json(json);
    MNE_COMPARE(rJ.language, "r");
    MNE_COMPARE(rJ.interpreter_args.size(), std::size_t(1));
    MNE_COMPARE(rJ.interpreter_args.front(), "--vanilla");

    // CBOR
    CBORMap cbor = script.to_cbor();
    PipelineScript rC = PipelineScript::from_cbor(cbor);
    MNE_COMPARE(rC.language, "r");
    MNE_COMPARE(rC.code_sha256, "abcdef0123456789");
}

//=============================================================================================================
// ProjectVerificationCheck
//=============================================================================================================

void TestMnaSerialization::testVerificationCheckJsonRoundTrip()
{
    ProjectVerificationCheck check;
    check.id = "cov_posdef";
    check.description = "Covariance matrix must be positive-definite";
    check.phase = "post";
    check.expression = "rank(covariance) > 0";
    check.severity = "error";
    check.on_fail = "Recompute noise covariance with longer data";

    JSONObject json = check.to_json();
    ProjectVerificationCheck restored = ProjectVerificationCheck::from_json(json);

    MNE_COMPARE(restored.id, check.id);
    MNE_COMPARE(restored.description, check.description);
    MNE_COMPARE(restored.phase, "post");
    MNE_COMPARE(restored.expression, check.expression);
    MNE_COMPARE(restored.severity, "error");
    MNE_COMPARE(restored.on_fail, check.on_fail);
}

void TestMnaSerialization::testVerificationCheckCborRoundTrip()
{
    ProjectVerificationCheck check;
    check.id = "snr_threshold";
    check.description = "SNR must be above 3";
    check.phase = "post";
    check.expression = "snr >= 3.0";
    check.severity = "warning";

    CBORMap cbor = check.to_cbor();
    ProjectVerificationCheck restored = ProjectVerificationCheck::from_cbor(cbor);

    MNE_COMPARE(restored.id, "snr_threshold");
    MNE_COMPARE(restored.severity, "warning");
    MNE_COMPARE(restored.expression, "snr >= 3.0");
}

void TestMnaSerialization::testVerificationCheckWithScript()
{
    ProjectVerificationCheck check;
    check.id = "custom_validation";
    check.phase = "post";
    check.severity = "error";
    check.script.language = "python";
    check.script.code = "import sys; sys.exit(0)";

    JSONObject json = check.to_json();
    ProjectVerificationCheck restored = ProjectVerificationCheck::from_json(json);

    MNE_COMPARE(restored.script.language, "python");
    MNE_COMPARE(restored.script.code, "import sys; sys.exit(0)");
}

//=============================================================================================================
// ProjectVerificationResult
//=============================================================================================================

void TestMnaSerialization::testVerificationResultJsonRoundTrip()
{
    ProjectVerificationResult result;
    result.check_id = "cov_posdef";
    result.passed = true;
    result.severity = "error";
    result.message = "PASS: covariance is positive-definite";
    result.actual_value = 64;
    result.evaluated_at = utc(2026, 4, 19, 12, 0, 0);

    JSONObject json = result.to_json();
    ProjectVerificationResult restored = ProjectVerificationResult::from_json(json);

    MNE_COMPARE(restored.check_id, "cov_posdef");
    MNE_COMPARE(restored.passed, true);
    MNE_COMPARE(restored.severity, "error");
    MNE_COMPARE(restored.message, result.message);
    MNE_COMPARE(restored.actual_value.to_int(), 64);
}

void TestMnaSerialization::testVerificationResultCborRoundTrip()
{
    ProjectVerificationResult result;
    result.check_id = "snr_check";
    result.passed = false;
    result.severity = "warning";
    result.message = "FAIL [warning]: SNR = 1.5 < 3.0";
    result.actual_value = 1.5;
    result.evaluated_at = now();

    CBORMap cbor = result.to_cbor();
    ProjectVerificationResult restored = ProjectVerificationResult::from_cbor(cbor);

    MNE_COMPARE(restored.check_id, "snr_check");
    MNE_COMPARE(restored.passed, false);
    MNE_COMPARE(restored.severity, "warning");
}

//=============================================================================================================
// Provenance
//=============================================================================================================

void TestMnaSerialization::testProvenanceJsonRoundTrip()
{
    Provenance prov;
    prov.mne_cpp_version = "2.2.0";
    prov.compiler_info = "AppleClang 16.0.0";
    prov.os_info = "macOS 15.4 arm64";
    prov.host_name = "lab-workstation";
    prov.wall_time_ms = 12345;
    prov.peak_memory_bytes = 256 * 1024 * 1024;
    prov.random_seed = 42;
    prov.started_at = utc(2026, 4, 19, 10, 0, 0);
    prov.finished_at = utc(2026, 4, 19, 10, 0, 12);

    prov.input_hashes["raw"] = "sha256:aabb";
    prov.input_hashes["noise_cov"] = "sha256:ccdd";
    prov.resolved_attributes["lambda2"] = 0.111;
    prov.resolved_attributes["method"] = "dSPM";

    JSONObject json = prov.to_json();
    Provenance restored = Provenance::from_json(json);

    MNE_COMPARE(restored.mne_cpp_version, "2.2.0");
    MNE_COMPARE(restored.compiler_info, "AppleClang 16.0.0");
    MNE_COMPARE(restored.host_name, "lab-workstation");
    MNE_COMPARE(restored.wall_time_ms, std::int64_t(12345));
    MNE_COMPARE(restored.peak_memory_bytes, std::int64_t(256 * 1024 * 1024));
    MNE_COMPARE(restored.random_seed, std::int64_t(42));
    MNE_COMPARE(restored.input_hashes.size(), std::size_t(2));
    MNE_COMPARE(restored.input_hashes["raw"], "sha256:aabb");
    MNE_COMPARE(restored.resolved_attributes["method"].to_std_string(), std::string("dSPM"));
}

void TestMnaSerialization::testProvenanceCborRoundTrip()
{
    Provenance prov;
    prov.mne_cpp_version = "2.2.0";
    prov.wall_time_ms = 9876;
    prov.external_tool_version = "FreeSurfer 7.4.1";

    CBORMap cbor = prov.to_cbor();
    Provenance restored = Provenance::from_cbor(cbor);

    MNE_COMPARE(restored.mne_cpp_version, "2.2.0");
    MNE_COMPARE(restored.wall_time_ms, std::int64_t(9876));
    MNE_COMPARE(restored.external_tool_version, "FreeSurfer 7.4.1");
}

void TestMnaSerialization::testProvenanceAllFields()
{
    Provenance prov;
    prov.mne_cpp_version = "2.2.0";
    prov.compiler_info = "GCC 13.2";
    prov.os_info = "Ubuntu 24.04 x86_64";
    prov.host_name = "cluster-node-01";
    prov.external_tool_version = "Python 3.11.5";
    prov.started_at = now();
    prov.finished_at = now() + std::chrono::seconds(60);
    prov.wall_time_ms = 60000;
    prov.peak_memory_bytes = 1024 * 1024 * 1024;
    prov.random_seed = 12345;
    prov.input_hashes["epochs"] = "sha256:1111";
    prov.resolved_attributes["n_components"] = 20;

    // JSON round-trip
    JSONObject json = prov.to_json();
    Provenance rJ = Provenance::from_json(json);
    MNE_COMPARE(rJ.host_name, "cluster-node-01");
    MNE_COMPARE(rJ.external_tool_version, "Python 3.11.5");
    MNE_COMPARE(rJ.peak_memory_bytes, std::int64_t(1024 * 1024 * 1024));

    // CBOR round-trip
    CBORMap cbor = prov.to_cbor();
    Provenance rC = Provenance::from_cbor(cbor);
    MNE_COMPARE(rC.os_info, "Ubuntu 24.04 x86_64");
    MNE_COMPARE(rC.random_seed, std::int64_t(12345));
}

//=============================================================================================================
// ProjectVerification (composite)
//=============================================================================================================

void TestMnaSerialization::testVerificationJsonRoundTrip()
{
    ProjectVerification verif;
    verif.explanation = "Compute dSPM inverse solution";

    ProjectVerificationCheck check1;
    check1.id = "cov_check";
    check1.phase = "pre";
    check1.expression = "has_cov == true";
    check1.severity = "error";
    verif.checks.push_back(check1);

    ProjectVerificationResult preRes;
    preRes.check_id = "cov_check";
    preRes.passed = true;
    preRes.severity = "error";
    preRes.message = "PASS";
    verif.pre_results.push_back(preRes);

    verif.provenance.mne_cpp_version = "2.2.0";
    verif.provenance.wall_time_ms = 5000;

    JSONObject json = verif.to_json();
    ProjectVerification restored = ProjectVerification::from_json(json);

    MNE_COMPARE(restored.explanation, "Compute dSPM inverse solution");
    MNE_COMPARE(restored.checks.size(), std::size_t(1));
    MNE_COMPARE(restored.checks[0].id, "cov_check");
    MNE_COMPARE(restored.pre_results.size(), std::size_t(1));
    MNE_COMPARE(restored.pre_results[0].passed, true);
    MNE_COMPARE(restored.provenance.mne_cpp_version, "2.2.0");
}

void TestMnaSerialization::testVerificationCborRoundTrip()
{
    ProjectVerification verif;
    verif.explanation = "BEM solution check";

    ProjectVerificationCheck check;
    check.id = "mesh_closed";
    check.phase = "post";
    check.severity = "error";
    verif.checks.push_back(check);

    ProjectVerificationResult postRes;
    postRes.check_id = "mesh_closed";
    postRes.passed = true;
    postRes.severity = "error";
    verif.post_results.push_back(postRes);

    CBORMap cbor = verif.to_cbor();
    ProjectVerification restored = ProjectVerification::from_cbor(cbor);

    MNE_COMPARE(restored.explanation, "BEM solution check");
    MNE_COMPARE(restored.checks.size(), std::size_t(1));
    MNE_COMPARE(restored.post_results.size(), std::size_t(1));
}

void TestMnaSerialization::testVerificationRoundTripsEveryField()
{
    const UtcTime t0 = utc(2026, 10, 12, 9, 30, 15, 250);
    ProjectVerification full;
    full.explanation = "Inverse operator checks";
    ProjectVerificationCheck check;
    check.id = "cov_posdef";
    check.description = "Covariance matrix must be positive-definite";
    check.phase = "pre";
    check.expression = "rank > 0";
    check.script.language = "python";
    check.script.interpreter = "python3";
    check.script.interpreter_args = {"-u"};
    check.script.code = "import sys; sys.exit(0)";
    check.script.source_uri = "file:///lab/check.py";
    check.script.code_sha256 = "abc123";
    check.script.keep_temp_file = true;
    check.severity = "warning";
    check.on_fail = "Regularize the covariance";
    full.checks = {check, ProjectVerificationCheck()};
    ProjectVerificationResult pre;
    pre.check_id = "cov_posdef";
    pre.passed = true;
    pre.severity = "warning";
    pre.message = "PASS: rank > 0";
    pre.actual_value = 305;
    pre.evaluated_at = t0;
    ProjectVerificationResult post;
    post.check_id = "sol_finite";
    post.message = "FAIL [error]: not finite";
    post.actual_value = "nan";
    full.pre_results = {pre};
    full.post_results = {post, ProjectVerificationResult()};
    Provenance& prov = full.provenance;
    prov.input_hashes = {{"fwd", "sha256:1"}, {"cov", "sha256:2"}};
    prov.resolved_attributes = {{"snr", 3.0}, {"method", "dSPM"}, {"pick_ori", nullptr}};
    prov.mne_cpp_version = "2.4.0";
    prov.compiler_info = "AppleClang 17";
    prov.os_info = "macOS 26 arm64";
    prov.host_name = "lab-01";
    prov.external_tool_version = "mne 1.11.0";
    prov.started_at = t0;
    prov.finished_at = t0 + std::chrono::milliseconds(1500);
    prov.wall_time_ms = 1500;
    prov.peak_memory_bytes = 123456789;
    prov.random_seed = 0;

    const auto same = [](const ProjectVerification& a, const ProjectVerification& b) {
        MNE_COMPARE(b.explanation, a.explanation);
        MNE_COMPARE(b.checks.size(), a.checks.size());
        for (std::size_t i = 0; i < a.checks.size(); ++i) {
            const ProjectVerificationCheck &x = a.checks[i], &y = b.checks[i];
            MNE_COMPARE(y.id, x.id);
            MNE_COMPARE(y.description, x.description);
            MNE_COMPARE(y.phase, x.phase);
            MNE_COMPARE(y.expression, x.expression);
            MNE_COMPARE(y.severity, x.severity);
            MNE_COMPARE(y.on_fail, x.on_fail);
            MNE_COMPARE(y.script.language, x.script.language);
            MNE_COMPARE(y.script.interpreter, x.script.interpreter);
            MNE_COMPARE(y.script.interpreter_args, x.script.interpreter_args);
            MNE_COMPARE(y.script.code, x.script.code);
            MNE_COMPARE(y.script.source_uri, x.script.source_uri);
            MNE_COMPARE(y.script.code_sha256, x.script.code_sha256);
            MNE_COMPARE(y.script.keep_temp_file, x.script.keep_temp_file);
        }
        for (const auto& [as, bs] : {std::pair{&a.pre_results, &b.pre_results}, std::pair{&a.post_results, &b.post_results}}) {
            MNE_COMPARE(bs->size(), as->size());
            for (std::size_t i = 0; i < as->size(); ++i) {
                const ProjectVerificationResult &x = as->at(i), &y = bs->at(i);
                MNE_COMPARE(y.check_id, x.check_id);
                MNE_COMPARE(y.passed, x.passed);
                MNE_COMPARE(y.severity, x.severity);
                MNE_COMPARE(y.message, x.message);
                MNE_COMPARE(y.actual_value, x.actual_value);
                MNE_COMPARE(y.evaluated_at, x.evaluated_at);
            }
        }
        const Provenance &x = a.provenance, &y = b.provenance;
        MNE_COMPARE(y.input_hashes, x.input_hashes);
        MNE_COMPARE(y.resolved_attributes, x.resolved_attributes);
        MNE_COMPARE(y.mne_cpp_version, x.mne_cpp_version);
        MNE_COMPARE(y.compiler_info, x.compiler_info);
        MNE_COMPARE(y.os_info, x.os_info);
        MNE_COMPARE(y.host_name, x.host_name);
        MNE_COMPARE(y.external_tool_version, x.external_tool_version);
        MNE_COMPARE(y.started_at, x.started_at);
        MNE_COMPARE(y.finished_at, x.finished_at);
        MNE_COMPARE(y.wall_time_ms, x.wall_time_ms);
        MNE_COMPARE(y.peak_memory_bytes, x.peak_memory_bytes);
        MNE_COMPARE(y.random_seed, x.random_seed);
    };
    for (const ProjectVerification& v : {full, ProjectVerification()}) {
        same(v, ProjectVerification::from_json(v.to_json()));
        if (mne::test::current_test_failed())
            return;
        same(v, ProjectVerification::from_cbor(v.to_cbor()));
        if (mne::test::current_test_failed())
            return;
    }
}

//=============================================================================================================
// PipelineNode with IPC / Script exec modes and verification
//=============================================================================================================

void TestMnaSerialization::testNodeExecModeIpcJson()
{
    PipelineNode node;
    node.id = "freesurfer_recon";
    node.op_type = "recon_all";
    node.exec_mode = ExecutionMode::Ipc;
    node.ipc_command = "recon-all";
    node.ipc_args = {"-s", "sub-01", "-all"};
    node.ipc_work_dir = "/data/freesurfer";
    node.ipc_transport = "subprocess";

    JSONObject json = node.to_json();
    PipelineNode restored = PipelineNode::from_json(json);

    MNE_COMPARE(restored.exec_mode, ExecutionMode::Ipc);
    MNE_COMPARE(restored.ipc_command, "recon-all");
    MNE_COMPARE(restored.ipc_args.size(), std::size_t(3));
    MNE_COMPARE(restored.ipc_work_dir, "/data/freesurfer");
    MNE_COMPARE(restored.ipc_transport, "subprocess");
}

void TestMnaSerialization::testNodeExecModeScriptJson()
{
    PipelineNode node;
    node.id = "py_bandpass";
    node.op_type = "custom_filter";
    node.exec_mode = ExecutionMode::Script;
    node.script.language = "python";
    node.script.interpreter = "python3";
    node.script.code = "import mne\nraw.filter(1, 40)";

    JSONObject json = node.to_json();
    PipelineNode restored = PipelineNode::from_json(json);

    MNE_COMPARE(restored.exec_mode, ExecutionMode::Script);
    MNE_COMPARE(restored.script.language, "python");
    MNE_COMPARE(restored.script.code, "import mne\nraw.filter(1, 40)");
}

void TestMnaSerialization::testNodeExecModeCbor_data()
{
    mne::test::add_column<int>("exec_mode");
    mne::test::add_column<std::string>("label");

    mne::test::new_row("Batch") << static_cast<int>(ExecutionMode::Batch) << "Batch";
    mne::test::new_row("Stream") << static_cast<int>(ExecutionMode::Stream) << "Stream";
    mne::test::new_row("Ipc") << static_cast<int>(ExecutionMode::Ipc) << "Ipc";
    mne::test::new_row("Script") << static_cast<int>(ExecutionMode::Script) << "Script";
}

void TestMnaSerialization::testNodeExecModeCbor()
{
    MNE_FETCH(int, exec_mode);

    PipelineNode node;
    node.id = "test_node";
    node.op_type = "test_op";
    node.exec_mode = static_cast<ExecutionMode>(exec_mode);

    CBORMap cbor = node.to_cbor();
    PipelineNode restored = PipelineNode::from_cbor(cbor);

    MNE_COMPARE(static_cast<int>(restored.exec_mode), exec_mode);
}

void TestMnaSerialization::testNodeRoundTripsEveryField_data()
{
    mne::test::add_column<int>("exec_mode");
    mne::test::add_column<bool>("cbor");

    const std::pair<const char*, ExecutionMode> modes[] = {{"batch", ExecutionMode::Batch},
                                                           {"stream", ExecutionMode::Stream},
                                                           {"ipc", ExecutionMode::Ipc},
                                                           {"script", ExecutionMode::Script}};
    for (const auto& [name, mode] : modes) {
        mne::test::add_row("%s-json", name) << static_cast<int>(mode) << false;
        mne::test::add_row("%s-cbor", name) << static_cast<int>(mode) << true;
    }
}

void TestMnaSerialization::testNodeRoundTripsEveryField()
{
    MNE_FETCH(int, exec_mode);
    MNE_FETCH(bool, cbor);

    PipelineNode node;
    node.id = "node";
    node.op_type = "op";
    node.exec_mode = static_cast<ExecutionMode>(exec_mode);
    node.attributes = {{"lambda", 0.1}, {"method", "dSPM"}};
    node.ipc_command = "tool";
    node.ipc_args = {"--in", "{{input}}"};
    node.ipc_work_dir = "/tmp";
    node.ipc_transport = "stdio";
    node.script.language = "python";
    node.script.interpreter = "python3";
    node.script.code = "print(1)";
    node.tool_version = "2.4.0";
    node.executed_at = utc(2026, 10, 19, 12, 30, 0);
    node.dirty = false;
    node.extras.insert("x_custom", 42);

    for (int kind = 0; kind <= static_cast<int>(PortDataKind::Custom); ++kind) {
        PipelinePort port;
        port.name = std::format("p{}", kind);
        port.data_kind = static_cast<PortDataKind>(kind);
        port.direction = kind % 2 ? PortDirection::Output : PortDirection::Input;
        port.source_node_id = "upstream";
        port.source_port_name = "out";
        port.stream_protocol = "lsl";
        port.stream_endpoint = "type='EEG'";
        port.stream_buffer_ms = 100 + kind;
        port.cached_result_path = "cache.fif";
        port.cached_result_hash = "sha256:abc";
        port.extras.insert("x_port", kind);
        (kind % 2 ? node.outputs : node.inputs).push_back(port);
    }

    const PipelineNode restored = cbor ? PipelineNode::from_cbor(node.to_cbor()) : PipelineNode::from_json(node.to_json());

    // Fields that are only written for the matching exec mode do not survive the others.
    const bool ipc = node.exec_mode == ExecutionMode::Ipc;
    MNE_COMPARE(restored.ipc_args, ipc ? node.ipc_args : StringList());
    MNE_COMPARE(restored.script.code, node.exec_mode == ExecutionMode::Script ? node.script.code : std::string());
    MNE_COMPARE(restored.executed_at, node.executed_at);
    MNE_COMPARE(restored.dirty, false);
    MNE_COMPARE(restored.extras["x_custom"].to_int(), 42);
    MNE_COMPARE(restored.attributes, node.attributes);
    MNE_COMPARE(restored.inputs.size() + restored.outputs.size(), static_cast<std::size_t>(PortDataKind::Custom) + 1);
    for (const std::vector<PipelinePort>* ports : {&node.inputs, &node.outputs}) {
        const std::vector<PipelinePort>& got = ports == &node.inputs ? restored.inputs : restored.outputs;
        for (std::size_t i = 0; i < ports->size(); ++i)
            MNE_COMPARE(got[i].to_json(), (*ports)[i].to_json());
    }
}

void TestMnaSerialization::testNodeWithVerificationRoundTrip()
{
    PipelineNode node;
    node.id = "inverse_compute";
    node.op_type = "mne_compute_mne";
    node.tool_version = "2.2.0";
    node.executed_at = now();
    node.dirty = true;

    // Add verification
    ProjectVerificationCheck check;
    check.id = "inv_rank";
    check.phase = "post";
    check.expression = "rank > 0";
    check.severity = "error";
    node.verification.checks.push_back(check);
    node.verification.explanation = "MNE inverse computation";
    node.verification.provenance.mne_cpp_version = "2.2.0";

    // JSON
    JSONObject json = node.to_json();
    PipelineNode rJ = PipelineNode::from_json(json);
    MNE_COMPARE(rJ.verification.explanation, "MNE inverse computation");
    MNE_COMPARE(rJ.verification.checks.size(), std::size_t(1));
    MNE_COMPARE(rJ.dirty, true);

    // CBOR
    CBORMap cbor = node.to_cbor();
    PipelineNode rC = PipelineNode::from_cbor(cbor);
    MNE_COMPARE(rC.verification.checks[0].id, "inv_rank");
    MNE_COMPARE(rC.verification.provenance.mne_cpp_version, "2.2.0");
}

//=============================================================================================================
// ParameterBinding
//=============================================================================================================

void TestMnaSerialization::testParamBindingDefaults()
{
    ParameterBinding binding;
    MNE_VERIFY(binding.target_path.empty());
    MNE_VERIFY(binding.expression.empty());
    MNE_VERIFY(binding.trigger.empty());
    MNE_COMPARE(binding.period_ms, 0);
    MNE_VERIFY(binding.dependencies.empty());
}

void TestMnaSerialization::testParamBindingJsonRoundTrip()
{
    ParameterBinding binding;
    binding.target_path = "inverse_compute/lambda2";
    binding.expression = "clamp(ref('noise_est/snr') * 0.1, 0.01, 1.0)";
    binding.trigger = "on_change";
    binding.period_ms = 0;
    binding.dependencies = {"noise_est/snr"};

    JSONObject json = binding.to_json();
    ParameterBinding restored = ParameterBinding::from_json(json);

    MNE_COMPARE(restored.target_path, binding.target_path);
    MNE_COMPARE(restored.expression, binding.expression);
    MNE_COMPARE(restored.trigger, "on_change");
    MNE_COMPARE(restored.dependencies.size(), std::size_t(1));
    MNE_COMPARE(restored.dependencies.front(), "noise_est/snr");
}

void TestMnaSerialization::testParamBindingCborRoundTrip()
{
    ParameterBinding binding;
    binding.target_path = "filter/cutoff_hz";
    binding.expression = "40.0";
    binding.trigger = "periodic";
    binding.period_ms = 1000;
    binding.dependencies = {"input/sfreq", "input/nfft"};

    CBORMap cbor = binding.to_cbor();
    ParameterBinding restored = ParameterBinding::from_cbor(cbor);

    MNE_COMPARE(restored.target_path, "filter/cutoff_hz");
    MNE_COMPARE(restored.trigger, "periodic");
    MNE_COMPARE(restored.period_ms, 1000);
    MNE_COMPARE(restored.dependencies.size(), std::size_t(2));

    // Both encodings store a period only for a periodic trigger with one, and dependencies only when there are some
    binding.dependencies.clear();
    for (const std::string trigger : {"periodic", "on_change"}) {
        binding.trigger = trigger;
        for (const int period : {0, 250}) {
            binding.period_ms = period;
            const int stored = trigger == "periodic" ? period : 0;
            MNE_COMPARE(binding.to_cbor().contains("period_ms"), stored > 0);
            MNE_COMPARE(binding.to_json().contains("period_ms"), stored > 0);
            MNE_COMPARE(ParameterBinding::from_cbor(binding.to_cbor()).period_ms, stored);
            MNE_COMPARE(ParameterBinding::from_json(binding.to_json()).period_ms, stored);
            MNE_VERIFY(!binding.to_cbor().contains("dependencies"));
            MNE_VERIFY(!binding.to_json().contains("dependencies"));
        }
    }
}

//=============================================================================================================
// ParameterTree
//=============================================================================================================

void TestMnaSerialization::testParamTreeSetGet()
{
    ParameterTree tree;
    tree.set_param("inverse/lambda2", 0.111);
    tree.set_param("inverse/method", "dSPM");
    tree.set_param("filter/lfreq", 1.0);

    MNE_COMPARE(tree.param("inverse/lambda2").to_double(), 0.111);
    MNE_COMPARE(tree.param("inverse/method").to_std_string(), std::string("dSPM"));
    MNE_COMPARE(tree.param("filter/lfreq").to_double(), 1.0);
    MNE_VERIFY(tree.param("nonexistent").is_undefined());
}

void TestMnaSerialization::testParamTreeHasParam()
{
    ParameterTree tree;
    MNE_VERIFY(!tree.has_param("x"));
    tree.set_param("x", 42);
    MNE_VERIFY(tree.has_param("x"));
}

void TestMnaSerialization::testParamTreeAllPaths()
{
    ParameterTree tree;
    tree.set_param("a/b", 1);
    tree.set_param("a/c", 2);
    tree.set_param("d", 3);

    MNE_COMPARE(tree.all_paths(), (StringList{"a/b", "a/c", "d"}));
}

void TestMnaSerialization::testParamTreeBindings()
{
    ParameterTree tree;

    ParameterBinding b1;
    b1.target_path = "node1/attr1";
    b1.expression = "42";
    b1.trigger = "manual";
    tree.add_binding(b1);

    MNE_VERIFY(tree.has_binding("node1/attr1"));
    MNE_COMPARE(tree.bindings().size(), 1);

    tree.remove_binding("node1/attr1");
    MNE_VERIFY(!tree.has_binding("node1/attr1"));
    MNE_COMPARE(tree.bindings().size(), 0);
}

void TestMnaSerialization::testParamTreeEvaluateExpression()
{
    ParameterTree tree;

    // ref() expression that looks up from results map
    JSONObject results;
    results["step1::output"] = 42;

    const JSONValue val = tree.evaluate_expression("ref('step1::output')", results);
    MNE_COMPARE(val.to_int(), 42);

    // An unresolved ref stays unresolved inside functions instead of evaluating as 0
    MNE_VERIFY(tree.evaluate_expression("clamp(ref('missing::out') * 2, 1, 5)", results).is_undefined());

    tree.set_param("p/gain", 2.0);
    results["a::x"] = 3.0;
    results["zero"] = 0.0;
    auto eval = [&](std::string_view expr) {
        return tree.evaluate_expression(expr, results);
    };

    const std::pair<std::string_view, bool> comparisons[] = {
        {"1 < 2", true}, {"4 < 3", false}, {"2 <= 2", true}, {"3 >= 4", false}, {"2 == 2", true}, {"2 != 2", false}, {"5 > 4", true}, {"ref('a::x') > 2", true}, {"p/gain >= 2.5", false}, {" true ", true}, {"false", false}};
    for (const auto& c : comparisons) {
        const JSONValue v = eval(c.first);
        MNE_VERIFY(v.is_bool());
        MNE_COMPARE(v.to_bool(), c.second);
    }
    MNE_VERIFY(eval("ref('nope') > 1").is_undefined());
    MNE_VERIFY(eval("1 < ref('nope')").is_undefined());

    const std::pair<std::string_view, double> numeric[] = {
        {"ref('p/gain')", 2.0}, {"clamp(ref('a::x'), 0, 1)", 1.0}, {"clamp(-5, 0, 1)", 0.0}, {"clamp(0.5, 0, 1)", 0.5}, {"scale(ref('a::x'), 0.5)", 1.5}, {"threshold(ref('a::x'), 2.5, 10, 20)", 10.0}, {"threshold(ref('a::x'), 3.5, 10, 20)", 20.0}, {"lerp(0, 10, 0.25)", 2.5}, {" 1e-3 ", 1e-3}, {"p/gain", 2.0}, {"a::x", 3.0}, {"ref('a::x') * 4", 12.0}, {"1 / (ref('a::x') + 1)", 0.25}, {"ref('a::x') + 0.5", 3.5}};
    for (const auto& n : numeric) {
        const JSONValue v = eval(n.first);
        MNE_VERIFY2(v.is_number(), n.first.data());
        MNE_COMPARE(v.to_double(), n.second);
    }

    const std::string_view invalid[] = {"scale(ref('nope'), 2)", "threshold(ref('nope'), 1, 2, 3)", "lerp(0, 10, ref('nope'))", "unknown_name",
                                        "ref('nope') * 4", "2 / (ref('zero'))", "2 / (ref('nope'))", "ref('nope') + 1", "foo bar"};
    for (const std::string_view expr : invalid) {
        MNE_VERIFY2(eval(expr).is_undefined(), expr.data());
    }
}

void TestMnaSerialization::testParamTreeEvaluateBindings()
{
    ParameterTree tree;
    tree.set_param("out/d", 5.0);

    const std::vector<StringList> specs = {{"out/a", "ref('a::x') * 2", "on_change"},
                                           {"out/b", "ref('nope')", "on_change"},
                                           {"out/c", "7", "manual"},
                                           {"out/d", "5", "periodic"}};
    for (const StringList& s : specs) {
        ParameterBinding b;
        b.target_path = s[0];
        b.expression = s[1];
        b.trigger = s[2];
        tree.add_binding(b);
    }

    JSONObject results;
    results["a::x"] = 3.0;
    MNE_COMPARE(tree.evaluate(results), StringList{"out/a"});
    MNE_COMPARE(tree.param("out/a").to_double(), 6.0);
    MNE_VERIFY(!tree.has_param("out/b"));
    MNE_VERIFY(!tree.has_param("out/c"));
    MNE_COMPARE(tree.param("out/d").to_double(), 5.0);
    MNE_VERIFY(tree.evaluate(results).empty());
}

void TestMnaSerialization::testParamTreeJsonRoundTrip()
{
    ParameterTree tree;
    tree.set_param("inverse/lambda2", 0.111);
    tree.set_param("inverse/method", "dSPM");

    ParameterBinding b;
    b.target_path = "inverse/snr";
    b.expression = "3.0";
    b.trigger = "manual";
    tree.add_binding(b);

    JSONObject json = tree.to_json();
    ParameterTree restored = ParameterTree::from_json(json);

    // Unbound params survive round-trip
    MNE_COMPARE(restored.param("inverse/lambda2").to_double(), 0.111);
    MNE_COMPARE(restored.param("inverse/method").to_std_string(), std::string("dSPM"));
    // Binding survives round-trip
    MNE_VERIFY(restored.has_binding("inverse/snr"));
}

//=============================================================================================================
// OperationSchema
//=============================================================================================================

void TestMnaSerialization::testOpSchemaValidateValidNode()
{
    OperationSchema schema;
    schema.op_type = "my_filter";

    OperationSchemaPort inPort;
    inPort.name = "raw";
    inPort.data_kind = PortDataKind::FiffRaw;
    inPort.required = true;
    schema.input_ports.push_back(inPort);

    OperationSchemaPort outPort;
    outPort.name = "filtered";
    outPort.data_kind = PortDataKind::FiffRaw;
    outPort.required = true;
    schema.output_ports.push_back(outPort);

    OperationSchemaAttribute attr;
    attr.name = "cutoff_hz";
    attr.type = OperationAttributeType::Double;
    attr.required = true;
    schema.attributes.push_back(attr);

    // Build a valid node
    PipelineNode node;
    node.op_type = "my_filter";
    PipelinePort in;
    in.name = "raw";
    in.data_kind = PortDataKind::FiffRaw;
    in.direction = PortDirection::Input;
    PipelinePort out;
    out.name = "filtered";
    out.data_kind = PortDataKind::FiffRaw;
    out.direction = PortDirection::Output;
    node.inputs.push_back(in);
    node.outputs.push_back(out);
    node.attributes["cutoff_hz"] = 40.0;

    MNE_COMPARE(schema.validate(node), StringList());
}

void TestMnaSerialization::testOpSchemaValidateMissingInput()
{
    OperationSchema schema;
    schema.op_type = "my_op";

    OperationSchemaPort reqPort;
    reqPort.name = "epochs";
    reqPort.data_kind = PortDataKind::Epochs;
    reqPort.required = true;
    schema.input_ports.push_back(reqPort);

    PipelineNode node;
    node.op_type = "my_op";
    // No inputs

    MNE_VERIFY(!schema.validate(node).empty());
}

void TestMnaSerialization::testOpSchemaValidateMissingAttribute()
{
    OperationSchema schema;
    schema.op_type = "my_op";

    OperationSchemaAttribute reqAttr;
    reqAttr.name = "n_components";
    reqAttr.type = OperationAttributeType::Int;
    reqAttr.required = true;
    schema.attributes.push_back(reqAttr);

    PipelineNode node;
    node.op_type = "my_op";
    // Missing required attribute

    MNE_VERIFY(!schema.validate(node).empty());
}

void TestMnaSerialization::testOpSchemaValidateExtraInputOk()
{
    // Extra inputs beyond schema should not fail validation
    OperationSchema schema;
    schema.op_type = "simple_op";

    PipelineNode node;
    node.op_type = "simple_op";
    PipelinePort extra;
    extra.name = "extra_input";
    extra.direction = PortDirection::Input;
    node.inputs.push_back(extra);

    MNE_VERIFY(schema.validate(node).empty());
}

//=============================================================================================================
// PipelineGraph serialization
//=============================================================================================================

void TestMnaSerialization::testGraphJsonRoundTrip()
{
    PipelineGraph graph;

    PipelineNode n1;
    n1.id = "read_raw";
    n1.op_type = "fiff_read_raw";
    PipelinePort n1out;
    n1out.name = "raw";
    n1out.data_kind = PortDataKind::FiffRaw;
    n1out.direction = PortDirection::Output;
    n1.outputs.push_back(n1out);
    graph.add_node(n1);

    PipelineNode n2;
    n2.id = "filter";
    n2.op_type = "bandpass_filter";
    PipelinePort n2in;
    n2in.name = "raw";
    n2in.data_kind = PortDataKind::FiffRaw;
    n2in.direction = PortDirection::Input;
    n2.inputs.push_back(n2in);
    PipelinePort n2out;
    n2out.name = "filtered";
    n2out.data_kind = PortDataKind::FiffRaw;
    n2out.direction = PortDirection::Output;
    n2.outputs.push_back(n2out);
    graph.add_node(n2);

    graph.connect("read_raw", "raw", "filter", "raw");

    JSONObject json = graph.to_json();
    PipelineGraph restored = PipelineGraph::from_json(json);

    MNE_COMPARE(restored.nodes().size(), 2);
    MNE_VERIFY(restored.has_node("read_raw"));
    MNE_VERIFY(restored.has_node("filter"));
}

void TestMnaSerialization::testGraphCborRoundTrip()
{
    PipelineGraph graph;

    PipelineNode n1;
    n1.id = "src";
    n1.op_type = "source_op";
    PipelinePort n1out;
    n1out.name = "data";
    n1out.direction = PortDirection::Output;
    n1.outputs.push_back(n1out);
    graph.add_node(n1);

    CBORMap cbor = graph.to_cbor();
    PipelineGraph restored = PipelineGraph::from_cbor(cbor);

    MNE_COMPARE(restored.nodes().size(), 1);
    MNE_VERIFY(restored.has_node("src"));
}

void TestMnaSerialization::testGraphWithParamTree()
{
    PipelineGraph graph;
    graph.param_tree.set_param("global/sfreq", 1000.0);
    graph.param_tree.set_param("global/n_channels", 306);

    PipelineNode n1;
    n1.id = "node1";
    n1.op_type = "op1";
    graph.add_node(n1);

    PipelinePort in;
    in.name = "raw";
    graph.graph_inputs.push_back(in);
    PipelinePort out;
    out.name = "stc";
    out.direction = PortDirection::Output;
    graph.graph_outputs.push_back(out);

    // The parameter tree and the graph ports survive both encodings
    for (const PipelineGraph& restored : {PipelineGraph::from_json(graph.to_json()), PipelineGraph::from_cbor(graph.to_cbor())}) {
        MNE_COMPARE(restored.param_tree.param("global/sfreq").to_double(), 1000.0);
        MNE_COMPARE(restored.param_tree.param("global/n_channels").to_int(), 306);
        MNE_COMPARE(restored.graph_inputs.size(), std::size_t(1));
        MNE_COMPARE(restored.graph_inputs[0].name, std::string("raw"));
        MNE_COMPARE(restored.graph_outputs.size(), std::size_t(1));
        MNE_COMPARE(restored.graph_outputs[0].name, std::string("stc"));
    }
}

//=============================================================================================================
// Full project with embedded data → file round-trip
//=============================================================================================================

void TestMnaSerialization::testProjectEmbeddedMnxRoundTrip()
{
    Project proj;
    proj.name = "Embedded Test";

    ProjectFileRef ref;
    ref.role = ProjectFileRole::Surface;
    ref.path = "sub-01/anat/lh.pial";
    ref.format = "pial";
    ref.embedded = true;
    ref.data.assign(512, std::byte{0xAA});
    ref.size_bytes = static_cast<std::int64_t>(ref.data.size());

    Recording rec;
    rec.id = "rec-01";
    rec.files.push_back(ref);

    Session sess;
    sess.id = "ses-01";
    sess.recordings.push_back(rec);

    Subject subj;
    subj.id = "sample";
    subj.sessions.push_back(sess);
    proj.subjects.push_back(subj);

    // Write as .mnx
    const std::string mnxPath = mne::utf8_from_path(m_tempDir.file_path("embedded_test.mnx"));
    MNE_VERIFY(MnaFile::write(proj, fs(mnxPath)));

    // Read back
    Project restored = MnaFile::read(fs(mnxPath)).value();
    MNE_COMPARE(restored.name, "Embedded Test");
    MNE_COMPARE(restored.subjects.size(), std::size_t(1));
    MNE_COMPARE(restored.subjects[0].sessions[0].recordings[0].files.size(), std::size_t(1));

    const ProjectFileRef& rRef = restored.subjects[0].sessions[0].recordings[0].files[0];
    MNE_COMPARE(rRef.embedded, true);
    MNE_COMPARE(rRef.data, std::vector<std::byte>(512, std::byte{0xAA}));
    MNE_COMPARE(rRef.role, ProjectFileRole::Surface);
}

void TestMnaSerialization::testProjectEmbeddedMnaRoundTrip()
{
    Project proj;
    proj.name = "JSON Embedded Test";

    ProjectFileRef ref;
    ref.role = ProjectFileRole::Annotation;
    ref.path = "lh.aparc.annot";
    ref.embedded = true;
    ref.data = bytes({0x00, 0x01, 0x02, 0x03, 0x04, 0x05});
    ref.size_bytes = static_cast<std::int64_t>(ref.data.size());

    Recording rec;
    rec.id = "rec-01";
    rec.files.push_back(ref);

    Session sess;
    sess.id = "ses-01";
    sess.recordings.push_back(rec);

    Subject subj;
    subj.id = "s01";
    subj.sessions.push_back(sess);
    proj.subjects.push_back(subj);

    const std::string mnaPath = mne::utf8_from_path(m_tempDir.file_path("embedded_test.mna"));
    MNE_VERIFY(MnaFile::write(proj, fs(mnaPath)));

    Project restored = MnaFile::read(fs(mnaPath)).value();
    MNE_COMPARE(restored.subjects[0].sessions[0].recordings[0].files[0].embedded, true);
    MNE_COMPARE(restored.subjects[0].sessions[0].recordings[0].files[0].data, bytes({0x00, 0x01, 0x02, 0x03, 0x04, 0x05}));
}

void TestMnaSerialization::testProjectMultiSubjectRoundTrip()
{
    Project proj;
    proj.name = "Multi-Subject";

    // Create 3 subjects, each with 2 sessions, each with 2 files
    for (int si = 0; si < 3; ++si) {
        Subject subj;
        subj.id = std::format("sub-{:02}", si + 1);

        for (int sei = 0; sei < 2; ++sei) {
            Session sess;
            sess.id = std::format("ses-{:02}", sei + 1);

            Recording rec;
            rec.id = "rec-01";

            ProjectFileRef raw;
            raw.role = ProjectFileRole::Raw;
            raw.path = std::format("sub-{:02}/ses-{:02}/meg/raw.fif", si + 1, sei + 1);
            raw.embedded = true;
            raw.data.assign(64, static_cast<std::byte>(si * 10 + sei));
            raw.size_bytes = static_cast<std::int64_t>(raw.data.size());
            rec.files.push_back(raw);

            ProjectFileRef stc;
            stc.role = ProjectFileRole::SourceEstimate;
            stc.path = std::format("sub-{:02}/ses-{:02}/source/result.stc", si + 1, sei + 1);
            stc.embedded = true;
            stc.data.assign(32, static_cast<std::byte>(si * 10 + sei + 100));
            stc.size_bytes = static_cast<std::int64_t>(stc.data.size());
            rec.files.push_back(stc);

            sess.recordings.push_back(rec);
            subj.sessions.push_back(sess);
        }
        proj.subjects.push_back(subj);
    }

    // MNX round-trip
    const std::string mnxPath = mne::utf8_from_path(m_tempDir.file_path("multi_subj.mnx"));
    MNE_VERIFY(MnaFile::write(proj, fs(mnxPath)));
    Project restored = MnaFile::read(fs(mnxPath)).value();

    MNE_COMPARE(restored.subjects.size(), std::size_t(3));
    for (std::size_t si = 0; si < 3; ++si) {
        MNE_COMPARE(restored.subjects[si].sessions.size(), std::size_t(2));
        for (std::size_t sei = 0; sei < 2; ++sei) {
            MNE_COMPARE(restored.subjects[si].sessions[sei].recordings[0].files.size(), std::size_t(2));
            const auto& files = restored.subjects[si].sessions[sei].recordings[0].files;
            MNE_COMPARE(files[0].role, ProjectFileRole::Raw);
            MNE_COMPARE(files[0].data.size(), std::size_t(64));
            MNE_COMPARE(files[1].role, ProjectFileRole::SourceEstimate);
            MNE_COMPARE(files[1].data.size(), std::size_t(32));
        }
    }
}

//=============================================================================================================
// Edge cases — empty structs
//=============================================================================================================

void TestMnaSerialization::testEmptyScriptRoundTrip()
{
    PipelineScript empty;
    JSONObject json = empty.to_json();
    PipelineScript restored = PipelineScript::from_json(json);
    MNE_VERIFY(restored.language.empty());
    MNE_VERIFY(restored.code.empty());
    MNE_COMPARE(restored.keep_temp_file, false);

    CBORMap cbor = empty.to_cbor();
    PipelineScript rC = PipelineScript::from_cbor(cbor);
    MNE_VERIFY(rC.language.empty());
}

void TestMnaSerialization::testEmptyVerificationRoundTrip()
{
    ProjectVerification empty;
    JSONObject json = empty.to_json();
    ProjectVerification restored = ProjectVerification::from_json(json);
    MNE_VERIFY(restored.explanation.empty());
    MNE_VERIFY(restored.checks.empty());
    MNE_VERIFY(restored.pre_results.empty());
    MNE_VERIFY(restored.post_results.empty());
}

void TestMnaSerialization::testEmptyProvenanceRoundTrip()
{
    Provenance empty;
    JSONObject json = empty.to_json();
    Provenance restored = Provenance::from_json(json);
    MNE_VERIFY(restored.mne_cpp_version.empty());
    MNE_COMPARE(restored.wall_time_ms, std::int64_t(0));
    MNE_COMPARE(restored.peak_memory_bytes, std::int64_t(0));
    MNE_COMPARE(restored.random_seed, std::int64_t(-1));
}

void TestMnaSerialization::testNodeWithAllExecModes_data()
{
    mne::test::add_column<int>("mode");
    mne::test::add_column<std::string>("modeStr");

    mne::test::new_row("Batch") << static_cast<int>(ExecutionMode::Batch) << "Batch";
    mne::test::new_row("Stream") << static_cast<int>(ExecutionMode::Stream) << "Stream";
    mne::test::new_row("Ipc") << static_cast<int>(ExecutionMode::Ipc) << "Ipc";
    mne::test::new_row("Script") << static_cast<int>(ExecutionMode::Script) << "Script";
}

void TestMnaSerialization::testNodeWithAllExecModes()
{
    MNE_FETCH(int, mode);

    PipelineNode node;
    node.id = "test_node";
    node.op_type = "test_op";
    node.exec_mode = static_cast<ExecutionMode>(mode);

    // JSON
    JSONObject json = node.to_json();
    PipelineNode rJ = PipelineNode::from_json(json);
    MNE_COMPARE(static_cast<int>(rJ.exec_mode), mode);

    // CBOR
    CBORMap cbor = node.to_cbor();
    PipelineNode rC = PipelineNode::from_cbor(cbor);
    MNE_COMPARE(static_cast<int>(rC.exec_mode), mode);
}

//=============================================================================================================
// TEST MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestMnaSerialization, MNE_TEST_DATA(testFileRoleToString), MNE_TEST_DATA(testFileRoleFromString), MNE_TEST(testFileRoleFromStringUnknown), MNE_TEST_DATA(testDataKindToString), MNE_TEST_DATA(testDataKindFromString), MNE_TEST(testDataKindFromStringUnknown), MNE_TEST(testFileRefEmbeddedJsonRoundTrip), MNE_TEST(testFileRefEmbeddedCborRoundTrip), MNE_TEST(testFileRefEmbeddedLargeData), MNE_TEST(testFileRefNonEmbeddedHasNoData), MNE_TEST(testPortStreamFieldsJson), MNE_TEST(testPortStreamFieldsCbor), MNE_TEST(testPortCachedResultFields), MNE_TEST(testScriptDefaults), MNE_TEST(testScriptJsonRoundTrip), MNE_TEST(testScriptCborRoundTrip), MNE_TEST(testScriptWithAllFields), MNE_TEST(testVerificationCheckJsonRoundTrip), MNE_TEST(testVerificationCheckCborRoundTrip), MNE_TEST(testVerificationCheckWithScript), MNE_TEST(testVerificationResultJsonRoundTrip), MNE_TEST(testVerificationResultCborRoundTrip), MNE_TEST(testProvenanceJsonRoundTrip), MNE_TEST(testProvenanceCborRoundTrip), MNE_TEST(testProvenanceAllFields), MNE_TEST(testVerificationJsonRoundTrip), MNE_TEST(testVerificationCborRoundTrip), MNE_TEST(testVerificationRoundTripsEveryField), MNE_TEST(testNodeExecModeIpcJson), MNE_TEST(testNodeExecModeScriptJson), MNE_TEST_DATA(testNodeExecModeCbor), MNE_TEST(testNodeWithVerificationRoundTrip), MNE_TEST_DATA(testNodeRoundTripsEveryField), MNE_TEST(testParamBindingDefaults), MNE_TEST(testParamBindingJsonRoundTrip), MNE_TEST(testParamBindingCborRoundTrip), MNE_TEST(testParamTreeSetGet), MNE_TEST(testParamTreeHasParam), MNE_TEST(testParamTreeAllPaths), MNE_TEST(testParamTreeBindings), MNE_TEST(testParamTreeEvaluateExpression), MNE_TEST(testParamTreeEvaluateBindings), MNE_TEST(testParamTreeJsonRoundTrip), MNE_TEST(testOpSchemaValidateValidNode), MNE_TEST(testOpSchemaValidateMissingInput), MNE_TEST(testOpSchemaValidateMissingAttribute), MNE_TEST(testOpSchemaValidateExtraInputOk), MNE_TEST(testGraphJsonRoundTrip), MNE_TEST(testGraphCborRoundTrip), MNE_TEST(testGraphWithParamTree), MNE_TEST(testProjectEmbeddedMnxRoundTrip), MNE_TEST(testProjectEmbeddedMnaRoundTrip), MNE_TEST(testProjectMultiSubjectRoundTrip), MNE_TEST(testEmptyScriptRoundTrip), MNE_TEST(testEmptyVerificationRoundTrip), MNE_TEST(testEmptyProvenanceRoundTrip), MNE_TEST_DATA(testNodeWithAllExecModes))
