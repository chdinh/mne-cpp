//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_engine_registry_loader.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Tests for RegistryLoader — declarative op schema loading from JSON manifests.
 *
 *           Uses the master registry (resources/mna/mna-registry.json) and a
 *           synthetic drop-in manifest to verify loading, schema population,
 *           round-trip save/load, and drop-in override behavior.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/json.h>
#include <mne/engine/registry_loader.h>
#include <mne/engine/operation_registry.h>
#include <mne/engine/operation_schema.h>
#include <mne/mna/mna_types.h>
#include <mne/base/string_utils.h>

#include <mne/base/temporary_directory.h>
#include <mne/base/byte_stream.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
/**
 * DECLARE CLASS TestEngineRegistryLoader
 */
class TestEngineRegistryLoader
{
public:
    void initTestCase();

    void testLoadMasterRegistry();
    void testSchemaFields();
    void testRoundTripSaveLoad();
    void testDropInOverride();
    void testLoadNonexistentFile();
    void testEmptyOpsArray();
    void testMissingOps();
    void testLoadDirectory();

    void cleanupTestCase();

private:
    std::string findRegistryPath() const;
    static std::filesystem::path fsPath(const std::string& path)
    {
        return path_from_utf8(path);
    }

    mne::TemporaryDirectory m_tempDir;
    std::string m_registryPath;
};

//=============================================================================================================

void TestEngineRegistryLoader::initTestCase()
{
    MNE_VERIFY(m_tempDir.is_valid());
    m_registryPath = findRegistryPath();
    // Registry path may be empty if running outside the source tree;
    // tests that need it will skip gracefully.
}

//=============================================================================================================

std::string TestEngineRegistryLoader::findRegistryPath() const
{
    // Search upward from the application directory
    std::filesystem::path dir = mne::executable_dir();
    for (int i = 0; i < 8; ++i) {
        const std::filesystem::path candidate = dir / "resources" / "mna" / "mna-registry.json";
        if (std::filesystem::exists(candidate))
            return mne::utf8_from_path(candidate);
        dir = dir.parent_path();
    }
    // Also try current working directory
    if (std::filesystem::exists(mne::path_from_utf8("resources/mna/mna-registry.json")))
        return mne::utf8_from_path(std::filesystem::current_path()) + "/resources/mna/mna-registry.json";
    return {};
}

//=============================================================================================================

void TestEngineRegistryLoader::testLoadMasterRegistry()
{
    if (m_registryPath.empty()) {
        MNE_SKIP("mna-registry.json not found — test-data directory absent");
    }

    OperationRegistry& registry = OperationRegistry::instance();
    int nOps = RegistryLoader::load_file(fsPath(m_registryPath), registry);

    MNE_VERIFY2(nOps > 0, "Master registry should contain at least one op");
    MNE_VERIFY(registry.has_op("load_fiff_raw"));
    MNE_VERIFY(registry.has_op("apply_inverse"));
    MNE_VERIFY(registry.has_op("make_inverse_operator"));

    const StringList ops = registry.registered_ops();
    MNE_VERIFY(ops.size() >= 6);
}

//=============================================================================================================

void TestEngineRegistryLoader::testSchemaFields()
{
    if (m_registryPath.empty()) {
        MNE_SKIP("mna-registry.json not found — test-data directory absent");
    }

    OperationRegistry& registry = OperationRegistry::instance();
    RegistryLoader::load_file(fsPath(m_registryPath), registry);

    // Check load_fiff_raw schema fields
    const OperationSchema& schema = registry.schema("load_fiff_raw");
    MNE_COMPARE(schema.op_type, std::string("load_fiff_raw"));
    MNE_COMPARE(schema.binding, std::string("internal"));
    MNE_COMPARE(schema.category, std::string("io"));
    MNE_COMPARE(schema.library, std::string("mne_io"));
    MNE_VERIFY(!schema.description.empty());
    MNE_VERIFY(!schema.version.empty());
    MNE_VERIFY(schema.output_ports.size() >= 1);

    // Check make_inverse_operator has expected inputs
    const OperationSchema& invSchema = registry.schema("make_inverse_operator");
    MNE_COMPARE(invSchema.category, std::string("source_estimation"));
    MNE_VERIFY(invSchema.input_ports.size() >= 3);
    MNE_VERIFY(invSchema.output_ports.size() >= 1);
    MNE_VERIFY(invSchema.attributes.size() >= 1);
}

//=============================================================================================================

void TestEngineRegistryLoader::testRoundTripSaveLoad()
{
    if (m_registryPath.empty()) {
        MNE_SKIP("mna-registry.json not found — test-data directory absent");
    }

    // Load master registry into the singleton
    OperationRegistry& originalRegistry = OperationRegistry::instance();
    int nOriginal = RegistryLoader::load_file(fsPath(m_registryPath), originalRegistry);
    MNE_VERIFY(nOriginal > 0);

    // Save to temp file
    std::string savedPath = mne::utf8_from_path(m_tempDir.file_path("saved-registry.json"));
    MNE_VERIFY(RegistryLoader::save_file(fsPath(savedPath), "mne-cpp-test", originalRegistry));
    MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(savedPath)));

    // Load from saved file into the same singleton (ops should re-register without error)
    int nReloaded = RegistryLoader::load_file(fsPath(savedPath), originalRegistry);
    MNE_VERIFY(nReloaded > 0);

    // Verify round-tripped schemas are still present and correct
    for (const std::string& opType : originalRegistry.registered_ops()) {
        MNE_VERIFY2(originalRegistry.has_op(opType), ("Missing op after round-trip: " + opType).c_str());
        const OperationSchema& schema = originalRegistry.schema(opType);
        MNE_VERIFY(!schema.op_type.empty());
    }
}

//=============================================================================================================

void TestEngineRegistryLoader::testDropInOverride()
{
    // Create a temporary directory structure: master + drop-in
    mne::TemporaryDirectory regDir;
    MNE_VERIFY(regDir.is_valid());

    // Write a minimal master manifest
    {
        JSONObject root;
        root["mna_registry_version"] = "1.0";
        root["provider"] = "test";
        root["description"] = "Test registry";

        JSONArray ops;
        JSONObject op;
        op["type"] = "test_op";
        op["version"] = "1.0.0";
        op["binding"] = "internal";
        op["category"] = "test";
        op["description"] = "Original description";
        op["library"] = "mne_test";
        op["inputs"] = JSONArray();
        op["outputs"] = JSONArray();
        op["parameters"] = JSONArray();
        ops.push_back(op);
        root["ops"] = ops;

        MNE_VERIFY(mne::write_text_file(regDir.file_path("mna-registry.json"), JSONDocument(root).to_json()));
    }

    // Write a drop-in that overrides test_op description and adds a new op
    {
        const std::filesystem::path dropInDir = regDir.file_path("mna-registry.d");
        std::error_code mkdirError;
        std::filesystem::create_directories(dropInDir, mkdirError);
        MNE_VERIFY(std::filesystem::is_directory(dropInDir));

        JSONObject root;
        root["mna_registry_version"] = "1.0";
        root["provider"] = "test-dropin";
        root["description"] = "Drop-in test";

        JSONArray ops;
        // Override test_op
        JSONObject overrideOp;
        overrideOp["type"] = "test_op";
        overrideOp["version"] = "2.0.0";
        overrideOp["binding"] = "internal";
        overrideOp["category"] = "test";
        overrideOp["description"] = "Overridden description";
        overrideOp["library"] = "mne_test";
        overrideOp["inputs"] = JSONArray();
        overrideOp["outputs"] = JSONArray();
        overrideOp["parameters"] = JSONArray();
        ops.push_back(overrideOp);

        // New op
        JSONObject newOp;
        newOp["type"] = "extra_op";
        newOp["version"] = "1.0.0";
        newOp["binding"] = "cli";
        newOp["category"] = "external";
        newOp["description"] = "Extra from drop-in";
        newOp["library"] = std::string();
        newOp["executable"] = "extra_tool";
        newOp["inputs"] = JSONArray();
        newOp["outputs"] = JSONArray();
        newOp["parameters"] = JSONArray();
        ops.push_back(newOp);
        root["ops"] = ops;

        MNE_VERIFY(mne::write_text_file(dropInDir / "01-dropin.json", JSONDocument(root).to_json()));
    }

    // Load the directory into the singleton
    OperationRegistry& registry = OperationRegistry::instance();
    int nOps = RegistryLoader::load_directory(regDir.path(), registry);

    MNE_VERIFY(nOps >= 2);
    MNE_VERIFY(registry.has_op("test_op"));
    MNE_VERIFY(registry.has_op("extra_op"));

    // Verify override took effect
    const OperationSchema& overridden = registry.schema("test_op");
    MNE_COMPARE(overridden.description, std::string("Overridden description"));
    MNE_COMPARE(overridden.version, std::string("2.0.0"));

    // Verify new op from drop-in
    const OperationSchema& extra = registry.schema("extra_op");
    MNE_COMPARE(extra.binding, std::string("cli"));
    MNE_COMPARE(extra.executable, std::string("extra_tool"));
}

//=============================================================================================================

void TestEngineRegistryLoader::testLoadNonexistentFile()
{
    OperationRegistry& registry = OperationRegistry::instance();
    const std::size_t nBefore = registry.registered_ops().size();
    int nOps = RegistryLoader::load_file(fsPath(
                                             "/nonexistent/path/registry.json"),
                                         registry);
    MNE_VERIFY(nOps <= 0);
    // Existing ops should be unaffected
    MNE_COMPARE(registry.registered_ops().size(), nBefore);
}

//=============================================================================================================

void TestEngineRegistryLoader::testEmptyOpsArray()
{
    // Write a manifest with no ops
    JSONObject root;
    root["mna_registry_version"] = "1.0";
    root["provider"] = "empty";
    root["description"] = "Empty registry";
    root["ops"] = JSONArray();

    std::string path = mne::utf8_from_path(m_tempDir.file_path("empty-registry.json"));
    MNE_VERIFY(mne::write_text_file(fsPath(path), JSONDocument(root).to_json()));

    OperationRegistry& registry = OperationRegistry::instance();
    const std::size_t nBefore = registry.registered_ops().size();
    int nOps = RegistryLoader::load_file(fsPath(path), registry);
    MNE_COMPARE(nOps, 0);
    // Existing ops should be unaffected
    MNE_COMPARE(registry.registered_ops().size(), nBefore);
}

//=============================================================================================================

void TestEngineRegistryLoader::testMissingOps()
{
    OperationRegistry& registry = OperationRegistry::instance();

    // Register a unique op for this test
    OperationSchema schema;
    schema.op_type = "known_test_op_unique";
    registry.register_op(schema);

    // Check missing ops
    const StringList missing = registry.missing_ops({"known_test_op_unique", "definitely_unknown_op_xyz"});
    MNE_COMPARE(missing, StringList{"definitely_unknown_op_xyz"});
}

//=============================================================================================================

void TestEngineRegistryLoader::testLoadDirectory()
{
    if (m_registryPath.empty()) {
        MNE_SKIP("mna-registry.json not found — test-data directory absent");
    }

    // Load from the actual resources/mna/ directory
    std::string regDir = mne::utf8_from_path(std::filesystem::absolute(fsPath(m_registryPath)).parent_path());

    OperationRegistry& registry = OperationRegistry::instance();
    int nOps = RegistryLoader::load_directory(fsPath(regDir), registry);

    MNE_VERIFY(nOps > 0);
    MNE_VERIFY(registry.has_op("load_fiff_raw"));
}

//=============================================================================================================

void TestEngineRegistryLoader::cleanupTestCase()
{
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestEngineRegistryLoader, MNE_TEST(testLoadMasterRegistry), MNE_TEST(testSchemaFields), MNE_TEST(testRoundTripSaveLoad), MNE_TEST(testDropInOverride), MNE_TEST(testLoadNonexistentFile), MNE_TEST(testEmptyOpsArray), MNE_TEST(testMissingOps), MNE_TEST(testLoadDirectory))
