//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_engine_model_store_commands.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    add_model_store(): the model store's commands in a CommandRegistry, as applications and agents call them;
 *           no command accepts a licence, and an install before a person accepted it fails with licence_not_accepted.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/json.h>
#include <mne/base/process.h>
#include <mne/base/string_utils.h>
#include <mne/engine/command_registry.h>
#include <mne/engine/model_store_commands.h>
#include <mne/ml/model_manifest.h>
#include <mne/ml/model_store.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

int g_failures = 0; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables): counted by CHECK

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (false)

constexpr const char* kContent = "a fake model file";

JSONObject fake_manifest(const std::string& sha256)
{
    const JSONObject variant{{"file", "fake-encoder.onnx"},
                             {"format", "onnx"},
                             {"devices", JSONArray{"cpu"}},
                             {"urls", JSONArray{"https://example.invalid/fake-encoder.onnx"}},
                             {"bytes", static_cast<std::int64_t>(std::string_view(kContent).size())},
                             {"sha256", sha256},
                             {"published", true}};
    const JSONObject model{{"id", "fake-encoder"}, {"title", "Fake encoder"}, {"variants", JSONArray{variant}}};
    return JSONObject{{"schema", "mne-cpp.model-manifest/1"},
                      {"id", "fake"},
                      {"version", "1.0"},
                      {"licence", JSONObject{{"id", "CC-BY-NC-4.0"}, {"non_commercial", true}, {"requires_acceptance", true}}},
                      {"models", JSONArray{model}}};
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main()
{
    const std::filesystem::path settings = user_settings_dir();
    std::error_code ec;
    std::filesystem::remove_all(settings, ec);
    std::filesystem::create_directories(settings / "source", ec);
    {
        std::ofstream out(settings / "source" / "fake-encoder.onnx", std::ios::binary);
        out << kContent;
    }
    auto hash = file_sha256(settings / "source" / "fake-encoder.onnx");
    CHECK(hash.has_value());
    auto manifest = ModelManifest::from_json(fake_manifest(hash.value_or("")));
    CHECK(manifest.has_value());
    if (!manifest) {
        return 1;
    }

    auto store = std::make_shared<ModelStore>();
    bool fetcherUnattended = false;
    store->setFetcher([&fetcherUnattended, &manifest, store = store.get()](const std::string&, const std::filesystem::path&,
                                                                           const InstallOptions&) -> Expected<void> {
        // Code running under a command cannot accept a licence either
        fetcherUnattended = UnattendedScope::active() && !store->acceptLicence(*manifest, "fake-encoder", HumanConsent::fromDialog("fake-encoder", "CC-BY-NC-4.0")).has_value();
        return fail(ErrorCode::Io, "offline");
    });
    CommandRegistry registry;
    auto added = add_model_store(registry, store, {*manifest});
    CHECK(added.has_value() && *added == 4);
    for (const CommandEntry& entry : registry.list()) {
        CHECK(entry.id.find("accept") == std::string::npos && entry.id.find("licen") == std::string::npos);
    }
    CHECK(registry.find("models.install").has_value() && (registry.find("models.install")->effects & EffectNetwork) != 0U);

    auto list = registry.invoke("models.list");
    CHECK(list.has_value());
    if (list) {
        const JSONObject& result = list->to_object();
        CHECK(result["models"].to_array().size() == 1);
        const JSONObject& model = result["models"].to_array().at(0).to_object();
        CHECK(model["id"].to_string() == "fake-encoder" && !model["licence_accepted"].to_bool() && model["licence"]["non_commercial"].to_bool());
        CHECK(!model["files"].to_array().at(0)["installed"].to_bool());
    }

    // Before a person accepted the licence
    auto refused = registry.invoke("models.install", JSONObject{{"model", "fake-encoder"}, {"source", utf8_from_path(settings / "source")}});
    CHECK(!refused.has_value() && refused.error().code == "licence_not_accepted");
    CHECK(!refused.has_value() && refused.error().hint.find("--accept-license fake-encoder") != std::string::npos);
    CHECK(!registry.invoke("models.install", JSONObject{{"model", "unknown"}}).has_value());
    CHECK(!registry.invoke("models.install", JSONObject{}).has_value()); // model is required

    // A person accepts it outside the registry; then an agent may install, verify and remove
    CHECK(store->acceptLicence(*manifest, "fake-encoder", HumanConsent::fromDialog("fake-encoder", "CC-BY-NC-4.0")).has_value());
    auto viaUrl = registry.invoke("models.install", JSONObject{{"model", "fake-encoder"}});
    CHECK(!viaUrl.has_value() && viaUrl.error().code == "failed" && fetcherUnattended);
    auto installed = registry.invoke("models.install", JSONObject{{"model", "fake-encoder"}, {"source", utf8_from_path(settings / "source")}});
    CHECK(installed.has_value() && installed->to_object()["sha256"].to_string() == hash.value_or(""));
    auto verified = registry.invoke("models.verify", JSONObject{{"model", "fake-encoder"}});
    CHECK(verified.has_value() && verified->to_object()["ok"].to_bool());
    {
        std::ofstream out(store->root() / "fake-encoder" / "fake-encoder.onnx", std::ios::binary | std::ios::trunc);
        out << "a fake model filE";
    }
    auto corrupted = registry.invoke("models.verify", JSONObject{{"model", "fake-encoder"}});
    CHECK(!corrupted.has_value() && corrupted.error().code == "corrupted");
    auto removed = registry.invoke("models.remove", JSONObject{{"model", "fake-encoder"}});
    CHECK(removed.has_value() && removed->to_object()["freed_bytes"].to_integer() > 0);
    auto gone = registry.invoke("models.verify", JSONObject{{"model", "fake-encoder"}});
    CHECK(!gone.has_value() && gone.error().code == "not_found");

    if (g_failures > 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("All checks passed\n");
    return 0;
}
