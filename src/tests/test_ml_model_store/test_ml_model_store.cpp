//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_ml_model_store.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    ModelManifest and ModelStore on a local fake bundle: parsing and refusals, licence acceptance only by a
 *           person, installation with resume, cancellation and SHA-256 check, offline resolution that refuses a
 *           corrupted file, listing, disk use and removal; and the manifest of the Universal Brain Model.
 *
 * Closed forms: SHA-256 of "abc" (FIPS 180-4, appendix B.1) and of the fake model file, which is computed here
 * independently byte by byte with mne::SHA256 and must equal file_sha256(); sizes are the bytes written.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/json.h>
#include <mne/base/process.h>
#include <mne/base/sha256.h>
#include <mne/base/string_utils.h>
#include <mne/ml/backend_description.h>
#include <mne/ml/model_manifest.h>
#include <mne/ml/model_store.h>
#include <mne/ml/model_variant.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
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

constexpr std::size_t kFileBytes = std::size_t{9} << 20U; // 9 MiB: more than two blocks of the store's copy
constexpr std::size_t kPartialBytes = std::size_t{3} << 20U;
constexpr const char* kAbcSha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

/** The fake model: a deterministic byte pattern. */
std::vector<char> fake_content()
{
    std::vector<char> bytes(kFileBytes);
    std::uint32_t state = 2026U;
    for (char& byte : bytes) {
        state = state * 1664525U + 1013904223U;
        byte = static_cast<char>(state >> 24U);
    }
    return bytes;
}

void write_bytes(const std::filesystem::path& path, const char* data, std::size_t size)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(data, static_cast<std::streamsize>(size));
}

/** A variant of the fake bundle, with @p sha256 (null if empty) and @p bytes. */
JSONObject fake_variant(const std::string& file, const std::string& sha256, std::int64_t bytes)
{
    return JSONObject{{"file", file},
                      {"format", "onnx"},
                      {"backend", "onnx"},
                      {"devices", JSONArray{"cpu", "coreml"}},
                      {"precision", "float32"},
                      {"urls", JSONArray{"https://example.invalid/fake-encoder.onnx"}},
                      {"bytes", bytes},
                      {"sha256", sha256.empty() ? JSONValue(nullptr) : JSONValue(sha256)},
                      {"published", true}};
}

/** A bundle with the model @p id and the variant @p variant. */
JSONObject fake_manifest(const JSONObject& variant, const std::string& id = "fake-encoder", bool requiresAcceptance = true)
{
    const JSONObject model{{"id", id},
                           {"title", "Fake encoder"},
                           {"task", "feature-extraction"},
                           {"parameters", 42},
                           {"preprocessing", "none"},
                           {"inputs", JSONArray{JSONObject{{"name", "x"}, {"shape", JSONArray{1, 4, 100}}, {"axes", JSONArray{"batch", "channel", "sample"}}}}},
                           {"outputs", JSONArray{JSONObject{{"name", "tokens"}, {"shape", JSONArray{1, 4, 8}}}}},
                           {"parity", JSONObject{{"reference", "closed form"}, {"max_abs", 1e-6}, {"min_cosine", 0.99999}}},
                           {"variants", JSONArray{variant}}};
    return JSONObject{{"schema", "mne-cpp.model-manifest/1"},
                      {"id", "fake"},
                      {"version", "1.0"},
                      {"title", "Fake bundle"},
                      {"licence",
                       JSONObject{{"id", "CC-BY-NC-4.0"},
                                  {"url", "https://creativecommons.org/licenses/by-nc/4.0/"},
                                  {"notice", "Fake notice"},
                                  {"non_commercial", true},
                                  {"requires_acceptance", requiresAcceptance}}},
                      {"models", JSONArray{model}}};
}

void test_manifest(const std::string& sha256)
{
    const JSONObject json = fake_manifest(fake_variant("fake-encoder.onnx", sha256, static_cast<std::int64_t>(kFileBytes)));
    auto manifest = ModelManifest::from_json(json);
    CHECK(manifest.has_value());
    if (!manifest) {
        return;
    }
    CHECK(manifest->models.size() == 1 && manifest->models[0].variants.size() == 1);
    const ManifestVariant& variant = manifest->models[0].variants[0];
    CHECK(variant.devices == (std::vector<InferenceDevice>{InferenceDevice::Cpu, InferenceDevice::CoreMl}));
    CHECK(variant.bytes == kFileBytes && variant.sha256 == sha256 && variant.published);
    CHECK(manifest->models[0].inputs[0].shape == (std::vector<std::int64_t>{1, 4, 100}));
    CHECK(manifest->findModel("fake-encoder") != nullptr && manifest->findModel("other") == nullptr);
    auto again = ModelManifest::from_json(manifest->to_json());
    CHECK(again.has_value() && again->to_json() == manifest->to_json());

    // Refusals: another schema, a hash that is none, a published file without hash, unsafe ids and file names
    JSONObject other = json;
    other["schema"] = "something-else";
    CHECK(!ModelManifest::from_json(other).has_value());
    CHECK(!ModelManifest::from_json(fake_manifest(fake_variant("fake-encoder.onnx", "not-a-hash", 1))).has_value());
    CHECK(!ModelManifest::from_json(fake_manifest(fake_variant("fake-encoder.onnx", "", 1))).has_value());
    for (const char* id : {"../escape", "Upper", ".hidden", ""}) {
        CHECK(!ModelManifest::from_json(fake_manifest(fake_variant("fake-encoder.onnx", sha256, 1), id)).has_value());
    }
    for (const char* file : {"sub/file.onnx", "..", ""}) {
        CHECK(!ModelManifest::from_json(fake_manifest(fake_variant(file, sha256, 1))).has_value());
    }

    // Refusals of the model and tensor entries and of the bundle, each with its reason
    const JSONObject& model = json["models"][0].to_object();
    auto with_model = [&json](const JSONObject& changed) {
        JSONObject bundle = json;
        bundle["models"] = JSONArray{changed};
        return bundle;
    };
    auto with_tensor = [&model, &with_model](const JSONObject& tensor) {
        JSONObject changed = model;
        changed["inputs"] = JSONArray{tensor};
        return with_model(changed);
    };
    auto with_variant = [&model, &with_model](const char* key, const JSONValue& value) {
        JSONObject variant = model["variants"][0].to_object();
        variant[key] = value;
        JSONObject changed = model;
        changed["variants"] = JSONArray{variant};
        return with_model(changed);
    };
    auto refusal = [](const JSONObject& bundle) {
        auto parsed = ModelManifest::from_json(bundle);
        return parsed ? std::string() : std::string(parsed.error().what());
    };
    const auto contains = [](const std::string& text, std::string_view part) {
        return text.find(part) != std::string::npos;
    };
    CHECK(contains(refusal(with_tensor(JSONObject{{"shape", JSONArray{1, 4}}})), "a tensor without a name"));
    CHECK(contains(refusal(with_tensor(JSONObject{{"name", "x"}, {"shape", JSONArray{1, 0, 100}}})), "tensor 'x': dimensions are positive integers or -1"));
    CHECK(contains(refusal(with_tensor(JSONObject{{"name", "x"}, {"shape", JSONArray{1, "4"}}})), "dimensions are positive integers or -1"));
    CHECK(contains(refusal(with_tensor(JSONObject{{"name", "x"}, {"shape", JSONArray{1, 4, 100}}, {"axes", JSONArray{"batch", "channel"}}})), "2 axes for 3 dimensions"));
    CHECK(contains(refusal(with_variant("devices", JSONArray{"cpu", "tpu"})), "unknown device 'tpu'"));
    CHECK(contains(refusal(with_variant("precision", "int4")), "unknown precision 'int4'"));
    JSONObject measuredText = model;
    measuredText["parity"] = JSONObject{{"reference", "closed form"}, {"measured", JSONObject{{"max_abs", "small"}}}};
    CHECK(contains(refusal(with_model(measuredText)), "parity.measured.max_abs is not a number"));
    JSONObject noVariants = model;
    noVariants["variants"] = JSONArray{};
    CHECK(contains(refusal(with_model(noVariants)), "model 'fake-encoder' has no variants"));
    JSONObject noVersion = json;
    noVersion["version"] = "";
    CHECK(contains(refusal(noVersion), "a model manifest needs an id and a version"));
    JSONObject noLicence = json;
    noLicence.remove("licence");
    CHECK(contains(refusal(noLicence), "names no licence of its files"));
    JSONObject twice = json;
    twice["models"] = JSONArray{model, model};
    CHECK(contains(refusal(twice), "the model id 'fake-encoder' appears twice"));
    JSONObject sameFile = model;
    sameFile["id"] = "other-encoder";
    twice["models"] = JSONArray{model, sameFile};
    CHECK(contains(refusal(twice), "the file 'fake-encoder.onnx' appears twice"));
    JSONObject noModels = json;
    noModels["models"] = JSONArray{};
    CHECK(contains(refusal(noModels), "manifest 'fake' has no models"));

    // A variant without devices runs on the CPU; measured parity survives the round trip
    JSONObject measured = model;
    measured["parity"] = JSONObject{{"reference", "closed form"}, {"max_abs", 1e-6}, {"measured", JSONObject{{"max_abs", 2.5e-7}, {"min_cosine", 0.999999}}}};
    JSONObject anyDevice = measured;
    JSONObject cpuVariant = model["variants"][0].to_object();
    cpuVariant.remove("devices");
    anyDevice["variants"] = JSONArray{cpuVariant};
    auto parsed = ModelManifest::from_json(with_model(anyDevice));
    CHECK(parsed && parsed->models[0].variants[0].devices == std::vector<InferenceDevice>{InferenceDevice::Cpu});
    CHECK(parsed && parsed->models[0].parity.measured == (std::map<std::string, double>{{"max_abs", 2.5e-7}, {"min_cosine", 0.999999}}));
    auto reparsed = parsed ? ModelManifest::from_json(parsed->to_json()) : parsed;
    CHECK(reparsed && parsed && reparsed->models[0].parity.measured == parsed->models[0].parity.measured);

    // The variants of the installed files only, one per device
    JSONObject twoFiles = model;
    JSONObject second = model["variants"][0].to_object();
    second["file"] = "fake-encoder-fp16.onnx";
    second["devices"] = JSONArray{"coreml"};
    second["precision"] = "float16";
    twoFiles["variants"] = JSONArray{model["variants"][0], second};
    auto both = ModelManifest::from_json(with_model(twoFiles));
    CHECK(both.has_value());
    if (both) {
        const std::filesystem::path folder = path_from_utf8("store/fake-encoder");
        const std::vector<ModelVariant> all = model_variants(both->models[0], folder, {});
        const std::vector<ModelVariant> installed = model_variants(both->models[0], folder, {"fake-encoder-fp16.onnx"});
        CHECK(all.size() == 3);
        CHECK(installed.size() == 1 && path_from_utf8(installed[0].file) == folder / "fake-encoder-fp16.onnx");
        CHECK(installed.size() == 1 && installed[0].device == InferenceDevice::CoreMl && installed[0].precision == ModelPrecision::Float16);
    }
}

//=============================================================================================================

void test_manifest_file(const std::filesystem::path& dir)
{
    const auto missing = ModelManifest::read(dir / "missing.json");
    CHECK(!missing.has_value() && missing.error().code == ErrorCode::Io);
    write_bytes(dir / "broken.json", "{\"schema\":", 10);
    const auto broken = ModelManifest::read(dir / "broken.json");
    CHECK(!broken.has_value() && broken.error().code == ErrorCode::Format && std::string(broken.error().what()).find("not a JSON object") != std::string::npos);
    write_bytes(dir / "other.json", "{\"schema\": \"other\"}", 19);
    const auto other = ModelManifest::read(dir / "other.json");
    CHECK(!other.has_value() && other.error().code == ErrorCode::Format && std::string(other.error().what()).find("other.json: not a model manifest") != std::string::npos);
}

//=============================================================================================================

/** @return A file URL of @p path, also for a drive letter. */
std::string file_url(const std::filesystem::path& path)
{
    std::string text = utf8_from_path(path);
    std::ranges::replace(text, '\\', '/');
    if (!text.starts_with('/')) {
        text.insert(text.begin(), '/');
    }
    return "file://" + text;
}

/** The fetcher of the store, curl, on file URLs: a download, a resumed download and a missing file. */
void test_curl_fetcher(const std::filesystem::path& source, const std::vector<char>& content, const std::string& sha256)
{
    const ModelStore::Fetcher curl = ModelStore::curlFetcher();
    const std::filesystem::path dir = source / "curl";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::filesystem::path part = dir / "fake-encoder.onnx.part";
    const std::string url = file_url(source / "fake-encoder.onnx");

    const auto fresh = curl(url, part, InstallOptions{});
    if (!fresh && fresh.error().code == ErrorCode::Unsupported) {
        std::printf("curl cannot run here (%s): its fetcher is not tested\n", fresh.error().what());
        return;
    }
    CHECK(fresh.has_value());
    CHECK(file_sha256(part).value_or("") == sha256);

    // The bytes the partial file holds are kept and the rest is appended
    write_bytes(part, content.data(), kPartialBytes);
    const auto resumed = curl(url, part, InstallOptions{});
    CHECK(resumed.has_value());
    CHECK(file_sha256(part).value_or("") == sha256);

    const auto missing = curl(file_url(source / "missing.onnx"), dir / "missing.onnx.part", InstallOptions{});
    CHECK(!missing.has_value() && missing.error().code == ErrorCode::Io && std::string(missing.error().what()).find("cannot download") != std::string::npos);
}

void test_universal_brain_manifest(const std::filesystem::path& root)
{
    auto manifest = ModelManifest::read(resource_path("models/universal-brain.json"));
    CHECK(manifest.has_value());
    if (!manifest) {
        std::fprintf(stderr, "%s\n", manifest.error().what());
        return;
    }
    CHECK(manifest->id == "universal-brain" && manifest->licence.id == "CC-BY-NC-4.0");
    CHECK(manifest->licence.non_commercial && manifest->licence.requires_acceptance);
    CHECK(manifest->models.size() == 8);
    for (const ManifestModel& model : manifest->models) {
        CHECK(model.inputs.size() == 2 && model.outputs.size() == 1);
        CHECK(model.inputs.size() == 2 && model.inputs[1].coordinate_frame == "MNI305");
        CHECK(model.variants.size() == 1 && !model.variants[0].published && model.variants[0].sha256.empty());
        CHECK(model.variants.size() == 1 && model.variants[0].urls.size() == 1 && model.variants[0].urls[0].starts_with("https://github.com/mne-cpp/models/releases/download/"));
    }
    const ManifestModel* small = manifest->findModel("universal-brain-small-meg");
    CHECK(small != nullptr && small->inputs[0].shape == (std::vector<std::int64_t>{1, 306, 1600}) && small->outputs[0].shape[1] == 306 * 16);
    // Nothing is published yet: neither acceptance nor installation is possible
    ModelStore store(root / "ubm");
    CHECK(!store.licenceAccepted(*manifest, "universal-brain-small-meg"));
    auto accepted = store.acceptLicence(*manifest, "universal-brain-small-meg", HumanConsent::fromDialog("universal-brain-small-meg", "CC-BY-NC-4.0"));
    CHECK(!accepted.has_value() && accepted.error().code == ErrorCode::InvalidArgument);
    auto installed = store.install(*manifest, "universal-brain-small-meg");
    CHECK(!installed.has_value() && installed.error().code == ErrorCode::InvalidArgument);
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main()
{
    const std::filesystem::path settings = user_settings_dir();
    CHECK(ModelStore::defaultRoot() == settings / "models");
    std::error_code ec;
    std::filesystem::remove_all(settings, ec);
    const std::filesystem::path source = settings / "source";
    std::filesystem::create_directories(source, ec);

    // Closed forms of the hash
    write_bytes(source / "abc.txt", "abc", 3);
    CHECK(file_sha256(source / "abc.txt").value_or("") == kAbcSha256);
    const std::vector<char> content = fake_content();
    write_bytes(source / "fake-encoder.onnx", content.data(), content.size());
    SHA256 independent;
    for (const char byte : content) {
        independent.update(std::string_view(&byte, 1));
    }
    const std::string sha256 = to_hex(independent.digest());
    CHECK(file_sha256(source / "fake-encoder.onnx").value_or("") == sha256);

    test_manifest(sha256);
    test_manifest_file(source);
    test_curl_fetcher(source, content, sha256);
    test_universal_brain_manifest(settings);

    auto manifest = ModelManifest::from_json(fake_manifest(fake_variant("fake-encoder.onnx", sha256, static_cast<std::int64_t>(kFileBytes))));
    CHECK(manifest.has_value());
    if (!manifest) {
        return 1;
    }
    ModelStore store;
    std::vector<std::string> fetched;
    store.setFetcher([&fetched](const std::string& url, const std::filesystem::path&, const InstallOptions&) -> Expected<void> {
        fetched.push_back(url);
        return fail(ErrorCode::Io, "offline");
    });
    const InstallOptions local{.source = utf8_from_path(source), .progress = {}, .cancelled = {}};

    // The licence first: refused for agents and for another model or licence, then accepted by a person
    CHECK(!store.licenceAccepted(*manifest, "fake-encoder"));
    auto refused = store.install(*manifest, "fake-encoder", {}, local);
    CHECK(!refused.has_value() && refused.error().code == ErrorCode::InvalidArgument);
    {
        const UnattendedScope unattended;
        CHECK(UnattendedScope::active());
        auto agent = store.acceptLicence(*manifest, "fake-encoder", HumanConsent::fromDialog("fake-encoder", "CC-BY-NC-4.0"));
        CHECK(!agent.has_value() && agent.error().code == ErrorCode::Unsupported);
    }
    CHECK(!UnattendedScope::active());
    CHECK(!store.acceptLicence(*manifest, "fake-encoder", HumanConsent::fromCommandLine("other-model", "CC-BY-NC-4.0")).has_value());
    CHECK(!store.acceptLicence(*manifest, "fake-encoder", HumanConsent::fromDialog("fake-encoder", "MIT")).has_value());
    CHECK(store.acceptances().empty());
    CHECK(store.acceptLicence(*manifest, "fake-encoder", HumanConsent::fromCommandLine("fake-encoder", "CC-BY-NC-4.0")).has_value());
    const std::vector<LicenceAcceptance> records = store.acceptances();
    CHECK(records.size() == 1);
    if (records.size() == 1) {
        CHECK(records[0].model == "fake-encoder" && records[0].file == "fake-encoder.onnx" && records[0].sha256 == sha256);
        CHECK(records[0].origin == ConsentOrigin::CommandLine && records[0].licence == "CC-BY-NC-4.0" && parse_iso8601(records[0].accepted_at).has_value());
    }
    CHECK(store.licenceAccepted(*manifest, "fake-encoder"));
    auto open = ModelManifest::from_json(fake_manifest(fake_variant("fake-encoder.onnx", sha256, 1), "fake-encoder", false));
    CHECK(open.has_value() && store.licenceAccepted(*open, "fake-encoder"));

    // The manifest's URL goes through the fetcher; offline it fails and nothing is installed
    auto offline = store.install(*manifest, "fake-encoder");
    CHECK(!offline.has_value() && offline.error().code == ErrorCode::Io);
    CHECK(fetched == std::vector<std::string>{"https://example.invalid/fake-encoder.onnx"});

    // Resume: a partial file with the first bytes, the rest copied from the local folder
    const std::filesystem::path folder = store.root() / "fake-encoder";
    const std::filesystem::path part = folder / "fake-encoder.onnx.part";
    std::filesystem::create_directories(folder, ec);
    write_bytes(part, content.data(), kPartialBytes);
    std::vector<std::uint64_t> progress;
    InstallOptions reporting = local;
    reporting.progress = [&progress](const InstallProgress& p) {
        progress.push_back(p.done);
    };
    auto installed = store.install(*manifest, "fake-encoder", "fake-encoder.onnx", reporting);
    CHECK(installed.has_value());
    CHECK(installed && installed->sha256 == sha256 && installed->bytes == kFileBytes && installed->source == local.source);
    CHECK(!progress.empty() && progress.front() > kPartialBytes && progress.back() == kFileBytes && std::ranges::is_sorted(progress));
    CHECK(!std::filesystem::exists(part));

    // Offline use: one variant per device, the file checked; the fetcher is not asked
    auto variants = store.resolve("fake-encoder");
    CHECK(variants.has_value() && variants->size() == 2);
    if (variants && variants->size() == 2) {
        CHECK((*variants)[0].device == InferenceDevice::Cpu && (*variants)[1].device == InferenceDevice::CoreMl);
        CHECK(path_from_utf8((*variants)[0].file) == folder / "fake-encoder.onnx" && (*variants)[0].format == "onnx");
    }
    CHECK(fetched.size() == 1);

    // A corrupted file (same size, one byte changed) is refused; installing again repairs it
    {
        std::fstream file(folder / "fake-encoder.onnx", std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(12345);
        const char flipped = static_cast<char>(content[12345] ^ 0x5A);
        file.write(&flipped, 1);
    }
    auto corrupted = store.resolve("fake-encoder");
    CHECK(!corrupted.has_value() && corrupted.error().code == ErrorCode::Format);
    CHECK(store.resolve("fake-encoder", false).has_value()); // the size alone does not see it
    CHECK(store.install(*manifest, "fake-encoder", "fake-encoder.onnx", local).has_value());
    CHECK(store.resolve("fake-encoder").has_value());

    // Another file at the source: the SHA-256 differs, the partial file is removed
    std::filesystem::create_directories(source / "wrong", ec);
    write_bytes(source / "wrong" / "fake-encoder.onnx", content.data(), content.size() - 1);
    std::filesystem::remove(folder / "fake-encoder.onnx", ec);
    auto wrong = store.install(*manifest, "fake-encoder", "fake-encoder.onnx", InstallOptions{.source = utf8_from_path(source / "wrong"), .progress = {}, .cancelled = {}});
    CHECK(!wrong.has_value() && wrong.error().code == ErrorCode::Format);
    CHECK(!std::filesystem::exists(part));

    // Cancelled after the first block: the partial file stays, and the next installation resumes it (a file URL)
    int calls = 0;
    const InstallOptions cancelling{.source = "file://" + utf8_from_path(source), .progress = {}, .cancelled = [&calls]() { return ++calls > 1; }};
    auto cancelled = store.install(*manifest, "fake-encoder", "fake-encoder.onnx", cancelling);
    CHECK(!cancelled.has_value() && cancelled.error().code == ErrorCode::Cancelled);
    std::error_code sizeError;
    const std::uintmax_t partial = std::filesystem::file_size(part, sizeError);
    CHECK(!sizeError && partial > 0 && partial < kFileBytes);
    const std::optional<InstalledModel> pending = store.find("fake-encoder");
    CHECK(pending.has_value() && pending->partial_bytes == partial);
    CHECK(store.install(*manifest, "fake-encoder", "fake-encoder.onnx", local).has_value());

    // Listing, disk use, removal
    const std::vector<InstalledModel> models = store.list();
    CHECK(models.size() == 1);
    if (models.size() == 1) {
        CHECK(models[0].id == "fake-encoder" && models[0].bundle == "fake" && models[0].files.size() == 1 && models[0].licence.id == "CC-BY-NC-4.0");
        CHECK(models[0].bytes >= kFileBytes && models[0].partial_bytes == 0);
    }
    CHECK(store.diskUsage() >= kFileBytes);
    auto freed = store.remove("fake-encoder");
    CHECK(freed.has_value() && *freed >= kFileBytes);
    CHECK(store.list().empty() && !store.resolve("fake-encoder").has_value());
    CHECK(!store.remove("fake-encoder").has_value());
    CHECK(!store.remove("../source").has_value() && std::filesystem::exists(source / "fake-encoder.onnx"));
    CHECK(store.acceptances().size() == 1); // acceptances outlive the files

    if (g_failures > 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("All checks passed\n");
    return 0;
}
