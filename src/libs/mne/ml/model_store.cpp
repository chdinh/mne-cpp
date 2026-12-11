//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     model_store.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    ModelStore definitions.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "model_store.h"
#include <mne/base/byte_stream.h>
#include <mne/base/json.h>
#include <mne/base/process.h>
#include <mne/base/sha256.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <chrono>
#include <fstream>
#include <system_error>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE LOCAL METHODS
//=============================================================================================================

namespace
{

thread_local int t_unattendedDepth = 0; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables): UnattendedScope

constexpr std::string_view kInstalledSchema = "mne-cpp.installed-model/1";
constexpr std::string_view kAcceptanceSchema = "mne-cpp.licence-acceptances/1";
constexpr const char* kInstalled = "installed.json";
constexpr const char* kAcceptances = "licence_acceptances.json";
constexpr const char* kPartial = ".part";
constexpr std::size_t kBlock = std::size_t{4} << 20U;

/** Whether @p id can name a folder of the store: lower-case letters, digits, '.', '_' and '-', not starting with '.'. */
bool safe_id(std::string_view id)
{
    return !id.empty() && id.front() != '.' && id.size() <= 128 && std::ranges::all_of(id, [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-'; });
}

std::string now_utc()
{
    return format_iso8601(std::chrono::time_point_cast<std::chrono::milliseconds>(std::chrono::system_clock::now()));
}

std::string_view origin_name(ConsentOrigin origin)
{
    return origin == ConsentOrigin::CommandLine ? "command_line" : "dialog";
}

std::uint64_t size_or_zero(const std::filesystem::path& path)
{
    std::error_code ec;
    const std::uintmax_t size = std::filesystem::file_size(path, ec);
    return ec ? 0 : static_cast<std::uint64_t>(size);
}

std::uint64_t folder_bytes(const std::filesystem::path& folder)
{
    std::uint64_t bytes = 0;
    std::error_code ec;
    for (auto it = std::filesystem::recursive_directory_iterator(folder, ec); !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (it->is_regular_file(ec)) {
            bytes += size_or_zero(it->path());
        }
    }
    return bytes;
}

Expected<JSONObject> read_object(const std::filesystem::path& path)
{
    auto content = read_text_file(path);
    if (!content) {
        return std::unexpected(content.error());
    }
    const JSONDocument document = JSONDocument::from_json(*content);
    if (!document.is_object()) {
        return fail(ErrorCode::Format, "{} is not a JSON object", utf8_from_path(path));
    }
    return document.object();
}

/** Writes @p json next to @p path and renames it over @p path, so a reader never sees half a file. */
Expected<void> write_object(const std::filesystem::path& path, const JSONObject& json)
{
    const std::filesystem::path temporary = path_from_utf8(utf8_from_path(path) + ".tmp");
    if (auto written = write_text_file(temporary, JSONDocument(json).to_json()); !written) {
        return written;
    }
    std::error_code ec;
    std::filesystem::rename(temporary, path, ec);
    if (ec) {
        return fail(ErrorCode::Io, "cannot write {}: {}", utf8_from_path(path), ec.message());
    }
    return {};
}

JSONArray device_names(const std::vector<InferenceDevice>& devices)
{
    JSONArray array;
    for (const InferenceDevice device : devices) {
        // A named value: moving a JSONValue temporary into the array trips GCC 14's -Wmaybe-uninitialized at -O1
        const JSONValue item(std::string(inference_device_name(device)));
        array.append(item);
    }
    return array;
}

JSONObject installed_file_json(const InstalledFile& file)
{
    return JSONObject{{"file", file.file},
                      {"bytes", static_cast<std::int64_t>(file.bytes)},
                      {"sha256", file.sha256},
                      {"devices", device_names(file.devices)},
                      {"source", file.source},
                      {"installed_at", file.installed_at}};
}

InstalledFile installed_file_from_json(const JSONObject& json)
{
    InstalledFile file;
    file.file = std::string(json["file"].to_string());
    file.bytes = static_cast<std::uint64_t>(std::max<std::int64_t>(json["bytes"].to_integer(), 0));
    file.sha256 = std::string(json["sha256"].to_string());
    for (const JSONValue& name : json["devices"].to_array()) {
        if (const std::optional<InferenceDevice> device = inference_device_from_name(name.to_string())) {
            file.devices.push_back(*device);
        }
    }
    file.source = std::string(json["source"].to_string());
    file.installed_at = std::string(json["installed_at"].to_string());
    return file;
}

/** The record of an installed model: installed.json of its folder, with the manifest's model entry and licence. */
struct Record
{
    ModelManifest bundle;             /**< The bundle with this model only, as installed. */
    std::vector<InstalledFile> files; /**< Installed files. */
};

Expected<Record> read_record(const std::filesystem::path& folder)
{
    auto json = read_object(folder / kInstalled);
    if (!json) {
        return std::unexpected(json.error());
    }
    if ((*json)["schema"].to_string() != kInstalledSchema) {
        return fail(ErrorCode::Format, "{}: not an installed-model record", utf8_from_path(folder / kInstalled));
    }
    auto bundle = ModelManifest::from_json((*json)["manifest"].to_object());
    if (!bundle) {
        return std::unexpected(bundle.error());
    }
    Record record{.bundle = std::move(*bundle), .files = {}};
    for (const JSONValue& item : (*json)["files"].to_array()) {
        record.files.push_back(installed_file_from_json(item.to_object()));
    }
    return record;
}

Expected<void> write_record(const std::filesystem::path& folder, const Record& record)
{
    JSONArray files;
    for (const InstalledFile& file : record.files) {
        // A named value: moving a JSONValue temporary into the array trips GCC 14's -Wmaybe-uninitialized at -O1
        const JSONValue item(installed_file_json(file));
        files.append(item);
    }
    return write_object(folder / kInstalled, JSONObject{{"schema", std::string(kInstalledSchema)}, {"manifest", record.bundle.to_json()}, {"files", files}});
}

/** @return The manifest reduced to @p model, for the record of an installed model. */
ModelManifest single_model(const ModelManifest& manifest, const ManifestModel& model)
{
    ModelManifest bundle = manifest;
    bundle.models = {model};
    return bundle;
}

/** Copies @p source into @p part from the bytes @p part already holds. */
Expected<void> copy_resuming(const std::filesystem::path& source, const std::filesystem::path& part, const InstallOptions& options,
                             const std::string& file, std::optional<std::uint64_t> total)
{
    std::ifstream in(source, std::ios::binary);
    if (!in) {
        return fail(ErrorCode::Io, "cannot read {}", utf8_from_path(source));
    }
    std::uint64_t done = size_or_zero(part);
    in.seekg(static_cast<std::streamoff>(done));
    std::ofstream out(part, std::ios::binary | std::ios::app);
    if (!in || !out) {
        return fail(ErrorCode::Io, "cannot resume {} into {}", utf8_from_path(source), utf8_from_path(part));
    }
    std::vector<char> block(kBlock);
    while (in) {
        if (options.cancelled && options.cancelled()) {
            return fail(ErrorCode::Cancelled, "the installation of {} was cancelled; it resumes from {} bytes", file, done);
        }
        in.read(block.data(), static_cast<std::streamsize>(block.size()));
        const std::streamsize count = in.gcount();
        if (count <= 0) {
            break;
        }
        out.write(block.data(), count);
        if (!out) {
            return fail(ErrorCode::Io, "cannot write {}", utf8_from_path(part));
        }
        done += static_cast<std::uint64_t>(count);
        if (options.progress) {
            options.progress(InstallProgress{.file = file, .done = done, .total = total});
        }
    }
    return {};
}

/** @return The local file @p location names: a file URL, a file, or a folder holding @p file. */
std::filesystem::path local_source(std::string_view location, std::string_view file)
{
    std::string_view path = location;
    if (path.starts_with("file://")) {
        path.remove_prefix(7);
    }
    std::filesystem::path local = path_from_utf8(path);
    std::error_code ec;
    if (std::filesystem::is_directory(local, ec)) {
        local /= path_from_utf8(file);
    }
    return local;
}

bool is_remote(std::string_view location)
{
    return location.starts_with("https://") || location.starts_with("http://");
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

HumanConsent::HumanConsent(std::string modelId, std::string licenceId, ConsentOrigin origin)
: m_modelId(std::move(modelId))
, m_licenceId(std::move(licenceId))
, m_origin(origin)
{
}

//=============================================================================================================

HumanConsent HumanConsent::fromDialog(std::string modelId, std::string licenceId)
{
    return {std::move(modelId), std::move(licenceId), ConsentOrigin::Dialog};
}

//=============================================================================================================

HumanConsent HumanConsent::fromCommandLine(std::string acceptedModelId, std::string licenceId)
{
    return {std::move(acceptedModelId), std::move(licenceId), ConsentOrigin::CommandLine};
}

//=============================================================================================================

const std::string& HumanConsent::modelId() const noexcept
{
    return m_modelId;
}

//=============================================================================================================

const std::string& HumanConsent::licenceId() const noexcept
{
    return m_licenceId;
}

//=============================================================================================================

ConsentOrigin HumanConsent::origin() const noexcept
{
    return m_origin;
}

//=============================================================================================================

UnattendedScope::UnattendedScope() noexcept
{
    ++t_unattendedDepth;
}

//=============================================================================================================

UnattendedScope::~UnattendedScope()
{
    --t_unattendedDepth;
}

//=============================================================================================================

bool UnattendedScope::active() noexcept
{
    return t_unattendedDepth > 0;
}

//=============================================================================================================

ModelStore::ModelStore(std::filesystem::path root)
: m_root(std::move(root))
, m_fetcher(curlFetcher())
{
}

//=============================================================================================================

std::filesystem::path ModelStore::defaultRoot()
{
    return user_settings_dir() / "models";
}

//=============================================================================================================

const std::filesystem::path& ModelStore::root() const noexcept
{
    return m_root;
}

//=============================================================================================================

void ModelStore::setFetcher(Fetcher fetcher)
{
    m_fetcher = std::move(fetcher);
}

//=============================================================================================================

ModelStore::Fetcher ModelStore::curlFetcher()
{
    return [](const std::string& url, const std::filesystem::path& part, const InstallOptions& options) -> Expected<void> {
        const std::string file = utf8_from_path(part.stem());
        auto run = [&](bool resume) {
            std::vector<std::string> args{"--fail", "--location", "--silent", "--show-error", "--retry", "2", "--output", utf8_from_path(part)};
            if (resume) {
                args.insert(args.begin(), {"--continue-at", "-"});
            }
            args.push_back(url);
            ProcessOptions process;
            process.cancelled = [&]() {
                if (options.progress) {
                    options.progress(InstallProgress{.file = file, .done = size_or_zero(part), .total = std::nullopt});
                }
                return options.cancelled && options.cancelled();
            };
            return run_process("curl", args, process);
        };
        ProcessResult result = run(size_or_zero(part) > 0);
        if (!result.started) {
            return fail(ErrorCode::Unsupported, "cannot run curl to download {} ({}); install the file from a local copy", url, result.error);
        }
        if (result.cancelled) {
            return fail(ErrorCode::Cancelled, "the download of {} was cancelled; it resumes from {} bytes", url, size_or_zero(part));
        }
        constexpr int kRangeNotSupported = 33;
        if (result.exit_code == kRangeNotSupported) {
            std::error_code ec;
            std::filesystem::remove(part, ec);
            result = run(false);
        }
        if (!result.ok()) {
            return fail(ErrorCode::Io, "cannot download {}: curl exit code {}: {}", url, result.exit_code, trimmed(result.std_err));
        }
        return {};
    };
}

//=============================================================================================================

std::vector<InstalledModel> ModelStore::list() const
{
    std::vector<InstalledModel> models;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(m_root, ec)) {
        if (!entry.is_directory(ec)) {
            continue;
        }
        if (auto model = find(utf8_from_path(entry.path().filename()))) {
            models.push_back(std::move(*model));
        }
    }
    std::ranges::sort(models, {}, &InstalledModel::id);
    return models;
}

//=============================================================================================================

std::optional<InstalledModel> ModelStore::find(std::string_view modelId) const
{
    if (!safe_id(modelId)) {
        return std::nullopt;
    }
    const std::filesystem::path folder = m_root / path_from_utf8(modelId);
    std::error_code ec;
    if (!std::filesystem::is_directory(folder, ec)) {
        return std::nullopt;
    }
    InstalledModel model;
    model.id = std::string(modelId);
    model.folder = folder;
    model.bytes = folder_bytes(folder);
    for (const auto& entry : std::filesystem::directory_iterator(folder, ec)) {
        if (entry.path().extension() == kPartial) {
            model.partial_bytes += size_or_zero(entry.path());
        }
    }
    if (auto record = read_record(folder)) {
        model.bundle = record->bundle.id;
        model.version = record->bundle.version;
        model.licence = record->bundle.licence;
        if (const ManifestModel* entry = record->bundle.findModel(modelId)) {
            model.title = entry->title;
        }
        model.files = std::move(record->files);
    }
    return model;
}

//=============================================================================================================

Expected<InstalledFile> ModelStore::install(const ModelManifest& manifest, std::string_view modelId, std::string_view file, const InstallOptions& options)
{
    const ManifestModel* model = manifest.findModel(modelId);
    if (model == nullptr) {
        return fail(ErrorCode::NotFound, "the manifest '{}' has no model '{}'", manifest.id, modelId);
    }
    if (!safe_id(modelId)) {
        return fail(ErrorCode::InvalidArgument, "the model id '{}' cannot name a folder of the store", modelId);
    }
    const ManifestVariant* variant = nullptr;
    if (file.empty()) {
        const auto first = std::ranges::find_if(model->variants, [](const ManifestVariant& v) { return !v.sha256.empty(); });
        variant = first == model->variants.end() ? nullptr : &*first;
        if (variant == nullptr) {
            return fail(ErrorCode::InvalidArgument, "no file of '{}' is published yet: the manifest has no SHA-256 to check one against", modelId);
        }
    } else {
        variant = model->findVariant(file);
        if (variant == nullptr) {
            return fail(ErrorCode::NotFound, "the model '{}' has no file '{}'", modelId, file);
        }
    }
    if (variant->sha256.empty()) {
        return fail(ErrorCode::InvalidArgument, "{} of '{}' is not published yet: the manifest has no SHA-256 to check it against", variant->file, modelId);
    }
    if (!licenceAccepted(manifest, modelId, variant->file)) {
        return fail(ErrorCode::InvalidArgument,
                    "the licence {} of '{}' must be accepted by a person before the download, in the Models panel or with "
                    "--accept-license {} on the command line; agents cannot accept it",
                    manifest.licence.id, modelId, modelId);
    }

    const std::filesystem::path folder = m_root / path_from_utf8(modelId);
    const std::filesystem::path target = folder / path_from_utf8(variant->file);
    const std::filesystem::path part = path_from_utf8(utf8_from_path(target) + kPartial);
    std::error_code ec;
    std::filesystem::create_directories(folder, ec);
    if (ec) {
        return fail(ErrorCode::Io, "cannot create {}: {}", utf8_from_path(folder), ec.message());
    }

    Record record{.bundle = single_model(manifest, *model), .files = {}};
    if (auto existing = read_record(folder)) {
        record.files = std::move(existing->files);
    }
    const auto known = std::ranges::find(record.files, variant->file, &InstalledFile::file);
    if (known != record.files.end() && known->sha256 == variant->sha256 && size_or_zero(target) == known->bytes) {
        if (auto hash = file_sha256(target); hash && *hash == variant->sha256) {
            return *known;
        }
    }

    // Fetch into the partial file, resuming what it holds; a partial file longer than the file starts again
    if (variant->bytes && size_or_zero(part) > *variant->bytes) {
        std::filesystem::remove(part, ec);
    }
    std::vector<std::string> sources;
    if (!options.source.empty()) {
        sources.push_back(options.source);
    } else {
        sources = variant->urls;
    }
    if (sources.empty()) {
        return fail(ErrorCode::Io, "{} of '{}' has no URL; install it from a local file", variant->file, modelId);
    }
    std::string used;
    Error lastError(ErrorCode::Io, "no source");
    for (const std::string& source : sources) {
        Expected<void> fetched;
        if (is_remote(source) && !m_fetcher) {
            fetched = fail(ErrorCode::Unsupported, "no fetcher for {}", source);
        } else if (is_remote(source)) {
            fetched = m_fetcher(source, part, options);
        } else {
            fetched = copy_resuming(local_source(source, variant->file), part, options, variant->file, variant->bytes);
        }
        if (fetched) {
            used = source;
            break;
        }
        if (fetched.error().code == ErrorCode::Cancelled) {
            return std::unexpected(fetched.error());
        }
        lastError = fetched.error();
    }
    if (used.empty()) {
        return std::unexpected(lastError);
    }

    // Size and SHA-256, then the file takes its place
    const std::uint64_t bytes = size_or_zero(part);
    auto hash = file_sha256(part);
    if (!hash) {
        return std::unexpected(hash.error());
    }
    if ((variant->bytes && bytes != *variant->bytes) || *hash != variant->sha256) {
        std::filesystem::remove(part, ec);
        return fail(ErrorCode::Format, "{} from {} is corrupted or another file ({} bytes, SHA-256 {}; the manifest says {} bytes, {}); it was removed",
                    variant->file, used, bytes, *hash, variant->bytes ? std::to_string(*variant->bytes) : std::string("?"), variant->sha256);
    }
    std::filesystem::rename(part, target, ec);
    if (ec) {
        return fail(ErrorCode::Io, "cannot move {} into place: {}", utf8_from_path(part), ec.message());
    }
    InstalledFile installed{.file = variant->file, .bytes = bytes, .sha256 = *hash, .devices = variant->devices, .source = used, .installed_at = now_utc()};
    std::erase_if(record.files, [&](const InstalledFile& f) { return f.file == variant->file; });
    record.files.push_back(installed);
    if (auto written = write_record(folder, record); !written) {
        return std::unexpected(written.error());
    }
    return installed;
}

//=============================================================================================================

Expected<void> ModelStore::acceptLicence(const ModelManifest& manifest, std::string_view modelId, const HumanConsent& consent)
{
    if (UnattendedScope::active()) {
        return fail(ErrorCode::Unsupported, "a licence is accepted by a person, never by an agent, a script or the control channel (D53)");
    }
    const ManifestModel* model = manifest.findModel(modelId);
    if (model == nullptr) {
        return fail(ErrorCode::NotFound, "the manifest '{}' has no model '{}'", manifest.id, modelId);
    }
    if (consent.modelId() != modelId || consent.licenceId() != manifest.licence.id) {
        return fail(ErrorCode::InvalidArgument, "the consent is for {} under {}, not for {} under {}", consent.modelId(), consent.licenceId(), modelId,
                    manifest.licence.id);
    }
    std::vector<LicenceAcceptance> records = acceptances();
    const std::string time = now_utc();
    std::size_t added = 0;
    for (const ManifestVariant& variant : model->variants) {
        if (variant.sha256.empty()) {
            continue;
        }
        records.push_back(LicenceAcceptance{.model = model->id,
                                            .licence = manifest.licence.id,
                                            .file = variant.file,
                                            .sha256 = variant.sha256,
                                            .accepted_at = time,
                                            .origin = consent.origin()});
        ++added;
    }
    if (added == 0) {
        return fail(ErrorCode::InvalidArgument, "no file of '{}' is published yet, so there is no SHA-256 to record the acceptance for", modelId);
    }
    JSONArray array;
    for (const LicenceAcceptance& record : records) {
        // A named value: moving a JSONValue temporary into the array trips GCC 14's -Wmaybe-uninitialized at -O1
        const JSONValue item(JSONObject{{"model", record.model},
                                        {"licence", record.licence},
                                        {"file", record.file},
                                        {"sha256", record.sha256},
                                        {"accepted_at", record.accepted_at},
                                        {"origin", std::string(origin_name(record.origin))}});
        array.append(item);
    }
    std::error_code ec;
    std::filesystem::create_directories(m_root, ec);
    return write_object(m_root / kAcceptances, JSONObject{{"schema", std::string(kAcceptanceSchema)}, {"acceptances", array}});
}

//=============================================================================================================

bool ModelStore::licenceAccepted(const ModelManifest& manifest, std::string_view modelId, std::string_view file) const
{
    if (!manifest.licence.requires_acceptance) {
        return true;
    }
    const ManifestModel* model = manifest.findModel(modelId);
    if (model == nullptr) {
        return false;
    }
    const std::vector<LicenceAcceptance> records = acceptances();
    bool any = false;
    for (const ManifestVariant& variant : model->variants) {
        if ((!file.empty() && variant.file != file) || (file.empty() && variant.sha256.empty())) {
            continue;
        }
        any = true;
        const bool accepted = !variant.sha256.empty() && std::ranges::any_of(records, [&](const LicenceAcceptance& r) {
            return r.model == model->id && r.licence == manifest.licence.id && r.file == variant.file && r.sha256 == variant.sha256;
        });
        if (!accepted) {
            return false;
        }
    }
    return any;
}

//=============================================================================================================

std::vector<LicenceAcceptance> ModelStore::acceptances() const
{
    std::vector<LicenceAcceptance> records;
    auto json = read_object(m_root / kAcceptances);
    if (!json || (*json)["schema"].to_string() != kAcceptanceSchema) {
        return records;
    }
    for (const JSONValue& item : (*json)["acceptances"].to_array()) {
        const JSONObject& r = item.to_object();
        records.push_back(LicenceAcceptance{.model = std::string(r["model"].to_string()),
                                            .licence = std::string(r["licence"].to_string()),
                                            .file = std::string(r["file"].to_string()),
                                            .sha256 = std::string(r["sha256"].to_string()),
                                            .accepted_at = std::string(r["accepted_at"].to_string()),
                                            .origin = r["origin"].to_string() == "command_line" ? ConsentOrigin::CommandLine : ConsentOrigin::Dialog});
    }
    return records;
}

//=============================================================================================================

Expected<std::vector<ModelVariant>> ModelStore::resolve(std::string_view modelId, bool verifyHashes) const
{
    if (!safe_id(modelId)) {
        return fail(ErrorCode::NotFound, "'{}' is not installed", modelId);
    }
    const std::filesystem::path folder = m_root / path_from_utf8(modelId);
    auto record = read_record(folder);
    if (!record) {
        return fail(ErrorCode::NotFound, "'{}' is not installed in {}", modelId, utf8_from_path(m_root));
    }
    const ManifestModel* model = record->bundle.findModel(modelId);
    if (model == nullptr || record->files.empty()) {
        return fail(ErrorCode::NotFound, "'{}' has no installed file", modelId);
    }
    std::vector<std::string> files;
    for (const InstalledFile& file : record->files) {
        const std::filesystem::path path = folder / path_from_utf8(file.file);
        if (size_or_zero(path) != file.bytes) {
            return fail(ErrorCode::Format, "{} of '{}' is missing or has another size than when it was installed; reinstall it", file.file, modelId);
        }
        if (verifyHashes) {
            auto hash = file_sha256(path);
            if (!hash || *hash != file.sha256) {
                return fail(ErrorCode::Format, "{} of '{}' is corrupted: its SHA-256 differs from the one checked at installation; reinstall it", file.file,
                            modelId);
            }
        }
        files.push_back(file.file);
    }
    return model_variants(*model, folder, files);
}

//=============================================================================================================

Expected<std::uint64_t> ModelStore::remove(std::string_view modelId)
{
    if (!safe_id(modelId)) {
        return fail(ErrorCode::NotFound, "'{}' is not in the store", modelId);
    }
    const std::filesystem::path folder = m_root / path_from_utf8(modelId);
    std::error_code ec;
    if (!std::filesystem::is_directory(folder, ec)) {
        return fail(ErrorCode::NotFound, "'{}' is not in the store", modelId);
    }
    const std::uint64_t bytes = folder_bytes(folder);
    std::filesystem::remove_all(folder, ec);
    if (ec) {
        return fail(ErrorCode::Io, "cannot remove {}: {}", utf8_from_path(folder), ec.message());
    }
    return bytes;
}

//=============================================================================================================

std::uint64_t ModelStore::diskUsage() const
{
    return folder_bytes(m_root);
}

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

Expected<std::string> mne::file_sha256(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return fail(ErrorCode::Io, "cannot read {}", utf8_from_path(path));
    }
    SHA256 hash;
    std::vector<char> block(kBlock);
    while (in) {
        in.read(block.data(), static_cast<std::streamsize>(block.size()));
        const std::streamsize count = in.gcount();
        if (count <= 0) {
            break;
        }
        hash.update(std::as_bytes(std::span(block.data(), static_cast<std::size_t>(count))));
    }
    return to_hex(hash.digest());
}
