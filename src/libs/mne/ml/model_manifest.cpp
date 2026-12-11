//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     model_manifest.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    ModelManifest definitions.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "model_manifest.h"
#include <mne/base/byte_stream.h>
#include <mne/base/json.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cctype>
#include <set>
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

std::string text(const JSONObject& json, std::string_view key)
{
    return std::string(json[key].to_string());
}

std::vector<std::string> strings(const JSONValue& value)
{
    std::vector<std::string> result;
    for (const JSONValue& item : value.to_array()) {
        result.emplace_back(item.to_string());
    }
    return result;
}

JSONArray string_array(const std::vector<std::string>& values)
{
    JSONArray array;
    for (const std::string& value : values) {
        // A named value: moving a JSONValue temporary into the array trips GCC 14's -Wmaybe-uninitialized at -O1
        const JSONValue item(value);
        array.append(item);
    }
    return array;
}

bool is_sha256(std::string_view hex)
{
    return hex.size() == 64 && std::ranges::all_of(hex, [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0 || (c >= 'a' && c <= 'f'); });
}

ModelLicence licence_from_json(const JSONObject& json)
{
    ModelLicence licence;
    licence.id = text(json, "id");
    licence.url = text(json, "url");
    licence.notice = text(json, "notice");
    licence.non_commercial = json["non_commercial"].to_bool();
    licence.requires_acceptance = json["requires_acceptance"].to_bool();
    return licence;
}

JSONObject licence_to_json(const ModelLicence& licence)
{
    return JSONObject{{"id", licence.id},
                      {"url", licence.url},
                      {"notice", licence.notice},
                      {"non_commercial", licence.non_commercial},
                      {"requires_acceptance", licence.requires_acceptance}};
}

Expected<TensorSchema> tensor_from_json(const JSONObject& json, std::string_view model)
{
    TensorSchema tensor;
    tensor.name = text(json, "name");
    if (tensor.name.empty()) {
        return fail(ErrorCode::Format, "model '{}': a tensor without a name", model);
    }
    for (const JSONValue& dimension : json["shape"].to_array()) {
        if (!dimension.is_integer() || (dimension.to_integer() < 1 && dimension.to_integer() != -1)) {
            return fail(ErrorCode::Format, "model '{}', tensor '{}': dimensions are positive integers or -1", model, tensor.name);
        }
        tensor.shape.push_back(dimension.to_integer());
    }
    tensor.element = std::string(json["element"].to_string("float32"));
    tensor.axes = strings(json["axes"]);
    if (!tensor.axes.empty() && tensor.axes.size() != tensor.shape.size()) {
        return fail(ErrorCode::Format, "model '{}', tensor '{}': {} axes for {} dimensions", model, tensor.name, tensor.axes.size(), tensor.shape.size());
    }
    tensor.unit = text(json, "unit");
    tensor.coordinate_frame = text(json, "coordinate_frame");
    tensor.description = text(json, "description");
    return tensor;
}

JSONObject tensor_to_json(const TensorSchema& tensor)
{
    JSONArray shape;
    for (const std::int64_t dimension : tensor.shape) {
        // A named value: moving a JSONValue temporary into the array trips GCC 14's -Wmaybe-uninitialized at -O1
        const JSONValue item(dimension);
        shape.append(item);
    }
    return JSONObject{{"name", tensor.name},
                      {"shape", shape},
                      {"element", tensor.element},
                      {"axes", string_array(tensor.axes)},
                      {"unit", tensor.unit},
                      {"coordinate_frame", tensor.coordinate_frame},
                      {"description", tensor.description}};
}

Expected<ManifestVariant> variant_from_json(const JSONObject& json, std::string_view model)
{
    ManifestVariant variant;
    variant.file = text(json, "file");
    if (variant.file.empty() || path_from_utf8(variant.file).filename() != path_from_utf8(variant.file) || variant.file == "." || variant.file == "..") {
        return fail(ErrorCode::Format, "model '{}': a variant's file must be a plain file name, not '{}'", model, variant.file);
    }
    variant.format = text(json, "format");
    variant.backend = text(json, "backend");
    for (const std::string& name : strings(json["devices"])) {
        const std::optional<InferenceDevice> device = inference_device_from_name(name);
        if (!device) {
            return fail(ErrorCode::Format, "model '{}', file '{}': unknown device '{}'", model, variant.file, name);
        }
        variant.devices.push_back(*device);
    }
    if (variant.devices.empty()) {
        variant.devices.push_back(InferenceDevice::Cpu);
    }
    const std::optional<ModelPrecision> precision = model_precision_from_name(json["precision"].to_string("float32"));
    if (!precision) {
        return fail(ErrorCode::Format, "model '{}', file '{}': unknown precision '{}'", model, variant.file, json["precision"].to_string());
    }
    variant.precision = *precision;
    variant.urls = strings(json["urls"]);
    if (json["bytes"].is_integer() && json["bytes"].to_integer() >= 0) {
        variant.bytes = static_cast<std::uint64_t>(json["bytes"].to_integer());
    }
    variant.sha256 = to_lower(json["sha256"].to_string());
    variant.published = json["published"].to_bool();
    if (!variant.sha256.empty() && !is_sha256(variant.sha256)) {
        return fail(ErrorCode::Format, "model '{}', file '{}': the SHA-256 must be 64 hex digits", model, variant.file);
    }
    if (variant.published && (variant.sha256.empty() || !variant.bytes || variant.urls.empty())) {
        return fail(ErrorCode::Format, "model '{}', file '{}': a published file needs its size, SHA-256 and a URL", model, variant.file);
    }
    return variant;
}

JSONObject variant_to_json(const ManifestVariant& variant)
{
    StringList devices;
    for (const InferenceDevice device : variant.devices) {
        devices.emplace_back(inference_device_name(device));
    }
    return JSONObject{{"file", variant.file},
                      {"format", variant.format},
                      {"backend", variant.backend},
                      {"devices", string_array(devices)},
                      {"precision", std::string(model_precision_name(variant.precision))},
                      {"urls", string_array(variant.urls)},
                      {"bytes", variant.bytes ? JSONValue(static_cast<std::int64_t>(*variant.bytes)) : JSONValue(nullptr)},
                      {"sha256", variant.sha256.empty() ? JSONValue(nullptr) : JSONValue(variant.sha256)},
                      {"published", variant.published}};
}

Expected<ManifestModel> model_from_json(const JSONObject& json)
{
    ManifestModel model;
    model.id = text(json, "id");
    const bool safe = !model.id.empty() && model.id.front() != '.' && std::ranges::all_of(model.id, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
    });
    if (!safe) {
        return fail(ErrorCode::Format, "the model id '{}' must be lower-case letters, digits, '.', '_' and '-'", model.id);
    }
    model.title = text(json, "title");
    model.description = text(json, "description");
    model.task = text(json, "task");
    model.parameters = static_cast<std::uint64_t>(std::max<std::int64_t>(json["parameters"].to_integer(), 0));
    model.preprocessing = text(json, "preprocessing");
    for (const auto& [key, target] : {std::pair{"inputs", &model.inputs}, std::pair{"outputs", &model.outputs}}) {
        for (const JSONValue& item : json[key].to_array()) {
            auto tensor = tensor_from_json(item.to_object(), model.id);
            if (!tensor) {
                return std::unexpected(tensor.error());
            }
            target->push_back(std::move(*tensor));
        }
    }
    const JSONObject& parity = json["parity"].to_object();
    model.parity.reference = text(parity, "reference");
    model.parity.inputs = text(parity, "inputs");
    model.parity.weights = text(parity, "weights");
    model.parity.max_abs = parity["max_abs"].to_double();
    model.parity.min_cosine = parity["min_cosine"].to_double();
    const JSONObject& measured = parity["measured"].to_object();
    for (const std::string& key : measured.keys()) {
        if (!measured[key].is_number()) {
            return fail(ErrorCode::Format, "model '{}': parity.measured.{} is not a number", model.id, key);
        }
        model.parity.measured.emplace(key, measured[key].to_double());
    }
    for (const JSONValue& item : json["variants"].to_array()) {
        auto variant = variant_from_json(item.to_object(), model.id);
        if (!variant) {
            return std::unexpected(variant.error());
        }
        model.variants.push_back(std::move(*variant));
    }
    if (model.variants.empty()) {
        return fail(ErrorCode::Format, "model '{}' has no variants", model.id);
    }
    return model;
}

JSONObject model_to_json(const ManifestModel& model)
{
    JSONArray inputs;
    JSONArray outputs;
    JSONArray variants;
    for (const TensorSchema& tensor : model.inputs) {
        // A named value: moving a JSONValue temporary into the array trips GCC 14's -Wmaybe-uninitialized at -O1
        const JSONValue item(tensor_to_json(tensor));
        inputs.append(item);
    }
    for (const TensorSchema& tensor : model.outputs) {
        // A named value: moving a JSONValue temporary into the array trips GCC 14's -Wmaybe-uninitialized at -O1
        const JSONValue item(tensor_to_json(tensor));
        outputs.append(item);
    }
    for (const ManifestVariant& variant : model.variants) {
        // A named value: moving a JSONValue temporary into the array trips GCC 14's -Wmaybe-uninitialized at -O1
        const JSONValue item(variant_to_json(variant));
        variants.append(item);
    }
    JSONObject measured;
    for (const auto& [key, value] : model.parity.measured) {
        measured.insert(key, value);
    }
    const JSONObject parity{{"reference", model.parity.reference},
                            {"inputs", model.parity.inputs},
                            {"weights", model.parity.weights},
                            {"max_abs", model.parity.max_abs},
                            {"min_cosine", model.parity.min_cosine},
                            {"measured", measured}};
    return JSONObject{{"id", model.id},
                      {"title", model.title},
                      {"description", model.description},
                      {"task", model.task},
                      {"parameters", static_cast<std::int64_t>(model.parameters)},
                      {"preprocessing", model.preprocessing},
                      {"inputs", inputs},
                      {"outputs", outputs},
                      {"parity", parity},
                      {"variants", variants}};
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

const ManifestVariant* ManifestModel::findVariant(std::string_view file) const
{
    const auto variant = std::ranges::find(variants, file, &ManifestVariant::file);
    return variant == variants.end() ? nullptr : &*variant;
}

//=============================================================================================================

Expected<ModelManifest> ModelManifest::from_json(const JSONObject& json)
{
    if (json["schema"].to_string() != schema) {
        return fail(ErrorCode::Format, "not a model manifest: schema '{}', expected '{}'", json["schema"].to_string(), schema);
    }
    ModelManifest manifest;
    manifest.id = text(json, "id");
    manifest.version = text(json, "version");
    if (manifest.id.empty() || manifest.version.empty()) {
        return fail(ErrorCode::Format, "a model manifest needs an id and a version");
    }
    manifest.title = text(json, "title");
    manifest.publisher = text(json, "publisher");
    manifest.homepage = text(json, "homepage");
    manifest.licence = licence_from_json(json["licence"].to_object());
    manifest.code_licence = licence_from_json(json["code_licence"].to_object());
    if (manifest.licence.id.empty()) {
        return fail(ErrorCode::Format, "manifest '{}' names no licence of its files", manifest.id);
    }
    std::set<std::string, std::less<>> ids;
    std::set<std::string, std::less<>> files;
    for (const JSONValue& item : json["models"].to_array()) {
        auto model = model_from_json(item.to_object());
        if (!model) {
            return fail(ErrorCode::Format, "manifest '{}': {}", manifest.id, model.error().what());
        }
        if (!ids.insert(model->id).second) {
            return fail(ErrorCode::Format, "manifest '{}': the model id '{}' appears twice", manifest.id, model->id);
        }
        for (const ManifestVariant& variant : model->variants) {
            if (!files.insert(variant.file).second) {
                return fail(ErrorCode::Format, "manifest '{}': the file '{}' appears twice", manifest.id, variant.file);
            }
        }
        manifest.models.push_back(std::move(*model));
    }
    if (manifest.models.empty()) {
        return fail(ErrorCode::Format, "manifest '{}' has no models", manifest.id);
    }
    return manifest;
}

//=============================================================================================================

Expected<ModelManifest> ModelManifest::read(const std::filesystem::path& path)
{
    auto content = read_text_file(path);
    if (!content) {
        return std::unexpected(content.error());
    }
    JSONParseError error;
    const JSONDocument document = JSONDocument::from_json(*content, &error);
    if (!document.is_object()) {
        return fail(ErrorCode::Format, "{}: not a JSON object ({})", utf8_from_path(path), error.error_string());
    }
    auto manifest = from_json(document.object());
    if (!manifest) {
        return fail(ErrorCode::Format, "{}: {}", utf8_from_path(path), manifest.error().what());
    }
    return manifest;
}

//=============================================================================================================

JSONObject ModelManifest::to_json() const
{
    JSONArray array;
    for (const ManifestModel& model : models) {
        // A named value: moving a JSONValue temporary into the array trips GCC 14's -Wmaybe-uninitialized at -O1
        const JSONValue item(model_to_json(model));
        array.append(item);
    }
    return JSONObject{{"schema", std::string(schema)},
                      {"id", id},
                      {"version", version},
                      {"title", title},
                      {"publisher", publisher},
                      {"homepage", homepage},
                      {"licence", licence_to_json(licence)},
                      {"code_licence", licence_to_json(code_licence)},
                      {"models", array}};
}

//=============================================================================================================

const ManifestModel* ModelManifest::findModel(std::string_view modelId) const
{
    const auto model = std::ranges::find(models, modelId, &ManifestModel::id);
    return model == models.end() ? nullptr : &*model;
}

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

std::vector<ModelVariant> mne::model_variants(const ManifestModel& model, const std::filesystem::path& folder, const std::vector<std::string>& files)
{
    std::vector<ModelVariant> result;
    for (const ManifestVariant& variant : model.variants) {
        if (!files.empty() && std::ranges::find(files, variant.file) == files.end()) {
            continue;
        }
        for (const InferenceDevice device : variant.devices) {
            result.push_back(ModelVariant{.file = utf8_from_path(folder / path_from_utf8(variant.file)),
                                          .format = variant.format,
                                          .backend = variant.backend,
                                          .device = device,
                                          .precision = variant.precision});
        }
    }
    return result;
}
