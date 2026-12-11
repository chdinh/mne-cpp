//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     onnx_model.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April 2026
 * @brief    Implementation of @ref mne::ONNXModel including session creation, IO-binding cache and zero-copy predict.
 *
 * The translation unit holds every direct dependency on the ONNX
 * Runtime C++ API; mne_ml_onnx is built only when ORT is found. The single
 * static @c Ort::Env returned by @ref mne::ONNXModel::ortEnv is
 * shared by all sessions in the process; per-instance @c Ort::Session
 * and @c Ort::MemoryInfo are held in @c std::unique_ptr so the
 * destructor must live in this TU (the forward-declared Ort types are
 * incomplete at the header).
 *
 * @c load and @c load_variant open the file with the execution provider of
 * the chosen device in front of the CPU provider (the CPU alone for
 * @c load), @c GraphOptimizationLevel::ORT_ENABLE_ALL,
 * a single intra-op thread for deterministic output, disable
 * memory patterns to keep peak RSS small, and cache input/output node
 * names and shapes once so @c predict only pays for the actual
 * @c Session::Run call. @c predict builds a zero-copy @c Ort::Value over
 * the @ref mne::InferenceTensor buffer, runs the session, and copies the
 * first output back into an owning tensor. @c save is intentionally a
 * no-op: ONNX graphs are produced by their training framework, not by
 * this thin inference wrapper.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "onnx_model.h"
#include <mne/ml/backend_description.h>
#include <mne/ml/model_variant.h>

#include <onnxruntime_cxx_api.h>
#if __has_include(<dml_provider_factory.h>)
#include <dml_provider_factory.h>
#endif
#include <mne/base/log.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <string_view>
#include <tuple>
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

TensorElement tensor_element(ONNXTensorElementDataType type) noexcept
{
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
            return TensorElement::Float32;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
            return TensorElement::Float64;
        default:
            return TensorElement::Other;
    }
}

ONNXTensorElementDataType onnx_element(TensorElement element) noexcept
{
    return element == TensorElement::Float64 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}

std::size_t element_bytes(TensorElement element) noexcept
{
    return element == TensorElement::Float64 ? sizeof(double) : sizeof(float);
}

/** The execution provider of each device ONNX Runtime can run on, as Ort::GetAvailableProviders() names it. */
constexpr std::array<std::pair<InferenceDevice, std::string_view>, 6> kProviders{{
    {InferenceDevice::Cpu, "CPUExecutionProvider"},
    {InferenceDevice::Cuda, "CUDAExecutionProvider"},
    {InferenceDevice::TensorRt, "TensorrtExecutionProvider"},
    {InferenceDevice::CoreMl, "CoreMLExecutionProvider"},
    {InferenceDevice::DirectMl, "DmlExecutionProvider"},
    {InferenceDevice::WebGpu, "WebGpuExecutionProvider"},
}};

/**
 * Appends the execution provider of @p device to @p options, in front of the CPU provider. Throws Ort::Exception
 * if the runtime has no such provider or cannot start it, and Error for a device ONNX Runtime has no provider for.
 */
void append_provider(Ort::SessionOptions& options, InferenceDevice device, ModelPrecision precision)
{
    switch (device) {
        case InferenceDevice::Cpu:
            return;
        case InferenceDevice::CoreMl: {
            // The Neural Engine computes in float16: a float32 or float64 variant stays on the CPU and GPU
            const bool full = precision == ModelPrecision::Float32 || precision == ModelPrecision::Float64;
            options.AppendExecutionProvider("CoreML", {{"ModelFormat", "MLProgram"}, {"MLComputeUnits", full ? "CPUAndGPU" : "ALL"}});
            return;
        }
        case InferenceDevice::Cuda: {
            const Ort::CUDAProviderOptions cuda;
            options.AppendExecutionProvider_CUDA_V2(*cuda);
            return;
        }
        case InferenceDevice::TensorRt: {
            const Ort::TensorRTProviderOptions tensorRt;
            options.AppendExecutionProvider_TensorRT_V2(*tensorRt);
            return;
        }
        case InferenceDevice::WebGpu:
            options.AppendExecutionProvider("WebGPU", {});
            return;
        case InferenceDevice::DirectMl:
#if __has_include(<dml_provider_factory.h>)
            Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(options, 0));
            return;
#else
            throw Error(ErrorCode::Unsupported, "mne_ml_onnx was built without the DirectML header of ONNX Runtime (dml_provider_factory.h)");
#endif
        case InferenceDevice::Metal:
        case InferenceDevice::Vulkan:
            break;
    }
    throw Error(ErrorCode::Unsupported, std::format("ONNX Runtime has no execution provider for {}", inference_device_name(device)));
}

/** The tensor type info of every input or output of @p session, as ports. */
template<class Count, class Name, class Type>
std::vector<TensorPort> session_ports(Count count, Name name, Type type)
{
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<TensorPort> ports;
    const std::size_t n = count();
    ports.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        TensorPort port;
        port.name = name(i, allocator).get();
        const Ort::TypeInfo info = type(i);
        if (info.GetONNXType() == ONNX_TYPE_TENSOR) {
            const auto tensor = info.GetTensorTypeAndShapeInfo();
            port.shape = tensor.GetShape();
            port.element = tensor_element(tensor.GetElementType());
        }
        ports.push_back(std::move(port));
    }
    return ports;
}

/** Whether @p binding fits @p port: every dimension fixed, equal to the model's where the model fixes it, same type. */
bool fits(const TensorBinding& binding, const TensorPort& port)
{
    if (binding.data == nullptr || binding.element != port.element || binding.element == TensorElement::Other) {
        return false;
    }
    if (binding.shape.size() != port.shape.size()) {
        return false;
    }
    for (std::size_t d = 0; d < binding.shape.size(); ++d) {
        if (binding.shape[d] < 0 || (port.shape[d] >= 0 && port.shape[d] != binding.shape[d])) {
            return false;
        }
    }
    return true;
}

/**
 * A session of its own with buffers bound through an IoBinding. run() goes through the C API, which returns its
 * status instead of throwing.
 */
class ONNXBoundInference final : public BoundInference
{
public:
    ONNXBoundInference(Ort::Session session, const InferencePlacement& placement)
    : m_session(std::move(session))
    , m_binding(m_session)
    , m_memory(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU))
    , m_placement(placement)
    {
    }

    /** @param[in] count   Buffers that bind() will wrap. */
    void reserve(std::size_t count)
    {
        m_values.reserve(count);
    }

    /** Wraps @p binding's buffer in a tensor that the session reads or writes in place. */
    void bind(const TensorBinding& binding, bool input)
    {
        std::size_t count = 1;
        for (const std::int64_t dimension : binding.shape) {
            count *= static_cast<std::size_t>(dimension);
        }
        m_values.push_back(Ort::Value::CreateTensor(m_memory, binding.data, count * element_bytes(binding.element), binding.shape.data(),
                                                    binding.shape.size(), onnx_element(binding.element)));
        if (input) {
            m_binding.BindInput(binding.name.c_str(), m_values.back());
        } else {
            m_binding.BindOutput(binding.name.c_str(), m_values.back());
        }
    }

    bool run() noexcept MNE_NONBLOCKING override
    {
        // ONNX Runtime allocates its execution frame and may lock inside Run: allocation_free() says so
        const RealtimeExemption exemption;
        return run_session();
    }

    [[nodiscard]] bool allocation_free() const noexcept override
    {
        return false;
    }

    [[nodiscard]] InferencePlacement placement() const noexcept override
    {
        return m_placement;
    }

private:
    MNE_NONBLOCKING_UNCHECKED_BEGIN
    bool run_session() noexcept MNE_NONBLOCKING
    {
        const OrtApi& api = Ort::GetApi();
        OrtStatus* status = api.RunWithBinding(m_session, m_runOptions, m_binding);
        if (status == nullptr) {
            return true;
        }
        api.ReleaseStatus(status);
        return false;
    }
    MNE_NONBLOCKING_UNCHECKED_END

    Ort::Session m_session;
    Ort::IoBinding m_binding;
    Ort::MemoryInfo m_memory;
    Ort::RunOptions m_runOptions;
    std::vector<Ort::Value> m_values;
    InferencePlacement m_placement;
};

} // namespace

//=============================================================================================================
// STATIC HELPERS
//=============================================================================================================

Ort::Env& ONNXModel::ortEnv()
{
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "mne-cpp");
    return env;
}

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

ONNXModel::ONNXModel()
{
}

//=============================================================================================================

ONNXModel::~ONNXModel()
{
    // Explicit destructor needed so unique_ptr can see the complete ORT types.
}

//=============================================================================================================

InferenceTensor ONNXModel::predict(const InferenceTensor& input) const
{
    if (!m_session) {
        throw std::runtime_error("ONNXModel::predict – No ONNX model loaded. Call load() first.");
    }

    // Create input Ort::Value — zero-copy from InferenceTensor's row-major float buffer
    auto inputShape = input.shape();
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        *m_memoryInfo,
        const_cast<float*>(input.data()),
        static_cast<size_t>(input.size()),
        inputShape.data(),
        inputShape.size());

    // Build C-string name arrays for Run()
    std::vector<const char*> inputNamePtrs;
    inputNamePtrs.reserve(m_inputNames.size());
    for (const auto& n : m_inputNames)
        inputNamePtrs.push_back(n.c_str());

    std::vector<const char*> outputNamePtrs;
    outputNamePtrs.reserve(m_outputNames.size());
    for (const auto& n : m_outputNames)
        outputNamePtrs.push_back(n.c_str());

    // Run inference
    Ort::RunOptions runOpts;
    auto outputTensors = m_session->Run(
        runOpts,
        inputNamePtrs.data(), &inputTensor, inputNamePtrs.size(),
        outputNamePtrs.data(), outputNamePtrs.size());

    if (outputTensors.empty() || !outputTensors[0].IsTensor()) {
        throw std::runtime_error("ONNXModel::predict – Model produced no valid output tensor.");
    }

    // Extract output shape and data — copy into an owning InferenceTensor
    auto outputInfo = outputTensors[0].GetTensorTypeAndShapeInfo();
    std::vector<int64_t> outputShape = outputInfo.GetShape();
    const float* outputData = outputTensors[0].GetTensorData<float>();

    return InferenceTensor(outputData, std::move(outputShape));
}

//=============================================================================================================

bool ONNXModel::save(const std::string& /*path*/) const
{
    mne::Log::warning("ONNXModel::save – ONNX models cannot be saved from this interface.");
    return false;
}

//=============================================================================================================

bool ONNXModel::load(const std::string& path)
{
    const Expected<void> opened = open(path, InferenceDevice::Cpu, ModelPrecision::Float32);
    if (!opened) {
        mne::Log::warning("ONNXModel::load – {}", opened.error().what());
    }
    return opened.has_value();
}

//=============================================================================================================

Expected<void> ONNXModel::load_variant(const ModelVariant& variant, InferenceDevice device)
{
    return open(variant.file, device, variant.precision);
}

//=============================================================================================================

InferenceDevice ONNXModel::device() const
{
    return m_device;
}

//=============================================================================================================

BackendDescription ONNXModel::backend_description()
{
    BackendDescription description;
    description.name = "onnx";
    description.version = Ort::GetVersionString();
    description.formats = {"onnx"};
    description.extensions = {".onnx"};
    const std::vector<std::string> offered = Ort::GetAvailableProviders();
    for (const auto& [device, provider] : kProviders) {
        const bool available = std::ranges::find(offered, provider) != offered.end();
        description.devices.push_back({device, available, std::string(provider)});
    }
    description.precisions = {ModelPrecision::Float64, ModelPrecision::Float32, ModelPrecision::Float16, ModelPrecision::BFloat16, ModelPrecision::Int8};
    description.dynamic_shapes = true;
    description.streaming_state = true;
    description.portable_files = true;
    return description;
}

//=============================================================================================================

Expected<void> ONNXModel::open(const std::string& path, InferenceDevice device, ModelPrecision precision)
{
    const std::filesystem::path file = mne::path_from_utf8(path);
    std::error_code ec;
    if (!std::filesystem::exists(file, ec)) {
        return fail(ErrorCode::Io, "{}: the model file does not exist", path);
    }

    Ort::SessionOptions sessionOpts;
    try {
        // Enable all graph optimizations, single intra-op thread for determinism
        sessionOpts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        sessionOpts.SetIntraOpNumThreads(1);
        sessionOpts.DisableMemPattern(); // reduces peak memory for small models
        append_provider(sessionOpts, device, precision);
    } catch (const Ort::Exception& e) {
        return fail(ErrorCode::Unsupported, "ONNX Runtime {} cannot run on {}: {}", Ort::GetVersionString(), inference_device_name(device), e.what());
    } catch (const Error& e) {
        return std::unexpected(e);
    }

    try {
        // The native path type matches ORTCHAR_T, which is wchar_t on Windows.
        auto session = std::make_unique<Ort::Session>(ortEnv(), file.c_str(), sessionOpts);
        Ort::Session& opened = *session;

        Ort::AllocatorWithDefaultOptions allocator;
        const size_t inputCount = opened.GetInputCount();
        const size_t outputCount = opened.GetOutputCount();
        std::vector<std::string> inputNames;
        std::vector<std::vector<int64_t>> inputShapes;
        inputNames.reserve(inputCount);
        inputShapes.reserve(inputCount);
        for (size_t i = 0; i < inputCount; ++i) {
            inputNames.emplace_back(opened.GetInputNameAllocated(i, allocator).get());
            inputShapes.push_back(opened.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
        }
        std::vector<std::string> outputNames;
        outputNames.reserve(outputCount);
        for (size_t i = 0; i < outputCount; ++i) {
            outputNames.emplace_back(opened.GetOutputNameAllocated(i, allocator).get());
        }
        std::vector<TensorPort> inputPorts = session_ports([&opened] { return opened.GetInputCount(); },
                                                           [&opened](std::size_t i, OrtAllocator* a) { return opened.GetInputNameAllocated(i, a); },
                                                           [&opened](std::size_t i) { return opened.GetInputTypeInfo(i); });
        std::vector<TensorPort> outputPorts = session_ports([&opened] { return opened.GetOutputCount(); },
                                                            [&opened](std::size_t i, OrtAllocator* a) { return opened.GetOutputNameAllocated(i, a); },
                                                            [&opened](std::size_t i) { return opened.GetOutputTypeInfo(i); });

        m_session = std::move(session);
        // CPU memory info, reused for every predict call
        m_memoryInfo = std::make_unique<Ort::MemoryInfo>(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault));
        m_modelPath = path;
        m_device = device;
        m_precision = precision;
        m_inputNames = std::move(inputNames);
        m_inputShapes = std::move(inputShapes);
        m_outputNames = std::move(outputNames);
        m_inputPorts = std::move(inputPorts);
        m_outputPorts = std::move(outputPorts);
        mne::Log::debug("ONNXModel: session for {} on {} ({} inputs, {} outputs)", path, inference_device_name(device), m_inputNames.size(), m_outputNames.size());
        return {};
    } catch (const Ort::Exception& e) {
        return fail(ErrorCode::Format, "{}: ONNX Runtime cannot load the model on {}: {}", path, inference_device_name(device), e.what());
    }
}

//=============================================================================================================

bool ONNXModel::isLoaded() const
{
    return m_session != nullptr;
}

//=============================================================================================================

std::string ONNXModel::metadata(const std::string& key) const
{
    if (!m_session)
        return {};
    Ort::AllocatorWithDefaultOptions allocator;
    auto value = m_session->GetModelMetadata().LookupCustomMetadataMapAllocated(key.c_str(), allocator);
    return value ? std::string(value.get()) : std::string();
}

//=============================================================================================================

std::string ONNXModel::modelType() const
{
    return "onnx";
}

//=============================================================================================================

ModelTask ONNXModel::taskType() const
{
    return m_taskType;
}

//=============================================================================================================

std::vector<TensorPort> ONNXModel::input_ports() const
{
    return m_session ? m_inputPorts : std::vector<TensorPort>{};
}

//=============================================================================================================

std::vector<TensorPort> ONNXModel::output_ports() const
{
    return m_session ? m_outputPorts : std::vector<TensorPort>{};
}

//=============================================================================================================

Expected<std::unique_ptr<BoundInference>> ONNXModel::bind(std::span<const TensorBinding> inputs, std::span<const TensorBinding> outputs,
                                                          const InferencePlacement& placement) const
{
    if (!m_session) {
        return fail(ErrorCode::Unsupported, "no ONNX model loaded");
    }
    if (inputs.size() != m_inputPorts.size()) {
        return fail(ErrorCode::Format, "{} binds {} inputs; the model has {}", m_modelPath, inputs.size(), m_inputPorts.size());
    }
    if (outputs.empty()) {
        return fail(ErrorCode::Format, "no output of {} is bound", m_modelPath);
    }
    auto find = [](const std::vector<TensorPort>& ports, const std::string& name) {
        return std::find_if(ports.begin(), ports.end(), [&name](const TensorPort& port) { return port.name == name; });
    };
    for (const auto& [bindings, ports, kind] : {std::tuple{inputs, &m_inputPorts, "input"}, std::tuple{outputs, &m_outputPorts, "output"}}) {
        for (const TensorBinding& binding : bindings) {
            const auto port = find(*ports, binding.name);
            if (port == ports->end()) {
                return fail(ErrorCode::Format, "{} has no {} '{}'", m_modelPath, kind, binding.name);
            }
            if (!fits(binding, *port)) {
                return fail(ErrorCode::Format, "the buffer of {} '{}' does not match its shape or element type in {}", kind, binding.name, m_modelPath);
            }
        }
    }
    try {
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        options.SetIntraOpNumThreads(std::max(placement.threads, 1));
        options.SetInterOpNumThreads(1);
        options.EnableCpuMemArena();
        options.EnableMemPattern();
        options.AddConfigEntry("session.intra_op.allow_spinning", placement.spinning ? "1" : "0");
        options.AddConfigEntry("session.inter_op.allow_spinning", "0");
        append_provider(options, m_device, m_precision);
        auto bound = std::make_unique<ONNXBoundInference>(Ort::Session(ortEnv(), mne::path_from_utf8(m_modelPath).c_str(), options), placement);
        bound->reserve(inputs.size() + outputs.size());
        for (const TensorBinding& binding : inputs) {
            bound->bind(binding, true);
        }
        for (const TensorBinding& binding : outputs) {
            bound->bind(binding, false);
        }
        return std::unique_ptr<BoundInference>(std::move(bound));
    } catch (const Ort::Exception& e) {
        return fail(ErrorCode::Format, "ONNX Runtime cannot bind {} on {}: {}", m_modelPath, inference_device_name(m_device), e.what());
    } catch (const Error& e) {
        return std::unexpected(e);
    }
}
