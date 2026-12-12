//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_engine_inference_stream.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests of InferenceStream: a stateful model per block, tensors bound once, state carried (T14.5).
 *
 * A running sum per channel, as a model whose state is its last output, gives block by block what the cumulative
 * sum of the whole recording gives: exactly for a model in memory, within rounding for the ONNX models (double
 * and single precision) run by ONNX Runtime through an IoBinding. The node's own work allocates nothing per block;
 * what ONNX Runtime allocates inside Run is counted and reported. Placement by measured latency keeps the faster of
 * two thread counts. The ONNX part is skipped when ONNX Runtime is not built (MNE_USE_ONNXRUNTIME).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include "../common/allocation_counter.h"
#include <mne/acq/output_capture.h>
#include <mne/acq/sample_convert.h>
#include <mne/acq/sample_stream.h>
#include <mne/acq/stream_info.h>
#include <mne/acq/stream_reader.h>
#include <mne/engine/block_executor.h>
#include <mne/engine/compiled_graph.h>
#include <mne/engine/node.h>
#include <mne/engine/node_registry.h>
#include <mne/engine/nodes/inference_stream.h>
#include <mne/engine/nodes/recording_source.h>
#include <mne/engine/nodes/signal_output.h>
#include <mne/ml/bound_inference.h>
#include <mne/ml/inference_model.h>
#ifdef MNE_USE_ONNXRUNTIME
#include <mne/ml/backends/onnx/onnx_backend.h>
#include <mne/ml/backends/onnx/onnx_model.h>
#endif
#include <mne/base/json.h>
#include <mne/base/log.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <cmath>
#include <cstdint>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// HELPERS
//=============================================================================================================

namespace
{

constexpr Index kChannels = 4;

/** Running sum per channel on bound double buffers: y = cumsum(x) + state, state_out = y[:, last]. */
class RunningSumRun : public BoundInference
{
public:
    RunningSumRun(const double* x, const double* state, double* y, double* stateOut, Index samples, std::atomic<long>* failure)
    : m_x(x)
    , m_state(state)
    , m_y(y)
    , m_stateOut(stateOut)
    , m_samples(samples)
    , m_failure(failure)
    {
    }
    bool run() noexcept MNE_NONBLOCKING override
    {
        // A model fault on demand: runs_until_failure counts down to zero, then every run fails
        const long left = m_failure->load(std::memory_order_relaxed);
        if (left == 0) {
            return false;
        }
        if (left > 0) {
            m_failure->store(left - 1, std::memory_order_relaxed);
        }
        for (Index c = 0; c < kChannels; ++c) {
            double sum = m_state[c];
            for (Index t = 0; t < m_samples; ++t) {
                sum += m_x[c * m_samples + t];
                m_y[c * m_samples + t] = sum;
            }
            m_stateOut[c] = sum;
        }
        return true;
    }
    bool allocation_free() const noexcept override
    {
        return true;
    }
    InferencePlacement placement() const noexcept override
    {
        return {};
    }

private:
    const double* m_x;
    const double* m_state;
    double* m_y;
    double* m_stateOut;
    Index m_samples;
    std::atomic<long>* m_failure;
};

/** The model of RunningSumRun, with the tensors of make_stateful_integrator.py in double precision. */
class RunningSumModel : public InferenceModel
{
public:
    InferenceTensor predict(const InferenceTensor& input) const override
    {
        return input;
    }
    bool save(const std::string& /*path*/) const override
    {
        return false;
    }
    bool load(const std::string& /*path*/) override
    {
        return true;
    }
    std::string modelType() const override
    {
        return "running_sum";
    }
    ModelTask taskType() const override
    {
        return ModelTask::FeatureExtraction;
    }
    std::vector<TensorPort> input_ports() const override
    {
        return {{"x", {1, kChannels, -1}, TensorElement::Float64}, {"state", {1, kChannels, 1}, TensorElement::Float64}};
    }
    std::vector<TensorPort> output_ports() const override
    {
        return {{"y", {1, kChannels, -1}, TensorElement::Float64}, {"state_out", {1, kChannels, 1}, TensorElement::Float64}};
    }
    Expected<std::unique_ptr<BoundInference>> bind(std::span<const TensorBinding> inputs, std::span<const TensorBinding> outputs,
                                                   const InferencePlacement& /*placement*/) const override
    {
        auto find = [](std::span<const TensorBinding> list, const char* name) -> const TensorBinding* {
            for (const TensorBinding& binding : list) {
                if (binding.name == name) {
                    return &binding;
                }
            }
            return nullptr;
        };
        const TensorBinding* x = find(inputs, "x");
        const TensorBinding* state = find(inputs, "state");
        const TensorBinding* y = find(outputs, "y");
        const TensorBinding* stateOut = find(outputs, "state_out");
        if (!x || !state || !y || !stateOut) {
            return fail(ErrorCode::Format, "a tensor is not bound");
        }
        ++binds;
        return std::unique_ptr<BoundInference>(std::make_unique<RunningSumRun>(static_cast<const double*>(x->data), static_cast<const double*>(state->data),
                                                                               static_cast<double*>(y->data), static_cast<double*>(stateOut->data), x->shape[2],
                                                                               &runs_until_failure));
    }
    mutable int binds = 0;
    mutable std::atomic<long> runs_until_failure{-1}; /**< Runs before the model fails; -1 never. */
};

MatrixXd test_signal(Index samples)
{
    MatrixXd data(kChannels, samples);
    for (Index t = 0; t < samples; ++t) {
        for (Index c = 0; c < kChannels; ++c) {
            data(c, t) = std::sin(0.01 * static_cast<double>((c + 1) * t)) + 0.25 * static_cast<double>(c);
        }
    }
    return data;
}

/** The cumulative sum of every row: the block-free reference. */
MatrixXd running_sum(const MatrixXd& data)
{
    MatrixXd out(data.rows(), data.cols());
    for (Index c = 0; c < data.rows(); ++c) {
        double sum = 0.0;
        for (Index t = 0; t < data.cols(); ++t) {
            sum += data(c, t);
            out(c, t) = sum;
        }
    }
    return out;
}

struct StreamResult
{
    MatrixXd out;
    std::uint64_t allocations = 0; /**< Counted over every block after the first. */
};

/** Runs @p node over @p data block by block, as the engine does. */
StreamResult stream(InferenceStream& node, const MatrixXd& data, Index block)
{
    const std::vector<SignalInfo> in{{kChannels, 100.0, nullptr, {}}};
    auto prepared = node.prepare(in, block);
    if (!prepared) {
        mne::Log::warning("{}", prepared.error().message);
        return {};
    }
    const Index values = prepared->front().channels;
    StreamResult result;
    result.out = MatrixXd::Zero(values, data.cols());
    MatrixXd inBlock(kChannels, block);
    MatrixXd outBlock(values, block);
    std::optional<mne_test::AllocationScope> counter;
    for (Index first = 0; first + block <= data.cols(); first += block) {
        inBlock = data.middleCols(first, block);
        const BlockView view(inBlock.data(), kChannels, block, static_cast<std::uint64_t>(first), 100.0);
        const BlockWriteView write(outBlock.data(), values, block, static_cast<std::uint64_t>(first), 100.0);
        if (first == block) {
            counter.emplace();
        }
        const bool processed = node.process(std::span(&view, 1), std::span(&write, 1)).has_value();
        if (counter) {
            result.allocations += counter->stop();
            counter.reset();
            if (first + 2 * block <= data.cols()) {
                counter.emplace();
            }
        }
        if (!processed) {
            return {};
        }
        result.out.middleCols(first, block) = outBlock;
    }
    return result;
}

#ifdef MNE_USE_ONNXRUNTIME
double relative_error(const MatrixXd& a, const MatrixXd& b)
{
    return (a - b).cwiseAbs().maxCoeff() / std::max(b.cwiseAbs().maxCoeff(), 1e-300);
}
#endif

#ifdef MNE_USE_ONNXRUNTIME
std::shared_ptr<const InferenceModel> onnx_model(const char* file)
{
    auto model = std::make_shared<ONNXModel>();
    if (!model->load(std::string(MNE_INFERENCE_TEST_DATA) + "/" + file)) {
        return nullptr;
    }
    return model;
}
#endif

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestEngineInferenceStream
 *
 * @brief InferenceStream with a model in memory and with ONNX models through ONNX Runtime.
 */
class TestEngineInferenceStream
{
public:
    void initTestCase();
    void streamEqualsWholeRecording();
    void resetClearsState();
    void rejectsWhatItCannotBind();
    void runsInCompiledGraph();
    void onnxDoublePrecision();
    void onnxSinglePrecision();
    void onnxPlacementByLatency();
    void onnxBindRejectsMismatches();
    void modelDrivingStimulationIsListedAndSilencedOnFault();
};

//=============================================================================================================

void TestEngineInferenceStream::initTestCase()
{
    mne_test::install_malloc_hook();
}

//=============================================================================================================

void TestEngineInferenceStream::streamEqualsWholeRecording()
{
    auto model = std::make_shared<RunningSumModel>();
    InferenceStream node(model, {.input = "x", .output = "y", .states = {{"state_out", "state"}}, .placements = {{}}, .calibration_runs = 3});
    const MatrixXd data = test_signal(640);
    const StreamResult result = stream(node, data, 32);
    MNE_COMPARE(result.out.cols(), data.cols());
    // The model adds in the order of the whole-recording sum, carried through the state: bit-identical
    MNE_COMPARE(result.out, running_sum(data));
    MNE_VERIFY(node.spec().allocation_free);
    if (mne_test::kMallocCounted) {
        MNE_COMPARE(result.allocations, std::uint64_t(0));
    }
    MNE_COMPARE(node.bound_samples(), Index(32));
    MNE_COMPARE(node.candidate_latencies().size(), std::size_t(1));
    MNE_COMPARE(model->binds, 1);
}

//=============================================================================================================

void TestEngineInferenceStream::resetClearsState()
{
    auto model = std::make_shared<RunningSumModel>();
    InferenceStream node(model, {.input = "x", .output = "y", .states = {{"state_out", "state"}}, .placements = {{}}, .calibration_runs = 1});
    const MatrixXd data = test_signal(64);
    const StreamResult first = stream(node, data, 16);
    node.reset();
    MatrixXd inBlock = data.leftCols(16);
    MatrixXd outBlock(kChannels, 16);
    const BlockView view(inBlock.data(), kChannels, 16, 0, 100.0);
    const BlockWriteView write(outBlock.data(), kChannels, 16, 0, 100.0);
    MNE_VERIFY(node.process(std::span(&view, 1), std::span(&write, 1)));
    MNE_COMPARE(outBlock, first.out.leftCols(16));
    // Without the state link the sum restarts in every block
    InferenceStream stateless(model, {.input = "x", .output = "y", .states = {}, .placements = {{}}, .calibration_runs = 1});
    MNE_COMPARE(stateless.prepare(std::vector<SignalInfo>{{kChannels, 100.0, nullptr, {}}}, 16).error().code, EngineErrorCode::InvalidParameter);
}

//=============================================================================================================

void TestEngineInferenceStream::rejectsWhatItCannotBind()
{
    auto model = std::make_shared<RunningSumModel>();
    const std::vector<SignalInfo> in{{kChannels, 100.0, nullptr, {}}};
    InferenceStream unprepared(model, {});
    MatrixXd block = MatrixXd::Zero(kChannels, 8);
    const BlockView view(block.data(), kChannels, 8, 0, 100.0);
    const BlockWriteView write(block.data(), kChannels, 8, 0, 100.0);
    MNE_COMPARE(unprepared.process(std::span(&view, 1), std::span(&write, 1)).error(), EngineErrorCode::NotPrepared);
    MNE_VERIFY(!unprepared.spec().allocation_free);

    InferenceStream wrongInput(model, {.input = "nope", .output = "y", .states = {{"state_out", "state"}}, .placements = {{}}, .calibration_runs = 1});
    MNE_COMPARE(wrongInput.prepare(in, 8).error().code, EngineErrorCode::InvalidParameter);
    InferenceStream wrongOutput(model, {.input = "x", .output = "nope", .states = {{"state_out", "state"}}, .placements = {{}}, .calibration_runs = 1});
    MNE_COMPARE(wrongOutput.prepare(in, 8).error().code, EngineErrorCode::InvalidParameter);
    InferenceStream wrongState(model, {.input = "x", .output = "y", .states = {{"y", "state"}}, .placements = {{}}, .calibration_runs = 1});
    MNE_COMPARE(wrongState.prepare(in, 8).error().code, EngineErrorCode::InvalidParameter);
    InferenceStream noPlacement(model, {.input = "x", .output = "y", .states = {{"state_out", "state"}}, .placements = {}, .calibration_runs = 1});
    MNE_COMPARE(noPlacement.prepare(in, 8).error().code, EngineErrorCode::InvalidParameter);
    InferenceStream noModel(nullptr, {});
    MNE_COMPARE(noModel.prepare(in, 8).error().code, EngineErrorCode::InvalidParameter);

    InferenceStream node(model, {.input = "x", .output = "y", .states = {{"state_out", "state"}}, .placements = {{}}, .calibration_runs = 1});
    MNE_COMPARE(node.prepare(std::vector<SignalInfo>{{kChannels + 1, 100.0, nullptr, {}}}, 8).error().code, EngineErrorCode::ShapeMismatch);
    MNE_COMPARE(node.prepare({}, 8).error().code, EngineErrorCode::ShapeMismatch);
    MNE_VERIFY(node.prepare(in, 8));
    // Blocks of other lengths than the bound one are refused, not padded
    MatrixXd shorter = MatrixXd::Zero(kChannels, 4);
    const BlockView shortView(shorter.data(), kChannels, 4, 0, 100.0);
    const BlockWriteView shortWrite(shorter.data(), kChannels, 4, 0, 100.0);
    MNE_COMPARE(node.process(std::span(&shortView, 1), std::span(&shortWrite, 1)).error(), EngineErrorCode::ShapeMismatch);
}

//=============================================================================================================

void TestEngineInferenceStream::runsInCompiledGraph()
{
    const MatrixXd data = test_signal(400);
    auto model = std::make_shared<RunningSumModel>();
    auto node = std::make_shared<InferenceStream>(model, InferenceStream::Settings{.input = "x", .output = "y", .states = {{"state_out", "state"}}, .placements = {{}}, .calibration_runs = 2});

    // A sink that keeps what the model wrote
    struct Keep : Node
    {
        NodeSpec spec() const override
        {
            return {.type = "test_keep", .inputs = {"in"}, .outputs = {}};
        }
        EngineExpected<std::vector<SignalInfo>> prepare(std::span<const SignalInfo> /*inputs*/, Index /*max_samples*/) override
        {
            kept = MatrixXd::Zero(kChannels, 400);
            return std::vector<SignalInfo>{};
        }
        BlockResult process(std::span<const BlockView> inputs, std::span<const BlockWriteView> /*outputs*/) noexcept override
        {
            kept.middleCols(static_cast<Index>(inputs[0].first_sample()), inputs[0].samples()) = inputs[0].data();
            return {};
        }
        void reset() noexcept override
        {
        }
        MatrixXd kept;
    };
    auto keep = std::make_shared<Keep>();
    NodeGraph graph;
    graph.add("source", std::make_shared<RecordingSource>(data, nullptr, 100.0)).add("model", node).add("keep", keep);
    graph.connect("source", "model").connect("model", "keep");
    auto compiled = CompiledGraph::compile(graph, {.block_size = 20});
    MNE_VERIFY(compiled);
    BlockExecutor executor(*compiled);
    MNE_VERIFY(executor.run());
    MNE_COMPARE(keep->kept, running_sum(data));

    // The registry builds the node from an MNA description; a missing model is an error value
    MNE_COMPARE(NodeRegistry::instance().create("inference_stream", JSONObject()).error().code, EngineErrorCode::InvalidParameter);
}

//=============================================================================================================

void TestEngineInferenceStream::onnxDoublePrecision()
{
#ifdef MNE_USE_ONNXRUNTIME
    auto model = onnx_model("stateful_integrator_f64.onnx");
    MNE_VERIFY(model);
    MNE_COMPARE(model->input_ports().size(), std::size_t(2));
    MNE_COMPARE(model->input_ports().front().element, TensorElement::Float64);
    MNE_COMPARE(model->output_ports().front().shape, (std::vector<std::int64_t>{1, kChannels, -1}));
    InferenceStream node(model, {.input = "x", .output = "y", .states = {{"state_out", "state"}}, .placements = {{}}, .calibration_runs = 5});
    const MatrixXd data = test_signal(2048);
    const StreamResult result = stream(node, data, 64);
    MNE_COMPARE(result.out.cols(), data.cols());
    const double error = relative_error(result.out, running_sum(data));
    mne::Log::info("ONNX float64 running sum, 64-sample blocks: max relative error {:.3g}", error);
    MNE_VERIFY(error < 1e-12);
    // ONNX Runtime allocates its execution frame inside Run, so the node says it is not allocation-free
    MNE_VERIFY(!node.spec().allocation_free);
    const Index counted = data.cols() / 64 - 1; // blocks after the first
    const double perBlock = static_cast<double>(result.allocations) / static_cast<double>(counted);
    mne::Log::info("ONNX Runtime allocations per block (IoBinding, arena and memory pattern on): {:.1f}{}", perBlock, mne_test::kMallocCounted ? "" : " (operator new only)");
#else
    MNE_SKIP("ONNX Runtime is not built (USE_ONNXRUNTIME)");
#endif
}

//=============================================================================================================

void TestEngineInferenceStream::onnxSinglePrecision()
{
#ifdef MNE_USE_ONNXRUNTIME
    auto model = onnx_model("stateful_integrator_f32.onnx");
    MNE_VERIFY(model);
    MNE_COMPARE(model->input_ports().front().element, TensorElement::Float32);
    InferenceStream node(model, {.input = "x", .output = "y", .states = {{"state_out", "state"}}, .placements = {{}}, .calibration_runs = 2});
    const MatrixXd data = test_signal(1024);
    const StreamResult result = stream(node, data, 128);
    // Single precision: the block and the running state are rounded to float
    const double error = relative_error(result.out, running_sum(data));
    mne::Log::info("ONNX float32 running sum: max relative error {:.3g}", error);
    MNE_VERIFY(error < 1e-5);
#else
    MNE_SKIP("ONNX Runtime is not built (USE_ONNXRUNTIME)");
#endif
}

//=============================================================================================================

void TestEngineInferenceStream::onnxPlacementByLatency()
{
#ifdef MNE_USE_ONNXRUNTIME
    auto model = onnx_model("stateful_integrator_f64.onnx");
    MNE_VERIFY(model);
    InferenceStream node(model, {.input = "x", .output = "y", .states = {{"state_out", "state"}}, .placements = {{.threads = 1, .spinning = false}, {.threads = 2, .spinning = false}}, .calibration_runs = 20});
    MNE_VERIFY(node.prepare(std::vector<SignalInfo>{{kChannels, 100.0, nullptr, {}}}, 64));
    const auto& latencies = node.candidate_latencies();
    MNE_COMPARE(latencies.size(), std::size_t(2));
    const std::size_t kept = latencies[1] < latencies[0] ? 1 : 0;
    MNE_COMPARE(node.placement().threads, kept == 0 ? 1 : 2);
    MNE_COMPARE(node.measured_latency(), latencies[kept]);
    mne::Log::info("ONNX run of a 4 x 64 block: median {:.1f} us on 1 thread, {:.1f} us on 2 threads; kept {}", static_cast<double>(latencies[0].count()) / 1e3, static_cast<double>(latencies[1].count()) / 1e3, node.placement().threads);
#else
    MNE_SKIP("ONNX Runtime is not built (USE_ONNXRUNTIME)");
#endif
}

//=============================================================================================================

void TestEngineInferenceStream::onnxBindRejectsMismatches()
{
#ifdef MNE_USE_ONNXRUNTIME
    ONNXModel unloaded;
    MNE_VERIFY(unloaded.input_ports().empty());
    MNE_COMPARE(unloaded.bind({}, {}, {}).error().code, ErrorCode::Unsupported);
    auto model = onnx_model("stateful_integrator_f64.onnx");
    MNE_VERIFY(model);
    std::vector<double> x(kChannels * 8);
    std::vector<double> state(kChannels);
    std::vector<float> wrongType(kChannels * 8);
    const std::vector<TensorBinding> one{{"x", {1, kChannels, 8}, TensorElement::Float64, x.data()}};
    MNE_COMPARE(model->bind(one, {}, {}).error().code, ErrorCode::Format);
    const std::vector<TensorBinding> unknown{{"x", {1, kChannels, 8}, TensorElement::Float64, x.data()}, {"other", {1, kChannels, 1}, TensorElement::Float64, state.data()}};
    MNE_COMPARE(model->bind(unknown, {}, {}).error().code, ErrorCode::Format);
    const std::vector<TensorBinding> typed{{"x", {1, kChannels, 8}, TensorElement::Float32, wrongType.data()}, {"state", {1, kChannels, 1}, TensorElement::Float64, state.data()}};
    MNE_COMPARE(model->bind(typed, {}, {}).error().code, ErrorCode::Format);
    const std::vector<TensorBinding> open{{"x", {1, kChannels, -1}, TensorElement::Float64, x.data()}, {"state", {1, kChannels, 1}, TensorElement::Float64, state.data()}};
    MNE_COMPARE(model->bind(open, {}, {}).error().code, ErrorCode::Format);
    const std::vector<TensorBinding> good{{"x", {1, kChannels, 8}, TensorElement::Float64, x.data()}, {"state", {1, kChannels, 1}, TensorElement::Float64, state.data()}};
    MNE_COMPARE(model->bind(good, {}, {}).error().code, ErrorCode::Format); // no output bound
    // Only the data output: the state output is not fetched
    std::vector<double> y(kChannels * 8);
    std::ranges::fill(x, 1.0);
    const std::vector<TensorBinding> output{{"y", {1, kChannels, 8}, TensorElement::Float64, y.data()}};
    auto bound = model->bind(good, output, {.threads = 1, .spinning = false});
    MNE_VERIFY(bound);
    MNE_VERIFY((*bound)->run());
    MNE_COMPARE(y.back(), 8.0);
    MNE_VERIFY(!(*bound)->allocation_free());
    MNE_COMPARE((*bound)->placement().threads, 1);

    // Through the registry, as an MNA graph would build it
    MNE_VERIFY(register_onnx_backend());
    JSONObject attributes;
    attributes.insert("model", JSONValue(std::string(MNE_INFERENCE_TEST_DATA) + "/stateful_integrator_f64.onnx"));
    auto created = NodeRegistry::instance().create("inference_stream", attributes);
    MNE_VERIFY(created);
    MNE_COMPARE((*created)->spec().type, std::string("inference_stream"));
#else
    MNE_SKIP("ONNX Runtime is not built (USE_ONNXRUNTIME)");
#endif
}

//=============================================================================================================

void TestEngineInferenceStream::modelDrivingStimulationIsListedAndSilencedOnFault()
{
    // An electrical stimulator's output stream, recorded back; its channels make the node a stimulation output
    StreamInfo info;
    info.name = "tacs";
    info.direction = StreamDirection::Output;
    info.format = SampleFormat::Float32;
    info.sfreq = 100.0;
    StreamChannelInfo electrode;
    electrode.name = "STIM 1";
    electrode.kind = StreamChannelKind::StimCurrent;
    info.channels.push_back(electrode);
    MNE_COMPARE(person_output_of(info), PersonOutput::Stimulation);
    SampleStreamOptions options;
    options.capacitySamples = 1024;
    options.lockMemory = false;
    auto line = OutputCapture::create(info, options);
    MNE_VERIFY(line);

    auto model = std::make_shared<RunningSumModel>();
    auto decoder = std::make_shared<InferenceStream>(model, InferenceStream::Settings{.input = "x", .output = "y", .states = {{"state_out", "state"}}, .placements = {{}}, .calibration_runs = 1});
    auto stimulator = std::make_shared<SignalOutput>(line->output(), SignalOutput::Settings{.channels = {0}, .gain = 1e-3});
    MNE_VERIFY(decoder->spec().model);
    MNE_COMPARE(stimulator->spec().person_output, PersonOutput::Stimulation);
    NodeGraph graph;
    graph.add("source", std::make_shared<RecordingSource>(test_signal(200), nullptr, 100.0)).add("decoder", decoder).add("stimulator", stimulator);
    graph.connect("source", "decoder").connect("decoder", "stimulator");
    auto compiled = CompiledGraph::compile(graph, {.block_size = 20});
    MNE_VERIFY2(compiled, compiled ? "" : compiled.error().message.c_str());
    MNE_VERIFY((*compiled)->model_stimulation_paths() == (std::vector<StringList>{{"decoder", "stimulator"}}));
    MNE_VERIFY(!CompiledGraph::compile(graph, {.block_size = 20, .safety = {.model_to_stimulation = ModelStimulationRule::Refuse}}));

    // The model fails in the fourth block: the stimulator receives zeros from then on, by default until resumed
    auto reader = line->capture().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(reader);
    model->runs_until_failure.store(3);
    for (int block = 0; block < 6; ++block) {
        MNE_VERIFY((*compiled)->acquire(std::chrono::nanoseconds(0)));
        const bool processed = (*compiled)->process().has_value();
        MNE_VERIFY(processed || block >= 3);
        MNE_VERIFY(line->play(20).ok());
    }
    MNE_VERIFY((*compiled)->errors("decoder") >= 1);
    MNE_VERIFY((*compiled)->in_incident("stimulator"));
    std::vector<float> emitted(120, -1.0F);
    std::size_t done = 0;
    while (done < emitted.size()) {
        auto view = reader->acquire(1, std::chrono::nanoseconds(0), emitted.size() - done);
        MNE_VERIFY(view);
        const std::size_t got = view->sampleCount();
        MNE_VERIFY(decode(*view, StridedMatrixRef<float>::columnMajor(emitted.data() + done, 1, got)).ok());
        MNE_VERIFY(reader->release(*view).ok());
        done += got;
    }
    const auto peak = [&emitted](std::size_t block) {
        float largest = 0.0F;
        for (std::size_t s = 20 * block; s < 20 * (block + 1); ++s) {
            largest = std::max(largest, std::abs(emitted[s]));
        }
        return largest;
    };
    for (std::size_t block = 0; block < 3; ++block) {
        MNE_VERIFY(peak(block) > 0.0F);
    }
    for (std::size_t block = 3; block < 6; ++block) {
        MNE_COMPARE(peak(block), 0.0F);
    }
    MNE_COMPARE(stimulator->dropped_samples(), std::uint64_t{0});
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestEngineInferenceStream, MNE_TEST(streamEqualsWholeRecording), MNE_TEST(resetClearsState), MNE_TEST(rejectsWhatItCannotBind), MNE_TEST(runsInCompiledGraph), MNE_TEST(onnxDoublePrecision), MNE_TEST(onnxSinglePrecision), MNE_TEST(onnxPlacementByLatency), MNE_TEST(onnxBindRejectsMismatches), MNE_TEST(modelDrivingStimulationIsListedAndSilencedOnFault))
