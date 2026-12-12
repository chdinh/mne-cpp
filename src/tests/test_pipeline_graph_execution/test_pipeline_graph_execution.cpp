//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_pipeline_graph_execution.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Tests for PipelineGraph, OperationRegistry, and GraphExecutor.
 *           Covers graph construction, validation, topological sorting,
 *           op registration, and batch / incremental execution.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/mna/pipeline_graph.h>
#include <mne/base/log.h>
#include <mne/engine/block_executor.h>
#include <mne/engine/graph_executor.h>
#include <mne/engine/node_registry.h>
#include <mne/engine/nodes/recording_source.h>
#include <mne/engine/operation_registry.h>
#include <mne/mna/pipeline_node.h>
#include <mne/mna/pipeline_port.h>
#include <mne/mna/mna_types.h>
#include <mne/mna/project_verification.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/json.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <any>
#include <memory>
#include <vector>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <filesystem>
#include <cstdint>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// HELPERS
//=============================================================================================================

namespace
{

PipelinePort matrixPort(std::string name, PortDirection direction, PortDataKind kind = PortDataKind::Matrix)
{
    PipelinePort port;
    port.name = std::move(name);
    port.data_kind = kind;
    port.direction = direction;
    return port;
}

/**
 * @brief Create a minimal node with one input port and one output port.
 */
PipelineNode makeNode(const std::string& id, const std::string& opType)
{
    PipelineNode node;
    node.id = id;
    node.op_type = opType;
    node.dirty = true;
    node.inputs.push_back(matrixPort("in", PortDirection::Input));
    node.outputs.push_back(matrixPort("out", PortDirection::Output));
    return node;
}

/**
 * @brief Source node — output only, no inputs.
 */
PipelineNode makeSourceNode(const std::string& id, const std::string& opType)
{
    PipelineNode node = makeNode(id, opType);
    node.inputs.clear();
    return node;
}

/**
 * @brief Sink node — input only, no outputs.
 */
PipelineNode makeSinkNode(const std::string& id, const std::string& opType)
{
    PipelineNode node = makeNode(id, opType);
    node.outputs.clear();
    return node;
}

/** @return The value of @p key in @p values as T; throws std::bad_any_cast if it holds another type. */
template<class T>
T value(const PortValues& values, std::string_view key)
{
    return std::any_cast<T>(values.find(key)->second);
}

/** @return How many entries of @p list contain @p part. */
long countContaining(const StringList& list, std::string_view part)
{
    return std::ranges::count_if(list, [&](const std::string& s) { return s.find(part) != std::string::npos; });
}

/** @return The position of @p item in @p list. */
long position(const StringList& list, std::string_view item)
{
    return std::ranges::find(list, item) - list.begin();
}

/** A stream node that multiplies its input by its attribute "factor". */
class ScaleNode : public Node
{
public:
    explicit ScaleNode(double factor)
    : m_factor(factor)
    {
    }

    NodeSpec spec() const override
    {
        return {.type = "test_scale", .inputs = {"in"}, .outputs = {"out"}};
    }

    EngineExpected<std::vector<SignalInfo>> prepare(std::span<const SignalInfo> inputs, Eigen::Index /*max_samples*/) override
    {
        ++prepared;
        return std::vector<SignalInfo>{inputs.front()};
    }

    BlockResult process(std::span<const BlockView> inputs, std::span<const BlockWriteView> outputs) noexcept override
    {
        outputs.front().data() = inputs.front().data() * m_factor;
        return {};
    }

    void reset() noexcept override
    {
    }

    int prepared = 0;

private:
    double m_factor;
};

/** Node types of the stream tests: a source of ten samples of the attribute "value", and ScaleNode. */
NodeRegistry testNodes()
{
    NodeRegistry registry;
    registry.register_node("test_source", "Ten samples of one value.", [](const JSONObject& attributes) -> EngineExpected<std::shared_ptr<Node>> {
        return std::make_shared<RecordingSource>(Eigen::MatrixXd::Constant(1, 10, attributes["value"].to_double()), nullptr, 100.0);
    });
    registry.register_node("test_double", "Doubles its input.", [](const JSONObject& attributes) -> EngineExpected<std::shared_ptr<Node>> {
        return std::make_shared<ScaleNode>(attributes["factor"].to_double(2.0));
    });
    return registry;
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestPipelineGraphExecution
 *
 * @brief Tests for graph construction, validation, topology, op registry, and execution.
 */
class TestPipelineGraphExecution
{
public:
    void initTestCase();

    // --- Graph construction ---
    void testEmptyGraph();
    void testAddRemoveNodes();
    void testHasNode();
    void testConnectNodes();

    // --- Validation ---
    void testValidateSimpleChain();
    void testValidateDisconnectedInput();
    void testValidateTypeMismatch();

    // --- Topology ---
    void testTopologicalSortLinear();
    void testTopologicalSortDiamond();
    void testDirtyNodes();
    void testUpstreamDownstream();

    // --- Op Registry ---
    void testRegistrySingleton();
    void testRegisterAndQuery();
    void testRegisteredOps();
    void testRegisterOpFunc();

    // --- Graph Executor ---
    void testExecuteLinearGraph();
    void testVerificationChecksAndProvenance();
    void testExecuteIncrementalCleanSkip();
    void testProgressCallback();
    void testStreamStartStop();
    void testScriptAndIpcNodes();
    void testScriptFileExtension_data();
    void testScriptFileExtension();

    void cleanupTestCase();

private:
    void registerTestOps();
};

//=============================================================================================================

void TestPipelineGraphExecution::initTestCase()
{
    registerTestOps();
}

//=============================================================================================================

void TestPipelineGraphExecution::registerTestOps()
{
    OperationRegistry& reg = OperationRegistry::instance();
    const auto registerOp = [&reg](const std::string& opType, const std::string& description, bool hasInput, bool hasOutput,
                                   OperationRegistry::OpFunc func) {
        if (reg.has_op(opType)) {
            return;
        }
        OperationSchema schema;
        schema.op_type = opType;
        schema.description = description;
        if (hasInput) {
            schema.input_ports.push_back({"in", PortDataKind::Matrix, true, {}});
        }
        if (hasOutput) {
            schema.output_ports.push_back({"out", PortDataKind::Matrix, true, {}});
        }
        reg.register_op(schema);
        reg.register_op_func(opType, std::move(func));
    };

    registerOp("test_source", "Emit a constant value", false, true, [](const PortValues&, const JSONObject& attrs) -> PortValues {
        return {{"out", attrs["value"].to_double(1.0)}};
    });
    registerOp("test_double", "Double the input value", true, true, [](const PortValues& inputs, const JSONObject&) -> PortValues {
        return {{"out", value<double>(inputs, "in") * 2.0}};
    });
    registerOp("test_add_one", "Add one to input", true, true, [](const PortValues& inputs, const JSONObject&) -> PortValues {
        return {{"out", value<double>(inputs, "in") + 1.0}};
    });
    registerOp("test_sink", "Consume input", true, false, [](const PortValues&, const JSONObject&) -> PortValues {
        return {};
    });
}

//=============================================================================================================
// Graph construction
//=============================================================================================================

void TestPipelineGraphExecution::testEmptyGraph()
{
    PipelineGraph graph;
    MNE_VERIFY(graph.nodes().empty());
    // An empty graph is trivially valid (no broken connections)
    MNE_VERIFY(graph.validate().empty());
}

//=============================================================================================================

void TestPipelineGraphExecution::testAddRemoveNodes()
{
    PipelineGraph graph;
    graph.add_node(makeNode("n1", "test_double"));
    graph.add_node(makeNode("n2", "test_add_one"));
    MNE_COMPARE(graph.nodes().size(), std::size_t(2));

    graph.remove_node("n1");
    graph.remove_node("missing");
    MNE_COMPARE(graph.nodes().size(), std::size_t(1));
    MNE_VERIFY(!graph.find_node("missing"));
    MNE_VERIFY(!std::as_const(graph).find_node("missing"));
    MNE_VERIFY_THROWS_EXCEPTION(std::out_of_range, graph.node("missing"));
    MNE_VERIFY_THROWS_EXCEPTION(std::out_of_range, std::as_const(graph).node("missing"));
    MNE_VERIFY(!graph.has_node("n1"));
    MNE_VERIFY(graph.has_node("n2"));
}

//=============================================================================================================

void TestPipelineGraphExecution::testHasNode()
{
    PipelineGraph graph;
    MNE_VERIFY(!graph.has_node("x"));

    graph.add_node(makeNode("x", "test_double"));
    MNE_VERIFY(graph.has_node("x"));
}

//=============================================================================================================

void TestPipelineGraphExecution::testConnectNodes()
{
    PipelineGraph graph;
    graph.add_node(makeSourceNode("src", "test_source"));
    graph.add_node(makeNode("mid", "test_double"));

    MNE_VERIFY(graph.connect("src", "out", "mid", "in"));

    // Verify the input port picked up the connection
    const PipelineNode& midNode = graph.node("mid");
    MNE_COMPARE(midNode.inputs.front().source_node_id, std::string("src"));
    MNE_COMPARE(midNode.inputs.front().source_port_name, std::string("out"));

    // Unknown nodes or ports are not connected
    MNE_VERIFY(!graph.connect("nope", "out", "mid", "in"));
    MNE_VERIFY(!graph.connect("src", "out", "nope", "in"));
    MNE_VERIFY(!graph.connect("src", "nope", "mid", "in"));
    MNE_VERIFY(!graph.connect("src", "out", "mid", "nope"));
}

//=============================================================================================================
// Validation
//=============================================================================================================

void TestPipelineGraphExecution::testValidateSimpleChain()
{
    PipelineGraph graph;
    graph.add_node(makeSourceNode("src", "test_source"));
    graph.add_node(makeNode("mid", "test_double"));
    graph.add_node(makeSinkNode("sink", "test_sink"));

    graph.connect("src", "out", "mid", "in");
    graph.connect("mid", "out", "sink", "in");

    const StringList errors = GraphExecutor::validate(graph);
    MNE_VERIFY2(errors.empty(), join(errors, "; ").c_str());
}

//=============================================================================================================

void TestPipelineGraphExecution::testValidateDisconnectedInput()
{
    PipelineGraph graph;
    // Node with a required input but no upstream connection
    graph.add_node(makeNode("orphan", "test_double"));
    MNE_VERIFY2(!GraphExecutor::validate(graph).empty(), "Expected validation failure for disconnected required input");
    // The structure alone is fine: required inputs are part of the operation schema, which the engine checks
    MNE_VERIFY(graph.validate().empty());

    // A cycle, a source that does not exist and an unregistered op are each reported
    PipelineGraph broken;
    broken.add_node(makeNode("a", "test_double"));
    broken.add_node(makeNode("b", "test_double"));
    broken.add_node(makeNode("c", "no_such_op"));
    broken.connect("a", "out", "b", "in");
    broken.connect("b", "out", "a", "in");
    broken.node("c").inputs.front().source_node_id = "ghost";
    const StringList errors = GraphExecutor::validate(broken);
    MNE_COMPARE(countContaining(errors, "cycle"), 1);
    MNE_COMPARE(countContaining(errors, "ghost"), 1);
    MNE_COMPARE(countContaining(errors, "no_such_op"), 1);
    MNE_COMPARE(broken.topological_sort().size(), std::size_t(1));
}

//=============================================================================================================

void TestPipelineGraphExecution::testValidateTypeMismatch()
{
    PipelineGraph graph;

    // Source with Epochs output feeding a consumer that expects a Matrix input
    PipelineNode src = makeSourceNode("src", "test_source");
    src.outputs.front().data_kind = PortDataKind::Epochs;
    graph.add_node(src);
    graph.add_node(makeNode("consumer", "test_double"));
    graph.connect("src", "out", "consumer", "in");

    MNE_VERIFY2(countContaining(graph.validate(), "data kind mismatch") == 1, "Expected validation failure for data kind mismatch");
}

//=============================================================================================================
// Topology
//=============================================================================================================

void TestPipelineGraphExecution::testTopologicalSortLinear()
{
    PipelineGraph graph;
    graph.add_node(makeSourceNode("A", "test_source"));
    graph.add_node(makeNode("B", "test_double"));
    graph.add_node(makeSinkNode("C", "test_sink"));

    graph.connect("A", "out", "B", "in");
    graph.connect("B", "out", "C", "in");

    MNE_COMPARE(graph.topological_sort(), (StringList{"A", "B", "C"}));
}

//=============================================================================================================

void TestPipelineGraphExecution::testTopologicalSortDiamond()
{
    // A → B, A → C, B → D
    PipelineGraph graph;
    graph.add_node(makeSourceNode("A", "test_source"));
    graph.add_node(makeNode("B", "test_double"));
    graph.add_node(makeNode("C", "test_add_one"));
    graph.add_node(makeSinkNode("D", "test_sink"));

    graph.connect("A", "out", "B", "in");
    graph.connect("A", "out", "C", "in");
    graph.connect("B", "out", "D", "in");

    const StringList order = graph.topological_sort();
    MNE_COMPARE(order.size(), std::size_t(4));
    MNE_VERIFY(position(order, "A") < position(order, "B"));
    MNE_VERIFY(position(order, "A") < position(order, "C"));
    MNE_VERIFY(position(order, "B") < position(order, "D"));
}

//=============================================================================================================

void TestPipelineGraphExecution::testDirtyNodes()
{
    PipelineGraph graph;

    PipelineNode clean = makeSourceNode("clean", "test_source");
    clean.dirty = false;
    graph.add_node(clean);
    graph.add_node(makeNode("dirty", "test_double"));

    MNE_COMPARE(graph.dirty_nodes(), StringList{"dirty"});
}

//=============================================================================================================

void TestPipelineGraphExecution::testUpstreamDownstream()
{
    PipelineGraph graph;
    graph.add_node(makeSourceNode("A", "test_source"));
    graph.add_node(makeNode("B", "test_double"));
    graph.add_node(makeSinkNode("C", "test_sink"));

    graph.connect("A", "out", "B", "in");
    graph.connect("B", "out", "C", "in");

    MNE_COMPARE(graph.upstream_nodes("C"), (StringList{"B", "A"}));
    MNE_COMPARE(graph.downstream_nodes("A"), (StringList{"B", "C"}));
    MNE_VERIFY(graph.upstream_nodes("A").empty());
    MNE_VERIFY(graph.upstream_nodes("nope").empty());
    MNE_VERIFY(graph.downstream_nodes("nope").empty());
    MNE_VERIFY(graph.downstream_nodes("C").empty());
}

//=============================================================================================================
// Op Registry
//=============================================================================================================

void TestPipelineGraphExecution::testRegistrySingleton()
{
    OperationRegistry& a = OperationRegistry::instance();
    OperationRegistry& b = OperationRegistry::instance();
    MNE_COMPARE(&a, &b);
}

//=============================================================================================================

void TestPipelineGraphExecution::testRegisterAndQuery()
{
    OperationRegistry& reg = OperationRegistry::instance();
    MNE_VERIFY(reg.has_op("test_double"));

    const OperationSchema& schema = reg.schema("test_double");
    MNE_COMPARE(schema.op_type, std::string("test_double"));
    MNE_COMPARE(schema.input_ports.size(), std::size_t(1));
    MNE_COMPARE(schema.output_ports.size(), std::size_t(1));
    MNE_VERIFY(reg.schema("no_such_op").op_type.empty());
}

//=============================================================================================================

void TestPipelineGraphExecution::testRegisteredOps()
{
    const StringList ops = OperationRegistry::instance().registered_ops();
    for (const char* op : {"test_source", "test_double", "test_add_one", "test_sink"}) {
        MNE_VERIFY2(std::ranges::contains(ops, std::string_view(op)), op);
    }
}

//=============================================================================================================

void TestPipelineGraphExecution::testRegisterOpFunc()
{
    OperationRegistry& reg = OperationRegistry::instance();

    const OperationRegistry::OpFunc& func = reg.op_func("test_double");
    MNE_VERIFY(func);
    MNE_VERIFY(!reg.op_func("no_such_op"));

    const PortValues result = func({{"in", 5.0}}, {});
    MNE_COMPARE(value<double>(result, "out"), 10.0);
}

//=============================================================================================================
// Graph Executor
//=============================================================================================================

void TestPipelineGraphExecution::testStreamStartStop()
{
    PipelineGraph graph;
    graph.add_node(makeSourceNode("src", "test_source"));
    graph.add_node(makeNode("dbl", "test_double"));
    graph.connect("src", "out", "dbl", "in");
    graph.param_tree.set_param("src/value", 5.0);
    graph.param_tree.set_param("missing/value", 1.0);
    const NodeRegistry registry = testNodes();

    // The parameter tree reaches the nodes, which are built by op type and run block by block
    auto compiled = GraphExecutor::compile_stream(graph, {.block_size = 4}, nullptr, registry);
    MNE_VERIFY2(compiled, compiled ? "" : compiled.error().message.c_str());
    MNE_COMPARE((*compiled)->order(), (StringList{"src", "dbl"}));
    MNE_COMPARE((*compiled)->type("dbl"), std::string("test_double"));
    MNE_COMPARE(graph.node("src").attributes["value"].to_double(), 5.0);
    BlockExecutor executor(*compiled);
    const auto stats = executor.run();
    MNE_VERIFY(stats);
    MNE_COMPARE(stats->samples, std::uint64_t{10});
    MNE_COMPARE(stats->blocks, std::uint64_t{3});
    const BlockView last = (*compiled)->output("dbl");
    MNE_COMPARE(last.samples(), Eigen::Index{2});
    MNE_COMPARE(last.first_sample(), std::uint64_t{8});
    MNE_COMPARE(last.data()(0, 1), 10.0);

    // Recompiled against the running graph, unchanged nodes are taken over; a changed one is new
    graph.param_tree.set_param("dbl/factor", 3.0);
    auto next = GraphExecutor::compile_stream(graph, {.block_size = 4}, compiled->get(), registry);
    MNE_VERIFY(next);
    MNE_COMPARE((*next)->node("src"), (*compiled)->node("src"));
    MNE_VERIFY((*next)->node("dbl") != (*compiled)->node("dbl"));
    MNE_COMPARE((*compiled)->node_as<ScaleNode>("dbl")->prepared, 1);

    // An op type without a node, a graph-level input and a broken structure do not compile
    PipelineGraph unknown;
    unknown.add_node(makeSourceNode("src", "no_such_node"));
    MNE_COMPARE(GraphExecutor::compile_stream(unknown, {}, nullptr, registry).error().code, EngineErrorCode::UnknownType);
    PipelineGraph open;
    open.add_node(makeSourceNode("src", "test_source"));
    open.add_node(makeNode("dbl", "test_double"));
    MNE_COMPARE(GraphExecutor::compile_stream(open, {}, nullptr, registry).error().code, EngineErrorCode::InvalidGraph);
    PipelineGraph broken;
    broken.add_node(makeNode("dbl", "test_double"));
    broken.node("dbl").inputs.front().source_node_id = "nowhere";
    MNE_COMPARE(GraphExecutor::compile_stream(broken, {}, nullptr, registry).error().code, EngineErrorCode::InvalidGraph);
}

//=============================================================================================================

void TestPipelineGraphExecution::testScriptAndIpcNodes()
{
#ifdef _WIN32
    MNE_SKIP("Uses /bin/sh and /bin/echo");
#else
    // Script: {{placeholders}} take input values and attributes; stdout, stderr and the exit code become outputs
    PipelineGraph graph;
    PipelineNode src = makeSourceNode("src", "test_source");
    src.attributes["value"] = 3.0;
    graph.add_node(src);
    PipelineNode script = makeNode("script", "shell_script");
    script.exec_mode = ExecutionMode::Script;
    script.script.language = "shell";
    script.script.interpreter = "/bin/sh";
    script.script.code = "echo in={{in}} label={{label}}; echo oops >&2; exit 3";
    script.attributes["label"] = "alpha";
    graph.add_node(script);
    graph.connect("src", "out", "script", "in");

    // IPC: an external command with resolved arguments, run in the given directory; cached result paths are passed on
    PipelineNode ipc = makeNode("ipc", "external");
    ipc.exec_mode = ExecutionMode::Ipc;
    ipc.ipc_command = "/bin/sh";
    ipc.ipc_args = {"-c", "echo {{in}} $(pwd)"};
    mne::TemporaryDirectory workDir;
    ipc.ipc_work_dir = mne::utf8_from_path(std::filesystem::canonical(workDir.path()));
    ipc.outputs[0].cached_result_path = "result.fif";
    graph.add_node(ipc);
    graph.connect("src", "out", "ipc", "in");

    const GraphExecutor::Context ctx = GraphExecutor::execute(graph);
    MNE_COMPARE(value<std::string>(ctx.results, "script::stdout"), std::string("in=3 label=alpha\n"));
    MNE_COMPARE(value<std::string>(ctx.results, "script::stderr"), std::string("oops\n"));
    MNE_COMPARE(value<int>(ctx.results, "script::exit_code"), 3);
    MNE_COMPARE(value<std::string>(ctx.results, "ipc::stdout"), "3 " + ipc.ipc_work_dir + "\n");
    MNE_COMPARE(value<int>(ctx.results, "ipc::exit_code"), 0);
    MNE_COMPARE(value<std::string>(ctx.results, "ipc::out"), std::string("result.fif"));

    // A command that cannot start is a failure, not exit code 0
    PipelineGraph missingGraph;
    PipelineNode missing = makeNode("missing", "external");
    missing.exec_mode = ExecutionMode::Ipc;
    missing.ipc_command = "mne-cpp-no-such-program";
    missingGraph.add_node(missing);
    const GraphExecutor::Context missingCtx = GraphExecutor::execute(missingGraph);
    MNE_COMPARE(value<int>(missingCtx.results, "missing::exit_code"), -1);
    MNE_VERIFY(!value<std::string>(missingCtx.results, "missing::stderr").empty());
#endif
}

//=============================================================================================================

void TestPipelineGraphExecution::testScriptFileExtension_data()
{
    mne::test::add_column<std::string>("language");
    mne::test::add_column<std::string>("interpreter");
    mne::test::add_column<std::string>("extension");

    mne::test::new_row("python") << "python" << "/bin/sh" << "py";
    mne::test::new_row("shell") << "shell" << "/bin/sh" << "sh";
    mne::test::new_row("shell-default-bash") << "shell" << "" << "sh";
    mne::test::new_row("r") << "r" << "/bin/sh" << "R";
    mne::test::new_row("matlab") << "matlab" << "/bin/sh" << "m";
    mne::test::new_row("octave") << "octave" << "/bin/sh" << "m";
    mne::test::new_row("julia") << "julia" << "/bin/sh" << "jl";
    mne::test::new_row("other") << "perl" << "/bin/sh" << "txt";
}

void TestPipelineGraphExecution::testScriptFileExtension()
{
#ifdef _WIN32
    MNE_SKIP("Uses /bin/sh and /bin/bash");
#else
    MNE_FETCH(std::string, language);
    MNE_FETCH(std::string, interpreter);
    MNE_FETCH(std::string, extension);

    // The interpreter receives the temporary script file; the script prints that file's extension.
    PipelineGraph graph;
    PipelineNode script = makeSourceNode("script", "script");
    script.exec_mode = ExecutionMode::Script;
    script.script.language = language;
    script.script.interpreter = interpreter;
    script.script.code = "printf %s \"${0##*.}\"";
    graph.add_node(script);

    const GraphExecutor::Context ctx = GraphExecutor::execute(graph);
    MNE_COMPARE(value<int>(ctx.results, "script::exit_code"), 0);
    MNE_COMPARE(value<std::string>(ctx.results, "script::stdout"), extension);
#endif
}

//=============================================================================================================

void TestPipelineGraphExecution::testExecuteLinearGraph()
{
    // Chain: source(value=3) → double → add_one; expected 3 → 6 → 7
    PipelineGraph graph;
    PipelineNode src = makeSourceNode("src", "test_source");
    src.attributes["value"] = 3.0;
    graph.add_node(src);
    graph.add_node(makeNode("dbl", "test_double"));
    graph.add_node(makeNode("add", "test_add_one"));
    graph.connect("src", "out", "dbl", "in");
    graph.connect("dbl", "out", "add", "in");

    const GraphExecutor::Context ctx = GraphExecutor::execute(graph);
    MNE_COMPARE(value<double>(ctx.results, "src::out"), 3.0);
    MNE_COMPARE(value<double>(ctx.results, "dbl::out"), 6.0);
    MNE_COMPARE(value<double>(ctx.results, "add::out"), 7.0);
}

//=============================================================================================================

void TestPipelineGraphExecution::testVerificationChecksAndProvenance()
{
    // source(value=3) -> double -> add_one, with checks on "dbl"
    PipelineGraph graph;
    PipelineNode src = makeSourceNode("src", "test_source");
    src.attributes["value"] = 3.0;
    graph.add_node(src);
    PipelineNode dbl = makeNode("dbl", "test_double");
    dbl.attributes["limit"] = 10.0;
    const ProjectVerificationCheck positive{"in_positive", "Input is positive", "pre", "in > 0", {}, "error", {}};
    const ProjectVerificationCheck underLimit{"out_under_limit", "Output stays below the limit", "post", "out < ref('limit')", {}, "error", "lower the source value"};
    const ProjectVerificationCheck exact{"out_is_six", "Output is six", "post", "out == 6", {}, "info", {}};
    dbl.verification.checks = {positive, underLimit, exact};
    graph.add_node(dbl);
    graph.add_node(makeNode("add", "test_add_one"));
    graph.connect("src", "out", "dbl", "in");
    graph.connect("dbl", "out", "add", "in");

    GraphExecutor::Context ctx = GraphExecutor::execute(graph);
    const ProjectVerification& v = graph.node("dbl").verification;
    MNE_VERIFY(ctx.aborted_node.empty());
    MNE_COMPARE(value<double>(ctx.results, "add::out"), 7.0);
    MNE_COMPARE(v.pre_results.size(), std::size_t(1));
    MNE_COMPARE(v.post_results.size(), std::size_t(2));
    MNE_VERIFY(v.pre_results[0].passed && v.post_results[0].passed && v.post_results[1].passed);
    MNE_COMPARE(v.post_results[0].message, std::string("PASS: Output stays below the limit"));
    MNE_COMPARE(v.provenance.mne_cpp_version, std::string(MNE_CPP_VERSION));
    MNE_COMPARE(v.provenance.resolved_attributes["limit"].to_double(), 10.0);
    // SHA-256 of the input's text "3"
    MNE_COMPARE(v.provenance.input_hashes.at("in"), std::string("4e07408562bedb8b60ce05c1decfe3ad16b72230967de01f640b7e4729b49fce"));
    MNE_VERIFY(v.provenance.started_at && v.provenance.finished_at && *v.provenance.finished_at >= *v.provenance.started_at);

    // Comparison operators of check expressions, at their boundaries
    const JSONObject at6{{"out", 6.0}};
    for (const auto& [expr, expected] : {std::pair{"out >= 6", true}, {"out <= 6", true}, {"out > 6", false}, {"out < 6", false}, {"out != 6", false}, {"out == 6.0", true}}) {
        MNE_COMPARE(graph.param_tree.evaluate_expression(expr, at6).to_bool(), expected);
    }

    // An "error" post check that fails stops the run before "add"
    graph.node("src").attributes["value"] = 6.0;
    graph.node("src").dirty = true;
    GraphExecutor::execute_incremental(graph, ctx);
    MNE_COMPARE(ctx.aborted_node, std::string("dbl"));
    MNE_COMPARE(value<double>(ctx.results, "add::out"), 7.0);
    MNE_VERIFY(!graph.node("dbl").verification.post_results[0].passed);
    MNE_COMPARE(graph.node("dbl").verification.post_results[0].message, std::string("FAIL [error]: Output stays below the limit (lower the source value)"));
    MNE_VERIFY(!graph.node("dbl").verification.post_results[1].passed); // "info" fails but does not stop

    // A failing "error" pre check skips the node itself
    graph.node("src").attributes["value"] = -1.0;
    graph.node("src").dirty = true;
    ctx.aborted_node.clear();
    GraphExecutor::execute_incremental(graph, ctx);
    MNE_COMPARE(ctx.aborted_node, std::string("dbl"));
    MNE_VERIFY(!graph.node("dbl").verification.pre_results[0].passed);
    MNE_VERIFY(graph.node("dbl").verification.post_results.empty());
    MNE_COMPARE(value<double>(ctx.results, "dbl::out"), 12.0);
}

//=============================================================================================================

void TestPipelineGraphExecution::testExecuteIncrementalCleanSkip()
{
    // Execute once, mark all clean, then an incremental run must not re-execute
    PipelineGraph graph;
    PipelineNode src = makeSourceNode("src", "test_source");
    src.attributes["value"] = 10.0;
    graph.add_node(src);
    graph.add_node(makeNode("dbl", "test_double"));
    graph.connect("src", "out", "dbl", "in");

    GraphExecutor::Context ctx = GraphExecutor::execute(graph);
    MNE_COMPARE(value<double>(ctx.results, "dbl::out"), 20.0);
    for (const PipelineNode& n : graph.nodes()) {
        MNE_VERIFY(!n.dirty && n.executed_at); // execution resets the dirty flag
    }

    // Incremental — no dirty nodes, results remain from the previous run
    graph.node("src").attributes["value"] = 99.0;
    GraphExecutor::execute_incremental(graph, ctx);
    MNE_COMPARE(value<double>(ctx.results, "dbl::out"), 20.0);

    // Parameter-tree values reach the nodes in incremental runs as well
    graph.param_tree.set_param("src/value", 4.0);
    graph.node("src").dirty = true;
    GraphExecutor::execute_incremental(graph, ctx);
    MNE_COMPARE(value<double>(ctx.results, "dbl::out"), 8.0);
}

//=============================================================================================================

void TestPipelineGraphExecution::testProgressCallback()
{
    PipelineGraph graph;
    PipelineNode src = makeSourceNode("src", "test_source");
    src.attributes["value"] = 1.0;
    graph.add_node(src);
    graph.add_node(makeNode("dbl", "test_double"));
    graph.connect("src", "out", "dbl", "in");

    StringList visited;
    std::vector<std::pair<int, int>> steps;
    GraphExecutor::set_progress_callback([&](std::string_view nodeId, int current, int total) {
        visited.emplace_back(nodeId);
        steps.emplace_back(current, total);
    });
    GraphExecutor::execute(graph);
    GraphExecutor::set_progress_callback(nullptr);
    GraphExecutor::execute(graph);

    // Both nodes were visited once, in topological order
    MNE_COMPARE(visited, (StringList{"src", "dbl"}));
    MNE_VERIFY((steps == std::vector<std::pair<int, int>>{{1, 2}, {2, 2}}));
}

//=============================================================================================================

void TestPipelineGraphExecution::cleanupTestCase()
{
}

//=============================================================================================================

MNE_TEST_MAIN(TestPipelineGraphExecution, MNE_TEST(testEmptyGraph), MNE_TEST(testAddRemoveNodes), MNE_TEST(testHasNode), MNE_TEST(testConnectNodes), MNE_TEST(testValidateSimpleChain), MNE_TEST(testValidateDisconnectedInput), MNE_TEST(testValidateTypeMismatch), MNE_TEST(testTopologicalSortLinear), MNE_TEST(testTopologicalSortDiamond), MNE_TEST(testDirtyNodes), MNE_TEST(testUpstreamDownstream), MNE_TEST(testRegistrySingleton), MNE_TEST(testRegisterAndQuery), MNE_TEST(testRegisteredOps), MNE_TEST(testRegisterOpFunc), MNE_TEST(testExecuteLinearGraph), MNE_TEST(testVerificationChecksAndProvenance), MNE_TEST(testExecuteIncrementalCleanSkip), MNE_TEST(testProgressCallback), MNE_TEST(testStreamStartStop), MNE_TEST(testScriptAndIpcNodes), MNE_TEST_DATA(testScriptFileExtension))
