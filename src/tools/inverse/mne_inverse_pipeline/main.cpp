//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Implements mne_inverse_pipeline — execute an MNA graph for inverse source estimation.
 *
 *           Reads a `.mna` project file describing a pipeline of processing nodes
 *           (load → filter → covariance → forward → inverse), validates the DAG,
 *           and executes it in topological order, printing a summary of each step.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/engine/engine.h>
#include <mne/mna/mna.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <algorithm>
#include <set>
#include <format>
#include <utility>
#include <print>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// PIPELINE COMMAND
//=============================================================================================================

namespace
{

CommandOutcome run_pipeline(const JSONObject& params)
{
    const auto refuse = [](std::string code, std::string message) {
        return std::unexpected(CommandError{std::move(code), std::move(message), {}});
    };
    if (params["list-ops"].to_bool()) {
        if (params.contains("project") || params["dry-run"].to_bool())
            return refuse("usage", "Use --list-ops alone or --project with an optional --dry-run.");
        const StringList ops = OperationRegistry::instance().registered_ops();
        if (ops.empty())
            return refuse("not_found", "No MNA operators registered. Check resources/mna/mna-registry.json.");
        return JSONValue(JSONObject{{"mode", "list"}, {"order", JSONArray{}}, {"operators", JSONArray::from_string_list(ops)}, {"checks", 0}, {"warnings", 0}, {"project", ""}});
    }

    //
    // Require project file
    //
    if (params["project"].to_string().empty()) {
        return refuse("usage", "--project <file> is required.");
    }

    //
    // Load MNA project
    //
    const std::filesystem::path mnaPath = path_from_utf8(params["project"].to_string());
    Log::info("Loading MNA project: {}", utf8_from_path(mnaPath));
    Expected<Project> project = MnaFile::read(mnaPath);
    if (!project) {
        return refuse(project.error().code == ErrorCode::Io ? "io" : "format", project.error().what());
    }
    if (project->pipeline.empty()) {
        return refuse("format", "The project pipeline is empty.");
    }
    Log::info("Project: {} — {} pipeline nodes.", project->name, project->pipeline.size());

    //
    // Build the execution graph from pipeline nodes
    //
    PipelineGraph graph;
    std::set<std::string> ids;
    for (PipelineNode& node : project->pipeline) {
        if (node.id.empty() || !ids.insert(node.id).second)
            return refuse("format", std::format("Expected unique nonempty node IDs. Check '{}'.", node.id));
        if (node.exec_mode == ExecutionMode::Ipc || node.exec_mode == ExecutionMode::Script) {
            if ((node.exec_mode == ExecutionMode::Ipc && node.ipc_command.empty()) ||
                (node.exec_mode == ExecutionMode::Script && node.script.code.empty()))
                return refuse("format", std::format("Missing executable or script at node '{}'.", node.id));
            // An unverified process failure must stop downstream computations. Preserve explicit exit-code policies.
            auto& checks = node.verification.checks;
            if (std::ranges::none_of(checks, [](const auto& check) { return check.phase == "post" && check.expression.contains("exit_code"); })) {
                ProjectVerificationCheck success;
                success.id = "process_exit";
                success.phase = "post";
                success.severity = "error";
                success.expression = "exit_code == 0";
                success.description = "The external command succeeded.";
                checks.push_back(std::move(success));
            }
        }
        graph.add_node(std::move(node));
    }
    if (const StringList errors = GraphExecutor::validate(graph); !errors.empty())
        return refuse("format", "Graph validation failed: " + join(errors, "; "));
    const auto order = graph.topological_sort();
    if (order.size() != ids.size())
        return refuse("format", "The pipeline cannot be ordered. Check for cycles.");
    Log::info("Execution order: {}", join(order, " -> "));
    JSONArray nodeIds, operations;
    for (const auto& id : order) {
        const auto& node = graph.node(id);
        if (node.exec_mode != ExecutionMode::Ipc && node.exec_mode != ExecutionMode::Script && !OperationRegistry::instance().op_func(node.op_type))
            return refuse("format", std::format("Node '{}': op '{}' has no implementation in mne_inverse_pipeline. Use ipc or script mode.", node.id, node.op_type));
        nodeIds.append(id);
        operations.append(node.op_type);
    }
    const auto report = [&](const std::string& mode, int checks, int warnings) {
        return JSONValue(JSONObject{{"mode", mode}, {"order", nodeIds}, {"operators", operations}, {"checks", checks}, {"warnings", warnings}, {"project", project->name}});
    };
    if (params["dry-run"].to_bool())
        return report("validate", 0, 0);

    //
    // Execute via GraphExecutor
    //
    Log::info("Executing pipeline...");
    const GraphExecutor::Context context = GraphExecutor::execute(graph);
    if (!context.aborted_node.empty()) {
        return refuse("computation", std::format("Pipeline stopped at node '{}' by a failed check.", context.aborted_node));
    }

    int checks = 0, warnings = 0;
    for (const auto& node : graph.nodes())
        for (const auto* results : {&node.verification.pre_results, &node.verification.post_results})
            for (const auto& result : *results) {
                ++checks;
                if (!result.passed && result.severity == "warning")
                    ++warnings;
            }
    return report("execute", checks, warnings);
}

void print_pipeline(const JSONObject& result)
{
    if (result["mode"].to_string() == "list") {
        const auto& names = result["operators"].to_array();
        const auto& registry = OperationRegistry::instance();
        std::println("Registered MNA operators ({}):", names.size());
        for (const auto& name : names) {
            const auto op = name.to_std_string();
            std::println("  {:<30}  {}", op, registry.schema(op).description);
        }
    } else if (result["mode"].to_string() == "validate") {
        std::println("Dry run complete. {} nodes validated.", result["order"].to_array().size());
    } else {
        std::println("Pipeline execution complete.");
    }
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandEntry entry;
    entry.id = "inverse.pipeline";
    entry.label = "Run inverse pipeline";
    entry.description = "Execute an MNA analysis pipeline for inverse source estimation. Read a .mna project, validate the processing graph and run its nodes in topological order.";
    entry.effects = EffectWriteFile;
    entry.params = JSONObject{{"type", "object"}, {"additionalProperties", false}, {"properties", JSONObject{{"project", JSONObject{{"type", "string"}, {"description", "Path to the .mna project file."}, {"x-path", "input"}, {"x-aliases", JSONArray{"-p"}}}}, {"dry-run", JSONObject{{"type", "boolean"}, {"description", "Validate the graph without executing it."}, {"x-aliases", JSONArray{"-n"}}}}, {"list-ops", JSONObject{{"type", "boolean"}, {"description", "List all registered operators and exit."}}}}}};
    const JSONObject strings{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}};
    entry.result = JSONObject{{"type", "object"},
                              {"properties", JSONObject{{"mode", JSONObject{{"type", "string"}, {"enum", JSONArray{"list", "validate", "execute"}}}}, {"order", strings}, {"operators", strings}, {"checks", JSONObject{{"type", "integer"}}}, {"warnings", JSONObject{{"type", "integer"}}}, {"project", JSONObject{{"type", "string"}}}}},
                              {"required", JSONArray{"mode", "order", "operators", "checks", "warnings", "project"}}};
    entry.examples.emplace_back(JSONObject{{"list-ops", true}});
    entry.handler = run_pipeline;
    CommandRegistry registry;
    if (const auto added = registry.add(std::move(entry)); !added) {
        Log::critical("{}", added.error().message);
        return 1;
    }
    return run_standalone(registry, "inverse.pipeline", argc, argv, "mne_inverse_pipeline", PROGRAM_VERSION, print_pipeline);
}
