//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_engine_setup.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests of engine setups as MNA documents: round trip through .mna and .mnx, loaded and run by the Engine.
 *
 * A setup with two sources (the sample recording and a synthetic stream at 250 Hz), a streaming graph with a
 * parameter tree, node policies, outputs and execution settings is stored with a project and read back
 * unchanged; the Engine compiles it from the file and runs it, sequentially and on a thread pool, with the results
 * of the same graph built in code.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/core/info.h>
#include <mne/dsp/filter/iir_filter.h>
#include <mne/engine/block_executor.h>
#include <mne/engine/compiled_graph.h>
#include <mne/engine/engine_api.h>
#include <mne/engine/nodes/evoked_stream.h>
#include <mne/engine/nodes/filter_stream.h>
#include <mne/engine/nodes/recording_source.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/mna/engine_setup.h>
#include <mne/mna/mna_file.h>
#include <mne/mna/project.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/json.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>
#include <algorithm>
#include <utility>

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

/** Whether @p a and @p b hold the same doubles bit for bit. */
bool same_bits(mne::MatrixView<const double> a, mne::MatrixView<const double> b)
{
    const auto bits = [](double value) {
        return std::bit_cast<std::uint64_t>(value);
    };
    return a.extents() == b.extents() && std::ranges::equal(std::span(a.data_handle(), a.size()), std::span(b.data_handle(), b.size()), {}, bits, bits);
}

/** Whether two evoked sets hold the same responses bit for bit. */
bool bit_identical(const EvokedSet& a, const EvokedSet& b)
{
    if (a.evoked.size() != b.evoked.size() || a.evoked.empty()) {
        return false;
    }
    for (std::size_t i = 0; i < a.evoked.size(); ++i) {
        if (a.evoked[i].nave != b.evoked[i].nave || !same_bits(a.evoked[i].data, b.evoked[i].data)) {
            return false;
        }
    }
    return true;
}

PipelinePort stream_port(std::string name, PortDirection direction, std::string from = {}, std::string fromPort = {})
{
    PipelinePort port;
    port.name = std::move(name);
    port.direction = direction;
    port.data_kind = PortDataKind::RealTimeStream;
    port.source_node_id = std::move(from);
    port.source_port_name = std::move(fromPort);
    return port;
}

PipelineNode stream_node(std::string id, std::string type, JSONObject attributes, std::string from, std::string fromPort, bool output = true)
{
    PipelineNode node;
    node.id = std::move(id);
    node.op_type = std::move(type);
    node.attributes = std::move(attributes);
    node.exec_mode = ExecutionMode::Stream;
    node.inputs.push_back(stream_port("in", PortDirection::Input, std::move(from), std::move(fromPort)));
    if (output) {
        node.outputs.push_back(stream_port("out", PortDirection::Output));
    }
    return node;
}

JSONArray int_array(const std::vector<int>& values)
{
    JSONArray array;
    for (const int value : values) {
        array.push_back(value);
    }
    return array;
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestEngineSetup
 *
 * @brief Engine setups: the document, its round trip through .mna and .mnx, and the Engine that runs it.
 */
class TestEngineSetup
{
public:
    void initTestCase();
    void acceptance_setupRoundTrips();
    void projectWithoutSetupsIsUnchanged();
    void acceptance_engineLoadsAndRunsSetup();
    void setupClocksAlignSourcesExactly();
    void setupErrorsNameTheirCause();

private:
    /** Two sources, a band-pass into an average on the recording, a low-pass on the synthetic stream. */
    EngineSetup two_streams() const;

    std::string m_path;
    std::vector<int> m_codes;
    int m_trigger = -1;
    std::uint64_t m_samples = 0;
};

//=============================================================================================================

void TestEngineSetup::initTestCase()
{
    m_path = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif";
    auto raw = read_raw_fif(m_path);
    MNE_VERIFY2(raw, "the sample data is missing");
    mne::Matrix<double> data;
    std::vector<double> times;
    MNE_VERIFY(raw->read_raw_segment(data, times));
    m_trigger = static_cast<int>(std::distance(raw->info.ch_names.begin(), std::ranges::find(raw->info.ch_names, "STI 014")));
    std::set<int> codes;
    for (Index t = 1; t < static_cast<Eigen::Index>(data.extent(1)); ++t) {
        if (data[m_trigger, t - 1] < 0.5 && data[m_trigger, t] >= 0.5) {
            codes.insert(static_cast<int>(std::lround(data[m_trigger, t])));
        }
    }
    m_codes.assign(codes.begin(), codes.end());
    m_samples = static_cast<std::uint64_t>(static_cast<Eigen::Index>(data.extent(1)));
    MNE_VERIFY(m_codes.size() >= 2);
}

//=============================================================================================================

EngineSetup TestEngineSetup::two_streams() const
{
    EngineSetup setup;
    setup.name = "two_streams";
    setup.description = "MEG/EEG averaged per event code, and a synthetic stream at 250 Hz low-passed.";
    SetupSource meg;
    meg.id = "meg";
    meg.type = "recording_source";
    meg.attributes = JSONObject{{"path", m_path}};
    meg.reference = true;
    SetupSource aux;
    aux.id = "aux";
    aux.attributes = JSONObject{{"uri", "synthetic://?eeg=4&stim=0&sfreq=250&realtime=0&duration=60&seed=3"}, {"gating", true}};
    setup.sources = {meg, aux};

    PipelineNode filter = stream_node("filter", "filter_bandpass", JSONObject{{"l_freq", 1.0}, {"h_freq", 40.0}}, "meg", "out");
    PipelineNode average = stream_node("average", "evoked_stream",
                                       JSONObject{{"pre_stim", 60},
                                                  {"post_stim", 180},
                                                  {"trigger_channel", m_trigger},
                                                  {"averages", 30},
                                                  {"event_codes", int_array(m_codes)}},
                                       "filter", "out", false);
    PipelineNode lowpass = stream_node("aux_filter", "filter_stream", JSONObject{{"type", "lowpass"}, {"h_freq", 20.0}}, "aux", "out");
    setup.graph.add_node(filter);
    setup.graph.add_node(average);
    setup.graph.add_node(lowpass);
    setup.graph.param_tree.set_param("filter/h_freq", 35.0);
    setup.policies.insert("average", JSONObject{{"degradation_level", 1}});
    setup.policies.insert("aux_filter", JSONObject{{"budget_us", 5000.0}, {"overrun", "bypass"}});
    SetupOutput filtered;
    filtered.name = "filtered";
    filtered.node = "filter";
    SetupOutput auxiliary;
    auxiliary.name = "aux";
    auxiliary.node = "aux_filter";
    auxiliary.port = "out";
    setup.outputs = {filtered, auxiliary};
    setup.execution.block_size = 64;
    return setup;
}

//=============================================================================================================

void TestEngineSetup::acceptance_setupRoundTrips()
{
    EngineSetup setup = two_streams();
    setup.sources[1].clock_domain = "lab-clock";
    setup.sources[1].ticks_per_second = 1000000;
    setup.sources[1].ticks_per_sample = 4000;
    setup.sources[1].origin_tick = -12000;
    setup.execution.parallel = true;
    setup.execution.threads = 3;
    setup.execution.block_budget_us = 2500.0;
    setup.extras.insert("x-lab", "unchanged");

    // The document alone: JSON and CBOR give the same setup
    const JSONObject json = setup.to_json();
    MNE_COMPARE(EngineSetup::from_json(json).to_json(), json);
    MNE_COMPARE(EngineSetup::from_cbor(setup.to_cbor()).to_json(), json);
    MNE_COMPARE(json["sources"][1]["clock"]["domain"].to_std_string(), std::string("lab-clock"));
    MNE_VERIFY(!json["sources"][0].to_object().contains("clock"));
    const SetupSource source = SetupSource::from_json(json["sources"][1].to_object());
    MNE_VERIFY(source == setup.sources[1]);
    MNE_VERIFY(SetupExecution::from_json(JSONObject()) == SetupExecution());
    MNE_VERIFY(SetupOutput::from_json(setup.outputs[1].to_json()) == setup.outputs[1]);

    // With a project, through .mna and .mnx files
    Project project;
    project.name = "engine setups";
    project.setups = {setup, two_streams()};
    project.setups[1].name = "sequential";
    mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    for (const char* name : {"setups.mna", "setups.mnx"}) {
        const std::filesystem::path file = std::filesystem::path(dir.path()) / name;
        MNE_VERIFY(MnaFile::write(project, file));
        auto read = MnaFile::read(file);
        MNE_VERIFY2(read, name);
        MNE_COMPARE(read->setups.size(), std::size_t{2});
        MNE_COMPARE(read->to_json(), project.to_json());
        MNE_COMPARE(read->setups[0].graph.param_tree.param("filter/h_freq").to_double(), 35.0);
        MNE_COMPARE(read->setups[0].policies["aux_filter"]["overrun"].to_std_string(), std::string("bypass"));
        MNE_COMPARE(read->setups[0].extras["x-lab"].to_std_string(), std::string("unchanged"));
    }
}

//=============================================================================================================

void TestEngineSetup::projectWithoutSetupsIsUnchanged()
{
    Project project;
    project.name = "no setups";
    MNE_VERIFY(!project.to_json().contains("setups"));
    MNE_VERIFY(!project.to_cbor().contains("setups"));
    MNE_VERIFY(Project::from_json(project.to_json()).setups.empty());
    MNE_VERIFY(Project::from_json(project.to_json()).extras.empty());
}

//=============================================================================================================

void TestEngineSetup::acceptance_engineLoadsAndRunsSetup()
{
    // The same graph built in code, on the recording alone
    EvokedStream::Settings settings;
    settings.pre_stim = 60;
    settings.post_stim = 180;
    settings.trigger_channel = m_trigger;
    settings.averages = 30;
    settings.event_codes = m_codes;
    auto reference = std::make_shared<EvokedStream>(settings);
    auto filter = std::make_shared<FilterStream>(FilterStream::Settings{.type = IIRFilter::BandPass, .order = 4, .l_freq = 1.0, .h_freq = 35.0});
    NodeGraph graph;
    graph.add("meg", *RecordingSource::open(m_path)).add("filter", filter).add("average", reference);
    graph.connect("meg", "filter").connect("filter", "average");
    CompileOptions blocks;
    blocks.block_size = 64;
    MNE_VERIFY(BlockExecutor(*CompiledGraph::compile(graph, blocks)).run());

    mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::filesystem::path file = std::filesystem::path(dir.path()) / "experiment.mna";
    Project project;
    project.setups = {two_streams(), two_streams()};
    project.setups[1].name = "parallel";
    project.setups[1].execution.parallel = true;
    project.setups[1].execution.threads = 3;
    MNE_VERIFY(project.write(file));

    Engine engine;
    std::vector<MatrixXd> auxBlocks;
    for (const char* name : {"two_streams", "parallel"}) {
        auto setup = engine.load_setup(file, name);
        MNE_VERIFY2(setup, setup ? "" : setup.error().message.c_str());
        MNE_COMPARE(setup->name, std::string(name));
        MNE_COMPARE(setup->graph->source_ids(), (StringList{"meg", "aux"}));
        MNE_COMPARE(setup->graph->attributes("filter")["h_freq"].to_double(), 35.0); // the parameter tree
        MNE_COMPARE(setup->graph->policy("average").degradation_level, 1);
        MNE_COMPARE(setup->graph->policy("aux_filter").overrun, OverrunAction::Bypass);
        MNE_COMPARE(setup->graph->lanes() > 1, std::string(name) == "parallel");
        MNE_VERIFY(setup->output("filtered").samples() == 0); // no block yet
        const auto stats = setup->run();
        MNE_VERIFY2(stats, stats ? "" : stats.error().message.c_str());
        MNE_COMPARE(stats->samples, m_samples);
        MNE_COMPARE(stats->gaps, std::uint64_t{0});
        MNE_COMPARE(stats->errors, std::uint64_t{0});
        const SourceStats aux = setup->graph->source_stats("aux");
        MNE_VERIFY(!aux.exact);
        // Nominal alignment: the samples of the synthetic stream in the span of the recording
        const double ratio = 250.0 / setup->graph->signal("meg").sfreq;
        MNE_COMPARE(aux.samples, static_cast<std::uint64_t>(std::ceil(static_cast<double>(m_samples) * ratio - 1e-9)));
        MNE_VERIFY(setup->output("filtered").samples() > 0);
        MNE_COMPARE(setup->output("aux").channels(), Index{4});
        MNE_VERIFY(setup->output("nothing").samples() == 0);
        auxBlocks.emplace_back(setup->output("aux").data());
        const auto average = setup->graph->node_as<EvokedStream>("average");
        MNE_VERIFY(average);
        MNE_VERIFY2(bit_identical(average->evoked(), reference->evoked()), name);
    }
    MNE_VERIFY(same_bits(mne::MatrixView<const double>(auxBlocks[0].data(), static_cast<std::size_t>(auxBlocks[0].rows()), static_cast<std::size_t>(auxBlocks[0].cols())), mne::MatrixView<const double>(auxBlocks[1].data(), static_cast<std::size_t>(auxBlocks[1].rows()), static_cast<std::size_t>(auxBlocks[1].cols()))));

    // The first setup when no name is given
    auto first = engine.load_setup(file);
    MNE_VERIFY(first);
    MNE_COMPARE(first->name, std::string("two_streams"));
}

//=============================================================================================================

void TestEngineSetup::setupClocksAlignSourcesExactly()
{
    // The recording twice, on one declared clock: the second copy starts 10 samples later and follows sample-exactly
    EngineSetup setup;
    setup.name = "one clock";
    for (const char* id : {"a", "b"}) {
        SetupSource source;
        source.id = id;
        source.type = "recording_source";
        source.attributes = JSONObject{{"path", m_path}};
        source.clock_domain = "lab-clock";
        source.ticks_per_second = 1000000;
        source.ticks_per_sample = 1665;
        source.origin_tick = std::string(id) == "b" ? 16650 : 0;
        setup.sources.push_back(source);
    }
    setup.graph.add_node(stream_node("fa", "filter_stream", JSONObject{{"type", "lowpass"}, {"h_freq", 40.0}}, "a", "out"));
    setup.graph.add_node(stream_node("fb", "filter_stream", JSONObject{{"type", "lowpass"}, {"h_freq", 40.0}}, "b", "out"));
    setup.outputs = {SetupOutput{"a", "fa", ""}, SetupOutput{"b", "fb", ""}};
    setup.execution.block_size = 50;
    setup.execution.max_blocks = 7;
    auto compiled = Engine().load_setup(setup);
    MNE_VERIFY2(compiled, compiled ? "" : compiled.error().message.c_str());
    MNE_VERIFY(compiled->run());
    MNE_VERIFY(compiled->graph->source_stats("b").exact);
    const BlockView a = compiled->output("a");
    const BlockView b = compiled->output("b");
    MNE_COMPARE(a.first_sample(), std::uint64_t{300});
    MNE_COMPARE(b.first_sample(), std::uint64_t{290});
    MNE_COMPARE(b.samples(), Index{50});
    MNE_COMPARE(compiled->graph->source_stats("b").samples, std::uint64_t{340});
}

//=============================================================================================================

void TestEngineSetup::setupErrorsNameTheirCause()
{
    Engine engine;
    const auto code = [&engine](const EngineSetup& setup) {
        auto compiled = engine.load_setup(setup);
        return compiled ? std::optional<EngineErrorCode>() : std::optional(compiled.error().code);
    };
    MNE_VERIFY(!code(two_streams()));

    EngineSetup unknownPolicy = two_streams();
    unknownPolicy.policies.insert("nobody", JSONObject{{"essential", true}});
    MNE_COMPARE(code(unknownPolicy), EngineErrorCode::InvalidGraph);
    EngineSetup badPolicy = two_streams();
    badPolicy.policies.insert("average", JSONObject{{"overload", "explode"}});
    MNE_COMPARE(code(badPolicy), EngineErrorCode::InvalidParameter);
    EngineSetup twoReferences = two_streams();
    twoReferences.sources[1].reference = true;
    MNE_COMPARE(code(twoReferences), EngineErrorCode::InvalidGraph);
    EngineSetup duplicate = two_streams();
    duplicate.sources[1].id = "filter";
    MNE_COMPARE(code(duplicate), EngineErrorCode::InvalidGraph);
    EngineSetup noBlocks = two_streams();
    noBlocks.execution.block_size = 0;
    MNE_COMPARE(code(noBlocks), EngineErrorCode::InvalidParameter);
    EngineSetup unknownOutput = two_streams();
    unknownOutput.outputs.push_back(SetupOutput{"ghost", "nobody", ""});
    MNE_COMPARE(code(unknownOutput), EngineErrorCode::InvalidGraph);
    EngineSetup unknownType = two_streams();
    unknownType.sources[1].type = "no_such_source";
    MNE_COMPARE(code(unknownType), EngineErrorCode::UnknownType);
    EngineSetup essentialAfterDegradable = two_streams();
    essentialAfterDegradable.policies.insert("filter", JSONObject{{"degradation_level", 1}});
    essentialAfterDegradable.policies.insert("average", JSONObject{{"essential", true}});
    auto refused = engine.load_setup(essentialAfterDegradable);
    MNE_VERIFY(!refused);
    MNE_VERIFY(refused.error().message.find("two_streams") != std::string::npos);

    mne::TemporaryDirectory dir;
    MNE_VERIFY(dir.is_valid());
    const std::filesystem::path file = std::filesystem::path(dir.path()) / "empty.mnx";
    MNE_VERIFY(Project().write(file));
    MNE_COMPARE(engine.load_setup(file).error().code, EngineErrorCode::UnknownData);
    MNE_COMPARE(engine.load_setup(file, "nope").error().code, EngineErrorCode::UnknownData);
    MNE_COMPARE(engine.load_setup(std::filesystem::path(dir.path()) / "missing.mna").error().code, EngineErrorCode::Source);
    MNE_VERIFY(!CompiledSetup().run());
    MNE_VERIFY(CompiledSetup().output("x").samples() == 0);
}

//=============================================================================================================

MNE_TEST_MAIN(TestEngineSetup, MNE_TEST(acceptance_setupRoundTrips), MNE_TEST(projectWithoutSetupsIsUnchanged), MNE_TEST(acceptance_engineLoadsAndRunsSetup), MNE_TEST(setupClocksAlignSourcesExactly), MNE_TEST(setupErrorsNameTheirCause))
