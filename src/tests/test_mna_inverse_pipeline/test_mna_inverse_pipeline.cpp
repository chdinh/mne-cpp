//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_mna_inverse_pipeline.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     April, 2026
 * @brief    Real-data integration test for the dSPM inverse pipeline as an MNA project.
 *
 *           Loads mna_inverse_dspm.mna next to this test, reconstructs the
 *           six-node DAG, registers real operator functions that use the
 *           MNE sample dataset, executes the graph, and verifies every
 *           intermediate result (Info, Evoked, Covariance,
 *           Forward, InverseOperator, SourceEstimate).
 *
 *               load_raw ──────┐
 *               load_cov ──────┤
 *               load_fwd ──────┴── make_inv ── apply_dspm
 *               load_evoked ──────────────────┘
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/log.h>
#include <mne/mna/pipeline_graph.h>
#include <mne/engine/graph_executor.h>
#include <mne/engine/operation_registry.h>
#include <mne/mna/pipeline_node.h>
#include <mne/mna/pipeline_port.h>
#include <mne/mna/mna_types.h>
#include <mne/mna/mna_file.h>
#include <mne/mna/project.h>
#include <mne/core/raw.h>
#include <mne/core/evoked.h>
#include <mne/core/covariance.h>
#include <mne/core/info.h>
#include <mne/inv/inverse_operator.h>
#include <mne/fwd/forward.h>
#include <mne/inv/minimum_norm/minimum_norm.h>
#include <mne/inv/source_estimate.h>
#include <mne/base/string_utils.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/io/fiff/fiff_cov_io.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/json.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Dense>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <any>
#include <memory>
#include <string>
#include <string_view>
#include <filesystem>
#include <format>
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

/** @return The object of type T that @p values holds under @p key, or nullptr. */
template<class T>
std::shared_ptr<T> result(const PortValues& values, std::string_view key)
{
    const auto it = values.find(key);
    if (it == values.end()) {
        return nullptr;
    }
    const auto* object = std::any_cast<std::shared_ptr<T>>(&it->second);
    return object ? *object : nullptr;
}

/** @return The path attribute @p key with ${TEST_DATA} replaced by @p dataPath. */
std::string dataFile(const JSONObject& attrs, std::string_view key, const std::string& dataPath)
{
    std::string path = attrs[key].to_std_string();
    constexpr std::string_view placeholder = "${TEST_DATA}";
    if (const std::size_t at = path.find(placeholder); at != std::string::npos) {
        path.replace(at, placeholder.size(), dataPath);
    }
    return path;
}

/** @return The position of @p id in @p order, or -1. */
long position(const StringList& order, std::string_view id)
{
    const auto it = std::ranges::find(order, id);
    return it == order.end() ? -1 : it - order.begin();
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestMnaInversePipeline
 */
class TestMnaInversePipeline
{
public:
    void initTestCase();

    void testLoadMnaFile();
    void testGraphTopology();
    void testExecuteRealPipeline();
    void testMnaFileRoundTrip();

    void cleanupTestCase();

private:
    void registerRealOps();
    std::string findMnaFile() const;
    std::string findTestDataPath() const;

    Project m_project;
    PipelineGraph m_graph;
    std::string m_mnaFilePath;
    std::string m_testDataPath;
};

//=============================================================================================================

void TestMnaInversePipeline::initTestCase()
{
    m_testDataPath = findTestDataPath();
    MNE_VERIFY2(!m_testDataPath.empty(),
                "Could not find mne-cpp-test-data (expected at ../resources/data/mne-cpp-test-data)");

    m_mnaFilePath = findMnaFile();
    MNE_VERIFY2(!m_mnaFilePath.empty(),
                "Could not find mna_inverse_dspm.mna next to the test sources");

    registerRealOps();
}

//=============================================================================================================

std::string TestMnaInversePipeline::findTestDataPath() const
{
    std::string base = mne::utf8_from_path(mne::executable_dir()) + std::string("/../resources/data/mne-cpp-test-data");
    if (std::filesystem::exists(mne::path_from_utf8(base + std::string("/MEG/sample/sample_audvis_trunc_raw.fif"))))
        return base;
    return {};
}

//=============================================================================================================

std::string TestMnaInversePipeline::findMnaFile() const
{
    const std::string path = std::string(MNA_INVERSE_DSPM_FILE);
    return std::filesystem::exists(mne::path_from_utf8(path)) ? path : std::string();
}

//=============================================================================================================

void TestMnaInversePipeline::registerRealOps()
{
    OperationRegistry& reg = OperationRegistry::instance();
    const std::string dataPath = m_testDataPath;

    // load_fiff_raw — reads raw FIFF and outputs Info
    reg.register_op_func("load_fiff_raw", [dataPath](const PortValues&, const JSONObject& attrs) -> PortValues {
        Raw raw = read_raw_fif(dataFile(attrs, "raw_path", dataPath)).value();
        return {{"raw_data", std::any()}, {"info", std::make_shared<Info>(raw.info)}};
    });

    // load_fiff_evoked — reads evoked response
    reg.register_op_func("load_fiff_evoked", [dataPath](const PortValues&, const JSONObject& attrs) -> PortValues {
        const std::pair<float, float> noBaseline(-1.0f, -1.0f);
        return {{"evoked", std::make_shared<Evoked>(read_evoked(dataFile(attrs, "evoked_path", dataPath), attrs["setno"].to_int(0), noBaseline).value())}};
    });

    // load_fiff_cov — reads noise covariance matrix
    reg.register_op_func("load_fiff_cov", [dataPath](const PortValues&, const JSONObject& attrs) -> PortValues {
        return {{"noise_cov", std::make_shared<Covariance>(read_cov(dataFile(attrs, "cov_path", dataPath)).value())}};
    });

    // load_forward — reads pre-computed forward solution
    reg.register_op_func("load_forward", [dataPath](const PortValues&, const JSONObject& attrs) -> PortValues {
        return {{"forward", std::make_shared<Forward>(path_from_utf8(dataFile(attrs, "fwd_path", dataPath)))}};
    });

    // make_inverse_operator — builds InverseOperator from Info + forward + covariance
    reg.register_op_func("make_inverse_operator", [](const PortValues& inputs, const JSONObject& attrs) -> PortValues {
        const auto info = result<Info>(inputs, "info");
        const auto fwd = result<Forward>(inputs, "forward");
        const auto cov = result<Covariance>(inputs, "noise_cov");
        const auto loose = static_cast<float>(attrs["loose"].to_double(0.2));
        const auto depth = static_cast<float>(attrs["depth"].to_double(0.8));
        return {{"inverse_operator", std::make_shared<InverseOperator>(InverseOperator::make_inverse_operator(*info, *fwd, *cov, loose, depth, false, true))}};
    });

    // apply_inverse — applies dSPM/MNE/sLORETA to evoked data, produces source estimate
    reg.register_op_func("apply_inverse", [](const PortValues& inputs, const JSONObject& attrs) -> PortValues {
        const auto invOp = result<InverseOperator>(inputs, "inverse_operator");
        const auto evoked = result<Evoked>(inputs, "evoked");
        const auto snr = static_cast<float>(attrs["snr"].to_double(3.0));
        const float lambda2 = 1.0f / (snr * snr);
        const bool pickNormal = attrs["pick_normal"].to_bool(false);

        // Pick channels that match the inverse operator's noise covariance
        const Evoked picked = evoked->pick_channels(invOp->noise_cov.names);
        const float tmin = picked.times[0];
        const auto tstep = static_cast<float>(1.0 / picked.info.sfreq);

        MinimumNorm mn(*invOp, lambda2, std::string(attrs["method"].to_string("dSPM")));
        mn.doInverseSetup(evoked->nave, pickNormal);
        return {{"source_estimate", std::make_shared<SourceEstimate>(mn.calculateInverse(picked.data, tmin, tstep, pickNormal))}};
    });
}

//=============================================================================================================
// Load and parse the .mna project file
//=============================================================================================================

void TestMnaInversePipeline::testLoadMnaFile()
{
    Log::info("Loading .mna file: {}", m_mnaFilePath);
    m_project = MnaFile::read(path_from_utf8(m_mnaFilePath)).value();

    MNE_COMPARE(m_project.name, std::string("dSPM Inverse Pipeline"));
    MNE_VERIFY(!m_project.description.empty());
    MNE_COMPARE(m_project.pipeline.size(), std::size_t(6));

    StringList nodeIds;
    for (const auto& node : m_project.pipeline)
        nodeIds.push_back(node.id);
    MNE_COMPARE(nodeIds, (StringList{"load_raw", "load_evoked", "load_cov", "load_fwd", "make_inv", "apply_dspm"}));

    // Verify inverse parameters from the file
    const auto applyNode = std::ranges::find(m_project.pipeline, std::string_view("apply_dspm"), &PipelineNode::id);
    MNE_VERIFY(applyNode != m_project.pipeline.end());
    MNE_COMPARE(applyNode->op_type, std::string("apply_inverse"));
    MNE_COMPARE(applyNode->attributes["method"].to_string(), std::string_view("dSPM"));
    MNE_COMPARE(applyNode->attributes["snr"].to_double(), 3.0);

    // Build the execution graph directly from pipeline nodes
    for (const PipelineNode& node : m_project.pipeline)
        m_graph.add_node(node);
    MNE_COMPARE(m_graph.nodes().size(), std::size_t(6));
}

//=============================================================================================================
// Verify topological ordering of the DAG
//=============================================================================================================

void TestMnaInversePipeline::testGraphTopology()
{
    if (m_graph.nodes().empty())
        MNE_SKIP("Graph not built — testLoadMnaFile must run first");

    const StringList order = m_graph.topological_sort();
    MNE_COMPARE(order.size(), std::size_t(6));
    for (const char* id : {"load_raw", "load_evoked", "load_cov", "load_fwd", "make_inv", "apply_dspm"}) {
        MNE_VERIFY2(position(order, id) >= 0, id);
    }

    // Dependency ordering
    MNE_VERIFY(position(order, "load_raw") < position(order, "make_inv"));
    MNE_VERIFY(position(order, "load_fwd") < position(order, "make_inv"));
    MNE_VERIFY(position(order, "load_cov") < position(order, "make_inv"));
    MNE_VERIFY(position(order, "make_inv") < position(order, "apply_dspm"));
    MNE_VERIFY(position(order, "load_evoked") < position(order, "apply_dspm"));
}

//=============================================================================================================
// Execute the full pipeline with real FIFF data and verify every intermediate result
//=============================================================================================================

void TestMnaInversePipeline::testExecuteRealPipeline()
{
    if (m_graph.nodes().empty())
        MNE_SKIP("Graph not built — testLoadMnaFile must run first");

    Log::info("Executing real dSPM inverse pipeline with sample_audvis data...");
    const GraphExecutor::Context ctx = GraphExecutor::execute(m_graph);

    // ── Stage 1: Verify Info from load_raw ──────────────────────────────
    Log::info("  [1/6] Verifying load_raw::info (Info)...");
    {
        const auto info = result<Info>(ctx.results, "load_raw::info");
        MNE_VERIFY2(info != nullptr, "Info is null");
        MNE_VERIFY2(info->nchan > 0,
                    std::format("nchan = {}, expected > 0", info->nchan));
        MNE_VERIFY(info->sfreq > 0.0);
        Log::info("        nchan = {} , sfreq = {} Hz", info->nchan, info->sfreq);
    }

    // ── Stage 2: Verify Evoked from load_evoked ─────────────────────────
    Log::info("  [2/6] Verifying load_evoked::evoked (Evoked)...");
    {
        const auto evoked = result<Evoked>(ctx.results, "load_evoked::evoked");
        MNE_VERIFY2(evoked != nullptr, "Evoked is null");
        MNE_VERIFY2(static_cast<Eigen::Index>(evoked->data.extent(0)) > 0,
                    std::format("evoked rows = {}", evoked->data.extent(0)));
        MNE_VERIFY2(static_cast<Eigen::Index>(evoked->data.extent(1)) > 0,
                    std::format("evoked cols = {}", evoked->data.extent(1)));
        MNE_VERIFY(evoked->times.size() > 0);
        MNE_VERIFY(evoked->nave > 0);
        Log::info("        {} channels x {} time points, nave = {}", static_cast<Eigen::Index>(evoked->data.extent(0)), static_cast<Eigen::Index>(evoked->data.extent(1)), evoked->nave);
    }

    // ── Stage 3: Verify Covariance from load_cov ───────────────────────────────
    Log::info("  [3/6] Verifying load_cov::noise_cov (Covariance)...");
    {
        const auto cov = result<Covariance>(ctx.results, "load_cov::noise_cov");
        MNE_VERIFY2(cov != nullptr, "Covariance is null");
        MNE_VERIFY2(!cov->empty(), "Noise covariance is empty");
        MNE_VERIFY2(static_cast<Eigen::Index>(cov->data.extent(0)) > 0, "Covariance matrix has 0 rows");
        MNE_COMPARE(static_cast<Eigen::Index>(cov->data.extent(0)), static_cast<Eigen::Index>(cov->data.extent(1))); // must be square
        MNE_VERIFY(cov->names.size() > 0);
        MNE_COMPARE(cov->names.size(), (int)static_cast<Eigen::Index>(cov->data.extent(0)));
        Log::info("        {} x {} , nfree = {}", static_cast<Eigen::Index>(cov->data.extent(0)), static_cast<Eigen::Index>(cov->data.extent(1)), cov->nfree);
    }

    // ── Stage 4: Verify Forward from load_fwd ────────────────────
    Log::info("  [4/6] Verifying load_fwd::forward (Forward)...");
    {
        const auto fwd = result<Forward>(ctx.results, "load_fwd::forward");
        MNE_VERIFY2(fwd != nullptr, "Forward is null");
        MNE_VERIFY2(!fwd->empty(), "Forward solution is empty");
        MNE_VERIFY2(fwd->nsource > 0,
                    std::format("nsource = {}, expected > 0", fwd->nsource));
        MNE_VERIFY(static_cast<Eigen::Index>(fwd->sol.data.extent(0)) > 0);
        MNE_VERIFY(static_cast<Eigen::Index>(fwd->sol.data.extent(1)) > 0);
        MNE_VERIFY(fwd->src.size() > 0);
        Log::info("        {} channels, {} sources, {} hemispheres", static_cast<Eigen::Index>(fwd->sol.data.extent(0)), fwd->nsource, fwd->src.size());
    }

    // ── Stage 5: Verify InverseOperator from make_inv ────────────────────
    Log::info("  [5/6] Verifying make_inv::inverse_operator (InverseOperator)...");
    int expectedNsource = 0;
    {
        const auto invOp = result<InverseOperator>(ctx.results, "make_inv::inverse_operator");
        MNE_VERIFY2(invOp != nullptr, "InverseOperator is null");
        MNE_VERIFY2(invOp->nchan > 0,
                    std::format("nchan = {}, expected > 0", invOp->nchan));
        MNE_VERIFY2(invOp->nsource > 0,
                    std::format("nsource = {}, expected > 0", invOp->nsource));
        MNE_VERIFY(invOp->sing.size() > 0);
        MNE_VERIFY(invOp->src.size() > 0);
        expectedNsource = invOp->nsource;
        Log::info("        nchan = {} , nsource = {} , singular values = {}", invOp->nchan, invOp->nsource, invOp->sing.size());
    }

    // ── Stage 6: Verify SourceEstimate (dSPM STC) from apply_dspm ────────
    Log::info("  [6/6] Verifying apply_dspm::source_estimate (SourceEstimate)...");
    {
        const auto stc = result<SourceEstimate>(ctx.results, "apply_dspm::source_estimate");
        MNE_VERIFY2(stc != nullptr, "SourceEstimate is null");
        MNE_VERIFY2(!stc->empty(), "Source estimate is empty");

        // Dimensions: nsources x ntimes
        MNE_COMPARE((int)stc->data.rows(), expectedNsource);
        MNE_VERIFY2(stc->data.cols() > 0,
                    std::format("STC cols = {}", stc->data.cols()));

        // dSPM values must be finite and non-negative (F-statistic)
        MNE_VERIFY2(stc->data.allFinite(), "Source estimate contains non-finite values");
        MNE_VERIFY2(stc->data.minCoeff() >= 0.0,
                    std::format("dSPM min = {}, expected >= 0", stc->data.minCoeff()));

        // Temporal parameters
        MNE_VERIFY(stc->tstep > 0.0f);

        Log::info("        {} sources x {} time points", stc->data.rows(), stc->data.cols());
        Log::info("        tmin = {} , tstep = {}", stc->tmin, stc->tstep);
        Log::info("        dSPM range: [ {} , {} ]", stc->data.minCoeff(), stc->data.maxCoeff());
    }

    Log::info("All 6 pipeline stages verified successfully with real data.");
}

//=============================================================================================================
// MNA file round-trip (write → read → compare)
//=============================================================================================================

void TestMnaInversePipeline::testMnaFileRoundTrip()
{
    mne::TemporaryDirectory tmpDir;
    MNE_VERIFY(tmpDir.is_valid());
    const std::filesystem::path tmpPath = tmpDir.file_path("roundtrip.mna");

    MNE_VERIFY2(MnaFile::write(m_project, tmpPath), "Failed to write MNA project file");

    const Project loaded = MnaFile::read(tmpPath).value();
    MNE_COMPARE(loaded.name, m_project.name);
    MNE_COMPARE(loaded.description, m_project.description);
    MNE_COMPARE(loaded.pipeline.size(), m_project.pipeline.size());

    for (std::size_t i = 0; i < m_project.pipeline.size(); ++i) {
        MNE_COMPARE(loaded.pipeline[i].id, m_project.pipeline[i].id);
        MNE_COMPARE(loaded.pipeline[i].op_type, m_project.pipeline[i].op_type);
        MNE_COMPARE(loaded.pipeline[i].inputs.size(), m_project.pipeline[i].inputs.size());
        MNE_COMPARE(loaded.pipeline[i].outputs.size(), m_project.pipeline[i].outputs.size());
        MNE_COMPARE(loaded.pipeline[i].attributes, m_project.pipeline[i].attributes);
    }
}

//=============================================================================================================

void TestMnaInversePipeline::cleanupTestCase()
{
}

//=============================================================================================================

MNE_TEST_MAIN(TestMnaInversePipeline, MNE_TEST(testLoadMnaFile), MNE_TEST(testGraphTopology), MNE_TEST(testExecuteRealPipeline), MNE_TEST(testMnaFileRoundTrip))
