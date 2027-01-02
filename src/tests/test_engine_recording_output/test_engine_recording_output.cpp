//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_engine_recording_output.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests RecordingOutput (D39): the file holds the input with zeros during a pause, with the
 *           markers and the pause as annotations at their samples; parameters, status and errors.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/json.h>
#include <mne/core/annotations.h>
#include <mne/acq/sample_stream.h>
#include <mne/acq/stream_info.h>
#include <mne/engine/nodes/stream_source.h>
#include <mne/math/matrix.h>
#include <mne/core/constants.h>
#include <mne/core/dig_point.h>
#include <mne/core/dig_point_set.h>
#include <mne/core/raw.h>
#include <mne/core/transform.h>
#include <mne/engine/compiled_graph.h>
#include <mne/engine/node_registry.h>
#include <mne/engine/nodes/recording_output.h>
#include <mne/engine/nodes/recording_source.h>
#include <mne/io/fiff/fiff_raw_io.h>
#include <mne/io/fiff/fiff_stream.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include <cstdint>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

//=============================================================================================================
/**
 * @brief Tests RecordingOutput.
 */
class TestEngineRecordingOutput
{
public:
    void initTestCase();
    void recordsTheInputWithAPauseAndAnnotations();
    void recordsSourceTriggers();
    void startsFromItsSettingsAndItsParameter();
    void refusesWhatItCannotDo();
    void writesTheHeadInfoItIsGiven();

private:
    /** Compiles the recording source into @p recorder and returns the graph. */
    std::shared_ptr<CompiledGraph> graph(const std::shared_ptr<RecordingOutput>& recorder) const;

    /** Runs @p blocks blocks through @p compiled. */
    static void run(CompiledGraph& compiled, int blocks);

    std::filesystem::path m_raw;
    mne::TemporaryDirectory m_dir;
};

//=============================================================================================================

void TestEngineRecordingOutput::initTestCase()
{
    m_raw = std::filesystem::path(mne::utf8_from_path(mne::executable_dir())) / ".." / "resources" / "data" / "mne-cpp-test-data" / "MEG" /
        "sample" / "sample_audvis_trunc_raw.fif";
    if (!std::filesystem::exists(m_raw)) {
        MNE_SKIP("mne-cpp-test-data is missing");
    }
    MNE_VERIFY(m_dir.is_valid());
}

//=============================================================================================================

std::shared_ptr<CompiledGraph> TestEngineRecordingOutput::graph(const std::shared_ptr<RecordingOutput>& recorder) const
{
    auto source = RecordingSource::open(m_raw);
    if (!source) {
        return nullptr;
    }
    NodeGraph nodes;
    nodes.add("raw", *source).add("record", recorder);
    nodes.connect("raw", "record");
    CompileOptions options;
    options.block_size = 100;
    auto compiled = CompiledGraph::compile(nodes, options);
    return compiled ? *compiled : nullptr;
}

//=============================================================================================================

void TestEngineRecordingOutput::run(CompiledGraph& compiled, int blocks)
{
    for (int b = 0; b < blocks; ++b) {
        MNE_VERIFY(compiled.acquire(1s));
        MNE_VERIFY(compiled.process());
    }
}

//=============================================================================================================

void TestEngineRecordingOutput::recordsSourceTriggers()
{
    StreamInfo info;
    info.name = "triggers";
    info.sfreq = 200.0;
    info.format = SampleFormat::Float64;
    info.channels.push_back(StreamChannelInfo{.name = "EEG 001", .kind = StreamChannelKind::Eeg, .unit = StreamUnit::Volt});
    auto writer = StreamWriter::create(info);
    MNE_VERIFY(writer);
    auto source = std::make_shared<StreamSource>(writer->stream());
    auto recorder = std::make_shared<RecordingOutput>(RecordingOutput::Settings{});
    NodeGraph nodes;
    nodes.add("source", source).add("record", recorder);
    nodes.connect("source", "record");
    CompileOptions options;
    options.block_size = 32;
    auto graph = CompiledGraph::compile(nodes, options);
    MNE_VERIFY2(graph, graph ? "" : graph.error().message.c_str());
    const auto path = m_dir.file_path("triggers_raw.fif");
    MNE_VERIFY(recorder->start(path.string()));
    // Publish three graph blocks at once. The first pulse spans a block edge,
    // a duration of zero still marks a sample, coincident codes have different
    // lengths, and two adjacent integers differ in Float32 representability.
    auto data = writer->beginWrite(96, 0ns);
    MNE_VERIFY(data);
    MNE_COMPARE(data->partCount(), std::size_t{1});
    for (std::size_t i = 0; i < 96; ++i) {
        const double value = static_cast<double>(i) * 1e-6;
        std::memcpy(data->part(0).at(0, i), &value, sizeof(value));
    }
    MNE_VERIFY(writer->pushEvent({31, 3, 77}).ok());
    MNE_VERIFY(writer->pushEvent({39, 0, 5}).ok());
    MNE_VERIFY(writer->pushEvent({45, 4, 7}).ok());
    MNE_VERIFY(writer->pushEvent({45, 2, 8}).ok());
    MNE_VERIFY(writer->pushEvent({63, 3, 16'777'217}).ok());
    MNE_VERIFY(writer->pushEvent({70, 1, 16'777'218}).ok());
    writer->commit(96);
    run(**graph, 3);
    MNE_VERIFY(recorder->stop());
    const auto recorded = read_raw_fif(path);
    MNE_VERIFY(recorded);
    MNE_COMPARE(recorded->info.nchan, 2);
    MNE_COMPARE(recorded->info.ch_names[1], std::string("STI 101"));
    MNE_COMPARE(recorded->info.chs[1].kind, FIFFV_STIM_CH);
    Matrix<double> samples(2, 96);
    MNE_VERIFY(recorded->read_samples(samples.view(), 0));
    for (std::size_t i = 0; i < 96; ++i) {
        const double code = i >= 31 && i <= 33 ? 77 : i == 39 ? 5
            : i >= 47 && i <= 48                              ? 7
            : i == 70                                         ? 16'777'218
                                                              : 0;
        MNE_COMPARE((samples[1, i]), code);
        MNE_VERIFY(std::abs(samples[0, i] - static_cast<double>(i) * 1e-6) < 1e-11);
    }
}

//=============================================================================================================

void TestEngineRecordingOutput::recordsTheInputWithAPauseAndAnnotations()
{
    const std::filesystem::path file = std::filesystem::path(m_dir.path()) / "session" / "paused_raw.fif";
    auto recorder = std::make_shared<RecordingOutput>(RecordingOutput::Settings{.file = {}, .split_size = 2048.0, .recording = false, .ring_seconds = 60.0});
    MNE_COMPARE(recorder->spec().type, std::string("recording_output"));
    MNE_COMPARE(recorder->status().state, RecordingOutputState::Idle);
    const auto compiled = graph(recorder);
    MNE_VERIFY(compiled);

    MNE_VERIFY(recorder->start(file.string()));
    MNE_COMPARE(recorder->status().state, RecordingOutputState::Recording);
    run(*compiled, 10); // samples 0-999 recorded
    const Annotation::Extras context{{"client_id", std::int64_t{17}}, {"trace_id", std::int64_t{4294967297}}, {"source", std::string("operator")}};
    MNE_VERIFY(recorder->annotate("marker one", 250, 0, context));
    MNE_VERIFY(recorder->pause());
    MNE_COMPARE(recorder->status().state, RecordingOutputState::Paused);
    MNE_COMPARE(recorder->result_summary("status")->value("state").to_std_string(), std::string("paused"));
    run(*compiled, 5); // samples 1000-1499 not recorded
    MNE_VERIFY(recorder->annotate("during the pause", 1200));
    MNE_VERIFY(recorder->resume());
    run(*compiled, 5); // samples 1500-1999 recorded
    MNE_VERIFY(recorder->annotate("now"));
    MNE_VERIFY(recorder->status().elapsed >= 0.0);
    const auto finished = recorder->stop();
    MNE_VERIFY2(finished, finished ? "" : finished.error().message.c_str());
    MNE_COMPARE(finished->state, RecordingOutputState::Idle);
    MNE_COMPARE(finished->samples, std::uint64_t{2000});
    MNE_COMPARE(finished->lost, std::uint64_t{0});
    MNE_COMPARE(finished->annotations, std::uint64_t{5}); // the three above, the pause and the resumption
    MNE_COMPARE(finished->files.size(), std::size_t{1});
    MNE_VERIFY(finished->free_bytes > 0);
    MNE_VERIFY(finished->to_json()["bytes"].to_integer() > 0);
    MNE_COMPARE(recorder->status().file, file.string());

    // The pause crosses a writer buffer boundary. The following samples retain their original indices.
    auto recorded = read_raw_fif(file);
    MNE_VERIFY2(recorded, recorded ? "" : recorded.error().what());
    auto original = read_raw_fif(m_raw);
    MNE_VERIFY(original);
    MNE_COMPARE(recorded->info.nchan, original->info.nchan);
    MNE_COMPARE(recorded->info.ch_names, original->info.ch_names);
    MNE_COMPARE(recorded->info.meas_date[0], original->info.meas_date[0]);
    MNE_COMPARE(recorded->info.meas_date[1], original->info.meas_date[1]);
    MNE_COMPARE(recorded->first_samp, original->first_samp);
    MNE_COMPARE(recorded->last_samp, original->first_samp + 1999);
    mne::Matrix<double> data;
    std::vector<double> times;
    MNE_VERIFY(recorded->read_raw_segment(data, times));
    mne::Matrix<double> before;
    mne::Matrix<double> after;
    MNE_VERIFY(original->read_raw_segment(before, times, original->first_samp, original->first_samp + 999));
    MNE_VERIFY(original->read_raw_segment(after, times, original->first_samp + 1500, original->first_samp + 1999));
    MNE_VERIFY(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))).leftCols(1000) == Eigen::Map<const Eigen::MatrixXd>(before.data_handle(), static_cast<Eigen::Index>(before.extent(0)), static_cast<Eigen::Index>(before.extent(1))));
    MNE_VERIFY(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))).middleCols(1000, 500).isZero(0.0));
    MNE_VERIFY(Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))).rightCols(500) == Eigen::Map<const Eigen::MatrixXd>(after.data_handle(), static_cast<Eigen::Index>(after.extent(0)), static_cast<Eigen::Index>(after.extent(1))));

    // The annotations at their samples of the file
    FIFFStream stream(file.u16string());
    MNE_VERIFY(stream.open());
    Annotations annotations;
    fiff_int_t origin[2] = {0, 0};
    MNE_VERIFY(stream.read_annotations(stream.dirtree(), annotations, origin));
    MNE_COMPARE(annotations.size(), std::size_t{6});
    const double sfreq = recorded->info.sfreq;
    const auto sample_of = [&](const std::string& text) {
        for (const auto& annotation : annotations) {
            if (annotation.description == text) {
                return static_cast<int>(std::lround(annotation.onset * sfreq)) - original->first_samp;
            }
        }
        return -1;
    };
    MNE_COMPARE(sample_of("marker one"), 250);
    MNE_COMPARE(sample_of("recording paused"), 1000);
    MNE_COMPARE(sample_of("during the pause"), 1200);
    MNE_COMPARE(sample_of("recording resumed"), 1500);
    MNE_COMPARE(sample_of("now"), 2000);
    MNE_COMPARE(sample_of("BAD_ACQ_SKIP"), 1000);
    for (const auto& annotation : annotations) {
        if (annotation.description == "marker one") {
            MNE_VERIFY(annotation.extras == context);
        } else {
            MNE_VERIFY(!annotation.extras.contains("trace_id"));
        }
        if (annotation.description == "BAD_ACQ_SKIP") {
            MNE_COMPARE(std::lround(annotation.duration * sfreq), 500L);
        }
    }
}

//=============================================================================================================

void TestEngineRecordingOutput::startsFromItsSettingsAndItsParameter()
{
    const std::filesystem::path first = std::filesystem::path(m_dir.path()) / "settings_raw.fif";
    JSONObject attributes{{"file", first.string()}, {"recording", true}, {"split_size", 512.0}, {"ring_seconds", 60.0}};
    auto created = NodeRegistry::instance().create("recording_output", attributes);
    MNE_VERIFY(created);
    auto recorder = std::dynamic_pointer_cast<RecordingOutput>(*created);
    MNE_VERIFY(recorder);
    MNE_COMPARE(recorder->settings().split_size, 512.0);
    MNE_COMPARE(NodeRegistry::instance().parameters("recording_output").size(), std::size_t{3});
    const auto compiled = graph(recorder);
    MNE_VERIFY(compiled);
    MNE_COMPARE(recorder->status().state, RecordingOutputState::Recording); // prepare() started it
    MNE_COMPARE(std::get<bool>(*recorder->parameter("recording")), true);
    run(*compiled, 3);
    // Switching the parameter off stops the recording on the control path
    MNE_VERIFY(compiled->set_parameter("record", "recording", false));
    MNE_COMPARE(recorder->status().state, RecordingOutputState::Idle);
    MNE_COMPARE(recorder->status().samples, std::uint64_t{300});

    // File and split size apply to the next recording, which the parameter starts
    const std::filesystem::path second = std::filesystem::path(m_dir.path()) / "parameter_raw.fif";
    MNE_VERIFY(compiled->set_parameter("record", "file", second.string()));
    MNE_VERIFY(compiled->set_parameter("record", "split_size", 100.0));
    MNE_COMPARE(std::get<std::string>(*recorder->parameter("file")), second.string());
    MNE_COMPARE(std::get<double>(*recorder->parameter("split_size")), 100.0);
    MNE_VERIFY(compiled->set_parameter("record", "recording", true));
    run(*compiled, 1);
    MNE_VERIFY(recorder->pause());
    run(*compiled, 1);
    MNE_COMPARE(recorder->published_results().size(), std::size_t{1});
    const auto status = recorder->result_summary("status");
    MNE_VERIFY(status);
    MNE_COMPARE((*status)["file"].to_std_string(), second.string());
    MNE_VERIFY(!recorder->result_summary("nothing"));
    const auto stopped = recorder->stop();
    MNE_VERIFY(stopped);
    MNE_COMPARE(stopped->first_sample, std::uint64_t{300});
    MNE_COMPARE(stopped->samples, std::uint64_t{200});
    auto recorded = read_raw_fif(second);
    MNE_VERIFY(recorded);
    const auto original = read_raw_fif(m_raw);
    MNE_VERIFY(original);
    MNE_COMPARE(recorded->first_samp, original->first_samp + 300);
    MNE_COMPARE(recorded->last_samp, original->first_samp + 499);
    FIFFStream stream(second.u16string());
    MNE_VERIFY(stream.open());
    Annotations annotations;
    fiff_int_t origin[2] = {0, 0};
    MNE_VERIFY(stream.read_annotations(stream.dirtree(), annotations, origin));
    MNE_COMPARE(annotations.size(), std::size_t{2});
    MNE_COMPARE(annotations[1].description, std::string("BAD_ACQ_SKIP"));
    MNE_COMPARE(std::lround(annotations[1].duration * recorded->info.sfreq), 100L);
}

//=============================================================================================================

void TestEngineRecordingOutput::refusesWhatItCannotDo()
{
    auto recorder = std::make_shared<RecordingOutput>(RecordingOutput::Settings{});
    MNE_COMPARE(recorder->start("x_raw.fif").error().code, EngineErrorCode::NotPrepared);
    MNE_COMPARE(recorder->pause().error().code, EngineErrorCode::InvalidParameter);
    MNE_COMPARE(recorder->resume().error().code, EngineErrorCode::InvalidParameter);
    MNE_COMPARE(recorder->stop().error().code, EngineErrorCode::InvalidParameter);
    MNE_COMPARE(recorder->annotate("nothing").error().code, EngineErrorCode::InvalidParameter);
    MNE_COMPARE(recorder->parameter("speed").error().code, EngineErrorCode::InvalidParameter);
    MNE_COMPARE(recorder->stage_parameter("speed", 1.0).error().code, EngineErrorCode::InvalidParameter);
    const std::vector<SignalInfo> two{{.channels = 2, .sfreq = 100.0, .info = nullptr, .geometry = {}}, {.channels = 2, .sfreq = 100.0, .info = nullptr, .geometry = {}}};
    MNE_COMPARE(recorder->prepare(two, 10).error().code, EngineErrorCode::ShapeMismatch);
    const std::vector<SignalInfo> rateless{{.channels = 2, .sfreq = 0.0, .info = nullptr, .geometry = {}}};
    MNE_COMPARE(recorder->prepare(rateless, 10).error().code, EngineErrorCode::InvalidParameter);
    MNE_COMPARE(recorder->process({}, {}).error(), EngineErrorCode::NotPrepared);

    // Channels without measurement info are recorded as channels of unknown kind
    const std::vector<SignalInfo> plain{{.channels = 2, .sfreq = 100.0, .info = nullptr, .geometry = {}}};
    MNE_VERIFY(recorder->prepare(plain, 10));
    MNE_COMPARE(recorder->start().error().code, EngineErrorCode::InvalidParameter); // no file
    const std::filesystem::path file = std::filesystem::path(m_dir.path()) / "plain_raw.fif";
    MNE_VERIFY(recorder->start(file.string()));
    MNE_COMPARE(recorder->start(file.string()).error().code, EngineErrorCode::Busy);
    MNE_COMPARE(recorder->prepare(std::vector<SignalInfo>{{.channels = 3, .sfreq = 100.0, .info = nullptr, .geometry = {}}}, 10).error().code,
                EngineErrorCode::Busy);
    Eigen::MatrixXd block = Eigen::MatrixXd::Constant(2, 10, 1.5);
    const std::vector<BlockView> views{BlockView(block.data(), 2, 10, 0, 100.0)};
    MNE_VERIFY(recorder->process(views, {}));
    recorder->reset();
    MNE_VERIFY(recorder->stop());
    auto recorded = read_raw_fif(file);
    MNE_VERIFY(recorded);
    MNE_COMPARE(recorded->info.ch_names.front(), std::string("CH 001"));
    mne::Matrix<double> data;
    std::vector<double> times;
    MNE_VERIFY(recorded->read_raw_segment(data, times));
    MNE_COMPARE(static_cast<Eigen::Index>(data.extent(1)), Eigen::Index{10});
    MNE_COMPARE((data[1, 9]), 1.5);
}

//=============================================================================================================

void TestEngineRecordingOutput::writesTheHeadInfoItIsGiven()
{
    // A recording given a digitization and a head position writes them instead of the input's (MNE Scan's Digitize step)
    const std::filesystem::path file = std::filesystem::path(m_dir.path()) / "head_raw.fif";
    auto recorder = std::make_shared<RecordingOutput>(RecordingOutput::Settings{.file = {}, .split_size = 2048.0, .recording = false, .ring_seconds = 60.0});
    const auto compiled = graph(recorder);
    MNE_VERIFY(compiled);
    DigPointSet dig;
    for (int ident = 1; ident <= 3; ++ident) {
        DigPoint point;
        point.kind = FIFFV_POINT_CARDINAL;
        point.ident = ident;
        point.coord_frame = FIFFV_COORD_HEAD;
        point.r[0] = ident == 2 ? 0.0F : (ident == 1 ? -0.07F : 0.07F);
        point.r[1] = ident == 2 ? 0.1F : 0.0F;
        point.r[2] = 0.0F;
        dig.push_back(point);
    }
    const auto head = make_transform<float>({1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.001F, 0, 0.04F});
    MNE_VERIFY(recorder->start(file.string(), RecordingHeadInfo{.dig = dig, .dev_head_t = Transform(FIFFV_COORD_DEVICE, FIFFV_COORD_HEAD, head)}));
    run(*compiled, 3);
    MNE_VERIFY(recorder->stop());
    auto recorded = read_raw_fif(file);
    MNE_VERIFY2(recorded, recorded ? "" : recorded.error().what());
    MNE_COMPARE(recorded->info.dig.size(), std::size_t{3});
    for (std::size_t i = 0; i < 3; ++i) {
        MNE_COMPARE(recorded->info.dig[i].kind, FIFFV_POINT_CARDINAL);
        MNE_COMPARE(recorded->info.dig[i].ident, static_cast<int>(i + 1));
        for (int k = 0; k < 3; ++k) {
            MNE_COMPARE(recorded->info.dig[i].r[k], dig[i].r[k]);
        }
    }
    MNE_COMPARE(recorded->info.dev_head_t.from, FIFFV_COORD_DEVICE);
    MNE_COMPARE(recorded->info.dev_head_t.to, FIFFV_COORD_HEAD);
    MNE_VERIFY(recorded->info.dev_head_t.trans == head);

    // Without head info the input's stays
    const std::filesystem::path plain = std::filesystem::path(m_dir.path()) / "plain_raw.fif";
    MNE_VERIFY(recorder->start(plain.string()));
    run(*compiled, 2);
    MNE_VERIFY(recorder->stop());
    auto original = read_raw_fif(m_raw);
    auto kept = read_raw_fif(plain);
    MNE_VERIFY(original && kept);
    MNE_COMPARE(kept->info.dig.size(), original->info.dig.size());
    MNE_VERIFY(Eigen::Map<const Eigen::Matrix4f>(kept->info.dev_head_t.trans.data()).isApprox(Eigen::Map<const Eigen::Matrix4f>(original->info.dev_head_t.trans.data())));
}

//=============================================================================================================

MNE_TEST_MAIN(TestEngineRecordingOutput, MNE_TEST(recordsTheInputWithAPauseAndAnnotations), MNE_TEST(recordsSourceTriggers), MNE_TEST(startsFromItsSettingsAndItsParameter), MNE_TEST(refusesWhatItCannotDo),
              MNE_TEST(writesTheHeadInfoItIsGiven))
