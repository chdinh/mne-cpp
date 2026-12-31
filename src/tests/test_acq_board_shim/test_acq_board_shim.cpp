//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_acq_board_shim.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    BrainFlow compatibility with a native stream and the synthetic board's own file streamer.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/acq/compat/board_shim.h>
#include <mne/acq/acquisition_device.h>
#include <mne/acq/lsl/lsl_backend.h>
#include <mne/acq/lsl/lsl_stream_info.h>
#include <mne/acq/lsl/lsl_stream_outlet.h>
#include <mne/acq/sample_convert.h>
#include <mne/acq/stream_reader.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace mne;
using namespace mne::compat;
using namespace std::chrono_literals;

namespace
{

bool collect(BoardShim& shim, int samples)
{
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (shim.get_board_data_count() < samples) {
        if (std::chrono::steady_clock::now() >= deadline)
            return false;
        std::this_thread::sleep_for(2ms);
    }
    return true;
}

template<class Function>
bool rejects(Function function)
{
    try {
        function();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

} // namespace

class TestAcqBoardShim
{
public:
    void nativeSession();
    void lslUnits();
    void bufferWrap();
    void descriptor();
    void controllerOracle();
};

void TestAcqBoardShim::lslUnits()
{
    MNE_VERIFY(register_lsl_scheme().ok());
    const auto name = "board-shim-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    LSLStreamInfo info(name, "EEG", 4, 250, LSLChannelFormat::Float32, name);
    info.set_channels({{"Cz", "EEG", "microvolts"}, {"Fz", "EEG", "millivolts"}, {"Pz", "EEG", "volts"}, {"AUX", "Markers", ""}});
    LSLStreamOutlet outlet(info);
    BoardShim shim("lsl://" + name + "?timeout=5");
    shim.prepare_session();
    shim.start_stream(256);
    MNE_TRY_VERIFY_WITH_TIMEOUT(outlet.have_consumers(), 5000);
    // All three voltages represent exactly the same physical potential. The auxiliary
    // value is dimensionless and must not be scaled with the EEG channels.
    const std::vector<std::vector<float>> values(40, {976.5625F, 0.9765625F, 1.0F / 1024, 42});
    outlet.push_chunk(values);
    MNE_VERIFY(collect(shim, 40));
    shim.stop_stream();
    const auto data = shim.get_board_data();
    MNE_COMPARE(data.get_size(1), 40);
    for (int i = 0; i < 40; ++i) {
        for (int c = 0; c < 3; ++c) {
            MNE_COMPARE(data.at(c, i), 976.5625);
        }
        MNE_COMPARE(data.at(3, i), 42.0);
    }
    shim.release_session();
}

void TestAcqBoardShim::nativeSession()
{
    const std::string uri = "synthetic://?sfreq=1000&eeg=4&stim=0&seed=7&block=10";
    BoardShim shim(uri);
    MNE_VERIFY(!shim.is_prepared());
    MNE_VERIFY(rejects([&] { shim.start_stream(20); }));
    MNE_VERIFY(rejects([&] { static_cast<void>(shim.get_board_id()); }));
    shim.prepare_session();
    MNE_VERIFY(shim.is_prepared());
    MNE_VERIFY(rejects([&] { shim.prepare_session(); }));
    MNE_VERIFY(rejects([&] { shim.start_stream(0); }));
    MNE_VERIFY(rejects([&] { shim.insert_marker(7); }));
    MNE_COMPARE(shim.get_num_rows(), 6);
    MNE_COMPARE(shim.get_sampling_rate(), 1000.0);
    MNE_COMPARE(shim.get_eeg_channels(), std::vector<int>({0, 1, 2, 3}));
    MNE_COMPARE(shim.get_timestamp_channel(), 4);
    MNE_COMPARE(shim.get_marker_channel(), 5);
    MNE_COMPARE(shim.get_board_data_count(), 0);
    shim.start_stream(4096);
    MNE_VERIFY(rejects([&] { shim.start_stream(10); }));
    MNE_VERIFY(rejects([&] { shim.insert_marker(0); }));
    MNE_VERIFY(rejects([&] { shim.insert_marker(std::numeric_limits<double>::quiet_NaN()); }));
    shim.insert_marker(7.5);
    shim.insert_marker(42);
    MNE_VERIFY(collect(shim, 100));
    shim.stop_stream();
    const int n = shim.get_board_data_count();
    MNE_VERIFY(n >= 100);
    MNE_VERIFY(rejects([&] { static_cast<void>(shim.get_current_board_data(-1)); }));
    MNE_VERIFY(rejects([&] { static_cast<void>(shim.get_board_data(1)); }));
    const auto tail = shim.get_current_board_data(13);
    MNE_COMPARE(shim.get_board_data_count(), n);
    const BrainFlowArray<double, 2> data = shim.get_current_board_data(n + 50);
    MNE_COMPARE(data.get_size(0), 6);
    MNE_COMPARE(data.get_size(1), n);
    MNE_COMPARE(data.get_address(1), data.get_address() + n);
    MNE_VERIFY(rejects([&] { static_cast<void>(data.at(-1, 0)); }));
    MNE_VERIFY(rejects([&] { static_cast<void>(data.at(0, n)); }));
    const auto head = shim.get_board_data(17, 0);
    MNE_COMPARE(shim.get_board_data_count(), n - 17);
    const auto remaining = shim.get_board_data();
    MNE_COMPARE(shim.get_board_data_count(), 0);
    MNE_VERIFY(shim.get_board_data().get_address() == nullptr);
    shim.release_session();
    MNE_VERIFY(!shim.is_prepared());

    std::vector<double> markers;
    for (int i = 0; i < n; ++i) {
        for (int row = 0; row < 6; ++row) {
            MNE_COMPARE(data.at(row, i), i < 17 ? head.at(row, i) : remaining.at(row, i - 17));
            if (i >= n - 13)
                MNE_COMPARE(tail.at(row, i + 13 - n), data.at(row, i));
        }
        MNE_VERIFY(std::abs(data.at(4, i) - data.at(4, 0) - i / 1000.0) < 5e-7);
        if (data.at(5, i) != 0)
            markers.push_back(data.at(5, i));
    }
    MNE_COMPARE(markers, std::vector<double>({7.5, 42}));

    // The seeded device is independent of blocking and replay speed. Its SI values must become microvolts.
    auto source = AcquisitionDevice::open(uri + "&realtime=0");
    MNE_VERIFY(source);
    StreamReaderOptions options;
    options.gating = true;
    auto reader = source->stream().reader(StreamReader::ReadMode::Lossless, options);
    MNE_VERIFY(reader);
    MNE_VERIFY(source->start().ok());
    auto view = reader->acquire(100, 5s, 100);
    MNE_VERIFY(view);
    std::array<double, 400> volts{};
    MNE_VERIFY(decode(*view, StridedMatrixRef<double>::columnMajor(volts.data(), 4, 100)).ok());
    MNE_VERIFY(reader->release(*view).ok());
    MNE_VERIFY(source->stop().ok());
    for (int row = 0; row < 4; ++row)
        for (int i = 0; i < 100; ++i)
            MNE_COMPARE(data.at(row, i), volts[static_cast<std::size_t>(4 * i + row)] * 1e6);
}

void TestAcqBoardShim::bufferWrap()
{
    BoardShim shim("synthetic://?eeg=2&stim=0&sfreq=1000&block=10");
    shim.prepare_session();
    for (int iteration = 0; iteration < 2; ++iteration) {
        shim.start_stream(17);
        MNE_VERIFY(collect(shim, 17));
        for (int peek = 0; peek < 20; ++peek) {
            const auto view = shim.get_current_board_data(3);
            MNE_COMPARE(view.get_size(1), 3);
            MNE_VERIFY(std::abs(view.at(2, 2) - view.at(2, 0) - 0.002) < 5e-7);
            // Read every slot, including the next one to be overwritten.
            const auto full = shim.get_current_board_data(17);
            MNE_COMPARE(full.get_size(1), 17);
            for (int i = 1; i < 17; ++i)
                MNE_VERIFY(std::abs(full.at(2, i) - full.at(2, i - 1) - 0.001) < 5e-7);
            std::this_thread::sleep_for(3ms);
        }
        shim.stop_stream();
        MNE_COMPARE(shim.get_board_data_count(), 17);
        const auto latest = shim.get_current_board_data(3);
        const auto all = shim.get_board_data();
        MNE_COMPARE(all.get_size(1), 17);
        for (int i = 0; i < 3; ++i)
            MNE_COMPARE(latest.at(0, i), all.at(0, 14 + i));
        MNE_VERIFY(std::abs(all.at(2, 16) - all.at(2, 0) - 0.016) < 5e-7);
    }
    shim.release_session();
    shim.prepare_session();
    shim.start_stream(64);
    MNE_VERIFY(collect(shim, 10));
    shim.release_session();
    MNE_VERIFY(!shim.is_prepared());
}

void TestAcqBoardShim::descriptor()
{
    constexpr auto board = static_cast<int>(BoardIds::SYNTHETIC_BOARD);
    MNE_COMPARE(BoardShim::get_sampling_rate(board), 250);
    MNE_COMPARE(BoardShim::get_num_rows(board), 32);
    MNE_COMPARE(BoardShim::get_eeg_channels(board), std::vector<int>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}));
    MNE_COMPARE(BoardShim::get_timestamp_channel(board), 30);
    MNE_COMPARE(BoardShim::get_marker_channel(board), 31);
    MNE_VERIFY(rejects([&] { static_cast<void>(BoardShim::get_sampling_rate(board, 1)); }));
}

void TestAcqBoardShim::controllerOracle()
{
    // One session feeds both paths. The runtime records the board rows directly while the facade reads the ring.
    TemporaryDirectory directory;
    const auto file = directory.file_path("board.csv");
    BoardShim shim(-1, BrainFlowInputParams{});
    try {
        shim.prepare_session();
    } catch (const std::runtime_error& error) {
        if (mne::test::environment_variable("MNE_CPP_BRAINFLOW_LIB").empty() &&
            std::string_view(error.what()).contains("BrainFlow not found"))
            MNE_SKIP("BrainFlow runtime unavailable");
        throw;
    }
    MNE_COMPARE(shim.get_board_id(), -1);
    MNE_COMPARE(shim.get_eeg_channels(), BoardShim::get_eeg_channels(-1));
    MNE_COMPARE(shim.get_num_rows(), 32);
    MNE_COMPARE(shim.get_sampling_rate(), 250.0);
    MNE_COMPARE(shim.get_timestamp_channel(), 30);
    MNE_COMPARE(shim.get_marker_channel(), 31);
    shim.start_stream(4096, "file://" + utf8_from_path(file) + ":w");
    MNE_VERIFY(collect(shim, 15));
    shim.insert_marker(7.5);
    shim.insert_marker(42);
    MNE_VERIFY(collect(shim, 300));
    shim.stop_stream();
    const auto all = shim.get_board_data();
    shim.release_session();
    MNE_COMPARE(all.get_size(0), 32);
    MNE_VERIFY(all.get_size(1) >= 300);
    std::ifstream reference(file);
    MNE_VERIFY(reference.good());
    std::vector<double> markers;
    for (int i = 0; i < all.get_size(1); ++i) {
        for (int row = 0; row < 32; ++row) {
            double value;
            MNE_VERIFY(reference >> value);
            // File streamer writes six decimal places, including UNIX seconds at epoch magnitude.
            const double tolerance = 5e-7 + 4 * std::numeric_limits<double>::epsilon() * std::abs(value);
            MNE_VERIFY(std::abs(all.at(row, i) - value) <= tolerance);
        }
        MNE_COMPARE(all.at(0, i), static_cast<double>(i % 256));
        if (all.at(31, i) != 0)
            markers.push_back(all.at(31, i));
    }
    MNE_COMPARE(markers, std::vector<double>({7.5, 42}));
}

MNE_TEST_MAIN(TestAcqBoardShim, MNE_TEST(nativeSession), MNE_TEST(lslUnits), MNE_TEST(bufferWrap), MNE_TEST(descriptor), MNE_TEST(controllerOracle))
