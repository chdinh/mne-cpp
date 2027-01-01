//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     board_shim.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    BrainFlow-compatible default-preset acquisition using MNE-CPP devices.
 */

#ifndef ACQ_BOARD_SHIM_H
#define ACQ_BOARD_SHIM_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/acq/acq_global.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace mne::compat
{

/** Frequently used BrainFlow IDs. The integer constructor accepts installed boards by ID. @since 3.0.0 */
enum class BoardIds : int
{
    SYNTHETIC_BOARD = -1,
    CYTON_BOARD = 0,
    GANGLION_BOARD = 1,
    CYTON_DAISY_BOARD = 2
};

/** The primary acquisition stream corresponds to the default preset. @since 3.0.0 */
enum class BrainFlowPresets : int
{
    DEFAULT_PRESET = 0
};

/**
 * Input parameters forwarded through the runtime-loaded BrainFlow board backend.
 *
 * @snippet ex_acq_devices/main.cpp board_shim_usage
 * @since 3.0.0
 */
struct BrainFlowInputParams
{
    std::string serial_port;
    std::string mac_address;
    std::string ip_address;
    std::string ip_address_aux;
    std::string ip_address_anc;
    int ip_port = 0;
    int ip_port_aux = 0;
    int ip_port_anc = 0;
    int ip_protocol = 0;
    std::string other_info;
    int timeout = 0;
    std::string serial_number;
    std::string file;
    std::string file_aux;
    std::string file_anc;
    int master_board = -100;
};

ACQ_STD_MEMBERS_BEGIN

/**
 * Owned, row-major snapshot of the device rows and samples in BrainFlow order.
 *
 * @snippet ex_acq_devices/main.cpp board_shim_usage
 * @since 3.0.0
 */
class ACQSHARED_EXPORT BoardData
{
public:
    /**
     * @return Channel count (dimension 0) or sample count (dimension 1).
     * @param[in] dimension Axis to query, 0 for rows and 1 for samples.
     * @since 3.0.0
     */
    [[nodiscard]] int get_size(int dimension) const;
    /**
     * @return Contiguous memory starting at the requested channel and sample.
     * @param[in] channel Zero-based row index.
     * @param[in] sample Zero-based sample within the row.
     * @since 3.0.0
     */
    [[nodiscard]] double* get_address(int channel = 0, int sample = 0);
    /**
     * @copydoc get_address(int,int)
     */
    [[nodiscard]] const double* get_address(int channel = 0, int sample = 0) const;
    /**
     * @return A bounds-checked value.
     * @param[in] channel Zero-based row index.
     * @param[in] sample Zero-based sample within the row.
     * @since 3.0.0
     */
    [[nodiscard]] double& at(int channel, int sample);
    /**
     * @copydoc at(int,int)
     */
    [[nodiscard]] const double& at(int channel, int sample) const;

private:
    friend class BoardShim;
    BoardData(int rows, int samples);
    int m_rows;
    int m_samples;
    std::vector<double> m_values;
};

/** Compatibility spelling for the two-dimensional double data returned by BoardShim. @since 3.0.0 */
template<class T, int Dimensions>
requires(Dimensions == 2 && std::is_same_v<T, double>) using BrainFlowArray = BoardData;

/**
 * BrainFlow calling sequence on the primary input stream of an AcquisitionDevice.
 *
 * Numeric IDs use the installed BrainFlow 5 runtime. URI sources use the native channel order,
 * microvolts for ExG channels, native physical units elsewhere and appended timestamp (UTC seconds)
 * and marker rows. Calls throw standard exceptions on invalid arguments, session errors and data loss.
 * Serialize control calls. The returned data own their samples and outlive the session.
 *
 * @snippet ex_acq_devices/main.cpp board_shim_usage
 * @since 3.0.0
 */
class ACQSHARED_EXPORT BoardShim
{
public:
    /**
     * Open the requested BrainFlow board when prepare_session() is called.
     * @param[in] board_id BrainFlow board ID, for example -1 for the synthetic board.
     * @param[in] params Connection settings for the requested board.
     * @since 3.0.0
     */
    explicit BoardShim(int board_id, const BrainFlowInputParams& params = {});
    /**
     * Use a registered MNE-CPP input URI such as synthetic://?eeg=4.
     * @param[in] uri Registered MNE-CPP input URI.
     * @since 3.0.0
     */
    explicit BoardShim(std::string uri);
    ~BoardShim();
    BoardShim(const BoardShim&) = delete;
    BoardShim& operator=(const BoardShim&) = delete;

    /** Prepare the device and inspect its row layout. @since 3.0.0 */
    void prepare_session();
    /** @return Whether the session is prepared. @since 3.0.0 */
    [[nodiscard]] bool is_prepared() const noexcept;
    /**
     * Start a fresh buffer. Once full, new samples displace the oldest unread ones.
     * @param[in] buffer_size Maximum retained samples per row.
     * @param[in] streamer_params Optional BrainFlow destination, e.g. `file://recording.csv:w`.
     *                            Empty by default. Applies only to this start on a BrainFlow board.
     * @since 3.0.0
     */
    void start_stream(int buffer_size = 450000, const std::string& streamer_params = {});
    /** Stop acquisition, retaining unread data. @since 3.0.0 */
    void stop_stream();
    /** Stop and close the session. @since 3.0.0 */
    void release_session();
    /**
     * Queue a nonzero marker at the board or in the URI session's local marker row.
     * @param[in] value Finite nonzero marker value.
     * @param[in] preset BrainFlow preset. Only the default (0) is supported.
     * @since 3.0.0
     */
    void insert_marker(double value, int preset = 0);
    /**
     * @return Number of unread frames retained in the buffer.
     * @param[in] preset BrainFlow preset. Only the default (0) is supported.
     * @since 3.0.0
     */
    [[nodiscard]] int get_board_data_count(int preset = 0) const;
    /**
     * @return The newest unread frames, leaving them in the buffer.
     * @param[in] num_samples Maximum number of recent samples per row to copy without consuming them.
     * @param[in] preset BrainFlow preset. Only the default (0) is supported.
     * @since 3.0.0
     */
    [[nodiscard]] BoardData get_current_board_data(int num_samples, int preset = 0) const;
    /**
     * @return All unread frames, removing them from the buffer.
     * @param[in] preset BrainFlow preset. Only the default (0) is supported.
     * @since 3.0.0
     */
    [[nodiscard]] BoardData get_board_data(int preset = 0);
    /**
     * @return Up to num_datapoints of the oldest unread frames and remove them.
     * @param[in] num_datapoints Maximum number of oldest unread samples per row to consume.
     * @param[in] preset BrainFlow preset. Only the default (0) is supported.
     * @since 3.0.0
     */
    [[nodiscard]] BoardData get_board_data(int num_datapoints, int preset);

    /** @return The numeric ID for a BrainFlow session. URI devices have no ID. @since 3.0.0 */
    [[nodiscard]] int get_board_id() const;
    /** @return Nominal Hz of the prepared device, including fractional URI rates. @since 3.0.0 */
    [[nodiscard]] double get_sampling_rate() const;
    /** @return Number of rows of the prepared device. @since 3.0.0 */
    [[nodiscard]] int get_num_rows() const;
    /** @return EEG row indices for this session. @since 3.0.0 */
    [[nodiscard]] std::vector<int> get_eeg_channels() const;
    /** @return Timestamp row index for this session. @since 3.0.0 */
    [[nodiscard]] int get_timestamp_channel() const;
    /** @return Marker row index for this session. @since 3.0.0 */
    [[nodiscard]] int get_marker_channel() const;

    /**
     * @return Nominal Hz for the BrainFlow board.
     * @param[in] board_id BrainFlow board ID, for example -1 for the synthetic board.
     * @param[in] preset BrainFlow preset. Only the default (0) is supported.
     * @since 3.0.0
     */
    [[nodiscard]] static int get_sampling_rate(int board_id, int preset = 0);
    /**
     * @return Row count for the BrainFlow board.
     * @param[in] board_id BrainFlow board ID, for example -1 for the synthetic board.
     * @param[in] preset BrainFlow preset. Only the default (0) is supported.
     * @since 3.0.0
     */
    [[nodiscard]] static int get_num_rows(int board_id, int preset = 0);
    /**
     * @return EEG row indices for the BrainFlow board.
     * @param[in] board_id BrainFlow board ID, for example -1 for the synthetic board.
     * @param[in] preset BrainFlow preset. Only the default (0) is supported.
     * @since 3.0.0
     */
    [[nodiscard]] static std::vector<int> get_eeg_channels(int board_id, int preset = 0);
    /**
     * @return Timestamp row index for the BrainFlow board.
     * @param[in] board_id BrainFlow board ID, for example -1 for the synthetic board.
     * @param[in] preset BrainFlow preset. Only the default (0) is supported.
     * @since 3.0.0
     */
    [[nodiscard]] static int get_timestamp_channel(int board_id, int preset = 0);
    /**
     * @return Marker row index for the BrainFlow board.
     * @param[in] board_id BrainFlow board ID, for example -1 for the synthetic board.
     * @param[in] preset BrainFlow preset. Only the default (0) is supported.
     * @since 3.0.0
     */
    [[nodiscard]] static int get_marker_channel(int board_id, int preset = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

ACQ_STD_MEMBERS_END

} // namespace mne::compat

#endif // ACQ_BOARD_SHIM_H
