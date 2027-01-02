//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     raw_reader.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     May 2026
 * @brief    Definition of the RawReaderSource class, open_raw() and read_raw().
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "raw_reader.h"
#include "bci2000/bci2000_reader.h"
#include "brainvision/brainvision_reader.h"
#include "edf/edf_reader.h"
#include "eeglab/eeglab_reader.h"
#include "fiff/fiff_raw_io.h"
#include "mef/mef_reader.h"
#include "snirf/snirf_reader.h"
#include "xdf/xdf_reader.h"
#include <mne/base/log.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/SparseCore>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

RawReaderSource::RawReaderSource(std::unique_ptr<RawReader> reader)
: m_reader(std::move(reader))
{
}

//=============================================================================================================

bool RawReaderSource::read_segment(const Raw& raw, mne::Matrix<double>& data, std::vector<double>& times, std::int32_t from, std::int32_t to, std::span<const int> sel) const
{
    from = from == -1 ? raw.first_samp : std::max(from, raw.first_samp);
    to = to == -1 ? raw.last_samp : std::min(to, raw.last_samp);
    if (from > to) {
        mne::Log::warning("No data in this range");
        return false;
    }
    const Index nchan = raw.info.nchan;
    for (const int channel : sel) {
        if (channel < 0 || channel >= nchan) {
            mne::Log::warning("Channel {} is not in the data", channel);
            return false;
        }
    }
    const MatrixXd values = m_reader->read_raw_segment_double(from - raw.first_samp, to - raw.first_samp + 1);
    if (values.rows() != nchan || values.cols() != static_cast<Index>(to) - from + 1) {
        mne::Log::warning("Cannot read samples {} to {} of {}", from, to, raw.info.filename);
        return false;
    }
    const mne::Matrix<double> physical = mne::to_matrix(mne::MatrixView<const double>(values.data(), static_cast<std::size_t>(values.rows()), static_cast<std::size_t>(values.cols())));

    if (const mne::Matrix<double> op = raw.read_operator(sel); op.size() != 0) {
        data = op * physical;
    } else if (sel.empty()) {
        data = physical;
    } else {
        data = mne::Matrix<double>(sel.size(), physical.extent(1));
        for (std::size_t sample = 0; sample < data.extent(1); ++sample) {
            for (std::size_t row = 0; row < sel.size(); ++row) {
                data[row, sample] = physical[static_cast<std::size_t>(sel[row]), sample];
            }
        }
    }
    times = raw.sample_times(from, data.extent(1));
    return true;
}

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

mne::Expected<Raw> mne::open_raw(std::unique_ptr<RawReader> reader, const std::filesystem::path& path)
{
    const std::string name = mne::utf8_from_path(path);
    std::error_code ec;
    if (!reader || !std::filesystem::is_regular_file(path, ec)) {
        return mne::fail(mne::ErrorCode::Io, "cannot open {}", name);
    }
    if (!reader->open(path)) {
        return mne::fail(mne::ErrorCode::Format, "cannot read {} as {}", name, reader->format_name());
    }
    Raw raw = reader->to_raw();
    if (raw.info.filename.empty()) {
        raw.info.filename = name;
    }
    raw.source = std::make_unique<RawReaderSource>(std::move(reader));
    return raw;
}

//=============================================================================================================

mne::Expected<mne::Raw> mne::read_raw(const std::filesystem::path& path)
{
    // a directory (a MEF 3 session) may be named with a trailing separator
    const std::filesystem::path named = path.has_filename() ? path : path.parent_path();
    const std::string extension = mne::utf8_from_path(named.extension());
    if (mne::iequals(extension, ".fif")) {
        return mne::read_raw_fif(path);
    }
    if (mne::iequals(extension, ".edf")) {
        return mne::read_raw_edf(path);
    }
    if (mne::iequals(extension, ".bdf")) {
        return mne::read_raw_bdf(path);
    }
    if (mne::iequals(extension, ".vhdr") || mne::iequals(extension, ".ahdr")) {
        return mne::read_raw_brainvision(path);
    }
    if (mne::iequals(extension, ".dat")) {
        return mne::read_raw_bci2k(path);
    }
    if (mne::iequals(extension, ".set")) {
        return mne::read_raw_eeglab(path);
    }
    if (mne::iequals(extension, ".snirf")) {
        return mne::read_raw_snirf(path);
    }
    if (mne::iequals(extension, ".mefd")) {
        return mne::read_raw_mef(path);
    }
    if (mne::iequals(extension, ".xdf")) {
        return mne::read_raw_xdf(path);
    }
    return mne::fail(mne::ErrorCode::Format, "the format of {} is not supported (.fif, .edf, .bdf, .vhdr, .ahdr, .dat, .set, .snirf, .mefd, .xdf)", mne::utf8_from_path(path));
}
