//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     decoder_io.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Definition of read_csp(), read_spoc(), read_ssd(), read_xdawn_transformer() and their writers, after
 *           MNE-Python 1.13 (mne/decoding/base.py: _GEDTransformer.save and _read_ged).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "decoder_io.h"
#include "xdawn.h"

#include <mne/base/string_utils.h>
#include <mne/io/hdf5/h5io.h>
#include <mne/io/hdf5/hdf5_value.h>
#include <mne/math/matrix.h>
#include <mne/ml/decoding/csp.h>
#include <mne/ml/decoding/spoc.h>
#include <mne/ml/decoding/ssd.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <format>
#include <initializer_list>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

constexpr std::string_view kTitle = "mnepython";

std::unexpected<Error> damaged(std::string_view what)
{
    return std::unexpected(Error(ErrorCode::Format, std::string(what)));
}

/** The saved attributes, after checking the keys MNE-Python's __setstate__ requires. */
Expected<H5ioValue> read_state(const std::filesystem::path& path, std::string_view type, std::initializer_list<std::string_view> required)
{
    auto state = read_h5io(path, kTitle);
    if (!state) {
        return std::unexpected(state.error());
    }
    if (state->kind() != H5ioKind::Dict) {
        return damaged(std::format("{}: the \"mnepython\" data is not a dict of {} attributes", utf8_from_path(path.filename()), type));
    }
    std::string missing;
    for (const std::string_view key : required) {
        if (state->find(key) == nullptr) {
            missing += std::format("{}'{}'", missing.empty() ? "" : ", ", key);
        }
    }
    if (!missing.empty()) {
        return damaged(std::format("Cannot read file as type {}, it is missing required keys: [{}]", type, missing));
    }
    return state;
}

/** HDF5 decoder arrays are C-order. The native decoder uses column-major channel matrices. */
Expected<Matrix<double>> decoder_matrix(const H5ioValue& state, std::string_view key)
{
    const auto* field = state.find(key);
    if (!field || field->kind() != H5ioKind::Array || field->array().shape().size() != 2) {
        return damaged(std::format("the decoder has no matrix {}", key));
    }
    const auto& shape = field->array().shape();
    auto values = field->array().toDoubles();
    if (!values || !shape[0] || !shape[1] || !std::in_range<std::size_t>(shape[0]) || !std::in_range<std::size_t>(shape[1]) ||
        shape[0] > values->size() / shape[1] || shape[0] * shape[1] != values->size()) {
        return damaged(std::format("the decoder's {} matrix is invalid", key));
    }
    const auto rows = static_cast<std::size_t>(shape[0]);
    const auto cols = static_cast<std::size_t>(shape[1]);
    Matrix<double> result(rows, cols);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            result[row, col] = (*values)[row * cols + col];
        }
    }
    return result;
}

Expected<Vector<double>> decoder_vector(const H5ioValue& state, std::string_view key)
{
    const auto* field = state.find(key);
    if (!field || field->isNone()) {
        return Vector<double>();
    }
    if (field->kind() != H5ioKind::Array || field->array().shape().size() > 1) {
        return damaged(std::format("the decoder's {} is not a vector", key));
    }
    auto values = field->array().toDoubles();
    if (!values) {
        return std::unexpected(values.error());
    }
    Vector<double> result(values->size());
    std::ranges::copy(*values, result.view().begin());
    return result;
}

H5ioValue decoder_array(MatrixView<const double> matrix)
{
    std::vector<double> values;
    values.reserve(matrix.size());
    for (std::size_t row = 0; row < matrix.extent(0); ++row) {
        for (std::size_t col = 0; col < matrix.extent(1); ++col) {
            values.push_back(matrix[row, col]);
        }
    }
    return H5ioValue::array(HDF5Value::fromFloats(std::move(values), {matrix.extent(0), matrix.extent(1)}));
}

H5ioValue decoder_array(VectorView<const double> vector)
{
    return H5ioValue::array(HDF5Value::fromFloats(std::vector<double>(vector.begin(), vector.end()), {vector.size()}));
}

bool valid_event_code(double event)
{
    return std::isfinite(event) && event >= std::numeric_limits<int>::min() && event <= std::numeric_limits<int>::max() && event == std::trunc(event);
}

std::int64_t integer_of(const H5ioValue& state, std::string_view key, std::int64_t fallback)
{
    const H5ioValue* value = state.find(key);
    return value == nullptr || value->isNone() ? fallback : value->toInteger();
}

std::string text_of(const H5ioValue& state, std::string_view key)
{
    const H5ioValue* value = state.find(key);
    return value != nullptr && value->kind() == H5ioKind::String ? value->text() : std::string();
}

/** The fitted filters_, patterns_, mean_, std_ and options of a CSP or SPoC. */
template<class Decoder>
Expected<Decoder> read_power_decoder(const std::filesystem::path& path, std::string_view type, std::initializer_list<std::string_view> required)
{
    auto state = read_state(path, type, required);
    if (!state) {
        return std::unexpected(state.error());
    }
    auto filters = decoder_matrix(*state, "filters_");
    auto patterns = decoder_matrix(*state, "patterns_");
    auto mean = decoder_vector(*state, "mean_");
    auto stddev = decoder_vector(*state, "std_");
    if (!filters || !patterns || !mean || !stddev) {
        return std::unexpected(!filters ? filters.error() : (!patterns ? patterns.error() : (!mean ? mean.error() : stddev.error())));
    }
    if (filters->extent(0) == 0 || filters->extent(0) != patterns->extent(0) || filters->extent(1) != patterns->extent(1)) {
        return damaged(std::format("{}: filters_ and patterns_ differ in shape", utf8_from_path(path.filename())));
    }
    const std::string into = text_of(*state, "transform_into");
    if (into != "average_power" && into != "csp_space") {
        return damaged(std::format("{}: transform_into is \"{}\"", utf8_from_path(path.filename()), into));
    }
    const H5ioValue* log = state->find("log");
    const bool useLog = log == nullptr || log->isNone() || log->toBool();
    const auto count = integer_of(*state, "n_components", static_cast<std::int64_t>(filters->extent(0)));
    if (count <= 0 || !std::in_range<int>(count)) {
        return damaged(std::format("{}: invalid component count", utf8_from_path(path.filename())));
    }
    const auto nComponents = static_cast<int>(count);
    const auto mode = into == "csp_space" ? Decoder::TransformMode::CspSpace : Decoder::TransformMode::AveragePower;
    try {
        return Decoder::fromDecomposition(*std::move(filters), *std::move(patterns), *std::move(mean), *std::move(stddev), nComponents, mode, useLog);
    } catch (const std::invalid_argument& error) {
        return damaged(std::format("{}: {}", utf8_from_path(path.filename()), error.what()));
    }
}

H5ioValue int64_array(const std::vector<std::int64_t>& values)
{
    return H5ioValue::array(HDF5Value::fromIntegers(values, {values.size()}));
}

H5ioValue identity_order(std::int64_t n)
{
    std::vector<std::int64_t> order(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = static_cast<std::int64_t>(i);
    }
    return int64_array(order);
}

/** The attributes of a CSP or SPoC, as MNE-Python's __getstate__() gives them for the default parameters. */
template<class Decoder>
H5ioValue power_decoder_state(const Decoder& decoder)
{
    const auto& filters = decoder.allFilters();
    const bool power = decoder.transformMode() == Decoder::TransformMode::AveragePower;
    H5ioValue state = H5ioValue::dict();
    state.insert("cov_method_params", H5ioValue::none());
    state.insert("dec_type", H5ioValue::string("single"));
    state.insert("evals_", H5ioValue::array(HDF5Value::fromFloats(std::vector<double>(filters.extent(0)), {filters.extent(0)})));
    state.insert("filters_", decoder_array(filters));
    state.insert("info", H5ioValue::none());
    // None is MNE-Python's default: the log of the band power, which csp_space requires
    state.insert("log", power && !decoder.usesLog() ? H5ioValue::boolean(false) : H5ioValue::none());
    if (power) {
        state.insert("mean_", decoder_array(decoder.mean()));
        state.insert("std_", decoder_array(decoder.stddev()));
    }
    state.insert("n_components", H5ioValue::integer(static_cast<std::int64_t>(decoder.filters().extent(0))));
    state.insert("n_features_in_", H5ioValue::integer(static_cast<std::int64_t>(filters.extent(1))));
    state.insert("patterns_", decoder_array(decoder.allPatterns()));
    state.insert("rank", H5ioValue::none());
    state.insert("reg", H5ioValue::none());
    state.insert("sorter_", identity_order(static_cast<std::int64_t>(filters.extent(0))));
    state.insert("transform_into", H5ioValue::string(power ? "average_power" : "csp_space"));
    return state;
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

Expected<CSP> mne::read_csp(const std::filesystem::path& path)
{
    return read_power_decoder<CSP>(path, "CSP", {"component_order", "cov_est", "cov_method_params", "info", "log", "n_components", "norm_trace", "rank", "reg", "restr_type", "transform_into"});
}

//=============================================================================================================

Expected<void> mne::write_csp(const std::filesystem::path& path, const CSP& csp)
{
    if (!csp.isFitted()) {
        return std::unexpected(Error(ErrorCode::InvalidArgument, "write_csp: the CSP is not fitted"));
    }
    H5ioValue state = power_decoder_state(csp);
    state.insert("classes_", H5ioValue::array(HDF5Value::fromFloats({0.0, 1.0}, {2})));
    state.insert("component_order", H5ioValue::string("mutual_info"));
    state.insert("cov_est", H5ioValue::string("concat"));
    state.insert("norm_trace", H5ioValue::boolean(false));
    state.insert("restr_type", H5ioValue::string("restricting"));
    return write_h5io(path, state, kTitle);
}

//=============================================================================================================

Expected<SPoC> mne::read_spoc(const std::filesystem::path& path)
{
    return read_power_decoder<SPoC>(path, "SPoC", {"cov_method_params", "info", "log", "n_components", "rank", "reg", "restr_type", "transform_into"});
}

//=============================================================================================================

Expected<void> mne::write_spoc(const std::filesystem::path& path, const SPoC& spoc)
{
    if (!spoc.isFitted()) {
        return std::unexpected(Error(ErrorCode::InvalidArgument, "write_spoc: the SPoC is not fitted"));
    }
    H5ioValue state = power_decoder_state(spoc);
    state.insert("component_order", H5ioValue::string("mutual_info"));
    state.insert("restr_type", H5ioValue::none());
    return write_h5io(path, state, kTitle);
}

//=============================================================================================================

Expected<SSD> mne::read_ssd(const std::filesystem::path& path)
{
    auto state = read_state(path, "SSD", {"cov_method_params", "filt_params_noise", "filt_params_signal", "info", "n_components", "n_fft", "picks", "rank", "reg", "restr_type", "return_filtered", "sort_by_spectral_ratio"});
    if (!state) {
        return std::unexpected(state.error());
    }
    auto filters = decoder_matrix(*state, "filters_");
    auto patterns = decoder_matrix(*state, "patterns_");
    auto eigenvalues = decoder_vector(*state, "evals_");
    auto picks = decoder_vector(*state, "picks_");
    if (!filters || !patterns || !eigenvalues || !picks) {
        return std::unexpected(!filters ? filters.error() : (!patterns ? patterns.error() : (!eigenvalues ? eigenvalues.error() : picks.error())));
    }
    if (filters->extent(0) == 0 || filters->extent(0) != patterns->extent(0) || filters->extent(1) != patterns->extent(1)) {
        return damaged(std::format("{}: filters_ and patterns_ differ in shape", utf8_from_path(path.filename())));
    }
    // MNE-CPP's SSD transforms the channels it is given; MNE-Python's picks first
    bool allChannels = picks->size() == filters->extent(1);
    for (std::size_t i = 0; allChannels && i < picks->size(); ++i) {
        allChannels = (*picks)[i] == static_cast<double>(i);
    }
    if (!allChannels) {
        return std::unexpected(Error(ErrorCode::Unsupported, std::format("read_ssd: {} was fitted on a subset of the channels (picks); pick them before transforming", utf8_from_path(path.filename()))));
    }
    if (const H5ioValue* filtered = state->find("return_filtered"); filtered != nullptr && filtered->toBool()) {
        return std::unexpected(Error(ErrorCode::Unsupported, std::format("read_ssd: {} band-pass filters in transform (return_filtered), which MNE-CPP's SSD does not", utf8_from_path(path.filename()))));
    }
    const auto band = [&state](std::string_view key, std::string_view edge) {
        const H5ioValue* params = state->find(key);
        const H5ioValue* value = params != nullptr ? params->find(edge) : nullptr;
        return value != nullptr && !value->isNone() ? value->toDouble() : std::nan("");
    };
    const H5ioValue* sfreq = state->find("sfreq_");
    const std::array bands{sfreq != nullptr ? sfreq->toDouble() : std::nan(""), band("filt_params_signal", "l_freq"), band("filt_params_signal", "h_freq"), band("filt_params_noise", "l_freq"), band("filt_params_noise", "h_freq")};
    const auto count = integer_of(*state, "n_components", static_cast<std::int64_t>(filters->extent(0)));
    if (!std::in_range<int>(count) || count <= 0) {
        return damaged("read_ssd: invalid component count");
    }
    try {
        return SSD::fromDecomposition(*std::move(filters), *std::move(patterns), *std::move(eigenvalues), static_cast<int>(count), bands);
    } catch (const std::invalid_argument& error) {
        return damaged(error.what());
    }
}

//=============================================================================================================

Expected<void> mne::write_ssd(const std::filesystem::path& path, const SSD& ssd)
{
    if (!ssd.isFitted()) {
        return std::unexpected(Error(ErrorCode::InvalidArgument, "write_ssd: the SSD is not fitted"));
    }
    const auto& filters = ssd.allFilters();
    const auto& bands = ssd.bands();
    if (!(bands[0] > 0.0 && bands[0] < static_cast<double>(std::numeric_limits<std::int64_t>::max()))) {
        return std::unexpected(Error(ErrorCode::InvalidArgument, "write_ssd: missing or invalid sampling frequency"));
    }
    const auto params = [](double low, double high) {
        H5ioValue p = H5ioValue::dict();
        p.insert("l_freq", H5ioValue::real(low));
        p.insert("h_freq", H5ioValue::real(high));
        return p;
    };
    const auto pair = [](double low, double high) {
        H5ioValue t = H5ioValue::tuple();
        t.append(H5ioValue::real(low));
        t.append(H5ioValue::real(high));
        return t;
    };
    H5ioValue state = H5ioValue::dict();
    state.insert("cov_method_params", H5ioValue::none());
    state.insert("dec_type", H5ioValue::string("single"));
    std::vector<double> values(filters.extent(0));
    if (ssd.eigenvalues().size() == values.size()) {
        std::ranges::copy(ssd.eigenvalues().view(), values.begin());
    }
    state.insert("evals_", H5ioValue::array(HDF5Value::fromFloats(std::move(values), {filters.extent(0)})));
    state.insert("filt_params_noise", params(bands[3], bands[4]));
    state.insert("filt_params_signal", params(bands[1], bands[2]));
    state.insert("filters_", decoder_array(filters));
    state.insert("freqs_noise_", pair(bands[3], bands[4]));
    state.insert("freqs_signal_", pair(bands[1], bands[2]));
    state.insert("info", H5ioValue::none());
    state.insert("n_components", H5ioValue::integer(static_cast<std::int64_t>(ssd.filters().extent(0))));
    state.insert("n_fft", H5ioValue::none());
    state.insert("n_fft_", H5ioValue::integer(static_cast<std::int64_t>(bands[0])));
    state.insert("patterns_", decoder_array(ssd.allPatterns()));
    state.insert("picks", H5ioValue::none());
    state.insert("picks_", identity_order(static_cast<std::int64_t>(filters.extent(1))));
    state.insert("rank", H5ioValue::none());
    state.insert("reg", H5ioValue::none());
    state.insert("restr_type", H5ioValue::string("whitening"));
    state.insert("return_filtered", H5ioValue::boolean(false));
    state.insert("sfreq_", H5ioValue::real(bands[0]));
    state.insert("sort_by_spectral_ratio", H5ioValue::boolean(false));
    state.insert("sorter_", identity_order(static_cast<std::int64_t>(filters.extent(0))));
    return write_h5io(path, state, kTitle);
}

//=============================================================================================================

Expected<XdawnTransformer> mne::read_xdawn_transformer(const std::filesystem::path& path)
{
    auto state = read_state(path, "XdawnTransformer", {"cov_method_params", "info", "n_components", "rank", "reg", "restr_type", "signal_cov"});
    if (!state) {
        return std::unexpected(state.error());
    }
    const H5ioValue* filters = state->find("filters_");
    const H5ioValue* patterns = state->find("patterns_");
    if (filters == nullptr || patterns == nullptr || filters->kind() != H5ioKind::Array || patterns->kind() != H5ioKind::Array) {
        return damaged(std::format("{}: no filters_ and patterns_", utf8_from_path(path.filename())));
    }
    const std::vector<std::uint64_t>& shape = filters->array().shape();
    auto f = filters->array().toDoubles();
    auto p = patterns->array().toDoubles();
    if (shape.size() != 3 || patterns->array().shape() != shape || !f || !p) {
        return damaged(std::format("{}: filters_ and patterns_ are not (classes, components, channels) arrays of one shape", utf8_from_path(path.filename())));
    }
    auto classes = decoder_vector(*state, "classes_");
    auto eigenvalues = decoder_matrix(*state, "evals_");
    if (!classes || !eigenvalues) {
        return std::unexpected(!classes ? classes.error() : eigenvalues.error());
    }
    const auto count = integer_of(*state, "n_components", 2);
    if (!shape[0] || !shape[1] || !shape[2] || shape[0] > f->size() / shape[2] / shape[1] ||
        f->size() != shape[0] * shape[1] * shape[2] || p->size() != f->size() ||
        !std::in_range<int>(count) || count <= 0 || std::cmp_greater(count, shape[1]) ||
        !std::in_range<int>(shape[0]) || eigenvalues->extent(0) != shape[0] || eigenvalues->extent(1) != shape[1] ||
        (classes->size() && classes->size() != shape[0])) {
        return damaged(std::format("{}: inconsistent xDAWN classes, components or channels", utf8_from_path(path.filename())));
    }
    const auto nClasses = static_cast<std::size_t>(shape[0]);
    const auto nEvecs = static_cast<std::size_t>(shape[1]);
    const auto nChannels = static_cast<std::size_t>(shape[2]);
    XdawnTransformer out;
    out.nComponents = static_cast<int>(count);
    out.matEigenvalues = *std::move(eigenvalues);
    if (!classes->size()) {
        // Older files may lack classes_. Preserve their original class-index convention.
        *classes = Vector<double>(nClasses);
        for (std::size_t c = 0; c < nClasses; ++c) {
            (*classes)[c] = static_cast<double>(c);
        }
    }
    out.vecClasses = *std::move(classes);
    std::set<int> events;
    for (std::size_t c = 0; c < nClasses; ++c) {
        if (!valid_event_code(out.vecClasses[c]) || !events.insert(static_cast<int>(out.vecClasses[c])).second) {
            return damaged(std::format("{}: expected one unique integer event code per xDAWN class", utf8_from_path(path.filename())));
        }
        Xdawn x;
        x.matFilters = Matrix<double>(nChannels, nEvecs);
        x.matPatterns = Matrix<double>(nChannels, nEvecs);
        x.vecEigenvalues = Vector<double>(nEvecs);
        for (std::size_t e = 0; e < nEvecs; ++e) {
            x.vecEigenvalues[e] = out.matEigenvalues[c, e];
            if (!std::isfinite(x.vecEigenvalues[e])) {
                return damaged(std::format("{}: nonfinite xDAWN eigenvalue", utf8_from_path(path.filename())));
            }
            for (std::size_t ch = 0; ch < nChannels; ++ch) {
                const auto at = (c * nEvecs + e) * nChannels + ch;
                if (!std::isfinite((*f)[at]) || !std::isfinite((*p)[at])) {
                    return damaged(std::format("{}: nonfinite xDAWN filter or pattern", utf8_from_path(path.filename())));
                }
                x.matFilters[ch, e] = (*f)[at];
                x.matPatterns[ch, e] = (*p)[at];
            }
        }
        x.iTargetEvent = static_cast<int>(out.vecClasses[c]);
        x.bValid = true;
        out.classXdawns.push_back(std::move(x));
    }
    return out;
}

//=============================================================================================================

Expected<void> mne::write_xdawn_transformer(const std::filesystem::path& path, const XdawnTransformer& xdawn)
{
    if (xdawn.classXdawns.empty()) {
        return std::unexpected(Error(ErrorCode::InvalidArgument, "write_xdawn_transformer: no classes"));
    }
    const auto nChannels = xdawn.classXdawns.front().matFilters.extent(0);
    const auto nEvecs = xdawn.classXdawns.front().matFilters.extent(1);
    const auto nClasses = xdawn.classXdawns.size();
    if (!nChannels || xdawn.nComponents <= 0 || std::cmp_greater(xdawn.nComponents, nEvecs) ||
        (xdawn.vecClasses.size() && xdawn.vecClasses.size() != nClasses) ||
        (xdawn.matEigenvalues.size() && (xdawn.matEigenvalues.extent(0) != nClasses || xdawn.matEigenvalues.extent(1) != nEvecs))) {
        return std::unexpected(Error(ErrorCode::InvalidArgument, "write_xdawn_transformer: inconsistent class or component count"));
    }
    Vector<double> classes(nClasses);
    Matrix<double> eigenvalues(nClasses, nEvecs);
    std::set<int> events;
    std::vector<double> filters;
    std::vector<double> patterns;
    std::vector<std::int64_t> sorter;
    for (std::size_t c = 0; c < nClasses; ++c) {
        const auto& x = xdawn.classXdawns[c];
        if (!x.bValid || x.matFilters.extent(0) != nChannels || x.matFilters.extent(1) != nEvecs ||
            x.matFilters.view().extents() != x.matPatterns.view().extents() ||
            (x.vecEigenvalues.size() && x.vecEigenvalues.size() != nEvecs)) {
            return std::unexpected(Error(ErrorCode::InvalidArgument, "write_xdawn_transformer: expected fitted classes with matching channels and components"));
        }
        classes[c] = xdawn.vecClasses.size() ? xdawn.vecClasses[c] : x.iTargetEvent;
        if (!valid_event_code(classes[c]) || classes[c] != x.iTargetEvent || !events.insert(x.iTargetEvent).second) {
            return std::unexpected(Error(ErrorCode::InvalidArgument, "write_xdawn_transformer: use unique event codes in class order"));
        }
        for (std::size_t e = 0; e < nEvecs; ++e) {
            sorter.push_back(static_cast<std::int64_t>(e));
            eigenvalues[c, e] = xdawn.matEigenvalues.size() ? xdawn.matEigenvalues[c, e] : (x.vecEigenvalues.size() ? x.vecEigenvalues[e] : 0.);
            if (!std::isfinite(eigenvalues[c, e])) {
                return std::unexpected(Error(ErrorCode::InvalidArgument, "write_xdawn_transformer: nonfinite eigenvalue"));
            }
            for (std::size_t ch = 0; ch < nChannels; ++ch) {
                if (!std::isfinite(x.matFilters[ch, e]) || !std::isfinite(x.matPatterns[ch, e])) {
                    return std::unexpected(Error(ErrorCode::InvalidArgument, "write_xdawn_transformer: nonfinite filter or pattern"));
                }
                filters.push_back(x.matFilters[ch, e]);
                patterns.push_back(x.matPatterns[ch, e]);
            }
        }
    }
    const std::vector<std::uint64_t> shape = {nClasses, nEvecs, nChannels};
    H5ioValue state = H5ioValue::dict();
    state.insert("classes_", decoder_array(classes));
    state.insert("cov_method_params", H5ioValue::none());
    state.insert("dec_type", H5ioValue::string("multi"));
    state.insert("evals_", decoder_array(eigenvalues));
    state.insert("filters_", H5ioValue::array(HDF5Value::fromFloats(std::move(filters), shape)));
    state.insert("info", H5ioValue::none());
    state.insert("n_components", H5ioValue::integer(xdawn.nComponents));
    state.insert("n_features_in_", H5ioValue::integer(static_cast<std::int64_t>(nChannels)));
    state.insert("patterns_", H5ioValue::array(HDF5Value::fromFloats(std::move(patterns), shape)));
    state.insert("rank", H5ioValue::string("full"));
    state.insert("reg", H5ioValue::none());
    state.insert("restr_type", H5ioValue::none());
    state.insert("signal_cov", H5ioValue::none());
    state.insert("sorter_", H5ioValue::array(HDF5Value::fromIntegers(std::move(sorter), {shape[0], shape[1]})));
    return write_h5io(path, state, kTitle);
}
