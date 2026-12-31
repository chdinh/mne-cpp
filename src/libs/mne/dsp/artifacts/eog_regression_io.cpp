//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     eog_regression_io.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Definition of read_eog_regression() and write_eog_regression(), after MNE-Python 1.13
 *           (mne/preprocessing/_regress.py: EOGRegression.save, read_eog_regression, apply).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "eog_regression_io.h"

#include <mne/base/string_utils.h>
#include <mne/core/info.h>
#include <mne/io/hdf5/h5io.h>
#include <mne/io/hdf5/h5io_info.h>
#include <mne/io/hdf5/hdf5_value.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <vector>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

std::unexpected<Error> damaged(const std::filesystem::path& path, std::string_view what)
{
    return std::unexpected(Error(ErrorCode::Format, std::format("{}: {}", utf8_from_path(path.filename()), what)));
}

/**
 * The channels picks select from @p info, as MNE-Python's _picks_to_idx(info, picks, none, exclude): None is
 * @p none, a str a channel type or name, a list of them, or channel indices; exclude "bads" or channel names.
 */
Expected<StringList> picked_names(const Info& info, const H5ioValue* picks, std::string_view none, const H5ioValue* exclude)
{
    const bool excludeBads = exclude == nullptr || (exclude->kind() == H5ioKind::String && exclude->text() == "bads");
    StringList excluded;
    if (exclude != nullptr && (exclude->kind() == H5ioKind::List || exclude->kind() == H5ioKind::Tuple)) {
        for (const H5ioValue& name : exclude->elements()) {
            excluded.push_back(name.text());
        }
    }
    StringList names;
    if (picks != nullptr && picks->kind() == H5ioKind::Array && picks->array().kind() != HDF5ValueKind::String) {
        auto indices = picks->array().toDoubles();
        if (!indices || picks->array().shape().size() != 1) {
            return std::unexpected(Error(ErrorCode::Format, "expected a vector of channel indices"));
        }
        for (const double index : *indices) {
            if (!std::isfinite(index) || index < 0 || index >= static_cast<double>(info.ch_names.size()) || std::trunc(index) != index) {
                return std::unexpected(Error(ErrorCode::Format, "a pick is not a channel index"));
            }
            names.push_back(info.ch_names[static_cast<std::size_t>(index)]);
        }
        return names;
    }
    StringList requested;
    if (picks == nullptr || picks->isNone()) {
        requested.emplace_back(none);
    } else if (picks->kind() == H5ioKind::String) {
        requested.push_back(picks->text());
    } else if (picks->kind() == H5ioKind::Array) {
        requested = picks->array().strings();
    } else {
        for (const H5ioValue& pick : picks->elements()) {
            requested.push_back(pick.text());
        }
    }
    auto indices = info.pick(requested, excludeBads);
    if (!indices) {
        return std::unexpected(indices.error());
    }
    for (const int i : *indices) {
        const std::string& name = info.ch_names[static_cast<std::size_t>(i)];
        if (std::find(excluded.begin(), excluded.end(), name) == excluded.end()) {
            names.push_back(name);
        }
    }
    return names;
}

H5ioValue names_value(const StringList& names)
{
    H5ioValue list = H5ioValue::list();
    for (const std::string& name : names) {
        list.append(H5ioValue::string(name));
    }
    return list;
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

Expected<EOGRegression> mne::read_eog_regression(const std::filesystem::path& path)
{
    auto state = read_h5io(path, "h5io");
    if (!state) {
        return std::unexpected(state.error());
    }
    const H5ioValue* coef = state->kind() == H5ioKind::Dict ? state->find("coef_") : nullptr;
    const H5ioValue* infoValue = state->kind() == H5ioKind::Dict ? state->find("info_") : nullptr;
    if (coef == nullptr || infoValue == nullptr || coef->kind() != H5ioKind::Array || infoValue->kind() != H5ioKind::Dict) {
        return damaged(path, "it is not a fitted EOG regression (coef_ and info_)");
    }
    auto coefficients = coef->array().toDoubles();
    auto info = info_from_h5io(*infoValue);
    if (!coefficients || !info) {
        return std::unexpected(!coefficients ? coefficients.error() : info.error());
    }
    const H5ioValue* exclude = state->find("exclude");
    auto targets = picked_names(*info, state->find("picks"), "data", exclude);
    const H5ioValue* artifact = state->find("picks_artifact");
    auto eog = picked_names(*info, artifact, "eog", nullptr);
    if (!targets || !eog) {
        return damaged(path, std::format("its picks do not select channels of info_: {}", !targets ? targets.error().what() : eog.error().what()));
    }
    const auto& shape = coef->array().shape();
    if (shape.size() != 2 || targets->empty() || eog->empty() || shape[0] != targets->size() || shape[1] != eog->size() ||
        shape[0] > coefficients->size() / shape[1] || shape[0] * shape[1] != coefficients->size()) {
        return damaged(path, std::format("expected coef_ with {} data channels and {} artifact channels", targets->size(), eog->size()));
    }
    Matrix<double> beta(targets->size(), eog->size());
    for (std::size_t row = 0; row < beta.extent(0); ++row) {
        for (std::size_t col = 0; col < beta.extent(1); ++col) {
            beta[row, col] = (*coefficients)[row * beta.extent(1) + col];
        }
    }
    auto regression = EOGRegression::fromCoefficients(std::move(beta), *std::move(targets), *std::move(eog), std::make_shared<const Info>(*std::move(info)));
    if (!regression.isFitted()) {
        return damaged(path, "invalid, overlapping or ambiguous EOG regression channels or coefficients");
    }
    return regression;
}

//=============================================================================================================

Expected<void> mne::write_eog_regression(const std::filesystem::path& path, const EOGRegression& regression)
{
    if (!regression.isFitted() || regression.info() == nullptr) {
        return std::unexpected(Error(ErrorCode::InvalidArgument, "the EOG regression is not fitted or has no info"));
    }
    H5ioValue state = H5ioValue::dict();
    const auto& beta = regression.coefficients();
    std::vector<double> coefficients;
    coefficients.reserve(beta.size());
    for (std::size_t row = 0; row < beta.extent(0); ++row) {
        for (std::size_t col = 0; col < beta.extent(1); ++col) {
            coefficients.push_back(beta[row, col]);
        }
    }
    state.insert("coef_", H5ioValue::array(HDF5Value::fromFloats(std::move(coefficients), {beta.extent(0), beta.extent(1)})));
    state.insert("exclude", H5ioValue::string("bads"));
    state.insert("info_", h5io_from_info(*regression.info()));
    state.insert("picks", names_value(regression.targetNames()));
    state.insert("picks_artifact", names_value(regression.eogNames()));
    state.insert("proj", H5ioValue::boolean(true));
    return write_h5io(path, state, "h5io");
}
