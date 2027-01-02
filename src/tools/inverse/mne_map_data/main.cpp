//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     2004
 * @brief    Map evoked data between sensor arrays via forward/inverse operators.
 *
 *           Applies the inverse operator to source-localize the input evoked data,
 *           then multiplies by the forward solution (with target sensor geometry) to
 *           project back to a different sensor array.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/fwd/fwd.h>
#include <mne/inv/inv.h>
#include <mne/io/io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Dense>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <filesystem>
#include <memory>
#include <utility>
#include <format>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Map evoked data between sensor arrays via forward/inverse.\n\n"
                             "Source-localizes the input evoked data using the inverse operator,\n"
                             "then projects the source estimate through the forward solution\n"
                             "(with target sensor geometry) to produce mapped evoked data.");
    parser.add_help_option();
    parser.add_version_option();

    parser.add_option({{"from"}, "Source evoked FIFF file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"to"}, "Target measurement info FIFF file (for target sensor layout).", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"fwd"}, "Forward solution FIFF file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"inv"}, "Inverse operator FIFF file (optional; computed from fwd if omitted).", "file", {}, CommandLineValueInfo::input_file()});
    parser.add_option({{"out"}, "Output evoked FIFF file.", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_option({{"snr"}, "SNR for regularization (default 3.0).", "value", "3.0", CommandLineValueInfo::number(0)});

    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"inverse", JSONObject{{"type", "string"}}},
                                                  {"snr", JSONObject{{"type", "number"}}},
                                                  {"sfreq_hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}, {"exclusiveMinimum", 0}}},
                                                  {"sets", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "integer"}}}}},
                                                  {"nave", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "integer"}}}}},
                                                  {"sources", JSONObject{{"type", "integer"}}},
                                                  {"input_channels", JSONObject{{"type", "integer"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"file", "inverse", "snr", "sfreq_hz", "sets", "samples", "nave", "sources", "input_channels", "channels"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_map_data", PROGRAM_VERSION);

    const std::string fromFile = parser.value("from");
    const std::string toFile = parser.value("to");
    const std::string fwdFile = parser.value("fwd");
    const std::string invFile = parser.value("inv");
    const std::string outFile = parser.value("out");
    float snr = static_cast<float>(to_double(parser.value("snr")).value_or(0.0));

    if (fromFile.empty() || toFile.empty() || fwdFile.empty() || outFile.empty()) {
        return parser.fail("usage", "--from, --to, --fwd, and --out are required.");
    }

    if (!std::isfinite(snr) || snr <= 0)
        return parser.fail("usage", "Use a finite positive --snr.");
    const float lambda2 = 1.0f / (snr * snr);
    if (!std::isfinite(lambda2) || lambda2 <= 0)
        return parser.fail("usage", "Choose a less extreme --snr for finite regularization.");
    std::error_code ec;
    for (const auto& file : {fromFile, toFile, fwdFile, invFile})
        if (!file.empty() && std::filesystem::equivalent(path_from_utf8(file), path_from_utf8(outFile), ec))
            return parser.fail("usage", "Choose --out separately to preserve all input files.");

    // 1. Load source evoked data
    Log::info("Loading source evoked: {}", fromFile);
    auto read = read_evokeds(path_from_utf8(fromFile));
    if (!read) {
        return parser.fail(read.error());
    }
    EvokedSet& srcEvokedSet = *read;
    if (srcEvokedSet.evoked.empty()) {
        return parser.fail("format", std::format("No evoked data sets found in: {}", fromFile));
    }
    Log::info("  {} evoked set(s), {} channels", static_cast<long long>(srcEvokedSet.evoked.size()), srcEvokedSet.info.nchan);

    // 2. Load target measurement info
    Log::info("Loading target info: {}", toFile);
    FIFFStream toStream(path_from_utf8(toFile));
    if (!toStream.open()) {
        return parser.fail("io", std::format("Cannot open target file: {}", toFile));
    }
    Info targetInfo;
    std::shared_ptr<FIFFDirNode> targetNode;
    if (!toStream.read_meas_info(toStream.dirtree(), targetInfo, targetNode)) {
        return parser.fail("format", std::format("Cannot read target measurement info: {}", toFile));
    }
    toStream.close();
    Log::info("  {} channels in target", targetInfo.nchan);

    // 3. Load forward solution
    Log::info("Loading forward solution: {}", fwdFile);
    auto fwdRead = Forward::read(path_from_utf8(fwdFile));
    if (!fwdRead) {
        return parser.fail(fwdRead.error());
    }
    Forward& fwd = *fwdRead;
    Log::info("  {} sources, {} channels", fwd.nsource, fwd.nchan);

    if (fwd.nsource <= 0 || fwd.nchan <= 0 || fwd.isFixedOrient() || static_cast<Eigen::Index>(fwd.sol.data.extent(1)) != 3 * static_cast<Index>(fwd.nsource) ||
        static_cast<Eigen::Index>(fwd.sol.data.extent(0)) != fwd.nchan || std::ssize(fwd.sol.row_names) != fwd.nchan || !Eigen::Map<const Eigen::MatrixXd>(fwd.sol.data.data_handle(), static_cast<Eigen::Index>(fwd.sol.data.extent(0)), static_cast<Eigen::Index>(fwd.sol.data.extent(1))).allFinite())
        return parser.fail("format", "Expected a finite three-component forward matrix with named channels.");
    if (!std::isfinite(srcEvokedSet.info.sfreq) || srcEvokedSet.info.sfreq <= 0)
        return parser.fail("format", "The source sampling frequency must be positive and finite.");

    // 4. Load or compute inverse operator
    InverseOperator invOp;
    if (!invFile.empty()) {
        Log::info("Loading inverse operator: {}", invFile);
        auto invRead = InverseOperator::read(path_from_utf8(invFile));
        if (!invRead) {
            return parser.fail(invRead.error());
        }
        invOp = std::move(*invRead);
    } else {
        Log::info("Computing inverse operator from forward solution...");

        // An identity noise covariance still needs matching input channels.
        bool overlap = false;
        for (const auto& name : fwd.sol.row_names)
            if (mne::has_channel(srcEvokedSet.info.ch_names, name) && !mne::has_channel(srcEvokedSet.info.bads, name))
                overlap = true;
        if (!overlap)
            return parser.fail("format", "There are no usable channels in common. Supply --inv for a different source array.");
        Covariance noiseCov;
        noiseCov.kind = FIFFV_MNE_NOISE_COV;
        noiseCov.dim = srcEvokedSet.info.nchan;
        noiseCov.names = srcEvokedSet.info.ch_names;
        {
            const Eigen::MatrixXd value = MatrixXd::Identity(noiseCov.dim, noiseCov.dim);
            noiseCov.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
        }
        noiseCov.nfree = 1;

        invOp = InverseOperator::make_inverse_operator(
            srcEvokedSet.info, fwd, noiseCov);
    }

    // 5. The same row number can refer to a different anatomical location in another source space.
    if (invOp.nsource != fwd.nsource || invOp.src.size() != fwd.src.size() || invOp.coord_frame != fwd.coord_frame)
        return parser.fail("format", std::format("The forward solution must use the {} sources of the inverse operator in the same frame.", invOp.nsource));
    int sourceCount = 0;
    for (int h = 0; h < fwd.src.size(); ++h) {
        const auto& from = invOp.src[h];
        const auto& to = fwd.src[h];
        if (from.type != to.type || from.vertno != to.vertno || from.coord_frame != to.coord_frame ||
            (from.type == FIFFV_MNE_SPACE_SURFACE && from.id != to.id))
            return parser.fail("format", "The forward and inverse source spaces differ in type, hemisphere, frame or vertex order.");
        for (const auto vertex : from.vertno) {
            const int v = vertex.value();
            if (v < 0 || v >= from.rr.rows() || v >= to.rr.rows() || !from.rr.row(v).allFinite() || !to.rr.row(v).allFinite() ||
                (from.rr.row(v) - to.rr.row(v)).norm() > 1e-6f)
                return parser.fail("format", std::format("Forward and inverse positions differ at vertex {} of space {}.", v, h));
            ++sourceCount;
        }
    }
    const MatrixXf& sourceNn = invOp.source_nn;
    if (sourceCount != fwd.nsource || invOp.noise_cov.names.empty() || !sourceNn.allFinite() || sourceNn.cols() != 3 ||
        (sourceNn.rows() != fwd.nsource && sourceNn.rows() != 3 * static_cast<Index>(fwd.nsource)))
        return parser.fail("format", "Invalid inverse dimensions, channel names or source orientations.");
    MinimumNorm minimumNorm(invOp, lambda2, "MNE");
    const Index nComp = sourceNn.rows() / invOp.nsource;
    int preparedNave = 0;

    // The forward solution's channels, in its order, from the target measurement info
    std::vector<int> targetSel(static_cast<Index>(fwd.sol.row_names.size()));
    for (int c = 0; c < std::ssize(targetSel); ++c) {
        targetSel[c] = mne::channel_index(targetInfo.ch_names, fwd.sol.row_names[static_cast<std::size_t>(c)]);
        if (targetSel[c] < 0) {
            return parser.fail("format", std::format("The target measurement info has no channel {} of the forward solution.", fwd.sol.row_names[static_cast<std::size_t>(c)]));
        }
    }
    // The target contributes geometry and calibration only. Mapping does not change the clock or filters.
    Info outInfo = targetInfo.pick_info(targetSel);
    outInfo.sfreq = srcEvokedSet.info.sfreq;
    outInfo.highpass = srcEvokedSet.info.highpass;
    outInfo.lowpass = srcEvokedSet.info.lowpass;
    outInfo.projs.clear();
    JSONArray samples, averages;

    // 6. For each evoked set: the MNE estimate of the source moments, projected through the forward solution
    const Eigen::Map<const Eigen::MatrixXd> G(fwd.sol.data.data_handle(), static_cast<Eigen::Index>(fwd.sol.data.extent(0)), static_cast<Eigen::Index>(fwd.sol.data.extent(1))); // nchan_fwd x (nsource * 3), source moments in x, y, z

    EvokedSet outEvokedSet;
    outEvokedSet.info = outInfo;

    for (int i = 0; i < std::ssize(srcEvokedSet.evoked); ++i) {
        const Evoked& srcEvoked = srcEvokedSet.evoked[i];
        if (srcEvoked.nave <= 0 || srcEvoked.info.sfreq != outInfo.sfreq || !Eigen::Map<const Eigen::MatrixXd>(srcEvoked.data.data_handle(), static_cast<Eigen::Index>(srcEvoked.data.extent(0)), static_cast<Eigen::Index>(srcEvoked.data.extent(1))).allFinite() || static_cast<Eigen::Index>(srcEvoked.data.extent(1)) < 1)
            return parser.fail("format", std::format("Set {} needs finite samples, a positive nave and the source sampling frequency.", i + 1));
        if (preparedNave != srcEvoked.nave) {
            minimumNorm.doInverseSetup(srcEvoked.nave, false);
            preparedNave = srcEvoked.nave;
        }
        const MatrixXd& kernel = minimumNorm.getKernel();
        if (kernel.rows() != sourceNn.rows() || kernel.cols() != std::ssize(invOp.noise_cov.names) || !kernel.allFinite())
            return parser.fail("computation", "Failed to assemble the inverse kernel. Check source orientations and covariance channels.");
        // pick_channels retains file order. The kernel requires the exact inverse channel order.
        MatrixXd picked(kernel.cols(), static_cast<Eigen::Index>(srcEvoked.data.extent(1)));
        for (Index row = 0; row < kernel.cols(); ++row) {
            const auto& name = invOp.noise_cov.names[static_cast<std::size_t>(row)];
            const auto channel = mne::channel_index(srcEvoked.info.ch_names, name);
            if (channel < 0 || channel >= static_cast<Eigen::Index>(srcEvoked.data.extent(0)))
                return parser.fail("format", std::format("Missing {} among the inverse-operator channels in set {}.", name, i + 1));
            picked.row(row) = Eigen::Map<const Eigen::MatrixXd>(srcEvoked.data.data_handle(), static_cast<Eigen::Index>(srcEvoked.data.extent(0)), static_cast<Eigen::Index>(srcEvoked.data.extent(1))).row(channel);
        }
        samples += static_cast<int>(picked.cols());
        averages += preparedNave;

        // Rotate the components of each source from the orientations of the inverse operator to x, y, z
        const MatrixXd components = kernel * picked;
        MatrixXd moments = MatrixXd::Zero(3 * invOp.nsource, components.cols());
        for (Index row = 0; row < components.rows(); ++row) {
            const Index source = row / nComp;
            for (int axis = 0; axis < 3; ++axis)
                moments.row(3 * source + axis) += static_cast<double>(sourceNn(row, axis)) * components.row(row);
        }
        MatrixXd mappedData = G * moments; // nchan_fwd x ntimes

        Evoked outEvoked;
        outEvoked.setInfo(outInfo, false);
        outEvoked.nave = srcEvoked.nave;
        outEvoked.aspect_kind = srcEvoked.aspect_kind;
        outEvoked.first = srcEvoked.first;
        outEvoked.last = srcEvoked.last;
        outEvoked.comment = srcEvoked.comment;
        outEvoked.times = srcEvoked.times;
        if (!mappedData.allFinite())
            return parser.fail("computation", std::format("Mapping set {} produced nonfinite values.", i + 1));
        outEvoked.baseline = srcEvoked.baseline;
        {
            const Eigen::MatrixXd value = std::move(mappedData);
            outEvoked.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
        }

        outEvokedSet.evoked.push_back(std::move(outEvoked));

        Log::info("  Mapped set {}/{} ({}): {} sources, {} time points", i + 1, static_cast<long long>(srcEvokedSet.evoked.size()), srcEvoked.comment, invOp.nsource, static_cast<long long>(picked.cols()));
    }

    // 7. Write output
    Log::info("Writing output: {}", outFile);
    if (!write_evokeds(path_from_utf8(outFile), outEvokedSet)) {
        return parser.fail("io", std::format("Cannot write output evoked: {}", outFile));
    }

    Log::info("Done. Mapped {} evoked set(s).", static_cast<long long>(outEvokedSet.evoked.size()));
    parser.print_result(JSONObject{{"file", outFile},
                                   {"inverse", invFile.empty() ? "identity_noise" : "file"},
                                   {"snr", snr},
                                   {"sfreq_hz", outInfo.sfreq},
                                   {"sets", static_cast<int>(outEvokedSet.evoked.size())},
                                   {"samples", samples},
                                   {"nave", averages},
                                   {"sources", fwd.nsource},
                                   {"input_channels", static_cast<int>(invOp.noise_cov.names.size())},
                                   {"channels", outInfo.nchan}});
    return 0;
}
