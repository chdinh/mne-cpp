//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_decoder_io_python.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests read_csp, read_spoc, read_ssd, read_xdawn_transformer and their writers against MNE-Python 1.13.2.
 *
 * The expected values were generated with MNE-Python 1.13.2 (data/make_decoder_oracle.py, decoder_oracle.json):
 * the decoders fitted as MNE-Python's save/read tests do and saved by MNE-Python, their fitted attributes and
 * MNE-Python's transform of test data. The files MNE-CPP writes were read back by MNE-Python
 * (make_decoder_oracle.py --verify, mnecpp_written_oracle.json).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/byte_stream.h>
#include <mne/base/json.h>
#include <mne/base/temporary_directory.h>
#include <mne/dsp/decoder_io.h>
#include <mne/dsp/xdawn.h>
#include <mne/ml/decoding/csp.h>
#include <mne/ml/decoding/spoc.h>
#include <mne/ml/decoding/ssd.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <exception>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================

namespace
{

const std::filesystem::path kData = DECODER_TEST_DATA_DIR;

/** Transforms agree with MNE-Python's to this fraction of their largest value (numpy and Eigen sum differently). */
constexpr double kTolerance = 1e-12;

JSONDocument load(const char* name)
{
    return JSONDocument::from_json(read_text_file(kData / name).value_or(std::string()));
}

std::vector<double> values_of(const JSONValue& array)
{
    std::vector<double> out;
    for (const JSONValue& v : array.to_object()["data"].to_array()) {
        out.push_back(v.to_double());
    }
    return out;
}

std::vector<std::int64_t> shape_of(const JSONValue& array)
{
    std::vector<std::int64_t> out;
    for (const JSONValue& v : array.to_object()["shape"].to_array()) {
        out.push_back(v.to_integer());
    }
    return out;
}

/** A rows x cols matrix from the C-order data of an oracle array. */
Eigen::MatrixXd matrix_of(const JSONValue& array)
{
    const std::vector<double> v = values_of(array);
    const std::vector<std::int64_t> s = shape_of(array);
    const Eigen::Index rows = s.front();
    const Eigen::Index cols = s.size() > 1 ? static_cast<Eigen::Index>(v.size()) / rows : 1;
    Eigen::MatrixXd m(rows, cols);
    for (Eigen::Index r = 0; r < rows; ++r) {
        for (Eigen::Index c = 0; c < cols; ++c) {
            m(r, c) = v[static_cast<std::size_t>(r * cols + c)];
        }
    }
    return m;
}

/** The epochs (n_channels x n_times each) of an oracle array of shape (n_epochs, n_channels, n_times). */
std::vector<Eigen::MatrixXd> epochs_of(const JSONValue& array)
{
    const std::vector<double> v = values_of(array);
    const std::vector<std::int64_t> s = shape_of(array);
    std::vector<Eigen::MatrixXd> out;
    for (std::int64_t e = 0; e < s[0]; ++e) {
        Eigen::MatrixXd m(s[1], s[2]);
        for (std::int64_t r = 0; r < s[1]; ++r) {
            for (std::int64_t c = 0; c < s[2]; ++c) {
                m(r, c) = v[static_cast<std::size_t>((e * s[1] + r) * s[2] + c)];
            }
        }
        out.push_back(std::move(m));
    }
    return out;
}

/** Whether two matrices are bit for bit equal. */
bool identical(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b, double tolerance = 0.0)
{
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        return false;
    }
    if (tolerance > 0.0) {
        // Relative to the largest magnitude, for values a fit computed on this platform
        const double scale = std::max(a.cwiseAbs().maxCoeff(), b.cwiseAbs().maxCoeff());
        return a.size() == 0 || (a - b).cwiseAbs().maxCoeff() <= tolerance * scale;
    }
    for (Eigen::Index i = 0; i < a.size(); ++i) {
        if (std::bit_cast<std::uint64_t>(a.data()[i]) != std::bit_cast<std::uint64_t>(b.data()[i])) {
            return false;
        }
    }
    return true;
}

/** The largest relative error of the transforms checked so far, reported at the end. */
double g_largestError = 0.0;

/** The largest difference relative to the largest value, or infinity if the element counts differ. */
double relative_error(const std::vector<double>& got, const std::vector<double>& expected)
{
    if (got.size() != expected.size() || expected.empty()) {
        return INFINITY;
    }
    double scale = 0.0;
    double error = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        scale = std::max(scale, std::abs(expected[i]));
        error = std::max(error, std::abs(got[i] - expected[i]));
    }
    error /= std::max(scale, 1e-300);
    g_largestError = std::max(g_largestError, error);
    return error;
}

/** The elements of a matrix in C order. */
std::vector<double> c_order(const Eigen::MatrixXd& m)
{
    std::vector<double> out;
    for (Eigen::Index r = 0; r < m.rows(); ++r) {
        for (Eigen::Index c = 0; c < m.cols(); ++c) {
            out.push_back(m(r, c));
        }
    }
    return out;
}

/** The C-order elements of a stack of per-epoch results. */
template<class F>
std::vector<double> per_epoch(const std::vector<Eigen::MatrixXd>& epochs, F f)
{
    std::vector<double> out;
    for (const Eigen::MatrixXd& epoch : epochs) {
        const std::vector<double> part = c_order(f(epoch));
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

/** Compare a native channel matrix with its C-order oracle without a storage conversion. */
bool identical(MatrixView<const double> actual, const JSONValue& oracle, double tolerance)
{
    const auto shape = shape_of(oracle);
    const auto expected = values_of(oracle);
    if ((shape.size() != 2 && shape.size() != 1) || !std::cmp_equal(actual.extent(0), shape[0]) || !std::cmp_equal(actual.extent(1), shape.size() == 1 ? 1 : shape[1]) || expected.size() != actual.size()) {
        return false;
    }
    double largest = 0.0, difference = 0.0;
    for (std::size_t row = 0; row < actual.extent(0); ++row) {
        for (std::size_t col = 0; col < actual.extent(1); ++col) {
            const auto x = actual[row, col];
            const auto y = expected[row * actual.extent(1) + col];
            if (!std::isfinite(x) || !std::isfinite(y) || (tolerance == 0.0 && std::bit_cast<std::uint64_t>(x) != std::bit_cast<std::uint64_t>(y))) {
                return false;
            }
            largest = std::max({largest, std::abs(x), std::abs(y)});
            difference = std::max(difference, std::abs(x - y));
        }
    }
    return difference <= tolerance * largest;
}

bool identical(VectorView<const double> actual, const JSONValue& oracle, double tolerance)
{
    return identical(MatrixView<const double>(actual.data(), actual.size(), 1), oracle, tolerance);
}

std::vector<Matrix<double>> power_epochs(const JSONValue& array)
{
    const auto values = values_of(array);
    const auto shape = shape_of(array);
    std::vector<Matrix<double>> result;
    std::size_t offset = 0;
    for (std::int64_t trial = 0; trial < shape[0]; ++trial) {
        auto& epoch = result.emplace_back(shape[1], shape[2]);
        for (std::size_t row = 0; row < epoch.extent(0); ++row) {
            for (std::size_t col = 0; col < epoch.extent(1); ++col) {
                epoch[row, col] = values.at(offset++);
            }
        }
    }
    return result;
}

std::vector<double> c_order(const Matrix<double>& matrix)
{
    std::vector<double> result;
    for (std::size_t row = 0; row < matrix.extent(0); ++row) {
        for (std::size_t col = 0; col < matrix.extent(1); ++col) {
            result.push_back(matrix[row, col]);
        }
    }
    return result;
}

/** The checks of a CSP or SPoC against what MNE-Python fitted, saved or read; empty if it agrees. */
template<class Decoder>
std::string check_power_decoder(const Decoder& decoder, const JSONObject& o, const std::vector<Matrix<double>>& epochs, double tolerance = 0.0)
{
    if (!identical(decoder.allFilters(), o["filters_"], tolerance) || !identical(decoder.allPatterns(), o["patterns_"], tolerance)) {
        return "filters_ or patterns_ differ";
    }
    if (!std::cmp_equal(decoder.filters().extent(0), o["n_components"].to_integer())) {
        return "n_components differs";
    }
    if (decoder.transformMode() == Decoder::TransformMode::AveragePower) {
        if (!identical(decoder.mean(), o["mean_"], tolerance) || !identical(decoder.stddev(), o["std_"], tolerance)) {
            return "mean_ or std_ differ";
        }
    }
    const double error = relative_error(c_order(decoder.transform(epochs)), values_of(o["transform"]));
    return error <= kTolerance ? std::string() : std::format("transform differs by {:.3g}", error);
}

std::string check_ssd(const SSD& ssd, const JSONObject& o, const std::vector<Eigen::MatrixXd>& epochs, double tolerance = 0.0)
{
    if (!identical(ssd.allFilters(), o["filters_"], tolerance) || !identical(ssd.allPatterns(), o["patterns_"], tolerance)) {
        return "filters_ or patterns_ differ";
    }
    if (!std::cmp_equal(ssd.filters().extent(0), o["n_components"].to_integer())) {
        return "n_components differs";
    }
    const auto compare = [&](bool apply) {
        std::vector<double> output;
        for (const auto& epoch : epochs) {
            const MatrixView<const double> samples(epoch.data(), static_cast<std::size_t>(epoch.rows()), static_cast<std::size_t>(epoch.cols()));
            const auto result = apply ? ssd.apply(samples) : ssd.transform(samples);
            for (std::size_t row = 0; row < result.extent(0); ++row) {
                for (std::size_t t = 0; t < result.extent(1); ++t) {
                    output.push_back(result[row, t]);
                }
            }
        }
        return relative_error(output, values_of(o[apply ? "apply" : "transform"]));
    };
    double error = compare(false);
    if (o.contains("apply")) {
        error = std::max(error, compare(true));
    }
    return error <= kTolerance ? std::string() : std::format("transform or apply differs by {:.3g}", error);
}

std::string check_xdawn(const XdawnTransformer& xdawn, const JSONObject& o, const std::vector<Eigen::MatrixXd>& epochs)
{
    // filters_ and patterns_ are (classes, components, channels); each class's Xdawn holds one per column
    const std::vector<double> f = values_of(o["filters_"]);
    const std::vector<double> p = values_of(o["patterns_"]);
    const std::vector<std::int64_t> s = shape_of(o["filters_"]);
    if (static_cast<std::int64_t>(xdawn.classXdawns.size()) != s[0] || xdawn.nComponents != o["n_components"].to_integer()) {
        return "classes or n_components differ";
    }
    for (std::int64_t c = 0; c < s[0]; ++c) {
        const Xdawn& x = xdawn.classXdawns[static_cast<std::size_t>(c)];
        Eigen::MatrixXd filters(s[2], s[1]);
        Eigen::MatrixXd patterns(s[2], s[1]);
        for (std::int64_t e = 0; e < s[1]; ++e) {
            for (std::int64_t ch = 0; ch < s[2]; ++ch) {
                filters(ch, e) = f[static_cast<std::size_t>((c * s[1] + e) * s[2] + ch)];
                patterns(ch, e) = p[static_cast<std::size_t>((c * s[1] + e) * s[2] + ch)];
            }
        }
        if (!identical(x.matFilters, filters) || !identical(x.matPatterns, patterns)) {
            return std::format("filters_ or patterns_ of class {} differ", c);
        }
    }
    if (!identical(xdawn.matEigenvalues, matrix_of(o["evals_"]))) {
        return "evals_ differ";
    }
    const double error = relative_error(per_epoch(epochs, [&xdawn](const Eigen::MatrixXd& e) { return xdawn.transform(e); }), values_of(o["transform"]));
    return error <= kTolerance ? std::string() : std::format("transform differs by {:.3g}", error);
}

/** The decoders MNE-CPP writes: fitted by MNE-CPP, and those it read from MNE-Python written back. */
struct Written
{
    CSP csp;
    SPoC spoc;
    SSD ssd;
    CSP cspRoundTrip;
    SPoC spocRoundTrip;
    SSD ssdRoundTrip;
    XdawnTransformer xdawnRoundTrip;
};

Written written_decoders(const JSONDocument& oracle)
{
    const auto epochs = power_epochs(oracle.object()["x_epochs"]);
    const std::vector<Eigen::MatrixXd> raw = epochs_of(oracle.object()["x_raw"]);
    Written w{CSP(2), SPoC(2), SSD(4), read_csp(kData / "csp.h5").value(), read_spoc(kData / "spoc.h5").value(), read_ssd(kData / "ssd.h5").value(), read_xdawn_transformer(kData / "xdawn_transformer.h5").value()};
    const std::array labels{0, 0, 1, 1, 1};
    w.csp.fit(epochs, labels);
    const std::array target{0.5, -1.0, 2.0, 0.0, 1.5};
    w.spoc.fit(epochs, target);
    const auto channels = static_cast<std::size_t>(raw.front().rows());
    const auto samples = static_cast<std::size_t>(raw.front().cols());
    Matrix<double> continuous(channels, 3 * samples);
    for (std::size_t epoch = 0; epoch < 3; ++epoch) {
        std::copy_n(raw[epoch].data(), channels * samples, continuous.data_handle() + epoch * channels * samples);
    }
    w.ssd.fit(continuous, 250.0, 9.0, 12.0, 8.0, 13.0);
    return w;
}

} // namespace

//=============================================================================================================
/**
 * DECLARE CLASS TestDspDecoderIOPython
 *
 * @brief Tests MNE-CPP's decoder files against MNE-Python.
 */
class TestDspDecoderIOPython
{
public:
    void readsMNEPythonDecoders();
    void calibratedPowerInSensorUnits();
    void writesDecodersMNEPythonReads();
    void refusesIncompleteFiles();
};

//=============================================================================================================

void TestDspDecoderIOPython::readsMNEPythonDecoders()
{
    try {
        const JSONDocument oracle = load("decoder_oracle.json");
        const JSONObject& decoders = oracle.object()["decoders"].to_object();
        const std::vector<Eigen::MatrixXd> epochs = epochs_of(oracle.object()["x_epochs"]);
        const auto power = power_epochs(oracle.object()["x_epochs"]);
        const std::vector<Eigen::MatrixXd> raw = epochs_of(oracle.object()["x_raw"]);
        for (const char* name : {"csp", "csp_zscore", "csp_space"}) {
            const std::string diff = check_power_decoder(read_csp(kData / (std::string(name) + ".h5")).value(), decoders[name].to_object(), power);
            MNE_VERIFY2(diff.empty(), std::format("{}: {}", name, diff).c_str());
        }
        const CSP zscore = read_csp(kData / "csp_zscore.h5").value();
        MNE_VERIFY(!zscore.usesLog());
        MNE_COMPARE(read_csp(kData / "csp_space.h5").value().transformMode(), CSP::TransformMode::CspSpace);
        std::string diff = check_power_decoder(read_spoc(kData / "spoc.h5").value(), decoders["spoc"].to_object(), power);
        MNE_VERIFY2(diff.empty(), ("spoc: " + diff).c_str());
        const SSD ssd = read_ssd(kData / "ssd.h5").value();
        diff = check_ssd(ssd, decoders["ssd"].to_object(), raw);
        MNE_VERIFY2(diff.empty(), ("ssd: " + diff).c_str());
        MNE_VERIFY((ssd.bands() == std::array{250.0, 9.0, 12.0, 8.0, 13.0}));
        diff = check_xdawn(read_xdawn_transformer(kData / "xdawn_transformer.h5").value(), decoders["xdawn_transformer"].to_object(), epochs);
        MNE_VERIFY2(diff.empty(), ("xdawn_transformer: " + diff).c_str());
        std::printf("MNE-Python's decoders: filters, patterns, means and deviations identical; transforms within %.3g of MNE-Python's\n", g_largestError);
    } catch (const std::exception& e) {
        MNE_FAIL(e.what());
    }
}

//=============================================================================================================

void TestDspDecoderIOPython::writesDecodersMNEPythonReads()
{
    try {
        const JSONDocument oracle = load("decoder_oracle.json");
        const Written w = written_decoders(oracle);
        const TemporaryDirectory dir("test_dsp_decoder_io_python");
        const char* fixtures = std::getenv("MNE_CPP_DECODER_FIXTURE_DIR");
        const std::filesystem::path out = fixtures != nullptr ? std::filesystem::path(fixtures) : dir.path();
        MNE_VERIFY(write_csp(out / "mnecpp_csp_fitted.h5", w.csp).has_value());
        MNE_VERIFY(write_spoc(out / "mnecpp_spoc_fitted.h5", w.spoc).has_value());
        MNE_VERIFY(write_ssd(out / "mnecpp_ssd_fitted.h5", w.ssd).has_value());
        MNE_VERIFY(write_csp(out / "mnecpp_csp_roundtrip.h5", w.cspRoundTrip).has_value());
        MNE_VERIFY(write_spoc(out / "mnecpp_spoc_roundtrip.h5", w.spocRoundTrip).has_value());
        MNE_VERIFY(write_ssd(out / "mnecpp_ssd_roundtrip.h5", w.ssdRoundTrip).has_value());
        MNE_VERIFY(write_xdawn_transformer(out / "mnecpp_xdawn_transformer_roundtrip.h5", w.xdawnRoundTrip).has_value());

        // MNE-CPP still writes the committed files, and MNE-Python read from them what MNE-CPP holds
        const JSONDocument read = load("mnecpp_written_oracle.json");
        const JSONObject& decoders = read.object()["decoders"].to_object();
        MNE_COMPARE(decoders.size(), std::size_t{7});
        const std::vector<Eigen::MatrixXd> epochs = epochs_of(oracle.object()["x_epochs"]);
        const auto power = power_epochs(oracle.object()["x_epochs"]);
        const std::vector<Eigen::MatrixXd> raw = epochs_of(oracle.object()["x_raw"]);
        for (const auto& member : decoders) {
            const std::string& name = member.key();
            // A decoder MNE-CPP fitted here differs in the last bits between platforms (the committed files were
            // written on macOS): its file is compared by value; the round trips hold MNE-Python's values exactly
            const bool fitted = name.ends_with("_fitted.h5");
            const double tolerance = fitted ? 1e-12 : 0.0;
            if (!fitted) {
                MNE_VERIFY2(read_file_bytes(out / name).value() == read_file_bytes(kData / name).value(), (name + ": the bytes changed; rerun make_decoder_oracle.py --verify").c_str());
            }
            const JSONObject& o = member.value().to_object();
            std::string diff;
            if (name == "mnecpp_csp_fitted.h5" || name == "mnecpp_csp_roundtrip.h5") {
                diff = check_power_decoder(name == "mnecpp_csp_fitted.h5" ? w.csp : w.cspRoundTrip, o, power, tolerance);
            } else if (name == "mnecpp_spoc_fitted.h5" || name == "mnecpp_spoc_roundtrip.h5") {
                diff = check_power_decoder(name == "mnecpp_spoc_fitted.h5" ? w.spoc : w.spocRoundTrip, o, power, tolerance);
            } else if (name == "mnecpp_ssd_fitted.h5" || name == "mnecpp_ssd_roundtrip.h5") {
                diff = check_ssd(name == "mnecpp_ssd_fitted.h5" ? w.ssd : w.ssdRoundTrip, o, raw, tolerance);
            } else {
                diff = check_xdawn(w.xdawnRoundTrip, o, epochs);
            }
            MNE_VERIFY2(diff.empty(), (name + ": " + diff).c_str());
        }
        // And MNE-CPP reads its own files back
        const std::string diff = check_power_decoder(read_csp(out / "mnecpp_csp_roundtrip.h5").value(), oracle.object()["decoders"].to_object()["csp"].to_object(), power);
        MNE_VERIFY2(diff.empty(), diff.c_str());
    } catch (const std::exception& e) {
        MNE_FAIL(e.what());
    }
}

//=============================================================================================================

void TestDspDecoderIOPython::refusesIncompleteFiles()
{
    try {
        // A file of another kind: MNE-Python's "missing required keys" error
        const auto ssdAsCsp = read_csp(kData / "ssd.h5");
        MNE_VERIFY(!ssdAsCsp && ssdAsCsp.error().code == ErrorCode::Format);
        MNE_VERIFY(std::string(ssdAsCsp.error().what()).find("missing required keys") != std::string::npos);
        const auto missing = read_spoc(kData / "absent.h5");
        MNE_VERIFY(!missing && missing.error().code == ErrorCode::Io);
        const auto notDecoder = read_xdawn_transformer(kData / "make_decoder_oracle.py");
        MNE_VERIFY(!notDecoder && notDecoder.error().code == ErrorCode::Format);
        const TemporaryDirectory dir("test_dsp_decoder_io_python");
        const auto unfitted = write_csp(dir.file_path("unfitted.h5"), CSP());
        MNE_VERIFY(!unfitted && unfitted.error().code == ErrorCode::InvalidArgument);
    } catch (const std::exception& e) {
        MNE_FAIL(e.what());
    }
}

//=============================================================================================================

void TestDspDecoderIOPython::calibratedPowerInSensorUnits()
{
    // MNE-Python 1.13.2 CSP and SPoC, log=False. Swapped channels give powers (4,1) and (1,4).
    // Expressing the same samples in tesla instead of picotesla must not change their z-scores.
    Matrix<double> swap(2, 2), expected(2, 2);
    swap[0, 1] = swap[1, 0] = 1;
    expected[0, 0] = 4;
    expected[0, 1] = -1;
    expected[1, 0] = -2;
    expected[1, 1] = 0.5;
    Matrix<double> first(2, 4), second(2, 4), bottom(1, 4);
    for (std::size_t i = 0; i < 4; ++i) {
        first[0, i] = i % 2 == 0 ? 1 : -1;
        first[1, i] = bottom[0, i] = i < 2 ? 2 : -2;
        second[0, i] = 2 * first[0, i];
        second[1, i] = first[1, i] / 2;
    }
    const auto pair = [](double a, double b) {
        Vector<double> result(2);
        result[0] = a;
        result[1] = b;
        return result;
    };
    const auto close = [](const Matrix<double>& actual, const Matrix<double>& reference) {
        return (actual - reference).norm() <= kTolerance * std::min(actual.norm(), reference.norm());
    };
    for (const double scale : {1.0, 1e-12}) {
        const std::vector<Matrix<double>> epochs{first * scale, second * scale};
        const auto mean = pair(2 * scale * scale, 3 * scale * scale);
        const auto deviation = pair(0.5 * scale * scale, 2 * scale * scale);
        const auto csp = CSP::fromDecomposition(swap, swap, mean, deviation, 2, CSP::TransformMode::AveragePower, false);
        const auto spoc = SPoC::fromDecomposition(swap, swap, mean, deviation, 2, SPoC::TransformMode::AveragePower, false);
        MNE_VERIFY(close(csp.transform(epochs), expected));
        MNE_VERIFY(close(spoc.transform(epochs), expected));
        MNE_VERIFY(close(csp.inverseTransform(expected), expected * swap));
        MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, static_cast<void>(csp.inverseTransform(MatrixView<const double>(expected.data_handle(), 2, 1))));
    }
    const auto constant = CSP::fromDecomposition(swap, swap, pair(4, 1), pair(0, 0), 2, CSP::TransformMode::AveragePower, false);
    MNE_VERIFY(constant.transform(std::span(&first, 1)).norm() == 0.0);
    const auto spatial = CSP::fromDecomposition(swap, swap, {}, {}, 1, CSP::TransformMode::CspSpace, false);
    MNE_VERIFY(close(spatial.transform(std::span(&first, 1)), bottom));
    MNE_VERIFY_THROWS_EXCEPTION(std::runtime_error, static_cast<void>(spatial.inverseTransform(expected)));
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, CSP::fromDecomposition(swap, swap, {}, {}, 2, CSP::TransformMode::AveragePower, false));
    MNE_VERIFY_THROWS_EXCEPTION(std::invalid_argument, SPoC::fromDecomposition(swap, swap, pair(2, 3), pair(-1, 2), 2, SPoC::TransformMode::AveragePower, false));
}

//=============================================================================================================

MNE_TEST_MAIN(TestDspDecoderIOPython, MNE_TEST(readsMNEPythonDecoders), MNE_TEST(calibratedPowerInSensorUnits), MNE_TEST(writesDecodersMNEPythonReads), MNE_TEST(refusesIncompleteFiles))
