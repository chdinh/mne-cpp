//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     2001
 * @brief    Convert old MNE ASCII noise covariance (ncov) format to FIFF.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/io/io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <filesystem>
#include <fstream>
#include <format>
#include <string>
#include <string_view>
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
    CommandLineParser parser(
        "Convert old MNE ASCII noise covariance (ncov) format to FIFF.\n\n"
        "The ncov format uses a header line '#!ascii' followed by a dimensions\n"
        "line 'nmeg neeg nfree' and a full symmetric matrix in row-major order.\n"
        "The tool can selectively include MEG-only, EEG-only, or combined\n"
        "channels.\n\n"
        "Port of the MNE-C mne_convert_ncov utility.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"ncov"}, "Input ncov ASCII covariance file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"cov"}, "Output FIFF covariance file (default: <ncov-stem>.fif).", "file", {}, CommandLineValueInfo::output_file()});
    parser.add_option({{"meas"}, "Measurement FIFF file (for channel names).", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"meg"}, "Include MEG channels.", {}, {}});
    parser.add_option({{"eeg"}, "Include EEG channels.", {}, {}});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"channel_names", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}, {"minItems", 1}}},
                                                  {"meg_channels", JSONObject{{"type", "integer"}}},
                                                  {"eeg_channels", JSONObject{{"type", "integer"}}},
                                                  {"degrees_of_freedom", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"file", "channels", "channel_names", "meg_channels", "eeg_channels", "degrees_of_freedom"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_convert_ncov", PROGRAM_VERSION);

    const std::string ncovFile = parser.value("ncov");
    std::string covFile = parser.value("cov");
    const std::string measFile = parser.value("meas");
    bool includeMeg = parser.is_set("meg");
    bool includeEeg = parser.is_set("eeg");

    if (ncovFile.empty()) {
        return parser.fail("usage", "--ncov is required.");
    }
    if (measFile.empty()) {
        return parser.fail("usage", "--meas is required.");
    }

    // Default: include both if neither specified
    if (!includeMeg && !includeEeg) {
        includeMeg = true;
        includeEeg = true;
    }

    // Default output name
    if (covFile.empty()) {
        const std::filesystem::path ncovPath = mne::path_from_utf8(ncovFile);
        const std::string dir = ncovPath.has_parent_path() ? mne::utf8_from_path(ncovPath.parent_path()) : std::string(".");
        covFile = dir + "/" + mne::utf8_from_path(ncovPath.stem()) + ".fif";
    }

    //=========================================================================
    // Read measurement info for channel names and types
    //=========================================================================
    std::error_code fileError;
    if (std::filesystem::equivalent(path_from_utf8(covFile), path_from_utf8(ncovFile), fileError) ||
        std::filesystem::equivalent(path_from_utf8(covFile), path_from_utf8(measFile), fileError))
        return parser.fail("usage", "Choose a path distinct from the covariance and measurement inputs.");
    auto rawRead = read_raw_fif(mne::path_from_utf8(measFile));
    if (!rawRead || rawRead->info.empty()) {
        return parser.fail("format", std::format("Cannot read measurement info from: {}", measFile));
    }
    const Info& info = rawRead->info;

    // Classify channels
    std::vector<int> megIdx, eegIdx;
    for (int i = 0; i < info.nchan; ++i) {
        int kind = info.chs[i].kind;
        if (kind == FIFFV_MEG_CH || kind == FIFFV_REF_MEG_CH) {
            megIdx.push_back(i);
        } else if (kind == FIFFV_EEG_CH) {
            eegIdx.push_back(i);
        }
    }

    Log::info("Measurement: {} MEG channels, {} EEG channels, {} total", static_cast<long long>(megIdx.size()), static_cast<long long>(eegIdx.size()), info.nchan);

    //=========================================================================
    // Read ncov ASCII file
    //=========================================================================
    std::ifstream in(mne::path_from_utf8(ncovFile));
    if (!in) {
        return parser.fail("io", std::format("Cannot open ncov file: {}", ncovFile));
    }

    // Check header
    std::string line;
    std::getline(in, line);
    const std::string header(mne::trimmed(line));
    if (header != "#!ascii") {
        return parser.fail("format", std::format("Invalid ncov header: expected '#!ascii', got '{}'.", header));
    }

    // Read dimensions: nmeg neeg nfree
    line.clear();
    std::getline(in, line);
    const std::string dimLine(mne::trimmed(line));
    const std::vector<std::string_view> dims = mne::split_whitespace(dimLine);
    if (dims.size() != 3) {
        return parser.fail("format", std::format("Invalid dimension line: '{}'.", dimLine));
    }

    const int nMegFile = mne::to_int(dims[0]).value_or(-1);
    const int nEegFile = mne::to_int(dims[1]).value_or(-1);
    const int nFree = mne::to_int(dims[2]).value_or(-1);
    if (nMegFile < 0 || nEegFile < 0 || nFree < 0)
        return parser.fail("format", "Expected three nonnegative integers for MEG count, EEG count and degrees of freedom.");

    // Validate dimensions
    if (nMegFile != std::ssize(megIdx)) {
        return parser.fail("format", std::format("MEG channel count mismatch: file says {}, measurement has {}.", nMegFile, static_cast<long long>(megIdx.size())));
    }
    if (nEegFile != std::ssize(eegIdx)) {
        return parser.fail("format", std::format("EEG channel count mismatch: file says {}, measurement has {}.", nEegFile, static_cast<long long>(eegIdx.size())));
    }

    const int nTotal = nMegFile + nEegFile;
    Log::info("Ncov file: {} MEG + {} EEG = {} channels, nfree = {}", nMegFile, nEegFile, nTotal, nFree);

    //=========================================================================
    // Extract requested submatrix
    //=========================================================================
    std::vector<int> selectedFileIdx; // Indices into the file's matrix
    std::vector<int> selectedMeasIdx; // Indices into the measurement info

    if (includeMeg) {
        for (int i = 0; i < nMegFile; ++i) {
            selectedFileIdx.push_back(i);
            selectedMeasIdx.push_back(megIdx[i]);
        }
    }
    if (includeEeg) {
        for (int i = 0; i < nEegFile; ++i) {
            selectedFileIdx.push_back(nMegFile + i);
            selectedMeasIdx.push_back(eegIdx[i]);
        }
    }

    const int nSel = static_cast<int>(selectedFileIdx.size());
    if (nSel == 0)
        return parser.fail("usage", "The selected channel types are absent from this measurement.");
    MatrixXd selCov(nSel, nSel);
    // Validate the entire matrix, including channels outside the requested submatrix.
    std::vector<int> dest(static_cast<std::size_t>(nTotal), -1);
    for (int i = 0; i < nSel; ++i)
        dest[selectedFileIdx[i]] = i;
    std::string token;
    for (int i = 0; i < nTotal; ++i) {
        for (int j = 0; j < nTotal; ++j) {
            if (!(in >> token))
                return parser.fail("format", std::format("Missing covariance at row {}, column {}.", i + 1, j + 1));
            const auto value = mne::to_double(token);
            if (!value || !std::isfinite(*value))
                return parser.fail("format", std::format("Invalid covariance at row {}, column {}.", i + 1, j + 1));
            if (dest[i] >= 0 && dest[j] >= 0)
                selCov(dest[i], dest[j]) = *value;
        }
    }
    if ((in >> token) || in.bad())
        return parser.fail("format", "Unexpected data after the covariance matrix.");
    selCov = (0.5 * selCov + 0.5 * selCov.transpose()).eval();

    Log::info("Selected {} channels ({}{})", nSel, includeMeg ? "MEG" : "", (includeMeg && includeEeg) ? "+EEG" : (includeEeg ? "EEG" : ""));

    //=========================================================================
    // Build and write FIFF covariance
    //=========================================================================
    JSONArray names;
    StringList chNames;
    for (int i = 0; i < nSel; ++i) {
        chNames.push_back(info.chs[selectedMeasIdx[i]].ch_name);
        names.append(chNames.back());
    }

    Covariance cov;
    cov.kind = FIFFV_MNE_NOISE_COV;
    cov.diag = false;
    cov.dim = nSel;
    cov.names = chNames;
    {
        const Eigen::MatrixXd value = selCov;
        cov.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
    }
    cov.nfree = nFree;

    if (!write_cov(mne::path_from_utf8(covFile), cov)) {
        return parser.fail("io", std::format("Cannot write output file: {}", covFile));
    }

    Log::info("Written FIFF covariance ({} channels) to: {}", nSel, covFile);
    parser.print_result(JSONObject{{"file", covFile},
                                   {"channels", nSel},
                                   {"channel_names", names},
                                   {"meg_channels", includeMeg ? nMegFile : 0},
                                   {"eeg_channels", includeEeg ? nEegFile : 0},
                                   {"degrees_of_freedom", nFree}});
    return 0;
}
