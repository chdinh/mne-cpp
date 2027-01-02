//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2019-2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Simon Heinke <simon.heinke@tu-ilmenau.de>;
 *           Matti Hamalainen <msh@nmr.mgh.harvard.edu>
 * @date     April, 2019
 * @brief    Converts EDF/EDF+ and BDF recordings to FIFF via mne::EDFReader.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/io/io.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <format>
#include <string>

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
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("EDF/EDF+/BDF to FIFF conversion. Samples are stored in SI units like mne.io.read_raw_edf; "
                             "channels sampled below the highest rate are skipped.");
    parser.add_help_option();
    parser.add_version_option();
    parser.add_option({{"fileIn"}, "The input EDF or BDF file. Needs to be specified.", "in", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"fileOut"}, "The output file. If not specified, the input file name with a .fif extension.", "out", {}, CommandLineValueInfo::output_file()});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"sfreq_hz", JSONObject{{"type", "number"}, {"x-unit", "Hz"}, {"exclusiveMinimum", 0}}},
                                                  {"annotations", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"file", "channels", "samples", "sfreq_hz", "annotations"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_edf2fiff", PROGRAM_VERSION);

    const std::string sInputFile = parser.value("fileIn");
    std::string sOutputFile = parser.value("fileOut");
    if (sInputFile.empty()) {
        return parser.fail("usage", "--fileIn is required.");
    }

    const std::filesystem::path inputPath = mne::path_from_utf8(sInputFile);
    EDFReader reader;
    if (!reader.supports_extension(mne::utf8_from_path(inputPath.extension()))) {
        return parser.fail("format", std::format("Not an EDF or BDF file: {}", sInputFile));
    }
    if (sOutputFile.empty()) {
        sOutputFile = utf8_from_path(path_from_utf8(sInputFile).replace_extension(".fif"));
    }
    std::error_code fileError;
    if (std::filesystem::equivalent(inputPath, path_from_utf8(sOutputFile), fileError))
        return parser.fail("usage", "Choose an output path distinct from the recording.");

    const auto input = read_raw(inputPath);
    if (!input)
        return parser.fail(input.error());
    const Raw& fiffRaw = *input;
    const auto sfreq = static_cast<double>(fiffRaw.info.sfreq);
    if (fiffRaw.first_samp != 0 || fiffRaw.last_samp < 0 || fiffRaw.last_samp == std::numeric_limits<int>::max() ||
        !std::isfinite(sfreq) || sfreq <= 0 || sfreq * 10 > std::numeric_limits<int>::max())
        return parser.fail("format", "Invalid recording length or sampling frequency in EDF/BDF file.");

    std::vector<double> cals;
    auto outfid = FIFFStream::start_writing_raw(mne::path_from_utf8(sOutputFile), fiffRaw.info, cals);
    if (!outfid) {
        return parser.fail("io", std::format("Could not write {}", sOutputFile));
    }
    fiff_int_t first = 0;
    outfid->write_int(FIFF_FIRST_SAMPLE, &first);

    // 10 s buffers
    const int iBufferSamples = static_cast<int>(std::ceil(10 * sfreq));
    const int iSampleCount = fiffRaw.last_samp + 1;
    mne::Matrix<double> data;
    std::vector<double> times;
    for (int firstSample = 0; firstSample < iSampleCount;) {
        const int count = std::min(iBufferSamples, iSampleCount - firstSample);
        if (!fiffRaw.read_raw_segment(data, times, firstSample, firstSample + count - 1) || static_cast<Eigen::Index>(data.extent(1)) != count ||
            !Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))).allFinite() || Eigen::Map<const Eigen::MatrixXd>(data.data_handle(), static_cast<Eigen::Index>(data.extent(0)), static_cast<Eigen::Index>(data.extent(1))).cwiseAbs().maxCoeff() > std::numeric_limits<float>::max())
            return parser.fail("format", std::format("Invalid samples at {} in {}.", firstSample, sInputFile));
        if (!outfid->write_raw_buffer(data, cals))
            return parser.fail("io", std::format("Cannot write {} at sample {}.", sOutputFile, firstSample));
        firstSample += count;
    }
    outfid->finish_writing_raw(&fiffRaw.annotations, fiffRaw.info.meas_date);

    Log::info("Wrote {}", sOutputFile);
    parser.print_result(JSONObject{{"file", sOutputFile},
                                   {"channels", fiffRaw.info.nchan},
                                   {"samples", iSampleCount},
                                   {"sfreq_hz", fiffRaw.info.sfreq},
                                   {"annotations", static_cast<int>(fiffRaw.annotations.size())}});
    return 0;
}
