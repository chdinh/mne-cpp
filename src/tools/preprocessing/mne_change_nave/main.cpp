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
 * @brief    Modify n_ave field in evoked data.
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

#include <format>
#include <limits>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// STATIC DEFINITIONS
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================

int main(int argc, char* argv[])
{
    CommandLineParser parser("Modify the n_ave (nave) field in evoked data.");
    parser.add_help_option();
    parser.add_version_option();
    auto count = CommandLineValueInfo::integer(1, std::numeric_limits<int>::max());
    count.required = true;
    parser.add_option({{"meas"}, "Input evoked FIFF file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"nave"}, "New number of averaged epochs (positive integer).", "value", {}, count});
    parser.add_option({{"set"}, "Zero-based index of the evoked set to modify.", "index", "0", CommandLineValueInfo::integer(0, std::numeric_limits<int>::max())});
    parser.add_option({{"out"}, "Output FIFF file.", "file", {}, CommandLineValueInfo::output_file(true)});
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties", JSONObject{{"out", JSONObject{{"type", "string"}}}, {"set", JSONObject{{"type", "integer"}, {"minimum", 0}, {"description", "Zero-based set index."}}}, {"comment", JSONObject{{"type", "string"}}}, {"previous_nave", JSONObject{{"type", "integer"}}}, {"nave", JSONObject{{"type", "integer"}, {"minimum", 1}}}}},
                                      {"required", JSONArray{"out", "set", "comment", "previous_nave", "nave"}}});
    parser.set_effects({"write_file"});
    parser.process(argc, argv, "mne_change_nave", PROGRAM_VERSION);

    const std::string measFile = parser.value("meas");
    const std::string outFile = parser.value("out");

    if (measFile.empty()) {
        return parser.fail("usage", "--meas is required.");
    }
    const auto newNave = to_int(parser.value("nave"));
    if (!newNave || *newNave <= 0) {
        return parser.fail("usage", "--nave requires a positive integer.");
    }
    if (outFile.empty()) {
        return parser.fail("usage", "--out is required.");
    }
    const auto setIdx = to_int(parser.value("set"));
    if (!setIdx || *setIdx < 0) {
        return parser.fail("usage", "--set requires a non-negative integer.", "Use 0 for the first evoked set.");
    }

    auto read = read_evokeds(path_from_utf8(measFile), {}, {}, false);
    if (!read) {
        return parser.fail(read.error());
    }
    if (*setIdx >= std::ssize(read->evoked)) {
        return parser.fail("invalid_argument", std::format("--set {} out of range (0..{}).", *setIdx, std::ssize(read->evoked) - 1));
    }

    auto& evoked = read->evoked[*setIdx];
    const int previous = evoked.nave;
    Log::info("Changing nave for set {} ({}): {} -> {}", *setIdx, evoked.comment, previous, *newNave);
    evoked.nave = *newNave;
    if (auto saved = write_evokeds(path_from_utf8(outFile), *read); !saved) {
        return parser.fail(saved.error());
    }

    Log::info("Written updated evoked data to: {}", outFile);
    parser.print_result(JSONObject{{"out", outFile}, {"set", *setIdx}, {"comment", evoked.comment}, {"previous_nave", previous}, {"nave", *newNave}});
    return 0;
}
