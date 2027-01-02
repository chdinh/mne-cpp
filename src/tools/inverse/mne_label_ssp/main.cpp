//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.2.0
 * @date     2010
 * @brief    CLI tool to create SSP projectors that suppress activity from cortical ROIs.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/fwd/fwd.h>
#include <mne/io/io.h>
#include <mne/math/math.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <limits>
#include <set>
#include <utility>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINES
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================
// HELPERS
//=============================================================================================================

// FreeSurfer names the hemisphere first (lh.V1), MNE-Python last (V1-lh).
static int label_hemisphere(const std::string& name)
{
    const bool left = name.starts_with("lh.") || name.ends_with("-lh");
    const bool right = name.starts_with("rh.") || name.ends_with("-rh");
    return left == right ? 0 : (left ? FIFFV_MNE_SURF_LEFT_HEMI : FIFFV_MNE_SURF_RIGHT_HEMI);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    //
    // CLI argument parsing
    //
    CommandLineParser parser("Create SSP projectors from cortical label ROIs");
    parser.add_help_option();
    parser.add_version_option();

    parser.add_option({{"fwd"}, "Forward solution file.", "file", {}, CommandLineValueInfo::input_file(true)});
    parser.add_option({{"label"}, "Label file (can be specified multiple times).", "file", {}, CommandLineValueInfo{.type = CommandLineType::Path, .path = CommandLinePathRole::Input, .required = true, .repeatable = true}});
    parser.add_option({{"ncomp"}, "Number of components per label (default: 1).", "n", "1", CommandLineValueInfo::integer(1)});
    parser.add_option({{"out"}, "Output projector file.", "file", {}, CommandLineValueInfo::output_file(true)});

    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"file", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"labels", JSONObject{{"type", "integer"}}},
                                                  {"matched_vertices", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "integer"}}}}},
                                                  {"components", JSONObject{{"type", "integer"}}}}},
                                      {"required", JSONArray{"file", "channels", "labels", "matched_vertices", "components"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_label_ssp", PROGRAM_VERSION);

    //
    // Validate required arguments
    //
    if (!parser.is_set("fwd")) {
        return parser.fail("usage", "Error: --fwd is required.");
    }
    if (!parser.is_set("label")) {
        return parser.fail("usage", "Error: at least one --label is required.");
    }
    if (!parser.is_set("out")) {
        return parser.fail("usage", "Error: --out is required.");
    }

    const std::string fwdFile = parser.value("fwd");
    const StringList labelFiles = parser.values("label");
    const int ncomp = to_int(parser.value("ncomp")).value_or(0);
    const std::string outFile = parser.value("out");

    if (ncomp < 1) {
        return parser.fail("usage", "Error: --ncomp must be >= 1.");
    }

    //
    // Load forward solution
    //
    Log::info("Reading forward solution from {}...", fwdFile);
    auto fwdRead = Forward::read(path_from_utf8(fwdFile));
    if (!fwdRead) {
        return parser.fail(fwdRead.error());
    }
    Forward& fwd = *fwdRead;

    Log::info("Forward solution: {} channels x {} sources", fwd.nchan, fwd.nsource);

    //
    // Get the gain matrix and channel names
    //
    const auto& G = fwd.sol.data; // nchan x nsource (or nsource*3 for free ori)
    const StringList& chNames = fwd.sol.row_names;

    //
    // Determine source columns per vertex depending on orientation type
    //
    const int colsPerSource = (fwd.isFixedOrient()) ? 1 : 3;

    //
    // Process each label
    //
    if (fwd.nchan <= 0 || fwd.nsource <= 0 || static_cast<Eigen::Index>(G.extent(0)) != fwd.nchan || std::ssize(chNames) != fwd.nchan ||
        static_cast<Eigen::Index>(G.extent(1)) != static_cast<std::ptrdiff_t>(fwd.nsource) * colsPerSource || std::ssize(fwd.src.all_vertices()) != fwd.nsource || !Eigen::Map<const Eigen::MatrixXd>(G.data_handle(), static_cast<Eigen::Index>(G.extent(0)), static_cast<Eigen::Index>(G.extent(1))).allFinite())
        return parser.fail("format", "Forward gain does not agree with its channel and source dimensions.");
    std::error_code fileError;
    if (std::filesystem::equivalent(path_from_utf8(fwdFile), path_from_utf8(outFile), fileError))
        return parser.fail("usage", "Choose a separate output file to preserve the forward model.");
    std::vector<Projection> projectors;
    JSONArray matched;

    for (const std::string& labelFile : labelFiles) {
        Log::info("Processing label: {}", labelFile);

        //
        // Read label vertices
        //
        const std::optional<Eigen::VectorXi> read = SourceSpace::read_label(path_from_utf8(labelFile));
        if (!read) {
            return parser.fail("format", std::format("Failed to read label file {}.", labelFile));
        }
        const auto& labelVerts = *read;

        if (labelVerts.size() == 0) {
            return parser.fail("format", std::format("Label {} contains no vertices.", labelFile));
        }

        Log::info("  Label has {} vertices", static_cast<ptrdiff_t>(labelVerts.size()));

        //
        // A vertex number is local to one surface. It is not a source row or a gain column.
        if (std::filesystem::equivalent(path_from_utf8(labelFile), path_from_utf8(outFile), fileError))
            return parser.fail("usage", "Choose a separate output file to preserve the labels.");
        const auto labelName = utf8_from_path(path_from_utf8(labelFile).stem());
        const int hemi = label_hemisphere(labelName);
        if (!hemi && fwd.src.size() > 1)
            return parser.fail("usage", std::format("Name the hemisphere of {} with lh. or rh. (or -lh or -rh).", labelFile));
        const std::set<int> selected(labelVerts.begin(), labelVerts.end());
        if (*selected.begin() < 0 || std::ssize(selected) != labelVerts.size())
            return parser.fail("format", std::format("Repeated or negative vertex IDs in {}.", labelFile));
        std::vector<int> colIndices;
        int offset = 0;
        for (int s = 0; s < std::ssize(fwd.src); ++s) {
            const auto& space = fwd.src[s];
            if (!hemi || space.id == hemi) {
                for (int j = 0; j < std::ssize(space.vertno); ++j)
                    if (selected.contains(space.vertno[j].value()))
                        for (int component = 0; component < colsPerSource; ++component)
                            colIndices.push_back((offset + j) * colsPerSource + component);
            }
            offset += static_cast<int>(space.vertno.size());
        }
        if (colIndices.empty())
            return parser.fail("format", std::format("No projectors written. No active source vertices matched {}.", labelFile));
        matched.append(static_cast<int>(colIndices.size()) / colsPerSource);
        const auto channels = static_cast<std::size_t>(static_cast<Eigen::Index>(G.extent(0)));
        const auto columns = colIndices.size();
        const auto rank = std::min(channels, columns);
        Matrix<double> restricted(channels, columns), left(channels, rank), right(rank, columns);
        Vector<double> singular(rank);
        for (std::size_t c = 0; c < columns; ++c)
            for (std::size_t i = 0; i < channels; ++i)
                restricted[i, c] = G[i, colIndices[c]];
        if (!linalg::svd(restricted.view(), left.view(), singular.view(), right.view()))
            return parser.fail("computation", std::format("Cannot decompose the gain for {}.", labelFile));
        const int nUse = std::min(ncomp, static_cast<int>(rank));
        const double cutoff = singular[0] * std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(channels, columns));
        if (singular[nUse - 1] <= cutoff)
            return parser.fail("computation", std::format("Not enough independent components for {}. Reduce --ncomp.", labelFile));
        for (int k = 0; k < nUse; ++k) {
            Eigen::MatrixXd projData(1, fwd.nchan);
            for (std::size_t i = 0; i < channels; ++i)
                projData(0, i) = left[i, k];

            const StringList rowNames{std::format("Label-SSP-{}-comp-{}", labelName, k + 1)};

            NamedMatrix namedMat(1, fwd.nchan, rowNames, chNames, mne::to_matrix(mne::MatrixView<const double>(projData.data(), static_cast<std::size_t>(projData.rows()), static_cast<std::size_t>(projData.cols()))));
            Projection proj(FIFFV_PROJ_ITEM_FIELD, false,
                            std::format("Label-SSP {} #{}", labelName, k + 1),
                            namedMat);

            projectors.push_back(proj);
        }

        Log::info("  Created {} projector(s) from {}", nUse, labelFile);
    }

    if (projectors.empty()) {
        return parser.fail("usage", "No projectors were created.");
    }

    //
    // Write projectors to output file
    //
    Log::info("Writing {} projector(s) to {}...", static_cast<long long>(projectors.size()), outFile);

    auto stream = FIFFStream::start_file(path_from_utf8(outFile));

    if (!stream) {
        return parser.fail("io", std::format("Could not open {} for writing.", outFile));
    }

    stream->write_proj(projectors);
    stream->end_file();

    Log::info("Finished.");
    parser.print_result(JSONObject{{"file", outFile},
                                   {"channels", fwd.nchan},
                                   {"labels", static_cast<int>(labelFiles.size())},
                                   {"matched_vertices", std::move(matched)},
                                   {"components", static_cast<int>(projectors.size())}});
    return 0;
}
