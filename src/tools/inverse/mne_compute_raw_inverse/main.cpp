//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2002
 * @brief    Implements mne_compute_raw_inverse application.
 *           Port of the original MNE-C mne_compute_raw_inverse by Matti Hamalainen.
 *
 *           Computes inverse solutions from raw or evoked FIFF data using
 *           an inverse operator and label-restricted source estimation.
 *           The output is written as STC files for each label.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/fs/fs.h>
#include <mne/fwd/fwd.h>
#include <mne/inv/inv.h>
#include <mne/io/io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>
#include <Eigen/SparseCore>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <set>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace Eigen;
using namespace mne;

//=============================================================================================================
// DEFINES
//=============================================================================================================

#define PROGRAM_VERSION MNE_CPP_VERSION

//=============================================================================================================
// HELPER: detect whether a FIFF file is raw or evoked
//=============================================================================================================

static bool isRawFile(const std::string& fileName)
{
    FIFFStream stream(path_from_utf8(fileName));
    if (!stream.open()) {
        return false;
    }

    std::shared_ptr<FIFFDirNode> dirTree = stream.dirtree();

    // Check for evoked data first — evoked files also use FIFFB_PROCESSED_DATA
    bool hasEvoked = dirTree->has_kind(FIFFB_EVOKED);
    if (hasEvoked) {
        stream.close();
        return false;
    }

    bool hasRaw = dirTree->has_kind(FIFFB_RAW_DATA) ||
        dirTree->has_kind(FIFFB_CONTINUOUS_DATA);
    stream.close();
    return hasRaw;
}

//=============================================================================================================
// HELPER: sanitize a string for safe use as part of a filename
//=============================================================================================================

static std::string sanitizeForFilename(const std::string& s)
{
    // Whitespace runs become one '_', then everything but [a-z0-9_-] is dropped
    std::string result;
    bool pendingSpace = false;
    for (const char ch : trimmed(s)) {
        if (std::isspace(static_cast<unsigned char>(ch))) {
            pendingSpace = true;
            continue;
        }
        if (pendingSpace) {
            result += '_';
            pendingSpace = false;
        }
        const char lower = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if ((lower >= 'a' && lower <= 'z') || (lower >= '0' && lower <= '9') || lower == '_' || lower == '-')
            result += lower;
    }
    if (result.empty())
        result = "unknown";
    return result;
}

//=============================================================================================================
// HELPER: file name parts, like QFileInfo
//=============================================================================================================

// The file name without its last extension, like QFileInfo::completeBaseName()
static std::string stemOf(const std::string& file)
{
    const std::string name = utf8_from_path(path_from_utf8(file).filename());
    const std::size_t dot = name.rfind('.');
    return dot == std::string::npos ? name : name.substr(0, dot);
}

// The directory of a file, "." if it has none, like QFileInfo::path()
static std::string directoryOf(const std::string& file)
{
    const std::filesystem::path parent = path_from_utf8(file).parent_path();
    return parent.empty() ? std::string(".") : utf8_from_path(parent);
}

// The file name with its extension, like QFileInfo::fileName()
static std::string fileNameOf(const std::string& file)
{
    return utf8_from_path(path_from_utf8(file).filename());
}

// Invalid values are rejected by the caller.
static float floatValue(const std::string& text)
{
    return static_cast<float>(to_double(text).value_or(std::numeric_limits<double>::quiet_NaN()));
}

//=============================================================================================================
// HELPER: compose output file name from label file name
//=============================================================================================================

[[maybe_unused]] static std::string composeOutName(const std::string& labelName, const std::string& tag, bool raw)
{
    const std::string base = stemOf(labelName);
    const std::string dir = directoryOf(labelName);
    const std::string suffix = raw ? "_raw.fif" : "-stc.fif";

    if (!tag.empty()) {
        return dir + "/" + base + "-" + tag + suffix;
    }
    return dir + "/" + base + suffix;
}

//=============================================================================================================
// HELPER: detect label hemisphere from file name
//=============================================================================================================

static int labelHemisphere(const std::string& name)
{
    const std::string base = fileNameOf(name);

    if (base.ends_with("-lh.label") || (base.starts_with("lh.") && base.ends_with(".label"))) {
        return 0; // left hemisphere
    } else if (base.ends_with("-rh.label") || (base.starts_with("rh.") && base.ends_with(".label"))) {
        return 1; // right hemisphere
    }
    return -1;
}

//=============================================================================================================
// HELPER: find label files in a directory
//=============================================================================================================

static StringList findLabelsInDir(const std::string& dir)
{
    // Like QDirIterator(dir, {"*.label"}, QDir::Files): visible files whose name ends in .label in any case
    StringList labels;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(path_from_utf8(dir), ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = utf8_from_path(it->path().filename());
        if (name.starts_with('.') || name.size() < 6 || !iequals(std::string_view(name).substr(name.size() - 6), ".label"))
            continue;
        std::error_code typeEc;
        if (!it->is_regular_file(typeEc))
            continue;
        labels.push_back(std::format("{}{}{}", dir, dir.ends_with('/') ? "" : "/", name));
    }
    std::ranges::sort(labels);
    return labels;
}

//=============================================================================================================
// Process a single label: compute source estimate for the label vertices
//=============================================================================================================

static SourceEstimate processLabel(const std::string& labelFile,
                                   const InverseOperator& invOp,
                                   const MatrixXd& data,
                                   float tmin,
                                   float tstep,
                                   float lambda2,
                                   const std::string& method,
                                   int nave,
                                   bool pickNormal)
{
    // Read the label
    Label label;
    if (!Label::read(path_from_utf8(labelFile), label)) {
        Log::warning("Failed to read label file: {}", labelFile);
        return SourceEstimate();
    }

    int hemi = labelHemisphere(labelFile);
    if (hemi < 0) {
        Log::warning("Cannot determine hemisphere for label: {}", labelFile);
        return SourceEstimate();
    }
    label.hemi = hemi;

    Log::info("  Label {}: {} vertices ({} hemisphere)", labelFile, static_cast<long>(label.vertices.size()), hemi == 0 ? "left" : "right");

    // Set up minimum norm with label restriction
    MinimumNorm minimumNorm(invOp, lambda2, method);
    minimumNorm.doInverseSetup(nave, pickNormal);

    // Compute inverse for all data
    SourceEstimate stc = minimumNorm.calculateInverse(mne::MatrixView<const double>(data.data(), static_cast<std::size_t>(data.rows()), static_cast<std::size_t>(data.cols())), tmin, tstep, pickNormal);

    if (stc.empty()) {
        Log::warning("Inverse computation returned empty result for label: {}", labelFile);
        return SourceEstimate();
    }

    // Restrict to label vertices
    const std::vector<SourceIndex> labelIndices = stc.indices_by_label(std::span(&label, 1));

    if (labelIndices.empty()) {
        Log::warning("No source vertices found in label: {}", labelFile);
        return SourceEstimate();
    }

    // Extract label-restricted data
    MatrixXd labelData(std::ssize(labelIndices), stc.data.cols());
    std::vector<VertexIndex> labelVertices;
    labelVertices.reserve(labelIndices.size());
    for (int i = 0; i < std::ssize(labelIndices); ++i) {
        const SourceIndex source = labelIndices[static_cast<std::size_t>(i)];
        labelData.row(i) = stc.data.row(source.value());
        labelVertices.push_back(stc.vertices[static_cast<std::size_t>(source.value())]);
    }

    return SourceEstimate(labelData, std::move(labelVertices), stc.tmin, stc.tstep);
}

//=============================================================================================================
// Process label directory: compute average waveform per label
//=============================================================================================================

static SourceEstimate processLabelDir(const std::string& labelDir,
                                      const InverseOperator& invOp,
                                      const MatrixXd& data,
                                      float tmin,
                                      float tstep,
                                      float lambda2,
                                      const std::string& method,
                                      int nave,
                                      StringList& labelNames, bool alignSigns, JSONArray& skipped)
{
    const StringList labelFiles = findLabelsInDir(labelDir);
    if (labelFiles.empty()) {
        Log::warning("No label files found in directory: {}", labelDir);
        return SourceEstimate();
    }

    Log::info("Found {} label files in {}", static_cast<long long>(labelFiles.size()), labelDir);

    // Compute full inverse solution first (with pickNormal=true for labeldir)
    MinimumNorm minimumNorm(invOp, lambda2, method);
    minimumNorm.doInverseSetup(nave, true);

    SourceEstimate fullStc = minimumNorm.calculateInverse(mne::MatrixView<const double>(data.data(), static_cast<std::size_t>(data.rows()), static_cast<std::size_t>(data.cols())), tmin, tstep, true);
    if (fullStc.empty()) {
        Log::warning("Full inverse computation returned empty result.");
        return SourceEstimate();
    }

    // For each label, compute the average source waveform
    MatrixXd avgData(std::ssize(labelFiles), fullStc.data.cols());
    std::vector<VertexIndex> avgVertices;
    avgVertices.reserve(labelFiles.size());
    avgData.setZero();

    int validLabels = 0;
    for (int i = 0; i < std::ssize(labelFiles); ++i) {
        Label label;
        if (!Label::read(path_from_utf8(labelFiles[i]), label)) {
            skipped += labelFiles[i];
            Log::warning("  Skipping unreadable label: {}", labelFiles[i]);
            continue;
        }

        int hemi = labelHemisphere(labelFiles[i]);
        if (hemi < 0) {
            skipped += labelFiles[i];
            Log::warning("  Skipping label with unknown hemisphere: {}", labelFiles[i]);
            continue;
        }
        label.hemi = hemi;

        // Find label vertices in the source estimate
        const std::vector<SourceIndex> labelIndices = fullStc.indices_by_label(std::span(&label, 1));

        if (labelIndices.empty()) {
            skipped += labelFiles[i];
            Log::warning("  No source vertices found in label: {}", labelFiles[i]);
            continue;
        }

        // Compute average of source waveforms across label vertices
        if (alignSigns) {
            const auto timeCourse = LabelTimeCourse::extract(fullStc, {label}, invOp.src, "mean_flip");
            if (!timeCourse)
                return SourceEstimate();
            avgData.row(validLabels) = timeCourse->row(0);
        } else {
            for (const SourceIndex source : labelIndices)
                avgData.row(validLabels) += fullStc.data.row(source.value());
            avgData.row(validLabels) /= static_cast<double>(labelIndices.size());
        }

        // Preserve the historic first-member ID on disk. A label average is not a point location.
        avgVertices.push_back(fullStc.vertices[static_cast<std::size_t>(labelIndices.front().value())]);

        labelNames.push_back(fileNameOf(labelFiles[i]));

        Log::info("  Label {}: {} vertices, averaged", labelNames.back(), static_cast<long>(labelIndices.size()));

        validLabels++;
    }

    if (validLabels == 0) {
        Log::warning("No valid labels found.");
        return SourceEstimate();
    }

    // Trim to actual number of valid labels
    avgData.conservativeResize(validLabels, avgData.cols());

    return SourceEstimate(avgData, std::move(avgVertices), fullStc.tmin, fullStc.tstep);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

/**
 * The function main marks the entry point of the mne_compute_raw_inverse application.
 * This is a port of the original MNE-C mne_compute_raw_inverse by Matti Hamalainen.
 *
 * It reads raw or evoked FIFF data and an inverse operator, then computes
 * minimum norm (MNE/dSPM/sLORETA) source estimates restricted to specified
 * label regions. Results are written as STC files.
 *
 * @param[in] argc  (argument count)
 * @param[in] argv  (argument vector)
 * @return exit code (0 on success).
 */
int main(int argc, char* argv[])
{
    //=========================================================================================================
    // Command line parser
    //=========================================================================================================

    CommandLineParser parser(
        "Compute raw/evoked inverse solution (MNE/dSPM/sLORETA) restricted to labels.\n"
        "Port of the original MNE-C mne_compute_raw_inverse by Matti Hamalainen.\n\n"
        "Produces source waveforms from labels. Output the results as STC files.");
    parser.add_help_option();
    parser.add_version_option();

    // --in: Input raw or evoked FIFF file
    parser.add_option({{"in"}, "The raw or evoked data input file.", "file", {}, CommandLineValueInfo::input_file(true)});

    // --inv: Inverse operator file
    parser.add_option({{"inv"}, "The inverse operator file.", "file", {}, CommandLineValueInfo::input_file(true)});

    // --snr: SNR estimate
    parser.add_option({{"snr"}, "SNR to use (default: 1.0).", "value", "1.0", CommandLineValueInfo::number(0)});

    // --nave: Number of averages
    parser.add_option({{"nave"}, "Number of averages (default: 1 for raw, from data for evoked).", "number", {}, CommandLineValueInfo::integer(1)});

    // --set: Evoked data set number (-1 or omitted = process all sets)
    parser.add_option({{"set"}, "Zero-based evoked data set index (default: process all sets).", "number", {}, CommandLineValueInfo::integer(0)});

    // --bmin: Baseline start time in ms
    parser.add_option({{"bmin"}, "Baseline starting time in ms.", "time/ms", {}, CommandLineValueInfo::number()});

    // --bmax: Baseline end time in ms
    parser.add_option({{"bmax"}, "Baseline ending time in ms.", "time/ms", {}, CommandLineValueInfo::number()});

    // --label: Label file(s) to process (can be specified multiple times)
    parser.add_option({{"label"}, "Label file to process (can have multiple).", "file", {}, CommandLineValueInfo::input_file()});

    // --labeldir: Process all labels in this directory
    parser.add_option({{"labeldir"}, "Create file with average waveform for each label in this directory.", "dir", {}, CommandLineValueInfo::input_file()});

    // --out: Output file name
    parser.add_option({{"out"}, "Output file name (needed for --labeldir, optional otherwise).", "file", {}, CommandLineValueInfo::output_file()});

    // --picknormalcomp: Pick normal component
    parser.add_option({{"picknormalcomp"}, "Pick the current component normal to the cortex.", {}, {}});

    // --spm / --dSPM: Use dSPM
    parser.add_option({{"spm"}, "Use dSPM method.", {}, {}});

    // --sloreta: Use sLORETA
    parser.add_option({{"sloreta"}, "Use sLORETA method.", {}, {}});

    // --mricoord: Use MRI coordinates
    parser.add_option({{"mricoord"}, "Report peak source coordinates in MRI space instead of the inverse coordinate frame.", {}, {}});

    // --orignames: Use original label file names
    parser.add_option({{"orignames"}, "Preserve original label file names with --labeldir (the default).", {}, {}});

    // --align_z: Align waveform signs
    parser.add_option({{"align_z"}, "Align label waveforms by cortical normals before averaging with --labeldir.", {}, {}});

    // --labellist: Output label name list
    parser.add_option({{"labellist"}, "Output the names of labels used from --labeldir to this file.", "file", {}, CommandLineValueInfo::output_file()});

    const JSONObject integer{{"type", "integer"}};
    const JSONObject seconds{{"type", "number"}, {"x-unit", "s"}};
    const JSONObject stringType{{"type", "string"}};
    const JSONObject entry{{"type", "object"},
                           {"properties",
                            JSONObject{
                                {"file", stringType}, {"kind", stringType}, {"samples", integer}, {"rows", integer}, {"nave", integer}, {"tmin_s", seconds}, {"tstep_s", seconds}, {"peak_time_s", seconds}, {"peak_value", JSONObject{{"type", "number"}}}, {"peak_row", integer}, {"peak_vertex", integer}, {"fiff_coord_frame", integer}, {"peak_position_m", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 3}, {"maxItems", 3}, {"x-unit", "m"}}}, {"labels", JSONObject{{"type", "array"}, {"items", stringType}}}}},
                           {"required", JSONArray{"file", "kind", "samples", "rows", "nave", "tmin_s", "tstep_s"}}};
    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"files", JSONObject{{"type", "array"}, {"items", entry}, {"minItems", 1}}},
                                                  {"input", JSONObject{{"type", "string"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"sources", JSONObject{{"type", "integer"}}},
                                                  {"method", JSONObject{{"type", "string"}}},
                                                  {"snr", JSONObject{{"type", "number"}}},
                                                  {"normal", JSONObject{{"type", "boolean"}}},
                                                  {"sets", JSONObject{{"type", "integer"}}},
                                                  {"skipped_labels", JSONObject{{"type", "array"}, {"items", stringType}}}}},
                                      {"required", JSONArray{"files", "input", "channels", "sources", "method", "snr", "normal", "sets", "skipped_labels"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_compute_raw_inverse", PROGRAM_VERSION);

    //=========================================================================================================
    // Validate arguments
    //=========================================================================================================

    if (!parser.is_set("in")) {
        return parser.fail("usage", "Error: --in option is required.");
    }
    if (!parser.is_set("inv")) {
        return parser.fail("usage", "Error: --inv option is required.");
    }

    const std::string inName = parser.value("in");
    const std::string invName = parser.value("inv");

    // Labels
    const StringList labelFiles = parser.values("label");
    const std::string labelDir = parser.value("labeldir");
    const std::string outName = parser.value("out");

    if (!labelDir.empty() && outName.empty()) {
        return parser.fail("usage", "Error: --out option must be specified with --labeldir.");
    }

    // SNR
    float snr = floatValue(parser.value("snr"));
    if (!std::isfinite(snr) || snr <= 0.0f) {
        return parser.fail("usage", "Error: SNR must be positive.");
    }
    float lambda2 = 1.0f / (snr * snr);
    if (!std::isfinite(lambda2) || lambda2 <= 0)
        return parser.fail("usage", "Choose a less extreme --snr for finite regularization.");
    if (parser.is_set("spm") && parser.is_set("sloreta"))
        return parser.fail("usage", "Choose only one of --spm and --sloreta.");
    if (!labelFiles.empty() && !labelDir.empty())
        return parser.fail("usage", "Choose either --label or --labeldir.");
    if (labelDir.empty() && (parser.is_set("align_z") || parser.is_set("labellist") || parser.is_set("orignames")))
        return parser.fail("usage", "Use --align_z, --orignames or --labellist with --labeldir.");
    if (parser.is_set("bmin") != parser.is_set("bmax"))
        return parser.fail("usage", "Supply both --bmin and --bmax in milliseconds.");

    // Method
    std::string method = "MNE";
    if (parser.is_set("spm")) {
        method = "dSPM";
    } else if (parser.is_set("sloreta")) {
        method = "sLORETA";
    }

    // Set number for evoked data (-1 means process all sets)
    bool processAllSets = !parser.is_set("set");
    int setNo = processAllSets ? -1 : to_int(parser.value("set")).value_or(-1);

    // Baseline
    float bmin = static_cast<float>(BIG_TIME), bmax = static_cast<float>(BIG_TIME);
    bool doBaseline = false;
    if (parser.is_set("bmin") && parser.is_set("bmax")) {
        bmin = floatValue(parser.value("bmin")) / 1000.0f;
        bmax = floatValue(parser.value("bmax")) / 1000.0f;
        if (!std::isfinite(bmin) || !std::isfinite(bmax) || bmin >= bmax)
            return parser.fail("usage", "Choose an increasing, finite baseline in milliseconds.");
        doBaseline = true;
    }

    // Other options
    bool pickNormal = parser.is_set("picknormalcomp");
    int nave = parser.is_set("nave") ? to_int(parser.value("nave")).value_or(0) : -1;

    if (parser.is_set("nave") && nave <= 0)
        return parser.fail("usage", "Use a positive integer for --nave.");
    // With --labeldir, always pick normal component
    if (!labelDir.empty()) {
        pickNormal = true;
    }

    //=========================================================================================================
    // Report configuration
    //=========================================================================================================

    Log::info("{}", "");
    Log::info("mne_compute_raw_inverse v{}", PROGRAM_VERSION);
    Log::info("========================================");
    Log::info("Input file             : {}", inName);
    if (doBaseline) {
        Log::info("Baseline               : {:10.2f} ... {:10.2f} ms", 1000.0f * bmin, 1000.0f * bmax);
    }
    Log::info("Inverse operator file  : {}", invName);
    Log::info("SNR                    : {:f}", snr);
    Log::info("Method                 : {}", method);
    if (pickNormal) {
        Log::info("Picking normal component to cortex");
    }

    if (!labelFiles.empty()) {
        Log::info("Label files to process :");
        for (const std::string& label : labelFiles) {
            Log::info("  {}", label);
        }
    } else if (!labelDir.empty()) {
        Log::info("Label directory        : {}", labelDir);
    } else {
        Log::info("Full source space inverse (no label restriction)");
    }

    //=========================================================================================================
    // Read the inverse operator
    //=========================================================================================================

    Log::info("\nReading the inverse operator...");
    auto inverseOperatorRead = InverseOperator::read(path_from_utf8(invName));
    if (!inverseOperatorRead) {
        return parser.fail(inverseOperatorRead.error());
    }
    InverseOperator& inverseOperator = *inverseOperatorRead;
    Log::info("  Inverse operator read successfully.");
    Log::info("  {} channels, {} sources", inverseOperator.nchan, inverseOperator.nsource);

    // Pre-extract label list name for use in processing
    const std::string labelListName = parser.value("labellist");

    //=========================================================================================================
    // Processing lambda: compute inverse and write results for one data set
    //=========================================================================================================

    const auto& spaces = inverseOperator.src;
    const bool cortical = spaces.size() == 2 && spaces[0].type == FIFFV_MNE_SPACE_SURFACE &&
        spaces[1].type == FIFFV_MNE_SPACE_SURFACE && spaces.hemiOf(0) == 0 && spaces.hemiOf(1) == 1;
    const bool grid = spaces.size() == 1 && (spaces[0].type == FIFFV_MNE_SPACE_VOLUME || spaces[0].type == FIFFV_MNE_SPACE_DISCRETE);
    if (!cortical && !grid)
        return parser.fail("format", "Expected left and right cortical source spaces or one volume or discrete space.");
    if (grid && (!labelFiles.empty() || !labelDir.empty()))
        return parser.fail("usage", "Cortical labels require a surface inverse.");
    if (inverseOperator.nsource <= 0 || inverseOperator.noise_cov.names.empty() || std::ssize(spaces.all_vertices()) != inverseOperator.nsource)
        return parser.fail("format", "Invalid source or channel dimensions in the inverse.");
    const bool isRaw = isRawFile(inName);
    if (isRaw && (!processAllSets || doBaseline))
        return parser.fail("usage", "Use --set and baseline options only with evoked data.");
    const bool useMri = parser.is_set("mricoord");
    if (useMri && !labelDir.empty())
        return parser.fail("usage", "Label averages have no single MRI position. Use --mricoord on individual sources.");
    JSONArray files, skipped;
    std::set<std::filesystem::path> written;
    int setsWritten = 0;
    auto reserveOutput = [&](const std::string& file) {
        const auto output = path_from_utf8(file);
        std::error_code ec;
        for (const auto& input : {inName, invName})
            if (std::filesystem::equivalent(output, path_from_utf8(input), ec))
                return false;
        for (const auto& input : labelFiles)
            if (std::filesystem::equivalent(output, path_from_utf8(input), ec))
                return false;
        for (const auto& other : written)
            if (std::filesystem::equivalent(output, other, ec))
                return false;
        return written.insert(output.lexically_normal()).second;
    };
    auto processInverseResults = [&](const MatrixXd& inputData, float tmin, float tstep, int curNave, const std::string& curOutName) -> int {
        if (curNave < 1 || !std::isfinite(tmin) || !std::isfinite(tstep) || tstep <= 0.f || inputData.cols() == 0 || !inputData.allFinite())
            return parser.fail("format", "Expected finite samples, valid timing and a positive number of averages.");
        ++setsWritten;
        auto saveEstimate = [&](const SourceEstimate& estimate, const std::string& path, const std::string& kind, int space, const StringList& labels) -> int {
            if (estimate.empty() || !estimate.data.allFinite() || estimate.data.rows() != std::ssize(estimate.vertices))
                return parser.fail("computation", "The estimate has invalid data or vertex counts.");
            JSONObject report{{"file", path}, {"kind", kind}, {"nave", curNave}, {"rows", static_cast<int>(estimate.data.rows())}, {"samples", static_cast<int>(estimate.data.cols())}, {"tmin_s", estimate.tmin}, {"tstep_s", estimate.tstep}};
            Index row = 0, sample = 0;
            const double peak = estimate.data.cwiseAbs().maxCoeff(&row, &sample);
            if (peak > 0) {
                report["peak_row"] = static_cast<int>(row);
                report["peak_time_s"] = estimate.tmin + static_cast<double>(sample) * estimate.tstep;
                report["peak_value"] = estimate.data(row, sample);
                if (space >= 0) {
                    const auto& src = spaces[space];
                    const int vertex = estimate.vertices[static_cast<std::size_t>(row)].value();
                    if (vertex < 0 || vertex >= src.rr.rows() || !src.rr.row(vertex).allFinite())
                        return parser.fail("format", "The source peak is outside its mesh or grid.");
                    int frame = src.coord_frame;
                    auto position = src.rr.row(vertex).transpose().eval();
                    if (useMri && frame != FIFFV_COORD_MRI) {
                        const auto& trans = inverseOperator.mri_head_t;
                        if (frame != FIFFV_COORD_HEAD || trans.from != FIFFV_COORD_MRI || trans.to != FIFFV_COORD_HEAD || !mne::is_finite(trans.invtrans))
                            return parser.fail("format", "Missing MRI to head transform for --mricoord.");
                        const Vec3<float> mri = transform_point(trans.invtrans, {position[0], position[1], position[2]});
                        position << mri[0], mri[1], mri[2];
                        frame = FIFFV_COORD_MRI;
                    }
                    report["fiff_coord_frame"] = frame;
                    report["peak_vertex"] = vertex;
                    report["peak_position_m"] = JSONArray{position[0], position[1], position[2]};
                    if (useMri)
                        Log::info("Peak at vertex {} in {}: ({}, {}, {}) m in MRI coordinates", vertex, path, position[0], position[1], position[2]);
                }
            }
            if (!labels.empty()) {
                JSONArray names;
                for (const auto& label : labels)
                    names += label;
                report["labels"] = names;
            }
            if (!reserveOutput(path))
                return parser.fail("usage", std::format("Choose distinct input and output paths. Conflict at {}.", path));
            if (!estimate.write(path_from_utf8(path)))
                return parser.fail("io", std::format("Failed to write STC file: {}", path));
            Log::info("  Wrote {} ({} rows, {} time points)", path, estimate.data.rows(), estimate.data.cols());
            files += report;
            return 0;
        };
        if (!labelDir.empty()) {
            //-----------------------------------------------------------------------------------------------------
            // Label directory mode: compute average waveform for each label
            //-----------------------------------------------------------------------------------------------------
            Log::info("\nProcessing label directory: {}", labelDir);

            StringList labelNames;
            SourceEstimate stc = processLabelDir(labelDir, inverseOperator,
                                                 inputData, tmin, tstep,
                                                 lambda2, method, curNave, labelNames, parser.is_set("align_z"), skipped);

            if (stc.empty()) {
                return parser.fail("computation", "Error: Label directory processing failed.");
            }

            // Write the STC result
            // Ensure output has proper extension
            std::string stcOut = curOutName;
            if (!stcOut.ends_with(".stc")) {
                stcOut += "-lh.stc";
            }

            if (const int code = saveEstimate(stc, stcOut, "label_means", -1, labelNames))
                return code;
            if (!labelListName.empty() && setsWritten == 1) {
                if (!reserveOutput(labelListName))
                    return parser.fail("usage", "Use a unique path for --labellist.");
                std::string text;
                for (const auto& label : labelNames)
                    text += label + "\n";
                if (const auto status = write_text_file(path_from_utf8(labelListName), text); !status)
                    return parser.fail(status.error());
            }
        } else if (!labelFiles.empty()) {
            //-----------------------------------------------------------------------------------------------------
            // Individual label mode: process each label file separately
            //-----------------------------------------------------------------------------------------------------
            bool produced = false;
            for (const std::string& labelFile : labelFiles) {
                Log::info("\nProcessing label: {}", labelFile);

                SourceEstimate stc = processLabel(labelFile, inverseOperator,
                                                  inputData, tmin, tstep,
                                                  lambda2, method, curNave, pickNormal);

                if (stc.empty()) {
                    skipped += labelFile;
                    Log::warning("Warning: Skipping label {} (no result).", labelFile);
                    continue;
                }

                // Compose output file name
                std::string tag = (method == "dSPM") ? "spm" : "mne";
                if (method == "sLORETA")
                    tag = "sloreta";
                std::string stcOut;
                if (!curOutName.empty() && labelFiles.size() == 1) {
                    stcOut = curOutName;
                } else {
                    stcOut = !curOutName.empty() && (!outName.empty() || (!isRaw && processAllSets))
                        ? curOutName + "-" + stemOf(labelFile)
                        : directoryOf(labelFile) + "/" + stemOf(labelFile) + "-" + tag;
                    // Determine hemisphere suffix
                    int hemi = labelHemisphere(labelFile);
                    if (hemi == 0) {
                        stcOut += "-lh.stc";
                    } else {
                        stcOut += "-rh.stc";
                    }
                }

                const int hemi = labelHemisphere(labelFile);
                if (const int code = saveEstimate(stc, stcOut, hemi == 0 ? "lh" : "rh", hemi, {fileNameOf(labelFile)}))
                    return code;
                produced = true;
            }
            if (!produced)
                return parser.fail("format", "No requested label contained a usable source.");
        } else {
            //-----------------------------------------------------------------------------------------------------
            // Full source space mode: compute inverse for all sources
            //-----------------------------------------------------------------------------------------------------
            Log::info("\nComputing full source space inverse...");

            MinimumNorm minimumNorm(inverseOperator, lambda2, method);
            minimumNorm.doInverseSetup(curNave, pickNormal);

            SourceEstimate stc = minimumNorm.calculateInverse(mne::MatrixView<const double>(inputData.data(), static_cast<std::size_t>(inputData.rows()), static_cast<std::size_t>(inputData.cols())), tmin, tstep, pickNormal);

            if (stc.empty()) {
                return parser.fail("computation", "Error: Full source space inverse computation failed.");
            }

            // Compose output base name
            std::string stcOut;
            if (!curOutName.empty()) {
                stcOut = curOutName;
                // Strip hemisphere suffix if user provided one
                if (stcOut.ends_with("-lh.stc") || stcOut.ends_with("-rh.stc"))
                    stcOut.resize(stcOut.size() - 7);
            } else {
                std::string tag = (method == "dSPM") ? "spm" : "mne";
                if (method == "sLORETA")
                    tag = "sloreta";
                stcOut = directoryOf(inName) + "/" + stemOf(inName) + "-" + tag;
            }

            if (stc.data.rows() != inverseOperator.nsource || stc.vertices != spaces.all_vertices())
                return parser.fail("format", "The STC rows do not match the ordered inverse vertices.");
            if (grid)
                return saveEstimate(stc, stcOut + "-vl.stc", spaces[0].type == FIFFV_MNE_SPACE_VOLUME ? "volume" : "discrete", 0, {});
            Index first = 0;
            for (int h = 0; h < 2; ++h) {
                const auto& vertices = spaces[h].vertno;
                const auto count = std::ssize(vertices);
                if (count == 0)
                    continue;
                SourceEstimate part(stc.data.middleRows(first, count), vertices, stc.tmin, stc.tstep);
                if (const int code = saveEstimate(part, stcOut + (h == 0 ? "-lh.stc" : "-rh.stc"), h == 0 ? "lh" : "rh", h, {}))
                    return code;
                first += count;
            }
        }

        return 0;
    };

    //=========================================================================================================
    // Detect and read input data (raw or evoked), then process
    //=========================================================================================================


    if (isRaw) {
        Log::info("\nReading raw data file: {}", inName);

        if (nave <= 0)
            nave = 1;
        Log::info("  nave = {}", nave);

        auto rawRead = read_raw_fif(path_from_utf8(inName));
        if (!rawRead)
            return parser.fail(rawRead.error());
        Raw& raw = *rawRead;

        // Pick the raw channels of the inverse operator, in the operator's channel order
        const StringList& invChNames = inverseOperator.noise_cov.names;
        std::vector<int> picks(static_cast<Index>(invChNames.size()));
        for (int i = 0; i < static_cast<int>(invChNames.size()); ++i) {
            picks[i] = mne::channel_index(raw.info.ch_names, invChNames[i]);
            if (picks[i] < 0) {
                return parser.fail("format", std::format("Error: The raw data has no channel {} of the inverse operator.", invChNames[i]));
            }
        }

        Log::info("  Picked {} channels from raw data", static_cast<int>(picks.size()));

        // Activate projectors
        for (int k = 0; k < std::ssize(raw.info.projs); ++k) {
            raw.info.projs[k].active = true;
        }

        // Read the full raw segment
        mne::Matrix<double> inputData;
        std::vector<double> times;
        if (!raw.read_raw_segment(inputData, times, raw.first_samp, raw.last_samp, picks)) {
            return parser.fail("io", "Error: Failed to read raw data segment.");
        }

        float tstep = 1.0f / raw.info.sfreq;
        float tmin = static_cast<float>(raw.first_samp) * tstep;

        Log::info("  Read {} samples ({} channels)", static_cast<int>(static_cast<Eigen::Index>(inputData.extent(1))), static_cast<int>(static_cast<Eigen::Index>(inputData.extent(0))));

        int result = processInverseResults(Eigen::Map<const Eigen::MatrixXd>(inputData.data_handle(), static_cast<Eigen::Index>(inputData.extent(0)), static_cast<Eigen::Index>(inputData.extent(1))), tmin, tstep, nave, outName);
        if (result != 0)
            return result;

    } else {
        //-----------------------------------------------------------------------------------------------------
        // Read all evoked data sets
        //-----------------------------------------------------------------------------------------------------
        Log::info("\nReading evoked data file: {}", inName);

        Evoked::Baseline baseline;
        if (doBaseline) {
            baseline = std::pair(bmin, bmax);
        }
        auto read = read_evokeds(path_from_utf8(inName), {}, baseline);
        if (!read) {
            return parser.fail(read.error());
        }
        EvokedSet& evokedSet = *read;

        if (evokedSet.evoked.empty()) {
            return parser.fail("format", std::format("Error: No evoked data sets found in {}", inName));
        }

        // Determine which sets to process
        std::vector<int> setsToProcess;
        if (processAllSets) {
            Log::info("  Found {} evoked data set(s):", static_cast<int>(evokedSet.evoked.size()));
            for (int i = 0; i < std::ssize(evokedSet.evoked); ++i) {
                Log::info("    [{}] {}", i, evokedSet.evoked[i].comment);
                setsToProcess.push_back(i);
            }
        } else {
            if (setNo < 0 || setNo >= std::ssize(evokedSet.evoked)) {
                return parser.fail("usage", std::format("Error: Set {} out of range (file has {} sets, 0-{})", setNo, static_cast<int>(evokedSet.evoked.size()), static_cast<int>(evokedSet.evoked.size()) - 1));
            }
            setsToProcess.push_back(setNo);
        }

        // Process each selected evoked set
        for (int setIdx : setsToProcess) {
            const Evoked& evoked = evokedSet.evoked[setIdx];
            const std::string& setComment = evoked.comment;
            const std::string commentTag = sanitizeForFilename(setComment);

            Log::info("\n=== Evoked set {}: \"{}\" ===", setIdx, setComment);

            int curNave = (nave > 0) ? nave : evoked.nave;
            Log::info("  nave = {}", curNave);

            // The input can contain more channels in a different order than the inverse.
            const auto& names = inverseOperator.noise_cov.names;
            MatrixXd inputData(std::ssize(names), static_cast<Eigen::Index>(evoked.data.extent(1)));
            for (int k = 0; k < std::ssize(names); ++k) {
                const int channel = mne::channel_index(evoked.info.ch_names, names[k]);
                if (channel < 0 || channel >= static_cast<Eigen::Index>(evoked.data.extent(0)))
                    return parser.fail("format", std::format("Missing inverse channel {} in set {}.", names[k], setIdx));
                inputData.row(k) = Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).row(channel);
            }
            if (evoked.times.size() == 0)
                return parser.fail("format", "Empty response time axis.");
            const float tmin = evoked.times[0];
            const float tstep = 1.0f / evoked.info.sfreq;
            Log::info("  Read {} time points ({} channels)", static_cast<int>(inputData.cols()), static_cast<int>(inputData.rows()));

            // Compose per-set output name with set description
            std::string setOutName;
            if (!outName.empty()) {
                setOutName = std::format("{}-{}", outName, commentTag);
            } else {
                std::string tag = (method == "dSPM") ? "spm" : "mne";
                if (method == "sLORETA")
                    tag = "sloreta";
                setOutName = std::format("{}/{}-{}-{}", directoryOf(inName), stemOf(inName), tag, commentTag);
            }

            int result = processInverseResults(inputData, tmin, tstep, curNave, setOutName);
            if (result != 0)
                return result;
        }
    }

    Log::info("\nFinished.");
    parser.print_result(JSONObject{{"files", files},
                                   {"input", isRaw ? "raw" : "evoked"},
                                   {"channels", static_cast<int>(inverseOperator.noise_cov.names.size())},
                                   {"sources", inverseOperator.nsource},
                                   {"method", method},
                                   {"snr", snr},
                                   {"normal", pickNormal || inverseOperator.isFixedOrient()},
                                   {"sets", setsWritten},
                                   {"skipped_labels", skipped}});
    return 0;
}
