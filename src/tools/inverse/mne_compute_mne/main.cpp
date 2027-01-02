//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2001
 * @brief    Implements mne_compute_mne application.
 *           Port of the original MNE-C mne_compute_mne by Matti Hamalainen.
 *
 *           Computes MNE, dSPM, or sLORETA source estimates from evoked data
 *           using a pre-computed inverse operator.  Outputs STC files.
 *
 *           Supports advanced options from the original SVN MNE-C tool including
 *           time-collapsing (max/L1/L2), output scaling, baseline correction,
 *           forward-as-data mode, label-based output, and measurement ID matching.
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

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <set>
#include <limits>
#include <string>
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

// Collapse modes (matching SVN MNE-C)
constexpr auto COLLAPSE_MAX = 1;
constexpr auto COLLAPSE_L1 = 2;
constexpr auto COLLAPSE_L2 = 3;

//=============================================================================================================
// HELPERS
//=============================================================================================================

/**
 * @brief Format a number like QTextStream in scientific notation with precision 6.
 */
static std::string sci(double value)
{
    return std::format("{:.6e}", value);
}

/**
 * @brief Parse a number like QString::toDouble(): 0 if the text is not a number.
 */
static double toDouble(const std::string& text)
{
    return to_double(text).value_or(0.0);
}

/**
 * @brief Parse a number like QString::toFloat(): 0 if the text is not a number.
 */
static float toFloat(const std::string& text)
{
    return static_cast<float>(toDouble(text));
}

/**
 * @brief Parse a number like QString::toInt(): 0 if the text is not an integer.
 */
static int toInt(const std::string& text)
{
    return to_int(text).value_or(0);
}

/**
 * @brief The file name without its last extension, like QFileInfo::completeBaseName().
 */
static std::string completeBaseName(const std::string& file)
{
    const std::string name = utf8_from_path(path_from_utf8(file).filename());
    const std::size_t dot = name.rfind('.');
    return dot == std::string::npos ? name : name.substr(0, dot);
}

/**
 * @brief The directory of a file, "." if it has none, like QFileInfo::path().
 */
static std::string dirPath(const std::string& file)
{
    const std::filesystem::path parent = path_from_utf8(file).parent_path();
    return parent.empty() ? std::string(".") : utf8_from_path(parent);
}

/**
 * @brief Collapse source estimate data across time to a single frame.
 *
 * Matches SVN MNE-C collapse_data() semantics:
 *   COLLAPSE_MAX: keep value with maximum absolute value (preserving sign)
 *   COLLAPSE_L1:  mean absolute value across time
 *   COLLAPSE_L2:  RMS (root mean square) across time
 *
 * The collapsed single-column result replaces all columns (replicated).
 *
 * @param[in,out] data   Source data matrix (nSources x nTimes), modified in place.
 * @param[in]     mode   Collapse mode: COLLAPSE_MAX, COLLAPSE_L1, or COLLAPSE_L2.
 */
static void collapseData(MatrixXd& data, int mode)
{
    int nSources = data.rows();
    int nTimes = data.cols();
    VectorXd collapsed(nSources);

    for (int s = 0; s < nSources; ++s) {
        switch (mode) {
            case COLLAPSE_MAX: {
                // Keep value with maximum absolute value (preserving sign)
                int maxIdx = 0;
                double maxAbs = 0.0;
                for (int t = 0; t < nTimes; ++t) {
                    double absVal = std::abs(data(s, t));
                    if (absVal > maxAbs) {
                        maxAbs = absVal;
                        maxIdx = t;
                    }
                }
                collapsed(s) = data(s, maxIdx);
                break;
            }
            case COLLAPSE_L1:
                // Mean absolute value
                collapsed(s) = data.row(s).cwiseAbs().sum() / nTimes;
                break;
            case COLLAPSE_L2:
                // Root mean square
                collapsed(s) = std::sqrt(data.row(s).squaredNorm() / nTimes);
                break;
        }
    }

    // Replicate collapsed column to all time points
    for (int t = 0; t < nTimes; ++t) {
        data.col(t) = collapsed;
    }
}

/**
 * @brief Scale source estimate data.
 *
 * Matches SVN MNE-C scale_currents():
 *   scaleTo > 0: scale so global max abs = scaleTo
 *   scaleBy != 0: multiply all data by scaleBy
 *   siCurrents: no scaling (raw SI-unit currents)
 *
 * @param[in,out] data        Source data matrix, modified in place.
 * @param[in]     scaleTo     Scale so max abs value = this (default 50.0, 0 = disabled).
 * @param[in]     scaleBy     Multiply all data by this factor (0 = disabled).
 * @param[in]     siCurrents  If true, no scaling at all.
 */
static void scaleData(MatrixXd& data, double scaleTo, double scaleBy, bool siCurrents)
{
    if (siCurrents) {
        Log::info("  Output: SI-unit currents (no scaling).");
        return;
    }
    if (scaleBy != 0.0) {
        Log::info("  Scaling data by {:.6e}", scaleBy);
        data *= scaleBy;
        return;
    }
    if (scaleTo > 0.0) {
        double maxAbs = data.cwiseAbs().maxCoeff();
        if (maxAbs > 0.0) {
            double factor = scaleTo / maxAbs;
            Log::info("  Scaling data so max = {:.1f} (factor = {:.6e})", scaleTo, factor);
            data *= factor;
        }
    }
}

/**
 * @brief Read per-channel baseline values from a text file.
 *
 * File format: one line per channel with "channel_name baseline_value"; the value is the last word, so channel
 * names may contain spaces ("MEG 0113"). Lines starting with '#' are ignored.
 *
 * @param[in]  fileName    Path to the baselines file.
 * @param[in]  ch_names    Channel names from the evoked data.
 * @param[out] baselines   Baseline values per channel (0 for channels not found).
 * @return true on success.
 */
static bool readBaselines(const std::string& fileName,
                          const StringList& ch_names,
                          VectorXd& baselines)
{
    std::ifstream file(path_from_utf8(fileName));
    if (!file) {
        Log::warning("  WARNING: Could not open baselines file {}", fileName);
        return false;
    }

    baselines = VectorXd::Zero(static_cast<Eigen::Index>(ch_names.size()));
    int nFound = 0;
    std::set<int> selected;
    std::string rawLine;
    while (std::getline(file, rawLine)) {
        const std::string_view line = trimmed(rawLine);
        if (line.empty() || line.starts_with('#'))
            continue;
        const std::vector<std::string_view> parts = split_whitespace(line);
        if (parts.size() >= 2) {
            const std::string_view name = trimmed(line.substr(0, static_cast<std::size_t>(parts.back().data() - line.data())));
            const int idx = mne::channel_index(ch_names, std::string(name));
            if (idx >= 0) {
                const auto value = to_double(parts.back());
                if (!value || !std::isfinite(*value) || !selected.insert(idx).second)
                    return false;
                baselines(idx) = *value;
                nFound++;
            }
        } else {
            return false;
        }
    }
    if (!file.eof() || nFound == 0)
        return false;
    file.close();
    Log::info("  Read {} baseline values from {}", nFound, fileName);
    return true;
}

/**
 * @brief Write label-based ASCII output for source estimates.
 *
 * Matches SVN MNE-C process_labels() output format.
 *
 * @param[in] label       The label with vertex indices and positions.
 * @param[in] stcData     Full source estimate data (nSources x nTimes).
 * @param[in] vertno      Vertex numbers for the relevant hemisphere.
 * @param[in] hemiOffset  Row offset in stcData for this hemisphere.
 * @param[in] times       Time vector (in seconds).
 * @param[in] outputFile  Output file path.
 * @param[in] labelCoords Include source coordinates.
 * @param[in] timeBytime  Time-by-time layout (transpose).
 * @return true on success.
 */
static bool writeLabelOutput(const Label& label,
                             const MatrixXd& stcData,
                             const std::vector<VertexIndex>& vertno,
                             int hemiOffset,
                             const VectorXd& times,
                             const std::string& outputFile,
                             bool labelCoords,
                             bool timeBytime)
{
    // Find label vertices in the source space
    std::vector<int> srcIdx;       // indices into stcData rows
    std::vector<int> labelVertIdx; // indices into label.vertices

    for (int lv = 0; lv < label.vertices.size(); ++lv) {
        const VertexIndex vno(label.vertices(lv));
        for (int sv = 0; sv < std::ssize(vertno); ++sv) {
            if (vertno[static_cast<std::size_t>(sv)] == vno) {
                srcIdx.push_back(hemiOffset + sv);
                labelVertIdx.push_back(lv);
                break;
            }
        }
    }

    if (srcIdx.empty()) {
        Log::info("  WARNING: No vertices found in label {} for this hemisphere.", label.name);
        return false;
    }

    std::ofstream out(path_from_utf8(outputFile));
    if (!out) {
        Log::warning("  WARNING: Could not open label output file {}", outputFile);
        return false;
    }

    const int nTimes = static_cast<int>(stcData.cols());
    const int nSrc = static_cast<int>(srcIdx.size());

    if (timeBytime) {
        // Time-by-time layout: rows = time, columns = vertices
        // Header with vertex numbers
        if (labelCoords) {
            out << "# Vertex:";
            for (int i = 0; i < nSrc; ++i)
                out << "\t" << label.vertices(labelVertIdx[i]);
            out << "\n";
            out << "# X(mm):";
            for (int i = 0; i < nSrc; ++i)
                out << "\t" << sci(label.pos(labelVertIdx[i], 0) * 1000.0);
            out << "\n";
            out << "# Y(mm):";
            for (int i = 0; i < nSrc; ++i)
                out << "\t" << sci(label.pos(labelVertIdx[i], 1) * 1000.0);
            out << "\n";
            out << "# Z(mm):";
            for (int i = 0; i < nSrc; ++i)
                out << "\t" << sci(label.pos(labelVertIdx[i], 2) * 1000.0);
            out << "\n";
        }
        // Data rows: time value1 value2 ...
        for (int t = 0; t < nTimes; ++t) {
            out << sci(times(t) * 1000.0);
            for (int i = 0; i < nSrc; ++i)
                out << "\t" << sci(stcData(srcIdx[i], t));
            out << "\n";
        }
    } else {
        // Point-by-point layout (default): rows = vertices, columns = time
        // First row: times
        out << "# Time(ms):";
        for (int t = 0; t < nTimes; ++t)
            out << "\t" << sci(times(t) * 1000.0);
        out << "\n";

        // Data rows: vertex [x y z] value1 value2 ...
        for (int i = 0; i < nSrc; ++i) {
            out << label.vertices(labelVertIdx[i]);
            if (labelCoords) {
                out << "\t" << sci(label.pos(labelVertIdx[i], 0) * 1000.0)
                    << "\t" << sci(label.pos(labelVertIdx[i], 1) * 1000.0)
                    << "\t" << sci(label.pos(labelVertIdx[i], 2) * 1000.0);
            }
            for (int t = 0; t < nTimes; ++t)
                out << "\t" << sci(stcData(srcIdx[i], t));
            out << "\n";
        }
    }

    out.close();
    if (!out)
        return false;
    Log::info("  Label output: {} vertices, {} times -> {}", nSrc, nTimes, outputFile);
    return true;
}

/**
 * @brief Write a dipole snapshot file at a specific time.
 *
 * Matches SVN MNE-C write_mne_dip() output format:
 * Each source is a dipole with position, orientation, and amplitude.
 *
 * @param[in] fileName    Output file path.
 * @param[in] stcData     Full source estimate data (nSources x nTimes).
 * @param[in] src          Source space (for vertex positions and normals).
 * @param[in] vertno      Vertex numbers per hemisphere.
 * @param[in] timeIdx     Time index to extract.
 * @param[in] time_ms     Time value in ms (for header).
 * @return true on success.
 */
static bool writeDipFile(const std::string& fileName,
                         const MatrixXd& stcData,
                         const SourceSpaces& src,
                         const std::vector<std::vector<VertexIndex>>& vertno,
                         int timeIdx,
                         double time_ms)
{
    std::ofstream out(path_from_utf8(fileName));
    if (!out) {
        Log::warning("  WARNING: Could not open dipole output file {}", fileName);
        return false;
    }

    out << "# Dipole snapshot at " << sci(time_ms) << " ms\n";
    out << "# vertex x(m) y(m) z(m) nx ny nz amplitude\n";

    int row = 0;
    for (int h = 0; h < std::ssize(vertno) && h < std::ssize(src); ++h) {
        const auto& hemi = src[h];
        for (int v = 0; v < std::ssize(vertno[h]); ++v, ++row) {
            const int vno = vertno[h][static_cast<std::size_t>(v)].value();
            double amp = stcData(row, timeIdx);

            // Get vertex position and normal from the hemisphere
            float px = 0, py = 0, pz = 0;
            float nx = 0, ny = 0, nz = 1;
            if (vno < 0 || vno >= hemi.rr.rows() || vno >= hemi.nn.rows() || !hemi.rr.row(vno).allFinite() || !hemi.nn.row(vno).allFinite())
                return false;
            if (vno < hemi.rr.rows()) {
                px = hemi.rr(vno, 0);
                py = hemi.rr(vno, 1);
                pz = hemi.rr(vno, 2);
                if (vno < hemi.nn.rows()) {
                    nx = hemi.nn(vno, 0);
                    ny = hemi.nn(vno, 1);
                    nz = hemi.nn(vno, 2);
                }
            }

            out << vno << "\t"
                << sci(px) << "\t" << sci(py) << "\t" << sci(pz) << "\t"
                << sci(nx) << "\t" << sci(ny) << "\t" << sci(nz) << "\t"
                << sci(amp) << "\n";
        }
    }

    out.close();
    if (!out)
        return false;
    Log::info("  Dipole snapshot: {} sources at {:.1f} ms -> {}", row, time_ms, fileName);
    return true;
}

/**
 * @brief Computes the data the regularised minimum-norm model predicts, as MNE-C's compute_mne_at.
 *
 * The whitened and projected data are expanded in the eigenfields, each component is weighted by
 * sing^2 / (sing^2 + lambda2), and the result is dewhitened. The prediction does not depend on the
 * noise normalisation or on how the source orientations are combined.
 *
 * @param[in] inv     Inverse operator prepared for the data's nave and lambda2.
 * @param[in] data    Data of the inverse operator's channels (nChannels x nTimes).
 * @return The predicted data (nChannels x nTimes).
 */
static MatrixXd predictedData(const InverseOperator& inv, const MatrixXd& data)
{
    const Eigen::Map<const Eigen::MatrixXd> fields(inv.eigen_fields.data.data_handle(), static_cast<Eigen::Index>(inv.eigen_fields.data.extent(0)), static_cast<Eigen::Index>(inv.eigen_fields.data.extent(1)));
    const VectorXd weights = inv.sing.cwiseProduct(inv.reginv);
    const MatrixXd whitened = fields.transpose() * (weights.asDiagonal() * (fields * (inv.whitener * (Eigen::Map<const Eigen::MatrixXd>(inv.proj.data_handle(), static_cast<Eigen::Index>(inv.proj.extent(0)), static_cast<Eigen::Index>(inv.proj.extent(1))) * data))));
    if (inv.noise_cov.diag) {
        return Eigen::Map<const Eigen::MatrixXd>(inv.noise_cov.data.data_handle(), static_cast<Eigen::Index>(inv.noise_cov.data.extent(0)), static_cast<Eigen::Index>(inv.noise_cov.data.extent(1))).col(0).cwiseSqrt().asDiagonal() * whitened;
    }
    const VectorXd root = Eigen::Map<const Eigen::VectorXd>(inv.noise_cov.eig.data(), std::ssize(inv.noise_cov.eig)).cwiseMax(0.0).cwiseSqrt();
    // The whitener is diag(1 / sqrt(eig)) * eigvec, so eigvec^T * diag(sqrt(eig)) undoes it
    return Eigen::Map<const Eigen::MatrixXd>(inv.noise_cov.eigvec.data_handle(), static_cast<Eigen::Index>(inv.noise_cov.eigvec.extent(0)), static_cast<Eigen::Index>(inv.noise_cov.eigvec.extent(1))).transpose() * (root.asDiagonal() * whitened);
}

//=============================================================================================================

/**
 * @brief Writes predicted sensor data as a text file, one row per channel and one column per time point.
 *
 * @param[in] fileName    Output file path.
 * @param[in] predicted   Predicted data (nChannels x nTimes).
 * @param[in] timesVec    Time vector in seconds.
 * @return true on success.
 */
static bool writePredictedData(const std::string& fileName,
                               const MatrixXd& predicted,
                               const VectorXd& timesVec)
{
    Log::info("  Predicted data: {} channels, {} time points", static_cast<int>(predicted.rows()), static_cast<int>(predicted.cols()));

    std::ofstream out(path_from_utf8(fileName));
    if (!out) {
        Log::warning("  WARNING: Could not open predicted data output file {}", fileName);
        return false;
    }

    out << "# Predicted sensor data (regularised minimum-norm model)\n";
    out << "# " << predicted.rows() << " channels x " << predicted.cols() << " time points\n";
    out << "# Time(ms):";
    for (int t = 0; t < static_cast<int>(predicted.cols()); ++t)
        out << "\t" << sci(timesVec(t) * 1000.0);
    out << "\n";
    for (int c = 0; c < static_cast<int>(predicted.rows()); ++c) {
        for (int t = 0; t < static_cast<int>(predicted.cols()); ++t) {
            if (t > 0)
                out << "\t";
            out << sci(predicted(c, t));
        }
        out << "\n";
    }
    out.close();
    if (!out)
        return false;
    Log::info("  Predicted data written to {}", fileName);
    return true;
}

//=============================================================================================================
// HELPER: compose output STC file name
//=============================================================================================================

[[maybe_unused]] static std::string composeStcName(const std::string& measFile, const std::string& method,
                                                   int setNo, const std::string& hemi)
{
    std::string base = completeBaseName(measFile);
    const std::string dir = dirPath(measFile);

    // Remove -ave or -evoked suffix if present
    if (base.ends_with("-ave") || base.ends_with("-evoked")) {
        base = base.substr(0, base.rfind('-'));
    }

    std::string suffix;
    if (method == "MNE") {
        suffix = "-mne";
    } else if (method == "dSPM") {
        suffix = "-dspm";
    } else if (method == "sLORETA") {
        suffix = "-sloreta";
    } else {
        suffix = "-" + to_lower(method);
    }

    if (setNo > 0) {
        suffix += std::format("-set{}", setNo + 1);
    }

    return dir + "/" + base + suffix + "-" + hemi + ".stc";
}

//=============================================================================================================
// MAIN
//=============================================================================================================

/**
 * The function main marks the entry point of the mne_compute_mne application.
 * This is a port of the original MNE-C mne_compute_mne by Matti Hamalainen.
 *
 * It reads evoked data and an inverse operator, then computes minimum norm
 * (MNE/dSPM/sLORETA) source estimates. Results are written as STC files.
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
        "Compute MNE/dSPM/sLORETA source estimates from evoked data.\n"
        "Port of the original MNE-C mne_compute_mne by Matti Hamalainen.\n\n"
        "Reads evoked data and an inverse operator, applies the minimum\n"
        "norm estimate, and writes STC output files.\n\n"
        "Default method is MNE (bare minimum norm estimate).\n"
        "Use --spm for dSPM or --sLORETA for sLORETA noise normalization.");
    parser.add_help_option();
    parser.add_version_option();

    // --- Core options ---

    // --inv: Inverse operator file
    parser.add_option({{"inv"}, "The inverse operator file.", "file", {}, CommandLineValueInfo::input_file(true)});

    // --meas: Input measurement (evoked data) file
    parser.add_option({{"meas"}, "The evoked data (measurement) file.", "file", {}, CommandLineValueInfo::input_file()});

    // --fwd: Forward solution file (use forward as synthetic data instead of --meas)
    parser.add_option({{"fwd"}, "Forward solution file. Uses forward solution columns as synthetic data\n"
                                "instead of evoked measurements.",
                       "file",
                       {},
                       CommandLineValueInfo::input_file()});

    // --fwdamp: Source amplitude for forward-as-data mode (nAm, default 50)
    parser.add_option({{"fwdamp"}, "Source amplitude in nAm for --fwd mode (default: 50).", "nAm", "50", CommandLineValueInfo::number()});

    // --set: Data set number (1-based, default 1)
    parser.add_option({{"set"}, "Data set number to use (1-based, default: 1).", "number", "1", CommandLineValueInfo::integer(1)});

    // --snr: SNR value
    parser.add_option({{"snr"}, "Assumed SNR value (default: 3.0).", "value", "3.0", CommandLineValueInfo::number(0)});

    // --nave: Override number of averages
    parser.add_option({{"nave"}, "Override number of averages (default: from data).", "number", {}, CommandLineValueInfo::integer(1)});

    // --- Method options ---

    // --method: Estimation method
    parser.add_option({{"method"}, "Estimation method: MNE, dSPM, or sLORETA (default: MNE).", "method", "MNE", CommandLineValueInfo::one_of({"MNE", "dSPM", "sLORETA"})});

    // --spm (flag for dSPM, matching SVN MNE-C)
    parser.add_option({{"spm"}, "Compute dSPM (statistical parametric map).", {}, {}});

    // --sLORETA (flag for sLORETA, matching SVN MNE-C)
    parser.add_option({{"sLORETA"}, "Use sLORETA noise normalization.", {}, {}});

    // --- Sign and orientation options ---

    // --abs: Output absolute value of current estimates
    parser.add_option({{"abs"}, "Output absolute value of current estimates.", {}, {}});

    // --signed: Preserve current direction sign (into/out of cortex)
    parser.add_option({{"signed"}, "Preserve signed current direction (into/out of cortex).", {}, {}});

    // --picknormalcomp: Pick normal component only
    parser.add_option({{"picknormalcomp"}, "Pick the source component normal to the cortex.", {}, {}});

    // --- Time window ---

    // --tmin: Start time for analysis (ms)
    parser.add_option({{"tmin"}, "Start time for analysis in ms.", "time/ms", {}, CommandLineValueInfo::number()});

    // --tmax: End time for analysis (ms)
    parser.add_option({{"tmax"}, "End time for analysis in ms.", "time/ms", {}, CommandLineValueInfo::number()});

    // --- Baseline correction ---

    // --bmin: Baseline start time (ms)
    parser.add_option({{"bmin"}, "Baseline start time in ms.", "time/ms", {}, CommandLineValueInfo::number()});

    // --bmax: Baseline end time (ms)
    parser.add_option({{"bmax"}, "Baseline end time in ms.", "time/ms", {}, CommandLineValueInfo::number()});

    // --baselines: Per-channel baselines from file (overrides --bmin/--bmax)
    parser.add_option({{"baselines"}, "Per-channel baselines file (one line per channel: name value).", "file", {}, CommandLineValueInfo::input_file()});

    // --- Output options ---

    // --out / --stcout: Output STC base name (optional override)
    parser.add_option({{"out", "stcout"}, "Base name for STC output files (default: derived from --meas).", "basename", {}, CommandLineValueInfo::output_file()});

    // --- Collapse options (collapse time axis to single frame) ---

    // --collapse: Collapse with maximum absolute value
    parser.add_option({{"collapse"}, "Collapse time axis: keep value with max absolute value (per source).", {}, {}});

    // --collapse1: Collapse with L1 norm (mean absolute value)
    parser.add_option({{"collapse1"}, "Collapse time axis with L1 norm (mean absolute value per source).", {}, {}});

    // --collapse2: Collapse with L2 norm (RMS per source)
    parser.add_option({{"collapse2"}, "Collapse time axis with L2 norm (RMS per source).", {}, {}});

    // --- Scaling options ---

    // --scaleto: Scale output so max = value (default 50.0 when not in SI mode)
    parser.add_option({{"scaleto"}, "Scale output so global maximum = value (default: 50.0).", "value", "50.0", CommandLineValueInfo::number(0)});

    // --scaleby: Multiply all output by a factor
    parser.add_option({{"scaleby"}, "Multiply all output values by this factor.", "factor", {}, CommandLineValueInfo::number()});

    // --SIcurrents: Output raw SI-unit currents (no scaling)
    parser.add_option({{"SIcurrents"}, "Output raw SI-unit currents (no scaling applied).", {}, {}});

    // --- Label options ---

    // --label: Restrict to label region(s) (can be specified multiple times)
    parser.add_option({{"label"}, "Label for additional ASCII output with --labeltag (can be repeated).", "file", {}, CommandLineValueInfo::input_file()});

    // --labeltag: Write label-based ASCII output (appends .label to output)
    parser.add_option({{"labeltag"}, "Label tag for ASCII output file. Written as <out>-<tag>-<hemi>.label.", "tag", {}});

    // --labelcoords: Include vertex coordinates in label ASCII output
    parser.add_option({{"labelcoords"}, "Include source coordinates (x,y,z) in label ASCII output.", {}, {}});

    // --labeltimebytime: Time-by-time layout for label ASCII output
    parser.add_option({{"labeltimebytime"}, "Use time-by-time layout for label ASCII output.", {}, {}});

    // --- MUSICDipole output options ---

    // --dip: Output dipole snapshot file
    parser.add_option({{"dip"}, "Write a dipole snapshot file at the time specified by --diptime.", "file", {}, CommandLineValueInfo::output_file()});

    // --diptime: Time for dipole snapshot (ms)
    parser.add_option({{"diptime"}, "Time in ms for the dipole snapshot (requires --dip).", "time/ms", {}, CommandLineValueInfo::number()});

    // --- Predicted data output ---

    // --pred: Write predicted sensor data
    parser.add_option({{"pred"}, "Write the data predicted by the regularised minimum-norm model to a text file.", "file", {}, CommandLineValueInfo::output_file()});

    // --- Time-point extraction ---

    // --pick: Extract source estimate at specific time(s) in ms
    parser.add_option({{"pick"}, "Extract source estimate at this time in ms (can be repeated).", "time/ms", {}, CommandLineValueInfo::number()});

    // --- Matching options ---

    // --nomatch: Do not check measurement ID between inverse operator and evoked
    parser.add_option({{"nomatch"}, "Do not check that inverse operator and data have matching measurement IDs.", {}, {}});

    parser.add_json_option(JSONObject{{"type", "object"},
                                      {"properties",
                                       JSONObject{{"files", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}, {"minItems", 1}}},
                                                  {"skipped_labels", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}}},
                                                  {"sources", JSONObject{{"type", "integer"}}},
                                                  {"channels", JSONObject{{"type", "integer"}}},
                                                  {"samples", JSONObject{{"type", "integer"}}},
                                                  {"method", JSONObject{{"type", "string"}}},
                                                  {"normal", JSONObject{{"type", "boolean"}}},
                                                  {"nave", JSONObject{{"type", "integer"}}},
                                                  {"snr", JSONObject{{"type", "number"}}},
                                                  {"input", JSONObject{{"type", "string"}}},
                                                  {"unit", JSONObject{{"type", "string"}}},
                                                  {"tmin_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}},
                                                  {"tstep_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}},
                                                  {"peak", JSONObject{{"type", "object"}, {"properties", JSONObject{{"source", JSONObject{{"type", "integer"}}}, {"vertex", JSONObject{{"type", "integer"}}}, {"space", JSONObject{{"type", "integer"}}}, {"fiff_coord_frame", JSONObject{{"type", "integer"}}}, {"position_m", JSONObject{{"type", "array"}, {"items", JSONObject{{"type", "number"}}}, {"minItems", 3}, {"maxItems", 3}, {"x-unit", "m"}}}, {"value", JSONObject{{"type", "number"}}}, {"time_s", JSONObject{{"type", "number"}, {"x-unit", "s"}}}}}}}}},
                                      {"required", JSONArray{"files", "skipped_labels", "sources", "channels", "samples", "method", "normal", "nave", "snr", "input", "unit", "tmin_s", "tstep_s", "peak"}}});
    parser.set_effects({"write_file"});

    parser.process(argc, argv, "mne_compute_mne", PROGRAM_VERSION);

    //=========================================================================================================
    // Validate arguments
    //=========================================================================================================

    if (!parser.is_set("inv")) {
        return parser.fail("usage", "Error: --inv option is required.");
    }
    bool useFwdAsData = parser.is_set("fwd");
    if (!parser.is_set("meas") && !useFwdAsData) {
        return parser.fail("usage", "Error: --meas option is required (unless --fwd is used).");
    }

    const std::string invName = parser.value("inv");
    const std::string measName = parser.is_set("meas") ? parser.value("meas") : std::string();
    if (useFwdAsData && parser.is_set("meas"))
        return parser.fail("usage", "Choose either --meas or --fwd.");
    if (toInt(parser.value("set")) < 1 || (parser.is_set("nave") && toInt(parser.value("nave")) < 1))
        return parser.fail("usage", "Use positive integers for --set and --nave.");
    if (parser.is_set("spm") && parser.is_set("sLORETA"))
        return parser.fail("usage", "Choose only one inverse method.");
    if (parser.is_set("abs") && parser.is_set("signed"))
        return parser.fail("usage", "Choose --abs or --signed.");
    if (parser.is_set("diptime") && !parser.is_set("dip"))
        return parser.fail("usage", "Use --diptime with --dip.");
    if (parser.is_set("bmin") != parser.is_set("bmax") || (parser.is_set("bmin") && toDouble(parser.value("bmin")) >= toDouble(parser.value("bmax"))))
        return parser.fail("usage", "Supply both --bmin and --bmax in increasing order.");
    for (const char* option : {"snr", "tmin", "tmax", "diptime", "pick", "scaleby", "scaleto", "bmin", "bmax", "fwdamp"})
        for (const auto& text : parser.values(option)) {
            const auto value = to_double(text);
            if (!value || !std::isfinite(*value))
                return parser.fail("usage", std::format("Choose a finite --{} value.", option));
        }
    const int setNo = toInt(parser.value("set")) - 1; // Convert to 0-based
    double snr = toDouble(parser.value("snr"));
    const float lambda2 = static_cast<float>(1.0 / (snr * snr));
    if (!(snr > 0) || !std::isfinite(lambda2) || lambda2 <= 0)
        return parser.fail("usage", "Use a finite positive --snr for regularization.");

    std::string method = parser.value("method");
    if (parser.is_set("sLORETA")) {
        method = "sLORETA";
    }
    if (parser.is_set("spm")) {
        method = "dSPM";
    }

    // Validate method
    if (method != "MNE" && method != "dSPM" && method != "sLORETA") {
        return parser.fail("usage", std::format("Error: Unknown method {} (must be MNE, dSPM, or sLORETA).", method));
    }

    bool pickNormal = parser.is_set("picknormalcomp") || parser.is_set("signed");
    bool doAbs = parser.is_set("abs");
    bool doSigned = parser.is_set("signed");
    bool nomatch = parser.is_set("nomatch");
    bool siCurrents = parser.is_set("SIcurrents");

    if (static_cast<int>(parser.is_set("collapse")) + static_cast<int>(parser.is_set("collapse1")) + static_cast<int>(parser.is_set("collapse2")) > 1)
        return parser.fail("usage", "Choose one collapse operation.");
    if (parser.is_set("scaleto") && toDouble(parser.value("scaleto")) <= 0)
        return parser.fail("usage", "Use a positive --scaleto value.");
    if (parser.is_set("label") != parser.is_set("labeltag"))
        return parser.fail("usage", "Use --label and --labeltag together for label output.");
    // Parse collapse mode
    int collapseMode = 0;
    if (parser.is_set("collapse"))
        collapseMode = COLLAPSE_MAX;
    if (parser.is_set("collapse1"))
        collapseMode = COLLAPSE_L1;
    if (parser.is_set("collapse2"))
        collapseMode = COLLAPSE_L2;

    if (collapseMode && (parser.is_set("pick") || parser.is_set("dip")))
        return parser.fail("usage", "Choose individual snapshots or a collapse operation. Collapsed values have no sample time.");

    // Parse scaling
    double scaleTo = toDouble(parser.value("scaleto"));
    double scaleBy = 0.0;
    if (parser.is_set("scaleby")) {
        scaleBy = toDouble(parser.value("scaleby"));
        scaleTo = 0.0; // scaleby overrides scaleto
    }

    // Label output options
    bool doLabelTag = parser.is_set("labeltag");
    bool doLabelCoords = parser.is_set("labelcoords");
    bool doLabelTimeByTime = parser.is_set("labeltimebytime");
    const std::string labelTag = doLabelTag ? parser.value("labeltag") : std::string();

    //=========================================================================================================
    // Read inverse operator
    //=========================================================================================================

    Log::info("{}", "");
    Log::info("========================================");
    Log::info("Reading inverse operator from {}...", invName);

    auto invOpRead = InverseOperator::read(path_from_utf8(invName));
    if (!invOpRead) {
        return parser.fail(invOpRead.error());
    }
    InverseOperator& invOp = *invOpRead;

    Log::info("  Inverse operator: {} sources, {} channels", invOp.nsource, invOp.nchan);
    Log::info("  Source orientation: {}", invOp.isFixedOrient() ? "fixed" : "free");

    //=========================================================================================================
    // Read evoked data (or use forward solution as synthetic data)
    //=========================================================================================================

    MatrixXd data;
    float tmin = 0.0f;
    float tstep = 1.0f;
    int nave = 1;
    int nTimes = 0;
    VectorXd timesVec; // Time vector for label output

    if (useFwdAsData) {
        //---------------------------------------------------------------------
        // Forward-as-data mode: use forward matrix columns as synthetic data
        //---------------------------------------------------------------------
        const std::string fwdName = parser.value("fwd");
        double fwdAmp = toDouble(parser.value("fwdamp")) * 1e-9; // nAm -> Am

        Log::info("\nUsing forward solution as synthetic data from {}...", fwdName);
        Log::info("  Source amplitude: {:.1f} nAm", fwdAmp * 1e9);

        auto fwdRead = Forward::read(path_from_utf8(fwdName));
        if (!fwdRead) {
            return parser.fail(fwdRead.error());
        }
        Forward& fwd = *fwdRead;

        MatrixXd pickedData(std::ssize(invOp.noise_cov.names), static_cast<Eigen::Index>(fwd.sol.data.extent(1)));
        for (int channel = 0; channel < static_cast<int>(invOp.noise_cov.names.size()); ++channel) {
            const int fwdChannel = mne::channel_index(fwd.sol.row_names, invOp.noise_cov.names[channel]);
            if (fwdChannel < 0) {
                return parser.fail("usage", std::format("Error: Forward solution is missing inverse-operator channel {}.", invOp.noise_cov.names[channel]));
            }
            pickedData.row(channel) = Eigen::Map<const Eigen::MatrixXd>(fwd.sol.data.data_handle(), static_cast<Eigen::Index>(fwd.sol.data.extent(0)), static_cast<Eigen::Index>(fwd.sol.data.extent(1))).row(fwdChannel) * fwdAmp;
        }

        tstep = 0.001f; // 1 ms per source
        int firstSource = 0;
        int lastSource = static_cast<int>(pickedData.cols()) - 1;
        for (const char* option : {"tmin", "tmax"}) {
            if (parser.is_set(option)) {
                const auto index = to_int(parser.value(option));
                if (!index || *index < 0 || *index > lastSource)
                    return parser.fail("usage", std::format("Use --{} as a forward column from 0 to {}.", option, lastSource));
            }
        }
        if (parser.is_set("tmin") && parser.is_set("tmax") && toInt(parser.value("tmin")) > toInt(parser.value("tmax")))
            return parser.fail("usage", "Choose --tmin no later than --tmax.");
        if (parser.is_set("tmin")) {
            firstSource = std::max(0, std::min(toInt(parser.value("tmin")), lastSource));
        }
        if (parser.is_set("tmax")) {
            lastSource = std::max(firstSource, std::min(toInt(parser.value("tmax")), lastSource));
        }
        nTimes = lastSource - firstSource + 1;
        data = pickedData.middleCols(firstSource, nTimes);
        tmin = firstSource * tstep;
        nave = parser.is_set("nave") ? toInt(parser.value("nave")) : 1;

        Log::info("  Forward synthetic data: {} channels, {} selected sources (time points)", static_cast<int>(data.rows()), nTimes);

        // Time vector for label output
        timesVec.resize(nTimes);
        for (int t = 0; t < nTimes; ++t)
            timesVec(t) = tmin + t * tstep;

    } else {
        //---------------------------------------------------------------------
        // Normal evoked data mode
        //---------------------------------------------------------------------
        Log::info("\nReading evoked data from {} (set {})...", measName, setNo + 1);

        Evoked::Baseline baseline;
        if (parser.is_set("bmin") || parser.is_set("bmax")) {
            float bmin = parser.is_set("bmin") ? toFloat(parser.value("bmin")) / 1000.0f : -1.0f;
            float bmax = parser.is_set("bmax") ? toFloat(parser.value("bmax")) / 1000.0f : -1.0f;
            baseline = std::pair(bmin, bmax);
            Log::info("  Baseline: {:.1f} - {:.1f} ms", bmin * 1000.0f, bmax * 1000.0f);
        }
        auto read = read_evoked(path_from_utf8(measName), setNo, baseline);
        if (!read) {
            return parser.fail(read.error());
        }
        Evoked& evoked = *read;
        if (evoked.times.size() == 0 || static_cast<Eigen::Index>(evoked.data.extent(1)) != std::ssize(evoked.times) || !std::isfinite(evoked.info.sfreq) || evoked.info.sfreq <= 0)
            return parser.fail("format", "The response needs a nonempty time axis and positive sampling rate.");

        Log::info("  Evoked data: {} channels, {} time points", static_cast<int>(static_cast<Eigen::Index>(evoked.data.extent(0))), static_cast<int>(static_cast<Eigen::Index>(evoked.data.extent(1))));
        Log::info("  Comment: {}", evoked.comment);
        Log::info("  Nave: {}", evoked.nave);
        Log::info("  Time range: {:.1f} - {:.1f} ms", evoked.times[0] * 1000.0f, evoked.times[evoked.times.size() - 1] * 1000.0f);

        // Measurement ID matching check (SVN MNE-C --nomatch feature)
        // Compare measurement IDs between inverse operator info and evoked data
        if (!nomatch) {
            if (invOp.info.meas_id.version > 0 && evoked.info.meas_id.version > 0) {
                if (invOp.info.meas_id.version != evoked.info.meas_id.version ||
                    invOp.info.meas_id.machid[0] != evoked.info.meas_id.machid[0] ||
                    invOp.info.meas_id.machid[1] != evoked.info.meas_id.machid[1]) {
                    Log::info("  WARNING: Measurement IDs differ between inverse operator and data.");
                    Log::info("           Use --nomatch to suppress this check.");
                }
            }
        } else {
            Log::info("  Measurement ID matching skipped (--nomatch).");
        }

        // Apply per-channel baselines from file if specified
        if (parser.is_set("baselines")) {
            StringList chNames;
            for (int c = 0; c < static_cast<int>(evoked.info.ch_names.size()); ++c)
                chNames.push_back(evoked.info.ch_names[c]);

            VectorXd baselines;
            if (readBaselines(parser.value("baselines"), chNames, baselines)) {
                for (int c = 0; c < static_cast<Eigen::Index>(evoked.data.extent(0)); ++c) {
                    Eigen::Map<Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).row(c).array() -= baselines(c);
                }
                Log::info("  Applied per-channel baselines from file.");
            } else {
                return parser.fail("format", std::format("Expected unique channels with finite baseline values in {}.", parser.value("baselines")));
            }
        }

        // Override nave if specified
        nave = evoked.nave;
        if (parser.is_set("nave")) {
            nave = toInt(parser.value("nave"));
            Log::info("  Overriding nave to {}", nave);
        }

        // Apply time window if specified
        int tminIdx = 0;
        int tmaxIdx = static_cast<int>(static_cast<Eigen::Index>(evoked.data.extent(1))) - 1;
        if (parser.is_set("tmin")) {
            float tmin_s = toFloat(parser.value("tmin")) / 1000.0f;
            tminIdx = static_cast<int>(evoked.times.size());
            for (int i = 0; i < std::ssize(evoked.times); ++i) {
                if (evoked.times[i] >= tmin_s) {
                    tminIdx = i;
                    break;
                }
            }
            if (tminIdx >= std::ssize(evoked.times))
                return parser.fail("usage", "--tmin is after the last sample.");
            Log::info("  Start time restricted to {:.1f} ms (sample {})", evoked.times[tminIdx] * 1000.0f, tminIdx);
        }
        if (parser.is_set("tmax")) {
            float tmax_s = toFloat(parser.value("tmax")) / 1000.0f;
            tmaxIdx = -1;
            for (int i = static_cast<int>(evoked.times.size()) - 1; i >= 0; --i) {
                if (evoked.times[i] <= tmax_s) {
                    tmaxIdx = i;
                    break;
                }
            }
            if (tmaxIdx < tminIdx)
                return parser.fail("usage", "The selected time window contains no samples.");
            Log::info("  End time restricted to {:.1f} ms (sample {})", evoked.times[tmaxIdx] * 1000.0f, tmaxIdx);
        }

        // A channel selection retains the file order, which can differ from the inverse kernel order.
        nTimes = tmaxIdx - tminIdx + 1;
        data.resize(std::ssize(invOp.noise_cov.names), nTimes);
        for (int i = 0; i < std::ssize(invOp.noise_cov.names); ++i) {
            const auto& name = invOp.noise_cov.names[i];
            const int row = mne::channel_index(evoked.info.ch_names, name);
            if (row < 0 || row >= static_cast<Eigen::Index>(evoked.data.extent(0)))
                return parser.fail("format", std::format("Missing inverse-operator channel {} in the response.", name));
            data.row(i) = Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).row(row).segment(tminIdx, nTimes);
        }
        tmin = evoked.times[tminIdx];
        tstep = 1.f / evoked.info.sfreq;

        // Build time vector for label output
        timesVec.resize(nTimes);
        for (int t = 0; t < nTimes; ++t)
            timesVec(t) = tmin + t * tstep;
    }

    //=========================================================================================================
    // Compute inverse solution
    //=========================================================================================================

    Log::info("\nComputing {} inverse solution (SNR={:.1f}, lambda2={:.4e}, nave={})...", method, snr, lambda2, nave);

    if (nave < 1 || data.rows() == 0 || data.cols() == 0 || !data.allFinite() || !timesVec.allFinite())
        return parser.fail("format", "Expected finite input samples and a positive number of averages.");
    for (const char* option : {"pick", "diptime"})
        for (const auto& text : parser.values(option)) {
            const double index = std::round((toDouble(text) / 1000.0 - tmin) / tstep);
            if (index < 0 || index >= static_cast<double>(data.cols()))
                return parser.fail("usage", std::format("--{} {} ms lies outside the selected samples.", option, text));
        }
    MinimumNorm minimumNorm(invOp, lambda2, method);
    minimumNorm.doInverseSetup(nave, pickNormal);

    SourceEstimate stc = minimumNorm.calculateInverse(mne::MatrixView<const double>(data.data(), static_cast<std::size_t>(data.rows()), static_cast<std::size_t>(data.cols())), tmin, tstep, pickNormal);

    if (stc.empty()) {
        return parser.fail("usage", "Error: Inverse computation returned empty result.");
    }

    Log::info("  Source estimate: {} sources, {} time points", static_cast<int>(stc.data.rows()), static_cast<int>(stc.data.cols()));
    Log::info("  Time range: {:.1f} - {:.1f} ms", stc.tmin * 1000.0f, (stc.tmin + (stc.data.cols() - 1) * stc.tstep) * 1000.0f);

    //=========================================================================================================
    // Post-processing: abs/signed, collapse, scaling
    //=========================================================================================================

    // Apply abs/signed transformations
    if (doAbs) {
        Log::info("  Applying absolute value transform.");
        stc.data = stc.data.cwiseAbs();
    } else if (doSigned) {
        Log::info("  Preserving signed current direction.");
        // Signed: keep data as-is (already signed from fixed orientation)
    }

    // Collapse time axis to single frame
    if (collapseMode > 0) {
        const char* modeNames[] = {"", "max-abs", "L1 (mean-abs)", "L2 (RMS)"};
        Log::info("  Collapsing time axis using {} mode.", modeNames[collapseMode]);
        collapseData(stc.data, collapseMode);
    }

    // Scale output
    if (!siCurrents && parser.is_set("scaleby") && scaleBy == 0.0)
        stc.data.setZero();
    else
        scaleData(stc.data, scaleTo, scaleBy, siCurrents);
    if (!stc.data.allFinite() || stc.data.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max())
        return parser.fail("computation", "Source values are outside the finite STC range. Check units and scaling.");

    //=========================================================================================================
    // Write STC output
    //=========================================================================================================

    // Determine output base name
    std::string stcBase;
    if (parser.is_set("out")) {
        stcBase = parser.value("out");
    } else if (useFwdAsData) {
        // Derive from forward file
        const std::string fwdName = parser.value("fwd");
        std::string base = completeBaseName(fwdName);
        if (base.ends_with("-fwd")) {
            base = base.substr(0, base.rfind('-'));
        }
        stcBase = dirPath(fwdName) + "/" + base + "-fwd-mne";
    } else {
        // Derive from meas file
        std::string base = completeBaseName(measName);
        if (base.ends_with("-ave") || base.ends_with("-evoked")) {
            base = base.substr(0, base.rfind('-'));
        }

        std::string methodSuffix;
        if (method == "MNE")
            methodSuffix = "-mne";
        else if (method == "dSPM")
            methodSuffix = "-dspm";
        else if (method == "sLORETA")
            methodSuffix = "-sloreta";
        else
            methodSuffix = "-" + to_lower(method);

        if (setNo > 0) {
            methodSuffix += std::format("-set{}", setNo + 1);
        }

        stcBase = dirPath(measName) + "/" + base + methodSuffix;
    }

    // Split source estimate into hemispheres and write
    std::vector<std::vector<VertexIndex>> vertno = invOp.src.get_vertno();

    if (stc.vertices != invOp.src.all_vertices() || std::ssize(stc.vertices) != stc.data.rows() || vertno.empty() || vertno.size() > 2 ||
        (vertno.size() == 2 && (invOp.src.hemiOf(0) != 0 || invOp.src.hemiOf(1) != 1)))
        return parser.fail("format", "Expected ordered cortical hemispheres or a single volume or discrete space.");
    if (vertno.size() == 1 && (doLabelTag || parser.is_set("pick") || invOp.src[0].type == FIFFV_MNE_SPACE_SURFACE))
        return parser.fail("format", "Cortical STC, --label and --pick output require both hemispheres.");
    JSONArray files, skipped;
    const std::string unit = !siCurrents && (parser.is_set("scaleby") || scaleTo > 0) ? "scaled" : method == "MNE" ? "A m"
                                                                                                                   : "1";
    JSONObject peak;
    Index peakRow = 0, peakColumn = 0;
    if (stc.data.cwiseAbs().maxCoeff(&peakRow, &peakColumn) > 0.0) {
        const int space = vertno.size() == 2 && peakRow >= std::ssize(vertno[0]) ? 1 : 0;
        const int vertex = stc.vertices[static_cast<std::size_t>(peakRow)].value();
        const auto& src = invOp.src[space];
        if (vertex < 0 || vertex >= src.rr.rows() || !src.rr.row(vertex).allFinite())
            return parser.fail("format", "The peak source has no valid vertex position.");
        peak = JSONObject{{"source", static_cast<int>(peakRow)}, {"space", space}, {"vertex", vertex}, {"fiff_coord_frame", src.coord_frame}, {"position_m", JSONArray{src.rr(vertex, 0), src.rr(vertex, 1), src.rr(vertex, 2)}}, {"value", stc.data(peakRow, peakColumn)}};
        if (!collapseMode)
            peak["time_s"] = timesVec(peakColumn);
    }
    std::set<std::filesystem::path> paths;
    const auto reserveOutput = [&](const std::string& file) {
        const auto target = path_from_utf8(file);
        std::error_code ec;
        for (const char* option : {"inv", "meas", "fwd", "label", "baselines"})
            for (const auto& input : parser.values(option))
                if (std::filesystem::equivalent(target, path_from_utf8(input), ec))
                    return false;
        for (const auto& path : paths)
            if (std::filesystem::equivalent(target, path, ec))
                return false;
        return paths.insert(target.lexically_normal()).second;
    };

    if (vertno.size() >= 2) {
        const int nLh = static_cast<int>(vertno[0].size());
        const int nRh = static_cast<int>(vertno[1].size());

        // Left hemisphere
        if (nLh > 0) {
            const std::string lhFile = stcBase + "-lh.stc";
            Log::info("\nWriting left hemisphere STC to {}...", lhFile);

            MatrixXd lhData = stc.data.topRows(nLh);
            SourceEstimate lhStc(lhData, vertno[0], stc.tmin, stc.tstep);

            if (!reserveOutput(lhFile) || !lhStc.write(path_from_utf8(lhFile))) {
                return parser.fail("io", std::format("Failed to write {}", lhFile));
            } else {
                files += lhFile;
                Log::info("  {} vertices, {} time points", nLh, static_cast<int>(lhData.cols()));
            }
        }

        // Right hemisphere
        if (nRh > 0) {
            const std::string rhFile = stcBase + "-rh.stc";
            Log::info("Writing right hemisphere STC to {}...", rhFile);

            MatrixXd rhData = stc.data.bottomRows(nRh);
            SourceEstimate rhStc(rhData, vertno[1], stc.tmin, stc.tstep);

            if (!reserveOutput(rhFile) || !rhStc.write(path_from_utf8(rhFile))) {
                return parser.fail("io", std::format("Failed to write {}", rhFile));
            } else {
                files += rhFile;
                Log::info("  {} vertices, {} time points", nRh, static_cast<int>(rhData.cols()));
            }
        }

        //=====================================================================================
        // Label-based ASCII output
        //=====================================================================================

        const StringList labelFiles = parser.values("label");
        if (doLabelTag && !labelFiles.empty()) {
            Log::info("\nWriting label-based ASCII output...");

            std::set<int> sides;
            for (const std::string& labelFile : labelFiles) {
                Label label;
                if (!Label::read(path_from_utf8(labelFile), label)) {
                    skipped += labelFile;
                    Log::warning("  WARNING: Could not read label {}", labelFile);
                    continue;
                }
                Log::info("  Label: {} ({} vertices, hemi={})", label.name, static_cast<int>(label.vertices.size()), label.hemi);

                // Determine hemisphere and write
                // hemi: 0 = lh, 1 = rh (Label convention)
                std::vector<VertexIndex> hemiVertno;
                int hemiOffset = 0;
                std::string hemiName;

                if (label.hemi == 0) {
                    hemiVertno = vertno[0];
                    hemiOffset = 0;
                    hemiName = "lh";
                } else if (label.hemi == 1) {
                    hemiVertno = vertno[1];
                    hemiOffset = nLh;
                    hemiName = "rh";
                } else {
                    return parser.fail("format", std::format("Cannot identify the hemisphere of {}.", labelFile));
                }
                std::string outName = std::format("{}-{}-{}.label", stcBase, labelTag, hemiName);
                if (!sides.insert(label.hemi).second)
                    outName = std::format("{}-{}-{}-{}.label", stcBase, labelTag, completeBaseName(labelFile), hemiName);
                if (!reserveOutput(outName) || !writeLabelOutput(label, stc.data, hemiVertno, hemiOffset, timesVec, outName, doLabelCoords, doLabelTimeByTime))
                    return parser.fail("io", std::format("Could not export matching label sources to {}.", outName));
                files += outName;
            }
            if (sides.empty())
                return parser.fail("format", "None of the supplied labels could be read.");
        }
    } else {
        // A volume source space goes to one file, named as MNE-Python's VolSourceEstimate expects
        const std::string outFile = stcBase + "-vl.stc";
        Log::info("\nWriting STC to {}...", outFile);

        if (!reserveOutput(outFile))
            return parser.fail("usage", "Choose distinct input and output paths.");
        files += outFile;
        if (auto written = stc.write(path_from_utf8(outFile)); !written) {
            return parser.fail(written.error());
        }
        Log::info("  {} vertices, {} time points", static_cast<int>(stc.data.rows()), static_cast<int>(stc.data.cols()));
    }

    //=========================================================================================================
    // Dipole snapshot output (--dip / --diptime)
    //=========================================================================================================

    if (parser.is_set("dip")) {
        const std::string dipFile = parser.value("dip");
        double dipTime_ms = parser.is_set("diptime") ? toDouble(parser.value("diptime")) : 0.0;
        double dipTime_s = dipTime_ms / 1000.0;

        // Find nearest time index
        int dipIdx = 0;
        double minDiff = std::abs(timesVec(0) - dipTime_s);
        for (int t = 1; t < timesVec.size(); ++t) {
            double diff = std::abs(timesVec(t) - dipTime_s);
            if (diff < minDiff) {
                minDiff = diff;
                dipIdx = t;
            }
        }
        Log::info("\nWriting dipole snapshot at {:.1f} ms (nearest: {:.1f} ms, idx {})...", dipTime_ms, timesVec(dipIdx) * 1000.0, dipIdx);

        if (!reserveOutput(dipFile) || !writeDipFile(dipFile, stc.data, invOp.src, vertno, dipIdx, timesVec(dipIdx) * 1000.0))
            return parser.fail("io", std::format("Could not write dipole snapshot {}.", dipFile));
        files += dipFile;
    }

    //=========================================================================================================
    // Time-point extraction (--pick)
    //=========================================================================================================

    const StringList pickValues = parser.values("pick");
    if (!pickValues.empty()) {
        Log::info("\nExtracting source estimates at {} time point(s)...", static_cast<int>(pickValues.size()));

        for (const std::string& pickStr : pickValues) {
            double pickTime_ms = toDouble(pickStr);
            double pickTime_s = pickTime_ms / 1000.0;

            // Find nearest time index
            int pickIdx = 0;
            double minDiff = std::abs(timesVec(0) - pickTime_s);
            for (int t = 1; t < timesVec.size(); ++t) {
                double diff = std::abs(timesVec(t) - pickTime_s);
                if (diff < minDiff) {
                    minDiff = diff;
                    pickIdx = t;
                }
            }

            Log::info("  Pick at {:.1f} ms (nearest: {:.1f} ms, idx {})", pickTime_ms, timesVec(pickIdx) * 1000.0, pickIdx);

            // Write per-hemisphere w-like text files
            if (!vertno.empty()) {
                const int nLhV = static_cast<int>(vertno[0].size());

                for (int h = 0; h < std::ssize(vertno); ++h) {
                    const std::string hemiName = vertno.size() == 1 ? "vl" : h == 0 ? "lh"
                                                                                    : "rh";
                    int offset = (h == 0) ? 0 : nLhV;
                    const int nVert = static_cast<int>(vertno[h].size());

                    const std::string pickFile = stcBase + std::format("-pick{:.0f}-{}.w", pickTime_ms, hemiName);
                    if (!reserveOutput(pickFile))
                        return parser.fail("usage", std::format("Repeated or conflicting output {}. Pick distinct millisecond times.", pickFile));
                    std::ofstream out(path_from_utf8(pickFile));
                    if (!out) {
                        return parser.fail("io", std::format("Cannot write {}.", pickFile));
                    }
                    out << "# Source estimate at " << sci(timesVec(pickIdx) * 1000.0) << " ms\n";
                    out << "# vertex value\n";
                    for (int v = 0; v < nVert; ++v) {
                        out << vertno[h][static_cast<std::size_t>(v)].value() << "\t" << sci(stc.data(offset + v, pickIdx)) << "\n";
                    }
                    out.close();
                    if (!out)
                        return parser.fail("io", std::format("Cannot finish writing {}.", pickFile));
                    files += pickFile;
                    Log::info("    {}: {} vertices -> {}", hemiName, nVert, pickFile);
                }
            }
        }
    }

    //=========================================================================================================
    // Predicted data output (--pred)
    //=========================================================================================================

    if (parser.is_set("pred")) {
        const std::string predFile = parser.value("pred");
        Log::info("\nComputing predicted sensor data...");

        if (!reserveOutput(predFile) || !writePredictedData(predFile, predictedData(minimumNorm.getPreparedInverseOperator(), data), timesVec))
            return parser.fail("io", std::format("Cannot write predicted data to {}.", predFile));
        files += predFile;
    }

    Log::info("\nDone.");

    parser.print_result(JSONObject{{"files", files},
                                   {"skipped_labels", skipped},
                                   {"sources", invOp.nsource},
                                   {"channels", static_cast<int>(data.rows())},
                                   {"samples", static_cast<int>(stc.data.cols())},
                                   {"method", method},
                                   {"normal", invOp.isFixedOrient() || pickNormal},
                                   {"nave", nave},
                                   {"snr", snr},
                                   {"input", useFwdAsData ? "forward" : "evoked"},
                                   {"unit", unit},
                                   {"tmin_s", stc.tmin},
                                   {"tstep_s", stc.tstep},
                                   {"peak", peak}});
    return 0;
}
