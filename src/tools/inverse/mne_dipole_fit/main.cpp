//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2016-2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Gabriel Motta <gabrielbenmotta@gmail.com>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>
 * @since    0.1.0
 * @date     December, 2016
 * @brief    Implements the mne_dipole_fit command-line tool: sequential single dipoles fitted to evoked responses or
 *           raw data, as MNE-C's mne_dipole_fit, written as .dip and .bdip. The dipoles are shown and inspected in the
 *           Dipoles step of MNE Analyze, which replaced the window of this tool.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/inv/inv.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string_view>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

/**
 * @return The options of MNE-C's mne_dipole_fit, which DipoleFitSettings parses, declared for --describe-json, so the
 *         MCP gateway offers the tool with a typed input schema.
 */
CommandLineParser describing_parser()
{
    CommandLineParser parser("Fits sequential equivalent current dipoles to evoked responses or raw MEG/EEG data and writes them as .dip and .bdip files,\n"
                             "as MNE-C's mne_dipole_fit (times in ms, distances in mm). The Dipoles step of MNE Analyze shows and inspects them.");
    parser.add_help_option();
    parser.add_version_option();
    const auto flag = [&parser](const char* name, const char* description) {
        parser.add_option({{name}, description, "", ""});
    };
    const auto value = [&parser](const char* name, const char* description, const char* placeholder, CommandLineValueInfo info) {
        parser.add_option({{name}, description, placeholder, "", std::move(info)});
    };
    value("meas", "Evoked responses (FIFF).", "file", CommandLineValueInfo::input_file(true));
    value("set", "The condition of the evoked responses, from 1 (default 1).", "number", CommandLineValueInfo::integer(1.0));
    flag("raw", "The measurement is raw data.");
    value("bad", "File of bad channel names.", "file", CommandLineValueInfo::input_file());
    flag("meg", "Fit to the MEG channels.");
    flag("eeg", "Fit to the EEG channels.");
    value("tmin", "Start of the fits, ms.", "time", CommandLineValueInfo::number());
    value("tmax", "Exclusive end of the fits, ms.", "time", CommandLineValueInfo::number());
    value("tstep", "Positive time between fits, ms (default one sample).", "time", CommandLineValueInfo::number(0.0));
    value("integ", "Integration time of each fit, ms (default 0).", "time", CommandLineValueInfo::number(0.0));
    value("bmin", "Start of the baseline, ms (evoked responses).", "time", CommandLineValueInfo::number());
    value("bmax", "End of the baseline, ms (evoked responses).", "time", CommandLineValueInfo::number());
    value("proj", "File of projections; may be given several times.", "file", CommandLineValueInfo::input_file());
    flag("noproj", "Leave out the projections of the data file.");
    value("filtersize", "Length of the filter of raw data.", "size", CommandLineValueInfo::integer(1.0));
    value("highpass", "Highpass corner of raw data, Hz.", "frequency", CommandLineValueInfo::number(0.0));
    value("lowpass", "Lowpass corner of raw data, Hz (default 40).", "frequency", CommandLineValueInfo::number(0.0));
    value("lowpassw", "Lowpass transition width, Hz (default 5).", "frequency", CommandLineValueInfo::number(0.0));
    flag("filteroff", "Do not filter raw data.");
    value("noise", "Noise covariance (FIFF).", "file", CommandLineValueInfo::input_file());
    value("gradnoise", "Gradiometer noise without --noise, fT/cm.", "value", CommandLineValueInfo::number(0.0));
    value("magnoise", "Magnetometer noise without --noise, fT.", "value", CommandLineValueInfo::number(0.0));
    value("eegnoise", "EEG noise without --noise, uV.", "value", CommandLineValueInfo::number(0.0));
    flag("diagnoise", "Only the diagonal of the noise covariance.");
    value("reg", "Regularisation of the noise covariance, every channel type.", "amount", CommandLineValueInfo::number(0.0, 1.0));
    value("gradreg", "Regularisation of the planar gradiometers (default 0.1).", "amount", CommandLineValueInfo::number(0.0, 1.0));
    value("magreg", "Regularisation of the magnetometers and axial gradiometers (default 0.1).", "amount", CommandLineValueInfo::number(0.0, 1.0));
    value("eegreg", "Regularisation of the EEG (default 0.1).", "amount", CommandLineValueInfo::number(0.0, 1.0));
    value("mri", "The head to MRI transform (-trans.fif or a file holding it).", "file", CommandLineValueInfo::input_file());
    value("bem", "BEM solution.", "file", CommandLineValueInfo::input_file());
    value("origin", "Origin of the sphere model in head coordinates, x:y:z in mm (default 0:0:40).", "x:y:z", {});
    flag("eegscalp", "Scale the electrode locations to the scalp of the sphere model.");
    value("eegmodels", "File of EEG sphere model specifications.", "file", CommandLineValueInfo::input_file());
    value("eegmodel", "Name of the EEG sphere model (default Default).", "name", {});
    value("eegrad", "Scalp radius of the EEG sphere model, mm (default 90).", "radius", CommandLineValueInfo::number(0.0));
    flag("accurate", "Accurate coil definitions.");
    value("guess", "Source space of the first guesses.", "file", CommandLineValueInfo::input_file());
    value("gsurf", "Inner skull surface of the guesses (as --guesssurf).", "file", CommandLineValueInfo::input_file());
    value("guesssurf", "Inner skull surface of the guesses.", "file", CommandLineValueInfo::input_file());
    value("guessrad", "Radius of a spherical guess volume, mm (default 80).", "radius", CommandLineValueInfo::number(0.0));
    value("mindist", "Leave out guesses closer than this to the inner skull, mm (default 10).", "distance", CommandLineValueInfo::number());
    value("exclude", "Leave out guesses closer than this to the centre of the inner skull, mm (default 20).", "distance", CommandLineValueInfo::number());
    value("grid", "Spacing of the guess grid, mm (default 10).", "distance", CommandLineValueInfo::number(0.0));
    flag("magdip", "Fit magnetic dipoles instead of current dipoles.");
    value("tol", "Refine every fit until the position is this accurate, mm (mne.fit_dipole: 0.05); default MNE-C's two passes.", "distance",
          CommandLineValueInfo::number(0.0));
    value("dip", "Dipoles in mrilab's text format.", "file", CommandLineValueInfo::output_file());
    value("bdip", "Dipoles in xfit's binary format.", "file", CommandLineValueInfo::output_file());
    flag("verbose", "Report every fit.");
    const JSONObject number{{"type", "number"}};
    const JSONObject vector{{"type", "array"}, {"items", number}, {"minItems", 3}, {"maxItems", 3}};
    const JSONObject strings{{"type", "array"}, {"items", JSONObject{{"type", "string"}}}, {"minItems", 1}, {"maxItems", 2}};
    const JSONObject properties{{"files", strings},
                                {"fits", JSONObject{{"type", "integer"}, {"minimum", 1}}},
                                {"coordinate_frame", JSONObject{{"type", "string"}, {"enum", JSONArray{"head"}}}},
                                {"first_time_s", number},
                                {"last_time_s", number},
                                {"best_time_s", number},
                                {"best_position_m", vector},
                                {"best_moment", vector},
                                {"moment_unit", JSONObject{{"type", "string"}, {"enum", JSONArray{"A m", "A m^2"}}}},
                                {"best_goodness", number}};
    parser.add_json_option(JSONObject{{"type", "object"}, {"properties", properties}, {"required", JSONArray::from_string_list(properties.keys())}});
    return parser;
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

//=============================================================================================================
/**
 * The function main marks the entry point of the mne_dipole_fit tool.
 *
 * @param[in] argc  (argument count) is an integer that indicates how many arguments were entered on the command line when the program was started.
 * @param[in] argv  (argument vector) is an array of pointers to arrays of character objects. The array objects are null-terminated strings, representing the arguments that were entered on the command line when the program was started.
 * @return 0 when the dipoles were fitted and written, else 1.
 */
int main(int argc, char* argv[])
{
    auto parser = describing_parser();
    for (int i = 1; i < argc; ++i) {
        const std::string_view option(argv[i]);
        if (option == "--describe-json" || option == "--json" || option == "--progress") {
            parser.process(argc, argv, "mne_dipole_fit", MNE_CPP_VERSION);
            // The original parser owns all fitting options, including repeated projections.
            int kept = 1;
            for (int j = 1; j < argc; ++j) {
                const std::string_view flag(argv[j]);
                if (flag == "--progress") {
                    ++j; // mode validated by process()
                } else if (flag != "--json") {
                    argv[kept++] = argv[j];
                }
            }
            argc = kept;
            argv[argc] = nullptr;
            break;
        }
    }
    DipoleFitSettings settings(&argc, argv);
    if (argc != 1 || settings.measname.empty() || (!settings.include_meg && !settings.include_eeg)) {
        return parser.fail("usage", "Check the fitting options. Supply --meas and at least one of --meg or --eeg.");
    }
    if (settings.dipname.empty() && settings.bdipname.empty()) {
        return parser.fail("usage", "Choose an output with --dip or --bdip.");
    }
    if (!std::ifstream(path_from_utf8(settings.measname)).is_open()) {
        return parser.fail("io_error", "Measurement data file is not readable: " + settings.measname);
    }
    const auto overlaps = [](const std::string& a, const std::string& b) {
        if (a.empty() || b.empty()) {
            return false;
        }
        const auto first = path_from_utf8(a);
        const auto second = path_from_utf8(b);
        std::error_code error;
        return first.lexically_normal() == second.lexically_normal() || std::filesystem::equivalent(first, second, error);
    };
    if (overlaps(settings.measname, settings.dipname) || overlaps(settings.measname, settings.bdipname) || overlaps(settings.dipname, settings.bdipname)) {
        return parser.fail("usage", "Use distinct paths for the measurement, text and binary files.");
    }

    DipoleFit dipFit(&settings);
    const Dipole set = dipFit.calculateFit();
    const ECD* first = nullptr;
    const ECD* last = nullptr;
    const ECD* best = nullptr;
    int count = 0;
    for (int i = 0; i < set.size(); ++i) {
        const auto& fit = set[i];
        if (!fit.valid) {
            continue;
        }
        if (!std::isfinite(fit.time) || !std::isfinite(fit.good) || !fit.rd.allFinite() || !fit.Q.allFinite()) {
            return parser.fail("numerical_error", "A dipole contains non-finite values. Check the sensor data, geometry and noise covariance.");
        }
        if (!first) {
            first = &fit;
        }
        if (!best || fit.good > best->good) {
            best = &fit;
        }
        last = &fit;
        ++count;
    }
    if (!best) {
        return parser.fail("no_data", "No valid dipoles were fitted. Check the channels and time window in milliseconds.");
    }

    JSONArray files;
    if (!settings.dipname.empty()) {
        if (!set.save_dipoles_dip(path_from_utf8(settings.dipname))) {
            return parser.fail("io_error", "Could not write " + settings.dipname);
        }
        files.append(settings.dipname);
    }
    if (!settings.bdipname.empty()) {
        if (!set.save_dipoles_bdip(path_from_utf8(settings.bdipname))) {
            return parser.fail("io_error", "Could not write " + settings.bdipname);
        }
        files.append(settings.bdipname);
    }
    parser.print_result(JSONObject{{"files", files}, {"fits", count}, {"coordinate_frame", "head"}, {"first_time_s", first->time}, {"last_time_s", last->time}, {"best_time_s", best->time}, {"best_position_m", JSONArray{best->rd[0], best->rd[1], best->rd[2]}}, {"best_moment", JSONArray{best->Q[0], best->Q[1], best->Q[2]}}, {"moment_unit", settings.fit_mag_dipoles ? "A m^2" : "A m"}, {"best_goodness", best->good}});
    return 0;
}
