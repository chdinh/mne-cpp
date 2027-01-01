//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     batchprocessor.cpp
 * @author   Matti Hamalainen <msh@nmr.mgh.harvard.edu>;
 *           Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.0.0
 * @date     2004
 * @brief    BatchProcessor class implementation.
 *           Ported from batch.c (do_batch) by Matti Hamalainen.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/core/core.h>
#include <mne/dsp/filter/filter_design.h>
#include <mne/io/io.h>
#include <mne/io/fiff/fiff_raw_writer.h>
#include "batchprocessor.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <memory>
#include <cstdint>
#include <utility>
#include <algorithm>
#include <cmath>
#include <iterator>
#include <vector>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace MNEPROCESSRAWAPP;
using namespace mne;
using namespace Eigen;

//=============================================================================================================
// DEFINE STATIC FUNCTIONS
//=============================================================================================================

namespace
{

/**
 * Combines the covariances of the definitions of one description as MNE-C (compute_cov.c) does: every definition is
 * a category whose sums of squares add up, normalised by the samples of all of them, as mne.compute_covariance does
 * for several event types.
 *
 * @param[in] covs           The covariance of each definition, as Covariance::compute_from_epochs gives it.
 * @param[in] epochSamples   The samples of one epoch of each definition.
 * @param[in] removeMean     Whether the evoked response of every event code was removed.
 * @return The combined covariance.
 */
Covariance combineDefinitions(const std::vector<Covariance>& covs, const std::vector<int>& epochSamples, bool removeMean)
{
    Covariance combined = covs.front();
    MatrixXd sum = MatrixXd::Zero(combined.dim, combined.dim);
    double norm = 0.0;
    int samples = 0;
    for (std::size_t k = 0; k < covs.size(); ++k) {
        // compute_from_epochs: nfree is the number of samples less one, the norm without the mean
        // samples x (epochs - 1) of every event code
        const int total = covs[k].nfree + 1;
        const double weight = removeMean ? total - epochSamples[k] : total - 1;
        sum += covs[k].data * weight;
        norm += weight;
        samples += total;
    }
    combined.data = sum / (removeMean ? norm : samples - 1.0);
    combined.nfree = samples - 1;
    return combined;
}

/** @return The MEG and EEG channels of @p info, those of an MNE-C covariance matrix (mne_ch_selection_meg_eeg). */
StringList megEegChannels(const Info& info)
{
    StringList names;
    names.reserve(info.chs.size());
    for (const ChannelInfo& ch : info.chs) {
        if (ch.kind == FIFFV_MEG_CH || ch.kind == FIFFV_EEG_CH) {
            names.push_back(ch.ch_name);
        }
    }
    return names;
}

/**
 * Apply the zero-phase FIR to the calibrated MEG/EEG rows. Read half the impulse response on
 * either side so that an epoch or an output buffer agrees with filtering the continuous run.
 * As in Raw.filter(), reflect only at recording ends, EDGE markers and BAD_ACQ_SKIP gaps.
 */
class FilteredRawSource final : public RawSource
{
public:
    FilteredRawSource(std::unique_ptr<RawSource> source, DesignedFilter filter, const Raw& raw)
    : m_source(std::move(source))
    , m_filter(std::move(filter))
    {
        for (const auto& a : raw.annotations) {
            const std::string_view label(a.description);
            if (iequals(label.substr(0, 4), "edge") || iequals(label.substr(0, 12), "bad_acq_skip")) {
                const auto sample = [&](double t) {
                    return static_cast<std::int64_t>(std::nearbyint(t * raw.info.sfreq - raw.first_samp)) + raw.first_samp;
                };
                m_gaps.emplace_back(sample(a.onset), sample(a.onset + a.duration));
            }
        }
        std::ranges::sort(m_gaps);
    }

    bool read_segment(const Raw& raw, MatrixXd& data, MatrixXd& times, Eigen::SparseMatrix<double>& multSegment,
                      std::int32_t from, std::int32_t to, const RowVectorXi& sel, bool do_debug) const override
    {
        from = from == -1 ? raw.first_samp : std::max(from, raw.first_samp);
        to = to == -1 ? raw.last_samp : std::min(to, raw.last_samp);
        if (from > to)
            return false;
        const std::int64_t margin = m_filter.fir.size() / 2;
        const auto lo = static_cast<std::int32_t>(std::max<std::int64_t>(raw.first_samp, from - margin));
        const auto hi = static_cast<std::int32_t>(std::min<std::int64_t>(raw.last_samp, to + margin));
        MatrixXd padded, time;
        if (!m_source->read_segment(raw, padded, time, multSegment, lo, hi, sel, do_debug))
            return false;

        std::vector<Index> rows;
        for (Index row = 0; row < padded.rows(); ++row) {
            const int kind = raw.info.chs[sel.size() ? sel[row] : row].kind;
            if (kind == FIFFV_MEG_CH || kind == FIFFV_EEG_CH)
                rows.push_back(row);
        }
        const auto filterSpan = [&](Index start, Index stop) {
            if (start >= stop || stop <= from - lo || start > to - lo)
                return;
            // Keep the temporary channel batch small even for very long FIR kernels.
            const Index width = stop - start;
            const Index batch = std::max<Index>(1, (256 * 1024) / width);
            for (Index first = 0; first < std::ssize(rows); first += batch) {
                const Index count = std::min<Index>(batch, std::ssize(rows) - first);
                mne::Matrix<double> selected(count, width);
                for (Index t = 0; t < width; ++t)
                    for (Index i = 0; i < count; ++i)
                        selected[i, t] = padded(rows[first + i], start + t);
                const auto filtered = apply_filter(m_filter, selected);
                for (Index t = 0; t < width; ++t)
                    for (Index i = 0; i < count; ++i)
                        padded(rows[first + i], start + t) = filtered[i, t];
            }
        };
        Index start = 0;
        for (const auto& [onset, end] : m_gaps) {
            if (onset > hi)
                break;
            filterSpan(start, static_cast<Index>(onset - lo));
            start = std::max<Index>(start, static_cast<Index>(end - lo));
        }
        filterSpan(start, padded.cols());
        data = padded.middleCols(from - lo, to - from + 1);
        times = time.middleCols(from - lo, to - from + 1);
        return true;
    }

private:
    std::unique_ptr<RawSource> m_source;
    DesignedFilter m_filter;
    std::vector<std::pair<std::int64_t, std::int64_t>> m_gaps;
};

/** Write SI values through the linked FIFF writer. The stride selects the same samples as --decim. */
Expected<std::vector<std::filesystem::path>> write_raw_parts(const std::filesystem::path& path, const Raw& raw, int decim, std::uint64_t bytes, RawSampleType sampleType)
{
    Info info = raw.info;
    info.sfreq /= static_cast<float>(decim);
    FIFFRawWriter writer;
    RawWriterOptions options;
    options.firstSample = raw.first_samp / decim;
    options.splitBytes = bytes;
    options.sampleType = sampleType;
    const std::int64_t total = 1 + (static_cast<std::int64_t>(raw.last_samp) - raw.first_samp) / decim;
    const std::int64_t block = std::min<std::int64_t>(total, std::max(1, 2000 / decim));
    options.bufferSamples = static_cast<std::size_t>(block);
    if (auto begun = writer.begin(path, info, options); !begun)
        return std::unexpected(begun.error());
    MatrixXd data, times;
    for (std::int64_t offset = 0; offset < total; offset += block) {
        const auto count = std::min(total - offset, block);
        const auto from = static_cast<std::int32_t>(raw.first_samp + offset * decim);
        const auto to = static_cast<std::int32_t>(from + (count - 1) * decim);
        if (!raw.read_raw_segment(data, times, from, to))
            return fail(ErrorCode::Io, "cannot read input samples {} to {}", from, to);
        const RawBlockView samples(data.data(), data.rows(), static_cast<Index>(count), 1, data.rows() * decim, RawBlockUnits::Physical);
        if (auto written = writer.append(0, samples); !written)
            return std::unexpected(written.error());
    }
    const std::vector<Annotation> annotations(raw.annotations.begin(), raw.annotations.end());
    if (auto added = writer.annotate(annotations); !added)
        return std::unexpected(added.error());
    if (auto finished = writer.finish(); !finished)
        return std::unexpected(finished.error());
    return writer.files();
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

bool BatchProcessor::composeSaveNames(std::string_view rawName,
                                      std::string_view tag,
                                      bool stripDir,
                                      std::string& saveName,
                                      std::string& logName)
{
    if (tag.empty() || rawName.empty()) {
        Log::warning("[BatchProcessor::composeSaveNames] Tag or rawname missing.");
        return false;
    }

    const auto stripSuffix = [](std::string_view& name, std::string_view suffix) {
        if (name.size() >= suffix.size() && iequals(name.substr(name.size() - suffix.size()), suffix)) {
            name.remove_suffix(suffix.size());
            return true;
        }
        return false;
    };

    std::string_view base = rawName;

    // Strip known suffixes, then _sss
    if (!stripSuffix(base, "_raw.fif"))
        stripSuffix(base, ".fif");
    stripSuffix(base, "_sss");

    if (stripDir) {
        const std::size_t slash = base.find_last_of('/');
        if (slash != std::string_view::npos)
            base.remove_prefix(slash + 1);
    }

    saveName = std::format("{}{}.fif", base, tag);
    logName = std::format("{}{}.log", base, tag);

    return true;
}

//=============================================================================================================

bool BatchProcessor::writeLog(const std::string& logFile, std::string_view log)
{
    if (logFile.empty() || log.empty())
        return true;

    std::ofstream out(path_from_utf8(logFile));
    if (!out || !(out << log)) {
        Log::warning("[BatchProcessor::writeLog] Cannot open log file {}", logFile);
        return false;
    }

    out.close();
    if (!out) {
        Log::critical("Cannot finish writing {}.", logFile);
        return false;
    }
    Log::info("[BatchProcessor::writeLog] Log written to {}", logFile);
    return true;
}

//=============================================================================================================

int BatchProcessor::run(const ProcessingSettings& settings, JSONObject* result)
{
    if (settings.rawFiles.empty()) {
        Log::critical("Raw data file not specified.");
        return 1;
    }

    if (settings.decimation < 1) {
        Log::critical("Decimation must be at least one.");
        return 1;
    }
    Log::info("\n--- mne_process_raw batch processing ---\n");

    // Storage for grand average computation
    std::vector<EvokedSet> allAverages;
    std::vector<Covariance> allCovariances;

    // Process each raw file
    // The f-th entry of a per-run list, or nothing
    const auto perRun = [](const StringList& list, std::size_t f) {
        return f < list.size() ? list[f] : std::string();
    };
    // The f-th entry of a per-run list, the last one for later runs
    const auto perRunOrLast = [](const StringList& list, std::size_t f) {
        return list.empty() ? std::string() : list[std::min(f, list.size() - 1)];
    };

    JSONArray files, runReports;
    std::vector<std::filesystem::path> targets;
    const auto reserveOutput = [&](const std::string& name) {
        if (name.empty())
            return true;
        const auto target = path_from_utf8(name);
        std::error_code ec;
        for (const auto* inputs : {&settings.rawFiles, &settings.eventFiles, &settings.projFiles, &settings.aveFiles, &settings.covFiles})
            for (const auto& input : *inputs)
                if (std::filesystem::equivalent(target, path_from_utf8(input), ec)) {
                    Log::critical("Output {} would overwrite input {}.", name, input);
                    return false;
                }
        for (const auto& prior : targets)
            if (std::filesystem::equivalent(target, prior, ec) || target.lexically_normal() == prior.lexically_normal()) {
                Log::critical("Repeated output path {}. Use per-run tags.", name);
                return false;
            }
        targets.push_back(target);
        return true;
    };
    for (std::size_t f = 0; f < settings.rawFiles.size(); ++f) {
        JSONArray nave;
        int dof = 0;
        const std::string& rawName = settings.rawFiles[f];

        Log::info("\n--- Opening {} ---\n", rawName);

        // Open raw data file
        std::optional<Raw> rawData;
        try {
            rawData.emplace(read_raw_fif(path_from_utf8(rawName), settings.allowMaxShield).value());
        } catch (const std::exception& error) {
            Log::critical("Failed to open raw data file: {} {}", rawName, error.what());
            return 1;
        }
        Raw& raw = *rawData;
        const auto* source = fiff_raw_source(raw);
        if (!source || !source->file->dirtree() || !source->file->dirtree()->dir_tree_find(FIFFB_REF).empty()) {
            Log::critical("{} is not a self-contained recording. Supply a single FIFF file instead of a linked part.", rawName);
            return 1;
        }
        // The FIR wrapper replaces the visible source. Preserve its storage
        // precision before filtering, including any wide stimulus channels.
        bool integer = false, narrow = false, wide = false;
        for (const auto& block : source->rawdir) {
            if (block.ent.kind == FIFF_DATA_BUFFER) {
                integer |= block.ent.type == FIFFT_INT;
                wide |= block.ent.type == FIFFT_DOUBLE;
                narrow |= block.ent.type != FIFFT_INT && block.ent.type != FIFFT_DOUBLE;
            }
        }

        if (settings.omitSubjectInfo) {
            // Suppress FIFFStream's verbatim copy of the input's SUBJECT and other original blocks.
            // Re-serialize the typed sensor information, transforms and digitization instead.
            raw.info.filename.clear();
            raw.info.description.clear();
            raw.info.experimenter.clear();
            raw.info.acq_pars.clear();
            raw.info.acq_stim.clear();
        }
        if (raw.info.nchan == 0 || !std::isfinite(raw.info.sfreq) || raw.info.sfreq <= 0 || raw.last_samp < raw.first_samp) {
            Log::critical("Failed to open raw data file: {}", rawName);
            return 1;
        }

        Log::info("Opened: {} ( {} channels, sfreq = {} Hz )", rawName, raw.info.nchan, raw.info.sfreq);

        // As in MNE-C, the data are read at the requested software gradient compensation
        if (settings.compensateTo >= 0 && settings.compensateTo != raw.info.get_current_comp()) {
            const int current = raw.info.get_current_comp();
            if (!raw.info.make_compensator(current, settings.compensateTo, raw.comp)) {
                Log::critical("Cannot change the compensation of {} from grade {} to {}", rawName, current, settings.compensateTo);
                return 1;
            }
            raw.info.set_current_comp(settings.compensateTo);
            Log::info("Compensation changed from grade {} to {}", current, settings.compensateTo);
        }

        //---------------------------------------------------------------------
        // Step 1: Event detection / loading
        //---------------------------------------------------------------------
        Events fiffEvents;

        // Try loading events from an event file first
        const std::string eventInFile = perRun(settings.eventFiles, f);

        if (!eventInFile.empty()) {
            Log::info("Loading events from {}", eventInFile);
            if (auto read = read_events(path_from_utf8(eventInFile))) {
                fiffEvents = std::move(*read);
            } else {
                if (settings.strictInputs || read.error().code == ErrorCode::Format) {
                    Log::critical("{}", read.error().what());
                    return 1;
                }
                Log::warning("{} Falling back to trigger detection.", read.error().what());
            }
        }

        if (eventInFile.empty() || (!settings.strictInputs && fiffEvents.empty())) {
            // Detect from trigger channel
            Log::info("Detecting events from trigger channel {}", settings.digTrigger);
            // As in MNE-C (mne_raw_scan_triggers), a mask of 0 means no masking.
            if (auto found = Events::find_events(raw, settings.digTrigger.empty() ? std::string("STI 014") : settings.digTrigger, settings.digTriggerMask == 0 ? 0xFFFFFFFFu : settings.digTriggerMask, !settings.saveAllEvents)) {
                fiffEvents = std::move(*found);
            } else {
                if (!perRun(settings.eventsOutFiles, f).empty() || (settings.strictInputs && (!settings.aveFiles.empty() || !settings.covFiles.empty() || settings.projEvent > 0))) {
                    Log::critical("{}", found.error().what());
                    return 1;
                }
                Log::warning("{}", found.error().what());
            }
        }

        Log::info("{} events found.", fiffEvents.num_events());

        int filterTaps = 0;
        if (settings.highpass > 0 || settings.lowpass > 0) {
            if (megEegChannels(raw.info).empty()) {
                Log::critical("No MEG or EEG channels to filter in {}.", rawName);
                return 1;
            }
            FilterDesign design;
            design.length = settings.filterLength;
            design.l_trans_bandwidth = settings.highpassWidth;
            design.h_trans_bandwidth = settings.lowpassWidth;
            auto filter = create_filter(raw.info.sfreq, settings.highpass, settings.lowpass, design, static_cast<Index>(raw.last_samp) - raw.first_samp + 1);
            if (!filter) {
                Log::critical("Cannot filter {}: {}", rawName, filter.error().what());
                return 1;
            }
            for (const auto& warning : filter->warnings)
                Log::warning("{}", warning);
            filterTaps = static_cast<int>(filter->fir.size());
            raw.source = std::make_unique<FilteredRawSource>(std::move(raw.source), std::move(*filter), raw);
            raw.info.highpass = std::max(raw.info.highpass, static_cast<float>(settings.highpass));
            if (settings.lowpass > 0)
                raw.info.lowpass = std::min(raw.info.lowpass, static_cast<float>(settings.lowpass));
            Log::info("MEG/EEG filtered with {} FIR taps, resulting pass band {} to {} Hz.", filterTaps, raw.info.highpass, raw.info.lowpass);
        }


        //---------------------------------------------------------------------
        // Step 2: Save events if requested
        //---------------------------------------------------------------------
        const std::string eventOutFile = perRun(settings.eventsOutFiles, f);

        if (!eventOutFile.empty()) {
            Log::info("\n--- Saving events to {} ---\n", eventOutFile);
            if (!reserveOutput(eventOutFile))
                return 1;
            if (auto written = write_events(path_from_utf8(eventOutFile), fiffEvents, raw.info.sfreq); !written) {
                Log::critical("{}", written.error().what());
                return 1;
            }
            files += eventOutFile;
        }

        //---------------------------------------------------------------------
        // Step 3: Load/Create SSP projections
        //---------------------------------------------------------------------
        if (!settings.projFiles.empty() || settings.makeProj) {
            // Already-applied SSP is part of the input signal. Replacing pending vectors cannot undo it.
            const auto replacePending = [&](const std::vector<Projection>& next) {
                std::erase_if(raw.info.projs, [](const auto& proj) { return !proj.active; });
                for (auto item : next) {
                    // The state of an imported vector describes the file it came from, not this run.
                    item.active = false;
                    raw.info.projs.push_back(std::move(item));
                }
            };
            if (settings.makeProj) {
                Log::info("\n--- Creating new projection operator ---\n");

                const std::map<std::string, double> projReject{
                    {"grad", settings.projGradReject}, {"mag", settings.projMagReject}, {"eeg", settings.projEegReject}};

                std::vector<Projection> newProjs = Projection::compute_from_raw(
                    raw, fiffEvents.events,
                    settings.projEvent,
                    settings.projTmin, settings.projTmax,
                    settings.projNGrad, settings.projNMag, settings.projNEeg,
                    projReject);

                if (!newProjs.empty()) {
                    replacePending(newProjs);

                    // Save if requested
                    if (!settings.saveProjTag.empty()) {
                        std::string projSaveName, projLogName;
                        composeSaveNames(rawName, settings.saveProjTag, settings.saveHere,
                                         projSaveName, projLogName);
                        if (!reserveOutput(projSaveName))
                            return 1;
                        auto pProjStream = FIFFStream::start_file(projSaveName);
                        if (pProjStream) {
                            pProjStream->write_proj(newProjs);
                            pProjStream->end_file();
                            files += projSaveName;
                        } else {
                            Log::critical("Cannot write projectors to {}.", projSaveName);
                            return 1;
                        }
                    }
                } else {
                    Log::warning("No SSP projectors could be computed for {}.", rawName);
                    if (settings.strictInputs || !fiffEvents.empty())
                        return 1;
                }
            } else {
                // Load projections from files
                std::vector<Projection> loadedProjs;
                for (const std::string& projFile : settings.projFiles) {
                    const auto previous = loadedProjs.size();
                    FIFFStream pStream(projFile);
                    if (pStream.open()) {
                        std::vector<std::shared_ptr<FIFFDirNode>> projNodes = pStream.dirtree()->dir_tree_find(FIFFB_PROJ);
                        if (!projNodes.empty()) {
                            std::vector<Projection> fileProjs = pStream.read_proj(projNodes[0]);
                            std::ranges::move(fileProjs, std::back_inserter(loadedProjs));
                        }
                        pStream.close();
                    }
                    if (loadedProjs.size() == previous) {
                        Log::critical("Cannot read any projection vectors from {}.", projFile);
                        return 1;
                    }
                }
                if (!loadedProjs.empty()) {
                    replacePending(loadedProjs);
                }
            }
        }

        // Apply the joint SSP subspace only when new directions must be removed.
        // Reapplying an active projection can change data after channels are dropped.
        if (settings.projOn > 0 && std::ranges::any_of(raw.info.projs, [](const auto& item) { return !item.active; })) {
            if (raw.activate_projections() <= 0) {
                Log::critical("No valid SSP directions match the good channels of {}.", rawName);
                return 1;
            }
        } else if (settings.projOn == 0 && std::ranges::any_of(raw.info.projs, [](const auto& item) { return item.active; })) {
            Log::warning("SSP has already been applied to {}. --projoff skips new projectors only.", rawName);
        }

        // Report projection status
        if (!raw.info.projs.empty()) {
            Log::info("\n--- Projection status ---");
            for (const auto& proj : raw.info.projs) {
                Log::info("  {} {}", proj.desc, (proj.active ? "[active]" : "[off]"));
            }
        }

        //---------------------------------------------------------------------
        // Step 4: Save filtered/decimated raw data
        //---------------------------------------------------------------------
        const std::string saveFile = perRun(settings.saveFiles, f);
        JSONObject savedRaw;

        if (!saveFile.empty()) {
            Log::info("\n--- Saving data to {} (decim = {} ) ---\n", saveFile, settings.decimation);
            if (!reserveOutput(saveFile))
                return 1;
            if (settings.decimation > 1 && raw.info.lowpass >= raw.info.sfreq / (2.0 * settings.decimation))
                Log::warning("Decimation may alias frequencies at or above {} Hz. Set --lowpass below this limit.", raw.info.sfreq / (2.0 * settings.decimation));
            const bool transformed = filterTaps > 0 || raw.proj.size() != 0 || raw.comp.kind != -1;
            const auto type = wide || (integer && (narrow || transformed)) ? RawSampleType::Float64 : integer ? RawSampleType::Int32
                                                                                                              : RawSampleType::Float32;
            JSONArray partsWritten;
            if (settings.splitSize > 0 || (filterTaps > 0 && type == RawSampleType::Float64)) {
                // A generated sibling name may be an input. Stage all parts on the destination
                // volume and check their final names before publishing the entry file last.
                const auto path = path_from_utf8(saveFile);
                std::error_code ec;
                const auto absolute = std::filesystem::absolute(path, ec);
                if (ec || path.filename().empty() || path.filename() == "." || path.filename() == "..") {
                    Log::critical("Invalid split output path {}.", saveFile);
                    return 1;
                }
                TemporaryDirectory staging(utf8_from_path(absolute.parent_path() / ".mne-process-raw"));
                if (!staging.is_valid()) {
                    Log::critical("Cannot create a temporary directory beside {}.", saveFile);
                    return 1;
                }
                auto parts = write_raw_parts(staging.path() / path.filename(), raw, settings.decimation, settings.splitSize, type);
                if (!parts) {
                    Log::critical("Cannot save {}: {}", saveFile, parts.error().what());
                    return 1;
                }
                if (!settings.splitSize && parts->size() > 1) {
                    Log::critical("The output exceeds a single FIFF file. Use --split to save linked parts.");
                    return 1;
                }
                std::vector<std::filesystem::path> outputs;
                for (const auto& part : *parts) {
                    const auto output = path.parent_path() / part.filename();
                    if (settings.splitSize && (std::filesystem::exists(output, ec) || ec || std::filesystem::file_size(part, ec) > settings.splitSize || ec)) {
                        Log::critical("Cannot publish {}. Use new filenames and enough space per part for annotations.", utf8_from_path(output));
                        return 1;
                    }
                    if (!outputs.empty() && !reserveOutput(utf8_from_path(output)))
                        return 1;
                    outputs.push_back(output);
                }
                for (std::size_t i = outputs.size(); i-- > 0;) {
                    if (settings.splitSize) {
                        // Never overwrite an input or a sibling created since preflight.
                        std::filesystem::create_hard_link((*parts)[i], outputs[i], ec);
                    } else {
                        std::filesystem::rename((*parts)[i], outputs[i], ec);
                    }
                    if (ec) {
                        Log::critical("Cannot publish {}: {}", utf8_from_path(outputs[i]), ec.message());
                        for (std::size_t j = i + 1; j < outputs.size(); ++j) {
                            if (std::filesystem::equivalent(outputs[j], (*parts)[j], ec)) {
                                std::filesystem::remove(outputs[j], ec);
                            }
                        }
                        return 1;
                    }
                }
                for (const auto& output : outputs) {
                    files += utf8_from_path(output);
                    partsWritten += utf8_from_path(output);
                }
            } else {
                if (!write_raw_fif(path_from_utf8(saveFile), raw, RowVectorXi(), settings.decimation)) {
                    Log::critical("Failed to save raw data to {}.", saveFile);
                    return 1;
                }
                files += saveFile;
                partsWritten += saveFile;
            }
            const auto first = raw.first_samp / settings.decimation;
            const auto count = 1 + (static_cast<std::int64_t>(raw.last_samp) - raw.first_samp) / settings.decimation;
            savedRaw = JSONObject{{"files", partsWritten}, {"samples", count}, {"first_sample", first}, {"last_sample", first + count - 1}, {"last_source_sample", raw.first_samp + (count - 1) * settings.decimation}, {"sfreq_hz", raw.info.sfreq / static_cast<float>(settings.decimation)}, {"sample_type", type == RawSampleType::Float64 ? "float64" : type == RawSampleType::Int32 ? "int32"
                                                                                                                                                                                                                                                                                                                                                                                          : "float32"}};
        }

        //---------------------------------------------------------------------
        // Step 5: Compute averages
        //---------------------------------------------------------------------
        const std::string aveDescFile = perRunOrLast(settings.aveFiles, f);

        if (!aveDescFile.empty()) {
            Log::info("\n--- Averaging according to {} ---\n", aveDescFile);

            const std::optional<AverageDescription> parsedAve = DescriptionParser::read_average(path_from_utf8(aveDescFile));
            if (!parsedAve || parsedAve->categories.empty()) {
                Log::critical("Failed to parse averaging description file: {}", aveDescFile);
                return 1;
            }
            const AverageDescription& aveDesc = *parsedAve;

            std::string aveLog;
            EvokedSet evokedSet = EvokedSet::computeAverages(raw, aveDesc, fiffEvents.events, aveLog);

            if (evokedSet.evoked.empty()) {
                Log::critical("No usable epochs in {} for {}.", rawName, aveDescFile);
                return 1;
            }
            // Report results
            for (int j = 0; j < std::ssize(evokedSet.evoked); ++j) {
                nave += evokedSet.evoked[j].nave;
                Log::info("  {} : {} averages", evokedSet.evoked[j].comment, evokedSet.evoked[j].nave);
            }

            // Compose save name
            std::string aveSaveName, aveLogName;
            if (!settings.saveAveTag.empty()) {
                composeSaveNames(rawName, settings.saveAveTag, settings.saveHere,
                                 aveSaveName, aveLogName);
            } else if (!aveDesc.filename.empty()) {
                aveSaveName = aveDesc.filename;
            }

            if (!aveSaveName.empty()) {
                if (!reserveOutput(aveSaveName))
                    return 1;
                if (const auto saved = write_evokeds(path_from_utf8(aveSaveName), evokedSet); !saved) {
                    Log::critical("{}", saved.error().what());
                    return 1;
                }
                files += aveSaveName;
            }
            if (!aveLogName.empty() && !aveLog.empty()) {
                if (!reserveOutput(aveLogName) || !writeLog(aveLogName, aveLog))
                    return 1;
                files += aveLogName;
            }

            allAverages.push_back(std::move(evokedSet));
        }

        //---------------------------------------------------------------------
        // Step 6: Compute covariance matrices
        //---------------------------------------------------------------------
        const std::string covDescFile = perRunOrLast(settings.covFiles, f);

        if (!covDescFile.empty()) {
            Log::info("\n--- Computing covariance matrix according to {} ---\n", covDescFile);

            const std::optional<CovDescription> parsedCov = DescriptionParser::read_covariance(path_from_utf8(covDescFile));
            if (!parsedCov || parsedCov->defs.empty()) {
                Log::critical("Failed to parse covariance description file: {}", covDescFile);
                return 1;
            }
            const CovDescription& covDesc = *parsedCov;

            // Compute covariance per definition, then combine
            std::vector<Covariance> defCovs;
            std::vector<int> defEpochSamples;
            std::string covLog = "Computing covariance matrix\n";

            for (int d = 0; d < std::ssize(covDesc.defs); ++d) {
                const CovDefinition& def = covDesc.defs[d];

                // Convert event codes from unsigned to int
                const std::vector<int> eventCodes(def.events.begin(), def.events.end());

                Covariance defCov = Covariance::compute_from_epochs(
                    raw, fiffEvents.events, eventCodes,
                    def.tmin, def.tmax,
                    def.bmin, def.bmax,
                    def.doBaseline,
                    covDesc.removeSampleMean,
                    def.ignore,
                    def.delay,
                    &covDesc.rej);

                if (defCov.dim > 0) {
                    defCovs.push_back(defCov);
                    defEpochSamples.push_back(static_cast<int>(std::lround(def.tmax * raw.info.sfreq) - std::lround(def.tmin * raw.info.sfreq) + 1));
                    std::format_to(std::back_inserter(covLog), "  Definition {}: {} degrees of freedom\n", d + 1, defCov.nfree);
                }
            }

            Covariance cov;
            if ((settings.strictInputs || !fiffEvents.empty()) && defCovs.size() != covDesc.defs.size()) {
                Log::critical("One or more covariance definitions in {} yielded no data.", covDescFile);
                return 1;
            }
            if (!defCovs.empty()) {
                cov = combineDefinitions(defCovs, defEpochSamples, covDesc.removeSampleMean);
                cov = cov.pick_channels(megEegChannels(raw.info));
            }

            if (cov.dim > 0) {
                // Compose save name
                std::string covSaveName, covLogName;
                if (!settings.saveCovTag.empty()) {
                    composeSaveNames(rawName, settings.saveCovTag, settings.saveHere,
                                     covSaveName, covLogName);
                } else if (!covDesc.filename.empty()) {
                    covSaveName = covDesc.filename;
                }

                if (!covSaveName.empty()) {
                    if (!reserveOutput(covSaveName))
                        return 1;
                    if (const auto saved = write_cov(path_from_utf8(covSaveName), cov); !saved) {
                        Log::critical("{}", saved.error().what());
                        return 1;
                    }
                    files += covSaveName;
                }
                if (!covLogName.empty() && !covLog.empty()) {
                    if (!reserveOutput(covLogName) || !writeLog(covLogName, covLog))
                        return 1;
                    files += covLogName;
                }

                dof = cov.nfree;
                allCovariances.push_back(std::move(cov));
            } else {
                Log::warning("No valid MEG or EEG covariance channels for {}.", rawName);
                if (settings.strictInputs || !fiffEvents.empty() || !settings.grandCovFile.empty())
                    return 1;
            }
        }
        JSONObject report{{"channels", raw.info.nchan}, {"samples", static_cast<double>(raw.last_samp) - raw.first_samp + 1}, {"first_sample", raw.first_samp}, {"last_sample", raw.last_samp}, {"sfreq_hz", raw.info.sfreq}, {"highpass_hz", raw.info.highpass}, {"lowpass_hz", raw.info.lowpass}, {"filter_taps", filterTaps}, {"events", fiffEvents.num_events()}, {"compensation", raw.info.get_current_comp()}, {"projectors", static_cast<int>(raw.info.projs.size())}, {"applied_projectors", static_cast<int>(std::ranges::count_if(raw.info.projs, [](const auto& p) { return p.active; }))}, {"nave", nave}, {"covariance_dof", dof}};
        if (!savedRaw.empty()) {
            report.insert("saved", savedRaw);
        }
        runReports += report;
    }

    //-------------------------------------------------------------------------
    // Grand averages (if multiple raw files)
    //-------------------------------------------------------------------------
    if (settings.rawFiles.size() > 1) {
        if (!settings.grandAveFile.empty() && !allAverages.empty()) {
            Log::info("\n--- Computing grand average ---");
            // As in MNE-C (mne_browse_raw/grand_average.c), every run is weighted by its
            // nave and the category keeps its comment.
            EvokedSet grandAvg;
            grandAvg.info = allAverages.front().info;
            for (int j = 0; j < std::ssize(allAverages.front().evoked); ++j) {
                std::vector<Evoked> runs;
                for (const EvokedSet& run : allAverages) {
                    if (run.evoked.size() != allAverages.front().evoked.size() || run.evoked[j].comment != allAverages.front().evoked[j].comment) {
                        Log::critical("Grand average requires the same categories in the same order.");
                        return 1;
                    }
                    runs.push_back(run.evoked[j]);
                }
                Evoked avg = Evoked::combine(runs, Evoked::CombineWeights::Nave);
                if (avg.empty()) {
                    Log::critical("Grand average: incompatible data sets for {}", runs.front().comment);
                    return 1;
                }
                avg.comment = runs.front().comment;
                grandAvg.evoked.push_back(avg);
            }
            if (!grandAvg.evoked.empty()) {
                if (!reserveOutput(settings.grandAveFile))
                    return 1;
                if (const auto saved = write_evokeds(path_from_utf8(settings.grandAveFile), grandAvg); !saved) {
                    Log::critical("{}", saved.error().what());
                    return 1;
                }
                files += settings.grandAveFile;
            }
        }

        if (!settings.grandCovFile.empty() && !allCovariances.empty()) {
            Log::info("\n--- Computing grand average covariance ---");
            Covariance grandCov = Covariance::compute_grand_average(allCovariances);
            if (grandCov.dim <= 0) {
                Log::critical("Cannot combine the covariances of the runs. Every recording needs the same channels in the same order and the same SSP projectors.");
                return 1;
            }
            if (grandCov.dim > 0) {
                if (!reserveOutput(settings.grandCovFile))
                    return 1;
                if (const auto saved = write_cov(path_from_utf8(settings.grandCovFile), grandCov); !saved) {
                    Log::critical("{}", saved.error().what());
                    return 1;
                }
                files += settings.grandCovFile;
            }
        }
    }

    Log::info("\n--- Complete ---\n");
    if (result)
        *result = JSONObject{{"files", files}, {"runs", runReports}, {"decimation", settings.decimation}, {"omit_subject_info", settings.omitSubjectInfo}};
    return 0;
}
