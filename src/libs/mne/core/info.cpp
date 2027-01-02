//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2012-2026 MNE-CPP Authors
 *
 * @file     info.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>;
 *           Florian Schlembach <fschlembach@web.de>;
 *           Limin Sun <liminsun@nmr.mgh.harvard.edu>;
 *           Lorenz Esch <lorenz.esch@tu-ilmenau.de>;
 *           Ruben Doerfel <doerfelruben@aol.com>;
 *           Juan GPC <jgarciaprieto@mgh.harvard.edu>;
 *           Gabriel Motta <gabrielbenmotta@gmail.com>
 * @since    0.1.0
 * @date     October 2012
 * @brief    Implementation of @ref Info: read / write of FIFFB_MEAS / FIFFB_MEAS_INFO and the channel-picking, projector and compensator surgery.
 *
 * Drop-in counterpart of @c mne.Info; carries everything needed to
 * interpret a continuous, epoched or evoked data matrix.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "info.h"

#include "channel_name.h"
#include "constants.h"
#include <mne/base/log.h>
#include <mne/base/string_utils.h>
#include <mne/math/linalg_kernels.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>
#include <cstdint>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Info::Info()
: InfoBase() //nchan(-1)
, sfreq(-1.0)
, linefreq(-1.0)
, highpass(-1.0)
, lowpass(-1.0)
, proj_id(-1)
, gantry_angle(-1)
, custom_ref_applied(FIFFV_MNE_CUSTOM_REF_OFF)
, acq_pars("")
, acq_stim("")
{
    meas_date[0] = -1;
    meas_date[1] = 0;
}

//=============================================================================================================

void Info::clear()
{
    InfoBase::clear();
    file_id = InfoId();
    meas_date[0] = -1;
    meas_date[1] = 0;
    sfreq = -1.0;
    linefreq = -1.0;
    highpass = -1.0;
    lowpass = -1.0;
    proj_id = -1;
    proj_name = "";
    xplotter_layout = "";
    experimenter = "";
    description = "";
    utc_offset = ""; /**< UTC offset of related meas_date (sHH:MM).*/
    gantry_angle = -1;
    custom_ref_applied = FIFFV_MNE_CUSTOM_REF_OFF;
    dev_ctf_t.clear();
    dig.clear();
    dig_trans.clear();
    projs.clear();
    comps.clear();
    acq_pars = "";
    acq_stim = "";
    hpi_coil_freqs.clear();
    device_info = DeviceInfo();
}

//=============================================================================================================

std::int32_t Info::get_current_comp()
{
    std::int32_t comp = 0;
    std::int32_t first_comp = -1;

    std::int32_t k = 0;
    for (k = 0; k < this->nchan; ++k) {
        if (this->chs[k].kind == FIFFV_MEG_CH) {
            comp = this->chs[k].chpos.coil_type >> 16;
            if (first_comp < 0)
                first_comp = comp;
            else if (comp != first_comp)
                Log::warning("Compensation is not set equally on all MEG channels");
        }
    }
    return comp;
}

//=============================================================================================================

bool Info::make_compensator(std::int32_t from, std::int32_t to, Compensation& ctf_comp, bool exclude_comp_chs) const
{
    ctf_comp.data.clear();
    const auto channels = static_cast<std::size_t>(this->nchan);
    const Matrix<double> identity = identity_matrix<double>(channels);
    if (from == to) {
        ctf_comp.data.data = identity;
        return false;
    }

    const auto find = [&](std::int32_t kind, std::string_view role) -> std::optional<Matrix<double>> {
        Matrix<double> found(channels, channels);
        if (kind != 0 && !this->make_compensator(kind, found)) {
            Log::warning("Cannot create compensator {}\n", role);
            Log::warning("Desired compensation matrix (kind = {}) not found\n", kind);
            return std::nullopt;
        }
        return found;
    };
    const auto C1 = find(from, "C1");
    const auto C2 = C1 ? find(to, "C2") : std::nullopt;
    if (!C2) {
        return false;
    }
    //
    //   s_from = (I - C1)*s_orig  =>  s_orig = (I - C1)^-1 * s_from
    //   s_to   = (I - C2)*s_orig
    //   (I + C1) is only the inverse when C1*C1 = 0, which fails as soon as
    //   reference channels are themselves compensated (e.g. CTF grade 1).
    //
    const Matrix<double> compensate = identity - *C1;
    Matrix<double> undo(channels, channels);
    if (!linalg::solve<double>(compensate, identity, undo)) {
        Log::warning("The compensation of grade {} cannot be undone: its matrix is singular.", from);
        return false;
    }
    const Matrix<double> change = (identity - *C2) * undo;

    if (exclude_comp_chs) {
        std::vector<std::size_t> pick;
        for (std::size_t k = 0; k < channels; ++k) {
            if (this->chs[k].kind != FIFFV_REF_MEG_CH) {
                pick.push_back(k);
            }
        }
        if (pick.empty()) {
            Log::warning("Nothing remains after excluding the compensation channels\n");
            return false;
        }
        Matrix<double> kept(pick.size(), channels);
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t k = 0; k < pick.size(); ++k) {
                kept[k, c] = change[pick[k], c];
            }
        }
        ctf_comp.data.data = std::move(kept);
    } else {
        ctf_comp.data.data = change;
    }
    // Raw applies the compensator only when kind is set.
    ctf_comp.kind = to;

    return true;
}

//=============================================================================================================

bool Info::make_compensator(std::int32_t kind, Matrix<double>& this_comp) const
{
    const NamedMatrix* this_data = nullptr;
    Matrix<double> presel, postsel;
    std::int32_t k = 0, col = 0, c = 0, ch = 0, row = 0, row_ch = 0, channelAvailable = 0;

    for (k = 0; k < std::ssize(this->comps); ++k) {
        if (this->comps[k].kind == kind) {
            this_data = &this->comps[k].data;

            //
            //   Create the preselector
            //
            presel = Matrix<double>(static_cast<std::size_t>(this_data->ncol), static_cast<std::size_t>(this->nchan));

            for (col = 0; col < this_data->ncol; ++col) {
                channelAvailable = 0;
                for (c = 0; c < static_cast<int>(this->ch_names.size()); ++c) {
                    if ((this_data->col_names.at(col) == this->ch_names.at(c))) {
                        ++channelAvailable;
                        ch = c;
                    }
                }
                if (channelAvailable == 0) {
                    Log::warning("Channel {} is not available in data\n", this_data->col_names.at(col));
                    return false;
                } else if (channelAvailable > 1) {
                    Log::warning("Ambiguous channel {}", this_data->col_names.at(col));
                    return false;
                }
                presel[col, ch] = 1.0;
            }
            //
            //   Create the postselector
            //
            postsel = Matrix<double>(static_cast<std::size_t>(this->nchan), static_cast<std::size_t>(this_data->nrow));

            for (c = 0; c < this->nchan; ++c) {
                channelAvailable = 0;
                for (row = 0; row < static_cast<int>(this_data->row_names.size()); ++row) {
                    if ((this->ch_names.at(c) == this_data->row_names.at(row))) {
                        ++channelAvailable;
                        row_ch = row;
                    }
                }
                if (channelAvailable > 1) {
                    Log::warning("Ambiguous channel {}", this->ch_names.at(c));
                    return false;
                } else if (channelAvailable == 1) {
                    postsel[c, row_ch] = 1.0;
                }
            }
            this_comp = postsel * this_data->data * presel;
            return true;
        }
    }
    this_comp = Matrix<double>(1, 1);
    this_comp[0, 0] = -1.0;
    return false;
}

//=============================================================================================================

Info Info::pick_info(std::span<const int> sel) const
{
    Info res = *this; //new Info(this);
    if (sel.size() == 0)
        return res;

    //ToDo when pointer List do delation
    res.chs.clear();
    res.ch_names.clear();

    std::int32_t idx = 0;
    for (std::int32_t i = 0; i < std::ssize(sel); ++i) {
        idx = sel[i];
        res.chs.push_back(this->chs[idx]);
        res.ch_names.push_back(this->ch_names[idx]);
    }
    res.nchan = static_cast<int>(sel.size());
    std::erase_if(res.bads, [&res](const std::string& bad) { return !mne::has_channel(res.ch_names, bad); });

    return res;
}

//=============================================================================================================

Expected<void> Info::rename_channels(const std::map<std::string, std::string>& mapping)
{
    StringList renamed = ch_names;
    for (const auto& [from, to] : mapping) {
        const int index = channelIndex(from);
        if (index < 0) {
            return std::unexpected(Error(ErrorCode::NotFound, std::format("rename_channels: no channel '{}'", from)));
        }
        renamed[static_cast<std::size_t>(index)] = to;
    }
    StringList sorted = renamed;
    std::ranges::sort(sorted);
    if (std::ranges::adjacent_find(sorted) != sorted.end()) {
        return std::unexpected(Error(ErrorCode::InvalidArgument, "rename_channels: the new channel names are not unique"));
    }
    const auto rename = [&mapping](std::string& name) {
        if (const auto it = mapping.find(name); it != mapping.end()) {
            name = it->second;
        }
    };
    for (std::size_t k = 0; k < chs.size(); ++k) {
        chs[k].ch_name = renamed[k];
    }
    ch_names = renamed;
    std::ranges::for_each(bads, rename);
    for (Projection& proj : projs) {
        std::ranges::for_each(proj.data.col_names, rename);
    }
    return {};
}

//=============================================================================================================

Expected<void> Info::set_channel_types(const std::map<std::string, std::string>& mapping)
{
    // MNE-Python's _human2fiff, _human2unit (get_channel_type_constants(include_defaults=True)) and coil types
    struct TypeConstants
    {
        int kind;
        int unit;
        int coil;
    };
    constexpr int unitSiemens = 110;
    constexpr int unitVoltsPerSquareMetre = 117;
    constexpr int unitPixel = 210;
    constexpr int kindDipole = 1000;
    constexpr int kindGoodness = 1001;
    static const std::map<std::string, TypeConstants, std::less<>> constants{
        {"grad", {FIFFV_MEG_CH, FIFF_UNIT_T_M, FIFFV_COIL_NONE}},
        {"mag", {FIFFV_MEG_CH, FIFF_UNIT_T, FIFFV_COIL_NONE}},
        {"ref_meg", {FIFFV_REF_MEG_CH, FIFF_UNIT_T, FIFFV_COIL_NONE}},
        {"eeg", {FIFFV_EEG_CH, FIFF_UNIT_V, FIFFV_COIL_EEG}},
        {"seeg", {FIFFV_SEEG_CH, FIFF_UNIT_V, FIFFV_COIL_EEG}},
        {"dbs", {FIFFV_DBS_CH, FIFF_UNIT_V, FIFFV_COIL_EEG}},
        {"ecog", {FIFFV_ECOG_CH, FIFF_UNIT_V, FIFFV_COIL_EEG}},
        {"eog", {FIFFV_EOG_CH, FIFF_UNIT_V, FIFFV_COIL_NONE}},
        {"emg", {FIFFV_EMG_CH, FIFF_UNIT_V, FIFFV_COIL_NONE}},
        {"ecg", {FIFFV_ECG_CH, FIFF_UNIT_V, FIFFV_COIL_NONE}},
        {"resp", {FIFFV_RESP_CH, FIFF_UNIT_V, FIFFV_COIL_NONE}},
        {"bio", {FIFFV_BIO_CH, FIFF_UNIT_V, FIFFV_COIL_NONE}},
        {"misc", {FIFFV_MISC_CH, FIFF_UNIT_NONE, FIFFV_COIL_NONE}},
        {"stim", {FIFFV_STIM_CH, FIFF_UNIT_V, FIFFV_COIL_NONE}},
        {"exci", {FIFFV_EXCI_CH, FIFF_UNIT_NONE, FIFFV_COIL_NONE}},
        {"syst", {FIFFV_SYST_CH, FIFF_UNIT_NONE, FIFFV_COIL_NONE}},
        {"ias", {FIFFV_IAS_CH, FIFF_UNIT_NONE, FIFFV_COIL_NONE}},
        {"gof", {kindGoodness, FIFF_UNIT_NONE, FIFFV_COIL_NONE}},
        {"dipole", {kindDipole, FIFF_UNIT_NONE, FIFFV_COIL_NONE}},
        {"fnirs_cw_amplitude", {FIFFV_FNIRS_CH, FIFF_UNIT_V, FIFFV_COIL_FNIRS_CW_AMPLITUDE}},
        {"fnirs_fd_ac_amplitude", {FIFFV_FNIRS_CH, FIFF_UNIT_V, FIFFV_COIL_FNIRS_FD_AC_AMPLITUDE}},
        {"fnirs_fd_phase", {FIFFV_FNIRS_CH, FIFF_UNIT_RAD, FIFFV_COIL_FNIRS_FD_PHASE}},
        {"fnirs_od", {FIFFV_FNIRS_CH, FIFF_UNIT_NONE, FIFFV_COIL_FNIRS_OD}},
        {"hbo", {FIFFV_FNIRS_CH, FIFF_UNIT_MOL, FIFFV_COIL_FNIRS_HBO}},
        {"hbr", {FIFFV_FNIRS_CH, FIFF_UNIT_MOL, FIFFV_COIL_FNIRS_HBR}},
        {"csd", {FIFFV_EEG_CH, unitVoltsPerSquareMetre, FIFFV_COIL_NONE}},
        {"temperature", {FIFFV_TEMPERATURE_CH, FIFF_UNIT_CEL, FIFFV_COIL_NONE}},
        {"gsr", {FIFFV_GALVANIC_CH, unitSiemens, FIFFV_COIL_NONE}},
        {"eyegaze", {FIFFV_EYETRACK_CH, unitPixel, FIFFV_COIL_NONE}},
        {"pupil", {FIFFV_EYETRACK_CH, FIFF_UNIT_NONE, FIFFV_COIL_NONE}},
    };
    std::vector<ChannelInfo> changed = chs;
    for (const auto& [name, type] : mapping) {
        const int index = channelIndex(name);
        if (index < 0) {
            return std::unexpected(Error(ErrorCode::NotFound, std::format("set_channel_types: no channel '{}'", name)));
        }
        const auto it = constants.find(type);
        if (it == constants.end()) {
            return std::unexpected(Error(ErrorCode::InvalidArgument, std::format("set_channel_types: unknown channel type '{}'", type)));
        }
        ChannelInfo& ch = changed[static_cast<std::size_t>(index)];
        if (ch.kind != it->second.kind) {
            for (const Projection& proj : projs) {
                if (has_channel(proj.data.col_names, name)) {
                    return std::unexpected(
                        Error(ErrorCode::InvalidArgument, std::format("set_channel_types: {} is a channel of the projector \"{}\"", name, proj.desc)));
                }
            }
        }
        ch.kind = it->second.kind;
        if (ch.unit != it->second.unit) {
            ch.unit_mul = FIFF_UNITM_NONE;
        }
        ch.unit = it->second.unit;
        // As MNE-Python: the coil of the EEG-like and fNIRS types, none for every other one (csd and the eye tracking
        // types too, which set_channel_types_eyetrack sets)
        ch.chpos.coil_type = it->second.coil;
    }
    chs = std::move(changed);
    return {};
}

//=============================================================================================================

std::vector<ChannelInfo> Info::set_current_comp(std::vector<ChannelInfo>& listChannelInfo, std::int32_t value)
{
    std::vector<ChannelInfo> newList;
    std::int32_t k = 0;
    std::int32_t coil_type = 0;

    for (k = 0; k < std::ssize(listChannelInfo); ++k)
        newList.push_back(listChannelInfo[k]);

    std::int32_t lower_half = 65535; // hex2dec('FFFF');
    for (k = 0; k < std::ssize(listChannelInfo); ++k) {
        if (listChannelInfo[k].kind == FIFFV_MEG_CH) {
            coil_type = listChannelInfo[k].chpos.coil_type & lower_half;
            newList[k].chpos.coil_type = (coil_type | (value << 16));
        }
    }
    return newList;
}

//=============================================================================================================

void Info::print() const
{
    Log::info("Sample frequency: {}", sfreq);
    Log::info("LineFreq: {} | Highpass: {} | Lowpass: {}", linefreq, highpass, lowpass);
    Log::info("Number of digitizer points: {}", dig.size());
    for (auto& point : dig) {
        if (point.kind == FIFFV_POINT_HPI) {
            Log::info("HPI Point {} - {}, {}, {}", point.ident, point.r[0], point.r[1], point.r[2]);
        }
    }
}
