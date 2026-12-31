#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Read separate speech calibration and evaluation blocks on a single original sensor clock."""

import mne
from mne.io.constants import FIFF
import numpy as np


def read_sensor_blocks(path, plan, *, allow_intracranial=False):
    """Return one modality, physical unit, sample rate and the two chronological sensor blocks."""
    with mne.io.read_raw(path, preload=False, verbose=False) as raw:
        return _extract(raw, plan, allow_intracranial)


def _extract(raw, plan, allow_intracranial):
    channels = plan["channels"]
    if (not isinstance(channels, list) or not 1 <= len(channels) <= 128
            or not all(isinstance(ch, str) and ch for ch in channels) or len(set(channels)) != len(channels)
            or not set(channels).issubset(raw.ch_names)):
        raise ValueError("Choose distinct sensor names present in the recording")
    kinds = set(raw.get_channel_types(picks=channels))
    units = {"eeg": "V", "mag": "T", "grad": "T/m"}
    if allow_intracranial:
        units.update(ecog="V", seeg="V")
    if len(kinds) != 1 or not kinds.issubset(units) or set(channels).intersection(raw.info["bads"]):
        raise ValueError("Choose good sensors of one supported type with a common physical unit")
    kind = kinds.pop()
    expected = {"V": FIFF.FIFF_UNIT_V, "T": FIFF.FIFF_UNIT_T, "T/m": FIFF.FIFF_UNIT_T_M}[units[kind]]
    if any(raw.info["chs"][raw.ch_names.index(name)]["unit"] != expected for name in channels):
        raise ValueError(f"Check the physical sensor units. Expected {units[kind]} for {kind}")
    rate = raw.info["sfreq"]

    def block(row):
        start, stop = row["begin"], row["end"]
        if (type(start) is not int or type(stop) is not int or start < max(0, raw.first_samp) or stop > raw.last_samp + 1
                or not 2 <= stop - start <= 16384):
            raise ValueError("Require 2–16384 original sensor samples inside Raw")
        for label in raw.annotations:
            onset = round(label["onset"] * rate)
            end = round((label["onset"] + label["duration"]) * rate)
            if (label["description"].lower().startswith(("bad", "edge")) and onset < stop
                    and (onset >= start or end > start)):
                raise ValueError(f"Selected interval intersects annotation {label['description']}")
        eeg = raw.get_data(picks=channels, start=start - raw.first_samp, stop=stop - raw.first_samp,
                           reject_by_annotation="NaN", verbose=False)
        if not np.isfinite(eeg).all():
            raise ValueError("Selected interval contains nonfinite or bad samples")
        return dict(begin=start, channels=channels, data=eeg.tolist())

    training = block(plan["training"])
    held_out = block(plan["held_out"])
    if plan["training"]["end"] > held_out["begin"]:
        raise ValueError("Use a separate later test block on the same sensor clock")
    return ("meg" if kind in ("mag", "grad") else kind), units[kind], rate, training, held_out


def recorded_cues(path, channel, held, codes):
    """Return original onset samples and integer codes at changes to prespecified stimulus values."""
    with mne.io.read_raw(path, preload=False, verbose=False) as raw:
        if (channel not in raw.ch_names or channel in raw.info["bads"]
                or raw.get_channel_types(picks=[channel]) != ["stim"]):
            raise ValueError("Choose a good stimulus channel for the recorded cues")
        # Include the preceding sample so a sustained pulse cannot become a new cue at the block edge.
        start = max(0, held["begin"] - raw.first_samp - 1)
        values = raw.get_data(picks=[channel], start=start, stop=held["end"] - raw.first_samp)[0]
        if (not np.isfinite(values).all() or (values < 0).any() or (values >= 2**31).any()
                or not np.equal(values, np.floor(values)).all()):
            raise ValueError("Stimulus channel must contain finite nonnegative integer codes")
        changes = np.flatnonzero(np.diff(values, prepend=0) != 0)
        return [(int(raw.first_samp + start + i), int(values[i])) for i in changes
                if raw.first_samp + start + i >= held["begin"] and values[i] in codes]
