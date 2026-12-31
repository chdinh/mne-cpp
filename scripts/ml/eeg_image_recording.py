#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Join local stimulus files, presentation logs, fixed descriptors and raw EEG for image retrieval."""

import json

import mne
from mne.io.constants import FIFF
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identifier(value):
    require(type(value) is int and 0 <= value < 2**32, "Use unsigned 32-bit image and concept IDs")
    return value


def sources(path, sha256):
    images = {}
    seen = set()
    for row in json.loads(path.read_text(encoding="utf-8")):
        image = identifier(row["id"])
        identifier(row["concept"])
        require(type(row["held_out"]) is bool and type(row["code"]) is int and 0 < row["code"] < 2**31,
                f"Image {image} needs a Boolean held_out and a positive trigger code")
        digest = sha256(path.parent / row["file"])
        require(digest == row["sha256"], f"Image {image} differs from its declared source")
        require(image not in images and digest not in seen, f"Repeated image ID or source bytes at {image}")
        images[image] = row
        seen.add(digest)
    require(1 <= len(images) <= 100000, "Require a nonempty image manifest of at most 100000 entries")
    return images


def descriptors(path, images):
    """Align the feature rows by exact image identity, never by file order."""
    with np.load(path, allow_pickle=False) as archive:
        require(sorted(archive.files) == ["features", "image_ids", "source_sha256"], "Invalid descriptor archive")
        ids, hashes, features = (archive[key] for key in ("image_ids", "source_sha256", "features"))
    require(ids.dtype.kind in "iu" and ids.shape == hashes.shape == (len(images),) and set(ids) == set(images)
            and features.ndim == 2 and features.shape[0] == len(ids),
            "Use one descriptor and source digest per image ID")
    indices = {int(image): i for i, image in enumerate(ids)}
    for image, row in images.items():
        require(hashes[indices[image]] == row["sha256"], f"Wrong descriptor source for image {image}")
    return features[[indices[image] for image in images]]


def recording(folder, plan, sha256):
    """Extract unprojected epochs in volts only after matching every trigger against the display log."""
    images_path = folder / plan["images"]
    log_path = folder / plan["presentations"]
    feature_path = folder / plan["descriptors"]
    images = sources(images_path, sha256)
    features = descriptors(feature_path, images)
    log = json.loads(log_path.read_text(encoding="utf-8"))
    require(isinstance(log, list) and 1 <= len(log) <= 200000, "Use 1–200000 presentation rows")
    ids, onsets, codes = [], [], []
    for i, event in enumerate(log):
        image = identifier(event["image"])
        require(image in images and event["sha256"] == images[image]["sha256"], f"Presentation {i} has the wrong source")
        require(type(event["sample"]) is int and 0 <= event["sample"] < 2**63,
                f"Presentation {i} requires an original acquisition sample")
        ids.append(image)
        onsets.append(event["sample"])
        codes.append(images[image]["code"])
    require({k for k, row in images.items() if not row["held_out"]}.issubset(ids),
            "An unpresented training image would enter the test gallery")
    channels, stim = plan["channels"], plan["stim_channel"]
    lag, samples = plan["first_lag"], plan["samples"]
    require(isinstance(channels, list) and all(isinstance(ch, str) and ch for ch in channels)
            and len(set(channels)) == len(channels) and len(channels) > 0, "Provide distinct EEG channel names")
    require(type(lag) is int and abs(lag) < 2**31 and type(samples) is int and 0 < samples * len(channels) <= 4096
            and len(ids) * samples * len(channels) <= 128 * 1024**2, "Check epoch timing and benchmark dimensions")
    with mne.io.read_raw_fif(folder / plan["raw"], preload=False, on_split_missing="raise", verbose=False) as raw:
        rate = raw.info["sfreq"]
        require(rate == plan["sfreq"], "Sampling rate differs from the original recording")
        require(set(channels + [stim]) <= set(raw.ch_names) and not set(channels + [stim]).intersection(raw.info["bads"]),
                "Choose existing good channels and a good stimulus channel")
        require(set(raw.get_channel_types(picks=channels)) == {"eeg"} and raw.get_channel_types(picks=[stim]) == ["stim"],
                "Require EEG sensors and a separate stimulus channel")
        for ch in channels:
            info = raw.info["chs"][raw.ch_names.index(ch)]
            require(info["unit"] == FIFF.FIFF_UNIT_V and info["unit_mul"] == 0, f"Expected EEG in volts for {ch}")
        stimulus = raw.get_data(picks=[stim])[0]
        require(np.isfinite(stimulus).all() and (stimulus >= 0).all() and (stimulus < 2**31).all()
                and np.equal(stimulus, np.floor(stimulus)).all(), "Require integral nonnegative stimulus samples")
        events = mne.find_events(raw, stim_channel=stim, shortest_event=1, initial_event=True,
                                 consecutive=True, verbose=False)
        ignored = plan.get("ignore_codes", [])
        require(isinstance(ignored, list) and all(type(v) is int and v > 0 for v in ignored)
                and not set(ignored).intersection(row["code"] for row in images.values()),
                "Ignore only explicitly unrelated non-image trigger codes")
        events = events[~np.isin(events[:, 2], ignored)]
        require(len(events) == len(ids), "Number of stimulus triggers differs from the presentation log")
        for i, (sample, _, code) in enumerate(events):
            require(onsets[i] == sample and codes[i] == code, f"Trigger mismatch at presentation {i}, raw sample {sample}")
        begin = events[:, 0] + lag
        require(begin[0] >= max(raw.first_samp, 0) and begin[-1] + samples <= raw.last_samp + 1
                and (np.diff(begin) >= samples).all(), "EEG epochs overlap or fall outside the recording")
        for annotation in raw.annotations:
            if annotation["description"].lower().startswith(("bad", "edge")):
                start = round(annotation["onset"] * rate)
                end = round((annotation["onset"] + annotation["duration"]) * rate)
                index = np.searchsorted(begin, max(start + 1, end)) - 1
                require(index < 0 or begin[index] + samples <= start, "An epoch intersects a BAD or EDGE annotation")
        epochs = mne.Epochs(raw, events, tmin=lag / rate, tmax=(lag + samples - 1) / rate, baseline=None,
                            picks=channels, proj=False, preload=True, reject_by_annotation=True, verbose=False)
        require(epochs.ch_names == channels and np.array_equal(epochs.events, events)
                and np.array_equal(np.rint(epochs.times * rate), np.arange(lag, lag + samples)),
                "Epoching dropped or shifted events, channels or lags")
        eeg = epochs.get_data(copy=False)
        provenance = dict(mne=mne.__version__, first_sample=int(raw.first_samp), samples=int(raw.n_times),
                          stim_channel=stim, ignored_codes=ignored, raw_sha256=[sha256(file) for file in raw.filenames],
                          images_sha256=sha256(images_path), descriptors_sha256=sha256(feature_path),
                          presentations_sha256=sha256(log_path), onsets=onsets, codes=codes,
                          unique_trigger_per_image=len({row["code"] for row in images.values()}) == len(images),
                          source_sha256=[row["sha256"] for row in images.values()])
    return dict(participant=np.asarray(plan["participant"]), unit=np.asarray("V"), channels=np.array(channels),
                sfreq=np.asarray(rate), first_lag=np.asarray(lag), ridge=np.asarray(plan["ridge"]),
                image_ids=np.array(list(images)), concept_ids=np.array([row["concept"] for row in images.values()]),
                features=features, begin=begin, trial_ids=np.array(ids), eeg=eeg,
                held_out=np.array([images[i]["held_out"] for i in ids]), provenance=provenance)
