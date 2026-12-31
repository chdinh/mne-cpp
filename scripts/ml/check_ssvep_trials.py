#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare native SSVEP decisions and abstention with MNE-Python, SciPy and NumPy."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from scipy import linalg, signal

if __package__:
    from .run_decoding import run
else:
    from run_decoding import run


def example():
    """Deterministic EEG in volts. No stimulus presentation or human recordings."""
    samples = np.arange(64)
    phase = 2 * np.pi * samples / 64
    trials = []
    # The second held-out 8 Hz trial starts weakly. One 12 Hz trial has
    # a distractor, and one idle trial tests a false positive.
    for i, target in enumerate((8, 12, None, 8, 12, None, 8, 12, None)):
        values = 0.6 * np.sin(3 * phase + i) + 0.2 * np.cos(22 * phase - i)
        if target:
            values += np.sin(target * phase + i * 0.37) + 0.8 * np.cos(2 * target * phase - i)
        if i == 6:
            values[:32] += 0.85 * np.sin(20 * phase[:32])
        if i == 7:
            values += 2.4 * np.cos(8 * phase + 1)
        if i == 8:
            values += 0.95 * np.sin(12 * phase)
        # Large pre-response samples must not enter the analysis or its padding.
        data = np.r_[np.arange(8) * 10, values].round(6) * 1e-6
        trials.append(dict(id=100 + i, begin=25800 + 100 * i, channels=["Oz"], data=[data.round(12).tolist()],
                           frequency_hz=target, held_out=i >= 3))
    return dict(schema="mne-analyze/ssvep-trials-1", sfreq=64, unit="V", latency_samples=8, durations=[32, 64], trials=trials)


def unique_keys(items):
    """Reject duplicate trigger codes and trial metadata before labels are overwritten."""
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate label key or event code {key!r}")
        result[key] = value
    return result


def event_trials(raw, events):
    """Match every positive stimulus onset to an explicit target or no-control label."""
    if not isinstance(events, dict) or set(events) != {"stim_channel", "codes", "holdout_begin"}:
        raise ValueError("Provide events.stim_channel, codes and the original sample of the first held-out event")
    stim, codes, holdout = (events[key] for key in ("stim_channel", "codes", "holdout_begin"))
    good = [raw.ch_names[i] for i in mne.pick_types(raw.info, meg=False, stim=True, exclude="bads")]
    if stim not in good or type(holdout) is not int:
        raise ValueError("Choose a good stimulus channel and an integer holdout_begin")
    if not isinstance(codes, dict) or not codes or any(
            not isinstance(key, str) or not key.isascii() or not key.isdecimal() or key.startswith("0") or len(key) > 10 or int(key) > 2**31 - 1
            for key in codes):
        raise ValueError("Map positive integer trigger codes to frequencies in Hz or null for no control")
    levels = raw.get_data(picks=[stim], verbose=False)[0]
    if (not np.isfinite(levels).all() or levels.min() < 0 or levels.max() > 2**31 - 1
            or not np.array_equal(levels, np.floor(levels))):
        raise ValueError("The stimulus channel must contain finite, nonnegative integer codes")
    if levels[0] != 0:
        raise ValueError("Recording starts with a high trigger. Include a baseline sample before the first onset")
    onsets = mne.find_events(raw, stim_channel=stim, consecutive=True, shortest_event=1,
                             output="onset", verbose=False)
    if holdout not in onsets[:, 0]:
        raise ValueError("holdout_begin must be the exact original sample of a trigger onset")
    trials = []
    for index, (sample, _, code) in enumerate(onsets):
        if str(code) not in codes:
            raise ValueError(f"Unmapped trigger {code} at original sample {sample}")
        trials.append(dict(id=index, begin=int(sample), frequency_hz=codes[str(code)],
                           held_out=bool(sample >= holdout)))
    return trials


def from_raw(path, labels):
    """Extract original-clock EEG in volts, rejecting bad channels, spans and discontinuities."""
    with mne.io.read_raw(path, preload=False, verbose=False) as raw:
        return extract_trials(raw, labels)


def window_settings(labels):
    latency = labels["latency_samples"]
    durations = labels["durations"]
    if (type(latency) is not int or latency < 0 or not isinstance(durations, list) or not 1 <= len(durations) <= 32
            or any(type(n) is not int or n < 2 for n in durations) or durations != sorted(set(durations))
            or latency + durations[-1] > 16384):
        raise ValueError("Use nonnegative latency and increasing durations within 16384 samples")
    return latency, durations


def extract_trials(raw, labels):
    """Validate labels and windows before passing any observations to Analyze."""
    bases = {"channels", "latency_samples", "durations"}
    if not isinstance(labels, dict) or set(labels) not in (bases | {"events"}, bases | {"trials"}):
        raise ValueError("Supply channels, latency_samples, durations and exactly one of events or trials")
    channels = labels["channels"]
    eeg = [raw.ch_names[i] for i in mne.pick_types(raw.info, meg=False, eeg=True, exclude="bads")]
    if (not isinstance(channels, list) or not 1 <= len(channels) <= 128 or not all(isinstance(ch, str) for ch in channels)
            or len(set(channels)) != len(channels) or not set(channels).issubset(eeg)):
        raise ValueError("Choose 1–128 distinct, good EEG channels from the recording")
    latency, durations = window_settings(labels)
    size = latency + durations[-1]
    rows = event_trials(raw, labels["events"]) if "events" in labels else labels["trials"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected labelled trials in both partitions")
    if len(rows) * len(durations) * 3 > 16384:
        raise ValueError("Too many trials and durations for one Analyze job")
    # A zero-duration BAD/EDGE boundary does not create NaNs in get_data.
    # Annotations attached to Raw include its first time, even after cropping.
    annotations = raw.annotations
    marked = np.array([label.lower().startswith(("bad", "edge")) for label in annotations.description], dtype=bool)
    starts = annotations.onset[marked] - raw.first_time
    ends = starts + annotations.duration[marked]
    cuts = raw.time_as_index(starts, use_rounding=True) + raw.first_samp
    stops = raw.time_as_index(ends, use_rounding=True) + raw.first_samp
    trials = []
    ids = set()
    partitions = {False: set(), True: set()}
    previous_end = raw.first_samp
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"id", "begin", "frequency_hz", "held_out"}
                or type(row["id"]) is not int or not 0 <= row["id"] < 2**32 or row["id"] in ids
                or type(row["held_out"]) is not bool):
            raise ValueError("Use unique unsigned trial IDs and explicit Boolean held_out flags")
        start, frequency = row["begin"], row["frequency_hz"]
        if frequency is not None and (type(frequency) not in (float, int) or not 0 < frequency < raw.info["sfreq"] / 2):
            raise ValueError(f"Invalid target frequency for trial {row['id']}")
        if type(start) is not int or start < 0 or start < previous_end or start + size > raw.last_samp + 1:
            raise ValueError(f"Trial {row['id']} overlaps its predecessor or leaves the raw file")
        if np.any((cuts < start + size) & (stops > start)):
            raise ValueError(f"Trial {row['id']} crosses a BAD or EDGE annotation")
        data = raw.get_data(picks=channels, start=start - raw.first_samp, stop=start + size - raw.first_samp,
                            reject_by_annotation="NaN", verbose=False)
        if not np.isfinite(data).all():
            raise ValueError(f"Trial {row['id']} intersects a BAD annotation or nonfinite samples")
        ids.add(row["id"])
        partitions[row["held_out"]].add(frequency)
        trials.append(dict(row, channels=channels, data=data.tolist()))
        previous_end = start + size
    if partitions[False] != partitions[True] or None not in partitions[False] or len(partitions[False]) < 3:
        raise ValueError("Both partitions must contain the same targets and an explicit no-control condition")
    if len(trials) * len(durations) * len(partitions[False]) > 16384:
        raise ValueError("Limit trials × durations × (targets + 1) to 16384 per job")
    return dict(schema="mne-analyze/ssvep-trials-1", sfreq=raw.info["sfreq"], unit="V",
                latency_samples=latency, durations=durations, trials=trials)


def validate_trials(data, params):
    """Check the complete recorded support, including latency and unused trial tails."""
    if (not isinstance(data, dict) or set(data) != {"schema", "sfreq", "unit", "latency_samples", "durations", "trials"}
            or data["schema"] != "mne-analyze/ssvep-trials-1" or data["unit"] != "V"):
        raise ValueError("Supply mne-analyze/ssvep-trials-1 with EEG in volts")
    rate, trials = data["sfreq"], data["trials"]
    latency, durations = window_settings(data)
    if type(rate) not in (int, float) or not np.isfinite(rate) or rate <= 0:
        raise ValueError("Supply a finite positive EEG sample rate in Hz")
    harmonics, frequencies = params["harmonics"], params["frequencies"]
    bank, threshold = params["filter_bank"], params["threshold"]
    if (type(harmonics) is not int or not 1 <= harmonics <= 8 or not isinstance(frequencies, list)
            or not 2 <= len(frequencies) <= 64
            or any(type(f) not in (int, float) or not 0 < harmonics * f < rate / 2 for f in frequencies)
            or len(set(frequencies)) != len(frequencies)):
        raise ValueError("Use 2–64 distinct positive frequencies and 1–8 harmonics strictly below Nyquist")
    if (type(threshold) not in (int, float) or not 0 < threshold <= 1 or not isinstance(bank, list)
            or not 3 <= len(bank) <= 9 or any(type(f) not in (int, float) or not 0 < f < rate / 2 for f in bank)
            or bank != sorted(set(bank))):
        raise ValueError("Use a threshold in (0, 1] and 3–9 increasing filter bank edges below Nyquist")
    if not isinstance(trials, list) or not trials or len(trials) * len(durations) * (len(frequencies) + 1) > 16384:
        raise ValueError("Require trials with trials × durations × (targets + 1) at most 16384")
    channels = trials[0]["channels"]
    if (not isinstance(channels, list) or not 1 <= len(channels) <= 128
            or not all(isinstance(ch, str) and ch for ch in channels) or len(set(channels)) != len(channels)):
        raise ValueError("Use 1–128 distinct, nonempty EEG channel names")
    previous_end = 0
    ids = set()
    partitions = {False: set(), True: set()}
    for row in trials:
        if (not isinstance(row, dict) or set(row) != {"id", "begin", "channels", "data", "held_out", "frequency_hz"}
                or type(row["id"]) is not int or not 0 <= row["id"] < 2**32 or row["id"] in ids
                or type(row["held_out"]) is not bool or row["channels"] != channels):
            raise ValueError("Match channel order, unique unsigned trial IDs, explicit held_out and target labels")
        frequency = row["frequency_hz"]
        if frequency is not None and (type(frequency) not in (int, float) or frequency not in frequencies):
            raise ValueError(f"Unknown target frequency for trial {row['id']}")
        rows = row["data"]
        if (not isinstance(rows, list) or len(rows) != len(channels) or not isinstance(rows[0], list)
                or not latency + durations[-1] <= len(rows[0]) <= 16384
                or any(not isinstance(values, list) or len(values) != len(rows[0])
                       or any(type(value) not in (float, int) for value in values) for values in rows)
                or not np.isfinite(np.asarray(rows, float)).all()):
            raise ValueError(f"Trial {row['id']} needs finite equal EEG rows covering latency and all windows")
        start = row["begin"]
        if type(start) is not int or start < previous_end or start + len(rows[0]) >= 2**63:
            raise ValueError(f"Trial {row['id']} overlaps its predecessor or leaves the original sample range")
        previous_end = start + len(rows[0])
        ids.add(row["id"])
        partitions[row["held_out"]].add(frequency)
    if any(group != {*frequencies, None} for group in partitions.values()):
        raise ValueError("Both partitions require every target and an explicit no-control condition")


def score(data, rate, frequencies, harmonics):
    """Principal angles using a rank-revealing SVD of EEG and QR of harmonic pairs."""
    n = data.shape[1]
    anchored = (data - data[:, :1]).T
    basis = linalg.orth(anchored - anchored.mean(axis=0))
    if basis.shape[1] + 2 * harmonics >= n:
        raise ValueError("Too few samples for independent centered EEG and harmonic subspaces")
    correlations = []
    for frequency in frequencies:
        phase = 2 * np.pi * frequency * np.outer(np.arange(n) / rate, np.arange(1, harmonics + 1))
        # Check the measured basis first. Adding an offset before sampling the sinusoids can
        # give a numerically flat cosine a spurious second dimension at tiny frequencies.
        sine, cosine = np.sin(phase), np.cos(phase) - 1
        sine -= sine.mean(axis=0)
        cosine -= cosine.mean(axis=0)
        if np.linalg.matrix_rank(np.c_[sine, cosine]) != 2 * harmonics:
            raise ValueError(f"Rank-deficient harmonic reference at {frequency} Hz")
        # Deliberately rotate the phase after centering. Each pair spans the same subspace.
        s, c = np.sin(.731), np.cos(.731)
        q, _ = np.linalg.qr(np.c_[sine*c + cosine*s, cosine*c - sine*s])
        rho = np.linalg.svd(basis.T @ q, compute_uv=False)[0] if basis.shape[1] else 0
        correlations.append(rho)
    return basis.shape[1], np.array(correlations)


def decision(scores, frequencies, threshold, n):
    eps = np.finfo(float).eps * n
    scores = np.where(scores >= 1 - eps, 1, np.where(scores <= eps, 0, scores))
    if scores.max() < threshold or np.count_nonzero(scores.max() - scores <= eps) != 1:
        return None
    return frequencies[scores.argmax()]


def target_phase(eeg, latency, rate, target, harmonics):
    """Fit the first raw sensor directly in trigger-relative time, independently of native rotation."""
    if target is None:
        return None
    samples = eeg.shape[1]
    # Reduce the initial phase modulo one cycle before adding the sample grid. Evaluating
    # large angles separately can leak a pure fundamental into absent harmonics by roundoff.
    cycles_per_sample = target / rate
    cycles = (latency * cycles_per_sample) % 1 + np.arange(samples) * cycles_per_sample
    angles = 2 * np.pi * np.outer(cycles, np.arange(1, harmonics + 1))
    design = np.column_stack((np.ones(samples), np.cos(angles), np.sin(angles)))
    observed = eeg[0] - eeg[0, 0]
    tolerance = np.finfo(float).eps * samples
    fit, _, rank, singular = linalg.lstsq(design, observed, cond=tolerance)
    if rank != design.shape[1]:
        return dict(status="rank_deficient")
    phasors = fit[1+harmonics:] + 1j * fit[1:1+harmonics]
    floor = np.max(np.abs(observed)) * tolerance * singular[0] / singular[-1]
    return dict(status="fitted", offset_v=float(fit[0] + eeg[0, 0]),
                residual_rms_v=float(linalg.norm(design @ fit - observed) / np.sqrt(samples)),
                amplitudes_v=np.abs(phasors).tolist(),
                phases_rad=[float(np.angle(value)) if abs(value) > floor else None for value in phasors])


def reference(data, params):
    validate_trials(data, params)
    frequencies = params["frequencies"]
    harmonics = params["harmonics"]
    edges = params["filter_bank"]
    threshold = params["threshold"]
    rate = data["sfreq"]
    latency = data["latency_samples"]
    groups = []
    filters = [mne.filter.create_filter(None, rate, low, edges[-1], method="iir",
                                        iir_params=dict(order=4, ftype="butter", output="sos"), verbose=False)
               for low in edges[:-1]]
    weights = np.arange(1, len(filters) + 1, dtype=float) ** -1.25 + 0.25
    order = [*frequencies, None]
    for n in data["durations"]:
        decisions = []
        for trial in data["trials"]:
            eeg = np.asarray(trial["data"])[:, latency:latency + n]
            rank, scores = score(eeg, rate, frequencies, harmonics)
            bands = []
            for design in filters:
                filtered = signal.sosfiltfilt(design["sos"], eeg - eeg[:, :1], padlen=min(n - 1, design["padlen"]))
                bands.append(score(filtered, rate, frequencies, harmonics)[1])
            rms = np.sqrt(np.average(np.square(bands), axis=0, weights=weights))
            start = trial["begin"] + latency
            decisions.append(dict(id=trial["id"], target_hz=trial["frequency_hz"], held_out=trial["held_out"],
                                  begin=start, end=start + n, rank=rank, correlations=scores.tolist(),
                                  target_phase=target_phase(eeg, latency, rate, trial["frequency_hz"], harmonics),
                                  frequency_hz=decision(scores, frequencies, threshold, n), fbcca_scores=rms.tolist(),
                                  fbcca_frequency_hz=decision(rms, frequencies, threshold, n)))
        group = dict(samples=n, seconds=n / rate, decisions=decisions)
        for name in ("calibration", "test"):
            group[name] = {}
            for method, field in (("cca", "frequency_hz"), ("fbcca", "fbcca_frequency_hz")):
                matrix = np.zeros((len(order), len(order)), dtype=int)
                for trial in decisions:
                    if trial["held_out"] == (name == "test"):
                        matrix[order.index(trial["target_hz"]), order.index(trial[field])] += 1
                if not matrix.sum(axis=1).all():
                    raise ValueError(f"Missing target or no-control trials in {name}")
                hits = matrix.diagonal()[:-1]
                targets = matrix[:-1].sum()
                group[name][method] = dict(confusion=matrix.ravel().tolist(), target_trials=int(targets),
                                           no_control_trials=int(matrix[-1].sum()), accuracy=hits.sum() / targets,
                                           balanced_accuracy=(hits / matrix[:-1].sum(axis=1)).mean(),
                                           target_abstention=matrix[:-1, -1].sum() / targets,
                                           no_control_abstention=matrix[-1, -1] / matrix[-1].sum())
        groups.append(group)
    return dict(channels=data["trials"][0]["channels"], sfreq=rate, latency_samples=latency, threshold=threshold,
                phase_reference=dict(channel=data["trials"][0]["channels"][0], origin="trial_begin", waveform="sine"),
                harmonics=harmonics, filter_bank=edges, causal=False, confusion_order_hz=order, durations=groups)


def verify(result, expected, path=""):
    if isinstance(expected, dict):
        for key, value in expected.items():
            verify(result[key], value, f"{path}/{key}")
    elif path.endswith(("/correlations", "/fbcca_scores")):
        np.testing.assert_allclose(result, expected, atol=1e-9, rtol=0, err_msg=path)
    elif isinstance(expected, list):
        for i, (actual, value) in enumerate(zip(result, expected, strict=True)):
            verify(actual, value, f"{path}/{i}")
    elif isinstance(expected, float) and "/phases_rad/" in path:
        if type(result) not in (int, float) or not -np.pi <= result <= np.pi:
            raise ValueError(f"{path} requires a phase in radians between -pi and pi")
        difference = np.angle(np.exp(1j * (result - expected)))
        np.testing.assert_allclose(difference, 0., atol=1e-9, rtol=0, err_msg=path)
    elif isinstance(expected, float):
        np.testing.assert_allclose(result, expected, atol=1e-14, rtol=0, err_msg=path)
    else:
        np.testing.assert_equal(result, expected, err_msg=path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Aligned trial JSON")
    source.add_argument("--raw", type=Path, help="Local raw EEG recording, paired with --labels")
    parser.add_argument("--labels", type=Path, help="Channels, latency, durations and original-clock trials or stimulus events")
    parser.add_argument("--frequencies", nargs="+", type=float, default=[8, 12])
    parser.add_argument("--filter-bank", nargs="+", type=float, default=[6, 14, 25])
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--harmonics", type=int, default=2)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--prepare", type=Path, help="New private folder for validated Analyze trials and parameters")
    target.add_argument("--mcp", type=Path, help="Local mne_mcp beside mne_analyze")
    target.add_argument("--result", type=Path, help="Compare a saved app.job result")
    args = parser.parse_args()
    if bool(args.raw) != bool(args.labels):
        parser.error("--raw and --labels must be used together")
    try:
        if args.raw:
            labels = json.loads(args.labels.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
            data = from_raw(args.raw, labels)
        elif args.input:
            data = json.loads(args.input.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
        else:
            data = example()
        params = dict(frequencies=args.frequencies, harmonics=args.harmonics, threshold=args.threshold, filter_bank=args.filter_bank)
        payload = json.dumps(data, allow_nan=False).encode("utf-8")
        if len(payload) > 16 * 1024**2:
            parser.error("Choose fewer trials or channels to fit Analyze's 16 MiB limit")
        expected = reference(data, params)
        if args.prepare:
            args.prepare.mkdir(mode=0o700, parents=True, exist_ok=False)
            path = args.prepare / "ssvep-trials.json"
            path.write_bytes(payload)
            settings = dict(file=str(path.resolve()), **params)
            (args.prepare / "parameters.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
            print("Prepared ssvep-trials.json and parameters.json for analyze.decode.ssvep. Keep both private.")
            raise SystemExit(0)
        if args.mcp:
            result = run(args.mcp.resolve(strict=True), data, params, "analyze.decode.ssvep")
        else:
            result = json.loads(args.result.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
        verify(result, expected)
    except (OSError, KeyError, TypeError, IndexError, ValueError, OverflowError, RuntimeError, AssertionError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    for group in result["durations"]:
        print(f"{group['seconds']:.3g} s held out")
        for method, values in group["test"].items():
            print(f"  {method} target accuracy {values['accuracy']:.2%}, no-control abstention {values['no_control_abstention']:.2%}")
    print(f"Matched MNE-Python {mne.__version__}, SciPy and NumPy on {len(data['trials'])} trials.")
