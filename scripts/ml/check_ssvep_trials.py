#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare native SSVEP decisions and abstention with MNE-Python, SciPy and NumPy."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import mne
import numpy as np
from scipy import linalg, signal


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


def from_raw(path, labels):
    """Extract original-clock EEG in volts, rejecting marked channels and BAD spans."""
    raw = mne.io.read_raw(path, preload=False, verbose=False)
    channels = labels["channels"]
    eeg = [raw.ch_names[i] for i in mne.pick_types(raw.info, meg=False, eeg=True, exclude="bads")]
    if not channels or len(set(channels)) != len(channels) or not set(channels).issubset(eeg):
        raise ValueError("Choose distinct, good EEG channels from the recording")
    latency = labels["latency_samples"]
    durations = labels["durations"]
    size = latency + max(durations)
    trials = []
    previous_end = raw.first_samp
    for row in labels["trials"]:
        start = row["begin"]
        if type(start) is not int or start < previous_end or start + size > raw.last_samp + 1:
            raise ValueError(f"Trial {row['id']} overlaps its predecessor or leaves the raw file")
        data = raw.get_data(picks=channels, start=start - raw.first_samp, stop=start + size - raw.first_samp,
                            reject_by_annotation="NaN", verbose=False)
        if not np.isfinite(data).all():
            raise ValueError(f"Trial {row['id']} intersects a BAD annotation or nonfinite samples")
        trials.append(dict(row, channels=channels, data=data.tolist()))
        previous_end = start + size
    return dict(schema="mne-analyze/ssvep-trials-1", sfreq=raw.info["sfreq"], unit="V",
                latency_samples=latency, durations=durations, trials=trials)


def score(data, rate, frequencies, harmonics):
    """Principal angles using a rank-revealing SVD of EEG and QR of harmonic pairs."""
    n = data.shape[1]
    anchored = (data - data[:, :1]).T
    basis = linalg.orth(anchored - anchored.mean(axis=0))
    correlations = []
    for frequency in frequencies:
        phase = 2 * np.pi * frequency * np.outer(np.arange(n) / rate, np.arange(1, harmonics + 1))
        # Deliberately rotate the phase origin. A complete sine/cosine pair spans the same subspace.
        phase += 0.731
        references = np.c_[np.sin(phase), np.cos(phase)]
        q, _ = np.linalg.qr(references - references.mean(axis=0))
        rho = np.linalg.svd(basis.T @ q, compute_uv=False)[0] if basis.shape[1] else 0
        correlations.append(rho)
    return basis.shape[1], np.array(correlations)


def decision(scores, frequencies, threshold, n):
    eps = np.finfo(float).eps * n
    scores = np.where(scores >= 1 - eps, 1, np.where(scores <= eps, 0, scores))
    if scores.max() < threshold or np.count_nonzero(scores.max() - scores <= eps) != 1:
        return None
    return frequencies[scores.argmax()]


def reference(data, params):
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
    elif isinstance(expected, float):
        np.testing.assert_allclose(result, expected, atol=1e-14, rtol=0, err_msg=path)
    else:
        np.testing.assert_equal(result, expected, err_msg=path)


def run(program, data, params):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflows"))
    from run_scenarios import McpSession
    with tempfile.TemporaryDirectory(prefix="mne-ssvep-") as directory:
        root = Path(directory)
        path = root / "trials.json"
        path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        session = McpSession(program, root, root, 120, extra_arguments=["--read-root", str(root)])
        try:
            def call(command, values):
                reply = session.call("mne_app_analyze", command, values)
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply["result"]
            job = call("analyze.decode.ssvep", dict(params, file=str(path)))
            status = call("app.job", dict(job=str(job["job"]), wait_s=120))
            if status["state"] != "done":
                raise RuntimeError(status.get("error", status["state"]))
            return status["result"]
        finally:
            session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Aligned trial JSON")
    source.add_argument("--raw", type=Path, help="Local raw EEG recording, paired with --labels")
    parser.add_argument("--labels", type=Path, help="Channels, latency, durations and original-clock labelled trials")
    parser.add_argument("--frequencies", nargs="+", type=float, default=[8, 12])
    parser.add_argument("--filter-bank", nargs="+", type=float, default=[6, 14, 25])
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--harmonics", type=int, default=2)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--mcp", type=Path, help="Local mne_mcp beside mne_analyze")
    target.add_argument("--result", type=Path, help="Compare a saved app.job result")
    args = parser.parse_args()
    if bool(args.raw) != bool(args.labels):
        parser.error("--raw and --labels must be used together")
    if args.raw:
        data = from_raw(args.raw, json.loads(args.labels.read_text(encoding="utf-8")))
    elif args.input:
        data = json.loads(args.input.read_text(encoding="utf-8"))
    else:
        data = example()
    params = dict(frequencies=args.frequencies, harmonics=args.harmonics, threshold=args.threshold, filter_bank=args.filter_bank)
    result = run(args.mcp.resolve(strict=True), data, params) if args.mcp else json.loads(args.result.read_text(encoding="utf-8"))
    verify(result, reference(data, params))
    for group in result["durations"]:
        print(f"{group['seconds']:.3g} s held out")
        for method, values in group["test"].items():
            print(f"  {method} target accuracy {values['accuracy']:.2%}, no-control abstention {values['no_control_abstention']:.2%}")
    print(f"Matched MNE-Python {mne.__version__}, SciPy and NumPy on {len(data['trials'])} trials.")
