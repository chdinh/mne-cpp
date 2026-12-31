#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare the five-event FIFF replay with MNE-Python using the full original sample clock."""

import argparse
from pathlib import Path
import re
import subprocess

import mne
import numpy as np


def visual_reference(data):
    """Return left V1 vertex number, latency in ms, dSPM peak and surface RAS in mm."""
    sample = data / "MEG" / "sample"
    raw = mne.io.read_raw_fif(sample / "sample_audvis_trunc_raw.fif", preload=True)
    events = mne.find_events(raw, stim_channel="STI 014")
    rate = raw.info["sfreq"]
    epochs = mne.Epochs(raw, events, event_id=4, tmin=-30 / rate, tmax=149 / rate,
                        baseline=(-30 / rate, 0), proj=False, picks="all", preload=True)
    np.testing.assert_array_equal(epochs.events[:, 0], [14609, 15419, 16259, 17925, 18730])
    average = epochs.average(picks="all")
    subject = data / "subjects" / "sample"
    label = mne.read_label(subject / "label" / "lh.V1.label", subject="sample")
    forward = mne.read_forward_solution(data / "Result" / "ref-sample_audvis-meg-eeg-oct-6-fwd.fif")
    forward = mne.forward.restrict_forward_to_label(forward, label)
    # The forward file stores MEG0113 while the recording stores MEG 0113.
    names = {name.replace(" ", ""): name for name in raw.ch_names}
    if len(names) != len(raw.ch_names):
        raise ValueError("Ambiguous sensor names in the replay")
    mapping = {name: names[name.replace(" ", "")] for name in forward["info"]["ch_names"]}
    mne.rename_channels(forward["info"], mapping)
    forward["sol"]["row_names"] = [mapping[name] for name in forward["sol"]["row_names"]]
    covariance = mne.read_cov(sample / "sample_audvis-cov.fif")
    inverse = mne.minimum_norm.make_inverse_operator(average.info, forward, covariance, loose=0.2, depth=0.8)
    estimate = mne.minimum_norm.apply_inverse(average, inverse, lambda2=1 / 9, method="dSPM")
    if len(estimate.vertices[1]) or estimate.data.shape != (70, 180):
        raise ValueError("Expected 70 left V1 sources and 180 samples")
    support = np.flatnonzero((estimate.times >= 0.05) & (estimate.times <= 0.2))
    window = estimate.data[:, support]
    row, col = np.unravel_index(window.argmax(), window.shape)
    vertex = estimate.vertices[0][row]
    time = estimate.times[support[col]]
    amplitude = window[row, col]
    surface, _ = mne.read_surface(subject / "surf" / "lh.white")
    return [int(vertex), 1000 * time, amplitude, *surface[vertex]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[3] / "resources/data/mne-cpp-test-data")
    args = parser.parse_args()
    mne.set_log_level("WARNING")
    expected = visual_reference(args.data)
    output = subprocess.check_output([args.executable.resolve(), "--replay", "--data", args.data.resolve()], text=True)
    match = re.search(r"5 epochs, left V1 vertex (\d+), ([\d.]+) ms, dSPM ([\d.]+), surface RAS \((.*?)\) mm", output)
    if not match:
        raise ValueError("Missing visual replay summary")
    observed = [int(match[1]), float(match[2]), float(match[3]), *map(float, match[4].split(","))]
    np.testing.assert_equal(observed[0], expected[0])
    np.testing.assert_allclose(observed[1], expected[1], atol=0.0005, rtol=0)
    np.testing.assert_allclose(observed[2], expected[2], atol=1e-5, rtol=0)
    np.testing.assert_allclose(observed[3:], expected[3:], atol=0.0005, rtol=0)
    print(f"MNE-Python {mne.__version__} matched {match[0]}")


if __name__ == "__main__":
    main()
