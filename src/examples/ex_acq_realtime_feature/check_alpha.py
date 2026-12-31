#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare live FIFF output with exact signal powers and MNE-Python on a separate recording."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import quote

import mne
import numpy as np


def invoke(program, path, block, start, error=None):
    target = quote(path.resolve().as_posix(), safe="/:")
    uri = f"fiff://{target}?block={block}&realtime=0&start={start}"
    env = dict(os.environ)
    env.pop("MNE_CPP_FIGURE_DIR", None)
    run = subprocess.run([program, uri], capture_output=True, encoding="utf-8", timeout=90, env=env)
    if error:
        if run.returncode != 1 or error not in run.stderr:
            raise AssertionError(f"Expected {error}, got exit code {run.returncode} and {run.stderr}")
        return
    if run.returncode:
        raise RuntimeError(run.stderr)
    header, *rows = [line.split("\t") for line in run.stdout.splitlines()]
    return header, np.array(rows, dtype=float)


def check(program, path, block, start=0):
    """Match original sample ranges, file-relative time, physical units, order and all frequency bins."""
    header, observed = invoke(program, path, block, start)
    with mne.io.read_raw_fif(path, verbose=False) as raw:
        picks = mne.pick_types(raw.info, meg=False, eeg=True, exclude="bads")
        expected = ["first", "stop", "last_s"] + [f"{raw.ch_names[i]} [uV^2]" for i in picks]
        if header != expected:
            raise AssertionError((header, expected))
        rate = raw.info["sfreq"]
        window = int(rate + .5)
        hop = int(rate / 4 + .5)
        offset = int(start * rate + .5)
        starts = np.arange(offset, raw.n_times - window + 1, hop)
        np.testing.assert_array_equal(observed[:, 0], starts + raw.first_samp)
        np.testing.assert_array_equal(observed[:, 1], starts + raw.first_samp + window)
        np.testing.assert_allclose(observed[:, 2], (starts + window - 1) / rate, rtol=6e-12, atol=1e-12)
        # One unaveraged periodogram per trailing window. Integrate V²/Hz by the actual bin width.
        powers, frequencies = mne.time_frequency.psd_array_welch(
            raw.get_data(picks=picks, start=offset), rate, fmin=8, fmax=13, window="boxcar",
            n_fft=window, n_per_seg=window, n_overlap=window-hop, average=None, remove_dc=True, verbose=False)
        if not (8 <= frequencies.min() <= frequencies.max() <= 13):
            raise AssertionError(frequencies)
        expected = powers.sum(axis=1).T * (rate / window) * 1e12
        np.testing.assert_allclose(observed[:, 3:], expected, rtol=1e-10, atol=1e-11)
        print(f"Matched {expected.size} powers on {len(picks)} EEG channels at {rate:g} Hz, "
              f"max error {np.abs(observed[:, 3:] - expected).max():.3g} µV²")
    return observed


def controls(program, folder):
    """Independent clocks and ordered channel labels, known in-band and out-of-band power."""
    rate = 256
    t = np.arange(6*rate + 23) / rate
    labels = ["Pz", "STI 014", "Cz", "T7", "Fz", "Fp1"]
    kinds = ["eeg", "stim", "eeg", "eeg", "eeg", "eeg"]
    data = np.array([4*np.cos(2*np.pi*8*t) + 10, np.zeros_like(t),
                     6*np.sin(2*np.pi*13*t), 3*np.cos(2*np.pi*10*t),
                     8*np.cos(2*np.pi*7*t) + 6*np.cos(2*np.pi*14*t),
                     np.where(t < 3, 0, 5*np.sin(2*np.pi*10*t))]) * 1e-6
    raw = mne.io.RawArray(data, mne.create_info(labels, rate, kinds), first_samp=4301, verbose=False)
    raw.info["bads"] = ["T7"]
    path = folder / "alpha raw_raw.fif"
    raw.save(path, fmt="double", verbose=False)
    observed = check(program, path, 37)
    np.testing.assert_allclose(observed[:, 3], 8, atol=1e-11, rtol=0)
    np.testing.assert_allclose(observed[:, 4], 18, atol=1e-11, rtol=0)
    np.testing.assert_allclose(observed[:, 5], 0, atol=1e-20, rtol=0)
    np.testing.assert_allclose(observed[observed[:, 1] <= 4301 + 3*rate, 6], 0, atol=1e-20, rtol=0)
    np.testing.assert_allclose(observed[observed[:, 0] >= 4301 + 3*rate, 6], 12.5, atol=1e-11, rtol=0)
    np.testing.assert_array_equal(observed[2:], check(program, path, 509, start=.5))
    raw.set_annotations(mne.Annotations([2.5], [.1], ["BAD dropout"]))
    raw.save(path, fmt="double", overwrite=True, verbose=False)
    invoke(program, path, 19, 0, error="BAD")
    raw.set_annotations(None)
    raw.info["bads"] = [name for name in labels if name != "STI 014"]
    raw.save(path, fmt="double", overwrite=True, verbose=False)
    invoke(program, path, 19, 0, error="good EEG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path, help="Built ex_acq_realtime_feature executable")
    parser.add_argument("--raw", type=Path, help="Also test an independent continuous EEG or MEG+EEG FIFF file")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        controls(args.program.resolve(), Path(directory))
    if args.raw:
        check(args.program.resolve(), args.raw, 103)
