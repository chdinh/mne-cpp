#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare native cortical CMNE against MNE-Python geometry and a NumPy solution.

Run with the reference Python, the built mne_compute_cmne and a local
mne-cpp-test-data directory. All generated subject data stay in a temporary
directory. This check covers the no-model control, not LSTM inference.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mne
import numpy as np
from mne._fiff.proj import make_projector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "scripts/parity"))
from reference import require_reference  # noqa: E402


def estimates(gain, covariance, response):
    """Solve the whitened identity-prior problem directly by SVD, without LDLT."""
    scale = np.sqrt(covariance.diagonal())
    eig, vectors = np.linalg.eigh(covariance / scale[:, None] / scale[None, :])
    keep = eig > 1e-10 * eig[-1]
    whitener = vectors[:, keep].T / scale[None, :] / np.sqrt(eig[keep])[:, None]
    left, singular, right = np.linalg.svd(whitener @ gain, full_matrices=False)
    kernel = (right.T * (singular / (singular**2 + 1 / 9))) @ left.T @ whitener
    norm = np.sqrt(np.einsum("ij,ij->i", kernel @ covariance, kernel))
    dspm = (kernel / norm[:, None]) @ response
    q = (abs(dspm) - abs(dspm).mean(axis=1, keepdims=True)) / abs(dspm).std(axis=1, keepdims=True)
    control = q.copy()
    control[:, 8:] *= np.lib.stride_tricks.sliding_window_view(q[:, :-1], 8, axis=1).mean(axis=-1)
    return dspm, control


def check(tool, root, work):
    forward = root / "Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif"
    response = root / "MEG/sample/sample_audvis-ave.fif"
    noise = root / "MEG/sample/sample_audvis-cov.fif"
    report = json.loads(subprocess.check_output(
        [tool, "--json", "--fwd", forward, "--cov", noise, "--evoked", response,
         "--out", work / "sample", "--look-back", "8"], timeout=180))
    fwd = mne.read_forward_solution(forward)
    evoked = mne.read_evokeds(response, 0, proj=False)
    cov = mne.read_cov(noise)
    lookup = {name.replace(" ", ""): name for name in evoked.ch_names}
    bads = {n.replace(" ", "") for n in evoked.info["bads"] + cov["bads"] + fwd["info"]["bads"]}
    sensors = [(i, lookup[n.replace(" ", "")]) for i, n in enumerate(fwd["sol"]["row_names"])
               if n.replace(" ", "") not in bads]
    rows, names = zip(*sensors)
    evoked.reorder_channels(list(names))
    cov = mne.pick_channels_cov(cov, include=list(names), exclude=[], ordered=True)
    projector, rank, _ = make_projector(evoked.info["projs"] + cov["projs"], names)
    assert rank == 4 and len(names) == report["channels"] == 364
    assert report["sources"] == 7928 and report["samples"] == 421
    assert report["context"] == "control" and report["look_back_samples"] == 8
    fixed = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True)
    # Native fixed orientation uses double arithmetic. MNE-Python casts the
    # final dot product back to float32. With condition number ~1.4e4 this
    # rounding alone measurably changes the response. Report it separately.
    free = fwd["sol"]["data"][list(rows)].astype(float).reshape(len(names), -1, 3)
    gain = np.einsum("cji,ji->cj", free, fixed["source_nn"])
    rounded = fixed["sol"]["data"][list(rows)]
    np.testing.assert_array_equal(gain.astype("float32"), rounded)
    inputs = projector @ cov.data @ projector.T, projector @ evoked.data
    reference = estimates(projector @ gain, *inputs)
    single = estimates(projector @ rounded, *inputs)
    for label, expected, low in zip(("dspm", "cmne"), reference, single):
        estimate = mne.read_source_estimate(str(work / ("sample-" + label)))
        for space, vertices in enumerate(estimate.vertices):
            np.testing.assert_array_equal(vertices, fwd["src"][space]["vertno"])
        np.testing.assert_allclose(estimate.times, evoked.times, rtol=0, atol=1e-7)
        row, sample = np.unravel_index(abs(expected).argmax(), expected.shape)
        space = int(row >= len(estimate.vertices[0]))
        vertex = estimate.vertices[space][row - space * len(estimate.vertices[0])]
        peak = report[label + "_peak"]
        assert (row, sample, space, vertex) == tuple(peak[k] for k in ("source", "sample", "space", "vertex"))
        assert peak["fiff_coord_frame"] == fwd["coord_frame"]
        np.testing.assert_allclose(peak["position_m"], fwd["src"][space]["rr"][vertex], rtol=0, atol=1e-7)
        np.testing.assert_allclose(peak["time_s"], evoked.times[sample], rtol=0, atol=1e-7)
        np.testing.assert_allclose(peak["value"], expected[row, sample], rtol=1e-5, atol=0)
        maximum = abs(expected[row, sample])
        error = abs(estimate.data - expected).max() / maximum
        casting = abs(low - expected).max() / maximum
        print(f"{label} peak at vertex {vertex}, sample {sample}. Peak-relative maximum error {error:.3g}, "
              f"effect of rounding the gain to float32 {casting:.3g}")
        assert error <= 1e-5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    require_reference()
    mne.set_log_level("ERROR")
    with tempfile.TemporaryDirectory() as directory:
        check(args.tool.resolve(), args.data.resolve(), Path(directory))
