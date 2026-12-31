# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Check the sample CMNE example's exported source estimates with MNE-Python and NumPy.

The context estimate is the 20-sample control. No trained weights are used.
"""

import argparse
from pathlib import Path

import mne
from mne._fiff.proj import make_projector
import numpy as np


def estimates(gain, noise, data, projector):
    """Whiten in the retained subspace and solve by SVD, independently of the C++ kernel."""
    projected = projector @ noise @ projector.T
    units = np.sqrt(np.diag(projected))
    values, vectors = np.linalg.eigh(projected / units[:, None] / units)
    keep = values > values.max() * 1e-10
    np.testing.assert_equal(keep.sum(), 360)
    whitener = vectors[:, keep].T / np.sqrt(values[keep, None]) / units
    lead = whitener @ projector @ gain
    prior = len(lead) / np.sum(lead ** 2)
    u, s, vt = np.linalg.svd(lead * np.sqrt(prior), full_matrices=False)
    kernel = (vt.T * (s / (s ** 2 + 1 / 9))) @ u.T @ whitener
    kernel /= np.sqrt(np.sum((kernel @ projected) * kernel, axis=1))[:, None]
    dspm = kernel @ projector @ data
    rectified = np.abs(dspm)
    sensing = (rectified - rectified.mean(axis=1, keepdims=True)) / rectified.std(axis=1, keepdims=True)
    control = sensing.copy()
    previous = np.lib.stride_tricks.sliding_window_view(sensing[:, :-1], 20, axis=1)
    control[:, 20:] *= previous.mean(axis=-1)
    return dspm, control


def check(data, prefix):
    subjects = data / "subjects"
    sample = data / "MEG/sample"
    fwd = mne.read_forward_solution(data / "Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif")
    fwd = mne.convert_forward_solution(fwd, force_fixed=True, surf_ori=True)
    noise = mne.read_cov(sample / "sample_audvis-cov.fif")
    evoked = mne.read_evokeds(sample / "sample_audvis-ave.fif", 0, baseline=(-.2, 0), proj=True)
    labels = mne.read_labels_from_annot("sample", regexp="^(superior|transverse)temporal-", subjects_dir=subjects)
    vertices = []
    columns = []
    offset = 0
    for hemi, src in zip(("lh", "rh"), fwd["src"], strict=True):
        roi = np.concatenate([label.vertices for label in labels if label.hemi == hemi])
        selected, indices, _ = np.intersect1d(src["vertno"], roi, return_indices=True)
        vertices.append(selected)
        columns.extend(offset + indices)
        offset += len(src["vertno"])
    np.testing.assert_equal(list(map(len, vertices)), [160, 169])

    # The forward file uses compact MEG names, the evoked and covariance files have a space.
    names = {ch.replace(" ", ""): ch for ch in noise.ch_names}
    bads = {ch.replace(" ", "") for info in (noise, evoked.info, fwd["info"]) for ch in info["bads"]}
    rows = [i for i, name in enumerate(fwd["sol"]["row_names"]) if name.replace(" ", "") not in bads]
    good = [names[fwd["sol"]["row_names"][i].replace(" ", "")] for i in rows]
    np.testing.assert_equal(len(good), 364)
    evoked.pick(good)
    cov = mne.pick_channels_cov(noise, include=good, exclude=[], ordered=True)
    projection, removed, _ = make_projector(cov["projs"], good)
    np.testing.assert_equal(removed, 4)
    gain = fwd["sol"]["data"][np.ix_(rows, columns)]
    dspm, control = estimates(gain, cov.data, evoked.data, projection)
    interval = np.flatnonzero((evoked.times >= .05) & (evoked.times <= .15))
    for name, reference, vertex, mri in (
        ("dspm", dspm, 79250, [-59.453, -14.894, 26.433]),
        ("cmne", control, 64208, [-61.955, -26.693, 32.934]),
    ):
        result = mne.read_source_estimate(f"{prefix}-{name}", subject="sample")
        for actual, expected in zip(result.vertices, vertices, strict=True):
            np.testing.assert_array_equal(actual, expected)
        # STC stores the origin and step as float32 milliseconds.
        np.testing.assert_allclose(result.times, evoked.times, atol=1e-7, rtol=0)
        np.testing.assert_equal(result.shape, (329, 421))
        error = np.linalg.norm(result.data - reference) / np.linalg.norm(reference)
        if not error < 1e-5:
            raise ValueError(f"{name} relative error {error:.6g} exceeds the sample bound")
        peak = np.unravel_index(abs(reference[:, interval]).argmax(), (len(reference), len(interval)))
        observed = np.unravel_index(abs(result.data[:, interval]).argmax(), (len(reference), len(interval)))
        np.testing.assert_equal(observed, peak)
        row, instant = peak
        np.testing.assert_equal(result.vertices[0][row], vertex)
        if not any(label.name == "superiortemporal-lh" and vertex in label.vertices for label in labels):
            raise ValueError(f"Left vertex {vertex} is outside the expected superior temporal region")
        head = fwd["src"][0]["rr"][vertex]
        position = mne.head_to_mri(head, "sample", fwd["mri_head_t"], subjects_dir=subjects, kind="mri")
        np.testing.assert_allclose(np.ravel(position), mri, atol=.001, rtol=0)
        print(f"{name} relative error {error:.3g}, lh {vertex} at {1000 * result.times[interval[instant]]:.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("resources/data/mne-cpp-test-data"))
    parser.add_argument("--prefix", type=Path, required=True, help="Prefix passed to ex_inverse_cmne --stcOut")
    args = parser.parse_args()
    with mne.use_log_level("ERROR"):
        check(args.data.resolve(), args.prefix)
