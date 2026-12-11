#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Write the MNE-Python oracle of label time courses and of the morph to fsaverage on the sample data
(test_inv_sample_results).

The estimates are those of the MNE-Python tutorials "Extracting the time series of activations in a label" and
"Morph surface source estimate": the dSPM of the 'Left Auditory' response of sample_audvis-ave.fif (baseline
(None, 0)) with the MEG inverse operator sample_audvis-meg-oct-6-meg-inv.fif, lambda2 = 1/9,

- with pick_ori="normal", reduced to the aparc labels of the subject by mne.extract_label_time_course(stc, labels,
  inv["src"], mode) for mode mean, mean_flip, pca_flip and max;
- with pick_ori=None, morphed to fsaverage by mne.compute_source_morph(inv["src"], "sample", "fsaverage",
  spacing=5, smooth=None).apply(stc) (the morph map of subjects/morph-maps/sample-fsaverage-morph.fif).

results_oracle.json holds the label names, for every label and mode the value at the sample of the dSPM peak and
the norm of its time course, the whole time courses of the auditory labels; the morph matrix's shape, number of
non-zeros, sum and smoothing steps; and the peak of the estimate before and after morphing (time, hemisphere,
vertex, aparc label of sample and of fsaverage) with the values of every 100th fsaverage vertex at that time.

Run from this directory with the pinned reference environment and the MNE sample data in
resources/data/MNE-sample-data: python make_results_oracle.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

import mne
from mne.minimum_norm import apply_inverse, read_inverse_operator
from mne.utils import catch_logging

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "parity"))
from reference import require_reference  # noqa: E402

require_reference()
mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
SAMPLE = Path(__file__).resolve().parents[4] / "resources" / "data" / "MNE-sample-data"
SUBJECTS = SAMPLE / "subjects"
MEG_DIR = SAMPLE / "MEG" / "sample"
LAMBDA2 = 1.0 / 9.0
MODES = ("mean", "mean_flip", "pca_flip", "max")
WHOLE = ("superiortemporal-lh", "transversetemporal-lh", "superiortemporal-rh")


def number(v, digits=9):
    return float(f"{float(v):.{digits}g}")


def numbers(a, digits=9):
    return [number(v, digits) for v in np.ravel(a)]


def aparc_names(subject):
    names = []
    for hemi in ("lh", "rh"):
        annot, ctab, labels = mne.label._read_annot(SUBJECTS / subject / "label" / f"{hemi}.aparc.annot")
        ids = {int(ctab[i, 4]): labels[i].decode() for i in range(len(labels))}
        names.append([ids.get(int(a), "unknown") for a in annot])
    return names


def peak_of(stc, names):
    first = int(np.searchsorted(stc.times, 0.0))
    magnitude = np.abs(stc.data[:, first:])
    row, col = np.unravel_index(int(magnitude.argmax()), magnitude.shape)
    col += first
    nlh = len(stc.vertices[0])
    hemi = 0 if row < nlh else 1
    vertex = int(stc.vertices[hemi][row - (0 if hemi == 0 else nlh)])
    return {"sample": int(col), "time": number(stc.times[col]), "hemi": hemi, "vertex": vertex, "label": names[hemi][vertex],
            "value": number(stc.data[row, col])}


def main():
    inv = read_inverse_operator(MEG_DIR / "sample_audvis-meg-oct-6-meg-inv.fif")
    evoked = mne.read_evokeds(MEG_DIR / "sample_audvis-ave.fif", condition="Left Auditory", baseline=(None, 0))
    stc = apply_inverse(evoked, inv, LAMBDA2, "dSPM", pick_ori=None)
    stc_normal = apply_inverse(evoked, inv, LAMBDA2, "dSPM", pick_ori="normal")
    sample_names = aparc_names("sample")
    peak = peak_of(stc, sample_names)

    labels = mne.read_labels_from_annot("sample", parc="aparc", subjects_dir=SUBJECTS)
    courses = {}
    for mode in MODES:
        tc = mne.extract_label_time_course(stc_normal, labels, inv["src"], mode=mode)
        courses[mode] = {
            "at_peak": numbers(tc[:, peak["sample"]]),
            "norm": numbers(np.linalg.norm(tc, axis=1)),
            "whole": {name: numbers(tc[[label.name for label in labels].index(name)]) for name in WHOLE},
        }

    with catch_logging() as log:
        morph = mne.compute_source_morph(inv["src"], subject_from="sample", subject_to="fsaverage", subjects_dir=SUBJECTS,
                                         spacing=5, smooth=None, verbose=True)
    steps = [int(n) for n in re.findall(r"(\d+) smooth iterations done", log.getvalue())]
    morphed = morph.apply(stc)
    matrix = morph.morph_mat
    fs_names = aparc_names("fsaverage")
    morphed_peak = peak_of(morphed, fs_names)

    oracle = {
        "mne_version": mne.__version__,
        "lambda2": LAMBDA2,
        "nave": int(evoked.nave),
        "labels": [label.name for label in labels],
        "label_vertices": [int(len(np.intersect1d(label.vertices, inv["src"][0 if label.hemi == "lh" else 1]["vertno"]))) for label in labels],
        "courses": courses,
        "peak": peak,
        "morph": {
            "shape": [int(n) for n in matrix.shape],
            "nnz": int(matrix.nnz),
            "sum": number(matrix.sum()),
            "smooth_steps": steps,
            "vertices_to": [len(v) for v in morph.vertices_to],
            "peak": morphed_peak,
            "values_at_peak": numbers(morphed.data[::100, morphed_peak["sample"]]),
            "peak_of_morphed_at_original_time": numbers(np.abs(morphed.data[:, peak["sample"]]).max()),
        },
    }
    (HERE / "results_oracle.json").write_text(json.dumps(oracle) + "\n", encoding="utf-8")
    print("peak", peak)
    print("morphed peak", morphed_peak, "steps", steps, "shape", matrix.shape, "nnz", matrix.nnz)
    for mode in MODES:
        i = [label.name for label in labels].index("superiortemporal-lh")
        print(mode, "superiortemporal-lh at peak", courses[mode]["at_peak"][i])


if __name__ == "__main__":
    main()
