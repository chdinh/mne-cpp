#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Write the MNE-Python oracle of the cookbook steps after the alignment in MNE Analyze (test_analyze_headless).

The steps are those of the MNE-Python tutorials "Computing a covariance matrix" and "Source localization with MNE,
dSPM, sLORETA, and eLORETA" on the MNE sample data, with MEG and EEG:

- forward: mne.make_forward_solution(raw.info, trans, src, bem, meg=True, eeg=True, mindist=5.0) of
  sample_audvis_raw.fif, sample_audvis_raw-trans.fif, bem/sample-oct-6-src.fif and
  bem/sample-5120-5120-5120-bem-sol.fif (test_fwd_sample_forward compares it in detail);
- covariance: mne.compute_covariance(epochs, tmax=0.0, method="empirical") of
  mne.Epochs(raw, mne.find_events(raw, "STI 014"), [1, 2, 3, 4], -0.2, 0.5, baseline=(None, 0),
  reject=dict(grad=4000e-13, mag=4e-12, eog=150e-6), proj=True), regularised with
  mne.cov.regularize(cov, epochs.info, mag=0.1, grad=0.1, eeg=0.1, proj=True, rank="full") (as MNE-C's
  mne_inverse_operator --magreg --gradreg --eegreg); the empty-room covariance
  mne.compute_raw_covariance(ernoise_raw.fif, tstep=0.2, reject=dict(grad=4000e-13, mag=4e-12), method="empirical");
- inverse: mne.minimum_norm.make_inverse_operator(evoked.info, fwd, cov, loose=0.2, depth=0.8) (free) and with
  fixed=True, evoked the 'Left Auditory' response of sample_audvis-ave.fif with baseline (None, 0);
- estimates: mne.minimum_norm.apply_inverse(evoked, inv, 1/9, method, pick_ori=None) for MNE, dSPM, sLORETA and
  eLORETA on 'Left Auditory' and 'Right Auditory', and dSPM with the fixed operator;
- labels: mne.extract_label_time_course(stc, labels, inv["src"], mode) of the dSPM of 'Left Auditory' with
  pick_ori="normal" for the aparc labels superiortemporal-lh, transversetemporal-lh, bankssts-lh and
  superiortemporal-rh and the modes mean, mean_flip, pca_flip and max;
- morph: mne.compute_source_morph(inv["src"], "sample", "fsaverage", spacing=5, smooth=None).apply(stc) of the dSPM of
  'Left Auditory' (pick_ori=None).

cookbook_oracle.json holds, per covariance, nfree, the channels, the diagonal and the rows of MEG 0113, MEG 0111 and
EEG 001; per operator the channels, sources, singular values and the dSPM noise normalisation (nave of 'Left
Auditory', lambda2 = 1/9) of every 100th source; per estimate the peak (largest |value| from 0 s: time, hemisphere,
vertex, aparc label, value, position in MRI surface RAS in mm), the largest source of each hemisphere at that time with
its label, and the values of every 100th source at the peak time; per label and mode the time course; for the morphed
estimate its peak on fsaverage (vertex, aparc label of fsaverage, position on fsaverage's white surface in mm) and the
values of every 100th vertex at the peak time.

Run from this directory with the pinned reference environment and the MNE sample data in
resources/data/MNE-sample-data: python make_cookbook_oracle.py
"""

import json
import sys
from pathlib import Path

import numpy as np

import mne
from mne.io.constants import FIFF
from mne.label import _read_annot
from mne.minimum_norm import apply_inverse, make_inverse_operator, prepare_inverse_operator

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "parity"))
from reference import require_reference  # noqa: E402

require_reference()
mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
SAMPLE = Path(__file__).resolve().parents[4] / "resources" / "data" / "MNE-sample-data"
SUBJECTS = SAMPLE / "subjects"
MEG_DIR = SAMPLE / "MEG" / "sample"
SNR = 3.0
LAMBDA2 = 1.0 / SNR**2
EVENT_IDS = [1, 2, 3, 4]
REJECT = dict(grad=4000e-13, mag=4e-12, eog=150e-6)
ROW_CHANNELS = ["MEG 0113", "MEG 0111", "EEG 001"]
LABELS = ["superiortemporal-lh", "transversetemporal-lh", "bankssts-lh", "superiortemporal-rh"]
MODES = ["mean", "mean_flip", "pca_flip", "max"]


def number(v, digits=9):
    return float(f"{float(v):.{digits}g}")


def numbers(a, digits=9):
    return [number(v, digits) for v in np.ravel(a)]


def cov_oracle(cov, extra=None):
    names = list(cov.ch_names)
    out = {
        "nfree": int(cov["nfree"]),
        "channels": names,
        "diag": numbers(np.diag(cov.data)),
        "rows": {n: numbers(cov.data[names.index(n)]) for n in ROW_CHANNELS if n in names},
        "projs": [p["desc"] for p in cov["projs"]],
    }
    out.update(extra or {})
    return out


def aparc_names(subject):
    out = []
    for hemi in ("lh", "rh"):
        annot, ctab, names = _read_annot(SUBJECTS / f"{subject}/label/{hemi}.aparc.annot")
        ids = {int(ctab[i, 4]): names[i].decode() for i in range(len(names))}
        out.append([ids.get(int(a), "unknown") for a in annot])
    return out


labels = aparc_names("sample")


def estimate_oracle(stc, inv):
    first = int(np.searchsorted(stc.times, 0.0))
    magnitude = np.abs(stc.data[:, first:])
    row, col = np.unravel_index(int(magnitude.argmax()), magnitude.shape)
    col += first
    nlh = len(stc.vertices[0])
    hemi = 0 if row < nlh else 1
    vertex = int(stc.vertices[hemi][row - (0 if hemi == 0 else nlh)])
    src_frame = int(inv["src"][hemi]["coord_frame"])
    head_to_mri = mne.transforms.invert_transform(inv["mri_head_t"]) if src_frame == FIFF.FIFFV_COORD_HEAD else None
    rr = inv["src"][hemi]["rr"][vertex]
    position = (mne.transforms.apply_trans(head_to_mri, rr) if head_to_mri is not None else rr) * 1000.0
    per_hemi = []
    for h in (0, 1):
        rows = range(0, nlh) if h == 0 else range(nlh, stc.data.shape[0])
        best = max(rows, key=lambda r: abs(stc.data[r, col]))
        v = int(stc.vertices[h][best - (0 if h == 0 else nlh)])
        per_hemi.append({"hemi": h, "vertex": v, "label": labels[h][v], "value": number(stc.data[best, col])})
    return {
        "nsource": int(stc.data.shape[0]),
        "nsample": int(stc.data.shape[1]),
        "peak_sample": int(col),
        "peak_time": number(stc.times[col]),
        "peak": {"hemi": hemi, "vertex": vertex, "label": labels[hemi][vertex], "value": number(stc.data[row, col]),
                 "position_mm": numbers(position)},
        "hemispheres": per_hemi,
        "values_at_peak": numbers(stc.data[::100, col]),
    }


def inverse_oracle(inv, nave):
    prepared = prepare_inverse_operator(inv, nave, LAMBDA2, "dSPM")
    sing = np.sort(inv["sing"])[::-1]
    return {
        "nchan": int(inv["eigen_fields"]["ncol"]),
        "nsource": int(inv["nsource"]),
        "source_ori": int(inv["source_ori"]),
        "sing": numbers(sing[sing > 1e-6 * sing[0]]),
        "noise_norm": numbers(np.asarray(prepared["noisenorm"]).ravel()[::100]),
    }


def main():
    raw = mne.io.read_raw_fif(MEG_DIR / "sample_audvis_raw.fif", preload=True)
    events = mne.find_events(raw, stim_channel="STI 014")
    epochs = mne.Epochs(raw, events, EVENT_IDS, -0.2, 0.5, baseline=(None, 0), reject=REJECT, proj=True, preload=True)
    cov = mne.compute_covariance(epochs, tmax=0.0, method="empirical")
    cov_reg = mne.cov.regularize(cov, epochs.info, mag=0.1, grad=0.1, eeg=0.1, proj=True, rank="full")
    cov_reg_auto = mne.cov.regularize(cov, epochs.info, mag=0.1, grad=0.1, eeg=0.1, proj=True)
    rank_difference = float(np.abs(cov_reg.data - cov_reg_auto.data).max() / np.abs(cov_reg.data).max())

    raw_erm = mne.io.read_raw_fif(MEG_DIR / "ernoise_raw.fif", preload=True)
    cov_erm = mne.compute_raw_covariance(raw_erm, tstep=0.2, reject=dict(grad=4000e-13, mag=4e-12), method="empirical")

    info = mne.io.read_info(MEG_DIR / "sample_audvis_raw.fif")
    src = mne.read_source_spaces(SUBJECTS / "sample/bem/sample-oct-6-src.fif")
    bem = mne.read_bem_solution(SUBJECTS / "sample/bem/sample-5120-5120-5120-bem-sol.fif")
    fwd = mne.make_forward_solution(info, MEG_DIR / "sample_audvis_raw-trans.fif", src, bem, meg=True, eeg=True,
                                    mindist=5.0)

    evokeds = mne.read_evokeds(MEG_DIR / "sample_audvis-ave.fif", baseline=(None, 0))
    inv = make_inverse_operator(evokeds[0].info, fwd, cov_reg, loose=0.2, depth=0.8)
    inv_fixed = make_inverse_operator(evokeds[0].info, fwd, cov_reg, fixed=True, depth=0.8)

    estimates = {}
    for condition in (0, 1):
        for method in ("MNE", "dSPM", "sLORETA", "eLORETA"):
            stc = apply_inverse(evokeds[condition], inv, LAMBDA2, method, pick_ori=None)
            estimates[f"{method}_{condition}"] = estimate_oracle(stc, inv)
            print(condition, method, estimates[f"{method}_{condition}"]["peak"], estimates[f"{method}_{condition}"]["peak_time"])
    stc_fixed = apply_inverse(evokeds[0], inv_fixed, LAMBDA2, "dSPM", pick_ori=None)
    estimates["dSPM_fixed_0"] = estimate_oracle(stc_fixed, inv_fixed)

    # Label time courses of the signed dSPM
    stc_normal = apply_inverse(evokeds[0], inv, LAMBDA2, "dSPM", pick_ori="normal")
    aparc = {label.name: label for label in mne.read_labels_from_annot("sample", parc="aparc", subjects_dir=SUBJECTS)}
    label_courses = {}
    for mode in MODES:
        tc = mne.extract_label_time_course(stc_normal, [aparc[name] for name in LABELS], inv["src"], mode=mode)
        label_courses[mode] = {name: numbers(tc[i]) for i, name in enumerate(LABELS)}

    # The dSPM of 'Left Auditory' morphed to fsaverage
    stc = apply_inverse(evokeds[0], inv, LAMBDA2, "dSPM", pick_ori=None)
    morph = mne.compute_source_morph(inv["src"], subject_from="sample", subject_to="fsaverage", subjects_dir=SUBJECTS, spacing=5, smooth=None)
    morphed = morph.apply(stc)
    fs_labels = aparc_names("fsaverage")
    first = int(np.searchsorted(morphed.times, 0.0))
    magnitude = np.abs(morphed.data[:, first:])
    row, col = np.unravel_index(int(magnitude.argmax()), magnitude.shape)
    col += first
    nlh = len(morphed.vertices[0])
    hemi = 0 if row < nlh else 1
    vertex = int(morphed.vertices[hemi][row - (0 if hemi == 0 else nlh)])
    white = mne.read_surface(SUBJECTS / "fsaverage" / "surf" / ("lh.white" if hemi == 0 else "rh.white"))[0]
    morph_oracle = {
        "nsource": int(morphed.data.shape[0]),
        "peak_sample": int(col),
        "peak_time": number(morphed.times[col]),
        "peak": {"hemi": hemi, "vertex": vertex, "label": fs_labels[hemi][vertex], "value": number(morphed.data[row, col]), "position_mm": numbers(white[vertex])},
        "values_at_peak": numbers(morphed.data[::100, col]),
    }
    print("morphed", morph_oracle["peak"], morph_oracle["peak_time"])

    oracle = {
        "mne_version": mne.__version__,
        "snr": SNR,
        "conditions": [e.comment for e in evokeds[:2]],
        "covariance": cov_oracle(cov, {"epochs": len(epochs), "events": int(np.isin(events[:, 2], EVENT_IDS).sum())}),
        "covariance_regularized": cov_oracle(cov_reg, {"rank_auto_relative_difference": number(rank_difference, 4)}),
        "covariance_empty_room": cov_oracle(cov_erm),
        "inverse": inverse_oracle(inv, evokeds[0].nave),
        "inverse_fixed": inverse_oracle(inv_fixed, evokeds[0].nave),
        "estimates": estimates,
        "labels": {"names": LABELS, "first_sample": int(np.searchsorted(stc_normal.times, 0.0)), "courses": label_courses},
        "morph": morph_oracle,
    }
    (HERE / "cookbook_oracle.json").write_text(json.dumps(oracle) + "\n", encoding="utf-8")
    print(len(epochs), "epochs of", oracle["covariance"]["events"], "events; nfree", cov["nfree"], "; rank auto vs full", rank_difference)


if __name__ == "__main__":
    main()
