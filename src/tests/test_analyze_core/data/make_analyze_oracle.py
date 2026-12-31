#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Write the MNE-Python oracle of MNE Analyze's source estimate of the sample data (test_analyze_core, test_analyze_headless).

MNE Analyze's "Open the MNE sample data" shows the dSPM estimate of the 'Left Auditory' response as the MNE-Python
tutorial "Source localization with MNE, dSPM, sLORETA, and eLORETA" makes it: sample_audvis-ave.fif condition 0 with
the mean of -200 to 0 ms subtracted (mne.read_evokeds(baseline=(None, 0))), the MEG inverse operator
sample_audvis-meg-oct-6-meg-inv.fif, lambda2 = 1 / 3^2, method dSPM, pick_ori=None; under "meg_eeg" the same with the
MEG and EEG inverse operator sample_audvis-meg-eeg-oct-6-meg-eeg-inv.fif.

analyze_oracle.json holds the time and source of the largest |dSPM| after the stimulus (hemisphere, vertex, aparc
label of the subject sample, position of the source in MRI surface RAS in mm, value), the largest source of each
hemisphere at that time, MNE-Python's automatic colour limits (clim="auto": the 96th, 97.5th and 99.95th percentile
of |stc.data|) and the values at the peak time of every 100th source. The raw_meg case starts from the original
recording, finds left-ear tone events and rejects artefacts before averaging. It checks the raw-to-report workflow
independently of the distributed evoked file.

Run from this directory with the pinned reference environment and the MNE sample data in
resources/data/MNE-sample-data: python make_analyze_oracle.py
"""

import json
import sys
from pathlib import Path

import numpy as np

import mne
from mne.io.constants import FIFF
from mne.label import _read_annot

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "parity"))
from reference import require_reference  # noqa: E402

require_reference()
mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
SAMPLE = Path(__file__).resolve().parents[4] / "resources" / "data" / "MNE-sample-data"
SNR = 3.0


def number(v):
    return float(f"{float(v):.9g}")


evoked = mne.read_evokeds(SAMPLE / "MEG/sample/sample_audvis-ave.fif", condition=0, baseline=(None, 0))

labels = []
for hemi in ("lh", "rh"):
    annot, ctab, names = _read_annot(SAMPLE / f"subjects/sample/label/{hemi}.aparc.annot")
    ids = {int(ctab[i, 4]): names[i].decode() for i in range(len(names))}
    labels.append([ids.get(int(a), "unknown") for a in annot])


def estimate(inverse_file, response):
    """The dSPM of the evoked response with one inverse operator: its peak, hemispheres, limits and values."""
    inv = mne.minimum_norm.read_inverse_operator(SAMPLE / "MEG/sample" / inverse_file)
    stc = mne.minimum_norm.apply_inverse(response, inv, 1.0 / SNR**2, "dSPM", pick_ori=None)
    first = int(np.searchsorted(stc.times, 0.0))
    magnitude = np.abs(stc.data[:, first:])
    row, col = np.unravel_index(int(magnitude.argmax()), magnitude.shape)
    col += first
    nlh = len(stc.vertices[0])
    hemi = 0 if row < nlh else 1
    vertex = int(stc.vertices[hemi][row - (0 if hemi == 0 else nlh)])
    # The inverse operator keeps its source space in head coordinates; the peak's position is in MRI surface RAS
    src_frame = int(inv["src"][hemi]["coord_frame"])
    head_to_mri = mne.transforms.invert_transform(inv["mri_head_t"]) if src_frame == FIFF.FIFFV_COORD_HEAD else None
    assert head_to_mri is None or head_to_mri["to"] == FIFF.FIFFV_COORD_MRI
    rr = inv["src"][hemi]["rr"][vertex]
    position = (mne.transforms.apply_trans(head_to_mri, rr) if head_to_mri is not None else rr) * 1000.0

    per_hemi = []
    for h in (0, 1):
        rows = range(0, nlh) if h == 0 else range(nlh, stc.data.shape[0])
        best = max(rows, key=lambda r: abs(stc.data[r, col]))
        v = int(stc.vertices[h][best - (0 if h == 0 else nlh)])
        per_hemi.append({"hemi": h, "vertex": v, "label": labels[h][v], "value": number(stc.data[best, col])})

    clim = np.percentile(np.abs(stc.data), [96, 97.5, 99.95])
    return {
        "inverse": inverse_file,
        "nsource": int(stc.data.shape[0]),
        "nsample": int(stc.data.shape[1]),
        "peak_sample": int(col),
        "peak_time": number(stc.times[col]),
        "peak": {"hemi": hemi, "vertex": vertex, "label": labels[hemi][vertex], "value": number(stc.data[row, col]),
                 "position_mm": [number(p) for p in position]},
        "hemispheres": per_hemi,
        "clim": [number(c) for c in clim],
        "values_at_peak": {str(r): number(stc.data[r, col]) for r in range(0, stc.data.shape[0], 100)},
    }


# The gradiometers as Evoked.plot() draws them (exclude="bads"): which ones, and their values at 100 ms
grads = mne.pick_types(evoked.info, meg="grad", exclude="bads")
grad_bads = [evoked.ch_names[k] for k in mne.pick_types(evoked.info, meg="grad", exclude=[]) if evoked.ch_names[k] in evoked.info["bads"]]
i100 = int(np.argmin(np.abs(evoked.times - 0.1)))
pre = evoked.times < 0
evoked_grad = {
    "bads": evoked.info["bads"],
    "grad_bads": grad_bads,
    "drawn": len(grads),
    "time": number(evoked.times[i100]),
    "values_100ms": {evoked.ch_names[k]: number(evoked.data[k, i100]) for k in grads[::10]},
    "largest_baseline": number(np.abs(evoked.data[grads][:, pre]).max()),
}

oracle = {"mne_version": mne.__version__, "condition": evoked.comment, "snr": SNR, "method": "dSPM", "evoked_grad": evoked_grad}
oracle.update(estimate("sample_audvis-meg-oct-6-meg-inv.fif", evoked))
# The same response with the MEG and EEG inverse operator (test_analyze_headless)
oracle["meg_eeg"] = estimate("sample_audvis-meg-eeg-oct-6-meg-eeg-inv.fif", evoked)

# The agent evaluation starts with raw FIFF and the shipped MEG inverse. No averaged response is an input.
raw = mne.io.read_raw_fif(SAMPLE / "MEG/sample/sample_audvis_raw.fif")
events = mne.find_events(raw, stim_channel="STI 014")
epochs = mne.Epochs(raw, events, 1, -0.2, 0.5, picks=("meg", "eog"), baseline=(None, 0),
                    reject=dict(grad=4000e-13, mag=4e-12, eog=150e-6), proj=True, preload=True)
average = epochs.average()
result = estimate("sample_audvis-meg-oct-6-meg-inv.fif", average)
oracle["raw_meg"] = {
    "epoch_samples": epochs.events[:, 0].tolist(),
    "dropped": int(np.count_nonzero(events[:, 2] == 1) - len(epochs)),
    "nave": int(average.nave),
    "channels": len(average.ch_names),
    **{key: result[key] for key in ("inverse", "nsource", "nsample", "peak_sample", "peak_time", "peak")},
}
(HERE / "analyze_oracle.json").write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: oracle[k] for k in ("condition", "peak_time", "peak", "hemispheres", "clim")}, indent=2))
print(json.dumps({k: oracle["meg_eeg"][k] for k in ("peak_time", "peak", "hemispheres", "clim")}, indent=2))
