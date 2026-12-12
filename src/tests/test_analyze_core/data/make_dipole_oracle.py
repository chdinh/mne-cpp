#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Write the MNE-Python oracle of the Dipoles step of MNE Analyze (test_analyze_headless).

The fit is that of the MNE-Python tutorial "Source localization with equivalent current dipole (ECD) fit" on the MNE
sample data, for both auditory conditions:

    evoked = mne.read_evokeds("sample_audvis-ave.fif", condition, baseline=(None, 0)).pick("meg").crop(0.07, 0.08)
    dip = mne.fit_dipole(evoked, "sample_audvis-cov.fif", "bem/sample-5120-bem-sol.fif", "sample_audvis_raw-trans.fif")[0]

dipole_oracle.json holds, per condition (left_auditory, right_auditory), every dipole: time (ms), position in head and MRI surface RAS coordinates (mm),
orientation, amplitude (nAm), goodness of fit (%), khi^2, degrees of freedom and confidence volume (mm^3); the dipole of
the best goodness of fit with its distance to the inner skull, the white-matter vertex nearest to it (hemisphere,
vertex, distance, aparc label) and its volume label in aparc+aseg and aparc.a2009s+aseg, as the tutorial names it.

Run from this directory with the pinned reference environment and the MNE sample data in
resources/data/MNE-sample-data: python make_dipole_oracle.py
"""

import json
import sys
from pathlib import Path

import numpy as np

import mne
from mne.transforms import apply_trans, invert_transform

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "parity"))
from reference import require_reference  # noqa: E402

require_reference()
mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
SAMPLE = Path(__file__).resolve().parents[4] / "resources" / "data" / "MNE-sample-data"
SUBJECTS = SAMPLE / "subjects"
MEG_DIR = SAMPLE / "MEG" / "sample"
AVE = MEG_DIR / "sample_audvis-ave.fif"
COV = MEG_DIR / "sample_audvis-cov.fif"
BEM = SUBJECTS / "sample" / "bem" / "sample-5120-bem-sol.fif"
TRANS = MEG_DIR / "sample_audvis_raw-trans.fif"
CONDITIONS = {"left_auditory": "Left Auditory", "right_auditory": "Right Auditory"}
TMIN, TMAX = 0.07, 0.08


def number(v, digits=9):
    return float(f"{float(v):.{digits}g}")


def numbers(a, digits=9):
    return [number(v, digits) for v in np.ravel(a)]


def aparc_names(subject):
    names = []
    for hemi in ("lh", "rh"):
        labels = mne.read_labels_from_annot(subject, "aparc", hemi, subjects_dir=SUBJECTS)
        nvert = len(mne.read_surface(SUBJECTS / subject / "surf" / f"{hemi}.white")[0])
        per_vertex = ["unknown"] * nvert
        for label in labels:
            # Named as MNE Analyze names a vertex's label: without the hemisphere, which is given apart
            for v in label.vertices:
                per_vertex[v] = label.name.rsplit("-", 1)[0]
        names.append(per_vertex)
    return names


def main():
    trans = mne.read_trans(TRANS)
    head_mri = trans if trans["from"] == mne.io.constants.FIFF.FIFFV_COORD_HEAD else invert_transform(trans)
    labels = aparc_names("sample")
    white = [mne.read_surface(SUBJECTS / "sample" / "surf" / f"{hemi}.white")[0] / 1000.0 for hemi in ("lh", "rh")]
    inner_skull = mne.read_bem_surfaces(BEM)[0]["rr"]
    conditions = {}
    for key, condition in CONDITIONS.items():
        evoked = mne.read_evokeds(AVE, condition=condition, baseline=(None, 0)).pick("meg").crop(TMIN, TMAX)
        dip = mne.fit_dipole(evoked, COV, BEM, TRANS)[0]
        mri = apply_trans(head_mri, dip.pos)
        best = int(np.argmax(dip.gof))
        # The white-matter vertex nearest to the best dipole, in MRI surface RAS
        nearest = []
        for hemi in (0, 1):
            d = np.linalg.norm(white[hemi] - mri[best], axis=1)
            nearest.append((float(d.min()), hemi, int(d.argmin())))
        dist, hemi, vertex = min(nearest)
        volume = {aseg: dip.to_volume_labels(TRANS, subject="sample", subjects_dir=SUBJECTS, aseg=aseg)[best] for aseg in ("aparc+aseg", "aparc.a2009s+aseg")}
        conditions[key] = {
            "comment": condition,
            "nave": int(evoked.nave),
            "channels": len(evoked.ch_names) - len([b for b in evoked.info["bads"] if b in evoked.ch_names]),
            "times_ms": numbers(dip.times * 1000.0),
            "pos_head_mm": [numbers(p * 1000.0) for p in dip.pos],
            "pos_mri_mm": [numbers(p * 1000.0) for p in mri],
            "ori": [numbers(o) for o in dip.ori],
            "amplitude_nam": numbers(dip.amplitude * 1e9),
            "gof": numbers(dip.gof),
            "khi2": numbers(dip.khi2),
            "nfree": [int(n) for n in dip.nfree],
            "conf_vol_mm3": numbers(dip.conf["vol"] * 1e9),
            "best": {
                "index": best,
                "time_ms": number(dip.times[best] * 1000.0),
                "gof": number(dip.gof[best]),
                "pos_mri_mm": numbers(mri[best] * 1000.0),
                "inner_skull_mm": number(np.linalg.norm(inner_skull - mri[best], axis=1).min() * 1000.0),
                "nearest_white": {"hemi": hemi, "vertex": vertex, "distance_mm": number(dist * 1000.0), "label": labels[hemi][vertex]},
                "volume_labels": volume,
            },
        }
        print(condition, "best", dip.times[best] * 1000.0, "ms gof", dip.gof[best], "mri", mri[best] * 1000.0, conditions[key]["best"]["nearest_white"], volume)

    oracle = {"mne_version": mne.__version__, "numpy_version": np.__version__, "tmin": TMIN, "tmax": TMAX, "conditions": conditions}
    (HERE / "dipole_oracle.json").write_text(json.dumps(oracle) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
