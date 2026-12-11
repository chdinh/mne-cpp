#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Write the MNE-Python oracle of the forward solution of the cookbook on the subject sample (test_fwd_sample_forward,
test_analyze_headless).

The forward solution is the one of the MNE-Python tutorial "Head model and forward computation":
mne.make_forward_solution(raw.info, trans, src, bem, meg=True, eeg=True, mindist=5.0) with the measurement info of
sample_audvis_raw.fif, sample_audvis_raw-trans.fif, the oct-6 source space bem/sample-oct-6-src.fif and the
three-layer BEM solution bem/sample-5120-5120-5120-bem-sol.fif of the MNE sample data, free source orientations in
head coordinates.

forward_oracle.json holds the channels, the number of sources per hemisphere, the vertices mindist omitted (closer than
5 mm to the inner skull) per hemisphere, for every third source the norm of its three MEG and of its three EEG columns,
and the position in head coordinates and every column of every 750th source.

Run from this directory with the pinned reference environment and the MNE sample data in
resources/data/MNE-sample-data: python make_forward_oracle.py
"""

import json
import sys
from pathlib import Path

import numpy as np

import mne

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "parity"))
from reference import require_reference  # noqa: E402

require_reference()
mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
SAMPLE = Path(__file__).resolve().parents[4] / "resources" / "data" / "MNE-sample-data"
SUBJECTS = SAMPLE / "subjects"
MINDIST_MM = 5.0
EVERY = 750
NORM_EVERY = 3


def number(v, digits=9):
    return float(f"{float(v):.{digits}g}")


def numbers(a, digits=9):
    return [number(v, digits) for v in np.ravel(a)]


raw_file = SAMPLE / "MEG/sample/sample_audvis_raw.fif"
info = mne.io.read_info(raw_file)
src = mne.read_source_spaces(SUBJECTS / "sample/bem/sample-oct-6-src.fif")
bem = mne.read_bem_solution(SUBJECTS / "sample/bem/sample-5120-5120-5120-bem-sol.fif")
trans = SAMPLE / "MEG/sample/sample_audvis_raw-trans.fif"

fwd = mne.make_forward_solution(info, trans, src, bem, meg=True, eeg=True, mindist=MINDIST_MM)
assert fwd["source_ori"] == mne.io.constants.FIFF.FIFFV_MNE_FREE_ORI
assert fwd["coord_frame"] == mne.io.constants.FIFF.FIFFV_COORD_HEAD
gain = fwd["sol"]["data"]
names = fwd["sol"]["row_names"]
meg = np.array([mne.channel_type(fwd["info"], k) in ("mag", "grad") for k in range(len(names))])

excluded = []
sources = []
for h in (0, 1):
    kept = set(int(v) for v in fwd["src"][h]["vertno"])
    excluded.append([int(v) for v in src[h]["vertno"] if int(v) not in kept])
    sources += [(h, int(v)) for v in fwd["src"][h]["vertno"]]

blocks = gain.reshape(len(names), -1, 3)
oracle = {
    "mne_version": mne.__version__,
    "mindist_mm": MINDIST_MM,
    "channels": list(names),
    "nmeg": int(meg.sum()),
    "neeg": int((~meg).sum()),
    "nsource": [int(fwd["src"][h]["nuse"]) for h in (0, 1)],
    "excluded": excluded,
    "norm_every": NORM_EVERY,
    "norm_meg": numbers(np.linalg.norm(blocks[meg], axis=(0, 2))[::NORM_EVERY], 7),
    "norm_eeg": numbers(np.linalg.norm(blocks[~meg], axis=(0, 2))[::NORM_EVERY], 7),
    "columns": [
        {
            "source": int(s),
            "hemi": sources[s][0],
            "vertex": sources[s][1],
            "rr_head_m": numbers(fwd["source_rr"][s]),
            "gain": [numbers(blocks[:, s, k], 7) for k in range(3)],
        }
        for s in range(0, len(sources), EVERY)
    ],
}
(HERE / "forward_oracle.json").write_text(json.dumps(oracle) + "\n", encoding="utf-8")
print(gain.shape, oracle["nsource"], [len(e) for e in excluded])
