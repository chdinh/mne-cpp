#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Write the MNE-Python oracle of MNE Browse on the MNE sample data (test_browse_core, test_browse_headless).

browse_oracle.json holds what MNE-Python computes from sample_audvis_raw.fif with the parameters MNE Browse is given in
the tests (the full comparison over the control channel is scripts/parity/check_browse_parity.py):

events
    mne.find_events(raw, stim_channel="STI 014"): their number, the number of each id and the first and last events.
filter
    raw.filter(1, 40).notch_filter([60, 120, 180]) (FIR, firwin, Hamming window, zero phase, MNE's automatic lengths)
    on a few channels from sample 30000 (counted from the first sample of the file) for 200 samples.
projected
    raw.apply_proj() with the three projectors of the file on the same channels and samples.
projectors
    mne.compute_proj_raw(raw, n_grad=2, n_mag=2, n_eeg=2): description, number of channels and vector, its sign chosen
    so that its largest component is positive.
evoked
    mne.Epochs(raw, events, conditions, tmin=-0.2, tmax=0.5, baseline=(None, 0), reject=dict(grad=4000e-13,
    mag=4e-12, eog=150e-6)) averaged per condition: nave and every sample of three channels; under "annotated" the nave
    of auditory/left with the annotation BAD_parity from 50 s to 62.5 s.
covariance_epochs, covariance_raw
    mne.compute_covariance(epochs, tmax=0, method="empirical") and mne.compute_raw_covariance(raw, tstep=0.2,
    method="empirical"): channels, nfree, the diagonal and the block of the first eight channels.

Run from this directory with the pinned reference environment and the MNE sample data in
resources/data/MNE-sample-data: python make_browse_oracle.py
"""

import json
import sys
from pathlib import Path

import numpy as np

import mne

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "parity"))
from reference import require_reference  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[3] / "resources" / "data" / "MNE-sample-data" / "MEG" / "sample" / "sample_audvis_raw.fif"
CONDITIONS = {"auditory/left": 1, "auditory/right": 2, "visual/left": 3, "visual/right": 4}
REJECT = dict(grad=4000e-13, mag=4e-12, eog=150e-6)
CHANNELS = ["MEG 0113", "MEG 0111", "MEG 1332", "MEG 1331", "EEG 001", "EEG 021", "EOG 061"]
FIRST = 30000
COUNT = 200


EVOKED_CHANNELS = ["MEG 1332", "MEG 0111", "EEG 021"]


def number(value) -> float:
    """@return @p value to 12 significant digits, more than the tests compare."""
    return float(f"{value:.12g}")


def matrix(values) -> list:
    return [[number(v) for v in row] for row in np.atleast_2d(values)]


def covariance(cov) -> dict:
    return {
        "channels": list(cov.ch_names),
        "nfree": int(cov["nfree"]),
        "diagonal": [number(v) for v in np.diag(cov.data)],
        "block": matrix(cov.data[:8, :8]),
    }


def main() -> int:
    require_reference()
    if not RAW.exists():
        print(f"{RAW} is not there", file=sys.stderr)
        return 1
    mne.set_log_level("WARNING")
    raw = mne.io.read_raw_fif(RAW, preload=True)
    oracle = {"mne_version": mne.__version__, "raw": "MNE-sample-data/MEG/sample/sample_audvis_raw.fif", "channels": CHANNELS,
              "first": FIRST, "count": COUNT}

    events = mne.find_events(raw, stim_channel="STI 014")
    ids, counts = np.unique(events[:, 2], return_counts=True)
    oracle["events"] = {
        "count": int(len(events)),
        "by_id": {str(int(k)): int(v) for k, v in zip(ids, counts)},
        "first": [[int(v) for v in row] for row in events[:5]],
        "last": [int(v) for v in events[-1]],
    }

    filtered = raw.copy().filter(1.0, 40.0).notch_filter([60.0, 120.0, 180.0])
    oracle["filter"] = matrix(filtered.get_data(picks=CHANNELS, start=FIRST, stop=FIRST + COUNT))
    del filtered
    projected = raw.copy().apply_proj()
    oracle["projected"] = matrix(projected.get_data(picks=CHANNELS, start=FIRST, stop=FIRST + COUNT))
    del projected

    oracle["projectors"] = []
    for proj in mne.compute_proj_raw(raw, n_grad=2, n_mag=2, n_eeg=2):
        vector = np.asarray(proj["data"]["data"][0], float)
        vector *= np.sign(vector[np.argmax(np.abs(vector))])
        oracle["projectors"].append({"desc": proj["desc"], "channels": len(proj["data"]["col_names"]), "vector": [number(v) for v in vector]})

    epochs = mne.Epochs(raw, events, CONDITIONS, tmin=-0.2, tmax=0.5, baseline=(None, 0), reject=REJECT, preload=True)
    oracle["evoked"] = {}
    for name in CONDITIONS:
        evoked = epochs[name].average()
        oracle["evoked"][name] = {"nave": int(evoked.nave), "channels": len(evoked.ch_names), "tmin": float(evoked.times[0]),
                                  "data": matrix(evoked.get_data(picks=EVOKED_CHANNELS))}
    oracle["evoked_channels"] = EVOKED_CHANNELS
    annotated = raw.copy().set_annotations(mne.Annotations([50.0], [12.5], ["BAD_parity"], orig_time=None))
    oracle["annotated"] = {"onset": 50.0, "duration": 12.5, "nave": int(mne.Epochs(annotated, events, {"auditory/left": 1}, tmin=-0.2, tmax=0.5,
                                                                                    baseline=(None, 0), reject=REJECT, preload=True).average().nave)}
    del annotated

    oracle["covariance_epochs"] = covariance(mne.compute_covariance(epochs, tmax=0.0, method="empirical"))
    oracle["covariance_raw"] = covariance(mne.compute_raw_covariance(raw, tstep=0.2, method="empirical"))

    (HERE / "browse_oracle.json").write_text(json.dumps(oracle, separators=(",", ":")) + "\n")
    print(f"wrote {HERE / 'browse_oracle.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
