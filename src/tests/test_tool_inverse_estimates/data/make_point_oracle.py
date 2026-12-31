#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Generate a small, entirely simulated inverse problem using the eight-point test forward.

The source rotates through three orthogonal 1 nAm components at the second point.
A 200 Hz time base is deliberately different from the target measurement info.
Sensor channels are reversed after building the inverse. The source and target
arrays therefore have different channel orders as well as different clocks.
"""
import json
import sys
from pathlib import Path

import mne
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "scripts/parity"))
from reference import require_reference  # noqa: E402

require_reference()
mne.set_log_level("ERROR")
forward = HERE.parents[1] / "test_tool_forward_surface/data"
fwd = mne.read_forward_solution(forward / "fwd_a-fwd.fif")
info = mne.io.read_info(forward / "fwd_meas.fif")
with info._unlock():
    info["sfreq"] = 200.0
    info["lowpass"] = 100.0
info["bads"] = []
moments = np.array([[0, 0, 1, 0, 0, -1], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0]], float) * 1e-9
data = fwd["sol"]["data"][:, 3:6].astype(float) @ moments
evoked = mne.EvokedArray(data, info, tmin=-0.01, nave=4, comment="Rotating point")
evoked.set_eeg_reference(projection=True)
identity = mne.Covariance(np.eye(len(info.ch_names)), info.ch_names, [], [], 1)
inv = mne.minimum_norm.make_inverse_operator(evoked.info, fwd, identity, loose=0.2, depth=0.8)
mne.minimum_norm.write_inverse_operator(HERE / "point-inv.fif", inv, overwrite=True)
mne.write_cov(HERE / "point-cov.fif", identity, overwrite=True)
evoked.reorder_channels(evoked.ch_names[::-1])
evoked.save(HERE / "point-ave.fif", overwrite=True)
evoked = mne.read_evokeds(HERE / "point-ave.fif", 0, proj=True)
inv = mne.minimum_norm.read_inverse_operator(HERE / "point-inv.fif")
stc = mne.minimum_norm.apply_inverse(evoked, inv, 1 / 9, "MNE", pick_ori="vector")
mapped = mne.apply_forward(fwd, stc, info)
oracle = dict(mapped=mapped.data.tolist(), vertices=stc.vertices[0].tolist(),
              magnitude=stc.magnitude().data.tolist(), channels=mapped.ch_names, times=mapped.times.tolist())
(HERE / "point.json").write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
