#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""CMNE control reference for the simulated eight-point forward and reversed evoked channels."""
import json
import sys
from pathlib import Path

import mne
import numpy as np
from mne._fiff.proj import make_projector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "scripts/parity"))
from reference import require_reference  # noqa: E402

require_reference()
mne.set_log_level("ERROR")
forward = HERE.parents[1] / "test_tool_forward_surface/data"
fwd = mne.convert_forward_solution(mne.read_forward_solution(forward / "fwd_a-fwd.fif"),
                                   surf_ori=True, force_fixed=True)
evoked = mne.read_evokeds(HERE / "point-ave.fif", 0, proj=False)
names = fwd["sol"]["row_names"]
assert names == evoked.ch_names[::-1]
evoked.reorder_channels(names)
cov = mne.read_cov(HERE / "point-cov.fif")
np.testing.assert_array_equal(cov.data, np.eye(len(names)))
projector, rank, _ = make_projector(evoked.info["projs"], names)
assert rank == 1

# In the retained sensor subspace the noise covariance is the identity.
# Use the source-space normal equations independently of the sensor-space
# whitening and LDLT implementation. CMNE uses an unscaled identity prior.
gain = projector @ fwd["sol"]["data"].astype(float)
kernel = np.linalg.solve(gain.T @ gain + np.eye(gain.shape[1]) / 9, gain.T) @ projector
dspm = (kernel / np.linalg.norm(kernel, axis=1, keepdims=True)) @ evoked.data
q = (abs(dspm) - abs(dspm).mean(axis=1, keepdims=True)) / abs(dspm).std(axis=1, keepdims=True)
control = q.copy()
control[:, 2:] *= (q[:, :-2] + q[:, 1:-1]) / 2
vertices = fwd["src"][0]["vertno"]
oracle = dict(vertices=vertices.tolist(), positions=fwd["src"][0]["rr"][vertices].tolist(),
              frame=int(fwd["coord_frame"]), times=evoked.times.tolist(),
              dspm=dspm.T.ravel().tolist(), cmne=control.T.ravel().tolist())
(HERE / "cmne.json").write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
