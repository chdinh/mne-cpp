# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Screen held-out sensor trials before estimating uncertainty across people."""

import hashlib

import numpy as np


def check_sensor_trials(channels, trials, seen):
    """Fingerprint one person's scored trials without changing their order or samples.

    Compare uncentered samples before any fitted transform. Repeats within one
    person remain observations of that person. A flat trace (e.g. zero padding)
    alone is insufficient evidence of reuse across people.
    """
    order = np.argsort(channels)
    current = set()
    hashes = []
    for trial in trials:
        values = np.asarray(trial, dtype="<f8")
        if values.ndim != 2 or values.shape[0] != len(order) or not values.shape[1]:
            raise ValueError("Check channel count and sample bounds for each held-out sensor trial")
        samples = np.ascontiguousarray(values[order])  # advanced indexing made a private copy
        samples[samples == 0] = 0.  # signed zero
        digest = hashlib.sha256(samples).digest()
        hashes.append(digest)
        if np.any(samples[:, 1:] != samples[:, :1]):
            key = (samples.shape, digest)
            if key in seen:
                raise ValueError("Repeated sensor trial across participants. Check held-out windows and listener IDs")
            current.add(key)
    seen.update(current)
    return hashes
