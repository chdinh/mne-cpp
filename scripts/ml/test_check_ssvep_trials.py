#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Independent reference and original-clock extraction tests for Analyze SSVEP trials."""

import json
from pathlib import Path
import tempfile
import unittest

import mne
import numpy as np

if __package__:
    from .check_ssvep_trials import example, from_raw, reference, score, verify
else:
    from check_ssvep_trials import example, from_raw, reference, score, verify


FIXTURES = Path(__file__).resolve().parents[2] / "src/tests/workflows/mne-analyze"


class TestSSVEPTrials(unittest.TestCase):
    def test_scenario(self):
        data = json.loads((FIXTURES / "ssvep-trials.json").read_text())
        self.assertEqual(data, example())
        scenario = json.loads((FIXTURES / "offline-decoding.scenario.json").read_text())
        step = next(s for s in scenario["steps"] if s["id"] == "compare-ssvep-durations")
        result = reference(data, step["params"])
        for check in step["expect"]:
            value = result
            for field in check["pointer"].split("/")[1:]:
                value = value[int(field) if isinstance(value, list) else field]
            if "abs_tol" in check:
                self.assertAlmostEqual(value, check["equals"], delta=check["abs_tol"])
            else:
                self.assertEqual(value, check["equals"])
        for trial in data["trials"]:
            trial["data"][0][:8] = [1000] * 8
        verify(reference(data, step["params"]), result)

    def test_phase_and_harmonic(self):
        phase = np.arange(128) * 2 * np.pi / 128
        for offset in (0, 0.53, np.pi / 2):
            data = 3 * np.sin(20 * phase + offset) + 4 * np.cos(23 * phase)
            rank, values = score(np.array([data, -2 * data, np.ones(128)]), 128, [13, 10], 2)
            self.assertEqual(rank, 1)
            np.testing.assert_allclose(values, [0, 0.6], rtol=0, atol=1e-12)

    def test_raw_clock_and_bad_spans(self):
        data = example()
        labels = {key: data[key] for key in ["latency_samples", "durations"]}
        labels.update(channels=["Oz"], trials=[])
        values = np.zeros((1, 900))
        for i, trial in enumerate(data["trials"]):
            values[:, i * 100:i * 100 + 72] = trial["data"]
            labels["trials"].append({k: trial[k] for k in ("id", "begin", "held_out", "frequency_hz")})
        raw = mne.io.RawArray(values, mne.create_info(["Oz"], 64, "eeg"), first_samp=25800, verbose=False)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ssvep_raw.fif"
            raw.save(path, fmt="double", verbose=False)
            self.assertEqual(from_raw(path, labels), data)
            labels["trials"][1]["begin"] = 25871
            with self.assertRaisesRegex(ValueError, "overlaps"):
                from_raw(path, labels)
            labels["trials"][1]["begin"] = 25900
            raw.set_annotations(mne.Annotations([0.3], [0.2], ["BAD_artifact"]))
            raw.save(path, overwrite=True, fmt="double", verbose=False)
            with self.assertRaisesRegex(ValueError, "BAD"):
                from_raw(path, labels)


if __name__ == "__main__":
    unittest.main()
