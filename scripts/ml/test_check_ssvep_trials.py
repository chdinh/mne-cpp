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
    from .check_ssvep_trials import example, extract_trials, from_raw, reference, score, unique_keys, verify
else:
    from check_ssvep_trials import example, extract_trials, from_raw, reference, score, unique_keys, verify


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

    def test_saved_trials_preserve_independent_sensor_support(self):
        params = dict(frequencies=[8, 12], harmonics=2, threshold=.8, filter_bank=[6, 14, 25])
        for change in (dict(id=100), dict(begin=26071), dict(begin=2**63 - 70), dict(begin=26100.),
                       dict(channels=["Cz"]), dict(data=[[0.] * 71]), dict(data=[[float("nan")] * 72]),
                       dict(data=[[True] * 72]), dict(held_out=1), dict(frequency_hz=9)):
            data = example()
            data["trials"][3].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                reference(data, params)
        # Overlap only in the calibration tail, before latency-adjusted scoring begins.
        data = example()
        data["trials"][2]["data"][0].extend([0.] * 29)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            reference(data, params)
        data = example()
        data["trials"][2]["held_out"] = True
        with self.assertRaisesRegex(ValueError, "no-control"):
            reference(data, params)

    def test_invalid_frequency_or_forced_intersection(self):
        params = dict(frequencies=[8, 12], harmonics=2, threshold=.8, filter_bank=[6, 14, 25])
        for change in (dict(harmonics=3), dict(frequencies=[8, 8]), dict(filter_bank=[6, 6, 25]),
                       dict(filter_bank=[6, 14, 32]), dict(threshold=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                reference(example(), dict(params, **change))
        data = example()
        data["durations"] = [5]
        with self.assertRaisesRegex(ValueError, "Too few samples"):
            reference(data, params)
        with self.assertRaisesRegex(ValueError, "Rank-deficient"):
            score(np.arange(32.)[None, :], 64, [1.e-14], 1)

    def test_phase_and_harmonic(self):
        phase = np.arange(128) * 2 * np.pi / 128
        for offset in (0, 0.53, np.pi / 2):
            data = 3 * np.sin(20 * phase + offset) + 4 * np.cos(23 * phase)
            rank, values = score(np.array([data, -2 * data, np.ones(128)]), 128, [13, 10], 2)
            self.assertEqual(rank, 1)
            np.testing.assert_allclose(values, [0, 0.6], rtol=0, atol=1e-12)

    @staticmethod
    def triggered():
        source = example()
        values = np.zeros((2, 901))
        for index, row in enumerate(source["trials"]):
            start = index * 100 + 1
            values[0, start:start + 72] = row["data"][0]
            values[1, start:start + 1 + index % 3] = {8: 11, 12: 22, None: 90}[row["frequency_hz"]]
            row["id"] = index
        raw = mne.io.RawArray(values, mne.create_info(["Oz", "STI 014"], 64, ["eeg", "stim"]),
                              first_samp=25799, verbose=False)
        labels = dict(channels=["Oz"], latency_samples=8, durations=[32, 64],
                      events=dict(stim_channel="STI 014", codes={"11": 8, "22": 12, "90": None},
                                  holdout_begin=26100))
        return raw, labels, source

    def test_onsets_on_original_clock(self):
        raw, labels, expected = self.triggered()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "triggered_raw.fif"
            raw.save(path, fmt="double", verbose=False)
            self.assertEqual(from_raw(path, labels), expected)
        # A cropped recording with a high first sample cannot establish an onset.
        with self.assertRaisesRegex(ValueError, "high trigger"):
            extract_trials(raw.copy().crop(tmin=1 / 64), labels)
        with self.assertRaisesRegex(ValueError, "Unmapped trigger 90"):
            extract_trials(raw, dict(labels, events=dict(labels["events"], codes={"11": 8, "22": 12})))
        with self.assertRaisesRegex(ValueError, "exact original sample"):
            extract_trials(raw, dict(labels, events=dict(labels["events"], holdout_begin=26101)))
        with self.assertRaisesRegex(ValueError, "Both partitions"):
            extract_trials(raw, dict(labels, events=dict(labels["events"], holdout_begin=26000)))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            extract_trials(raw, dict(labels, trials=expected["trials"]))
        raw.info["bads"] = ["STI 014"]
        with self.assertRaisesRegex(ValueError, "stimulus channel"):
            extract_trials(raw, labels)

    def test_discontinuous_onsets(self):
        raw, labels, expected = self.triggered()
        for kind in ("BAD boundary", "EDGE boundary"):
            # A cut at the first included or first excluded sample is harmless.
            raw.set_annotations(mne.Annotations([1 / 64, 73 / 64], [0, 0], [kind, kind]))
            self.assertEqual(extract_trials(raw, labels), expected)
            # Zero-duration annotations inside support include latency and the last sample.
            for sample in (2, 9, 72):
                raw.set_annotations(mne.Annotations([sample / 64], [0], [kind]))
                with self.assertRaisesRegex(ValueError, "BAD or EDGE"):
                    extract_trials(raw, labels)

    def test_malformed_trigger_and_window(self):
        raw, labels, _ = self.triggered()
        for patch in ({"latency_samples": True}, {"durations": [32, 32]}, {"durations": [64, 32]},
                      {"latency_samples": -1}, {"durations": [16384]}):
            with self.assertRaisesRegex(ValueError, "durations"):
                extract_trials(raw, dict(labels, **patch))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            json.loads('{"codes":{"11":8,"11":12}}', object_pairs_hook=unique_keys)
        for code in (-1, 1.01, np.inf, np.nan):
            raw._data[1, 0] = code
            with self.assertRaisesRegex(ValueError, "nonnegative integer codes"):
                extract_trials(raw, labels)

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
