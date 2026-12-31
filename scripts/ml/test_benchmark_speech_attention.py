# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Paired listener uncertainty, cue alignment and source separation for speech decoding."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import mne
import numpy as np

from scripts.ml.benchmark_speech_attention import benchmark, scored_windows, summarize
from scripts.ml.check_speech_pcm import from_recording, reference, synthetic


def save(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")


def example(folder):
    """Two artificial listeners with opposite held-out sensor responses to identical tracks."""
    original, plan, *wavs = synthetic(folder)
    params = dict(first_lag=-1, last_lag=3, warmup=2, ridge=2e-12)
    plan["cues"] = dict(channel="STI 014", A=10, B=20)
    rows = []
    for i in range(2):
        data = np.zeros((3, 900))
        with mne.io.read_raw_fif(original, verbose=False) as raw:
            data[:2] = raw.get_data()
        data[2, 500:503] = 10
        data[2, 700:703] = 20
        if i:
            data[:2, 500:] *= -1
        info = mne.create_info(["Cz", "Pz", "STI 014"], 100, ["eeg", "eeg", "stim"])
        sensor = mne.io.RawArray(data, info, first_samp=1200, verbose=False)
        path = folder / f"{i}_raw.fif"
        sensor.save(path, fmt="double", verbose=False)
        plan["listener"] = 5+i
        save(folder / f"plan-{i}.json", plan)
        expected = reference(from_recording(path, plan, *wavs), params)
        save(folder / f"result-{i}.json", expected)
        rows.append(dict(raw=path.name, plan=f"plan-{i}.json", result=f"result-{i}.json", wav=[p.name for p in wavs]))
    study = folder / "study.json"
    save(study, dict(params=params, listeners=rows))
    return study


class AttentionBenchmarkTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.study = example(self.root)

    def test_paired_contrasts(self):
        def person(count, accuracy, attended, ignored):
            return dict(attention=[dict(window_samples=10, duration_s=0.1, paired_windows=count, attended_r=attended,
                                        ignored_r=ignored, shuffled_r=ignored, balanced_accuracy=accuracy)])
        first, second = person(100, 1, 0.75, 0.25), person(1, 0, 0.25, -0.25)
        result = summarize([first, second], 500, 349)[0]
        self.assertEqual(result["balanced_accuracy"], dict(mean=0.5, listener_bootstrap_95=[0.0, 1.0]))
        self.assertEqual(result["attended_minus_ignored"], dict(mean=0.5, listener_bootstrap_95=[0.5, 0.5]))
        self.assertIsNone(summarize([first], 500, 349)[0]["attended_r"]["listener_bootstrap_95"])
        result = summarize([first, person(0, 0, None, None)], 100, 11)[0]
        self.assertEqual(result["listeners_with_paired_windows"], 1)
        self.assertIsNone(result["attended_minus_shuffled"])
        self.assertIsNone(result["attended_r"])

    def test_preflight_and_report(self):
        report = benchmark(self.study, None, 100, 349)
        self.assertEqual(len(report["listeners"]), 2)
        self.assertEqual(report["listeners"][0]["recording_sha256"],
                         hashlib.sha256((self.root / "0_raw.fif").read_bytes()).hexdigest())
        self.assertEqual([r["window_samples"] for r in report["cohort"]], [50, 100])
        self.assertTrue(report["protocol"]["recorded_cues"])
        self.assertNotIn("pcm16_le", json.dumps(report, allow_nan=False))
        self.assertFalse(report["reviewed"])
        result = self.root / "result-1.json"
        scores = json.loads(result.read_text(encoding="utf-8"))
        scores["attention"][0]["attended_r"] += 0.1
        save(result, scores)
        with self.assertRaises(AssertionError):
            benchmark(self.study, None, 100, 349)

    def test_bootstrap_lag_contrasts(self):
        report = benchmark(self.study, None, 100, 349)
        row = report["cohort"][0]
        self.assertEqual(row["lag_control_listeners"], 2)
        # Reversing the second listener's sensor polarity reverses both decisions, so the
        # two paired differences are +0.375 and -0.375 despite perfect training alignment.
        self.assertEqual(row["requested_minus_reversed_balanced_accuracy"],
                         dict(mean=0.0, listener_bootstrap_95=[-0.375, 0.375]))
        self.assertAlmostEqual(row["requested_minus_reversed_attended_r"]["mean"], 0.)
        scores = report["listeners"][0]["lag_sign_control"]["reversed"]["attention"][0]
        scores["paired_windows"] -= 1
        changed = summarize(report["listeners"], 100, 349)[0]
        self.assertIsNone(changed["requested_minus_reversed_attended_r"])
        self.assertIsNotNone(changed["requested_minus_reversed_balanced_accuracy"])
        path = self.root / "result-1.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["lag_sign_control"]["requested"]["attention"][0]["attended_r"] -= 0.1
        save(path, saved)
        with self.assertRaises(AssertionError):
            benchmark(self.study, None, 100, 349)

    def test_repeated_reversed_support(self):
        path = self.root / "1_raw.fif"
        raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
        with mne.io.read_raw_fif(self.root / "0_raw.fif", verbose=False) as first:
            # Only the reversed model reads exactly 502:548 for its first 50-sample window.
            raw[:2, 502:548] = first.get_data(picks=[0, 1], start=502, stop=548)
        raw.save(path, fmt="double", overwrite=True, verbose=False)
        with self.assertRaisesRegex(ValueError, "Repeated sensor trial"):
            benchmark(self.study, None, 100, 349)

    def test_window_samples_cover_exact_lag_support(self):
        samples = np.arange(25)[None, :]
        labels = dict(intervals=[dict(begin=204, end=224)], window_samples=[9])
        for first, last in ((-3, -1), (-1, 3), (1, 2)):
            params = dict(first_lag=first, last_lag=last, warmup=1)
            windows = list(scored_windows(samples, 200, labels, params))
            self.assertEqual(len(windows), 2)
            for block, window in zip((4, 13), windows):
                times = range(block + 1 + max(0, -first), block + 9 - max(0, last))
                used = sorted({t + lag for t in times for lag in range(first, last + 1)})
                np.testing.assert_array_equal(window[0], used)

    def test_one_repeated_scored_window_without_padding(self):
        path = self.root / "1_raw.fif"
        raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
        with mne.io.read_raw_fif(self.root / "0_raw.fif", verbose=False) as first:
            # At lags -1..3 and warmup 2, the first 50-sample window reads 502:550 only.
            raw[:2, 502:550] = first.get_data(picks=[0, 1], start=502, stop=550)
        raw.save(path, fmt="double", overwrite=True, verbose=False)
        with self.assertRaisesRegex(ValueError, "Repeated sensor trial"):
            benchmark(self.study, None, 100, 349)

    def test_wrong_cue_and_relabelled_sources(self):
        path = self.root / "plan-1.json"
        plan = json.loads(path.read_text(encoding="utf-8"))
        save(path, dict(plan, cues=dict(channel="STI 014", A=20, B=10)))
        with self.assertRaisesRegex(ValueError, "recorded cue"):
            benchmark(self.study, None, 100, 349)
        plan["held_out"]["candidates"][0]["source_audio"] = 712
        save(path, plan)
        with self.assertRaisesRegex(ValueError, "inconsistent source IDs"):
            benchmark(self.study, None, 100, 349)

    def test_sustained_pulse_and_duplicate_subject(self):
        path = self.root / "1_raw.fif"
        raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
        raw[2, 499] = 10
        raw.save(path, fmt="double", overwrite=True, verbose=False)
        with self.assertRaisesRegex(ValueError, "recorded cue"):
            benchmark(self.study, None, 100, 349)
        study = json.loads(self.study.read_text(encoding="utf-8"))
        study["listeners"][1]["raw"] = study["listeners"][0]["raw"]
        save(self.study, study)
        with self.assertRaisesRegex(ValueError, "distinct held-out recording"):
            benchmark(self.study, None, 100, 349)


if __name__ == "__main__":
    unittest.main()
