# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Paired listener uncertainty, cue alignment and source separation for speech decoding."""

import json
from pathlib import Path
import tempfile
import unittest

import mne
import numpy as np

from scripts.ml.benchmark_speech_attention import benchmark, summarize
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
