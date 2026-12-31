# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Synthetic checks of inference isolation, alignment and waveform evaluation."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile

if __package__:
    from .check_speech_synthesis import EXAMPLE, evaluate, metrics, reference, verify
else:
    from check_speech_synthesis import EXAMPLE, evaluate, metrics, reference, verify


class SpeechSynthesisTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        steps = json.loads(EXAMPLE.with_name("offline-decoding.scenario.json").read_text(encoding="utf-8"))["steps"]
        self.step = next(s for s in steps if s["id"] == "synthesize-speech")
        self.params = self.step["params"]

    def test_scenario(self):
        result = reference(self.data, self.params)
        for check in self.step["expect"]:
            value = result
            for key in check["pointer"].split("/")[1:]:
                value = value[int(key)] if isinstance(value, list) else value[key]
            if "length" in check:
                self.assertEqual(len(value), check["length"])
            elif "abs_tol" in check:
                self.assertAlmostEqual(value, check["equals"], delta=check["abs_tol"])
            else:
                self.assertEqual(value, check["equals"])

    def test_no_targets(self):
        for key in ("audio", "transcript", "band_rms", "candidates"):
            self.data["held_out"][key] = []
            with self.assertRaises(ValueError):
                reference(self.data, self.params)
            del self.data["held_out"][key]
        self.data["held_out"]["utterance"] = self.data["training"]["utterance"]
        with self.assertRaises(ValueError):
            reference(self.data, self.params)

    def test_prior_only(self):
        result = reference(self.data, self.params)
        for band in self.data["training"]["band_rms"]:
            band[:3] = [0, 0, 0]
            band[-1] = 0
        verify(reference(self.data, self.params), result)
        for row in self.data["held_out"]["data"]:
            row[:] = [0] * len(row)
        silent = reference(self.data, self.params)
        self.assertEqual(result["prior_audio"], silent["prior_audio"])
        self.assertEqual(silent["prior_audio"], silent["neural_audio"])
        self.assertNotEqual(result["neural_audio"], silent["neural_audio"])
        with self.assertRaises(AssertionError):
            verify(silent, result)

    def test_metrics_and_reference_clock(self):
        result = reference(self.data, self.params)
        actual = np.asarray(result["neural_audio"])
        rate = result["audio_sfreq"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trimmed.wav"
            wavfile.write(path, rate, actual)
            report = evaluate(result, path)
            self.assertTrue(all(v == 0 for v in report["neural_audio"].values()))
            self.assertTrue(all(v > 0 for v in report["prior_audio"].values()))
            wavfile.write(path, rate * 2, actual)
            with self.assertRaises(ValueError):
                evaluate(result, path)
        gain = metrics(actual, actual * 2, rate)
        self.assertAlmostEqual(gain["spectral_convergence"], 1.)
        self.assertAlmostEqual(gain["rmse"], np.sqrt(np.mean(actual**2)))
        for invalid in (actual[:-1], np.zeros_like(actual), np.full_like(actual, np.nan)):
            with self.assertRaises(ValueError):
                metrics(invalid, actual, rate)


if __name__ == "__main__":
    unittest.main()
