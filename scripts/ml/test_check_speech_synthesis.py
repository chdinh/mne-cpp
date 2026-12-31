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
    from .check_speech_synthesis import EXAMPLE, evaluate, from_recording, metrics, reference, verify
else:
    from check_speech_synthesis import EXAMPLE, evaluate, from_recording, metrics, reference, verify


def training_example(folder, kind="eeg"):
    """Calibration impulse on a frame boundary and sensors on a nonzero sample clock."""
    import mne
    samples = np.random.default_rng(349).standard_normal((2, 170)) * 1e-6
    raw = mne.io.RawArray(samples, mne.create_info(["Cz", "Pz"], 64, kind), first_samp=1100, verbose=False)
    path, wav = folder / "test_raw.fif", folder / "training.wav"
    raw.save(path, fmt="double", verbose=False)
    plan = dict(channels=["Pz", "Cz"], condition="perceived", band_edges_hz=[200, 1000, 3000],
                training=dict(begin=1100, end=1164, utterance=8, source_audio=21,
                              anchors=[[1100, 0], [1132, 4000], [1164, 8000]]),
                held_out=dict(begin=1200, end=1264, utterance=9, source_audio=22))
    values = np.zeros(8000, dtype=np.int16)
    values[4000] = -16384
    wavfile.write(wav, 8000, values)
    return path, plan, wav, samples


class RecordingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path, self.plan, self.wav, self.samples = training_example(Path(folder.name))

    def test_alignment_and_amplitude(self):
        data = from_recording(self.path, self.plan, self.wav)
        self.assertEqual((data["modality"], data["unit"], data["sfreq"]), ("eeg", "V", 64))
        self.assertEqual(set(data["held_out"]), {"begin", "channels", "data", "utterance"})
        np.testing.assert_array_equal(data["training"]["data"], self.samples[::-1, :64])
        np.testing.assert_array_equal(data["held_out"]["data"], self.samples[::-1, 100:164])
        n = np.arange(-63, 64)
        for i, (low, high) in enumerate(((200, 1000), (1000, 3000))):
            # Analytic response to a half-scale impulse, split at the frame boundary after delay correction.
            h = (high * np.sinc(high*n/4000) - low * np.sinc(low*n/4000)) * np.hanning(127)
            h /= np.dot(h, np.cos(np.pi*(low + high)*n/8000))
            expected = np.zeros(64)
            expected[31:33] = 0.5 * np.array([np.linalg.norm(h[:63]), np.linalg.norm(h[63:])]) / np.sqrt(125)
            np.testing.assert_allclose(data["training"]["band_rms"][i], expected, atol=1e-15, rtol=0)
        _, pcm = wavfile.read(self.wav)
        wavfile.write(self.wav, 8000, pcm.astype(np.float32) / 32768)
        self.assertEqual(data, from_recording(self.path, self.plan, self.wav))

    def test_disjoint_sources_and_clocks(self):
        train, held = self.plan["training"], self.plan["held_out"]
        for change in (dict(begin=1163), dict(source_audio=21), dict(utterance=8), dict(source_audio=True),
                       dict(band_rms=[]), dict(transcript="secret"), dict(anchors=[]), dict(audio=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                from_recording(self.path, dict(self.plan, held_out={**held, **change}), self.wav)
        a, b, c = train["anchors"]
        for anchors in ([a, [1132, 4001], c], [a, b, b, c], [b, c], [a, b], [a, [1164, 7999]], []):
            with self.subTest(anchors=anchors), self.assertRaises(ValueError):
                from_recording(self.path, dict(self.plan, training=dict(train, anchors=anchors)), self.wav)

    def test_modality_and_bad_samples(self):
        import mne
        with tempfile.TemporaryDirectory() as folder:
            path, plan, wav, _ = training_example(Path(folder), "seeg")
            self.assertEqual(from_recording(path, plan, wav)["modality"], "seeg")
        raw = mne.io.read_raw_fif(self.path, preload=True, verbose=False)
        raw.set_annotations(mne.Annotations([1.7], [0.0], ["EDGE boundary"]))
        raw.save(self.path, overwrite=True, verbose=False)
        with self.assertRaisesRegex(ValueError, "annotation"):
            from_recording(self.path, self.plan, self.wav)
        raw.set_annotations(None)
        raw[0, 3] = np.nan
        raw.save(self.path, overwrite=True, verbose=False)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            from_recording(self.path, self.plan, self.wav)

    def test_trimmed_reference_must_be_observed_and_independent(self):
        data = from_recording(self.path, self.plan, self.wav)
        result = reference(data, dict(first_lag=-1, last_lag=1, warmup=2, ridge=2e-12))
        target = self.wav.with_name("reference.wav")
        rate, samples = wavfile.read(self.wav)
        calibration = samples / 32768.
        wavfile.write(target, rate, calibration[375:7875].astype(np.float32))
        with self.assertRaisesRegex(ValueError, "reuses calibration"):
            evaluate(result, target, calibration)
        with self.assertRaisesRegex(ValueError, "observed"):
            evaluate(dict(result, condition="attempted"), target)
        wavfile.write(target, rate, np.full(7500, 1.01))
        with self.assertRaisesRegex(ValueError, "full-scale"):
            evaluate(result, target)

    def test_invalid_audio(self):
        for rate, values in ((8000, np.zeros(8000)), (8000, np.ones(8001)), (8000, np.full(8000, np.nan)),
                             (8000, np.full(8000, 1.1)), (8000, np.ones((8000, 2))), (44100, np.ones(44100))):
            wavfile.write(self.wav, rate, values)
            with self.assertRaises(ValueError):
                from_recording(self.path, self.plan, self.wav)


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

    def test_verify_dimensions_and_metadata(self):
        expected = reference(self.data, self.params)
        for fields in (dict(prior_audio=0), dict(neural_audio=[np.nan]), dict(channels=[]),
                       dict(training_end=0), dict(unit="wrong"), dict(band_edges_hz=[])):
            with self.assertRaises(ValueError):
                verify(dict(expected, **fields), expected)

    def test_no_targets(self):
        for key in ("audio", "transcript", "band_rms", "candidates"):
            self.data["held_out"][key] = []
            with self.assertRaises(ValueError):
                reference(self.data, self.params)
            del self.data["held_out"][key]
        self.data["held_out"]["utterance"] = self.data["training"]["utterance"]
        with self.assertRaises(ValueError):
            reference(self.data, self.params)

    def test_reject_invalid_aligned_data(self):
        for fields in (dict(transcript="secret"), dict(unit="T"), dict(condition="imagined"),
                       dict(band_edges_hz=[0, 500, 3000]), dict(training=dict(self.data["training"], band_rms=[])),
                       dict(audio_sfreq=44100), dict(sfreq=63)):
            with self.assertRaises(ValueError):
                reference(dict(self.data, **fields), self.params)
        for settings in (dict(first_lag=-10000), dict(warmup=3000), dict(ridge=0)):
            with self.assertRaises(ValueError):
                reference(self.data, dict(self.params, **settings))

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
