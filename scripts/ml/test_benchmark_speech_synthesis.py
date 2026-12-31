#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Exercise the held-out synthesis protocol using independent, synthetic EEG and noise clips."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
from scipy import signal
from scipy.io import wavfile

if __package__:
    from . import benchmark_speech_synthesis as bench
    from .check_speech_synthesis import from_recording
else:
    import benchmark_speech_synthesis as bench
    from check_speech_synthesis import from_recording


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


def example(folder):
    """Generate a 64 Hz FIFF study with measured cues and separately stored 8 kHz references."""
    rng = np.random.default_rng(977)
    params = dict(first_lag=-1, last_lag=1, warmup=2, ridge=2e-12)
    plan = dict(channels=["Pz", "Cz"], condition="perceived", band_edges_hz=[200, 1000, 3000],
                training=dict(begin=1100, end=1164, utterance=8, source_audio=21,
                              anchors=[[1100, 0], [1132, 4000], [1164, 8000]]),
                held_out=dict(begin=1200, end=1264, utterance=9, source_audio=22))
    save(folder / "split.json", plan)
    blocks = []
    for name, f in (("calibration", 3), ("held", 5)):
        t = np.arange(8000) / 8000
        envelopes = np.array([np.sin(2*np.pi*f*t), np.cos(2*np.pi*(f+2)*t)])
        blocks.append(envelopes[:, ::125])
        noise = np.zeros_like(t)
        for envelope, band in zip(envelopes, ((200, 1000), (1000, 3000))):
            taps = signal.firwin(127, band, fs=8000, pass_zero=False)
            carrier = np.convolve(rng.normal(size=len(t) + 126), taps, mode="valid")
            noise += (.06 + .055*envelope) * carrier / carrier.std()
        assert np.max(np.abs(noise)) < 1
        wavfile.write(folder / f"{name}.wav", 8000, (noise * 32768).astype(np.int16))
    save(folder / "evaluation.json", dict(wav="held.wav", sha256=bench.digest(folder / "held.wav"),
                                          source_audio=22, utterance=9, anchors=[[1200, 0], [1232, 4000], [1264, 8000]]))
    trials = []
    training = folder / "calibration.wav"
    for i in range(2):
        data = np.zeros((3, 184))
        for start, code, sensors in zip((10, 110), (11, 21), blocks):
            data[:2, start:start+64] = 1e-6 * (sensors + rng.normal(0, .03, sensors.shape))
            data[2, start:start+2] = code
        raw = folder / f"{i}_raw.fif"
        info = mne.create_info(["Cz", "Pz", "STI 014"], 64, ["eeg", "eeg", "stim"])
        mne.io.RawArray(data, info, first_samp=1090, verbose=False).save(raw, fmt="double", overwrite=True, verbose=False)
        job = from_recording(raw, plan, training)
        save(folder / f"{i}.json", bench.reference(job, params))
        save(folder / f"{i}-shifted.json", bench.reference(bench.shifted(job), params))
        trials.append(dict(participant=i, raw=raw.name, plan="split.json", training_wav=training.name,
                           training_sha256=bench.digest(training), stim_channel="STI 014", training_code=11,
                           held_out_code=21, evaluation="evaluation.json", result=f"{i}.json",
                           shifted_result=f"{i}-shifted.json"))
    study = folder / "study.json"
    save(study, dict(params=params, trials=trials))
    return study


class Benchmark(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.study = example(self.root)

    def test_support_scores_and_controls(self):
        report = bench.benchmark(self.study, None, 100, 349)
        self.assertEqual(report["cohort"]["participants"], 2)
        self.assertFalse(report["reviewed"] or report["intelligibility_verified"])
        self.assertNotIn("neural_audio", json.dumps(report))
        self.assertNotIn("held.wav", json.dumps(report))
        expected = wavfile.read(self.root / "held.wav")[1][375:7875] / 32768.
        for trial in report["trials"]:
            self.assertEqual((trial["begin"], trial["end"]), (1203, 1263))
            self.assertEqual(trial["reference_interval"], [375, 7875])
            self.assertEqual(trial["training_sensor_interval"], [1102, 1164])
            self.assertEqual(trial["held_out_sensor_interval"], [1202, 1264])
            pcm = wavfile.read(self.root / "held.wav")[1][375:7875]
            self.assertEqual(trial["scored_pcm_sha256"], hashlib.sha256(pcm.astype("<i2")).hexdigest())
            with mne.io.read_raw_fif(self.root / f"{trial['participant']}_raw.fif", verbose=False) as raw:
                samples = raw.get_data(picks=["Cz", "Pz"], start=112, stop=174).astype("<f8")
                self.assertEqual(trial["held_out_support_sha256"], hashlib.sha256(samples).hexdigest())
            self.assertEqual(trial["sensor_shift_samples"], 32)
            scores = trial["scores"]
            result = bench.load(self.root / f"{trial['participant']}.json")
            self.assertAlmostEqual(scores["neural"]["rmse"], np.sqrt(np.mean((expected - result["neural_audio"])**2)))
            for key in ("prior", "shifted"):
                self.assertGreater(scores[key + "_minus_neural"]["spectral_convergence"], 0)

    def test_no_targets_reach_inference(self):
        def inference(program, job, params, command):
            self.assertEqual(set(job["held_out"]), {"begin", "channels", "data", "utterance"})
            self.assertEqual(command, "analyze.decode.speech_envelope")
            return bench.reference(job, params)

        with patch.object(bench, "run", side_effect=inference) as mocked:
            bench.benchmark(self.study, "native", 100, 349)
        self.assertEqual(mocked.call_count, 4)
        aligned, shifted = [np.asarray(c.args[1]["held_out"]["data"]) for c in mocked.call_args_list[:2]]
        np.testing.assert_array_equal(aligned[:, :32], shifted[:, 32:])
        np.testing.assert_array_equal(aligned[:, 32:], shifted[:, :32])

    def test_all_predictions_verified_before_any_reference(self):
        path = self.root / "1-shifted.json"
        result = bench.load(path)
        result["neural_audio"][0] += .01
        save(path, result)
        (self.root / "evaluation.json").unlink()
        with self.assertRaisesRegex(AssertionError, "neural_audio"):
            bench.benchmark(self.study, None, 100, 349)

    def test_reference_provenance(self):
        path = self.root / "evaluation.json"
        original = bench.load(path)
        rate, pcm = wavfile.read(self.root / "calibration.wav")
        copy = self.root / "copy.wav"
        wavfile.write(copy, rate, (pcm / 32768.).astype(np.float32))
        for reason, changes in (("SHA-256", dict(sha256="0"*64)),
                                ("drift", dict(anchors=[[1200, 0], [1232, 4001], [1264, 8000]])),
                                ("utterance", dict(utterance=8)), ("source", dict(source_audio=1)),
                                ("reuses", dict(wav=copy.name, sha256=bench.digest(copy)))):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                save(path, dict(original, **changes))
                bench.benchmark(self.study, None, 100, 349)

    def test_scored_audio_reuse_with_new_padding_and_clock_offset(self):
        path = self.root / "evaluation.json"
        original = bench.load(path)
        rate, calibration = wavfile.read(self.root / "calibration.wav")
        _, pcm = wavfile.read(self.root / "held.wav")
        # Score samples [375, 7875), copied from a different offset and rewrapped as float WAV.
        pcm[375:7875] = calibration[91:7591]
        copied = self.root / "copy.wav"
        wavfile.write(copied, rate, (pcm / 32768.).astype(np.float32))
        save(path, dict(original, wav=copied.name, sha256=bench.digest(copied)))
        with self.assertRaisesRegex(ValueError, "Scored held-out PCM reuses"):
            bench.benchmark(self.study, None, 100, 349)

    def test_only_exact_sample_boundaries_count(self):
        clip = np.arange(512, dtype="<i2").tobytes()
        self.assertFalse(bench.contains_clip(b"x" + clip + b"y", clip))
        self.assertTrue(bench.contains_clip(b"x" + clip + b"y" + clip, clip))
        self.assertTrue(bench.contains_clip(clip, clip))

    def test_sensor_overlap_despite_unique_unused_samples(self):
        path = self.root / "1_raw.fif"
        raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
        with mne.io.read_raw_fif(self.root / "0_raw.fif", verbose=False) as first:
            # Warmup leaves samples 110 and 111 unused. Raw file, training data and padding differ.
            raw[:2, 112:174] = first.get_data(picks=[0, 1], start=112, stop=174)
        raw.save(path, fmt="double", overwrite=True, verbose=False)
        with self.assertRaisesRegex(ValueError, "Repeated sensor"):
            bench.benchmark(self.study, None, 100, 349)

    def test_split_integrity(self):
        spec = bench.load(self.study)
        first, second = spec["trials"]
        plan = bench.load(self.root / "split.json")
        save(self.root / "other.json", dict(plan, condition="overt"))
        save(self.root / "attempt.json", dict(plan, condition="attempted"))
        for reason, changes in (("SHA-256", dict(training_sha256="0"*64)),
                                ("onset", dict(held_out_code=1)),
                                ("participants", dict(raw=first["raw"])),
                                ("Overlapping", dict(raw=first["raw"], participant=0)),
                                ("condition", dict(plan="other.json")),
                                ("observed", dict(plan="attempt.json"))):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                save(self.study, dict(spec, trials=[first, dict(second, **changes)]))
                bench.benchmark(self.study, None, 100, 349)

    def test_sensor_overlap_despite_reordered_channels(self):
        with mne.io.read_raw_fif(self.root / "0_raw.fif", preload=True, verbose=False) as raw:
            raw.reorder_channels(["Pz", "Cz", "STI 014"])
            raw.save(self.root / "1_raw.fif", fmt="double", overwrite=True, verbose=False)
        with self.assertRaisesRegex(ValueError, "Repeated sensor"):
            bench.benchmark(self.study, None, 100, 349)


class Summary(unittest.TestCase):
    def test_paired_participant_bootstrap(self):
        trials = [dict(participant=i, scores=dict(neural=dict(rmse=x), prior_minus_neural=dict(rmse=2)))
                  for i, x in [(1, 0), (1, 2), (2, 5)]]
        report = bench.summarize(trials, 1000, 123)["scores"]
        self.assertEqual(report["neural"]["rmse"], dict(mean=3., participant_bootstrap_95=[1., 5.]))
        self.assertEqual(report["prior_minus_neural"]["rmse"]["participant_bootstrap_95"], [2., 2.])
        single = bench.summarize(trials[:2], 1000, 123)["scores"]
        self.assertIsNone(single["neural"]["rmse"]["participant_bootstrap_95"])


if __name__ == "__main__":
    unittest.main()
