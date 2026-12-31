# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Synthetic FIFF and WAV tests for independent speech-clock verification."""

import base64
import json
from pathlib import Path
import tempfile
import unittest

import mne
import numpy as np
from scipy.io import wavfile

if __package__:
    from .check_speech_pcm import align, forbidden, from_recording, load_source, reference, sensor_blocks, synthetic, verify
else:
    from check_speech_pcm import align, forbidden, from_recording, load_source, reference, sensor_blocks, synthetic, verify


class SpeechAudioTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.args = synthetic(self.root)
        self.plan = self.args[1]
        self.data = from_recording(*self.args)
        self.params = dict(first_lag=-1, last_lag=3, warmup=2, ridge=2e-12)

    def test_fractional_frames(self):
        samples = np.asarray([32767, -32768, 0, 16384, -16384, 0, 32767], dtype="<i2")
        src = dict(source_audio=1, sfreq=1000, pcm16_le=base64.b64encode(samples.tobytes()).decode("ascii"),
                   anchors=[[1200, 1], [1202, 6]])
        rms, clock = align(src, dict(begin=1200, data=[[0, 0]]), 400, 0)
        np.testing.assert_allclose(rms**2, [0.45, 0.15], rtol=0, atol=1e-14)
        self.assertEqual(clock["drift_ppm"], 0)

    def test_original_support_and_controls(self):
        result = reference(self.data, self.params)
        self.assertEqual((result["begin"], result["end"]), (1703, 2097))
        self.assertEqual(result["training_end"], 1600)
        self.assertAlmostEqual(result["audio_sources"][0]["drift_ppm"], 125)
        self.assertAlmostEqual(result["audio_sources"][0]["max_abs_drift_ppm"], 500)
        self.assertAlmostEqual(result["training_rms_mean"], 0.3106301962932606, places=12)
        self.assertAlmostEqual(result["envelope"][0], -0.013684634795558738, places=12)
        self.assertAlmostEqual(result["envelope"][-1], 0.25699612563914215, places=12)
        first, second = result["attention"]
        self.assertEqual(first["windows"], [4, 4])
        self.assertEqual(second["windows"], [2, 2])
        self.assertEqual(first["balanced_accuracy"], 1.)
        self.assertAlmostEqual(first["attended_r"], 0.9930759455012603, places=12)
        self.assertAlmostEqual(first["ignored_r"], -0.014220717029693707, places=12)
        self.assertAlmostEqual(first["shuffled_r"], -0.03185741075073177, places=12)
        self.assertEqual(second["scored_samples"], 94)
        verify(json.loads(json.dumps(result)), result)

    def test_warmup_and_test_audio_cannot_influence_fit(self):
        result = reference(self.data, self.params)
        for block in ("training", "held_out"):
            self.data[block]["data"][0][:2] = [1, -1]
        verify(reference(self.data, self.params), result)
        self.data["held_out"]["candidates"].reverse()
        changed = reference(self.data, self.params)
        self.assertEqual(changed["envelope"], result["envelope"])
        self.assertEqual(changed["attention"][0]["balanced_accuracy"], 0)
        for name, broken in forbidden(self.data):
            with self.subTest(case=name), self.assertRaises(ValueError):
                reference(broken, self.params)

    def test_gaps_channels_and_wav_format(self):
        raw = mne.io.read_raw_fif(self.args[0], preload=True, verbose=False)
        path = self.root / "annotated_raw.fif"
        raw.set_annotations(mne.Annotations([5.4], [0.], ["EDGE boundary"]))
        raw.save(path, fmt="double", verbose=False)
        with self.assertRaisesRegex(ValueError, "EDGE"):
            sensor_blocks(path, self.plan)
        self.plan["channels"] = ["Pz", "Pz"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            sensor_blocks(self.args[0], self.plan)
        stereo = self.root / "stereo.wav"
        wavfile.write(stereo, 8000, np.zeros((10, 2), dtype=np.int16))
        with self.assertRaisesRegex(ValueError, "mono PCM16"):
            load_source(self.plan["training"]["audio"], stereo)


if __name__ == "__main__":
    unittest.main()
