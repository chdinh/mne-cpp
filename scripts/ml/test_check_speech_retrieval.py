# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Independent rank, lag support, transcript and source-cluster checks."""

import json
from pathlib import Path
import tempfile
import unittest

import mne
import numpy as np
from scipy.io import wavfile

from scripts.ml.check_speech_retrieval import EXAMPLE, from_recording, intervals, reference, verify


def example(folder):
    """Known +1 sample response to a calibration sequence and two distinct fixed clips."""
    rate, first = 100, 1020
    data = np.zeros((2, 200))
    rng = np.random.default_rng(413)
    gallery = []
    for i, size in enumerate((100, 10, 10)):
        code = 40 + i
        amplitude = rng.integers(10, 20000, size=size, dtype=np.int16)
        pcm = np.repeat(amplitude, 80) * rng.choice([-1, 1], size=size*80)
        path = folder / f"{i}.wav"
        wavfile.write(path, 8000, pcm.astype(np.int16))
        begin = 0 if i else 1030
        row = dict(code=code, speaker=i // 2, utterance=50+i, source_audio=60+i, wav=path.name,
                   anchors=[[begin, 0], [begin+size, size*80]])
        if i:
            gallery.append(row)
        else:
            training = dict(row, begin=1030, end=1130)
        for t in ((10,), (140, 160), (150,))[i]:
            data[1, t:t+2] = code
            data[0, t+1:t+size] = amplitude[:-1] * 1e-10
    raw = mne.io.RawArray(data, mne.create_info(["Cz", "STI 014"], rate, ["eeg", "stim"]),
                          first_samp=first, verbose=False)
    recording = folder / "test_raw.fif"
    raw.save(recording, fmt="double", verbose=False)
    plan = dict(listener=5, channels=["Cz"], stim_channel="STI 014", window_samples=10, max_drift_ppm=0, k=1,
                training=training, held_out=dict(begin=1160, end=1190), gallery=gallery,
                queries=[dict(begin=t, utterance=u) for t, u in [(1160, 51), (1170, 52), (1180, 51)]])
    return recording, plan


class SpeechRetrievalTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        self.spec = self.data["retrieval"]
        self.params = dict(first_lag=1, last_lag=1, warmup=1, ridge=2e-12)

    def test_cue_alignment_and_held_out_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            path, plan = example(folder)
            data = from_recording(path, plan, folder, self.params)
            result = reference(data, self.params)
            self.assertTrue(result["retrieval"]["same_listener"])
            self.assertEqual(result["retrieval"]["ranks"], [1, 1, 1])
            self.assertEqual(result["retrieval"]["retrieved_utterances"], [51, 52, 51])
            np.testing.assert_allclose(result["retrieval"]["target_correlations"], 1., rtol=0, atol=1e-14)
            plan["queries"][0]["begin"] += 1
            with self.assertRaisesRegex(ValueError, "onsets"):
                from_recording(path, plan, folder, self.params)
            plan["queries"][0]["begin"] -= 1
            plan["gallery"][1]["wav"] = plan["gallery"][0]["wav"]
            with self.assertRaisesRegex(ValueError, "reuse"):
                from_recording(path, plan, folder, self.params)

    def test_pinned_scenario(self):
        result = reference(self.data, self.params)
        steps = json.loads(EXAMPLE.with_name("offline-decoding.scenario.json").read_text(encoding="utf-8"))["steps"]
        step = next(s for s in steps if s["id"] == "retrieve-utterances")
        for check in step["expect"]:
            value = result
            for key in check["pointer"].split("/")[1:]:
                value = value[int(key)] if isinstance(value, list) else value[key]
            if "abs_tol" in check:
                self.assertAlmostEqual(value, check["equals"], delta=check["abs_tol"])
            else:
                self.assertEqual(value, check["equals"])

    def test_lag_context_is_local(self):
        result = reference(self.data, self.params)
        # With warmup 1 and lag +1, the first two sensor samples of each clip must never enter its score.
        row = self.data["held_out"]["data"][0]
        for offset in range(0, len(row), 6):
            row[offset:offset+2] = [1., -2.]
        changed = reference(self.data, self.params)
        self.assertNotEqual(changed["envelope"], result["envelope"])
        verify(changed["retrieval"], result["retrieval"])
        self.assertEqual(changed["transcript_errors"], result["transcript_errors"])

    def test_frozen_embeddings_against_envelope_and_transcripts(self):
        models = json.loads(EXAMPLE.with_name("speech-embedding-vectors.json").read_text(encoding="utf-8"))
        self.data["embeddings"] = models
        models["hierarchical"] = json.loads(json.dumps(models["contrastive"]))
        models["hierarchical"]["queries"][0]["vector"] = [3.e-250, 4.e-250]
        comparison = reference(self.data, self.params)
        for kind in models:
            scores = comparison["external_embeddings"][kind]
            self.assertEqual(scores["ranks"], [2, 2, 1, 3])
            self.assertEqual(scores["retrieved_utterances"], [21, None, 21, 20])
            np.testing.assert_allclose(scores["target_cosines"], [.6, 2**-.5, 1., -1.], rtol=0, atol=1e-14)
            self.assertEqual(scores["within_speaker"]["top1_minus_envelope"], -.5)
            self.assertEqual(scores["within_speaker"]["topK_minus_envelope"], .5)
            self.assertEqual(scores["cross_speaker"]["topK_minus_envelope"], -.5)
            self.assertEqual(scores["transcript_errors"]["within_speaker"]["wer"], 1.5)
            self.assertEqual(scores["transcript_errors"]["within_speaker"]["per"], 1.)
            self.assertNotIn('"vector":', json.dumps(scores))
            paired = intervals(dict(scores, manifest=self.spec), 500, 349, comparison["retrieval"])
            self.assertIsNone(paired["within_speaker"]["top1_minus_envelope_95"])
            self.assertEqual(paired["cross_speaker"]["top1_minus_envelope_95"], [-1., 1.])
            self.assertEqual(paired["cross_speaker"]["topK_minus_envelope_95"], [-1., 0.])
        self.assertEqual(comparison["retrieval"]["ranks"], [1, 3, 2, 1])

    def test_frozen_embeddings_require_matching_trials_and_model(self):
        path = EXAMPLE.with_name("speech-embedding-vectors.json")
        for field, change in (("model", dict(weights_sha256="wrong")), ("training", dict(source_audio=7)),
                              ("gallery", dict(utterance=21)), ("gallery", dict(source_audio=9)),
                              ("queries", dict(end=26005)), ("queries", dict(begin=26001)),
                              ("queries", dict(utterance=20)), ("queries", dict(vector=[0., 0.])),
                              ("queries", dict(vector=[np.nan, 1.])), ("queries", dict(vector=[0., 1., 2.]))):
            models = json.loads(path.read_text(encoding="utf-8"))
            row = models["contrastive"][field]
            (row[0] if isinstance(row, list) else row).update(change)
            self.data["embeddings"] = models
            with self.subTest(field=field, change=change), self.assertRaises(ValueError):
                reference(self.data, self.params)

    def test_tied_winner_and_missing_hypothesis(self):
        gallery = self.data["held_out"]["candidates"]
        gallery[1] = gallery[0]
        result = reference(self.data, self.params)
        self.assertEqual(result["retrieval"]["ranks"][0], 2)
        self.assertIsNone(result["retrieval"]["retrieved_utterances"][0])
        self.assertEqual(result["transcript_errors"]["retrieved"]["within_speaker"]["word_edits"], 2)

    def test_identity_chronology_and_clock(self):
        for key in ("utterance", "source_audio"):
            old = self.spec["training"][key]
            self.spec["training"][key] = self.spec["gallery"][1][key]
            with self.assertRaises(ValueError):
                reference(self.data, self.params)
            self.spec["training"][key] = old
        self.spec["queries"][1]["begin"] -= 1
        with self.assertRaises(ValueError):
            reference(self.data, self.params)
        self.spec["queries"][1]["begin"] += 1
        self.data["audio_clock"] = dict(training=[[25800, 0], [25805, 0.5]],
                                        held_out=[[26000, 0], [26012, 1.21], [26023, 2.3]])
        self.assertAlmostEqual(reference(self.data, self.params)["audio_clock"]["held_out"]["max_error_samples"], 0.1)
        self.data["audio_clock"]["held_out"][1][1] = 1.25
        with self.assertRaises(ValueError):
            reference(self.data, self.params)

    def test_source_bootstrap(self):
        result = reference(self.data, self.params)
        bounds = intervals(result["retrieval"], 500, 349)
        self.assertEqual(bounds["within_speaker"], dict(sources=1, top1_95=None, topK_95=None))
        self.assertEqual(bounds["cross_speaker"], dict(sources=2, top1_95=[0., 1.], topK_95=[1., 1.]))


if __name__ == "__main__":
    unittest.main()
