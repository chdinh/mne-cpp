# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Independent rank, lag support, transcript and source-cluster checks."""

import json
import unittest

from scripts.ml.check_speech_retrieval import EXAMPLE, intervals, reference, verify


class SpeechRetrievalTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        self.spec = self.data["retrieval"]
        self.params = dict(first_lag=1, last_lag=1, warmup=1, ridge=2e-12)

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
