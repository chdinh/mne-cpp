# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Synthetic blinded packet, counterbalancing and exact word error checks."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile

if __package__:
    from .score_speech_listening import ARMS, edits, export_pair, load, prepare, save, score, words
else:
    from score_speech_listening import ARMS, edits, export_pair, load, prepare, save, score, words


class ListeningTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.study = self.root / "study.json"
        self.output = self.root / "packets"
        self.references = self.root / "references.json"
        save(self.references, {"1": "an example", "2": "two words", "3": "a phrase"})
        self.trials = []
        for i in range(1, 4):
            pair = f"example-{i}"
            export_pair(self.root / pair, dict(condition="perceived", modality="eeg", unit="V",
                        training_utterance=10, held_out_utterance=i, audio_begin=400, audio_end=900, audio_sfreq=8000,
                        neural_audio=np.full(500, i), prior_audio=np.full(500, -i)))
            self.trials.append(dict(participant=1 if i < 3 else 2, pair=pair))
        save(self.study, dict(listeners=[11, 12, 13, 14], trials=self.trials))

    def test_blind_assignment_and_scoring(self):
        prepare(self.study, self.output, 471)
        key = load(self.output / "private-key.json")
        self.assertAlmostEqual(key["gain"], 1/3)
        labels = load(self.references)
        counts = {i: [0, 0] for i in range(1, 4)}
        for packet in key["packets"]:
            folder = self.output / packet["packet"]
            answer_file = folder / "answers.json"
            answers = load(answer_file)
            self.assertEqual(set(answers), {"packet", "answers"})
            self.assertEqual(set(p.name for p in folder.iterdir()), {"0001.wav", "0002.wav", "0003.wav", "answers.json"})
            self.assertTrue(all(v is None for v in answers["answers"].values()))
            self.assertEqual({item["arm"] for item in packet["items"].values()}, set(ARMS))
            self.assertEqual({item["utterance"] for item in packet["items"].values()}, {1, 2, 3})
            for name, item in packet["items"].items():
                i = item["utterance"]
                arm = ARMS.index(item["arm"])
                counts[i][arm] += 1
                rate, audio = wavfile.read(folder / name)
                self.assertEqual(rate, 8000)
                np.testing.assert_allclose(audio, np.full(500, (1 - 2*arm)*i/3), rtol=0, atol=1e-15)
                answer = labels[str(i)].upper() + "!" if arm == 0 else ""
                answers["answers"][name] = "one phrase" if arm == 0 and i == 3 else answer
            answer_file.write_text(json.dumps(answers), encoding="utf-8")
        self.assertEqual(list(counts.values()), [[2, 2]] * 3)
        result = score(self.output, self.references)
        self.assertEqual(result["mean_wer"], dict(neural_audio=0.25, prior_audio=1.0))
        self.assertEqual(result["mean_improvement"], 0.75)
        self.assertEqual(result["participant_bootstrap_95"], [0.5, 1.0])
        self.assertEqual(result["listener_pair_bootstrap_95"], [0.75, 0.75])
        self.assertEqual(result["participant_listener_bootstrap_95"], [0.5, 1.0])
        self.assertEqual(sum(r["abstained"] for r in result["responses"]), 6)
        self.assertFalse(result["intelligibility_verified"])

    def test_listener_pair_and_crossed_uncertainty(self):
        prepare(self.study, self.output, 471)
        path = self.output / "private-key.json"
        key = load(path)
        # Participant 1 contributes four words, split over two utterances.
        # Pair 1 correctly identifies one neural and three prior words. Pair 2 reverses this.
        # Participant 2 always abstains. The pair-by-participant effects are [-.5, 0], [.5, 0].
        labels = {"1": "one", "2": "two three four", "3": "abstain"}
        self.references.write_text(json.dumps(labels), encoding="utf-8")
        for position, packet in enumerate(key["packets"]):
            answer_file = self.output / packet["packet"] / "answers.json"
            answers = load(answer_file)
            for name, item in packet["items"].items():
                utterance = item["utterance"]
                arm = ARMS.index(item["arm"])
                correct = utterance < 3 and arm == (utterance - 1 + position // 2) % 2
                answers["answers"][name] = labels[str(utterance)] if correct else ""
            answer_file.write_text(json.dumps(answers), encoding="utf-8")
        key["packets"][1], key["packets"][2] = key["packets"][2], key["packets"][1]
        path.write_text(json.dumps(key), encoding="utf-8")
        result = score(self.output, self.references)
        self.assertEqual(result["participant_bootstrap_95"], [0., 0.])
        self.assertEqual(result["listener_pair_bootstrap_95"], [-.25, .25])
        self.assertEqual(result["participant_listener_bootstrap_95"], [-.5, .5])

    def test_one_pair_does_not_estimate_panel_uncertainty(self):
        self.study.write_text(json.dumps(dict(listeners=[11, 12], trials=self.trials)), encoding="utf-8")
        prepare(self.study, self.output, 471)
        for packet in load(self.output / "private-key.json")["packets"]:
            path = self.output / packet["packet"] / "answers.json"
            answers = load(path)
            answers["answers"] = dict.fromkeys(answers["answers"], "")
            path.write_text(json.dumps(answers), encoding="utf-8")
        result = score(self.output, self.references)
        self.assertEqual(result["participant_bootstrap_95"], [0., 0.])
        self.assertIsNone(result["listener_pair_bootstrap_95"])
        self.assertIsNone(result["participant_listener_bootstrap_95"])

    def test_modified_assignment_and_panel_identity(self):
        prepare(self.study, self.output, 471)
        path = self.output / "private-key.json"
        key = load(path)
        item = key["packets"][0]["items"]["0001.wav"]
        item["arm"] = ARMS[1 - ARMS.index(item["arm"])]
        path.write_text(json.dumps(key), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "randomization"):
            score(self.output, self.references)
        key["packets"][1]["listener"] = key["packets"][0]["listener"]
        path.write_text(json.dumps(key), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "independent listener"):
            score(self.output, self.references)

    def test_missing_and_changed_stimuli(self):
        prepare(self.study, self.output, 13)
        with self.assertRaisesRegex(ValueError, "Complete"):
            score(self.output, self.references)
        packet = load(self.output / "private-key.json")["packets"][0]["packet"]
        (self.output / packet / "0001.wav").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "changed"):
            score(self.output, self.references)
        (self.root / "example-2" / "neural_audio.wav").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "differs"):
            prepare(self.study, self.root / "another", 13)

    def test_reject_mixed_strata_and_repeated_utterances(self):
        path = self.root / "example-1" / "pair.json"
        data = load(path)
        for override in (dict(modality="seeg"), dict(condition="overt"), dict(held_out_utterance=2),
                         dict(training_utterance=3)):
            path.write_text(json.dumps(dict(data, **override)), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare(self.study, self.output, 13)

    def test_duplicate_reference(self):
        prepare(self.study, self.output, 471)
        self.references.write_text('{"1":"a","2":"b","3":"c","1":"d"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            score(self.output, self.references)

    def test_word_edits(self):
        self.assertEqual(words("ＦＯＯ,  bar!"), ["foo", "bar"])
        self.assertEqual(edits(["abc"], []), 1)
        self.assertEqual(edits(["a"], ["b", "c", "d"]), 3)
        self.assertEqual(edits(words("a b c d"), words("a c d e")), 2)


if __name__ == "__main__":
    unittest.main()
