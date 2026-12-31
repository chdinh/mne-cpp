# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Synthetic checks of paired EEG image retrieval, uncertainty and permutation controls."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.ml import benchmark_eeg_retrieval as bench


FIXTURE = Path(__file__).resolve().parents[2] / "src/tests/workflows/mne-analyze/eeg-retrieval-image.json"


class TestEEGRetrieval(unittest.TestCase):
    def test_matched_concept_split(self):
        data = bench.load(FIXTURE)
        image = bench.prepare(data, False)
        strict = bench.prepare(data, True)
        self.assertEqual(image["shared"], 2)
        self.assertEqual(strict["shared"], 0)
        np.testing.assert_array_equal(strict["candidates"], image["candidates"])
        np.testing.assert_array_equal(strict["image_ids"], image["image_ids"][2:])
        np.testing.assert_array_equal(strict["eeg"][strict["held_out"]], image["eeg"][image["held_out"]])
        self.assertEqual(len(strict["eeg"]), len(image["eeg"]) - 2)

    def test_training_prior_excludes_test_and_weights_repetitions(self):
        # Normalize training descriptors before averaging [e1, e2, e1]. Held-out labels
        # and EEG never enter the candidate cosines, even for an unobserved distractor.
        data = dict(image_ids=np.array([21, 20, 1, 2, 22]), candidates=np.array([20, 21, 22]),
                    features=np.array([[0., 1], [1., 0], [1., 0], [0., 3], [-1., 0]]),
                    trial_ids=np.array([1, 2, 1, 20, 20, 21]),
                    held_out=np.array([False] * 3 + [True] * 3))
        expected = np.array([2, 1, -2]) / np.sqrt(5.)
        np.testing.assert_allclose(bench.training_prior(data), expected, atol=1e-14, rtol=0)
        data["trial_ids"][3:] = [22, 21, 21]
        np.testing.assert_allclose(bench.training_prior(data), expected, atol=1e-14, rtol=0)
        data["trial_ids"][2] = 2
        np.testing.assert_allclose(bench.training_prior(data), np.array([1, 2, -1]) / np.sqrt(5.), atol=1e-14, rtol=0)
        data["features"][3] = [-1., 0]
        data["held_out"][2] = True
        data["trial_ids"][2] = 21
        self.assertIsNone(bench.training_prior(data))

    def test_training_prior_against_fixed_gallery(self):
        for strict, ranks in ((False, [3, 4, 6, 5, 2, 1]), (True, [1, 2, 6, 5, 4, 3])):
            data = bench.prepare(bench.load(FIXTURE), strict)
            prior = bench.training_prior(data)
            np.testing.assert_array_equal(bench.rank_table(prior[None, :], data["candidates"])[0], ranks)
            # Even a constant gallery ranking has nonuniform accuracy over the nine queries.
            targets = np.searchsorted(data["candidates"], data["trial_ids"][data["held_out"]])
            estimate = bench.measures(np.asarray(ranks)[targets])
            self.assertAlmostEqual(estimate[0], (3 if strict else 2) / 9)
            self.assertAlmostEqual(estimate[1], 8 / 9)

    def test_descriptor_scale_invariance(self):
        data = bench.prepare(bench.load(FIXTURE), True)
        magnitudes = np.where(np.arange(len(data["features"])) % 2, 1e-250, 1e250)
        scaled = dict(data, features=data["features"] * magnitudes[:, None])
        np.testing.assert_allclose(bench.training_prior(data), bench.training_prior(scaled), atol=1e-14, rtol=0)
        for (original, ids), (scores, matched) in zip(bench.reference(data), bench.reference(scaled), strict=True):
            np.testing.assert_array_equal(ids, matched)
            np.testing.assert_allclose(original, scores, atol=1e-14, rtol=0)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            bench.unit_rows(np.zeros((1, 3)))

    def test_paired_prior_uncertainty(self):
        ranks = np.array([1, 3, 1, 3, 2, 5])
        labels = np.array([7, 9, 7, 9, 8, 11])
        self.assertEqual(bench.cluster_interval(ranks, labels, 200, 19, baseline=ranks),
                         [[0., 0.], [0., 0.], [0., 0.]])
        metrics = (np.array([.25, 1, 2]), np.ones((100, 3)))
        first = {split: {m + suffix: metrics for m in bench.MODES for suffix in ("", "_prior", "_minus_prior")}
                 for split in bench.SPLITS}
        second = {split: dict(values) for split, values in first.items()}
        for name in ("single_prior", "single_minus_prior", "averaged_prior", "averaged_minus_prior"):
            del second["concept"][name]
        summary = bench.cohort_summary([first, second], 100, 11)
        self.assertIsNone(summary["concept"]["single_minus_prior"])
        self.assertEqual(summary["image"]["single_minus_prior"]["top1"]["estimate"], .25)
        self.assertNotIn("single_minus_prior", summary["concept_minus_image_95"])

    def test_npz_roundtrip_and_input_rejection(self):
        data = bench.load(FIXTURE)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "subject.npz"
            np.savez(path, **data)
            loaded = bench.load(path)
            for key in bench.KEYS:
                np.testing.assert_array_equal(loaded[key], data[key])
            for key, invalid in (("unit", "uV"), ("trial_ids", data["trial_ids"] * 0),
                                 ("begin", data["begin"] * 0), ("channels", ["O1", "O1"]),
                                 ("features", np.array([None], dtype=object)), ("first_lag", 1001)):
                with self.subTest(key=key):
                    np.savez(path, **{**data, key: invalid})
                    with self.assertRaises(ValueError):
                        bench.load(path)

    def test_relabelled_epoch_across_participants(self):
        data = bench.load(FIXTURE)
        held = np.flatnonzero(data["held_out"])
        second = dict(data, participant=2, eeg=data["eeg"] * .73)
        second["eeg"][held[-1]] = data["eeg"][held[0]]
        self.assertEqual(second["eeg"][held[-1], 0, 1], 0)
        second["eeg"][held[-1], 0, 1] = -0.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "subject.npz"
            np.savez(path, **second)
            with patch.object(bench, "native", return_value={}) as native, patch.object(bench, "compare"):
                with self.assertRaisesRegex(ValueError, "Repeated sensor trial"):
                    bench.benchmark(FIXTURE, [FIXTURE, path], 3, 42)
                self.assertEqual(native.call_count, 2)  # both splits for the first person only

    def test_trial_order_and_flat_traces(self):
        seen = set()
        flat = np.zeros((2, 4))
        trial = np.array([[-0., 1., 2., 3.], [1., -1., 0., 1.]])
        hashes = bench.check_sensor_trials(["Oz", "Cz"], [flat, trial, trial], seen)
        self.assertEqual(hashes[1], hashes[2])
        self.assertTrue(np.signbit(trial[0, 0]))
        bench.check_sensor_trials(["Oz", "Cz"], [flat, -trial], seen)
        with self.assertRaisesRegex(ValueError, "Repeated sensor trial"):
            bench.check_sensor_trials(["Cz", "Oz"], [trial[::-1]], seen)

    def test_rank_ties_and_repeated_queries(self):
        table = bench.rank_table(np.zeros((3, 3)), np.array([77, 9, 15]))
        np.testing.assert_array_equal(table, [[3, 1, 2]] * 3)
        targets = np.array([0, 0, 0])
        null = bench.permutation_control(table, targets, 200, 17)
        # Repeated queries share a single shuffled label, never a fractional hit rate.
        self.assertEqual(set(null[:, 0]), {0.0, 1.0})
        np.testing.assert_array_equal(null, bench.permutation_control(table, targets, 200, 17))
        summary = bench.summarize(np.array([1.0, 1.0, 1.0]), None, null)
        self.assertEqual(summary["top1"]["permutation_p"], (1 + sum(null[:, 0])) / 201)
        self.assertEqual(summary["median_rank"]["permutation_p"], summary["top1"]["permutation_p"])

    def test_image_cluster_interval(self):
        # Nearly all individual trials score perfectly, but the two image identities disagree.
        labels = np.array([7] * 100 + [8])
        ranks = np.array([1] * 100 + [6])
        intervals = bench.cluster_interval(ranks, labels, 200, 31)
        self.assertEqual(intervals, [[0.0, 1.0], [0.0, 1.0], [1.0, 6.0]])
        self.assertIsNone(bench.cluster_interval(ranks[:-1], labels[:-1], 200, 31))

    def test_equal_participant_weights_and_paired_contrast(self):
        def person(value):
            return {split: {mode: (np.array([value - 0.25 * (split == "concept"), 1, 2]), np.ones((100, 3)))
                            for mode in bench.MODES} for split in bench.SPLITS}

        single = bench.cohort_summary([person(1.0)], 100, 13)
        self.assertIsNone(single["image"]["single"]["top1"]["bootstrap_95"])
        report = bench.cohort_summary([person(1.0), person(0.5)], 100, 13)
        self.assertEqual(report["image"]["single"]["top1"]["estimate"], 0.75)
        self.assertEqual(report["image"]["single"]["top1"]["bootstrap_95"], [0.5, 1.0])
        # Every participant has precisely the same contrast, despite very different raw scores.
        self.assertEqual(report["concept_minus_image_95"]["single"]["top1"], [-0.25, -0.25])
