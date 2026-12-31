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
