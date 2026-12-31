#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Independent feature identification, privacy of encoder inputs and paired control regressions."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

if __package__:
    from . import benchmark_image_embeddings as bench
    from .check_image_reconstruction import EXAMPLE
else:
    import benchmark_image_embeddings as bench
    from check_image_reconstruction import EXAMPLE


def example(folder):
    study = folder / "study.json"
    encoder = dict(name="luminance quantiles", revision="1", dimensions=4, weights_sha256=None,
                   preprocessing="Quantiles 0.1, 0.3, 0.7, 0.9 of the normalized luminance raster")
    people = [dict(input=str(EXAMPLE), reference=str(EXAMPLE.with_name("eeg-reconstruction-targets.json")))]
    study.write_bytes(bench.encode(dict(encoder=encoder, participants=people, k=5)))
    return study


def encode(packet):
    """Independent nonlinear image descriptors with reversed export order and no trial or arm labels."""
    with np.load(packet / "pixels.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"pixels", "sha256", "encoder", "batch"}:
            raise AssertionError("Unexpected packet metadata")
        pixels = archive["pixels"]
        vectors = np.quantile(pixels, [.1, .3, .7, .9], axis=(1, 2)).T
        return dict(sha256=archive["sha256"][::-1], features=vectors[::-1],
                    encoder=archive["encoder"], batch=archive["batch"])


class Embeddings(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.study = example(self.root)
        self.packet = self.root / "private"
        self.path = self.root / "vectors.npz"
        with patch.object(bench, "run", side_effect=lambda _, doc, *args: bench.reference(doc)):
            bench.prepare(self.study, self.packet, "native")
        self.vectors = encode(self.packet)

    def evaluate(self, **changes):
        np.savez(self.path, **dict(self.vectors, **changes))
        return bench.score(self.study, self.packet, self.path, 200, 21)

    def test_complete_label_free_packet_and_all_control_scores(self):
        result = self.evaluate()
        self.assertFalse(result["reviewed"] or result["encoder_independence_verified"])
        self.assertEqual(result["candidate_count"], 6)
        vectors = dict(zip(self.vectors["sha256"], self.vectors["features"], strict=True))
        self.assertEqual(len(vectors), len(self.vectors["features"]))
        ids = sorted(result["gallery"])
        gallery = np.stack([vectors[result["gallery"][key]["sha256"]] for key in ids])
        trials = result["participants"][0]["trials"]
        self.assertEqual(len(trials), 9)
        for trial in trials:
            donor = trials[trial["shuffled_trial"]]
            self.assertNotEqual(donor["image"], trial["image"])
            self.assertEqual(trial["shuffled"]["pixels_sha256"], donor["neural"]["pixels_sha256"])
            self.assertEqual(trial["prior"]["pixels_sha256"], trials[0]["prior"]["pixels_sha256"])
            for arm in bench.ARMS:
                row = trial[arm]
                feat = vectors[row["pixels_sha256"]]
                distance = cdist(feat[None, :], gallery, metric="cosine")[0]
                target = distance[ids.index(trial["image"])]
                self.assertAlmostEqual(row["target_cosine"], 1 - target)
                rank = 1 + np.count_nonzero(distance < target - 1e-12)
                self.assertEqual(row["top1"], float(rank == 1))
                self.assertEqual(row["topK"], float(rank <= 5))
                self.assertAlmostEqual(row["pairwise"], (6 - rank) / 5)
        self.assertIsNone(result["cohort"]["neural"]["pairwise"]["participant_bootstrap_95"])

    def test_ties_and_reordered_rows(self):
        result = self.evaluate(features=np.ones_like(self.vectors["features"]))
        for arm in bench.ARMS:
            for metric, chance in result["chance"].items():
                self.assertAlmostEqual(result["cohort"][arm][metric]["mean"], chance)
        tied = bench.identify(np.array([1., .8, .8, .8, .6]), 2, 2)
        self.assertEqual(tied, dict(target_cosine=.8, top1=0., topK=1/3, pairwise=.5))
        self.assertEqual(self.evaluate()["cohort"], self.evaluate(
            sha256=self.vectors["sha256"][::-1], features=self.vectors["features"][::-1])["cohort"])

    def test_incomplete_nonfinite_mislabelled_or_stale_vectors(self):
        repeated = self.vectors["sha256"].copy()
        repeated[0] = repeated[1]
        model = bench.load(self.study)["encoder"]
        model["revision"] = "2"
        for changes in (dict(sha256=repeated), dict(sha256=repeated[1:]), dict(batch="other"),
                        dict(encoder=json.dumps(model)), dict(features=self.vectors["features"][:, :2])):
            with self.assertRaises(ValueError):
                self.evaluate(**changes)
        for invalid in (np.nan, np.inf, 0.):
            features = self.vectors["features"].copy()
            features[-1, :] = invalid
            with self.assertRaises(ValueError):
                self.evaluate(features=features)

    def test_native_response_rechecked_before_scoring(self):
        path = self.packet / "native-0.json"
        result = bench.load(path)
        result["trials"][-1]["neural"][3] += .01
        path.write_bytes(bench.encode(result))
        with self.assertRaises(AssertionError):
            self.evaluate()

    def test_prevent_target_and_training_reuse(self):
        spec = bench.load(self.study)
        row = spec["participants"][0]
        targets = bench.load(Path(row["reference"]))
        training = bench.load(EXAMPLE)["images"][0]
        targets["images"][0]["pixels"] = training["pixels"]
        (self.root / "targets.json").write_bytes(bench.encode(targets))
        row["reference"] = "targets.json"
        self.study.write_bytes(bench.encode(spec))
        with self.assertRaisesRegex(ValueError, "calibration"):
            self.evaluate()

    def test_duplicate_participant_under_new_label_precedes_held_out_access(self):
        spec = bench.load(self.study)
        duplicate = bench.load(EXAMPLE)
        duplicate["participant"] += 1
        duplicate["trials"].reverse()
        duplicate["channels"].reverse()
        for row in duplicate["trials"]:
            row["data"].reverse()
        (self.root / "renamed.json").write_bytes(bench.encode(duplicate))
        spec["participants"][0]["reference"] = "missing.json"
        spec["participants"].append(dict(input="renamed.json", reference="other.json"))
        self.study.write_bytes(bench.encode(spec))
        with self.assertRaisesRegex(ValueError, "sensor"):
            self.evaluate()

    def test_partial_reuse_despite_one_distinct_trial(self):
        spec = bench.load(self.study)
        second = bench.load(EXAMPLE)
        second["participant"] += 1
        second["trials"][-1]["data"][0][0] += 1e-6
        (self.root / "second.json").write_bytes(bench.encode(second))
        spec["participants"].append(dict(input="second.json", reference="other.json"))
        self.study.write_bytes(bench.encode(spec))
        with self.assertRaisesRegex(ValueError, "Repeated sensor trial"):
            self.evaluate()

    def test_two_people_with_common_gallery_but_distinct_recordings(self):
        spec = bench.load(self.study)
        second = bench.load(EXAMPLE)
        second["participant"] += 1
        for row in second["trials"]:
            row["data"][0][0] += 1.7e-7
        (self.root / "second.json").write_bytes(bench.encode(second))
        ref = bench.load(Path(spec["participants"][0]["reference"]))
        ref["participant"] = second["participant"]
        ref["images"].reverse()
        target = self.root / "second-targets.json"
        target.write_bytes(bench.encode(ref))
        spec["participants"].append(dict(input="second.json", reference=target.name))
        self.study.write_bytes(bench.encode(spec))
        self.packet = self.root / "both"
        with patch.object(bench, "run", side_effect=lambda _, doc, *args: bench.reference(doc)):
            bench.prepare(self.study, self.packet, "native")
        self.vectors = encode(self.packet)
        result = self.evaluate()
        self.assertEqual(len(result["participants"]), 2)
        for arm in bench.ARMS:
            for metric in bench.METRICS:
                expected = [p["identity_means"][arm][metric] for p in result["participants"]]
                self.assertAlmostEqual(result["cohort"][arm][metric]["mean"], np.mean(expected))
                np.testing.assert_allclose(result["cohort"][arm][metric]["participant_bootstrap_95"],
                                           sorted(expected))
        ref["images"][0]["pixels"][0] += .001
        target.write_bytes(bench.encode(ref))
        with self.assertRaisesRegex(ValueError, "same held-out"):
            self.evaluate()

    def test_balanced_repetitions_and_paired_participant_uncertainty(self):
        def row(image, value):
            return dict(image=image, **{a: dict.fromkeys(bench.METRICS, value - .1*(a != "neural"))
                                        for a in bench.ARMS})
        people = [dict(trials=[row(10, .2), row(10, .2), row(11, .6)]), dict(trials=[row(10, .8)])]
        result = bench.summarize(people, 500, 349)
        self.assertAlmostEqual(result["neural"]["top1"]["mean"], .6)
        np.testing.assert_allclose(result["neural"]["top1"]["participant_bootstrap_95"], [.4, .8])
        np.testing.assert_allclose(result["neural_minus_prior"]["top1"]["participant_bootstrap_95"], [.1, .1])


if __name__ == "__main__":
    unittest.main()
