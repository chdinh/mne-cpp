# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Synthetic oracles for image synthesis, split isolation and blind review export."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

if __package__:
    from .check_image_reconstruction import EXAMPLE, donors, evaluate, forbidden, reference, review_material, score_review, verify
else:
    from check_image_reconstruction import EXAMPLE, donors, evaluate, forbidden, reference, review_material, score_review, verify


class ImageReconstructionTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        self.targets = json.loads(EXAMPLE.with_name("eeg-reconstruction-targets.json").read_text(encoding="utf-8"))
        self.result = reference(self.data)

    def test_scenario(self):
        steps = json.loads(EXAMPLE.with_name("offline-decoding.scenario.json").read_text(encoding="utf-8"))["steps"]
        step = next(s for s in steps if s["id"] == "reconstruct-images")
        for check in step["expect"]:
            value = self.result
            for key in check["pointer"].split("/")[1:]:
                value = value[int(key)] if isinstance(value, list) else value[key]
            if "length" in check:
                self.assertEqual(len(value), check["length"])
            elif "abs_tol" in check:
                self.assertAlmostEqual(value, check["equals"], delta=check["abs_tol"])
            else:
                self.assertEqual(value, check["equals"])

    def test_no_target_leakage(self):
        for name, doc in forbidden(self.data):
            if name in ("shared_concept", "leaked"):
                with self.assertRaises(ValueError):
                    reference(doc)
        for t in self.data["trials"]:
            if t["held_out"]:
                t["image"] = {10: 11, 11: 10}.get(t["image"], t["image"])
        other = reference(self.data)
        self.assertEqual(self.result["prior"], other["prior"])
        for a, b in zip(self.result["trials"], other["trials"], strict=True):
            self.assertEqual(a["neural"], b["neural"])
        with self.assertRaises(ValueError):
            verify(other, self.result)

    def test_controls(self):
        rows = self.result["trials"]
        self.assertEqual(sorted(t["shuffled_trial"] for t in rows), list(range(len(rows))))
        for t in rows:
            self.assertNotEqual(t["image"], rows[t["shuffled_trial"]]["image"])
        with self.assertRaises(ValueError):
            donors([1, 1, 2])
        scores = evaluate(self.result, self.targets)
        self.assertEqual(scores["candidate_count"], 6)
        self.assertAlmostEqual(scores["trial_means"]["neural"]["rmse"], 0.06458809317361396)
        self.assertAlmostEqual(scores["trial_means"]["prior"]["rmse"], 0.09309602668502723)
        self.assertAlmostEqual(scores["trial_means"]["shuffled"]["rmse"], 0.08348068710371664)
        self.assertAlmostEqual(scores["trial_means"]["neural"]["gradient_top1"], 3/9)
        for image in self.targets["images"]:
            image["pixels"] = [0.2] * 48
        ties = evaluate(self.result, self.targets)
        self.assertAlmostEqual(ties["trial_means"]["neural"]["gradient_top1"], 1/6)
        self.targets["images"].pop()
        with self.assertRaises(ValueError):
            evaluate(self.result, self.targets)

    def test_blind_identification(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "review"
            review_material(self.result, directory, self.targets)
            packet = directory / "reviewer"
            self.assertEqual({p.name for p in packet.iterdir()}, {"blinded", "candidates", "choices.json", "README.txt"})
            form = json.loads((packet / "choices.json").read_text(encoding="utf-8"))
            private = json.loads((directory / "gallery-key.json").read_text(encoding="utf-8"))
            key = json.loads((directory / "private-key.json").read_text(encoding="utf-8"))
            self.assertEqual(set(form), {"batch", "choices"})

            def score(**changes):
                return score_review(self.result, self.targets, directory, {**form, **changes})

            with self.assertRaises(ValueError):
                score()
            for item, entry in zip(form["choices"], key, strict=True):
                self.assertEqual(item, {"file": entry["file"], "choice": None})
                item["choice"] = next(name for name, image in private["candidates"].items()
                                      if (image == entry["image"]) == (entry["mode"] == "neural"))
            choices = list(reversed(form["choices"]))
            scores = score(choices=choices)
            self.assertEqual(scores["accuracy"], dict(neural=1, prior=0, shuffled=0))
            self.assertEqual(scores["chance"], 1 / 6)
            self.assertFalse(scores["reviewed"])
            self.assertEqual(len(scores["trials"]), len(self.result["trials"]))
            for bad in (dict(batch="other"), dict(choices=choices[1:]), dict(choices=choices + choices[:1]),
                        dict(choices=[{**choices[0], "choice": "invalid"}, *choices[1:]])):
                with self.assertRaises(ValueError):
                    score(**bad)
            image = packet / "blinded" / choices[0]["file"]
            with Image.open(image) as preview:
                changed = np.asarray(preview).copy()
            changed[0, 0] ^= 1
            Image.fromarray(changed).save(image)
            with self.assertRaisesRegex(ValueError, "Pixels"):
                score()

    def test_blind_export(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "review"
            review_material(self.result, directory)
            key = json.loads((directory / "private-key.json").read_text(encoding="utf-8"))
            self.assertEqual(len(key), 3 * len(self.result["trials"]))
            self.assertEqual({r["file"] for r in key}, {p.name for p in (directory / "blinded").iterdir()})
            for row in key:
                with Image.open(directory / "blinded" / row["file"]) as image:
                    self.assertEqual(image.size, (8, 6))
                    self.assertEqual(image.mode, "L")
                    if row["mode"] == "prior":
                        np.testing.assert_array_equal(np.asarray(image).ravel(), np.rint(np.array(self.result["prior"]) * 255))
            with self.assertRaises(FileExistsError):
                review_material(self.result, directory)


if __name__ == "__main__":
    unittest.main()
