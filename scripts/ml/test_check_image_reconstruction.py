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
    from .check_image_reconstruction import EXAMPLE, donors, evaluate, forbidden, reference, review_material, verify
else:
    from check_image_reconstruction import EXAMPLE, donors, evaluate, forbidden, reference, review_material, verify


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
