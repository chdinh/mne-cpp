# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Synthetic FIFF and independent presentation-log validation for the local retrieval benchmark."""

import json
from pathlib import Path
import tempfile
import unittest

import mne
import numpy as np

from scripts.ml import benchmark_eeg_retrieval as bench
from scripts.ml.test_benchmark_eeg_retrieval import FIXTURE


def save(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")


def example(folder):
    """Embed the pinned epochs in reversed channel order, with unrelated triggers and a nonzero first sample."""
    data = bench.load(FIXTURE)
    images = []
    hashes = {}
    for image, concept in zip(data["image_ids"].tolist(), data["concept_ids"].tolist()):
        path = folder / f"{image}.bin"
        path.write_bytes(bytes((image, concept)))
        hashes[image] = bench.sha256(path)
        images.append(dict(id=image, concept=concept, file=path.name, code=image + 1,
                           held_out=image >= 10, sha256=hashes[image]))
    save(folder / "images.json", images)
    np.savez(folder / "descriptors.npz", features=data["features"][::-1], image_ids=data["image_ids"][::-1],
             source_sha256=np.array([hashes[i] for i in data["image_ids"][::-1]]))
    first = 970
    traces = np.zeros((3, 1700))
    traces[2, 4] = 100
    log = []
    for row, image, begin in zip(data["eeg"], data["trial_ids"].tolist(), data["begin"].tolist()):
        onset = begin - data["first_lag"]
        traces[:2, begin - first:begin - first + 2] = row[::-1]
        traces[2, onset - first] = image + 1
        log.append(dict(sample=onset, image=image, sha256=hashes[image]))
    save(folder / "presentations.json", log)
    info = mne.create_info(["O2", "O1", "STI 014"], 100, ["eeg", "eeg", "stim"])
    raw = mne.io.RawArray(traces, info, first_samp=first, verbose=False)
    raw.save(folder / "participant_raw.fif", fmt="double", verbose=False)
    plan = folder / "plan.json"
    save(plan, dict(schema="mne-cpp/eeg-image-recording-1", participant=1, raw="participant_raw.fif",
                    sfreq=100, channels=["O1", "O2"], stim_channel="STI 014", ignore_codes=[100], ridge=2,
                    first_lag=8, samples=2, images="images.json", presentations="presentations.json",
                    descriptors="descriptors.npz"))
    return plan


class RecordingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.plan = example(self.root)

    def test_trial_and_descriptor_identity(self):
        data = bench.load(self.plan)
        original = bench.load(FIXTURE)
        for key in bench.KEYS:
            np.testing.assert_array_equal(data[key], original[key])
        json.dumps(data["provenance"], allow_nan=False)
        self.assertEqual(data["provenance"]["first_sample"], 970)
        self.assertEqual(data["provenance"]["onsets"], (original["begin"] - 8).tolist())
        self.assertTrue(data["provenance"]["unique_trigger_per_image"])
        self.assertEqual(data["provenance"]["raw_sha256"], [bench.sha256(self.root / "participant_raw.fif")])

    def test_held_out_independence(self):
        data = bench.load(self.plan)
        original = bench.held_out_fingerprint(data)
        held = data["held_out"]
        data["eeg"][~held] *= 2
        data["eeg"][held] = data["eeg"][held][::-1]
        self.assertEqual(bench.held_out_fingerprint(data), original)
        data["eeg"][held] *= 2
        self.assertNotEqual(bench.held_out_fingerprint(data), original)

    def test_wrong_onset_order_source_or_trigger(self):
        events = self.root / "presentations.json"
        log = json.loads(events.read_text(encoding="utf-8"))
        for row, reason in ((dict(log[0], sample=log[0]["sample"] + 1), "Trigger mismatch"),
                            (dict(log[0], image=1), "wrong source"),
                            (dict(log[0], **{k: log[1][k] for k in ("image", "sha256")}), "unpresented")):
            save(events, [row] + log[1:])
            with self.assertRaisesRegex(ValueError, reason):
                bench.load(self.plan)
        swapped = [dict(log[8], image=log[9]["image"], sha256=log[9]["sha256"]),
                   dict(log[9], image=log[8]["image"], sha256=log[8]["sha256"])]
        save(events, log[:8] + swapped + log[10:])
        with self.assertRaisesRegex(ValueError, "Trigger mismatch"):
            bench.load(self.plan)
        save(events, log[:-1])
        with self.assertRaisesRegex(ValueError, "Number of stimulus"):
            bench.load(self.plan)
        save(events, log)
        plan = json.loads(self.plan.read_text(encoding="utf-8"))
        for change in (dict(ignore_codes=[1]), dict(sfreq=128), dict(samples=101),
                       dict(channels=["O2", "STI 014"]), dict(first_lag=-50)):
            save(self.plan, dict(plan, **change))
            with self.assertRaises(ValueError):
                bench.load(self.plan)

    def test_alias_or_changed_descriptor(self):
        manifest = self.root / "images.json"
        images = json.loads(manifest.read_text(encoding="utf-8"))
        alias = dict(images[-1], file=images[0]["file"], sha256=images[0]["sha256"])
        save(manifest, images[:-1] + [alias])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            bench.load(self.plan)
        save(manifest, images)
        archive = self.root / "descriptors.npz"
        with np.load(archive) as npz:
            values = dict(npz)
        values["source_sha256"] = values["source_sha256"][::-1]
        np.savez(archive, **values)
        with self.assertRaisesRegex(ValueError, "Wrong descriptor"):
            bench.load(self.plan)
        (self.root / images[-1]["file"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "declared source"):
            bench.load(self.plan)

    def test_shared_trigger_is_not_identity_evidence(self):
        manifest = self.root / "images.json"
        images = json.loads(manifest.read_text(encoding="utf-8"))
        for image in images:
            image["code"] = 33
        save(manifest, images)
        path = self.root / "participant_raw.fif"
        raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
        stim = raw.get_data(picks=["STI 014"])
        stim[(stim > 0) & (stim != 100)] = 33
        raw["STI 014", :] = stim
        raw.save(path, fmt="double", overwrite=True, verbose=False)
        self.assertFalse(bench.load(self.plan)["provenance"]["unique_trigger_per_image"])

    def test_annotation_at_epoch_start(self):
        path = self.root / "participant_raw.fif"
        raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
        raw.set_annotations(mne.Annotations([0.3], [0.0], ["EDGE boundary"]))
        raw.save(path, fmt="double", overwrite=True, verbose=False)
        with self.assertRaisesRegex(ValueError, "EDGE"):
            bench.load(self.plan)


if __name__ == "__main__":
    unittest.main()
