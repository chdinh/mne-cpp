#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Verify EEG reconstructions, then optionally score independent targets or export blinded review material."""

import argparse
import copy
import json
from pathlib import Path
import random
import sys

import numpy as np
from scipy import fft, ndimage

if __package__:
    from .run_decoding import run
else:
    from run_decoding import run


EXAMPLE = Path(__file__).resolve().parents[2] / "src/tests/workflows/mne-analyze/eeg-image-reconstruction.json"
SEED = 20261231


def donors(ids):
    """Shuffle whole identity groups, then rotate trial order to avoid same-image pairs."""
    rng = np.random.RandomState(SEED)

    def shuffle(items):
        for n in range(len(items), 1, -1):
            while (draw := int(rng.randint(0, 2**32, dtype=np.uint32))) >= 2**32 // n * n:
                pass
            j = draw % n
            items[n - 1], items[j] = items[j], items[n - 1]

    groups = {}
    for i, image in enumerate(ids):
        groups.setdefault(image, []).append(i)
    order = list(groups)
    shuffle(order)
    permutation = []
    for image in order:
        shuffle(groups[image])
        permutation += groups[image]
    offset = max(map(len, groups.values()))
    if 2 * offset > len(ids):
        raise ValueError("Cannot shuffle without matching a repeated target")
    pairs = np.empty(len(ids), int)
    pairs[permutation] = np.roll(permutation, -offset)
    if np.any(np.asarray(ids)[pairs] == ids):
        raise AssertionError("Invalid same-image shuffle")
    return pairs.tolist()


def reference(doc):
    """Independent augmented least-squares fit and SciPy DCT synthesis using training pixels alone."""
    shape = doc["height"], doc["width"]
    bins = doc["bins"]
    images = {row["id"]: row for row in doc["images"]}
    training = [t for t in doc["trials"] if not t["held_out"]]
    held = [t for t in doc["trials"] if t["held_out"]]
    if any("pixels" in images[t["image"]] for t in held):
        raise ValueError("Held-out pixels must be withheld")
    if doc["split"] == "concept":
        concepts = {images[t["image"]]["concept"] for t in training}
        if any(images[t["image"]]["concept"] in concepts for t in held):
            raise ValueError("A held-out concept occurs in training")

    def design(trials):
        return np.asarray([t["data"] for t in trials], float).reshape(len(trials), -1)

    x, z = design(training), design(held)
    varying = np.ptp(x, axis=0) > 0
    x, z = x[:, varying], z[:, varying]
    mean, sd = x.mean(axis=0), x.std(axis=0)
    x, z = (x - mean) / sd, (z - mean) / sd
    pixels = np.array([images[t["image"]]["pixels"] for t in training]).reshape((-1, *shape))
    coeff = fft.dctn(pixels, axes=(1, 2), norm="ortho")[:, :bins, :bins].reshape(len(x), -1)
    prior = coeff.mean(axis=0)
    penalty = np.eye(x.shape[1]) * np.sqrt(doc["ridge"])
    weights = np.linalg.lstsq(np.vstack([x, penalty]),
                              np.vstack([coeff - prior, np.zeros((len(penalty), bins**2))]), rcond=None)[0]

    def render(row):
        return fft.idctn(row.reshape(bins, bins), s=shape, axes=(0, 1), norm="ortho").clip(0, 1).ravel().tolist()

    predictions = [render(row) for row in z @ weights + prior]
    shuffled = donors([t["image"] for t in held])
    trials = [dict(begin=t["begin"], stimulus_sample=t["begin"] - doc["first_lag"], image=t["image"],
                   neural=predictions[i], shuffled_trial=shuffled[i]) for i, t in enumerate(held)]
    return dict(width=shape[1], height=shape[0], bins=bins, participant=doc["participant"], sfreq=doc["sfreq"],
                first_lag=doc["first_lag"], channels=doc["channels"], samples=len(held[0]["data"][0]),
                shuffle_seed=SEED, split=doc["split"], prior=render(prior), trials=trials, reviewed=False)


def verify(result, expected):
    for key in expected.keys() - {"trials", "prior"}:
        if result[key] != expected[key]:
            raise ValueError(f"{key} differs")
    np.testing.assert_allclose(result["prior"], expected["prior"], atol=1e-10, rtol=0)
    for row, want in zip(result["trials"], expected["trials"], strict=True):
        for key in want.keys() - {"neural"}:
            if row[key] != want[key]:
                raise ValueError(f"{key} differs at trial {want['begin']}")
        np.testing.assert_allclose(row["neural"], want["neural"], atol=1e-10, rtol=0)


def triplet(result, trial):
    return {"neural": trial["neural"], "prior": result["prior"],
            "shuffled": result["trials"][trial["shuffled_trial"]]["neural"]}


def evaluate(result, targets):
    """Use fixed signed Sobel gradients, independent of the DCT training targets, for identification."""
    shape = result["height"], result["width"]
    if any(result[key] != targets[key] for key in ("participant", "width", "height")):
        raise ValueError("Target participant or image dimensions differ")
    gallery = {row["id"]: np.asarray(row["pixels"], float) for row in targets["images"]}
    if len(gallery) != len(targets["images"]) or set(gallery) != {row["image"] for row in result["trials"]}:
        raise ValueError("Provide each held-out image exactly once")
    for pixels in gallery.values():
        if pixels.shape != (np.prod(shape),) or not np.all((pixels >= 0) & (pixels <= 1)):
            raise ValueError("Invalid reference pixels")

    def descriptor(row):
        image = np.reshape(row, shape)
        gradients = np.stack([ndimage.sobel(image, axis=a, mode="reflect") for a in (0, 1)]).ravel()
        norm = np.linalg.norm(gradients)
        return gradients / norm if norm > 1e-12 else np.zeros_like(gradients)

    descriptors = np.array([descriptor(v) for v in gallery.values()])
    ids = list(gallery)
    scores = []
    for trial in result["trials"]:
        target = trial["image"]
        sample = dict(begin=trial["begin"], image=target)
        for key, row in triplet(result, trial).items():
            similarity = descriptors @ descriptor(row)
            tied = similarity >= similarity.max() - 1e-12
            sample[key] = dict(rmse=float(np.sqrt(np.mean((gallery[target] - row)**2))),
                               gradient_top1=float(tied[ids.index(target)] / tied.sum()))
        scores.append(sample)
    means = {mode: {metric: float(np.mean([s[mode][metric] for s in scores])) for metric in ("rmse", "gradient_top1")}
             for mode in ("neural", "prior", "shuffled")}
    return dict(participant=result["participant"], candidate_count=len(gallery), chance=1 / len(gallery),
                trial_means=means, trials=scores, reviewed=False)


def review_material(result, directory, targets=None):
    """Write all output images under random opaque codes and a separate private assignment key."""
    from PIL import Image

    if targets is not None:
        evaluate(result, targets)
        if len(targets["images"]) < 2:
            raise ValueError("Blinded identification requires at least two candidates")
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    blinded = directory / "blinded"
    blinded.mkdir()
    entries = [(trial, mode, row) for trial in result["trials"] for mode, row in triplet(result, trial).items()]
    random.SystemRandom().shuffle(entries)
    key = []
    for index, (trial, mode, row) in enumerate(entries):
        name = f"{index:05d}.png"
        pixels = np.asarray(row).reshape(result["height"], result["width"])
        Image.fromarray(np.rint(255 * pixels).astype(np.uint8)).save(blinded / name)
        key.append(dict(file=name, mode=mode, begin=trial["begin"], image=trial["image"]))
    (directory / "private-key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")

    if targets is not None:
        # Share only this subfolder. Old preview-only exports retain their layout.
        packet = directory / "reviewer"
        packet.mkdir()
        blinded.rename(packet / "blinded")
        gallery = packet / "candidates"
        gallery.mkdir()
        images = list(targets["images"])
        random.SystemRandom().shuffle(images)
        candidates = {}
        for index, image in enumerate(images):
            name = f"candidate-{index:05d}.png"
            pixels = np.asarray(image["pixels"]).reshape(result["height"], result["width"])
            Image.fromarray(np.rint(255 * pixels).astype(np.uint8)).save(gallery / name)
            candidates[name] = image["id"]
        batch = f"{random.SystemRandom().getrandbits(128):032x}"
        private = dict(batch=batch, participant=result["participant"], candidates=candidates)
        (directory / "gallery-key.json").write_text(json.dumps(private, indent=2), encoding="utf-8")
        form = dict(batch=batch, choices=[dict(file=row["file"], choice=None) for row in key])
        (packet / "choices.json").write_text(json.dumps(form, indent=2), encoding="utf-8")
        (packet / "README.txt").write_text(
            "For every image in blinded, choose the most visually similar file in candidates.\n"
            "Replace each null in choices.json with the chosen filename in double quotes.\n"
            "You can choose the same candidate more than once. Return only the completed JSON file.\n",
            encoding="utf-8")


def score_review(result, targets, directory, response):
    """Score one blinded identification form against all trials. Scientific review stays manual."""
    from PIL import Image

    evaluate(result, targets)
    private = json.loads((directory / "gallery-key.json").read_text(encoding="utf-8"))
    key = json.loads((directory / "private-key.json").read_text(encoding="utf-8"))
    candidates = private["candidates"]
    ids = {image["id"]: image["pixels"] for image in targets["images"]}
    if (private["participant"] != result["participant"] or private["batch"] != response.get("batch")
            or len(candidates) < 2 or len(candidates) != len(ids) or set(candidates.values()) != set(ids)):
        raise ValueError("Review batch, participant or gallery differs")
    packet = directory / "reviewer"

    def check_pixels(folder, name, row):
        with Image.open(packet / folder / name) as image:
            expected = np.rint(255 * np.asarray(row)).reshape(result["height"], result["width"])
            if image.mode != "L" or not np.array_equal(np.asarray(image), expected):
                raise ValueError(f"Pixels in {name} differ from this reconstruction run")

    for index in range(len(ids)):
        name = f"candidate-{index:05d}.png"
        if name not in candidates:
            raise ValueError("Missing gallery entry")
        check_pixels("candidates", name, ids[candidates[name]])
    choices = {}
    for answer in response.get("choices", []):
        name, choice = answer.get("file"), answer.get("choice")
        if not isinstance(name, str) or name in choices or not isinstance(choice, str) or choice not in candidates:
            raise ValueError("Every preview needs one choice from the blinded gallery")
        choices[name] = candidates[choice]
    trials = {trial["begin"]: trial for trial in result["trials"]}
    modes = ("neural", "prior", "shuffled")
    if len(choices) != len(key) or len(key) != 3 * len(trials) or len(trials) != len(result["trials"]):
        raise ValueError("Missing or repeated trial, preview or answer")
    scores = {begin: dict(begin=begin, image=t["image"]) for begin, t in trials.items()}
    for index, entry in enumerate(key):
        name, begin, mode = entry["file"], entry["begin"], entry["mode"]
        if (name != f"{index:05d}.png" or name not in choices or begin not in trials
                or entry["image"] != trials[begin]["image"] or mode not in modes or mode in scores[begin]):
            raise ValueError("Inconsistent blinded assignments")
        check_pixels("blinded", name, triplet(result, trials[begin])[mode])
        scores[begin][mode] = dict(choice=choices[name], correct=choices[name] == entry["image"])
    accuracy = {mode: sum(row[mode]["correct"] for row in scores.values()) / len(scores) for mode in modes}
    return dict(batch=private["batch"], candidate_count=len(ids), chance=1 / len(ids),
                accuracy=accuracy, trials=list(scores.values()), reviewed=False)


def forbidden(doc):
    held = next(t for t in doc["trials"] if t["held_out"])
    changed = copy.deepcopy(doc)
    next(i for i in changed["images"] if i["id"] == held["image"])["pixels"] = [0] * (doc["width"] * doc["height"])
    yield "leaked", changed
    changed = copy.deepcopy(doc)
    changed["trials"][-1]["begin"] = changed["trials"][-2]["begin"]
    yield "overlap", changed
    changed = copy.deepcopy(doc)
    changed["images"][-1]["concept"] = changed["images"][0]["concept"]
    yield "shared_concept", changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXAMPLE)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--mcp", type=Path, help="Local mne_mcp beside mne_analyze")
    target.add_argument("--result", type=Path, help="Saved app.job result")
    parser.add_argument("--reference", type=Path, help="Separate held-out target pixels for evaluation only")
    parser.add_argument("--review", type=Path, help="New private folder for 8-bit previews and the hidden assignment key")
    parser.add_argument("--choices", type=Path, help="Score one completed reviewer form against --review and --reference")
    args = parser.parse_args()
    if args.choices and not (args.review and args.reference):
        parser.error("--choices requires an existing --review folder and --reference")
    data = json.loads(args.input.read_text(encoding="utf-8"))
    expected = reference(data)
    if args.mcp:
        reject = forbidden(data) if args.input == EXAMPLE else ()
        result = run(args.mcp.resolve(strict=True), data, {}, "analyze.decode.image_reconstruction", reject=reject)
    else:
        result = json.loads(args.result.read_text(encoding="utf-8"))
    verify(result, expected)
    targets = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    if args.choices:
        response = json.loads(args.choices.read_text(encoding="utf-8"))
        print(json.dumps(score_review(result, targets, args.review, response), indent=2, allow_nan=False))
    else:
        if targets is not None:
            print(json.dumps(evaluate(result, targets), indent=2, allow_nan=False))
        if args.review:
            review_material(result, args.review, targets)
    print(f"Matched {len(result['trials'])} reconstructions with NumPy and SciPy. Visual review remains open.", file=sys.stderr)
