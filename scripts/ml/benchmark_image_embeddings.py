#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Evaluate held-out EEG reconstructions with separately supplied frozen image embeddings."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import scipy

if __package__:
    from .check_image_reconstruction import evaluate, reference, triplet, verify
    from .run_decoding import run
else:
    from check_image_reconstruction import evaluate, reference, triplet, verify
    from run_decoding import run


ARMS = ("neural", "prior", "shuffled")
METRICS = ("rmse", "gradient_top1", "target_cosine", "top1", "topK", "pairwise")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")


def fingerprint(value):
    return hashlib.sha256(encode(value)).hexdigest()


def validate_encoder(encoder):
    text = ("name", "revision", "preprocessing")
    if (set(encoder) != {*text, "dimensions", "weights_sha256"}
            or any(not isinstance(encoder[k], str) or not encoder[k].strip() for k in text)
            or type(encoder["dimensions"]) is not int or not 1 <= encoder["dimensions"] <= 65536
            or (encoder["weights_sha256"] is not None
                and not re.fullmatch(r"[a-f0-9]{64}", encoder["weights_sha256"]))):
        raise ValueError("Pin the independent encoder, revision, preprocessing, dimensions and weights SHA-256")


def pixels(row, shape):
    """Fingerprint exactly the full-precision row-major normalized luminances given to the encoder."""
    values = np.asarray(row, dtype="<f8")
    if values.shape != (np.prod(shape),) or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Expected a complete finite normalized luminance raster")
    values = np.where(values == 0, 0., values).astype("<f8").reshape(shape)
    return hashlib.sha256(values).hexdigest(), values


def freeze(study, folder, program):
    """Run or recheck every prediction before loading any held-out target pixels."""
    spec = load(study)
    validate_encoder(spec["encoder"])
    if not spec["participants"] or type(spec["k"]) is not int:
        raise ValueError("Provide participants and fix integer k before evaluation")
    protocol = {}
    seen, recordings, frozen = set(), set(), []
    for i, subject in enumerate(spec["participants"]):
        doc = load(study.parent / subject["input"])
        participant = doc["participant"]
        if type(participant) is not int or participant in seen:
            raise ValueError("Use one recording per independent participant")
        seen.add(participant)
        common = {k: doc[k] for k in ("split", "width", "height", "bins", "sfreq", "first_lag", "unit", "ridge")}
        held = [trial for trial in doc["trials"] if trial["held_out"]]
        common["samples"] = len(held[0]["data"][0])
        if protocol and common != protocol:
            raise ValueError("Separate splits, acquisition clocks, window lengths and reconstruction parameters")
        protocol.update(common)
        sensor = np.asarray([row["data"] for row in held], dtype="<f8")[:, np.argsort(doc["channels"])]
        sensor[sensor == 0] = 0.  # Canonicalize signed zero and ignore trial and channel ordering.
        signature = fingerprint(sorted(hashlib.sha256(np.ascontiguousarray(trial)).hexdigest() for trial in sensor))
        if signature in recordings:
            raise ValueError("Held-out sensor data occurs under multiple participant IDs")
        recordings.add(signature)
        expected = reference(doc)
        result = (run(program, doc, {}, "analyze.decode.image_reconstruction") if program is not None
                  else load(folder / f"native-{i}.json"))
        verify(result, expected)
        frozen.append((doc, result, subject, signature))

    shape = protocol["height"], protocol["width"]
    rasters, participants, keys, gallery = {}, [], [], {}
    for doc, result, subject, signature in frozen:
        targets = load(study.parent / subject["reference"])
        metrics = evaluate(result, targets)
        if not 1 <= spec["k"] <= metrics["candidate_count"] or metrics["candidate_count"] < 2:
            raise ValueError("Set k between one and the number of distinct test images, with at least two images")
        training = {pixels(item["pixels"], shape)[0] for item in doc["images"] if "pixels" in item}
        concepts = {item["id"]: item["concept"] for item in doc["images"]}
        identities = {}
        for item in targets["images"]:
            image = item["id"]
            if type(image) is not int:
                raise ValueError("Use integer image IDs")
            key, rasters[key] = pixels(item["pixels"], shape)
            identities[image] = dict(sha256=key, concept=concepts[image])
        distinct = {entry["sha256"] for entry in identities.values()}
        if len(distinct) != len(identities) or training.intersection(distinct):
            raise ValueError("Target pixels repeat another identity or a calibration image")
        if gallery and gallery != identities:
            raise ValueError("Use the same held-out identities, concepts and pixels for every participant")
        gallery.update(identities)
        for row, trial in zip(metrics["trials"], result["trials"], strict=True):
            row.update(stimulus_sample=trial["stimulus_sample"], shuffled_trial=trial["shuffled_trial"])
            for arm, values in triplet(result, trial).items():
                key, rasters[key] = pixels(values, shape)
                row[arm]["pixels_sha256"] = key
        participants.append(dict(participant=result["participant"], channels=result["channels"], trials=metrics["trials"],
                                 held_out_sensor_sha256=signature, shuffle_seed=result["shuffle_seed"]))
        keys.append(dict(input=fingerprint(doc), result=fingerprint(result), reference=fingerprint(targets)))

    hashes = sorted(rasters)
    if len(hashes) * spec["encoder"]["dimensions"] > 134217728:
        raise ValueError("Reduce the number of images or embedding dimensions")
    batch = fingerprint(dict(study=fingerprint(spec), inputs=keys, pixels=hashes))
    info = dict(batch=batch, encoder=spec["encoder"], k=spec["k"], protocol=protocol, gallery=gallery,
                participants=participants, provenance=keys)
    return info, rasters, [result for _, result, _, _ in frozen]


def prepare(study, folder, program):
    if folder.exists():
        raise ValueError("Choose a new private packet directory")
    info, rasters, results = freeze(study, folder, program)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    for i, result in enumerate(results):
        (folder / f"native-{i}.json").write_bytes(encode(result))
    # A content-based ordering and a single presentation of each raster remove condition and trial labels.
    keys = sorted(rasters)
    np.savez(folder / "pixels.npz", pixels=np.stack([rasters[k] for k in keys]), sha256=keys,
             batch=info["batch"], encoder=encode(info["encoder"]).decode("utf-8"))


def embeddings(path, info, rasters):
    """Match by complete fingerprints, never by row position or target order."""
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"sha256", "batch", "encoder", "features"}:
            raise ValueError("Supply sha256, batch, encoder and features in the embedding archive")
        if archive["batch"].item() != info["batch"] or load_encoder(archive) != info["encoder"]:
            raise ValueError("Embedding batch or encoder differs from the frozen study")
        hashes = archive["sha256"].tolist()
        values = archive["features"]
    if (not isinstance(hashes, list) or len(hashes) != len(rasters) or set(hashes) != set(rasters)):
        raise ValueError("Supply every raster hash exactly once, including all controls and targets")
    if (values.shape != (len(hashes), info["encoder"]["dimensions"]) or values.dtype.kind != "f"
            or not np.isfinite(values).all()):
        raise ValueError("Expected finite floating embeddings with one row per raster and the specified width")
    values = values.astype(float)
    scales = np.max(np.abs(values), axis=1, keepdims=True)
    if (scales == 0).any() or not np.isfinite(scales).all():
        raise ValueError("Every embedding must be nonzero and finite")
    values /= scales
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    return dict(zip(hashes, values, strict=True))


def load_encoder(archive):
    encoder = json.loads(archive["encoder"].item())
    validate_encoder(encoder)
    return encoder


def identify(scores, index, k):
    """Split credit uniformly across ties within 1e-12 of the target cosine."""
    target = scores[index]
    delta = scores - target
    better = int(np.sum(delta > 1e-12))
    tied = int(np.sum(np.abs(delta) <= 1e-12))
    return dict(target_cosine=float(target), top1=float(better == 0)/tied,
                topK=min(1., max(0., (k-better)/tied)),
                pairwise=1 - (better + .5*(tied-1))/(len(scores)-1))


def summarize(participants, draws, seed):
    """Weight identities equally per participant, then jointly bootstrap participants across arms."""
    if type(draws) is not int or draws <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("Use positive bootstrap draws and a nonnegative seed")
    people = []
    for person in participants:
        groups = {}
        for row in person["trials"]:
            groups.setdefault(row["image"], []).append([[row[arm][key] for key in METRICS] for arm in ARMS])
        values = np.mean([np.mean(trials, axis=0) for trials in groups.values()], axis=0)
        person["identity_means"] = {name: dict(zip(METRICS, values[i].tolist())) for i, name in enumerate(ARMS)}
        people.append(np.vstack([values, values[0] - values[1], values[0] - values[2]]))
    scores = np.stack(people)
    n = len(scores)
    limits = None
    if n > 1:
        rng = np.random.default_rng(seed)
        distribution = np.empty((draws, *scores.shape[1:]))
        batch = max(1, 1000000 // scores.size)
        for start in range(0, draws, batch):
            count = min(batch, draws - start)
            distribution[start:start+count] = scores[rng.integers(n, size=(count, n))].mean(axis=1)
        limits = np.percentile(distribution, [2.5, 97.5], axis=0)
    names = [*ARMS, "neural_minus_prior", "neural_minus_shuffled"]
    return {name: {metric: dict(mean=float(scores[:, i, j].mean()),
                               participant_bootstrap_95=None if limits is None else limits[:, i, j].tolist())
                   for j, metric in enumerate(METRICS)} for i, name in enumerate(names)}


def score(study, folder, path, draws, seed):
    info, rasters, _ = freeze(study, folder, None)
    with path.open("rb") as file:
        archive_hash = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        vectors = embeddings(file, info, rasters)
    ids = sorted(info["gallery"])
    index = {image: i for i, image in enumerate(ids)}
    gallery = np.stack([vectors[info["gallery"][i]["sha256"]] for i in ids])
    for person in info["participants"]:
        for row in person["trials"]:
            for arm in ARMS:
                similarities = gallery @ vectors[row[arm]["pixels_sha256"]]
                row[arm].update(identify(similarities, index[row["image"]], info["k"]))
    info.update(schema="mne-cpp/image-embedding-identification-1", reviewed=False, encoder_independence_verified=False,
                archive_sha256=archive_hash, numpy=np.__version__, scipy=scipy.__version__, draws=draws, seed=seed,
                candidate_count=len(ids), chance=dict(top1=1/len(ids), topK=info["k"]/len(ids), pairwise=.5),
                cohort=summarize(info["participants"], draws, seed))
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    setup = modes.add_parser("prepare", help="Run Analyze and generate a label-free packet of unique rasters")
    setup.add_argument("study", type=Path)
    setup.add_argument("folder", type=Path)
    setup.add_argument("--mcp", type=Path, required=True)
    check = modes.add_parser("score", help="Recheck the native results and score supplied independent embeddings")
    check.add_argument("study", type=Path)
    check.add_argument("folder", type=Path)
    check.add_argument("features", type=Path)
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--draws", type=int, default=10000)
    check.add_argument("--seed", type=int, default=349)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            prepare(args.study, args.folder, args.mcp.resolve(strict=True))
            print("Give only pixels.npz to the frozen encoder. Keep all files private.")
        else:
            report = score(args.study, args.folder, args.features, args.draws, args.seed)
            with args.out.open("x", encoding="utf-8") as file:
                file.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print("Evaluated all trials and controls. Encoder provenance and visual review remain unverified.")
    except (OSError, KeyError, TypeError, IndexError, ValueError, RuntimeError, OverflowError, AssertionError) as error:
        parser.error(str(error))
