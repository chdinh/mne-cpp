#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare native EEG image retrieval on paired image and concept splits for local participants.

Inputs are raw recording plans, Analyze EEG image manifests or pickle-free NPZ archives. Nothing is downloaded.
See the Analyze manual for array shapes, participant assumptions and interpretation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

if __package__:
    from .sensor_trials import check_sensor_trials
else:
    from sensor_trials import check_sensor_trials


METRICS = ("top1", "top5", "median_rank")
SPLITS = ("image", "concept")
MODES = ("single", "averaged")
KEYS = ("participant", "unit", "channels", "sfreq", "first_lag", "ridge", "image_ids", "concept_ids",
        "features", "begin", "trial_ids", "held_out", "eeg")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    """Use a single explicit image split. Both fits will use the identical held-out trials."""
    if path.suffix.lower() == ".npz":
        require(zipfile.is_zipfile(path), "Expected a pickle-free NPZ archive")
        with np.load(path, allow_pickle=False) as archive:
            require(set(archive.files) == set(KEYS), "Expected NPZ arrays: " + ", ".join(KEYS))
            data = {key: archive[key] for key in KEYS}
    else:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["schema"] == "mne-cpp/eeg-image-recording-1":
            if __package__:
                from .eeg_image_recording import recording
            else:
                from eeg_image_recording import recording
            data = recording(path.parent, doc, sha256)
        else:
            require(doc["schema"] == "mne-analyze/eeg-image-retrieval-1" and doc["split"] == "image",
                    "Supply an image-split Analyze EEG manifest. The concept split is derived automatically.")
            data = {key: np.asarray(doc[key]) for key in KEYS[:6]}
            for src, columns in (("images", {"image_ids": "id", "concept_ids": "concept", "features": "features"}),
                                 ("trials", {"begin": "begin", "trial_ids": "image", "held_out": "held_out", "eeg": "data"})):
                for key, name in columns.items():
                    data[key] = np.asarray([row[name] for row in doc[src]])
    for key in ("participant", "image_ids", "concept_ids", "trial_ids"):
        x = data[key]
        require(x.dtype.kind in "iu" and x.size and x.min() >= 0 and x.max() <= 2**32 - 1, f"Use unsigned 32-bit {key}")
    for key in ("participant", "unit", "sfreq", "first_lag", "ridge"):
        require(data[key].ndim == 0, f"Expected scalar {key}")
        data[key] = data[key].item()
    require(data["unit"] == "V" and type(data["first_lag"]) is int and abs(data["first_lag"]) < 2**31,
            "Use volts and a signed sample offset for first_lag")
    for key in ("sfreq", "ridge"):
        require(type(data[key]) in (int, float) and np.isfinite(data[key]) and data[key] > 0, f"Invalid {key}")
    for key in ("features", "eeg"):
        require(data[key].dtype.kind in "iuf" and np.isfinite(data[key]).all(), f"Expected finite real {key}")
        data[key] = np.ascontiguousarray(data[key], dtype=np.float64)
    n, c, samples = data["eeg"].shape
    m, dimensions = data["features"].shape
    require(0 < n <= 200000 and 0 < c * samples <= 4096 and 0 < m <= 100000 and 2 <= dimensions <= 4096,
            "Check epoch and descriptor dimensions against the benchmark limits")
    require(max(data["eeg"].size, data["features"].size, n * dimensions) <= 128 * 1024**2, "Benchmark matrix too large")
    channels = data["channels"]
    require(channels.shape == (c,) and channels.dtype.kind == "U" and len(set(channels)) == c and all(channels),
            "Expected one unique, nonempty string per channel")
    require(data["image_ids"].shape == data["concept_ids"].shape == (m,) and np.unique(data["image_ids"]).size == m,
            "Each feature row needs one unique image and one concept")
    begin, held = data["begin"], data["held_out"]
    require(begin.shape == data["trial_ids"].shape == held.shape == (n,) and held.dtype.kind == "b" and held.any() and not held.all(),
            "Use one begin sample, trial image ID and Boolean held_out per epoch, covering both splits")
    lag = data["first_lag"]
    require(begin.dtype.kind in "iu" and int(begin.min()) >= max(0, lag) and int(begin.max()) <= 2**63 - 1 - max(samples, -lag)
            and np.all(np.diff(begin.astype(np.int64)) >= samples), "Invalid or overlapping epochs on the sensor clock")
    require(np.isin(data["trial_ids"], data["image_ids"]).all(), "Unknown image in trials")
    require(not np.intersect1d(data["trial_ids"][held], data["trial_ids"][~held]).size, "A repeated image crosses the split")
    return data


def prepare(data, strict):
    """Remove shared-concept training examples and their descriptors without promoting them to decoys."""
    held = data["held_out"]
    ids, labels = data["image_ids"], data["trial_ids"]
    train = np.isin(ids, labels[~held])
    require((~train).sum() >= 5, "Use at least five non-training images for top-5")
    require(int((~train).sum()) * int(held.sum()) <= 32 * 1024**2, "Too many trial-candidate pairs")
    shared = train & np.isin(data["concept_ids"], data["concept_ids"][~train])
    keep = ~shared if strict else np.ones_like(train)
    require((train & keep).sum() >= 2, "Fewer than two training images remain after removing shared concepts")
    use = np.isin(labels, ids[keep])
    split = dict(data)
    for key in ("image_ids", "concept_ids", "features"):
        split[key] = data[key][keep]
    for key in ("trial_ids", "begin", "held_out", "eeg"):
        split[key] = data[key][use]
    split["candidates"] = ids[~train]
    split["shared"] = len(np.unique(data["concept_ids"][keep & shared]))
    return split


def unit_rows(values):
    """Scale before squaring so finite high- or low-magnitude descriptors keep their direction."""
    scale = np.max(np.abs(values), axis=1, keepdims=True)
    require(np.isfinite(scale).all() and (scale > 0).all(), "Require nonzero finite image descriptors")
    scaled = values / scale
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def training_prior(data):
    """Cosines from the training presentations alone, including all calibration repetitions."""
    rows = {image: i for i, image in enumerate(data["image_ids"])}
    train = data["features"][[rows[i] for i in data["trial_ids"][~data["held_out"]]]]
    mean = unit_rows(train).mean(axis=0)
    length = np.linalg.norm(mean)
    if length <= len(train) * np.finfo(np.float64).eps:
        return None
    gallery = data["features"][[rows[i] for i in data["candidates"]]]
    return unit_rows(gallery) @ (mean / length)


def reference(data):
    """NumPy normal equations, independent of the native thin SVD implementation."""
    test = data["held_out"]
    x = data["eeg"].reshape(len(test), -1)
    active = np.ptp(x[~test], axis=0) > 0
    require(active.any(), "All training EEG coordinates are constant")
    x = x[:, active]
    x = (x - x[~test].mean(axis=0)) / x[~test].std(axis=0)
    vectors = unit_rows(data["features"])
    index = {image: i for i, image in enumerate(data["image_ids"])}
    y = vectors[[index[i] for i in data["trial_ids"][~test]]]
    mean = y.mean(axis=0)
    z = x[~test]
    weights = np.linalg.solve(z.T @ z + data["ridge"] * np.eye(z.shape[1]), z.T @ (y - mean))
    prediction = x[test] @ weights + mean
    gallery = vectors[[index[i] for i in data["candidates"]]]
    targets = data["trial_ids"][test]
    unique = np.array(list(dict.fromkeys(targets)))
    groups = {image: j for j, image in enumerate(unique)}
    inverse = np.array([groups[i] for i in targets])
    averages = np.zeros((len(unique), prediction.shape[1]))
    np.add.at(averages, inverse, prediction)
    averages /= np.bincount(inverse)[:, None]
    for block, truth in ((prediction, targets), (averages, unique)):
        yield (block / np.linalg.norm(block, axis=1, keepdims=True)) @ gallery.T, truth


def native(program, folder, data, strict):
    """Run the exact Analyze retrieval kernel in a fresh process, without JSON-encoding EEG."""
    n, channels, samples = data["eeg"].shape
    m, dimensions = data["features"].shape
    with (folder / "manifest.txt").open("w", encoding="ascii") as output:
        print(m, dimensions, n, channels * samples, samples, int(strict), data["ridge"], file=output)
        for image, concept in zip(data["image_ids"], data["concept_ids"]):
            print(image, concept, file=output)
        for begin, image, held in zip(data["begin"], data["trial_ids"], data["held_out"]):
            print(begin, image, int(held), file=output)
    data["features"].tofile(folder / "features.f64")
    data["eeg"].tofile(folder / "eeg.f64")
    run = subprocess.run([program, "--local-benchmark"], cwd=folder, capture_output=True, text=True)
    require(run.returncode == 0, run.stderr.strip() or f"Native worker exited with code {run.returncode}")
    result = json.loads(run.stdout)
    require("training_prior" in result, "Rebuild bench_eeg_retrieval to include the training-only ranking")
    require(result["candidate_count"] == len(data["candidates"]) and result["shared_concepts"] == data["shared"],
            "Native and reference galleries differ")
    return result


def measures(ranks):
    return np.array([np.mean(ranks == 1), np.mean(ranks <= 5), np.median(ranks)])


def interval(draws):
    return np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()


def cluster_interval(ranks, targets, draws, seed, baseline=None):
    """Resample test image IDs, always taking all their repetitions together."""
    images, group = np.unique(targets, return_inverse=True)
    if len(images) < 2:
        return None
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        copies = np.bincount(rng.integers(len(images), size=len(images)), minlength=len(images))
        repeats = copies[group]
        sample = measures(np.repeat(ranks, repeats))
        if baseline is not None:
            # The difference of median ranks is not the median of per-query differences.
            sample -= measures(np.repeat(baseline, repeats))
        estimates.append(sample)
    return interval(estimates)


def rank_table(scores, candidates):
    # Sort candidates by ID once, then use stable descending similarity for exact ties.
    indices = np.argsort(candidates)
    order = indices[np.argsort(-scores[:, indices], axis=1, kind="stable")]
    ranks = np.empty(scores.shape, dtype=np.int32)
    np.put_along_axis(ranks, order, np.arange(1, len(candidates) + 1)[None, :], axis=1)
    return ranks


def permutation_control(table, targets, draws, seed):
    """One shared gallery permutation per draw across all repeated trials, splits and participants."""
    rng = np.random.default_rng(seed)
    queries = np.arange(len(targets))
    null = np.empty((draws, len(METRICS)))
    for i in range(draws):
        permuted = rng.permutation(table.shape[1])
        null[i] = measures(table[queries, permuted[targets]])
    return null


def summarize(estimate, bounds, null):
    outcome = {}
    for j, metric in enumerate(METRICS):
        tail = null[:, j] <= estimate[j] if metric == "median_rank" else null[:, j] >= estimate[j]
        outcome[metric] = {"estimate": float(estimate[j]), "bootstrap_95": None if bounds is None else bounds[j],
                           "permutation_mean": float(null[:, j].mean()),
                           "permutation_p": (1 + int(tail.sum())) / (1 + len(tail))}
    return outcome


def compare(folder, data, result, draws, seed):
    candidates = data["candidates"]
    columns = {image: i for i, image in enumerate(candidates)}
    controls = {}
    prior = training_prior(data)
    baseline = result["training_prior"]
    require((prior is None) == (baseline is None), "Training mean direction availability differs")
    if prior is not None:
        np.testing.assert_allclose(baseline["gallery_cosines"], prior, rtol=0, atol=1e-8, equal_nan=False)
        prior_table = rank_table(prior[None, :], candidates)
    for mode, (expected, labels) in zip(MODES, reference(data)):
        scores = np.fromfile(folder / (mode + ".f64"), dtype=np.float64).reshape(expected.shape)
        require(np.isfinite(expected).all() and np.isfinite(scores).all(), "Undefined retrieval cosine")
        np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-8, equal_nan=False)
        targets = np.array([columns[t] for t in labels])
        # Count strictly higher and lower-ID tied scores independently of rank_table.
        actual = expected[np.arange(len(labels)), targets][:, None]
        ranks = 1 + np.sum((expected > actual) | ((expected == actual) & (candidates < labels[:, None])), axis=1)
        native_result = result[mode]
        np.testing.assert_array_equal(native_result["ranks"], ranks)
        table = rank_table(scores, candidates)
        np.testing.assert_array_equal(table[np.arange(len(labels)), targets], ranks)
        estimate = measures(ranks)
        np.testing.assert_allclose([native_result[key] for key in METRICS], estimate, rtol=0, atol=1e-12)
        null = permutation_control(table, targets, draws, seed)
        controls[mode] = (estimate, null)
        bounds = cluster_interval(ranks, labels, draws, seed + 1)
        result[mode] = {"targets": labels.tolist(), "ranks": ranks.tolist(),
                        "max_cosine_error": float(np.max(np.abs(scores - expected))),
                        "metrics": summarize(estimate, bounds, null)}
        if prior is not None:
            fixed = prior_table[0, targets]
            np.testing.assert_array_equal(baseline[mode]["ranks"], fixed)
            fixed_estimate = measures(fixed)
            np.testing.assert_allclose([baseline[mode][key] for key in METRICS], fixed_estimate, rtol=0, atol=1e-12)
            fixed_null = permutation_control(np.broadcast_to(prior_table, table.shape), targets, draws, seed)
            fixed_bounds = cluster_interval(fixed, labels, draws, seed + 1)
            paired_bounds = cluster_interval(ranks, labels, draws, seed + 1, baseline=fixed)
            controls[mode + "_prior"] = (fixed_estimate, fixed_null)
            controls[mode + "_minus_prior"] = (estimate - fixed_estimate, null - fixed_null)
            baseline[mode] = {"ranks": fixed.tolist(), "metrics": summarize(fixed_estimate, fixed_bounds, fixed_null),
                              "neural_minus_prior": summarize(estimate - fixed_estimate, paired_bounds, null - fixed_null)}
    return controls


def cohort_summary(controls, draws, seed):
    """Equal participant weights, with paired bootstrap draws across both fitted models."""
    n = len(controls)
    result = {}
    for mode in (*MODES, *(m + suffix for m in MODES for suffix in ("_prior", "_minus_prior"))):
        estimates = {}
        for split in SPLITS:
            if not all(mode in subject[split] for subject in controls):
                # Never report a paired comparison on a silently reduced cohort.
                result.setdefault(split, {})[mode] = None
                continue
            values = np.stack([subject[split][mode][0] for subject in controls])
            null = np.mean([subject[split][mode][1] for subject in controls], axis=0)
            mean = values.mean(axis=0)
            if n > 1:
                indices = np.random.default_rng(seed + 2).integers(n, size=(draws, n))
                estimates[split] = values[indices].mean(axis=1)
            bounds = interval(estimates[split]) if n > 1 else None
            result.setdefault(split, {})[mode] = summarize(mean, bounds, null)
        if n > 1 and len(estimates) == len(SPLITS):
            differences = interval(estimates["concept"] - estimates["image"])
            result.setdefault("concept_minus_image_95", {})[mode] = dict(zip(METRICS, differences))
    return result


def held_out_fingerprint(data, seen=None):
    """Trial reordering or new training data cannot create an independent held-out participant."""
    trials = (data["eeg"][i] for i in np.flatnonzero(data["held_out"]))
    hashes = check_sensor_trials(data["channels"], trials, set() if seen is None else seen)
    return hashlib.sha256(b"".join(sorted(hashes))).digest()


def benchmark(program, inputs, draws, seed):
    require(draws > 0 and seed >= 0, "Use positive draws and a nonnegative seed")
    report = {"schema": "mne-cpp/eeg-image-benchmark-1", "reviewed": False, "draws": draws, "seed": seed,
              "numpy": np.__version__, "worker_sha256": sha256(program), "participants": [],
              "uncertainty": "95% percentile bootstrap over held-out images within participant and participants within cohort",
              "control": "Shared gallery label permutations. One-sided plus-one Monte Carlo p, unadjusted."}
    participants = set()
    recordings = set()
    raw_files = set()
    controls = []
    for path in inputs:
        data = load(path)
        participant = data["participant"]
        require(participant not in participants, f"Duplicate participant {participant}")
        participants.add(participant)
        fingerprint = held_out_fingerprint(data, recordings)
        require(fingerprint not in recordings, "Identical held-out EEG cannot count as independent participants")
        recordings.add(fingerprint)
        current = {"participant": participant, "input_sha256": sha256(path)}
        current["trial_image_ids"] = data["trial_ids"].tolist()
        current["epoch_begin"] = data["begin"].tolist()
        current["held_out"] = data["held_out"].tolist()
        targets, counts = np.unique(data["trial_ids"][data["held_out"]], return_counts=True)
        current["test_repetitions"] = {str(k): int(n) for k, n in zip(targets, counts)}
        if "provenance" in data:
            provenance = current["provenance"] = data["provenance"]
            require(raw_files.isdisjoint(provenance["raw_sha256"]), "Raw recording reused across participants")
            raw_files.update(provenance["raw_sha256"])
            provenance["image_ids"] = data["image_ids"].tolist()
        paired = {}
        for split in SPLITS:
            strict = split == "concept"
            prepared = prepare(data, strict)
            candidates = prepared["candidates"]
            mask = np.isin(data["image_ids"], candidates)
            settings = {"candidate_ids": candidates.tolist(), "concept_ids": data["concept_ids"][mask].tolist(),
                        "gallery_sha256": hashlib.sha256(data["features"][mask]).hexdigest(),
                        "sfreq": data["sfreq"], "unit": data["unit"], "channels": data["channels"].tolist(),
                        "first_lag": data["first_lag"], "samples": data["eeg"].shape[2], "ridge": data["ridge"]}
            if "provenance" in data:
                settings["gallery_source_sha256"] = np.asarray(provenance["source_sha256"])[mask].tolist()
            require(settings == report.setdefault("protocol", settings), "Use the same gallery, channels, epoch timing and penalty across participants")
            with tempfile.TemporaryDirectory(prefix="mne-eeg-retrieval-") as directory:
                folder = Path(directory)
                scores = native(program, folder, prepared, strict)
                scores["training_trials"] = int((~prepared["held_out"]).sum())
                paired[split] = compare(folder, prepared, scores, draws, seed)
                current[split] = scores
        controls.append(paired)
        report["participants"].append(current)
    count = len(report["protocol"]["candidate_ids"])
    report["uniform_chance"] = {"top1": 1 / count, "top5": 5 / count, "median_rank": (count + 1) / 2}
    report["cohort"] = cohort_summary(controls, draws, seed)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True, help="Local bench_eeg_retrieval executable")
    parser.add_argument("--out", type=Path, required=True, help="New local JSON report")
    parser.add_argument("--draws", type=int, default=2000, help="Bootstrap and permutation draws (default 2000)")
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("inputs", type=Path, nargs="+", help="One raw recording plan, image-split Analyze JSON or NPZ per participant")
    args = parser.parse_args()
    try:
        require(not args.out.exists(), f"{args.out} already exists. Choose a new report path.")
        report = benchmark(args.worker.resolve(), args.inputs, args.draws, args.seed)
        encoded = json.dumps(report, allow_nan=False, indent=2)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(encoded + "\n")
    except (OSError, ImportError, KeyError, ValueError, TypeError, AssertionError, OverflowError, RuntimeError, np.linalg.LinAlgError, zipfile.BadZipFile) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 1
    print(f"NumPy parity verified for {len(args.inputs)} participant(s). Report: {args.out}")
    if len(args.inputs) == 1:
        print("One participant only. Population confidence intervals are unavailable.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
