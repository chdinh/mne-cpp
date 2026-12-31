#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare speech retrieval on the training listener and a partner using the same fixed gallery."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import mne
import numpy as np

if __package__:
    from .check_speech_retrieval import (GROUPS, identifier, normalized, recording_inputs, reference,
                                         transcripts, verify)
    from .run_decoding import run
    from .sensor_trials import check_sensor_trials
else:
    from check_speech_retrieval import (GROUPS, identifier, normalized, recording_inputs, reference,
                                        transcripts, verify)
    from run_decoding import run
    from sensor_trials import check_sensor_trials


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def query_support(query, size, params):
    """Report each original [begin, end) interval, including wraparound in the shifted control."""
    first, last = params["first_lag"], params["last_lag"]
    begin = query["begin"]
    start, stop = params["warmup"] + max(0, -first), size - max(0, last)
    left, right = start + first, stop + last
    if not 0 <= left < right <= size or stop - start < 3:
        raise ValueError("Require three usable frames after trimming each observation")
    rotated = (left - size//2) % size
    end = rotated + right - left
    parts = [[begin + rotated, begin + min(size, end)]]
    if end > size:
        parts.append([begin, begin + end - size])
    return dict(target=[begin + start, begin + stop], sensors=[begin + left, begin + right],
                shifted_sensors=parts)


def listener(folder, entry, params, protocol, people, recordings):
    """Match the calibration identity, gallery order and query counts, allowing different playback order."""
    path, raw = (folder / entry[key] for key in ("plan", "raw"))
    plan = load(path)
    if "transcripts" in plan:
        raise ValueError("Keep the gallery transcripts in a separate study reference file")
    data, inputs = recording_inputs(raw, plan, path.parent, params)
    spec = data["retrieval"]
    person = spec["test_listener"]
    if person in people:
        raise ValueError("Each independent listener can occur in only one pair")
    people.add(person)
    raw_digest = digest(raw)
    for signature in (raw_digest, inputs["training_sha256"], inputs["held_out_sha256"]):
        if signature in recordings:
            raise ValueError("Repeated sensor data across recordings or splits")
        recordings.add(signature)
    common = dict(unit=data["unit"], sfreq=data["sfreq"], channels=plan["channels"],
                  max_drift_ppm=plan["max_drift_ppm"], window_samples=plan["window_samples"],
                  k=spec["k"], training=spec["training"], gallery=spec["gallery"], audio=inputs["audio"],
                  calibration_samples=len(data["training"]["envelope"]),
                  exposures=sorted(Counter(q["utterance"] for q in spec["queries"]).items()))
    if protocol and common != protocol:
        raise ValueError("Match sensors, sampling, training clip, gallery, speakers, k and query counts across listeners")
    protocol.update(common)
    support = [query_support(q, common["window_samples"], params) for q in spec["queries"]]
    begin = plan["held_out"]["begin"]
    windows = (inputs["raw_held"][:, left-begin:right-begin] for left, right in (q["sensors"] for q in support))
    check_sensor_trials(plan["channels"], windows, recordings)
    record = dict(listener=person, plan_sha256=digest(path), recording_sha256=raw_digest,
                  training_sha256=inputs["training_sha256"], held_out_sha256=inputs["held_out_sha256"],
                  calibration=[plan["training"]["begin"], plan["training"]["end"]],
                  evaluation=[plan["held_out"]["begin"], plan["held_out"]["end"]], queries=spec["queries"],
                  audio_clocks=inputs["clocks"],
                  support=support)
    return data, inputs, record


def paired_job(train, test, shift):
    """Apply calibration statistics to untouched test sensors. Never fit a test listener offset."""
    a, learned, _ = train
    b, raw, _ = test
    held = b["held_out"]
    spec = b["retrieval"]
    sensor = raw["raw_held"] - learned["offsets"]
    size = len(held["candidates"][0])
    # The native routine requires ordered disjoint coordinates. Each listener has a separate clock.
    # Translate block indices only. Keep the two arrays independent and restore original times in the report.
    origin = len(a["training"]["envelope"])
    queries = []
    for query in spec["queries"]:
        offset = query["begin"] - held["begin"]
        if shift:
            clip = sensor[:, offset:offset+size]
            clip[:] = np.roll(clip, size // 2, axis=1)
        queries.append(dict(query, begin=origin + offset))
    retrieval = dict(spec, training=a["retrieval"]["training"], training_listener=a["retrieval"]["training_listener"],
                     queries=queries)
    return dict(b, training=dict(a["training"], begin=0),
                held_out=dict(held, begin=origin, data=sensor.tolist()), retrieval=retrieval)


def language_model(folder, spec):
    """Load one frozen distribution for the entire cohort without examining the reference tokens."""
    if set(spec) != {"file", "weight", "sha256"} or type(spec["weight"]) not in (int, float) or not (
            np.isfinite(spec["weight"]) and spec["weight"] > 0):
        raise ValueError("Pin a language prior file, its SHA-256 digest and a positive fusion weight")
    raw = (folder / spec["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError("Language prior SHA-256 differs from the study")
    model = json.loads(raw)
    metadata = ("name", "revision", "preprocessing", "transcripts_sha256")
    if (set(model) != {*metadata, "utterances", "log_probabilities"}
            or any(not isinstance(model[k], str) or not model[k].strip() for k in metadata)):
        raise ValueError("Specify the model, revision, preprocessing, transcript digest and gallery prior")
    ids, values = model["utterances"], model["log_probabilities"]
    if (not isinstance(ids, list) or not isinstance(values, list) or len(values) != len(ids)
            or len({identifier(v) for v in ids}) != len(ids)
            or any(type(v) not in (int, float) or not np.isfinite(v) or v > 0 for v in values)):
        raise ValueError("Give each candidate once with a finite nonpositive natural log probability")
    return dict(model, sha256=spec["sha256"], weight=spec["weight"])


def rank_scores(scores, retrieval):
    """Use the native pessimistic rank rule and abstain if multiple candidates share first place."""
    gallery = retrieval["gallery"]
    ids = {item["utterance"]: i for i, item in enumerate(gallery)}
    targets = np.array([ids[q["utterance"]] for q in retrieval["queries"]])
    if scores.shape != (len(targets), len(ids)) or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores for every query and gallery item")
    truth = scores[np.arange(len(targets)), targets]
    ranks = np.sum(scores >= truth[:, None] - 1e-12, axis=1)
    winners = [gallery[int(row.argmax())]["utterance"] if np.sum(row >= row.max()-1e-12) == 1 else None
               for row in scores]
    result = dict(ranks=ranks.tolist(), retrieved_utterances=winners, target_scores=truth.tolist())
    matched = np.array([gallery[i]["speaker"] == retrieval["training"]["speaker"] for i in targets])
    for name, mask in zip(GROUPS, (matched, ~matched), strict=True):
        group = ranks[mask]
        result[name] = (dict(trials=len(group), top1=float(np.mean(group == 1)),
                             topK=float(np.mean(group <= retrieval["k"]))) if group.size else None)
    return result


def candidate_scores(job, result, params):
    """Recover every candidate correlation from native predictions, excluding lag and warmup edges."""
    start = params["warmup"] + max(0, -params["first_lag"])
    candidates = np.asarray(job["held_out"]["candidates"])
    stop = candidates.shape[1] - max(0, params["last_lag"])
    windows = []
    for query in job["retrieval"]["queries"]:
        offset = query["begin"] - result["begin"]
        windows.append(result["envelope"][offset + start:offset + stop])
    scores = normalized(np.stack(windows)) @ normalized(candidates[:, start:stop]).T
    ranks = rank_scores(scores, job["retrieval"])
    ranks["target_correlations"] = ranks.pop("target_scores")
    verify(result["retrieval"], ranks)
    return scores


def combine(correlations, retrieval, model):
    if model["utterances"] != [item["utterance"] for item in retrieval["gallery"]]:
        raise ValueError("List language prior utterance IDs in the prespecified gallery order")
    prior = np.asarray(model["log_probabilities"], float)
    language = rank_scores(np.broadcast_to(prior, correlations.shape), retrieval)
    # Subtract a common constant before scaling, preserving differences near the best candidate.
    with np.errstate(over="ignore"):
        combined = rank_scores(correlations + model["weight"] * (prior - prior.max()), retrieval)
    return language, combined


def evaluate(train, test, params, program, shift, model):
    job = paired_job(train, test, shift)
    if len(json.dumps(job, allow_nan=False).encode("utf-8")) > 16 * 1024**2:
        raise ValueError("Shorten the blocks to fit Analyze's 16 MiB limit")
    expected = reference(job, params)
    result = run(program, job, params, "analyze.decode.speech_envelope")
    verify(result, expected)
    scores = result["retrieval"]
    arm = dict(training_listener=train[2]["listener"], shifted=shift,
               **{k: scores[k] for k in ("ranks", "retrieved_utterances", "target_correlations", *GROUPS)})
    if model is None:
        return arm, None, None
    language, combined = combine(candidate_scores(job, result, params), job["retrieval"], model)
    combined.update(training_listener=train[2]["listener"], shifted=shift)
    return arm, language, combined


def add_errors(report, reference_path):
    """Open transcripts only after all participants' predictions and controls have been verified."""
    raw = reference_path.read_bytes()
    report["transcripts_sha256"] = hashlib.sha256(raw).hexdigest()
    if "language_model" in report and report["language_model"]["transcripts_sha256"] != report["transcripts_sha256"]:
        raise ValueError("Transcript digest differs from the frozen language prior")
    data = json.loads(raw)
    gallery = report["protocol"]["gallery"]
    if (set(data) != {"utterances", "gallery"} or not isinstance(data["utterances"], list)
            or [identifier(v) for v in data["utterances"]] != [row["utterance"] for row in gallery]):
        raise ValueError("List transcript utterance IDs in the prespecified gallery order")
    if len(data["gallery"]) != len(gallery):
        raise ValueError("Require one transcript per gallery candidate")
    index = {item["utterance"]: i for i, item in enumerate(gallery)}
    speaker = report["protocol"]["training"]["speaker"]
    for row in report["listeners"]:
        targets = [index[q["utterance"]] for q in row["queries"]]
        groups = {name: [] for name in GROUPS}
        for i, target in enumerate(targets):
            groups[GROUPS[gallery[target]["speaker"] != speaker]].append(i)
        for arm in row["arms"].values():
            winners = [None if u is None else index[u] for u in arm["retrieved_utterances"]]
            errors = transcripts(dict(gallery=data["gallery"]), targets, winners, groups)["retrieved"]
            for name in GROUPS:
                if errors[name]:
                    arm[name].update(errors[name])


def summarize(rows, draws, seed):
    """Average listeners equally. Resample whole pairs to preserve shared model and test dependencies."""
    if not rows or len(rows) % 2 or type(draws) is not int or draws < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Supply complete listener pairs, positive bootstrap draws and a nonnegative seed")
    pairs = len(rows) // 2
    summary = {}
    for group in GROUPS:
        exemplar = rows[0]["arms"]["within_listener"][group]
        if exemplar is None:
            summary[group] = None
            continue
        metrics = ["top1", "topK"]
        if "wer" in exemplar:
            metrics += ["per", "wer"]
        arm_names = list(rows[0]["arms"])
        values = np.asarray([[[r["arms"][arm][group][key] for key in metrics] for arm in arm_names] for r in rows])
        if not np.isfinite(values).all():
            raise ValueError("Expected finite scores for each listener and control")
        arms = dict(zip(arm_names, values.transpose(1, 0, 2), strict=True))
        arms["within_minus_cross"] = arms["within_listener"] - arms["cross_listener"]
        for name in ("within_listener", "cross_listener"):
            arms[name + "_minus_shifted"] = arms[name] - arms[name + "_shifted"]
            if "language_only" in arms:
                combined = name + "_combined"
                arms[combined + "_minus_neural"] = arms[combined] - arms[name]
                arms[combined + "_minus_language"] = arms[combined] - arms["language_only"]
                arms[combined + "_minus_shifted"] = arms[combined] - arms[combined + "_shifted"]
        if "language_only" in arms:
            arms["combined_within_minus_cross"] = arms["within_listener_combined"] - arms["cross_listener_combined"]
        paired = np.stack(list(arms.values()), axis=1).reshape(pairs, 2, -1).mean(axis=1)
        limits = None
        if pairs > 1:
            rng = np.random.default_rng(seed)
            means = np.empty((draws, paired.shape[1]))
            batch = max(1, 1000000 // paired.size)
            for start in range(0, draws, batch):
                count = min(batch, draws - start)
                means[start:start + count] = paired[rng.integers(pairs, size=(count, pairs))].mean(axis=1)
            limits = np.percentile(means, [2.5, 97.5], axis=0)
        scores = summary[group] = {}
        for i, (name, measurements) in enumerate(arms.items()):
            scores[name] = {key: dict(mean=float(measurements[:, j].mean()),
                                      pair_bootstrap_95=None if limits is None else limits[:, i*len(metrics)+j].tolist())
                            for j, key in enumerate(metrics)}
    return dict(pairs=pairs, listeners=len(rows), scores=summary)


def benchmark(study, program, draws, seed):
    spec = load(study)
    params = spec["params"]
    if (set(params) != {"first_lag", "last_lag", "warmup", "ridge"}
            or any(type(params[key]) is not int for key in ("first_lag", "last_lag", "warmup"))
            or type(params["ridge"]) not in (int, float)):
        raise ValueError("Specify first_lag, last_lag, warmup and ridge for the cohort")
    protocol = {}
    people, recordings = set(), set()
    report = dict(schema="mne-cpp/speech-retrieval-pairs-1", reviewed=False, study_sha256=digest(study),
                  mne=mne.__version__, numpy=np.__version__, params=params, draws=draws, seed=seed,
                  protocol=protocol, listeners=[])
    model = None
    if "language_model" in spec:
        if "transcripts" not in spec:
            raise ValueError("Provide the frozen gallery transcripts for language-model comparisons")
        model = report["language_model"] = language_model(study.parent, spec["language_model"])
        report["language_model_provenance_verified"] = False
    for i, pair in enumerate(spec["pairs"]):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Prespecify two distinct listeners per pair")
        members = [listener(study.parent, entry, params, protocol, people, recordings) for entry in pair]
        size = protocol["window_samples"]
        if size // 2 <= params["last_lag"] - params["first_lag"]:
            raise ValueError("Use a clip longer than twice the lag span for the shifted control")
        for test, partner in (members, members[::-1]):
            row = test[2]
            row.update(pair=i, arms={})
            for name, train in (("within_listener", test), ("cross_listener", partner)):
                for shift in (False, True):
                    suffix = "_shifted" if shift else ""
                    neural, language, combined = evaluate(train, test, params, program, shift, model)
                    row["arms"][name + suffix] = neural
                    if model is not None:
                        row["arms"]["language_only"] = language
                        row["arms"][name + "_combined" + suffix] = combined
            report["listeners"].append(row)
    if not people:
        raise ValueError("Require at least one pair")
    count = len(protocol["gallery"])
    protocol.update(candidate_count=count, chance_top1=1/count, chance_topK=protocol["k"]/count,
                    shifted_samples=protocol["window_samples"]//2, lookahead_s=max(0, params["last_lag"])/protocol["sfreq"])
    if "transcripts" in spec:
        add_errors(report, study.parent / spec["transcripts"])
    report["cohort"] = summarize(report["listeners"], draws, seed)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New private report file")
    parser.add_argument("--mcp", type=Path, required=True, help="Local mne_mcp beside mne_analyze")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=349)
    args = parser.parse_args()
    try:
        if args.out.exists():
            parser.error("Choose a new private report path")
        report = benchmark(args.study, args.mcp.resolve(strict=True), args.draws, args.seed)
        encoded = json.dumps(report, indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as file:
            file.write(encoded + "\n")
        print(f"Verified {report['cohort']['listeners']} listeners. Keep the report private. Independent review remains open.")
    except (OSError, KeyError, TypeError, IndexError, ValueError, RuntimeError, OverflowError, AssertionError) as error:
        parser.error(str(error))
