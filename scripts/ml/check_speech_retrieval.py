#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Independently verify lagged speech retrieval, transcript errors and source-cluster intervals."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .check_speech_pcm import align_source, load_source, selected_digest, verify
    from .speech_recording import read_sensor_blocks, recorded_cues
    from .run_decoding import run
    from .score_speech_listening import edits
else:
    from check_speech_pcm import align_source, load_source, selected_digest, verify
    from speech_recording import read_sensor_blocks, recorded_cues
    from run_decoding import run
    from score_speech_listening import edits


EXAMPLE = Path(__file__).resolve().parents[2] / "src/tests/workflows/mne-analyze/speech-retrieval.json"
GROUPS = ("within_speaker", "cross_speaker")


def identifier(value):
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError("Use unsigned 32-bit listener, utterance, sound source, speaker and token IDs")
    return value


def from_recording(path, plan, folder, params):
    """Align a private single-listener recording with a fixed, independently measured clip gallery."""
    return recording_inputs(path, plan, folder, params)[0]


def recording_inputs(path, plan, folder, params):
    """Also retain uncentered test samples for a model calibrated on another listener."""
    listener = identifier(plan["listener"])
    length = plan["window_samples"]
    training, test = plan["training"], plan["held_out"]
    gallery = plan["gallery"]
    _, unit, rate, train, held = read_sensor_blocks(path, plan)
    if (type(length) is not int or not 3 <= length <= test["end"]-test["begin"] or len(gallery) < 2
            or len(gallery)*(test["end"]-test["begin"]) > 16777216):
        raise ValueError("Check gallery size and common window_samples against the held-out block")
    items = [training, *gallery]
    codes = {identifier(row["utterance"]): row["code"] for row in items}
    if (len(codes) != len(items) or len(set(codes.values())) != len(items)
            or not all(type(v) is int and 0 < v < 2**31 for v in codes.values())):
        raise ValueError("Use distinct utterance IDs and a unique positive trigger code per utterance")
    queries = plan["queries"]
    expected = [(q["begin"], codes[q["utterance"]]) for q in queries]
    for block, events in ((training, [(training["begin"], training["code"])]), (test, expected)):
        if recorded_cues(path, plan["stim_channel"], block, set(codes.values())) != events:
            raise ValueError("Utterance IDs and onsets must match the recorded stimulus transitions")
    full_sources = {}
    selected = set()
    rows = []
    audio, clocks = [], []
    envelopes = []
    for i, row in enumerate(items):
        source_id = identifier(row["source_audio"])
        meta = dict(source_audio=source_id, anchors=row["anchors"])
        source = load_source(meta, folder / row["wav"])
        begin, samples = (0, length) if i else (train["begin"], len(train["data"][0]))
        rms, clock = align_source(source, begin, samples, rate, plan["max_drift_ppm"])
        clocks.append(clock)
        digest = hashlib.sha256(base64.b64decode(source["pcm16_le"], validate=True)).hexdigest()
        clip = selected_digest(source)
        if (any(full_sources.setdefault(key, source_id) != source_id for key in (clip, digest))
                or clip in selected):
            raise ValueError("Do not reuse selected PCM or assign one recording to different source IDs")
        selected.add(clip)
        audio.append(dict(sfreq=source["sfreq"], pcm_sha256=digest, clip_sha256=clip))
        envelopes.append(rms)
        rows.append(dict(utterance=row["utterance"], source_audio=source_id, speaker=identifier(row["speaker"])))
    first, last, warm = (params[k] for k in ("first_lag", "last_lag", "warmup"))
    start = warm + max(0, -first)
    stop = len(envelopes[0]) - max(0, last)
    if first > last or warm < 0 or stop - start < 3 or length - start - max(0, last) < 3:
        raise ValueError("Each clip needs three valid frames after trimming warmup and lag context")
    # Use only the sensor samples and targets supporting complete calibration windows.
    offsets = np.mean(np.asarray(train["data"])[:, start+first:stop+last], axis=1, keepdims=True)
    retained = dict(audio=audio, clocks=clocks, offsets=offsets, raw_held=np.asarray(held["data"]))
    for name, block in (("training", train), ("held_out", held)):
        samples = np.asarray(block["data"], dtype="<f8")[np.argsort(block["channels"])]
        retained[name + "_sha256"] = hashlib.sha256(samples).hexdigest()
        block["data"] = (np.asarray(block["data"]) - offsets).tolist()
    valid = envelopes[0][start:stop]
    if np.ptp(valid) == 0:
        raise ValueError("Calibration RMS is constant on the training support")
    train["envelope"] = (envelopes[0] - valid.mean()).tolist()
    held["candidates"] = [envelope.tolist() for envelope in envelopes[1:]]
    retrieval = dict(training=rows[0], training_listener=listener, test_listener=listener,
                     gallery=rows[1:], queries=queries, k=plan["k"])
    data = dict(schema="mne-analyze/speech-envelope-1", unit=unit, sfreq=rate, training=train,
                held_out=held, retrieval=retrieval)
    if "transcripts" in plan:
        data["transcripts"] = plan["transcripts"]
    return data, retained


def transcripts(data, targets, winners, groups):
    """Sum edits over each group before dividing, retaining the full deletion cost for abstentions."""
    gallery = data["gallery"]
    if set(data) not in ({"gallery"}, {"gallery", "neural_only", "language_only", "combined"}):
        raise ValueError("Provide all three transcript controls or none")
    for mode, rows in data.items():
        if mode != "gallery" and len(rows) != len(targets):
            raise ValueError("Use one prediction per query")
        for row in rows:
            if set(row) != {"phonemes", "words"}:
                raise ValueError("Supply both phonemes and words")
            for seq in row.values():
                if not isinstance(seq, list) or len(seq) > 2048 or (not seq and mode == "gallery"):
                    raise ValueError("Require nonempty reference tokens and at most 2048 tokens per sequence")
                for token in seq:
                    identifier(token)
    silence = dict(phonemes=[], words=[])
    predictions = {"retrieved": [gallery[w] if w is not None else silence for w in winners]}
    predictions.update({name: rows for name, rows in data.items() if name != "gallery"})
    result = {}
    for mode, rows in predictions.items():
        remaining = 16777216
        totals = result[mode] = {}
        for group, indices in groups.items():
            total = {}
            for key, name, rate in (("phonemes", "phoneme_edits", "per"), ("words", "word_edits", "wer")):
                total[key] = total[name] = 0
                for i in indices:
                    truth, guess = gallery[targets[i]][key], rows[i][key]
                    remaining -= len(truth) * len(guess)
                    if remaining < 0:
                        raise ValueError("Token alignment exceeds the per-comparison work limit")
                    total[key] += len(truth)
                    total[name] += edits(truth, guess)
                if total[key]:
                    total[rate] = total[name] / total[key]
            totals[group] = total if indices else None
    return result


def normalized(values):
    centered = values - values.mean(axis=1, keepdims=True)
    lengths = np.linalg.norm(centered, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths == 0).any() or (np.ptp(values, axis=1) == 0).any():
        raise ValueError("Undefined correlation for constant or nonfinite signals")
    return centered / lengths


def compare_embeddings(data, params, baseline, targets, groups):
    """Score only supplied vectors, with the envelope decoder's exact gallery and sensor support."""
    from scipy.spatial.distance import cdist

    spec = data["retrieval"]
    models = data["embeddings"]
    if not isinstance(models, dict) or not models or not set(models) <= {"contrastive", "hierarchical"}:
        raise ValueError("Supply contrastive or hierarchical embeddings, or both")
    left = params["warmup"] + max(0, params["first_lag"])
    right = baseline["window_samples"] + min(0, params["last_lag"])
    sensor_times = [dict(begin=q["begin"] + left, end=q["begin"] + right) for q in spec["queries"]]
    clips = [dict(utterance=c["utterance"], source_audio=c["source_audio"]) for c in spec["gallery"]]
    metadata = dict(training=spec["training"], training_listener=spec["training_listener"],
                    test_listener=spec["test_listener"], channels=data["training"]["channels"],
                    sfreq=data["sfreq"], unit=data["unit"])

    def checked_matrix(rows, identities, dimensions):
        if len(rows) != len(identities):
            raise ValueError("Match each speech embedding to exactly one candidate or observation")
        for row, expected in zip(rows, identities):
            if (set(row) != {*expected, "vector"} or any(type(row[k]) is not int or row[k] != v
                                                        for k, v in expected.items())):
                raise ValueError("Check ordered gallery sources and original embedding sensor intervals")
            if any(type(x) not in (int, float) for x in row["vector"]):
                raise ValueError("Supply real embedding components")
        values = np.asarray([row["vector"] for row in rows], dtype=float)
        if values.shape != (len(rows), dimensions) or not np.isfinite(values).all() or not values.any(axis=1).all():
            raise ValueError("Use finite, nonzero speech embeddings of equal dimension")
        return values / np.max(np.abs(values), axis=1, keepdims=True)

    result = {}
    for kind, supplied in models.items():
        if (set(supplied) != {*metadata, "model", "gallery", "queries"}
                or any(supplied[k] != v for k, v in metadata.items())
                or type(supplied["sfreq"]) not in (int, float)):
            raise ValueError("Match the speech calibration, listeners, channels, rate and units")
        for key in ("training_listener", "test_listener"):
            identifier(supplied[key])
        for value in supplied["training"].values():
            identifier(value)
        model = supplied["model"]
        text = ("name", "revision", "preprocessing")
        if (set(model) != {*text, "weights_sha256"}
                or not all(isinstance(model[k], str) and model[k].strip() and len(model[k].encode()) <= 1024 for k in text)
                or not isinstance(model["weights_sha256"], str) or len(model["weights_sha256"]) != 64
                or not set(model["weights_sha256"]) <= set("0123456789abcdef")):
            raise ValueError("Pin the external model, revision, preprocessing and weights_sha256")
        dimensions = len(supplied["gallery"][0]["vector"])
        if not 2 <= dimensions <= 4096 or dimensions * len(clips) * len(sensor_times) > 16777216:
            raise ValueError("Check speech embedding dimensions and comparison size")
        gallery = checked_matrix(supplied["gallery"], clips, dimensions)
        neural = checked_matrix(supplied["queries"], sensor_times, dimensions)
        scores = 1. - cdist(neural, gallery, metric="cosine")
        truth = scores[np.arange(len(targets)), targets]
        ranks = np.sum(scores >= truth[:, None] - 1e-12, axis=1)
        winners = [int(np.argmax(row)) if np.count_nonzero(row >= row.max()-1e-12) == 1 else None for row in scores]
        comparison = dict(model=model, dimensions=dimensions, ranks=ranks.tolist(), target_cosines=truth.tolist(),
                          retrieved_utterances=[clips[i]["utterance"] if i is not None else None for i in winners])
        for group, indices in groups.items():
            comparison[group] = None
            if indices:
                one = float(np.mean(ranks[indices] == 1))
                top = float(np.mean(ranks[indices] <= spec["k"]))
                comparison[group] = dict(trials=len(indices), top1=one, topK=top,
                                         top1_minus_envelope=one-baseline[group]["top1"],
                                         topK_minus_envelope=top-baseline[group]["topK"])
        if "transcripts" in data:
            labels = dict(gallery=data["transcripts"]["gallery"])
            comparison["transcript_errors"] = transcripts(labels, targets, winners, groups)["retrieved"]
        result[kind] = comparison
    return result


def reference(data, params):
    """Solve augmented ridge regression, then rank each observation without adjacent sensor context."""
    train, test, spec = data["training"], data["held_out"], data["retrieval"]
    rate, channels = data["sfreq"], train["channels"]
    first, last, warm = (params[k] for k in ("first_lag", "last_lag", "warmup"))
    if (data["schema"] != "mne-analyze/speech-envelope-1" or data["unit"] not in ("V", "T", "T/m")
            or not np.isfinite(rate) or rate <= 0 or channels != test["channels"] or not 1 <= len(channels) <= 128
            or len(set(channels)) != len(channels) or not all(isinstance(c, str) and c for c in channels)):
        raise ValueError("Check common sensor names, physical units and sampling rate")
    if (not all(type(v) is int for v in (first, last, warm)) or not -16383 <= first <= last <= 16383
            or not 0 <= warm <= 16383 or (last-first+1) * len(channels) > 256
            or not np.isfinite(params["ridge"]) or params["ridge"] <= 0):
        raise ValueError("Use up to 256 channel-lag pairs, valid warmup and a positive ridge penalty")
    start = warm + max(0, -first)
    stop = max(0, last)

    def design(block):
        values = np.asarray(block["data"], float)
        if (type(block["begin"]) is not int or block["begin"] < 0 or values.ndim != 2 or not np.isfinite(values).all()
                or values.shape[0] != len(channels) or not start+stop+2 <= values.shape[1] <= 16384):
            raise ValueError("Require a finite, nonnegative-clock block with complete lag windows")
        windows = np.arange(start, values.shape[1]-stop)[:, None] + np.arange(first, last+1)
        return values[:, windows].transpose(1, 0, 2).reshape(len(windows), -1)

    x, z = design(train), design(test)
    y = np.asarray(train["envelope"], float)
    if y.shape != (len(train["data"][0]),) or not np.isfinite(y).all() or train["begin"] + len(y) > test["begin"]:
        raise ValueError("Separate the calibration block and provide one finite training target per sample")
    penalty = np.eye(x.shape[1]) * np.sqrt(params["ridge"])
    weights = np.linalg.lstsq(np.vstack([x, penalty]),
                              np.r_[y[start:start+len(x)], np.zeros(len(penalty))], rcond=None)[0]
    envelope = z @ weights
    begin = test["begin"] + start
    result = dict(training_end=train["begin"] + len(y), begin=begin, end=begin + len(z), sfreq=rate, channels=channels,
                  unit=data["unit"], lookahead_s=max(0, last)/rate, envelope=envelope.tolist(), **params)
    if "audio_clock" in data:
        result["audio_clock"] = {}
        for name in ("training", "held_out"):
            pairs = data["audio_clock"][name]
            if not all(len(pair) == 2 and type(pair[0]) is int for pair in pairs):
                raise ValueError("Require integer sensor samples and times in seconds")
            sample = np.array([a - data[name]["begin"] for a, _ in pairs])
            time = np.array([b for _, b in pairs])
            error = time * rate - sample
            if (len(sample) < 2 or sample[0] != 0 or sample[-1] != len(data[name]["data"][0])-1
                    or not (np.diff(sample) > 0).all() or not (np.diff(time) > 0).all()
                    or not (np.abs(error) < 0.5).all()):
                raise ValueError("Clock anchors must cover each block in order with under half a sample of error")
            result["audio_clock"][name] = dict(anchors=len(pairs), offset_samples=float(error[0]),
                                              max_error_samples=float(np.max(np.abs(error))),
                                              drift_ppm=float((error[-1] - error[0]) / sample[-1] * 1e6))
    gallery, queries, k = spec["gallery"], spec["queries"], spec["k"]
    pool, samples = len(gallery), len(test["data"][0])
    candidates = np.asarray(test["candidates"], float)
    if (not queries or pool < 2 or type(k) is not int or not 1 <= k <= pool or samples*pool > 16777216
            or candidates.ndim != 2 or candidates.shape[0] != pool or candidates.shape[1] < start+stop+3
            or not np.isfinite(candidates).all()):
        raise ValueError("Require a common gallery with three or more valid samples per candidate and a valid k")
    for item in [spec["training"], *gallery]:
        for key in ("utterance", "source_audio", "speaker"):
            identifier(item[key])
    ids = {row["utterance"]: i for i, row in enumerate(gallery)}
    if (len(ids) != pool or spec["training"]["utterance"] in ids
            or spec["training"]["source_audio"] in {row["source_audio"] for row in gallery}):
        raise ValueError("Require unique utterance IDs and hold out the entire calibration recording")
    length = candidates.shape[1]
    count = length - start - stop
    groups = {name: [] for name in GROUPS}
    targets, segments = [], []
    end = test["begin"]
    for i, query in enumerate(queries):
        offset = query["begin"]
        if (type(offset) is not int or not end <= offset <= test["begin"] + samples - length
                or identifier(query["utterance"]) not in ids):
            raise ValueError("Require distinct complete ordered observations with known utterance IDs")
        end = offset + length
        target = ids[query["utterance"]]
        groups[GROUPS[gallery[target]["speaker"] != spec["training"]["speaker"]]].append(i)
        targets.append(target)
        frame = offset - test["begin"]
        segments.append(envelope[frame:frame+count])
    scores = normalized(np.stack(segments)) @ normalized(candidates[:, start:start+count]).T
    truth = scores[np.arange(len(queries)), targets]
    ranks = np.sum(scores >= truth[:, None] - 1e-12, axis=1)
    winners = [int(np.argmax(row)) if np.count_nonzero(row >= row.max()-1e-12) == 1 else None for row in scores]
    result["retrieval"] = dict(manifest=spec, candidate_count=pool, window_samples=length,
                               same_listener=identifier(spec["training_listener"]) == identifier(spec["test_listener"]),
                               retrieved_utterances=[gallery[w]["utterance"] if w is not None else None for w in winners],
                               ranks=ranks.tolist(), target_correlations=truth.tolist(), chance_top1=1/pool, chance_topK=k/pool)
    for group, indices in groups.items():
        result["retrieval"][group] = (dict(trials=len(indices), top1=float(np.mean(ranks[indices] == 1)),
                                           topK=float(np.mean(ranks[indices] <= k))) if indices else None)
    if "transcripts" in data:
        if len(data["transcripts"]["gallery"]) != pool:
            raise ValueError("Provide one reference transcript per candidate")
        result["transcript_errors"] = transcripts(data["transcripts"], targets, winners, groups)
    if "embeddings" in data:
        result["external_embeddings"] = compare_embeddings(data, params, result["retrieval"], targets, groups)
    return result


def intervals(retrieval, draws, seed, baseline=None):
    """Resample complete sources with the same draw for paired model contrasts."""
    if draws < 1 or seed < 0:
        raise ValueError("Use positive bootstrap draws and a nonnegative seed")
    spec = retrieval["manifest"]
    gallery = {row["utterance"]: row for row in spec["gallery"]}
    ranks = np.asarray(retrieval["ranks"])
    hits = np.stack((ranks == 1, ranks <= spec["k"]), axis=1).astype(int)
    names = ["top1_95", "topK_95"]
    if baseline is not None:
        if baseline["manifest"] != spec or len(baseline["ranks"]) != len(ranks):
            raise ValueError("Use exactly the same observations and gallery for paired retrieval scores")
        original = np.asarray(baseline["ranks"])
        difference = hits - np.stack((original == 1, original <= spec["k"]), axis=1)
        hits = np.column_stack((hits, difference))
        names.extend(["top1_minus_envelope_95", "topK_minus_envelope_95"])
    by_source = {name: {} for name in GROUPS}
    for query, values in zip(spec["queries"], hits, strict=True):
        item = gallery[query["utterance"]]
        group = GROUPS[item["speaker"] != spec["training"]["speaker"]]
        by_source[group].setdefault(item["source_audio"], []).append(values)
    rng = np.random.default_rng(seed)
    result = {}
    for group, records in by_source.items():
        row = result[group] = dict(sources=len(records), **dict.fromkeys(names))
        if len(records) < 2:
            continue
        totals = np.array([[len(rows), *np.sum(rows, axis=0)] for rows in records.values()])
        values = []
        for _ in range(draws):
            sample = totals[rng.integers(len(records), size=len(records))].sum(axis=0)
            values.append(sample[1:] / sample[0])
        row.update(zip(names, np.percentile(values, [2.5, 97.5], axis=0).T.tolist()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Aligned JSON, default synthetic fixture")
    source.add_argument("--raw", type=Path, help="Local recording with a stimulus channel")
    parser.add_argument("--plan", type=Path, help="Measured calibration and utterance playback plan for --raw")
    parser.add_argument("--embeddings", type=Path, help="Local frozen contrastive or hierarchical speech vectors for the same split")
    parser.add_argument("--first-lag", type=int, default=1)
    parser.add_argument("--last-lag", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--ridge", type=float, default=2e-12)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=349)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mcp", type=Path, help="Local mne_mcp beside mne_analyze")
    mode.add_argument("--result", type=Path, help="Saved app.job result")
    mode.add_argument("--prepare", type=Path, help="New private folder for a native Analyze manifest")
    args = parser.parse_args()
    try:
        if bool(args.raw) != bool(args.plan):
            parser.error("Provide --raw and --plan together")
        params = dict(first_lag=args.first_lag, last_lag=args.last_lag, warmup=args.warmup, ridge=args.ridge)
        if args.raw:
            plan = json.loads(args.plan.read_text(encoding="utf-8"))
            data = from_recording(args.raw, plan, args.plan.parent, params)
        else:
            data = json.loads((args.input or EXAMPLE).read_text(encoding="utf-8"))
        if args.embeddings:
            if "embeddings" in data:
                parser.error("Choose either embedded comparisons or --embeddings")
            data["embeddings"] = json.loads(args.embeddings.read_text(encoding="utf-8"))
        expected = reference(data, params)
        if args.prepare:
            payload = json.dumps(data, allow_nan=False).encode("utf-8")
            if len(payload) > 16 * 1024**2:
                parser.error("Choose shorter intervals to fit Analyze's 16 MiB limit")
            args.prepare.mkdir(mode=0o700, parents=True, exist_ok=False)
            (args.prepare / "speech-retrieval.json").write_bytes(payload)
            print("Prepared speech-retrieval.json. Keep the aligned recording private.")
            raise SystemExit(0)
        if args.mcp:
            result = run(args.mcp.resolve(strict=True), data, params, "analyze.decode.speech_envelope")
        else:
            result = json.loads(args.result.read_text(encoding="utf-8"))
        verify(result, expected)
        retrieval = result["retrieval"]
        summary = {k: retrieval[k] for k in (*GROUPS, "same_listener", "candidate_count", "chance_top1", "chance_topK")}
        summary.update(k=data["retrieval"]["k"], draws=args.draws, seed=args.seed, reviewed=False,
                       source_bootstrap=intervals(retrieval, args.draws, args.seed))
        if "transcript_errors" in expected:
            summary["transcript_errors"] = result["transcript_errors"]
        if "external_embeddings" in expected:
            summary["external_embeddings"] = {
                name: dict(scores, source_bootstrap=intervals(dict(scores, manifest=retrieval["manifest"]), args.draws, args.seed, retrieval))
                for name, scores in result["external_embeddings"].items()
            }
        print(json.dumps(summary, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, IndexError, ValueError, RuntimeError, OverflowError, AssertionError) as error:
        parser.error(str(error))
