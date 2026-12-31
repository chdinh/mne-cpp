#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare native EEG/MEG attention scores and paired listener uncertainty across window durations."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import mne
import numpy as np

if __package__:
    from .check_speech_pcm import from_recording, reference, selected_digest, verify
    from .run_decoding import run
    from .sensor_trials import check_sensor_trials
else:
    from check_speech_pcm import from_recording, reference, selected_digest, verify
    from run_decoding import run
    from sensor_trials import check_sensor_trials


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def summarize(listeners, draws, seed):
    """Resample listeners once per draw, keeping every duration and control paired."""
    if not listeners or type(draws) is not int or draws < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Provide at least one listener, positive bootstrap draws and a nonnegative seed")
    n = len(listeners)

    def estimate(values):
        if any(value is None for value in values):
            return None
        values = np.asarray(values, dtype=float)
        limits = None
        if n > 1:
            # Restart the generator so all metrics use exactly the same listener draws.
            rng = np.random.default_rng(seed)
            means = []
            remaining = draws
            while remaining:
                batch = min(remaining, max(1, 1000000 // n))
                index = rng.integers(n, size=(batch, n))
                means.extend(values[index].mean(axis=1))
                remaining -= batch
            limits = np.percentile(means, [2.5, 97.5]).tolist()
        return dict(mean=float(values.mean()), listener_bootstrap_95=limits)

    results = []
    for i, size in enumerate(listeners[0]["attention"]):
        scores = [person["attention"][i] for person in listeners]
        row = dict(window_samples=size["window_samples"], duration_s=size["duration_s"],
                   listeners_with_paired_windows=sum(r["paired_windows"] > 0 for r in scores))
        for metric in ("balanced_accuracy", "attended_r", "ignored_r", "shuffled_r"):
            row[metric] = estimate([r[metric] for r in scores])
        for control in ("ignored", "shuffled"):
            row["attended_minus_" + control] = estimate([
                r["attended_r"] - r[control + "_r"] if r["paired_windows"] else None for r in scores])
        # Treat subtraction as a paired contrast only when both branches include the same windows.
        # Balanced accuracy keeps abstentions. Correlations can omit different constant predictions.
        matched = []
        for person in listeners:
            control = person.get("lag_sign_control", {})
            if control.get("status") != "evaluated":
                continue
            for forward, reverse in zip(control["requested"]["attention"], control["reversed"]["attention"], strict=True):
                if forward["window_samples"] == size["window_samples"]:
                    matched.append((forward, reverse))
        row["lag_control_listeners"] = len(matched)
        row["requested_minus_reversed_balanced_accuracy"] = None
        row["requested_minus_reversed_attended_r"] = None
        if len(matched) == n:
            row["requested_minus_reversed_balanced_accuracy"] = estimate([
                a["balanced_accuracy"] - b["balanced_accuracy"] for a, b in matched])
            row["requested_minus_reversed_attended_r"] = estimate([
                a["attended_r"] - b["attended_r"]
                if a["paired_windows"] == b["paired_windows"] == sum(a["windows"]) else None
                for a, b in matched])
        results.append(row)
    return results


def scored_windows(samples, begin, attention, params, *, matched=False):
    """Yield the uncentered sensor support of each complete lagged attention decision."""
    left = params["warmup"] + max(0, params["first_lag"])
    right = min(0, params["last_lag"])
    first, last = params["first_lag"], params["last_lag"]
    margin = max(abs(first), abs(last))
    for size in attention["window_samples"]:
        for row in attention["intervals"]:
            for t in range(row["begin"] - begin, row["end"] - begin - size + 1, size):
                yield samples[:, t + left:t + size + right]
                if matched and size >= params["warmup"] + 2 * margin + 3:
                    start = t + params["warmup"] + margin
                    stop = t + size - margin
                    yield samples[:, start+first:stop+last]
                    yield samples[:, start-last:stop-first]


def benchmark(study, program, draws, seed):
    """Verify all per-listener outputs before aggregation, withholding raw measurements from the report."""
    specification = json.loads(study.read_text(encoding="utf-8"))
    params = specification["params"]
    if set(params) != {"first_lag", "last_lag", "warmup", "ridge"}:
        raise ValueError("Supply the common first_lag, last_lag, warmup and ridge parameters")
    report = dict(schema="mne-cpp/speech-attention-benchmark-1", reviewed=False, params=params,
                  draws=draws, seed=seed, mne=mne.__version__, numpy=np.__version__, study_sha256=sha256(study),
                  listeners=[], uncertainty="Percentile bootstrap across listeners, paired by duration and control")
    people, recordings, calibration, evaluation = set(), set(), set(), set()
    source_ids = {}
    for row in specification["listeners"]:
        raw = study.parent / row["raw"]
        plan_path = study.parent / row["plan"]
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        wavs = [study.parent / name for name in row["wav"]]
        if len(wavs) != 3:
            raise ValueError("List the calibration WAV and both held-out sources in A, B order")
        data = from_recording(raw, plan, *wavs)
        expected = reference(data, params)
        person = data["listener"]
        held = data["held_out"]
        raw_digest = sha256(raw)
        samples = np.asarray(held["data"], dtype="<f8")
        sensors = hashlib.sha256(samples).hexdigest()
        if person in people or raw_digest in recordings or sensors in recordings:
            raise ValueError("Use one distinct held-out recording per independent listener")
        people.add(person)
        recordings.update((sensors, raw_digest))
        windows = scored_windows(samples, held["begin"], data["attention"], params,
                                 matched=expected["lag_sign_control"]["status"] == "evaluated")
        check_sensor_trials(held["channels"], windows, recordings)
        protocol = {k: data[k] for k in ("sfreq", "unit", "max_drift_ppm")}
        protocol.update(channels=held["channels"], window_samples=data["attention"]["window_samples"],
                        recorded_cues="cues" in plan)
        if protocol != report.setdefault("protocol", protocol):
            raise ValueError("Use a consistent sampling rate, channels, unit, drift bound, cue checks and window sizes")
        sources = [data["training"]["audio"], *held["candidates"]]
        digests = []
        for i, source in enumerate(sources):
            source_id = source["source_audio"]
            (evaluation if i else calibration).add(source_id)
            digests.append(selected_digest(source))
            full = hashlib.sha256(base64.b64decode(source["pcm16_le"], validate=True)).hexdigest()
            for digest in (full, digests[-1]):
                if source_ids.setdefault(digest, source_id) != source_id:
                    raise ValueError("The same PCM samples have inconsistent source IDs across listeners")
        if calibration.intersection(evaluation):
            raise ValueError("A calibration source occurs in the held-out cohort")
        if program is not None:
            result = run(program, data, params, "analyze.decode.speech_envelope")
        else:
            result = json.loads((study.parent / row["result"]).read_text(encoding="utf-8"))
        verify(result, expected)
        report["listeners"].append(dict(listener=person, plan_sha256=sha256(plan_path), recording_sha256=raw_digest,
                                         held_out_sensor_sha256=sensors, selected_pcm_sha256=digests,
                                         training_begin=data["training"]["begin"], training_end=result["training_end"],
                                         begin=result["begin"], end=result["end"], audio_sources=result["audio_sources"],
                                         intervals=data["attention"]["intervals"], attention=result["attention"],
                                         lag_sign_control=result["lag_sign_control"]))
    report["cohort"] = summarize(report["listeners"], draws, seed)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New private report file")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mcp", type=Path, help="Local mne_mcp beside mne_analyze")
    mode.add_argument("--saved", action="store_true", help="Compare saved per-listener app.job results")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=349)
    args = parser.parse_args()
    try:
        if args.out.exists():
            parser.error("Choose a new report path")
        program = args.mcp.resolve(strict=True) if args.mcp else None
        report = benchmark(args.study, program, args.draws, args.seed)
        encoded = json.dumps(report, indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as file:
            file.write(encoded + "\n")
        print(f"Verified {len(report['listeners'])} listeners. Keep {args.out} private.")
    except (OSError, KeyError, TypeError, IndexError, ValueError, RuntimeError, OverflowError, AssertionError) as error:
        parser.error(str(error))
