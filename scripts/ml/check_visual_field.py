#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare Analyze visual-field decisions on a local raw FIFF with MNE-Python and NumPy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import mne
from mne.io.constants import FIFF
import numpy as np


def check(raw_path, result):
    with mne.io.read_raw_fif(raw_path, preload=False, verbose=False) as raw:
        check_recording(raw, result)


def check_uncertainty(truth, predictions, result):
    """Mask original held-out labels directly, preserving the original order-rule predictions."""
    np.testing.assert_equal(result["method"], "paired_contiguous_block_jackknife")

    def scores(indices):
        recalls = {
            name: np.mean([np.mean(labels[indices][truth[indices] == code] == code)
                           for code in (3, 4)])
            for name, labels in predictions.items()
        }
        for control in ("pre_stimulus", "opposite_previous"):
            recalls[f"response_minus_{control}"] = recalls["response"] - recalls[control]
        return recalls

    estimates = scores(np.arange(truth.size))
    expected_widths = []
    for width in (4, 8):
        if truth.size % width or truth.size < 4 * width:
            continue
        masks = np.arange(truth.size) // width != np.arange(truth.size // width)[:, None]
        if any(np.unique(truth[mask]).size != 2 for mask in masks):
            continue
        group = result["estimates"][len(expected_widths)]
        expected_widths.append(width)
        np.testing.assert_equal(group["block_trials"], width)
        np.testing.assert_equal(group["blocks"], len(masks))
        replicates = [scores(mask) for mask in masks]
        for name, estimate in estimates.items():
            deleted = np.array([row[name] for row in replicates])
            se = np.std(deleted, ddof=0) * np.sqrt(len(deleted) - 1)
            np.testing.assert_allclose(group[name]["estimate"], estimate, rtol=0, atol=1e-14)
            np.testing.assert_allclose(group[name]["standard_error"], se, rtol=0, atol=1e-14)
            np.testing.assert_allclose(group[name]["leave_block_out"], deleted, rtol=0, atol=1e-14)
        for missing in {"reweighted_response", "reweighted_pre_stimulus"} - estimates.keys():
            np.testing.assert_equal(group[missing], None)
        difference = group["response_minus_opposite_previous"]
        print(f"{width}-trial blocks: response minus order {100 * difference['estimate']:+.4f} percentage points, "
              f"paired jackknife SE {100 * difference['standard_error']:.4f} points (one run)")
    np.testing.assert_equal([entry["block_trials"] for entry in result["estimates"]], expected_widths)
    if not expected_widths:
        print("Block uncertainty unavailable. Need at least four complete blocks and both classes after every omission.")


def check_recording(raw, result):
    rate = raw.info["sfreq"]
    np.testing.assert_equal([result[k] for k in ("sfreq", "first_sample", "samples", "unit")],
                            [rate, raw.first_samp, raw.n_times, "T/m"])
    occipital = mne.read_vectorview_selection(["Left-occipital", "Right-occipital"])
    good = mne.pick_types(raw.info, meg="grad", eeg=False, exclude="bads", selection=occipital)
    picks = sorted(raw.ch_names[i] for i in good)
    np.testing.assert_equal(len(picks), 48)
    np.testing.assert_equal(result["channels"], picks)
    for i in good:
        np.testing.assert_equal(raw.info["chs"][i]["unit"], FIFF.FIFF_UNIT_T_M)
        np.testing.assert_equal(raw.info["chs"][i]["unit_mul"], 0)

    if raw.get_channel_types(picks=["STI 014"]) != ["stim"] or "STI 014" in raw.info["bads"]:
        raise ValueError("Check STI 014 type and bad channel list")
    stim = raw.get_data(picks=["STI 014"])[0]
    if not (np.isfinite(stim).all() and (stim >= 0).all() and (stim < 2**31).all() and (stim == np.floor(stim)).all()):
        raise ValueError("Require finite nonnegative integer trigger codes")
    events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
    visual = events[np.isin(events[:, 2], [3, 4])]
    np.testing.assert_array_equal(result["event_samples"], visual[:, 0])
    np.testing.assert_array_equal(result["event_codes"], visual[:, 2])
    split = 2 * len(visual) // 3
    np.testing.assert_equal(result["training_trials"], split)
    np.testing.assert_equal(result["test_trials"], len(visual) - split)
    baseline, first, last, shift = np.floor(rate * np.array([0.1, 0.08, 0.18, 0.2]) + 0.5).astype(int)
    np.testing.assert_array_equal([result[k] for k in ("baseline_samples", "first_lag", "last_lag", "control_shift")],
                                  [baseline, first, last, shift])
    starts = visual[:, 0] - shift - baseline
    stops = visual[:, 0] + last + 1
    if starts[0] < raw.first_samp or stops[-1] > raw.last_samp + 1 or (starts[1:] < stops[:-1]).any():
        raise ValueError("Incomplete or overlapping visual trials")
    for annotation in raw.annotations:
        if not annotation["description"].casefold().startswith(("bad", "edge")):
            continue
        names = annotation.get("ch_names", ())
        if names and not set(names).intersection(picks + ["STI 014"]):
            continue
        begin = round(annotation["onset"] * rate)
        end = max(begin + 1, round((annotation["onset"] + annotation["duration"]) * rate))
        if ((starts < end) & (stops > begin)).any():
            raise ValueError("BAD or EDGE annotation intersects a visual trial")
    codes = visual[:, 2]
    transitions = 2 * (codes[:-1] - 3) + (codes[1:] - 3)
    train, test = transitions[:split - 1], transitions[split - 1:]
    train_count = np.bincount(train, minlength=4)
    test_count = np.bincount(test, minlength=4)
    np.testing.assert_array_equal(result["training_transitions"], train_count)
    np.testing.assert_array_equal(result["test_transitions"], test_count)
    predictions = {"opposite_previous": 7 - codes[split - 1:-1]}
    traces = raw.get_data(picks)
    for name, delay in (("response", 0), ("pre_stimulus", shift)):
        features = np.stack([traces[:, i + first:i + last + 1].mean(axis=1) - traces[:, i - baseline:i].mean(axis=1)
                             for i in visual[:, 0] - raw.first_samp - delay])
        if not delay:
            np.testing.assert_allclose(result["first_test_pattern"], features[split], rtol=1e-10, atol=1e-23)
        centers = np.stack([features[:split][codes[:split] == code].mean(axis=0) for code in (3, 4)])
        distances = ((features[split:, None] - centers[None]) ** 2).sum(axis=2)
        predictions[name] = 3 + distances.argmin(axis=1)
        control = "reweighted_" + name
        if train_count.all():
            cells = np.stack([features[1:split][train == cell].mean(axis=0) for cell in range(4)])
            means = (cells[:2] + cells[2:]) / 2
            squared = ((features[split:, None] - means[None]) ** 2).sum(axis=2)
            if np.isfinite(squared).all() and (squared[:, 0] != squared[:, 1]).all():
                predictions[control] = 3 + squared.argmin(axis=1)
                continue
        np.testing.assert_equal(result[control], None)
    for name, labels in predictions.items():
        matrix = np.zeros((2, 2), dtype=int)
        np.add.at(matrix, (codes[split:] - 3, labels - 3), 1)
        balanced = np.mean(np.diag(matrix) / matrix.sum(axis=1))
        np.testing.assert_array_equal(result[name]["predictions"], labels)
        np.testing.assert_array_equal(result[name]["confusion"], matrix.ravel())
        np.testing.assert_allclose(result[name]["balanced_accuracy"], balanced, rtol=0, atol=1e-14)
        hits = np.bincount(test[labels == codes[split:]], minlength=4)
        np.testing.assert_array_equal(result[name]["correct_by_transition"], hits)
        score = result[name]["transition_balanced_accuracy"]
        if test_count.all():
            np.testing.assert_allclose(score, np.mean(hits / test_count), rtol=0, atol=1e-14)
        else:
            np.testing.assert_equal(score, None)
        macro = "unavailable" if score is None else f"{score:.4%}"
        print(f"{name} {matrix.tolist()}  balanced accuracy {balanced:.4%}  transition-balanced {macro}")
    check_uncertainty(codes[split:], predictions, result["uncertainty"])
    print(f"MNE-Python {mne.__version__} matched all {len(visual)} onsets and codes and {len(visual) - split} held-out predictions per model.")


def analyze(program, raw_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflows"))
    from run_scenarios import McpSession
    with tempfile.TemporaryDirectory(prefix="mne-visual-") as directory:
        root = Path(directory)
        session = McpSession(program, root, root, 120, extra_arguments=["--read-root", str(raw_path.parent)])
        try:
            def call(command, params):
                reply = session.call("mne_app_analyze", command, params)
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply["result"]
            job = call("analyze.decode.visual_field", {"file": str(raw_path)})
            status = call("app.job", {"job": str(job["job"]), "wait_s": 120})
            if status["state"] != "done":
                raise RuntimeError(status.get("error", status["state"]))
            return status["result"]
        finally:
            session.close()


def challenge(channels, decode):
    """Check a falling transition and exclusion boundaries without retaining participant measurements."""
    info = mne.create_info(list(channels) + ["STI 014"], 100, ["grad"] * 48 + ["stim"])
    traces = np.zeros((49, 330))
    traces[-1, 2:6] = [9, 9, 3, 3]  # 9 -> 3 must not count as a visual onset.
    for i, t in enumerate(range(30, 281, 50)):
        traces[-1, t:t+2] = 3 + i % 2
        traces[:-1, t+8] = 11e-12 * (-1)**i
        traces[:-1, t-12] = traces[:-1, t+8] * (-1 if i >= 4 else 1)
    raw = mne.io.RawArray(traces, info, first_samp=970, verbose=False)
    with tempfile.TemporaryDirectory(prefix="mne-visual-markers-") as directory:
        root = Path(directory)
        path = root / "triggers_raw.fif"
        raw.save(path, fmt="double", verbose=False)
        result = decode(path)
        check(path, result)
        np.testing.assert_array_equal(result["event_samples"], np.arange(1000, 1251, 50))
        for label, sample, duration in (("BAD_artifact", 248, 2), ("EDGE boundary", 200, 0)):
            raw.set_annotations(mne.Annotations([sample / 100], [duration / 100], [label]))
            path = root / f"marker-{sample}_raw.fif"
            raw.save(path, fmt="double", verbose=False)
            try:
                decode(path)
            except RuntimeError as error:
                if "annotation" not in str(error).casefold():
                    raise
            else:
                raise AssertionError(f"Native job accepted {label} at sample {970 + sample}")
        print("Rejected a BAD interval at the last response sample and an EDGE at the first control sample.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--challenge", action="store_true", help="Also test falling triggers and exclusion boundaries with --mcp")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mcp", type=Path, help="Local mne_mcp executable beside mne_analyze")
    source.add_argument("--result", type=Path, help="Completed Analyze job result JSON")
    args = parser.parse_args()
    if args.challenge and not args.mcp:
        parser.error("--challenge requires --mcp")
    try:
        path = args.raw.resolve(strict=True)
        result = json.loads(args.result.read_text(encoding="utf-8")) if args.result else analyze(args.mcp.resolve(strict=True), path)
        check(path, result)
        if args.challenge:
            challenge(result["channels"], lambda recording: analyze(args.mcp.resolve(strict=True), recording))
    except (OSError, KeyError, ValueError, AssertionError, RuntimeError) as error:
        print(f"Visual-field check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
