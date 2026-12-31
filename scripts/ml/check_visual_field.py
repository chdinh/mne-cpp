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
    raw = mne.io.read_raw_fif(raw_path, preload=False, verbose=False)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mcp", type=Path, help="Local mne_mcp executable beside mne_analyze")
    source.add_argument("--result", type=Path, help="Completed Analyze job result JSON")
    args = parser.parse_args()
    try:
        path = args.raw.resolve(strict=True)
        result = json.loads(args.result.read_text(encoding="utf-8")) if args.result else analyze(args.mcp.resolve(strict=True), path)
        check(path, result)
    except (OSError, KeyError, ValueError, AssertionError, RuntimeError) as error:
        print(f"Visual-field check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
