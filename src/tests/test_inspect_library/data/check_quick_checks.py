#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare an inspect.check.all result for a raw FIFF with MNE-Python and NumPy."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import mne
from mne.io.constants import FIFF
import numpy as np


def check(path, result):
    raw = mne.io.read_raw_fif(path, verbose=False)
    info = raw.info
    rate = info["sfreq"]
    n = int(np.floor(rate + 0.5))
    windows, remainder = divmod(raw.n_times, n)
    np.testing.assert_equal([result[k] for k in ("sfreq", "first_sample", "samples", "windows", "window_samples", "remainder_samples")],
                            [rate, raw.first_samp, raw.n_times, windows, n, remainder])
    checks = {entry["id"]: entry for entry in result["checks"]}
    np.testing.assert_equal(checks["bad_channels"]["marked"], info["bads"])
    coords = checks["coordinates"]
    for field, objects in (("channel_frames", info["chs"]), ("digitization_frames", info["dig"] or [])):
        ids, counts = np.unique([entry["coord_frame"] for entry in objects], return_counts=True)
        np.testing.assert_equal({entry["id"]: entry["count"] for entry in coords[field]}, dict(zip(ids, counts)))
    np.testing.assert_equal(coords["device_to_head"], info["dev_head_t"] is not None)
    if info["dev_head_t"] is not None:
        transform = info["dev_head_t"]
        np.testing.assert_equal((transform["from"], transform["to"]) in [(t["from"], t["to"]) for t in coords["transforms"]], True)
    hpi = checks["hpi"]
    np.testing.assert_equal(hpi["hpi_points"], sum(p["kind"] == FIFF.FIFFV_POINT_HPI for p in (info["dig"] or [])))
    frequencies = [c["coil_freq"] for b in info["hpi_meas"] for c in b["hpi_coils"] if c.get("coil_freq", 0) > 0]
    np.testing.assert_array_equal(hpi["coil_frequencies_hz"], frequencies)
    channels = {c["kind"]: i for i, c in enumerate(info["chs"]) if c["ch_name"] not in info["bads"]}
    kinds = (FIFF.FIFFV_QUAT_4, FIFF.FIFFV_QUAT_5, FIFF.FIFFV_QUAT_6)
    if all(k in channels for k in kinds):
        positions = raw.get_data([channels[k] for k in kinds])
        rotations = (FIFF.FIFFV_QUAT_1, FIFF.FIFFV_QUAT_2, FIFF.FIFFV_QUAT_3)
        if all(k in channels for k in rotations):
            fitted = np.any(np.vstack([positions, raw.get_data([channels[k] for k in rotations])]) != 0, axis=0)
            positions = positions[:, fitted]
        motion = 1000 * np.linalg.norm(positions - positions[:, :1], axis=0).max()
        np.testing.assert_allclose(hpi["max_translation_mm"], motion, rtol=1e-12)
    else:
        np.testing.assert_equal(hpi["max_translation_mm"], None)

    triggers = checks["events"]
    stim = [raw.ch_names[i] for i in mne.pick_types(info, meg=False, stim=True, exclude="bads")]
    if stim:
        channel = next(name for name in ["STI101", "STI 101", "STI 014", *stim] if name in stim)
        np.testing.assert_equal(triggers["channel"], channel)
        events = mne.find_events(raw, stim_channel=channel, consecutive=True, initial_event=True, shortest_event=1, verbose=False)
        codes, counts = np.unique(events[:, 2], return_counts=True)
        np.testing.assert_equal({e["code"]: e["count"] for e in triggers["counts"]}, dict(zip(codes, counts)))
        np.testing.assert_equal(triggers["total"], len(events))
        if len(events):
            np.testing.assert_equal(triggers["first_sample"], events[0, 0])
            np.testing.assert_equal(triggers["last_sample"], events[-1, 0])
    else:
        np.testing.assert_equal(triggers["total"], None)

    segments = checks["segments"]
    spectrum = {(r["type"], r["target_hz"]): r for r in checks["line_noise"]["spectrum"]}
    checked = 0
    findings = []
    candidates = {}
    flat_total = noisy_total = 0
    for kind, threshold, unit in (("grad", 4e-10, "T/m"), ("mag", 4e-12, "T"), ("eeg", 150e-6, "V")):
        picks = mne.pick_types(info, meg=kind if kind != "eeg" else False, eeg=kind == "eeg", exclude="bads")
        if not len(picks) or not windows:
            continue
        data = raw.get_data(picks, stop=n * windows)
        peak = np.ptp(data.reshape(len(picks), windows, n), axis=2)
        flat, noisy = (peak == 0).sum(axis=1), (peak > threshold).sum(axis=1)
        flat_total += flat.sum()
        noisy_total += noisy.sum()
        for row in np.flatnonzero((flat + noisy) * 2 >= windows):
            candidates[raw.ch_names[picks[row]]] = (flat[row], noisy[row])
        for row, index in zip(*np.where((peak == 0) | (peak > threshold))):
            findings.append((raw.first_samp + n * index, picks[row], unit, peak[row, index]))
        psd, freqs = mne.time_frequency.psd_array_welch(
            data, sfreq=rate, n_fft=n, n_per_seg=n, n_overlap=0, window="hamming", remove_dc=True, verbose=False)
        power = psd.mean(axis=0)
        for hz in (50, 60):
            k = round(hz * n / rate)
            if 2 * (k + 2) >= n:
                continue
            entry = spectrum[kind, hz]
            ref = power[[k - 2, k + 2]].mean()
            np.testing.assert_equal(entry["unit"], f"({unit})²/Hz")
            np.testing.assert_allclose([entry["bin_hz"], entry["psd"], entry["reference_psd"]],
                                       [freqs[k], power[k], ref], rtol=1e-10, atol=0)
            if power[k] > 0 and ref > 0:
                np.testing.assert_allclose(entry["excess_db"], 10 * np.log10(power[k] / ref), rtol=0, atol=1e-9)
            else:
                np.testing.assert_equal(entry["excess_db"], None)
            checked += 1
    np.testing.assert_equal(len(spectrum), checked)
    np.testing.assert_equal((segments["flat"], segments["noisy"]), (flat_total, noisy_total))
    np.testing.assert_equal({c["channel"]: (c["flat"], c["noisy"]) for c in checks["bad_channels"]["candidates"]}, candidates)
    np.testing.assert_equal(segments["truncated"], len(findings) > 64)
    for entry, (start, row, unit, peak) in zip(segments["examples"], sorted(findings)[:64], strict=True):
        np.testing.assert_equal([entry[k] for k in ("first_sample", "last_sample", "channel", "kind", "unit")],
                                [start, start + n - 1, raw.ch_names[row], "flat" if peak == 0 else "noisy", unit])
        np.testing.assert_allclose(entry["peak_to_peak"], peak, rtol=1e-12, atol=0)
    print(f"{path.name} matched MNE-Python {mne.__version__} across {windows} windows and {checked} line bins "
          f"({flat_total} flat, {noisy_total} noisy channel windows, {len(candidates)} candidates, {triggers['total']} triggers)")


def synthetic(path):
    """Include channels missing from sample, known motion, a mains tone and trigger changes."""
    info = mne.create_info(["LOC X", "LOC Y", "LOC Z", "EEG 001", "EEG 002", "EEG 003", "STI 014"],
                           256, ["misc"] * 3 + ["eeg"] * 3 + ["stim"])
    for i, kind in enumerate([FIFF.FIFFV_QUAT_4, FIFF.FIFFV_QUAT_5, FIFF.FIFFV_QUAT_6]):
        info["chs"][i]["kind"] = kind
    info["bads"] = ["EEG 003"]
    signals = np.zeros((7, 788))
    signals[0] = 0.1
    signals[0, 500:] += 0.003
    signals[1, 500:] += 0.004
    signals[3] = 1e-5 * np.sin(2 * np.pi * 50 * np.arange(788) / 256) + np.random.default_rng(42).standard_normal(788) * 1e-7
    signals[4, 512:] = signals[3, 512:]
    signals[6, :3] = 1
    signals[6, 3:7] = 3
    signals[6, 7:9] = 2
    signals[6, 770:780] = 5
    mne.io.RawArray(signals, info, first_samp=700, verbose=False).save(path, fmt="double", verbose=False)


def run(program, path, output=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "workflows"))
    from run_scenarios import McpSession

    class InspectSession(McpSession):
        def request(self, method, params):
            # MCP JSON is UTF-8 even when the Windows console uses a legacy code page.
            if method == "initialize":
                self.process.stdout.reconfigure(encoding="utf-8")
            return super().request(method, params)

    with tempfile.TemporaryDirectory(prefix="mne-checks-") as directory:
        root = Path(directory)
        session = InspectSession(program, root, root, 120, extra_arguments=["--read-root", str(path.parent)])
        try:
            def call(command, **params):
                reply = session.call("mne_app_inspect", command, params)
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply["result"]
            call("inspect.library.open", folder=str(path.parent))
            if output is None:
                return call("inspect.check.all", item=path.name)
            report = call("inspect.check.report", items=[path.name])
            if report["failed"]:
                raise RuntimeError(report["recordings"][0]["error"])
            output.mkdir(parents=True, exist_ok=True)
            (output / "checks.html").write_text(report["html"], encoding="utf-8")
            (output / "checks.json").write_text(json.dumps(report["recordings"][0], indent=2), encoding="utf-8")
            return report["recordings"][0]
        finally:
            session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mcp", type=Path, help="Local mne_mcp beside mne_inspect")
    source.add_argument("--result", type=Path, help="Saved inspect.check.all result")
    parser.add_argument("--export", type=Path, help="Save the sample report as checks.html and checks.json in this directory")
    args = parser.parse_args()
    if args.export and not args.mcp:
        parser.error("--export requires --mcp")
    path = args.raw.resolve(strict=True)
    result = json.loads(args.result.read_text(encoding="utf-8")) if args.result else run(args.mcp.resolve(strict=True), path, args.export)
    check(path, result)
    if args.mcp:
        with tempfile.TemporaryDirectory(prefix="mne-check-motion-") as directory:
            generated = Path(directory) / "synthetic_raw.fif"
            synthetic(generated)
            observed = run(args.mcp.resolve(strict=True), generated)
            check(generated, observed)
            checks = {entry["id"]: entry for entry in observed["checks"]}
            np.testing.assert_allclose(checks["hpi"]["max_translation_mm"], 5.0, atol=1e-12, rtol=0)
            np.testing.assert_equal(checks["line_noise"]["warning"], True)
            np.testing.assert_equal(checks["events"]["total"], 4)
