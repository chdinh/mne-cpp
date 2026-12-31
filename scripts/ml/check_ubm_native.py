# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare native 200 Hz Scan training and held-out event decisions with NumPy and ONNX Runtime.

This tests the seeded encoder on local MNE sample data. It does not measure pretrained accuracy.
The causal rate conversion creates a test stream only. No data is downloaded. Only --save-calibration retains fitted parameters.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import mne
import numpy as np
from scipy.signal import firwin, lfilter

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "src/tests"


def contexts(events, first, freq, count):
    """Three balanced training rounds followed by one test round on the 200 Hz clock."""
    # The causal 121-tap FIR has a 60-input-sample group delay. Pick the first grid point at or after it.
    anchors = []
    end = 0
    remaining = set(range(1, 5))
    for sample, _, label in events:
        anchor = int(np.ceil((int(sample) - first + 60) * 200 / freq))
        if label not in remaining or anchor - 400 < end or anchor + 1200 > count:
            continue
        anchors.append((anchor, int(label)))
        end = anchor + 1200
        remaining.remove(label)
        if len(anchors) == 16:
            return anchors
        if not remaining:
            remaining = set(range(1, 5))
    raise ValueError(f"Only {len(anchors)} disjoint contexts. Use the complete sample_audvis_raw.fif.")


def checked_geometry(raw, oracle, device):
    """Check all channel identities, SI units, frames and MNI305 features before binding the encoder."""
    from mne.io.constants import FIFF
    from mne.transforms import apply_trans

    names = oracle[device]["ch_names"]
    info = raw.copy().pick(names).info
    eeg = device == "eeg"
    frame = FIFF.FIFFV_COORD_HEAD if eeg else FIFF.FIFFV_COORD_DEVICE
    units = {"eeg": FIFF.FIFF_UNIT_V, "mag": FIFF.FIFF_UNIT_T, "grad": FIFF.FIFF_UNIT_T_M}
    types = info.get_channel_types()
    for ch, kind in zip(info["chs"], types, strict=True):
        if (kind not in (("eeg",) if eeg else ("mag", "grad")) or ch["unit"] != units[kind]
                or ch["unit_mul"] != 0 or ch["coord_frame"] != frame):
            raise ValueError(f"Check type, units and coordinate frame for {ch['ch_name']}.")
    positions = np.asarray(oracle[device]["features"], dtype=np.float32)
    loc = np.array([ch["loc"] for ch in info["chs"]])
    transform = np.array(oracle["fsaverage_head_to_mni305"])
    if not eeg:
        device_to_head = info["dev_head_t"]
        if (device_to_head is None or device_to_head["from"] != FIFF.FIFFV_COORD_DEVICE
                or device_to_head["to"] != FIFF.FIFFV_COORD_HEAD):
            raise ValueError("Missing or reversed device-to-head transform.")
        transform = transform @ device_to_head["trans"]
        # The gradient direction is ex. The magnetometer normal is ez. Neither receives a translation.
        grad = np.array(types) == "grad"
        axes = np.where(grad[:, None], loc[:, 3:6], loc[:, 9:12])
        np.testing.assert_array_equal(positions[:, 6:], np.column_stack((~grad, grad)))
        np.testing.assert_allclose(positions[:, 3:6], apply_trans(transform, axes, move=False), atol=1e-7, rtol=0)
    np.testing.assert_allclose(positions[:, :3], apply_trans(transform, loc[:, :3]), atol=1e-8, rtol=0)
    return names, positions


def prepare(raw, device):
    oracle = json.loads((TESTS / "test_dsp_universal_brain_python/data/ubm_preprocessing_oracle.json").read_text())
    freq = raw.info["sfreq"]
    if freq != oracle["sfreq"] or raw.n_times != oracle["n_times"]:
        raise ValueError("The recording does not match the sample geometry oracle.")
    names, positions = checked_geometry(raw, oracle, device)
    indices = np.floor(np.arange(int(raw.n_times * 200 / freq)) * freq / 200).astype(int)
    events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
    anchors = contexts(events, raw.first_samp, freq, len(indices))
    # Filter forward only. Take the last available sample on each tick of the synthetic 200 Hz clock.
    taps = firwin(121, 80, fs=freq)
    x = np.empty((len(names), len(indices)))
    # Read each time interval once. Retain the FIR support at each boundary without loading
    # an entire 306-channel recording or re-reading interleaved FIFF once per sensor group.
    for i in range(0, len(indices), 2048):
        selected = indices[i:i + 2048]
        start = max(0, int(selected[0]) - len(taps) + 1)
        block = raw.get_data(picks=names, start=start, stop=int(selected[-1]) + 1)
        x[:, i:i + len(selected)] = lfilter(taps, [1.0], block, axis=1)[:, selected - start]
    return x, names, positions, anchors


def reference(model, x, positions, events):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    lo, median, hi = np.percentile(x[:, :events[11][0] + 1200], [25, 50, 75], axis=1, keepdims=True)
    if np.any(hi <= lo):
        raise ValueError("A training channel has zero IQR.")
    capacity = session.get_inputs()[0].shape[1]
    padded = np.zeros((1, capacity, 1600), dtype=np.float32)
    geometry = np.full((1, capacity, positions.shape[1]), -.1, dtype=np.float32)
    geometry[0, :len(x)] = positions
    pooled = []
    for anchor, _ in events:
        window = (x[:, anchor - 400:anchor + 1200] - median) / (hi - lo)
        padded[0, :len(x)] = np.clip(window, -20, 20)
        tokens, = session.run(["tokens"], {"x": padded, "channel_positions": geometry})
        grid = tokens.reshape(capacity, 16, -1)[:len(x)]
        pooled.append(grid[:, 4:6].mean(axis=(0, 1), dtype=np.float64))
    train = np.array(pooled[:12])
    y = np.array([label for _, label in events[:12]])
    means = np.stack([train[y == k].mean(axis=0) for k in range(1, 5)])
    residual = train - means[y - 1]
    cov = residual.T @ residual / len(train)
    regularized = .9 * cov + .1 * np.eye(len(cov)) * np.trace(cov) / len(cov)
    delta = np.array(pooled[12:])[:, None, :] - means
    scores = -.5 * np.einsum("ijk,kl,ijl->ij", delta, np.linalg.inv(regularized), delta)
    return scores - scores[:, :1]


def check_windows(args, command, model, x, positions, events, device):
    first = events[11][0] + 1200
    anchors = np.arange(first + 400, x.shape[1] - 1200 + 1, 200)
    if not len(anchors):
        raise ValueError("No complete held-out windows.")
    mode = "--streaming" if args.streaming else "--paced" if args.paced else "--continuous"
    try:
        lines = subprocess.check_output([*command, mode], text=True, stderr=subprocess.PIPE, timeout=600)
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or "").strip() or f"runner exited with status {error.returncode}"
        raise RuntimeError(f"{device} {mode[2:]} replay failed. {detail}") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{device} {mode[2:]} replay exceeded 600 s. No timing or parity result.") from None
    results = np.array([list(map(float, s.split()[1:])) for s in lines.splitlines() if s.startswith("window ")])
    if results.shape != (len(anchors), 8) or not np.isfinite(results).all() or np.any(results[:, 3] < 0):
        raise ValueError("Expected one finite decision and elapsed time per held-out window.")
    ends = anchors + 1200
    block_ends = np.minimum(((ends + 72) // 73) * 73, x.shape[1])
    np.testing.assert_array_equal(results[:, 0], anchors)
    np.testing.assert_array_equal(results[:, 1], block_ends)
    # An incomplete acquisition has no parity result. Avoid a second full
    # recording inference until the runner returns every expected anchor.
    scores = reference(model, x, positions, events[:12] + [(anchor, None) for anchor in anchors])
    np.testing.assert_array_equal(results[:, 2], 1 + scores.argmax(axis=1))
    np.testing.assert_allclose(results[:, 4:], scores, atol=.01, rtol=5e-4)
    elapsed = results[:, 3]
    overdue_blocks = 0
    from_clock = elapsed
    if args.paced or args.streaming:
        scheduled = np.array([list(map(float, s.split()[1:])) for s in lines.splitlines() if s.startswith("scheduled ")])
        pacing = [s.split()[1:] for s in lines.splitlines() if s.startswith("pacing ")]
        if scheduled.shape != (len(anchors), 2) or not np.isfinite(scheduled).all() or len(pacing) != 1:
            raise ValueError("Missing or non-finite paced acquisition times.")
        np.testing.assert_array_equal(scheduled[:, 0], block_ends)
        from_clock = scheduled[:, 1]
        blocks, overdue, worst = pacing[0]
        if (int(blocks) != (x.shape[1] + 72) // 73 - first // 73 or not 0 <= int(overdue) < int(blocks)
                or not np.isfinite(float(worst)) or float(worst) < 0 or np.any(from_clock < elapsed)
                or np.any(from_clock - elapsed > float(worst) + 1e-6)):
            raise ValueError("Paced replay clock disagrees with the committed blocks.")
        if args.streaming and np.any(np.diff(block_ends * 5 + from_clock) < -1e-6):
            raise ValueError("Worker publications out of chronological order.")
        overdue_blocks = int(overdue)
        print(f"{device} producer delay max {float(worst):.2f} ms, "
              f"{overdue} of {blocks} blocks committed at or after the following block was due, "
              f"scheduled arrival to {'worker publication' if args.streaming else 'report'} p99 {np.percentile(from_clock, 99):.2f} ms")
    total = 6000 + (block_ends - ends) * 5 + from_clock
    endpoint = "worker publication" if args.streaming else "report"
    print(f"{device} {mode[2:]}, {len(anchors)} windows, all anchors, blocks and predictions agree, "
          f"max score difference {np.max(abs(results[:, 4:] - scores)):.6g}, "
          f"commit to {endpoint} p50/p99/max {np.median(elapsed):.2f}/{np.percentile(elapsed, 99):.2f}/"
          f"{elapsed.max():.2f} ms, max lookahead + block wait + replay delay {total.max():.2f} ms")
    if overdue_blocks:
        raise RuntimeError(f"{device} replay fell behind at 200 Hz on {overdue_blocks} blocks. "
                           "Numerical agreement alone does not qualify paced replay.")


def check_scan(scan, model, package, x, names, types, start, expected):
    """Run the real headless project across two held-out windows, including its final read."""
    anchor = start + 600
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "probe.json"
        bundle.write_text(package, encoding="utf-8")
        raw_path = Path(tmp) / "held_raw.fif"
        raw = mne.io.RawArray(x[:, start:start + 1800], mne.create_info(names, 200, types),
                              first_samp=start, verbose=False)
        raw.save(raw_path, fmt="double", verbose=False)
        command = [scan.resolve(), "--headless", "--json", "--ubm-stream", "source",
                   "--ubm-calibration", bundle, "--ubm-model", model.resolve(),
                   "--uri", f"fiff://{raw_path.as_posix()}?realtime=1",
                   ROOT / "resources/mne_scan/setups/scan_default.mna"]
        run = subprocess.run(command, capture_output=True, encoding="utf-8", timeout=180)
        rows = [json.loads(line) for line in run.stdout.splitlines() if line.strip()]
        errors = [row["message"] for row in rows if row["type"] == "error"]
        if run.returncode or errors:
            raise RuntimeError(f"Headless Scan failed ({run.returncode}): {errors} {run.stderr[-512:]}")
    result, = [row for row in rows if row["type"] == "result"]
    final = result["ubm_final"]
    if (result["interrupted"] or result["files"] or result["status"]["run"]["samples"] != 1800
            or result["status"]["ubm"]["state"] != "inactive" or not final["replay"]
            or final["state"] != "available" or final["condition_ids"] != [1, 2, 3, 4]
            or final["host"]["compute"]["count"] != 2 or final["sfreq_hz"] != 200
            or any(final[k] for k in ("discontinuities", "dropped", "failed", "reported_lost_samples"))):
        raise ValueError(f"Incomplete headless UBM observation: {final}")
    rows = final["decisions"]
    if final["omitted"] or len(rows) != len(expected) or rows[-1] != final["latest"]:
        raise ValueError("Incomplete or inconsistent headless decision sequence.")
    for i, (decision, scores) in enumerate(zip(rows, expected, strict=True)):
        begin = start + i * 200
        np.testing.assert_array_equal([decision[k] for k in ("begin_sample", "anchor_sample", "end_sample",
                                                             "block_end_sample", "block_delay_samples", "predicted")],
                                      [begin, begin + 400, begin + 1600, begin + 1600, 0, 1 + scores.argmax()])
        np.testing.assert_allclose(decision["scores"], scores, atol=.01, rtol=5e-4)
    error = np.max(np.abs(np.array([row["scores"] for row in rows]) - expected))
    print(f"Scan drained both windows, final condition {rows[-1]['predicted']} at {anchor}, "
          f"max score difference {error:.6g}")


def verify(args, device):
    model = args.models / f"universal-brain-{args.size}-{device}-fp32-seed33.onnx"
    oracle_dir = TESTS / "test_ml_ubm_encoder_python/data"
    hashes = {json.loads(p.read_text())["devices"][device]["sizes"][args.size]["model_sha256"]
              for p in (oracle_dir / "ubm_encoder_oracle.json", oracle_dir / "ubm_encoder_windows_cpu.json")}
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() not in hashes:
            raise ValueError(f"{model} does not match either pinned seed-33 export.")
    with mne.io.read_raw_fif(args.raw, verbose=False) as raw:
        x, names, positions, events = prepare(raw, device)
        types = raw.get_channel_types(picks=names)
    start = events[11][0] + 1200
    extra = [(start + 400, None), (start + 600, None)] if args.scan else []
    scores = reference(model, x, positions, events + extra)
    scores, scan_scores = scores[:4], scores[4:]
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "stream"
        with fixture.open("wb") as file:
            file.write(f"{len(names)} {x.shape[1]} {positions.shape[1]}\n".encode())
            for name, pos in zip(names, positions, strict=True):
                file.write((json.dumps(name) + " " + " ".join(map(str, pos)) + "\n").encode())
            for sample, label in events:
                file.write(f"{sample} {label}\n".encode())
            x.T.astype("=f8").tofile(file)
        command = [args.runner.resolve(), model.resolve(), fixture]
        export = ["--export"] if args.save_calibration or args.scan else []
        lines = subprocess.check_output([*command, *export], text=True, timeout=180)
        if args.continuous or args.paced or args.streaming:
            check_windows(args, command, model, x, positions, events, device)
    results = np.array([list(map(float, s.split()[1:])) for s in lines.splitlines() if s.startswith("decision ")])
    if results.shape != (4, 6) or not np.isfinite(results).all():
        raise ValueError("Expected four finite replay decisions.")
    np.testing.assert_array_equal(results[:, 0], [sample for sample, _ in events[12:]])
    np.testing.assert_array_equal(results[:, 1], 1 + scores.argmax(axis=1))
    np.testing.assert_allclose(results[:, 2:], scores, atol=.01, rtol=5e-4)
    print(f"{device} {args.size} seed 33, 12 training and 4 held-out contexts, "
          f"all sample anchors and predictions agree, max score difference {np.max(abs(results[:, 2:] - scores)):.6g}")

    if args.save_calibration or args.scan:
        packages = [row.removeprefix("calibration ") for row in lines.splitlines() if row.startswith("calibration ")]
        if len(packages) != 1 or json.loads(packages[0])["schema"] != "mne-cpp.scan-ubm-calibration/1":
            raise ValueError("The reference executable did not export a native Scan calibration.")
        if args.scan:
            check_scan(args.scan, model, packages[0], x, names, types, start, scan_scores)
    if args.save_calibration:
        with args.save_calibration.open("x", encoding="utf-8") as file:
            file.write(packages[0] + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path, help="scan_ubm_native_reference executable")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--continuous", action="store_true", help="Also compare every one-second stride via SampleStream")
    modes.add_argument("--streaming", action="store_true", help="Feed held-out blocks at 200 Hz without waiting for predictions. Fail on missing or dropped windows.")
    modes.add_argument("--paced", action="store_true", help="Also pace continuous held-out blocks at 200 Hz")
    parser.add_argument("--device", choices=("eeg", "meg"), help="Limit a diagnostic run to one modality (default: both)")
    parser.add_argument("--models", type=Path, required=True, help="Local seed-33 UBM parity cache")
    parser.add_argument("--raw", type=Path, required=True, help="Full sample_audvis_raw.fif")
    parser.add_argument("--size", choices=("xtiny", "tiny", "small", "base"), default="xtiny")
    parser.add_argument("--scan", type=Path, help="Also check two native windows with the mne_scan executable")
    parser.add_argument("--save-calibration", type=Path, help="Write a new native Scan package after parity checks (requires --device)")
    args = parser.parse_args()
    if args.save_calibration and (not args.device or args.save_calibration.exists()):
        parser.error("--save-calibration requires --device and a new output file")
    for device in ([args.device] if args.device else ("eeg", "meg")):
        try:
            verify(args, device)
        except RuntimeError as error:
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
