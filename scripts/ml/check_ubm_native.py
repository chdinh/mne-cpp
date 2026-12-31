# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare native 200 Hz Scan training and held-out event decisions with NumPy and ONNX Runtime.

This tests the seeded encoder on local MNE sample data. It does not measure pretrained accuracy.
The causal rate conversion creates a test stream only. No subject data is downloaded or retained.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import mne
import numpy as np
import onnxruntime as ort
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
    scores = reference(model, x, positions, events)
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "stream"
        with fixture.open("wb") as file:
            file.write(f"{len(names)} {x.shape[1]} {positions.shape[1]}\n".encode())
            for name, pos in zip(names, positions, strict=True):
                file.write((json.dumps(name) + " " + " ".join(map(str, pos)) + "\n").encode())
            for sample, label in events:
                file.write(f"{sample} {label}\n".encode())
            x.T.astype("=f8").tofile(file)
        lines = subprocess.check_output([args.runner.resolve(), model.resolve(), fixture], text=True, timeout=180)
    results = np.array([list(map(float, s.split()[1:])) for s in lines.splitlines() if s.startswith("decision ")])
    if results.shape != (4, 6) or not np.isfinite(results).all():
        raise ValueError("Expected four finite replay decisions.")
    np.testing.assert_array_equal(results[:, 0], [sample for sample, _ in events[12:]])
    np.testing.assert_array_equal(results[:, 1], 1 + scores.argmax(axis=1))
    np.testing.assert_allclose(results[:, 2:], scores, atol=.01, rtol=5e-4)
    print(f"{device} {args.size} seed 33, 12 training and 4 held-out contexts, "
          f"all sample anchors and predictions agree, max score difference {np.max(abs(results[:, 2:] - scores)):.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path, help="scan_ubm_native_reference executable")
    parser.add_argument("--models", type=Path, required=True, help="Local seed-33 UBM parity cache")
    parser.add_argument("--raw", type=Path, required=True, help="Full sample_audvis_raw.fif")
    parser.add_argument("--size", choices=("xtiny", "tiny", "small", "base"), default="xtiny")
    args = parser.parse_args()
    for device in ("eeg", "meg"):
        verify(args, device)


if __name__ == "__main__":
    main()
