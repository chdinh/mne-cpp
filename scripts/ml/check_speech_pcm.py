#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Prepare local Raw and WAV recordings and verify native clock-corrected attention decoding."""

import argparse
import base64
import copy
import json
from pathlib import Path
import tempfile

import mne
import numpy as np
from scipy.io import wavfile

if __package__:
    from .run_decoding import run
else:
    from run_decoding import run


def load_source(meta, path):
    """Preserve signed PCM units and supplied boundary indices without resampling."""
    rate, pcm = wavfile.read(path)
    if pcm.ndim != 1 or pcm.dtype != np.int16 or not 0 < pcm.size <= 2**23:
        raise ValueError(f"{path} requires nonempty mono PCM16, up to 8388608 samples")
    if set(meta) != {"source_audio", "anchors"}:
        raise ValueError("Each source needs source_audio and anchors")
    return dict(meta, sfreq=rate, pcm16_le=base64.b64encode(pcm.astype("<i2").tobytes()).decode("ascii"))


def sensor_blocks(path, plan):
    """Extract homogeneous EEG or MEG in SI units, preserving original sample numbers."""
    raw = mne.io.read_raw(path, preload=False, verbose=False)
    channels = plan["channels"]
    if not channels or len(set(channels)) != len(channels) or not set(channels).issubset(raw.ch_names):
        raise ValueError("Choose distinct sensor names present in the recording")
    kinds = set(raw.get_channel_types(picks=channels))
    units = {"eeg": "V", "mag": "T", "grad": "T/m"}
    if len(kinds) != 1 or not kinds.issubset(units) or set(channels).intersection(raw.info["bads"]):
        raise ValueError("Use one set of good EEG, magnetometer or gradiometer channels")
    rate = raw.info["sfreq"]

    def block(row):
        start, stop = row["begin"], row["end"]
        if (type(start) is not int or type(stop) is not int or start < raw.first_samp or stop > raw.last_samp + 1
                or not 2 <= stop - start <= 16384):
            raise ValueError("Require 2–16384 original sensor samples inside Raw")
        for label in raw.annotations:
            onset = round(label["onset"] * rate)
            end = round((label["onset"] + label["duration"]) * rate)
            if (label["description"].lower().startswith(("bad", "edge")) and onset < stop
                    and (onset >= start or end > start)):
                raise ValueError(f"Selected interval intersects annotation {label['description']}")
        eeg = raw.get_data(picks=channels, start=start-raw.first_samp, stop=stop-raw.first_samp,
                           reject_by_annotation="NaN", verbose=False)
        if not np.isfinite(eeg).all():
            raise ValueError("Selected interval contains nonfinite or bad samples")
        return dict(begin=start, channels=channels, data=eeg.tolist())

    train, test = plan["training"], plan["held_out"]
    if train["end"] > test["begin"] or len(test["candidates"]) != 2:
        raise ValueError("Use a separate later test block and exactly two source tracks")
    return dict(schema="mne-analyze/speech-pcm-1", listener=plan["listener"], unit=units[kinds.pop()], sfreq=rate,
                max_drift_ppm=plan["max_drift_ppm"], training=block(train), held_out=block(test), attention=plan["attention"])


def from_recording(path, plan, training, a, b):
    """Combine measured blocks and independent mono WAV tracks in the native job format."""
    data = sensor_blocks(path, plan)
    train, test = plan["training"], plan["held_out"]
    calibration, held = data["training"], data["held_out"]
    calibration["audio"] = load_source(train["audio"], training)
    held["candidates"] = [load_source(row, wav) for row, wav in zip(test["candidates"], (a, b), strict=True)]
    return data


def align(source, block, rate, bound):
    """Compute an independent piecewise integral of squared amplitude on PCM frame edges."""
    pcm = np.frombuffer(base64.b64decode(source["pcm16_le"], validate=True), dtype="<i2")
    n = len(block["data"][0])
    anchors = np.asarray(source["anchors"])
    if anchors.ndim != 2 or anchors.shape[1] != 2 or anchors.dtype.kind not in "iu":
        raise ValueError("Use integer boundary pairs")
    x, y = anchors.T
    if (x[0] != block["begin"] or x[-1] != block["begin"] + n or y[0] < 0 or y[-1] > len(pcm)
            or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0)):
        raise ValueError("Measured boundaries must increase and cover the block")
    times = (x - x[0]) / rate
    audio = (y - y[0]) / source["sfreq"]
    nominal = np.diff(x) * source["sfreq"]
    ppm = ((np.diff(y) * rate - nominal) / nominal) * 1e6
    if np.max(np.abs(ppm)) > bound:
        raise ValueError("Audio clock exceeds its drift bound")
    frames = np.interp(np.arange(n+1), x - x[0], y)
    energy = np.r_[0, np.cumsum((pcm.astype(np.float64) / 32768)**2)]
    cumulative = np.interp(frames, np.arange(len(energy)), energy)
    rms = np.sqrt(np.diff(cumulative) / np.diff(frames))
    clock = dict(source_audio=source["source_audio"], sfreq=source["sfreq"], anchors=source["anchors"],
                 drift_ppm=1e6 * (audio[-1] / times[-1] - 1), max_abs_drift_ppm=float(np.abs(ppm).max()))
    return rms, clock


def score(y, streams, start, trim, block, labels, size, rate):
    windows = []
    for row in labels:
        first = row["begin"] - block["begin"]
        last = row["end"] - block["begin"]
        windows.extend((t, "AB".index(row["attended"])) for t in range(first, last-size+1, size))
    n = size-trim
    if n < 3 or {label for _, label in windows} != {0, 1}:
        raise ValueError("Need complete windows of both classes with at least three scored samples")

    def corr(x, z):
        if np.ptp(x) == 0 or np.ptp(z) == 0:
            return None
        return float(np.corrcoef(x, z)[0, 1])

    counts = [0, 0]
    correct = [0, 0]
    abstained = [0, 0]
    paired = []
    for i, (offset, label) in enumerate(windows):
        counts[label] += 1
        segment = y[offset:offset+n]
        next_offset, other = windows[(i+1) % len(windows)]
        values = [corr(segment, streams[j][t+start:t+start+n])
                  for t, j in [(offset, label), (offset, 1-label), (next_offset, other)]]
        a, b = values[:2]
        if a is None or b is None or abs(a-b) < 1e-12:
            abstained[label] += 1
        elif a > b:
            correct[label] += 1
        if None not in values:
            paired.append(values)
    means = np.mean(paired, axis=0).tolist() if paired else [None] * 3
    return dict(window_samples=size, duration_s=size/rate, scored_samples=n, windows=counts, correct=correct,
                abstained=abstained, balanced_accuracy=np.mean(np.divide(correct, counts)), paired_windows=len(paired),
                attended_r=means[0], ignored_r=means[1], shuffled_r=means[2])


def reference(data, params):
    train, held, rate = data["training"], data["held_out"], data["sfreq"]
    sources = [train["audio"], *held["candidates"]]
    if len({s["source_audio"] for s in sources}) != 3 or len({s["pcm16_le"] for s in sources}) != 3:
        raise ValueError("Separate the training and held-out audio")
    aligned = [align(s, held if i else train, rate, data["max_drift_ppm"]) for i, s in enumerate(sources)]
    target = aligned[0][0]
    first, last, warm = params["first_lag"], params["last_lag"], params["warmup"]
    start = warm + max(0, -first)
    future = max(0, last)
    y = target[start:len(target)-future]
    x = np.asarray(train["data"])
    offsets = x[:, warm+max(0, first):x.shape[1]+min(0, last)].mean(axis=1)

    def design(block):
        samples = np.asarray(block["data"]) - offsets[:, None]
        rows = np.arange(start, samples.shape[1]-future)
        times = rows[:, None] + np.arange(first, last+1)
        return samples[:, times].transpose(1, 0, 2).reshape(len(rows), -1)

    x, z = design(train), design(held)
    penalty = np.eye(x.shape[1]) * np.sqrt(params["ridge"])
    weights = np.linalg.lstsq(np.vstack([x, penalty]), np.r_[y - y.mean(), np.zeros(len(penalty))], rcond=None)[0]
    decoded = z @ weights
    att = data["attention"]
    scores = [score(decoded, [a[0] for a in aligned[1:]], start, start+future, held, att["intervals"], size, rate)
              for size in att["window_samples"]]
    begin = held["begin"] + start
    return dict(listener=data["listener"], channels=train["channels"], unit=data["unit"], sfreq=rate, begin=begin,
                end=begin+len(decoded), training_end=train["begin"]+len(target), training_rms_mean=float(y.mean()),
                training_sensor_means=offsets.tolist(), envelope=decoded.tolist(), audio_sources=[a[1] for a in aligned],
                lookahead_s=max(0, last)/rate, attention=scores, **params)


def verify(result, expected, path=""):
    if isinstance(expected, dict):
        for key, value in expected.items():
            verify(result[key], value, f"{path}/{key}")
    elif isinstance(expected, list):
        for i, (v, w) in enumerate(zip(result, expected, strict=True)):
            verify(v, w, f"{path}/{i}")
    elif isinstance(expected, float):
        tol = 1e-8 if path.endswith("_ppm") else 1e-18 if "/training_sensor_means/" in path else 1e-10
        np.testing.assert_allclose(result, expected, atol=tol, rtol=0, err_msg=path)
    elif result != expected:
        raise ValueError(f"{path} differs")


def synthetic(directory):
    """Create an artificial sensor and modulated-noise recording, with a known clock bend."""
    rate, sr = 100, 8000
    n = 400
    channels = ["Cz", "Pz"]
    rng = np.random.default_rng(413)
    names = []
    tracks = []
    sources = []
    for i, begin in enumerate([1200, 1700, 1700]):
        # A nonzero leading offset and unequal clock slopes on either side of the midpoint.
        edges = [[begin, 11], [begin + 200, 16019], [begin + 400, 32015]]
        amplitude = rng.integers(30, 20000, n)
        clock = np.interp(np.arange(32024), np.asarray(edges)[:, 1], [0, 200, 400])
        index = np.minimum(clock.astype(int), n-1)
        pcm = (amplitude[index] * rng.choice([-1, 1], len(index))).astype(np.int16)
        wav = directory / f"noise{i}.wav"
        wavfile.write(wav, sr, pcm)
        names.append(wav)
        tracks.append(amplitude / 32768)
        sources.append(dict(source_audio=71+i, anchors=edges))
    eeg = rng.normal(0, 0.02, (2, 900))
    eeg[0, 2:400] += tracks[0][:-2]
    eeg[0, 502:900] += np.r_[tracks[1][:200], tracks[2][200:]][:-2]
    eeg[1] += 3
    raw = mne.io.RawArray(eeg * 1e-6, mne.create_info(channels, rate, "eeg"), first_samp=1200, verbose=False)
    path = directory / "clock_raw.fif"
    raw.save(path, fmt="double", verbose=False)
    plan = dict(listener=5, channels=channels, max_drift_ppm=600, training=dict(begin=1200, end=1600, audio=sources[0]),
                held_out=dict(begin=1700, end=2100, candidates=sources[1:]),
                attention=dict(window_samples=[50, 100], intervals=[dict(begin=1700, end=1900, attended="A"),
                                                                  dict(begin=1900, end=2100, attended="B")]))
    return path, plan, *names


def forbidden(data):
    broken = copy.deepcopy(data)
    broken["max_drift_ppm"] = 200
    yield "local_drift", broken
    broken = copy.deepcopy(data)
    broken["held_out"]["candidates"][1]["source_audio"] = broken["training"]["audio"]["source_audio"]
    yield "repeated", broken
    broken = copy.deepcopy(data)
    broken["held_out"]["candidates"][0]["anchors"][-1][0] -= 1
    yield "missing_end", broken


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Local recording readable with MNE-Python")
    parser.add_argument("--plan", type=Path, help="Sensor labels, block boundaries, source IDs, measured anchors and attention")
    parser.add_argument("--wav", type=Path, nargs=3, metavar=("TRAINING", "A", "B"))
    parser.add_argument("--first-lag", type=int, default=-1)
    parser.add_argument("--last-lag", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--ridge", type=float, default=2e-12)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path, help="New private directory for a local Analyze input file")
    mode.add_argument("--mcp", type=Path, help="Local mne_mcp beside mne_analyze")
    mode.add_argument("--result", type=Path, help="Saved app.job result")
    args = parser.parse_args()
    if args.raw and args.plan and args.wav:
        data = from_recording(args.raw, json.loads(args.plan.read_text(encoding="utf-8")), *args.wav)
    elif args.raw or args.plan or args.wav:
        parser.error("Provide --raw, --plan and --wav together")
    else:
        with tempfile.TemporaryDirectory() as root:
            data = from_recording(*synthetic(Path(root)))
    params = dict(first_lag=args.first_lag, last_lag=args.last_lag, warmup=args.warmup, ridge=args.ridge)
    expected = reference(data, params)
    if args.prepare:
        payload = json.dumps(data, allow_nan=False).encode("utf-8")
        if len(payload) > 16 * 1024**2:
            parser.error("Choose shorter intervals to fit Analyze's 16 MiB limit")
        args.prepare.mkdir(mode=0o700, parents=True, exist_ok=False)
        (args.prepare / "speech-pcm.json").write_bytes(payload)
        print(f"Prepared {args.prepare / 'speech-pcm.json'}. Keep recordings private.")
        raise SystemExit(0)
    if args.mcp:
        result = run(args.mcp.resolve(strict=True), data, params, "analyze.decode.speech_envelope",
                     reject=() if args.raw else forbidden(data))
    else:
        result = json.loads(args.result.read_text(encoding="utf-8"))
    verify(result, expected)
    print(f"Matched MNE-Python {mne.__version__} / NumPy. Listener {result['listener']}, {len(result['envelope'])} samples.")
    print(json.dumps(result["attention"], indent=2, allow_nan=False))
