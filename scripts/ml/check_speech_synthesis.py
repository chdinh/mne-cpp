#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare native noise-vocoder audio and training-only controls against NumPy and SciPy."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

if __package__:
    from .run_decoding import run
else:
    from run_decoding import run


EXAMPLE = Path(__file__).resolve().parents[2] / "src/tests/workflows/mne-analyze/speech-synthesis.json"


def vocode(predicted, prior, edges, stride, rate):
    """Use SciPy's window design and linear convolution on independent seeded noise."""
    rng = np.random.RandomState(5489)
    samples = predicted.shape[1] * stride
    neural = np.zeros(samples)
    control = np.zeros(samples)
    for i, row in enumerate(predicted):
        kernel = signal.firwin(127, edges[i:i+2], fs=rate, window="hann", pass_zero=False, scale=False)
        bits = rng.randint(0, 2**32, size=samples + 126, dtype=np.uint32) % 2
        carrier = np.convolve(bits * 2.0 - 1, kernel / np.linalg.norm(kernel), mode="valid")
        neural += carrier * np.interp(np.arange(samples), np.arange(len(row)) * stride, row)
        control += carrier * prior[i]
    return neural, control


def forbidden_inputs(data):
    """Mutants for exercising the native leakage and clock checks in one MCP session."""
    for name in ("audio", "transcript", "band_rms", "candidates"):
        yield name, dict(data, held_out={**data["held_out"], name: []})
    yield "repeated", dict(data, held_out=dict(data["held_out"], utterance=data["training"]["utterance"]))
    yield "overlap", dict(data, held_out=dict(data["held_out"], begin=data["training"]["begin"]))
    yield "inexact_clock", dict(data, sfreq=63)


def reference(data, params):
    """Fit the augmented least-squares system directly. No held-out targets or audio."""
    train, test = data["training"], data["held_out"]
    if set(test) != {"begin", "channels", "data", "utterance"} or train["utterance"] == test["utterance"]:
        raise ValueError("Held-out sensors only, with distinct training and test utterances")
    first = params["first_lag"]
    last = params["last_lag"]
    start = params["warmup"] + max(0, -first)
    stop = max(0, last)

    def design(block):
        eeg = np.asarray(block["data"])
        frames = np.arange(start, eeg.shape[1] - stop)
        lags = np.arange(first, last + 1)
        return eeg[:, frames[:, None] + lags].transpose(1, 0, 2).reshape(len(frames), -1)

    x, z = design(train), design(test)
    y = np.asarray(train["band_rms"]).T[start:start+len(x)]
    prior = y.mean(axis=0)
    penalty = np.eye(x.shape[1]) * np.sqrt(params["ridge"])
    weights = np.linalg.lstsq(np.vstack([x, penalty]),
                              np.vstack([y - prior, np.zeros((len(penalty), len(prior)))]), rcond=None)[0]
    predicted = np.maximum(0, z @ weights + prior)
    stride = data["audio_sfreq"] // data["sfreq"]
    neural, control = vocode(predicted.T, prior, data["band_edges_hz"], stride, data["audio_sfreq"])
    begin = test["begin"] + start
    end = begin + len(z)
    return dict(begin=begin, end=end, sfreq=data["sfreq"], audio_begin=begin*stride, audio_end=end*stride,
                audio_sfreq=data["audio_sfreq"], prior_rms=prior.tolist(), neural_audio=neural.tolist(),
                prior_audio=control.tolist(), training_utterance=train["utterance"], held_out_utterance=test["utterance"],
                modality=data["modality"], condition=data["condition"], intelligibility_verified=False)


def verify(result, expected):
    for key, value in expected.items():
        if isinstance(value, list):
            np.testing.assert_allclose(result[key], value, atol=1e-10, rtol=0, err_msg=key)
        elif result[key] != value:
            raise ValueError(f"{key} mismatch: {result[key]!r} vs {value!r}")


def metrics(truth, estimate, rate):
    """Unscaled full-scale waveform RMSE and phase-insensitive spectral errors."""
    truth, estimate = np.asarray(truth, float), np.asarray(estimate, float)
    width = rate * 32 // 1000
    if (truth.ndim != 1 or truth.shape != estimate.shape or truth.size < width
            or not np.isfinite([truth, estimate]).all() or not truth.any()):
        raise ValueError("Use finite aligned mono audio of at least 32 ms and a nonsilent reference")

    def spectrum(values):
        return np.abs(signal.stft(values, fs=rate, window="hann", nperseg=width, noverlap=width//2,
                                  boundary="zeros", padded=True, scaling="spectrum")[2])

    a, b = spectrum(truth), spectrum(estimate)
    log_ratio = 20 * np.log10(np.maximum(a, 1e-5) / np.maximum(b, 1e-5))
    return dict(rmse=float(np.sqrt(np.mean((truth - estimate)**2))),
                spectral_convergence=float(np.linalg.norm(a - b) / np.linalg.norm(a)),
                log_spectral_distance_db=float(np.sqrt(np.mean(log_ratio**2, axis=0)).mean()))


def evaluate(result, path):
    """Read the trimmed reference only after decoding and verification."""
    rate, values = wavfile.read(path)
    if rate != result["audio_sfreq"] or values.dtype.kind != "f":
        raise ValueError("Use floating-point WAV at the synthesis rate without automatic gain changes")
    return {key: metrics(values, result[key], rate) for key in ("neural_audio", "prior_audio")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXAMPLE, help="Aligned JSON, default synthetic fixture")
    parser.add_argument("--first-lag", type=int, default=-1)
    parser.add_argument("--last-lag", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--ridge", type=float, default=2e-12)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--mcp", type=Path, help="Local mne_mcp beside mne_analyze")
    target.add_argument("--result", type=Path, help="Compare a saved app.job result")
    parser.add_argument("--write-wav", type=Path, help="New private directory for both floating-point waveforms")
    parser.add_argument("--reference", type=Path, help="Independent aligned float WAV for post hoc evaluation")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    params = dict(first_lag=args.first_lag, last_lag=args.last_lag, warmup=args.warmup, ridge=args.ridge)
    expected = reference(data, params)
    if args.mcp:
        reject = forbidden_inputs(data) if args.input == EXAMPLE else ()
        result = run(args.mcp.resolve(strict=True), data, params, "analyze.decode.speech_envelope", reject=reject)
    else:
        result = json.loads(args.result.read_text(encoding="utf-8"))
    verify(result, expected)
    rate = result["audio_sfreq"]
    print(f"Matched {len(result['neural_audio'])} samples per condition at {rate} Hz. Intelligibility remains unverified.")
    if args.reference:
        print(json.dumps(evaluate(result, args.reference), indent=2, allow_nan=False))
    if args.write_wav:
        args.write_wav.mkdir(mode=0o700, parents=True, exist_ok=False)
        for key in ("neural_audio", "prior_audio"):
            wavfile.write(args.write_wav / f"{key}.wav", rate, np.asarray(result[key], np.float64))
