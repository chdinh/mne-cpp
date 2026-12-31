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
    from .score_speech_listening import export_pair
else:
    from run_decoding import run
    from score_speech_listening import export_pair


EXAMPLE = Path(__file__).resolve().parents[2] / "src/tests/workflows/mne-analyze/speech-synthesis.json"


def check_edges(edges, rate):
    if (not isinstance(edges, list) or not 3 <= len(edges) <= 17
            or not all(type(v) in (float, int) and 0 < v < rate / 2 for v in edges)
            or not np.all(np.diff(edges) > 0)):
        raise ValueError("Use 3–17 increasing band edges in Hz above zero and below audio Nyquist")


def training_rms(values, rate, edges, stride):
    """Analyze the training clip alone, with zero padding and exact 63-sample delay compensation."""
    check_edges(edges, rate)
    padded = np.pad(values, (0, 63))
    bands = []
    for low, high in zip(edges, edges[1:]):
        kernel = signal.firwin(127, [low, high], fs=rate, window="hann", pass_zero=False, scale=True)
        filtered = signal.lfilter(kernel, [1.0], padded)[63:]
        rms = np.sqrt(np.mean(filtered.reshape(-1, stride)**2, axis=1))
        if not np.isfinite(rms).all() or rms.max() > 1:
            raise ValueError("Require finite training band RMS within full scale")
        bands.append(rms.tolist())
    return bands


def audio_clip(path):
    """Read one full-scale calibration or evaluation clip without resampling or gain changes."""
    rate, values = wavfile.read(path)
    if (values.ndim != 1 or not 1 <= values.size <= 2**23
            or not (values.dtype == np.int16 or values.dtype.kind == "f")):
        raise ValueError("Supply mono PCM16 or floating WAV up to 8388608 samples")
    values = values.astype(float) / (32768 if values.dtype == np.int16 else 1)
    if not np.isfinite(values).all() or not values.any() or np.max(np.abs(values)) > 1:
        raise ValueError("Supply nonsilent finite audio within full scale")
    return rate, values


def pcm_bytes(samples):
    """Compare normalized PCM even across rewrapped PCM16 and floating-point files."""
    pcm = np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2")
    if not pcm.any():
        raise ValueError("Reference or calibration is silent at PCM16 resolution")
    return pcm.tobytes()


def contains_clip(pcm, clip):
    """Match a contiguous PCM16 clip only at sample boundaries, including inside longer recordings."""
    offset = pcm.find(clip)
    while offset >= 0 and offset % 2:
        offset = pcm.find(clip, offset + 1)
    return offset >= 0


def check_clock(block, anchors, stride, samples):
    """Check all measured boundaries on an exact integer-ratio sensor and audio clock."""
    begin, end = block["begin"], block["end"]
    if samples != (end - begin) * stride:
        raise ValueError("Supply audio covering exactly the sensor block")
    if not isinstance(anchors, list) or len(anchors) < 2:
        raise ValueError("Include measured sensor and audio boundaries at both block ends")
    previous = begin - 1
    for pair in anchors:
        if (not isinstance(pair, list) or len(pair) != 2 or not all(type(v) is int for v in pair)
                or not previous < pair[0] <= end or pair[1] != (pair[0] - begin) * stride):
            raise ValueError("Require ordered integer anchors without offset or drift")
        previous = pair[0]
    if anchors[0][0] != begin or previous != end:
        raise ValueError("Audio anchors must cover both block boundaries")


def from_recording(raw_path, plan, training_wav):
    """Prepare a native synthesis job without opening or passing any held-out audio."""
    return from_samples(raw_path, plan, *audio_clip(training_wav))


def from_samples(raw_path, plan, rate, values):
    """Align the verified calibration samples with sensors without reopening the audio file."""
    if __package__:
        from .speech_recording import read_sensor_blocks
    else:
        from speech_recording import read_sensor_blocks

    if not isinstance(plan, dict) or set(plan) != {"channels", "condition", "band_edges_hz", "training", "held_out"}:
        raise ValueError("Supply only channels, condition, band_edges_hz, training and held_out")
    if plan["condition"] not in ("perceived", "overt", "attempted"):
        raise ValueError("Specify perceived, overt or attempted speech")
    calibration, test = plan["training"], plan["held_out"]
    fields = {"begin", "end", "utterance", "source_audio"}
    if (not isinstance(test, dict) or set(test) != fields
            or not isinstance(calibration, dict) or set(calibration) != fields | {"anchors"}):
        raise ValueError("Use begin, end, utterance and source_audio per block, plus training anchors only")
    for key in ("utterance", "source_audio"):
        a, b = calibration[key], test[key]
        if a == b or any(type(v) is not int or not 0 <= v < 2**32 for v in (a, b)):
            raise ValueError(f"Supply distinct nonnegative 32-bit {key} identifiers")
    modality, unit, sfreq, train, held = read_sensor_blocks(raw_path, plan, allow_intracranial=True)
    if rate not in (8000, 16000) or sfreq <= 0 or not sfreq.is_integer() or rate % int(sfreq):
        raise ValueError("Use 8 or 16 kHz training audio and an integer sensor rate dividing it exactly")
    stride = rate // int(sfreq)
    check_clock(calibration, calibration["anchors"], stride, values.size)
    edges = plan["band_edges_hz"]
    train.update(utterance=calibration["utterance"], band_rms=training_rms(values, rate, edges, stride))
    held["utterance"] = test["utterance"]
    return dict(schema="mne-analyze/speech-synthesis-1", modality=modality, unit=unit, condition=plan["condition"],
                sfreq=int(sfreq), audio_sfreq=rate, band_edges_hz=edges, training=train, held_out=held)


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
    fields = {"begin", "channels", "data", "utterance"}
    if (set(data) != {"schema", "modality", "unit", "condition", "band_edges_hz", "sfreq", "audio_sfreq",
                      "training", "held_out"} or data["schema"] != "mne-analyze/speech-synthesis-1"
            or set(test) != fields or set(train) != fields | {"band_rms"}
            or any(type(b["utterance"]) is not int or not 0 <= b["utterance"] < 2**32 for b in (train, test))
            or train["utterance"] == test["utterance"]):
        raise ValueError("Held-out sensors only, with distinct training and test utterances")
    units = {"eeg": ("V",), "ecog": ("V",), "seeg": ("V",), "meg": ("T", "T/m")}
    if data["condition"] not in ("perceived", "overt", "attempted") or data["unit"] not in units.get(data["modality"], ()):
        raise ValueError("Check speech condition, modality and sensor units")
    first = params["first_lag"]
    last = params["last_lag"]
    start = params["warmup"] + max(0, -first)
    stop = max(0, last)

    if (not -16383 <= first <= last <= 16383 or not 0 <= params["warmup"] <= 16383
            or not np.isfinite(params["ridge"]) or params["ridge"] <= 0
            or not 1 <= (last - first + 1) * len(train["channels"]) <= 256):
        raise ValueError("Check lags, warmup and positive ridge. Use up to 256 channel-lag pairs")
    if (type(data["sfreq"]) is not int or data["sfreq"] <= 0 or type(data["audio_sfreq"]) is not int
            or data["audio_sfreq"] not in (8000, 16000) or data["audio_sfreq"] % data["sfreq"]):
        raise ValueError("Synthesis requires an integer sample ratio with 8 or 16 kHz audio")
    stride = data["audio_sfreq"] // data["sfreq"]
    channels = train["channels"]
    if (not isinstance(channels, list) or not 1 <= len(channels) <= 128
            or not all(isinstance(ch, str) and ch for ch in channels) or len(set(channels)) != len(channels)
            or any(type(b["begin"]) is not int or b["begin"] < 0 for b in (train, test))):
        raise ValueError("Provide distinct sensor names and nonnegative original sample numbers")
    if (train["channels"] != test["channels"] or train["begin"] + len(train["data"][0]) > test["begin"]
            or (len(test["data"][0]) - start - stop) * stride > 65536):
        raise ValueError("Use matching channels, separate chronological blocks and up to 65536 output samples")

    def design(block):
        eeg = np.asarray(block["data"])
        if (eeg.ndim != 2 or eeg.shape[0] != len(block["channels"])
                or not start + stop + 2 <= eeg.shape[1] <= 16384 or not np.isfinite(eeg).all()):
            raise ValueError("Use up to 16384 finite samples per channel with two or more valid frames")
        frames = np.arange(start, eeg.shape[1] - stop)
        lags = np.arange(first, last + 1)
        return eeg[:, frames[:, None] + lags].transpose(1, 0, 2).reshape(len(frames), -1)

    x, z = design(train), design(test)
    check_edges(data["band_edges_hz"], data["audio_sfreq"])
    bands = np.asarray(train["band_rms"])
    if (bands.shape != (len(data["band_edges_hz"]) - 1, len(train["data"][0]))
            or not np.isfinite(bands).all() or bands.min() < 0 or bands.max() > 1):
        raise ValueError("Supply one finite training RMS per sensor sample per band, within full scale")
    y = bands.T[start:start+len(x)]
    prior = y.mean(axis=0)
    penalty = np.eye(x.shape[1]) * np.sqrt(params["ridge"])
    weights = np.linalg.lstsq(np.vstack([x, penalty]),
                              np.vstack([y - prior, np.zeros((len(penalty), len(prior)))]), rcond=None)[0]
    predicted = np.maximum(0, z @ weights + prior)
    neural, control = vocode(predicted.T, prior, data["band_edges_hz"], stride, data["audio_sfreq"])
    begin = test["begin"] + start
    end = begin + len(z)
    return dict(begin=begin, end=end, sfreq=data["sfreq"], audio_begin=begin*stride, audio_end=end*stride,
                audio_sfreq=data["audio_sfreq"], prior_rms=prior.tolist(), neural_audio=neural.tolist(),
                prior_audio=control.tolist(), training_utterance=train["utterance"], held_out_utterance=test["utterance"],
                modality=data["modality"], condition=data["condition"], intelligibility_verified=False,
                unit=data["unit"], channels=train["channels"], training_end=train["begin"] + len(train["data"][0]),
                first_lag=first, last_lag=last, warmup=params["warmup"], ridge=params["ridge"],
                band_edges_hz=data["band_edges_hz"])


def verify(result, expected):
    for key, value in expected.items():
        if key in ("neural_audio", "prior_audio", "prior_rms"):
            samples = np.asarray(result[key])
            if samples.shape != np.shape(value) or not np.isfinite(samples).all():
                raise ValueError(f"{key} must have {len(value)} finite entries")
            np.testing.assert_allclose(result[key], value, atol=1e-10, rtol=0, err_msg=key)
        elif result[key] != value or (type(value) in (bool, int) and type(result[key]) is not type(value)):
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


def evaluate(result, path, calibration=None):
    """Read the trimmed reference only after decoding and verification."""
    if result["condition"] == "attempted":
        raise ValueError("Waveform scoring requires observed perceived or overt speech")
    rate, values = wavfile.read(path)
    if (rate != result["audio_sfreq"] or values.dtype.kind != "f" or values.ndim != 1
            or not np.isfinite(values).all() or not (np.abs(values) <= 1).all()):
        raise ValueError("Use mono full-scale floating-point WAV at the synthesis rate without automatic gain changes")
    if calibration is not None and contains_clip(pcm_bytes(calibration), pcm_bytes(values.astype(float))):
        raise ValueError("Scored held-out PCM reuses calibration audio. Check source files and anchors")
    return {key: metrics(values, result[key], rate) for key in ("neural_audio", "prior_audio")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Aligned JSON, default synthetic fixture")
    source.add_argument("--raw", type=Path, help="MNE-readable Raw file containing both sensor blocks")
    parser.add_argument("--plan", type=Path, help="Local split, sensor, band and calibration clock JSON")
    parser.add_argument("--training-wav", type=Path, help="Only the calibration clip, mono PCM16 or floating WAV")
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
    params = dict(first_lag=args.first_lag, last_lag=args.last_lag, warmup=args.warmup, ridge=args.ridge)
    if any((args.raw, args.plan, args.training_wav)) and not all((args.raw, args.plan, args.training_wav)):
        parser.error("Use --raw, --plan and --training-wav together")
    calibration = None
    try:
        if args.raw:
            plan = json.loads(args.plan.read_text(encoding="utf-8"))
            rate, calibration = audio_clip(args.training_wav)
            data = from_samples(args.raw, plan, rate, calibration)
        else:
            args.input = args.input or EXAMPLE
            data = json.loads(args.input.read_text(encoding="utf-8"))
        expected = reference(data, params)
    except (OSError, KeyError, TypeError, IndexError, ValueError) as error:
        parser.error(str(error))
    if args.mcp:
        reject = forbidden_inputs(data) if args.input == EXAMPLE else ()
        result = run(args.mcp.resolve(strict=True), data, params, "analyze.decode.speech_envelope", reject=reject)
    else:
        result = json.loads(args.result.read_text(encoding="utf-8"))
    verify(result, expected)
    rate = result["audio_sfreq"]
    print(f"Matched {len(result['neural_audio'])} samples per condition at {rate} Hz. Intelligibility remains unverified.")
    if args.reference:
        try:
            if args.training_wav and args.training_wav.samefile(args.reference):
                parser.error("Use a separate held-out reference for evaluation")
            print(json.dumps(evaluate(result, args.reference, calibration), indent=2, allow_nan=False))
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if args.write_wav:
        export_pair(args.write_wav, result)
