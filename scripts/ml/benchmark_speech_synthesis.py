#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Evaluate speech synthesis after freezing every neural, prior and shifted-sensor prediction."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import mne
import numpy as np
import scipy

if __package__:
    from .check_speech_synthesis import (audio_clip, check_clock, contains_clip, from_samples, metrics,
                                         pcm_bytes, reference, verify)
    from .run_decoding import run
    from .speech_recording import recorded_cues
else:
    from check_speech_synthesis import (audio_clip, check_clock, contains_clip, from_samples, metrics,
                                        pcm_bytes, reference, verify)
    from run_decoding import run
    from speech_recording import recorded_cues


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verified_audio(path, expected, role):
    """Hash and score the same bytes, even if the original file changes during the study."""
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"{role} WAV differs from its prespecified SHA-256")
    return audio_clip(BytesIO(blob))


def check_calibration(calibration, targets):
    """Recheck each unique calibration file against the exact scored target intervals."""
    for wav, checksum in calibration.values():
        _, samples = verified_audio(wav, checksum, "Calibration")
        audio = pcm_bytes(samples)
        for clip in targets.values():
            if contains_clip(audio, clip):
                raise ValueError("Scored held-out PCM reuses calibration audio. Check source files and anchors")


def shifted(data):
    """Shift all held-out sensors together, preserving their covariance and the calibration."""
    block = data["held_out"]
    eeg = np.asarray(block["data"])
    shift = eeg.shape[1] // 2
    return dict(data, held_out=dict(block, data=np.roll(eeg, shift, axis=1).tolist()))


def predictions(data, params, program, folder, row):
    """Verify both native runs before exposing any evaluation WAV to the scorer."""
    outputs = []
    for key, job in (("result", data), ("shifted_result", shifted(data))):
        expected = reference(job, params)
        result = (run(program, job, params, "analyze.decode.speech_envelope")
                  if program else load(folder / row[key]))
        verify(result, expected)
        outputs.append(result)
    aligned, control = outputs
    if aligned["prior_audio"] != control["prior_audio"]:
        raise ValueError("Shifting held-out sensors changed the training-only prior")
    for key in ("neural_audio", "prior_audio"):
        aligned[key] = np.asarray(aligned[key])
    return aligned, np.asarray(control["neural_audio"])


def evaluate_trial(path, plan, result, control, calibration):
    """Authenticate and trim the full reference by the verified original sample clock."""
    sidecar = load(path)
    held = plan["held_out"]
    if (set(sidecar) != {"wav", "sha256", "source_audio", "utterance", "anchors"}
            or any(type(sidecar[key]) is not int or sidecar[key] != held[key]
                   for key in ("source_audio", "utterance"))):
        raise ValueError("Reference source and utterance IDs must match the held-out split")
    clip = path.parent / sidecar["wav"]
    rate, pcm = verified_audio(clip, sidecar["sha256"], "Reference")
    if rate != result["audio_sfreq"]:
        raise ValueError("Reference and synthesis rates differ")
    stride = rate // result["sfreq"]
    check_clock(held, sidecar["anchors"], stride, pcm.size)
    fingerprint = hashlib.sha256(pcm_bytes(pcm)).hexdigest()
    if fingerprint in calibration:
        raise ValueError("Held-out PCM reuses calibration audio")
    offset = held["begin"] * stride
    start, stop = result["audio_begin"] - offset, result["audio_end"] - offset
    if not 0 <= start < stop <= pcm.size or stop - start != len(control):
        raise ValueError("Synthesis support is outside the evaluation block")
    truth = pcm[start:stop]
    scored_pcm = pcm_bytes(truth)
    scores = {name: metrics(truth, predicted, rate) for name, predicted in
              (("neural", result["neural_audio"]), ("prior", result["prior_audio"]), ("shifted", control))}
    for name in ("prior", "shifted"):
        scores[name + "_minus_neural"] = {key: value - scores["neural"][key] for key, value in scores[name].items()}
    return dict(evaluation_sha256=digest(path), reference_sha256=sidecar["sha256"], reference_pcm_sha256=fingerprint,
                scored_pcm_sha256=hashlib.sha256(scored_pcm).hexdigest(),
                reference_interval=[start, stop], scores=scores), scored_pcm


def summarize(trials, draws, seed):
    """Average trials per participant, then jointly bootstrap all paired contrasts."""
    if not trials or type(draws) is not int or draws < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Require trials, positive bootstrap draws and a nonnegative seed")
    columns = [(name, key) for name, scores in trials[0]["scores"].items() for key in scores]
    groups = {}
    for trial in trials:
        groups.setdefault(trial["participant"], []).append([trial["scores"][name][key] for name, key in columns])
    values = np.asarray([np.mean(groups[i], axis=0) for i in sorted(groups)])
    if not np.isfinite(values).all():
        raise ValueError("Encountered nonfinite audio metrics")
    n = len(groups)
    limits = None
    if n > 1:
        rng = np.random.default_rng(seed)
        means = np.empty((draws, len(columns)))
        batch = max(1, 1000000 // values.size)
        for start in range(0, draws, batch):
            count = min(batch, draws - start)
            means[start:start + count] = values[rng.integers(n, size=(count, n))].mean(axis=1)
        limits = np.percentile(means, [2.5, 97.5], axis=0)
    scores = {}
    for i, (name, key) in enumerate(columns):
        scores.setdefault(name, {})[key] = dict(
            mean=float(values[:, i].mean()),
            participant_bootstrap_95=None if limits is None else limits[:, i].tolist())
    return dict(participants=n, trials=len(trials), scores=scores)


def benchmark(study, program, draws, seed):
    specification = load(study)
    params = specification["params"]
    if set(params) != {"first_lag", "last_lag", "warmup", "ridge"}:
        raise ValueError("Supply the common first_lag, last_lag, warmup and ridge parameters")
    if (any(type(params[k]) is not int for k in ("first_lag", "last_lag", "warmup"))
            or type(params["ridge"]) not in (int, float)):
        raise ValueError("Specify integer lags and warmup and a positive numeric ridge")
    folder = study.parent
    report = dict(schema="mne-cpp/speech-synthesis-benchmark-1", reviewed=False, intelligibility_verified=False,
                  study_sha256=digest(study), params=params, draws=draws, seed=seed, mne=mne.__version__,
                  numpy=np.__version__, scipy=scipy.__version__, trials=[])
    training_ids = {"utterance": set(), "source_audio": set()}
    test_ids = {"utterance": set(), "source_audio": set()}
    recordings, owners, windows, signals, training_pcm, references = {}, {}, {}, {}, {}, {}
    calibration_files, targets = {}, {}
    frozen = []
    for row in specification["trials"]:
        person = row["participant"]
        if type(person) is not int or person < 0:
            raise ValueError("Use anonymous nonnegative integer participant IDs")
        raw, plan_path, wav = (folder / row[k] for k in ("raw", "plan", "training_wav"))
        plan = load(plan_path)
        rate, samples = verified_audio(wav, row["training_sha256"], "Calibration")
        data = from_samples(raw, plan, rate, samples)
        if data["condition"] == "attempted":
            raise ValueError("Waveform scoring requires observed perceived or overt speech")
        pcm = hashlib.sha256(pcm_bytes(samples)).hexdigest()
        calibration_files.setdefault(pcm, (wav, row["training_sha256"]))
        calibration = (plan["training"]["source_audio"], plan["training"]["utterance"])
        if training_pcm.setdefault(pcm, calibration) != calibration:
            raise ValueError("Identical calibration audio has inconsistent source or utterance IDs")
        protocol = {k: data[k] for k in ("modality", "unit", "condition", "sfreq", "audio_sfreq", "band_edges_hz")}
        if report.setdefault("protocol", protocol) != protocol:
            raise ValueError("Keep condition, modality, units, rates and frequency bands separate")
        for key in training_ids:
            training_ids[key].add(plan["training"][key])
            test_ids[key].add(plan["held_out"][key])
            if training_ids[key].intersection(test_ids[key]):
                raise ValueError(f"{key} occurs in both calibration and evaluation")
        if raw not in recordings:
            recordings[raw] = digest(raw)
        recording = recordings[raw]
        if owners.setdefault(recording, person) != person:
            raise ValueError("A recording cannot identify multiple participants")
        channel, codes = row["stim_channel"], [row["training_code"], row["held_out_code"]]
        if (not isinstance(channel, str) or any(type(v) is not int or not 0 < v < 2**31 for v in codes)
                or codes[0] == codes[1]):
            raise ValueError("Supply a stimulus channel and distinct positive integer event codes")
        sensors = {}
        for key, code in zip(("training", "held_out"), codes):
            block = plan[key]
            if recorded_cues(raw, channel, block, set(codes)) != [(block["begin"], code)]:
                raise ValueError("Check original sensor sample numbers and recorded onset codes")
            interval = (block["begin"], block["end"])
            for other, previous in windows.setdefault(recording, []):
                if key == other == "training":
                    continue
                if max(interval[0], previous[0]) < min(interval[1], previous[1]):
                    raise ValueError("Overlapping held-out sensor support across trials")
            windows[recording].append((key, interval))
            sensor = np.asarray(data[key]["data"], dtype="<f8")[np.argsort(data[key]["channels"])]
            sensor[sensor == 0] = 0.  # canonicalize signed zero in this private, channel-sorted copy
            first = params["warmup"] + max(0, params["first_lag"])
            stop = sensor.shape[1] + min(0, params["last_lag"])
            if not 0 <= first < stop <= sensor.shape[1]:
                raise ValueError("Check lags and warmup against the available sensor interval")
            support = np.ascontiguousarray(sensor[:, first:stop])
            sensors[key + "_sensor_interval"] = [block["begin"] + first, block["begin"] + stop]
            sensors[key + "_sensor_sha256"] = hashlib.sha256(sensor).hexdigest()
            sensors[key + "_support_sha256"] = hashlib.sha256(support).hexdigest()
            identity = (key, person, calibration)
            for fingerprint in {sensors[key + "_sensor_sha256"], sensors[key + "_support_sha256"]}:
                if fingerprint in signals and (key == "held_out" or signals[fingerprint] != identity):
                    raise ValueError("Repeated sensor samples across splits, participants or held-out trials")
                signals[fingerprint] = identity
        if sensor.shape[1] // 2 <= params["last_lag"] - params["first_lag"]:
            raise ValueError("Use a held-out block longer than twice the lag span for the shifted control")
        aligned, control = predictions(data, params, program, folder, row)
        trial = dict(participant=person, recording_sha256=recording, plan_sha256=digest(plan_path),
                     training_sha256=row["training_sha256"], **sensors,
                     training_source=plan["training"]["source_audio"], held_out_source=plan["held_out"]["source_audio"],
                     onset_codes=codes, sensor_shift_samples=sensor.shape[1] // 2)
        trial.update({k: aligned[k] for k in ("training_utterance", "held_out_utterance", "begin", "end")})
        frozen.append((row["evaluation"], plan, aligned, control, trial))

    # No evaluation file has been opened before this point, even for an earlier participant.
    for name, plan, aligned, control, trial in frozen:
        scores, clip = evaluate_trial(folder / name, plan, aligned, control, training_pcm)
        trial.update(scores)
        targets.setdefault(trial["scored_pcm_sha256"], clip)
        identity = (trial["held_out_source"], trial["held_out_utterance"])
        for fingerprint in (trial["reference_pcm_sha256"], trial["scored_pcm_sha256"]):
            if references.setdefault(fingerprint, identity) != identity:
                raise ValueError("Identical held-out audio has inconsistent source or utterance IDs")
        report["trials"].append(trial)
    check_calibration(calibration_files, targets)
    report["cohort"] = summarize(report["trials"], draws, seed)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New private report file")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mcp", type=Path, help="Isolated local mne_mcp beside mne_analyze")
    mode.add_argument("--saved", action="store_true", help="Verify saved result and shifted_result per trial")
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
        print(f"Verified {len(report['trials'])} trials. Keep the report private. Intelligibility remains unverified.")
    except (OSError, KeyError, TypeError, IndexError, ValueError, RuntimeError, OverflowError, AssertionError) as error:
        parser.error(str(error))
