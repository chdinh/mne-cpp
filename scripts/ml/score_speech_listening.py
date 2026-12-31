#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Prepare blinded listening packets and score completed transcriptions against private references."""

import argparse
import hashlib
import json
from pathlib import Path
import secrets
import unicodedata

import numpy as np
from scipy.io import wavfile


ARMS = ("neural_audio", "prior_audio")


def load(path):
    def unique_fields(items):
        values = dict(items)
        if len(values) != len(items):
            raise ValueError(f"Duplicate JSON key in {path}")
        return values

    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)


def save(path, values):
    with path.open("x", encoding="utf-8") as file:
        json.dump(values, file, indent=2, allow_nan=False)
        file.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_pair(path, result):
    """Preserve both verified waveforms and their common provenance outside the listener packets."""
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    metadata = {k: result[k] for k in ("condition", "modality", "unit", "training_utterance", "held_out_utterance",
                                       "audio_begin", "audio_end", "audio_sfreq")}
    hashes = {}
    for arm in ARMS:
        audio = path / f"{arm}.wav"
        wavfile.write(audio, metadata["audio_sfreq"], np.asarray(result[arm], np.float64))
        hashes[arm] = digest(audio)
    save(path / "pair.json", dict(metadata, sha256=hashes))


def read_pair(path):
    meta = load(path / "pair.json")
    units = {"eeg": ("V",), "ecog": ("V",), "seeg": ("V",), "meg": ("T", "T/m")}
    if meta["condition"] not in ("perceived", "overt", "attempted") or meta["unit"] not in units.get(meta["modality"], ()):
        raise ValueError(f"Check the speech condition, modality and sensor unit of {path}")
    length = meta["audio_end"] - meta["audio_begin"]
    waves = {}
    for arm in ARMS:
        file = path / f"{arm}.wav"
        if digest(file) != meta["sha256"][arm]:
            raise ValueError(f"{file} differs from the verified export")
        rate, samples = wavfile.read(file)
        if (rate != meta["audio_sfreq"] or rate not in (8000, 16000) or samples.shape != (length,)
                or not 1 <= length <= 65536 or samples.dtype.kind != "f" or not np.isfinite(samples).all()):
            raise ValueError(f"{file} must match the verified mono synthesis clock and samples")
        waves[arm] = samples
    return meta, waves


def identifier(value):
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError("Use nonnegative integer IDs below 2^32")
    return value


def assignments(listeners, trials, seed):
    """Generate complementary listener pairs, preserving the original private packet layout."""
    rng = np.random.default_rng(seed)
    listeners = list(listeners)
    rng.shuffle(listeners)
    for index, person in enumerate(listeners):
        if index % 2 == 0:
            order = rng.permutation(len(trials))
            offset = int(rng.integers(2))
        packet = "packet-" + rng.bytes(12).hex()
        items = {}
        for number, item in enumerate(rng.permutation(len(trials)), 1):
            arm = ARMS[(int(order[item]) + offset + index) % 2]
            items[f"{number:04d}.wav"] = (trials[item]["utterance"], arm)
        yield person, packet, items


def ordered_packets(key, trials):
    """Reconstruct listener pairs from the private seed before reading any answers."""
    packets = key["packets"]
    count = len(packets)
    listeners = {identifier(packet["listener"]) for packet in packets}
    by_name = {packet["packet"]: packet for packet in packets}
    if (count < 2 or count % 2 or len(listeners) != count or len(by_name) != count
            or listeners.intersection(trials.values())):
        raise ValueError("Check independent listener IDs and complete, distinct complementary packet pairs")
    ordered = []
    for _, name, expected in assignments(range(count), key["trials"], key["seed"]):
        packet = by_name.get(name)
        if packet is None or not isinstance(packet.get("items"), dict):
            raise ValueError("Missing or invalid packet in the private randomization key")
        actual = {k: (identifier(v["utterance"]), v["arm"]) for k, v in packet["items"].items()}
        if actual != expected:
            raise ValueError("Packet assignments differ from the original randomization. Check the private key")
        ordered.append(packet)
    return ordered


def prepare(study, output, seed):
    """Counterbalance every item across listeners without replaying it to the same person."""
    design = load(study)
    listeners = [identifier(person) for person in design["listeners"]]
    if len(listeners) < 2 or len(set(listeners)) != len(listeners) or len(listeners) % 2:
        raise ValueError("Supply a positive even number of distinct listeners")
    trials, waves, training, strata = [], {}, set(), set()
    for trial in design["trials"]:
        person = identifier(trial["participant"])
        meta, pair = read_pair(study.parent / trial["pair"])
        utterance = identifier(meta["held_out_utterance"])
        if person in listeners or utterance in waves:
            raise ValueError("Keep participants separate from listeners and use each held-out utterance once")
        training.add(identifier(meta["training_utterance"]))
        strata.add((meta["condition"], meta["modality"], meta["unit"], meta["audio_sfreq"]))
        trials.append(dict(participant=person, utterance=utterance, sha256=meta["sha256"]))
        waves[utterance] = pair
    if len(trials) < 2 or len(strata) != 1 or training.intersection(waves):
        raise ValueError("Use at least two held-out utterances disjoint from all training, with one condition, modality, unit and rate")
    condition, modality, unit, rate = strata.pop()
    peak = max(float(np.max(np.abs(x))) for pair in waves.values() for x in pair.values())
    gain = 1 / max(1, peak)
    packets = []
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for person, packet, assignment in assignments(listeners, trials, seed):
        folder = output / packet
        folder.mkdir(mode=0o700)
        items = {}
        for filename, (utterance, arm) in assignment.items():
            audio = folder / filename
            wavfile.write(audio, rate, waves[utterance][arm] * gain)
            items[filename] = dict(utterance=utterance, arm=arm, sha256=digest(audio))
        save(folder / "answers.json", dict(packet=packet, answers=dict.fromkeys(items)))
        packets.append(dict(packet=packet, listener=person, items=items))
    save(output / "private-key.json", dict(condition=condition, modality=modality, unit=unit, audio_sfreq=rate,
                                           seed=seed, gain=gain, trials=trials, packets=packets))


def words(text):
    """Use normalized case-insensitive whitespace-delimited tokens, treating punctuation as separators."""
    if not isinstance(text, str):
        raise ValueError("Complete every answer. Use an empty string for an explicit abstention")
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split()


def edits(reference, hypothesis):
    """Levenshtein word errors with unit insertion, deletion and substitution costs."""
    row = list(range(len(reference) + 1))
    for token in hypothesis:
        previous, row = row, [row[0] + 1]
        for j, target in enumerate(reference, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j-1] + (target != token)))
    return row[-1]


def panel_intervals(differences):
    """Resample complementary listener pairs together across all participants.

    Rows are participants, columns are independently randomized pairs of listeners.
    Both members together hear each utterance once per arm, so each column has
    the same reference word count per participant. Keep all utterances fixed.
    """
    people, pairs = differences.shape
    if pairs < 2:
        return None, None
    rng = np.random.default_rng(349)
    panel = np.empty(10000)
    crossed = np.empty_like(panel)
    batch = max(1, 1000000 // differences.size)
    for start in range(0, len(panel), batch):
        stop = min(start + batch, len(panel))
        columns = rng.integers(pairs, size=(stop-start, pairs))
        # One panel draw per replicate, shared by every participant and both arms.
        means = differences.T[columns].mean(axis=1)
        panel[start:stop] = means.mean(axis=1)
        if people > 1:
            rows = rng.integers(people, size=means.shape)
            crossed[start:stop] = np.take_along_axis(means, rows, axis=1).mean(axis=1)
    limits = np.quantile(panel, [.025, .975]).tolist()
    return limits, np.quantile(crossed, [.025, .975]).tolist() if people > 1 else None


def score(output, references):
    """Report each trial, then word-weighted error within and equal weighting across participants."""
    key = load(output / "private-key.json")
    trials = {identifier(trial["utterance"]): identifier(trial["participant"]) for trial in key["trials"]}
    if len(trials) != len(key["trials"]) or len(trials) < 2:
        raise ValueError("Check the distinct held-out utterances in the private key")
    packets = ordered_packets(key, trials)
    labels = load(references)
    if set(labels) != {str(u) for u in trials} or not all(words(value) for value in labels.values()):
        raise ValueError("Provide one nonempty reference transcript per held-out utterance ID")
    results = []
    people = sorted(set(trials.values()))
    index = {person: i for i, person in enumerate(people)}
    counts = np.zeros((len(people), len(packets) // 2, 2), dtype=np.int64)
    totals = np.zeros_like(counts)
    for position, packet in enumerate(packets):
        folder = output / packet["packet"]
        response = load(folder / "answers.json")
        if response["packet"] != packet["packet"] or set(response["answers"]) != set(packet["items"]):
            raise ValueError(f"Check packet ID and required responses in {folder}")
        for filename, item in packet["items"].items():
            if digest(folder / filename) != item["sha256"]:
                raise ValueError(f"Stimulus changed in {folder}: {filename}")
            utterance = item["utterance"]
            ref = words(labels[str(utterance)])
            if not isinstance(response["answers"][filename], str):
                raise ValueError(f"Complete {filename} in {folder / 'answers.json'}. Use an empty string for abstention")
            hyp = words(response["answers"][filename])
            errors = edits(ref, hyp)
            cell = (index[trials[utterance]], position // 2, ARMS.index(item["arm"]))
            counts[cell] += errors
            totals[cell] += len(ref)
            results.append(dict(participant=trials[utterance], utterance=utterance, listener=packet["listener"],
                                arm=item["arm"], words=len(ref), errors=errors, abstained=not hyp))
    rates = counts.sum(axis=1) / totals.sum(axis=1)
    participants = [dict(participant=person, wer=dict(zip(ARMS, row.tolist())), improvement=float(row[1] - row[0]))
                    for person, row in zip(people, rates)]
    pair_rates = counts / totals
    panel, crossed = panel_intervals(pair_rates[:, :, 1] - pair_rates[:, :, 0])
    deltas = np.array([p["improvement"] for p in participants])
    interval = None
    if len(deltas) > 1:
        rng = np.random.default_rng(349)
        draws = [rng.choice(deltas, size=len(deltas)).mean() for _ in range(10000)]
        interval = np.quantile(draws, [0.025, 0.975]).tolist()
    return dict(condition=key["condition"], modality=key["modality"], unit=key["unit"], audio_sfreq=key["audio_sfreq"],
                listeners=len(key["packets"]), responses=results, participants=participants,
                mean_wer={arm: float(np.mean([p["wer"][arm] for p in participants])) for arm in ARMS},
                mean_improvement=float(deltas.mean()), participant_bootstrap_95=interval,
                listener_pair_bootstrap_95=panel, participant_listener_bootstrap_95=crossed,
                intelligibility_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="action", required=True)
    setup = mode.add_parser("prepare", help="Create one blinded packet per listener and a separate private key")
    setup.add_argument("study", type=Path)
    setup.add_argument("output", type=Path, help="New private directory")
    setup.add_argument("--seed", type=int, default=secrets.randbits(64), help="Private assignment seed")
    evaluation = mode.add_parser("score", help="Use completed answers and private held-out transcripts")
    evaluation.add_argument("output", type=Path, help="Private directory created by prepare")
    evaluation.add_argument("references", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            prepare(args.study, args.output, args.seed)
            print("Keep private-key.json secret. Give each listener only their assigned packet folder.")
        else:
            print(json.dumps(score(args.output, args.references), indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
