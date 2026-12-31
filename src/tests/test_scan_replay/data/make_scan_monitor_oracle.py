#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Write the MNE-Python oracle of the MNE Scan workflow scenario src/tests/workflows/mne-scan/setup-and-monitor.

scan_monitor_oracle.json holds what MNE-Python reads from sample_audvis_raw.fif, which the auditory setup of MNE Scan
(mna_scan_auditory.mna) replays:

channels
    the number of channels, the sampling rate, the name and the location (loc, 12 values in the device frame) of
    the first channel, and the index and name of each bad channel, as raw.info gives them.
covariance
    the channels of the running covariance: len(mne.pick_types(raw.info, meg=True, eeg=True, exclude=[])), the MEG
    and EEG channels with the bad ones, as the covariance node keeps every data channel.

Run from this directory with the pinned reference environment and the MNE sample data in
resources/data/MNE-sample-data: python make_scan_monitor_oracle.py

To check a completed mne-scan/setup-and-monitor session without updating the oracle, pass
--recording <scenario output>/monitored_raw.fif. Only use the direct, unfiltered replay setup.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "parity"))
from reference import require_reference  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[3] / "resources" / "data" / "MNE-sample-data" / "MEG" / "sample" / "sample_audvis_raw.fif"


def number(value) -> float:
    """@return @p value to 12 significant digits, more than the scenario compares."""
    return float(f"{value:.12g}")


def check_recording(source, recorded) -> None:
    """Compare the saved sample axis, physical channels and client audit trail with the replay."""
    if recorded.ch_names != source.ch_names or recorded.get_channel_types() != source.get_channel_types():
        raise ValueError("recording changed channel names, order or types")
    if recorded.info["sfreq"] != source.info["sfreq"]:
        raise ValueError("recording changed the sample rate")
    for before, after in zip(source.info["chs"], recorded.info["chs"], strict=True):
        if any(before[k] != after[k] for k in ("kind", "unit", "unit_mul", "coord_frame", "coil_type")):
            raise ValueError(f"{before['ch_name']}: changed units, coil type or coordinate frame")
        np.testing.assert_allclose(before["loc"], after["loc"], atol=1e-7, rtol=0, equal_nan=True)
    offset = recorded.first_samp - source.first_samp
    if offset < 0 or recorded.last_samp > source.last_samp or recorded.n_times == 0:
        raise ValueError("recording falls outside the replay sample range")
    sfreq = recorded.info["sfreq"]
    skip = np.zeros(recorded.n_times, dtype=bool)
    commands = {}
    seen_traces = set()
    markers = []
    marker_traces = []
    trace = re.compile(r"^(?:agent|operator) '.*?': (recording\.(?:start|pause|resume|stop)) .* \[client (\d+), trace (\d+)\]$")
    pending = re.compile(r"^(?:agent|operator) '.*?': (setup\.load|workspace\.set|scan\.start) \[before recording\] \[client (\d+), trace (\d+)\]$")
    for note in recorded.annotations:
        sample = int(round((note["onset"] - recorded.first_time) * sfreq))
        if not 0 <= sample <= recorded.n_times:
            raise ValueError(f"annotation outside recording at sample {sample}")
        text = note["description"]
        if text == "BAD_ACQ_SKIP":
            skip[sample:sample + round(note["duration"] * sfreq)] = True
        if text.startswith("probe (5)"):
            markers.append(sample)
            marker_traces.append((note["extras"].get("client_id"), note["extras"].get("trace_id")))
        receipt = pending.fullmatch(text)
        if receipt and (sample != 0 or note["duration"] != 0 or note["extras"].get("before_recording") != 1):
            raise ValueError(f"pre-recording receipt at the wrong sample or without metadata: {text}")
        match = receipt or trace.fullmatch(text)
        if match:
            name, client, identifier = match.groups()
            if not int(client) or not int(identifier) or int(identifier) in seen_traces:
                raise ValueError(f"invalid or duplicate trace for {name}")
            seen_traces.add(int(identifier))
            if (note["extras"].get("client_id"), note["extras"].get("trace_id")) != (int(client), int(identifier)):
                raise ValueError(f"FIFF control metadata disagrees with {name}")
            # A headless window may independently synchronize its workspace more than once.
            # Those receipts must be valid too, and cannot replace the agent's own change.
            if receipt and text.startswith("operator "):
                continue
            if name in commands:
                raise ValueError(f"duplicate command annotation for {name}")
            commands[name] = (sample, int(identifier))
    names = ("setup.load", "workspace.set", "scan.start", "recording.start", "recording.pause", "recording.resume", "recording.stop")
    if set(commands) != set(names):
        raise ValueError(f"missing recorded control changes: {sorted(set(names) - set(commands))}")
    positions, identifiers = zip(*(commands[name] for name in names))
    if positions[-1] >= recorded.n_times:
        raise ValueError("closing command is outside the recorded samples")
    if sorted(positions) != list(positions) or len(set(identifiers)) != len(names):
        raise ValueError("out-of-order commands or duplicate trace IDs")
    if len(markers) != 1 or not commands["recording.resume"][0] <= markers[0] <= commands["recording.stop"][0]:
        raise ValueError("expected one probe marker between resume and stop")
    client, trace_id = marker_traces[0]
    if not isinstance(client, int) or client <= 0 or not isinstance(trace_id, int) or trace_id <= 0 or trace_id in seen_traces:
        raise ValueError("missing or duplicate marker trace metadata")
    if skip.all():
        raise ValueError("no recorded samples to compare")
    for start in range(0, recorded.n_times, 4096):
        end = min(start + 4096, recorded.n_times)
        expected = source.get_data(start=offset + start, stop=offset + end)
        actual = recorded.get_data(start=start, stop=end)
        missing = skip[start:end]
        np.testing.assert_array_equal(actual[:, missing], 0)
        np.testing.assert_allclose(actual[:, ~missing], expected[:, ~missing], rtol=4 * np.finfo(np.float32).eps, atol=0)
    print(f"Matched {len(recorded.ch_names)} channels at {sfreq:g} Hz over samples "
          f"{recorded.first_samp}..{recorded.last_samp}, {int(skip.sum())} marked skips, {len(seen_traces) - 4} setup receipts, four recording changes and one marker.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, help="Verify a saved setup-and-monitor replay with MNE-Python.")
    args = parser.parse_args()
    require_reference()
    if not RAW.exists():
        print(f"{RAW} is not there", file=sys.stderr)
        return 1
    mne.set_log_level("WARNING")
    if args.recording is not None:
        with mne.io.read_raw_fif(RAW) as source, mne.io.read_raw_fif(args.recording) as recorded:
            check_recording(source, recorded)
        return 0
    info = mne.io.read_info(RAW)
    first = info["chs"][0]
    oracle = {"mne_version": mne.__version__, "raw": "MNE-sample-data/MEG/sample/sample_audvis_raw.fif",
              "channels": {"count": len(info["ch_names"]), "sfreq": number(info["sfreq"]), "first": {"name": first["ch_name"], "loc": [number(v) for v in first["loc"]]},
                           "bads": [{"index": info["ch_names"].index(name), "name": name} for name in info["bads"]]},
              "covariance": {"channels": len(mne.pick_types(info, meg=True, eeg=True, exclude=[]))}}
    (HERE / "scan_monitor_oracle.json").write_text(json.dumps(oracle, indent=1) + "\n")
    print(f"wrote {HERE / 'scan_monitor_oracle.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
