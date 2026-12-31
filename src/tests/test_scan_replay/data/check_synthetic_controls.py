#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare live, synthetic Scan controls and the resulting FIFF recording with MNE-Python."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts" / "workflows"))
sys.path.insert(0, str(ROOT / "scripts" / "parity"))
from reference import require_reference  # noqa: E402
from run_scenarios import McpSession, OperatorClient, Service  # noqa: E402


def record(session, operator):
    """Use a private synthetic process. No physical input or remembered grant."""
    receipts = {}

    def call(tool, action, *, expect_error=None, command=None, **args):
        reply = session.request("tools/call", {"name": tool, "arguments": {"action": action, "detail": "full", **args}})
        content = reply["structuredContent"]
        if expect_error:
            error = content.get("error", {})
            if not (reply["isError"] and error.get("code") == expect_error and error.get("message") and error.get("hint")):
                raise ValueError(f"{action} should be refused with a diagnosis and a recovery hint: {content}")
            return
        if reply.get("isError"):
            raise ValueError(f"{action} failed: {content}")
        if command:
            trace = content["control_trace"]
            pair = (trace["client_id"], trace["trace_id"])
            if min(pair) <= 0 or pair in receipts:
                raise ValueError(f"invalid or reused command receipt {pair}")
            receipts[pair] = command
        return content["result"]

    def wait(field, sample):
        if not call("mne_observe", "wait", field=field, at_least=sample, timeout=30)["met"]:
            raise ValueError(f"did not reach {field} = {sample}")

    setup = dict(file=str(ROOT / "resources/mne_scan/setups/scan_default.mna"),
                 uri="synthetic://?eeg=2&sfreq=200&stim=0&alpha=10&noise=0&interval=0&block=20&realtime=1")
    call("mne_setup", "load", expect_error="forbidden", **setup)
    if "error" in operator.call("control.grant"):
        raise ValueError("the temporary operator could not grant control")
    call("mne_setup", "load", command="setup.load", **setup)
    call("mne_acquisition", "start", command="scan.start")
    wait("run.next_sample", 200)  # Force a nonzero file origin.
    call("mne_acquisition", "record_start", file="synthetic_raw.fif", command="recording.start")
    wait("recording.samples", 160)
    device = {"device": "source", "control": "inject_event"}
    call("mne_device", "get", expect_error="invalid_params", **device)
    call("mne_device", "invoke", expect_error="invalid_params", arguments=[65536], **device)
    call("mne_device", "set", device="source", control="gain", value=0, command="devices/source/gain")
    sample = call("mne_device", "invoke", arguments=[77], command="devices/source/inject_event", **device)["value"]
    wait("run.next_sample", sample + 200)
    stopped = call("mne_acquisition", "record_stop", command="recording.stop")
    call("mne_acquisition", "stop")
    events = call("mne_observe", "events")["events"]
    triggers = [(event["sample"], event["data"]["code"]) for event in events if event["kind"] == "trigger"]
    if stopped["lost"] or triggers != [(sample, 77)]:
        raise ValueError(f"recording lost samples or event log disagrees with command sample {sample}: {triggers}")
    return sample, receipts


def check(raw, sample, receipts):
    if raw.first_samp < 200 or raw.info["sfreq"] != 200 or raw.get_channel_types() != ["eeg", "eeg", "stim"]:
        raise ValueError(f"wrong sample clock, origin or channels: {raw}")
    data = raw.get_data()
    peaks = np.max(np.abs(data[:2, :100]), axis=1)
    if not ((7.8e-6 < peaks) & (peaks < 8.001e-6)).all():
        raise ValueError(f"expected a gently drifting 8 µV alpha wave, got {peaks} V")
    np.testing.assert_array_equal(data[:2, -100:], 0)
    np.testing.assert_array_equal(np.flatnonzero(data[2]) + raw.first_samp, [sample])
    events = mne.find_events(raw, stim_channel="STI 101", shortest_event=1, verbose="ERROR")
    np.testing.assert_array_equal(events, [[sample, 0, 77]])
    triggers = []
    for annotation in raw.annotations:
        text = annotation["description"]
        onset = round(annotation["onset"] * 200)
        extras = annotation["extras"]
        if text == "event 77":
            triggers.append((onset, round(annotation["duration"] * 200)))
        else:
            pair = (extras.get("client_id"), extras.get("trace_id"))
            command = receipts.pop(pair, None)
            if not command or f": {command} " not in text or not raw.first_samp <= onset <= raw.last_samp:
                raise ValueError(f"unexpected control receipt {annotation}")
            if command in ("setup.load", "scan.start"):
                if onset != raw.first_samp or extras.get("before_recording") != 1 or "synthetic://" in text:
                    raise ValueError(f"invalid setup receipt {annotation}")
    if receipts or triggers != [(sample, 1)]:
        raise ValueError(f"missing control receipts {receipts} or wrong trigger annotations {triggers}")
    print(f"Matched trigger 77 at sample {sample}, recording {raw.first_samp}..{raw.last_samp}, "
          "200 Hz, 5 ms, two EEG channels, six changes and two invalid device requests.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", required=True, type=Path)
    args = parser.parse_args()
    require_reference()
    suffix = ".exe" if os.name == "nt" else ""
    with tempfile.TemporaryDirectory() as work:
        root = Path(work).resolve()
        output = root / "recordings"
        output.mkdir()
        session = McpSession(args.bin / ("mne_mcp" + suffix), root, output, 60)
        try:
            service = Service(args.bin / ("mne_scan" + suffix), ["--headless", "--control", "--output", str(output)],
                              session, "mne_scan", {}, 60)
            try:
                operator = OperatorClient(session.settings, service.process.pid)
                try:
                    sample, receipts = record(session, operator)
                finally:
                    operator.close()
            finally:
                service.stop(lambda: session.call("mne_command", "scan.quit", {}))
        finally:
            session.close()
        with mne.io.read_raw_fif(output / "synthetic_raw.fif", verbose="ERROR") as raw:
            check(raw, sample, receipts)


if __name__ == "__main__":
    main()
