#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Run a local Analyze decoding job with an isolated read root."""

import json
from pathlib import Path
import sys
import tempfile


def run(program, data, params, command, *, reject=()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflows"))
    from run_scenarios import McpSession
    with tempfile.TemporaryDirectory(prefix="mne-decoding-") as directory:
        root = Path(directory)
        path = root / "trials.json"
        path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        session = McpSession(program, root, root, 120, extra_arguments=["--read-root", str(root)])
        try:
            def call(command, values):
                reply = session.call("mne_app_analyze", command, values)
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply["result"]
            for name, invalid in reject:
                bad_path = root / f"{name}.json"
                bad_path.write_text(json.dumps(invalid, allow_nan=False), encoding="utf-8")
                job = call(command, dict(params, file=str(bad_path)))
                status = call("app.job", dict(job=str(job["job"]), wait_s=120))
                if status["state"] != "failed" or status["error"]["code"] != "invalid_params":
                    raise RuntimeError(f"Expected invalid_params for {name}, got {status['state']}")
            job = call(command, dict(params, file=str(path)))
            status = call("app.job", dict(job=str(job["job"]), wait_s=120))
            if status["state"] != "done":
                raise RuntimeError(status.get("error", status["state"]))
            return status["result"]
        finally:
            session.close()
