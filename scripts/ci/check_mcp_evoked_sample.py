# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Check the MCP Inspector tools/call result for the sample auditory and visual averages."""

import json
import math
from pathlib import Path
import sys


def check_sample(response: dict) -> None:
    """Compare with mne.read_evokeds('sample_audvis-ave.fif', proj=False) in MNE-Python 1.13.2."""
    if response.get("isError") is not False:
        raise ValueError(f"Inspector could not read the averages: {response.get('content')}")
    content = response["structuredContent"]
    if content["tool"] != "mne_evoked_data_summary" or content["exit_code"] != 0:
        raise ValueError("Expected a successful call to mne_evoked_data_summary")
    sets = content["result"]["sets"]
    conditions = [("Left Auditory", 55), ("Right Auditory", 61), ("Left visual", 67), ("Right visual", 58)]
    if len(sets) != len(conditions):
        raise ValueError(f"Expected four sample conditions, got {len(sets)}")
    channels = {"MEG_GRAD": 204, "MEG_MAG": 102, "EEG": 60, "EOG": 1, "STIM": 9}
    sfreq = 600.614990234375
    for index, (comment, nave) in enumerate(conditions, start=1):
        row = sets[index - 1]
        expected = {"index": index, "comment": comment, "nave": nave, "aspect": "Average",
                    "channels": sum(channels.values()), "channel_types": channels, "samples": 421, "sfreq": sfreq}
        for key, value in expected.items():
            if row[key] != value:
                raise ValueError(f"{comment} {key}: expected {value}, got {row[key]}")
        # The FIFF sample indices include both ends. The tool stores seconds as float32.
        for key, sample in (("tmin", -120), ("tmax", 300)):
            if not math.isclose(row[key], sample / sfreq, rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"{comment} {key}: expected {sample / sfreq} s, got {row[key]} s")


if __name__ == "__main__":
    check_sample(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print("MCP Inspector verified all four sample averages, their channel types, trial counts and timing.")
