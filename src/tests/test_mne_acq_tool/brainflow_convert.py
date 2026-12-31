# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Compare native BrainFlow file conversion with a generated recording and MNE-Python."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import mne
    import numpy as np
except ImportError as error:
    print(f"MNE-Python unavailable: {error}")
    sys.exit(77)


def check(executable, root):
    # More than twelve ring lengths, with an event on the last sample of a partial buffer.
    source = root / "session 100% data.tsv"
    target = root / "session_raw.fif"
    samples = np.arange(12289)
    data = np.zeros((len(samples), 15))
    data[:, 0] = samples % 256
    for row in range(1, 13):
        data[:, row] = samples * row * 0.125 - 170
    data[:, 13] = 1_700_000_000.125 + samples / 200
    data[[17, 1024, 12100, 12288], 14] = [7, 7.5, 23, 42]
    np.savetxt(source, data, delimiter="\t", fmt="%.17g")

    def convert(output, code=0):
        result = subprocess.run(
            [executable, "--board", "ganglion", "--fileIn", str(source), "--fileOut", str(output), "--json"],
            capture_output=True, timeout=30,
        )
        assert result.returncode == code, (result.returncode, result.stdout, result.stderr)
        return json.loads(result.stderr if code else result.stdout)

    assert convert(target) == {"files": [str(target)], "samples": len(samples), "sfreq_hz": 200, "events": 3}
    with mne.io.read_raw_fif(target, preload=True, verbose="ERROR") as raw:
        assert raw.n_times == len(samples) and raw.info["sfreq"] == 200
        assert raw.info["meas_date"].timestamp() == data[0, 13]
        assert raw.get_channel_types()[1:5] == ["eeg"] * 4
        assert raw.ch_names[-3:] == ["TIMESTAMP", "MARKER", "STI 101"]
        # FIFF stores channel calibrations as float32, including microvolts to volts.
        expected = data.T.copy()
        expected[1:5] *= float(np.float32(1e-6))
        np.testing.assert_array_equal(raw.get_data()[:15], expected)
        trigger = np.zeros(len(samples))
        trigger[[17, 12100, 12288]] = [7, 23, 42]
        np.testing.assert_array_equal(raw.get_data()[15], trigger)
        np.testing.assert_array_equal(raw.annotations.description, ["7", "23", "42"])
        np.testing.assert_array_equal(np.rint(raw.annotations.onset * 200), [17, 12100, 12288])
        assert str(root) not in raw.info["description"]

    original = target.read_bytes()
    assert convert(target, 2)["code"] == "output"
    assert target.read_bytes() == original
    invalid = root / "invalid_raw.fif"
    source.write_text("0\t1\t2\n", encoding="ascii")
    assert convert(invalid, 2)["code"] == "input" and not invalid.exists()
    data[0, 13] = np.nan
    np.savetxt(source, data[:1], delimiter="\t")
    assert convert(invalid, 2)["code"] == "timestamp" and not invalid.exists()


with tempfile.TemporaryDirectory() as directory:
    check(sys.argv[1], Path(directory))
