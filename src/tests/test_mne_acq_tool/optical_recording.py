# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Recover simulated concentration changes from two-wavelength SNIRF detector voltages."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import h5py  # noqa: F401 - required by read_raw_snirf
    import mne
    import numpy as np
    from mne.preprocessing.nirs import beer_lambert_law, optical_density
except ImportError as error:
    print(f"MNE-Python SNIRF dependencies unavailable: {error}")
    sys.exit(77)


def record(executable, root, mode):
    path = root / f"{mode}.snirf"
    uri = (
        "synthetic://?profile=gnautilus-fnirs&eeg=8&sfreq=500&realtime=0"
        f"&duration=20&seed=7&block=47&fnirs_output={mode}"
    )
    result = subprocess.run(
        [executable, "--json", "record", uri, str(path)],
        capture_output=True, timeout=30,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    report, = json.loads(result.stdout)["recordings"]
    assert report["lost"] == 0 and report["samples"] == 200 and report["events"] == 19
    return mne.io.read_raw_snirf(path, preload=True, verbose="error")


def check(executable, root):
    conc = record(executable, root, "concentration")
    amp = record(executable, root, "amplitude")
    assert conc.get_data().shape == amp.get_data().shape == (16, 200)
    assert set(amp.get_channel_types()) == {"fnirs_cw_amplitude"}
    loc = np.array([ch["loc"] for ch in amp.info["chs"]])
    np.testing.assert_array_equal(loc[:, 9], np.tile([760, 850], 8))
    assert np.unique(loc[:, 3:6], axis=0).shape == (8, 3)
    assert np.unique(loc[:, 6:9], axis=0).shape == (2, 3)
    np.testing.assert_array_equal(amp.annotations.onset, conc.annotations.onset)

    # Invert the modified Beer-Lambert law for 30 mm, pathlength factor 6.
    # Extinction coefficients from https://omlc.org/spectra/hemoglobin/summary.html
    extinction = np.array([[586.0, 1548.52], [1058.0, 691.32]]) * 0.2303
    od = np.einsum("ab,pbt->pat", extinction, conc.get_data().reshape(8, 2, 200))
    volts = (0.25 * np.exp(-od * 6 * 0.030 * 1000)).reshape(16, 200)
    np.testing.assert_array_equal(amp.get_data(), volts.astype(np.float32))

    recovered = beer_lambert_law(optical_density(amp), ppf=6.0)
    assert recovered.ch_names == conc.ch_names
    # MNE normalizes optical density by the mean intensity. Compare changes from
    # the first sample, propagating two float32 rounding errors through the inverse.
    error = recovered.get_data() - conc.get_data()
    error -= error[:, :1]
    inverse = np.linalg.inv(extinction * 6 * 0.030 * 1000)
    bound = 2 * np.finfo(np.float32).eps * np.linalg.norm(inverse, ord=np.inf)
    assert np.max(np.abs(error)) <= bound, (np.max(np.abs(error)), bound)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        check(sys.argv[1], Path(folder))
