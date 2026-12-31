# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Control cases for the UBM measurement runner, without models or native hardware."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.ml import benchmark_ubm as bench


class TestUBMBenchmark(unittest.TestCase):
    def setUp(self):
        self.measurement = dict(device="CPU", backend="onnx", size="xtiny", modality="eeg", runs=200,
                                warmup=10, weights="random initialisation, seed 33", samples=1600, channels=129,
                                p50_ms=17, p99_ms=25, p999_ms=27, peak_memory_mib=100, load_s=0.25)

    def test_bad_evidence(self):
        for key, value in (("runs", 199), ("warmup", 0), ("backend", "other"), ("weights", "pretrained"),
                           ("peak_memory_mib", 0), ("p99_ms", float("nan")), ("p999_ms", 20),
                           ("channels", 306), ("samples", 1599), ("size", "base"), ("modality", "meg")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.validate_measurement({**self.measurement, key: value}, "xtiny", "eeg", "cpu", 200)

    def test_cpu_fallback(self):
        with self.assertRaisesRegex(ValueError, "Requested coreml, ran on CPU"):
            bench.validate_measurement(self.measurement, "xtiny", "eeg", "coreml", 200)

    def run_fixture(self, missing=False, stale=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if not missing:
                (root / "universal-brain-xtiny-eeg-fp32-seed33.onnx").write_bytes(b"fixture")
            out = root / "report"
            if stale:
                out.mkdir()
                (out / "xtiny-eeg-cpu-t1.json").write_text(json.dumps(self.measurement))
            args = ["bench", "--example", "runner", "--models", str(root), "--out", str(out),
                    "--sizes", "xtiny", "--modalities", "eeg", "--devices", "cpu", "--threads", "1"]

            def execute(command, **kwargs):
                if not stale:
                    Path(command[-1]).write_text(json.dumps(self.measurement))
                return subprocess.CompletedProcess(command, 0)

            with (patch.object(sys, "argv", args), patch.object(bench, "machine", return_value={}),
                  patch.object(bench.os, "getloadavg", create=True, side_effect=OSError),
                  patch.object(bench.subprocess, "run", side_effect=execute),
                  contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO())):
                code = bench.main()
            return code, json.loads((out / "results.json").read_text()), (out / "results.md").read_text()

    def test_unavailable_load_is_not_zero(self):
        code, result, text = self.run_fixture()
        self.assertEqual(code, 0)
        self.assertEqual(result["failures"], [])
        self.assertIsNone(result["runs"][0]["load_before"])
        self.assertIn("n/a / n/a", text)

    def test_stale_output_does_not_count(self):
        code, result, text = self.run_fixture(stale=True)
        self.assertEqual(code, 1)
        self.assertEqual(result["runs"], [])
        self.assertIn("Incomplete measurements", text)

    def test_missing_model(self):
        code, result, _ = self.run_fixture(missing=True)
        self.assertEqual(code, 1)
        self.assertIn("Missing model", result["failures"][0])
