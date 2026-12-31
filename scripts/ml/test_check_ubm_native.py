# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Independent timing controls for the native 200 Hz Scan replay checker."""

import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.ml import check_ubm_native as replay


class ReplayClock(unittest.TestCase):
    # Calibration ends at 19,000. The next contexts finish at 20,600
    # and 20,800, the latter in the short final block.
    events = [(200 + i * 1600, 1 + i % 4) for i in range(12)]
    stream = np.zeros((1, 20800))
    lines = """window 19400 20659 2 17 1 4 3 2
scheduled 20659 22
window 19600 20800 1 35 5 3 2 1
scheduled 20800 335
pacing 25 0 300
"""

    def run_check(self, lines, streaming=False):
        out = io.StringIO()
        scores = np.array([[1, 4, 3, 2], [5, 3, 2, 1]])
        with (patch.object(replay, "reference", return_value=scores),
              patch.object(replay.subprocess, "check_output", return_value=lines),
              contextlib.redirect_stdout(out)):
            replay.check_windows(SimpleNamespace(paced=not streaming, streaming=streaming), [], None, self.stream, None, self.events, "meg")
        return out.getvalue()

    def test_late_producer_counts_towards_latency(self):
        report = self.run_check(self.lines)
        self.assertIn("producer delay max 300.00 ms", report)
        self.assertIn("0 of 25 blocks", report)
        self.assertIn("6335.00 ms", report)  # 6 s lookahead + 300 ms lateness + 35 ms processing

    def test_overdue_blocks_fail_even_when_all_predictions_match(self):
        with self.assertRaisesRegex(RuntimeError, "fell behind at 200 Hz"):
            self.run_check(self.lines.replace("pacing 25 0 300", "pacing 25 1 400"))

    def test_streaming_uses_publication_clock(self):
        report = self.run_check(self.lines, streaming=True)
        self.assertIn("commit to worker publication", report)
        self.assertIn("6335.00 ms", report)

    def test_streaming_rejects_reordered_publications(self):
        # The second block arrives 705 ms later. This would put its publication
        # 65 ms before the first, despite nonnegative per-window times.
        lines = self.lines.replace("2 17 ", "2 1100 ").replace("659 22", "659 1105")
        with self.assertRaisesRegex(ValueError, "chronological"):
            self.run_check(lines, streaming=True)

    def test_streaming_rejects_missing_decisions(self):
        with self.assertRaisesRegex(ValueError, "one finite decision"):
            self.run_check(self.lines.replace("window 19600", "missing 19600"), streaming=True)

    def test_dropped_streaming_jobs_abort_before_oracle_inference(self):
        for error, message in (
            (replay.subprocess.CalledProcessError(1, [], stderr="136 of 163 windows processed, 27 dropped"), "27 dropped"),
            (replay.subprocess.TimeoutExpired([], 600), "exceeded 600 s"),
        ):
            with (self.subTest(error=error), patch.object(replay, "reference") as oracle,
                  patch.object(replay.subprocess, "check_output", side_effect=error),
                  self.assertRaisesRegex(RuntimeError, f"meg streaming replay.*{message}")):
                replay.check_windows(SimpleNamespace(paced=False, streaming=True), [], None, self.stream,
                                     None, self.events, "meg")
            oracle.assert_not_called()

    def test_invalid_timing_cannot_pass_parity(self):
        for old, new in ((" 335", " 34"), (" 335", " nan"), (" 335", " 445"),
                         ("scheduled", "missing"), ("scheduled 20659", "scheduled 20660"),
                         ("pacing 25", "pacing 26"), (" 0 300", " -1 300"), (" 0 300", " 0 inf")):
            with self.subTest(replacement=new), self.assertRaises((ValueError, AssertionError)):
                self.run_check(self.lines.replace(old, new))
