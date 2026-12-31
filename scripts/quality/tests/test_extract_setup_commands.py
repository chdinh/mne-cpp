#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Checks for ``scripts/onboarding/extract_setup_commands.py``."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("extract_setup_commands",
                                               _REPO_ROOT / "scripts" / "onboarding" / "extract_setup_commands.py")
assert _spec is not None and _spec.loader is not None
extractor = importlib.util.module_from_spec(_spec)
sys.modules["extract_setup_commands"] = extractor
_spec.loader.exec_module(extractor)

DOC = """# Setup

{/* onboarding: unix */}
```bash
# fetch the dependencies
./init.sh

cmake --build build --parallel
```

An unmarked block is documentation only:

```bash
./scripts/build_project.sh all
```

{/* onboarding: windows */}
```bat
REM Windows
.\\init.bat
```

{/* onboarding: unix */}
```bash
./out/Release/examples/ex_math
```
"""


class ExtractSetupCommandsTest(unittest.TestCase):
    def test_marked_blocks_in_order_without_comments(self) -> None:
        self.assertEqual(extractor.extract(DOC, "doc.mdx"), {
            "unix": ["./init.sh", "cmake --build build --parallel", "./out/Release/examples/ex_math"],
            "windows": [".\\init.bat"],
        })

    def test_marker_without_block_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "doc.mdx:2: onboarding marker 'unix'"):
            extractor.extract("text\n{/* onboarding: unix */}\nnot a block\n", "doc.mdx")

    def test_committed_commands_match_the_docs(self) -> None:
        self.assertEqual(extractor.main(["--check"]), 0)

    def test_extracts_the_verbatim_cpp_program(self) -> None:
        docs = extractor.extract_docs(_REPO_ROOT)
        self.assertIn("#include <mne/acq/acq.h>", docs["sdk-main"])
        self.assertIn("", docs["sdk-main"])
        self.assertIn("find_package(MNE-CPP 3.0 REQUIRED COMPONENTS acq)", docs["sdk-cmake"])
        self.assertLessEqual(len(docs["sdk-main"]), 25)
        for platform in ("windows", "unix"):
            self.assertTrue(docs["installer-" + platform][-1].endswith("mne_acq info synthetic://"))
        docs["sdk-main"].extend([""] * 26)
        with patch.object(extractor, "extract_docs", return_value=docs), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(extractor.main(["--check"]), 1)

    def test_unclosed_fence_cannot_consume_the_rest_of_a_page(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated"):
            extractor.extract("{/* onboarding: sdk-main */}\n```cpp\nint main() {}", "doc.mdx")

    def test_documented_builds_bound_their_jobs(self) -> None:
        # A bare --parallel ran out of memory on a 16 GB onboarding runner
        texts = [(_REPO_ROOT / path).read_text(encoding="utf-8")
                 for path in (*extractor.DOCS, "init.sh", "init.bat")]
        texts += [command for commands in extractor.extract(
            (_REPO_ROOT / extractor.DOCS[0]).read_text(encoding="utf-8"), "doc").values() for command in commands]
        for text in texts:
            for line in text.splitlines():
                if "cmake --build" in line and "--parallel" in line:
                    self.assertRegex(line, r"--parallel\s+\S", line)

    def test_documented_script_paths_exist(self) -> None:
        # The guide pointed at ./scripts/build_project.sh long after it moved to scripts/build/
        self.assertEqual(extractor.missing_scripts(_REPO_ROOT), [])
        self.assertEqual(extractor.missing_scripts_in(DOC, _REPO_ROOT, "doc.mdx"),
                         ["doc.mdx:14: ./scripts/build_project.sh"])

    def test_edited_doc_command_is_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for doc in extractor.DOCS:
                text = (_REPO_ROOT / doc).read_text(encoding="utf-8")
                self.assertIn("./init.sh\n", text)
                target = Path(tmp) / doc
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text.replace("./init.sh\n", "./init.sh --linkage static\n", 1), encoding="utf-8")
            original = extractor.REPO_ROOT
            extractor.REPO_ROOT = Path(tmp)
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(extractor.main(["--check"]), 1)
            finally:
                extractor.REPO_ROOT = original


_run_spec = importlib.util.spec_from_file_location("run_setup_commands",
                                                   _REPO_ROOT / "scripts" / "onboarding" / "run_setup_commands.py")
assert _run_spec is not None and _run_spec.loader is not None
runner = importlib.util.module_from_spec(_run_spec)
sys.modules["run_setup_commands"] = runner
_run_spec.loader.exec_module(runner)


_first_spec = importlib.util.spec_from_file_location("time_first_data",
                                                    _REPO_ROOT / "scripts" / "onboarding" / "time_first_data.py")
assert _first_spec is not None and _first_spec.loader is not None
first_data = importlib.util.module_from_spec(_first_spec)
_first_spec.loader.exec_module(first_data)


class FirstDataTest(unittest.TestCase):
    def test_only_the_expected_final_program_can_satisfy_the_clock(self):
        block = first_data.FirstBlock(2)
        row = first_data.ROW + " 1e-5 -2e-6 3e-7 -4e-6 5e-6 -6e-7 7e-6 -8e-6"
        block.observe(1, first_data.BLOCK, 1)
        block.observe(1, row, 1)
        block.observe(2, row, 2)
        self.assertIsNone(block.elapsed)
        block.observe(2, first_data.BLOCK, 3)
        for invalid in ("1 -1", "nan 2 3 4 5 6 7 -8", "0 0 0 0 0 0 0 0", "1 2 3 4 5 6 7 bad"):
            block.observe(2, first_data.ROW + " " + invalid, 4)
        self.assertIsNone(block.elapsed)
        block.observe(2, row, 5)
        block.observe(2, row, 6)
        self.assertEqual(block.elapsed, 5)
        self.assertEqual(block.samples[1], -2e-6)

    def test_installer_and_sdk_must_return_identical_samples(self):
        samples = {name: dict(ok=True, samples_v=[1., -1.] * 4) for name in first_data.LIMITS}
        self.assertTrue(first_data.compare(samples))
        samples["sdk"]["samples_v"].reverse()
        self.assertFalse(first_data.compare(samples))
        self.assertFalse(samples["installer"]["ok"] or samples["sdk"]["ok"])

    def test_missing_data_or_time_equal_to_limit_fails(self):
        def simulate(*args, observe, **kwargs):
            observe(0, first_data.BLOCK, 1)
            if seconds is not None:
                observe(0, first_data.ROW + " 1 -2 3 -4 5 -6 7 -8", seconds)
            return dict(ok=True, steps=[])

        def prepare(work, release, env):
            runtime = work / "consumer/mne-local/tools/3.0.0-test/lib/libmne_acq.so"
            runtime.parent.mkdir(parents=True)
            runtime.touch()

        docs = {"installer-unix": ["mne_acq info synthetic://"]}
        for seconds, passed in ((None, False), (299.9999, True), (300., False)):
            with self.subTest(seconds=seconds), patch.object(first_data, "prepare_launcher", side_effect=prepare), \
                    patch.object(first_data, "run", side_effect=simulate):
                result = first_data.measure("installer", "linux", docs, _REPO_ROOT, _REPO_ROOT, None)
                self.assertEqual(result["ok"], passed)


class RunSetupCommandsTest(unittest.TestCase):
    def test_linux_follows_its_prerequisites_then_the_unix_path(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(runner.main(["--os", "linux", "--dry-run"]), 0)
        documented = extractor.extract_docs(_REPO_ROOT)
        self.assertEqual(output.getvalue().splitlines(), documented["linux"] + documented["unix"])

    @unittest.skipIf(sys.platform == "win32", "runs a bash session")
    def test_one_session_stops_at_the_first_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            result = runner.run("macos", ["export ONBOARDING_PROBE=1", "test \"$ONBOARDING_PROBE\" = 1", "false",
                                          "echo never"], Path(tmp))
        self.assertFalse(result["ok"])
        self.assertEqual(result["failed_step"], "false")
        self.assertEqual([s["ok"] for s in result["steps"]], [True, True, False, False])
        self.assertIsNone(result["steps"][3]["seconds"])
        self.assertIn("| `false` |", runner.summary_markdown(result))
        # The pinned dependency versions go into the report, so a failure can be traced to them
        self.assertEqual(result["dependencies"]["QT_VERSION"],
                         runner.dependency_pins()["QT_VERSION"])
        self.assertRegex(result["dependencies"]["QT_VERSION"], r"^\d+\.\d+\.\d+$")

    @unittest.skipIf(sys.platform == "win32", "runs a bash session")
    def test_a_session_that_ends_early_is_a_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            result = runner.run("macos", ["true", "exit 0", "echo never"], Path(tmp))
        self.assertFalse(result["ok"])
        self.assertEqual(result["failed_step"], "echo never")

    def test_windows_batch_files_return_to_the_session(self) -> None:
        # Without `call`, cmd.exe hands the session to init.bat and never runs the following steps
        script, _ = runner.script_for("windows", [".\\init.bat", "cmake --version", "scripts\\x.cmd --y"])
        lines = script.splitlines()
        self.assertIn("call .\\init.bat", lines)
        self.assertIn("cmake --version", lines)
        self.assertIn("call scripts\\x.cmd --y", lines)


if __name__ == "__main__":
    unittest.main()
