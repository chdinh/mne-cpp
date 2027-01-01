#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2027 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

#
# @since    3.0.0
# @date     January, 2027
#
#
# @brief    Tests of the short output of scripts/build/dev.py.
"""The wrapper must shorten the output of a build or test run without hiding a failure or a skipped test."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "build"))

import dev  # noqa: E402

ROOT = Path("/work/mne-cpp")


class BuildOutput(unittest.TestCase):
    def report(self, output: str, code: int = 1, limit: int = 12) -> list[str]:
        return dev.build_report(output, code, limit, ROOT)

    def test_success_is_one_line(self) -> None:
        output = "[1/2] Building CXX object a.o\n[2/2] Linking CXX executable error_test\n"
        self.assertEqual(self.report(output, 0), ["BUILD OK (0 warnings)"])

    def test_an_error_in_a_header_is_listed_once_without_its_excerpt(self) -> None:
        one = ("In file included from ../src/a.cpp:3:\n../src/libs/mne/core/info.h:12:5: error: 'x' was not declared\n"
               "   12 |     x = 1;\n      |     ^\n../src/libs/mne/core/info.h:9:1: note: declared here\n")
        self.assertEqual(self.report(one + "[3/9] Building b.o\n" + one),
                         ["src/libs/mne/core/info.h:12: error: 'x' was not declared",
                          "BUILD FAILED (exit 1, 1 distinct errors, 0 warnings)"])

    def test_msvc_paths_are_relative_and_errors_precede_warnings(self) -> None:
        output = ("D:\\work\\mne-cpp\\src\\a.cpp(7): warning C4456: declaration of 'i' hides previous local declaration\n"
                  "D:\\work\\mne-cpp\\src\\a.cpp(9,3): error C2065: 'y': undeclared identifier\n")
        lines = dev.build_report(output, 1, 12, Path("D:/work/mne-cpp"))
        self.assertEqual(lines[0], "src/a.cpp:9: error: C2065: 'y': undeclared identifier")
        self.assertTrue(lines[1].startswith("src/a.cpp:7: warning: C4456"))

    def test_an_error_outside_the_repository_names_the_own_code(self) -> None:
        output = ("../src/libs/mne/core/info.cpp:40:9:   required from here\n"
                  "/usr/include/c++/16/bits/stl_algo.h:55:2: error: no match for 'operator<'\n")
        self.assertIn("[required from src/libs/mne/core/info.cpp:40]", self.report(output)[0])

    def test_linker_and_ninja_errors_are_found(self) -> None:
        for line in ("/usr/bin/ld: a.o: undefined reference to `mne::f()'", "a.obj : error LNK2019: unresolved external symbol f",
                     "ninja: error: loading 'build.ninja'", "CMake Error at CMakeLists.txt:3 (foo):"):
            self.assertEqual(self.report(line + "\n")[0], line)

    def test_the_limit_says_how_much_is_left_out(self) -> None:
        output = "".join(f"../src/a.cpp:{i}:1: error: e{i}\n" for i in range(5))
        self.assertEqual(self.report(output, limit=2)[2:], ["... 3 more in the log", "BUILD FAILED (exit 1, 5 distinct errors, 0 warnings)"])

    def test_an_unknown_failure_is_not_silent(self) -> None:
        self.assertIn("g++: internal trouble", self.report("g++: internal trouble\n"))


class TestOutput(unittest.TestCase):
    PASSED = "1/2 Test #1: test_core_info ........   Passed    0.11 sec\n"
    def test_a_crash_counts_as_a_failure(self) -> None:
        for result in ("Exit code 0xc0000409***Exception:", "***Exception: SegFault", "Subprocess aborted***Exception:", "***Timeout"):
            report = dev.test_report(f"1/1 Test #1: test_io_raw ........{result}   5.46 sec\n", 8, 5)
            self.assertIn("TEST FAILED (0 passed, 1 failed, 0 test functions skipped)", report, result)
            self.assertTrue(report[0].startswith("test_io_raw: "), report[0])
            self.assertNotIn("*", report[0])

    FAILED = ("2/2 Test #2: test_io_raw .........***Failed    1.20 sec\nPASS   : TestIo::reads()\n"
              "FAIL!  : TestIo::writes() Compared values are not the same\n   Actual   (a): 1\n   Expected (b): 2\n"
              "   Loc: [../src/tests/test_io_raw.cpp(12)]\n")

    def test_success_counts_skipped_functions(self) -> None:
        log = "PASS   : T::a()\nSKIP   : T::b() no mne-cpp-test-data\nSKIP   : T::b() no mne-cpp-test-data\n"
        self.assertEqual(dev.test_report(self.PASSED, 0, 12, log),
                         ["skipped: T::b() no mne-cpp-test-data", "TEST OK (1 passed, 0 failed, 1 test functions skipped)"])

    def test_a_failure_keeps_its_check_values_and_location(self) -> None:
        lines = dev.test_report(self.PASSED + self.FAILED, 8, 12)
        self.assertEqual(lines[0], "test_io_raw: Failed after 1.20 s")
        self.assertEqual(len(lines), 6)
        self.assertIn("  Loc: [../src/tests/test_io_raw.cpp(12)]", lines)
        self.assertNotIn("PASS", "\n".join(lines))

    def test_no_match_is_not_a_success(self) -> None:
        self.assertEqual(dev.test_report("No tests were found!!!\n", 0, 12), ["NO TEST RAN (no test matches)"])


class StaticGates(unittest.TestCase):
    def test_the_gates_are_those_of_the_workflow(self) -> None:
        workflow = (REPO_ROOT / dev.WORKFLOW).read_text(encoding="utf-8")
        gates = [" ".join(c) for c in dev.quality_commands(workflow)]
        self.assertIn("scripts/quality/check_format.py --all", gates)
        self.assertIn("scripts/quality/check_headers.py", gates)
        self.assertIn("-m scripts.license_headers.validate", gates)
        self.assertGreater(len(gates), 20)
        self.assertFalse([g for g in gates if "pip" in g or "unittest" in g or "$" in g])
        self.assertEqual(len(dev.quality_commands(workflow, unit_tests=True)), len(gates) + 1)

    def test_a_gate_that_cannot_run_is_named_but_is_not_a_pass(self) -> None:
        results = [("a.py", 0, "", 1.0), ("b.py", 1, "ModuleNotFoundError: No module named 'mne'", 1.0),
                   ("c.py", 2, "ERROR: the jsonschema package is needed (python3 -m pip install jsonschema)", 1.0)]
        lines, code = dev.check_report(results, 12)
        self.assertEqual((lines, code), (["NOT RUN b.py: needs mne", "NOT RUN c.py: needs jsonschema",
                                         "CHECK INCOMPLETE (1 passed, 0 failed, 2 not run)"], 0))

    def test_a_failed_gate_shows_its_last_lines(self) -> None:
        lines, code = dev.check_report([("c.py", 1, "x\n\nFAIL reason\n", 1.0)], 1)
        self.assertEqual((lines[:2], code), (["FAILED c.py", "  FAIL reason"], 1))
        self.assertEqual(dev.check_report([], 12)[1], 1)


if __name__ == "__main__":
    unittest.main()
