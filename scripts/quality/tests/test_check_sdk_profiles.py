#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

#
# @since    3.0.0
# @date     December, 2026
#
#
# @brief    Tests for scripts/quality/check_sdk_profiles.py.
"""Tests for ``scripts/quality/check_sdk_profiles.py``: every library is in one SDK profile, every profile holds the
libraries its libraries link, and an installed profile holds its libraries only.

Run with::

    python3 -m unittest discover -s scripts/quality/tests -v
"""

from __future__ import annotations

import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "check_sdk_profiles.py"
_spec = importlib.util.spec_from_file_location("check_sdk_profiles", _SCRIPT)
checker = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("check_sdk_profiles", checker)
_spec.loader.exec_module(checker)

_GRAPH = {
    "mne_base": [],
    "mne_math": ["mne_base"],
    "mne_io": ["mne_base", "mne_math"],
    "mne_dsp": ["mne_io"],
    "mne_viz_qt": ["mne_dsp"],
}
_PROFILES = [
    {"name": "core", "extends": [], "libraries": ["mne_base", "mne_math", "mne_io"], "consumer": ["io"]},
    {"name": "signal", "extends": ["core"], "libraries": ["mne_dsp"], "consumer": ["io", "dsp"]},
    {"name": "full", "extends": ["signal"], "libraries": ["mne_viz_qt"], "optional": ["mne_viz_qt"]},
]


class ProfileFileTest(unittest.TestCase):
    def errors(self, profiles: list[dict]) -> list[str]:
        return checker.check_profiles(profiles, _GRAPH, {"mne_viz_qt"})

    def test_repository_profiles_match_the_dependency_graph(self) -> None:
        profiles = checker.load_profiles(checker.PROFILES_FILE)
        self.assertEqual(checker.check_profiles(profiles, checker.dependency_graph(), checker.qt_libraries()), [])
        self.assertEqual([p["name"] for p in profiles], ["core", "acquisition", "neuro", "signal", "full"])

    def test_valid_profiles_pass(self) -> None:
        self.assertEqual(self.errors(_PROFILES), [])
        self.assertEqual(checker.resolve(_PROFILES, "signal")[0], {"mne_base", "mne_math", "mne_io", "mne_dsp"})

    def test_profile_without_a_linked_library_fails(self) -> None:
        profiles = copy.deepcopy(_PROFILES)
        profiles[0]["libraries"].remove("mne_math")
        profiles[2]["libraries"].append("mne_math")
        errors = self.errors(profiles)
        self.assertTrue(any("core: mne_io links mne_math" in e for e in errors), errors)

    def test_library_in_no_profile_or_in_two_fails(self) -> None:
        profiles = copy.deepcopy(_PROFILES)
        profiles[1]["libraries"] = []
        self.assertTrue(any(e.startswith("mne_dsp is in no profile") for e in self.errors(profiles)))
        profiles = copy.deepcopy(_PROFILES)
        profiles[1]["libraries"].append("mne_io")
        self.assertTrue(any("which profile 'core' lists already" in e for e in self.errors(profiles)))

    def test_qt_library_must_be_optional(self) -> None:
        profiles = copy.deepcopy(_PROFILES)
        del profiles[2]["optional"]
        self.assertIn("full: mne_viz_qt links Qt and must be optional (the SDK builds without Qt)", self.errors(profiles))

    def test_extends_a_later_profile_and_foreign_consumer_component_fail(self) -> None:
        profiles = copy.deepcopy(_PROFILES)
        profiles[0]["extends"] = ["signal"]
        self.assertIn("core: extends 'signal', which is not a profile defined before it", self.errors(profiles))
        profiles = copy.deepcopy(_PROFILES)
        profiles[0]["consumer"] = ["dsp"]
        self.assertEqual(self.errors(profiles), ["core: consumer component 'dsp' is no library of the profile"])


class InstalledProfileTest(unittest.TestCase):
    def setUp(self) -> None:
        work = checker.REPO_ROOT / "build"
        work.mkdir(parents=True, exist_ok=True)
        self._dir = tempfile.TemporaryDirectory(dir=work)
        self.prefix = Path(self._dir.name)
        config = self.prefix / "lib" / "cmake" / "MNE-CPP"
        config.mkdir(parents=True)
        (config / "MNE-CPPConfig.cmake").write_text("", encoding="utf-8")
        for lib in ("mne_base", "mne_math", "mne_core", "mne_io", "mne_channels"):
            (config / f"{lib}Targets.cmake").write_text("", encoding="utf-8")
            (config / f"{lib}Targets-release.cmake").write_text("", encoding="utf-8")
            (self.prefix / "lib" / f"lib{lib}.3.0.0.dylib").write_text("", encoding="utf-8")
            headers = self.prefix / "include" / "mne" / lib.removeprefix("mne_")
            headers.mkdir(parents=True)
            (headers / f"{lib}.h").write_text("", encoding="utf-8")
        self.profiles = checker.load_profiles(checker.PROFILES_FILE)
        self.graph = checker.dependency_graph()

    def tearDown(self) -> None:
        self._dir.cleanup()

    def errors(self) -> list[str]:
        return checker.check_installed(self.prefix, self.profiles, self.graph, "core")

    def test_core_profile_passes(self) -> None:
        self.assertEqual(self.errors(), [])

    def test_library_of_another_profile_fails(self) -> None:
        (self.prefix / "lib" / "libmne_dsp.so.3").write_text("", encoding="utf-8")
        (self.prefix / "lib" / "cmake" / "MNE-CPP" / "mne_dspTargets.cmake").write_text("", encoding="utf-8")
        (self.prefix / "include" / "mne" / "acq").mkdir(parents=True)
        (self.prefix / "include" / "mne" / "acq" / "acq.h").write_text("", encoding="utf-8")
        errors = self.errors()
        self.assertIn("core: holds lib/libmne_dsp.so.3 of mne_dsp, a library of another profile", errors)
        self.assertIn("core: holds the targets file of mne_dsp, a library of another profile", errors)
        self.assertTrue(any("holds the headers of mne_acq" in e for e in errors), errors)

    def test_missing_library_of_the_profile_fails(self) -> None:
        (self.prefix / "lib" / "cmake" / "MNE-CPP" / "mne_ioTargets.cmake").unlink()
        self.assertEqual(self.errors(), ["core: the targets file of mne_io is missing"])


if __name__ == "__main__":
    unittest.main()
