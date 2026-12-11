#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

#
# @since    3.0.0
# @date     December, 2026
#
#
# @brief    Tests for scripts/packaging/update_package_hashes.py.
"""Tests for ``scripts/packaging/update_package_hashes.py``: the vcpkg port and the conda recipe carry the version of
``src/CMakeLists.txt``, and pointing them at a release writes its version and source hashes into both.

Run with::

    python3 -m unittest discover -s scripts/quality/tests -v
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SCRIPT = Path(__file__).resolve().parents[2] / "packaging" / "update_package_hashes.py"
_spec = importlib.util.spec_from_file_location("update_package_hashes", _SCRIPT)
updater = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("update_package_hashes", updater)
_spec.loader.exec_module(updater)


class PackageVersionTest(unittest.TestCase):
    def test_packages_carry_the_project_version(self) -> None:
        self.assertEqual(updater.check(updater.project_version()), [])

    def test_release_hashes_are_written_into_port_and_recipe(self) -> None:
        work = updater.REPO_ROOT / "build"
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            copies = {}
            for name in ("VCPKG_MANIFEST", "VCPKG_PORTFILE", "CONDA_RECIPE"):
                copies[name] = Path(tmp) / getattr(updater, name).name
                shutil.copy(getattr(updater, name), copies[name])
            with mock.patch.multiple(updater, REPO_ROOT=Path(tmp), **copies):
                updater.write("3.0.1", "a" * 128, "b" * 64)
                self.assertEqual(updater.check("3.0.1"), [])
            self.assertEqual(json.loads(copies["VCPKG_MANIFEST"].read_text(encoding="utf-8"))["version"], "3.0.1")
            self.assertIn(f"SHA512 {'a' * 128}\n", copies["VCPKG_PORTFILE"].read_text(encoding="utf-8"))
            recipe = copies["CONDA_RECIPE"].read_text(encoding="utf-8")
            self.assertIn(f'sha256: "{"b" * 64}"', recipe)
            self.assertIn('  version: "3.0.1"', recipe)


if __name__ == "__main__":
    unittest.main()
