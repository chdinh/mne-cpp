#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

#
# @since    3.0.0
# @date     December, 2026
#
#
# @brief    The ONNX Runtime pin, its archive names and the checksum verification of the toolchain downloads.
"""ONNX Runtime is built from the pinned mirror, and downloaded archives are verified (T20.1).

The pin must name full commits, the version of external_deps.env and the archive names that download_toolchain.sh
and .bat ask for; toolchain_checksums.sha256 must hold well-formed lines; and download_toolchain.sh must accept an
archive whose SHA-256 matches its line, refuse one that does not, and pass one without a line.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CI = _REPO_ROOT / "scripts" / "ci"

_spec = importlib.util.spec_from_file_location("onnxruntime_build", _CI / "onnxruntime_build.py")
onnxruntime_build = importlib.util.module_from_spec(_spec)
sys.modules["onnxruntime_build"] = onnxruntime_build
_spec.loader.exec_module(onnxruntime_build)


class TestOnnxRuntimePin(unittest.TestCase):
    def test_pin_is_complete_and_matches_the_dependency_versions(self) -> None:
        pin = onnxruntime_build.load_pin()
        self.assertEqual(pin["version"], onnxruntime_build.external_version("ONNXRUNTIME_VERSION"))
        # A mirror the maintainers control, not the vendor's repository
        self.assertTrue(pin["mirror"]["repository"].startswith("https://github.com/"))
        self.assertNotEqual(pin["mirror"]["repository"], pin["upstream"]["repository"])
        for path, commit in pin["source"]["submodules"].items():
            with self.subTest(submodule=path):
                self.assertRegex(commit, r"^[0-9a-f]{40}$")
        self.assertRegex(pin["source"]["deps_txt_sha256"], r"^[0-9a-f]{64}$")
        self.assertIn("--no_telemetry", pin["build"]["common"])
        self.assertIn("--use_coreml", pin["build"]["platforms"]["macos_arm64"]["arguments"])

    def test_archive_names_are_the_ones_the_download_scripts_request(self) -> None:
        pin = onnxruntime_build.load_pin()
        shell = (_CI / "download_toolchain.sh").read_text(encoding="utf-8")
        batch = (_CI / "download_toolchain.bat").read_text(encoding="utf-8")
        expected = {
            "linux": (shell, "onnxruntime_${VERSION_TOKEN}_linux.${ARCHIVE_EXTENSION}", "tar.gz"),
            "macos_arm64": (shell, "onnxruntime_${VERSION_TOKEN}_macos_arm64.${ARCHIVE_EXTENSION}", "tar.gz"),
            "wasm": (shell, "onnxruntime_${VERSION_TOKEN}_wasm.${ARCHIVE_EXTENSION}", "tar.gz"),
            "windows": (batch, "onnxruntime_%VERSION_TOKEN%_windows.zip", "zip"),
        }
        for platform, (script, pattern, extension) in expected.items():
            with self.subTest(platform=platform):
                self.assertIn(pattern, script)
                token = pin["version"].replace(".", "")
                name = pattern.replace("${VERSION_TOKEN}", token).replace("%VERSION_TOKEN%", token).replace("${ARCHIVE_EXTENSION}", extension)
                self.assertEqual(onnxruntime_build.asset_name(pin, platform), name)

    def test_checksum_file_is_well_formed(self) -> None:
        for number, line in enumerate((_CI / "toolchain_checksums.sha256").read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("#") or not line.strip():
                continue
            with self.subTest(line=number):
                self.assertRegex(line, r"^[0-9a-fA-F]{64} [ *][^\s/\\]+$")


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class TestDownloadVerification(unittest.TestCase):
    """verify_checksum() of download_toolchain.sh against a copy of the script with a checksum file of its own."""

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="test_onnxruntime_pin"))
        shutil.copy2(_CI / "download_toolchain.sh", self.dir / "download_toolchain.sh")
        self.archive = self.dir / "onnxruntime_1310_linux.tar.gz"
        self.archive.write_bytes(b"archive")
        self.digest = hashlib.sha256(b"archive").hexdigest()

    def tearDown(self) -> None:
        shutil.rmtree(self.dir)

    def verify(self, checksums: str) -> subprocess.CompletedProcess:
        (self.dir / "toolchain_checksums.sha256").write_text(checksums, encoding="utf-8")
        script = self.dir / "download_toolchain.sh"
        functions = re.findall(r"^(?:recorded_checksum|verify_checksum)\(\)\n\{\n.*?^\}\n", script.read_text(encoding="utf-8"), re.S | re.M)
        self.assertEqual(len(functions), 2)
        program = "set -euo pipefail\n" + "".join(functions) + f'verify_checksum "{self.archive.name}" "{self.archive}"\n'
        (self.dir / "check.sh").write_text(program, encoding="utf-8")
        return subprocess.run(["bash", str(self.dir / "check.sh")], capture_output=True, text=True, cwd=self.dir)

    def test_matching_checksum_passes(self) -> None:
        result = self.verify(f"# comment\n{self.digest.upper()}  {self.archive.name}\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Verified", result.stdout)

    def test_mismatch_fails_closed(self) -> None:
        result = self.verify(f"{'0' * 64}  {self.archive.name}\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("records", result.stderr)

    def test_missing_entry_is_reported(self) -> None:
        result = self.verify(f"{self.digest}  other.tar.gz\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("no SHA-256 recorded", result.stdout)


if __name__ == "__main__":
    unittest.main()
