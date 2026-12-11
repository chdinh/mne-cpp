#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

#
# @since    3.0.0
# @date     December, 2026
#
#
# @brief    Point the vcpkg port and the conda recipe at a release tag: version and source hashes.
"""Point the vcpkg overlay port and the conda-forge recipe of MNE-CPP at a release (T5.5).

Both build from the source archive GitHub serves for the release tag ``v<version>``:
``packaging/vcpkg/ports/mne-cpp`` (``vcpkg.json`` version, ``portfile.cmake`` SHA512) and
``packaging/conda/recipe/recipe.yaml`` (context version, sha256). Once the tag exists this script downloads the archive
and writes its version and hashes into both; ``--check`` only verifies that both carry the version of
``src/CMakeLists.txt`` (what the release will be tagged).

Usage
-----
    python3 scripts/packaging/update_package_hashes.py --check          # versions match src/CMakeLists.txt
    python3 scripts/packaging/update_package_hashes.py                  # after tagging v<version>
    python3 scripts/packaging/update_package_hashes.py --archive a.tar.gz   # hash a downloaded archive

Exit codes
----------
    0   up to date (or updated)
    1   a version differs (--check), or the archive cannot be read
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CMAKE_FILE = REPO_ROOT / "src" / "CMakeLists.txt"
VCPKG_MANIFEST = REPO_ROOT / "packaging" / "vcpkg" / "ports" / "mne-cpp" / "vcpkg.json"
VCPKG_PORTFILE = REPO_ROOT / "packaging" / "vcpkg" / "ports" / "mne-cpp" / "portfile.cmake"
CONDA_RECIPE = REPO_ROOT / "packaging" / "conda" / "recipe" / "recipe.yaml"

_SHA512_RE = re.compile(r"(SHA512 )([0-9a-f]+)")
_SHA256_RE = re.compile(r'(sha256: ")([0-9a-f]+)(")')
_CONDA_VERSION_RE = re.compile(r'(^  version: ")([^"]+)(")', re.MULTILINE)


def project_version() -> str:
    text = CMAKE_FILE.read_text(encoding="utf-8")
    parts = [re.search(rf"set\(MNE_CPP_VERSION_{p} (\d+)\)", text) for p in ("MAJOR", "MINOR", "PATCH")]
    if not all(parts):
        raise ValueError(f"{CMAKE_FILE} sets no MNE_CPP_VERSION_MAJOR/MINOR/PATCH")
    return ".".join(m.group(1) for m in parts if m)


def package_versions() -> dict[str, str]:
    """The version each package file carries."""
    conda = _CONDA_VERSION_RE.search(CONDA_RECIPE.read_text(encoding="utf-8"))
    return {
        str(VCPKG_MANIFEST.relative_to(REPO_ROOT)): json.loads(VCPKG_MANIFEST.read_text(encoding="utf-8"))["version"],
        str(CONDA_RECIPE.relative_to(REPO_ROOT)): conda.group(2) if conda else "",
    }


def check(version: str) -> list[str]:
    return [f"{path} has version {found}, src/CMakeLists.txt {version}"
            for path, found in package_versions().items() if found != version]


def write(version: str, sha512: str, sha256: str) -> None:
    manifest = json.loads(VCPKG_MANIFEST.read_text(encoding="utf-8"))
    manifest["version"] = version
    VCPKG_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    VCPKG_PORTFILE.write_text(_SHA512_RE.sub(rf"\g<1>{sha512}", VCPKG_PORTFILE.read_text(encoding="utf-8"), count=1),
                              encoding="utf-8")
    recipe = CONDA_RECIPE.read_text(encoding="utf-8")
    recipe = _CONDA_VERSION_RE.sub(rf"\g<1>{version}\g<3>", recipe, count=1)
    recipe = _SHA256_RE.sub(rf"\g<1>{sha256}\g<3>", recipe, count=1)
    CONDA_RECIPE.write_text(recipe, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="only check that the versions match src/CMakeLists.txt")
    parser.add_argument("--repo", default="mne-tools/mne-cpp", help="GitHub repository (default: %(default)s)")
    parser.add_argument("--archive", type=Path, help="hash this source archive instead of downloading the tag's")
    args = parser.parse_args(argv)

    version = project_version()
    if args.check:
        errors = check(version)
        for message in errors:
            print(f"error: {message}", file=sys.stderr)
        if not errors:
            print(f"update_package_hashes: the vcpkg port and the conda recipe are at {version}")
        return 1 if errors else 0

    if args.archive:
        data = args.archive.read_bytes()
    else:
        url = f"https://github.com/{args.repo}/archive/refs/tags/v{version}.tar.gz"
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=300) as response:  # noqa: S310 (fixed https URL)
            data = response.read()
    sha512 = hashlib.sha512(data).hexdigest()
    sha256 = hashlib.sha256(data).hexdigest()
    write(version, sha512, sha256)
    print(f"v{version}: SHA512 {sha512}\n        sha256 {sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
