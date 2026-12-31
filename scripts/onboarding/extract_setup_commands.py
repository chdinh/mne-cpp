#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Extract the documented developer-onboarding commands.

The build guide marks each code block of the supported setup path with an MDX
comment on the line before its fence::

    {/* onboarding: unix */}
    ```bash
    ./init.sh
    ```

The blocks of one platform, in document order, are the commands a contributor
runs on a fresh clone. Onboarding CI runs exactly these, so ``--check`` fails
when the docs and the committed ``setup_commands.json`` differ.

    python3 scripts/onboarding/extract_setup_commands.py          # print
    python3 scripts/onboarding/extract_setup_commands.py --write  # update the JSON
    python3 scripts/onboarding/extract_setup_commands.py --check  # CI drift check
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS = ("doc/website/docs/development/buildguide-cmake.mdx", "doc/website/docs/get-started.mdx")
FILES = {"sdk-cmake": "CMakeLists.txt", "sdk-main": "main.cpp"}
COMMANDS_JSON = Path(__file__).with_name("setup_commands.json")

_MARKER = re.compile(r"^\{/\*\s*onboarding:\s*([a-z-]+)\s*\*/\}\s*$")
_FENCE = re.compile(r"^```")
# A repository script a documented command runs, e.g. ./scripts/build/build_project.sh or .\init.bat
_SCRIPT = re.compile(r"(?<![\w/\\])\.?[/\\]?((?:[\w-]+[/\\])*[\w-]+\.(?:sh|bat|py))\b")


def extract(text: str, source: str) -> dict[str, list[str]]:
    """Return the marked commands per platform; raise ValueError on a marker without a code block."""
    lines = text.splitlines()
    commands: dict[str, list[str]] = {}
    i = 0
    while i < len(lines):
        marker = _MARKER.match(lines[i].strip())
        i += 1
        if not marker:
            continue
        if i >= len(lines) or not _FENCE.match(lines[i].strip()):
            raise ValueError(f"{source}:{i}: onboarding marker '{marker.group(1)}' is not followed by a code block")
        i += 1
        name = marker.group(1)
        if name in FILES and name in commands:
            raise ValueError(f"{source}:{i}: duplicate {FILES[name]}")
        block = commands.setdefault(name, [])
        while i < len(lines) and not _FENCE.match(lines[i].strip()):
            line = lines[i].strip()
            if name in FILES:
                block.append(lines[i])
            elif line and not line.startswith(("#", "REM ", "::")):
                block.append(line)
            i += 1
        if i == len(lines):
            raise ValueError(f"{source}:{i}: unterminated onboarding block {name}")
        i += 1
    return commands


def missing_scripts_in(text: str, root: Path, source: str) -> list[str]:
    """Return 'source:line: path' for each script a code block runs that does not exist under @p root."""
    missing: list[str] = []
    in_block = False
    for number, line in enumerate(text.splitlines(), 1):
        if _FENCE.match(line.strip()):
            in_block = not in_block
            continue
        if not in_block or line.strip().startswith(("#", "REM ", "::")):
            continue
        for match in _SCRIPT.finditer(line):
            relative = match.group(1).replace("\\", "/")
            # Only paths into the repository; system tools such as vcvars64.bat live elsewhere
            if (root / relative.split("/")[0]).exists() and not (root / relative).is_file():
                missing.append(f"{source}:{number}: {match.group(0)}")
    return missing


def missing_scripts(root: Path) -> list[str]:
    """Scripts the onboarding docs tell a contributor to run that are not in the repository."""
    return [entry for doc in DOCS for entry in missing_scripts_in((root / doc).read_text(encoding="utf-8"), root, doc)]


def extract_docs(root: Path) -> dict[str, list[str]]:
    """Merge the marked commands of all onboarding docs, in DOCS order."""
    merged: dict[str, list[str]] = {}
    for doc in DOCS:
        for platform, lines in extract((root / doc).read_text(encoding="utf-8"), doc).items():
            merged.setdefault(platform, []).extend(lines)
    return dict(sorted(merged.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help=f"update {COMMANDS_JSON.name}")
    group.add_argument("--check", action="store_true", help=f"fail if {COMMANDS_JSON.name} differs from the docs")
    args = parser.parse_args(argv)

    commands = extract_docs(REPO_ROOT)
    required = {"unix", "windows", "linux", *FILES,
                *(f"{path}-{os}" for path in ("sdk", "installer") for os in ("windows", "unix"))}
    missing_blocks = sorted(name for name in required if not commands.get(name))
    if missing_blocks:
        print("ERROR: missing onboarding blocks: " + ", ".join(missing_blocks), file=sys.stderr)
        return 1
    if len(commands["sdk-main"]) > 25:
        print("ERROR: the first C++ program exceeds 25 lines including main and blank lines", file=sys.stderr)
        return 1
    rendered = json.dumps(commands, indent=2) + "\n"
    if args.write:
        COMMANDS_JSON.write_text(rendered, encoding="utf-8")
        print(f"Wrote scripts/onboarding/{COMMANDS_JSON.name}")
        return 0
    if args.check:
        missing = missing_scripts(REPO_ROOT)
        if missing:
            print("ERROR: the onboarding pages run scripts that do not exist:\n  " + "\n  ".join(missing), file=sys.stderr)
            return 1
        committed = COMMANDS_JSON.read_text(encoding="utf-8") if COMMANDS_JSON.exists() else ""
        if committed != rendered:
            print(f"ERROR: the documented onboarding commands differ from scripts/onboarding/{COMMANDS_JSON.name}; "
                  "update both together (python3 scripts/onboarding/extract_setup_commands.py --write)", file=sys.stderr)
            return 1
        print("Onboarding commands match the docs.")
        return 0
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
