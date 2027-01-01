#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
#
# @since    3.0.0
# @date     December, 2026
#
"""Link resources/data/mne-cpp-test-data to a local clone and keep git from replacing it.

The test data is a submodule. A developer who already has a clone can link it instead of
checking it out twice. Git treats such a link as a changed submodule, so ``git reset --hard``,
``git checkout -- .`` and ``git stash`` replace it with an empty directory, after which every
test that looks for data skips without a word. Marking the path ``skip-worktree`` stops that.

Usage:
    python3 scripts/data/link_test_data.py [--clone ../mne-cpp-test-data]
    python3 scripts/data/link_test_data.py --check
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SUBMODULE = "resources/data/mne-cpp-test-data"
PROBE = "MEG/sample/sample_audvis_trunc_raw.fif"


def git(*args, cwd=REPO):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def recorded_commit():
    # "160000 <sha> 0\t<path>"
    entry = git("ls-files", "-s", SUBMODULE)
    return entry.split()[1] if entry else None


def is_link(path):
    """Whether ``path`` is a symbolic link or, on Windows, a junction."""
    return path.is_symlink() or getattr(os.path, "isjunction", lambda _: False)(path)


def make_link(clone, path):
    """Link ``path`` to ``clone``. Windows needs a privilege for symbolic links but none for junctions."""
    try:
        os.symlink(clone, path, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi
        _winapi.CreateJunction(str(clone), str(path))


def check():
    path = REPO / SUBMODULE
    if not (path / PROBE).is_file():
        kind = "an empty directory" if path.is_dir() and not any(path.iterdir()) else "missing or incomplete"
        print(f"{SUBMODULE} is {kind}: tests that need data will skip. "
              f"Run 'python3 scripts/data/link_test_data.py' or "
              f"'git submodule update --init {SUBMODULE}'.", file=sys.stderr)
        return 1
    if is_link(path) and "S " not in git("ls-files", "-v", SUBMODULE)[:2]:
        print(f"{SUBMODULE} is a link but not marked skip-worktree; "
              f"'git reset --hard' would replace it with an empty directory. "
              f"Run 'python3 scripts/data/link_test_data.py'.", file=sys.stderr)
        return 1
    print(f"{SUBMODULE}: ok -> {path.resolve()}")
    return 0


def link(clone):
    clone = clone.resolve()
    if not (clone / PROBE).is_file():
        print(f"{clone} does not look like a clone of mne-cpp-test-data (no {PROBE}).", file=sys.stderr)
        return 1
    path = REPO / SUBMODULE
    if is_link(path):
        path.unlink()
    elif path.is_dir():
        if any(path.iterdir()):
            print(f"{path} is a populated directory; remove or deinit it first.", file=sys.stderr)
            return 1
        path.rmdir()
    try:
        make_link(clone, path)
    except OSError as error:
        path.mkdir()  # as it was, so that git sees no change
        print(f"Cannot link {path} to {clone}: {error}", file=sys.stderr)
        return 1
    git("update-index", "--skip-worktree", SUBMODULE)
    expected = recorded_commit()
    actual = git("rev-parse", "HEAD", cwd=clone)
    if expected and actual != expected:
        print(f"note: the clone is at {actual[:10]}, the superproject records {expected[:10]}.")
    return check()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clone", type=Path, default=REPO.parent / "mne-cpp-test-data",
                        help="local clone of mne-cpp-test-data (default: ../mne-cpp-test-data)")
    parser.add_argument("--check", action="store_true", help="only check the data and the link")
    args = parser.parse_args()
    return check() if args.check else link(args.clone)


if __name__ == "__main__":
    sys.exit(main())
