#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2027 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

#
# @since    3.0.0
# @date     January, 2027
#
#
# @brief    Build, test and check MNE-CPP with short output: one OK line, or the first distinct errors.
"""Build, test and check with only the output that is needed to go on.

    python3 scripts/build/dev.py build [target ...]     # BUILD OK, or the first distinct errors and warnings
    python3 scripts/build/dev.py test <regex>           # TEST OK, or the failed checks of each failed test
    python3 scripts/build/dev.py check                  # the static gates of CI's Quality job, only what fails

A build prints one line per distinct diagnostic (file:line: message), errors first, and no progress, notes,
source excerpts or template backtraces. The same error in a header is listed once, however many files include it. When
an error lies outside the repository, the last "required from here" inside it is named. ``test`` also counts skipped
test functions, because a test that skips for missing data passes. The complete output is always kept in
``<build dir>/dev-<command>.log``.

The build directory is ``-B``, else ``MNE_BUILD_DIR``, else the configured directory below ``build/`` that was used
last. On Windows the Visual Studio environment is loaded when ``cl`` is not on the path. ``check`` reads its
commands from ``.github/workflows/_reusable-ci.yml``, so it runs what CI runs; ``--unit-tests`` adds the slower tests
of the scripts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ".github/workflows/_reusable-ci.yml"
MAX_WIDTH = 300

# --------------------------------------------------------------------------------------------------------
# Diagnostics of a build
# --------------------------------------------------------------------------------------------------------

_GNU = re.compile(r"^(?P<file>(?:[A-Za-z]:)?[^:\n]+):(?P<line>\d+)(?::\d+)?: (?P<kind>fatal error|error|warning): (?P<text>.*)$")
_MSVC = re.compile(
    r"^(?P<file>(?:[A-Za-z]:)?[^:(\n]+)\((?P<line>\d+)(?:,\d+)*\) ?: (?P<kind>fatal error|error|warning) (?P<text>[A-Z]+\d+ ?:.*)$")
_LINKER = re.compile(
    r"undefined reference to|multiple definition of|^(?:/\S*/)?(?:ld|collect2|lld|wasm-ld|clang)\S*: (?:fatal )?error|"
    r"^Undefined symbols for|ld: (?:symbol|library|cannot find|framework)|\b(?:LNK|CVT|RC|MSB|D8)\d+ ?:|: fatal error ")
_TOOL = re.compile(r"^ninja: (?:error|fatal)|^CMake Error|^make(?:\[\d+\])?: \*\*\* No rule|^[\w.-]+: error: ")
_FROM_HERE = re.compile(r"^(?P<file>(?:[A-Za-z]:)?[^:\n]+):(?P<line>\d+)(?::\d+)?:\s+required from (?:here|this)")


@dataclass(frozen=True)
class Diagnostic:
    """One distinct message of a compiler, linker or build tool."""

    error: bool
    text: str


def _shown(path: str, root: Path) -> str:
    """``path`` relative to the repository, with forward slashes; unchanged if it lies outside."""
    clean = path.strip().replace("\\", "/")
    while clean.startswith("../"):  # Ninja runs compilers in the build directory
        clean = clean[3:]
    prefix = root.as_posix().rstrip("/") + "/"
    return clean[len(prefix):] if clean.lower().startswith(prefix.lower()) else clean


def diagnostics(output: str, root: Path = REPO_ROOT) -> list[Diagnostic]:
    """The distinct errors, then the distinct warnings of a build, each in the order they appear."""
    found: dict[Diagnostic, None] = {}
    caller = ""  # where the repository's own code instantiates the template of the next error
    for raw in output.splitlines():
        line = raw.rstrip()
        here = _FROM_HERE.match(line)
        if here:
            caller = f"{_shown(here['file'], root)}:{here['line']}"
            continue
        match = _GNU.match(line) or _MSVC.match(line)
        if match:
            place = _shown(match["file"], root)
            text = f"{place}:{match['line']}: {match['kind']}: {match['text'].strip()}"
            inside = not (re.match(r"^(?:[A-Za-z]:|/)", place) or place.startswith("src/3rdparty/"))
            if caller and not inside:
                text += f" [required from {caller}]"
            caller = ""
            found[Diagnostic("error" in match["kind"], text[:MAX_WIDTH])] = None
        elif _LINKER.search(line) or _TOOL.match(line):
            warning = re.search(r"\bwarning\b", line) is not None
            found[Diagnostic(not warning, line.strip()[:MAX_WIDTH])] = None
    return [d for d in found if d.error] + [d for d in found if not d.error]


def build_report(output: str, code: int, limit: int, root: Path = REPO_ROOT) -> list[str]:
    """What to print for a build that ended with exit code ``code``."""
    found = diagnostics(output, root)
    errors = sum(d.error for d in found)
    warnings = len(found) - errors
    lines = [d.text for d in found[:limit]]
    if len(found) > limit:
        lines.append(f"... {len(found) - limit} more in the log")
    if code == 0:
        return [*lines, f"BUILD OK ({warnings} warnings)"]
    if not errors:  # an unknown message must not turn a failed build into silence
        lines += ["no known error message; the last lines are:", *[x[:MAX_WIDTH] for x in output.splitlines()[-8:]]]
    return [*lines, f"BUILD FAILED (exit {code}, {errors} distinct errors, {warnings} warnings)"]


# --------------------------------------------------------------------------------------------------------
# Results of CTest
# --------------------------------------------------------------------------------------------------------

_RESULT = re.compile(r"^\s*\d+/\d+ Test\s+#\d+: (?P<name>\S+) \.*\s*(?P<result>Passed|[^*]*\*{3}.*?)\s+(?P<seconds>[\d.]+) sec")
_DETAIL = re.compile(r"^(?:FAIL!|XPASS|QFATAL)|^\s*(?:Loc: \[|Actual|Expected)|\bAssertion\b.*failed|"
                     r"ERROR: (?:Address|Thread|Leak|Undefined)\w*Sanitizer|: runtime error: |^\w*(?:Error|Exception): |"
                     r"terminate called|what\(\): ")
_SKIP = re.compile(r"^SKIP\s*:\s*(?P<what>.*)$")


def test_report(output: str, code: int, limit: int, log: str = "") -> list[str]:
    """What to print for a CTest run; ``log`` is CTest's LastTest.log, which also holds what passed tests wrote."""
    lines: list[str] = []
    passed = failed = 0
    details = 0
    for line in output.splitlines():
        result = _RESULT.match(line)
        if result:
            if result["result"] == "Passed":
                passed += 1
                details = limit  # the output that follows belongs to no failed test
            else:
                failed += 1
                details = 0
                lines.append(f"{result['name']}: {result['result'].replace('***', ' ').strip(' :')} after {result['seconds']} s")
        elif _DETAIL.search(line) and details < limit and failed:
            details += 1
            lines.append("  " + line.strip()[:MAX_WIDTH])
    skipped = list(dict.fromkeys(m["what"].strip() for m in map(_SKIP.match, log.splitlines()) if m))
    lines += [f"skipped: {what[:MAX_WIDTH]}" for what in skipped[:limit]]
    if len(skipped) > limit:
        lines.append(f"... {len(skipped) - limit} more skipped")
    summary = f"{passed} passed, {failed} failed, {len(skipped)} test functions skipped"
    if code == 0 and passed + failed == 0:
        return [*lines, "NO TEST RAN (no test matches)"]
    if code == 0:
        return [*lines, f"TEST OK ({summary})"]
    if not failed:
        lines += [x[:MAX_WIDTH] for x in output.splitlines()[-8:]]
    return [*lines, f"TEST FAILED ({summary})"]


# --------------------------------------------------------------------------------------------------------
# Static gates
# --------------------------------------------------------------------------------------------------------


def quality_commands(workflow: str, unit_tests: bool = False) -> list[list[str]]:
    """The Python gates of the Quality job in the order of the workflow."""
    job = re.search(r"^  Quality:\n(?P<body>.*?)(?=^  \S[^\n]*:\n|\Z)", workflow.replace("\r\n", "\n"), re.M | re.S)
    commands = []
    for line in (job["body"] if job else "").splitlines():
        match = re.match(r"^\s+(?:run: )?python3 (?P<args>(?:scripts/|-m ).*)$", line)
        if not match or "-m pip" in line or "--out-dir" in line or ("unittest" in line and not unit_tests):
            continue
        commands.append(match["args"].replace('"$GITHUB_WORKSPACE"', ".").split())
    return commands


def run_gate(args: list[str], root: Path) -> tuple[str, int, str, float]:
    start = time.monotonic()
    env = {**os.environ, "PYTHONUTF8": "1"}
    result = subprocess.run([sys.executable, *args], cwd=root, env=env, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", check=False)
    return " ".join(args), result.returncode, result.stdout + result.stderr, time.monotonic() - start


def check_report(results: list[tuple[str, int, str, float]], limit: int) -> tuple[list[str], int]:
    """What to print for the gates, and the exit code: a gate that cannot run here is named but is not a failure."""
    lines: list[str] = []
    failed = unavailable = 0
    for name, code, output, _ in results:
        if code == 0:
            continue
        missing = re.search(r"ModuleNotFoundError: No module named '([\w.]+)'|the (\w+) package is (?:needed|missing)|clang-format not found", output)
        if missing:
            unavailable += 1
            lines.append(f"NOT RUN {name}: needs {missing[1] or missing[2] or 'clang-format==21.1.8'}")
            continue
        failed += 1
        lines.append(f"FAILED {name}")
        lines += ["  " + x.strip()[:MAX_WIDTH] for x in [y for y in output.splitlines() if y.strip()][-limit:]]
    passed = len(results) - failed - unavailable
    state = "FAILED" if failed or not results else "INCOMPLETE" if unavailable else "OK"
    lines.append(f"CHECK {state} ({passed} passed, {failed} failed, {unavailable} not run)")
    return lines, int(bool(failed) or not results)


# --------------------------------------------------------------------------------------------------------
# Running the tools
# --------------------------------------------------------------------------------------------------------


def find_build_dir(root: Path, given: str | None) -> Path:
    """The build directory to use: ``given``, the environment, or the one below build/ configured last."""
    chosen = given or os.environ.get("MNE_BUILD_DIR")
    if chosen:
        path = Path(chosen)
        path = path if path.is_absolute() else root / path
        if not (path / "CMakeCache.txt").is_file():
            raise SystemExit(f"error: {path} is not configured; run ./init.sh or cmake -B {chosen} -G Ninja")
        return path
    caches = [p for p in (root / "build/CMakeCache.txt", *sorted(root.glob("build/*/CMakeCache.txt"))) if p.is_file()]
    if not caches:
        raise SystemExit("error: no configured build directory below build/; run ./init.sh, or name one with -B")
    return max(caches, key=lambda p: p.stat().st_mtime).parent


def cache_value(build: Path, name: str) -> str:
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace")
    match = re.search(rf"^{re.escape(name)}:\w+=(.*)$", cache, re.M)
    return match[1].strip() if match else ""


def tool_environment(build: Path) -> dict[str, str]:
    """The environment of the build: Qt's DLLs for the tests, and Visual Studio's compiler on Windows."""
    env = dict(os.environ)
    if os.name != "nt":
        return env
    if not shutil.which("cl") and "Visual Studio" not in cache_value(build, "CMAKE_GENERATOR"):
        base = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        vswhere = Path(base) / "Microsoft Visual Studio/Installer/vswhere.exe"
        if vswhere.is_file():
            found = subprocess.run([str(vswhere), "-latest", "-products", "*", "-format", "json", "-utf8"],
                                   capture_output=True, text=True, encoding="utf-8", check=False)
            for instance in json.loads(found.stdout or "[]"):
                script = Path(instance["installationPath"]) / "VC/Auxiliary/Build/vcvars64.bat"
                if script.is_file():
                    dump = subprocess.run(f'"{script}" >nul && set', shell=True, capture_output=True, text=True,
                                          errors="replace", check=False)
                    env.update(x.split("=", 1) for x in dump.stdout.splitlines() if "=" in x[1:])
    path = next((k for k in env if k.upper() == "PATH"), "PATH")
    extra = [str(build.parent.parent / "out/Release/bin")]
    qt = cache_value(build, "Qt6_DIR")
    if qt and not qt.endswith("NOTFOUND"):
        extra.append(str(Path(qt).parents[2] / "bin"))
    env[path] = os.pathsep.join([*[p for p in extra if Path(p).is_dir()], env.get(path, "")])
    return env


def run_logged(command: list[str], log: Path, env: dict[str, str]) -> tuple[int, str]:
    with log.open("w", encoding="utf-8", errors="replace") as out:
        code = subprocess.run(command, cwd=REPO_ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, check=False).returncode
    return code, log.read_text(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("-B", "--build-dir", help="build directory (default: MNE_BUILD_DIR or the last one configured)")
    shared.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2), help="parallel jobs")
    shared.add_argument("-n", "--limit", type=int, default=12, help="most messages to print (per failed test or gate)")
    build = commands.add_parser("build", parents=[shared], help="build targets, or everything")
    build.add_argument("targets", nargs="*", help="CMake targets, usually the names of the tests to run next")
    build.add_argument("--keep-going", action="store_true", help="build everything that can be built despite errors")
    test = commands.add_parser("test", parents=[shared], help="run the tests whose name matches")
    test.add_argument("regex", help="CTest regular expression of test names")
    check = commands.add_parser("check", parents=[shared], help="run the static gates of CI")
    check.add_argument("--unit-tests", action="store_true", help="also run the tests of the scripts")
    args = parser.parse_args(argv)

    if args.command == "check":
        gates = quality_commands((REPO_ROOT / WORKFLOW).read_text(encoding="utf-8"), args.unit_tests)
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            lines, code = check_report(list(pool.map(lambda a: run_gate(a, REPO_ROOT), gates)), args.limit)
        print("\n".join(lines))
        return code

    directory = find_build_dir(REPO_ROOT, args.build_dir)
    env = tool_environment(directory)
    log = directory / f"dev-{args.command}.log"
    config = cache_value(directory, "CMAKE_BUILD_TYPE") or "Release"
    if args.command == "build":
        command = [cache_value(directory, "CMAKE_COMMAND") or "cmake", "--build", str(directory), "--config", config,
                   "--parallel", str(args.jobs)]
        command += ["--target", *args.targets] if args.targets else []
        command += ["--", "-k", "0"] if args.keep_going and "Ninja" in cache_value(directory, "CMAKE_GENERATOR") else []
        code, output = run_logged(command, log, env)
        lines = build_report(output, code, args.limit)
    else:
        ctest = cache_value(directory, "CMAKE_CTEST_COMMAND") or "ctest"
        code, output = run_logged([ctest, "--test-dir", str(directory), "-C", config, "-j", str(args.jobs), "-R",
                                   args.regex, "--output-on-failure", "--no-tests=ignore"], log, env)
        last = directory / "Testing/Temporary/LastTest.log"
        lines = test_report(output, code, args.limit,
                            last.read_text(encoding="utf-8", errors="replace") if last.is_file() else "")
    print("\n".join(lines))
    if code != 0:
        print(f"log: {log}")
    return code


if __name__ == "__main__":
    sys.exit(main())
