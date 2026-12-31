#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Time the documented G12 paths from a signed local Launcher channel and an SDK archive.

Run after the G8 build. Packaging is outside the clocks. The installer clock includes
signature and archive verification, installation and the first samples. The SDK clock
includes extraction, configuration, compilation and the first samples. Neither measures
internet downloads or native package distribution, which require the published artifacts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from .extract_setup_commands import COMMANDS_JSON, FILES, REPO_ROOT
    from .run_setup_commands import SECTIONS, run
else:
    from extract_setup_commands import COMMANDS_JSON, FILES, REPO_ROOT
    from run_setup_commands import SECTIONS, run

LIMITS = {"installer": 300, "sdk": 900}
BLOCK = "First block: 9 channels x 8 samples at 1000 Hz"
ROW = "EEG 001 [V]:"


def prepare_launcher(work: Path, release: Path, env: dict[str, str]) -> None:
    """Stage built tools and their shared runtime, with trust local to this test process."""
    stage = work / "payload"
    binary = stage / "bin"
    binary.mkdir(parents=True)
    windows = sys.platform == "win32"
    for src in (release / "bin").iterdir():
        if windows and src.is_file() and src.suffix.lower() == ".dll":
            shutil.copy2(src, binary)
        elif (src.is_file() and src.name.startswith("mne_")
              and (src.suffix.lower() == ".exe" if windows else os.access(src, os.X_OK))):
            shutil.copy2(src, binary)
    if not windows:
        libs = stage / "lib"
        libs.mkdir()
        for src in (release / "lib").iterdir():
            if src.is_file() and (".so" in src.name or ".dylib" in src.name):
                shutil.copy2(src, libs)
    for name in ("mne_launcher", "mne_acq"):
        if not (binary / (name + (".exe" if windows else ""))).is_file():
            raise ValueError(f"{name} is missing from {binary}")

    tool = [sys.executable, str(REPO_ROOT / "scripts/release/make_manifest.py")]
    key = work / "test.key"
    public = json.loads(subprocess.check_output([*tool, "keygen", "--out", key]))["public_key"]
    channel = work / "catalog"
    subprocess.run([*tool, "build", "--stage", stage, "--out", channel, "--version", "3.0.0-test",
                    "--channel", "stable", "--components", "tools,runtime", "--key", key], check=True)
    key.unlink()
    policy = work / "policy.json"
    policy.write_text(json.dumps({"launcher": {"manifest_url": (channel / "manifest.json").as_posix(),
                                                "trusted_keys": [public]}}), encoding="utf-8")
    env["MNE_CPP_POLICY"] = str(policy)
    env["PATH"] = str(binary) + os.pathsep + env["PATH"]


def prepare_sdk(work: Path, consumer: Path, build: Path, sdk_prefix: Path | None, docs: dict) -> None:
    """Build the same relocatable acquisition profile as the release SDK workflow."""
    sdk = work / "sdk"
    if sdk_prefix:
        shutil.copytree(sdk_prefix, sdk, symlinks=True)
    else:
        subprocess.run(["cmake", f"-DBUILD_DIR={build}", f"-DPREFIX={sdk}", "-DPROFILE=acquisition",
                        "-DCONFIG=Release", "-P", REPO_ROOT / "scripts/packaging/install_sdk_profile.cmake"],
                       check=True, stdout=subprocess.DEVNULL)
    shutil.make_archive(str(consumer / "sdk"), "zip" if sys.platform == "win32" else "gztar", work, "sdk")
    for section, name in FILES.items():
        (consumer / name).write_text("\n".join(docs[section]) + "\n", encoding="utf-8")


class FirstBlock:
    """Observe only the documented program, excluding installer progress and compiler output."""

    def __init__(self, step: int):
        self.step = step
        self.header = False
        self.samples = []
        self.elapsed = None

    def observe(self, step: int, line: str, seconds: float) -> None:
        if step != self.step or self.elapsed is not None:
            return
        if line == BLOCK:
            self.header = True
        if self.header and line.startswith(ROW):
            try:
                values = [float(v) for v in line[len(ROW):].split()]
            except ValueError:
                return
            if len(values) == 8 and all(map(math.isfinite, values)) and min(values) < 0 < max(values):
                self.samples = values
                self.elapsed = seconds


def measure(name: str, os_name: str, docs: dict, release: Path, build: Path, sdk_prefix: Path | None) -> dict:
    commands = docs[name + ("-windows" if os_name == "windows" else "-unix")]
    result = dict(ok=False, limit_seconds=LIMITS[name], first_data_seconds=None)
    try:
        with tempfile.TemporaryDirectory(prefix="mne-first-") as directory:
            work = Path(directory).resolve()
            consumer = work / "consumer"
            consumer.mkdir()
            env = os.environ.copy()
            if name == "installer":
                prepare_launcher(work, release, env)
            else:
                for key in ("MNE-CPP_DIR", "MNE-CPP_ROOT", "CMAKE_PREFIX_PATH"):
                    env.pop(key, None)
                prepare_sdk(work, consumer, build, sdk_prefix, docs)
            block = FirstBlock(len(commands) - 1)
            session = run(os_name, commands, consumer, env=env, observe=block.observe)
            result.update(steps=session["steps"], samples_v=block.samples, first_data_seconds=block.elapsed)
            if not session["ok"]:
                result["error"] = "Failed command: " + str(session["failed_step"])
            elif block.elapsed is None:
                result["error"] = "Missing first block with eight finite EEG samples in volts"
            elif block.elapsed >= LIMITS[name]:
                result["error"] = "First data arrived at or after the time limit"
            else:
                if name == "installer":
                    installed = consumer / "mne-local/tools/3.0.0-test"
                    runtime = {"linux": "lib/libmne_acq.so*", "macos": "lib/libmne_acq*.dylib",
                               "windows": "bin/mne_acq.dll"}
                    if not any(path.is_file() for path in installed.glob(runtime[os_name])):
                        raise ValueError("The installed tool has no local acquisition runtime")
                else:
                    cache = (consumer / "build/CMakeCache.txt").read_text(encoding="utf-8").splitlines()
                    package = next((line.split("=", 1)[1] for line in cache if line.startswith("MNE-CPP_DIR:")), "")
                    if not package or not Path(package).resolve().is_relative_to(consumer / "sdk"):
                        raise ValueError("The consumer did not use the freshly extracted SDK")
                result["ok"] = True
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        result.update(ok=False, error=str(error))
    return result


def compare(results: dict) -> bool:
    """Both independently linked programs must deliver the same deterministic first samples."""
    if not all(results[name]["ok"] for name in LIMITS):
        return False
    if results["installer"]["samples_v"] != results["sdk"]["samples_v"]:
        for name in LIMITS:
            results[name].update(ok=False, error="The installed tool and SDK returned different simulator samples")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--os", required=True, choices=sorted(SECTIONS))
    parser.add_argument("--report", type=Path, required=True, help="G8 report to extend, or a new standalone report")
    parser.add_argument("--build", type=Path, default=REPO_ROOT / "build/developer-dynamic")
    parser.add_argument("--release", type=Path, default=REPO_ROOT / "out/Release")
    parser.add_argument("--sdk-prefix", type=Path, help="Pack an already installed SDK for a local check")
    args = parser.parse_args()
    host = {"darwin": "macos", "win32": "windows", "linux": "linux"}.get(sys.platform)
    if host != args.os:
        parser.error(f"This runner is {host}, not {args.os}")
    report = json.loads(args.report.read_text(encoding="utf-8")) if args.report.exists() else {"os": host}
    if report["os"] != host:
        parser.error("Choose the onboarding report from this host")
    docs = json.loads(COMMANDS_JSON.read_text(encoding="utf-8"))
    results = {name: measure(name, host, docs, args.release.resolve(), args.build.resolve(), args.sdk_prefix)
               for name in LIMITS}
    passed = compare(results)
    report["first_data"] = results
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [f"### Time to first EEG samples on {host} (local signed channel and SDK archive)", "",
             "| Path | Seconds | Limit (s) | Result |", "|---|---:|---:|---|"]
    for name, result in results.items():
        elapsed = result["first_data_seconds"]
        value = "unavailable" if elapsed is None else f"{elapsed:.3f}"
        state = "passed" if result["ok"] else result["error"]
        lines.append(f"| {name} | {value} | < {result['limit_seconds']} | {state} |")
    print("\n".join(lines))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
