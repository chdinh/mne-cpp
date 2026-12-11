#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

#
# @since    3.0.0
# @date     December, 2026
#
#
# @brief    Check the SDK distribution profiles against the library dependency graph and an installed profile.
"""Check the SDK distribution profiles (T5.3) of ``scripts/packaging/sdk_profiles.json``.

A profile (``core``, ``acquisition``, ``neuro``, ``signal``, ``full``) is the libraries it lists plus those of the
profiles it extends. The SDK archives, the vcpkg features and the conda package install profiles with
``scripts/packaging/install_sdk_profile.cmake``; ``MNE-CPPConfig.cmake`` finds a component when its library and the
libraries it links are installed. This script checks the profile file against the dependency graph that
``scripts/quality/audit_dependencies.py`` reads from the CMake files:

* every library is listed by exactly one profile, and no profile lists an unknown library,
* every profile holds every library its libraries link (it is closed under the dependency graph),
* a profile extends only profiles defined before it, and one profile holds every library,
* optional libraries are the profile's own, libraries that link Qt are optional, and the consumer components a
  profile is tested with are libraries of the profile.

With ``--installed <prefix> --profile <name>`` it checks an installed profile instead: the prefix holds the targets
file of every library of the profile (optional ones may be missing; in ``lib/cmake/MNE-CPP``, or ``share/mne-cpp``
where vcpkg moved them) and no targets file, header directory or library binary of a library outside it.

Usage
-----
    python3 scripts/quality/check_sdk_profiles.py                                   # check the profile file
    python3 scripts/quality/check_sdk_profiles.py --list signal                     # the libraries of a profile
    python3 scripts/quality/check_sdk_profiles.py --names                           # the profile names
    python3 scripts/quality/check_sdk_profiles.py --consumer neuro                  # its consumer components
    python3 scripts/quality/check_sdk_profiles.py --installed sdk --profile core    # check an installed profile

Exit codes
----------
    0   no violation
    1   a violation (each is listed)
    2   the profile file or the dependency policy could not be read
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILES_FILE = REPO_ROOT / "scripts" / "packaging" / "sdk_profiles.json"
DEPENDENCY_POLICY = Path(__file__).resolve().parent / "dependency_policy.json"

_spec = importlib.util.spec_from_file_location("audit_dependencies", Path(__file__).resolve().parent / "audit_dependencies.py")
audit_dependencies = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("audit_dependencies", audit_dependencies)
_spec.loader.exec_module(audit_dependencies)

_BINARY_RE = re.compile(r"^(?:lib)?(mne_[a-z0-9_]+)\.(?:\d+\.)*(?:so|dylib|a|lib|dll)(?:\.\d+)*$")
_TARGETS_RE = re.compile(r"^(mne_[a-z0-9_]+)Targets\.cmake$")


def load_profiles(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["profiles"]


def dependency_graph() -> dict[str, list[str]]:
    """Each library with the libraries it links, read from the CMake files."""
    policy = json.loads(DEPENDENCY_POLICY.read_text(encoding="utf-8"))
    graph = audit_dependencies.build_graph(audit_dependencies.LIBRARIES_DIR, policy.get("variable_prefixes"))
    return {name: library.depends_on for name, library in graph.items()}


def qt_libraries() -> set[str]:
    """The libraries of the layers that may link Qt (dependency_policy.json, qt_layers)."""
    policy = json.loads(DEPENDENCY_POLICY.read_text(encoding="utf-8"))
    layers = set(policy.get("qt_layers", []))
    return {lib for layer in policy["layers"] if layer["name"] in layers for lib in layer["libraries"]}


def resolve(profiles: list[dict[str, Any]], name: str) -> tuple[set[str], set[str]]:
    """The libraries and the optional libraries of a profile, with those of the profiles it extends."""
    by_name = {p["name"]: p for p in profiles}
    libraries: set[str] = set()
    optional: set[str] = set()
    pending = [name]
    seen: set[str] = set()
    while pending:
        current = pending.pop()
        if current in seen or current not in by_name:
            continue
        seen.add(current)
        profile = by_name[current]
        libraries.update(profile.get("libraries", []))
        optional.update(profile.get("optional", []))
        pending.extend(profile.get("extends", []))
    return libraries, optional


def check_profiles(profiles: list[dict[str, Any]], graph: dict[str, list[str]], qt: set[str]) -> list[str]:
    errors: list[str] = []
    names = [p["name"] for p in profiles]
    if len(set(names)) != len(names):
        errors.append(f"profile names are not unique: {names}")

    owner: dict[str, str] = {}
    defined: set[str] = set()
    for profile in profiles:
        name = profile["name"]
        for parent in profile.get("extends", []):
            if parent not in defined:
                errors.append(f"{name}: extends '{parent}', which is not a profile defined before it")
        defined.add(name)
        for lib in profile.get("libraries", []):
            if lib not in graph:
                errors.append(f"{name}: lists '{lib}', which is no library under src/libs/mne")
            if lib in owner:
                errors.append(f"{name}: lists '{lib}', which profile '{owner[lib]}' lists already")
            owner.setdefault(lib, name)
        for lib in profile.get("optional", []):
            if lib not in profile.get("libraries", []):
                errors.append(f"{name}: optional library '{lib}' is not one of its own libraries")

    for lib in sorted(set(graph) - set(owner)):
        errors.append(f"{lib} is in no profile: add it to the libraries of one in {PROFILES_FILE.name}")

    every = set(graph)
    complete = False
    for profile in profiles:
        name = profile["name"]
        libraries, optional = resolve(profiles, name)
        complete = complete or libraries >= every
        for lib in sorted(libraries & set(graph)):
            missing = sorted(set(graph[lib]) - libraries)
            if missing:
                errors.append(f"{name}: {lib} links {', '.join(missing)}, which the profile does not hold")
        for lib in sorted((libraries & qt) - optional):
            errors.append(f"{name}: {lib} links Qt and must be optional (the SDK builds without Qt)")
        for component in profile.get("consumer", []):
            if f"mne_{component}" not in libraries:
                errors.append(f"{name}: consumer component '{component}' is no library of the profile")
    if not complete:
        errors.append("no profile holds every library")
    return errors


def check_installed(prefix: Path, profiles: list[dict[str, Any]], graph: dict[str, list[str]], name: str) -> list[str]:
    """An installed profile holds its libraries and nothing of the others."""
    if name not in {p["name"] for p in profiles}:
        return [f"no profile '{name}'"]
    libraries, optional = resolve(profiles, name)
    errors: list[str] = []

    # vcpkg moves the package files to share/<port>
    candidates = [prefix / "lib" / "cmake" / "MNE-CPP", prefix / "share" / "mne-cpp"]
    config = next((c for c in candidates if (c / "MNE-CPPConfig.cmake").is_file()), candidates[0])
    if not (config / "MNE-CPPConfig.cmake").is_file():
        errors.append(f"{config / 'MNE-CPPConfig.cmake'} is missing")
    installed = {m.group(1) for f in config.glob("*Targets.cmake") if (m := _TARGETS_RE.match(f.name))}
    for lib in sorted(libraries - optional - installed):
        errors.append(f"{name}: the targets file of {lib} is missing")
    for lib in sorted(installed - libraries):
        errors.append(f"{name}: holds the targets file of {lib}, a library of another profile")

    for lib, directory in sorted(_library_directories().items()):
        if lib in libraries:
            continue
        headers = prefix / "include" / "mne" / directory
        # A library inside another one's directory (acq/fiff in acq) shares no files with it
        if headers.is_dir() and any(p.is_file() for p in headers.iterdir()):
            errors.append(f"{name}: holds the headers of {lib} ({headers.relative_to(prefix)})")

    for folder in ("lib", "bin"):
        for path in sorted((prefix / folder).glob("*")) if (prefix / folder).is_dir() else []:
            match = _BINARY_RE.match(path.name)
            if match and match.group(1) in graph and match.group(1) not in libraries:
                errors.append(f"{name}: holds {folder}/{path.name} of {match.group(1)}, a library of another profile")
    return errors


def _library_directories() -> dict[str, str]:
    """Each library with its directory under src/libs/mne."""
    result: dict[str, str] = {}
    for cmake in sorted(audit_dependencies.LIBRARIES_DIR.rglob("CMakeLists.txt")):
        if cmake.parent == audit_dependencies.LIBRARIES_DIR:
            continue
        library = audit_dependencies.read_library(cmake.parent, None, audit_dependencies.LIBRARIES_DIR)
        if library is not None:
            result[library.name] = library.directory
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profiles", type=Path, default=PROFILES_FILE, help="profile file (default: %(default)s)")
    parser.add_argument("--list", metavar="PROFILE", help="print the libraries of a profile, one per line")
    parser.add_argument("--names", action="store_true", help="print the profile names, separated by spaces")
    parser.add_argument("--consumer", metavar="PROFILE",
                        help="print the components scripts/ci/sdk_consumer tests a profile with, separated by ';'")
    parser.add_argument("--installed", type=Path, metavar="PREFIX", help="check a profile installed to PREFIX")
    parser.add_argument("--profile", help="the profile installed to PREFIX (with --installed)")
    args = parser.parse_args(argv)

    try:
        profiles = load_profiles(args.profiles)
        graph = dependency_graph()
        qt = qt_libraries()
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    by_name = {p["name"]: p for p in profiles}
    for requested in (args.list, args.consumer):
        if requested and requested not in by_name:
            print(f"error: no profile '{requested}'", file=sys.stderr)
            return 1
    # Printed without a line end, so that shells on Windows read no carriage return
    if args.names:
        print(" ".join(by_name), end="")
        return 0
    if args.consumer:
        print(";".join(by_name[args.consumer].get("consumer", [])), end="")
        return 0
    if args.list:
        print("\n".join(sorted(resolve(profiles, args.list)[0])))
        return 0

    if args.installed:
        if not args.profile:
            parser.error("--installed needs --profile")
        errors = check_installed(args.installed, profiles, graph, args.profile)
    else:
        errors = check_profiles(profiles, graph, qt)

    for message in errors:
        print(f"error: {message}", file=sys.stderr)
    if errors:
        return 1
    what = f"installed profile {args.profile} in {args.installed}" if args.installed else f"{len(profiles)} profiles"
    print(f"check_sdk_profiles: {what} ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
