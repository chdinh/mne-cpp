#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Benchmark the Universal Brain Model encoders in MNE-CPP: latency at batch 1 and peak memory, per size, modality,
device and thread count.

Runs ex_ubm_encoder --runs (UniversalBrainEncoder through InferenceBackendRegistry; DurationHistogram: p50, p99,
p99.9) once per configuration in a fresh process. Peak memory covers the entire process. Uses the ONNX files
of export_ubm_onnx.py (seed-33 random initialisation). Records the
machine (CPU, memory and OS), the model hash and the load average where available. It
writes JSON and a Markdown table.

Power is not measured: on macOS it needs `sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 100` running
beside the benchmark (energy per window = mean power x p50), which needs administrator rights.

    python3 scripts/ml/benchmark_ubm.py --example out/Release/examples/ex_ubm_encoder --models build/dev/ubm_parity \\
        --out build/ubm_bench
"""

import argparse
import hashlib
import json
import math
import tempfile
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

#: timed runs per size and modality: the large MEG encoders take seconds to minutes per window on one core
RUNS = {
    ("xtiny", "eeg"): 200, ("tiny", "eeg"): 100, ("small", "eeg"): 50, ("base", "eeg"): 20,
    ("xtiny", "meg"): 50, ("tiny", "meg"): 30, ("small", "meg"): 10, ("base", "meg"): 5,
}


def sysctl(name: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def physical_memory_gib():
    """Installed physical memory visible to the OS, or None when unavailable."""
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total_phys", ctypes.c_uint64), ("remaining", ctypes.c_uint64 * 6)]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        total = status.total_phys
    elif platform.system() == "Darwin":
        total = int(sysctl("hw.memsize") or 0)
    else:
        try:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, OSError, ValueError):
            return None
    return round(total / 2**30, 1) if total > 0 else None


def load_average():
    try:
        return os.getloadavg()
    except (AttributeError, OSError):
        return None


def load_text(value):
    return f"{value[0]:.1f}" if value else "n/a"


def validate_measurement(record, size, modality, device, runs):
    """Reject silent CPU fallback and incomplete or misidentified measurements."""
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object")
    expected = {"size": size, "modality": modality, "runs": runs, "warmup": 10,
                "weights": "random initialisation, seed 33", "samples": 1600,
                "channels": 129 if modality == "eeg" else 306}
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"Expected {key} {value}, got {record.get(key)}")
    if record.get("backend") != "onnx":
        raise ValueError(f"Expected the ONNX backend, got {record.get('backend')}")
    if str(record.get("device")).casefold() != device.casefold():
        raise ValueError(f"Requested {device}, ran on {record.get('device')}")
    for key in ("p50_ms", "p99_ms", "p999_ms", "peak_memory_mib", "load_s"):
        value = record.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {key} measurement")
    if not record["p50_ms"] <= record["p99_ms"] <= record["p999_ms"]:
        raise ValueError("Non-monotone latency percentiles")


def machine() -> dict:
    info = {
        "system": platform.platform(),
        "machine": platform.machine(),
        "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "cores": os.cpu_count(),
        "performance_cores": sysctl("hw.perflevel0.physicalcpu"),
        "efficiency_cores": sysctl("hw.perflevel1.physicalcpu"),
        "memory_gib": physical_memory_gib(),
    }
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                info["cpu"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if platform.system() == "Darwin":
        info["macos"] = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip()
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--example", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", choices=("xtiny", "tiny", "small", "base"), default=["xtiny", "tiny", "small", "base"])
    parser.add_argument("--modalities", nargs="+", choices=("eeg", "meg"), default=["eeg", "meg"])
    parser.add_argument("--devices", nargs="+", type=str.lower,
                        choices=("cpu", "coreml", "cuda", "tensorrt", "directml", "metal", "vulkan", "webgpu"),
                        default=["cpu", "coreml"] if platform.system() == "Darwin" else ["cpu"])
    parser.add_argument("--coreml-configs", nargs="*", default=["xtiny-eeg", "tiny-eeg"],
                        help="<size>-<modality> run on Core ML (the others take minutes per window or run out of memory)")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--runs-scale", type=float, default=1.0, help="scales the runs per size")
    args = parser.parse_args()
    if any(n <= 0 for n in args.threads) or not math.isfinite(args.runs_scale) or args.runs_scale <= 0:
        parser.error("Provide positive thread counts and a positive, finite run scale")
    args.out.mkdir(parents=True, exist_ok=True)
    results = {"machine": machine(), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": [], "failures": []}
    env = dict(os.environ, MNE_CPP_SETTINGS_DIR=str(args.out / "settings"))
    for modality in args.modalities:
        for size in args.sizes:
            model = args.models / f"universal-brain-{size}-{modality}-fp32-seed33.onnx"
            if not model.is_file():
                results["failures"].append(f"Missing model {model}")
                continue
            with model.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            for device in args.devices:
                if device == "coreml" and f"{size}-{modality}" not in args.coreml_configs:
                    continue
                for threads in args.threads:
                    runs = max(3, int(RUNS.get((size, modality), 10) * args.runs_scale))
                    out = args.out / f"{size}-{modality}-{device}-t{threads}.json"
                    with tempfile.TemporaryDirectory(dir=args.out) as temp:
                        fresh = Path(temp) / out.name
                        command = [str(args.example), "--model", str(model), "--modality", modality, "--device", device,
                                   "--threads", str(threads), "--runs", str(runs), "--warmup", "10", "--json", str(fresh)]
                        load_before = load_average()
                        started = time.perf_counter()
                        try:
                            done = subprocess.run(command, capture_output=True, text=True, env=env, errors="replace")
                            wall = time.perf_counter() - started
                            load_after = load_average()
                            if done.returncode:
                                raise ValueError(f"exit {done.returncode} {done.stderr[-500:]}")
                            record = json.loads(fresh.read_text(encoding="utf-8"))
                            validate_measurement(record, size, modality, device, runs)
                            fresh.replace(out)
                        except (OSError, ValueError) as error:
                            results["failures"].append(f"{out.name} {error}")
                            continue
                    record.update({"requested_device": device, "threads": threads, "load_before": load_before,
                                   "load_after": load_after, "wall_s": round(wall, 1), "model_sha256": digest})
                    results["runs"].append(record)
                    print(f"{size:>5} {modality} {device:>6} t{threads}: p50 {record['p50_ms']:.2f} ms, p99 {record['p99_ms']:.2f} ms, "
                          f"p99.9 {record['p999_ms']:.2f} ms, peak {record['peak_memory_mib']:.0f} MiB "
                          f"(load {load_text(load_before)})", flush=True)
    if not results["runs"] and not results["failures"]:
        results["failures"].append("No requested configurations matched the benchmark matrix")
    (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    lines = ["| Size | Modality | Device | Threads | Runs | p50 ms | p99 ms | p99.9 ms | Peak MiB | Load s | Load avg |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results["runs"]:
        lines.append(f"| {r['size']} | {r['modality'].upper()} | {r['device']} | {r['threads']} | {r['runs']} | {r['p50_ms']:.2f} | "
                     f"{r['p99_ms']:.2f} | {r['p999_ms']:.2f} | {r['peak_memory_mib']:.0f} | {r['load_s']:.2f} | "
                     f"{load_text(r['load_before'])} / {load_text(r['load_after'])} |")
    if results["failures"]:
        lines += ["", "## Incomplete measurements", ""]
        for failure in results["failures"]:
            print(failure, file=sys.stderr)
            lines.append("- " + " ".join(failure.split()))
    (args.out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'results.json'} and results.md")
    return int(bool(results["failures"]))


if __name__ == "__main__":
    sys.exit(main())
