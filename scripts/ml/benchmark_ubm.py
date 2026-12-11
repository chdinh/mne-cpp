#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Benchmark the Universal Brain Model encoders in MNE-CPP: latency at batch 1 and peak memory, per size, modality,
device and thread count.

Runs ex_ubm_encoder --runs (UniversalBrainEncoder through InferenceBackendRegistry; DurationHistogram: p50, p99,
p99.9) once per configuration, each in a process of its own so that the peak memory is the model's, on the ONNX files
of export_ubm_onnx.py (random initialisation: latency and memory do not depend on the weights' values). Records the
machine (CPU, memory, OS, compiler of the build, ONNX Runtime), the load average before and after each run, and
writes JSON and a Markdown table.

Power is not measured: on macOS it needs `sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 100` running
beside the benchmark (energy per window = mean power x p50), which needs administrator rights.

    python3 scripts/ml/benchmark_ubm.py --example out/Release/examples/ex_ubm_encoder --models build/dev/ubm_parity \\
        --out build/ubm_bench
"""

import argparse
import json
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


def machine() -> dict:
    info = {
        "system": platform.platform(),
        "machine": platform.machine(),
        "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "cores": os.cpu_count(),
        "performance_cores": sysctl("hw.perflevel0.physicalcpu"),
        "efficiency_cores": sysctl("hw.perflevel1.physicalcpu"),
        "memory_gib": round(int(sysctl("hw.memsize") or 0) / 2**30, 1),
    }
    if platform.system() == "Darwin":
        info["macos"] = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip()
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--example", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", default=["xtiny", "tiny", "small", "base"])
    parser.add_argument("--modalities", nargs="+", default=["eeg", "meg"])
    parser.add_argument("--devices", nargs="+", default=["cpu", "coreml"])
    parser.add_argument("--coreml-configs", nargs="*", default=["xtiny-eeg", "tiny-eeg"],
                        help="<size>-<modality> run on Core ML (the others take minutes per window or run out of memory)")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--runs-scale", type=float, default=1.0, help="scales the runs per size")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {"machine": machine(), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": []}
    env = dict(os.environ, MNE_CPP_SETTINGS_DIR=str(args.out / "settings"))
    for modality in args.modalities:
        for size in args.sizes:
            model = args.models / f"universal-brain-{size}-{modality}-fp32-seed33.onnx"
            if not model.is_file():
                print(f"skipped: no {model}", file=sys.stderr)
                continue
            for device in args.devices:
                if device == "coreml" and f"{size}-{modality}" not in args.coreml_configs:
                    continue
                for threads in args.threads:
                    runs = max(3, int(RUNS.get((size, modality), 10) * args.runs_scale))
                    out = args.out / f"{size}-{modality}-{device}-t{threads}.json"
                    load_before = os.getloadavg()
                    command = [str(args.example), "--model", str(model), "--modality", modality, "--device", device,
                               "--threads", str(threads), "--runs", str(runs), "--warmup", "10", "--json", str(out)]
                    started = time.perf_counter()
                    done = subprocess.run(command, capture_output=True, text=True, env=env)
                    wall = time.perf_counter() - started
                    if done.returncode != 0 or not out.is_file():
                        print(f"{size} {modality} {device} t{threads}: failed\n{done.stderr[-2000:]}", file=sys.stderr)
                        continue
                    record = json.loads(out.read_text(encoding="utf-8"))
                    record.update({"requested_device": device, "threads": threads, "load_before": load_before,
                                   "load_after": os.getloadavg(), "wall_s": round(wall, 1)})
                    results["runs"].append(record)
                    print(f"{size:>5} {modality} {device:>6} t{threads}: p50 {record['p50_ms']:.2f} ms, p99 {record['p99_ms']:.2f} ms, "
                          f"p99.9 {record['p999_ms']:.2f} ms, peak {record['peak_memory_mib']:.0f} MiB "
                          f"(load {load_before[0]:.1f})", flush=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    lines = ["| Size | Modality | Device | Threads | Runs | p50 ms | p99 ms | p99.9 ms | Peak MiB | Load s | Load avg |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results["runs"]:
        lines.append(f"| {r['size']} | {r['modality'].upper()} | {r['device']} | {r['threads']} | {r['runs']} | {r['p50_ms']:.2f} | "
                     f"{r['p99_ms']:.2f} | {r['p999_ms']:.2f} | {r['peak_memory_mib']:.0f} | {r['load_s']:.2f} | "
                     f"{r['load_before'][0]:.1f} / {r['load_after'][0]:.1f} |")
    (args.out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'results.json'} and results.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
