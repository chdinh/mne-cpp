#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

#
# @since    3.0.0
# @date     December, 2026
#
#
# @brief    Run every command-line tool with --describe-json and validate its description (T15.1, D50).
"""Run every command-line tool of a build with ``--describe-json`` and validate what it prints.

Every tool describes itself (``CommandLineParser::describe_json()``), so the MCP gateway ``mne_mcp`` can offer it to
agents with a typed input schema, and with annotations derived from its effects. This script checks each description:

1. The tool exits 0 and prints one JSON object ``{"schema": "mne-cpp.tool-description/1", "name": <the executable>,
   "version", "description", "effects", "effects_declared", "writes_files", "json_result", "progress",
   "input_schema", "options", "arguments"}`` (and ``"result_schema"`` with ``--json``).
2. ``effects`` are effect names of the command registry; a tool that only reads declares ``["observe"]``.
3. ``input_schema`` is a JSON Schema 2020-12 object schema: ``additionalProperties`` false, ``required`` names its
   properties, and every property says how it is spelled (``x-option``) or where it stands (``x-positional``), has
   a JSON type, a default of that type, and a path role (``x-path``) of ``input``, ``output`` or ``unknown``.
4. With the ``jsonschema`` package installed, ``input_schema`` and ``result_schema`` pass the 2020-12 meta-schema.
5. With ``--check-results``, run each structured tool on a small fixture and validate its output against
   ``result_schema``. All edits and generated files stay in a temporary directory.

The tools are those of ``mne_mcp.json`` in the folder (the manifest the build writes next to ``mne_mcp``), else every
``mne_*`` executable in it.

Usage
-----
    python3 scripts/validate_tool_descriptions.py out/Release/bin [--version 3.0.0] [--list-json] [--check-results]

Exit codes
----------
    0   every description is valid
    1   problems were found (they are listed)
    2   the folder holds no tools
"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional, Tuple

SCHEMA_ID = "mne-cpp.tool-description/1"
JSON_SCHEMA_2020 = "https://json-schema.org/draft/2020-12/schema"
EFFECTS = {"observe", "configure", "acquire", "record", "stimulate", "write_file", "network", "consent"}
TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}
PATH_ROLES = {"input", "output", "unknown"}
FIELDS: Dict[str, type] = {
    "schema": str, "name": str, "version": str, "description": str, "effects": list, "effects_declared": bool,
    "writes_files": bool, "json_result": bool, "progress": bool, "input_schema": dict, "options": list, "arguments": list,
}
TIMEOUT_S = 60
StructuredTools = Dict[str, Tuple[Path, Dict[str, Any]]]


def tool_files(folder: Path) -> List[Path]:
    """The tools of a folder: those of its mne_mcp.json, else every mne_* executable."""
    suffix = ".exe" if os.name == "nt" else ""
    manifest = folder / "mne_mcp.json"
    if manifest.is_file():
        names = json.loads(manifest.read_text(encoding="utf-8")).get("tools", [])
        return [folder / f"{name}{suffix}" for name in names if (folder / f"{name}{suffix}").is_file()]
    found = []
    for path in sorted(folder.iterdir()):
        if path.name.startswith("mne_") and path.is_file() and os.access(path, os.X_OK) and path.name != f"mne_mcp{suffix}":
            found.append(path)
    return found


def matches_type(value: Any, json_type: Any) -> bool:
    """Whether a default value has the JSON type of its schema."""
    types = json_type if isinstance(json_type, list) else [json_type]
    for kind in types:
        if kind == "string" and isinstance(value, str):
            return True
        if kind == "boolean" and isinstance(value, bool):
            return True
        if kind == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if kind == "array" and isinstance(value, list):
            return True
        if kind == "object" and isinstance(value, dict):
            return True
    return False


def check_property(name: str, schema: Any, problems: List[str]) -> None:
    """Checks one property of an input schema."""
    where = f"input_schema.properties.{name}"
    if not isinstance(schema, dict):
        problems.append(f"{where}: not an object")
        return
    json_type = schema.get("type")
    if json_type not in TYPES:
        problems.append(f"{where}: type {json_type!r} is no JSON type")
        return
    option = schema.get("x-option")
    positional = schema.get("x-positional")
    if option is None and positional is None:
        problems.append(f"{where}: neither x-option nor x-positional")
    if option is not None and (not isinstance(option, str) or not option.startswith("-")):
        problems.append(f"{where}: x-option {option!r} is no option")
    if positional is not None and (not isinstance(positional, int) or positional < 0):
        problems.append(f"{where}: x-positional {positional!r} is no position")
    if json_type == "boolean" and option is None:
        problems.append(f"{where}: a flag needs x-option")
    if "x-path" in schema and schema["x-path"] not in PATH_ROLES:
        problems.append(f"{where}: x-path {schema['x-path']!r} is not one of {sorted(PATH_ROLES)}")
    item = schema.get("items", schema) if json_type == "array" else schema
    if "default" in schema and not matches_type(schema["default"], json_type):
        problems.append(f"{where}: default {schema['default']!r} is not of type {json_type}")
    if "enum" in item and (not isinstance(item["enum"], list) or not item["enum"]):
        problems.append(f"{where}: enum is no list of values")
    for bound in ("minimum", "maximum"):
        if bound in item and not isinstance(item[bound], (int, float)):
            problems.append(f"{where}: {bound} is no number")


def check_description(description: Any, executable: str, version: Optional[str], meta: Any) -> List[str]:
    """The problems of one description."""
    problems: List[str] = []
    if not isinstance(description, dict):
        return ["the description is no JSON object"]
    for field, kind in FIELDS.items():
        if not isinstance(description.get(field), kind):
            problems.append(f"{field}: missing or not a {kind.__name__}")
    if problems:
        return problems
    if description["schema"] != SCHEMA_ID:
        problems.append(f"schema is {description['schema']!r}, not {SCHEMA_ID!r}")
    if description["name"] != executable:
        problems.append(f"name is {description['name']!r}, not {executable!r}")
    if version and description["version"] != version:
        problems.append(f"version is {description['version']!r}, not {version!r}")
    if not description["description"].strip():
        problems.append("description is empty")
    effects = description["effects"]
    if not effects or any(effect not in EFFECTS for effect in effects):
        problems.append(f"effects {effects!r} are not effect names of the registry")
    if "write_file" in effects and not description["writes_files"]:
        problems.append("effects name write_file, writes_files is false")
    schema = description["input_schema"]
    if schema.get("$schema") != JSON_SCHEMA_2020:
        problems.append(f"input_schema.$schema is not {JSON_SCHEMA_2020}")
    if schema.get("type") != "object" or not isinstance(schema.get("properties"), dict):
        problems.append("input_schema is no object schema")
        return problems
    if schema.get("additionalProperties") is not False:
        problems.append("input_schema.additionalProperties is not false")
    properties = schema["properties"]
    for name in schema.get("required", []):
        if name not in properties:
            problems.append(f"input_schema.required names {name!r}, which is no property")
    for name, property_schema in properties.items():
        check_property(name, property_schema, problems)
    positions = sorted(p["x-positional"] for p in properties.values() if isinstance(p, dict) and isinstance(p.get("x-positional"), int))
    if positions != list(range(len(positions))):
        problems.append(f"input_schema: positions {positions} are not 0, 1, ...")
    if description["json_result"] != isinstance(description.get("result_schema"), dict):
        problems.append("result_schema must be there exactly when json_result is true")
    if meta is not None:
        for key in ("input_schema", "result_schema"):
            if isinstance(description.get(key), dict):
                try:
                    meta.check_schema(description[key])
                except Exception as error:  # jsonschema.exceptions.SchemaError
                    problems.append(f"{key} fails the JSON Schema 2020-12 meta-schema: {getattr(error, 'message', error)}")
    return problems


def result_cases(work: Path) -> Dict[str, List[str]]:
    """Provide one successful invocation per structured tool, including tools that edit FIFF in place."""
    root = Path(__file__).resolve().parents[1]
    tests = root / "src/tests"
    forward = tests / "test_tool_forward_surface/data"
    raw = str(forward / "fwd_meas.fif")
    preproc = tests / "test_tool_preproc_helpers/data"
    conversion = tests / "test_tool_conversion_extended/data"
    montage_dir = work / "montage/sub-01/ses-01/eeg"
    montage_dir.mkdir(parents=True)
    shutil.copyfile(conversion / "mnecpp_dig.hpts", montage_dir / "head.hpts")
    (work / "noise.ncov").write_text("#!ascii\n0 3 42\n4e-12 1e-12 0\n1e-12 3e-12 0\n0 0 2e-12\n",
                                      encoding="utf-8")
    # Ganglion stores 15 values per sample, including UTC seconds and the original marker.
    with (work / "ganglion.tsv").open("w", encoding="ascii") as output:
        for i in range(401):
            rows = [i % 256, *range(1, 13), 1_700_000_000 + i / 200, {42: 7, 120: 2.5, 400: 9}.get(i, 0)]
            print(*rows, file=output, sep="\t")
    (work / "epoch-events.txt").write_text("50 0 1\n110 0 1\n200 0 2\n", encoding="utf-8")
    evoked = str(preproc / "evoked_nobase-ave.fif")
    shutil.copyfile(preproc / "run1_raw.fif", work / "add-raw.fif")
    shutil.copyfile(preproc / "run1_raw.fif", work / "history-raw.fif")
    shutil.copyfile(preproc / "stim16_raw.fif", work / "fix-raw.fif")
    shutil.copyfile(raw, work / "coil-raw.fif")
    (work / "triggers.txt").write_text("50 42\n1649 99\n", encoding="utf-8")
    shutil.copyfile(preproc / "skip_raw.fif", work / "skip-raw.fif")
    # Give a synthetic FIFF file ID two non-zero machine words, without using a real address.
    original = bytearray((preproc / "skip_raw.fif").read_bytes())
    struct.pack_into(">2i", original, 20, 123456789, 987654321)
    (work / "private-raw.fif").write_bytes(original)
    (work / "activation.txt").write_text("0 6 -12\n94 -3 9\n", encoding="utf-8")
    (work / "volume.stc").write_bytes(struct.pack(">ff4i4f", -100, 4, 2, 79, 81, 2, 1, 0, -2.5, 3.25))
    point = tests / "test_tool_inverse_estimates/data"
    (work / "lh.lateral.label").write_text("#!ascii label\n1\n94 -65 0 0 0\n", encoding="utf-8")
    (work / "lh.both.label").write_text("#!ascii label\n2\n0 -35 0 0 0\n94 -65 0 0 0\n", encoding="utf-8")
    screenshot = tests / "test_tool_screenshot_regression/data"
    # Two time samples and two distinct vertices, peaking at the leftmost point of the sphere at -96 ms.
    (work / "activity-lh.stc").write_bytes(struct.pack(">ff4i4f", -100, 4, 2, 0, 94, 2, 1, 0, 0, -2))
    (work / "magnes.txt").write_text("".join(f"{i + 1}e-12 -{2 * i + 1}e-12\n" for i in range(10)))
    (work / "refpos.txt").write_text("R1 10 0 20\nR2 0 10 25\nA 0 0 0\nB 100 0 0\nC 0 100 0\n")
    (work / "megpos.txt").write_text("C -95 8 -4\nA 5 8 -4\nB 5 108 -4\n")
    flash = work / "anatomy/mini/bem/flash"
    flash.mkdir(parents=True)
    for layer in ("inner_skull", "outer_skull", "outer_skin"):
        shutil.copyfile(tests / f"test_mne_flash_bem/data/{layer}.tri", flash / f"{layer}.tri")
    watershed = work / "anatomy/mini/bem/watershed"
    watershed.mkdir(parents=True)
    for part in ("brain", "inner_skull", "outer_skull", "outer_skin"):
        shutil.copyfile(tests / f"test_mne_watershed_bem/data/ws_{part}_surface", watershed / f"mini_{part}_surface")
    (work / "batch.ave").write_text(
        "average {\n    outfile batch-ave.fif\n"
        "    category {\n        name \"Code 1\"\n        event 1\n        tmin -0.1\n"
        "        tmax 0.3\n        bmin -0.1\n        bmax 0.0\n    }\n"
        "    category {\n        name \"Code 2\"\n        event 2\n        tmin -0.1\n"
        "        tmax 0.3\n        bmin -0.1\n        bmax 0.0\n    }\n}\n")
    setup_mri = work / "anatomy/mini/mri"
    setup_mri.mkdir(parents=True)
    for volume in ("T1.mgz", "brain.mgh"):
        shutil.copyfile(tests / "test_mne_setup_mri/data" / volume, setup_mri / volume)
    setup_bem = work / "head-models/tiny/bem"
    setup_bem.mkdir(parents=True)
    shutil.copyfile(tests / "test_mne_surf2bem/data/head_numbered.tri", setup_bem / "inner_skull.tri")
    surfaces = work / "subjects/tiny/surf"
    surfaces.mkdir(parents=True)
    (surfaces.parent / "label").mkdir()
    for hemi in ("lh", "rh"):
        shutil.copyfile(tests / f"test_tool_screenshot_regression/data/subjects/tiny/surf/{hemi}.white",
                        surfaces / f"{hemi}.white")
        shutil.copyfile(forward / f"subjects/from/surf/{hemi}.sphere.reg", surfaces / f"{hemi}.sphere")
        # Changing the order of the records must not change any vertex-to-region mapping.
        annot = (tests / f"test_tool_screenshot_regression/data/subjects/tiny/label/{hemi}.aparc.annot").read_bytes()
        count = struct.unpack_from(">i", annot)[0]
        records = [annot[4 + 8*i:12 + 8*i] for i in range(count)]
        (surfaces.parent / f"label/{hemi}.aparc.annot").write_bytes(
            annot[:4] + b"".join(reversed(records)) + annot[4 + 8*count:])
    shutil.copyfile(raw, work / "compare-raw.fif")
    shutil.copyfile(raw, work / "mark-raw.fif")
    shutil.copyfile(raw, work / "rename-raw.fif")
    (work / "bad.txt").write_text("EEG 001\n", encoding="utf-8")
    (work / "aliases.txt").write_text("EEG 001:Cz\n", encoding="utf-8")
    (work / "tetra.smf").write_text("v 0 0 0\nv 10 0 0\nv 0 20 0\nv 0 0 30\n"
                                    "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n", encoding="utf-8")
    stc = (tests / "test_source_estimate_io/data/py-lh.stc").read_bytes()
    (work / "first-lh.stc").write_bytes(stc)
    (work / "second input-lh.stc").write_bytes(stc[:32] + struct.pack(">16f", *[-x for x in struct.unpack(">16f", stc[32:])]))
    (work / "weights.txt").write_text("1 first-lh.stc\n3 second input-lh.stc\n", encoding="utf-8")
    (work / "target.label").write_text("#!ascii label\n1\n1 20 10 60 0\n", encoding="utf-8")
    (work / "points.txt").write_text("0.01 -0.02 0.03\n", encoding="utf-8")
    (work / "empty.mna").write_text('{"mna_version":"1.0","name":"empty","pipeline":[]}', encoding="utf-8")
    return {
        "mne_acq_bench": ["--quick", "--repeats", "1", "--rows", "paced_float32_64_ch_1_khz",
                          "--paced-seconds", "0.125", "--report", "paced-report.json"],
        "mne_add_to_meas_info": ["--add", str(preproc / "meas_add.fif"), "--dest", "add-raw.fif"],
        "mne_average_estimates": ["--desc", "weights.txt", "--out", "weighted-lh.stc"],
        "mne_make_uniform_stc": ["--src", str(forward / "fwd-src.fif"), "--val", "2.5", "--out", "uniform.stc"],
        "mne_process_stc": ["--in", "first-lh.stc", "--scaleby", "-2", "--out", "scaled-lh.stc",
                            "--outasc", "scaled.txt"],
        "mne_add_patch_info": ["--src", "tiny-oct-2-src.fif", "--out", "patched-src.fif"],
        "mne_annot2labels": ["--subjects_dir", "subjects", "--subject", "tiny", "--outdir", "labels"],
        "mne_add_triggers": ["--raw", str(preproc / "run1_raw.fif"), "--trg", "triggers.txt", "--out", "trigger-raw.fif"],
        "mne_average_forward_solutions": ["--fwd", str(forward / "fwd_a-fwd.fif"), "--fwd", str(forward / "fwd_b-fwd.fif"),
                                          "--weights", "1,3", "--out", "weighted-fwd.fif"],
        "mne_change_baselines": ["--meas", evoked, "--bmin", "-0.05", "--bmax", "0", "--out", "baseline-ave.fif"],
        "mne_change_nave": ["--meas", evoked, "--nave", "17", "--out", "changed-ave.fif"],
        "mne_check_eeg_locations": ["--meas", raw],
        "mne_check_surface": ["--surf", str(forward / "sphere_fit.surf")],
        "mne_collect_transforms": ["--meas", raw, "--out", "collected-trans.fif"],
        "mne_compare_fif_files": ["--file1", raw, "--file2", "compare-raw.fif"],
        "mne_compensate_data": ["--in", str(tests / "test_fwd_ctf_comp_python/data/ctf_grade3_raw.fif"),
                                "--grade", "0", "--out", "ctf-raw.fif"],
        "mne_copy_processing_history": ["--from", str(tests / "test_fiff_stream_python/data/sss_history_raw.fif"),
                                        "--to", "history-raw.fif"],
        "mne_cov2proj": ["--cov", str(preproc / "expected_run1-cov.fif"), "--nproj", "2", "--out", "cov-proj.fif"],
        "mne_create_comp_data": ["--in", str(preproc / "comp_matrix.txt"), "--kind", "101", "--out", "ctf-comp.fif"],
        "mne_dacq_annotator": ["--meas", str(preproc / "run1_raw.fif"), "--stim-ch", "STI 014", "--thresh", "0.5",
                               "--out", "events.eve"],
        "mne_evoked_data_summary": ["--meas", evoked],
        "mne_fit_sphere_to_surf": ["--surf", str(forward / "sphere_fit.surf"), "--out", "fit.txt"],
        "mne_convert_ctf_markers": ["--ds", str(conversion / "synth.ds"), "--out", "ctf-events.txt"],
        "mne_convert_dig_data": ["--fif", str(conversion / "mnecpp_synth-dig.fif"),
                                 "--fifout", "head-dig.fif", "--hptsout", "head.hpts"],
        "mne_convert_ncov": ["--ncov", "noise.ncov", "--meas", str(conversion / "lspcov-meas-raw.fif"),
                             "--eeg", "--cov", "noise-cov.fif"],
        "mne_ctf_dig2fiff": ["--ctf", str(conversion / "synth_dig.txt"), "--fif", "ctf-dig.fif",
                             "--hpts", "ctf.hpts"],
        "mne_convert_surface": ["--smf", "tetra.smf", "--outsurf", "inner_skull.surf"],
        "mne_brain_vision2fiff": ["--vhdr", str(tests / "test_io_raw_writer_python/data/mnecpp_int16.vhdr"),
                                  "--out", "bv-raw.fif"],
        "mne_brainflow2fiff": ["--fileIn", "ganglion.tsv", "--board", "ganglion", "--fileOut", "ganglion-raw.fif"],
        "mne_edf2fiff": ["--fileIn", str(tests / "test_io_raw_writer_python/data/mnecpp.edf"),
                         "--fileOut", "edf-raw.fif"],
        "mne_convert_lspcov": ["--meas", str(conversion / "lspcov-meas-raw.fif"),
                               "--lspcov", str(conversion / "lspcov.lsp"),
                               "--out", "converted-cov.fif", "--outasc", "converted.txt"],
        "mne_ctf2fiff": ["--ds", str(conversion / "synth.ds"), "--out", "ctf-raw.fif"],
        "mne_epochs2mat": ["--raw", str(preproc / "run1_raw.fif"), "--event", "epoch-events.txt",
                           "--event-id", "1", "--out", "epochs", "--tmin", "-0.0125", "--tmax", "0.0125"],
        "mne_eximia2fiff": ["--nxe", str(tests / "test_tool_data_pipeline/data/eximia.nxe"),
                            "--out", "eximia-raw.fif"],
        "mne_kit2fiff": ["--sqd", str(conversion / "synth.sqd"), "--sns", str(conversion / "synth.sns"),
                         "--hpi", str(conversion / "synth.hpi"), "--stim", "161", "--out", "kit-raw.fif"],
        "mne_tufts2fiff": ["--raw", str(conversion / "synth.tufts"), "--cal", str(conversion / "synth.cal"),
                           "--elp", str(conversion / "synth.elp"), "--out", "tufts-raw.fif"],
        "mne_make_cor_set": ["--mgh", str(conversion / "uchar.mgh"), "--out", "mgh-mri.fif"],
        "mne_mna_bids_converter": ["pack", "montage", "montage.mna", "--embed"],
        "mne_raw_to_bids": ["--raw", str(tests / "test_io_raw_writer_python/data/mnecpp.edf"),
                            "--bids-root", "dataset", "--subject", "01", "--task", "oddball",
                            "--line-freq", "50", "--events", "STI 014", "--bads", "Fp1"],
        "mne_raw2mat": ["--raw", str(preproc / "run1_raw.fif"), "--from", "108", "--to", "112", "--out", "raw.mat"],
        "mne_fix_mag_coil_types": ["coil-raw.fif"],
        "mne_fix_stim14": ["fix-raw.fif"],
        "mne_forward_solution": ["--meg", "--eeg", "--accurate", "--src", str(forward / "fwd-src.fif"), "--meas", raw,
                                 "--notrans", "--origin", "0:0:40", "--eegrad", "90", "--mindist", "0", "--fwd", "sphere-fwd.fif"],
        "mne_list_bem": ["--bem", str(tests / "test_fwd_python/data/one-layer-bem.fif"), "--id", "1", "--out", "bem.txt"],
        "mne_list_coil_def": ["--coildef", str(root / "resources/general/coilDefinitions/coil_def.dat")],
        "mne_list_proj": ["--meas", raw],
        "mne_list_source_space": ["--src", str(forward / "fwd-src.fif")],
        "mne_make_derivations": ["--in", str(preproc / "derivations.txt"), "--out", "derivations.fif"],
        "mne_make_eeg_layout": ["--fif", raw, "--out", "eeg.lout"],
        "mne_make_morph_maps": ["--subjects_dir", str(forward / "subjects"), "--from", "from", "--to", "to",
                                "--out", "from-to-morph.fif"],
        "mne_make_source_space": ["--subjects_dir", "subjects", "--subject", "tiny", "--surf", "white",
                                  "--oct", "2", "--src", "tiny-oct-2-src.fif"],
        "mne_make_scalp_surfaces": ["--bem", str(forward / "sphere_fit-bem.fif"), "--out", "scalp",
                                    "--grades", "320,642"],
        "mne_flash_bem": ["--subjects-dir", "anatomy", "--subject", "mini", "--reuse"],
        "mne_watershed_bem": ["--subjects-dir", "anatomy", "--subject", "mini", "--reuse"],
        "mne_process_raw": ["--raw", str(preproc / "run1_raw.fif"), "--eventsout", "batch.eve", "--anon",
                            "--highpass", "2", "--lowpass", "35", "--highpassw", "1", "--lowpassw", "5",
                            "--save", "batch-raw.fif", "--ave", "batch.ave"],
        "mne_setup_mri": ["--subjects-dir", "anatomy", "--subject", "mini", "--mri", "T1.mgz", "--mri", "brain.mgh"],
        "mne_setup_forward_model": ["--subjects-dir", "head-models", "--subject", "tiny", "--homog",
                                    "--brainc", "0.33", "--ico", "1", "--nosol"],
        "mne_insert_4D_comp": ["--in", raw, "--ref", "magnes.txt", "--refpos", "refpos.txt",
                               "--megpos", "megpos.txt", "--out", "magnes-raw.fif"],
        "mne_surf2bem": ["--surf", str(tests / "test_mne_surf2bem/data/head.surf"), "--id", "4", "--ico", "1",
                         "--sigma", "0.3", "--check", "--fif", "head-reduced-bem.fif"],
        "mne_make_movie": ["--stcin", "activity", "--label", "lh.lateral.label", "--label", "lh.both.label",
                           "--labelout", "courses.txt", "--tstep", "0.004", "--subject", "tiny", "--lh",
                           "--subjects-dir", str(screenshot / "subjects"), "--surface", "white", "--signed",
                           "--auto-scale", "--smooth", "2", "--png", "course", "--width", "241", "--height", "241"],
        "mne_rt_server": ["--check", "--file", str(tests / "test_mne_acq_tool_oracle/data/acq_kinds_raw.fif")],
        "mne_acq": ["info", "synthetic://?eeg=2&sfreq=200"],
        "mne_anonymize": ["--in", "private-raw.fif", "--out", "clean-raw.fif", "--verbose"],
        "mne_dipole_fit": ["--meas", str(point / "point-ave.fif"), "--eeg", "--tmin", "0", "--tmax", "10",
                           "--bmin", "-10", "--bmax", "-5", "--dip", "fitted.dip", "--bdip", "fitted.bdip"],
        "mne_compute_cmne": ["--fwd", str(forward / "fwd_a-fwd.fif"), "--cov", str(point / "point-cov.fif"),
                             "--evoked", str(point / "point-ave.fif"), "--look-back", "2", "--out", "context"],
        "mne_compute_mne": ["--inv", str(point / "point-inv.fif"), "--meas", str(point / "point-ave.fif"),
                            "--SIcurrents", "--snr", "3", "--out", "point"],
        "mne_compute_raw_inverse": ["--in", str(point / "point-ave.fif"), "--inv", str(point / "point-inv.fif"),
                                    "--set", "0", "--snr", "3", "--out", "rotating"],
        "mne_inverse_operator": ["--fwd", str(forward / "fwd_a-fwd.fif"), "--noisecov", str(point / "point-cov.fif"),
                                 "--reg", "0", "--inv", "assembled-inv.fif"],
        "mne_map_data": ["--from", str(point / "point-ave.fif"), "--inv", str(point / "point-inv.fif"),
                         "--fwd", str(forward / "fwd_a-fwd.fif"), "--to", raw, "--out", "mapped-ave.fif"],
        "mne_volume_data2mri": ["--src", str(tests / "test_fwd_source_space_ops_python/data/sample-vol25-src.fif"),
                                "--stc", "volume.stc", "--tpoint", "1", "--out", "overlay.mgz"],
        "mne_smooth": ["--surf", "subjects/tiny/surf/lh.white", "--stc", "activation.txt", "--out", "smooth.txt",
                       "--smooth", "1"],
        "mne_render": ["--surf", "subjects/tiny/surf/lh.white", "--stc", "activity-lh.stc", "--time", "-0.096",
                       "--smooth", "2", "--view", "left", "--out", "overlay.png", "--width", "320", "--height", "240"],
        "mne_screenshot_regression": ["--subjects-dir", str(screenshot / "subjects"), "--subject", "tiny",
                                      "--renderer", "software", "--ref", str(screenshot / "golden_software.png"),
                                      "--tolerance", "0.02", "--width", "320", "--height", "240", "--out", "screenshot.png"],
        "mne_inverse_pipeline": ["--list-ops"],
        "mne_label_ssp": ["--fwd", str(forward / "fwd_a-fwd.fif"), "--label", "target.label", "--ncomp", "2",
                          "--out", "label-proj.fif"],
        "mne_simu": ["--fwd", str(forward / "fwd_a-fwd.fif"), "--raw", raw, "--source", "5", "--component", "2",
                     "--duration", "0.1", "--freq", "10", "--snr", "20", "--out", "simulation-raw.fif"],
        "mne_sensitivity_map": ["--fwd", str(forward / "fwd_a-fwd.fif"), "--ch-type", "grad",
                                "--method", "svd", "--out", "sensitivity.txt"],
        "mne_make_sphere_bem": ["--ico", "0", "--origin", "10,20,30", "--radii", "90,60,75",
                                "--conductivity", "0.4,0.3,0.005", "--out", "shells-bem.fif"],
        "mne_mark_bad_channels": ["--fif", "mark-raw.fif", "--bad", "bad.txt"],
        "mne_morph_labels": ["--subjects_dir", str(forward / "subjects"), "--from", "from", "--to", "to",
                             "--hemi", "lh", "--label", str(forward / "lh.input.label"), "--out", "mapped-lh.label"],
        "mne_prepare_bem_model": ["--bem", str(forward / "vol_bem.fif"), "--method", "constant", "--sol", "inner-sol.fif"],
        "mne_rename_channels": ["--fif", "rename-raw.fif", "--alias", "aliases.txt"],
        "mne_sensor_locations": ["--meas", raw, "--out", "sensors.txt"],
        "mne_show_fiff": ["--in", raw],
        "mne_show_mna": ["empty.mna"],
        "mne_toggle_skips": ["--raw", "skip-raw.fif"],
        "mne_transform_points": ["--trans", raw, "--from", "head", "--to", "device", "--in", "points.txt",
                                 "--out", "device.txt"],
        "mne_volume_source_space": ["--bem", str(forward / "vol_bem.fif"), "--grid", "20", "--mindist", "5",
                                    "--exclude", "11", "--out", "volume-src.fif"],
    }


def mat5_doubles(file: Path) -> Dict[str, Any]:
    """Read the real double matrices in the small, uncompressed MAT5 export fixtures."""
    data = file.read_bytes()
    if data[126:128] != b"IM":
        raise ValueError("expected little-endian MAT5 output")
    matrices = {}
    pos = 128
    while pos < len(data):
        kind, size = struct.unpack_from("<II", data, pos)
        end = pos + 8 + size
        if kind != 14 or end > len(data):
            raise ValueError("incomplete MATLAB matrix")
        rows, cols = struct.unpack_from("<ii", data, pos + 32)
        tag, length = struct.unpack_from("<II", data, pos + 40)
        if tag >> 16:  # small data element
            length = tag >> 16
            name_start = pos + 44
            values = pos + 48
        else:
            name_start = pos + 48
            values = name_start + (length + 7) // 8 * 8
        name = data[name_start:name_start + length].decode("ascii")
        if struct.unpack_from("<II", data, values) != (9, rows * cols * 8) or end != values + 8 + rows * cols * 8:
            raise ValueError(f"{name}: wrong MAT5 double payload length")
        matrices[name] = (rows, cols, struct.unpack_from(f"<{rows * cols}d", data, values + 8))
        pos = end
    return matrices


def check_scientific_result(name: str, result: Dict[str, Any], work: Path) -> Optional[str]:
    """Cross-check reported quantities against MNE-Python and analytic fixtures."""
    forward = Path(__file__).resolve().parents[1] / "src/tests/test_tool_forward_surface/data"
    lead_field = {"channels": 18, "sources": 8, "lead_field_columns": 24, "fiff_coord_frame": 4,
                  "fixed_orientation": False, "gradients": False}
    expected = {
        "mne_acq_bench": {"tool": "mne_acq_bench", "mode": "benchmark", "quick": True, "repeats": 1,
                          "paced_seconds": 0.125, "report": "paced-report.json", "integrity_passed": True},
        "mne_add_to_meas_info": {"file": "add-raw.fif", "tags_added": 6},
        "mne_add_triggers": {"file": "trigger-raw.fif", "channel": "STI 014", "first_sample": 50, "last_sample": 1649,
                             "triggers_added": 2},
        "mne_copy_processing_history": {"file": "history-raw.fif"},
        "mne_create_comp_data": {"file": "ctf-comp.fif", "kind": 101, "calibrated": True, "rows": 2, "columns": 3},
        "mne_dacq_annotator": {"file": "events.eve", "written": True},
        "mne_convert_ctf_markers": {"file": "ctf-events.txt", "sfreq_hz": 600, "samples_per_trial": 8,
                                    "pretrigger_samples": 2, "event_samples": [5, 8, 10], "event_ids": [1, 2, 1]},
        "mne_convert_dig_data": {"files": ["head-dig.fif", "head.hpts"], "points": 5, "fiff_coord_frame": 4},
        "mne_convert_ncov": {"file": "noise-cov.fif", "channels": 3, "meg_channels": 0, "eeg_channels": 3,
                             "degrees_of_freedom": 42, "channel_names": ["EEG 001", "EEG 002", "EEG 003"]},
        "mne_ctf_dig2fiff": {"files": ["ctf-dig.fif", "ctf.hpts"], "points": 5, "fiff_coord_frame": 4},
        "mne_convert_surface": {"file": "inner_skull.surf", "vertices": 4, "triangles": 4, "format": "freesurfer",
                                "fiff_coord_frame": 5},
        "mne_brain_vision2fiff": {"file": "bv-raw.fif", "channels": 6, "samples": 3500, "sfreq_hz": 1000,
                                  "annotations": 3},
        "mne_brainflow2fiff": {"files": ["ganglion-raw.fif"], "samples": 401, "sfreq_hz": 200, "events": 2},
        "mne_edf2fiff": {"file": "edf-raw.fif", "channels": 6, "samples": 4000, "sfreq_hz": 1000, "annotations": 4},
        "mne_convert_lspcov": {"files": ["converted.txt", "converted-cov.fif"], "channels": 3,
                               "channel_names": ["EEG 001", "EEG 002", "EEG 003"]},
        "mne_ctf2fiff": {"file": "ctf-raw.fif", "channels": 7, "samples": 16, "sfreq_hz": 600,
                         "trials": 2, "samples_per_trial": 8, "device_to_head_available": False},
        # mne.Epochs uses even rounding at +/-2.5 samples, excludes the incomplete first epoch.
        "mne_epochs2mat": {"directory": "epochs", "event_samples": [110], "skipped_samples": [50],
                           "channels": 5, "samples_per_epoch": 5, "sfreq_hz": 200, "event_id": 1,
                           "first_offset": -2, "last_offset": 2},
        "mne_eximia2fiff": {"file": "eximia-raw.fif", "channels": 64, "samples": 100, "sfreq_hz": 1450,
                            "digitization_points": 0, "trailing_bytes": 0},
        "mne_kit2fiff": {"file": "kit-raw.fif", "channels": 162, "samples": 12, "sfreq_hz": 500, "system_id": 4321,
                         "stim_channels": [161], "device_to_head_available": True},
        "mne_tufts2fiff": {"file": "tufts-raw.fif", "channels": 4, "samples": 250, "sfreq_hz": 10,
                           "sfreq_source": "header", "calibrated_channels": 4, "digitization_points": 4, "fiducials": 3},
        "mne_make_cor_set": {"file": "mgh-mri.fif", "width": 3, "height": 2, "depth": 2,
                             "voxel_size_mm": [1, 1, 1], "fiff_coord_frame": 5},
        "mne_mna_bids_converter": {"file": "montage.mna", "command": "pack", "subjects": 1, "recordings": 1,
                                   "references": 1, "embedded": 1, "extracted": 0, "skipped": 0, "dropped": 0},
        "mne_raw_to_bids": {"datatype": "eeg", "channels": 6, "samples": 4000, "sfreq_hz": 1000,
                            "first_sample": 0, "last_sample": 3999, "events": 4},
        "mne_raw2mat": {"file": "raw.mat", "channels": 5, "samples": 5, "sfreq_hz": 200,
                        "first_sample": 108, "last_sample": 112},
        "mne_fix_mag_coil_types": {"files": [{"file": "coil-raw.fif", "magnetometers": 0, "magnes": 0, "cleared": 0}]},
        "mne_fix_stim14": {"files": [{"file": "fix-raw.fif", "bits_kept": 8, "ranges_fixed": 1, "samples_fixed": 20}]},
        "mne_change_baselines": {"file": "baseline-ave.fif", "start_s": -0.05, "end_s": 0, "samples_per_set": [11, 11]},
        "mne_compensate_data": {"file": "ctf-raw.fif", "input_grade": 3, "output_grade": 0, "channels": 36,
                                "first_sample": 0, "last_sample": 20},
        "mne_cov2proj": {"file": "cov-proj.fif", "channels": 4, "projectors": 2, "fiff_kind": 1},
        "mne_make_derivations": {"file": "derivations.fif", "inputs": ["EEG 001", "EEG 002", "EEG 003", "EEG 004"],
                                 "outputs": ["bipolar 12", "weighted", "mean 34"]},
        "mne_toggle_skips": {"file": "skip-raw.fif", "disabled": 1, "enabled": 0},
        "mne_average_forward_solutions": {"file": "weighted-fwd.fif", "weights": [0.25, 0.75], **lead_field},
        "mne_forward_solution": {"file": "sphere-fwd.fif", **lead_field},
        "mne_average_estimates": {"file": "weighted-lh.stc", "inputs": 2, "vertices": 4, "samples": 4, "weight_sum": 4},
        "mne_make_uniform_stc": {"file": "uniform.stc", "value": 2.5, "samples": 1, "vertices": 8, "hemisphere": "all",
                                 "tmin_s": 0, "tstep_s": 1},
        "mne_process_stc": {"files": ["scaled-lh.stc", "scaled.txt"], "vertices": 4, "samples": 4, "normalized": False},
        "mne_add_patch_info": {"file": "patched-src.fif", "surfaces": 2, "vertices": 1284, "patches": 36,
                               "min_vertices_per_patch": 30, "max_vertices_per_patch": 45},
        "mne_annot2labels": {"subject": "tiny", "annotation": "aparc", "fiff_coord_frame": 5, "labels": 8},
        "mne_make_source_space": {"file": "tiny-oct-2-src.fif", "subject": "tiny", "surface": "white",
                                  "selection": "oct-2", "fiff_coord_frame": 5, "left_sources": 18, "right_sources": 18,
                                  "left_triangles": 32, "right_triangles": 32},
        "mne_make_scalp_surfaces": {"input_vertices": 642, "fiff_coord_frame": 5, "surface_id": 4},
        "mne_flash_bem": {"subject": "mini", "fiff_coord_frame": 5, "reused": True},
        "mne_watershed_bem": {"file": "anatomy/mini/bem/mini-head.fif", "subject": "mini", "id": 4,
                              "vertices": 162, "triangles": 320, "fiff_coord_frame": 5,
                              "reused": True, "missing_surfaces": []},
        "mne_process_raw": {"files": ["batch.eve", "batch-raw.fif", "batch-ave.fif"], "decimation": 1,
                            "omit_subject_info": True},
        "mne_setup_mri": {"subject": "mini"},
        "mne_setup_forward_model": {"files": ["head-models/tiny/bem/tiny-80-bem.fif",
                                              "head-models/tiny/bem/tiny-inner_skull-80.pnt",
                                              "head-models/tiny/bem/tiny-inner_skull-80.surf"],
                                    "subject": "tiny", "solution": False, "fiff_coord_frame": 5},
        "mne_insert_4D_comp": {"file": "magnes-raw.fif", "channels": 20, "reference_channels": 2, "samples": 10,
                               "first_sample": 0, "last_sample": 9, "landmarks": 3, "reference_unit": "T",
                               "reference_names": ["REF001", "REF002"]},
        "mne_surf2bem": {"files": ["head-reduced-bem.fif"], "topology_checked": True, "thickness_checked": False},
        "mne_make_movie": {"files": ["courses.txt", "course-lh-00000.png", "course-lh-00001.png"],
                           "frames": 2, "hemispheres": ["lh"], "first_sample": 0, "smooth": 2, "auto_scale": True,
                           "last_sample": 1, "step_samples": 1, "labels": ["lh.lateral.label", "lh.both.label"],
                           "matched_vertices": [1, 2]},
        "mne_rt_server": {"listening": False, "channels": 8, "samples": 500, "sfreq_hz": 250.0,
                          "first_sample": 0, "last_sample": 499},
        "mne_acq": {"command": "info", "backend": "synthetic"},
        "mne_anonymize": {"parts": 1, "contains_mri": False, "input_deleted": False, "in_place": False},
        "mne_dipole_fit": {"files": ["fitted.dip", "fitted.bdip"], "coordinate_frame": "head", "fits": 2,
                           "moment_unit": "A m"},
        "mne_compute_cmne": {"files": ["context-dspm-vl.stc", "context-cmne-vl.stc"], "mode": "compute",
                             "sources": 8, "channels": 18, "samples": 6, "snr": 3, "unit": "1",
                             "method": "dSPM", "context": "control", "look_back_samples": 2},
        "mne_compute_mne": {"files": ["point-vl.stc"], "input": "evoked", "sources": 8, "channels": 18,
                            "samples": 6, "nave": 4, "method": "MNE", "normal": False, "snr": 3,
                            "skipped_labels": [], "unit": "A m"},
        "mne_compute_raw_inverse": {"input": "evoked", "method": "MNE", "normal": False, "sets": 1, "channels": 18,
                                    "sources": 8, "snr": 3, "skipped_labels": []},
        "mne_inverse_operator": {"file": "assembled-inv.fif", "channels": 18, "sources": 8, "components": 24,
                                 "fiff_coord_frame": 4, "fixed": False, "depth_limit": 10, "source_variances": 0,
                                 "projectors": 1, "diagonal_noise": False},
        "mne_map_data": {"file": "mapped-ave.fif", "inverse": "file", "snr": 3, "sfreq_hz": 200, "sets": 1,
                         "samples": [6], "nave": [4], "sources": 8, "input_channels": 18, "channels": 18},
        "mne_volume_data2mri": {"file": "overlay.mgz", "format": "mgz", "grid_shape": [7, 9, 8],
                                "input_vertices": 2, "nonzero_vertices": 2, "fiff_coord_frame": 5, "peak_vertex": 81,
                                "peak_value": 3.25, "time_index": 1},
        "mne_smooth": {"file": "smooth.txt", "hemisphere": "lh", "vertices": 642, "samples": 2, "iterations": 1,
                       "input_vertices": 2, "output_vertices": 11},
        "mne_render": {"file": "overlay.png", "mode": "surface", "width_px": 320, "height_px": 240, "vertices": 642,
                       "hemisphere": "lh", "fiff_coord_frame": 5, "peak_vertex": 94},
        "mne_screenshot_regression": {"file": "screenshot.png", "renderer": "software", "subject": "tiny",
                                      "width_px": 320, "height_px": 240, "hemispheres": 2, "compared": True,
                                      "tolerance": 0.02},
        "mne_inverse_pipeline": {"mode": "list", "order": [], "checks": 0, "warnings": 0, "project": ""},
        "mne_label_ssp": {"file": "label-proj.fif", "channels": 18, "components": 2, "labels": 1,
                          "matched_vertices": [1]},
        "mne_simu": {"file": "simulation-raw.fif", "channels": 18, "samples": 60, "sfreq_hz": 600.614990234375,
                     "frequency_hz": 10, "source": 5, "vertex": 5, "component": 2, "fiff_coord_frame": 4,
                     "amplitude_nAm": 1, "snr_db": 20, "noise": "white"},
        "mne_sensitivity_map": {"file": "sensitivity.txt", "method": "svd", "channel_type": "grad", "channels": 8,
                                "sources": 8, "peak_source": 5, "peak_vertex": 5, "fiff_coord_frame": 4},
        "mne_make_sphere_bem": {"file": "shells-bem.fif", "vertices_per_shell": 12,
                                "triangles_per_shell": 20, "fiff_coord_frame": 4},
        "mne_fit_sphere_to_surf": {"file": "fit.txt", "vertices": 642},
        "mne_morph_labels": {"file": "mapped-lh.label", "from": "from", "to": "to", "hemisphere": "lh",
                             "input_vertices": 40, "output_vertices": 40},
        "mne_prepare_bem_model": {"file": "inner-sol.fif", "surfaces": 1, "method": "constant", "unknowns": 320},
        "mne_volume_source_space": {"file": "volume-src.fif", "grid_mm": 20, "mindist_mm": 5, "exclude_mm": 11,
                                    "boundary_id": 1, "fiff_coord_frame": 5, "points": 810, "active_points": 169},
    }
    if name not in expected:
        return None
    for key, value in expected[name].items():
        if result[key] != value:
            return f"{key}: expected {value!r}, got {result[key]!r}"
    if name == "mne_rt_server":
        return None
    if name == "mne_acq":
        streams = result["streams"]
        if (len(streams) != 1 or streams[0]["direction"] != "input" or streams[0]["sfreq_hz"] != 200
                or streams[0]["format"] != "float32"
                or [(c["name"], c["kind"], c["unit"]) for c in streams[0]["channels"]] != [
                    ("EEG 001", "EEG", "V"), ("EEG 002", "EEG", "V"), ("STI 014", "stim", "")]):
            return "the requested 200 Hz synthetic EEG and stimulus channels differ from the stream description"
        return None
    if name == "mne_anonymize":
        original = (work / "private-raw.fif").read_bytes()
        cleaned = (work / "clean-raw.fif").read_bytes()
        if (set(result) != {"parts", "bytes", "contains_mri", "input_deleted", "in_place"}
                or result["bytes"] != len(cleaned) or struct.unpack_from(">2i", original, 20) != (123456789, 987654321)
                or struct.unpack_from(">2i", cleaned, 20) != (0, 0)):
            return "unexpected output metadata, altered input or non-zero FIFF machine ID"

        def recording(data):
            pos = 0
            blocks = []
            while pos + 16 <= len(data):
                tag, dtype, length, link = struct.unpack_from(">4i", data, pos)
                pos += 16
                if length < 0 or pos + length > len(data):
                    raise ValueError("invalid FIFF tag length")
                if tag in (208, 300, 301):
                    blocks.append((tag, dtype, data[pos:pos + length]))
                pos += length
                if link != 0:
                    break
            return blocks

        blocks = recording(original)
        if not blocks or recording(cleaned) != blocks:
            return "FIFF first sample, data buffers or skip markers changed during anonymization"
        return None
    if name == "mne_acq_bench":
        if json.loads((work / result["report"]).read_text(encoding="utf-8")) != result:
            return "saved acquisition measurements differ from stdout"
        if len(result["metrics"]) != 1:
            return "expected just the selected 64-channel paced row"
        row = result["metrics"][0]
        if (row["name"] != "paced_float32_64_ch_1_khz" or row["samples"] != 125 or row["blocks"] != 125
                or row["lost"] != 0 or row["unit"] != "kS/s per ch" or row["better"] != "higher"
                or row["target"] != 0.99):
            return "expected 125 one-sample blocks per channel at 1 kHz without loss"
        # Block zero is immediately available. Block 124 cannot arrive before
        # 124 ms. AcqBench separately enforces the actual performance targets.
        if (not 0 < row["value"] <= 125 / 124 * (1 + 1e-9)
                or row["met_target"] != (row["value"] >= 0.99) or row["met_target"] != result["targets_met"]):
            return "invalid paced rate or incorrect acquisition target status"
        return None
    if name == "mne_inverse_pipeline":
        if not {"ipc_command", "make_inverse_operator", "apply_inverse"}.issubset(result["operators"]):
            return "the inverse pipeline registry is missing required operators"
        return None
    if name == "mne_dacq_annotator":
        oracle_path = forward.parents[1] / "test_tool_preproc_helpers/data/preproc_oracle.json"
        oracle = json.loads(oracle_path.read_text(encoding="utf-8"))["run1_events"]
        if [[event["sample"], event["before"], event["after"]] for event in result["events"]] != oracle:
            return "trigger positions or codes differ from MNE-Python find_events"
    if name == "mne_epochs2mat" and [Path(f) for f in result["files"]] != [Path("epochs/epoch_001.mat")]:
        return "expected exactly one MAT file for the selected, complete epoch"
    for item in result["files"] if "files" in result else [result["file"]]:
        output = work / (item["file"] if isinstance(item, dict) else item)
        if not output.is_file() or not output.stat().st_size:
            return f"missing or empty output: {output.name}"
    if name == "mne_flash_bem":
        for layer, name_part in zip(result["files"], ("inner_skull", "outer_skull", "outer_skin")):
            reference = forward.parents[1] / f"test_mne_flash_bem/data/{name_part}.surf"
            data = (work / layer["file"]).read_bytes().split(b"\n\n", 1)[1]
            if (layer["layer"] != name_part or layer["vertices"] != 162 or layer["triangles"] != 320
                    or data != reference.read_bytes().split(b"\n\n", 1)[1]):
                return f"FLASH {name_part} geometry or winding differs from MNE-Python"
            rows = list(struct.iter_unpack(">3f", data[8:8+162*12]))
            for axis, coords in enumerate(zip(*rows)):
                if (abs(min(coords) * 0.001 - layer["min_m"][axis]) > 1e-8
                        or abs(max(coords) * 0.001 - layer["max_m"][axis]) > 1e-8):
                    return "FLASH bounds must convert surface RAS mm to metres"
    if name == "mne_watershed_bem":
        if (len(result["surfaces"]) != 4 or any(not (work / f).is_file() for f in result["surfaces"])
                or any(abs(c - d) > 1e-7 for c, d in zip(result["min_m"], (-0.0835, -0.0846, -0.0498)))
                or any(abs(c - d) > 1e-7 for c, d in zip(result["max_m"], (0.0845, 0.1086, 0.1098)))):
            return "watershed scalp surface coverage or MRI placement differs from MNE-Python"
    if name == "mne_process_raw":
        run = result["runs"][0]
        if (len(result["runs"]) != 1 or run["nave"] != [11, 5] or run["events"] != 16 or run["channels"] != 5
                or run["first_sample"] != 50 or run["last_sample"] != 1649 or run["samples"] != 1600
                or run["sfreq_hz"] != 200 or run["covariance_dof"] != 0):
            return "raw timing, channel count, trigger count or average weights differ from MNE-Python"
        if (run["highpass_hz"], run["lowpass_hz"], run["filter_taps"]) != (2, 35, 661):
            return "expected the 661-tap, 2–35 Hz zero-phase FIR"
        # MNE-Python 1.13.2 Raw.filter(2., 35., l_trans_bandwidth=1., h_trans_bandwidth=5.),
        # rows EEG 001-004 in V. Check the first and last samples as well as interior values.
        expected_eeg = [
            (0., -4.34005500e-7, -1.10897848e-6, -7.01628885e-7, 0.),
            (0., 5.90708135e-7, 3.33402783e-7, 9.26621613e-7, 0.),
            (0., 1.94845631e-6, -1.64302687e-6, -1.33997949e-6, 0.),
            (0., 3.01082372e-6, 6.99003802e-7, 1.18761004e-6, 0.),
        ]
        buf, pos, scales, samples = (work / "batch-raw.fif").read_bytes(), 0, [], []
        while pos + 16 <= len(buf):
            kind, dtype, size, jump = struct.unpack_from(">4i", buf, pos)
            pos += 16
            if size < 0 or pos + size > len(buf):
                return "invalid filtered raw FIFF tag length"
            if kind == 203:
                scales.append(math.prod(struct.unpack_from(">2f", buf, pos + 12)))
            elif kind == 300 and dtype == 4:
                samples.extend(struct.unpack_from(f">{size // 4}f", buf, pos))
            if jump == -1:
                break
            pos += size
        if len(samples) != 8000 or len(scales) != 5 or any(
                not math.isclose(samples[5*i + row] * scales[row], value, rel_tol=2e-7, abs_tol=1e-14)
                for row, values in enumerate(expected_eeg) for i, value in zip([0, 1, 750, 1598, 1599], values)):
            return "filtered EEG samples differ from MNE-Python"
        oracle = json.loads((forward.parents[1] / "test_tool_preproc_helpers/data/preproc_oracle.json").read_text())
        rows = [line.split() for line in (work / "batch.eve").read_text().splitlines()]
        if ([[int(i), int(a), int(b)] for i, t, a, b in rows] != oracle["run1_events"]
                or any(abs(int(i)/200 - float(t)) > 1e-10 for i, t, a, b in rows)):
            return "trigger values or absolute event times differ from MNE-Python"
    if name == "mne_setup_mri":
        if len(result["files"]) != 2:
            return "both requested MRI sets must be returned"
        for index, volume in enumerate(result["files"]):
            # NiBabel get_vox2ras_tkr, applied to voxel (0,0,k) for k = 0 and k = 4.
            if (volume["format"] != ("MGZ", "MGH")[index] or volume["fiff_coord_frame"] != 5
                    or (volume["width"], volume["height"], volume["depth"]) != (8, 6, 5)
                    or any(abs(d - 0.002) > 1e-9 for d in volume["pixel_size_m"])
                    or any(abs(c - d) > 1e-8 for c, d in zip(volume["first_origin_m"], (0.008, -0.005, 0.006)))
                    or any(abs(c - d) > 1e-8 for c, d in zip(volume["last_origin_m"], (0.008, 0.003, 0.006)))):
                return "MRI dimensions or slice positions differ from NiBabel surface RAS"
            buf, pos, voxels = (work / volume["file"]).read_bytes(), 0, bytearray()
            while pos + 16 <= len(buf):
                kind, dtype, size, jump = struct.unpack_from(">4i", buf, pos)
                pos += 16
                if size < 0 or pos + size > len(buf):
                    return "invalid MRI FIFF tag length"
                if kind == 2006:
                    voxels.extend(buf[pos:pos + size])
                if jump == -1:
                    break
                pos += size
            expected_voxels = bytes(i + 8*j + 3*k if index == 0 else 200-i-j-k
                                    for k in range(5) for j in range(6) for i in range(8))
            if voxels != expected_voxels:
                return "MRI voxel values or ordering changed"
    if name == "mne_setup_forward_model":
        layer = result["layers"][0]
        if (len(result["layers"]) != 1 or layer["id"] != 1 or layer["vertices"] != 42 or layer["triangles"] != 80
                or abs(layer["conductivity_S_per_m"] - 0.33) > 1e-7):
            return "unexpected homogeneous ico-1 model or conductivity"
        # This grade retains the first 42 numbered anatomical vertices. Both visualization exports use mm.
        lines = (work / "head-models/tiny/bem/inner_skull.tri").read_text().splitlines()[1:43]
        expected_mm = [float(value) for row in lines for value in row.split()[1:]]
        points = (work / result["files"][1]).read_text().split()
        binary = (work / result["files"][2]).read_bytes().split(b"\n\n", 1)[1]
        if (len(points) != 127 or points[0] != "42" or struct.unpack_from(">ii", binary) != (42, 80)
                or max(abs(c - float(d)) for c, d in zip(expected_mm, points[1:])) > 1e-4
                or max(abs(c - d) for c, d in zip(expected_mm, struct.unpack_from(">126f", binary, 8))) > 2e-5
                or struct.unpack_from(">3i", binary, 8 + 126 * 4) != (0, 14, 12)):
            return "ico-1 vertex positions or FreeSurfer face winding changed"
    if name == "mne_dipole_fit":
        # The synthetic rotating point has a 200 Hz measurement clock, independent of the forward file.
        # Decode the big-endian xfit records directly and check the rounded mrilab columns separately.
        data = (work / "fitted.bdip").read_bytes()
        rows = [list(map(float, line.split())) for line in (work / "fitted.dip").read_text().splitlines()
                if line.strip() and not line.startswith("#")]
        if len(data) != 392 or len(rows) != 2:
            return "the [0, 10) ms fit must write exactly two 196-byte dipoles and two text rows"
        fits = [struct.unpack_from(">12f", data, offset + 4) for offset in (0, 196)]
        for idx, (fit, row) in enumerate(zip(fits, rows)):
            if (abs(fit[0] - 0.005 * idx) > 1e-9 or fit[1] != fit[0] or len(row) != 10
                    or abs(row[0] - 5 * idx) > 1e-6 or abs(row[9] - fit[11] * 100) > 0.051
                    or any(abs(row[j+2] - fit[j+5] * 1e3) > 0.0051 for j in range(3))
                    or any(abs(row[j+6] - fit[j+8] * 1e9) > 0.00051 for j in range(3))):
                return "dipole time, head position, moment or goodness differs between text and binary files"
        best = max(fits, key=lambda fit: fit[11])
        if (abs(result["first_time_s"]) > 1e-9 or abs(result["last_time_s"] - 0.005) > 1e-9
                or abs(result["best_time_s"] - best[0]) > 1e-9 or abs(result["best_goodness"] - best[11]) > 1e-7
                or any(abs(a - b) > 1e-9 for a, b in zip(result["best_position_m"], best[5:8]))
                or any(abs(a - b) > 1e-16 for a, b in zip(result["best_moment"], best[8:11]))):
            return "best dipole differs from the highest-goodness xfit record"
    if name == "mne_insert_4D_comp":
        # Independent +90 degree rotation about device z and a translation by (5,8,-4) mm.
        positions = [[0.005, 0.018, 0.016], [-0.005, 0.008, 0.021]]
        if abs(result["sampling_rate_Hz"] - 600.614990234375) > 1e-6 or result["alignment_rms_m"] > 1e-7:
            return "Magnes timing or rigid alignment error"
        buf, pos, geometry, samples = output.read_bytes(), 0, [], []
        while pos + 16 <= len(buf):
            kind, dtype, size, jump = struct.unpack_from(">4i", buf, pos)
            pos += 16
            if size < 0 or pos + size > len(buf):
                return "invalid merged FIFF tag length"
            if kind == 203 and struct.unpack_from(">i", buf, pos + 8)[0] == 301:
                if (struct.unpack_from(">i", buf, pos + 20)[0] != 4003
                        or struct.unpack_from(">i", buf, pos + 72)[0] != 112):
                    return "expected Magnes reference magnetometers measured in T"
                geometry.append(struct.unpack_from(">3f", buf, pos + 24))
            elif kind == 300 and dtype == 4:
                samples.extend(struct.unpack_from(f">{size // 4}f", buf, pos))
            if jump == -1:
                break
            pos += size
        for coords in [result["device_positions_m"], geometry]:
            if len(coords) != 2 or any(abs(c - d) > 1e-7 for a, b in zip(coords, positions) for c, d in zip(a, b)):
                return "reference positions do not match named fiducials in device coordinates"
        if len(samples) != 200 or any(abs(samples[20*i+18] - (i+1)*1e-12) > 2e-18
                                     or abs(samples[20*i+19] + (2*i+1)*1e-12) > 2e-18 for i in range(10)):
            return "Magnes sample order or reference amplitudes changed"
    if name == "mne_surf2bem":
        # MNE-Python _ico_downsample on the offset anatomical ellipsoid. MRI surface RAS in metres.
        layer = result["layers"][0]
        if (len(result["layers"]) != 1 or layer["id"] != 4 or layer["fiff_coord_frame"] != 5
                or layer["vertices"] != 42 or layer["triangles"] != 80 or abs(layer["conductivity_S_per_m"] - 0.3) > 1e-7
                or any(abs(c - d) > 1e-7 for c, d in zip(layer["min_m"], (-0.0778924, -0.1051, -0.0448)))
                or any(abs(c - d) > 1e-7 for c, d in zip(layer["max_m"], (0.0818924, 0.0881, 0.1148)))):
            return "ico-1 vertex counts, placement, conductivity or coordinate frame differ from MNE-Python"
    if name == "mne_make_movie":
        # np.percentile(abs([1, 0, 0, -2]), [96, 97.5, 99.95])
        if len(result["color_limits"]) != 3 or any(
                abs(a - b) > 1e-12 for a, b in zip(result["color_limits"], (1.88, 1.925, 1.9985))):
            return "the movie scale differs from MNE-Python source percentiles"
        rows = [list(map(float, row.split())) for row in (work / "courses.txt").read_text().splitlines()]
        expected_rows = [[-0.1, 0, 0.5], [-0.096, -2, -1]]
        if (len(rows) != 2 or any(len(row) != 3 for row in rows)
                or any(abs(a - b) > 1e-8 for row, expected_row in zip(rows, expected_rows)
                       for a, b in zip(row, expected_row))):
            return "label means, signed values or sample times changed"
    if name == "mne_compute_cmne":
        oracle = json.loads((forward.parents[1] / "test_tool_inverse_estimates/data/cmne.json").read_text())
        if abs(result["tmin_s"] + 0.01) > 1e-8 or abs(result["tstep_s"] - 0.005) > 1e-8:
            return "incorrect CMNE sample clock"
        for label, file in zip(("dspm", "cmne"), result["files"]):
            data = (work / file).read_bytes()
            header = struct.unpack_from(">ff10i", data)
            if (abs(header[0] + 10) > 1e-5 or abs(header[1] - 5) > 1e-5
                    or header[2:] != (8, *oracle["vertices"], 6)):
                return f"{file} has incorrect sample times or vertices"
            samples = struct.unpack(">48f", data[48:])
            reference = oracle[label]
            index = max(range(len(reference)), key=lambda i: abs(reference[i]))
            sample, row = divmod(index, 8)
            tolerance = 1e-5 * abs(reference[index])
            if not all(abs(a - b) <= tolerance for a, b in zip(samples, reference)):
                return f"{file} disagrees with the independent projected fixed-gain solution"
            peak = result[label + "_peak"]
            if (peak["source"] != row or peak["space"] != 0 or peak["vertex"] != oracle["vertices"][row]
                    or peak["sample"] != sample or abs(peak["time_s"] - oracle["times"][sample]) > 1e-8
                    or peak["fiff_coord_frame"] != oracle["frame"] or abs(peak["value"] - reference[index]) > tolerance
                    or any(abs(c - d) > 1e-8 for c, d in zip(peak["position_m"], oracle["positions"][row]))):
                return f"incorrect {label} signed peak, position or sample time"
    if name in ("mne_compute_mne", "mne_compute_raw_inverse"):
        oracle = json.loads((forward.parents[1] / "test_tool_inverse_estimates/data/point.json").read_text())
        if len(result["files"]) != 1:
            return "a single discrete space must produce one STC"
        if name == "mne_compute_mne":
            peak = result["peak"]
            if (peak["source"] != 0 or peak["vertex"] != 0 or peak["space"] != 0 or peak["fiff_coord_frame"] != 4
                    or abs(peak["time_s"] - 0.01) > 1e-8 or abs(result["tmin_s"] + 0.01) > 1e-8
                    or abs(result["tstep_s"] - 0.005) > 1e-8
                    or any(abs(c - d) > 1e-8 for c, d in zip(peak["position_m"], (0, 0, 0.05)))):
                return "unexpected inverse peak, vertex, sample time or position"
            peak_value = peak["value"]
        else:
            report = result["files"][0]
            if (report["file"] != "rotating-rotating_point-vl.stc" or report["kind"] != "discrete"
                    or report["samples"] != 6 or report["nave"] != 4 or report["rows"] != 8
                    or report["peak_row"] != 0 or report["peak_vertex"] != 0 or report["fiff_coord_frame"] != 4
                    or abs(report["peak_time_s"] - 0.01) > 1e-8
                    or any(abs(c - d) > 1e-8 for c, d in zip(report["peak_position_m"], (0, 0, 0.05)))):
                return "unexpected discrete source mapping, sample, peak or position"
            peak_value = report["peak_value"]
        data = output.read_bytes()
        header = struct.unpack_from(">ff10i", data)
        if (abs(header[0] + 10) > 1e-5 or abs(header[1] - 5) > 1e-5
                or header[2:] != (8, *oracle["vertices"], 6)):
            return "unexpected STC times or vertex sequence"
        samples = struct.unpack(">48f", data[48:])
        reference = [v for time in zip(*oracle["magnitude"]) for v in time]
        if (max(abs(a - b) for a, b in zip(samples, reference)) > 1e-5 * max(reference)
                or abs(peak_value - max(reference)) > 1e-5 * max(reference)):
            return "STC values differ from MNE-Python apply_inverse"
    if name == "mne_inverse_operator":
        # MNE-Python make_inverse_operator on this synthetic fixture. Average EEG reference removes one dimension.
        if (abs(result["largest_singular_value"] - 3.6623864) > 3.6623864e-5
                or abs(result["singular_energy"] - 17) > 1e-8
                or abs(result["depth_exponent"] - 0.8) > 1e-7 or abs(result["loose"] - 0.2) > 1e-7):
            return "inverse gain spectrum or priors differ from the MNE-Python reference"
    if name == "mne_map_data":
        # MNE-Python apply_inverse(pick_ori="vector") followed by apply_forward. The evoked is
        # deliberately in reverse sensor order, sampled at 200 Hz, while the target is at 600.615 Hz.
        oracle = json.loads((forward.parents[1] / "test_tool_inverse_estimates/data/point.json").read_text())
        data = output.read_bytes()
        pos, channels, scales, epoch, sfreq, tmin = 0, [], [], [], None, None
        while pos + 16 <= len(data):
            kind, dtype, size, jump = struct.unpack_from(">4i", data, pos)
            pos += 16
            if size < 0 or pos + size > len(data):
                return "invalid FIFF evoked tag length"
            if kind == 201:
                sfreq = struct.unpack_from(">f", data, pos)[0]
            elif kind == 229:
                tmin = struct.unpack_from(">f", data, pos)[0]
            elif kind == 203:
                channels.append(data[pos + 80:pos + 96].split(b"\0")[0].decode("ascii"))
                # The evoked writer divides by FIFF_CH_INFO.cal, following MNE-Python. Range is a raw scale.
                scales.append(struct.unpack_from(">f", data, pos + 16)[0])
            elif kind == 302:
                if dtype != 0x40000004 or struct.unpack_from(">3i", data, pos + size - 12) != (6, 18, 2):
                    return "expected an 18 x 6 float FIFF epoch"
                epoch = struct.unpack_from(">108f", data, pos)
            if jump < 0:
                break
            pos += size
        if sfreq != 200 or tmin is None or abs(tmin + 0.01) > 1e-8 or channels != oracle["channels"] or not epoch:
            return "the mapped FIFF file must retain source timing and use the forward channel order"
        for row, expected_row in enumerate(oracle["mapped"]):
            error = max(abs(epoch[6 * row + t] * scales[row] - expected_row[t]) for t in range(6))
            if error > 1e-5 * max(map(abs, expected_row)):
                return f"mapped sensor {channels[row]} differs from MNE-Python"
    if name == "mne_volume_data2mri":
        if abs(result["time_s"] + 0.096) > 1e-8 or any(
                abs(c - d) > 1e-8 for c, d in zip(result["peak_position_m"], (0.025, -0.05, -0.025))):
            return "volume peak differs from the MNE-Python source space"
        data = gzip.decompress(output.read_bytes())
        if struct.unpack_from(">7ih", data) != (1, 7, 9, 8, 1, 3, 0, 1):
            return "expected a single floating-point volume with valid RAS geometry"
        # MNE-Python mri_ras_t @ src_mri_t maps grid coordinates to scanner RAS.
        # The MGH centre is at voxel [3.5, 4.5, 4.0]. Spacing and centre are stored in mm.
        geometry = struct.unpack_from(">15f", data, 30)
        oracle = (25, 25, 25, 1, 0, 0, 0, 1, 0, 0, 0, 1, 7.226377, 21.53908369, 22.71203686)
        if any(abs(a - b) > 1e-5 for a, b in zip(geometry, oracle)):
            return "voxel sizes, direction cosines or scanner RAS centre differ from the FIFF transforms"
        values = [0.0] * 504
        values[79], values[81] = -2.5, 3.25
        if data[284:284 + 504 * 4] != struct.pack(">504f", *values):
            return "volume values were written to the wrong grid vertices"
    if name == "mne_smooth":
        # NiBabel mesh connectivity. Every neighbour of these two isolated inputs has degree six.
        oracle = {i: [1, -2] for i in [162, 164, 192, 218, 244]}
        oracle.update({i: [-0.5, 1.5] for i in [356, 357, 359, 360, 361, 363]})
        rows = [line.split() for line in output.read_text().splitlines() if not line.startswith("#")]
        if len(rows) != len(oracle) or {int(r[0]): list(map(float, r[1:])) for r in rows} != oracle:
            return "smoothing did not preserve the expected vertex, sign or time column"
    if name in {"mne_render", "mne_screenshot_regression"}:
        png = output.read_bytes()
        if png[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack_from(">2I", png, 16) != (320, 240):
            return "the rendered PNG has unexpected bounds"
    if name == "mne_render":
        if abs(result["time_s"] + 0.096) > 1e-8 or any(
                abs(c - d) > 1e-8 for c, d in zip(result["peak_position_m"], (-0.065, 0, 0))):
            return "the rendered source peak has the wrong time or MRI position"
    if name == "mne_screenshot_regression" and not 0 <= result["rmse"] <= 0.02:
        return "the software screenshot differs from the reference"
    if name == "mne_make_scalp_surfaces":
        if [(f["requested"], f["vertices"], f["triangles"]) for f in result["files"]] != [(320, 320, 636), (642, 642, 1280)]:
            return "the decimated and original scalp meshes do not have the expected closed-sphere counts"
    if name == "mne_simu":
        if any(abs(a - b) > 1e-8 for a, b in zip(result["position_m"], (-0.02, -0.02, 0.08))):
            return "simulation source position differs from the forward model"
        # FIFF_DATA_BUFFER, single-precision SI samples, time-major. Verify the realized SNR independently.
        buf, pos, samples = output.read_bytes(), 0, []
        while pos + 16 <= len(buf):
            kind, dtype, size, next_tag = struct.unpack_from(">4i", buf, pos)
            if size < 0 or pos + 16 + size > len(buf):
                return "invalid FIFF simulation tag length"
            if kind == 300:
                if dtype != 4 or size % 4:
                    return "expected floating-point simulation data"
                samples.extend(struct.unpack_from(f">{size // 4}f", buf, pos + 16))
            if next_tag == -1:
                break
            pos += 16 + size
        if len(samples) != 18 * 60:
            return "wrong simulated data dimensions"
        # MNE-Python fwd_a['sol']['data'][:, 3 * 5 + 2] in SI units per A m.
        gain = [-1.71364081325e-5, 2.50889092968e-6, 6.50889660392e-7, 3.75191075364e-6, 1.58026268764e-5,
                1.06128743482e-6, -1.69964209817e-6, 5.25751693203e-6, 3.76079981379e-7, 1.57984391080e-6,
                2.39225082623e-5, -2.31827452808e-5, 17.7564735413, 48.9164810181, 68.4078216553,
                83.0273208618, 75.0622024536, 59.7222290039]
        for rows in ([0, 1, 3, 4, 6, 7, 10, 11], [2, 5, 8, 9], range(12, 18)):
            power = noise = 0.0
            for t in range(60):
                for i in rows:
                    signal = gain[i] * 1e-9 * math.sin(2 * math.pi * 10 * t / result["sfreq_hz"])
                    power += signal**2
                    noise += (samples[18*t+i] - signal)**2
            if not math.isfinite(noise) or noise <= 0 or abs(10 * math.log10(power / noise) - 20) > 1e-5:
                return "realized per-modality SNR differs from 20 dB for a 1 nAm source"
    if name == "mne_sensitivity_map":
        # Leading singular value of each three-column gain block from mne.read_forward_solution, gradiometers only.
        reference = [0.131588620, 0.255079075, 0.673241433, 0.470744926, 0.261121246, 1, 0.610321585, 0.694050079]
        rows = [line.split() for line in output.read_text().splitlines() if not line.startswith("#")]
        if len(rows) != len(reference) or any(int(i) != k or abs(float(v) - reference[k]) > 1e-7
                                              for k, (i, v) in enumerate(rows)):
            return "sensitivity map differs from the gradiometer singular values"
        if any(abs(a - b) > 1e-8 for a, b in zip(result["peak_position_m"], (-0.02, -0.02, 0.08))):
            return "peak position does not match the reference source in head coordinates"
    if name == "mne_make_uniform_stc":
        if output.read_bytes() != struct.pack(">ff10i8f", 0, 1000, 8, *range(8), 1, *([2.5]*8)):
            return "uniform estimate differs in source order, timing or values"
    if name in ("mne_average_estimates", "mne_process_stc"):
        source = (work / "first-lh.stc").read_bytes()
        scale = -0.5 if name == "mne_average_estimates" else -2
        samples = [scale*x for x in struct.unpack(">16f", source[32:])]
        binary = work / (result["file"] if name == "mne_average_estimates" else result["files"][0])
        if binary.read_bytes() != source[:32] + struct.pack(">16f", *samples):
            return "weighted or scaled estimate changed time, vertex IDs or sample values"
        if not math.isclose(result["tmin_s"], -0.1, rel_tol=1e-7) or not math.isclose(result["tstep_s"], 0.004, rel_tol=1e-7):
            return "source estimate timing in seconds differs from the MNE-Python input"
        if name == "mne_process_stc":
            rows = [list(map(float, row.split())) for row in output.read_text().splitlines()]
            if rows != [[v, t, samples[4*t+i]] for i, v in enumerate([3, 17, 42, 1000]) for t in range(4)]:
                return "ASCII vertex numbers, sample indices or data differ from the scaled source estimate"
    if name == "mne_add_patch_info":
        # mne.add_source_space_distances(tiny_oct_2, dist_limit=0.0), both hemispheres.
        if not math.isclose(result["max_distance_m"], 0.022859408, rel_tol=2e-7):
            return "longest geodesic distance to an active source differs from MNE-Python"
    if name == "mne_annot2labels":
        # Independently decode all 1,284 assignments and surface RAS coordinates from the original files.
        subject = forward.parents[1] / "test_tool_screenshot_regression/data/subjects/tiny"
        sizes = {"frontal": 179, "occipital": 143, "parietal": 162, "temporal": 158}
        if len(result["files"]) != 8:
            return "expected four parcels per hemisphere"
        for hemi in ("lh", "rh"):
            annot = (subject / f"label/{hemi}.aparc.annot").read_bytes()
            pairs = dict(struct.iter_unpack(">ii", annot[4:4+8*642]))
            geometry = (subject / f"surf/{hemi}.white").read_bytes().split(b"\n\n", 1)[1]
            seen = set()
            for parcel, count in sizes.items():
                label = f"{parcel}-{hemi}"
                record = next((f for f in result["files"] if f["name"] == label), None)
                if record is None or record["vertices"] != count:
                    return f"expected {count} vertices for {label}"
                rows = (work / record["file"]).read_text(encoding="utf-8").splitlines()
                if int(rows[1]) != count or len(rows) != count + 2:
                    return f"incorrect file length for {label}"
                for row in rows[2:]:
                    vertex, x, y, z, value = row.split()
                    v = int(vertex)
                    if v in seen or pairs[v] != record["label_id"] or float(value) != 0:
                        return f"wrong assignment or statistic for vertex {v} in {label}"
                    seen.add(v)
                    xyz = struct.unpack_from(">fff", geometry, 8 + 12*v)
                    if any(abs(float(a) - b) > 1e-5 for a, b in zip((x, y, z), xyz)):
                        return f"wrong surface RAS position in mm for vertex {v} in {label}"
    if name == "mne_convert_surface":
        if (result["min_m"] != [0, 0, 0]
                or not all(math.isclose(x, y, rel_tol=2e-7) for x, y in zip(result["max_m"], (0.01, 0.02, 0.03)))):
            return "incorrect surface bounds in meters"
        # Independently decode the FreeSurfer triangle format and verify every vertex and ordered face.
        data = output.read_bytes()
        header, _, payload = data.partition(b"\n\n")
        if not header.startswith(b"\xff\xff\xfe") or len(payload) != 104:
            return "invalid FreeSurfer triangle header or payload length"
        nv, nf, *mesh = struct.unpack(">2i12f12i", payload)
        vertices = (0, 0, 0, 10, 0, 0, 0, 20, 0, 0, 0, 30)
        if (nv, nf) != (4, 4) or not all(math.isclose(x, y, rel_tol=2e-7) for x, y in zip(mesh, vertices)):
            return "FreeSurfer vertex coordinates differ from the input in millimeters"
        if mesh[12:] != [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]:
            return "FreeSurfer vertex indices or triangle winding changed"
    if name in ("mne_convert_dig_data", "mne_ctf_dig2fiff"):
        oracle_path = forward.parents[1] / "test_tool_conversion_extended/data/conversion_oracle.json"
        oracle = json.loads(oracle_path.read_text(encoding="utf-8"))["ctf_dig"]
        points = output.read_text(encoding="utf-8").splitlines()
        if len(points) != len(oracle["head"]):
            return "incorrect number of digitization points"
        for row, kind, ident, xyz in zip(points, oracle["kinds"], oracle["idents"], oracle["head"]):
            category, point_id, *coords = row.split()
            if category != {1: "cardinal", 4: "extra"}[kind] or int(point_id) != ident:
                return "digitization kind or point identifier differs from MNE-Python"
            if len(coords) != 3 or any(not math.isclose(float(x), y * 1000, rel_tol=0, abs_tol=0.051)
                                       for x, y in zip(coords, xyz)):
                return "hpts coordinates differ from the Neuromag head frame in mm"
    if name == "mne_mna_bids_converter":
        project = json.loads(output.read_text(encoding="utf-8"))
        recording = project["subjects"][0]["sessions"][0]["recordings"][0]
        entry = recording["files"][0]
        rel = "sub-01/ses-01/eeg/head.hpts"
        if entry["path"] != rel or not entry["embedded"] or base64.b64decode(entry["data"], validate=True) != (
                work / "montage" / rel).read_bytes():
            return "project did not preserve the path and bytes of the head digitization"
    if name == "mne_raw_to_bids":
        base = "sub-01_task-oddball"
        dataset = work / "dataset"
        folder = dataset / "sub-01/eeg"
        source = forward.parents[1] / "test_io_raw_writer_python/data/mnecpp.edf"
        if output != folder / f"{base}_eeg.edf" or output.read_bytes() != source.read_bytes():
            return "incorrect BIDS path or modified EDF data"
        sidecar = json.loads((folder / f"{base}_eeg.json").read_text(encoding="utf-8"))
        if sidecar["PowerLineFrequency"] != 50 or sidecar["SamplingFrequency"] != 1000:
            return "BIDS sampling or line frequency differs from the recording or override"
        with (folder / f"{base}_events.tsv").open(encoding="utf-8-sig") as file:
            events = [(int(e["sample"]), float(e["onset"]), int(e["value"])) for e in csv.DictReader(file, delimiter="\t")]
        if events != [(250, .25, 1), (1250, 1.25, 2), (2250, 2.25, 1), (3250, 3.25, 2)]:
            return "BIDS trigger positions, onsets or codes differ from MNE-Python"
        with (folder / f"{base}_channels.tsv").open(encoding="utf-8-sig") as file:
            bads = [row["name"] for row in csv.DictReader(file, delimiter="\t") if row["status"] == "bad"]
        if bads != ["Fp1"]:
            return "incorrect BIDS bad-channel list"
        for path in ("dataset_description.json", "participants.tsv", "sub-01/sub-01_scans.tsv"):
            if not (dataset / path).is_file():
                return f"missing BIDS metadata: {path}"
    if name in ("mne_raw2mat", "mne_epochs2mat"):
        matrices = mat5_doubles(output)
        first = result["first_sample"] if name == "mne_raw2mat" else result["first_offset"]
        times = tuple((first + i) / 200 for i in range(5))
        if matrices["times"] != (1, 5, times) or matrices["sfreq"] != (1, 1, (200.0,)):
            return "incorrect MAT time origin, sample spacing or sampling frequency"
        rows, cols, data = matrices["data"]
        # mne.io.read_raw_fif("run1_raw.fif").get_data(start=58, stop=63), first_samp=50.
        eeg = [-1.4974978057580302e-6, 3.7220104331936454e-7, 1.1082045148214092e-6,
               1.5455826769539271e-6, -9.643762268751743e-7]
        if (rows, cols) != (5, 5) or data[4::5] != (0, 0, 1, 1, 1) or any(
                not math.isclose(x, y, rel_tol=1e-10) for x, y in zip(data[::5], eeg)):
            return "MAT channel order, calibrated EEG samples or trigger timing differ from MNE-Python"
    if name in ("mne_convert_ctf_markers", "mne_convert_lspcov"):
        oracle_path = forward.parents[1] / "test_tool_conversion_extended/data/conversion_oracle.json"
        oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
        if name == "mne_convert_ctf_markers":
            events = [[sample, 0, code] for sample, code in oracle["ctf_markers"]["events"]]
            if [list(map(int, row.split())) for row in output.read_text().splitlines()] != events:
                return "CTF event samples or codes differ from MNE-Python"
        else:
            matrix = [list(map(float, row.split())) for row in (work / result["files"][0]).read_text().splitlines()
                      if not row.startswith("#")]
            cov = oracle["lspcov"]["cov"]
            if len(matrix) != len(cov) or any(
                    len(row) != len(ref) or any(not math.isclose(x, y, rel_tol=1e-8) for x, y in zip(row, ref))
                    for row, ref in zip(matrix, cov)):
                return "LISP covariance differs from MNE-Python"
    if name == "mne_cov2proj":
        # Descending numpy.linalg.eigvalsh on the MNE-Python noise covariance.
        oracle = [4.384476741062258e-12, 4.189084052994179e-12]
        if len(result["eigenvalues"]) != len(oracle) or any(
                abs(x - y) > 1e-10 * y for x, y in zip(result["eigenvalues"], oracle)):
            return "projectors do not correspond to the leading covariance eigenvalues"
    if name == "mne_fit_sphere_to_surf":
        fit = [*result["center_m"], result["radius_m"]]
        for line in (forward / "sphere_fit_reference.txt").read_text(encoding="utf-8").splitlines()[1:]:
            if any(abs(x - float(y)) >= 2e-4 for x, y in zip(fit, line.split())):
                return "sphere center or radius differs from the reference by at least 0.2 mm"
    if name == "mne_make_sphere_bem":
        if any(abs(x - y) >= 1e-7 for x, y in zip(result["origin_m"], (0.01, 0.02, 0.03))):
            return "incorrect sphere origin in head coordinates (m)"
        shells = result["shells"]
        if [shell["id"] for shell in shells] != [1, 3, 4]:
            return "expected inner skull, outer skull and scalp in radius order"
        for shell, radius, sigma in zip(shells, (0.060, 0.075, 0.090), (0.3, 0.005, 0.4)):
            if abs(shell["radius_m"] - radius) >= 1e-7 or abs(shell["conductivity_s_per_m"] - sigma) >= 1e-7:
                return "incorrect shell radius or conductivity pairing"
    if name == "mne_morph_labels":
        reference = (forward / "morphed-lh.label").read_text(encoding="utf-8").splitlines()[2:]
        mapped = output.read_text(encoding="utf-8").splitlines()[2:]
        if len(mapped) != result["output_vertices"] or len(reference) != len(mapped):
            return "incorrect label size"
        for actual, oracle in zip(mapped, reference):
            a, b = actual.split(), oracle.split()
            if a[0] != b[0] or any(abs(float(a[i]) - float(b[i])) >= 1e-4 for i in range(1, 4)):
                return "wrong destination vertex or white-surface location in mm"
    return None


def reject_nonfinite(value: str) -> NoReturn:
    """Python accepts NaN and Infinity by default, but neither is a JSON number."""
    raise ValueError(f"{value} is not valid JSON")


def check_progress(stderr: str) -> None:
    """Check requested progress without treating ordinary diagnostic lines as events."""
    fractions = []
    for line in stderr.splitlines():
        if not line.lstrip().startswith("{"):
            continue
        event = json.loads(line, parse_constant=reject_nonfinite)
        if not isinstance(event, dict) or event.get("type") != "progress":
            raise ValueError("unexpected structured event on standard error")
        fraction = event.get("progress")
        if (type(fraction) not in (int, float) or not 0 <= fraction <= 1 or event.get("total") != 1
                or not isinstance(event.get("message"), str) or (fractions and fraction < fractions[-1])):
            raise ValueError("invalid or decreasing progress")
        fractions.append(fraction)
    if not fractions or fractions[0] != 0 or fractions[-1] != 1:
        raise ValueError(f"expected progress from 0 to 1, received {fractions[:8]}")


def check_usage_error(path: Path, work: Path) -> None:
    """A rejected option must not prompt, write a result or claim success."""
    run = subprocess.run([str(path.resolve()), "--json", "--mne-invalid-option"], cwd=work,
                         stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", timeout=TIMEOUT_S, check=False)
    if run.returncode <= 0 or run.stdout.strip():
        raise ValueError("invalid option must fail with empty stdout")
    error = json.loads(run.stderr, parse_constant=reject_nonfinite)
    if (not isinstance(error, dict) or error.get("type") != "error" or error.get("code") != "usage"
            or error.get("exit_code") != run.returncode or not isinstance(error.get("message"), str)
            or not error["message"].strip()):
        raise ValueError("expected a structured usage error with matching exit code")


def check_results(tools: StructuredTools, meta: Any) -> Dict[str, List[str]]:
    """Check both directions so losing --json and adding it without a case both fail."""
    failures: Dict[str, List[str]] = {}
    with tempfile.TemporaryDirectory(prefix="mne-cli-") as directory:
        work = Path(directory)
        cases = result_cases(work)
        for name in sorted(cases.keys() - tools.keys()):
            failures[name] = ["expected a tool with a structured result"]
        # The patch computation takes the source space produced by mne_make_source_space.
        for name, (path, schema) in sorted(tools.items(), key=lambda item: (item[0] == "mne_add_patch_info", item[0])):
            if name not in cases:
                failures[name] = ["add a --json invocation to result_cases()"]
                continue
            try:
                check_usage_error(path, work)
                run = subprocess.run([str(path.resolve()), "--json", "--progress", "json", *cases[name]],
                                     cwd=work, stdin=subprocess.DEVNULL, capture_output=True,
                                     encoding="utf-8", timeout=TIMEOUT_S, check=False)
                if run.returncode:
                    failures[name] = [f"--json exited with {run.returncode}: {run.stderr.strip()[-300:]}"]
                    continue
                check_progress(run.stderr)
                result = json.loads(run.stdout, parse_constant=reject_nonfinite)
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                failures[name] = [f"--json failed: {error}"]
                continue
            error = next(meta(schema).iter_errors(result), None)
            if error is not None:
                failures[name] = [f"result_schema mismatch at {error.json_path}: {error.message[:300]}"]
                continue
            try:
                issue = check_scientific_result(name, result, work)
                if issue:
                    failures[name] = [issue]
            except (OSError, ValueError, IndexError, KeyError, struct.error) as error:
                failures[name] = [f"cannot check result: {error}"]
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="Folder of the tools, e.g. out/Release/bin.")
    parser.add_argument("--version", help="The version every tool must report.")
    parser.add_argument("--list-json", action="store_true", help="List the tools that write a --json result.")
    parser.add_argument("--check-results", action="store_true", help="Run all structured tools and validate their results (requires jsonschema).")
    args = parser.parse_args()

    tools = tool_files(args.folder) if args.folder.is_dir() else []
    if not tools:
        print(f"error: {args.folder} holds no command-line tools", file=sys.stderr)
        return 2
    try:
        from jsonschema import Draft202012Validator as meta  # type: ignore[import-not-found]
    except ImportError:
        if args.check_results:
            parser.error("--check-results requires the jsonschema package")
        meta = None
        print("note: the jsonschema package is not installed; the meta-schema check is skipped", file=sys.stderr)

    failures: Dict[str, List[str]] = {}
    structured: StructuredTools = {}
    for path in tools:
        executable = path.stem if os.name == "nt" else path.name
        try:
            run = subprocess.run([str(path), "--describe-json"], capture_output=True, text=True, timeout=TIMEOUT_S, check=False)
        except (OSError, UnicodeError) as error:
            failures[executable] = [f"cannot read --describe-json: {error}"]
            continue
        except subprocess.TimeoutExpired:
            failures[executable] = [f"--describe-json did not finish within {TIMEOUT_S} s"]
            continue
        if run.returncode != 0:
            failures[executable] = [f"--describe-json exited with {run.returncode}: {run.stderr.strip()[:300]}"]
            continue
        try:
            description = json.loads(run.stdout)
        except json.JSONDecodeError as error:
            failures[executable] = [f"--describe-json printed no JSON: {error}"]
            continue
        problems = check_description(description, executable, args.version, meta)
        if problems:
            failures[executable] = problems
        elif args.check_results and not description["progress"]:
            failures[executable] = ["every CLI must support --progress json"]
        elif args.check_results and not description["json_result"]:
            failures[executable] = ["every CLI must provide --json and a result_schema"]
        elif description.get("json_result"):
            structured[executable] = (path, description["result_schema"])

    valid = len(tools) - len(failures)
    if args.check_results and not failures:
        failures.update(check_results(structured, meta))
        if not failures:
            print(f"Validated {len(structured)} --json results against their schemas, progress streams and usage errors")
    for executable, problems in sorted(failures.items()):
        print(f"{executable}:")
        for problem in problems:
            print(f"  {problem}")
    print(f"{valid} of {len(tools)} tools describe themselves validly; {len(structured)} write a --json result")
    if args.list_json:
        for executable in sorted(structured):
            print(f"  --json: {executable}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
