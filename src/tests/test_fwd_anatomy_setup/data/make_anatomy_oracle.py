#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Write the MNE-Python oracle of the anatomy step of the cookbook on the subject sample (test_fwd_anatomy_setup,
test_analyze_headless).

Source spaces: mne.setup_source_space("sample", spacing, add_dist="patch") for oct6 and ico4 - the sources of every
hemisphere (vertno), their triangulation (use_tris), the vertex normals, and the nearest source of every vertex with
its distance and the patches (nearest, nearest_dist, pinfo).

BEM: mne.make_bem_model("sample", ico=4, conductivity) with one layer (0.3) and three layers (0.3, 0.006, 0.3) and
mne.make_bem_solution(model) - the surfaces (id, sigma, np, ntri, positions, normals, triangles) and the solution
matrix: the Frobenius norm of every block of two surfaces, 256 entries at seeded random places and every 7th entry
of solution @ x with x[i] = cos(0.37 i).

Head: the dense head surface of mne.bem.make_scalp_surfaces (lh.seghead as a BEM surface, id 4, sigma 1, in m).

Arrays of integers are compared through the SHA-256 of their little-endian int32 bytes; floats through sums and
maxima. Run from this directory with the pinned reference environment (plus nibabel to read the FreeSurfer
surfaces) and the MNE sample data in resources/data/MNE-sample-data: python make_anatomy_oracle.py
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import mne
from mne.bem import _surfaces_to_bem
from mne.io.constants import FIFF

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "parity"))
from reference import require_reference  # noqa: E402

require_reference()
mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
SUBJECTS = Path(__file__).resolve().parents[4] / "resources" / "data" / "MNE-sample-data" / "subjects"


def number(v):
    return float(f"{float(v):.9g}")


def sha(values):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(values, dtype="<i4")).tobytes()).hexdigest()


def float_stats(values):
    a = np.asarray(values, dtype=np.float64)
    return {"sum": number(a.sum()), "abs_sum": number(np.abs(a).sum()), "max": number(a.max()), "min": number(a.min())}


def source_space(spacing):
    src = mne.setup_source_space("sample", spacing, add_dist="patch", subjects_dir=SUBJECTS)
    hemis = []
    for s in src:
        pinfo_sizes = [len(p) for p in s["pinfo"]]
        hemis.append(
            {
                "id": int(s["id"]),
                "np": int(s["np"]),
                "ntri": int(s["ntri"]),
                "nuse": int(s["nuse"]),
                "vertno": [int(v) for v in s["vertno"]],
                "nuse_tri": int(s["nuse_tri"]),
                "use_tris_sha256": sha(s["use_tris"]),
                "use_tris_head": s["use_tris"][:4].tolist(),
                "rr": float_stats(s["rr"]),
                "nn": float_stats(s["nn"]),
                "nn_used": float_stats(s["nn"][s["vertno"]]),
                "nearest_sha256": sha(s["nearest"]),
                "nearest_dist": float_stats(s["nearest_dist"]),
                "pinfo_count": len(s["pinfo"]),
                "pinfo_sizes_sha256": sha(pinfo_sizes),
                "pinfo_largest": int(max(pinfo_sizes)),
                "patch_inds_sha256": sha(s["patch_inds"]),
            }
        )
    return {"spacing": spacing, "hemispheres": hemis}


def surfaces(model):
    out = []
    for surf in model:
        out.append(
            {
                "id": int(surf["id"]),
                "sigma": number(surf["sigma"]),
                "np": int(surf["np"]),
                "ntri": int(surf["ntri"]),
                "coord_frame": int(surf["coord_frame"]),
                "rr": float_stats(surf["rr"]),
                "nn": float_stats(surf["nn"]),
                "tris_sha256": sha(surf["tris"]),
                "first_vertex": [number(v) for v in surf["rr"][0]],
            }
        )
    return out


def solution(bem):
    sol = np.asarray(bem["solution"], dtype=np.float64)
    nps = [s["np"] for s in bem["surfs"]]
    edges = np.r_[0, np.cumsum(nps)]
    blocks = [
        [number(np.linalg.norm(sol[edges[i] : edges[i + 1], edges[j] : edges[j + 1]])) for j in range(len(nps))]
        for i in range(len(nps))
    ]
    rng = np.random.RandomState(42)
    rows = rng.randint(0, sol.shape[0], 256)
    cols = rng.randint(0, sol.shape[1], 256)
    x = np.cos(0.37 * np.arange(sol.shape[1]))
    y = sol @ x
    return {
        "nsol": int(sol.shape[0]),
        "bem_method": int(bem["bem_method"]),
        "frobenius": number(np.linalg.norm(sol)),
        "blocks": blocks,
        "entries": [[int(r), int(c), number(sol[r, c])] for r, c in zip(rows, cols)],
        "product_step": 7,
        "product": [number(v) for v in y[::7]],
    }


def bem(conductivity):
    model = mne.make_bem_model("sample", ico=4, conductivity=conductivity, subjects_dir=SUBJECTS)
    sol = mne.make_bem_solution(model)
    # The normals of the solution's surfaces: make_bem_solution completes the surfaces of the model again
    return {"conductivity": list(conductivity), "ico": 4, "surfaces": surfaces(sol["surfs"]), "solution": solution(sol)}


def head():
    surf = _surfaces_to_bem([str(SUBJECTS / "sample" / "surf" / "lh.seghead")], [FIFF.FIFFV_BEM_SURF_ID_HEAD], [1])[0]
    return {
        "id": int(surf["id"]),
        "sigma": number(surf["sigma"]),
        "np": int(surf["np"]),
        "ntri": int(surf["ntri"]),
        "rr": float_stats(surf["rr"]),
        "tris_sha256": sha(surf["tris"]),
    }


oracle = {
    "mne_version": mne.__version__,
    "source_spaces": [source_space("oct6"), source_space("ico4")],
    "bem": [bem((0.3,)), bem((0.3, 0.006, 0.3))],
    "head": head(),
}
(HERE / "anatomy_oracle.json").write_text(json.dumps(oracle, indent=1) + "\n")
print("wrote", HERE / "anatomy_oracle.json")
