#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Write the MNE-Python oracle of the coregistration step of the cookbook on the subject sample
(test_fwd_head_to_mri_fit, test_analyze_headless).

The digitization of sample_audvis_raw.fif is fitted to the scalp of the subject sample as the MNE-Python tutorial
"Using an automated approach to coregistration" does:

    coreg = mne.coreg.Coregistration(info, "sample", subjects_dir, fiducials="auto")
    coreg.fit_fiducials()
    coreg.fit_icp(n_iterations=20, nasion_weight=2.0)
    coreg.omit_head_shape_points(distance=5.0 / 1000)
    coreg.fit_icp(n_iterations=20, nasion_weight=2.0)

The subject has no bem/sample-fiducials.fif, so the MRI fiducials are estimated through fsaverage
(mne.coreg.get_mni_fiducials); its high-resolution scalp is surf/lh.seghead. After every stage the oracle holds the
head -> MRI transform, the fit parameters, the iterations the ICP took, the distances of the points to the scalp
(Coregistration.compute_dig_mri_distances, in its order: head shape points, LPA, nasion, RPA, EEG, HPI) with their
mean, median and maximum, the distances of the fiducials from the MRI fiducials and where the digitized fiducials
land in the MRI. It closes with the shipped sample_audvis_raw-trans.fif compared with the fit: the angle and the
translation between the two transforms and how far the points move from one to the other.

A second coregistration has the nasion picked on the scalp - the deepest point of the bridge of the nose: the
vertex of surf/lh.seghead within 1 mm of the midsagittal plane, 20 to 50 mm above the origin and in front of the
face, that lies farthest back - with the LPA and RPA estimated through fsaverage, the fiducials matched
(set_fid_match("matched")) and a nasion weight of 10 in both ICP fits; its final stage and its distance from the
shipped transform are kept too.

Run from this directory with the pinned reference environment (plus nibabel to read the FreeSurfer surfaces) and
the MNE sample data in resources/data/MNE-sample-data: python make_coreg_oracle.py
"""

import json
import sys
from pathlib import Path

import numpy as np

import mne
from mne._freesurfer import _estimate_talxfm_rigid
from mne.transforms import _angle_between_quats, apply_trans, rot_to_quat

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts" / "parity"))
from reference import require_reference  # noqa: E402

require_reference()
mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
SAMPLE = Path(__file__).resolve().parents[4] / "resources" / "data" / "MNE-sample-data"
SUBJECTS = SAMPLE / "subjects"


def number(v, digits=10):
    return float(f"{float(v):.{digits}g}")


def matrix(m):
    return [[number(v) for v in row] for row in np.asarray(m)]


def stats_mm(dist):
    d = np.asarray(dist) * 1000.0
    return {
        "n": int(d.size),
        "mean": number(d.mean()),
        "median": number(np.median(d)),
        "max": number(d.max()),
        "values": [number(v, 8) for v in d],
    }


def stage(coreg, iterations=None):
    head_mri_t = coreg.trans["trans"]
    landing = {}
    for name in ("lpa", "nasion", "rpa"):
        landing[name] = [number(v * 1000.0) for v in apply_trans(head_mri_t, coreg._dig_dict[name])[0]]
    out = {
        "head_mri_t": matrix(head_mri_t),
        "rotation_rad": [number(v) for v in coreg._rotation],
        "translation_m": [number(v) for v in coreg._translation],
        "distances_mm": stats_mm(coreg.compute_dig_mri_distances()),
        "fiducial_distances_mm": [number(v) for v in coreg._get_fiducials_distance()],
        "fiducials_in_mri_mm": landing,
    }
    if iterations is not None:
        out["iterations"] = int(iterations)
    return out


def fit_icp_weighted(coreg, nasion_weight):
    done = []
    coreg.fit_icp(n_iterations=20, nasion_weight=nasion_weight, callback=lambda i, n: done.append(i))
    return len(done)


def fit_icp(coreg):
    return fit_icp_weighted(coreg, 2.0)


info = mne.io.read_info(SAMPLE / "MEG" / "sample" / "sample_audvis_raw.fif")
coreg = mne.coreg.Coregistration(info, "sample", SUBJECTS, fiducials="auto")
dig = coreg._dig_dict
oracle = {
    "mne_version": mne.__version__,
    "subject": "sample",
    "measurement": "MEG/sample/sample_audvis_raw.fif",
    "scalp": "surf/lh.seghead",
    "scalp_vertices": int(len(coreg._bem_high_res["rr"])),
    "points": {
        "hsp": int(len(dig["hsp"])),
        "eeg": int(len(dig["dig_ch_pos_location"])),
        "hpi": int(len(dig["hpi"])),
    },
    "fiducials_estimated": not coreg._fid_accurate,
    "mri_fiducials_mm": {
        name: [number(v * 1000.0) for v in coreg.fiducials.dig[i]["r"]] for i, name in enumerate(("lpa", "nasion", "rpa"))
    },
    "stages": {},
}
# How far the MRI fiducials lie off the scalp, measured to the nearest scalp vertex as compute_dig_mri_distances does
mri_fid = np.array([coreg.fiducials.dig[i]["r"] for i in range(3)])
off = np.linalg.norm(coreg._processed_high_res_mri_points[coreg._nearest_calc.query(mri_fid)[1]] - mri_fid, axis=1) * 1000.0
oracle["mri_fiducials_off_scalp_mm"] = {name: number(off[i]) for i, name in enumerate(("lpa", "nasion", "rpa"))}
oracle["stages"]["start"] = stage(coreg)
coreg.fit_fiducials()
oracle["stages"]["fit_fiducials"] = stage(coreg)
oracle["stages"]["fit_icp"] = stage(coreg, fit_icp(coreg))
coreg.omit_head_shape_points(distance=5.0 / 1000)
omitted = np.flatnonzero(~coreg._extra_points_filter)
oracle["omit"] = {"distance_mm": 5.0, "omitted": int(omitted.size), "indices": [int(i) for i in omitted]}
oracle["stages"]["omit"] = stage(coreg)
oracle["stages"]["refit_icp"] = stage(coreg, fit_icp(coreg))

# The shipped transform against the fit: angle, translation and how far the points move
shipped = mne.read_trans(SAMPLE / "MEG" / "sample" / "sample_audvis_raw-trans.fif")["trans"]
fitted = coreg.trans["trans"]
angle = np.rad2deg(_angle_between_quats(rot_to_quat(fitted[:3, :3]), rot_to_quat(shipped[:3, :3])))
points = np.concatenate([dig["hsp"], dig["lpa"], dig["nasion"], dig["rpa"], dig["dig_ch_pos_location"], dig["hpi"]])
moved = np.linalg.norm(apply_trans(fitted, points) - apply_trans(shipped, points), axis=1) * 1000.0
# The distances of the points the fit kept with the shipped transform, measured as compute_dig_mri_distances does
kept = np.concatenate([coreg._filtered_extra_points, dig["lpa"], dig["nasion"], dig["rpa"], dig["dig_ch_pos_location"], dig["hpi"]])
in_mri = apply_trans(shipped, kept)
nearest = coreg._nearest_calc.query(in_mri)[1]
shipped_dist = np.linalg.norm(coreg._processed_high_res_mri_points[nearest] - in_mri, axis=1)
oracle["shipped"] = {
    "file": "MEG/sample/sample_audvis_raw-trans.fif",
    "head_mri_t": matrix(shipped),
    "angle_deg": number(angle),
    "translation_mm": number(np.linalg.norm(fitted[:3, 3] - shipped[:3, 3]) * 1000.0),
    "points_moved_mm": {"mean": number(moved.mean()), "max": number(moved.max())},
    "distances_mm": stats_mm(shipped_dist),
}
# The nasion picked on the scalp, the ear points estimated, the fiducials matched
rr = coreg._bem_high_res["rr"]
band = (np.abs(rr[:, 0]) < 0.001) & (rr[:, 2] > 0.02) & (rr[:, 2] < 0.05) & (rr[:, 1] > 0.05)
picked_nasion = rr[band][np.argmin(rr[band][:, 1])]
estimated = mne.coreg.get_mni_fiducials("sample", SUBJECTS)
picked = mne.coreg.Coregistration(info, "sample", SUBJECTS, fiducials=dict(lpa=estimated[0]["r"], nasion=picked_nasion, rpa=estimated[2]["r"]))
picked.set_fid_match("matched")
picked.fit_fiducials()
first = []
picked.fit_icp(n_iterations=20, nasion_weight=10.0, callback=lambda i, n: first.append(i))
picked.omit_head_shape_points(distance=5.0 / 1000)
oracle["picked_nasion"] = {
    "nasion_mm": [number(v * 1000.0) for v in picked_nasion],
    "match": "matched",
    "nasion_weight": 10.0,
    "first_iterations": len(first),
    "omitted": int(np.sum(~picked._extra_points_filter)),
    "final": stage(picked, fit_icp_weighted(picked, 10.0)),
}
pf = picked.trans["trans"]
moved = np.linalg.norm(apply_trans(pf, points) - apply_trans(shipped, points), axis=1) * 1000.0
oracle["picked_nasion"]["shipped"] = {
    "angle_deg": number(np.rad2deg(_angle_between_quats(rot_to_quat(pf[:3, :3]), rot_to_quat(shipped[:3, :3])))),
    "translation_mm": number(np.linalg.norm(pf[:3, 3] - shipped[:3, 3]) * 1000.0),
    "points_moved_mm": {"mean": number(moved.mean()), "max": number(moved.max())},
}
# The Talairach alignment mne.viz.Brain gives its views (align=True): mne.read_talxfm and the rigid part of it,
# with the direction its lateral view of the left hemisphere looks from and its view up, in MRI surface RAS
mri_mni_t = mne.read_talxfm("sample", SUBJECTS)["trans"]
rigid = _estimate_talxfm_rigid("sample", SUBJECTS)
oracle["talairach"] = {
    "mri_mni_t": matrix(mri_mni_t),
    "rigid": matrix(rigid),
    "lateral_lh_from": [number(v) for v in np.linalg.inv(rigid)[:3, :3] @ [-1.0, 0.0, 0.0]],
    "lateral_lh_up": [number(v) for v in np.linalg.inv(rigid)[:3, :3] @ [0.0, 0.0, 1.0]],
}
(HERE / "coreg_oracle.json").write_text(json.dumps(oracle, indent=1) + "\n")
print("wrote", HERE / "coreg_oracle.json")
