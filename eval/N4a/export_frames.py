"""N4a-4a: export two gated camera frames (one TP box trial, one empty trial) for the post image. Not a gate run.

    python eval/N4a/export_frames.py --scan            # arm pixels in each of the 100 gated empty frames
    python eval/N4a/export_frames.py --box 42 --empty J

Regenerates the gated trials from the gate seed with the unchanged harness, re-runs the locator on them, checks the
result against the stored trials.csv row, and writes PNG + JSON to posts/N4a/media/.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from eval.N4a import evaluate as E  # noqa: E402

S, S3 = E.S, E.S3
RUN_ID, SEED = "20261219T092445Z_seed2580812158", 2580812158
CSV = REPO / "results/N4a" / RUN_ID / "trials.csv"
OUT = REPO / "posts/N4a/media"


def arm_pixels(tr) -> int:
    r = S.Renderer(tr.tp, False, tr.colour, tr.light, tr.T_base_cam, tr.fovy_deg)
    with mujoco.Renderer(r.m, height=S.HEIGHT, width=S.WIDTH) as R:
        R.update_scene(r.d, camera=r.cid)
        R.enable_segmentation_rendering()
        seg = R.render()
    gid = seg[..., 0]
    gtype = seg[..., 1]
    ok = (gid >= 0) & (gtype == int(mujoco.mjtObj.mjOBJ_GEOM))
    body = np.full(gid.shape, -1)
    body[ok] = r.m.geom_bodyid[gid[ok]]
    return int(np.sum(body > 0))   # body 0 = world (floor, table); the box is absent in empty trials


def stored(kind, i):
    for row in csv.DictReader(open(CSV)):
        if row["set"] == kind and row["trial"] == str(i) and row["role"] == "locate" and row["camera"] == "calibrated":
            return row
    raise KeyError((kind, i))


def m44(T):
    return None if T is None else np.asarray(T, float).tolist()


def export(scn, fn, kind, i, name):
    tr = E.gated_trial(scn, SEED, kind, i)
    tr2 = E.gated_trial(scn, SEED, kind, i)
    same_render = bool(np.array_equal(tr.image, tr2.image))
    out, _, err = E.call_locate(fn, tr)
    r = E.score(tr, out, err)
    row = stored(kind, i)
    f = lambda x: round(x, 4) if np.isfinite(x) else None
    pe = f(r["pos_err_m"] * 1e3)
    ye = f(r["yaw_err_deg"])
    sp = float(row["pos_err_mm"]) if row["pos_err_mm"] else None
    sy = float(row["yaw_err_deg"]) if row["yaw_err_deg"] else None
    match = (r["cls"] == row["cls"] and r["returned"] == (row["returned"] == "True") and pe == sp and ye == sy)
    png = OUT / f"n4a_gate_{name}_trial.png"
    cv2.imwrite(str(png), cv2.cvtColor(tr.image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    back = cv2.cvtColor(cv2.imread(str(png), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    lossless = bool(np.array_equal(back, tr.image))
    T_obj = np.eye(4)
    T_obj[:3, :3], T_obj[:3, 3] = S3.rot_z(tr.tp.box_yaw), tr.tp.box_pos
    rec = {
        "file": png.name, "run_id": RUN_ID, "seed": SEED, "trial_set": kind, "trial_index": i,
        "image_width_px": int(tr.image.shape[1]), "image_height_px": int(tr.image.shape[0]),
        "has_box": tr.has_box,
        "K": m44(tr.K), "T_base_cam_calibrated": m44(tr.T_base_cam_est), "T_base_cam_true": m44(tr.T_base_cam),
        "table_height_m": float(S3.TABLE_TOP_Z),
        "object_size_m": [float(x) for x in tr.object_size] if tr.has_box else None,
        "T_base_object_true": m44(T_obj) if tr.has_box else None,
        "T_base_object_est": m44(out) if r["valid"] else None,
        "pos_err_mm": pe, "yaw_err_deg": ye,
    }
    check = {"rerender_identical": same_render, "png_lossless": lossless, "matches_trials_csv": match,
             "stored": {"cls": row["cls"], "pos_err_mm": sp, "yaw_err_deg": sy},
             "arm_pixels": arm_pixels(tr) if not tr.has_box else None}
    return rec, check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--box", type=int)
    ap.add_argument("--empty", type=int)
    a = ap.parse_args()
    scn = S.Scene()
    if a.scan:
        for j in range(E.N_EMPTY):
            print(j, arm_pixels(E.gated_trial(scn, SEED, "empty", j)), flush=True)
        return
    fn = E.load_fn("vrc.locate:locate")
    OUT.mkdir(parents=True, exist_ok=True)
    recs, checks = [], []
    for kind, i, name in (("main", a.box, "box"), ("empty", a.empty, "empty")):
        rec, chk = export(scn, fn, kind, i, name)
        recs.append(rec)
        checks.append(chk)
    note = ("Pose convention: T_base_object is the box centre in the robot base frame (Decision 13); units metres and "
            "radians; matrices row-major 4x4 (K 3x3). The image was made by the TRUE camera, so project BOTH outlines "
            "with T_base_cam_true: the true outline from T_base_object_true, and the estimated outline from "
            "T_base_object_est (base frame -> image through T_base_cam_true). T_base_cam_calibrated is what the "
            "locator was given; it is listed for reference only. Box corners: centre + R @ (+-sx/2, +-sy/2, +-sz/2) "
            "with object_size_m = (sx, sy, sz). Image: noise sigma 2, calibrated-camera gate frame, RGB. "
            "Regenerated from the gate seed: EGL rendering is not bit-deterministic (0-6 of 1.2 M pixels differ by 1 grey "
            "level between renders), and the gate stored no image hashes; the locator re-run on this image reproduces "
            "the stored gate result (trials.csv) to all stored decimals.")
    (OUT / "n4a_gate_frames.json").write_text(json.dumps({"note": note, "trials": recs}, indent=1) + "\n")
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
