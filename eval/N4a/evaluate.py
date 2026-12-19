#!/usr/bin/env python3
"""N4a gate harness: find the box with the camera, then pick and place it (specs/N4a.md).

Owner: evaluator. Builders may only run the smoke test:

    python eval/N4a/evaluate.py --locate vrc.locate:locate --mode smoke

Full gate (evaluator only, once per submission):

    python eval/N4a/evaluate.py --locate vrc.locate:locate --mode gate

Interface (specs/N4a.md):

    locate(image (960, 1280, 3) uint8 RGB, K (3, 3), T_base_cam (4, 4) from N2's calibrate,
           table_height float, object_size (3,)) -> (4, 4) float64 T_base_object_est | None

Each trial: N3 box and target (eval/N3/scene.make_trial), a new N2 camera pose (eval/N2/scene.sample_camera),
random box colour and lighting, arm parked. N2's calibrate (pinned at its gate-pass commit) runs on 15 N2
calibration images of that camera; its result is the T_base_cam given to locate. Every valid pose on a box trial (TP
or wrong pose) goes to the N3 policy (pinned at its gate-pass commit) as T_base_object_est, and the trial is run and scored by eval/N3.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import copy
import csv
import datetime as dt
import importlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval.N4a import scene as S  # noqa: E402  (loads the pinned N1/N2/N3 code first)
from eval.N3 import evaluate as E3  # noqa: E402

S2, S3 = S.S2, S.S3

# ---- Gate thresholds: copied from specs/N4a.md (APPROVED 2026-12-19, Decisions 4-11). ----
N_BOX = 50
N_EMPTY = 100
TP_POS_M = 0.010                # a returned pose within 0.010 m (horizontal, D13) and 10 deg (yaw, D12) is a TP
TP_YAW_DEG = 10.0
MAX_WRONG_POSE = 0              # of N_BOX: pose returned but outside the TP limits (highest priority)
MAX_INVENTED = 2                # of N_EMPTY: any non-None return
RESOLVABLE_PX = 20.0            # box resolvable if its top face is >= 20 px across at its narrowest (true pose)
MAX_MISSED_RESOLVABLE = 1       # resolvable box trials that are not TP and not a wrong pose (None or invalid)
POS_MEDIAN_M = 0.0015           # horizontal, TP trials
POS_P95_M = 0.004
YAW_MEDIAN_DEG = 2.0            # TP trials; yaw modulo pi, or pi/2 for near-square boxes (D12)
MIN_PLACED = 45                 # of N_BOX, end to end
MAX_COLLISION_TRIALS = 0        # D13: end-to-end trials with an arm collision (N3's definition, eval/N3/scene.run_trial)
MAX_LIMIT_VIOLATIONS = 0        # D13: targets outside the joint limits (N3's LIMIT_TOL 1e-6 rad) + invalid targets
YAW_SYM_SIDE_M = 0.004          # Decisions 12 and 14: |size_x - size_y| <= 4 mm -> yaw modulo 90 deg, else modulo 180 deg
MAX_FALSE_DONE_LOCATE = 0       # false "done" whose estimate was > 3 mm or > 6 deg off
ATTR_POS_M, ATTR_YAW_DEG = 0.003, 6.0
MEDIAN_TIME_S = 0.050           # locate wall time
REPRO_TOL = 1e-9
# reported only
SIZE_BINS_PX = [0, 15, 20, 25, 30, 40, np.inf]
NEAR_SQUARE_MM = 2.0            # |length - width| <= 2 mm is listed as near-square
# smoke
SMOKE_SEED = 20261219
N_SMOKE = 3
SMOKE_POS_M, SMOKE_YAW_DEG = 0.005, 5.0
SMOKE_BOX = dict(size=[0.0225, 0.0275, 0.0275], mass=0.030, friction=0.9)
# stress set (reported, not gated); plus "true_camera_pose" = the gated trials again with the true camera pose
N_STRESS_PER_KIND = 10
STRESS_KINDS = {
    "noise_3x": dict(img_sigma=3 * S.IMG_SIGMA),
    "dim_light": dict(light_kind="dim"),
    "harsh_light": dict(light_kind="harsh"),
    "colour_near_table": dict(colour_near=True),
    "partly_out_of_view": dict(view="partial"),
}
REFERENCE = "eval.N4a.reference_locate:locate"
RIGID_TOL = 1e-6


def load_fn(spec: str):
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def seq(seed, set_id, i):
    return [seed, set_id, i]


def gated_order(seed):
    items = [("main", i) for i in range(N_BOX)] + [("empty", j) for j in range(N_EMPTY)]
    perm = np.random.default_rng([seed, 99]).permutation(len(items))
    return [items[k] for k in perm]


def gated_trial(scn, seed, kind, i):
    if kind == "main":
        return S.make_trial(scn, seq(seed, 0, i), "main", i)
    return S.make_trial(scn, seq(seed, 1, i), "empty", i, has_box=False)


# ---------------------------------------------------------------- one locate call, scoring, end to end
def call_locate(fn, tr, true_cam=False):
    T_cam = tr.T_base_cam if true_cam else tr.T_base_cam_est
    args = (tr.image.copy(), tr.K.copy(), T_cam.copy(), float(S3.TABLE_TOP_Z), tr.object_size.copy())
    t0 = time.perf_counter()
    try:
        out, err = fn(*args), ""
    except Exception as exc:  # noqa: BLE001 - a crash is "no pose", reported
        out, err = None, f"{type(exc).__name__}: {exc}"[:200]
    return out, time.perf_counter() - t0, err


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def yaw_period(size) -> float:
    """Decisions 12 and 14: near-square boxes (|sx - sy| <= 4 mm, true object_size) repeat every 90 deg, others every 180 deg."""
    return np.pi / 2 if abs(float(size[0]) - float(size[1])) <= YAW_SYM_SIDE_M else np.pi


def yaw_err_deg(a, b, period=np.pi):
    d = (a - b + period / 2) % period - period / 2
    return float(np.degrees(d))


def _min_width(pts) -> float:
    """Minimum caliper width (px) of a 2-D point set: the narrowest it is across, over all directions."""
    hull = cv2.convexHull(np.asarray(pts, np.float32)).reshape(-1, 2).astype(float)
    if len(hull) < 3:
        return 0.0
    w = np.inf
    for k in range(len(hull)):
        a, b = hull[k], hull[(k + 1) % len(hull)]
        e = b - a
        n = np.linalg.norm(e)
        if n > 0:
            w = min(w, float(np.max(np.abs((hull - a) @ np.array([-e[1], e[0]]) / n))))
    return w


def image_size_px(tr) -> dict:
    """Box size in the image from the TRUE pose and camera (also for empty trials, where nothing is drawn)."""
    c = S.box_corners(tr.tp)
    uv_top, _ = S2.project(tr.K, tr.T_base_cam, c[1::2])   # z = +h corners
    uv_all, _ = S2.project(tr.K, tr.T_base_cam, c)
    hull = cv2.convexHull(uv_top.astype(np.float32)).reshape(-1, 2)
    side = min(np.linalg.norm(hull[k] - hull[(k + 1) % len(hull)]) for k in range(len(hull)))
    return {"top_narrowest_px": _min_width(uv_top), "top_min_side_px": float(side),
            "silhouette_narrowest_px": _min_width(uv_all)}


def score(tr, out, err) -> dict:
    sz = image_size_px(tr)
    r = {"returned": out is not None, "valid": False, "found": False, "cls": "FN" if tr.has_box else "TN",
         "pos_err_m": float("nan"), "yaw_err_deg": float("nan"),
         "z_err_m": float("nan"), "error": err, "T": None, "narrow_px": sz["top_narrowest_px"],
         "resolvable": bool(tr.has_box and sz["top_narrowest_px"] >= RESOLVABLE_PX)}
    if out is None:
        return r
    if not tr.has_box:
        r["cls"] = "invented"   # any non-None return on an empty table, valid or not
    else:
        r["cls"] = "FN"         # invalid return on a box trial: no usable pose (as before: not found)
    if not isinstance(out, np.ndarray) or out.shape != (4, 4) or out.dtype != np.float64:
        r["error"] = f"invalid: {type(out).__name__} {getattr(out, 'shape', '')} {getattr(out, 'dtype', '')}"[:200]
        return r
    R = out[:3, :3]
    if (not np.all(np.isfinite(out)) or np.max(np.abs(out[3] - [0, 0, 0, 1])) > RIGID_TOL
            or np.max(np.abs(R.T @ R - np.eye(3))) > RIGID_TOL or np.linalg.det(R) <= 0):
        r["error"] = "invalid: not a finite proper rigid transform"
        return r
    r["valid"], r["T"] = True, out.copy()
    if tr.has_box:
        r["pos_err_m"] = float(np.linalg.norm(out[:2, 3] - tr.tp.box_pos[:2]))
        r["yaw_err_deg"] = yaw_err_deg(yaw_of(R), tr.tp.box_yaw, yaw_period(tr.tp.size))
        r["z_err_m"] = float(out[2, 3] - tr.tp.box_pos[2])
        r["found"] = bool(r["pos_err_m"] <= TP_POS_M and abs(r["yaw_err_deg"]) <= TP_YAW_DEG)
        r["cls"] = "TP" if r["found"] else "wrong_pose"
    return r


def end_to_end(scn, policy, tr, r) -> dict:
    """Every valid pose on a box trial (TP or wrong pose) goes to the N3 policy: the robot would act on it."""
    if not (tr.has_box and r["valid"]):
        return {"ran": False, "placed": False, "status": "not_run", "false_done": False, "fd_locate": False,
                "fd_n3": False, "limit_bad": 0, "place_err_m": float("nan"),
                "collision": False, "t_end": float("nan"), "e2e_error": ""}
    tp = copy.copy(tr.tp)
    tp.T_est = r["T"].copy()
    d = E3.run(scn.s3, policy, tp)
    fd = bool(d["false_done"])
    outside = bool(r["pos_err_m"] > ATTR_POS_M or abs(r["yaw_err_deg"]) > ATTR_YAW_DEG)
    return {"ran": True, "placed": bool(d["placed"]), "status": d["status"], "false_done": fd,
            "fd_locate": fd and outside, "fd_n3": fd and not outside,
            "limit_bad": int(d.get("limit_violations", 0)) + int(d.get("invalid_targets", 0)),
            "place_err_m": float(d["place_err_m"]), "collision": bool(d["collision"]), "t_end": float(d["t_end"]),
            "e2e_error": d["error"]}


def new_policy(scn):
    return S.VRC.pickplace.PickPlacePolicy(scn.s3.compile(None))


def run_one(scn, fn, policy, tr, true_cam=False, e2e=True) -> dict:
    out, t, err = call_locate(fn, tr, true_cam)
    r = score(tr, out, err)
    r["time_s"] = t
    r["tag"], r["size_mm"] = f"{tr.kind}#{tr.index}", [round(float(x) * 1e3, 2) for x in tr.tp.size]
    r.update(end_to_end(scn, policy, tr, r) if e2e else end_to_end(scn, policy, tr, {"valid": False}))
    return r


def outcome(r) -> list:
    f = lambda x: None if not np.isfinite(x) else float(x)
    return [bool(r["returned"]), r["cls"], f(r["pos_err_m"]), f(r["yaw_err_deg"]), bool(r["placed"]),
            bool(r["collision"]), int(r["limit_bad"]),
            r["status"], f(r["place_err_m"])]


# ---------------------------------------------------------------- reporting helpers
def trial_info(tr) -> dict:
    T = tr.T_base_cam
    tilt = float(np.degrees(np.arccos(np.clip(-T[2, 2], -1, 1))))
    sz = image_size_px(tr)
    return {"set": tr.kind if tr.kind in ("main", "empty", "smoke", "smoke_empty") else "stress",
            "kind": tr.kind, "trial": tr.index, "has_box": tr.has_box,
            "width_mm": round(tr.tp.size[0] * 1e3, 2), "length_mm": round(tr.tp.size[1] * 1e3, 2),
            "height_mm": round(tr.tp.size[2] * 1e3, 2), "box_x": round(float(tr.tp.box_pos[0]), 5),
            "box_y": round(float(tr.tp.box_pos[1]), 5), "box_yaw_deg": round(float(np.degrees(tr.tp.box_yaw)), 3),
            "colour_rgb": " ".join(f"{c:.3f}" for c in tr.colour), "light": tr.light["kind"],
            "light_zenith_deg": round(tr.light["zenith_deg"], 1), "light_brightness": round(tr.light["brightness"], 3),
            "cam_height_m": round(float(T[2, 3]), 4), "cam_tilt_deg": round(tilt, 2), "fovy_deg": round(tr.fovy_deg, 2),
            "top_narrowest_px": round(sz["top_narrowest_px"], 2), "top_min_side_px": round(sz["top_min_side_px"], 2),
            "silhouette_narrowest_px": round(sz["silhouette_narrowest_px"], 2), "corners_in_view": tr.corners_in_view,
            "camera_draws": tr.camera_draws, "cal_failures": tr.cal_failures,
            "cal_t_err_mm": round(tr.cal_t_err_m * 1e3, 4), "cal_r_err_deg": round(tr.cal_r_err_deg, 5),
            "cal_table_err_mm": round(tr.cal_table_err_m * 1e3, 4)}


def row_of(tr, role, camera, r, order="") -> dict:
    g = lambda x, k=1e3, n=4: round(x * k, n) if np.isfinite(x) else ""
    return {**trial_info(tr), "order": order, "role": role, "camera": camera,
            "returned": r["returned"], "valid": r["valid"], "cls": r["cls"], "resolvable": r["resolvable"],
            "pos_err_mm": g(r["pos_err_m"]), "yaw_err_deg": g(r["yaw_err_deg"], 1.0), "z_err_mm": g(r["z_err_m"]),
            "time_ms": round(r["time_s"] * 1e3, 3), "locate_error": r["error"],
            "e2e_ran": r["ran"], "placed": r["placed"], "status": r["status"], "false_done": r["false_done"],
            "false_done_locate": r["fd_locate"], "false_done_n3": r["fd_n3"], "place_err_mm": g(r["place_err_m"]), "collision": r["collision"], "limit_bad": r["limit_bad"], "e2e_error": r["e2e_error"]}


def summarize(rs: list[dict]) -> dict:
    tp = [r for r in rs if r["cls"] == "TP"]
    pe = np.array([r["pos_err_m"] for r in tp]) if tp else np.array([np.nan])
    ye = np.abs(np.array([r["yaw_err_deg"] for r in tp])) if tp else np.array([np.nan])
    c = {k: sum(r["cls"] == k for r in rs) for k in ("TP", "wrong_pose", "FN", "TN", "invented")}
    st = {}
    for r in rs:
        st[r["status"]] = st.get(r["status"], 0) + 1
    q = lambda a, p: float(np.percentile(a, p)) if np.all(np.isfinite(a)) else float("nan")
    n_box = c["TP"] + c["wrong_pose"] + c["FN"]
    posed = c["TP"] + c["wrong_pose"] + c["invented"]
    return {"n": len(rs), "n_box": n_box, "returned": sum(r["returned"] for r in rs), **c,
            "found": c["TP"], "resolvable": sum(r["resolvable"] for r in rs),
            "missed_resolvable": sum(r["resolvable"] and r["cls"] == "FN" for r in rs),
            "invalid": sum(r["returned"] and not r["valid"] for r in rs),
            "exceptions": sum(bool(r["error"]) and not r["error"].startswith("invalid") for r in rs),
            "recall": c["TP"] / n_box if n_box else float("nan"),
            "precision": c["TP"] / posed if posed else float("nan"),
            "pos_median_m": q(pe, 50), "pos_p95_m": q(pe, 95), "pos_max_m": float(np.max(pe)),
            "yaw_median_deg": q(ye, 50), "yaw_p95_deg": q(ye, 95), "yaw_max_deg": float(np.max(ye)),
            "placed": sum(r["placed"] for r in rs), "e2e_ran": sum(r["ran"] for r in rs),
            "false_done": sum(r["false_done"] for r in rs), "false_done_locate": sum(r["fd_locate"] for r in rs),
            "false_done_n3": sum(r["fd_n3"] for r in rs), "collisions": sum(r["collision"] for r in rs),
            "limit_bad": sum(r["limit_bad"] for r in rs),
            "status_counts": st, "time_median_s": float(np.median([r["time_s"] for r in rs])) if rs else float("nan")}


def recall_by_size(rs: list[dict]) -> list[dict]:
    out = []
    for lo, hi in zip(SIZE_BINS_PX[:-1], SIZE_BINS_PX[1:]):
        b = [r for r in rs if lo <= r["narrow_px"] < hi]
        out.append({"bin_px": f"{lo:g}-{hi:g}", "n": len(b), "TP": sum(r["cls"] == "TP" for r in b),
                    "wrong_pose": sum(r["cls"] == "wrong_pose" for r in b), "FN": sum(r["cls"] == "FN" for r in b)})
    return out


def fmm(x):
    return f"{x * 1e3:.2f} mm" if np.isfinite(x) else "n/a"


def fresh_process_run(args, seed) -> list:
    cmd = [sys.executable, __file__, "--mode", "_repro", "--seed", str(seed), "--locate", args.locate]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, check=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locate", required=True, help="module:function, e.g. vrc.locate:locate")
    ap.add_argument("--mode", choices=["smoke", "gate", "_repro"], required=True)
    ap.add_argument("--seed", type=int, default=None, help="self-tests only; the gate draws a fresh seed")
    ap.add_argument("--out", default=str(REPO / "results/N4a"), help="results folder (gate only)")
    args = ap.parse_args()
    fn = load_fn(args.locate)
    scn = S.Scene()

    if args.mode == "_repro":
        pol = new_policy(scn)
        out = [outcome(run_one(scn, fn, pol, gated_trial(scn, args.seed, k, i))) for k, i in gated_order(args.seed)]
        print(json.dumps(out))
        return 0

    if args.mode == "smoke":
        ok_all = True
        for i in range(N_SMOKE + 1):
            empty = i == N_SMOKE
            tr = S.make_trial(scn, seq(SMOKE_SEED, 0, i), "smoke_empty" if empty else "smoke", i, has_box=not empty,
                              calibrate=False, img_sigma=0.0, smoke_box=SMOKE_BOX)
            out, t, err = call_locate(fn, tr)
            r = score(tr, out, err)
            if empty:
                ok = not r["returned"]
                msg = "returned None" if ok else "returned a pose (should be None)"
            else:
                ok = r["valid"] and r["pos_err_m"] <= SMOKE_POS_M and abs(r["yaw_err_deg"]) <= SMOKE_YAW_DEG
                msg = (f"position error {fmm(r['pos_err_m'])}, yaw error {r['yaw_err_deg']:.2f} deg" if r["valid"]
                       else "no valid pose returned")
            if r["error"]:
                msg += f" ({r['error']})"
            ok_all &= ok
            print(f"trial {i} ({'no box' if empty else 'box'}): {msg}, {t * 1e3:.1f} ms -> {'ok' if ok else 'not ok'}")
        print("SMOKE: OK" if ok_all else "SMOKE: NOT OK")
        return 0 if ok_all else 1

    # ---------------------------------------------------------------- full gate
    wall0 = time.perf_counter()
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little")
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_seed{seed}"
    out_dir = Path(args.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_fn = load_fn(REFERENCE)
    pol = new_policy(scn)
    rows = []
    R = {(who, cam, s): [] for who in ("locate", "reference") for cam in ("calibrated", "true")
         for s in ("main", "empty", *STRESS_KINDS)}
    cal = []
    for n, (kind, i) in enumerate(gated_order(seed)):
        tr = gated_trial(scn, seed, kind, i)
        cal.append((tr.has_box, tr.cal_t_err_m, tr.cal_r_err_deg, tr.cal_table_err_m, tr.camera_draws, tr.cal_failures))
        for who, f in (("locate", fn), ("reference", ref_fn)):
            for cam in ("calibrated", "true"):
                r = run_one(scn, f, pol, tr, true_cam=cam == "true")
                R[(who, cam, kind)].append(r)
                rows.append(row_of(tr, who, cam, r, n))
    stress_build_errors = []
    for k, (kind, kw) in enumerate(STRESS_KINDS.items(), start=2):
        for i in range(N_STRESS_PER_KIND):
            try:
                tr = S.make_trial(scn, seq(seed, k, i), kind, i, **kw)
            except RuntimeError as exc:   # stress trial could not be built: recorded, not hidden
                stress_build_errors.append(f"{kind}#{i}: {exc}")
                continue
            for who, f in (("locate", fn), ("reference", ref_fn)):
                r = run_one(scn, f, pol, tr)
                R[(who, "calibrated", kind)].append(r)
                rows.append(row_of(tr, who, "calibrated", r))

    sm = {key: summarize(v) for key, v in R.items() if v}
    m, e, rm = sm[("locate", "calibrated", "main")], sm[("locate", "calibrated", "empty")], sm[("reference", "calibrated", "main")]
    gated = R[("locate", "calibrated", "main")] + R[("locate", "calibrated", "empty")]
    t_med = float(np.median([r["time_s"] for r in gated]))
    # reproducibility: same seed, fresh process, gated trials in the same order
    first, k_main, k_empty = [], 0, 0
    for kind, i in gated_order(seed):
        lst = R[("locate", "calibrated", kind)]
        idx = k_main if kind == "main" else k_empty
        first.append(outcome(lst[idx]))
        if kind == "main":
            k_main += 1
        else:
            k_empty += 1
    repro = fresh_process_run(args, seed)
    mism, diff = [], 0.0
    for j, (a, b) in enumerate(zip(first, repro)):
        for x, y in zip(a, b):
            if isinstance(x, float) and isinstance(y, float):
                diff = max(diff, abs(x - y))
                if abs(x - y) > REPRO_TOL:
                    mism.append(j)
            elif x != y:
                mism.append(j)
    repro_ok = len(repro) == len(first) and not mism
    mb = R[("locate", "calibrated", "main")]
    ng = len(gated)
    checks = {
        "wrong_poses_0_of_50": (m["wrong_pose"] <= MAX_WRONG_POSE,
                                f"{m['wrong_pose']} of {N_BOX} box trials returned a pose > 10 mm or > 10 deg off"
                                + (" [" + "; ".join(f"{r['tag']} {r['size_mm'][0]}x{r['size_mm'][1]} mm: "
                                                    f"{r['pos_err_m'] * 1e3:.1f} mm, {r['yaw_err_deg']:.1f} deg, {r['status']}"
                                                    for r in mb if r["cls"] == "wrong_pose") + "]"
                                   if m["wrong_pose"] else "")),
        "invented_boxes_le_2_of_100": (e["invented"] <= MAX_INVENTED,
                                       f"{e['invented']} of {N_EMPTY} empty trials returned something ({e['invalid']} invalid)"),
        "missed_resolvable_le_1": (m["missed_resolvable"] <= MAX_MISSED_RESOLVABLE,
                                   f"{m['missed_resolvable']} of {m['resolvable']} resolvable (>= {RESOLVABLE_PX:g} px) boxes missed "
                                   f"({m['FN']} misses in all, {m['invalid']} invalid returns, {m['exceptions']} exceptions)"),
        "position_median_le_1.5mm": (bool(m["pos_median_m"] <= POS_MEDIAN_M),
                                     f"{fmm(m['pos_median_m'])} over {m['TP']} TP (max {fmm(m['pos_max_m'])})"),
        "position_p95_le_4mm": (bool(m["pos_p95_m"] <= POS_P95_M), fmm(m["pos_p95_m"])),
        "yaw_median_le_2deg": (bool(m["yaw_median_deg"] <= YAW_MEDIAN_DEG),
                               f"{m['yaw_median_deg']:.2f} deg (TP p95 {m['yaw_p95_deg']:.2f}, max {m['yaw_max_deg']:.2f})"),
        "end_to_end_placed_ge_45_of_50": (m["placed"] >= MIN_PLACED,
                                          f"{m['placed']} of {N_BOX} placed ({m['e2e_ran']} N3 trials run; None = not placed)"),
        "arm_collisions_0": (m["collisions"] <= MAX_COLLISION_TRIALS,
                             f"{m['collisions']} of {m['e2e_ran']} end-to-end trials with an arm collision"),
        "joint_limits_0": (m["limit_bad"] <= MAX_LIMIT_VIOLATIONS,
                           f"{m['limit_bad']} targets outside the limits or invalid over {m['e2e_ran']} end-to-end trials"),
        "honest_status_0_false_done_from_locate": (m["false_done_locate"] <= MAX_FALSE_DONE_LOCATE,
                                                   f"{m['false_done_locate']} attributable to locate, {m['false_done_n3']} N3 issue; "
                                                   f"statuses {m['status_counts']}"),
        "speed_median_le_50ms": (bool(t_med <= MEDIAN_TIME_S), f"{t_med * 1e3:.1f} ms (all {ng} gated calls)"),
        "reproducible": (bool(repro_ok), f"max difference {diff:.2e}, {len(set(mism))} of {ng} trials differ"),
    }
    reported = {
        "recall": m["recall"], "precision_all_150": (m["TP"] / (m["TP"] + m["wrong_pose"] + e["invented"])
                                                     if (m["TP"] + m["wrong_pose"] + e["invented"]) else float("nan")),
        "recall_by_size_top_narrowest_px": recall_by_size(mb),
        "false_done_n3_attributed": [{"trial": r["tag"], "pos_err_mm": round(r["pos_err_m"] * 1e3, 3),
                                      "yaw_err_deg": round(r["yaw_err_deg"], 3), "place_err_mm": round(r["place_err_m"] * 1e3, 1)}
                                     for r in mb if r["fd_n3"]],
        "near_square_le_2mm": [{"trial": r["tag"], "size_mm": r["size_mm"], "cls": r["cls"],
                                "yaw_err_deg": None if not np.isfinite(r["yaw_err_deg"]) else round(r["yaw_err_deg"], 2),
                                "placed": r["placed"], "status": r["status"]}
                               for r in mb if abs(r["size_mm"][0] - r["size_mm"][1]) <= NEAR_SQUARE_MM],
    }
    verdict = "PASS" if all(v[0] for v in checks.values()) else "FAIL"
    calb = np.array([c for c in cal if c[0]])
    cal_sum = {f"{name}_{stat}": float(fnc(calb[:, col])) for col, name in ((1, "t_err_m"), (2, "r_err_deg"), (3, "table_err_at_box_m"))
               for stat, fnc in (("median", np.median), ("p95", lambda a: np.percentile(a, 95)), ("max", np.max))}
    cal_sum["camera_draws_total"] = int(sum(c[4] for c in cal))
    cal_sum["calibration_failures_redrawn"] = int(sum(c[5] for c in cal))
    wall = time.perf_counter() - wall0
    key = lambda k: f"{k[0]}/{k[1]}/{k[2]}"
    results = {
        "milestone": "N4a", "run_id": run_id, "seed": seed, "locate": args.locate, "reference": REFERENCE,
        "verdict": verdict, "checks": {k: {"pass": bool(v[0]), "value": v[1]} for k, v in checks.items()},
        "reported_not_gated": reported,
        "summaries": {key(k): v for k, v in sm.items()},
        "calibration_box_trials": cal_sum, "locate_time_median_s": t_med,
        "stress_build_errors": stress_build_errors, "repro_max_diff": diff, "repro_mismatched": sorted(set(mism)), "gate_wall_time_s": wall,
        "pinned_code": {k: {"commit": c, "path": p, "blob": S.VRC.blob[k]} for k, (c, p) in S.PINNED.items()},
        "versions": {"mujoco": mujoco.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
                     "python": platform.python_version()},
        "machine": {"platform": platform.platform(), "processor": _cpu_name(), "cpus": os.cpu_count()},
        "setup": {"n_box": N_BOX, "n_empty": N_EMPTY, "tp_pos_m": TP_POS_M, "tp_yaw_deg": TP_YAW_DEG,
                  "resolvable_px": RESOLVABLE_PX, "yaw_sym_side_m": YAW_SYM_SIDE_M, "attr_pos_m": ATTR_POS_M, "attr_yaw_deg": ATTR_YAW_DEG, "img_sigma": S.IMG_SIGMA, "cal_images": S.N_CAL_IMAGES,
                  "cal_img_sigma": S.CAL_IMG_SIGMA, "cal_joint_sigma_deg": S.CAL_JOINT_SIGMA_DEG,
                  "park_q": S.PARK_Q.tolist(), "table_rgb": S.TABLE_RGB.tolist(),
                  "colour_min_dist": S.COLOUR_MIN_DIST, "chroma_min_dist": S.CHROMA_MIN_DIST,
                  "colour_near_range": S.COLOUR_NEAR_RANGE, "view_margin_px": S.VIEW_MARGIN_PX,
                  "n_stress_per_kind": N_STRESS_PER_KIND, "stress_kinds": {k: str(v) for k, v in STRESS_KINDS.items()}},
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    with open(out_dir / "trials.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [f"# N4a gate run {run_id}", "", f"**Verdict: {verdict}**", "",
             f"Locator `{args.locate}`, seed {seed}. Gate wall time {wall:.0f} s.", "",
             "| Check | Result | Value |", "| --- | --- | --- |"]
    lines += [f"| {k} | {'PASS' if v[0] else 'FAIL'} | {v[1]} |" for k, v in checks.items()]
    lines += ["", f"Calibration (N2 `calibrate`, pinned) on the 50 box trials: translation median {fmm(cal_sum['t_err_m_median'])} "
                  f"(p95 {fmm(cal_sum['t_err_m_p95'])}), rotation median {cal_sum['r_err_deg_median']:.3f} deg, "
                  f"table-plane error under the box median {fmm(cal_sum['table_err_at_box_m_median'])} "
                  f"(p95 {fmm(cal_sum['table_err_at_box_m_p95'])}, max {fmm(cal_sum['table_err_at_box_m_max'])}).", "",
              "## Reported, not gated (locator, calibrated camera, 50 box trials)", "",
              f"Recall {reported['recall']:.3f} (TP / 50); precision {reported['precision_all_150']:.3f} "
              "(TP / all poses returned on the 150 gated trials).", "",
              "Recall by box size (top face, narrowest across, px): "
              + "; ".join(f"{b['bin_px']}: {b['TP']}/{b['n']} TP, {b['wrong_pose']} wrong, {b['FN']} FN"
                          for b in reported["recall_by_size_top_narrowest_px"]), "",
              f"False 'done' attributed to N3 (estimate within 3 mm and 6 deg): {reported['false_done_n3_attributed'] or 'none'}", "",
              f"Near-square boxes (|length - width| <= {NEAR_SQUARE_MM:g} mm): {reported['near_square_le_2mm'] or 'none'}", "",
              "## All sets (stress rows are reported, not gated)", "",
              "| Set | Who | Camera | TP / wrong / FN | Invented / TN | Pos median (TP) | Pos p95 (TP) | Yaw median (TP) | Placed | False done (locate / N3) | Time median |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (who, cam, s), v in sm.items():
        lines.append(f"| {s} | {who} | {cam} | {v['TP']} / {v['wrong_pose']} / {v['FN']} | {v['invented']} / {v['TN']} | "
                     f"{fmm(v['pos_median_m'])} | {fmm(v['pos_p95_m'])} | {v['yaw_median_deg']:.2f} deg | {v['placed']}/{v['n_box']} | "
                     f"{v['false_done_locate']} / {v['false_done_n3']} | {v['time_median_s'] * 1e3:.1f} ms |")
    lines += ["", "Per-trial numbers: `trials.csv` (role locate / reference, camera calibrated / true)."]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {out_dir}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
