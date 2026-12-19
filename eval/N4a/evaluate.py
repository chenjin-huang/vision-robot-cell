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
calibration images of that camera; its result is the T_base_cam given to locate. A found box's pose goes to the
N3 policy (pinned at its gate-pass commit) as T_base_object_est, and the trial is run and scored by eval/N3.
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

# ---- Gate thresholds: copied from specs/N4a.md (DRAFT, provisional until CJ approves). ----
N_BOX = 50
N_EMPTY = 10
MIN_FOUND = 48                  # of N_BOX return a pose
POS_MEDIAN_M = 0.003            # horizontal, found boxes
POS_P95_M = 0.008
YAW_MEDIAN_DEG = 2.0            # modulo pi
MAX_INVENTED = 0                # of N_EMPTY return a pose
MIN_PLACED = 45                 # of N_BOX, end to end
MAX_FALSE_DONE = 0              # N3 policy said "done" but the box was not placed
MEDIAN_TIME_S = 0.050           # locate wall time
CROSSCHECK_FACTOR = 1.5         # position median <= 1.5 x the reference's
REPRO_TOL = 1e-9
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


def yaw_err_deg(a, b):
    d = (a - b + np.pi / 2) % np.pi - np.pi / 2
    return float(np.degrees(d))


def score(tr, out, err) -> dict:
    r = {"returned": out is not None, "valid": False, "found": False, "pos_err_m": float("nan"),
         "yaw_err_deg": float("nan"), "z_err_m": float("nan"), "error": err, "T": None}
    if out is None:
        return r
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
        r["found"] = True
        r["pos_err_m"] = float(np.linalg.norm(out[:2, 3] - tr.tp.box_pos[:2]))
        r["yaw_err_deg"] = yaw_err_deg(yaw_of(R), tr.tp.box_yaw)
        r["z_err_m"] = float(out[2, 3] - tr.tp.box_pos[2])
    return r


def end_to_end(scn, policy, tr, r) -> dict:
    if not (tr.has_box and r["found"]):
        return {"ran": False, "placed": False, "status": "not_run", "false_done": False, "place_err_m": float("nan"),
                "collision": False, "t_end": float("nan"), "e2e_error": ""}
    tp = copy.copy(tr.tp)
    tp.T_est = r["T"].copy()
    d = E3.run(scn.s3, policy, tp)
    return {"ran": True, "placed": bool(d["placed"]), "status": d["status"], "false_done": bool(d["false_done"]),
            "place_err_m": float(d["place_err_m"]), "collision": bool(d["collision"]), "t_end": float(d["t_end"]),
            "e2e_error": d["error"]}


def new_policy(scn):
    return S.VRC.pickplace.PickPlacePolicy(scn.s3.compile(None))


def run_one(scn, fn, policy, tr, true_cam=False, e2e=True) -> dict:
    out, t, err = call_locate(fn, tr, true_cam)
    r = score(tr, out, err)
    r["time_s"] = t
    r.update(end_to_end(scn, policy, tr, r) if e2e else end_to_end(scn, policy, tr, {"found": False}))
    return r


def outcome(r) -> list:
    f = lambda x: None if not np.isfinite(x) else float(x)
    return [bool(r["returned"]), bool(r["found"]), f(r["pos_err_m"]), f(r["yaw_err_deg"]), bool(r["placed"]),
            r["status"], f(r["place_err_m"])]


# ---------------------------------------------------------------- reporting helpers
def trial_info(tr) -> dict:
    T = tr.T_base_cam
    tilt = float(np.degrees(np.arccos(np.clip(-T[2, 2], -1, 1))))
    top = S.box_corners(tr.tp)[1::2]   # z = +h corners
    uv, _ = S2.project(tr.K, T, top)
    hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)
    side = min(np.linalg.norm(hull[k] - hull[(k + 1) % len(hull)]) for k in range(len(hull)))
    return {"set": tr.kind if tr.kind in ("main", "empty", "smoke", "smoke_empty") else "stress",
            "kind": tr.kind, "trial": tr.index, "has_box": tr.has_box,
            "width_mm": round(tr.tp.size[0] * 1e3, 2), "length_mm": round(tr.tp.size[1] * 1e3, 2),
            "height_mm": round(tr.tp.size[2] * 1e3, 2), "box_x": round(float(tr.tp.box_pos[0]), 5),
            "box_y": round(float(tr.tp.box_pos[1]), 5), "box_yaw_deg": round(float(np.degrees(tr.tp.box_yaw)), 3),
            "colour_rgb": " ".join(f"{c:.3f}" for c in tr.colour), "light": tr.light["kind"],
            "light_zenith_deg": round(tr.light["zenith_deg"], 1), "light_brightness": round(tr.light["brightness"], 3),
            "cam_height_m": round(float(T[2, 3]), 4), "cam_tilt_deg": round(tilt, 2), "fovy_deg": round(tr.fovy_deg, 2),
            "box_top_min_side_px": round(float(side), 1), "corners_in_view": tr.corners_in_view,
            "camera_draws": tr.camera_draws, "cal_failures": tr.cal_failures,
            "cal_t_err_mm": round(tr.cal_t_err_m * 1e3, 4), "cal_r_err_deg": round(tr.cal_r_err_deg, 5),
            "cal_table_err_mm": round(tr.cal_table_err_m * 1e3, 4)}


def row_of(tr, role, camera, r, order="") -> dict:
    g = lambda x, k=1e3, n=4: round(x * k, n) if np.isfinite(x) else ""
    return {**trial_info(tr), "order": order, "role": role, "camera": camera,
            "returned": r["returned"], "valid": r["valid"], "found": r["found"],
            "pos_err_mm": g(r["pos_err_m"]), "yaw_err_deg": g(r["yaw_err_deg"], 1.0), "z_err_mm": g(r["z_err_m"]),
            "time_ms": round(r["time_s"] * 1e3, 3), "locate_error": r["error"],
            "e2e_ran": r["ran"], "placed": r["placed"], "status": r["status"], "false_done": r["false_done"],
            "place_err_mm": g(r["place_err_m"]), "collision": r["collision"], "e2e_error": r["e2e_error"]}


def summarize(rs: list[dict], box: bool = True) -> dict:
    found = [r for r in rs if r["found"]]
    pe = np.array([r["pos_err_m"] for r in found]) if found else np.array([np.nan])
    ye = np.abs(np.array([r["yaw_err_deg"] for r in found])) if found else np.array([np.nan])
    st = {}
    for r in rs:
        st[r["status"]] = st.get(r["status"], 0) + 1
    q = lambda a, p: float(np.percentile(a, p)) if np.all(np.isfinite(a)) else float("nan")
    return {"n": len(rs), "returned": sum(r["returned"] for r in rs), "found": len(found),
            "invalid": sum(r["returned"] and not r["valid"] for r in rs),
            "exceptions": sum(bool(r["error"]) and not r["error"].startswith("invalid") for r in rs),
            "pos_median_m": q(pe, 50), "pos_p95_m": q(pe, 95), "pos_max_m": float(np.max(pe)),
            "yaw_median_deg": q(ye, 50), "yaw_p95_deg": q(ye, 95), "yaw_max_deg": float(np.max(ye)),
            "n_yaw_over_10deg": int(np.sum(ye > 10)),
            "placed": sum(r["placed"] for r in rs), "e2e_ran": sum(r["ran"] for r in rs),
            "false_done": sum(r["false_done"] for r in rs), "collisions": sum(r["collision"] for r in rs),
            "status_counts": st, "time_median_s": float(np.median([r["time_s"] for r in rs])) if rs else float("nan")}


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
                ok = r["found"] and r["pos_err_m"] <= SMOKE_POS_M and abs(r["yaw_err_deg"]) <= SMOKE_YAW_DEG
                msg = (f"position error {fmm(r['pos_err_m'])}, yaw error {r['yaw_err_deg']:.2f} deg" if r["found"]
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
    cross_lim = CROSSCHECK_FACTOR * rm["pos_median_m"]
    e2e_fd = m["false_done"]
    checks = {
        "box_found_ge_48_of_50": (m["found"] >= MIN_FOUND,
                                  f"{m['found']} of {N_BOX} found ({m['invalid']} invalid returns, {m['exceptions']} exceptions)"),
        "position_median_le_3mm": (bool(m["pos_median_m"] <= POS_MEDIAN_M), f"{fmm(m['pos_median_m'])} (max {fmm(m['pos_max_m'])})"),
        "position_p95_le_8mm": (bool(m["pos_p95_m"] <= POS_P95_M), fmm(m["pos_p95_m"])),
        "yaw_median_le_2deg": (bool(m["yaw_median_deg"] <= YAW_MEDIAN_DEG),
                               f"{m['yaw_median_deg']:.2f} deg (p95 {m['yaw_p95_deg']:.2f}, {m['n_yaw_over_10deg']} over 10 deg)"),
        "no_invented_boxes_0_of_10": (e["returned"] <= MAX_INVENTED, f"{e['returned']} of {N_EMPTY} empty trials returned a pose"),
        "end_to_end_placed_ge_45_of_50": (m["placed"] >= MIN_PLACED,
                                          f"{m['placed']} of {N_BOX} placed ({m['e2e_ran']} N3 trials run)"),
        "honest_status_0_false_done": (e2e_fd <= MAX_FALSE_DONE, f"{e2e_fd} false done; statuses {m['status_counts']}"),
        "speed_median_le_50ms": (bool(t_med <= MEDIAN_TIME_S), f"{t_med * 1e3:.1f} ms (all 60 gated calls)"),
        "crosscheck_position_median_le_1.5x_reference": (bool(m["pos_median_m"] <= cross_lim),
                                                         f"{fmm(m['pos_median_m'])} vs limit {fmm(cross_lim)} "
                                                         f"(reference {fmm(rm['pos_median_m'])})"),
        "reproducible": (bool(repro_ok), f"max difference {diff:.2e}, {len(set(mism))} of 60 trials differ"),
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
        "summaries": {key(k): v for k, v in sm.items()},
        "calibration_box_trials": cal_sum, "locate_time_median_s": t_med,
        "stress_build_errors": stress_build_errors, "repro_max_diff": diff, "repro_mismatched": sorted(set(mism)), "gate_wall_time_s": wall,
        "pinned_code": {k: {"commit": c, "path": p, "blob": S.VRC.blob[k]} for k, (c, p) in S.PINNED.items()},
        "versions": {"mujoco": mujoco.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
                     "python": platform.python_version()},
        "machine": {"platform": platform.platform(), "processor": _cpu_name(), "cpus": os.cpu_count()},
        "setup": {"n_box": N_BOX, "n_empty": N_EMPTY, "img_sigma": S.IMG_SIGMA, "cal_images": S.N_CAL_IMAGES,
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
              "## All sets (stress rows are reported, not gated)", "",
              "| Set | Who | Camera | Found / returned | Pos median | Pos p95 | Yaw median | Placed | False done | Time median |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (who, cam, s), v in sm.items():
        lines.append(f"| {s} | {who} | {cam} | {v['found']}/{v['returned']} of {v['n']} | {fmm(v['pos_median_m'])} | "
                     f"{fmm(v['pos_p95_m'])} | {v['yaw_median_deg']:.2f} deg | {v['placed']}/{v['n']} | {v['false_done']} | "
                     f"{v['time_median_s'] * 1e3:.1f} ms |")
    lines += ["", "Per-trial numbers: `trials.csv` (role locate / reference, camera calibrated / true)."]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {out_dir}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
