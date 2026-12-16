#!/usr/bin/env python3
"""N2 gate harness: eye-to-hand calibration on the simulated SO-101 cell.

Owner: evaluator. Builders may only run the smoke test:

    python eval/N2/evaluate.py --solver vrc.handeye:calibrate --mode smoke

Full gate (evaluator only, once per submission):

    python eval/N2/evaluate.py --solver vrc.handeye:calibrate --mode gate

Solver interface (specs/N2.md):

    calibrate(images: list[np.ndarray (960, 1280, 3) uint8 RGB],
              T_base_gripper: list[np.ndarray (4, 4)],   # FK of noisy joint readings
              K: np.ndarray (3, 3),
              board: dict) -> np.ndarray (4, 4)           # T_base_cam

The solver receives copies of exactly these four arguments. The true camera pose and board
mount stay inside the harness (eval/N2/scene.py, Trial). Errors are measured against the
scene's true T_base_cam. Base frame = the robot's base body; gripper frame = site gripperframe.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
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
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.N2 import scene as S  # noqa: E402

# ---- Gate thresholds: copied from specs/N2.md (provisional until CJ approves). ----
N_GATE = 20
N_POSES = 15
IMG_SIGMA = 2.0                 # grey levels
JOINT_SIGMA_DEG = 0.05          # per joint
FAIL_T_M = 10.0e-3              # a trial fails if translation error > 10 mm ...
FAIL_R_DEG = 1.0                # ... or rotation error > 1 deg, or an exception / invalid result
MAX_FAILURES = 1                # of N_GATE
MEDIAN_T_M = 2.0e-3
MEDIAN_R_DEG = 0.2
TABLE_P95_M = 3.0e-3
N_TABLE_POINTS = 50
MEDIAN_TIME_S = 5.0
CROSSCHECK_FACTOR = 1.5
REPRO_TOL_M = 1.0e-9
# smoke
N_SMOKE = 2
SMOKE_SEED = 20261217
SMOKE_T_M = 5.0e-3
SMOKE_R_DEG = 0.5
# stress set (reported, not gated)
N_STRESS_PER_KIND = 5
STRESS_KINDS = {
    #  kind                 make_trial kwargs
    "poses_5": dict(n_poses=5),
    "poses_8": dict(n_poses=8),
    "low_rotation_variety": dict(mode="low_variety"),
    "noise_3x": dict(img_sigma=3 * IMG_SIGMA, joint_sigma_deg=3 * JOINT_SIGMA_DEG),
    "partial_view_3_of_15": dict(n_partial=3),
}
RIGID_TOL = 1.0e-6              # result must be a proper rigid transform
REFERENCE_METHODS = {"tsai": "eval.N2.reference_opencv:calibrate_tsai",
                     "park": "eval.N2.reference_opencv:calibrate_park"}
ORACLE_NAME = "ORACLE (self-test only: returns the true T_base_cam)"


def load_solver(spec: str):
    sys.path.insert(0, str(REPO / "src"))
    mod_name, fn_name = spec.split(":")
    return getattr(importlib.import_module(mod_name), fn_name)


def make_caller(solver_spec: str | None, oracle: bool):
    """Returns f(trial) -> result. Only the self-test oracle sees the truth; --solver code gets the 4 inputs."""
    if oracle:  # ---- TEST-ONLY HOOK (--selftest-oracle). Not reachable through --solver. ----
        return lambda tr: tr.T_base_cam.copy()
    solve = load_solver(solver_spec)

    def call(tr):
        return solve([im.copy() for im in tr.images], [T.copy() for T in tr.T_base_gripper],
                     tr.K.copy(), dict(S.BOARD))
    return call


def score(tr, T_est) -> dict:
    """Errors of one result against the truth. Invalid results count as failed trials."""
    try:
        T = np.asarray(T_est, dtype=float)
    except Exception as exc:  # noqa: BLE001
        return {"failed": True, "reason": f"not an array: {exc}"[:200]}
    if T.shape != (4, 4):
        return {"failed": True, "reason": f"bad shape {T.shape}"}
    if not np.all(np.isfinite(T)):
        return {"failed": True, "reason": "non-finite values"}
    R = T[:3, :3]
    if (np.max(np.abs(T[3] - [0, 0, 0, 1])) > RIGID_TOL or np.max(np.abs(R.T @ R - np.eye(3))) > RIGID_TOL
            or np.linalg.det(R) <= 0):
        return {"failed": True, "reason": "not a proper rigid transform"}
    t_err = float(np.linalg.norm(T[:3, 3] - tr.T_base_cam[:3, 3]))
    r_err = S.rot_angle_deg(R, tr.T_base_cam[:3, :3])
    # table points: base -> camera with the truth, camera -> base with the estimate
    P = np.c_[tr.table_points, np.ones(len(tr.table_points))].T
    mapped = (T @ S.inv_T(tr.T_base_cam) @ P)[:3].T
    tab = np.linalg.norm(mapped - tr.table_points, axis=1)
    failed = t_err > FAIL_T_M or r_err > FAIL_R_DEG
    return {"failed": bool(failed), "reason": "error above 10 mm / 1 deg" if failed else "",
            "t_err_m": t_err, "r_err_deg": r_err, "table_err_m": tab}


def run_one(call, tr) -> dict:
    t0 = time.perf_counter()
    try:
        out = call(tr)
        elapsed = time.perf_counter() - t0
        res = score(tr, out)
    except Exception as exc:  # noqa: BLE001 - a crash is a failed trial
        elapsed = time.perf_counter() - t0
        res = {"failed": True, "reason": f"{type(exc).__name__}: {exc}"[:200]}
    res["time_s"] = elapsed
    return res


def row_of(tr, role: str, res: dict) -> dict:
    tilt = np.degrees(np.arccos(np.clip(-tr.T_base_cam[2, 2], -1, 1)))
    tab = res.get("table_err_m")
    return {"set": "main" if tr.kind == "main" else "stress", "kind": tr.kind, "trial": tr.index, "role": role,
            "n_images": len(tr.images), "cam_height_m": round(float(tr.T_base_cam[2, 3]), 4),
            "cam_tilt_deg": round(float(tilt), 2), "fovy_deg": round(tr.fovy_deg, 2),
            "min_pair_rot_deg": round(tr.min_pair_rot_deg, 2), "max_pair_rot_deg": round(tr.max_pair_rot_deg, 2),
            "failed": res["failed"], "reason": res.get("reason", ""),
            "t_err_mm": res["t_err_m"] * 1e3 if "t_err_m" in res else float("nan"),
            "r_err_deg": res.get("r_err_deg", float("nan")),
            "table_p95_mm": float(np.percentile(tab, 95)) * 1e3 if tab is not None else float("nan"),
            "table_max_mm": float(np.max(tab)) * 1e3 if tab is not None else float("nan"),
            "time_s": res["time_s"]}


def summarize(results: list[dict]) -> dict:
    ok = [r for r in results if not r["failed"]]
    t = np.array([r["t_err_m"] for r in ok]) if ok else np.array([np.nan])
    rr = np.array([r["r_err_deg"] for r in ok]) if ok else np.array([np.nan])
    tab = np.concatenate([r["table_err_m"] for r in ok]) if ok else np.array([np.nan])
    times = [r["time_s"] for r in results]
    return {"n_trials": len(results), "n_failed": len(results) - len(ok),
            "t_err_median_m": float(np.median(t)), "t_err_max_m": float(np.max(t)),
            "r_err_median_deg": float(np.median(rr)), "r_err_max_deg": float(np.max(rr)),
            "table_err_p95_m": float(np.percentile(tab, 95)), "table_err_max_m": float(np.max(tab)),
            "time_median_s": float(np.median(times)) if times else float("nan"),
            "failure_reasons": sorted({r["reason"] for r in results if r["failed"]})}


def trial_seq(seed: int, set_id: int, i: int):
    return [seed, set_id, i]


def main_trials(scene, seed: int, n: int, noise: bool = True):
    for i in range(n):
        kw = {} if noise else dict(img_sigma=0.0, joint_sigma_deg=0.0)
        yield S.make_trial(scene, trial_seq(seed, 0, i), "main", i, n_poses=N_POSES,
                           **({"img_sigma": IMG_SIGMA, "joint_sigma_deg": JOINT_SIGMA_DEG} | kw))


def stress_trials(scene, seed: int):
    for k, (kind, kw) in enumerate(STRESS_KINDS.items(), start=1):
        for i in range(N_STRESS_PER_KIND):
            args = {"n_poses": N_POSES, "img_sigma": IMG_SIGMA, "joint_sigma_deg": JOINT_SIGMA_DEG} | kw
            yield S.make_trial(scene, trial_seq(seed, k, i), kind, i, **args)


def fresh_process_run(args, seed: int) -> list:
    cmd = [sys.executable, __file__, "--mode", "_repro", "--seed", str(seed)]
    cmd += ["--selftest-oracle"] if args.selftest_oracle else ["--solver", args.solver]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, check=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def fmt_mm(x):
    return f"{x * 1e3:.3f} mm"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--solver", help="module:function, e.g. vrc.handeye:calibrate")
    g.add_argument("--selftest-oracle", action="store_true", help=argparse.SUPPRESS)  # evaluator self-test only
    ap.add_argument("--mode", choices=["smoke", "gate", "_repro"], required=True)
    ap.add_argument("--seed", type=int, default=None, help="gate only (self-tests); default is a fresh random seed")
    ap.add_argument("--out", default=str(REPO / "results/N2"), help="results folder (gate only)")
    args = ap.parse_args()
    call = make_caller(args.solver, args.selftest_oracle)
    solver_name = ORACLE_NAME if args.selftest_oracle else args.solver
    scene = S.Scene()

    if args.mode == "_repro":
        errs = []
        for tr in main_trials(scene, args.seed, N_GATE):
            r = run_one(call, tr)
            errs.append(r.get("t_err_m"))
        print(json.dumps(errs))
        return 0

    if args.mode == "smoke":
        ok_all = True
        for tr in main_trials(scene, SMOKE_SEED, N_SMOKE, noise=False):
            r = run_one(call, tr)
            ok = "t_err_m" in r and r["t_err_m"] <= SMOKE_T_M and r["r_err_deg"] <= SMOKE_R_DEG
            ok_all &= ok
            if "t_err_m" in r:
                print(f"trial {tr.index}: translation {fmt_mm(r['t_err_m'])}, rotation {r['r_err_deg']:.4f} deg, "
                      f"time {r['time_s']:.2f} s -> {'ok' if ok else 'not ok'}")
            else:
                print(f"trial {tr.index}: {r['reason']} -> not ok")
        print("SMOKE: OK" if ok_all else "SMOKE: NOT OK")
        return 0 if ok_all else 1

    # ---------------------------------------------------------------- full gate
    wall0 = time.perf_counter()
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little")
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_seed{seed}"
    out_dir = Path(args.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = {m: make_caller(spec, False) for m, spec in REFERENCE_METHODS.items()}

    rows, res_main, res_ref = [], [], {m: [] for m in refs}
    res_stress, res_ref_stress = {k: [] for k in STRESS_KINDS}, {m: {k: [] for k in STRESS_KINDS} for m in refs}
    for tr in main_trials(scene, seed, N_GATE):
        r = run_one(call, tr)
        res_main.append(r)
        rows.append(row_of(tr, "solver", r))
        for m, c in refs.items():
            rr = run_one(c, tr)
            res_ref[m].append(rr)
            rows.append(row_of(tr, f"reference_{m}", rr))
    for tr in stress_trials(scene, seed):
        r = run_one(call, tr)
        res_stress[tr.kind].append(r)
        rows.append(row_of(tr, "solver", r))
        for m, c in refs.items():
            rr = run_one(c, tr)
            res_ref_stress[m][tr.kind].append(rr)
            rows.append(row_of(tr, f"reference_{m}", rr))
    scene.close()

    s = summarize(res_main)
    ref_sum = {m: summarize(v) for m, v in res_ref.items()}
    best = min(ref_sum, key=lambda m: ref_sum[m]["t_err_median_m"])  # ground truth used, by the evaluator
    ref_med = ref_sum[best]["t_err_median_m"]

    repro = fresh_process_run(args, seed)
    first = [r.get("t_err_m") for r in res_main]
    diffs = []
    repro_ok = len(repro) == len(first)
    for a, b in zip(first, repro):
        if a is None or b is None:
            repro_ok &= a is None and b is None
        else:
            diffs.append(abs(a - b))
    repro_diff = max(diffs) if diffs else 0.0
    repro_ok &= repro_diff <= REPRO_TOL_M

    cross_limit = CROSSCHECK_FACTOR * ref_med
    checks = {
        "failures_le_1_of_20": (s["n_failed"] <= MAX_FAILURES,
                                f"{s['n_failed']} failed of {N_GATE}" + (f" ({'; '.join(s['failure_reasons'])})" if s["n_failed"] else "")),
        "translation_median_le_2mm": (s["t_err_median_m"] <= MEDIAN_T_M, fmt_mm(s["t_err_median_m"])),
        "rotation_median_le_0.2deg": (s["r_err_median_deg"] <= MEDIAN_R_DEG, f"{s['r_err_median_deg']:.4f} deg"),
        "table_point_p95_le_3mm": (s["table_err_p95_m"] <= TABLE_P95_M, fmt_mm(s["table_err_p95_m"])),
        "median_time_le_5s": (s["time_median_s"] <= MEDIAN_TIME_S, f"{s['time_median_s']:.3f} s"),
        "crosscheck_le_1.5x_reference": (s["t_err_median_m"] <= cross_limit,
                                         f"solver {fmt_mm(s['t_err_median_m'])} vs limit {fmt_mm(cross_limit)} "
                                         f"(reference = {best}, median {fmt_mm(ref_med)}, "
                                         f"failed {ref_sum[best]['n_failed']}/{N_GATE})"),
        "reproducible": (repro_ok, f"max difference {repro_diff:.2e} m across fresh processes"),
    }
    verdict = "PASS" if all(v[0] for v in checks.values()) else "FAIL"
    stress = {k: summarize(v) for k, v in res_stress.items()}
    ref_stress = {m: {k: summarize(v) for k, v in d.items()} for m, d in res_ref_stress.items()}
    wall = time.perf_counter() - wall0

    results = {
        "milestone": "N2", "run_id": run_id, "seed": seed, "solver": solver_name,
        "reference_methods": REFERENCE_METHODS, "reference_used_for_crosscheck": best,
        "verdict": verdict,
        "checks": {k: {"pass": bool(v[0]), "value": v[1]} for k, v in checks.items()},
        "main": s, "reference_main": ref_sum,
        "stress_reported_not_gated": stress, "reference_stress": ref_stress,
        "repro_max_diff_m": repro_diff, "gate_wall_time_s": wall,
        "versions": {"opencv": cv2.__version__, "mujoco": mujoco.__version__, "numpy": np.__version__,
                     "python": platform.python_version()},
        "machine": {"platform": platform.platform(), "processor": _cpu_name(), "cpus": os.cpu_count()},
        "setup": {"n_trials": N_GATE, "n_poses": N_POSES, "img_sigma": IMG_SIGMA, "joint_sigma_deg": JOINT_SIGMA_DEG,
                  "n_table_points": N_TABLE_POINTS, "image_size": [S.WIDTH, S.HEIGHT], "board": S.BOARD,
                  "gripper_frame": "site gripperframe", "base_frame": "body base"},
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    with open(out_dir / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [f"# N2 gate run {run_id}", "", f"**Verdict: {verdict}**", "",
             f"Solver `{solver_name}`, seed {seed}, OpenCV {cv2.__version__}, MuJoCo {mujoco.__version__}. "
             f"Gate wall time {wall:.0f} s.", "",
             "| Check | Result | Value |", "| --- | --- | --- |"]
    lines += [f"| {k} | {'PASS' if v[0] else 'FAIL'} | {v[1]} |" for k, v in checks.items()]
    lines += ["", "## Reference solvers on the same 20 trials", "",
              "| Method | Failed | Translation median | Rotation median | Table p95 | Median time |",
              "| --- | --- | --- | --- | --- | --- |"]
    for m, r in ref_sum.items():
        lines.append(f"| {m} | {r['n_failed']}/{r['n_trials']} | {fmt_mm(r['t_err_median_m'])} | "
                     f"{r['r_err_median_deg']:.4f} deg | {fmt_mm(r['table_err_p95_m'])} | {r['time_median_s']:.3f} s |")
    lines += ["", "## Stress set (reported, not gated)", "",
              f"{N_STRESS_PER_KIND} trials per condition. Solver first, then reference Tsai / Park.", "",
              "| Condition | Who | Failed | Translation median | Rotation median | Table p95 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for k in STRESS_KINDS:
        for who, r in [("solver", stress[k])] + [(m, ref_stress[m][k]) for m in ref_stress]:
            lines.append(f"| {k} | {who} | {r['n_failed']}/{r['n_trials']} | {fmt_mm(r['t_err_median_m'])} | "
                         f"{r['r_err_median_deg']:.4f} deg | {fmt_mm(r['table_err_p95_m'])} |")
    lines += ["", "Per-trial numbers: `trials.csv` (role `solver`, `reference_tsai`, `reference_park`)."]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {out_dir}")
    return 0 if verdict == "PASS" else 1


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


if __name__ == "__main__":
    sys.exit(main())
