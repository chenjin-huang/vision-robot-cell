#!/usr/bin/env python3
"""N3 gate harness: pick and place in MuJoCo with the simulated SO-101 (specs/N3.md).

Owner: evaluator. Builders may only run the smoke test:

    python eval/N3/evaluate.py --policy vrc.pickplace:PickPlacePolicy --mode smoke

Full gate (evaluator only, once per submission):

    python eval/N3/evaluate.py --policy vrc.pickplace:PickPlacePolicy --mode gate

Policy interface (specs/N3.md):

    class PickPlacePolicy:
        __init__(model: mujoco.MjModel)   # a placeholder copy of the scene model, given once
        reset(task: dict)                 # T_base_object_est (4,4), object_size (3,), place_target (3,),
                                          # place_tolerance float, table_height float
        act(obs: dict) -> np.ndarray      # obs: t float, q (6,) noisy, qd (6,); returns (6,) float64 rad
        status() -> str                   # "running" | "done" | "failed"

act is called every 0.02 s of simulation time; status() right after each act. A trial ends when
status is not "running" or after 20 s. The last command is then held for 0.5 s and "placed" is judged
(a trial that reaches 20 s is never placed). Gate = 50 main trials + 10 miss trials (estimate off by
0.02-0.03 m; the right answer is "failed") + a 40-trial stress set (reported, not gated).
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

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.N3 import scene as S  # noqa: E402

# ---- Gate thresholds: copied from specs/N3.md (APPROVED 2026-12-19, commit 576bfbf). ----
N_GATE = 50
N_MISS = 10                         # extra gated miss trials (not in the 50)
MIN_MISS_FAILED = 9                 # of N_MISS must end with status "failed" before 20 s
MIN_PLACED = 45                     # of N_GATE
MEDIAN_PLACE_ERR_M = 0.008          # placed trials
MAX_COLLISION_TRIALS = 0
MAX_LIMIT_VIOLATIONS = 0            # returned targets outside the limits (invalid targets counted too)
MEDIAN_CYCLE_S = 10.0               # placed trials, simulation time
MAX_FALSE_DONE = 0                  # trials where status() said "done" but the box was not placed (all 60)
CROSSCHECK_MARGIN = 2               # successes >= reference successes - 2
REPRO_TOL_M = 1.0e-9
# smoke
N_SMOKE = 3
SMOKE_SEED = 20261218
SMOKE_BOX = dict(size=[0.0225, 0.0275, 0.0275], mass=0.030, friction=0.9)   # mid-range box
# stress set (reported, not gated)
N_STRESS_PER_KIND = 10
STRESS_KINDS = {
    #  kind                  make_trial kwargs
    "estimate_noise_3x": dict(est_scale=3.0),
    "edge_of_workspace": dict(edge=True),
    "low_friction_0.15": dict(friction=0.15),
    "heaviest_widest": dict(mass=S.MASS_RANGE[1], width=S.WIDTH_RANGE[1]),
}
REFERENCE = "eval.N3.reference_scripted:ReferenceScriptedPolicy"


def load_policy_class(spec: str):
    mod_name, cls_name = spec.split(":")
    return getattr(importlib.import_module(mod_name), cls_name)


def trial_seq(seed: int, set_id: int, i: int):
    return [seed, set_id, i]


def main_trials(scene, seed: int, n: int):
    for i in range(n):
        yield S.make_trial(scene, trial_seq(seed, 0, i), "main", i)


def miss_trials(scene, seed: int, n: int):
    for i in range(n):
        yield S.make_miss_trial(scene, trial_seq(seed, len(STRESS_KINDS) + 1, i), i)


def gated_trials(scene, seed: int):
    """The 50 main trials, then the 10 miss trials (the order the policy sees them)."""
    yield from main_trials(scene, seed, N_GATE)
    yield from miss_trials(scene, seed, N_MISS)


def smoke_trials(scene):
    for i in range(N_SMOKE):
        yield S.make_trial(scene, trial_seq(SMOKE_SEED, 0, i), "smoke", i, noise=False,
                           size=SMOKE_BOX["size"], mass=SMOKE_BOX["mass"], friction=SMOKE_BOX["friction"])


def stress_trials(scene, seed: int):
    for k, (kind, kw) in enumerate(STRESS_KINDS.items(), start=1):
        for i in range(N_STRESS_PER_KIND):
            kw2 = dict(kw)
            width = kw2.pop("width", None)
            if width is not None:   # fix the grip width, draw the other two sides as usual
                rng = np.random.default_rng(trial_seq(seed, k, i) + [2])
                kw2["size"] = [width, rng.uniform(*S.SIDE_RANGE), rng.uniform(*S.SIDE_RANGE)]
            yield S.make_trial(scene, trial_seq(seed, k, i), kind, i, **kw2)


def new_policy(cls, scene):
    return cls(scene.compile(None))   # each policy instance gets its own placeholder model


def run(scene, policy, tp) -> dict:
    t0 = time.perf_counter()
    try:
        r = S.run_trial(scene, policy, tp)
    except Exception as exc:  # noqa: BLE001 - harness-side failure is reported, never hidden
        r = S.TrialResult(status="error", error=f"harness: {type(exc).__name__}: {exc}"[:200])
    d = r.__dict__.copy()
    d["wall_s"] = time.perf_counter() - t0
    d["false_done"] = d["status"] == "done" and not d["placed"]
    d["false_failed"] = d["status"] == "failed" and d["placed"]
    return d


def row_of(tp, role: str, r: dict) -> dict:
    return {"set": tp.kind if tp.kind in ("main", "miss", "smoke") else "stress",
            "kind": tp.kind, "trial": tp.index, "role": role,
            "width_mm": round(tp.size[0] * 1e3, 3), "length_mm": round(tp.size[1] * 1e3, 3),
            "height_mm": round(tp.size[2] * 1e3, 3), "mass_kg": round(tp.mass, 5), "friction": round(tp.friction, 4),
            "box_x": round(float(tp.box_pos[0]), 5), "box_y": round(float(tp.box_pos[1]), 5),
            "box_r": round(tp.box_r, 5), "r_max": round(tp.r_max, 5) if np.isfinite(tp.r_max) else "",
            "box_yaw_deg": round(float(np.degrees(tp.box_yaw)), 3),
            "target_x": round(float(tp.target[0]), 5), "target_y": round(float(tp.target[1]), 5),
            "start_to_target_m": round(float(np.linalg.norm(tp.target[:2] - tp.box_pos[:2])), 5),
            "est_pos_err_mm": round(tp.est_pos_err * 1e3, 4), "est_yaw_err_deg": round(tp.est_yaw_err_deg, 4),
            "miss_offset_mm": round(tp.miss_offset * 1e3, 3) if tp.kind == "miss" else "",
            "miss_draws": tp.miss_attempts if tp.kind == "miss" else "",
            "miss_rejected_by_check": tp.miss_rejected_by_check if tp.kind == "miss" else "",
            "miss_rejected_by_geometry": tp.miss_rejected_by_geometry if tp.kind == "miss" else "",
            "miss_clearance_mm": round(tp.miss_clearance * 1e3, 3) if tp.kind == "miss" else "",
            "miss_check": tp.miss_check,
            "placed": r["placed"], "place_err_mm": round(r["place_err_m"] * 1e3, 4) if np.isfinite(r["place_err_m"]) else "",
            "tilt_deg": round(r["tilt_deg"], 3) if np.isfinite(r["tilt_deg"]) else "",
            "on_table": r["on_table"], "touching_arm": r["touching_arm"],
            "box_speed_mps": round(r["box_speed"], 5) if np.isfinite(r["box_speed"]) else "",
            "box_lifted_max_mm": round(r["box_lifted_max_m"] * 1e3, 2),
            "status": r["status"], "false_done": r["false_done"], "t_status_s": round(r["t_end"], 3),
            "collision": r["collision"], "collision_first": r["collision_first"], "collision_steps": r["collision_steps"],
            "limit_violations": r["limit_violations"], "invalid_targets": r["invalid_targets"],
            "first_bad_target": r["first_bad_target"], "error": r["error"], "wall_s": round(r["wall_s"], 3)}


def summarize(results: list[dict]) -> dict:
    n = len(results)
    placed = [r for r in results if r["placed"]]
    err = np.array([r["place_err_m"] for r in placed]) if placed else np.array([np.nan])
    cyc = np.array([r["t_end"] for r in placed]) if placed else np.array([np.nan])
    st = {k: sum(r["status"] == k for r in results) for k in ("done", "failed", "running", "error")}
    false_done = sum(r["false_done"] for r in results)
    false_failed = sum(r["false_failed"] for r in results)
    return {"n_trials": n, "n_placed": len(placed),
            "place_err_median_m": float(np.median(err)), "place_err_max_m": float(np.max(err)),
            "cycle_median_s": float(np.median(cyc)), "cycle_max_s": float(np.max(cyc)),
            "collision_trials": sum(r["collision"] for r in results),
            "limit_violations": sum(r["limit_violations"] for r in results),
            "invalid_targets": sum(r["invalid_targets"] for r in results),
            "status_counts": st, "status_running_at_20s": st["running"],
            "false_done": false_done, "false_failed": false_failed,
            "honest_rate": (n - false_done - false_failed) / n if n else float("nan"),
            "failed_before_limit": st["failed"],
            "errors": sorted({r["error"] for r in results if r["error"]})[:5]}


def outcome(r: dict) -> list:
    """What the reproducibility check compares per trial."""
    return [bool(r["placed"]), r["status"], bool(r["collision"]), int(r["limit_violations"] + r["invalid_targets"]),
            None if not np.isfinite(r["place_err_m"]) else float(r["place_err_m"])]


def fresh_process_run(args, seed: int) -> list:
    cmd = [sys.executable, __file__, "--mode", "_repro", "--seed", str(seed), "--policy", args.policy]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, check=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def fmt_mm(x):
    return f"{x * 1e3:.2f} mm" if np.isfinite(x) else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="module:Class, e.g. vrc.pickplace:PickPlacePolicy")
    ap.add_argument("--mode", choices=["smoke", "gate", "_repro"], required=True)
    ap.add_argument("--seed", type=int, default=None, help="gate only (self-tests); default is a fresh random seed")
    ap.add_argument("--out", default=str(REPO / "results/N3"), help="results folder (gate only)")
    args = ap.parse_args()
    cls = load_policy_class(args.policy)
    scene = S.Scene()

    if args.mode == "_repro":
        pol = new_policy(cls, scene)
        out = [outcome(run(scene, pol, tp)) for tp in gated_trials(scene, args.seed)]
        print(json.dumps(out))
        return 0

    if args.mode == "smoke":
        pol = new_policy(cls, scene)
        ok_all = True
        for tp in smoke_trials(scene):
            r = run(scene, pol, tp)
            ok = r["placed"] and not r["collision"]
            ok_all &= ok
            extra = []
            if r["collision"]:
                extra.append(f"collision {r['collision_first']}")
            if r["limit_violations"] or r["invalid_targets"]:
                extra.append(f"targets outside limits {r['limit_violations']}, invalid {r['invalid_targets']} "
                             f"({r['first_bad_target']})")
            if r["error"]:
                extra.append(r["error"])
            why = "" if r["placed"] else (f" (not placed: on_table={r['on_table']}, touching_arm={r['touching_arm']}, "
                                          f"tilt={r['tilt_deg']:.1f} deg)")
            print(f"trial {tp.index}: placed={r['placed']}{why}, error {fmt_mm(r['place_err_m'])}, "
                  f"status {r['status']} at {r['t_end']:.2f} s, collision={r['collision']}"
                  + (f"; {'; '.join(extra)}" if extra else "") + f" -> {'ok' if ok else 'not ok'}")
        print("SMOKE: OK" if ok_all else "SMOKE: NOT OK")
        return 0 if ok_all else 1

    # ---------------------------------------------------------------- full gate
    wall0 = time.perf_counter()
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little")
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_seed{seed}"
    out_dir = Path(args.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pol = new_policy(cls, scene)
    ref = new_policy(load_policy_class(REFERENCE), scene)

    rows, res_main, res_ref, res_miss, res_ref_miss = [], [], [], [], []
    res_stress = {k: [] for k in STRESS_KINDS}
    res_ref_stress = {k: [] for k in STRESS_KINDS}
    for tp in main_trials(scene, seed, N_GATE):
        r = run(scene, pol, tp)
        res_main.append(r)
        rows.append(row_of(tp, "policy", r))
        rr = run(scene, ref, tp)
        res_ref.append(rr)
        rows.append(row_of(tp, "reference", rr))
    for tp in miss_trials(scene, seed, N_MISS):
        r = run(scene, pol, tp)
        res_miss.append(r)
        rows.append(row_of(tp, "policy", r))
        rr = run(scene, ref, tp)
        res_ref_miss.append(rr)
        rows.append(row_of(tp, "reference", rr))
    for tp in stress_trials(scene, seed):
        r = run(scene, pol, tp)
        res_stress[tp.kind].append(r)
        rows.append(row_of(tp, "policy", r))
        rr = run(scene, ref, tp)
        res_ref_stress[tp.kind].append(rr)
        rows.append(row_of(tp, "reference", rr))

    s = summarize(res_main)
    rs = summarize(res_ref)
    sm = summarize(res_miss)
    rsm = summarize(res_ref_miss)
    sg = summarize(res_main + res_miss)      # all 60 gated trials
    rsg = summarize(res_ref + res_ref_miss)
    repro = fresh_process_run(args, seed)
    first = [outcome(r) for r in res_main + res_miss]
    repro_ok = len(repro) == len(first)
    diffs, mismatched = [], []
    for i, (a, b) in enumerate(zip(first, repro)):
        if a[:4] != b[:4]:
            mismatched.append(i)
        if a[4] is None or b[4] is None:
            if not (a[4] is None and b[4] is None):
                mismatched.append(i)
        else:
            diffs.append(abs(a[4] - b[4]))
    repro_diff = max(diffs) if diffs else 0.0
    repro_ok &= not mismatched and repro_diff <= REPRO_TOL_M

    n_bad_targets = sg["limit_violations"] + sg["invalid_targets"]
    cross_limit = rs["n_placed"] - CROSSCHECK_MARGIN
    checks = {
        "success_ge_45_of_50": (s["n_placed"] >= MIN_PLACED, f"{s['n_placed']} of {N_GATE} placed"),
        "placement_error_median_le_8mm": (bool(s["place_err_median_m"] <= MEDIAN_PLACE_ERR_M),
                                          f"{fmt_mm(s['place_err_median_m'])} (max {fmt_mm(s['place_err_max_m'])})"),
        "arm_collisions_0": (sg["collision_trials"] <= MAX_COLLISION_TRIALS,
                             f"{sg['collision_trials']} of 60 trials ({s['collision_trials']} main, {sm['collision_trials']} miss)"),
        "joint_limits_0": (n_bad_targets <= MAX_LIMIT_VIOLATIONS,
                           f"{sg['limit_violations']} targets outside the limits (tol {S.LIMIT_TOL:g} rad), "
                           f"{sg['invalid_targets']} invalid, over 60 trials"),
        "cycle_time_median_le_10s": (bool(s["cycle_median_s"] <= MEDIAN_CYCLE_S),
                                     f"{s['cycle_median_s']:.2f} s (max {s['cycle_max_s']:.2f} s)"),
        "honest_status_0_false_done_of_60": (sg["false_done"] <= MAX_FALSE_DONE,
                                             f"{sg['false_done']} of 60 trials said done but not placed "
                                             f"({s['false_done']} main, {sm['false_done']} miss)"),
        "miss_trials_ge_9_of_10_failed": (sm["failed_before_limit"] >= MIN_MISS_FAILED,
                                          f"{sm['failed_before_limit']} of {N_MISS} said failed "
                                          f"({sm['false_done']} said done, {sm['status_running_at_20s']} timed out, "
                                          f"{sm['status_counts']['error']} errors)"),
        "crosscheck_ge_reference_minus_2": (s["n_placed"] >= cross_limit,
                                            f"{s['n_placed']} vs reference {rs['n_placed']} (limit {cross_limit})"),
        "reproducible": (bool(repro_ok), f"max placement-error difference {repro_diff:.2e} m across fresh processes, "
                                         f"{len(set(mismatched))} of 60 trials with a different outcome"),
    }
    verdict = "PASS" if all(v[0] for v in checks.values()) else "FAIL"
    stress = {k: summarize(v) for k, v in res_stress.items()}
    ref_stress = {k: summarize(v) for k, v in res_ref_stress.items()}
    wall = time.perf_counter() - wall0

    results = {
        "milestone": "N3", "run_id": run_id, "seed": seed, "policy": args.policy, "reference": REFERENCE,
        "verdict": verdict,
        "checks": {k: {"pass": bool(v[0]), "value": v[1]} for k, v in checks.items()},
        "main": s, "reference_main": rs, "miss": sm, "reference_miss": rsm,
        "gated_60": sg, "reference_gated_60": rsg,
        "stress_reported_not_gated": stress, "reference_stress": ref_stress,
        "repro_max_diff_m": repro_diff, "repro_mismatched_trials": sorted(set(mismatched)),
        "gate_wall_time_s": wall,
        "versions": {"mujoco": mujoco.__version__, "numpy": np.__version__, "python": platform.python_version()},
        "machine": {"platform": platform.platform(), "processor": _cpu_name(), "cpus": os.cpu_count()},
        "setup": {"n_trials": N_GATE, "control_dt_s": S.CONTROL_DT, "physics_dt_s": scene.timestep,
                  "trial_time_s": S.TRIAL_T, "settle_time_s": S.SETTLE_T,
                  "joint_sigma_deg": S.JOINT_SIGMA_DEG, "est_pos_sigma_m": S.EST_POS_SIGMA,
                  "est_yaw_sigma_deg": S.EST_YAW_SIGMA_DEG, "place_tolerance_m": S.PLACE_TOL,
                  "max_tilt_deg": S.MAX_TILT_DEG, "rest_speed_mps": S.REST_SPEED, "table_height_m": S.TABLE_TOP_Z,
                  "width_range_m": S.WIDTH_RANGE, "side_range_m": S.SIDE_RANGE, "mass_range_kg": S.MASS_RANGE,
                  "friction_range": S.FRICTION_RANGE, "radius_range_m": S.R_RANGE,
                  "azimuth_range_rad": S.AZ_RANGE, "min_target_dist_m": S.MIN_TARGET_DIST,
                  "home_q": S.HOME_Q.tolist(), "limit_tol_rad": S.LIMIT_TOL,
                  "n_stress_per_kind": N_STRESS_PER_KIND, "n_miss": N_MISS,
                  "miss_offset_range_m": S.MISS_OFFSET_RANGE, "miss_offset_direction": "along the box's own y axis, random sign",
                  "miss_verify_q5_max_rad": S.MISS_Q5_MAX, "miss_verify_lift_max_m": S.MISS_LIFT_MAX,
                  "miss_jaw_half_width_m": S.MISS_JAW_HALF_WIDTH, "miss_margin_m": S.MISS_MARGIN,
                  "base_frame": "body base", "gripper_frame": "site gripperframe"},
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    with open(out_dir / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [f"# N3 gate run {run_id}", "", f"**Verdict: {verdict}**", "",
             f"Policy `{args.policy}`, seed {seed}, MuJoCo {mujoco.__version__}. Gate wall time {wall:.0f} s.", "",
             "| Check | Result | Value |", "| --- | --- | --- |"]
    lines += [f"| {k} | {'PASS' if v[0] else 'FAIL'} | {v[1]} |" for k, v in checks.items()]
    lines += ["", f"Status counts (policy): main {s['status_counts']}, miss {sm['status_counts']}; "
                  f"false \"failed\" on main (said failed but placed): {s['false_failed']}.",
              "", "## Reference policy on the same trials", "",
              "| Set | Placed | Placement median | Cycle median | Collision trials | Bad targets | False done | Said failed |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |",
              f"| main 50 | {rs['n_placed']}/{rs['n_trials']} | {fmt_mm(rs['place_err_median_m'])} | {rs['cycle_median_s']:.2f} s | "
              f"{rs['collision_trials']} | {rs['limit_violations'] + rs['invalid_targets']} | {rs['false_done']} | {rs['failed_before_limit']} |",
              f"| miss 10 | {rsm['n_placed']}/{rsm['n_trials']} | {fmt_mm(rsm['place_err_median_m'])} | n/a | "
              f"{rsm['collision_trials']} | {rsm['limit_violations'] + rsm['invalid_targets']} | {rsm['false_done']} | {rsm['failed_before_limit']} |",
              "", "## Stress set (reported, not gated)", "",
              f"{N_STRESS_PER_KIND} trials per condition. Honest = no false \"done\" and no false \"failed\".", "",
              "| Condition | Who | Placed | Honest status | False done | Placement median | Collision trials |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for k in STRESS_KINDS:
        for who, r in (("policy", stress[k]), ("reference", ref_stress[k])):
            lines.append(f"| {k} | {who} | {r['n_placed']}/{r['n_trials']} | "
                         f"{round(r['honest_rate'] * r['n_trials'])}/{r['n_trials']} | {r['false_done']} | "
                         f"{fmt_mm(r['place_err_median_m'])} | {r['collision_trials']} |")
    lines += ["", "Per-trial numbers: `trials.csv` (role `policy` and `reference`; column `set` = main / miss / stress)."]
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
