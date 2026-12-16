#!/usr/bin/env python3
"""N1 gate harness: inverse kinematics on the simulated SO-101 arm.

Owner: evaluator. Builders may only run the smoke test:

    python eval/N1/evaluate.py --solver vrc.ik:solve --mode smoke

Full gate (evaluator only, once per submission):

    python eval/N1/evaluate.py --solver vrc.ik:solve --mode gate

Solver interface (see specs/N1.md):

    solve(model: mujoco.MjModel, target_pos: np.ndarray(3),
          target_axis: np.ndarray(3), q_init: np.ndarray(5)) -> np.ndarray(5)

Targets are created by forward kinematics from random joint angles inside the
joint limits, so every target is reachable. Errors are measured with the
evaluator's own forward kinematics (MuJoCo), not the builder's.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO / "sim/models/so101/so101.xml"
SITE = "gripperframe"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# ---- Gate thresholds: copied from specs/N1.md. Change only if the spec changes. ----
N_GATE = 100
N_STRESS = 20
N_SMOKE = 10
SMOKE_SEED = 20261216
SUCCESS_POS_M = 1.0e-3          # a target counts as solved if position error <= 1 mm
SUCCESS_AXIS_DEG = 1.0          # ... and approach-axis error <= 1 degree
MEDIAN_POS_M = 0.1e-3           # median position error over solved targets
P95_POS_M = 0.5e-3              # 95th percentile over solved targets
MAX_FAILURES = 2                # unsolved targets allowed out of N_GATE
N_RESTARTS = 5                  # random restarts after the first attempt from home
MEDIAN_TIME_S = 0.010           # median wall time per solve() call
CROSSCHECK_FACTOR = 2.0         # builder median error <= 2x reference median ...
CROSSCHECK_FLOOR_M = 0.01e-3    # ... or <= 0.01 mm, whichever is larger
REPRO_TOL_M = 1.0e-9            # identical results across two fresh processes
LIMIT_TOL = 1.0e-6              # rad
SMOKE_MIN_SOLVED = 8            # smoke test: at least 8 of 10 solved, no limit violations
MIN_SITE_Z_M = 0.02             # targets must sit above the table


class Arm:
    """Evaluator's own forward kinematics and target generation."""

    def __init__(self, model_path: Path = MODEL_PATH):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site(SITE).id
        jids = [self.model.joint(n).id for n in ARM_JOINTS]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in jids])
        self.lo = self.model.jnt_range[jids, 0].copy()
        self.hi = self.model.jnt_range[jids, 1].copy()
        self.body_ids = list(range(2, self.model.nbody))  # skip world and base

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[:] = 0.0
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        pos = self.data.site_xpos[self.site].copy()
        axis = self.data.site_xmat[self.site].reshape(3, 3)[:, 0].copy()
        return pos, axis

    def valid(self, q: np.ndarray) -> bool:
        self.data.qpos[:] = 0.0
        self.data.qpos[self.qadr] = q
        mujoco.mj_forward(self.model, self.data)
        if self.data.ncon > 0:  # self-collision
            return False
        if self.data.site_xpos[self.site][2] < MIN_SITE_Z_M:
            return False
        return bool(np.all(self.data.xpos[self.body_ids, 2] > 0.0))

    def sample(self, rng: np.random.Generator, n: int, kind: str) -> list[dict]:
        out = []
        span = self.hi - self.lo
        while len(out) < n:
            if kind == "main":
                q = rng.uniform(self.lo + 0.02 * span, self.hi - 0.02 * span)
            elif kind == "near_limit":
                q = rng.uniform(self.lo + 0.02 * span, self.hi - 0.02 * span)
                j = rng.integers(0, 5, size=2)
                for k in j:
                    side = rng.integers(0, 2)
                    edge = self.hi[k] if side else self.lo[k]
                    q[k] = edge - np.sign(edge - (self.lo[k] + self.hi[k]) / 2) * rng.uniform(0, 0.05) * span[k]
            elif kind == "near_singular":
                q = rng.uniform(self.lo + 0.02 * span, self.hi - 0.02 * span)
                q[2] = rng.uniform(-0.02, 0.02)  # elbow almost straight
                q[3] = rng.uniform(-0.02, 0.02)  # wrist aligned with forearm
            else:
                raise ValueError(kind)
            if self.valid(q):
                pos, axis = self.fk(q)
                out.append({"kind": kind, "q_true": q, "pos": pos, "axis": axis})
        return out

    def random_q(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.lo, self.hi)


def load_solver(spec: str):
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO))
    mod_name, fn_name = spec.split(":")
    return getattr(importlib.import_module(mod_name), fn_name)


def axis_err_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def run_targets(arm: Arm, solve, targets: list[dict], rng: np.random.Generator) -> tuple[list[dict], list[float]]:
    rows, call_times = [], []
    for i, t in enumerate(targets):
        inits = [np.zeros(5)] + [arm.random_q(rng) for _ in range(N_RESTARTS)]
        best, attempts, violations, error = None, 0, 0, ""
        for q0 in inits:
            attempts += 1
            t0 = time.perf_counter()
            try:
                q = np.asarray(solve(arm.model, t["pos"].copy(), t["axis"].copy(), q0.copy()), dtype=float)
            except Exception as exc:  # a crash counts as a failed attempt
                call_times.append(time.perf_counter() - t0)
                error = f"{type(exc).__name__}: {exc}"[:200]
                continue
            call_times.append(time.perf_counter() - t0)
            if q.shape != (5,) or not np.all(np.isfinite(q)):
                error = f"bad output shape/values {q.shape}"
                continue
            viol = bool(np.any(q < arm.lo - LIMIT_TOL) or np.any(q > arm.hi + LIMIT_TOL))
            violations += int(viol)
            pos, axis = arm.fk(q)
            pe = float(np.linalg.norm(pos - t["pos"]))
            ae = axis_err_deg(axis, t["axis"])
            ok = (pe <= SUCCESS_POS_M) and (ae <= SUCCESS_AXIS_DEG) and not viol
            cand = {"pos_err_m": pe, "axis_err_deg": ae, "solved": ok, "limit_violation": viol}
            if best is None or (ok and not best["solved"]) or (ok == best["solved"] and pe < best["pos_err_m"]):
                best = cand
            if ok:
                break
        if best is None:
            best = {"pos_err_m": float("nan"), "axis_err_deg": float("nan"), "solved": False, "limit_violation": False}
        rows.append({"index": i, "kind": t["kind"], **best, "attempts": attempts,
                     "violating_attempts": violations, "error": error,
                     "target_x": t["pos"][0], "target_y": t["pos"][1], "target_z": t["pos"][2]})
    return rows, call_times


def summarize(rows: list[dict], call_times: list[float]) -> dict:
    solved = [r for r in rows if r["solved"]]
    pe = np.array([r["pos_err_m"] for r in solved]) if solved else np.array([np.nan])
    ae = np.array([r["axis_err_deg"] for r in solved]) if solved else np.array([np.nan])
    return {
        "n_targets": len(rows),
        "n_solved": len(solved),
        "n_failed": len(rows) - len(solved),
        "pos_err_median_m": float(np.median(pe)),
        "pos_err_p95_m": float(np.percentile(pe, 95)),
        "pos_err_max_m": float(np.max(pe)),
        "axis_err_median_deg": float(np.median(ae)),
        "axis_err_p95_deg": float(np.percentile(ae, 95)),
        "violating_attempts_total": int(sum(r["violating_attempts"] for r in rows)),
        "solve_time_median_s": float(np.median(call_times)) if call_times else float("nan"),
        "solve_time_p95_s": float(np.percentile(call_times, 95)) if call_times else float("nan"),
        "mean_attempts": float(np.mean([r["attempts"] for r in rows])),
    }


def evaluate(solver_spec: str, seed: int, n: int, include_stress: bool) -> dict:
    arm = Arm()
    solve = load_solver(solver_spec)
    rng_targets = np.random.default_rng(seed)
    main = arm.sample(rng_targets, n, "main")
    stress = []
    if include_stress:
        stress = arm.sample(rng_targets, N_STRESS // 2, "near_limit") + arm.sample(rng_targets, N_STRESS // 2, "near_singular")
    rng_inits = np.random.default_rng(seed + 1)
    main_rows, main_times = run_targets(arm, solve, main, rng_inits)
    out = {"main_rows": main_rows, "main": summarize(main_rows, main_times)}
    if include_stress:
        stress_rows, stress_times = run_targets(arm, solve, stress, rng_inits)
        out.update({"stress_rows": stress_rows, "stress": summarize(stress_rows, stress_times)})
    return out


def fresh_process_run(solver_spec: str, seed: int) -> list[float]:
    """Re-run the main set in a new Python process for the reproducibility check."""
    cmd = [sys.executable, __file__, "--solver", solver_spec, "--mode", "_repro", "--seed", str(seed)]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, check=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", required=True, help="module:function, e.g. vrc.ik:solve")
    ap.add_argument("--mode", choices=["smoke", "gate", "_repro"], required=True)
    ap.add_argument("--seed", type=int, default=None, help="gate only; default is a fresh random seed")
    ap.add_argument("--reference", default="eval.N1.reference_dls:solve",
                    help="reference solver for the cross-check (gate only)")
    ap.add_argument("--out", default=str(REPO / "results/N1"), help="results folder (gate only)")
    args = ap.parse_args()

    if args.mode == "_repro":
        r = evaluate(args.solver, args.seed, N_GATE, include_stress=False)
        print(json.dumps([row["pos_err_m"] for row in r["main_rows"]]))
        return 0

    if args.mode == "smoke":
        r = evaluate(args.solver, SMOKE_SEED, N_SMOKE, include_stress=False)
        s = r["main"]
        ok = s["n_solved"] >= SMOKE_MIN_SOLVED and s["violating_attempts_total"] == 0
        print(f"solved {s['n_solved']}/{N_SMOKE}, limit violations {s['violating_attempts_total']}, "
              f"median time {s['solve_time_median_s'] * 1e3:.2f} ms")
        print("SMOKE: OK" if ok else "SMOKE: NOT OK")
        return 0 if ok else 1

    # ---- full gate ----
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little")
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_seed{seed}"
    out_dir = Path(args.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    r = evaluate(args.solver, seed, N_GATE, include_stress=True)
    ref = evaluate(args.reference, seed, N_GATE, include_stress=False)["main"]
    s = r["main"]
    repro = fresh_process_run(args.solver, seed)
    first = [row["pos_err_m"] for row in r["main_rows"]]
    repro_diff = float(np.nanmax(np.abs(np.array(repro) - np.array(first)))) if first else float("nan")

    cross_limit = max(CROSSCHECK_FACTOR * ref["pos_err_median_m"], CROSSCHECK_FLOOR_M)
    checks = {
        "failures_le_2": (s["n_failed"] <= MAX_FAILURES, f"{s['n_failed']} failed of {N_GATE}"),
        "median_pos_le_0.1mm": (s["pos_err_median_m"] <= MEDIAN_POS_M, f"{s['pos_err_median_m'] * 1e3:.4f} mm"),
        "p95_pos_le_0.5mm": (s["pos_err_p95_m"] <= P95_POS_M, f"{s['pos_err_p95_m'] * 1e3:.4f} mm"),
        "joint_limits_zero_violations": (s["violating_attempts_total"] == 0, f"{s['violating_attempts_total']} violating attempts"),
        "median_time_le_10ms": (s["solve_time_median_s"] <= MEDIAN_TIME_S, f"{s['solve_time_median_s'] * 1e3:.2f} ms"),
        "crosscheck_vs_reference": (s["pos_err_median_m"] <= cross_limit,
                                    f"builder {s['pos_err_median_m'] * 1e3:.5f} mm vs limit {cross_limit * 1e3:.5f} mm "
                                    f"(reference median {ref['pos_err_median_m'] * 1e3:.5f} mm, solved {ref['n_solved']}/{N_GATE})"),
        "reproducible": (repro_diff <= REPRO_TOL_M, f"max difference {repro_diff:.2e} m across fresh processes"),
    }
    verdict = "PASS" if all(v[0] for v in checks.values()) else "FAIL"

    results = {
        "milestone": "N1", "run_id": run_id, "seed": seed, "solver": args.solver,
        "reference": args.reference, "model": str(MODEL_PATH.relative_to(REPO)),
        "mujoco_version": mujoco.__version__, "verdict": verdict,
        "checks": {k: {"pass": bool(v[0]), "value": v[1]} for k, v in checks.items()},
        "main": s, "stress_reported_not_gated": r["stress"], "reference_main": ref,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    with open(out_dir / "targets.csv", "w", newline="") as f:
        rows = r["main_rows"] + r["stress_rows"]
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [f"# N1 gate run {run_id}", "", f"**Verdict: {verdict}**", "",
             f"Solver `{args.solver}`, seed {seed}, MuJoCo {mujoco.__version__}.", "",
             "| Check | Result | Value |", "| --- | --- | --- |"]
    lines += [f"| {k} | {'PASS' if v[0] else 'FAIL'} | {v[1]} |" for k, v in checks.items()]
    st = r["stress"]
    lines += ["", "## Stress set (reported, not gated)", "",
              f"{st['n_solved']}/{st['n_targets']} solved (near joint limits and near singular poses). "
              f"See `targets.csv`, rows with kind `near_limit` / `near_singular`."]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nWritten to {out_dir.relative_to(REPO) if out_dir.is_relative_to(REPO) else out_dir}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
