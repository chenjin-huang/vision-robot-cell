#!/usr/bin/env python3
"""Export the trajectories of one N3 gate miss trial for the illustration clip (task N3-5).

Not a gate run: nothing is written to results/. The trial is rebuilt from the gate seed through the
harness's own sampling code (eval/N3/evaluate.py gated_trials -> scene.make_trial / make_miss_trial),
and every policy step goes through the harness's own loop (scene.run_trial), in the gate's order:
one policy instance and one reference instance, main trials 0-49 then miss trials, policy before
reference on each trial. All trials before the chosen one are replayed (and their outcome compared
with trials.csv) so that any state a policy keeps across trials is the same as in the gate.

For the chosen trial a frame callback records the state at 60 Hz of simulation time. run_trial stops
0.5 s after the status leaves "running" (the gate's hold); the recording then keeps stepping the same
mjData with the last command held until T_END (7.5 s, or longer until the reference is done and the
scene has settled). That tail is illustration only, not a scored trial.

    python eval/N3/export_clip_trajectory.py            # writes posts/N3/media/n3_miss_trial_traj.json
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.N3 import evaluate as E  # noqa: E402
from eval.N3 import scene as S  # noqa: E402

RUN_ID = "20261218T225136Z_seed2063777319"
SEED = 2063777319
POLICY = "vrc.pickplace:PickPlacePolicy"
POLICY_COMMIT = "b9de379"
MISS_INDEX = 4
FPS = 60.0
T_MIN_END = 7.5
SETTLE_QD_MAX = 1e-3       # rad/s, arm joint speed below which the scene counts as settled
SETTLE_BOX_V_MAX = 1e-3    # m/s
T_HARD_END = 12.0
OUT = REPO / "posts/N3/media/n3_miss_trial_traj.json"


def r6(x):
    return np.round(np.asarray(x, float), 6).tolist()


class StatusProbe:
    """Forwards to the policy; remembers every status() value and when it changed."""

    def __init__(self, pol):
        self.pol, self.last, self.t, self.changes = pol, None, 0.0, []

    def reset(self, task):
        self.pol.reset(task)

    def act(self, obs):
        self.t = obs["t"]
        return self.pol.act(obs)

    def status(self):
        s = self.pol.status()
        if s != self.last:
            self.changes.append({"t": round(float(self.t), 6), "status": s})
            self.last = s
        return s


def record(scene, pol, tp):
    """Runs the trial through scene.run_trial, sampling at 60 Hz; then continues with the command held."""
    probe = StatusProbe(pol)
    dt = scene.timestep
    samples = []
    holder = {}

    def sample(m, d):
        samples.append({"t": float(d.time), "q": d.qpos[scene.qadr].copy(),
                        "box_p": d.xpos[scene.box_body].copy(), "box_q": d.xquat[scene.box_body].copy(),
                        "status": probe.last, "ctrl": d.ctrl[scene.act_ids].copy()})

    def due(t):   # the physics step nearest each 1/60 s grid point
        k = len(samples)
        return abs(t - k / FPS) <= dt / 2 + 1e-9

    def cb(m, d):
        holder["m"], holder["d"] = m, d
        if due(d.time):
            sample(m, d)

    # t = 0: the initial state (same model, same initial qpos), with the first command and status filled
    # in after the run (the policy's first act/status happen at t = 0, before any physics step).
    m0 = scene.compile(tp)
    d0 = mujoco.MjData(m0)
    d0.qpos[scene.qadr] = S.HOME_Q
    d0.ctrl[scene.act_ids] = S.HOME_Q
    mujoco.mj_forward(m0, d0)
    sample(m0, d0)
    res = S.run_trial(scene, probe, tp, frame_cb=cb)
    m, d = holder["m"], holder["d"]
    return probe, res, samples, m, d, sample, due


def continue_until(scene, m, d, samples, sample, due, t_end):
    dt = scene.timestep
    while d.time < t_end - 1e-9:
        mujoco.mj_step(m, d)
        if due(d.time):
            sample(m, d)
    return d


def settled(scene, m, d):
    qd = np.max(np.abs(d.qvel[scene.vadr]))
    bv = float(np.linalg.norm(d.qvel[m.body_dofadr[scene.box_body]:m.body_dofadr[scene.box_body] + 3]))
    return qd < SETTLE_QD_MAX and bv < SETTLE_BOX_V_MAX, float(qd), bv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    csv_rows = list(csv.DictReader(open(REPO / f"results/N3/{RUN_ID}/trials.csv")))
    row = {(r["set"], int(r["trial"]), r["role"]): r for r in csv_rows if r["set"] in ("main", "miss")}

    scene = S.Scene()
    pol = E.new_policy(E.load_policy_class(POLICY), scene)
    ref = E.new_policy(E.load_policy_class(E.REFERENCE), scene)

    # ---- replay the gate's order up to the chosen trial, checking each earlier outcome against trials.csv
    replay_mismatch = []
    target = None
    for tp in E.gated_trials(scene, SEED):
        if tp.kind == "miss" and tp.index == MISS_INDEX:
            target = tp
            break
        for role, p in (("policy", pol), ("reference", ref)):
            r = E.run(scene, p, tp)
            c = row[(tp.kind, tp.index, role)]
            if (str(r["placed"]) != c["placed"] or r["status"] != c["status"]
                    or abs(round(r["t_end"], 3) - float(c["t_status_s"])) > 1e-9):
                replay_mismatch.append(f"{tp.kind}#{tp.index}/{role}")
    if replay_mismatch:
        print("REPLAY MISMATCH:", replay_mismatch)
        return 1
    tp = target

    # ---- the setup must match the trials.csv row
    c_pol = row[("miss", MISS_INDEX, "policy")]
    c_ref = row[("miss", MISS_INDEX, "reference")]
    mine = E.row_of(tp, "policy", S.TrialResult().__dict__ | {"wall_s": 0.0, "false_done": False})
    setup_keys = ["width_mm", "length_mm", "height_mm", "mass_kg", "friction", "box_x", "box_y", "box_r",
                  "box_yaw_deg", "target_x", "target_y", "start_to_target_m", "est_pos_err_mm", "est_yaw_err_deg",
                  "miss_offset_mm", "miss_draws", "miss_check"]
    setup_diff = [k for k in setup_keys if str(mine[k]) != c_pol[k]]
    if setup_diff:
        print("SETUP MISMATCH:", {k: (mine[k], c_pol[k]) for k in setup_diff})
        return 1

    # ---- record both policies (policy first, as in the gate)
    out = {}
    finals = {}
    for role, p, c in (("policy", pol, c_pol), ("reference", ref, c_ref)):
        probe, res, samples, m, d, sample, due = record(scene, p, tp)
        finals[role] = (probe, res, samples, m, d, sample, due, c)
    t_ref_done = finals["reference"][1].t_end
    t_end = max(T_MIN_END, t_ref_done + S.SETTLE_T)
    # extend (both, equally) until the reference has settled after its script
    while True:
        for role in finals:
            probe, res, samples, m, d, sample, due, c = finals[role]
            continue_until(scene, m, d, samples, sample, due, t_end)
        ok_ref, qd_ref, bv_ref = settled(scene, finals["reference"][3], finals["reference"][4])
        if ok_ref or t_end >= T_HARD_END:
            break
        t_end += 0.5

    checks = {}
    for role in finals:
        probe, res, samples, m, d, sample, due, c = finals[role]
        # first sample: first command and first status (both set at t = 0 by the harness loop)
        samples[0]["status"] = probe.changes[0]["status"]
        samples[0]["ctrl"] = samples[1]["ctrl"] if len(samples) > 1 else samples[0]["ctrl"]
        z0 = samples[0]["box_p"][2]
        lift_mm = max(s["box_p"][2] - z0 for s in samples) * 1e3
        st_final = probe.changes[-1]["status"]
        t_change = probe.changes[-1]["t"]
        ok_status = st_final == c["status"] and abs(t_change - float(c["t_status_s"])) < 1e-9
        ok_gate = (res.status == c["status"] and str(res.placed) == c["placed"]
                   and round(res.t_end, 3) == float(c["t_status_s"])
                   and round(res.box_lifted_max_m * 1e3, 2) == float(c["box_lifted_max_mm"])
                   and str(res.collision) == c["collision"])
        st, sd = settled(scene, m, d)[1:]
        checks[role] = {"final_status": st_final, "t_status_change_s": t_change,
                        "trials_csv_status": c["status"], "trials_csv_t_status_s": float(c["t_status_s"]),
                        "status_matches_trials_csv": bool(ok_status),
                        "harness_result_matches_trials_csv": bool(ok_gate),
                        "harness_placed": bool(res.placed), "harness_place_err_mm": round(res.place_err_m * 1e3, 4),
                        "box_lifted_max_mm_recording": round(float(lift_mm), 4),
                        "box_lifted_max_mm_harness": round(res.box_lifted_max_m * 1e3, 4),
                        "box_not_lifted": bool(lift_mm < 1.0),
                        "end_arm_qd_max_rad_s": round(st, 6), "end_box_speed_m_s": round(sd, 6)}
        out[role] = {
            "status_changes": probe.changes,
            "t": r6([s["t"] for s in samples]),
            "qpos": r6([s["q"] for s in samples]),
            "box_pos": r6([s["box_p"] for s in samples]),
            "box_quat_wxyz": r6([s["box_q"] for s in samples]),
            "status": [s["status"] for s in samples],
            "ctrl": r6([s["ctrl"] for s in samples]),
        }

    T = tp.T_est
    scene_out = {
        "units": "metres, radians, seconds, kilograms; all poses in the robot base frame (= world in the scene)",
        "joint_order": S.JOINTS,
        "box_size_xyz_m": r6(tp.size),
        "box_size_note": "full side lengths; box x = across the grip (width), y = other horizontal side, z = up",
        "box_initial_pos_m": r6(tp.box_pos),
        "box_initial_yaw_rad": round(float(tp.box_yaw), 6),
        "box_initial_quat_wxyz": r6(S.mat2quat(S.rot_z(tp.box_yaw))),
        "box_mass_kg": round(float(tp.mass), 6),
        "box_friction": round(float(tp.friction), 6),
        "T_base_object_est": r6(T),
        "T_base_object_est_yaw_rad": round(float(np.arctan2(T[1, 0], T[0, 0])), 6),
        "miss_offset_m": round(float(tp.miss_offset), 6),
        "place_target_m": r6(tp.target),
        "place_tolerance_m": float(S.PLACE_TOL),
        "table_height_m": float(S.TABLE_TOP_Z),
        "home_q_rad": r6(S.HOME_Q),
        "sample_rate_hz": FPS,
        "n_samples": len(out["policy"]["t"]),
        "physics_timestep_s": scene.timestep,
        "control_dt_s": S.CONTROL_DT,
        "settle_hold_s": S.SETTLE_T,
        "joint_noise_sigma_deg": S.JOINT_SIGMA_DEG,
        "visual": {
            "robot_model": "sim/models/so101/scene.xml (vendored, unmodified)",
            "table": {"type": "box", "half_size_m": [0.35, 0.45, 0.015], "centre_m": [0.15, 0.0, -0.015],
                      "top_z_m": 0.0, "rgba": [0.55, 0.45, 0.35, 1.0]},
            "box_rgba": [0.15, 0.55, 0.85, 1.0],
            "target_zone": {"type": "cylinder", "radius_m": float(S.PLACE_TOL), "half_height_m": 0.0005,
                            "centre_m": r6([tp.target[0], tp.target[1], S.TABLE_TOP_Z + 0.0005]),
                            "rgba": [0.1, 0.8, 0.2, 0.5], "collides": False},
            "floor": {"type": "plane", "z_m": -0.75, "material": "groundplane from scene.xml: checker texture "
                      "rgb1 [0.2, 0.3, 0.4], rgb2 [0.1, 0.2, 0.3], edge marks [0.8, 0.8, 0.8], texrepeat 5 5, "
                      "texuniform, reflectance 0.2"},
            "skybox": "gradient rgb1 [0.3, 0.5, 0.7] rgb2 [0, 0, 0] (scene.xml)",
            "lights": "scene.xml: headlight diffuse 0.6 ambient 0.3; directional light at (0, 0, 3.5) pointing down",
            "haze_rgba": [0.15, 0.25, 0.35, 1.0],
            "offscreen_buffer_px": [960, 720],
        },
    }
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=REPO).stdout.strip()
    doc = {
        "source": {"run_id": RUN_ID, "seed": SEED, "set": "miss", "trial_index": MISS_INDEX,
                   "trial_seed_sequence": E.trial_seq(SEED, len(E.STRESS_KINDS) + 1, MISS_INDEX),
                   "policy": POLICY, "policy_commit": POLICY_COMMIT, "reference": E.REFERENCE,
                   "export_commit_base": git("rev-parse", "--short", "HEAD"),
                   "harness_last_commit": git("log", "-1", "--format=%h", "--", "eval/N3/evaluate.py", "eval/N3/scene.py",
                                              "eval/N3/reference_scripted.py"),
                   "mujoco": mujoco.__version__, "numpy": np.__version__,
                   "trials_csv_row": {k: c_pol[k] for k in setup_keys},
                   "trials_csv_outcome": {role: {k: row[("miss", MISS_INDEX, role)][k] for k in
                                                 ("status", "t_status_s", "placed", "place_err_mm",
                                                  "box_lifted_max_mm", "collision", "false_done")}
                                          for role in ("policy", "reference")},
                   "replayed_before": "main 0-49 and miss 0-3, both roles, all matching trials.csv",
                   "note": "Illustration, not a scored trial. Sampling: the physics step (0.005 s) nearest each "
                           "1/60 s grid point; t is that step's sim time. After the status change and the 0.5 s "
                           "hold, the last command is held until the end of the recording."},
        "scene": scene_out,
        "checks": checks,
        "reference": out["reference"],
        "policy": out["policy"],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False))
    print(json.dumps({"checks": checks, "t_end": t_end, "n_samples": {k: len(out[k]["t"]) for k in out},
                      "size_bytes": Path(args.out).stat().st_size}, indent=1))
    ok = all(v["status_matches_trials_csv"] and v["harness_result_matches_trials_csv"] and v["box_not_lifted"]
             for v in checks.values())
    print("EXPORT CHECKS:", "OK" if ok else "NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
