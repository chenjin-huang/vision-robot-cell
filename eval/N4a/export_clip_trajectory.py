#!/usr/bin/env python3
"""N4a-5a: export the end-to-end trajectory of main#42 and the scene of empty#40 for the illustration clip.

Not a gate run: nothing is written to results/. Both trials are regenerated from the gate seed with the unchanged
harness (eval/N4a/evaluate.gated_trial), the locator (vrc.locate:locate) is re-run on the regenerated calibrated-camera
image, scored with the harness's own score(), and main#42's estimate goes to the pinned N3 policy through the same
path as the gate's end_to_end() (copy of the trial params with T_est replaced, eval/N3/scene.run_trial). A frame
callback records the state at 60 Hz of simulation time. No replay of earlier trials is needed: the pinned policy's
reset() clears all per-trial state, and N3's joint-reading noise is seeded per trial (tp.noise_seed).

run_trial stops 0.5 s after the status leaves "running" (the gate's hold); the recording then keeps stepping the
same mjData with the last command held until the scene has settled (at least T_TAIL s after "done"). That tail is
illustration only, not scored.

    python eval/N4a/export_clip_trajectory.py      # writes posts/N4a/media/n4a_clip_traj.json
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import copy
import csv
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from eval.N4a import evaluate as E  # noqa: E402

S, S3 = E.S, E.S3
RUN_ID, SEED = "20261219T092445Z_seed2580812158", 2580812158
LOCATE = "vrc.locate:locate"
BOX_I, EMPTY_I = 42, 40
CSV = REPO / "results/N4a" / RUN_ID / "trials.csv"
OUT = REPO / "posts/N4a/media/n4a_clip_traj.json"
FRAMES_JSON = REPO / "posts/N4a/media/n4a_gate_frames.json"
FPS = 60.0
T_TAIL = 2.0
T_HARD_END = 14.0
SETTLE_QD_MAX, SETTLE_BOX_V_MAX = 1e-3, 1e-3


def r6(x):
    return np.round(np.asarray(x, float), 6).tolist()


def stored(kind, i, role="locate", camera="calibrated"):
    for row in csv.DictReader(open(CSV)):
        if row["set"] == kind and row["trial"] == str(i) and row["role"] == role and row["camera"] == camera:
            return row
    raise KeyError((kind, i))


class StatusProbe:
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


def settled(sc, m, d):
    a = m.body_dofadr[sc.box_body]
    qd, bv = float(np.max(np.abs(d.qvel[sc.vadr]))), float(np.linalg.norm(d.qvel[a:a + 3]))
    return qd < SETTLE_QD_MAX and bv < SETTLE_BOX_V_MAX, qd, bv


def record(sc, pol, tp):
    probe = StatusProbe(pol)
    dt = sc.timestep
    samples, holder = [], {}

    def sample(d):
        samples.append({"t": float(d.time), "q": d.qpos[sc.qadr].copy(), "box_p": d.xpos[sc.box_body].copy(),
                        "box_q": d.xquat[sc.box_body].copy(), "status": probe.last, "ctrl": d.ctrl[sc.act_ids].copy()})

    def due(t):
        return abs(t - len(samples) / FPS) <= dt / 2 + 1e-9

    def cb(m, d):
        holder["m"], holder["d"] = m, d
        if due(d.time):
            sample(d)

    m0 = sc.compile(tp)
    d0 = mujoco.MjData(m0)
    d0.qpos[sc.qadr] = S3.HOME_Q
    d0.ctrl[sc.act_ids] = S3.HOME_Q
    mujoco.mj_forward(m0, d0)
    sample(d0)
    res = S3.run_trial(sc, probe, tp, frame_cb=cb)
    m, d = holder["m"], holder["d"]
    t_end = res.t_end + S3.SETTLE_T + T_TAIL
    while True:
        while d.time < t_end - 1e-9:
            mujoco.mj_step(m, d)
            if due(d.time):
                sample(d)
        ok, qd, bv = settled(sc, m, d)
        if ok or t_end >= T_HARD_END:
            break
        t_end += 0.5
    samples[0]["status"] = probe.changes[0]["status"]
    samples[0]["ctrl"] = samples[1]["ctrl"]
    return probe, res, samples, (qd, bv)


def light_out(light):
    return {k: (r6(v) if isinstance(v, (list, tuple, np.ndarray)) else (round(float(v), 6) if not isinstance(v, str) else v))
            for k, v in light.items()}


def main() -> int:
    scn = S.Scene()
    sc = scn.s3
    fn = E.load_fn(LOCATE)
    frames = {(t["trial_set"], t["trial_index"]): t for t in json.loads(FRAMES_JSON.read_text())["trials"]}
    checks, problems = {}, []

    # ---------------- main#42: locate, score, end to end with a 60 Hz recording
    tr = E.gated_trial(scn, SEED, "main", BOX_I)
    out, _, err = E.call_locate(fn, tr)
    r = E.score(tr, out, err)
    c = stored("main", BOX_I)
    pe, ye = round(r["pos_err_m"] * 1e3, 4), round(r["yaw_err_deg"], 4)
    loc_ok = (r["cls"] == c["cls"] and pe == float(c["pos_err_mm"]) and ye == float(c["yaw_err_deg"]))
    tp = copy.copy(tr.tp)
    tp.T_est = r["T"].copy()
    pol = E.new_policy(scn)
    probe, res, samples, (qd_end, bv_end) = record(sc, pol, tp)
    e2e = {"placed": bool(res.placed), "status": res.status, "place_err_mm": round(res.place_err_m * 1e3, 4),
           "collision": bool(res.collision),
           "limit_bad": int(res.limit_violations) + int(res.invalid_targets)}
    e2e_ok = (str(e2e["placed"]) == c["placed"] and e2e["status"] == c["status"]
              and e2e["place_err_mm"] == float(c["place_err_mm"]) and str(e2e["collision"]) == c["collision"]
              and e2e["limit_bad"] == int(c["limit_bad"]))
    T_obj = np.eye(4)
    T_obj[:3, :3], T_obj[:3, 3] = S3.rot_z(tr.tp.box_yaw), tr.tp.box_pos
    fb = frames[("main", BOX_I)]
    frames_ok_box = all(np.allclose(np.asarray(fb[k]), v, atol=1e-12) for k, v in (
        ("T_base_object_true", T_obj), ("T_base_object_est", r["T"]), ("T_base_cam_true", tr.T_base_cam),
        ("T_base_cam_calibrated", tr.T_base_cam_est), ("K", tr.K)))
    lift = max(s["box_p"][2] for s in samples) - samples[0]["box_p"][2]
    checks["main#42"] = {"locate_matches_trials_csv": loc_ok, "end_to_end_matches_trials_csv": e2e_ok,
                         "poses_match_n4a_gate_frames_json": bool(frames_ok_box),
                         "regenerated": {"cls": r["cls"], "pos_err_mm": pe, "yaw_err_deg": ye, **e2e},
                         "trials_csv": {k: c[k] for k in ("cls", "pos_err_mm", "yaw_err_deg", "placed", "status",
                                                          "place_err_mm", "collision", "limit_bad")},
                         "box_lifted_max_mm_recording": round(lift * 1e3, 3),
                         "end_arm_qd_max_rad_s": round(qd_end, 6), "end_box_speed_m_s": round(bv_end, 6)}
    if not (loc_ok and e2e_ok and frames_ok_box):
        problems.append("main#42")

    # ---------------- empty#40: locate must return None; the policy is not run
    te = E.gated_trial(scn, SEED, "empty", EMPTY_I)
    oe, _, erre = E.call_locate(fn, te)
    re_ = E.score(te, oe, erre)
    ce = stored("empty", EMPTY_I)
    fe = frames[("empty", EMPTY_I)]
    frames_ok_empty = all(np.allclose(np.asarray(fe[k]), v, atol=1e-12) for k, v in (
        ("T_base_cam_true", te.T_base_cam), ("T_base_cam_calibrated", te.T_base_cam_est), ("K", te.K)))
    empty_ok = (oe is None and str(re_["returned"]) == ce["returned"] and re_["cls"] == ce["cls"]
                and ce["status"] == "not_run" and ce["e2e_ran"] == "False")
    checks["empty#40"] = {"locate_returned": None if oe is None else "pose", "matches_trials_csv": bool(empty_ok),
                          "poses_match_n4a_gate_frames_json": bool(frames_ok_empty),
                          "trials_csv": {k: ce[k] for k in ("returned", "cls", "e2e_ran", "status")}}
    if not (empty_ok and frames_ok_empty):
        problems.append("empty#40")

    # ---------------- document
    def cam(t):
        return {"K": r6(t.K), "fovy_deg": round(float(t.fovy_deg), 6), "image_px": [S.WIDTH, S.HEIGHT],
                "T_base_cam_true": r6(t.T_base_cam), "T_base_cam_calibrated": r6(t.T_base_cam_est),
                "convention": "OpenCV camera frame (x right, y down, z forward); MuJoCo camera quat = "
                              "mat2quat(R @ diag(1,-1,-1)), as in eval/N2 (MJ_TO_CV)"}

    def look(t):
        return {"box_rgb": r6(t.colour) if t.has_box else None, "box_rgb_note": "the box colour drawn for this trial "
                "(in empty trials a colour is drawn but no box is rendered)", "lighting": light_out(t.light),
                "lighting_note": "key light = scene.xml's directional light: dir, diffuse [key]*3, specular 0.2; "
                "headlight diffuse [fill]*3, ambient [ambient]*3; box material specular/shininess as listed, reflectance 0"}

    traj = {"status_changes": probe.changes,
            "t": r6([s["t"] for s in samples]), "qpos": r6([s["q"] for s in samples]),
            "box_pos": r6([s["box_p"] for s in samples]), "box_quat_wxyz": r6([s["box_q"] for s in samples]),
            "status": [s["status"] for s in samples], "ctrl": r6([s["ctrl"] for s in samples])}
    Te = r["T"]
    visual = {
        "robot_model": "sim/models/so101/scene.xml (vendored, unmodified)",
        "table": {"type": "box", "half_size_m": [0.35, 0.45, 0.015], "centre_m": [0.15, 0.0, -0.015], "top_z_m": 0.0,
                  "rgba": [*S.TABLE_RGB.tolist(), 1.0]},
        "target_zone": {"type": "cylinder", "radius_m": float(S3.PLACE_TOL), "half_height_m": 0.0005,
                        "centre_m": r6([tp.target[0], tp.target[1], S3.TABLE_TOP_Z + 0.0005]),
                        "rgba": [0.1, 0.8, 0.2, 0.5], "collides": False,
                        "note": "drawn in the N3 sim scene only; the N4a camera image has no target-zone marker"},
        "floor": {"type": "plane", "z_m": -0.75, "material": "groundplane from scene.xml (checker), as in N3"},
        "skybox": "gradient rgb1 [0.3, 0.5, 0.7] rgb2 [0, 0, 0] (scene.xml)",
    }
    doc = {
        "note": ("Illustration, not gate data. Regenerated from the gate seed (run " + RUN_ID + ") with the unchanged "
                 "N4a harness; the locator was re-run on the regenerated calibrated-camera image and main#42's estimate "
                 "was run through the pinned N3 policy exactly as in the gate. EGL rendering is not bit-exact: the camera "
                 "images may differ from the gate's by a few pixels of one grey level (the physics replay is CPU and "
                 "deterministic). Any number shown on screen must match trials.csv: use numbers_for_screen, which is "
                 "copied from trials.csv with its column names. Pose convention: base frame = world, metres, radians, "
                 "T_base_object = box centre (Decision 13), matrices row-major 4x4. Sampling: the physics step (0.005 s) "
                 "nearest each 1/60 s grid point; t is that step's sim time. After the status change, the gate holds the "
                 "last command 0.5 s; the recording keeps holding it until the scene has settled (tail = illustration)."),
        "numbers_for_screen": {
            "source": f"results/N4a/{RUN_ID}/trials.csv, role=locate, camera=calibrated",
            "main#42": {"pos_err_mm": {"value": c["pos_err_mm"], "column": "pos_err_mm"},
                        "yaw_err_deg": {"value": c["yaw_err_deg"], "column": "yaw_err_deg"},
                        "place_err_mm": {"value": c["place_err_mm"], "column": "place_err_mm"},
                        "status": {"value": c["status"], "column": "status"},
                        "placed": {"value": c["placed"], "column": "placed"},
                        "collision": {"value": c["collision"], "column": "collision"}},
            "empty#40": {"returned": {"value": ce["returned"], "column": "returned"},
                         "status": {"value": ce["status"], "column": "status"}},
            "clip_label_check": f"'found: 0.57 mm off' = pos_err_mm {c['pos_err_mm']} rounded to 2 decimals",
        },
        "source": {"run_id": RUN_ID, "seed": SEED, "camera": "calibrated", "locate": LOCATE, "locate_commit": "4d7d8ef",
                   "n3_policy": "vrc.pickplace:PickPlacePolicy", "n3_policy_commit": S.PINNED["pickplace"][0]
                   if hasattr(S, "PINNED") else "b9de379",
                   "export_commit_base": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                                        text=True, cwd=REPO).stdout.strip(),
                   "mujoco": mujoco.__version__, "numpy": np.__version__,
                   "top_half_images": {"main#42": "n4a_gate_box_trial.png", "empty#40": "n4a_gate_empty_trial.png",
                                       "poses_json": "n4a_gate_frames.json"}},
        "main_42": {
            "trial_seed_sequence": E.seq(SEED, 0, BOX_I),
            "camera": cam(tr), **look(tr),
            "camera_image_arm_q_rad": r6(S.PARK_Q),
            "camera_image_arm_note": ("the camera image (top half) shows the arm PARKED (park_q); the N3 trial (bottom "
                                      "half) starts from N3's home pose (start_q_rad), as in the gate"),
            "scene": {"units": "metres, radians, seconds, kilograms", "joint_order": S3.JOINTS,
                      "box_size_xyz_m": r6(tp.size),
                      "box_size_note": "full side lengths; box x = across the grip (width), y = other horizontal side, z = up",
                      "box_initial_pos_m": r6(tp.box_pos), "box_initial_yaw_rad": round(float(tp.box_yaw), 6),
                      "box_initial_quat_wxyz": r6(S3.mat2quat(S3.rot_z(tp.box_yaw))),
                      "T_base_object_true": r6(T_obj), "T_base_object_est": r6(Te),
                      "T_base_object_est_yaw_rad": round(float(np.arctan2(Te[1, 0], Te[0, 0])), 6),
                      "box_mass_kg": round(float(tp.mass), 6), "box_friction": round(float(tp.friction), 6),
                      "place_target_m": r6(tp.target), "place_tolerance_m": float(S3.PLACE_TOL),
                      "table_height_m": float(S3.TABLE_TOP_Z), "start_q_rad": r6(S3.HOME_Q),
                      "sample_rate_hz": FPS, "n_samples": len(traj["t"]), "duration_s": round(traj["t"][-1], 6),
                      "physics_timestep_s": sc.timestep, "control_dt_s": S3.CONTROL_DT, "settle_hold_s": S3.SETTLE_T,
                      "joint_noise_sigma_deg": S3.JOINT_SIGMA_DEG, "visual": visual},
            "trajectory": traj,
        },
        "empty_40": {
            "trial_seed_sequence": E.seq(SEED, 1, EMPTY_I),
            "camera": cam(te), **look(te),
            "arm_q_rad": r6(S.PARK_Q), "arm_note": "parked for the whole trial; no trajectory",
            "table_height_m": float(S3.TABLE_TOP_Z),
            "table": visual["table"], "box_present": False,
            "locate_result": None,
            "why_no_motion": "locate returned None (no box), so the N3 policy was not run (status 'not_run' in trials.csv)",
        },
        "checks": checks,
    }
    OUT.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False))
    print(json.dumps({"checks": checks, "status_changes": probe.changes, "n_samples": len(traj["t"]),
                      "duration_s": traj["t"][-1], "size_bytes": OUT.stat().st_size}, indent=1))
    print("EXPORT CHECKS:", "OK" if not problems else f"NOT OK {problems}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
