#!/usr/bin/env python3
"""N3 self-test measurements (evaluator-owned, never part of a gate).

1. Actuators: type, gains, ranges; step response of each joint to a +0.1 rad target change.
2. Gripper: fingertip gap versus the gripper angle; q[5] when closed on nothing and on boxes.
3. Detector checks: tiny policies that must trip the collision, joint-limit, invalid-target and
   "held, not placed" detectors.

    python eval/N3/selftest_measure.py --out <scratch dir>
Writes measure.json there and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.N3 import reference_scripted as ref  # noqa: E402
from eval.N3 import scene as S  # noqa: E402

GRIP_CMD_CLOSED = -0.17


def actuators(sc: S.Scene) -> dict:
    m = sc.policy_model
    out = {}
    for name, a in zip(S.JOINTS, sc.act_ids):
        j = sc.jids[S.JOINTS.index(name)]
        out[name] = {
            "type": "position" if (m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
                                   and m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
                                   and abs(m.actuator_biasprm[a, 1] + m.actuator_gainprm[a, 0]) < 1e-9) else "other",
            "transmission": "joint" if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT else "other",
            "joint_type": "hinge" if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE else "other",
            "gear": float(m.actuator_gear[a, 0]), "kp": float(m.actuator_gainprm[a, 0]),
            "kv": float(-m.actuator_biasprm[a, 2]), "forcerange": m.actuator_forcerange[a].tolist(),
            "ctrlrange": m.actuator_ctrlrange[a].tolist(), "joint_range": m.jnt_range[j].tolist(),
        }
    # step response: from home, each joint target +0.1 rad (gripper: +0.1 too), 1.5 s
    d = mujoco.MjData(m)
    for k, name in enumerate(S.JOINTS):
        mujoco.mj_resetData(m, d)
        d.qpos[sc.qadr] = S.HOME_Q
        d.ctrl[sc.act_ids] = S.HOME_Q
        d.qpos[sc.box_qadr:sc.box_qadr + 3] = [0.5, 0.35, 0.0138]
        d.qpos[sc.box_qadr + 3] = 1.0
        mujoco.mj_forward(m, d)
        for _ in range(200):
            mujoco.mj_step(m, d)
        q_before = d.qpos[sc.qadr[k]]
        d.ctrl[sc.act_ids[k]] = S.HOME_Q[k] + 0.1
        for _ in range(300):
            mujoco.mj_step(m, d)
        out[name]["step_+0.1rad"] = {"q_before": float(q_before), "q_after": float(d.qpos[sc.qadr[k]]),
                                     "moved_rad": float(d.qpos[sc.qadr[k]] - q_before),
                                     "final_error_rad": float(d.qpos[sc.qadr[k]] - d.ctrl[sc.act_ids[k]])}
    return out


def gripper_gap(sc: S.Scene) -> list:
    """Fingertip gap along site z: moving fingertip pads vs fixed fingertip pads (surfaces), and how far
    the moving tip is pulled back along the approach axis (site x; positive = beyond the site)."""
    m = sc.policy_model
    d = mujoco.MjData(m)
    fixed = [m.geom(n).id for n in ("fixed_jaw_sph_tip1", "fixed_jaw_sph_tip2", "fixed_jaw_sph_tip3")]
    moving = [m.geom(n).id for n in ("moving_jaw_sph_tip1", "moving_jaw_sph_tip2", "moving_jaw_sph_tip3")]
    rows = []
    for qg in [-0.174533, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.7453292]:
        d.qpos[:] = 0.0
        d.qpos[sc.qadr[5]] = qg
        d.qpos[sc.box_qadr:sc.box_qadr + 3] = [0.5, 0.35, 0.5]
        d.qpos[sc.box_qadr + 3] = 1.0
        mujoco.mj_kinematics(m, d)
        Rs, ps = d.site_xmat[sc.site].reshape(3, 3), d.site_xpos[sc.site]
        fz = max(float((Rs.T @ (d.geom_xpos[g] - ps))[2]) + m.geom_size[g, 0] for g in fixed)
        mv = [Rs.T @ (d.geom_xpos[g] - ps) for g in moving]
        mz = min(float(v[2]) - m.geom_size[g, 0] for v, g in zip(mv, moving))
        mx = float(np.mean([v[0] for v in mv]))
        rows.append({"q5": qg, "tip_gap_m": mz - fz, "moving_tip_along_approach_m": mx,
                     "fixed_tip_along_approach_m": float(np.mean([(Rs.T @ (d.geom_xpos[g] - ps))[0] for g in fixed]))})
    return rows


def closed_readings(sc: S.Scene, rng) -> dict:
    """q[5] after commanding GRIP_CMD_CLOSED, on nothing and on boxes of width 0.015 / 0.0225 / 0.030 / 0.040
    (box grasped at the reference's top-down grasp pose, then lifted 5 cm and held 1 s)."""
    out = {}
    sig = np.radians(S.JOINT_SIGMA_DEG)

    def settle_read(m, d, n_hold=200):
        for _ in range(n_hold):
            mujoco.mj_step(m, d)
        true = float(d.qpos[sc.qadr[5]])
        noisy = true + rng.normal(0.0, sig, size=500)
        return true, float(noisy.min()), float(noisy.max())

    m = sc.policy_model
    d = mujoco.MjData(m)
    d.qpos[sc.qadr] = S.HOME_Q
    d.ctrl[sc.act_ids] = S.HOME_Q
    d.qpos[sc.box_qadr:sc.box_qadr + 3] = [0.5, 0.35, 0.0138]
    d.qpos[sc.box_qadr + 3] = 1.0
    mujoco.mj_forward(m, d)
    d.ctrl[sc.act_ids[5]] = GRIP_CMD_CLOSED
    t, lo, hi = settle_read(m, d, 300)
    out["nothing"] = {"q5_true": t, "q5_noisy_min_of_500": lo, "q5_noisy_max_of_500": hi}
    for w in (0.015, 0.0225, 0.030, 0.040):
        for h, mass in ((0.015, 0.010), (0.040, 0.050)):
            tp = S.TrialParams(kind="measure", index=0, size=np.array([w, 0.025, h]), mass=mass, friction=0.9,
                               box_pos=np.array([0.22, 0.03, h / 2]), box_yaw=0.4,
                               target=np.array([0.2, -0.1, 0.0]), T_est=np.eye(4), joint_sigma_deg=0.0)
            m = sc.compile(tp)
            d = mujoco.MjData(m)
            T = S.grasp_frame(np.array([0.22, 0.03]), 0.4, w, S.grasp_height(h), 1.0)
            q5, _, _ = S.ik6(m, T[:3, 3], T[:3, :3], [S.vrc_ik.solve(m, T[:3, 3], T[:3, 0], S.HOME_Q[:5])])
            d.qpos[sc.qadr] = np.r_[q5, 0.6]
            d.ctrl[sc.act_ids] = np.r_[q5, 0.6]
            mujoco.mj_forward(m, d)
            for _ in range(100):
                mujoco.mj_step(m, d)
            d.ctrl[sc.act_ids[5]] = GRIP_CMD_CLOSED
            for _ in range(200):
                mujoco.mj_step(m, d)
            q_up, _, _ = S.ik6(m, T[:3, 3] + [0, 0, S.LIFT_DZ], T[:3, :3], [q5])
            for i in range(200):
                a = min(1.0, i / 100)
                d.ctrl[sc.act_ids[:5]] = (1 - a) * q5 + a * q_up
                mujoco.mj_step(m, d)
            t, lo, hi = settle_read(m, d)
            Rs, ps = d.site_xmat[sc.site].reshape(3, 3), d.site_xpos[sc.site]
            rel = Rs.T @ (d.xpos[sc.box_body] - ps)
            out[f"w{w:.4f}_h{h:.3f}_m{mass:.3f}"] = {
                "q5_true": t, "q5_noisy_min_of_500": lo, "q5_noisy_max_of_500": hi,
                "box_lifted_m": float(d.xpos[sc.box_body][2] - h / 2), "box_centre_site_z_m": float(rel[2])}
    return out


# ---------------------------------------------------------------- detector checks
class _Base(ref.ReferenceScriptedPolicy):
    pass


class _GoToPolicy:
    """Moves from home to GOAL in 2 s (quintic), holds 1 s, then says done."""
    GOAL = S.HOME_Q

    def __init__(self, model):
        pass

    def reset(self, task):
        pass

    def act(self, obs):
        a = ref._smooth(obs["t"] / 2.0)
        self.t = obs["t"]
        return (1 - a) * S.HOME_Q + a * np.asarray(self.GOAL, float)

    def status(self):
        return "done" if getattr(self, "t", 0.0) >= 3.0 else "running"


class SweepIntoTablePolicy(_GoToPolicy):
    """Arm swept down with the wrist bent up, so the lower arm (not a jaw) meets the table first.
    (Swept down with the wrist straight, the fixed jaw lands on the table first and props the arm up:
    jaw-table contact is allowed, so that pose is not a collision.)"""
    GOAL = [0.0, 1.5, 0.0, -1.6, 0.0, 0.6]


class FoldIntoSelfPolicy(_GoToPolicy):
    """Elbow and wrist folded back until the wrist and gripper hit the shoulder / upper arm."""
    GOAL = [0.0, -1.2, 1.69, 1.65, 0.0, 0.6]


class OutOfLimitsPolicy(_Base):
    """Reference script, but every 50th target has the gripper 0.01 rad above its upper limit."""
    def act(self, obs):
        q = super().act(obs)
        if int(round(obs["t"] / 0.02)) % 50 == 0:
            q[5] = self.hi[5] + 0.01
        return q


class Float32Policy(_Base):
    def act(self, obs):
        return super().act(obs).astype(np.float32)


class NeverReleasePolicy(_Base):
    """Carries the box to the zone, lowers it, never opens, says done (box held above the zone)."""
    def reset(self, task):
        super().reset(task)
        c = ref.GRIP_CLOSE
        self.segments = [s if i < 6 else (s[0], s[1], c, c, s[4]) for i, s in enumerate(self.segments)]


class GiveUpPolicy:
    """Says "failed" immediately (honest: nothing was placed)."""
    def __init__(self, model):
        pass

    def reset(self, task):
        pass

    def act(self, obs):
        return S.HOME_Q.copy()

    def status(self):
        return "failed"


def detectors(sc: S.Scene, seed: int = 4242, n: int = 5) -> dict:
    out = {}
    for cls in (SweepIntoTablePolicy, FoldIntoSelfPolicy, OutOfLimitsPolicy, Float32Policy, NeverReleasePolicy, GiveUpPolicy):
        pol = cls(sc.compile(None))
        rs = [S.run_trial(sc, pol, S.make_trial(sc, [seed, 9, i], "main", i)) for i in range(n)]
        out[cls.__name__] = {
            "trials": n, "placed": sum(r.placed for r in rs), "collision_trials": sum(r.collision for r in rs),
            "first_collision": next((r.collision_first for r in rs if r.collision), ""),
            "limit_violations": sum(r.limit_violations for r in rs), "invalid_targets": sum(r.invalid_targets for r in rs),
            "first_bad_target": next((r.first_bad_target for r in rs if r.first_bad_target), ""),
            "status": sorted({r.status for r in rs}),
            "false_done": sum(r.status == "done" and not r.placed for r in rs),
            "touching_arm_at_end": sum(r.touching_arm for r in rs),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sc = S.Scene()
    res = {"physics_timestep_s": sc.timestep, "substeps_per_control": sc.n_sub,
           "actuators": actuators(sc), "gripper_gap": gripper_gap(sc),
           "closed_readings": closed_readings(sc, np.random.default_rng(5)),
           "detectors": detectors(sc), "geoms": {
               "jaw": sorted(sc.policy_model.geom(g).name or f"{sc.policy_model.body(sc.policy_model.geom_bodyid[g]).name}/geom{g}" for g in sc.jaw_geoms),
               "non_jaw": sorted(sc.policy_model.geom(g).name or f"{sc.policy_model.body(sc.policy_model.geom_bodyid[g]).name}/geom{g}" for g in sc.nonjaw_geoms)}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "measure.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
