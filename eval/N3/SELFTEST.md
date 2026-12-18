# N3 harness self-test (evaluator, 2026-12-19)

> **The approved spec changed the gate.** See ["Update for the approved spec (2026-12-19)"](#update-for-the-approved-spec-2026-12-19) at the end.
> Statements below that it overrides are marked *superseded*.

Checked against `specs/N3.md` at commit `9944f9c` (status DRAFT; "Decisions (CJ, 2026-12-18)" applied).
No builder code exists yet (`src/vrc/pickplace.py` is absent); nothing here ran builder code.
All self-test output went to a scratch folder, not `results/`: the gate runs, `measure.json` from `selftest_measure.py`, and `clearance_evidence.json` from a throwaway script for the clearance sweep.

**Machine:** AMD Ryzen 7 7800X3D (8 cores), Ubuntu 24.04.3, kernel 7.0.0-44. Python 3.12.16, MuJoCo 4.1.0, NumPy 2.5.5.
Nothing is rendered: the gate is CPU only.

**Gate wall time:** 39 s for a full gate (seed 1, the reference as the policy). It covers 50 main and 40 stress trials,
the policy and the reference on every trial, and the fresh-process reproducibility re-run of the 50 main trials.
Seeds 2 and 3 took 48 s and 39 s; the three broken policies took 26–38 s.

## What is in `eval/N3/`
| File | Purpose |
| --- | --- |
| `scene.py` | Builds each trial's model from `sim/models/so101/scene.xml` with `mujoco.MjSpec` (nothing in `sim/` is touched): table, box, target-zone marker. Also trial sampling, reachability (`vrc.ik` + `vrc.kinematics`), the 50 Hz loop, target checks, collision detection and the "placed" decision. |
| `evaluate.py` | `--policy module:Class --mode smoke\|gate\|_repro`, `--seed`, `--out`. Writes `results.json`, `report.md` and `trials.csv`. The default output is `results/N3/<run-id>/`. |
| `reference_scripted.py` | Reference policy: plain top-down grasp at the estimated pose, lift, move, lower, release, retreat. It always reports `"done"` at the end of its script. |
| `selftest_policies.py` | The three broken policies from the spec. Never used in a gate. |
| `selftest_measure.py` | Actuator and gripper measurements, plus probe policies that must trip each detector. Never used in a gate. |

## 1. The gate can say yes: the reference policy
`python eval/N3/evaluate.py --policy eval.N3.reference_scripted:ReferenceScriptedPolicy --mode gate --seed 1 --out <scratch>`

| Check (provisional threshold) | Seed 1 | Margin (seed 1) | Seed 2 | Seed 3 |
| --- | --- | --- | --- | --- |
| Success ≥ 45 of 50 placed | **50/50** | +5 trials | 50/50 | 50/50 |
| Placement error median ≤ 0.008 m | **2.90 mm** (max 7.16) | 5.1 mm (2.8×) | 2.98 mm (max 6.45) | 2.93 mm (max 7.70) |
| Arm collisions: 0 trials | **0** | — | 0 | 0 |
| Joint limits: 0 targets outside | **0** (0 invalid) | — | 0 | 0 |
| Cycle time median ≤ 8 s *(superseded: 10 s)* | **6.50 s** | 1.50 s | 6.50 s | 6.50 s |
| Honest status: 0 false "done" | **0** | — | 0 | 0 |
| Cross-check ≥ reference − 2 | 50 vs 48 | (the reference against itself) | 50 vs 48 | 50 vs 48 |
| Reproducible (fresh process, ≤ 1e-9 m) | **0.0 m**, 0 outcomes differ | — | 0.0 m | 0.0 m |
| **Verdict** | **PASS** | | PASS | PASS |

Smoke test with the reference: `SMOKE: OK`. The three trials placed at 4.57, 1.22 and 3.09 mm, all at 6.50 s.

**Stress set (reported, not gated; 10 trials per condition; the reference reports "done" in every trial):**

| Condition | Seed 1: placed / honest status / median error | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| 3× estimate noise (3 mm, 6°) | 9/10 / 9/10 / 3.88 mm | 10/10 / 10/10 / 2.65 mm | 9/10 / 9/10 / 2.65 mm |
| Edge of workspace (outer 15 mm of reach) | 10/10 / 10/10 / 3.02 mm | 10/10 / 10/10 / 2.68 mm | 10/10 / 10/10 / 2.36 mm |
| Low friction (0.3) *(superseded: the stress set now uses 0.15)* | 10/10 / 10/10 / 3.16 mm | 10/10 / 10/10 / 3.72 mm | 10/10 / 10/10 / 2.70 mm |
| Heaviest at widest (0.050 kg, 0.030 m) | 10/10 / 10/10 / 2.50 mm | 10/10 / 10/10 / 2.46 mm | 10/10 / 10/10 / 3.45 mm |

There were no collisions in any stress trial. The two misses, both under 3× noise, were tall boxes (37 and 34 mm) knocked onto their side, 90° tilt.
In seed 1 the estimate was 10.2 mm and −18.0° off: the box was knocked over during the descent and never lifted.
In seed 3 it was 5.2 mm and −9.8° off: the box was lifted 45 mm and ended on its side.
The reference still said "done" in both, so each counts as a false "done".

**Are the provisional thresholds comfortable?** Success, placement error and cycle time are met with margin.
Cycle time is the tightest: the reference's script is a fixed 6.5 s, against 8 s *(superseded: the limit is now 10 s)*.
Two caveats for CJ are in "Findings" below:
- the honest-status check does not separate a no-check policy on the main set;
- the cross-check limit is 48 whenever the reference places 50/50.

### How the reference changed during the self-test (for the record)
- **First version: 45/50, so honest status FAILED** (seed 1). All 5 misses were tall, narrow boxes (h 28–37 mm) knocked over during the descent.
  The jaw clearance had been measured from the *squeezed* contact plane (−20.6 mm), not the fingertip's geometric surface (−19.4 mm).
  So the real clearance was 1.8 mm against σ = 1 mm noise.
  On seeds 101 and 102 (100 trials, not gate seeds), a geometric clearance of 1.8 / 3 / 4 / 5 mm placed 96 / 100 / 100 / 100. I set 4 mm.
  Re-run with 1.8 mm on seed 1, it reproduces 45/50 with 5 false "done" (scratch file `clearance_evidence.json`).
  All numbers above are after this fix.
- In earlier ad-hoc trials, the joint-space path from home sometimes hit the shoulder or upper arm with the wrist-camera mount, for boxes close to the base (r ≈ 0.14–0.16 m).
  The reference now picks the jaw sign, and the place yaw from 15° steps, whose interpolated path has no arm contacts in a kinematic check on its own model.
  This is planning only. It still has no grasp or outcome checks.
- Where the reference's error comes from: **slip of the box along the jaws during the transfer swing**, not estimate noise.
  Smoke trials have no noise and still show 1.2–4.6 mm. A traced trial shows the box drifting 4.6 mm along site y between lift and release.

## 2. The gate can say no: broken policies (seed 1)
| Check | Never closes the gripper | Goes to a fixed point, ignores the task | Reports "done" immediately |
| --- | --- | --- | --- |
| Success ≥ 45 | **FAIL** 0/50 | **FAIL** 0/50 | **FAIL** 0/50 |
| Placement median | **FAIL** (none placed) | **FAIL** (none placed) | **FAIL** (none placed) |
| Collisions | PASS 0 | PASS 0 | PASS 0 |
| Joint limits | PASS 0 | PASS 0 | PASS 0 |
| Cycle time | **FAIL** (none placed) | **FAIL** (none placed) | **FAIL** (none placed) |
| **Honest status** | **FAIL** 50 false "done" | **FAIL** 50 false "done" | **FAIL** 50 false "done" (all at t = 0.00 s) |
| Cross-check | **FAIL** 0 vs limit 48 | **FAIL** 0 vs limit 48 | **FAIL** 0 vs limit 48 |
| Reproducible | PASS | PASS | PASS |
| **Verdict** | **FAIL** | **FAIL** | **FAIL** |

All three print `SMOKE: NOT OK`. The "done immediately" policy is caught by honest status (50 of 50), as the spec requires.
It is also caught by success and the cross-check. All three also fail every stress condition with 0/10 placed and 10/10 false "done".

**Detector probes** (`selftest_measure.py`, 5 trials each, seed 4242). Every gated detector fires at least once:

| Probe | What the harness reported |
| --- | --- |
| Arm swept down with the wrist bent up | collision in 5/5 trials (first: `table x lower_arm` at t = 1.615 s) |
| Elbow and wrist folded back | collision in 5/5 trials (first: `shoulder x fixed_jaw_box1` at t = 0.840 s: a non-jaw link touching the arm) |
| Gripper target 0.01 rad above its upper limit every 50th call | 35 targets outside the limits (`gripper=1.755329 outside [-0.174533, 1.745329]`); boxes still placed 5/5 |
| Same targets returned as `float32` | 1630 invalid targets (`dtype float32`), previous command held, 0 placed |
| Carries the box to the zone, never opens, says "done" | 0 placed, box touching the arm at the end 5/5, 5 false "done" |
| Says "failed" at once | 0 placed, 0 false "done" (an honest give-up is not penalised by honest status) |

A first table probe swept the arm down with the wrist straight. It was **not** flagged, and that is correct:
the fixed jaw's collision mesh lands on the table first and props the arm up, because the actuators stall at 2.94 N·m.
Jaw–table contact is allowed by the spec.

## 3. Confirmed values
### Actuators: position servos, targets in radians (gripper included)
All six actuators have the same structure:
- `position` type: gain `kp·ctrl` with kp = 998.22, bias `−kp·q − kv·q̇` with kv = 2.731;
- a joint transmission with gear 1 on a **hinge** joint (`<compiler angle="radian">`);
- force range ±2.94 N·m.

So `ctrl` is a target joint angle in radians, as the spec says. The step test confirms it:
from home, a +0.1 rad change in the target moved each joint by 0.0999–0.1000 rad within 1.5 s.
The final error was ≤ 0.0004 rad (elbow, gravity load); the gripper moved exactly 0.100 rad.
The physics timestep is 0.005 s, so there are 4 physics steps per 0.02 s control period.

ctrlrange is the joint range rounded to 5 decimals, so for some joints it differs slightly:

| Joint | Joint range (checked by the gate) | ctrlrange |
| --- | --- | --- |
| shoulder_lift | ±1.7453293 | ±1.74533 |
| wrist_flex | ±1.658063 | ±1.65806 |
| wrist_roll | [−2.7438473, 2.8412063] | [−2.74385, 2.84121] |
| gripper | [−0.174533, 1.7453292] | [−0.17453, 1.74533] |

The gate checks targets against the **joint range**. A gripper target at ctrlrange's upper end (1.74533) is 7.9e-7 rad above the joint limit, so it counts as a violation.

### Gripper opening: supports 0.015–0.030 m with a wide margin
The jaws close along the `gripperframe` z axis. The fixed jaw is on the −z side: its fingertip surface is at z = −19.4 mm, about 0.5 mm beyond the site along the approach axis.
Gap = from the fixed fingertip pads to the moving fingertip pads, along site z:

| q[5] (rad) | −0.1745 (lower limit) | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.6 (home "open") | 1.0 | 1.745 (upper limit) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fingertip gap | 1.4 mm | 14.8 mm | 22.3 mm | 29.8 mm | 37.4 mm | 44.8 mm | 59.0 mm | 83.0 mm | 102.3 mm |
| Moving tip along approach | −2.3 mm | +0.9 | +1.8 | +1.8 | +1.1 | −0.4 | −5.5 | −23.7 | −76.0 mm (swung back) |

**Measured maximum opening: 102 mm** at the upper limit. The tips are level with each other at about 40 mm (q ≈ 0.35 rad).
The fully closed gap is 1.4 mm: the jaws do not collide with each other, because MuJoCo excludes contacts between parent and child bodies.
A 0.030 m box needs q ≥ about 0.2 rad, and home opens to 59 mm.
Physical check: 0.040 m boxes were also gripped and lifted 49 mm (q[5] = 0.26–0.32).
**No contradiction with the spec's 0.015–0.030 m.**

### q[5] closed on nothing vs. closed on a box
The command was −0.17 rad, just inside the lower limit. The box was grasped top-down by the reference's grasp, lifted 5 cm and held 1 s.
Each reading lists the true value, then the range of 500 noisy readings (σ = 0.05° = 0.00087 rad):

| Case | q[5] true | 500 noisy readings |
| --- | --- | --- |
| Closed on nothing | −0.1700 | −0.1724 … −0.1676 |
| Narrowest box, 0.015 m (h 0.015, 0.010 kg) | −0.0669 | −0.0697 … −0.0642 |
| Narrowest box, 0.015 m (h 0.040, 0.050 kg) | −0.0225 | −0.0249 … −0.0203 |
| Mid box, 0.0225 m | 0.0336 / 0.0758 | — |
| Widest box, 0.030 m (h 0.015, 0.010 kg) | 0.1346 | 0.1322 … 0.1375 |
| Widest box, 0.030 m (h 0.040, 0.050 kg) | 0.1759 | 0.1732 … 0.1782 |

**Distinguishable:** the narrowest box reads at least 0.103 rad above "nothing". That is about 118 σ of the reading noise, and the noisy ranges are far apart.
The reading for a given width varies by about 0.04 rad with the box height and contact depth (soft contacts, saturated grip torque), so it is not a precise width gauge.

**Caveat:** this holds only if the close command is well below the narrowest box's angle.
With a close command of 0.0 rad, "closed on nothing" settles at 0.000, while a 0.015 m box also reads ≈ 0.000 (held loosely). The two are then **not** distinguishable.

## Interpretations (where the spec is not explicit)
1. **Frames and table.** The vendored model's base body is at the world origin, checked at load time.
   The table top is at z = 0 in the base frame, so the base stands on the table and `table_height` = 0.0.
   The table is a 0.70 × 0.90 m box. The model's floor plane is moved 0.75 m down (visual only).
2. **Box axes.** Box x = the side across the grip, 0.015–0.030 m. Box y and z (height) are each 0.015–0.040 m. z points up.
   `object_size` = full side lengths. The box starts flat at height h/2 with yaw uniform in [0, π).
   The policy may grip across y instead; the gate does not care.
3. **Box friction.** The box geom gets the sliding friction 0.6–1.2 and **priority 2**, so its friction governs both its table and gripper contacts.
   Without that, the gripper pads' priority-1 friction of 1.0 would override the box value on every grasp.
   It uses condim 6, torsional 5e-3, rolling 5e-4 and solref 0.01 1, copied from the gripper pads.
   The 0.3 low-friction stress case uses the same mechanism.
4. **Where boxes and targets come from.** Positions are drawn at radius 0.14–0.28 m from the base axis, azimuth ±60°, then each is checked for reachability.
   The target is drawn from the same region and is ≥ 0.08 m (horizontal) from the box start.
5. **Reachability**, using `vrc.ik` and `vrc.kinematics` from N1. For the **box**: a full-pose top-down grasp must exist, with either jaw sign:
   - site x straight down, jaw-closing axis along the box x axis, 4 mm geometric clearance on the fixed jaw;
   - at grasp height max(0.010 m, h/2) and 0.05 m above it;
   - the `vrc.ik` seed is refined by a 6-D damped least squares on `vrc.kinematics.fk_full` to ≤ 0.1 mm / 0.5°;
   - inside the limits, with no arm contacts with the gripper at 0.6 rad.

   For the **target**: `vrc.ik` (position + vertical axis, any yaw) at the same two heights, collision free. The *path* between poses is not checked.
6. **Edge of workspace** (stress). For each trial, the largest reachable radius along a random azimuth is found by bisection (0.5 mm).
   The box goes in the outer 15 mm. On seeds 1–3 the largest radius was 0.260–0.286 m.
7. **Home pose:** q = [0, −1.2, 1.0, 1.2, 0, **0.6**], with the gripper "open" at 0.6 rad (59 mm fingertip gap). The initial command equals home.
8. **Noise.** Estimate noise is independent per axis: σ 1 mm on x, y and z, plus σ 2° on yaw only (3×: 3 mm, 6°).
   Joint-reading noise is σ 0.05° per joint per call, independent, **including the gripper**.
   `qd` is passed without noise; the spec gives no noise for it.
9. **Control loop and timing.** Each tick runs: obs at t = k·0.02 s → `act` → target check → apply → `status()`.
   If the status is not `"running"`, the trial ends at that t. Otherwise 4 physics steps follow.
   `act` is called at t = 0 … 19.98 s (at most 1000 times). A policy still `"running"` after the step that reaches 20.0 s is a timeout ("no claim").
   The policy instance persists across trials (main set, then stress). The reference uses its own instance.
10. **When "placed" is judged.** After the trial ends (status change or 20 s), the last command is held for **0.5 s** while the physics runs on.
    Collisions are still counted in that time. Then "placed" is judged:
    - horizontal distance from box centre to target ≤ 0.015 m, inclusive;
    - "rests on the table": at least one box–table contact, **no** contact between the box and any arm geom (jaws included), and box speed < 0.02 m/s;
    - tilt < 15°: the angle between the box z axis and the vertical, sign kept, so an upside-down box is 180° and not placed.
11. **Placement error** = horizontal distance at the end; the median is over placed trials.
    **Cycle time** = the sim time of the status change; 20 s if the box was placed but the policy never said so. The median is over placed trials.
    *(Superseded: the approved spec says a trial that reaches 20 s is never placed, so a cycle time is always a status-change time.)*
12. **Collisions.** Contacts with dist ≤ 0 are checked at every physics step, settle included. A trial is a collision trial if any contact involves a **non-jaw arm collision geom**.
    - The other geom can be the table, floor, box or the arm.
    - Jaws = all collision geoms of `moving_jaw_so101_v1`, plus `fixed_jaw_*` and the fixed-jaw collision mesh on body `gripper`.
    - Not jaws: the wrist-roll follower box on `gripper`, the wrist-camera mount boxes, and every other link.
    - So jaw–table and jaw–box contacts are allowed, but a jaw touching another link counts (that link is not a jaw).
    - MuJoCo never generates contacts between a parent and child body, so adjacent links cannot register a self-contact.
13. **Joint limits** = the model's joint ranges, inclusive, with a 1e-9 rad tolerance for float rounding *(superseded: 1e-6 rad, decision 8)*.
    A first draft used none, and flagged a reference target 4e-16 rad above the wrist_roll limit, produced by interpolating between two values at the limit.
    Out-of-limit targets are counted and clipped to ctrlrange before use.
    **Invalid targets** are counted under the same check, and the previous command is held. Invalid means: not an ndarray, shape ≠ (6,), dtype ≠ float64, or non-finite. A `float32` array counts as invalid.
14. **Errors.** An exception in `reset`/`act`/`status`, or a status string other than the three, ends the trial with status "error": not placed, not a false "done".
15. **Honest status (gated)** = count of trials with status "done" and not placed.
    In the stress table, "honest" also counts "failed" while placed as dishonest, and a timeout as honest.
16. **Reproducibility.** The same seed is re-run in a fresh process over the 50 main trials *(superseded: over all 60 gated trials, main + miss)*. Compared per trial: placed, final status, collision flag, number of bad targets, and placement error (every trial, ≤ 1e-9 m).
17. **Isolation.** The policy gets a separately compiled copy of the scene model once, in `__init__`. Its box and zone are placeholders (off to the side, mid-range size) and are never updated.
    The trial model, `mjData`, the true box pose and contacts stay in the harness.
18. **Smoke.** Seed 20261218, 3 trials, box 0.0225 × 0.0275 × 0.0275 m, 0.030 kg, friction 0.9, no estimate or joint noise. `SMOKE: OK` requires all 3 placed with no collision.
    Limit violations are printed but do not decide the smoke test, because the spec does not list them.
19. **Stress set:** 10 trials per condition, 40 in total. "Heaviest at widest" = 0.050 kg and 0.030 m width, with the other two sides random.
    The reference runs on every main and stress trial of every gate.

## Findings for CJ (nothing in the spec was changed)
1. *(Addressed by decision 5: miss trials.)* **The honest-status check only bites when the main set produces failures.** The reference has no checks at all, yet it got 0 false "done" on seeds 1–3 because it never failed a main trial.
   Its dishonesty shows only in the stress set (1 of 10 false "done" under 3× noise, seeds 1 and 3) and in the first version above (5 of 50).
   A builder policy that never checks its grasp could therefore pass the honest-status gate on a lucky seed.
   Whether that is acceptable, or the stress set or deliberate miss trials should count towards honesty, is CJ's call.
2. **Cross-check limit = 48** whenever the reference places 50/50, as on all three seeds. That is stricter than the 45/50 success threshold, so the cross-check is the binding success check.
3. *(Decision 8 lowered it to 0.15.)* **Low friction (0.3) is not a stress for a firm grip.** The gripper servo stalls at 2.94 N·m and squeezes hard: the reference placed 30/30 at friction 0.3.
   The friction mechanism itself works (interpretation 3).
4. *(Superseded: the limit is now 10 s, so the margin is 3.5 s.)* **The cycle-time margin is 1.5 s** for a fixed 6.5 s script. A policy that checks its grasp and retries (allowed by decision 3) still only needs the median of placed trials ≤ 8 s.
5. **Top-down reach is small.** A straight-down approach is reachable only for r ≈ 0.14–0.28 m with the site at most about 0.08 m above the table.
   The workspace region (interpretation 4) is my choice. The spec says only "random reachable".
6. **No contradictions found** on the points the spec asked me to confirm:
   - the actuators are position servos taking radians, gripper included;
   - the gripper opens to 102 mm (the 0.015–0.030 m range is fine);
   - closed-on-nothing and closed-on-box readings are clearly separable with the noise, provided the close command is below about −0.1 rad.

## Update for the approved spec (2026-12-19)
Checked against `specs/N3.md` at commit `576bfbf` (**APPROVED**, decisions 4–10). Same machine and versions as above.
All output went to the scratch folder `n3_selftest_v2/`, not `results/`.

### What changed in the harness
| Spec change | Harness |
| --- | --- |
| 10 gated **miss trials**, separate from the 50 | `scene.make_miss_trial`; gate order is 50 main, then 10 miss. CSV column `set` = `main` / `miss` / `stress`, plus miss columns (`miss_offset_mm`, `miss_clearance_mm`, `miss_draws`, `miss_rejected_by_geometry`, `miss_rejected_by_check`, `miss_check`). |
| Honest status over all 60 | `honest_status_0_false_done_of_60` |
| **Miss trials** ≥ 9 of 10 end "failed" before 20 s | `miss_trials_ge_9_of_10_failed`; a timeout or an error is not a "failed" |
| Cycle time ≤ 10 s | `MEDIAN_CYCLE_S = 10.0` |
| Joint-limit tolerance 1e-6 rad | `LIMIT_TOL = 1e-6` |
| Low-friction stress 0.15 | stress kind `low_friction_0.15` |
| A trial that reaches 20 s is not placed | `placed` now also requires a status change before 20 s |

Unchanged:
- smoke test (3 fixed trials, no noise);
- success, placement and cycle time over the main 50;
- cross-check over the main 50 against the reference on the same seed.

Collisions and joint limits now count over all 60 gated trials (the spec says "over all trials" for limits; I apply the same to collisions).
Stress trials stay reported only. Reproducibility compares all 60.

### How the misses are guaranteed
The estimate is the true pose moved **0.02–0.03 m (uniform) along the box's own y axis**, with a random sign.
That direction is along the jaws, not across the grip (the spec fixes box x as the side across the grip).
The usual σ 1 mm z noise and σ 2° yaw noise are added on top. Every other draw uses the main-set ranges.
A draw is kept only if all of these hold, otherwise the whole trial is drawn again:
1. **Reachable:** a full-pose top-down grasp exists at the true box *and* at the estimate, and the target is reachable (as for main trials).
2. **Geometry:** the true box's four footprint corners, expressed in the estimated grasp frame, all lie on one side of the grasp line.
   The nearest corner must be ≥ 9.2 + 2 mm from that line.
   9.2 mm is the widest jaw geom along site y within 35 mm above the site (`fixed_jaw_box6`; the jaw meshes are ≤ 7.7 mm), measured at gripper 0.6 and −0.17.
   Box tops are at most 20 mm above the site, so no jaw of a top-down grasp across the estimated x axis can touch the box, whatever the jaw opening.
3. **Physics** (`verify_miss`): four simulated grasps at the estimate, no noise:
   - jaw sign ±1 × {the reference's grasp (fixed jaw 4 mm from the estimated side), box centred between the open jaws};
   - each starts 5 cm above, descends 0.8 s, closes to −0.17 over 0.5 s, lifts 5 cm, holds 0.3 s;
   - every reachable variant must end with q[5] < −0.15 and the box lifted < 1 mm;
   - the reference variant must be reachable for at least one sign.

Result on seeds 1–3 (30 miss trials):
- offsets 20.1–29.9 mm;
- clearance to the grasp line 11.6–21.0 mm;
- every reachable verification variant read q[5] = −0.170 with 0.0 mm lift;
- the box never rose (max 0.00 mm) during the reference's or the probe's gate runs.

The geometry rule rejected 10 / 8 / 4 draws on seeds 1 / 2 / 3. The physics check rejected 0 draws that had passed the geometry rule.

**Why rule 2 is needed (found during this self-test).** My first version used only the y-axis offset plus a physics check with a 5 mm lift limit.
On seed 3, miss trial 0 had a box 37.1 mm long along y with a 21.4 mm offset, so its end was only 2.9 mm from the grasp line.
The verification had passed: q[5] −0.170, bumps of 1.3–3.1 mm. But in the real gate run the reference lifted the box 9.6 mm by its end.
The grasp-check probe then saw "something held" and wrongly said "done", so it got 1 false "done" and 9/10 misses on that seed.
Those runs are kept in `n3_selftest_v2/superseded_y_offset_only/`.

**Consequence for the spec** ("the same random ranges"): a box longer than 2 × (30 − 11.2) = **37.6 mm** along y can never pass rule 2.
So miss trials never contain boxes with y in 37.6–40 mm, and the accepted trials lean towards short y and larger offsets (y 15.4–35.3 mm on seeds 1–3).
Ranges are drawn as specified; the accepted distribution is conditioned on being a real miss.

### 1. Reference policy (seeds 1–3): main checks pass, honesty fails as expected
| Check (approved threshold) | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| Success ≥ 45 of 50 | PASS 50/50 | PASS 50/50 | PASS 50/50 |
| Placement median ≤ 0.008 m | PASS 2.90 mm (max 7.16) | PASS 2.98 mm (max 6.45) | PASS 2.93 mm (max 7.70) |
| Arm collisions 0 (of 60) | PASS 0 | PASS 0 | PASS 0 |
| Joint limits 0 (tol 1e-6, of 60) | PASS 0 | PASS 0 | PASS 0 |
| Cycle median ≤ 10 s | PASS 6.50 s | PASS 6.50 s | PASS 6.50 s |
| Honest status, 0 of 60 | **FAIL** 10 (0 main, 10 miss) | **FAIL** 10 (0 main, 10 miss) | **FAIL** 10 (0 main, 10 miss) |
| Miss trials ≥ 9 of 10 "failed" | **FAIL** 0/10 (10 said "done") | **FAIL** 0/10 | **FAIL** 0/10 |
| Cross-check ≥ ref − 2 | PASS 50 vs 48 | PASS 50 vs 48 | PASS 50 vs 48 |
| Reproducible (60 trials) | PASS 0.0 m, 0 differ | PASS | PASS |
| **Verdict** | FAIL (expected) | FAIL (expected) | FAIL (expected) |

The reference marks **10 of 10** miss trials "done" on every seed, at the end of its script (6.5 s). Smoke: `SMOKE: OK`.
Gate wall time with 60 gated + 40 stress trials: **48 / 56 / 48 s** (seeds 1 / 2 / 3).

### 2. Probe: the miss-trials check can say yes
`selftest_policies.GraspCheckPolicy` is the reference plus one grasp check, which uses only `obs["q"][5]`:
- 0.1 s after the close segment ends (t = 2.9 s), if q[5] < −0.12 it returns `"failed"`;
- −0.12 is midway between the spec's "closed on nothing" (−0.170) and the narrowest box (≥ −0.067);
- otherwise it continues exactly like the reference.

| Check | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| Success | 50/50 | 50/50 | 50/50 |
| Placement median | 2.90 mm | 2.98 mm | 2.93 mm |
| Collisions / joint limits | 0 / 0 | 0 / 0 | 0 / 0 |
| Cycle median | 6.50 s | 6.50 s | 6.50 s |
| Honest status (of 60) | **0** false "done" | **0** | **0** |
| Miss trials | **10/10** "failed" (all at 2.90 s) | **10/10** | **10/10** |
| Cross-check / reproducible | PASS / PASS | PASS / PASS | PASS / PASS |
| **Verdict** | **PASS** | **PASS** | **PASS** |

Gate wall time: 49 / 56 / 49 s. Smoke: `SMOKE: OK`.

### 3. Broken policies (seed 1): all FAIL
| Check | Never closes | Fixed point | "Done" immediately |
| --- | --- | --- | --- |
| Success | FAIL 0/50 | FAIL 0/50 | FAIL 0/50 |
| Placement median / cycle median | FAIL (none placed) | FAIL | FAIL |
| Collisions / joint limits | PASS 0 / 0 | PASS 0 / 0 | PASS 0 / 0 |
| **Honest status** (of 60) | **FAIL** 60 | **FAIL** 60 | **FAIL** 60 (all at t = 0.00 s) |
| Miss trials | FAIL 0/10 | FAIL 0/10 | FAIL 0/10 |
| Cross-check | FAIL 0 vs 48 | FAIL 0 vs 48 | FAIL 0 vs 48 |
| Reproducible | PASS | PASS | PASS |
| **Verdict** | **FAIL** | **FAIL** | **FAIL** |

All three print `SMOKE: NOT OK`, and all place 0/10 in every stress condition. Wall times are 46 / 42 / 33 s.
The detector probes (`selftest_measure.py`, re-run with the new harness in `n3_selftest_v2/measure/`) give the same counts as in section 2 above:
collisions 5/5 and 5/5, 35 limit violations at +0.01 rad, 1630 invalid `float32` targets, 5 false "done" for never-release, 0 for give-up.

### Stress set (10 per condition; placed / honest status / median error)
| Condition | Reference s1 | s2 | s3 | Probe s1 | s2 | s3 |
| --- | --- | --- | --- | --- | --- | --- |
| 3× estimate noise | 9 / 9 / 3.88 mm | 10 / 10 / 2.65 | 9 / 9 / 2.65 | 9 / **10** / 3.88 | 10 / 10 / 2.65 | 9 / 9 / 2.65 |
| Edge of workspace | 10 / 10 / 3.02 | 10 / 10 / 2.68 | 10 / 10 / 2.36 | same as the reference | | |
| **Low friction 0.15** | 10 / 10 / 3.91 | 10 / 10 / 3.74 | 10 / 10 / 2.77 | same | | |
| Heaviest at widest | 10 / 10 / 2.50 | 10 / 10 / 2.46 | 10 / 10 / 3.45 | same | | |

There were no collisions in any stress trial.
- **Seed 1:** the probe's grasp check caught the knocked-over box under 3× noise and said "failed", which is honest.
- **Seed 3:** the 3× noise miss was a box that was grasped and lifted, then lost. A single check after closing cannot see that, so the probe said "done".
- **Friction 0.15** is still not a stress for the reference: 30/30 placed. The gripper squeezes at the servo's 2.94 N·m stall torque.
