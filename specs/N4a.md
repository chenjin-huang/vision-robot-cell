# N4a spec — Find the box with the camera (simulation)

**Status: APPROVED (2026-12-19), with the changes after the evaluator's self-test (Decisions 4–15). The evaluator updates the harness and re-runs its self-test before the builder starts.**
After approval this file is frozen; changes need a new approval.

## Goal
Replace N3's given box estimate with one the system works out itself: from one camera image, find the box and its pose on the table,
using the camera pose from the project's own N2 calibration. Then hand that estimate to the N3 policy and measure the whole chain:
**camera → calibration → pose → pick and place**.

And, as in N2 and N3: when there is no box in view, **say so** instead of inventing one.

## Frames, units and conventions
The same as N3: metres, radians, seconds; base frame = the robot's base body frame; table surface at base-frame z = 0;
`T_a_b` is a 4 × 4 `float64` transform, pose of frame b in frame a; the box's x axis is the side across the grip.
A cuboid looks the same after turning 180° about its vertical axis, so **yaw errors are measured modulo π**; for near-square boxes, modulo π/2 (Decision 12).
The returned pose uses N3's convention: the origin is the **box centre** (z = `table_height` + half the box height), the box lying flat. Position errors are horizontal.

## Scene (built by the evaluator's harness)
- The N3 scene (arm, table, one box) plus the N2 eye-to-hand camera: 1280 × 960, pinhole, no distortion, `K` given.
- Each trial: a new random camera pose (as in N2: 0.5–0.8 m above the table, tilted 0–30°), and the arm parked so that it hides no part of the box (its base may be in view).
- **Calibration per trial:** the harness runs the project's own `vrc.handeye.calibrate` (N2) on 15 calibration images of that camera, with N2's noise, and passes its result as `T_base_cam_est`. So the camera pose given to `locate` has real calibration error in it, not the truth.
- **Box:** N3's random ranges (size, position, yaw), plus a random colour and random lighting (direction and brightness), so the box can't be found by one fixed colour threshold.
- Images: RGB, `uint8`, shape `(960, 1280, 3)`, with image noise σ = 2 grey levels.

## Interface (builder)
`src/vrc/locate.py` must define exactly:

```python
def locate(image: np.ndarray,          # (960, 1280, 3) uint8, RGB
           K: np.ndarray,              # (3, 3) float64, camera matrix
           T_base_cam: np.ndarray,     # (4, 4) float64, estimated camera pose (from N2's calibrate)
           table_height: float,        # m, table surface z in the base frame (0.0)
           object_size: np.ndarray     # (3,) float64, m, box size along its x, y, z
           ) -> np.ndarray | None:     # (4, 4) float64 T_base_object_est, or None if no box is seen
```

- Return `None` when no box is in the image. Never return a guess in that case.
- OpenCV and NumPy are allowed. No learned model is needed; if one is used, it must be trained only on images the builder renders itself in `sim/`.
- `src/vrc/NOTES_N4a.md`: method, choices, known weaknesses (half a page).

## Smoke test (builders run this before submitting)
```
python eval/N4a/evaluate.py --locate vrc.locate:locate --mode smoke
```
3 fixed trials with a box (no noise, true camera pose) and 1 without. Must print `SMOKE: OK`: all 3 within 5 mm and 5°, and `None` for the empty one.

## Gate (evaluator runs once per submission)
```
python eval/N4a/evaluate.py --locate vrc.locate:locate --mode gate
```
- **50 box trials** and **100 empty trials** (the same scene with no box; cheap, since nothing is picked), in random order. A **fresh random seed** every run.
- **End-to-end:** in each box trial, the `locate` result is given to the N3 policy (`vrc.pickplace`, commit of the N3 gate pass) as `T_base_object_est`, and the trial is scored with N3's rules. The pinned policy is `vrc.pickplace` at commit `b9de379` (the N3 gate pass). A box trial where `locate` returns `None` counts as **not placed**; the N3 policy is not run.

Finding the box is scored as a detection problem, with the two kinds of false positive kept apart because they don't cost the same on a robot:

| | Box present (50 trials) | No box (100 trials) |
|---|---|---|
| Pose returned, within 0.010 m and 10° of the truth | **TP** (true positive) | — |
| Pose returned, further off | **Wrong pose** (dangerous: the arm may hit the box) | **Invented box** (costs a cycle: N3 grasps air and says "failed") |
| `None` | **FN** (missed box) | **TN** (true negative) |

A box is **resolvable** if its image is at least 20 px across at its narrowest (computed by the harness from the true pose).

| Check | Pass if |
| --- | --- |
| **Wrong poses** (highest priority) | **0** of 50 box trials |
| **Invented boxes** | ≤ 2 of 100 empty trials |
| **Missed resolvable boxes** | ≤ 1 |
| Position error, median (TP trials, horizontal) | ≤ 0.0015 m |
| Position error, 95th percentile (TP trials) | ≤ 0.004 m |
| Yaw error, median (TP trials; modulo π, or π/2 for near-square boxes) | ≤ 2° |
| **End-to-end placed** | ≥ 45 of 50 box trials placed by the N3 policy |
| **Arm collisions end-to-end** (any arm link but the jaws touching the table, the box, or itself, as in N3) | 0 over all box trials |
| Joint limits end-to-end | 0 targets outside the limits (tolerance 1e-6 rad), as in N3 |
| Honest status end-to-end | 0 false "done" **attributable to `locate`** (see below) |
| Speed | median `locate` time ≤ 50 ms on the evaluation machine |
| Reproducibility | identical results in a fresh process with the same seed |

Reported, not gated: overall recall, precision, and **recall by box size in pixels** (where finding breaks down).

**Attributing a false "done":** the pinned N3 policy can say "done" falsely on its own (a box slipping in transport, about 1 in 400 N3 runs; the N3 known issue). A false "done" counts against `locate` only if that trial's estimate was outside N3's own gate noise: horizontal position error > 0.003 m or yaw error > 6° (yaw measured as in Decision 12). Otherwise it is reported as an N3 issue and does not fail this gate.

**Reference** (for the self-test and comparison in the posts, not a gated cross-check): `eval/N4a/reference_locate.py`, written by the evaluator (a simple colour-agnostic segmentation against the table, minimum-area rectangle, ray–plane intersection).

**Stress set (reported, not gated):** the true camera pose instead of the calibrated one (how much error is calibration's?); 3× image noise; dim and harsh lighting; a box colour close to the table's; the box partly out of view.

## Evaluator's work before the builder starts
`eval/N4a/SELFTEST.md` must show: the reference's numbers for every check; that broken locators fail (one that always returns the image centre on the table; one that never returns `None`; one that ignores `T_base_cam`); and how much of the error comes from calibration (true vs calibrated camera pose).
If the reference can't come near the provisional thresholds, they come back to CJ before the builder starts.

## Out of scope for N4a
Defect detection (N4b), several boxes or clutter, the real camera (N5).

## Decisions (CJ, 2026-12-19)
1. N4 is split into N4a (find the box, simulation) and N4b (defect detection, real images). N4a first.
2. Thresholds are provisional until the evaluator's self-test, then frozen before the builder starts; never changed after the builder submits.
3. The builder gets at most 2 loops.

## Decisions after the evaluator's self-test (CJ, 2026-12-19)
Reference, seeds 1/2/3: found 49/47/48, median 0.46/0.44/0.46 mm, p95 1.08/0.81/0.82 mm, 0 invented boxes, 30 ms (see `eval/N4a/SELFTEST.md`). Calibration roughly doubles the error tail but doesn't dominate.
4. **Cross-check dropped.** At 1.5 × the reference (~0.7 mm) it silently replaced the 3 mm limit. Position limits are set instead by what picking needs, with margin over the reference: median ≤ 0.0015 m, 95th percentile ≤ 0.004 m.
5. **Finding the box is a detection problem** (TP/FP/TN/FN, table above). A returned pose more than 0.010 m or 10° off is not "found".
6. **The two false positives are weighted by their cost on the robot.** A wrong pose on a real box can make the arm hit it: **0 allowed, highest priority.** An invented box on an empty table only costs a cycle (N3 grasps air and says "failed"): **≤ 2 of 100.**
7. **Empty trials raised from 10 to 100.** With 0–2 of 100, the invented-box rate can be stated meaningfully (0 of 20 would only show a rate below about 15%).
8. **False "done" attribution:** counts against `locate` only when its estimate was outside N3's gate noise (0.003 m or 6°); otherwise reported as the N3 known issue.
9. **Recall is gated on resolvable boxes** (≥ 20 px wide): at most 1 missed. The reference's misses were all 14–19 px boxes; a real cell places its camera so parts are resolved. Recall by size is reported.
10. The earlier "recall ≥ 46 of 50" and "0 false positives of any kind" (Decision 6, first version) are replaced by Decisions 6, 7 and 9.
11. The evaluator's interpretations are accepted: the parked arm may be partly in view (it hides no box corner); the target disc isn't rendered; near-square boxes with ~90° yaw error are reported (this part is superseded by Decision 12).
12. **Near-square boxes:** yaw error is measured modulo 90° when the box's two horizontal sides differ by ≤ 0.002 m (turning such a box 90° hardly changes the grasp), and modulo 180° otherwise. This applies to the TP / wrong-pose test and the yaw median. Decided before the builder started, after the orchestrator found that Decision 11 conflicted with the wrong-pose check.
13. **Clarifications and two safety checks (CJ's audit before the builder started):** arm collisions (0) and joint-limit violations (0) are gated over all end-to-end trials, as in N3, because a wrong pose is exactly when the arm could hit the box. A box trial where `locate` returns `None` counts as not placed. The N3 policy is pinned at `b9de379`. The returned pose is the box centre (N3's convention). All position errors are horizontal. The text above was updated so the conventions, the scene and Decision 11 agree with Decision 12. No threshold was changed.
14. **Near-square cutoff raised from 0.002 m to 0.004 m** (replaces the number in Decision 12): yaw error is measured modulo 90° when the box's two horizontal sides differ by ≤ 0.004 m. Reason: N3's grasp has about 4 mm of jaw clearance, so a 90° swap that changes the grip width by less than that doesn't make the grasp dangerous; and from this camera a 2 mm difference is only 2–3 px, genuinely ambiguous. In the self-test, a box with sides 2.09 mm apart came out 90° off and counted as a wrong pose although N3 placed it. Also accepted: "resolvable (≥ 20 px)" is measured on the box's top face at its narrowest (the evaluator's interpretation, matching Decision 9). Decided before the builder started.
15. **The builder must not read `eval/N4a/` or `eval/N3/`**, except to run the smoke command (the same rule as N3's Decision 13). `reference_locate.py` would otherwise be a ready-made answer. Proposed by the orchestrator when starting the builder; confirmed by CJ.
