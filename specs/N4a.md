# N4a spec — Find the box with the camera (simulation)

**Status: DRAFT — waiting for the evaluator's self-test, then CJ's approval.**
After approval this file is frozen; changes need a new approval.

## Goal
Replace N3's given box estimate with one the system works out itself: from one camera image, find the box and its pose on the table,
using the camera pose from the project's own N2 calibration. Then hand that estimate to the N3 policy and measure the whole chain:
**camera → calibration → pose → pick and place**.

And, as in N2 and N3: when there is no box in view, **say so** instead of inventing one.

## Frames, units and conventions
The same as N3: metres, radians, seconds; base frame = the robot's base body frame; table surface at base-frame z = 0;
`T_a_b` is a 4 × 4 `float64` transform, pose of frame b in frame a; the box's x axis is the side across the grip.
A cuboid looks the same after turning 180° about its vertical axis, so **yaw errors are measured modulo π**.

## Scene (built by the evaluator's harness)
- The N3 scene (arm, table, one box) plus the N2 eye-to-hand camera: 1280 × 960, pinhole, no distortion, `K` given.
- Each trial: a new random camera pose (as in N2: 0.5–0.8 m above the table, tilted 0–30°), and the arm parked out of view.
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
- **50 box trials** and **10 empty trials** (the same scene with no box), in random order. A **fresh random seed** every run.
- **End-to-end:** in each box trial, the `locate` result is given to the N3 policy (`vrc.pickplace`, commit of the N3 gate pass) as `T_base_object_est`, and the trial is scored with N3's rules.

| Check | Pass if (provisional) |
| --- | --- |
| Box found | ≥ 48 of 50 box trials return a pose (not `None`) |
| Position error, median (found boxes) | ≤ 0.003 m (horizontal) |
| Position error, 95th percentile | ≤ 0.008 m |
| Yaw error, median (modulo π) | ≤ 2° |
| **No invented boxes** | 0 of 10 empty trials return a pose |
| **End-to-end placed** | ≥ 45 of 50 box trials placed by the N3 policy |
| Honest status end-to-end | 0 false "done" from the N3 policy |
| Speed | median `locate` time ≤ 50 ms on the evaluation machine |
| Cross-check | position median ≤ 1.5 × the reference median |
| Reproducibility | identical results in a fresh process with the same seed |

**Reference** for the cross-check: `eval/N4a/reference_locate.py`, written by the evaluator (a simple colour-agnostic segmentation against the table, minimum-area rectangle, ray–plane intersection).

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
