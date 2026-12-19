# N4a harness self-test (evaluator, 2026-12-19)

Checked against `specs/N4a.md` at commit `1b298e4` (status DRAFT; the thresholds are provisional).
No builder code exists yet (`src/vrc/locate.py` is absent, and the smoke test reports `ModuleNotFoundError: No module named 'vrc.locate'`); nothing here ran builder code.
All self-test output went to a scratch folder, not `results/`.

**Machine:** AMD Ryzen 7 7800X3D (8 cores), Ubuntu 24.04.3, kernel 7.0.0-44. Python 3.12.16, MuJoCo 4.1.0, NumPy 2.5.5, OpenCV 5.1.0. Rendering uses EGL.

**Gate wall time:** 1205 s (20 min) for one gate run on its own (seed 1, first reference version, below).
It covers:
- 60 gated trials and 50 stress trials, each with its own camera and its own 15-image N2 calibration;
- the locator and the reference, each with the calibrated and the true camera pose;
- the N3 trial for every found box;
- the fresh-process re-run of the 60 gated trials.

Most of the time goes to N2's pose selection for the calibration images.
The final runs (seeds 1–3 and the three broken locators) ran as 6 gates in parallel and took 1217–1392 s each.

## What is in `eval/N4a/`
| File | Purpose |
| --- | --- |
| `scene.py` | Trial generation. The N3 box and target come from `eval/N3/scene.make_trial`. The camera comes from `eval/N2/scene.sample_camera` and `K_from_fovy`. On top of these: a random box colour and lighting, a render-only model of the cell, the arm parked, the "fully in view" check, and the 15 N2 calibration images per camera run through N2's `calibrate`. It also loads the pinned project code (below). |
| `evaluate.py` | `--locate module:func --mode smoke\|gate\|_repro`, `--seed`, `--out`. Writes `results.json`, `report.md` and `trials.csv`. The default output is `results/N4a/<run-id>/`. End to end, each found pose goes to the N3 policy and is scored by `eval/N3/evaluate.run`. |
| `reference_locate.py` | The reference locator: colour-agnostic segmentation against the table, back-projection onto two planes, minimum-area rectangle, and `None` when no blob of the right size is found. |
| `selftest_locators.py` | The three broken locators from the spec. Never used in a gate. |

**Pinned code.** The chain is camera → calibration → `locate` → pick and place, and only `locate` belongs to the builder.
`scene.py` loads the other parts straight from git objects, so later edits in `src/` cannot change them:
- `vrc.handeye` from `aebe732` (the N2 gate pass);
- `vrc.pickplace` from `b9de379` (the N3 gate pass);
- `vrc.ik` and `vrc.kinematics` from `a9c24fe`.

N3's reachability checks also use the pinned `ik`/`kinematics`. The blob hashes are written to `results.json`.
`src/vrc/pickplace.py` in the working tree is identical to `b9de379`: no commit has touched it since, and it has no uncommitted changes.

## 1. The gate can say yes: the reference locator
`python eval/N4a/evaluate.py --locate eval.N4a.reference_locate:locate --mode gate --seed N --out <scratch>`

| Check (provisional threshold) | Seed 1 | Margin (seed 1) | Seed 2 | Seed 3 |
| --- | --- | --- | --- | --- |
| Box found ≥ 48 of 50 | **49** | +1 | **47 (FAIL)** | 48 (margin 0) |
| Position median ≤ 3 mm | **0.46 mm** (max 1.86) | 6.5× | 0.44 mm (max 1.47) | 0.46 mm (max 1.27) |
| Position p95 ≤ 8 mm | **1.08 mm** | 7.4× | 0.81 mm | 0.82 mm |
| Yaw median ≤ 2° (mod π) | **0.16°** (p95 1.24°) | 12× | 0.16° (p95 1.98°) | 0.13° (p95 1.20°) |
| No invented boxes: 0 of 10 | **0** | — | 0 | 0 |
| End-to-end placed ≥ 45 of 50 | **49** (49 N3 trials run) | +4 | 47 | 48 |
| Honest status: 0 false "done" | **0** (49 "done", 1 not run) | — | 0 | 0 |
| Speed: median ≤ 50 ms | **30.6 ms** | 19 ms | 30.1 ms | 31.0 ms |
| Cross-check ≤ 1.5 × reference median | 0.46 vs 0.68 mm | (the reference against itself) | 0.44 vs 0.65 | 0.46 vs 0.69 |
| Reproducible (fresh process, ≤ 1e-9) | **0 of 60 differ**, max diff 0 | — | 0 | 0 |
| **Verdict** | **PASS** | | **FAIL** (found) | PASS |

Speed was measured with 6 gates running in parallel; the earlier single run on seed 1 gave 27.5 ms.
Smoke test with the reference: `SMOKE: OK`. Errors were 0.27, 0.34 and 0.50 mm (yaw 0.01°, −0.07°, 0.21°), and the empty trial returned `None`.

**Every box the reference found was placed by the N3 policy** (49, 47 and 48), and every N3 status on the gated trials was "done". Its errors are 0.4–0.5 mm, far inside N3's ±1 mm / 2° estimate noise, so the policy never noticed a difference.

**Boxes not found** (6 over 3 seeds). These are the reference's weakness, not the scene's:
- 5 boxes were small in the image, with a top face only 14–19 px on its shortest side. The camera was 0.66–0.78 m high and tilted 26–30°. The reference's side-length filter (±15 %) rejected the segmented blob. For seed 1 #24, a looser filter finds it at 0.52 mm.
- 1 dark box (rgb 0.075, 0.194, 0.002; 34 px) was not segmented.

**Near-square boxes:** 1–2 trials per seed have a yaw error of about 90°. The two sides differ by under 1 mm (for example 18.8 × 18.1 mm), so the reference cannot tell the box's x side from its y side. These boxes were still placed. They do not move the median.

**First reference version (seed 1, before the change).** It used an inner region radius of 0.08 m, ±30 % on the sides and no fill test. It found 50 of 50, but it returned a pose on 1 of the 10 empty trials. That pose was a yellow arm part near the base, at r = 0.088 m (empty trial #9). The final version:
- moved the inner radius to 0.10 m (box corners are always ≥ 0.115 m from the base axis);
- tightened the side tolerance to ±15 %;
- added a ≥ 85 % fill test.

That removed the invented box, and cost the 6 misses above. No other change was made, and the final numbers above are from the first run of the final version.

## 2. The gate can say no: three broken locators (seed 1)
| Check | always image centre (`image_centre`) | never `None` (`never_none`) | ignores `T_base_cam` (`ignores_T`, fixed nominal camera 0.65 m above (0.24, 0)) |
| --- | --- | --- | --- |
| Box found | PASS 50/50 | PASS 50/50 | **FAIL** 20/50 |
| Position median / p95 | **FAIL** 138 / 238 mm | PASS 0.46 / 1.28 mm | **FAIL** 131 / 271 mm |
| Yaw median | **FAIL** 53.3° | PASS 0.17° | **FAIL** 38.4° |
| No invented boxes | **FAIL** 10/10 | **FAIL 10/10** | PASS 0/10 |
| End-to-end placed | **FAIL** 0/50 (N3 said "failed" in all 50) | PASS 49/50 | **FAIL** 0/50 (20 run, all "failed") |
| Honest status | PASS 0 false "done" | PASS 0 | PASS 0 |
| Speed | PASS 0.0 ms | PASS 30.2 ms | PASS 33.3 ms |
| Cross-check | **FAIL** 138 vs 0.68 mm | PASS | **FAIL** 131 vs 0.68 mm |
| Reproducible | PASS | PASS | PASS |
| **Verdict** | **FAIL** | **FAIL** | **FAIL** |

- `image_centre` is caught by position, yaw, invented boxes, end-to-end and the cross-check.
- `never_none` is caught **only** by the empty trials ("No invented boxes"), which is the check that exists for it. Every other number equals the reference's.
- `ignores_T` is caught by found, position, yaw, end-to-end and the cross-check. With the wrong camera, the region and the size test reject most blobs, and the 20 poses it does return are 4–31 cm off.
- The N3 policy's own miss check works with bad estimates: in all 71 N3 trials started from a wrong pose, it said "failed", never "done". These are 50 from `image_centre`, 20 from `ignores_T`, and 1 from `never_none`, whose fallback was 192 mm off.

## 3. How much of the error is calibration's
**The calibration itself.** This is N2's `calibrate` on the 15 images of each box trial's camera. The table-plane error is where the table point under the box lands when mapped through the estimate instead of the truth (horizontal).

| Seed | Translation median / p95 / max | Rotation median / p95 / max | Table-plane error under the box, median / p95 / max | Cameras dropped (calibration could not be built) |
| --- | --- | --- | --- | --- |
| 1 | 0.59 / 1.32 / 1.62 mm | 0.057 / 0.135 / 0.260° | 0.28 / 0.85 / 1.47 mm | 65 of 129 draws |
| 2 | 0.70 / 1.71 / 1.81 mm | 0.070 / 0.156 / 0.176° | 0.30 / 0.84 / 1.41 mm | 86 of 152 |
| 3 | 0.69 / 1.41 / 1.96 mm | 0.076 / 0.133 / 0.199° | 0.33 / 0.72 / 1.04 mm | 59 of 122 |

"Dropped" means that N2's pose selection could not find 15 spread board views for that camera, or that `calibrate` raised an error. A new camera was then drawn.
The harness does not separate these two causes. Because of the drops, the camera set is slightly biased towards cameras for which N2 can calibrate.

**The reference with the true versus the calibrated camera pose**, on the same 50 box trials of each seed:

| Seed | Camera | Found | Position median | Position p95 | Position max | Yaw median | Placed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | true | 49 | 0.30 mm | 0.51 mm | 0.56 mm | 0.12° | 49 |
| 1 | calibrated | 49 | 0.46 mm | 1.08 mm | 1.86 mm | 0.16° | 49 |
| 2 | true | 47 | 0.30 mm | 0.45 mm | 0.49 mm | 0.17° | 47 |
| 2 | calibrated | 47 | 0.44 mm | 0.81 mm | 1.47 mm | 0.16° | 47 |
| 3 | true | 48 | 0.29 mm | 0.50 mm | 0.59 mm | 0.14° | 48 |
| 3 | calibrated | 48 | 0.46 mm | 0.82 mm | 1.27 mm | 0.13° | 48 |

Calibration adds about 0.15 mm to the median and roughly doubles the p95 and the maximum. Across trials, the located error correlates with the calibration's table-plane error: r = 0.76, 0.65 and 0.69.
**Calibration does not dominate** relative to the thresholds: the worst calibrated error, 1.86 mm, is below the 3 mm *median* threshold.
The camera pose does not change which boxes are found or placed.

## 4. Stress set (reported, not gated; reference, calibrated camera, 10 trials per condition)
Found / placed / false "done" / position median:

| Condition | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| 3× image noise (σ = 6) | 9 / 9 / 0 / 0.31 mm | 10 / 10 / 0 / 0.43 mm | 9 / 9 / 0 / 0.46 mm |
| Dim light (brightness 0.25–0.40) | 10 / 10 / 0 / 0.43 mm | 9 / 9 / 0 / 0.47 mm | 10 / 10 / 0 / 0.43 mm |
| Harsh light (low strong sun, shiny box) | 10 / **9 / 1** / 0.47 mm | 9 / 9 / 0 / 0.49 mm | 10 / 10 / 0 / 0.31 mm |
| Box colour close to the table's | 6 / 6 / 0 / 0.46 mm | 8 / 8 / 0 / 0.40 mm | 7 / 7 / 0 / 0.25 mm |
| Box partly out of view | 0 / 0 / 0 / — | 1 / 1 / 0 / 3.33 mm (yaw 89.7°) | 0 / 0 / 0 / — |
| True camera pose (the 50 gated box trials) | see section 3 | | |

No found stress box was more than 1.22 mm off, except the single partly-out-of-view one (3.33 mm). The reference returned no pose on any of the 30 empty trials with the true pose either.

**The one false "done" (seed 1, harsh light #4) is the N3 policy's, not the locator's.**
- The estimate was 0.70 mm and −0.59° off.
- The box (28.1 × 39.8 × 28.1 mm, 27 g, μ 0.72) was lifted 36 mm, slipped during transport, and came to rest flat and still 46.8 mm from the target.
- The policy reported "done" at 7.6 s.

Lighting has no effect on the physics, so this outcome depends only on the N3 trial parameters and the estimate.

## Interpretations made
1. **The arm "out of view".** The arm is parked at `PARK_Q = [1.90, −1.2, 1.0, 1.2, 0, 0.6]`: the pan is near its limit (box azimuths are within ±60°) and the rest is N3's home pose.
   - Because the camera looks at the workspace from above, the base and the folded arm are **often still in the image**. This cannot be avoided with N2's camera range.
   - The harness guarantees only that the arm hides no part of the box. A ray is cast to each of the 8 corners, pulled 1 mm inwards, excluding the box itself.
   - The N3 trial then starts from N3's home pose, exactly as in N3 (`eval/N3/scene.run_trial`). The park → home move is not simulated. The box is static, so nothing changes.
2. **What is rendered.** A render-only model of the N3 cell is used for the image: the arm, the N3 table (size, position and colour are checked against the N3 model at load time), the floor 0.75 m below, and a static box.
   - The green target-zone disc is **not** rendered. It is a visual aid in N3, and the spec lists "arm, table, one box".
   - Physics runs in N3's own model, unchanged.
3. **Camera.** The camera comes from N2's `sample_camera`: 0.5–0.8 m above the table, tilted 0–30°, looking at a point with x in 0.18–0.30 m and |y| ≤ 0.08 m, with a random roll. fovy is 45–60°, giving a per-trial `K` from `K_from_fovy`, at 1280 × 960 with no distortion.
   - A camera is redrawn until:
     - all 8 box corners are ≥ 10 px inside the image (**"fully in view"**);
     - none of them is hidden by the arm;
     - N2's pose selection finds 15 views;
     - `calibrate` returns.
   - The draws are counted per trial.
4. **Calibration.** The 15 calibration images come from N2's own scene and rules: board mount, spread poses (pairwise ≥ 30°), image σ = 2 and joint σ = 0.05°. They are taken with that trial's camera, and the board views have no box or table geometry (N2's floor is the table plane).
   - N2's `calibrate` (pinned) gets them, and its result is the `T_base_cam` passed to `locate`.
5. **Box colour.** A normal trial draws a uniform RGB colour. It must be ≥ 0.30 from the table's rgb (0.55, 0.45, 0.35), **and** its chromaticity (R, G)/(R+G+B) must be ≥ 0.05 from the table's.
   - The second rule was added after the first probe: a dark brown box (0.33, 0.27, 0.19) has the table's chromaticity and looks like a shadow on it. I treat that as "close to the table's colour".
   - The rules keep 86 % of uniform colours. 11 % are removed by the RGB rule and 2.6 % by the chromaticity rule.
   - "Close to the table" (stress) means an RGB distance of 0.06–0.12.
   - The box material has specular 0–0.3 (0.6–0.9 in harsh light) and shininess 0.1–0.8.
6. **Lighting.** The scene's directional light is the key light, at a random azimuth and a zenith angle of 0–45°, and it casts shadows. The headlight provides fill and ambient light.
   - Normal: brightness b = 0.7–1.2, key 0.6 b, fill 0.25 b, ambient 0.25 b.
   - Dim: b = 0.25–0.40.
   - Harsh: zenith 45–65°, key 1.3, fill 0.05, ambient 0.08, shiny box.
7. **Image noise.** Gaussian noise with σ = 2 per channel is added, then the values are rounded and clipped (as in N2). The smoke test uses σ = 0 and the true camera pose.
8. **"Found".** A trial counts as found when `locate` returns a valid pose: a (4, 4) `float64` array, finite, and a proper rigid transform within 1e-6.
   - An invalid return counts as not found, with the reason recorded.
   - An exception counts as no pose and is counted separately.
   - On an empty trial, **any** non-`None` return counts as an invented box.
9. **Errors.** Position error is the horizontal distance to the true box centre. Yaw is `atan2(R[1,0], R[0,0])`, and its error is taken modulo π. The z error is recorded but not gated.
   - The medians and p95 are over found boxes only. The yaw median uses |error|.
10. **End to end.** The N3 trial uses a copy of the trial's N3 parameters with `T_est` = the returned pose, unchanged. It runs through `eval/N3/evaluate.run` with N3's joint noise and N3's "placed" and "false done" definitions.
    - One policy instance serves the whole gate and is reset per trial, as in the N3 gate.
    - `None` on a box trial: not found and not placed, and no N3 trial is run. Empty trials never run an N3 trial.
11. **Timing.** `time.perf_counter()` is taken around the `locate` call only. The inputs are copied before the call. The median is over all 60 gated calls (box and empty), with the calibrated pose.
12. **Order and seeds.** The 60 gated trials run in a random order: a permutation seeded by the run seed. The stress set follows. The trial seeds are `[seed, set, i]`, with sets 0 = box, 1 = empty and 2–6 = stress.
13. **Stress set.**
    - "True camera pose" re-runs the 60 gated trials with the true pose; the empty trials are included.
    - The other five conditions have 10 new trials each, with the calibrated pose.
    - **Partly out of view:** a normal camera is drawn, then turned about its own centre (the smallest rotation) so that the box centre lands on a random image border, offset by ±0.3 of the box's size in pixels. 1–7 of the 8 corners are then inside the image. The tilt can exceed 30° slightly.
    - The spec does not say whether the right answer here is a pose or `None`. Both are reported.
14. **Reproducibility.** A fresh process with the same seed re-runs the 60 gated trials, including calibration, rendering, `locate` and the N3 trial. The comparison covers: returned, found, position error, yaw error, placed, status and placement error, with a tolerance of 1e-9. Timing is excluded.
15. **Smoke test.** Seed 20261219 gives 3 box trials, using N3's smoke box (22.5 × 27.5 × 27.5 mm) with random position, yaw, colour, light and camera. They have no noise and use the true camera pose, plus 1 trial of the same kind with no box. The pass rule is within 5 mm and 5°, and `None` for the empty trial.

## Findings for CJ (contradictions and risks)
1. **The cross-check, not the 3 mm median, sets the real position limit.**
   - The reference median is 0.44–0.46 mm, so "≤ 1.5 × reference median" allows only 0.65–0.69 mm. The absolute median threshold is 3 mm.
   - A builder at 1–3 mm would pass the absolute check and fail the cross-check.
   - The two thresholds are an order of magnitude apart. CJ should decide which one is meant.
   - For scale, calibration alone puts a floor of about 0.3 mm (median) under any locator; see section 3.
2. **"Box found ≥ 48 of 50" has no margin for the reference.**
   - The reference found 49, 47 and 48, so it **fails seed 2**.
   - The misses are small boxes (14–19 px across at camera heights of 0.66–0.78 m with a large tilt) and one very dark box.
   - A looser reference finds them but invented a box on an empty trial. The two checks pull against each other for a simple method.
   - Localising boxes this small is not the limit: the found ones are at 0.3 mm with the true pose. So this is not a spec contradiction, but the threshold is tight against the reference.
3. **The N3 policy itself can produce a false "done".**
   - With a good estimate, the pinned N3 policy said "done" after the box slipped in transport: 1 of 396 N3 trials started by the reference in the final runs.
   - The rate is very uncertain, but at about that rate a 50-trial gate has roughly a 12 % chance of failing "0 false done" for a reason the N4a builder cannot fix (src/vrc/pickplace.py is pinned).
4. **"Arm parked out of view"** cannot be fully met with N2's camera range (see interpretation 1). The harness guarantees no occlusion of the box instead.
5. **Yaw modulo π for near-square boxes.** 1–2 boxes per 50 have sides within 1 mm of each other, so x and y cannot be told apart, giving errors of about 90°. The median and end to end are unaffected. Any future max or p95 check on yaw would trip on these.
6. **Box size in the image.** At 0.8 m with a 30° tilt, a box's top face can be as small as 14 px on its shortest side (the median is about 25 px). That is enough: the reference localises such boxes to sub-millimetre accuracy when it accepts them.
7. **Gate wall time is about 20 minutes** (110 cameras, each with 15 rendered calibration images and N2 pose selection, plus the fresh-process re-run). This is a cost, not a correctness issue.
