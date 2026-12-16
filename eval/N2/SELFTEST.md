# N2 harness self-test (evaluator, 2026-12-17)

Checked against `specs/N2.md` at commit `4039da0` (status DRAFT; "Decisions (CJ, 2026-12-17)" applied).
No builder code exists yet; nothing here ran `src/`.

**Machine:** AMD Ryzen 7 7800X3D (8 cores), NVIDIA RTX 5080 (driver 580.159.03) used for offscreen EGL rendering,
Ubuntu 24.04.3, kernel 7.0.0-38. Python 3.12.16, MuJoCo 4.1.0, **OpenCV 5.1.0** (`opencv-python 5.1.0.95`,
installed by pip in `vrc`; provides `cv2.aruco.CharucoBoard` / `CharucoDetector` and `cv2.calibrateHandEye`), NumPy 2.5.5.

**Gate wall time:** 359 s for a full gate (seed 1). That includes 20 main + 25 stress trials, the solver, both reference
methods on every trial, and the fresh-process reproducibility re-run. Solver calls take about 0.05 s each. Most of the time
goes on pose selection and rendering.

## What is in `eval/N2/`
| File | Purpose |
| --- | --- |
| `scene.py` | Builds the scene from `sim/models/so101/scene.xml` with `mujoco.MjSpec` (no file in `sim/` is touched). Includes the world camera, the textured ChArUco board on the gripper, pose selection, noise, and table points. |
| `evaluate.py` | `--mode smoke`, `gate` and `_repro`. Writes `results.json`, `report.md` and `trials.csv`. |
| `reference_opencv.py` | Reference solver: ChArUco detection, `solvePnP`, and `cv2.calibrateHandEye` (Tsai, Park) with the eye-to-hand inversion. |
| `selftest_solvers.py` | The three deliberately broken solvers used below. Never used in a gate. |
| `selftest_media/` | Three sample frames (640×480, 612 KB in total). |

### Frames and conventions
- **Base frame** = the robot's `base` body. In the vendored model, its world pose is **identity** (position 0, quaternion 1 0 0 0),
  checked at load time. The harness still maps everything through `T_base_world`, so `T_base_gripper`, the true `T_base_cam`
  and the table points are all in the base-body frame.
- **Gripper frame** = site `gripperframe` (the same frame as N1; CJ confirmed this and added it to the spec in `4039da0`).
- **Camera frame** = OpenCV convention (x right, y down, z forward). MuJoCo cameras look along −z with y up, so
  `R_world_cv = R_world_mj · diag(1, −1, −1)`.
  K = [[f, 0, 639.5], [0, f, 479.5], [0, 0, 1]], with f = 480 / tan(fovy/2). The principal point is (W−1)/2, (H−1)/2,
  because OpenCV puts pixel centres at integer coordinates.
- **Board frame** = OpenCV's ChArUco object frame (`board.getChessboardCorners()`). It is a textured quad with a 10 mm white
  border and a dark 4 mm backing plate.
- **Convention test.** Noise-free trial: detect the board, run `solvePnP`, compare with the true `T_cam_board`.
  For the 13 images with ≥ 22 of 24 corners detected, the mean reprojection difference is 0.02–0.09 px, the mean bias is ≤ 0.07 px,
  and the pose differs by 0.01–0.15 mm and 0.007–0.14°. A wrong axis flip, principal point or texture orientation
  would show errors of pixels and degrees.

### Scene randomisation (per trial)
- **Camera:** looks at a table point x ∈ [0.18, 0.30] m, y ∈ [−0.08, 0.08] m, from 0.5–0.8 m above the table.
  Optical axis tilted 0–30° from vertical in a random direction. Random roll. fovy uniform in 45–60°.
- **Board mount:** board centre about 10 cm beyond the fingertips along the approach axis, printed face along gripperframe +z.
  Then a random rotation (≤ 15°, random axis) and a random offset (±15 mm per axis). The holder is not modelled,
  so in the images the board floats just past the fingertips.
- **Poses (main set):** 15 per trial, uniform joint samples inside the limits (2 % margin), kept only if all of these hold:
  - the whole board (grid plus 4 mm) is in the image with a 15 px margin;
  - the printed face is within **50°** of the camera direction;
  - no ChArUco corner is hidden by the robot (ray cast against visible geoms);
  - no contacts (self-collision, floor, board vs. robot; the board touching the moving jaw is allowed);
  - every board corner is ≥ 20 mm above the table;
  - **every pair** of gripper orientations is ≥ 30° apart.

  I first used 60° for the face angle, but noise-free renders at 55–60° sometimes detected only 9–15 of 24 corners, so I lowered it to 50°.
- **Noise:** Gaussian image noise σ = 2 grey levels, independent per pixel and channel, rounded and clipped.
  Joint-reading noise σ = 0.05° on each of the 5 arm joints; `T_base_gripper` = FK(noisy joints).
  Images are rendered from the true joints.
- **Table points:** 50 per trial on the table plane, 0.12–0.40 m from the base axis, |azimuth| ≤ 90°,
  and inside the camera image. Error = |T_est · T_true⁻¹ · p − p|.
- **Isolation:** the solver receives copies of `images, T_base_gripper, K, board` only. The truth stays in the harness `Trial`.
  The oracle used below is a hidden `--selftest-oracle` flag that cannot be combined with `--solver`.
- **Determinism:** `_repro` regenerates and re-renders everything in a new process. On this machine the difference was
  exactly 0 for every solver tested.

## 1. Oracle (true `T_base_cam` returned) — every check passes
`python eval/N2/evaluate.py --selftest-oracle --mode gate --seed 1 --out <scratch>`

| Check | Result | Value |
| --- | --- | --- |
| failures ≤ 1 of 20 | PASS | 0 of 20 |
| translation median ≤ 2 mm | PASS | 0.000 mm |
| rotation median ≤ 0.2° | PASS | 0.0000° |
| table-point p95 ≤ 3 mm | PASS | 0.000 mm |
| median time ≤ 5 s | PASS | 0.000 s |
| cross-check ≤ 1.5 × reference | PASS | 0.000 mm vs 0.633 mm |
| reproducible | PASS | 0.00e+00 m |

**Verdict: PASS.** Smoke test with the oracle: `SMOKE: OK`.

## 2. Broken solvers — each one FAILS (seed 1)
| Check | identity | ignores robot poses | rotation transposed |
| --- | --- | --- | --- |
| failures ≤ 1 | **FAIL** 20/20 | **FAIL** 20/20 | **FAIL** 19/20 |
| translation median ≤ 2 mm | **FAIL** (no valid trial) | **FAIL** (no valid trial) | PASS 0.454 mm (1 valid trial) |
| rotation median ≤ 0.2° | **FAIL** | **FAIL** | **FAIL** 0.938° |
| table-point p95 ≤ 3 mm | **FAIL** | **FAIL** | **FAIL** 11.497 mm |
| median time ≤ 5 s | PASS 0.011 s | PASS 0.055 s | PASS 0.052 s |
| cross-check | **FAIL** | **FAIL** | PASS 0.454 vs 0.633 mm |
| reproducible | PASS | PASS | PASS |
| **Verdict** | **FAIL** | **FAIL** | **FAIL** |

- **identity:** returns `np.eye(4)`. Smoke: `SMOKE: NOT OK` (785 mm and 773 mm off).
- **ignores robot poses:** never reads `T_base_gripper` and treats the first detected board as the base (`inv(T_cam_board[0])`).
- **rotation transposed:** the Park reference with the rotation block transposed and the translation kept.
  Per-trial rotation errors were 0.9–55°. For a camera looking down, `R_base_cam` is close to a 180° rotation,
  and a 180° rotation is its own transpose. So the transpose error depends on the random camera roll,
  and in 1 of 20 trials it was under 1°. The failure count, the rotation median and the table-point p95 still catch it.
  The translation-only checks (translation median, cross-check) do not, as expected.

## 3. Reference solver on a sample gate run (seed 1)
`python eval/N2/evaluate.py --solver eval.N2.reference_opencv:calibrate_tsai --mode gate --seed 1 --out <scratch>`
(Tsai and Park both run on the same 20 trials in every gate.)

| Check (provisional threshold) | Tsai | Park |
| --- | --- | --- |
| failures ≤ 1 of 20 | 0/20 | 0/20 |
| translation median ≤ 2 mm | 0.422 mm (max 0.824) | 0.472 mm (max 0.871) |
| rotation median ≤ 0.2° | 0.0607° (max 0.123) | 0.0494° (max 0.100) |
| table-point p95 ≤ 3 mm | 0.748 mm (max 0.949) | 0.533 mm (max 1.061) |
| median time ≤ 5 s | 0.040 s | 0.040 s |
| reproducible | 0.00e+00 m | (same code path) |

With Tsai as the solver, the gate verdict was **PASS** on all 7 checks. Reference used for the cross-check: Tsai (lower median translation).

**Stress set (reported, not gated; 5 trials per condition, seed 1):**

| Condition | Tsai: failed / t med / r med / table p95 | Park: failed / t med / r med / table p95 |
| --- | --- | --- |
| 5 poses | 0/5 / 1.512 mm / 0.095° / 2.244 mm | 0/5 / 1.681 mm / 0.124° / 1.369 mm |
| 8 poses | 0/5 / 0.724 mm / 0.081° / 1.530 mm | 0/5 / 0.661 mm / 0.063° / 1.370 mm |
| low rotation variety (all within 5° of a centre, pairwise ≤ 10°; observed max 5.9°) | **5/5 failed** | **4/5 failed**; the one that passed: 7.942 mm / 0.492° / 8.198 mm |
| 3× noise (σ 6 grey levels, 0.15° per joint) | 0/5 / 1.396 mm / 0.139° / 2.355 mm | 0/5 / 1.342 mm / 0.087° / 2.047 mm |
| board partly out of view in 3 of 15 (25–75 % of corners in the image) | 0/5 / 0.462 mm / 0.068° / 0.999 mm | 0/5 / 0.419 mm / 0.042° / 0.612 mm |

On the low-variety set, OpenCV Tsai prints "Not enough informative motions" and returns a wrong result. That counts as a failed trial, not a crash.

**Are the provisional thresholds comfortable?** Yes. On this run the reference meets every gated threshold with a wide margin:
- translation 0.42 mm vs 2 mm (about 4.7×);
- rotation 0.061° vs 0.2° (about 3.3×);
- table p95 0.75 mm vs 3 mm (about 4×);
- 0 failures;
- time 0.04 s vs 5 s.

The worst single main trial was 0.87 mm / 0.12°. This is one seed (20 trials).
I have not changed any threshold. CJ decides whether to freeze them.

**Noise floor vs. method** (seed 1, the same 10 main trials re-generated with each noise setting; medians over 10 trials):

| Noise | Tsai t / r / table p95 | Park t / r / table p95 |
| --- | --- | --- |
| none | 0.200 mm / 0.015° / 0.167 mm | 0.199 mm / 0.020° / 0.170 mm |
| image only (σ 2) | 0.201 mm / 0.016° / 0.178 mm | 0.212 mm / 0.021° / 0.162 mm |
| joints only (0.05°) | 0.538 mm / 0.058° / 0.464 mm | 0.511 mm / 0.053° / 0.473 mm |
| both (gate setting) | 0.401 mm / 0.059° / 0.468 mm | 0.506 mm / 0.059° / 0.495 mm |

Reading:
- About 0.2 mm / 0.02° is the floor of the method plus detection and PnP on these renders, even with no noise.
- σ = 2 image noise adds almost nothing.
- The joint-reading noise (0.05°) is the dominant error source and roughly doubles to triples the error.
- A solver that only improves the hand-eye maths should not expect much below about 0.4 mm at this noise level.

## How "the better of the two" reference is chosen
- **Cross-check, in the gate:** the harness runs Tsai and Park on the same 20 main trials. It uses whichever has the lower
  median translation error **against the ground truth**, per run. This choice uses ground truth. The evaluator makes it,
  never a solver, and it can only make the cross-check stricter.
- **`reference_opencv.calibrate`** (convenience entry point, not used by the gate) picks between the two **without** ground truth,
  by the lower spread of the implied board-on-gripper position across images.
- Images are skipped if they have fewer than 8 ChArUco corners or a PnP RMS reprojection error above 2 px.

## Spec ambiguities / clarifications for CJ
1. **"Orientations spread at least 30° apart"**: implemented as *every pair* of the 15 gripper orientations ≥ 30° apart
   (observed min 30.0°, max 121–175° in samples). If you meant "overall spread ≥ 30°", the main set would be easier.
2. **Table-point p95**: pooled over the 50 points of every *non-failed* trial (as for the medians). Failed trials are counted
   only in the failure check.
3. **Workspace for table points**: 0.12–0.40 m from the base axis, in front of the robot (|azimuth| ≤ 90°), and visible in the image.
4. **Invalid result**: besides "not 4×4" and "non-finite", a result that is not a proper rigid transform (bottom row ≠ [0 0 0 1],
   or RᵀR ≠ I, or det R ≤ 0, tolerance 1e-6) counts as a failed trial.
5. **"Fully visible"** also requires the printed face within 50° of the camera direction and no corner hidden by the arm.
   **"Partly out of view"** = 25–75 % of the 24 corners inside the image.
6. **Stress set size**: 5 trials per condition (25 in total). "3× noise" = 3× both sigmas. "Within 10°" = all within 5° of a centre pose.
7. **Camera fovy** is randomised in 45–60° (K changes per trial and is always given). Camera roll about the optical axis is random.
8. **Cross-check is the binding accuracy check.** On seed 1 the limit was 1.5 × 0.422 = 0.633 mm, about 3× tighter
   than the 2 mm absolute threshold. The reference median changes with each run's trials (builder and reference run on the same trials).
9. **OpenCV version**: pip installed 5.1.0, not 4.x. The APIs used work unchanged. `requirements.txt` needs an entry (orchestrator).
10. **Determinism** holds on this machine (GPU EGL rendering, exact 0 difference). On a different GPU or driver the images
    could change slightly, but the reproducibility check compares two runs on the same machine, so it stays valid.

## Sample images (`eval/N2/selftest_media/`, downscaled to 640×480, detected ChArUco corners circled)
- `seed1_main_trial0_img0.png` — main trial, 24/24 corners.
- `seed1_main_trial0_img7.png` — main trial, oblique view, 22/24 corners.
- `seed1_stress_partial_view.png` — stress set, board partly out of the frame, 13/24 corners.
