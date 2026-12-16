# N2 notes: eye-to-hand calibration (builder-sim)

## Method (`vrc/handeye.py`, `calibrate`)
Model per image i: `T_base_gripper[i] @ Y = X @ C_i`, with `X = T_base_cam` (returned),
`Y = T_gripper_board` (nuisance) and `C_i = T_cam_board` seen in image i.
1. **Detection / per-image pose (OpenCV, allowed part):** `cv2.aruco.CharucoDetector` on the grey
   image, then `solvePnP` (IPPE, planar) + `solvePnPRefineLM` with the given K and zero distortion.
2. **Closed-form start (own code, Park & Martin):** for all pairs i<j, `A = G_j G_i^-1` and
   `B = C_j C_i^-1` satisfy `A X = X B`. Rotation: Kabsch/SVD fit of `alpha = R_X beta` on the log-map
   vectors (pairs with < 2 deg robot rotation are skipped). Translation: stacked least squares on
   `(R_A - I) t_X = R_X t_B - t_A`. `Y` = chordal mean of `G_i^-1 X C_i`.
3. **Refinement (own code):** Levenberg-Marquardt over the 12 parameters of X and Y (left-multiplied
   rotation increments + additive translation), minimising the reprojection error of every detected
   ChArUco corner through `X^-1 G_i Y`, with a Huber weight (2 px). Central-difference Jacobian.
   Then one outlier pass: views with RMS > max(3 x median, 1 px) are dropped and LM is re-run.
No SciPy and no hand-eye library; numpy + OpenCV (detection/PnP only).

## Key choices
- Reprojection error is the natural metric for σ = 2 grey-level image noise and it lets every
  corner count, rather than one noisy pose per image. Both unknowns are refined jointly, so `Y`
  errors are not pushed into `X`.
- **Bad images are skipped**: < 8 ChArUco corners, corners all on one row/column, PnP failure,
  PnP RMS > 3 px, or board behind the camera. Partly visible boards are used with the corners found.
- **Too few views**: with < 3 usable views, or motions that all rotate about one axis, `calibrate`
  raises `ValueError` with a clear message (no guessed answer).
- Deterministic: no random sampling (no RANSAC), fixed order and iteration rules.
- Board dict: reads `dictionary`, `squares`/`squares_x`/`squares_y`, `square_length(_m)`,
  `marker_length(_m)`, optional `legacy_pattern`.

## Dev results (`sim/handeye_dev.py`, own scene, not the gate)
Random camera 0.5–0.8 m high, tilt 0–30 deg; random board mount; 15 poses ≥ 30 deg apart;
image σ = 2 grey levels, joint σ = 0.05 deg. 15 trials: median 0.42 mm / 0.033 deg, table-point
p95 0.72 mm, 0.05 s per call. 3x noise: 1.57 mm / 0.20 deg. 5 poses: 1.25 mm / 0.17 deg.
The MuJoCo-to-OpenCV camera convention (`R_cv = R_mj @ diag(1,-1,-1)`) was checked against the
PnP pose of the rendered board.

## Known weaknesses
- Joint-reading noise is not modelled: `T_base_gripper` is treated as exact, so the robot error
  enters only through the image-weighted fit (a per-pose robot-error model would be more correct).
- Park & Martin needs rotation variety; with near-parallel rotation axes the start (and the
  problem itself) is ill-conditioned. Only the "single axis" case is detected and raised.
- Only one outlier-rejection pass; no robust handling of a wrongly detected board pose beyond
  the PnP RMS check and the Huber weight.
- Numeric Jacobian: fine at this size (~0.05 s), but not the fastest possible.
