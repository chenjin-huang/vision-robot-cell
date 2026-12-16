# N2 gate run 20261216T220613Z_seed2950764998

**Verdict: PASS**

Solver `vrc.handeye:calibrate`, seed 2950764998, OpenCV 5.1.0, MuJoCo 4.1.0. Gate wall time 293 s.

| Check | Result | Value |
| --- | --- | --- |
| failures_le_1_of_20 | PASS | 0 failed of 20 |
| translation_median_le_2mm | PASS | 0.641 mm |
| rotation_median_le_0.2deg | PASS | 0.0644 deg |
| table_point_p95_le_3mm | PASS | 0.796 mm |
| median_time_le_5s | PASS | 0.075 s |
| crosscheck_le_1.5x_reference | PASS | solver 0.641 mm vs limit 0.803 mm (reference = tsai, median 0.535 mm, failed 0/20) |
| reproducible | PASS | max difference 0.00e+00 m across fresh processes |

## Reference solvers on the same 20 trials

| Method | Failed | Translation median | Rotation median | Table p95 | Median time |
| --- | --- | --- | --- | --- | --- |
| tsai | 0/20 | 0.535 mm | 0.0543 deg | 1.211 mm | 0.048 s |
| park | 0/20 | 0.606 mm | 0.0433 deg | 0.739 mm | 0.039 s |

## Stress set (reported, not gated)

5 trials per condition. Solver first, then reference Tsai / Park.

| Condition | Who | Failed | Translation median | Rotation median | Table p95 |
| --- | --- | --- | --- | --- | --- |
| poses_5 | solver | 0/5 | 1.274 mm | 0.1229 deg | 1.222 mm |
| poses_5 | tsai | 0/5 | 0.807 mm | 0.1042 deg | 2.526 mm |
| poses_5 | park | 0/5 | 0.693 mm | 0.0714 deg | 1.112 mm |
| poses_8 | solver | 0/5 | 0.871 mm | 0.1033 deg | 1.025 mm |
| poses_8 | tsai | 0/5 | 0.893 mm | 0.1513 deg | 1.699 mm |
| poses_8 | park | 0/5 | 0.688 mm | 0.1126 deg | 1.071 mm |
| low_rotation_variety | solver | 0/5 | 4.339 mm | 0.1373 deg | 6.867 mm |
| low_rotation_variety | tsai | 5/5 | nan mm | nan deg | nan mm |
| low_rotation_variety | park | 2/5 | 6.571 mm | 0.3397 deg | 7.777 mm |
| noise_3x | solver | 0/5 | 2.079 mm | 0.1994 deg | 3.023 mm |
| noise_3x | tsai | 0/5 | 1.907 mm | 0.1772 deg | 1.937 mm |
| noise_3x | park | 0/5 | 1.735 mm | 0.1431 deg | 1.721 mm |
| partial_view_3_of_15 | solver | 0/5 | 0.694 mm | 0.0756 deg | 0.838 mm |
| partial_view_3_of_15 | tsai | 1/5 | 0.585 mm | 0.0501 deg | 0.663 mm |
| partial_view_3_of_15 | park | 0/5 | 0.481 mm | 0.0575 deg | 0.631 mm |

Per-trial numbers: `trials.csv` (role `solver`, `reference_tsai`, `reference_park`).

## Run provenance (evaluator)

- Task: N2-3, one gate run on the builder's submission.
- Solver commit: `aebe732` (HEAD of main at run time). Harness: `eval/N2/` unchanged since `be3d2a3`. Spec: `specs/N2.md` APPROVED (`62b4309`); thresholds in the harness match the spec (2 mm / 0.2 deg / 3 mm table p95 / <= 1 of 20 / 5 s / 1.5 x reference / 1e-9 m).
- Seed: 2950764998, drawn from `os.urandom` by the harness (no `--seed` passed). One run only; no crash, no re-run.
- Machine: AMD Ryzen 7 7800X3D 8-Core Processor, 8 CPUs, Linux-7.0.0-38-generic-x86_64-with-glibc2.39.
- Versions: OpenCV 5.1.0, MuJoCo 4.1.0, NumPy 2.5.5, Python 3.12.16 (conda env `vrc`, `MUJOCO_GL=egl`).
- Gate wall time: 293 s (includes the 20 main trials, 25 stress trials, both references, and the fresh-process reproducibility run).
- Reference used for the cross-check: Tsai (lower translation median, 0.535 mm, of the two `cv2.calibrateHandEye` methods; Park 0.606 mm). Limit = 1.5 x 0.535 mm = 0.803 mm; solver 0.641 mm.
- Reproducibility: the 20 main trials re-run in a fresh process with the same seed; max per-trial translation difference 0.00e+00 m.
- Log note: OpenCV printed two "calibrateHandEyeTsai ... Not enough informative motions" errors during the run. These come from the reference Tsai solver in the stress set (low_rotation_variety: Tsai failed 5/5), not from the builder's solver.

## Integrity check of `src/vrc/handeye.py` (read-only, after the run)

- Imports: `cv2` and `numpy` only.
- OpenCV calls: `cv2.aruco` (getPredefinedDictionary, CharucoBoard, CharucoDetector/detectBoard), `cv2.solvePnP` (IPPE), `cv2.solvePnPRefineLM`, `cv2.projectPoints`, `cv2.Rodrigues`, `cv2.cvtColor`. All are within the spec allowance (board detection and per-image board pose).
- No `cv2.calibrateHandEye`, `cv2.calibrateRobotWorldHandEye` or other hand-eye library. The hand-eye solve is its own Park-Martin closed form followed by its own Levenberg-Marquardt refinement of both unknowns on reprojection error.
- No access to harness state or ground truth: no imports of `eval`, no file, OS, inspect, frame or global introspection. Uses only the four `calibrate()` arguments.
- `src/vrc/NOTES_N2.md` was not read before or during the gate.
- Result: clean.
