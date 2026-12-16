# N1 gate run 20261216T021544Z_seed1014274369

**Verdict: PASS**

Solver `vrc.ik:solve`, seed 1014274369, MuJoCo 4.1.0.

| Check | Result | Value |
| --- | --- | --- |
| failures_le_2 | PASS | 0 failed of 100 |
| median_pos_le_0.1mm | PASS | 0.0000 mm |
| p95_pos_le_0.5mm | PASS | 0.0000 mm |
| joint_limits_zero_violations | PASS | 0 violating attempts |
| median_time_le_10ms | PASS | 0.85 ms |
| crosscheck_vs_reference | PASS | builder 0.00000 mm vs limit 0.01000 mm (reference median 0.00000 mm, solved 89/100) |
| reproducible | PASS | max difference 0.00e+00 m across fresh processes |

## Stress set (reported, not gated)

20/20 solved (near joint limits and near singular poses). See `targets.csv`, rows with kind `near_limit` / `near_singular`.

## Run context (added by evaluator)

- Solver commit: `4d4a3c8357fc941cf2db7e1bbfa16b16114e8b92` (`4d4a3c8`, HEAD of main; `src/` and `sim/` clean at run time).
- Command: `python eval/N1/evaluate.py --solver vrc.ik:solve --mode gate` (fresh seed from `os.urandom`, not chosen). One gate run; no re-runs.
- Run started 2026-12-16T02:15:44Z, harness exit code 0, total wall time 1.98 s (includes reference solver and the fresh-process reproducibility re-run).
- Machine: AMD Ryzen 7 7800X3D (8 logical CPUs visible to the OS), 62 GB RAM, Ubuntu 24.04, Linux 7.0.0-38-generic, load average 0.22 at end of run.
- Software: conda env `vrc`, Python 3.12.16, NumPy 2.5.5, MuJoCo 4.1.0.
- Timing: solve() median 0.849 ms, p95 0.863 ms (main set, 100 calls, all solved on the first attempt from home); stress set median 0.859 ms.
- Reproducibility: harness re-ran the 100 main targets in a new Python process with the same seed; max per-target position-error difference 0.00e+00 m (tolerance 1e-9 m).
- Reference DLS (`eval/N1/reference_dls.py`) on the same targets: 89/100 solved, median 4.90e-09 m; cross-check limit = max(2 x 4.90e-09 m, 1.0e-05 m) = 1.0e-05 m.

## Main-set error detail (from results.json)

- Position error over solved targets: median 2.34e-16 m, p95 4.19e-16 m, max 4.94e-16 m.
- Approach-axis error: median 0.0 deg, p95 0.0 deg (below float resolution of the arccos measure).

## Integrity note

Errors at machine precision on every target, so after the run the evaluator read `src/vrc/ik.py` and grepped `src/vrc/` (read-only).
There is no access to harness state (no frame inspection, no import of `eval/`, no use of `q_true`), and MuJoCo is used only for model name/ID lookups.
The method is a closed-form geometric seed from the builder's own FK followed by Levenberg-Marquardt refinement to 1e-9 m / 1e-8 rad, which accounts for the near-zero errors.

## Stress set summary

near_limit 10 + near_singular 10: 20/20 solved, 0 limit violations, position error median 2.84e-16 m, max 5.10e-16 m, mean 1.0 attempts.
