# N1 harness self-test (prepared during project setup in the evaluator role, 2026-12-16)

Run in a cloud sandbox: 2 CPU cores, no GPU, Python 3, MuJoCo 4.1.0.
Timings on CJ's workstation will differ; the gate is measured on the evaluation machine.

## 1. Smoke test with the reference solver
`python eval/N1/evaluate.py --solver eval.N1.reference_dls:solve --mode smoke`
→ solved 10/10, 0 limit violations, median 3.31 ms. `SMOKE: OK`.

## 2. Full gate with the reference solver (seed 1)
| Check | Result | Value |
| --- | --- | --- |
| failures ≤ 2 | FAIL | 9 of 100 unsolved |
| median position error ≤ 0.1 mm | PASS | < 0.0001 mm |
| 95th percentile ≤ 0.5 mm | PASS | 0.0014 mm |
| joint limits | PASS | 0 violating attempts |
| median time ≤ 10 ms | PASS | 9.10 ms (finite-difference Jacobian) |
| reproducible | PASS | 0 difference across fresh processes |

Stress set: 17/20 solved.

## 3. Is "≤ 2 failures" achievable?
Same 100 targets (seed 1), Levenberg–Marquardt solver with analytic Jacobian (throwaway test code, not in the repo):

| Starts per target | Unsolved |
| --- | --- |
| 6 (what the gate gives) | 6 |
| 20 | 0 |
| 50 | 0 |
| 1, starting near the true angles | 0 |

Conclusion: every target is reachable and solvable; plain local solvers get stuck in local minima
with only 6 starts. The gate is achievable with a better initial guess or internal restarts.
A full gate run of this solver also showed 16 ms median time, so the builder must keep restarts cheap.

## 4. Negative tests (the harness must fail bad solvers)
| Solver | Expected | Result |
| --- | --- | --- |
| Returns shoulder_pan = 3.0 rad (outside limits) | fail joint limits | FAIL: 600 violating attempts, 100/100 unsolved |
| Ignores the target (always home pose) | fail failures | FAIL: 100/100 unsolved; smoke test `NOT OK` (0/10) |
