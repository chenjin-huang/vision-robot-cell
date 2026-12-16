# Decisions (CJ only)

| Date | Decision |
|---|---|
| 2026-12-16 | Budget: about 1/5 of the Claude Max 5x plan's usage for this project |
| 2026-12-16 | Repo stays private until the N1 gate passes, then goes public |
| 2026-12-16 | Oversight: agents run between checkpoints; CJ is asked only at checkpoints (see `CLAUDE.md`) |
| 2026-12-16 | Posts are written in both English and Traditional Chinese |
| 2026-12-16 | Gates are for examination only; builders do not tune toward gate numbers |
| 2026-12-16 | N1 gate keeps the failure limit at ≤ 2 of 100 |
| 2026-12-16 | Approved `specs/N1.md` (frozen) |
| 2026-12-16 | History rewritten for privacy (personal email removed from all commits; future commits use the GitHub noreply address). All commit IDs changed (maps: `~/projects/vrc-commit-map*.txt`). Final IDs: N1 solver commit `a9c24fe` (was `4d4a3c8`); N1 results commit `b96befe` (was `1065cd0`). `results/N1/20261216T021544Z_seed1014274369/report.md` still names the solver as `4d4a3c8`; that is the same code, now `a9c24fe`, and the results file is left unedited. |
| 2026-12-16 | Guard fixed to handle force pushes: when the push base no longer exists, `check_ownership.py` checks every commit (`c174663`). The two red guard runs before it were crashes on the missing base, not ownership violations. |
| 2026-12-16 | Repo made public (https://github.com/chenjin-huang/vision-robot-cell), after the N1 gate PASS, the history rewrite and a green guard run on `3810cfe` |
| 2026-12-17 | N2 spec approved. Thresholds frozen as written; cross-check 1.5 × reference median kept (own solver must match OpenCV).

## N2 (2026-12-17, CJ)
- N2 spec approved.
- Own hand-eye solver; OpenCV only for board detection and per-image pose.
- Thresholds frozen as written: 2 mm / 0.2° / 3 mm (table-point p95) / ≤ 1 of 20 failures / 5 s.
- Cross-check kept at 1.5 × the better reference median (Tsai or Park): the own solver must match OpenCV's accuracy.
- Evaluator's interpretations accepted: every pair of the 15 poses ≥ 30° apart; board within 50° of the camera.
- Gripper frame = site `gripperframe`; base = robot base body.
