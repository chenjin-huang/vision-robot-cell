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
| 2026-12-17 | Approved `specs/N2.md` (frozen) |
| 2026-12-17 | N2: own hand-eye solver; OpenCV only for board detection and per-image board pose |
| 2026-12-17 | N2 thresholds frozen as written: 2 mm / 0.2° / 3 mm (table-point p95) / ≤ 1 of 20 failures / 5 s |
| 2026-12-17 | N2 cross-check kept at 1.5 × the better reference median (Tsai or Park): the own solver must match OpenCV's accuracy |
| 2026-12-17 | N2 evaluator interpretations accepted: every pair of the 15 poses ≥ 30° apart; board within 50° of the camera |
| 2026-12-17 | N2 frames: gripper = site `gripperframe`; base = robot base body |
| 2026-12-17 | From N3 on, every spec defines its input formats down to key names, units and shapes (N2 left the board dict's keys unnamed) |
| 2026-12-17 | N2 stress finding: under low rotation variety all three solvers return an answer (OpenCV only logs a warning); ours is plausibly wrong (3–8 mm). N5 spec must require detection of near-degenerate pose sets: refuse, or warn in a way the caller sees (not only a log) |
| 2026-12-18 | N5 stretch goal (not gated): when the pose set is near-degenerate, suggest a next pose (least-covered rotation axis), checked for reachability with the N1 IK |
| 2026-12-19 | Approved `specs/N3.md` (frozen). Thresholds frozen after the evaluator's self-test; cycle time raised to 10 s |
| 2026-12-19 | N3 honesty: 10 gated miss trials added; 0 false "done" over all 60 trials and ≥ 9 of 10 miss trials must end "failed" |
| 2026-12-19 | N3 cross-check kept at reference − 2; gripper facts stated in the spec; joint-limit tolerance 1e-6 rad; low-friction stress 0.15 |
| 2026-12-19 | N3 spec amended before the builder started: miss-trial boxes capped at 0.0376 m and each must be a sure miss (a longer box can be gripped by its end, penalising an honest "done"); collisions counted over all 60 trials; builder must not read `eval/N3/` |
| 2026-12-19 | N3 known issue: an off-centre grip reads the same as a centred one, so a "done" can be ~15 mm off. Candidate N5 requirement: verify placement with the camera before reporting "done" |
| 2026-12-19 | N4 split: N4a = camera finds the box in simulation (uses N2 calibration, feeds N3 policy, must report "no box"); N4b = defect detection on MVTec AD (metal_nut, screw, transistor), TensorRT FP16 on the RTX 5080. N4a first |
| 2026-12-19 | N4a scoring refined: false positives weighted by cost on the robot. Wrong pose on a real box: 0 (highest priority); invented box on an empty table: ≤ 2 of 100 empty trials; missed resolvable boxes (≥ 20 px): ≤ 1; recall by size reported |
| 2026-12-19 | N4a Decision 12: yaw error modulo 90° for near-square boxes (horizontal sides within 2 mm), modulo 180° otherwise |
| 2026-12-19 | Approved `specs/N4a.md` (frozen), Decisions 1–12 |
| 2026-12-19 | N4a: the false-"done" attribution check (3 mm / 6°) uses the same Decision 12 yaw error as the wrong-pose test and the yaw median |
| 2026-12-19 | N4a Decision 13 (audit before the builder): arm collisions 0 and joint limits 0 gated over all end-to-end trials; a `None` in a box trial counts as not placed; N3 policy pinned at b9de379; pose = box centre; position errors horizontal; wording aligned with Decision 12. No threshold changed |
| 2026-12-19 | N4a Decision 14: near-square cutoff 0.004 m (N3 jaw clearance) instead of 0.002 m; "resolvable" measured on the top face's narrowest width. Compliance checklist reviewed and accepted |
| 2026-12-19 | N4a Decision 15: builder must not read eval/N4a/ or eval/N3/ beyond the smoke command (proposed by the orchestrator, confirmed by CJ) |
| 2026-12-20 | N4a known issues (not fixed; gate passed): locate calls cv2.setRNGSeed(1), changing OpenCV's global random state (fix when the code is next touched, with a re-gate); "missed resolvable" passed with 0 margin (1 of 44; the reference found that box); harsh-light median 47.5 ms, near the 50 ms limit (stress only) |
| 2026-12-21 | Approved `specs/N4b.md` (frozen), Decisions 1–12; thresholds provisional until the evaluator's self-test (Decision 3) |
| 2026-12-21 | N4b amended after the self-test (Decisions 13–16): screw reported, not gated; "near" judged at the best threshold; escape limits metal_nut 2%, transistor 4%; thresholds frozen |
| 2026-12-21 | N4b closed as FAIL after 2 of 2 loops (Decision 4). Scores pass at the best threshold; the calibration threshold rule did not reach the escape limits (loop 1: transistor 5.71%; loop 2: metal_nut 2.58%, transistor 5.71%). No third loop and no threshold change (Decision 3). Candidate follow-up: calibration from held-out good parts, as a new spec |
