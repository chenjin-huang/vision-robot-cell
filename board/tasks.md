# Task board

Status values: `todo` · `doing` · `submitted` · `pass` · `fail` · `blocked (needs Jimmy)`

## N1 — Frames and kinematics (simulation)

| ID | Task | Owner | Status | Loop | Notes |
|---|---|---|---|---|---|
| N1-0 | Approve `specs/N1.md` | Jimmy | pass | — | Approved 2026-12-16 (see `board/decisions.md`) |
| N1-1 | Evaluator harness + smoke test in `eval/N1/` | evaluator | pass | — | Harness self-tested with mink as stand-in solver (see `eval/N1/SELFTEST.md`) |
| N1-2 | Forward kinematics, own implementation (`src/vrc/kinematics.py`) | builder-sim | pass | 1 | Commit `a9c24fe` (was `4d4a3c8` before history rewrite); gate PASS loop 1 |
| N1-3 | Inverse kinematics, own implementation (`src/vrc/ik.py`) | builder-sim | pass | 1 | Commit `a9c24fe` (was `4d4a3c8`); gate PASS loop 1; builder ~47k tokens |
| N1-4 | Full gate run | evaluator | pass | 1 | PASS 7/7, `results/N1/20261216T021544Z_seed1014274369/` (commit `b96befe`, was `1065cd0`); evaluator ~32k tokens |
| N1-5 | Draft README section and posts (EN + 繁中) | orchestrator → Jimmy | doing | — | Jimmy approved drafting 2026-12-16; drafts for Jimmy's review, not published |

## Team metrics (fill per milestone)

| Milestone | Gate first try? | Loops | Times Jimmy stepped in | Problems found after pass | Usage note |
|---|---|---|---|---|---|
| N1 | yes | 1 | 1 (conda env note) | Guard crashed on force push after history rewrite; fixed by Jimmy (`c174663`) | 1 loop; builder ~47k + evaluator ~32k subagent tokens, well within share |
