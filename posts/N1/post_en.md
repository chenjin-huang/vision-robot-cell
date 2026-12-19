<!-- Published 2026-12-16 on Medium: https://medium.com/@cjhuanglab/letting-an-ai-agent-team-write-robot-code-without-grading-its-own-homework-d87f7d0fb6c6
     Every number comes from results/N1/20261216T021544Z_seed1014274369/. Solver commit a9c24fe (report.md names it 4d4a3c8, its ID before the history rewrite). -->

# N1: an IK solver for the SO-101 arm solved 100 of 100 targets

This project is a desktop cell where a camera finds defective parts and a low-cost SO-101 arm removes them.
Milestone N1 is the foundation: forward and inverse kinematics for the arm, written from scratch and tested in simulation.

**Result:** on 100 random reachable targets, the solver left **0 unsolved**.
A simple damped-least-squares (DLS) baseline, given the same targets and the same starting poses, left **11 unsolved**.
Every target was solved on the first attempt, starting from the home pose.

## How it was built
- **CJ** wrote the milestone spec and its pass/fail gate, and designed the AI agent team that does the work.
- A **builder agent** (Claude) wrote the kinematics code.
- The test harness was written and checked against deliberately broken solvers before any solver code existed; an independent evaluator agent then ran the gate once on a fresh random seed.
- **CJ** reviewed each step and approved the spec and every decision.
The rules for the team are in `CLAUDE.md` in the repo.

## The problem
The SO-101 has 5 arm joints, so it can't reach an arbitrary 6-D pose.
Each target is a gripper position (3 numbers) plus the direction the gripper points (2 numbers): exactly 5 constraints.
A target counts as solved when the position is within 1 mm, the direction within 1°, and every joint is inside its limits.

Local solvers like DLS get stuck in local minima on this arm.
With only a few random restarts, some reachable targets are never found.

## Method
- Forward kinematics computed from the model's joint axes and offsets, without MuJoCo's FK.
- Initial guesses computed from the arm's geometry: shoulder pan from the target direction, elbow-up and elbow-down from a two-link solution, and wrist angles from what remains.
- Each guess refined with Levenberg–Marquardt, kept inside the joint limits at every step. No random restarts; the same input always gives the same output.

## How it was checked
The evaluator ran the gate once, on a fresh random seed (1014274369), and measured errors with MuJoCo's own kinematics, not the solver's.

| Check | Pass if | Measured |
| --- | --- | --- |
| Unsolved targets | ≤ 2 of 100 | 0 of 100 |
| Position error, median | ≤ 0.1 mm | 2.3e-16 m |
| Position error, 95th percentile | ≤ 0.5 mm | 4.2e-16 m |
| Joint-limit violations | 0 | 0 |
| Median time per call | ≤ 10 ms | 0.85 ms |
| Same errors in a fresh process | ≤ 1e-9 m difference | 0 m |

Speed: a median of 0.85 ms per call, vs 8.49 ms for a simple DLS baseline (finite-difference Jacobian) on the same targets.
A stress set of 20 targets near joint limits and near singular poses (not part of the gate): 20 of 20 solved, also on the first attempt.
Machine: AMD Ryzen 7 7800X3D.

## Why the error is essentially zero, and why that won't last
The position errors are at floating-point rounding level because in simulation the robot model is exact:
the solver and the evaluator use the same geometry, with no manufacturing tolerance, backlash or calibration error.
That says the math is right, not that the arm is accurate.
The real arm comes in N5, and millimetre-level error is expected there. Measuring it is the point of that milestone.

## Known weaknesses
- The solver does not yet prefer the solution nearest the current pose, so consecutive targets can flip between elbow-up and elbow-down. N3 (pick and place) will need that fixed.
- An unreachable target returns a best-effort pose without a failure flag; callers check it with forward kinematics.

Code, spec and the full gate results: https://github.com/chenjin-huang/vision-robot-cell
Results file: `results/N1/20261216T021544Z_seed1014274369/`

Next: N2, hand-eye calibration.
