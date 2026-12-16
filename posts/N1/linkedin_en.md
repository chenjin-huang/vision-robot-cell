<!-- Published 2026-12-16. Every number comes from results/N1/20261216T021544Z_seed1014274369/. Solver commit a9c24fe (report.md names it 4d4a3c8, its ID before the history rewrite). -->

Milestone 1 of my vision-guided robot cell: an inverse-kinematics solver for the low-cost SO-101 arm solved 100 of 100 random targets in simulation.

A simple damped-least-squares baseline, given the same targets and starting poses, left 11 unsolved. The new solver solved every target on the first attempt from the home pose, with a median of 0.85 ms per call (the baseline, which uses a finite-difference Jacobian, took 8.49 ms).

How it was built: I wrote the spec and a pass/fail gate, and designed a small AI agent team. A builder agent (Claude) wrote the code. The test harness was written and checked against deliberately broken solvers before any solver code existed; an independent evaluator agent then ran the gate once on a fresh random seed. I reviewed every step.

One honest caveat: the position error is essentially zero (2.3e-16 m) because the simulated robot model is exact. That shows the math is right, not that the arm is accurate. The real arm comes in milestone 5, where I expect millimetre-level error, and measuring it is the point.

Watch the wrist on the last two moves: the solver doesn't yet prefer the nearest solution — that's the next fix.

Next: hand-eye calibration.

Code, spec and raw results: https://github.com/chenjin-huang/vision-robot-cell

#robotics #inversekinematics #MuJoCo #AIagents #SO101
