<!-- Posted 2026-12-20; links to the Medium article published 2026-12-20: https://medium.com/@cjhuanglab/the-camera-finds-the-box-and-says-so-when-there-isnt-one-eb48bd7322f0
     Numbers from results/N4a/20261219T092445Z_seed2580812158/; thresholds from specs/N4a.md. -->

Milestone 4a of my vision-guided robot cell: the camera finds the box. In simulation, with my own code end to end.

Shown 100 empty tables, the locator said "no box" 100 times out of 100. Shown 50 boxes, the whole chain placed 49, with 0 arm collisions: camera image → my own hand-eye calibration (N2) → box pose → my own pick-and-place policy (N3). The one box it didn't place was the one it didn't find, and it said so, so the arm never moved.

The scoring split false positives by what they cost on a robot. A wrong pose on a real box can make the arm hit it, so 0 are allowed. An invented box on an empty table only costs a cycle (the gripper closes on air and reports "failed"), so up to 2 in 100 are allowed.

Two rules came out of the evaluator's self-test, before any locator code existed:
- 100 empty tables, because "0 of 10" says very little.
- A near-square box looks the same turned 90°, so its angle is checked modulo 90° when its sides differ by 4 mm or less, the gripper's clearance.

Calibration's share of the error: the position median is 0.43 mm with the true camera pose and 0.57 mm with the calibrated one.

Honest caveats:
- The missed-box check passed with zero margin. One clearly visible box was missed, the limit is one, and the reference locator found that box.
- In the stress set (not gated), one box came out 11° off in angle: just over the line, so it counts as a wrong pose. The pick-and-place still placed it correctly.
- The builder's first version took the simulator's checkered floor for the table. The smoke test caught it before any gate run.

How it was built: I wrote the spec; a builder agent (Claude) wrote the locator under a rule not to read the tests; an independent evaluator agent ran the gate once on a fresh seed.

In the animation: two gate trials in real time. Left, the camera's image with the located box; right, the arm picking it up. Then an empty table: "no box", and the arm doesn't move.

Full write-up: https://medium.com/@cjhuanglab/the-camera-finds-the-box-and-says-so-when-there-isnt-one-eb48bd7322f0
Code and raw results: https://github.com/chenjin-huang/vision-robot-cell

#robotics #computervision #MuJoCo #AIagents #simulation
