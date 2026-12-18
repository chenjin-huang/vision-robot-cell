<!-- Posted 2026-12-17/18; links to the Medium article published 2026-12-17: https://medium.com/@cjhuanglab/a-hand-eye-calibration-that-cant-say-i-don-t-know-7044297954c6
     Numbers from results/N2/20261216T220613Z_seed2950764998/. -->

Milestone 2 of my vision-guided robot cell: hand-eye calibration in simulation. It passed every check, but the most useful result came from a test outside the gate.

In the gate (20 random camera setups, with image and joint noise), the camera position error had a median of 0.641 mm, and 95% of table points were within 0.796 mm. That's about OpenCV's level: slightly worse on position (Tsai 0.535 mm, Park 0.606 mm), better than Tsai on table points (0.80 vs 1.21 mm).

Then the stress test: robot poses with at most 7.2° of rotation between them, too little to calibrate reliably. No solver refused. OpenCV's Tsai returned camera poses hundreds of millimetres off: obviously wrong. OpenCV's Park (about 5–13 mm off) and ours (2.9–8.2 mm) were plausibly wrong, with no warning to the caller. Only Tsai's trials logged "Not enough informative motions". Two of three solvers gave believable wrong answers.

In the image: left, 15 calibration poses at many angles; right, nearly parallel poses, too little rotation to calibrate.

A warning that only appears in a log is effectively no warning. So I decided: when the real arm arrives (milestone 5), the calibration must refuse, or warn in a way the caller sees.

How it was built: I wrote the spec and thresholds; a builder agent (Claude) wrote the solver; an independent evaluator agent ran the gate once on a fresh seed.

Code and raw results: https://github.com/chenjin-huang/vision-robot-cell

#robotics #computervision #handeyecalibration #MuJoCo #AIagents
