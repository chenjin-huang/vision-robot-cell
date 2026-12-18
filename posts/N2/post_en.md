<!-- Published 2026-12-17 on Medium: https://medium.com/@cjhuanglab/a-hand-eye-calibration-that-cant-say-i-don-t-know-7044297954c6
     Every number comes from results/N2/20261216T220613Z_seed2950764998/ (results.json, report.md, trials.csv).
     Solver commit aebe732. -->

# N2: a hand-eye calibration that can't say "I don't know"

The camera in this project is fixed above the table, and the SO-101 arm works below it.
Before the arm can pick anything the camera sees, the system has to know exactly where the camera is relative to the robot base.
That is hand-eye calibration, and milestone N2 does it in simulation, where the true camera pose is known, so the error can be measured exactly.

The calibration passed its gate. The most useful result, though, came from a stress test that isn't gated.

## The finding: a plausible wrong answer
Hand-eye calibration needs the gripper to visit poses with different orientations.
In one stress condition, all 15 poses of a trial differ by at most 7.2° in orientation, too little to solve the problem reliably.

Nobody said no. On those 5 trials, all three solvers returned an answer every time, with no exception raised. Only Tsai's trials logged "Not enough informative motions" (twice, in OpenCV's log), and Tsai still returned an answer; Park and ours gave no warning at all. A warning that only appears in a log is effectively no warning, which is why N5 must refuse or warn in a way the caller sees.

| Solver | What it returned | Counted as failed (> 10 mm or > 1°) |
| --- | --- | --- |
| Tsai (OpenCV) | camera position off by 645–876 mm, rotation off by 168–179° | 5 of 5 |
| Park (OpenCV) | off by 5.4–6.8 mm in 3 trials, about 13 mm in 2 | 2 of 5 |
| This project's solver | off by 2.9–8.2 mm (median 4.3 mm) | 0 of 5 |

![Normal pose set vs low rotation variety](media/n2_pose_variety.png)
*Left: 15 calibration poses at many angles. Right: nearly parallel poses, too little rotation to calibrate.*

![The same poses in motion](media/n2_pose_variety_wide.gif)
*The same poses in motion: each outline stays where the board was. (Right: zoomed in about 1.8×.)*

Tsai's answer is obviously wrong, so nobody would use it.
Park's (about 5–13 mm) and ours (2.9–8.2 mm) are the dangerous case: plausibly wrong, with no warning to the caller.
Two of the three solvers gave believable wrong answers.
Ours never crossed the failure line, but that is not a success: a camera pose that is 4 mm off looks fine,
and every pick would then miss by several millimetres (in those low-variety trials, the 95th-percentile error on table points was 6.9 mm).
A calibration routine should recognise that the poses don't contain enough rotation and refuse to answer.
According to the builder's notes, this one only detects the extreme case (all rotations about a single axis). I decided that the spec for the real-arm milestone, N5, must require detecting near-degenerate pose sets: the solver has to refuse, or warn in a way the caller sees.

## The gate
20 calibration trials, each with a new random camera pose (0.5–0.8 m above the table, tilted 0–30°), a new random board mount, 15 robot poses, image noise and joint-reading noise.
An independent evaluator ran it once, on a fresh random seed (2950764998), and measured errors against the true camera pose.

| Check | Pass if | Measured |
| --- | --- | --- |
| Failed trials | ≤ 1 of 20 | 0 of 20 |
| Camera position error, median | ≤ 2 mm | 0.641 mm |
| Camera rotation error, median | ≤ 0.2° | 0.064° |
| Error on table points, 95th percentile | ≤ 3 mm | 0.796 mm |
| Median time per calibration | ≤ 5 s | 0.075 s |
| Position error vs OpenCV reference | ≤ 1.5 × reference (0.803 mm) | 0.641 mm |
| Same errors in a fresh process | ≤ 1e-9 m difference | 0 m |

"Table points" is the number that matters for picking: 50 points on the table, mapped from the camera to the robot with the estimated and the true camera pose.

## The honest comparison with OpenCV
On the same 20 trials, OpenCV's two classic methods:

| | Position median | Rotation median | Table points, 95th pct | Time |
| --- | --- | --- | --- | --- |
| This project | 0.641 mm | 0.064° | 0.796 mm | 0.075 s |
| Tsai (OpenCV) | 0.535 mm | 0.054° | 1.211 mm | 0.048 s |
| Park (OpenCV) | 0.606 mm | 0.043° | 0.739 mm | 0.039 s |

It is about OpenCV's level: slightly worse on position, better than Tsai on table points (0.80 vs 1.21 mm).
Rotation is also slightly worse than both, and on table points it is close to Park's (0.80 vs 0.74 mm).
The gate only asked it to stay within 1.5× of the better OpenCV method, and it did, but that cross-check had the least margin of all the checks.
Under 3× noise (stress, not gated) it was the weakest of the three on table points: 3.02 mm vs 1.94 mm (Tsai) and 1.72 mm (Park).

## A gap in the spec
The function receives the board layout as a `board` dictionary. The spec said what it contains (dictionary, squares, square and marker size)
but not the key names. The builder's first smoke test failed because the harness used `square_length_m` and `marker_length_m`;
the builder then made the solver accept several spellings. That works, but it is a guess, not an interface.
I decided that from N3 on, every spec defines its input formats down to key names, units and shapes.

## How it was built
- **CJ** wrote the spec, set the pass/fail thresholds, and confirmed them only after the OpenCV reference had been run against them, before any solver code existed.
- The test harness was written and self-tested by an independent evaluator agent before any solver code existed: a solver returning the true answer passes every check, and three deliberately broken solvers fail.
- A **builder agent** (Claude) wrote the solver: OpenCV only finds the board in each image; the hand-eye solve (Park–Martin, then a non-linear refinement on reprojection error) is its own.
- The evaluator ran the gate once, on a fresh seed, and checked afterwards that the solver used no hand-eye library and no ground truth.
- **CJ** reviewed every step.

## What simulation doesn't show
Here the camera has no lens distortion, its intrinsics are known exactly, and the board is perfectly flat and printed.
The real camera and arm come in N5, where these errors will be larger.

Code, spec and the full gate results: https://github.com/chenjin-huang/vision-robot-cell
Results: `results/N2/20261216T220613Z_seed2950764998/`
