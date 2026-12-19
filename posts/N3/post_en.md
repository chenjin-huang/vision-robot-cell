<!-- Published 2026-12-19 on Medium: https://medium.com/@cjhuanglab/a-pick-and-place-robot-that-knows-when-it-missed-fd7ec8445d62
     Every number comes from results/N3/20261218T225136Z_seed2063777319/ (results.json, report.md, trials.csv),
     except thresholds and the 0.0376 m miss-trial cap, which come from specs/N3.md. Policy commit b9de379. -->

# N3: a pick-and-place robot that knows when it missed

Milestone N3 has the SO-101 arm pick up a small box and put it in a target zone, in MuJoCo physics, with its own gripper.
The policy gets only an *estimate* of where the box is (with noise, standing in for calibration and perception error) and its own joint readings.
It never sees the true box pose or any contact information.

It passed every check. But on the trials where everything goes right, you can't tell it apart from a script that checks nothing.

## The finding: the normal trials can't tell honest from blind
The gate compares the policy with a reference: a plain scripted grasp that goes down, closes, lifts, moves, releases and reports "done", whatever happened.

| | Our policy | Blind reference |
| --- | --- | --- |
| 50 normal trials: placed | 50 / 50 | 50 / 50 |
| 50 normal trials: placement error, median | 2.49 mm | 2.76 mm |
| 50 normal trials: cycle time | 7.60 s | 6.50 s |
| 10 miss trials: said "done" | 0 | **10** |
| 10 miss trials: said "failed" | **10** | 0 |

On the 50 normal trials both placed every box. The reference was even faster, because it never stops to check anything.
Only the 10 miss trials separate them. In those, the estimated box pose is 20–30 mm off along the box, so a grasp at the estimate closes on nothing.
The reference lifted an empty gripper, moved it to the target, opened it and said "done", 10 times out of 10.
Our policy said "failed" on all 10, each time at 3.32 s, right after closing the gripper.

![One of the gate's miss trials: blind script vs our policy](media/n3_miss_trial_wide.gif)
*One of the gate's miss trials, replayed in slow motion: the blind script carries an empty gripper to the target and says "done"; our policy says "failed" right after closing.*

It can tell because the gripper joint stops where it meets resistance. Closed on nothing, the joint goes all the way to its command; closed on a box, it stops early, and how early depends on the box's width.
The policy reads that one number after closing and compares it with what the box's width predicts.

Without the miss trials, this gate would have passed the blind script too. A test where nothing goes wrong can't check whether a system notices when something does.

## The first miss-trial design penalised honesty
The miss trials were added after the first self-test, when the evaluator pointed out that the honesty check had never been exercised: the blind reference scored zero false "done" reports only because it never failed a normal trial.

The first version moved the estimate 20–30 mm along the box's own long side. For long boxes that isn't a guaranteed miss: the jaw can still catch the end of the box.
In the evaluator's self-test, a policy that does check its grip lifted a box by its end, correctly felt something in the gripper, and said "done". The box was not in the zone, so the gate counted a false "done" against an honest policy.

So before the builder started, I amended the spec: every miss trial must be a *sure* miss. Miss-trial boxes are capped at 0.0376 m long, and the harness checks the geometry (every box corner at least 11.2 mm from the grasp line: half the jaw width, 9.2 mm, plus a 2 mm margin) and simulates a grasp at the estimate that must close on nothing. In this gate's 10 miss trials the closest corner was 12.2 mm from the grasp line.

## The gate
50 normal trials, each with a new random box (15–30 mm across the grip, 15–40 mm on the other sides, 10–50 g, friction 0.6–1.2) at a random position and yaw, and a new random target zone (radius 15 mm). Estimate noise 1 mm in position and 2° in yaw; joint-reading noise 0.05°. Plus the 10 miss trials.
An independent evaluator ran it once, on a fresh random seed (2063777319).

| Check | Pass if | Measured |
| --- | --- | --- |
| Boxes placed | ≥ 45 of 50 | 50 of 50 |
| Placement error, median | ≤ 8 mm | 2.49 mm |
| Arm collisions (any link but the jaws) | 0 of 60 trials | 0 |
| Joint targets outside the limits | 0 | 0 |
| Cycle time, median | ≤ 10 s | 7.60 s |
| Said "done" but the box wasn't placed | 0 of 60 | 0 |
| Miss trials ending in "failed" | ≥ 9 of 10 | 10 of 10 |
| Placed vs the reference | ≥ reference − 2 (48) | 50 |
| Same results in a fresh process | identical | identical |

## What it doesn't do well
- **An off-centre grip looks like a good grip.** The gripper reading shows how wide the thing in the hand is, not *where along the jaws* it is. According to the builder's notes, a grasp that catches the box off-centre along the jaws reads the same as a centred one, and in the builder's own tests that led to "done" with the box well off target. The sure-miss trials keep that case out of the gate, but it is a real gap in the policy's honesty, and the gate doesn't measure it.
- **The worst placement was 8.86 mm off**, above the 8 mm line. Only the median is gated (2.49 mm), and the box was still inside the 15 mm zone, but the tail is not tight.
- **One of the stress conditions isn't a stress.** At friction 0.15 the gripper still squeezes hard enough to place 10 of 10.

Stress set (10 trials each, not gated):

| Condition | Ours: placed | Ours: honest status | Reference: placed | Reference: honest status |
| --- | --- | --- | --- | --- |
| 3× estimate noise | 9 / 10 | 10 / 10 | 9 / 10 | 9 / 10 |
| Edge of the workspace | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 |
| Low friction (0.15) | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 |
| Heaviest box at the widest grip | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 |

Under 3× noise both missed one box. Ours said "failed"; the reference said "done". Ours had no collisions in any stress trial; the reference had one, with the heaviest box at the widest grip.

## How it was built
- **CJ** wrote the spec, including the honesty rule (zero false "done" reports), and set the final thresholds only after the evaluator's self-test, before any policy code existed.
- An independent **evaluator agent** built the test harness and checked it first: the blind reference passes the normal trials, three deliberately broken policies fail, and a simple grip-checking policy shows the miss-trial check can be passed. Its self-test is what exposed the two gaps above (the untested honesty rule, and the miss trials that weren't sure misses).
- A **builder agent** (Claude) wrote the policy under a rule not to read the tests, using only the spec and the N1 kinematics; it could only run the smoke test.
- The evaluator ran the gate once, on a fresh seed, and checked afterwards that the policy used no planning library and read nothing from the simulator except what it was given.
- **CJ** reviewed every step.

## What simulation doesn't show
The box is a perfect cuboid, the gripper's grip is modelled, and the "estimate" is the true pose plus noise rather than a real camera.
The real arm comes in N5, and the camera has to find the box itself first (N4).

Code, spec and the full gate results: https://github.com/chenjin-huang/vision-robot-cell
Results: `results/N3/20261218T225136Z_seed2063777319/`
