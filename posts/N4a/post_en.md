<!-- Published 2026-12-20 on Medium: https://medium.com/@cjhuanglab/the-camera-finds-the-box-and-says-so-when-there-isnt-one-eb48bd7322f0
     Every number comes from results/N4a/20261219T092445Z_seed2580812158/ (results.json, report.md, trials.csv),
     except thresholds and decision wording, which come from specs/N4a.md (Decisions 5–15).
     Exception: "all 100 empty trials" with the arm in view is counted by the evaluator's frame export (eval/N4a/export_frames.py, commit e34db80), not by a results/ file.
     Locator commit 4d7d8ef; N2 calibration pinned at aebe732; N3 policy pinned at b9de379. -->

# N4a: the camera finds the box, and says so when there isn't one

Milestone N4a gives the robot cell its eyes. A camera looks at the table; our own code finds the box in the image and works out where it is, in the robot's coordinates, accurately enough to pick it up.
Until now the pick-and-place policy from N3 was handed a box pose with some noise added. Now that pose comes from a camera.

Two results lead:

- **100 empty tables, 0 invented boxes.** Shown a table with nothing on it, the locator said "no box" every time, though the parked arm was partly in view in all 100 empty trials.
- **The whole chain works end to end.** Camera image → our N2 hand-eye calibration → box pose → our N3 pick-and-place. It placed **49 of 50** boxes, with **0 arm collisions** and 0 joint-limit violations. The one box it didn't place is the one box it didn't find, and it said so: it returned "no box", so the arm never moved.

![Two gate trials, as the camera saw them](media/n4a_side_by_side.png)
*Two gate trials, as the camera saw them. Left: the located box (magenta) and the true box (dashed yellow), 0.57 mm apart, which is the gate median. Right: an empty table with the parked arm in view; the locator answered "no box".*

![The same two trials in motion](media/n4a_clip_wide.gif)
*The same two trials in motion, in real time. Left: the camera's gate image. Right: the arm acting on the locator's answer. It places the box; on the empty table it never moves.*

## The chain
Every trial builds a new scene in MuJoCo:
- **A new camera pose.** A random camera, 0.59–0.80 m above the table, 1280×960.
- **A fresh calibration.** The camera is calibrated from scratch with our own N2 solver, on 15 noisy images of a calibration board. The locator gets that *calibrated* camera pose, never the true one.
- **A random box.** A box of random size, colour and position under random lighting, with image noise.
- **The pick.** The locator's answer goes straight to the N3 policy, which picks and places the box and reports "done" or "failed".

Nothing in this chain was written for this milestone except the locator. The calibration and the pick-and-place policy are pinned at the commits that passed their own gates.

## Two kinds of false positive, weighted by what they cost
A locator can be wrong in two ways that look alike in a confusion matrix and cost very different things on a robot:

| | Box on the table | Empty table |
| --- | --- | --- |
| Pose within 10 mm and 10° | found | — |
| Pose further off | **wrong pose** | **invented box** |
| "No box" | missed | correct |

- **A wrong pose on a real box** sends the arm to the wrong place, next to a box that is really there. That is how an arm hits something. The gate allows **0**, and it is the first check.
- **An invented box on an empty table** costs a cycle: N3 grasps air, feels nothing in the gripper and says "failed". That is safe because N3 is honest about misses. The gate allows **≤ 2 of 100**.
- **Why 100 empty tables:** with only 10 or 20, "0 invented" would show very little. 0 of 20 only says the rate is probably below about 15%.

**Result:** 0 wrong poses in 50 box trials, 0 invented boxes in 100 empty trials.

## Square-ish boxes look the same turned 90°
A box with a square top looks identical after a quarter turn. So does an *almost* square one, to a camera.
In the evaluator's self-test, before any locator was written, the reference locator sometimes got such boxes exactly 90° wrong. N3 still picked them up fine, because the grip width hardly changes.
Under the first rule (yaw error measured modulo 180°) those would have counted as wrong poses, the most serious failure, and the reference would have failed the gate.

So, before the builder started, the rule became:
- **The rule (Decision 12):** yaw error is measured modulo 90° when the box's two horizontal sides are nearly equal.
- **The cutoff (Decision 14):** "nearly" is 4 mm, which is N3's jaw clearance. A 90° swap that changes the grip width by less than that doesn't make the grasp dangerous.
- **Why not 2 mm:** the cutoff started at 2 mm. Seen from this camera, 2 mm is only 2–3 pixels, which is genuinely ambiguous.

## How much of the error is calibration's
The gate ran every box trial twice, once with the calibrated camera pose and once with the true one:

| Position error, found boxes | Median | p95 |
| --- | --- | --- |
| True camera pose | 0.43 mm | 0.69 mm |
| Calibrated camera pose (gated) | **0.57 mm** | **0.84 mm** |

- **Calibration's share:** it adds about 0.14 mm to the median. The rest is the locator itself, finding edges in a noisy 1280×960 image.
- **N2 calibration on these trials:** 0.64 mm translation error (median) and 0.061° rotation. On the table under the box, that is 0.30 mm (median) and at most 1.21 mm.

## The gate
50 box trials and 100 empty trials, in random order. An independent evaluator ran it once, on a fresh random seed (2580812158).

| Check | Pass if | Measured |
| --- | --- | --- |
| Wrong poses on a real box | 0 of 50 | **0** |
| Invented boxes on an empty table | ≤ 2 of 100 | **0** |
| Missed boxes that were clearly visible (≥ 20 px) | ≤ 1 | **1 of 44** |
| Position error, median (found boxes) | ≤ 1.5 mm | 0.57 mm |
| Position error, 95th percentile | ≤ 4 mm | 0.84 mm |
| Yaw error, median | ≤ 2° | 0.53° |
| Boxes placed end to end by N3 | ≥ 45 of 50 | **49** |
| Arm collisions / joint-limit violations | 0 / 0 | **0 / 0** |
| False "done" caused by the locator | 0 | 0 |
| Time per image, median | ≤ 50 ms | 9.9 ms |
| Same results in a fresh process | identical | identical |

The reference locator, written by the evaluator, ran on the same seed for comparison:
- **Found:** 49 boxes.
- **Invented:** 1 box out of 100.
- **Accuracy:** position median 0.37 mm, yaw median 0.12°.
- **Speed:** 27.6 ms per image.

So our locator is less precise than the reference (0.57 vs 0.37 mm median) but about 3× faster (9.9 vs 27.6 ms), both well inside the limits.

## What it doesn't do well
- **The missed-box check had zero margin.** One clearly visible box was missed: a brown 19 × 20 mm box, 26 px across, in normal light. The rule allows one. The reference locator found that same box. One more miss like it, and the gate would have failed.
- **One wrong pose in the stress set.**
  - **What happened:** the box was a near-square 29.5 × 29.6 mm, in a colour close to the table's. The locator got its position within 0.84 mm, but its yaw 11.0° off, just over the 10° line, so it counts as a wrong pose.
  - **The outcome:** N3 still picked it up, placed it 1.33 mm from the target and correctly said "done".
  - **Why it matters:** this time it was harmless. It also shows the rule only checks the angle, not what the error would do to the grasp.
  - **Not gated:** the stress set is reported, not gated, but this is exactly the kind of error the gate puts first.
- **Yaw is worse than the reference's:** median 0.53° against 0.12°, worst 4.17°.
- **Its weak spots, from the builder's notes:**
  - a box coloured close to the table, or a very dark one;
  - a box touching the arm or its shadow in the image;
  - a box partly out of view (always refused);
  - over-exposed tables.

Stress set (10 box trials each, not gated). Results are found / wrong pose / missed:

| Condition | Ours | Reference |
| --- | --- | --- |
| 3× image noise | 10 / 0 / 0 | 10 / 0 / 0 |
| Dim light | 9 / 0 / 1 | 9 / 0 / 1 |
| Harsh light | 10 / 0 / 0 | 9 / 1 / 0 |
| Box colour close to the table's | 5 / 1 / 4 | 6 / 0 / 4 |
| Box partly out of view | 0 / 0 / 10 | 0 / 0 / 10 |

## The smoke test caught a wrong assumption
- **The wrong assumption:** according to the builder's notes, its first locator treated the simulator's default checkered floor as "the table". The test scene's table is a plain one with a spot light and hard shadows.
- **How it was caught:** the 4-trial smoke test failed it before any gate run.
- **How the builder found the cause:** it is not allowed to read the test code. In its report, the builder says it saved the inputs its own function received during a smoke run and looked at them.
- **The fix:** according to the same notes, it rewrote the locator so it assumes nothing about the table's colour or texture. It finds whatever the table colour can't explain, then fits the known box size to it, and returns "no box" when the fit is doubtful.

## How it was built
- **I** wrote the spec and set the final scoring only after the evaluator's self-test: the cost-weighted false positives, 100 empty trials, the 4 mm near-square rule, and the collision check. All of it was decided before any locator code existed.
- **The evaluator agent** built the harness and checked it first: its own reference locator passes, and three deliberately broken locators fail. Those three always answer the image centre, never say "no box", or ignore the camera pose. The evaluator also wrote a checklist tying every gate check and decision to the line of code that implements it, and I reviewed that checklist before the builder started.
- **The builder agent** (Claude) wrote the locator under a rule not to read the tests (Decision 15). It could only run the smoke test.
- **The gate run:** the evaluator ran the gate once, on a fresh seed.

## What simulation doesn't show
The box is a perfect cuboid with flat colour, the lighting is simulated, and there is only ever one box on a clean table.
Defect detection on real images is next (N4b). The real camera and arm come in N5.

Code, spec and the full gate results: https://github.com/chenjin-huang/vision-robot-cell
Results: `results/N4a/20261219T092445Z_seed2580812158/`

## Previous posts in this series
- N3: [A pick-and-place robot that knows when it missed](https://medium.com/@cjhuanglab/a-pick-and-place-robot-that-knows-when-it-missed-fd7ec8445d62)
- N2: [A hand-eye calibration that can't say "I don't know"](https://medium.com/@cjhuanglab/a-hand-eye-calibration-that-cant-say-i-don-t-know-7044297954c6)
- N1: [Letting an AI agent team write robot code without grading its own homework](https://medium.com/@cjhuanglab/letting-an-ai-agent-team-write-robot-code-without-grading-its-own-homework-d87f7d0fb6c6)
