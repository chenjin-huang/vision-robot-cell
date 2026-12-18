# N3 notes: pick-and-place policy (`vrc.pickplace.PickPlacePolicy`)

**Method.** On the first `act` call the policy plans the whole motion from the task dict and the first
joint reading, then follows it open-loop at 50 Hz with quintic time scaling. It does a top-down grasp
with the closing axis (site z) along the box's x axis. The gripper is placed so that the fixed jaw's
inner face (site z = −0.020 m) is 4 mm off the box side, and the site is at the box's mid-height
(at least 7 mm above the table). Descent, lift and lowering are straight vertical lines, sampled
as 12 IK waypoints each. The transfer between "above box" and "above target" is a joint-space
move 3.5 cm above the grasp / place height. At the target, the box centre is placed from its modelled
position in the hand: pressed against the fixed jaw, at `FIXED_JAW_Z + w/2`. The box is released 3 mm
above the table and the arm lifts 3.5 cm before reporting `"done"`. A nominal cycle takes 7.6 s.

**IK.** This is a full-pose damped least-squares solver (position plus rotation, 5 joints) on the N1 chain
(`vrc.kinematics`). It is seeded by `vrc.ik.solve`, with wrist roll aligned analytically, and uses an
active set so that joints at a limit don't stall it. At far reach (r ≈ 0.28–0.29 m) an exactly vertical
pose runs out of `wrist_flex` above a few cm. There, tilt is allowed: up to 0.12 rad at grasp / place
height, rising to 0.35 rad at the top of a vertical move, with the position kept exact. Of the two yaw
branches (box symmetry), the policy uses the one with the wrist camera facing away from the base. Without
that rule, close-in grasps made `camera_mount` touch `shoulder`. All targets are clipped 1e-4 rad inside
both the joint range and the actuator ctrlrange.

**Failure detection (from `q[5]` only).** The close command is −0.17 rad. After closing, the policy waits
until the jaw is still (at least 0.3 s, at most 1.0 s). Then:
- `q[5] < −0.12` → nothing in the hand → `"failed"` (missed grasp).
- `|q[5] − q_exp(w)| > 0.07`, where `q_exp` is a line through the midpoints of the spec's gripper facts
  (−0.045 rad at 15 mm, 0.155 rad at 30 mm) → the box is held askew, e.g. across a diagonal, so where it
  would land is unknown → `"failed"`.
- While carrying and lowering, `q[5] < −0.12` (dropped) → `"failed"`. The width check is repeated just
  before release.

There are no retries: the policy cannot see the box, so a second grasp at the same estimate would fail
in the same way.

**Dev results** (`sim/pickplace_dev.py`, my own scene built from the spec, floor = table, not the gate):
- Normal noise: 100/100 placed, median error 2.2 mm, 0 collisions, 0 limit violations.
- Folded home pose: 40/40 placed.
- Sure-miss trials (2–3 cm off, redrawn until the jaws can't touch the box): 60/60 ended `"failed"` at
  about 3.3 s, 0 false `"done"`.
- 3× noise: 38/40 placed. The 2 failures were reported as `"failed"` (one askew grasp, one dropped box).
- Friction 0.15: 40/40 placed.
- Smoke test: `SMOKE: OK`.

**Known weaknesses.**
- Open loop after the grasp. The box's position along the jaw (site y) is assumed to equal the estimate.
  A grasp that catches the box off-centre along the jaw cannot be seen in `q[5]`. In dev "miss" trials
  that were not sure misses, this caused "done" with the box 15 mm off. The spec's sure-miss rule rules
  this out for the gate, but in general it is an honesty gap.
- The placement error tail reaches about 8 mm at normal noise (box pushed or rotated while the jaw closes).
  That is inside the 15 mm zone, but not tight.
- The fixed-jaw face offset and the width line are fixed constants. They come from the model geometry and
  the spec's facts, not from a calibration.
- Home is whatever the first `q` is. The first move is a plain joint interpolation with no collision check.
  That was fine from both home poses I tried, but it was not checked against the harness's home pose.
- There is no collision checker. Clearance comes from top-down geometry and the camera-outward rule.
