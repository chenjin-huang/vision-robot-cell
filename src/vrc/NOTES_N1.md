# N1 notes: FK and IK for the SO-101 (builder-sim)

## Method
- **FK (`vrc/kinematics.py`)**: builds a serial chain from the model's static data only
  (body offsets/quaternions, joint anchors/axes, `qpos0`, site offset), i.e. the numbers in
  `so101.xml`. Fixed transforms between joints are merged, and each joint applies a Rodrigues
  rotation about its axis. No MuJoCo FK call is made. `fk_full` also returns the world joint anchors
  and axes, which give the analytic Jacobian. Checked against `mj_kinematics` on 1000 random
  poses: max difference 2e-15.
- **IK (`vrc/ik.py`)**: a geometric seed followed by projected Levenberg-Marquardt.
  - Structure used: pan, then 3 parallel pitch joints, then a roll joint whose axis is parallel to
    the approach axis. The gripper point is offset about 12 mm from the roll axis.
  - Closed-form seed: the **pan** puts the target axis in the arm plane (2 solutions). Two more pan
    candidates come from the target position, for near-vertical axes. The **roll** matches the
    gripper point's out-of-plane offset (2 solutions). The **pitch sum** comes from the axis
    elevation. **lift/elbow** come from planar 2-link IK (elbow up/down), and **wrist_flex** is
    the remainder. This gives up to 16 seeds. They are wrapped by 2π toward the range, then clipped.
  - Seeds are sorted by their FK error, with `q_init` appended last. Each one is refined with LM
    (residual = position error plus 0.1 m/rad × axis-vector error, analytic Jacobian, joints
    clipped to limits after every step). The first converged result is returned (1e-6 m / 1e-5 rad);
    otherwise the best one found. The output is always clipped to the joint limits.

## Key choices
- The local-minimum problem is avoided by construction: for reachable targets one of the seeds is
  already the exact solution, so LM only polishes it. Random restarts are not needed, and
  `q_init` is only a fallback.
- Fully deterministic: no randomness and a fixed candidate order (ties are broken by index).
- The seed checks the structure it relies on (parallel pitch axes, roll axis parallel to the approach
  axis). If a different model breaks these assumptions, it skips the seeds and falls back to LM from `q_init`.

## Own test results (not the gate)
- 2 × 500 random targets from FK of uniform joints (2% margin, no collision filtering): 0 failures,
  median position error about 3e-16 m, same output on repeated calls.
- `solve()` takes about 0.85 ms median (1.1 ms max) on this machine. Smoke test: 10/10, 0.88 ms median.

## Known weaknesses
- No self-collision or table check. Any IK branch inside the joint limits may be returned. The
  branch is chosen by seed error, not by closeness to `q_init`, so successive solves can jump
  between elbow-up and elbow-down or flip the pan. This matters for N3 planning.
- For unreachable targets it returns a best-effort pose inside the limits with no failure flag.
  Callers must check the error with FK.
- When the true solution has a joint near a limit, a seed is clipped and LM has to recover from the
  limit. This worked in my tests but has not been stress-tested near limits or singularities.
- The seed math assumes the SO-101 structure. Other arms get only plain LM from `q_init`.
