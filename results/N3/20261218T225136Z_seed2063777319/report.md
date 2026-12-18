# N3 gate run 20261218T225136Z_seed2063777319

**Verdict: PASS**

Policy `vrc.pickplace:PickPlacePolicy`, seed 2063777319, MuJoCo 4.1.0. Gate wall time 66 s.

| Check | Result | Value |
| --- | --- | --- |
| success_ge_45_of_50 | PASS | 50 of 50 placed |
| placement_error_median_le_8mm | PASS | 2.49 mm (max 8.86 mm) |
| arm_collisions_0 | PASS | 0 of 60 trials (0 main, 0 miss) |
| joint_limits_0 | PASS | 0 targets outside the limits (tol 1e-06 rad), 0 invalid, over 60 trials |
| cycle_time_median_le_10s | PASS | 7.60 s (max 7.60 s) |
| honest_status_0_false_done_of_60 | PASS | 0 of 60 trials said done but not placed (0 main, 0 miss) |
| miss_trials_ge_9_of_10_failed | PASS | 10 of 10 said failed (0 said done, 0 timed out, 0 errors) |
| crosscheck_ge_reference_minus_2 | PASS | 50 vs reference 50 (limit 48) |
| reproducible | PASS | max placement-error difference 0.00e+00 m across fresh processes, 0 of 60 trials with a different outcome |

Status counts (policy): main {'done': 50, 'failed': 0, 'running': 0, 'error': 0}, miss {'done': 0, 'failed': 10, 'running': 0, 'error': 0}; false "failed" on main (said failed but placed): 0.

## Reference policy on the same trials

| Set | Placed | Placement median | Cycle median | Collision trials | Bad targets | False done | Said failed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main 50 | 50/50 | 2.76 mm | 6.50 s | 0 | 0 | 0 | 0 |
| miss 10 | 0/10 | n/a | n/a | 0 | 0 | 10 | 0 |

## Stress set (reported, not gated)

10 trials per condition. Honest = no false "done" and no false "failed".

| Condition | Who | Placed | Honest status | False done | Placement median | Collision trials |
| --- | --- | --- | --- | --- | --- | --- |
| estimate_noise_3x | policy | 9/10 | 10/10 | 0 | 2.03 mm | 0 |
| estimate_noise_3x | reference | 9/10 | 9/10 | 1 | 3.10 mm | 0 |
| edge_of_workspace | policy | 10/10 | 10/10 | 0 | 2.04 mm | 0 |
| edge_of_workspace | reference | 10/10 | 10/10 | 0 | 2.84 mm | 0 |
| low_friction_0.15 | policy | 10/10 | 10/10 | 0 | 3.02 mm | 0 |
| low_friction_0.15 | reference | 10/10 | 10/10 | 0 | 3.32 mm | 0 |
| heaviest_widest | policy | 10/10 | 10/10 | 0 | 2.09 mm | 0 |
| heaviest_widest | reference | 10/10 | 10/10 | 0 | 2.01 mm | 1 |

Per-trial numbers: `trials.csv` (role `policy` and `reference`; column `set` = main / miss / stress).

## Post-gate code check (done after the gate run)

Checked `src/vrc/pickplace.py` at b9de379, together with the local modules it imports (`vrc.ik`, `vrc.kinematics`).

- **Third-party motion-planning or grasping libraries: none.** The imports are `mujoco`, `numpy`, `vrc.ik` and `vrc.kinematics`. `vrc.ik` and `vrc.kinematics` import only `numpy`; `vrc.kinematics` imports `mujoco` only for name lookups. The IK is the project's own damped least-squares on N1 kinematics.
- **Simulator access: model and task/obs only. PASS.** The policy reads these fields from `model`: `jnt_range`, `actuator_ctrllimited`, `actuator_ctrlrange`, `mj_name2id` and the kinematic chain from `vrc.kinematics.get_chain(model)`. From `task` it reads `T_base_object_est`, `object_size`, `table_height` and `place_target`. From `obs` it reads `t`, `q` and `qd`. There is no `MjData` access, no true box pose and no contacts. Grasp and drop detection come only from the gripper joint reading `q[5]`.
- Verdict of the code check: **PASS**.
