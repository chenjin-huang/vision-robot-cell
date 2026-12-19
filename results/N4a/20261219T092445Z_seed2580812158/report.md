# N4a gate run 20261219T092445Z_seed2580812158

**Verdict: PASS**

Locator `vrc.locate:locate`, seed 2580812158. Gate wall time 2544 s.

| Check | Result | Value |
| --- | --- | --- |
| wrong_poses_0_of_50 | PASS | 0 of 50 box trials returned a pose > 10 mm or > 10 deg off |
| invented_boxes_le_2_of_100 | PASS | 0 of 100 empty trials returned something (0 invalid) |
| missed_resolvable_le_1 | PASS | 1 of 44 resolvable (>= 20 px) boxes missed (1 misses in all, 0 invalid returns, 0 exceptions) |
| position_median_le_1.5mm | PASS | 0.57 mm over 49 TP (max 1.10 mm) |
| position_p95_le_4mm | PASS | 0.84 mm |
| yaw_median_le_2deg | PASS | 0.53 deg (TP p95 1.78, max 4.17) |
| end_to_end_placed_ge_45_of_50 | PASS | 49 of 50 placed (49 N3 trials run; None = not placed) |
| arm_collisions_0 | PASS | 0 of 49 end-to-end trials with an arm collision |
| joint_limits_0 | PASS | 0 targets outside the limits or invalid over 49 end-to-end trials |
| honest_status_0_false_done_from_locate | PASS | 0 attributable to locate, 0 N3 issue; statuses {'done': 49, 'not_run': 1} |
| speed_median_le_50ms | PASS | 9.9 ms (all 150 gated calls) |
| reproducible | PASS | max difference 0.00e+00, 0 of 150 trials differ |

Calibration (N2 `calibrate`, pinned) on the 50 box trials: translation median 0.64 mm (p95 1.13 mm), rotation median 0.061 deg, table-plane error under the box median 0.30 mm (p95 0.56 mm, max 1.21 mm).

## Reported, not gated (locator, calibrated camera, 50 box trials)

Recall 0.980 (TP / 50); precision 1.000 (TP / all poses returned on the 150 gated trials).

Recall by box size (top face, narrowest across, px): 0-15: 0/0 TP, 0 wrong, 0 FN; 15-20: 6/6 TP, 0 wrong, 0 FN; 20-25: 16/16 TP, 0 wrong, 0 FN; 25-30: 9/10 TP, 0 wrong, 1 FN; 30-40: 15/15 TP, 0 wrong, 0 FN; 40-inf: 3/3 TP, 0 wrong, 0 FN

False 'done' attributed to N3 (estimate within 3 mm and 6 deg): none

Near-square boxes (|length - width| <= 2 mm): [{'trial': 'main#1', 'size_mm': [17.54, 18.47, 15.04], 'cls': 'TP', 'yaw_err_deg': 0.8, 'placed': True, 'status': 'done'}, {'trial': 'main#49', 'size_mm': [21.96, 19.96, 26.74], 'cls': 'TP', 'yaw_err_deg': 0.32, 'placed': True, 'status': 'done'}, {'trial': 'main#16', 'size_mm': [16.78, 17.02, 16.0], 'cls': 'TP', 'yaw_err_deg': 4.17, 'placed': True, 'status': 'done'}, {'trial': 'main#41', 'size_mm': [28.68, 30.17, 37.37], 'cls': 'TP', 'yaw_err_deg': 0.71, 'placed': True, 'status': 'done'}, {'trial': 'main#42', 'size_mm': [27.76, 29.22, 32.51], 'cls': 'TP', 'yaw_err_deg': 0.91, 'placed': True, 'status': 'done'}, {'trial': 'main#31', 'size_mm': [27.69, 27.32, 25.16], 'cls': 'TP', 'yaw_err_deg': -1.6, 'placed': True, 'status': 'done'}, {'trial': 'main#43', 'size_mm': [19.3, 18.81, 16.87], 'cls': 'TP', 'yaw_err_deg': -0.17, 'placed': True, 'status': 'done'}, {'trial': 'main#14', 'size_mm': [29.0, 29.76, 22.12], 'cls': 'TP', 'yaw_err_deg': -0.58, 'placed': True, 'status': 'done'}, {'trial': 'main#46', 'size_mm': [19.07, 19.63, 21.07], 'cls': 'FN', 'yaw_err_deg': None, 'placed': False, 'status': 'not_run'}, {'trial': 'main#12', 'size_mm': [23.42, 25.27, 35.96], 'cls': 'TP', 'yaw_err_deg': -1.47, 'placed': True, 'status': 'done'}, {'trial': 'main#45', 'size_mm': [19.49, 19.19, 31.26], 'cls': 'TP', 'yaw_err_deg': -0.34, 'placed': True, 'status': 'done'}, {'trial': 'main#23', 'size_mm': [16.05, 17.89, 21.77], 'cls': 'TP', 'yaw_err_deg': 1.58, 'placed': True, 'status': 'done'}, {'trial': 'main#35', 'size_mm': [16.37, 18.11, 25.81], 'cls': 'TP', 'yaw_err_deg': 1.89, 'placed': True, 'status': 'done'}, {'trial': 'main#32', 'size_mm': [19.68, 20.54, 17.24], 'cls': 'TP', 'yaw_err_deg': -1.17, 'placed': True, 'status': 'done'}]

## All sets (stress rows are reported, not gated)

| Set | Who | Camera | TP / wrong / FN | Invented / TN | Pos median (TP) | Pos p95 (TP) | Yaw median (TP) | Placed | False done (locate / N3) | Time median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main | locate | calibrated | 49 / 0 / 1 | 0 / 0 | 0.57 mm | 0.84 mm | 0.53 deg | 49/50 | 0 / 0 | 17.3 ms |
| empty | locate | calibrated | 0 / 0 / 0 | 0 / 100 | n/a | n/a | nan deg | 0/0 | 0 / 0 | 6.5 ms |
| noise_3x | locate | calibrated | 10 / 0 / 0 | 0 / 0 | 0.38 mm | 0.53 mm | 0.54 deg | 10/10 | 0 / 0 | 32.3 ms |
| dim_light | locate | calibrated | 9 / 0 / 1 | 0 / 0 | 0.50 mm | 1.02 mm | 0.30 deg | 9/10 | 0 / 0 | 13.9 ms |
| harsh_light | locate | calibrated | 10 / 0 / 0 | 0 / 0 | 0.48 mm | 1.14 mm | 0.45 deg | 10/10 | 0 / 0 | 47.5 ms |
| colour_near_table | locate | calibrated | 5 / 1 / 4 | 0 / 0 | 0.56 mm | 0.75 mm | 0.57 deg | 6/10 | 0 / 0 | 15.5 ms |
| partly_out_of_view | locate | calibrated | 0 / 0 / 10 | 0 / 0 | n/a | n/a | nan deg | 0/10 | 0 / 0 | 5.5 ms |
| main | locate | true | 49 / 0 / 1 | 0 / 0 | 0.43 mm | 0.69 mm | 0.56 deg | 49/50 | 0 / 0 | 17.9 ms |
| empty | locate | true | 0 / 0 / 0 | 0 / 100 | n/a | n/a | nan deg | 0/0 | 0 / 0 | 6.1 ms |
| main | reference | calibrated | 49 / 0 / 1 | 0 / 0 | 0.37 mm | 0.78 mm | 0.12 deg | 49/50 | 0 / 0 | 27.6 ms |
| empty | reference | calibrated | 0 / 0 / 0 | 1 / 99 | n/a | n/a | nan deg | 0/0 | 0 / 0 | 27.3 ms |
| noise_3x | reference | calibrated | 10 / 0 / 0 | 0 / 0 | 0.34 mm | 0.67 mm | 0.36 deg | 10/10 | 0 / 0 | 27.4 ms |
| dim_light | reference | calibrated | 9 / 0 / 1 | 0 / 0 | 0.50 mm | 0.76 mm | 0.16 deg | 9/10 | 0 / 0 | 28.0 ms |
| harsh_light | reference | calibrated | 9 / 1 / 0 | 0 / 0 | 0.46 mm | 0.94 mm | 0.26 deg | 9/10 | 0 / 0 | 28.1 ms |
| colour_near_table | reference | calibrated | 6 / 0 / 4 | 0 / 0 | 0.41 mm | 0.62 mm | 0.46 deg | 6/10 | 0 / 0 | 27.3 ms |
| partly_out_of_view | reference | calibrated | 0 / 0 / 10 | 0 / 0 | n/a | n/a | nan deg | 0/10 | 0 / 0 | 24.9 ms |
| main | reference | true | 49 / 0 / 1 | 0 / 0 | 0.31 mm | 0.52 mm | 0.11 deg | 49/50 | 0 / 0 | 27.4 ms |
| empty | reference | true | 0 / 0 / 0 | 0 / 100 | n/a | n/a | nan deg | 0/0 | 0 / 0 | 26.7 ms |

Per-trial numbers: `trials.csv` (role locate / reference, camera calibrated / true).
