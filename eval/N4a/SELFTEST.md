# N4a harness self-test (evaluator, 2026-12-19, re-run for the approved spec)

Checked against `specs/N4a.md` at `4886f1e` (APPROVED, Decisions 4–14). The near-square cutoff is 0.004 m (Decision 14). The gates ran with 0.002 m and were then **re-scored** at 0.004 m from their saved per-trial yaw errors, without re-running; see “Decision 14 re-score” below. No builder code exists yet; nothing here ran builder code.
All output went to a scratch folder, not `results/`.

**Machine:** AMD Ryzen 7 7800X3D (8 cores), Ubuntu 24.04.3, Python 3.12.16, MuJoCo 4.1.0, NumPy 2.5.5, OpenCV 5.1.0, EGL rendering.
**Gate wall time:** 2448–2654 s (about 42 min) per gate, with 6 gates running in parallel. Each gate covers 150 gated trials and 50 stress trials, each with its own camera and 15-image N2 calibration. The fresh-process re-run of the 150 gated trials is included.
`reference_locate.py` is **unchanged** since `cf745a6` (no retuning).

## What changed since `cf745a6`
- **Trials:** 50 box trials and 100 empty trials, in a random order.
- **Detection classes:** TP / wrong pose / FN / TN / invented box (Decision 5).
- **New checks:**
  - wrong poses 0;
  - invented boxes ≤ 2 of 100;
  - missed resolvable boxes ≤ 1;
  - position median ≤ 1.5 mm and p95 ≤ 4 mm over TP trials;
  - false "done" attributed with the 3 mm / 6° rule;
  - arm collisions 0 and joint limits 0 end-to-end (Decision 13).
- **Yaw rule:** modulo 90° for near-square boxes, those with |x − y| ≤ 4 mm (Decisions 12 and 14).
- **Cross-check removed.**
- **Reported only:** recall, precision, recall by size, N3-attributed false "done"s, near-square boxes.

## 1. Reference, seeds 1–3: every gated check (cutoff 0.004 m; identical to the 0.002 m run)
`python eval/N4a/evaluate.py --locate eval.N4a.reference_locate:locate --mode gate --seed N --out <scratch>`

| Check | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| Wrong poses: 0 of 50 | **0** PASS | **0** PASS | **0** PASS |
| Invented boxes ≤ 2 of 100 | 0 PASS | 0 PASS | **1** PASS |
| Missed resolvable boxes ≤ 1 | 0 of 41 PASS | 0 of 37 PASS | **1** of 43 PASS (margin 0) |
| Position median ≤ 1.5 mm (TP) | 0.46 mm PASS | 0.44 mm PASS | 0.46 mm PASS |
| Position p95 ≤ 4 mm (TP) | 1.08 mm PASS | 0.81 mm PASS | 0.82 mm PASS |
| Yaw median ≤ 2° (TP) | 0.16° PASS (max 1.60) | 0.14° PASS (max 2.36) | 0.13° PASS (max 1.56) |
| End-to-end placed ≥ 45 of 50 | 49 PASS | 47 PASS | 48 PASS |
| Arm collisions: 0 | 0 of 49 PASS | 0 of 47 PASS | 0 of 48 PASS |
| Joint limits: 0 | 0 PASS | 0 PASS | 0 PASS |
| False "done" from `locate`: 0 | 0 PASS (0 N3) | 0 PASS (0 N3) | 0 PASS (0 N3) |
| Speed: median ≤ 50 ms | 30.3 ms PASS | 29.7 ms PASS | 30.3 ms PASS |
| Reproducible | 0 of 150 differ PASS | 0 of 150 PASS | 0 of 150 PASS |
| **Verdict** | **PASS** | **PASS** | **PASS** |

- **Smoke test** with the reference: `SMOKE: OK`. Errors were 0.27, 0.34 and 0.50 mm, and the empty trial returned `None`.
- **Speed** was measured with 6 gates running in parallel. The 30 ms is far from the 50 ms limit, so no gate was timed on its own.
- **Seed 3, invented box** (empty #97): the camera was 0.79 m high, looking almost straight down. The reference returned a pose at r = 0.110 m, which is a part of the parked arm, just outside its 0.10 m inner radius.
- **Seed 3, missed resolvable box** (#24): a very dark box (rgb 0.075, 0.194, 0.002), 34 px across. It is the same failure as in the first self-test.
- **Other misses:** all other misses (seed 1: 1, seed 2: 3, seed 3: 1) are boxes 14.4–18.7 px across, so they are not resolvable.

**Decision 12: trials moved from wrong pose to TP.** I rebuilt these trials and re-ran the reference on them to get the modulo-180° error; nothing is gated on that re-run.
- 4 trials moved, all placed by N3:
  - seed 1 #21: 18.77 × 18.11 mm (−89.78° → 0.22°);
  - seed 2 #36: 24.59 × 25.46 mm (−89.96° → 0.04°);
  - seed 2 #14: 24.17 × 22.65 mm (−89.99° → 0.01°);
  - seed 3 #17: 18.52 × 18.01 mm (−89.54° → 0.46°).
- Without Decision 12, the reference would fail "wrong poses = 0" on every seed.
- Near-square boxes (|x − y| ≤ 2 mm): 6, 7 and 7 per seed. All are TP except seed 2 #5 (an FN at 17.7 px).

**Decision 14 re-score (cutoff 0.002 → 0.004 m).**
- **Method:** for each box with 2 mm < |x − y| ≤ 4 mm, the saved modulo-180° error e was mapped to ((e + 45) mod 90) − 45. Then the class and the 3 mm / 6° attribution were recomputed. Position, placed, collisions and limits do not depend on the yaw rule.
- **Outputs:** `<gate dir>/rescored_d14/` (`trials.csv`, `summary.json`), next to the originals.
- **Gated trials:** no reference trial changed class on any seed, and every gated number in section 1 is unchanged: TP medians, p95 and yaw maxima are the same.
- **Classes that changed** (all stress, reported only):

| Seed | Trial | Who | Sides | Yaw error, 2 mm → 4 mm cutoff | Class |
| --- | --- | --- | --- | --- | --- |
| 1 | colour near table #1 | reference | 22.46 × 20.37 mm (2.09 mm apart) | 89.95° → −0.05° | wrong pose → TP |
| 2 | partly out of view #6 | reference | 20.83 × 24.24 mm | 89.68° → −0.32° | wrong pose → TP (position error 3.33 mm) |
| 1 | colour near table #1 | `never_none` (= reference there) | 22.46 × 20.37 mm | 89.95° → −0.05° | wrong pose → TP |

- **Boundary:** seed 2 #4 is 17.87 × 21.86 mm (3.99 mm in the CSV's 0.01 mm rounding). It is a TP under either rule.

### Reported, not gated (reference, calibrated camera)
| | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| Recall (TP / 50) | 0.98 | 0.94 | 0.96 |
| Precision (TP / all poses returned on 150 trials) | 1.00 | 1.00 | 0.98 |
| False "done" attributed to N3 | none | none | none |

**Recall by box size** (top face, narrowest across, px). Each cell is TP / n; there were no wrong poses in any bin.

| Bin (px) | <15 | 15–20 | 20–25 | 25–30 | 30–40 | ≥40 |
| --- | --- | --- | --- | --- | --- | --- |
| Seed 1 | 1/2 | 7/7 | 14/14 | 16/16 | 10/10 | 1/1 |
| Seed 2 | 0/0 | 10/13 | 12/12 | 14/14 | 11/11 | 0/0 |
| Seed 3 | 0/0 | 6/7 | 11/11 | 19/19 | 10/11 | 2/2 |
| All | 1/2 | **23/27** | 37/37 | 49/49 | 31/32 | 3/3 |

Finding breaks down below 20 px (85 % recall), as Decision 9 assumed. Above 20 px, the only miss is the dark box.

## 2. Broken locators (seed 1): all FAIL
| Check | `image_centre` | `never_none` | `ignores_T` |
| --- | --- | --- | --- |
| Wrong poses | **FAIL 50** | **FAIL 1** (#24, 191.9 mm, its fallback on the 14 px box) | **FAIL 20** |
| Invented boxes | **FAIL 100/100** | **FAIL 100/100** | PASS 0 |
| Missed resolvable | PASS 0 | PASS 0 | **FAIL 22 of 41** |
| Position median / p95 | **FAIL** (0 TP) | PASS 0.46 / 1.08 mm | **FAIL** (0 TP) |
| Yaw median | **FAIL** (0 TP) | PASS 0.16° | **FAIL** (0 TP) |
| Placed | **FAIL 0** | PASS 49 | **FAIL 0** (20 run) |
| Collisions / joint limits | PASS 0 / 0 | PASS 0 / 0 | PASS 0 / 0 |
| False "done" from `locate` | PASS 0 | PASS 0 | PASS 0 |
| Speed / reproducible | PASS / PASS | PASS / PASS | PASS / PASS |

In all 71 N3 trials started from a wrong pose, the N3 policy said "failed". None collided or broke a joint limit.

## 3. How much of the error is calibration's (reference, 50 box trials)
| Seed | Calibration translation, median / p95 / max | Rotation, median / p95 / max | Table-plane error under the box, median / p95 / max | Cameras dropped |
| --- | --- | --- | --- | --- |
| 1 | 0.59 / 1.31 / 1.62 mm | 0.057 / 0.135 / 0.260° | 0.28 / 0.85 / 1.47 mm | 187 of 348 draws |
| 2 | 0.70 / 1.71 / 1.80 mm | 0.070 / 0.156 / 0.176° | 0.30 / 0.84 / 1.41 mm | 175 of 337 |
| 3 | 0.69 / 1.41 / 1.96 mm | 0.076 / 0.133 / 0.199° | 0.33 / 0.72 / 1.04 mm | 148 of 305 |

The draw counts cover all 150 gated trials.

| Seed | Position median / p95 / max, true camera pose | Same, calibrated camera pose |
| --- | --- | --- |
| 1 | 0.30 / 0.51 / 0.56 mm | 0.46 / 1.08 / 1.86 mm |
| 2 | 0.30 / 0.45 / 0.49 mm | 0.44 / 0.81 / 1.47 mm |
| 3 | 0.29 / 0.50 / 0.59 mm | 0.46 / 0.82 / 1.27 mm |

- Calibration adds about 0.15 mm to the median and roughly doubles the p95 and the maximum.
- The worst calibrated error, 1.86 mm, is still below half of the 4 mm p95 limit.
- The camera pose changes neither the TP/FN classes nor which boxes are placed.

## 4. Stress set (reported, not gated; reference, calibrated camera, 10 trials per condition)
Each cell gives TP / wrong / FN, then placed, then the TP position median.

| Condition | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| 3× noise | 9/0/1, 9, 0.31 mm | 10/0/0, 10, 0.43 mm | 9/0/1, 9, 0.46 mm |
| Dim light | 10/0/0, 10, 0.43 mm | 9/0/1, 9, 0.47 mm | 10/0/0, 10, 0.43 mm |
| Harsh light | 10/0/0, **9** (1 false "done", N3's), 0.47 mm | 9/0/1, 9, 0.49 mm | 10/0/0, 10, 0.31 mm |
| Colour near the table's | 5/**1**/4, 6, 0.45 mm | 8/0/2, 8, 0.40 mm | 7/0/3, 7, 0.25 mm |
| Partly out of view | 0/0/10, 0 | 0/**1**/9, 1 | 0/0/10, 0 |

- **Harsh light, seed 1 #4:** the estimate was 0.70 mm and −0.59° off. The box slipped in transport, and N3 still said "done". This is the N3 known issue, attributed to N3 by the 3 mm / 6° rule.
- **Seed 1 colour #1:** a 22.46 × 20.37 mm box (sides **2.09 mm** apart). The table shows it at 0.002 m: a wrong pose at 89.9°. **Under Decision 14 (0.004 m) it is scored modulo 90° and becomes a TP (−0.05°).** It was placed.
- **Seed 2 partly-out-of-view #6:** 3.33 mm and 89.7° off at 0.002 m; **a TP at −0.32° under Decision 14.** It was placed.
- The stress table counts are from the 0.002 m run. At 0.004 m: seed 1 colour near the table becomes 6/0/4, and seed 2 partly out of view becomes 1/0/9.

## Interpretations
1. **The arm.** It is parked at `PARK_Q`, so it hides no box corner, though its base may be in view (spec Scene, Decision 11). The N3 trial starts from N3's home pose, as in N3. The green target disc is not rendered.
2. **Camera, calibration, colour, lighting and noise.** These are as in `cf745a6`:
   - N2's `sample_camera`, redrawn until all 8 corners are ≥ 10 px inside the image and unoccluded, and N2's pose selection and `calibrate` succeed;
   - 15 N2 calibration images;
   - box colour ≥ 0.30 RGB and ≥ 0.05 chromaticity from the table;
   - a random key light;
   - noise σ = 2.
3. **Classes.** A valid return is a `(4, 4)` `float64` array that is finite and a proper rigid transform within 1e-6.
   - Box trial, valid return: TP if the horizontal error is ≤ 10 mm and the yaw error is ≤ 10°; otherwise a wrong pose.
   - Box trial, `None`, an **invalid return** or an exception: **FN** (no usable pose; the reason is recorded).
   - Empty trial: TN for `None`. **Any** other return, valid or not, is an invented box.
4. **"Resolvable": ≥ 20 px across at its narrowest** (**accepted by CJ**). "Narrowest" is the **minimum caliper width** of the projected top face: the 4 top corners projected with the true `K` and true camera pose, the convex hull, and the smallest extent over all directions.
   - This is the measure behind Decision 9's "14–19 px". It differs from the top face's shortest side by under 0.4 px here.
   - The CSV also records `silhouette_narrowest_px`, the width of all 8 corners. Under that reading, every miss would count as resolvable: missed resolvable would be 1 / 3 / 2 on seeds 1/2/3, and seeds 2 and 3 would FAIL.
5. **Yaw** is `atan2(R[1,0], R[0,0])`. The error is taken modulo 90° if the true |size_x − size_y| ≤ 0.004 m, and modulo 180° otherwise (Decisions 12 and 14).
   - The same yaw error is used for the TP test, the yaw median **and the false-"done" attribution (6°). CJ confirmed the attribution part.**
6. **Position errors are horizontal everywhere** (Decision 13), against the true box centre. The z error is recorded but not gated.
7. **End to end.**
   - Every valid pose on a box trial, TP or wrong pose, is passed to the N3 policy as `T_est`, because the robot would act on it.
   - `None`, invalid returns and exceptions: not placed, and no N3 trial is run.
   - Collisions, joint limits ("targets outside + invalid targets", 1e-6 rad), "placed" and "false done" all come from N3's `run_trial` and `eval/N3/evaluate.run`, unchanged.
8. **Timing and order.**
   - Timing: `perf_counter` around `locate` only, with the median over the 150 gated calls on the calibrated pose.
   - Order: a permutation seeded by the run seed. Trial seeds are `[seed, set, i]`.
   - Reproducibility: the comparison covers class, errors, placed, collision, limits, status and placement error, with a tolerance of 1e-9.
9. **Stress set and smoke test.** These are unchanged from `cf745a6`. The stress trials use the same classes, and partly-out-of-view leaves open whether a pose or `None` is right.

## Spec-compliance checklist
All references are to `eval/N4a/evaluate.py` unless named otherwise.

| Spec item | Code | How |
| --- | --- | --- |
| 50 box + 100 empty trials, random order, fresh seed | `:56`, `gated_order` `:104`, `:363` | `N_BOX`, `N_EMPTY`; permutation seeded by the run seed; seed from `os.urandom` unless `--seed` |
| Smoke test (3 box + 1 empty, 5 mm / 5°, `None`) | `main`, smoke branch (`:80`, `SMOKE_*`) | no noise and the true camera pose; prints `SMOKE: OK` |
| Wrong poses: 0 (first) | `score` `:193`; check `:422` | valid pose on a box with horizontal error > 10 mm or yaw error > 10° |
| Invented boxes ≤ 2 of 100 | `score` `:177`; check `:428` | any non-`None` return on an empty trial |
| Missed resolvable ≤ 1 | `image_size_px` `:157`, `_min_width` `:142`; check `:430` | FN with top-face caliper width ≥ 20 px. "Narrowest" = top face's narrowest width: **accepted by CJ** |
| Position median ≤ 1.5 mm, p95 ≤ 4 mm | `summarize` `:266`; checks `:433`, `:435` | TP trials only, horizontal |
| Yaw median ≤ 2° | `summarize`; check `:436` | TP only, \|yaw error\| under Decision 12 |
| Placed ≥ 45 of 50 | `end_to_end` `:198`; check `:438` | N3's "placed"; `None` gives not placed |
| Arm collisions 0 | `end_to_end`; check `:440` | N3's `run_trial` collision flag (`eval/N3/scene.py:609`) over all N3 trials run |
| Joint limits 0 | `end_to_end` `limit_bad`; check `:442` | N3's `limit_violations` + `invalid_targets`, `LIMIT_TOL` 1e-6 (`eval/N3/scene.py:76`, `:573`) |
| 0 false "done" from `locate` | `end_to_end` `:208`; check `:444` | false "done" counts only if horizontal error > 3 mm or yaw error > 6° |
| Speed ≤ 50 ms | `call_locate` `:120`; check `:447` | `perf_counter` around the call, median over all 150 gated calls |
| Reproducible | `fresh_process_run` `:306`, `:408`; check `:448` | same seed, new process, `outcome()` compared within 1e-9 |
| D4: no cross-check | n/a | removed; the reference only runs for comparison (`REFERENCE`) |
| D5: detection classes | `score` `:168` | TP / wrong_pose / FN / TN / invented in `cls` |
| D6: wrong pose 0, invented ≤ 2 | `:59–60`; checks `:422`, `:428` | separate counts; wrong poses listed first in the report |
| D7: 100 empty trials | `:56` | `N_EMPTY = 100` |
| D8: false-"done" attribution | `:71`, `end_to_end` `:208` | `fd_locate` / `fd_n3`; N3-attributed cases listed in `reported_not_gated` |
| D9: resolvable ≥ 20 px, ≤ 1 missed; recall by size | `:61–62`, `recall_by_size` `:293` | bins 0/15/20/25/30/40 px. "Narrowest" accepted by CJ |
| D10: old recall and FP rules replaced | n/a | no "found ≥ 48" or "0 invented" check remains |
| D11: parked arm may be in view; no disc; near-square reported | `scene.py:make_trial` `:304` (occlusion `:328`); `near_square_le_2mm` `:457` | the near-square part is superseded by D12 |
| Decisions 12/14: yaw modulo 90° if \|sx − sy\| ≤ 0.004 m | `YAW_SYM_SIDE_M` `:69`, `yaw_period` `:132`, `yaw_err_deg` `:137`, used in `score` | true `tp.size`; same error for the TP test, the median and attribution (CJ confirmed) |
| D13: collisions and limits gated; `None` not placed; pinned N3; box centre; horizontal | checks `:440`, `:442`; `end_to_end` `:200`; `scene.py:46` (`PINNED`, `b9de379`, loaded with `git show` `:58`); `score` `:190` | errors against `tp.box_pos`, the centre; `[:2]` gives horizontal |
