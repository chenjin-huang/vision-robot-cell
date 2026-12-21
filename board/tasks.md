# Task board

Status values: `todo` · `doing` · `submitted` · `pass` · `fail` · `blocked (needs CJ)`

## N1 — Frames and kinematics (simulation)

| ID | Task | Owner | Status | Loop | Notes |
|---|---|---|---|---|---|
| N1-0 | Approve `specs/N1.md` | CJ | pass | — | Approved 2026-12-16 (see `board/decisions.md`) |
| N1-1 | Evaluator harness + smoke test in `eval/N1/` | Claude in CJ's planning chat (evaluator role) | pass | — | Harness written and self-tested during project setup, before any solver code (incl. negative tests with deliberately broken solvers; see `eval/N1/SELFTEST.md`). The repo's evaluator agent ran the gate (N1-4). |
| N1-2 | Forward kinematics, own implementation (`src/vrc/kinematics.py`) | builder-sim | pass | 1 | Commit `a9c24fe` (was `4d4a3c8` before history rewrite); gate PASS loop 1 |
| N1-3 | Inverse kinematics, own implementation (`src/vrc/ik.py`) | builder-sim | pass | 1 | Commit `a9c24fe` (was `4d4a3c8`); gate PASS loop 1; builder ~47k tokens |
| N1-4 | Full gate run | evaluator | pass | 1 | PASS 7/7, `results/N1/20261216T021544Z_seed1014274369/` (commit `b96befe`, was `1065cd0`); evaluator ~32k tokens |
| N1-5 | Draft README section and posts (EN + 繁中) | orchestrator → CJ | pass | — | Reviewed by CJ; README results section + posts (EN, 繁中, LinkedIn, social) in `posts/N1/`, pushed in `7849476` (guard green). Posting to social media is CJ's |
| N1-6 | GIF for N1 posts: MuJoCo render, SO-101 reaching 5 random targets with `vrc.ik` (5–10 s, < 5 MB, `posts/N1/media/`) | builder-sim | pass | 1 | No gate; reviewed by CJ. Render `5b42730` (amended from `119705c`: markers 15 mm / 7 cm, same seed 7 and camera); 1.51 MB, 9.04 s. Pushed in `a85520e` (guard green) |

## N2 — Hand-eye calibration (simulation)

| ID | Task | Owner | Status | Loop | Notes |
|---|---|---|---|---|---|
| N2-0 | Approve `specs/N2.md` (incl. final thresholds) | CJ | pass | — | Approved 2026-12-17 (`62b4309`); decisions recorded in `board/decisions.md` (`b752791`) |
| N2-1 | Evaluator harness, smoke test, `reference_opencv.py`, `SELFTEST.md` in `eval/N2/` | evaluator | pass | — | `be3d2a3` (pushed). Oracle passes, 3 broken solvers fail, reference (Tsai/Park, seed 1) passes all 7 checks; see `eval/N2/SELFTEST.md`. Gate wall time 359 s. Evaluator ~122k subagent tokens |
| N2-2 | Hand-eye calibration, own solver (`src/vrc/handeye.py`) | builder-sim | pass | 1 | `aebe732`; gate PASS loop 1; builder ~54k tokens |
| N2-3 | Full gate run | evaluator | pass | 1 | PASS 7/7, `results/N2/20261216T220613Z_seed2950764998/` (`5b641bf`); evaluator ~42k tokens |
| N2-4 | Side-by-side image for N2 posts (normal vs low-rotation-variety pose set), `posts/N2/media/` | builder-sim | pass | 1 | No gate; approved by CJ (corner dots kept). `0ff6164`: `n2_pose_variety.png` 1208×506, 0.35 MB, seed 11, from the gate's own pose generator; builder ~28k tokens |
| N2-5 | README section and posts (EN + 繁中, LinkedIn, social) | orchestrator → CJ | pass | — | Reviewed by CJ; published on Medium 2026-12-17; README results section merged; posts in `posts/N2/`. Posting to social media is CJ's |
| N2-6 | Reels video for Instagram/Threads: SO-101 through both seed-11 pose sets (normal vs low rotation variety), 1080×1920, 12–15 s, H.264 < 30 MB, `posts/N2/media/n2_pose_variety.mp4` | builder-sim | pass | 2 | No gate; approved by CJ. Render `9151af3`, fix round `8c14d01` (outlines build up in PNG colours, per-half crop, FOV widened 58.4°→66.1° so all outlines fit, 2 s final hold, PNG labels): 14.5 s, 1080×1920, H.264, 6.77 MB. Known cosmetic flaw left as is: robot base slightly cut at the left edge of the bottom half. Builder ~86k tokens total |

## N3 — Simulated pick and place

| ID | Task | Owner | Status | Loop | Notes |
|---|---|---|---|---|---|
| N3-0 | Approve `specs/N3.md` (incl. final thresholds) | CJ | pass | — | APPROVED 2026-12-19 (`576bfbf`): cycle 10 s, 10 gated miss trials, tolerance 1e-6 rad, low-friction stress 0.15, gripper facts in spec |
| N3-1 | Evaluator harness, smoke test, `reference_scripted.py`, `SELFTEST.md` in `eval/N3/` | evaluator | pass | — | `e1737ff` (not pushed). Reference passes all provisional checks on seeds 1–3 (50/50, median 2.90–2.98 mm, cycle 6.50 s); 3 broken policies FAIL. Open questions for CJ: honest-status coverage, cross-check binding at 48, low friction not a stress. Gate wall time 26–48 s. Evaluator ~209k subagent tokens |
| N3-1b | Harness update for the approved spec (miss trials, 10 s, 1e-6 rad, friction 0.15); self-test re-run | evaluator | pass | — | `27a04b9` (not pushed). Results as expected (reference fails only honesty/miss, 10/10 false done; grasp-check probe 10/10 failed, 0 false done; broken policies FAIL). Miss-trial box cap 37.6 mm accepted by CJ (spec amendment `8a71fd8`, Decisions 11–13). Evaluator ~295k subagent tokens for N3-1 + N3-1b |
| N3-2 | Pick-and-place policy (`src/vrc/pickplace.py`, `NOTES_N3.md`) | builder-sim | pass | 1 | `b9de379`; gate PASS loop 1 (of max 2). Builder did not read `eval/N3/`. Builder ~111k tokens |
| N3-3 | Full gate run | evaluator | pass | 1 | PASS 9/9, `results/N3/20261218T225136Z_seed2063777319/` (`b451543`); evaluator ~29k tokens |
| N3-4 | README section and posts (EN + 繁中, LinkedIn, social) | orchestrator → CJ | pass | — | Reviewed by CJ; published on Medium 2026-12-19; README results section merged; wide GIF added to long posts. Posting to social media is CJ's |
| N3-5 | Miss-trial clip `posts/N3/media/n3_miss_trial.mp4` (blind script vs our policy, live status) | evaluator (trajectory export) → builder-sim (render) | pass | 2 | Export `c396ddb` (gate miss trial 4, matches trials.csv); render `070296b`, fix round `63e201e` (low close camera for the miss, badges bottom-right clear of the action): 13.8 s, 1080×1920, H.264, 2.19 MB, slowed 1.5× (tagged). Approved by CJ, no more changes. Evaluator ~72k + builder ~128k tokens |

## N4a — Find the box with the camera (simulation)

| ID | Task | Owner | Status | Loop | Notes |
|---|---|---|---|---|---|
| N4a-0 | Approve `specs/N4a.md` (incl. final thresholds) | CJ | pass | `aa1469a` | APPROVED 2026-12-19 after the self-test (Decisions 4–11). Builder max 2 loops |
| N4a-1 | Evaluator harness, smoke test, `reference_locate.py`, `SELFTEST.md` in `eval/N4a/` | evaluator | done | `cf745a6` | Reference smoke OK. Reference gate: PASS on seeds 1 and 3, FAIL on seed 2 (found 47 of 50; needs 48). Thresholds need CJ before the builder starts. ~182k subagent tokens. Builder not started |
| N4a-1b | Harness updated to the approved spec (Decisions 4–13); self-test re-run (reference seeds 1–3, three broken locators); compliance checklist in `SELFTEST.md` | evaluator | done | `efd1bec` | Reference PASS on seeds 1–3; all three broken locators FAIL. ~120k subagent tokens. Builder waits for CJ's review of the checklist |
| N4a-1c | Near-square cutoff 0.004 m (Decision 14); reference re-scored from saved data | evaluator | done | `511d425` | No gated trial changed; reference PASS on seeds 1–3; nothing got worse. ~15k tokens |
| N4a-2 | Build `src/vrc/locate.py` until `SMOKE: OK` | builder-sim | done | `4d7d8ef` | Loop 1 of max 2. SMOKE: OK (re-run by orchestrator). ~244k subagent tokens (about 2× N3's builder) |
| N4a-3 | Gate on a fresh seed | evaluator | pass | `1fe4c45` | `results/N4a/20261219T092445Z_seed2580812158/`; loop 1 of max 2. All 12 checks PASS |
| N4a-4 | README section and posts (EN + 繁中, LinkedIn, social), with side-by-side post image `posts/N4a/media/n4a_side_by_side.png` | orchestrator → CJ; image: evaluator (frame export) → builder-sim (render) | pass | 2 | Drafts `052cd15`, `4a06f1f`, `b0a4e89`; image export `e34db80`, render `7236253`, fix round `dbd60b3` (true outline dashed on top, extra caption removed). Reviewed by CJ; published on Medium 2026-12-20, also dev.to, Hashnode Part 4, LinkedIn, IG/Threads/FB (`bf35f16`); README results section merged; wide GIF added to long posts. Posting is CJ's. Evaluator ~43k + builder ~57k tokens |
| N4a-5 | Illustration clip `posts/N4a/media/n4a_clip.mp4` (box trial main#42, then empty trial #40) and wide GIF `n4a_clip_wide.gif` | evaluator (trajectory export) → builder-sim (render) | pass | 2 | Export `b599963` (gate run, calibrated camera; regenerated from the gate seed, matches trials.csv); render + one fix round `84f2004` (bottom camera moved so the grasp is visible, "photo taken with the arm parked / 拍照時手臂停放" tag, final hold trimmed): 12.4 s, 1080×1920, H.264, real time, no speed tag. Approved by CJ. Evaluator ~57k + builder ~139k tokens |

## N4b — Defect detection on real images (MVTec AD, TensorRT)

| ID | Task | Owner | Status | Loop | Notes |
|---|---|---|---|---|---|
| N4b-0 | Approve `specs/N4b.md` | CJ | pass | `bdfc6be` | APPROVED 2026-12-21 (Decisions 1–12). Thresholds provisional until CJ reviews `SELFTEST.md`. Builder max 2 loops |
| N4b-1 | Pin versions in `requirements.txt` (torch CUDA 12.8+, anomalib, tensorrt, onnx, cuda-bindings, ONNX opset); evaluator harness, train-only tree (hard links, no symlinks), smoke test, `reference_patchcore.py`, `SELFTEST.md` in `eval/N4b/` | evaluator | pass | — | Versions `83bb0e1`, `a8f4048`; harness `b4d5a3d`, `acf6549`, `078a16d` (Decisions 13–16: screw reported only, escape metal_nut 2% / transistor 4%, best-threshold analysis). Reference near on 3 of 3 seeds at the best threshold (metal_nut 0.62–1.02%, transistor 1.79–2.32% escape). Five broken detectors fail their intended check on the gated categories. Thresholds frozen by CJ. ~470k subagent tokens over 3 rounds (110k + 159k + 200k; about 1.5× N4a's harness) |
| N4b-2 | Build `src/vrc/defect.py` + `vrc.defect_train` until `SMOKE: OK` | builder-sim | done | 1 | `503beee`. Loop 1 of max 2. Own PatchCore-style code (wide_resnet50_2 via timm, 10% coreset, NN distance in FP32), TRT FP16 engine, no torch at inference; threshold mean+2σ of calibration goods, lowered toward the lowest calibration defect but never below the highest calibration good. SMOKE: OK (re-run by orchestrator with retraining). Known deviation, accepted by CJ 2026-12-21: builder ran `evaluate.py --help` once (procedure text only, no numbers); one line in the post. ~45k subagent tokens |
| N4b-3 | Gate on a fresh seed | evaluator | fail | 1 | `ceac0a0`, `results/N4b/20261221T074047Z_seed189134749/` (paths rewritten to ~ before push). FAIL on transistor escape 5.71% (32/560; limit 4%). All other gated checks PASS (metal_nut escape 1.09%, FR 9.67%; transistor FR 5.71%; AUROC ≥ reference; median 3.3–3.8 ms). Best-threshold transistor escape 2.14%: the threshold rule, not the scores. Cause: one high-scoring calibration good sets the floor above defects. ~79k subagent tokens |
| N4b-2b | Loop 2: threshold rule robust to one outlying calibration good; weight tag + SHA-256 in NOTES | builder-sim | done | 2 | `465e3aa`. Last loop (max 2). Threshold: median/MAD model of calibration goods, minimise estimated FR + smoothed escape within median+1.645s..median+3s. Weights `timm/wide_resnet50_2.racm_in1k`, SHA-256 `03b71d65…3000`. ~56k subagent tokens |
| N4b-3b | Gate on a fresh seed (loop 2) | evaluator | fail | 2 | `8241f75`, `results/N4b/20261221T075211Z_seed359849570/`. FAIL on escape: metal_nut 2.58% (33/1280; limit 2%), transistor 5.71% (32/560; limit 4%). False reject 4.00% / 2.74%; AUROC ≥ reference; all other checks PASS. Best threshold would pass (1.02% / 2.50%): the rule sets the threshold too high. 2 of 2 loops used: blocked (needs CJ). ~32k+ subagent tokens |
| N4b-4 | Close N4b | CJ → orchestrator | **closed: FAIL** | 2 of 2 | Closed 2026-12-21 by CJ after 2 loops: no third loop, no spec change (Decisions 3 and 4 stand). Reason: the calibration threshold rule, not the scores. At the best threshold both gated categories would pass (loop 1: metal_nut 0.86%, transistor 2.14% escape; loop 2: 1.02%, 2.50%), but neither rule reached the escape limits from the small calibration splits. README row FAIL; posts drafted in `posts/N4b/` |
| N4b-5 | Post chart `posts/N4b/media/n4b_threshold_chart.png` (1208 px) + `n4b_threshold_chart_vertical.png` (1080×1920) | evaluator (data export) → builder-sim (render) | pass | 2 | Export `43a9d38` (best-threshold totals re-derived and matched to report.md; rule thresholds inferred from predictions); render + one fix round `0e9700f` (vertical labels on their rows, top margin to panels, title "The scores separate. The threshold didn't land."). Approved by CJ; in both long posts. Evaluator ~48k + builder ~59k–79k tokens |
| N4b-6 | Reel `posts/N4b/media/n4b_reel.mp4` (1080×1920, 17 s, no audio): 7 image cards from loop 2 + chart end card; licence note `LICENSE_MEDIA.md` | evaluator (card export) → builder-sim (render) | pass | 2 | Export `ebc1867` (cards picked by stated median rules; X of Y from scores.csv, checked against per-split thresholds); masks added `be7dde7` (ground-truth annotation, SHA-256 checked at render); render `16268e4` + one fix round (end card scaled into safe area, "cut lead", outlines labelled "dataset annotation, not the detector"). Replaces the still-chart Reel. Approved by CJ 2026-12-22 |

**Candidate follow-up (not started, needs its own spec and CJ's approval):** calibration from held-out good parts as a new milestone: set the threshold from a larger set of good images held out of training, instead of from a few labelled test images per split.

Candidate requirements for that future spec (not started; need CJ's approval):
1. **Threshold from held-out good parts:** hold back part of train/good from training (e.g. 20–30%) and set the threshold from those scores, targeting a stated false-reject rate.
2. **Development vs locked test set**, fixed in the spec before any work: the builder may study and tune on the development set (including its defects); the gate uses only the locked test set. Never remove or re-label test images after results are seen.
3. **Hard-case list:** a tracked file across runs and milestones (image, defect type, score, splits failed), starting from N4b's escapes (metal_nut color/004, transistor misplaced/002), false rejects (transistor good/014) and the 16 screw escapes.
4. **Three-way decision:** pass / reject / send to human review for scores in an uncertain band; gate escapes and false rejects on the automatic decisions, plus a limit on the review share (e.g. ≤ 5%).
5. **Unusual good parts** (like good/014) stay in training data; robustness to them belongs in the method, not in removing them.

## Team metrics (fill per milestone)

| Milestone | Gate first try? | Loops | Times CJ stepped in | Problems found after pass | Usage note |
|---|---|---|---|---|---|
| N1 | yes | 1 | 1 (conda env note) | Guard crashed on force push after history rewrite; fixed by CJ (`c174663`) | 1 loop; builder ~47k + evaluator ~32k subagent tokens, well within share |
| N2 | yes | 1 | 0 | Stress set (low rotation variety): all three return an answer; Tsai's is obviously wrong (hundreds of mm), ours is plausibly wrong (3–8 mm). Not gated; requirement for N5 spec (degeneracy detection). | 1 loop; evaluator harness ~122k + builder ~54k + gate ~42k subagent tokens (~218k, about 2.8× N1) |
| N3 | yes | 1 | 2 (spec decisions after self-test; miss-trial box cap) | Not gated: a box caught off-centre along the jaw reads like a centred grasp, so outside sure-miss trials a "done" can be ~15 mm off (builder's notes). Max placement error 8.86 mm (median gated). Low-friction stress (0.15) still not a stress | 1 loop; evaluator harness + update ~295k + builder ~111k + gate ~29k subagent tokens (~435k, about 2× N2) |
| N4a | yes | 1 | 4 (thresholds and detection scoring after self-test; near-square yaw rule; safety checks and checklist; 4 mm cutoff) | Not gated: missed-resolvable margin 0 (1 of 44; brown 26 px box the reference found). Yaw worse than the reference (median 0.53° vs 0.12°, max 4.17°). Stress: 1 wrong pose with box colour close to the table's. Builder learned the test scene by saving `locate`'s smoke-run inputs (no `eval/` code read) | 1 loop; evaluator harness + 2 updates ~317k + builder ~244k + gate ~35k subagent tokens (~596k, about 1.4× N3) |
| N4b | no (FAIL, closed) | 2 | 5 (Decision 12 screw fallback; threshold-rule and transistor data before Decisions 13–16; accepted --help deviation; timm pin and weight tag; stop after 2 loops) | Not a pass. Scores good enough at the best threshold, calibration rule failed escape on both loops; screw reported only (best-threshold escape at 10% FR: builder's detector 10.48% loop 1, 9.04% loop 2; reference 11.33% mean of self-test seeds 1–3); transistor flags almost every good part rotated ±5° (stress) | 2 loops; evaluator harness ~470k (3 rounds) + builder ~101k (2 loops) + gates ~79k + ~58k + path fix ~105k subagent tokens (~813k, about 1.4× N4a) |
