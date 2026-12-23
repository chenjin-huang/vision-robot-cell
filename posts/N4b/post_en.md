<!-- Published 2026-12-22 on Medium (https://medium.com/@cjhuanglab/the-scores-were-good-enough-the-threshold-wasnt-012527dab1c5),
     dev.to (https://dev.to/cjhuanglab/the-scores-were-good-enough-the-threshold-wasnt-1991) and Hashnode, Part 5 (https://cjhuanglab.hashnode.dev/the-scores-were-good-enough-the-threshold-wasn-t).
     dev.to and Hashnode corrected to "dozens" on 2026-12-22.
     Every number comes from the two gate runs:
       loop 1: results/N4b/20261221T074047Z_seed189134749/ (report.md, failure_report.md, results.json, scores.csv)
       loop 2: results/N4b/20261221T075211Z_seed359849570/ (same files)
     Exceptions: limits and decision wording come from specs/N4b.md (Decisions 1–16); calibration-split sizes
     (7 good + 29 defective for metal_nut, 18 + 12 for transistor) are worked out from the spec's split table and the
     dataset's test counts (115 and 100 images). Submissions 503beee (loop 1) and 465e3aa (loop 2).
     "FP16 with the nearest-patch distance in FP32": the training logs in both runs ("17 head layers in FP32"),
     eval/N4b/SELFTEST.md section 11, src/vrc/NOTES_N4b.md.
     Exception: the reference's screw escape (11.33% mean over seeds 1–3 at 10% false reject, best threshold) comes from the
     evaluator's self-test, eval/N4b/SELFTEST.md, not from results/.
     Chart media/n4b_threshold_chart.png: rendered by sim/render_n4b_chart.py from media/n4b_chart_data.json,
     the evaluator's export of the two runs (eval/N4b/export_chart_data.py, commit 43a9d38).
     Images are not shown; if any are added: "MVTec AD, Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0". -->

# N4b: the scores were good enough. The threshold wasn't.

Milestone N4b was the first one on real images. The task is a factory one: decide from a single photo whether a part is good or defective, having been trained **only on good parts**. It has to run fast enough for a production line, as a TensorRT engine on an RTX 5080.

It failed. Both attempts failed the same check, and for the same kind of reason:

- **The detector's scores were good enough.** With an ideal threshold, both gated categories would have passed.
- **The rule that picks the threshold from a few labelled examples was not.** It let too many defective parts through.

I stopped after the two attempts I had allowed, and N4b is recorded as a FAIL.

## The task
- **Data:** MVTec AD (Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0), real photos of real parts.
  - **Gated:** `metal_nut` and `transistor`.
  - **Reported, not gated:** `screw` (more below).
- **Training:** only the good images in each category's training folder. The detector never sees a defect while it learns.
- **Threshold:** each gate run splits the official test set 20 times, at random. 30% of each split goes to `calibrate()`, with labels, to set the decision threshold. The other 70% is scored blind. Rates are totals over all 20 splits.
- **Measured like a factory:**
  - **Escape:** a defective part predicted good, the expensive mistake.
  - **False reject:** a good part thrown away.
  - **Speed:** milliseconds per image.

| Check | Limit |
| --- | --- |
| Escape | metal_nut ≤ 2%, transistor ≤ 4% |
| False reject | ≤ 10% |
| AUROC (how well scores rank defective above good) | ≥ 0.95 |
| Time per image, median / 99th percentile | ≤ 10 ms / ≤ 20 ms |
| No PyTorch at inference; same results in a fresh process; `calibrate` may set only the threshold | must hold |

## What worked
The builder agent wrote a PatchCore-style detector:
- **Features:** an ImageNet-pretrained backbone turns each image into patch features.
- **Memory bank:** a sample of good-part patches is stored.
- **Score:** the distance from an image's most unusual patch to its nearest stored good patch.
- **Engine:** the whole scoring graph runs as **one TensorRT FP16 engine, with the nearest-patch distance kept in FP32**. In FP16 that distance lost too much precision.
- **No PyTorch at inference:** the detector process loads only NumPy, OpenCV, TensorRT and the CUDA bindings.

| | metal_nut | transistor |
| --- | --- | --- |
| AUROC, loop 1 / loop 2 | 0.9979 / 0.9974 | 0.9943 / 0.9949 |
| Reference PatchCore (PyTorch) on the same splits | 0.9985 / 0.9981 | 0.9934 / 0.9939 |
| Median time per image | **3.84 ms** | **3.34–3.46 ms** |
| 99th percentile | 4.06–4.13 ms | 3.74–3.81 ms |

Every image is timed from a NumPy array in memory to the returned score, preprocessing and GPU copies included. Calibration honesty, the no-PyTorch check and reproducibility passed in every category on both runs.

## What failed: the threshold
| | Escape (limit) | False reject (limit 10%) |
| --- | --- | --- |
| **Loop 1**, metal_nut | 1.09% (14/1280), limit 2% | 9.67% (29/300) |
| **Loop 1**, transistor | **5.71% (32/560)**, limit 4% | 5.71% (48/840) |
| **Loop 2**, metal_nut | **2.58% (33/1280)**, limit 2% | 4.00% (12/300) |
| **Loop 2**, transistor | **5.71% (32/560)**, limit 4% | 2.74% (23/840) |

The gate also reports a **best threshold**: per split, the threshold chosen on the evaluation images themselves, with the fewest escapes within the 10% false-reject limit. No real line could use it, because it looks at the answers. But it shows what the scores alone could reach:

| Best threshold | metal_nut | transistor |
| --- | --- | --- |
| Loop 1 | 0.86% escape / 3.67% false reject | 2.14% / 4.40% |
| Loop 2 | 1.02% / 5.00% | 2.50% / 3.10% |

Both are inside the limits, so the gap is in where the threshold was put, not in the scores.

![Good and defective scores per category, with each split's threshold for the best threshold and both loops' rules](media/n4b_threshold_chart.png)
*Each dot is one test image; each tick is one split's threshold. Gate runs 20261221T074047Z_seed189134749 (loop 1) and 20261221T075211Z_seed359849570 (loop 2); rule thresholds inferred from predictions. Images: MVTec AD, Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0.*

**Loop 1's rule** started at the mean plus two standard deviations of the calibration good scores, and never went below the highest calibration good.
- **What went wrong:** one good transistor image scores higher than four defective ones.
- **The effect:** in the 6 splits where it landed in the calibration set, the floor put the threshold above those defects. Escape in those splits was 10.1% (17/168), against 3.83% (15/392) in the other 14.

**Loop 2's rule** fixed that. It models the good scores with the median and median absolute deviation, so one outlier barely moves it. It then minimises estimated escape plus estimated false reject within a fixed band.
- **The outlier problem was gone,** but the new threshold sat mostly too high instead.
- **The cost:** it used only 4.00% and 2.74% of the 10% false-reject allowance, and escapes went up to match.
- **An example:** on metal_nut, 8 of the 33 escapes scored above every good test image, so catching them would have cost nothing.

**The underlying difficulty is how little a split gives `calibrate()`.**
- **metal_nut:** 7 good images and 29 defective ones per split.
- **transistor:** 18 good and 12 defective.
- **The hard images:** each gated category has one defective image that the scores can't separate.
  - `transistor/test/misplaced/002.png` escaped every time it was evaluated under the builder's rules: 15 of 15 splits in loop 1, 17 of 17 in loop 2.
  - `metal_nut/test/color/004.png` escaped most of the time, and still in 13 of the 17 splits it was evaluated in at the best threshold in loop 2.
  - On its own, the transistor one is about 3% escape, which the 4% limit was set to allow (Decision 15).
  - The limit allows 22 escapes over the 20 splits, and this one image used 15 (loop 1) and 17 (loop 2). That left room for only 5–7 more. Neither rule was that precise from so few examples.

## Screw: the method's limit, reported honestly
Before the builder started, the evaluator's self-test showed that PatchCore can't meet the limits on `screw`, even with an ideal threshold. The evaluator's reference PatchCore let 11.33% of screw defects escape at the best threshold with 10% false reject (mean of three seeds).

So screw stays in every run and report, but it is not gated (Decision 13). The builder's own detector, on its two gate runs, at the best threshold:

| False-reject limit | Builder's detector, screw escape, loop 1 | Loop 2 |
| --- | --- | --- |
| 5% | 12.23% | 13.25% |
| 10% | 10.48% | 9.04% |
| 20% | 3.67% | 3.13% |
| 30% | 1.99% | 2.11% |

- **What it would take:** getting screw escapes down to about 2% means throwing away more than one good screw in five. No line would accept that.
- **The escapes:** they come from 16 images: 8 with thread defects, 6 with manipulated fronts and 2 with scratched heads.
- **The likely reason, from the builder's notes:** image-level PatchCore at 256 × 256 pixels struggles with small defects on a part that lies in any orientation.

## Other things the stress set showed (not gated)
- **Rotating a transistor ±5°** pushed almost every good part over the threshold (96.67% false reject in loop 2).
  - **Why:** that category's "misplaced" defect is a rotated or shifted part, so the detector may well be right to be sensitive. As the spec notes, a rotated transistor may count as "misplaced", so the ground truth there is unclear; the score shift is the main number (the median good score moved 7.59–8.47 above its previous level, past the threshold).
  - **The cost:** a real line would need the parts fixtured.
- **JPEG quality 50** raised false rejects to 15.00% on transistor and 22.73% on metal_nut (loop 2).
- **Unknown parts:** every good image from the other two categories was flagged as defective. Nothing unknown gets waved through.
- **A threshold from good parts only** (the highest good score in the calibration split, no defects used):

| Good-only threshold, loop 1 / loop 2 | Escape | False reject |
| --- | --- | --- |
| metal_nut | 0.70% / 1.09% | 15.67% / 17.00% |
| transistor | 4.82% / 5.36% | 7.98% / 5.00% |

  On metal_nut it catches more defects but throws away far too many good parts. On transistor it lets more defects through than the 4% limit.

## How it was built
- **I** wrote the spec. I changed it once, after the evaluator's self-test and before the builder started: screw reported only, "near the thresholds" judged at the best threshold, and transistor's escape limit raised to 4%. Then I froze the thresholds.
- **The evaluator agent** built the harness first:
  - a train-only image tree, so the training command never gets a path to the test set;
  - 20 stratified splits per run;
  - a separate process for the detector, with checks that `torch` never loads;
  - its own reference PatchCore;
  - five deliberately broken detectors that each fail.
- **The builder agent** (Claude) worked under a rule not to read the tests. It ran the harness's `--help` once, beyond the smoke command it was allowed; that showed procedure text only, no numbers, and I accepted it as a known deviation.
- **Between loops,** the builder got only the cause in general terms, no test-image names or scores.
- **The gate:** the evaluator ran it once per loop, each time on a fresh seed.

## What's next
I stopped at the two loops I had set (Decision 4) and didn't change the limits after the builder had submitted (Decision 3).

The good-only stress result shows why the split size matters. With only 7–18 good images per split, even a threshold set from good parts alone is too noisy: one high or low good score moves it a long way.

A possible follow-up, not started: set the threshold from dozens of good parts held out of training, instead of a few labelled test images per split. It would be a new milestone with its own spec.

Code, spec and both gate results: https://github.com/chenjin-huang/vision-robot-cell
Results: `results/N4b/20261221T074047Z_seed189134749/` (loop 1) and `results/N4b/20261221T075211Z_seed359849570/` (loop 2)

## Previous posts in this series
- N4a: [The camera finds the box, and says so when there isn't one](https://medium.com/@cjhuanglab/the-camera-finds-the-box-and-says-so-when-there-isnt-one-eb48bd7322f0)
- N3: [A pick-and-place robot that knows when it missed](https://medium.com/@cjhuanglab/a-pick-and-place-robot-that-knows-when-it-missed-fd7ec8445d62)
- N2: [A hand-eye calibration that can't say "I don't know"](https://medium.com/@cjhuanglab/a-hand-eye-calibration-that-cant-say-i-don-t-know-7044297954c6)
- N1: [Letting an AI agent team write robot code without grading its own homework](https://medium.com/@cjhuanglab/letting-an-ai-agent-team-write-robot-code-without-grading-its-own-homework-d87f7d0fb6c6)
