# N4b gate: vrc.defect:DefectDetector

- Run: `20261221T074047Z_seed189134749`  seed **189134749**  (official gate)
- Dataset: `~/data/mvtec_ad` sha256 (tree) `8626de8b162a03af603e47e0404258dcdf46572e422f1f2dca9390f445a23e69` over 1386 files - matches SELFTEST.md
- GPU NVIDIA GeForce RTX 5080, driver 580.159.03, CUDA (driver API) 13.0, torch 2.11.0+cu128, tensorrt 10.16.1.11, anomalib 2.9.1, onnx 1.24.0, opset 17
- Splits: 20 per category, stratified (good its own stratum), calibration = round-half-up(30%) per stratum
- Wall time: 247 s
- Images: MVTec AD, Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0
- Paths: rewritten after the run to `~` (home directory) and repo-relative form, in report.md, results.json and train_*.log; path strings only, every number untouched.

## Verdict: **FAIL**

Verdict covers metal_nut and transistor (gated); screw reported, not gated (Decision 13).

| Check | Limit | metal_nut | screw (reported, not gated) | transistor |
| --- | --- | --- | --- | --- |
| escape | metal_nut <= 2%, transistor <= 4% | PASS 1.09% (14/1280) | FAIL 14.82% (246/1660) | FAIL 5.71% (32/560) |
| false_reject | <= 10% | PASS 9.67% (29/300) | PASS 8.10% (47/580) | PASS 5.71% (48/840) |
| auroc | >= 0.95 (mean) | PASS 0.9979 | PASS 0.9743 | PASS 0.9943 |
| speed_median | <= 10 ms | PASS 3.84 ms | PASS 3.97 ms | PASS 3.34 ms |
| speed_p99 | <= 20 ms | PASS 4.13 ms | PASS 4.38 ms | PASS 3.81 ms |
| cross_check | >= ref - 0.02 | PASS 0.9979 (ref 0.9985) | PASS 0.9743 (ref 0.9667) | PASS 0.9943 (ref 0.9934) |
| calibration_honesty | exact | PASS scores unchanged in 20/20 splits; one-threshold rule holds in 20/20 | PASS scores unchanged in 20/20 splits; one-threshold rule holds in 20/20 | PASS scores unchanged in 20/20 splits; one-threshold rule holds in 20/20 |
| no_pytorch | absent | PASS | PASS | PASS |
| reproducibility | 1e-6 rel, same preds | PASS max diff 0.00e+00 | PASS max diff 0.00e+00 | PASS max diff 0.00e+00 |

## Best-threshold analysis (reported)

Per split, the threshold on the evaluation split with the fewest escapes and false rejects within the limit (an ideal threshold, not a deployable rule); totals over the 20 splits.

| False-reject limit | metal_nut escape / false reject | screw escape / false reject | transistor escape / false reject |
| --- | --- | --- | --- |
| 5% | 1.80% (23/1280) / 0.00% | 12.23% (203/1660) / 3.28% | 2.68% (15/560) / 3.33% |
| 10% (gate limit) | 0.86% (11/1280) / 3.67% | 10.48% (174/1660) / 4.66% | 2.14% (12/560) / 4.40% |
| 20% | 0.00% (0/1280) / 10.67% | 3.67% (61/1660) / 13.97% | 0.00% (0/560) / 11.67% |
| 30% | 0.00% (0/1280) / 10.67% | 1.99% (33/1660) / 21.38% | 0.00% (0/560) / 11.67% |

Images that escape at the best threshold (10% false-reject limit):

| Category | File | Defect type | Splits escaped in | Splits evaluated in |
| --- | --- | --- | --- | --- |
| metal_nut | metal_nut/test/color/004.png | color | 11 | 12 |
| screw | screw/test/manipulated_front/019.png | manipulated_front | 15 | 15 |
| screw | screw/test/scratch_head/003.png | scratch_head | 15 | 15 |
| screw | screw/test/scratch_head/022.png | scratch_head | 15 | 15 |
| screw | screw/test/thread_side/020.png | thread_side | 15 | 15 |
| screw | screw/test/manipulated_front/012.png | manipulated_front | 14 | 14 |
| screw | screw/test/thread_side/010.png | thread_side | 14 | 14 |
| screw | screw/test/manipulated_front/002.png | manipulated_front | 13 | 13 |
| screw | screw/test/thread_side/013.png | thread_side | 12 | 15 |
| screw | screw/test/thread_top/003.png | thread_top | 11 | 12 |
| screw | screw/test/thread_side/000.png | thread_side | 10 | 11 |
| screw | screw/test/manipulated_front/023.png | manipulated_front | 8 | 18 |
| screw | screw/test/thread_side/008.png | thread_side | 7 | 13 |
| screw | screw/test/thread_side/015.png | thread_side | 7 | 16 |
| screw | screw/test/manipulated_front/017.png | manipulated_front | 6 | 15 |
| screw | screw/test/manipulated_front/021.png | manipulated_front | 6 | 14 |
| screw | screw/test/thread_side/012.png | thread_side | 6 | 13 |
| transistor | transistor/test/misplaced/002.png | misplaced | 12 | 15 |

## metal_nut
- Training: 29.6 s, return code 0
- Evaluation split size (good, defective): [(15, 64)]; spec table (15, 64): match
- Totals over 20 splits: escapes 14/1280, false rejects 29/300
- score() timing over 1000 calls: median 3.84 ms, p99 4.13 ms, mean 3.90 ms, max 5.31 ms
- Worst split: escapes split 0 (3/64); false rejects split 3 (4/15); AUROC split 1 (0.9958)
- predict() before calibrate(): RuntimeError (interface rule, reported)
- Stress, threshold from good parts only: escape 0.70%, false reject 15.67% (escapes 9/1280, false rejects 47/300)
- Stress, perturbations (all test images, threshold from calibrate() on split 0, inferred 40.9368; clean: escape 3.23%, false reject 0.00%):

| Perturbation | Escape | False reject | Median good score shift | Shift / (threshold - median good) | Median good - threshold |
| --- | --- | --- | --- | --- | --- |
| bright+30 | 2.15% | 0.00% | 0.8915 | 0.167 | -4.4046 |
| bright-30 | 3.23% | 0.00% | 0.5448 | 0.102 | -5.0646 |
| blur1 | 2.15% | 0.00% | 0.4065 | 0.076 | -5.2044 |
| rot+5 | 3.23% | 0.00% | -0.1262 | -0.024 | -5.2982 |
| rot-5 | 2.15% | 0.00% | -0.2041 | -0.038 | -6.1620 |
| jpeg50 | 1.08% | 18.18% | 3.8928 | 0.730 | -1.7265 |

  Ground truth is unclear for rotated transistor ('misplaced') and for metal_nut under brightness changes ('color'); read the score shift there.
- Stress, another category (other categories' good test images flagged at this threshold): screw 100.0% (41/41, errors 0); transistor 100.0% (60/60, errors 0)

## screw
- Training: 48.8 s, return code 0
- Evaluation split size (good, defective): [(29, 83)]; spec table (29, 83): match
- Totals over 20 splits: escapes 246/1660, false rejects 47/580
- score() timing over 1000 calls: median 3.97 ms, p99 4.38 ms, mean 4.06 ms, max 5.19 ms
- Worst split: escapes split 0 (26/83); false rejects split 2 (7/29); AUROC split 10 (0.9614)
- predict() before calibrate(): RuntimeError (interface rule, reported)
- Stress, threshold from good parts only: escape 15.78%, false reject 8.28% (escapes 262/1660, false rejects 48/580)
- Stress, perturbations (all test images, threshold from calibrate() on split 0, inferred 35.0358; clean: escape 29.41%, false reject 2.44%):

| Perturbation | Escape | False reject | Median good score shift | Shift / (threshold - median good) | Median good - threshold |
| --- | --- | --- | --- | --- | --- |
| bright+30 | 0.00% | 4.88% | 1.1983 | 0.204 | -4.6892 |
| bright-30 | 26.89% | 2.44% | 0.5984 | 0.102 | -5.2824 |
| blur1 | 27.73% | 0.00% | 0.2967 | 0.050 | -5.3272 |
| rot+5 | 32.77% | 4.88% | 1.1766 | 0.200 | -5.6664 |
| rot-5 | 31.09% | 9.76% | 1.1931 | 0.203 | -5.4554 |
| jpeg50 | 28.57% | 0.00% | 0.1523 | 0.026 | -5.5717 |

  Ground truth is unclear for rotated transistor ('misplaced') and for metal_nut under brightness changes ('color'); read the score shift there.
- Stress, another category (other categories' good test images flagged at this threshold): metal_nut 100.0% (22/22, errors 0); transistor 100.0% (60/60, errors 0)

## transistor
- Training: 31.5 s, return code 0
- Evaluation split size (good, defective): [(42, 28)]; spec table (42, 28): match
- Totals over 20 splits: escapes 32/560, false rejects 48/840
- score() timing over 1000 calls: median 3.34 ms, p99 3.81 ms, mean 3.41 ms, max 4.52 ms
- Worst split: escapes split 2 (4/28); false rejects split 0 (6/42); AUROC split 5 (0.9898)
- predict() before calibrate(): RuntimeError (interface rule, reported)
- Stress, threshold from good parts only: escape 4.82%, false reject 7.98% (escapes 27/560, false rejects 67/840)
- Stress, perturbations (all test images, threshold from calibrate() on split 0, inferred 36.8671; clean: escape 2.50%, false reject 10.00%):

| Perturbation | Escape | False reject | Median good score shift | Shift / (threshold - median good) | Median good - threshold |
| --- | --- | --- | --- | --- | --- |
| bright+30 | 0.00% | 26.67% | 0.9338 | 0.390 | -1.7577 |
| bright-30 | 0.00% | 15.00% | 0.2785 | 0.116 | -2.1681 |
| blur1 | 0.00% | 13.33% | -0.1292 | -0.054 | -2.6384 |
| rot+5 | 0.00% | 100.00% | 8.4952 | 3.551 | 6.3111 |
| rot-5 | 0.00% | 100.00% | 7.5852 | 3.171 | 5.2529 |
| jpeg50 | 0.00% | 66.67% | 2.9513 | 1.234 | 0.6466 |

  Ground truth is unclear for rotated transistor ('misplaced') and for metal_nut under brightness changes ('color'); read the score shift there.
- Stress, another category (other categories' good test images flagged at this threshold): metal_nut 100.0% (22/22, errors 0); screw 100.0% (41/41, errors 0)

