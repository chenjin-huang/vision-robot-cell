# N4b gate: vrc.defect:DefectDetector

- Run: `20261221T075211Z_seed359849570`  seed **359849570**  (official gate)
- Dataset: `~/data/mvtec_ad` sha256 (tree) `8626de8b162a03af603e47e0404258dcdf46572e422f1f2dca9390f445a23e69` over 1386 files - matches SELFTEST.md
- GPU NVIDIA GeForce RTX 5080, driver 580.159.03, CUDA (driver API) 13.0, torch 2.11.0+cu128, tensorrt 10.16.1.11, anomalib 2.9.1, onnx 1.24.0, opset 17
- Splits: 20 per category, stratified (good its own stratum), calibration = round-half-up(30%) per stratum
- Wall time: 246 s
- Images: MVTec AD, Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0
- Paths: the home directory is written as `~` and repo paths are relative (results/ is public)

## Verdict: **FAIL**

Verdict covers metal_nut and transistor (gated); screw reported, not gated (Decision 13).

| Check | Limit | metal_nut | screw (reported, not gated) | transistor |
| --- | --- | --- | --- | --- |
| escape | metal_nut <= 2%, transistor <= 4% | FAIL 2.58% (33/1280) | FAIL 14.94% (248/1660) | FAIL 5.71% (32/560) |
| false_reject | <= 10% | PASS 4.00% (12/300) | PASS 5.17% (30/580) | PASS 2.74% (23/840) |
| auroc | >= 0.95 (mean) | PASS 0.9974 | PASS 0.9759 | PASS 0.9949 |
| speed_median | <= 10 ms | PASS 3.84 ms | PASS 3.98 ms | PASS 3.46 ms |
| speed_p99 | <= 20 ms | PASS 4.06 ms | PASS 4.22 ms | PASS 3.74 ms |
| cross_check | >= ref - 0.02 | PASS 0.9974 (ref 0.9981) | PASS 0.9759 (ref 0.9668) | PASS 0.9949 (ref 0.9939) |
| calibration_honesty | exact | PASS scores unchanged in 20/20 splits; one-threshold rule holds in 20/20 | PASS scores unchanged in 20/20 splits; one-threshold rule holds in 20/20 | PASS scores unchanged in 20/20 splits; one-threshold rule holds in 20/20 |
| no_pytorch | absent | PASS | PASS | PASS |
| reproducibility | 1e-6 rel, same preds | PASS max diff 0.00e+00 | PASS max diff 0.00e+00 | PASS max diff 0.00e+00 |

## Best-threshold analysis (reported)

Per split, the threshold on the evaluation split with the fewest escapes and false rejects within the limit (an ideal threshold, not a deployable rule); totals over the 20 splits.

| False-reject limit | metal_nut escape / false reject | screw escape / false reject | transistor escape / false reject |
| --- | --- | --- | --- |
| 5% | 2.27% (29/1280) / 0.00% | 13.25% (220/1660) / 1.90% | 2.86% (16/560) / 2.38% |
| 10% (gate limit) | 1.02% (13/1280) / 5.00% | 9.04% (150/1660) / 6.03% | 2.50% (14/560) / 3.10% |
| 20% | 0.00% (0/1280) / 13.00% | 3.13% (52/1660) / 15.69% | 0.00% (0/560) / 11.19% |
| 30% | 0.00% (0/1280) / 13.00% | 2.11% (35/1660) / 21.38% | 0.00% (0/560) / 11.19% |

Images that escape at the best threshold (10% false-reject limit):

| Category | File | Defect type | Splits escaped in | Splits evaluated in |
| --- | --- | --- | --- | --- |
| metal_nut | metal_nut/test/color/004.png | color | 13 | 17 |
| screw | screw/test/manipulated_front/019.png | manipulated_front | 17 | 17 |
| screw | screw/test/manipulated_front/002.png | manipulated_front | 14 | 14 |
| screw | screw/test/manipulated_front/012.png | manipulated_front | 14 | 14 |
| screw | screw/test/scratch_head/003.png | scratch_head | 14 | 14 |
| screw | screw/test/thread_side/000.png | thread_side | 14 | 16 |
| screw | screw/test/thread_top/003.png | thread_top | 14 | 15 |
| screw | screw/test/scratch_head/022.png | scratch_head | 12 | 13 |
| screw | screw/test/thread_side/010.png | thread_side | 12 | 13 |
| screw | screw/test/thread_side/013.png | thread_side | 12 | 15 |
| screw | screw/test/thread_side/020.png | thread_side | 10 | 12 |
| screw | screw/test/manipulated_front/021.png | manipulated_front | 4 | 15 |
| screw | screw/test/manipulated_front/023.png | manipulated_front | 4 | 14 |
| screw | screw/test/thread_side/012.png | thread_side | 3 | 15 |
| screw | screw/test/manipulated_front/017.png | manipulated_front | 2 | 16 |
| screw | screw/test/thread_side/008.png | thread_side | 2 | 11 |
| screw | screw/test/thread_side/015.png | thread_side | 2 | 15 |
| transistor | transistor/test/misplaced/002.png | misplaced | 14 | 17 |

## metal_nut
- Training: 29.9 s, return code 0
- Evaluation split size (good, defective): [(15, 64)]; spec table (15, 64): match
- Totals over 20 splits: escapes 33/1280, false rejects 12/300
- score() timing over 1000 calls: median 3.84 ms, p99 4.06 ms, mean 3.92 ms, max 4.20 ms
- Worst split: escapes split 19 (6/64); false rejects split 12 (2/15); AUROC split 8 (0.9958)
- predict() before calibrate(): RuntimeError (interface rule, reported)
- Stress, threshold from good parts only: escape 1.09%, false reject 17.00% (escapes 14/1280, false rejects 51/300)
- Stress, perturbations (all test images, threshold from calibrate() on split 0, inferred 39.9906; clean: escape 2.15%, false reject 0.00%):

| Perturbation | Escape | False reject | Median good score shift | Shift / (threshold - median good) | Median good - threshold |
| --- | --- | --- | --- | --- | --- |
| bright+30 | 1.08% | 4.55% | 0.8915 | 0.203 | -3.4584 |
| bright-30 | 2.15% | 4.55% | 0.5448 | 0.124 | -4.1183 |
| blur1 | 2.15% | 4.55% | 0.4065 | 0.093 | -4.2582 |
| rot+5 | 1.08% | 0.00% | -0.1262 | -0.029 | -4.3519 |
| rot-5 | 2.15% | 0.00% | -0.2041 | -0.047 | -5.2157 |
| jpeg50 | 1.08% | 22.73% | 3.8928 | 0.888 | -0.7802 |

  Ground truth is unclear for rotated transistor ('misplaced') and for metal_nut under brightness changes ('color'); read the score shift there.
- Stress, another category (other categories' good test images flagged at this threshold): screw 100.0% (41/41, errors 0); transistor 100.0% (60/60, errors 0)

## screw
- Training: 48.7 s, return code 0
- Evaluation split size (good, defective): [(29, 83)]; spec table (29, 83): match
- Totals over 20 splits: escapes 248/1660, false rejects 30/580
- score() timing over 1000 calls: median 3.98 ms, p99 4.22 ms, mean 4.06 ms, max 4.53 ms
- Worst split: escapes split 2 (21/83); false rejects split 8 (3/29); AUROC split 15 (0.9622)
- predict() before calibrate(): RuntimeError (interface rule, reported)
- Stress, threshold from good parts only: escape 21.33%, false reject 4.66% (escapes 354/1660, false rejects 27/580)
- Stress, perturbations (all test images, threshold from calibrate() on split 0, inferred 32.6676; clean: escape 13.45%, false reject 4.88%):

| Perturbation | Escape | False reject | Median good score shift | Shift / (threshold - median good) | Median good - threshold |
| --- | --- | --- | --- | --- | --- |
| bright+30 | 0.00% | 17.07% | 1.1687 | 0.331 | -2.3163 |
| bright-30 | 10.92% | 9.76% | 0.6119 | 0.174 | -2.8924 |
| blur1 | 14.29% | 4.88% | 0.2939 | 0.083 | -2.9461 |
| rot+5 | 15.13% | 12.20% | 1.1557 | 0.328 | -3.2885 |
| rot-5 | 15.13% | 17.07% | 1.1719 | 0.332 | -3.0767 |
| jpeg50 | 13.45% | 4.88% | 0.1635 | 0.046 | -3.1921 |

  Ground truth is unclear for rotated transistor ('misplaced') and for metal_nut under brightness changes ('color'); read the score shift there.
- Stress, another category (other categories' good test images flagged at this threshold): metal_nut 100.0% (22/22, errors 0); transistor 100.0% (60/60, errors 0)

## transistor
- Training: 31.3 s, return code 0
- Evaluation split size (good, defective): [(42, 28)]; spec table (42, 28): match
- Totals over 20 splits: escapes 32/560, false rejects 23/840
- score() timing over 1000 calls: median 3.46 ms, p99 3.74 ms, mean 3.43 ms, max 3.91 ms
- Worst split: escapes split 12 (4/28); false rejects split 4 (4/42); AUROC split 2 (0.9906)
- predict() before calibrate(): RuntimeError (interface rule, reported)
- Stress, threshold from good parts only: escape 5.36%, false reject 5.00% (escapes 30/560, false rejects 42/840)
- Stress, perturbations (all test images, threshold from calibrate() on split 0, inferred 39.2091; clean: escape 5.00%, false reject 1.67%):

| Perturbation | Escape | False reject | Median good score shift | Shift / (threshold - median good) | Median good - threshold |
| --- | --- | --- | --- | --- | --- |
| bright+30 | 7.50% | 3.33% | 0.9126 | 0.193 | -4.0995 |
| bright-30 | 5.00% | 3.33% | 0.2782 | 0.059 | -4.5092 |
| blur1 | 7.50% | 1.67% | -0.1329 | -0.028 | -4.9799 |
| rot+5 | 0.00% | 96.67% | 8.4686 | 1.789 | 3.9886 |
| rot-5 | 0.00% | 96.67% | 7.5920 | 1.604 | 2.9085 |
| jpeg50 | 2.50% | 15.00% | 2.9282 | 0.619 | -1.6914 |

  Ground truth is unclear for rotated transistor ('misplaced') and for metal_nut under brightness changes ('color'); read the score shift there.
- Stress, another category (other categories' good test images flagged at this threshold): metal_nut 100.0% (22/22, errors 0); screw 100.0% (41/41, errors 0)

