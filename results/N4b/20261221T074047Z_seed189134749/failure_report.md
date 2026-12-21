# N4b gate failure report: run `20261221T074047Z_seed189134749` (seed 189134749)

Submission `503beee` (loop 1 of 2). Gate verdict **FAIL**. Every number below comes from `results.json` and `scores.csv` in this folder.

## Failing check
Only one gated check fails: **transistor escape rate, 5.71% (32/560), limit 4%**.
All other gated checks pass on both metal_nut and transistor (metal_nut escape 1.09% (14/1280); false reject 9.67% (29/300) and 5.71% (48/840)).

## Largest single cause: the calibration threshold is set too high when the highest-scoring good image is in the calibration split
The scores can pass. On the same 20 splits, the best threshold gives transistor escape **2.14% (12/560)** with false reject 4.40% (37/840), and AUROC is 0.9943 against the reference's 0.9934. The escapes come from where the threshold is placed in some splits, not from the ranking.

Evidence:
- `transistor/test/good/014.png` is a good image scoring **44.468**. That is above four defective images: `misplaced/002` 36.718, `bent_lead/001` 37.880, `misplaced/003` 39.471 and `misplaced/000` 40.551. The next-highest good image scores 39.210.
- It falls in the calibration split in 6 of 20 splits (1, 2, 4, 8, 10, 17). In those 6 splits the threshold sits above those defects: **17 escapes of 168 defective images (10.1%)**, 0 false rejects of 252.
- In the other 14 splits: 15 escapes of 392 (3.83%), 48 false rejects of 588.
- Example, split 2: escapes 4/28 (the worst split), false rejects 0/42. All four low-scoring defects were in evaluation and were all predicted good.
- Escapes per image under the submitted rule: `misplaced/002` 15 of 15 evaluated splits, `bent_lead/001` 8 of 15, `misplaced/000` 5 of 16, `misplaced/003` 4 of 13.

So more than half of the transistor escapes (17 of 32) come from the 6 splits where this one good outlier is in calibration. `misplaced/002` escapes in every split it is evaluated in (15/560 = 2.68%). That alone fits within the 4% limit, which the spec allows for one such image (Decision 15). The extra escapes from the outlier-calibration splits push the total over.

The same pattern shows on metal_nut, but there it stays within the limit. With `metal_nut/test/good/016.png` (39.991, the top good score) in calibration, there are 7 escapes of 384 in 6 splits, against 7 of 896 in the other 14.

## Cost of the submitted rule against the best threshold (10% false-reject limit)
| Category | Submitted rule: escape / false reject | Best threshold: escape / false reject |
| --- | --- | --- |
| metal_nut | 1.09% (14/1280) / 9.67% (29/300) | 0.86% (11/1280) / 3.67% (11/300) |
| transistor | 5.71% (32/560) / 5.71% (48/840) | 2.14% (12/560) / 4.40% (37/840) |
| screw (not gated) | 14.82% (246/1660) / 8.10% (47/580) | 10.48% (174/1660) / 4.66% (27/580) |

The best threshold is an ideal, picked on the evaluation split. It is not a deployable rule. It shows the gap is in threshold placement, not in score quality.
