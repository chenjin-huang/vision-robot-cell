# N4b gate failure report: run 20261221T075211Z_seed359849570 (loop 2 of 2)

Submission `465e3aa` (run at HEAD `c10cdcc`, clean tree). Seed 359849570, fresh. Every number below comes from `report.md`, `results.json` and `scores.csv` in this folder.

## Verdict: FAIL, on escape rate in both gated categories
| Category | Escape (limit) | False reject (limit 10%) |
| --- | --- | --- |
| metal_nut | **2.58% (33/1280)**, limit 2%: at most 25 allowed | 4.00% (12/300) |
| transistor | **5.71% (32/560)**, limit 4%: at most 22 allowed | 2.74% (23/840) |

All other gated checks pass in both categories: AUROC, both speed checks, cross-check, calibration honesty, no PyTorch and reproducibility.

## Largest single cause: the threshold rule sets the threshold higher than the scores need
The scores themselves are good enough to pass. At the best threshold on the same 20 splits (10% false-reject limit), the result is metal_nut 1.02% escape (13/1280) with 5.00% false reject, and transistor 2.50% (14/560) with 3.10% false reject. Both are within the limits. The rule leaves false-reject headroom unused (4.00% and 2.74% against 10%) and lets defects escape that the scores separate from the good parts.

Escapes per image under the submitted rule (`scores.csv`, `n_mispredicted` / `n_eval_splits`):

| Category | Image | Escaped / evaluated | Also escapes at the best threshold? |
| --- | --- | --- | --- |
| metal_nut | color/004.png | 16 / 17 | yes (13 / 17) |
| metal_nut | bent/007.png | 9 / 17 | no |
| metal_nut | scratch/000.png | 5 / 16 | no |
| metal_nut | color/001, 005, 018.png | 1 each | no |
| transistor | misplaced/002.png | 17 / 17 | yes (14 / 17) |
| transistor | bent_lead/001.png | 8 / 10 | no |
| transistor | misplaced/003.png | 6 / 11 | no |
| transistor | misplaced/000.png | 1 / 14 | no |

- The hard image in each category is within the limit on its own: metal_nut 16/1280 = 1.25%; transistor 17/560 = 3.04%.
- The excess comes from images the best threshold catches: 17 escapes on metal_nut and 15 on transistor.
- On metal_nut, 8 of the 33 escapes score above every good test image, so catching them would cost no false rejects.
- In 16 of 20 metal_nut splits and 9 of 20 transistor splits, the threshold sits above the highest good score in that split's calibration set. This uses the lower bound inferred from the predictions.

**Example:** metal_nut split 19. The threshold (inferred lower bound 43.395) sits above every good test image (highest 39.991). That split has 6 escapes out of 64 and 0 false rejects.

**Compared with loop 1** (run 20261221T074047Z_seed189134749, same model and engine code):
- metal_nut moved from 1.09% escape and 9.67% false reject to 2.58% and 4.00%.
- transistor moved from 5.71% escape and 5.71% false reject to 5.71% and 2.74%.

The new rule traded false rejects for escapes.

This was the last loop (max 2 loops per Decision 4). It goes to CJ.
