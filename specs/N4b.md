# N4b spec — Defect detection on real images, with TensorRT

**Status: APPROVED 2026-12-21 (CJ); amended after the evaluator's self-test, same day (Decisions 13–16). Thresholds FROZEN.**
After approval this file is frozen; changes need a new approval.

## Goal
Decide whether a part is good or defective from one image, trained **only on good parts**, and run it fast enough for a production line,
as a TensorRT engine on the RTX 5080. Measured the way a factory measures inspection: how many bad parts escape, how many good parts are wrongly rejected, and how many milliseconds each image takes.

## Data
- **MVTec AD** (the 2019 dataset, not MVTec AD 2; MVTec Software GmbH), categories **`metal_nut`, `screw`, `transistor`**.
  **Gated: `metal_nut` and `transistor`. `screw` is run and reported with every check, but not gated** (Decision 13).
- Licence CC BY-NC-SA 4.0 (non-commercial): fine for this portfolio. Wherever its images appear (README, `results/`, posts), credit: "MVTec AD, Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0".
- **The dataset is never committed to the repo.** It lives at `~/data/mvtec_ad/`; the README says where to get it. `eval/N4b/SELFTEST.md` records the archive checksum, and the gate refuses to run on a different one.
- **Model files are never committed or published** (engines, ONNX files, weights, memory banks). They live in `model_dir`, outside the repo. TensorRT engines only run on the GPU and TensorRT version they were built for.
- Image formats, as stored:

| Category | Resolution | Channels on disk |
| --- | --- | --- |
| metal_nut | 700 × 700 | RGB |
| screw | 1024 × 1024 | grayscale |
| transistor | 1024 × 1024 | RGB |

The harness always passes RGB uint8 `(H, W, 3)` at the original resolution; grayscale images are copied into all three channels.

## Versions
Before the self-test, `requirements.txt` pins exact versions (`==`) of torch (a CUDA 12.8+ build, for the RTX 5080), anomalib, tensorrt, onnx, and the ONNX opset used for export. The self-test, the reference and every gate use these versions. `results/` records them along with the GPU name, driver and CUDA versions.

## Splits (made by the harness, fresh every gate run)
For each category, the official `test/` set is split at random, **stratified by defect type with `good` as its own stratum**, into:
- **Calibration split, 30%** (rounded per stratum): passed to the detector's `calibrate()` with labels, to set its decision threshold.
- **Evaluation split, 70%**: scored. The detector never sees these labels.

Each gate run makes **20 splits** from its fresh seed. Gated rates are computed over the totals of all 20 splits, so one lucky or unlucky split can't decide the gate. The worst single split is reported.

Expected evaluation-split sizes per split (good / defective), from the dataset's published counts (the self-test confirms them):

| Category | Good | Defective | One escape per split = | One false reject per split = |
| --- | --- | --- | --- | --- |
| metal_nut | 15 | 64 | 1.6% | 6.7% |
| screw | 29 | 83 | 1.2% | 3.4% |
| transistor | 42 | 28 | 3.6% | 2.4% |

So on transistor, one defective image that escapes in every split it is evaluated in gives about 2.5–3.6% escape; that is what its 4% limit allows, and no more (Decision 15).

## Interface (builder)
`src/vrc/defect.py` must define exactly:

~~~python
class DefectDetector:
    def __init__(self, category: str, model_dir: str) -> None: ...
        # category: one of "metal_nut", "screw", "transistor"
        # model_dir: folder made by the training command below (contains the TensorRT engine)
    def calibrate(self, images: list[np.ndarray], labels: np.ndarray) -> None: ...
        # images: RGB uint8 (H, W, 3), original resolution (see Data)
        # labels: (N,) int64, 0 = good, 1 = defective
        # May set only the decision threshold. Must not change score().
    def score(self, image: np.ndarray) -> float: ...      # higher = more anomalous; RGB uint8 (H, W, 3)
    def predict(self, image: np.ndarray) -> int: ...      # 0 = good, 1 = defective: 1 exactly when score(image) > threshold
~~~

`predict` before `calibrate` must raise `RuntimeError`.

**Training command** (run by the evaluator before the gate, with a fixed seed):
~~~
python -m vrc.defect_train --category <category> --data <train_only_root> --out <model_dir> --seed 0
~~~
- The harness builds `<train_only_root>` as a symlink tree holding only `<category>/train/good/`. The training command never receives a path that contains `test/`.
- It must train on those images only, export to ONNX, and **build the TensorRT engine itself** (FP16). Inference in `score` and `predict` must run on that engine.
- Time limit: 30 minutes per category on the RTX 5080.

### Rules
- The model may use a pretrained ImageNet backbone and an existing method (for example PatchCore). Anomalib may be used for training and for the ONNX export; the ONNX → TensorRT build and the TensorRT inference are the builder's own code.
- **No PyTorch at inference.** `vrc.defect` must not import torch, directly or indirectly. The harness runs the detector in its own process and checks that `torch` is not in `sys.modules` after loading and scoring.
- The builder must not read `test/` images or labels. The builder must not read `eval/N4b/`, except to run the smoke command.
- `src/vrc/NOTES_N4b.md`: method, choices, how the threshold is set, known weaknesses (half a page).

## Smoke test (builders run this before submitting)
~~~
python eval/N4b/evaluate.py --detector vrc.defect:DefectDetector --mode smoke
~~~
One category (`metal_nut`), a fixed small split. Prints only `SMOKE: OK` or `SMOKE: FAIL (<which check>)`, with no scores or AUROC. Checks: the engine loads; scores are finite; `score` is unchanged by `calibrate`; `predict` follows the threshold rule; image-level AUROC ≥ 0.9; no torch in the process.

## Gate (evaluator runs once per submission)
~~~
python eval/N4b/evaluate.py --detector vrc.defect:DefectDetector --mode gate
~~~
Per gated category (`metal_nut`, `transistor`), over the 20 evaluation splits, with a **fresh random seed**. `screw` is scored the same way and reported, not gated:

| Check | Pass if, for every gated category |
| --- | --- |
| **Escape rate** (defective predicted good), over all 20 splits | metal_nut ≤ 2%; transistor ≤ 4% |
| **False-reject rate** (good predicted defective), over all 20 splits | ≤ 10% |
| Image-level AUROC, mean over the 20 splits | ≥ 0.95 |
| Speed | median `score` time ≤ 10 ms |
| Speed tail | 99th percentile `score` time ≤ 20 ms |
| Cross-check | mean AUROC ≥ reference mean AUROC − 0.02, on the same splits |
| Calibration honesty | every score is identical before and after each `calibrate` call; every `predict` equals `score > threshold` for one threshold per `calibrate` call |
| No PyTorch | `torch` not in the detector process's `sys.modules` |
| Reproducibility | in a fresh process with the same engine: identical predictions, and every score within 1e-6 × max(1, abs(score)) |

**Timing:** the RTX 5080 with the desktop idle, TensorRT FP16, batch 1. 50 untimed warm-up calls, then 1,000 timed `score` calls cycling through the category's test images. The clock (`time.perf_counter`) starts with the image already in memory as a NumPy array and stops when the float is returned. Everything in between counts: preprocessing, the copy to the GPU, inference, synchronisation and the copy back. Image file decoding does not count.

**Reference** for the self-test and the cross-check: `eval/N4b/reference_patchcore.py`, written by the evaluator: Anomalib's PatchCore with the pinned version's default settings, PyTorch inference. Its threshold rule: just below the lowest defective score in the calibration split. That rule lets a new defect escape about 1 time in k+1 (k = calibration defects per split), whatever the scores, so its escape results are reported as the rule's effect, not the detector's (Decision 14).

**Best-threshold analysis** (self-test and every gate, reported): per split, the threshold on the evaluation split that gives the fewest escapes with false rejects within the limit. It shows what the scores could reach with an ideal threshold. For screw, also report best-threshold escape at false-reject limits of 5%, 10%, 20% and 30%, and list the images that escape at the best threshold, with how many splits each escaped in.

**Stress set (reported, not gated):**
- On all test images: brightness ±30%, Gaussian blur σ = 1 px, rotation ±5°, JPEG quality 50. Report escape and false-reject rates, and the median score shift of good images relative to the threshold. Ground truth is unclear for a rotated transistor (its "misplaced" defect type) and for metal_nut under brightness changes (its "color" defect type). For those, the score shift is the main number.
- **Another category:** the share of the other two categories' good test images flagged defective at this category's threshold. Does it flag a part it has never seen?
- **Threshold from good parts only:** threshold = highest good score in the calibration split, with no defective images used. Report escape and false-reject rates. Most real lines don't have samples of every defect type.

## Results
`results/N4b/<run-id>/`: `report.md` (every gated and stress number, per category, plus the worst single split), `scores.csv` (per image: category, file, defect type, score, and the splits it was evaluated in), the gate seed, dataset checksum, engine file hash and versions. Every public number comes from here.

## Evaluator's work before the builder starts
`eval/N4b/SELFTEST.md` must show:
- the reference's numbers for every check per category, on 3 seeds;
- that broken detectors fail: one that scores randomly; one that calls everything good; one whose `calibrate` ignores the labels; one whose `calibrate` changes `score`; one that imports torch;
- the measured timing on the RTX 5080, using the method above;
- the dataset checksum, and the confirmed split sizes.

**Near the thresholds** means: on at least 2 of the 3 seeds, the reference passes AUROC, calibration honesty and reproducibility, and its escape and false-reject rates at the best threshold are within the limits, for every gated category. Speed is reported, not counted (the reference runs PyTorch FP32). The builder's detector still sets its threshold from the calibration split only.

Self-test result (2026-12-21, `eval/N4b/SELFTEST.md`): best-threshold escape at ≤ 10% false reject was metal_nut 0.62–1.02% and transistor 1.79–2.32% on seeds 1–3. Each category's escapes all came from one image (`metal_nut/test/color/004.png`, `transistor/test/misplaced/002.png`). Screw: 11.3% at 10% false reject; about 2% needs about 28% false reject.

## Out of scope for N4b
Locating parts (N4a), images from the project's own camera (N5), defect segmentation maps (only the image-level decision is gated), Jetson or other edge devices (a later stress or N7 item).

## Decisions (CJ, 2026-12-19)
1. N4b uses real images: MVTec AD, categories metal_nut, screw, transistor.
2. Speed is measured on the RTX 5080 with TensorRT FP16.
3. Thresholds are provisional until the evaluator's self-test, then frozen before the builder starts; never changed after the builder submits.
4. The builder gets at most 2 loops.

## Decisions (CJ, 2026-12-21, audit before approval)
5. Gated rates are totals over 20 stratified splits per gate run, from its fresh seed. Expected split sizes are stated above.
6. `calibrate` may set only the threshold. The harness checks that `score` is unchanged and that `predict` follows the threshold rule.
7. Input formats stated: screw is grayscale on disk, and the harness copies it into 3 channels. Resolutions as listed.
8. Timing method fixed in the spec: `score` calls, 50 warm-up, 1,000 timed, image already in memory, everything up to the returned float included.
9. Versions are pinned in `requirements.txt` before the self-test and recorded in `results/`.
10. The test set is kept from the builder by setup (a train-only symlink tree), and the builder must not read `eval/N4b/` except to run the smoke command. No PyTorch in the detector process.
11. The reference's threshold rule and the meaning of "near" are defined above. Model files and the dataset are never committed. MVTec AD is credited wherever its images appear.
12. Screw fallback: the escape limit never loosens. If the reference fails screw's false-reject limit in the self-test, CJ chooses between a looser screw false-reject limit and replacing screw with another category, before the builder starts. (Superseded by Decision 13.)

## Decisions (CJ, 2026-12-21, after the self-test)
13. Screw is reported, not gated, and not replaced. At the best threshold the reference lets 11.3% of screw defects escape at 10% false reject; reaching about 2% escape costs about 28% false reject, which no line would accept. Screw stays in every run and report as the honest limit of image-level PatchCore on small, rotated parts.
14. "Near" is judged at the best threshold on the evaluation split, not with the reference's own calibration rule. That rule fails escape by construction (about 1 in k+1); its results stay in the report, labelled as the rule's effect.
15. Escape limit per category: metal_nut ≤ 2% (unchanged); transistor ≤ 4%. All of the reference's transistor escapes at the best threshold come from one "misplaced" image. 4% allows one defective image that escapes in every split (20 of 560 = 3.6%) and not a second. False-reject limit stays 10% for both.
16. Thresholds are frozen with this amendment. Before the builder starts, the evaluator updates the harness to match (screw reported only, per-category escape limits, best-threshold analysis), shows the five broken detectors still fail on the gated categories, and adds the best-threshold tables to `SELFTEST.md`. No threshold changes after that.
