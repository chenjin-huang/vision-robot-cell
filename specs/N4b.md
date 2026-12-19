# N4b spec — Defect detection on real images, with TensorRT

**Status: DRAFT — waiting for the evaluator's self-test, then CJ's approval.**
After approval this file is frozen; changes need a new approval.

## Goal
Decide whether a part is good or defective from one image, trained **only on good parts**, and run it fast enough for a production line,
as a TensorRT engine on the RTX 5080. Measured the way a factory measures inspection: how many bad parts escape, how many good parts are wrongly rejected, and how many milliseconds each image takes.

## Data
- **MVTec AD** (MVTec Software GmbH), categories **`metal_nut`, `screw`, `transistor`**.
  Licence CC BY-NC-SA 4.0 (non-commercial): fine for this portfolio. **The dataset is never committed to the repo**; it lives at `~/data/mvtec_ad/` and the README says where to get it.
- Training uses only each category's `train/good` images.
- The official `test/` images (good and defective) are used only by the evaluator's harness, split as below.

## Splits (made by the harness, fresh every gate run)
For each category, the `test/` set is split at random (stratified by defect type) into:
- **Calibration split, 30%**: given to the detector's `calibrate()` with labels, to set its decision threshold.
- **Evaluation split, 70%**: scored. The detector never sees these labels.

Because the split changes every run, a threshold can't be tuned to a fixed set of test images.

## Interface (builder)
`src/vrc/defect.py` must define exactly:

```python
class DefectDetector:
    def __init__(self, category: str, model_dir: str) -> None: ...
        # category: one of "metal_nut", "screw", "transistor"
        # model_dir: folder made by the training command below (contains the TensorRT engine)
    def calibrate(self, images: list[np.ndarray], labels: np.ndarray) -> None: ...
        # images: RGB uint8 (H, W, 3), the dataset's original resolution
        # labels: (N,) int64, 0 = good, 1 = defective
    def score(self, image: np.ndarray) -> float: ...      # higher = more anomalous; RGB uint8 (H, W, 3)
    def predict(self, image: np.ndarray) -> int: ...      # 0 = good, 1 = defective, using the calibrated threshold
```

**Training command** (run by the evaluator before the gate, with a fixed seed):
```
python -m vrc.defect_train --category <category> --data ~/data/mvtec_ad --out <model_dir> --seed 0
```
It must train on `train/good` only, export to ONNX, and **build the TensorRT engine itself** (FP16). Inference in `score` and `predict` must run on that engine, not on PyTorch.

### Rules
- The model may use a pretrained ImageNet backbone and an existing method (for example PatchCore). Anomalib may be used for training; the ONNX → TensorRT step and the TensorRT inference are the builder's own code.
- The builder must not read `test/` images or labels, and must not read `eval/N4b/`.
- `src/vrc/NOTES_N4b.md`: method, choices, how the threshold is set, known weaknesses (half a page).

## Smoke test (builders run this before submitting)
```
python eval/N4b/evaluate.py --detector vrc.defect:DefectDetector --mode smoke
```
One category (`metal_nut`), a fixed small split. Must print `SMOKE: OK` (engine loads; scores are finite; image-level AUROC ≥ 0.9).

## Gate (evaluator runs once per submission)
```
python eval/N4b/evaluate.py --detector vrc.defect:DefectDetector --mode gate
```
Per category, on the evaluation split, with a **fresh random seed** for the split:

| Check | Pass if (provisional), for every category |
| --- | --- |
| **Escape rate** (defective parts predicted good) | ≤ 2% |
| **False-reject rate** (good parts predicted defective) | ≤ 10% |
| Image-level AUROC (reported, and gated loosely) | ≥ 0.95 |
| Speed | median ≤ 10 ms per image, TensorRT FP16, batch 1, RTX 5080, preprocessing included |
| Speed tail | 99th percentile ≤ 20 ms |
| Cross-check | AUROC ≥ reference AUROC − 0.02 |
| Reproducibility | identical scores (≤ 1e-6) in a fresh process with the same engine |

**Reference** for the cross-check: `eval/N4b/reference_patchcore.py`, written by the evaluator: Anomalib's PatchCore with default settings, PyTorch inference.

**Stress set (reported, not gated):** lighting change (±30% brightness), slight blur, small rotation (±5°), JPEG compression; and **images from another category** (does the score flag a part it has never seen?).

## Evaluator's work before the builder starts
`eval/N4b/SELFTEST.md` must show: the reference's numbers for every check per category; that broken detectors fail (one that scores randomly; one that calls everything good; one whose `calibrate` ignores the labels); the measured timing method on the RTX 5080; and the dataset checksum used.
If the reference can't come near the provisional thresholds, they come back to CJ before the builder starts.

## Out of scope for N4b
Locating parts (N4a), images from the project's own camera (N5), defect segmentation maps (only the image-level decision is gated), Jetson or other edge devices (a later stress or N7 item).

## Decisions (CJ, 2026-12-19)
1. N4b uses real images: MVTec AD, categories metal_nut, screw, transistor.
2. Speed is measured on the RTX 5080 with TensorRT FP16.
3. Thresholds are provisional until the evaluator's self-test, then frozen before the builder starts; never changed after the builder submits.
4. The builder gets at most 2 loops.
