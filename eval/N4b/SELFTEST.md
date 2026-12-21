# N4b harness self-test (evaluator, 2026-12-21)

**Status: INCOMPLETE. MVTec AD was not yet at `~/data/mvtec_ad/` when the harness was built.**
The reference numbers, the broken-detector results on real images, the measured timing, the dataset checksum and the confirmed split sizes are still to do. This file will be completed on the real dataset. Thresholds stay **provisional** (Decision 3).

Checked against `specs/N4b.md` at `bdfc6be` (APPROVED 2026-12-21, Decisions 1–12). No builder code exists yet; nothing here ran builder code.

## Pinned versions (`requirements.txt`, commit `83bb0e1`)
| Package | Version |
| --- | --- |
| torch | 2.11.0+cu128 (index https://download.pytorch.org/whl/cu128; sm_120 in its arch list) |
| torchvision | 0.26.0+cu128 |
| anomalib | 2.9.1 |
| tensorrt | tensorrt-cu12 10.16.1.11 (Python module `tensorrt`) |
| onnx | 1.24.0 |
| ONNX opset for export | 17 (anomalib's own default is 14; pass `opset_version=17`) |

Machine: NVIDIA GeForce RTX 5080, driver 580.159.03 (CUDA 13.0 driver API), Python 3.12.16, NumPy 2.5.5, OpenCV 5.1.0.95.
Checked after installing: torch runs on the GPU; a TensorRT FP16 engine builds and runs. Anomalib PatchCore exports to ONNX at opset 17, and that ONNX builds as a TensorRT FP16 engine whose score matches PyTorch to about 0.02%. The N4a smoke test still prints `SMOKE: OK`.

## Files
- `evaluate.py`: `--mode smoke` and `--mode gate`. It builds the train-only symlink tree, runs the training command (`--seed 0`, 30-minute timeout), makes the 20 stratified splits, runs the worker and the fresh-process rerun, runs the reference cross-check, and writes `results/N4b/<run-id>/`.
- `worker.py`: the detector process (it never imports torch). It runs calibrate/score/predict, the timing, and the stress set.
- `common.py`: the dataset listing, the RGB loader, the checksum, the splits, AUROC and the thresholds.
- `reference_patchcore.py`: the reference (Anomalib PatchCore with defaults, PyTorch inference).
- `broken_detectors.py`: a torch-free control that replays the reference's scores, plus the five broken detectors.
- `selftest.py`: runs the reference on seeds 1–3, then the control and the broken detectors on seed 1.

Model files live in `~/vrc_models/N4b/` (outside the repo). Self-test output goes to `~/vrc_models/N4b/selftest_results/`, not `results/`.

## Plumbing check on a synthetic dataset (does NOT count as the self-test)
I wrote a small synthetic image set in MVTec layout to a scratch folder, outside the repo and never committed. It has the spec resolutions and grayscale screw, 12 training images and 7 per test type. On it:
- The reference trains, scores and passes calibration honesty, the one-threshold rule and reproducibility (max difference 0). Its `predict` before `calibrate` raises RuntimeError. PyTorch timing: median about 4 ms.
- Each broken detector fails the check it was written to fail: RandomScore fails AUROC, AllGood fails escape, CalibIgnoresLabels fails escape, CalibChangesScore fails calibration honesty, and ImportsTorch fails no-PyTorch.
- Smoke mode prints one line. With the reference: `SMOKE: OK`. With RandomScore: `SMOKE: FAIL (AUROC >= 0.9)`. With CalibChangesScore: `SMOKE: FAIL (score unchanged by calibrate)`. With ImportsTorch: `SMOKE: FAIL (no torch in the process)`. With the missing builder module: `SMOKE: FAIL (training command; ...)`.
- An official gate (no `--seed`) refuses to run while the dataset checksum is unset.
- Split sizes from the dataset's published counts, with calibration = round-half-up(30%) per stratum, match the spec table: metal_nut (15, 64), screw (29, 83), transistor (42, 28).

## How I resolved spec ambiguities (for CJ to confirm)
1. **Calibration honesty.** After each `calibrate`, every test image of the category is re-scored (calibration and evaluation images) and must equal the pre-calibration score exactly (float equality). The one-threshold rule must hold on the evaluation predictions: max(score | pred 0) < min(score | pred 1).
2. **Reproducibility.** A fresh process loads the same model_dir and calibrates on split 0. It must give the same predictions on split 0's evaluation images, and every test-image score must be within 1e-6 × max(1, |score|).
3. **`predict` before `calibrate` must raise RuntimeError.** This is an interface rule that is not in the gate table, so it is **reported, not gated**.
4. **30-minute training limit.** A timeout or a non-zero exit counts as a failed category: every check for that category FAILs.
5. **Stress set.**
   - Brightness is multiplicative (×1.3, ×0.7). Rotation is about the centre with reflected borders, so the corners are not black.
   - JPEG 50 is encoded with OpenCV.
   - The threshold is set by the detector's `calibrate` on split 0. Rates are over all test images.
   - The "score shift" is reported three ways: the raw median shift of good images; that shift divided by (threshold − median clean good score); and the median perturbed good score minus the threshold. The threshold is inferred from the detector's predictions.
   - "Threshold from good parts only" is computed by the harness from the scores: the highest calibration good score, per split, with totals over 20 splits.
   - For "another category", images are passed at their own resolution. Errors are counted, not hidden.
6. **Smoke "fixed small split".** metal_nut with a fixed seed. Calibration: 5 good + 2 per defect type. Evaluation: 10 good + 4 per defect type. The smoke test checks the listed items only, so AllGood and CalibIgnoresLabels pass smoke by design; the gate catches them.
7. **Train-only tree.** It is per-file symlinks under `<root>/<category>/train/good/`, and no passed path contains `test`. The symlinks still resolve into the dataset folder, which has `test/` as a sibling. Keeping the builder out of it relies on the rule, as the spec says.
8. **Splits.** Each category's split seed comes from the gate seed through `numpy.random.SeedSequence(seed).spawn(3)`.
9. **Engine hash.** sha256 of every `*.engine` / `*.plan` / `*.trt` file in model_dir. If there are none, it is taken over all files.
10. **Reference for the cross-check.** It is trained once (seed 0) into `~/vrc_models/N4b/reference/` and reused by later gates.
11. **Reference speed vs the 10 ms limit.** The reference runs PyTorch FP32, not TensorRT FP16. Its timing is measured by the same method and reported against the same limits, with a note. On synthetic images it was about 4 ms median; the real-image number is still to come. "Near the thresholds" counts speed as a gated check for the reference.

## Still to do on the real dataset
- [ ] Dataset checksum (the archive's sha256 if `mvtec_anomaly_detection.tar.xz` is available, plus the tree hash used by the gate). Set `EXPECTED_DATASET_SHA256` in `evaluate.py`.
- [ ] Confirmed split sizes.
- [ ] Reference on seeds 1, 2, 3: every check per category, and whether it is near the thresholds. Check Decision 12: screw's false-reject rate.
- [ ] The broken detectors on real images.
- [ ] Timing on the RTX 5080 (reference, PyTorch). Wall time per run.
