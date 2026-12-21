# N4b notes (builder-sim): defect detection with TensorRT

**Method.** PatchCore-style, written here (no anomalib at run time; anomalib not used at all).
`vrc.defect_train` resizes each `train/good` image (whole frame, no crop) to 256×256 with OpenCV
INTER_AREA and runs an ImageNet `wide_resnet50_2` (timm, `racm_in1k`). It takes layer2 and layer3,
applies a 3×3 local average, upsamples layer3 and concatenates them: 32×32 patches × 1536 dims per image.
A greedy k-center coreset (10%, on a 128-d random projection, seeded) is the memory bank (about 20k patches
for metal_nut/transistor, 29k for screw). The whole scoring graph goes into one torch module and is exported
to ONNX at opset 17: normalisation, backbone, distance from every patch to its nearest bank patch, and the
max over patches. The training command then builds the TensorRT engine itself (FP16 flag).
The nearest-neighbour head is pinned to FP32 (`OBEY_PRECISION_CONSTRAINTS`, TF32 off) because
|q|² − 2q·m + |m|² loses too much precision in FP16. Image score = max patch distance.
`vrc.defect` imports only numpy, OpenCV, `tensorrt` and `cuda-bindings`. It does the resize on the CPU,
one H2D copy, `execute_async_v3`, one D2H copy and a stream sync. No torch is imported.

**Threshold (`calibrate`, only sets `self.threshold`; loop 2).** Loop 1 used mean + 2·std of the calibration
goods with a floor at the highest calibration good. One outlying good could lift the threshold above
several defects (and inflate the std). The loop-2 rule is robust to any single image and weighs both errors:
1. Good model: centre = median, scale s = 1.4826·MAD with a small-sample factor n/(n−0.8). One outlier does not move either.
2. Estimated false reject FR(t) = the normal tail above t. Estimated escape ESC(t) = the share of calibration defects
   at or below t, smoothed with a Gaussian kernel of width s (so it moves gradually, not in 1/k jumps).
3. t = argmin FR(t) + ESC(t) over the band [median + 1.645·s, median + 3·s]. The band bounds the modelled
   false reject between about 0.1% and 5% (half the 10% limit). If the defects sit far above the goods, t stays near median + 3s.
   If some defects reach into the good tail, t moves down, but never below the ~5% false-reject point.
   It is never set at the edge of the defect scores, where about 1 new defect in k+1 escapes.
`predict(x) = int(score(x) > t)`; `predict` before `calibrate` raises `RuntimeError`.

**Backbone weights.** timm 1.0.32 default for `wide_resnet50_2`: `timm/wide_resnet50_2.racm_in1k`
(HF snapshot 30f73aceaaa1911830a9795b83ab1908dba18719, `model.safetensors`), SHA-256
`03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000`. Not torchvision's weights.

**Precision.** The engine is TensorRT FP16, with the nearest-patch distance (head) kept in FP32.

**Dev numbers (train-only, 10% of train/good held out; no test data seen).** Training (features, coreset,
ONNX, engine build): metal_nut 25 s, transistor 26 s, screw 41 s. Score time over 1,000 calls after
50 warm-ups: median 3.6 / 3.0 / 4.0 ms, p99 3.8 / 3.0 / 4.2 ms. Scores of held-out goods are the same in two processes.
A painted synthetic scratch scored above every held-out good on metal_nut (all 22 held-out goods) and on 91% (transistor) and 97% (screw) of them. Smoke: OK.

**Known weaknesses.**
- The good scale comes from few calibration goods (about 7 for metal_nut), so it is noisy from split to split.
  Good scores are often right-skewed, and a normal model then under-estimates the false-reject tail.
  The equal weighting of FR and ESC is a choice, not learned.
- Image-level max-distance at 256² misses very small defects (screw tips, thin scratches). Screw is
  rotated freely, so many normal poses look new. Expect screw to be weak, as in the reference.
- Logical/global defects (transistor "misplaced", metal_nut "flip"/"color") are caught only as far as they
  change local patch features. There is no global or colour-statistics term.
- The engine is tied to this GPU and TensorRT version. timm loads the backbone weights from the HF cache or network at training time.
