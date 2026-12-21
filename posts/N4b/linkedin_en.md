<!-- DRAFT, not posted.
     Numbers from results/N4b/20261221T074047Z_seed189134749/ (loop 1) and results/N4b/20261221T075211Z_seed359849570/ (loop 2);
     limits from specs/N4b.md. The reference's screw figure (11.33%) is from eval/N4b/SELFTEST.md. -->

Milestone 4b of my vision-guided robot cell, and the first on real images: decide from one photo whether a part is good or defective, trained only on good parts (MVTec AD, Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0).

It failed. I'm publishing it anyway, because how it failed is the useful part.

What worked:
- The detector's scores were as good as a reference PatchCore's: AUROC 0.997–0.998 on metal nuts, 0.994–0.995 on transistors.
- It runs as one TensorRT FP16 engine on an RTX 5080, with the nearest-patch distance kept in FP32, at a median of 3.3–3.8 ms per image. No PyTorch at inference.

What failed: the threshold. Each gate run splits the test set 20 times, and the detector sets its threshold from about 30% of each split, with labels. That is only 7–18 good images and 12–29 defective ones.
- Loop 1: transistor escape 5.71% against a 4% limit. One unusually high-scoring good image in the calibration set dragged the threshold up.
- Loop 2 fixed that, then set the threshold too high everywhere: escape 2.58% on metal nuts (limit 2%) and 5.71% on transistors, while using only 4.00% and 2.74% of the 10% false-reject allowance.
- With an ideal threshold, picked on the answers, both would have passed: 1.02% and 2.50% escape in loop 2.

Screws were reported, not gated, as the method's limit. The best-threshold escape at 10% false reject was 9.04–10.48%; bringing it down to about 2% costs over 20% false reject.

I had capped the builder at two loops and frozen the limits before it started, so I stopped there and recorded a FAIL. A possible next milestone: set the threshold from hundreds of held-out good parts instead of a few labelled ones.

How it was built: I wrote the spec; a builder agent (Claude) wrote the detector under a rule not to read the tests (it ran the harness's --help once; procedure text only, accepted as a known deviation); an independent evaluator agent ran each gate once on a fresh seed.

Code, spec and both gate results: https://github.com/chenjin-huang/vision-robot-cell

#machinevision #anomalydetection #TensorRT #AIagents #manufacturing
