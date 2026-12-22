<!-- Published 2026-12-22 on Medium: https://medium.com/@cjhuanglab/the-scores-were-good-enough-the-threshold-wasnt-012527dab1c5
     Applied to README.md.
     Source of every number: results/N4b/20261221T074047Z_seed189134749/ (loop 1) and results/N4b/20261221T075211Z_seed359849570/ (loop 2) (report.md, failure_report.md).
     The N4b status row (FAIL, both gate links) is already in README.md. -->

<!-- Add under the N4a block in "## Results / 結果": -->

### N4b — Defect detection on real images / 真實影像瑕疵偵測 — FAIL

Two gate runs on MVTec AD (MVTec AD, Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0): [loop 1](results/N4b/20261221T074047Z_seed189134749/report.md) (seed 189134749) and [loop 2](results/N4b/20261221T075211Z_seed359849570/report.md) (seed 359849570). Trained on good parts only; per gated category, 20 stratified splits, 30% with labels to `calibrate()` and 70% scored; TensorRT FP16 engine on an RTX 5080, nearest-patch distance in FP32, no PyTorch at inference.
兩次關卡執行如上：只用良品訓練；每個計分類別切分 20 次，30% 連同標籤交給 `calibrate()`，70% 計分；RTX 5080 上的 TensorRT FP16 引擎，最近鄰距離保留 FP32，推論時不用 PyTorch。

| | metal_nut, loop 1 / 2 | transistor, loop 1 / 2 |
| --- | --- | --- |
| Escape (limit) / 漏檢率（門檻） | 1.09% / **2.58%** (≤ 2%) | **5.71% / 5.71%** (≤ 4%) |
| False reject (≤ 10%) / 誤剔率 | 9.67% / 4.00% | 5.71% / 2.74% |
| Best-threshold escape / 最佳門檻漏檢率 | 0.86% / 1.02% | 2.14% / 2.50% |
| AUROC (reference) / AUROC（參考） | 0.9979 / 0.9974 (0.9985 / 0.9981) | 0.9943 / 0.9949 (0.9934 / 0.9939) |
| Median time per image / 每張影像時間中位數 | 3.84 / 3.84 ms | 3.34 / 3.46 ms |

- Failed on escape in both loops; every other gated check passed. At the best threshold (picked on the evaluation split, not deployable) both categories would pass: the failure is the calibration threshold rule, not the scores.
  兩輪都卡在漏檢率，其他計分檢查全數通過。用最佳門檻（在評估集上挑選，無法實際部署）兩個類別都會通過：失敗的是校準門檻規則，不是分數。
- Screw is reported, not gated (Decision 13): best-threshold escape 10.48% / 9.04% at 10% false reject.
  Screw 只報告、不計分（決策 13）：誤剔率 10% 時，最佳門檻漏檢率為 10.48%／9.04%。
- Closed after the 2 loops allowed (Decision 4); limits unchanged after the builder submitted (Decision 3). Candidate follow-up, not started: a threshold from held-out good parts.
  在允許的 2 輪後結案（決策 4）；建構代理提交後門檻未變（決策 3）。可能的後續（尚未開始）：用保留的良品設定門檻。
