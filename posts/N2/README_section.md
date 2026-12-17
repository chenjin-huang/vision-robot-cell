<!-- Published 2026-12-17 on Medium: https://medium.com/@cjhuanglab/a-hand-eye-calibration-that-cant-say-i-don-t-know-7044297954c6
     Applied to README.md.
     Source of every number: results/N2/20261216T220613Z_seed2950764998/ (results.json, report.md, trials.csv). -->

<!-- 1) Replace the N2 row in the Status table with: -->
| N2 | Hand-eye calibration / 手眼校正 | error vs ground truth | **PASS** (1 loop) |

<!-- 2) Add under the N1 block in "## Results / 結果": -->

### N2 — Hand-eye calibration in simulation / 模擬中的手眼校正

Gate run [`20261216T220613Z_seed2950764998`](results/N2/20261216T220613Z_seed2950764998/report.md): 20 trials, each with a random camera pose and board mount, 15 robot poses, image and joint-reading noise; fresh seed 2950764998.
關卡執行紀錄如上：20 次試驗，每次都有隨機的相機姿態與標定板安裝位置、15 個手臂姿態，以及影像與關節讀值雜訊。

| | Our solver / 本專案求解器 | Tsai (OpenCV) | Park (OpenCV) |
| --- | --- | --- | --- |
| Failed trials / 失敗試驗 | **0 / 20** | 0 / 20 | 0 / 20 |
| Camera position error, median / 相機位置誤差中位數 | 0.641 mm | 0.535 mm | 0.606 mm |
| Table points, 95th percentile / 桌面點誤差第 95 百分位 | 0.796 mm | 1.211 mm | 0.739 mm |
| Median time / 中位時間 | 0.075 s | 0.048 s | 0.039 s |

- All 7 gate checks passed. The tightest was the cross-check against OpenCV: 0.641 mm vs a limit of 0.803 mm.
  7 項關卡檢查全數通過；餘裕最小的是與 OpenCV 的交叉比對：0.641 毫米，上限 0.803 毫米。
- **Known weakness (stress set, not gated):** with too little rotation between poses (at most 7.2°), no solver refused to answer. Tsai's answers were off by hundreds of mm (obviously wrong); Park's (about 5–13 mm) and ours (2.9–8.2 mm) were plausibly wrong, with no warning to the caller. The N5 spec will require detecting near-degenerate pose sets (refuse, or warn in a way the caller sees).
  **已知弱點（壓力測試，不列入關卡）：**姿態之間旋轉太少（最多 7.2°）時，沒有任何求解器拒絕回答。Tsai 偏差數百毫米（明顯錯誤）；Park（約 5–13 毫米）與本專案（2.9–8.2 毫米）則錯得看似合理，呼叫端也收不到任何警告。N5 規格將要求偵測接近退化的姿態組合（拒絕回答，或以呼叫端看得到的方式發出警告）。

  ![Normal pose set vs low rotation variety / 一般姿態組合與旋轉多樣性不足](posts/N2/media/n2_pose_variety.png)
  *Left: 15 calibration poses at many angles. Right: nearly parallel poses, too little rotation to calibrate.*

  *左：15 個角度各異的校正姿態。右：幾乎平行的姿態，旋轉不足以校正。*

- Simulation only: no lens distortion, exact intrinsics, a perfectly flat board. Real-camera error will be larger (N5).
  僅限模擬：沒有鏡頭畸變、內部參數完全已知、標定板完美平整；實體相機的誤差會更大（N5）。
- Method: OpenCV finds the board in each image; the hand-eye solve is our own (Park–Martin, then non-linear refinement on reprojection error) ([`src/vrc/NOTES_N2.md`](src/vrc/NOTES_N2.md)).
  方法：OpenCV 只負責在影像中找出標定板；手眼求解為本專案自行實作（Park–Martin，再以重投影誤差做非線性精修）。
