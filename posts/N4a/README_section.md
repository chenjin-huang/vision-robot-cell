<!-- Published 2026-12-20 on Medium: https://medium.com/@cjhuanglab/the-camera-finds-the-box-and-says-so-when-there-isnt-one-eb48bd7322f0
     Applied to README.md.
     Source of every number: results/N4a/20261219T092445Z_seed2580812158/ (results.json, report.md, trials.csv). -->

<!-- 1) Replace the N4a row in the Status table with: -->
| N4a | Camera finds the box (sim) / 相機找到盒子（模擬） | pose error, no invented boxes, end-to-end pick and place | **PASS** (1 loop) |

<!-- 2) Add under the N3 block in "## Results / 結果": -->

### N4a — The camera finds the box (simulation) / 相機找到盒子（模擬）

Gate run [`20261219T092445Z_seed2580812158`](results/N4a/20261219T092445Z_seed2580812158/report.md): 50 box trials (random camera, box size, colour, position and lighting; image noise; camera pose from a fresh N2 calibration each trial) plus 100 empty-table trials; each found pose is handed to the N3 policy; fresh seed 2580812158.
關卡執行紀錄如上：50 次盒子試驗（相機、盒子尺寸、顏色、位置與光線皆隨機；影像加雜訊；每次試驗都用 N2 重新校正相機姿態），加上 100 次空桌試驗；找到的姿態直接交給 N3 策略夾取。

| | Our locator / 本專案定位器 | Reference / 參考定位器 |
| --- | --- | --- |
| Wrong poses on a real box / 對真實盒子給錯姿態 | **0 / 50** | 0 / 50 |
| Invented boxes on an empty table / 空桌上捏造盒子 | **0 / 100** | 1 / 100 |
| Boxes found / 找到的盒子 | 49 / 50 | 49 / 50 |
| Placed end to end by N3 / N3 端到端放好 | **49 / 50** | 49 / 50 |
| Position error, median / 位置誤差中位數 | 0.57 mm | 0.37 mm |
| Yaw error, median / 偏航誤差中位數 | 0.53° | 0.12° |
| Time per image, median / 每張影像時間中位數 | 9.9 ms | 27.6 ms |

- All 12 gate checks passed, including 0 arm collisions and 0 joint-limit violations end to end.
  12 項關卡檢查全數通過，包括端到端 0 次手臂碰撞、0 次關節超限。
- Calibration's share of the error: position median 0.43 mm with the true camera pose, 0.57 mm with the calibrated one.
  誤差有多少來自校正：位置誤差中位數用真實相機姿態為 0.43 毫米，用校正後的姿態為 0.57 毫米。
- **Known weaknesses:** the missed-box check passed with zero margin (1 of 44 clearly visible boxes missed; the reference found it). In the stress set (not gated), one near-square box came out 11.0° off in yaw, a wrong pose by the rule, which N3 still placed. Boxes close to the table's colour or touching the arm in the image can be missed (5 of 10 table-coloured boxes were found in the stress set); boxes partly out of view are always refused ([`src/vrc/NOTES_N4a.md`](src/vrc/NOTES_N4a.md)).
  **已知弱點：**漏找檢查的餘裕是零（44 個清楚可見的盒子漏了 1 個，參考定位器找到了它）。壓力測試（不計入關卡）中，一個接近正方形的盒子偏航差 11.0°，依規則算姿態錯誤，但 N3 仍放好了它。顏色接近桌面或在影像中碰到手臂的盒子可能漏找（壓力測試中顏色接近桌面的 10 個找到 5 個）；部分在畫面外的盒子一律拒答。
- Simulation only: one flat-coloured cuboid on a clean table, simulated lighting. Defect detection on real images is N4b; the real camera and arm come in N5.
  僅限模擬：乾淨桌面上單一顏色均勻的長方體，光線為模擬。真實影像的瑕疵偵測在 N4b；真實相機與手臂在 N5。
